// Internal implementation: lifetime and checked inputs for the private compiler.
#include <sys/stat.h>
#include <sys/file.h>
#include <fcntl.h>
#include <errno.h>

@interface NTANETemporaryFiles : NSObject
@property(nonatomic, copy) NSString *path;
@property(nonatomic) int lockFD;
@property(nonatomic) BOOL owned;
@property(nonatomic) dev_t device;
@property(nonatomic) ino_t inode;
@end

@implementation NTANETemporaryFiles
- (instancetype)init {
    if ((self = [super init])) _lockFD = -1;
    return self;
}
- (void)dealloc {
    // The lock file stays in place: unlinking it could split future lock owners
    // across different inodes. Only directories created by this lease are ours.
    struct stat info;
    if (_owned && lstat(_path.fileSystemRepresentation, &info) == 0 &&
        S_ISDIR(info.st_mode) && info.st_dev == _device && info.st_ino == _inode) {
        NSError *error = nil;
        if (![[NSFileManager defaultManager] removeItemAtPath:_path error:&error])
            fprintf(stderr, "ane_bridge: could not remove owned temporary directory\n");
    }
    if (_lockFD >= 0) close(_lockFD);
}
@end

static BOOL ane_identifier_valid(id identifier) {
    if (![identifier isKindOfClass:[NSString class]] || ![identifier length] ||
        [identifier length] > 200) return NO;
    NSCharacterSet *allowed = [NSCharacterSet characterSetWithCharactersInString:
        @"0123456789abcdefABCDEF_"];
    return [identifier rangeOfCharacterFromSet:allowed.invertedSet].location == NSNotFound;
}

static NTANETemporaryFiles *ane_acquire_files(NSString *root, id identifier) {
    if (!ane_identifier_valid(identifier)) return nil;
    NSString *path = [root stringByAppendingPathComponent:identifier];
    @synchronized([NTANETemporaryFiles class]) {
        static NSMapTable *leases;
        if (!leases) leases = [NSMapTable strongToWeakObjectsMapTable];
        NTANETemporaryFiles *lease = [leases objectForKey:path];
        if (lease) return lease;
        lease = [NTANETemporaryFiles new];
        NSString *lockPath = [root stringByAppendingPathComponent:
            [NSString stringWithFormat:@".ntransformer-ane-%@.lock", identifier]];
        lease.lockFD = open(lockPath.fileSystemRepresentation,
            O_CREAT | O_RDWR | O_NOFOLLOW | O_CLOEXEC, 0600);
        struct stat info;
        if (lease.lockFD < 0 || fstat(lease.lockFD, &info) != 0 ||
            !S_ISREG(info.st_mode) || info.st_uid != getuid() || info.st_nlink != 1 ||
            flock(lease.lockFD, LOCK_EX | LOCK_NB) != 0) return nil;
        lease.path = path;
        // The private compiler may remove this directory. Never hand it an
        // unowned pre-existing directory, even if some input files match.
        if (mkdir(path.fileSystemRepresentation, 0700) != 0) return nil;
        lease.owned = YES;
        if (lstat(path.fileSystemRepresentation, &info) != 0 ||
            !S_ISDIR(info.st_mode) || info.st_uid != getuid()) {
            lease.owned = NO;
            return nil;
        }
        lease.device = info.st_dev;
        lease.inode = info.st_ino;
        [leases setObject:lease forKey:path];
        return lease;
    }
}

static BOOL ane_weight_name_valid(NSString *name) {
    NSString *prefix = @"@model_path/weights/";
    if (![name hasPrefix:prefix]) return NO;
    NSString *file = [name substringFromIndex:prefix.length];
    if (!file.length || file.length > 128 || [file isEqualToString:@"."] ||
        [file containsString:@"/"] || [file containsString:@".."] ||
        [file containsString:@"\\"] || ![file isEqualToString:file.lastPathComponent]) return NO;
    return YES;
}

// Never overwrite an existing input: another handle/runtime may still read it.
// Existing files must match exactly, be regular, owned by us, and not symlinks.
static BOOL ane_write_or_match(NSString *path, NSData *data) {
    int fd = open(path.fileSystemRepresentation, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    BOOL created = fd >= 0;
    if (!created) {
        if (errno != EEXIST) return NO;
        fd = open(path.fileSystemRepresentation, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
    }
    if (fd < 0) return NO;
    struct stat info;
    BOOL ok = fstat(fd, &info) == 0 && S_ISREG(info.st_mode) &&
        info.st_uid == getuid() && info.st_nlink == 1;
    if (!created && ok) ok = info.st_size >= 0 && (uint64_t)info.st_size == data.length;
    size_t offset = 0;
    uint8_t buffer[65536];
    while (ok && offset < data.length) {
        size_t count = MIN(sizeof(buffer), data.length - offset);
        ssize_t n = created ? write(fd, (const uint8_t *)data.bytes + offset, count)
                            : read(fd, buffer, count);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) { ok = NO; break; }
        if (!created && memcmp(buffer, (const uint8_t *)data.bytes + offset, (size_t)n)) ok = NO;
        offset += (size_t)n;
    }
    if (close(fd) != 0) ok = NO;
    if (created && !ok) unlink(path.fileSystemRepresentation);
    if (!ok) fprintf(stderr, "ane_bridge: input file unavailable or differs: %s\n", path.lastPathComponent.UTF8String);
    return ok;
}

static BOOL ane_prepare_files(NTANETemporaryFiles *lease, NSData *mil, NSDictionary *weights) {
    // The private compiler can consume/remove the directory after compilation.
    // Recreate it under the same lifetime lock for an identical sibling compile.
    BOOL recreated = mkdir(lease.path.fileSystemRepresentation, 0700) == 0;
    if (!recreated && errno != EEXIST) return NO;
    struct stat info;
    if (lstat(lease.path.fileSystemRepresentation, &info) != 0 ||
        !S_ISDIR(info.st_mode) || info.st_uid != getuid()) return NO;
    if (recreated) {
        lease.owned = YES;
        lease.device = info.st_dev;
        lease.inode = info.st_ino;
    } else if (info.st_dev != lease.device || info.st_ino != lease.inode) return NO;
    NSString *directory = [lease.path stringByAppendingPathComponent:@"weights"];
    if (mkdir(directory.fileSystemRepresentation, 0700) != 0 && errno != EEXIST) return NO;
    if (lstat(directory.fileSystemRepresentation, &info) != 0 ||
        !S_ISDIR(info.st_mode) || info.st_uid != getuid()) return NO;
    if (!ane_write_or_match([lease.path stringByAppendingPathComponent:@"model.mil"], mil)) return NO;
    for (NSString *name in weights) {
        if (!ane_weight_name_valid(name) ||
            !ane_write_or_match([directory stringByAppendingPathComponent:name.lastPathComponent],
                weights[name][@"data"])) return NO;
    }
    return YES;
}
