// Exercise actual bridge I/O with real IOSurfaces and deterministic failures.
// Include an isolated bridge copy so production has no fault-injection API.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#include <string.h>
#include <unistd.h>
#include <errno.h>

static int writes_until_failure = -1;
static ssize_t test_write(int fd, const void *data, size_t bytes) {
    if (writes_until_failure == 0) { errno = ENOSPC; return -1; }
    if (writes_until_failure > 0) --writes_until_failure;
    return write(fd, data, bytes);
}

static bool fail_lock, fail_unlock, missing_base;
static int locks, unlocks, accesses;
static IOSurfaceLockOptions lock_options, unlock_options;
static kern_return_t test_lock(IOSurfaceRef surface, IOSurfaceLockOptions options, uint32_t *seed) {
    ++locks;
    lock_options = options;
    return fail_lock ? KERN_FAILURE : IOSurfaceLock(surface, options, seed);
}
static kern_return_t test_unlock(IOSurfaceRef surface, IOSurfaceLockOptions options, uint32_t *seed) {
    ++unlocks;
    unlock_options = options;
    kern_return_t result = IOSurfaceUnlock(surface, options, seed);
    return fail_unlock ? KERN_FAILURE : result;
}
static void *test_base(IOSurfaceRef surface) {
    ++accesses;
    return missing_base ? NULL : IOSurfaceGetBaseAddress(surface);
}
#define IOSurfaceLock test_lock
#define IOSurfaceUnlock test_unlock
#define IOSurfaceGetBaseAddress test_base
#define write test_write
#include "../src/ane/vendor/ane_bridge.m"
#undef IOSurfaceLock
#undef IOSurfaceUnlock
#undef IOSurfaceGetBaseAddress
#undef write

#define CHECK(condition) do { if (!(condition)) { \
    fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #condition); return 1; } } while (0)

static bool transfer(ANEKernelHandle *kernel, bool read, int index, void *data, size_t bytes) {
    return read ? ane_bridge_read_output(kernel, index, data, bytes)
                : ane_bridge_write_input(kernel, index, data, bytes);
}

static int check_files(const char *executable) {
    NSFileManager *fm = [NSFileManager defaultManager];
    NSString *root = [NSTemporaryDirectory() stringByAppendingPathComponent:
        [@"nt-ane-files-test-" stringByAppendingString:NSUUID.UUID.UUIDString]];
    CHECK([fm createDirectoryAtPath:root withIntermediateDirectories:NO attributes:nil error:nil]);
    NSData *mil = [@"test MIL" dataUsingEncoding:NSUTF8StringEncoding];
    NSDictionary *weights = @{@"@model_path/weights/wg.bin": @{@"data": mil}};
    NSString *path = [root stringByAppendingPathComponent:@"AB_CD"];
    CHECK(!ane_acquire_files(root, nil));
    CHECK(!ane_acquire_files(root, @42));
    CHECK(!ane_acquire_files(root, @"../outside"));
    CHECK(!ane_acquire_files(root, @""));
    CHECK(!ane_weight_name_valid(@"@model_path/weights/../outside"));
    CHECK(!ane_weight_name_valid(@"@model_path/weights/."));
    CHECK(!ane_weight_name_valid(@"@model_path/weights/a/b"));
    CHECK(!ane_weight_name_valid(@"@model_path/weights/"));
    @autoreleasepool {
        NTANETemporaryFiles *first = ane_acquire_files(root, @"AB_CD");
        CHECK(first && first.owned && ane_prepare_files(first, mil, weights));
        @autoreleasepool {
            NTANETemporaryFiles *second = ane_acquire_files(root, @"AB_CD");
            CHECK(second == first && ane_prepare_files(second, mil, weights));
            CHECK(!ane_prepare_files(second, [NSData data], weights));
        }
        CHECK([[NSData dataWithContentsOfFile:[path stringByAppendingPathComponent:@"model.mil"]] isEqual:mil]);
        // The real compiler removes these inputs after consuming them on M3.
        CHECK([fm removeItemAtPath:path error:nil]);
        CHECK(ane_prepare_files(first, mil, weights));
        NSTask *task = [NSTask new];
        task.executableURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:executable]];
        task.arguments = @[@"--acquire-files", root, @"AB_CD"];
        CHECK([task launchAndReturnError:nil]);
        [task waitUntilExit];
        CHECK(task.terminationStatus == 1); // Another process must not mutate live inputs.
    }
    CHECK(![fm fileExistsAtPath:path]);
    @autoreleasepool {
        NSTask *task = [NSTask new];
        task.executableURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:executable]];
        task.arguments = @[@"--acquire-files", root, @"AB_CD"];
        CHECK([task launchAndReturnError:nil]);
        [task waitUntilExit];
        CHECK(task.terminationStatus == 0); // Lock released and same identifier reusable.
    }
    // Pre-existing directories never reach a compiler that may remove them.
    CHECK([fm createDirectoryAtPath:path withIntermediateDirectories:NO attributes:nil error:nil]);
    CHECK([mil writeToFile:[path stringByAppendingPathComponent:@"model.mil"] atomically:YES]);
    CHECK(!ane_acquire_files(root, @"AB_CD"));
    CHECK([fm fileExistsAtPath:path]);
    CHECK([[NSData dataWithContentsOfFile:[path stringByAppendingPathComponent:@"model.mil"]] isEqual:mil]);
    // Refuse symlink directories and inputs without modifying their targets.
    NSString *linked = [root stringByAppendingPathComponent:@"EF"];
    CHECK(symlink(path.fileSystemRepresentation, linked.fileSystemRepresentation) == 0);
    CHECK(!ane_acquire_files(root, @"EF"));
    @autoreleasepool {
        NTANETemporaryFiles *lease = ane_acquire_files(root, @"AB2");
        CHECK(lease && ane_prepare_files(lease, mil, weights));
        NSString *weightPath = [lease.path stringByAppendingPathComponent:@"weights/wg.bin"];
        CHECK([fm removeItemAtPath:weightPath error:nil]);
        CHECK(symlink([path stringByAppendingPathComponent:@"model.mil"].fileSystemRepresentation,
            weightPath.fileSystemRepresentation) == 0);
        CHECK(!ane_prepare_files(lease, mil, weights));
    }
    CHECK([[NSData dataWithContentsOfFile:[path stringByAppendingPathComponent:@"model.mil"]] isEqual:mil]);
    // A non-directory weights entry must fail cleanly, not reach the compiler.
    @autoreleasepool {
        NTANETemporaryFiles *lease = ane_acquire_files(root, @"12");
        CHECK(lease);
        CHECK([mil writeToFile:[lease.path stringByAppendingPathComponent:@"weights"] atomically:YES]);
        CHECK(!ane_prepare_files(lease, mil, weights));
    }
    CHECK(![fm fileExistsAtPath:[root stringByAppendingPathComponent:@"12"]]);
    @autoreleasepool {
        NTANETemporaryFiles *lease = ane_acquire_files(root, @"34");
        CHECK(lease);
        NSData *large = [NSMutableData dataWithLength:70000];
        writes_until_failure = 1; // First chunk written, then simulated full disk.
        CHECK(!ane_prepare_files(lease, large, @{}));
        writes_until_failure = -1;
        CHECK(![fm fileExistsAtPath:[lease.path stringByAppendingPathComponent:@"model.mil"]]);
        CHECK(ane_prepare_files(lease, large, @{}));
    }
    CHECK(![fm fileExistsAtPath:[root stringByAppendingPathComponent:@"34"]]);
    // Do not remove a replacement directory that no longer matches our inode.
    NSString *replacement = [root stringByAppendingPathComponent:@"56"];
    NSString *moved = [root stringByAppendingPathComponent:@"moved"];
    @autoreleasepool {
        NTANETemporaryFiles *lease = ane_acquire_files(root, @"56");
        CHECK(lease);
        CHECK([fm moveItemAtPath:replacement toPath:moved error:nil]);
        CHECK([fm createDirectoryAtPath:replacement withIntermediateDirectories:NO attributes:nil error:nil]);
        CHECK(!ane_prepare_files(lease, mil, weights));
    }
    CHECK([fm fileExistsAtPath:replacement] && [fm fileExistsAtPath:moved]);
    CHECK([fm removeItemAtPath:root error:nil]); // Only this test's UUID directory.
    puts("PASS: temporary input ownership, sharing, process locks, conflicts and symlinks");
    return 0;
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        if (argc == 4 && strcmp(argv[1], "--acquire-files") == 0) {
            NTANETemporaryFiles *lease = ane_acquire_files([NSString stringWithUTF8String:argv[2]],
                [NSString stringWithUTF8String:argv[3]]);
            return lease ? 0 : 1;
        }
        CHECK(check_files(argv[0]) == 0);
        size_t size = 16;
        IOSurfaceRef surface = create_surface(size);
        CHECK(surface);
        ANEKernelHandle kernel = {0};
        kernel.nInputs = kernel.nOutputs = 1;
        kernel.inputBytes = kernel.outputBytes = &size;
        kernel.ioInputs = kernel.ioOutputs = &surface;
        uint8_t data[16], expected[16];
        memset(expected, 0x53, sizeof(expected));

        for (int direction = 0; direction < 2; ++direction) {
            bool read = direction != 0;
            IOSurfaceLockOptions options = read ? kIOSurfaceLockReadOnly : 0;
            for (int failure = 0; failure < 4; ++failure) {
                CHECK(IOSurfaceLock(surface, 0, NULL) == kIOSurfaceSuccess);
                memset(IOSurfaceGetBaseAddress(surface), 0x53, sizeof(data));
                CHECK(IOSurfaceUnlock(surface, 0, NULL) == kIOSurfaceSuccess);
                memset(data, 0x28, sizeof(data));
                locks = unlocks = accesses = 0;
                fail_lock = failure == 1;
                missing_base = failure == 2;
                fail_unlock = failure == 3;
                CHECK(transfer(&kernel, read, 0, data, sizeof(data)) == (failure == 0));
                CHECK(locks == 1 && lock_options == options);
                CHECK(unlocks == (fail_lock ? 0 : 1));
                CHECK(accesses == (fail_lock ? 0 : 1));
                if (!fail_lock) CHECK(unlock_options == options);
                // Failed lock/base lookup must not touch either side of the copy.
                // Unlock failure is reported even though the copy already happened.
                CHECK(IOSurfaceLock(surface, 0, NULL) == kIOSurfaceSuccess);
                const uint8_t *stored = IOSurfaceGetBaseAddress(surface);
                bool copied = failure == 0 || failure == 3;
                for (int i = 0; i < 16; ++i) {
                    CHECK(data[i] == (read && copied ? 0x53 : 0x28));
                    CHECK(stored[i] == (!read && copied ? 0x28 : 0x53));
                }
                CHECK(IOSurfaceUnlock(surface, 0, NULL) == kIOSurfaceSuccess);
            }
            fail_lock = fail_unlock = missing_base = false;
            locks = unlocks = accesses = 0;
            CHECK(!transfer(NULL, read, 0, data, sizeof(data)));
            CHECK(!transfer(&kernel, read, -1, data, sizeof(data)));
            CHECK(!transfer(&kernel, read, 1, data, sizeof(data)));
            CHECK(!transfer(&kernel, read, 0, NULL, sizeof(data)));
            CHECK(!transfer(&kernel, read, 0, data, sizeof(data) + 1));
            // Corrupt size metadata must not allow a copy beyond the surface.
            size = IOSurfaceGetAllocSize(surface) + 1;
            CHECK(!transfer(&kernel, read, 0, data, size));
            size = 16;
            IOSurfaceRef saved = surface;
            surface = NULL;
            CHECK(!transfer(&kernel, read, 0, data, 16));
            surface = saved;
            kernel.inputBytes = kernel.outputBytes = NULL;
            CHECK(!transfer(&kernel, read, 0, data, 16));
            kernel.inputBytes = kernel.outputBytes = &size;
            kernel.ioInputs = kernel.ioOutputs = NULL;
            CHECK(!transfer(&kernel, read, 0, data, 16));
            kernel.ioInputs = kernel.ioOutputs = &surface;
            CHECK(locks == 0 && unlocks == 0 && accesses == 0);
        }
        // Recover from all injected failures using the same live surface.
        CHECK(ane_bridge_write_input(&kernel, 0, expected, sizeof(expected)));
        CHECK(ane_bridge_read_output(&kernel, 0, data, sizeof(data)));
        CHECK(memcmp(data, expected, sizeof(data)) == 0);
        CHECK(!ane_bridge_eval(NULL));
        CHECK(!ane_bridge_eval(&kernel));
        kernel.model = [NSObject new];
        CHECK(!ane_bridge_eval(&kernel)); // Missing request: must not message model.
        CFRelease(surface);
        puts("PASS: bridge IOSurface bounds, lock/base/unlock failures and recovery");
        return 0;
    }
}
