// POSIX implementation (included from filemap.h)
#ifndef NT_FILEMAP_POSIX_INL
#define NT_FILEMAP_POSIX_INL

#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#ifdef __APPLE__
#include <sys/sysctl.h>
#include <mach/mach.h>
#else
#include <sys/sysinfo.h>
#endif

namespace nt {

inline bool map_file_read(const std::string& path, FileMap& out) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return false; }
    uint64_t size = (uint64_t)st.st_size;
    void* ptr = nullptr;
    if (size > 0) {
        ptr = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (ptr == MAP_FAILED) { close(fd); return false; }
    }
    close(fd);
    out.ptr = ptr;
    out.size = size;
    out.handle = nullptr;
    return true;
}

inline void unmap_file(FileMap& m) {
    if (m.ptr) munmap(m.ptr, m.size);
    m.ptr = nullptr;
    m.handle = nullptr;
    m.size = 0;
}

inline uint64_t host_avail_ram() {
#ifdef __APPLE__
    vm_statistics64_data_t stats{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    mach_port_t host = mach_host_self();
    vm_size_t page = 0;
    host_page_size(host, &page);
    kern_return_t result = host_statistics64(host, HOST_VM_INFO64,
        reinterpret_cast<host_info64_t>(&stats), &count);
    mach_port_deallocate(mach_task_self(), host);
    return result == KERN_SUCCESS ? uint64_t(stats.free_count + stats.inactive_count) * page : 0;
#else
    struct sysinfo si;
    if (sysinfo(&si) == 0) {
        return (uint64_t)si.freeram * si.mem_unit + (uint64_t)si.bufferram * si.mem_unit;
    }
    return 0;
#endif
}

inline uint64_t host_total_ram() {
#ifdef __APPLE__
    uint64_t bytes = 0;
    size_t size = sizeof(bytes);
    return sysctlbyname("hw.memsize", &bytes, &size, nullptr, 0) == 0 ? bytes : 0;
#else
    struct sysinfo si;
    if (sysinfo(&si) == 0) {
        return (uint64_t)si.totalram * si.mem_unit;
    }
    return 0;
#endif
}

} // namespace nt

#endif
