#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include "core/types.h"
#include "core/device.h"
#include <map>
#include <vector>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <mach/vm_page_size.h>

// ============================================================
// Metal buffer registry
// Maps void* pointers (from MTLBuffer.contents) back to their
// MTLBuffer objects. Required because the public API uses raw
// pointers but Metal compute encoders need id<MTLBuffer> + offset.
// ============================================================

struct BufferEntry {
    id<MTLBuffer> buffer;
    size_t size;
};

static std::map<uintptr_t, BufferEntry> g_buffer_registry;
static std::mutex g_registry_mutex;

// Shared Metal device — initialized by CUDADevice::init(), accessed here
static id<MTLDevice> g_metal_device = nil;

void metal_set_device(id<MTLDevice> device) {
    g_metal_device = device;
}

id<MTLDevice> metal_get_device() {
    return g_metal_device;
}

// Find the MTLBuffer containing a given pointer and compute byte offset
std::pair<id<MTLBuffer>, size_t> metal_find_buffer(const void* ptr) {
    @autoreleasepool {
        if (!ptr) return {nil, 0};

        uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
        std::lock_guard<std::mutex> lock(g_registry_mutex);

        // upper_bound gives first entry with base > addr
        // The containing buffer is the one before that
        auto it = g_buffer_registry.upper_bound(addr);
        if (it == g_buffer_registry.begin()) {
            fprintf(stderr, "Metal: buffer not found for ptr %p\n", ptr);
            abort();
        }
        --it;

        uintptr_t base = it->first;
        const BufferEntry& entry = it->second;

        NT_CHECK(addr >= base && addr < base + entry.size,
                 "Metal: pointer outside buffer bounds");

        size_t offset = addr - base;
        return {entry.buffer, offset};
    }
}

// ============================================================
// C-linkage GPU memory operations (Metal/UMA backend)
// ============================================================

extern "C" {

void* nt_cuda_malloc(size_t size) {
    @autoreleasepool {
        if (!g_metal_device) {
            fprintf(stderr, "Metal device not initialized (call CUDADevice::init() first)\n");
            return nullptr;
        }

        // Shared storage mode: CPU and GPU share same physical memory (UMA)
        id<MTLBuffer> buffer = [g_metal_device newBufferWithLength:size
                                                          options:MTLResourceStorageModeShared];
        if (!buffer) {
            fprintf(stderr, "Metal newBufferWithLength(%zu) failed\n", size);
            return nullptr;
        }

        void* ptr = [buffer contents];
        uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);

        {
            std::lock_guard<std::mutex> lock(g_registry_mutex);
            g_buffer_registry[addr] = {buffer, size};
        }

        return ptr;
    }
}

void nt_cuda_free(void* ptr) {
    @autoreleasepool {
        if (!ptr) return;
        nt::CUDADevice::instance().synchronize();

        uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
        std::lock_guard<std::mutex> lock(g_registry_mutex);

        auto it = g_buffer_registry.find(addr);
        if (it != g_buffer_registry.end()) {
            // ARC will release the MTLBuffer when removed from map
            g_buffer_registry.erase(it);
        }
    }
}

// UMA: CPU and GPU share memory, so memcpy is sufficient
void nt_cuda_memcpy_h2d(void* dst, const void* src, size_t size) {
    @autoreleasepool {
        nt::CUDADevice::instance().synchronize();
        memcpy(dst, src, size);
    }
}

void nt_cuda_memcpy_d2h(void* dst, const void* src, size_t size) {
    @autoreleasepool {
        nt::CUDADevice::instance().synchronize();
        memcpy(dst, src, size);
    }
}

void nt_cuda_memcpy_d2d(void* dst, const void* src, size_t size) {
    @autoreleasepool {
        nt::CUDADevice::instance().synchronize();
        memcpy(dst, src, size);
    }
}

void nt_cuda_memset(void* ptr, int value, size_t size) {
    @autoreleasepool {
        nt::CUDADevice::instance().synchronize();
        memset(ptr, value, size);
    }
}

// UMA: no distinction between "host" and "device" memory
void* nt_cuda_malloc_host(size_t size) {
    @autoreleasepool {
        return malloc(size);
    }
}

void nt_cuda_free_host(void* ptr) {
    @autoreleasepool {
        free(ptr);
    }
}

} // extern "C"
