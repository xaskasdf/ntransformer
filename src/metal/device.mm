#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include "core/device.h"
#include "core/device.h"
#include <cstdio>
#include <cstring>
#include <mach/mach_time.h>

// Defined in ops.mm
extern void metal_set_device(id<MTLDevice> device);
extern id<MTLDevice> metal_get_device();

namespace nt {

// ============================================================
// Metal event wrapper for timing
// Uses mach_absolute_time for elapsed_ms since Metal shared
// events don't provide built-in timing like CUDA events.
// ============================================================

struct MetalEvent {
    id<MTLSharedEvent> event;
    uint64_t           signal_value;
    uint64_t           timestamp_ns;  // captured at record time
};

static uint64_t mach_to_ns(uint64_t mach_time) {
    static mach_timebase_info_data_t info = {0, 0};
    if (info.denom == 0) mach_timebase_info(&info);
    return mach_time * info.numer / info.denom;
}

// Global event counter for shared event signaling
static uint64_t g_event_counter = 0;

// ============================================================
// CUDADevice singleton (Metal backend)
// ============================================================

CUDADevice& CUDADevice::instance() {
    static CUDADevice dev;
    return dev;
}

CUDADevice::~CUDADevice() {
    if (initialized_) {
        // ARC handles releasing Metal objects
        for (int i = 0; i < STREAM_COUNT; i++) {
            CFRelease(streams_[i]);
            streams_[i] = nullptr;
        }
    }
}

bool CUDADevice::init(int device_id) {
    if (initialized_) return true;
    if (device_id != 0) return false;

    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device || !device.hasUnifiedMemory) {
        fprintf(stderr, "No Metal device found\n");
        return false;
    }

    // Share device with ops.mm for buffer allocation
    metal_set_device(device);

    // Populate GPU info
    info_.device_id = 0;
    strncpy(info_.name, [[device name] UTF8String], sizeof(info_.name) - 1);
    info_.name[sizeof(info_.name) - 1] = '\0';
    info_.total_vram = [device recommendedMaxWorkingSetSize];
    info_.free_vram = info_.total_vram;  // approximation at init time
    info_.sm_count = 0;  // not directly queryable on Metal
    info_.compute_capability_major = 0;
    info_.compute_capability_minor = 0;
    info_.max_threads_per_block = (int)[device maxThreadsPerThreadgroup].width;
    info_.warp_size = 32;  // Apple GPU SIMD width
    info_.shared_mem_per_block = 32 * 1024;  // 32KB threadgroup memory
    info_.pcie_gen = 0;
    info_.pcie_width = 0;

    // Create command queues (one per stream)
    for (int i = 0; i < STREAM_COUNT; i++) {
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!queue) {
            fprintf(stderr, "Failed to create Metal command queue %d\n", i);
            return false;
        }
        // Store as void* — retain across the opaque void* interface
        streams_[i] = (void*)CFBridgingRetain(queue);
    }

    initialized_ = true;
    return true;
}

void CUDADevice::synchronize() {
    // Submit and wait on all queues
    for (int i = 0; i < STREAM_COUNT; i++) {
        synchronize_stream(static_cast<StreamType>(i));
    }
}

void CUDADevice::synchronize_stream(StreamType st) {
    @autoreleasepool {
        // Flush any active batch before synchronizing
        end_batch(st);

        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)streams_[st];
        id<MTLCommandBuffer> cmdbuf = [queue commandBuffer];
        [cmdbuf commit];
        [cmdbuf waitUntilCompleted];
    }
}

void* CUDADevice::create_event() {
    id<MTLDevice> device = metal_get_device();
    id<MTLSharedEvent> event = [device newSharedEvent];
    if (!event) {
        fprintf(stderr, "Failed to create Metal shared event\n");
        abort();
    }

    MetalEvent* me = new MetalEvent();
    me->event = event;
    me->signal_value = 0;
    me->timestamp_ns = 0;
    return static_cast<void*>(me);
}

void CUDADevice::destroy_event(void* event) {
    MetalEvent* me = static_cast<MetalEvent*>(event);
    delete me;
}

void CUDADevice::record_event(void* event, StreamType st) {
    @autoreleasepool {
        // Flush any active batch so the event records after all dispatches
        end_batch(st);

        MetalEvent* me = static_cast<MetalEvent*>(event);
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)streams_[st];

        me->signal_value = ++g_event_counter;
        me->timestamp_ns = mach_to_ns(mach_absolute_time());

        id<MTLCommandBuffer> cmdbuf = [queue commandBuffer];
        [cmdbuf encodeSignalEvent:me->event value:me->signal_value];
        [cmdbuf commit];
    }
}

void CUDADevice::wait_event(StreamType st, void* event) {
    @autoreleasepool {
        // Flush any active batch before encoding wait
        end_batch(st);

        MetalEvent* me = static_cast<MetalEvent*>(event);
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)streams_[st];

        id<MTLCommandBuffer> cmdbuf = [queue commandBuffer];
        [cmdbuf encodeWaitForEvent:me->event value:me->signal_value];
        [cmdbuf commit];
    }
}

void CUDADevice::wait_event_host(void* event) {
    MetalEvent* me = static_cast<MetalEvent*>(event);
    while ([me->event signaledValue] < me->signal_value) {
        // Spin until GPU signals the event
    }
}

float CUDADevice::elapsed_ms(void* start, void* end) {
    MetalEvent* ms = static_cast<MetalEvent*>(start);
    MetalEvent* me = static_cast<MetalEvent*>(end);

    // Wait for end event to complete
    while ([me->event signaledValue] < me->signal_value) {
        // Spin — in practice events complete quickly
    }

    uint64_t dt = me->timestamp_ns - ms->timestamp_ns;
    return static_cast<float>(dt) / 1e6f;
}

size_t CUDADevice::free_vram() const {
    id<MTLDevice> device = metal_get_device();
    // On UMA, "free VRAM" = recommended budget minus current usage
    size_t budget = [device recommendedMaxWorkingSetSize];
    size_t used = [device currentAllocatedSize];
    return (budget > used) ? (budget - used) : 0;
}

size_t CUDADevice::total_vram() const {
    return info_.total_vram;
}

void CUDADevice::print_info() const {
    fprintf(stderr, "=== GPU Info ===\n");
    fprintf(stderr, "Device: %s\n", info_.name);
    fprintf(stderr, "Unified Memory Budget: %.1f GB (%.1f GB free)\n",
        info_.total_vram / (1024.0 * 1024 * 1024),
        free_vram() / (1024.0 * 1024 * 1024));
    fprintf(stderr, "Max threads/threadgroup: %d, SIMD width: %d\n",
        info_.max_threads_per_block, info_.warp_size);
    fprintf(stderr, "Threadgroup mem: %zu KB\n", info_.shared_mem_per_block / 1024);
}

// Shared memory still requires GPU completion before CPU access.
void CUDADevice::memcpy_h2d_async(void* dst, const void* src, size_t size, StreamType st) {
    synchronize();
    memcpy(dst, src, size);
}

void CUDADevice::memcpy_d2h_async(void* dst, const void* src, size_t size, StreamType st) {
    synchronize();
    memcpy(dst, src, size);
}

// ============================================================
// Command buffer batching
// Batch multiple kernel dispatches into a single command buffer
// to eliminate per-dispatch cmdbuf creation/commit overhead.
// ============================================================

} // namespace nt

// Per-stream batch state (file-scope, accessed from begin/end_batch and kernels.mm)
static id<MTLCommandBuffer> g_batch_cmdbuf[nt::STREAM_COUNT] = {};
static id<MTLComputeCommandEncoder> g_batch_encoder[nt::STREAM_COUNT] = {};

namespace nt {

void CUDADevice::begin_batch(StreamType st) {
    @autoreleasepool {
        if (g_batch_encoder[st]) return;  // already batching

        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)streams_[st];
        g_batch_cmdbuf[st] = [queue commandBuffer];
        g_batch_encoder[st] = [g_batch_cmdbuf[st] computeCommandEncoder];
    }
}

void CUDADevice::end_batch(StreamType st) {
    if (!g_batch_encoder[st]) return;

    [g_batch_encoder[st] endEncoding];
    [g_batch_cmdbuf[st] addCompletedHandler:^(id<MTLCommandBuffer> completed) {
        if (completed.status == MTLCommandBufferStatusError) {
            fprintf(stderr, "Metal command failed: %s\n", completed.error.description.UTF8String);
            abort();
        }
    }];
    [g_batch_cmdbuf[st] commit];
    g_batch_encoder[st] = nil;
    g_batch_cmdbuf[st] = nil;
}

} // namespace nt

// C-linkage helper for kernels.mm to access batch state
id<MTLComputeCommandEncoder> metal_get_batch_encoder(void* queue_ptr) {
    auto& dev = nt::CUDADevice::instance();
    for (int i = 0; i < nt::STREAM_COUNT; i++) {
        if (dev.stream(static_cast<nt::StreamType>(i)) == queue_ptr) {
            return g_batch_encoder[i];
        }
    }
    return nil;
}
