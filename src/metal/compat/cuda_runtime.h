#pragma once
// Host-only adapter for the shared Llama streamer. This is not a CUDA runtime.
#include "core/device.h"
#include <cstring>
using cudaError_t = int;
using cudaStream_t = void*;
using cudaEvent_t = void*;
constexpr int cudaSuccess = 0, cudaErrorMemoryAllocation = 1;
constexpr unsigned cudaEventDisableTiming = 2, cudaHostRegisterReadOnly = 8;
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };
inline const char* cudaGetErrorString(int code) { return code ? "Metal operation unavailable or allocation failed" : "success"; }
inline int cudaMemGetInfo(size_t* available, size_t* total) {
    auto& dev = nt::CUDADevice::instance();
    *available = dev.free_vram(); *total = dev.total_vram(); return 0;
}
template<class T> int cudaMalloc(T** p, size_t n) { *p = static_cast<T*>(nt_cuda_malloc(n)); return *p ? 0 : 1; }
template<class T> int cudaMallocHost(T** p, size_t n) { *p = static_cast<T*>(nt_cuda_malloc_host(n)); return *p ? 0 : 1; }
inline int cudaFree(void* p) { nt::CUDADevice::instance().synchronize(); nt_cuda_free(p); return 0; }
inline int cudaFreeHost(void* p) { nt::CUDADevice::instance().synchronize(); nt_cuda_free_host(p); return 0; }
// Staging copies are used instead of pretending arbitrary mmap ranges are Metal buffers.
inline int cudaHostRegister(void*, size_t, unsigned) { return 1; }
inline int cudaHostUnregister(void*) { return 0; }
inline int cudaEventCreateWithFlags(void** event, unsigned) { *event = nt::CUDADevice::instance().create_event(); return 0; }
inline int cudaEventDestroy(void* event) { nt::CUDADevice::instance().destroy_event(event); return 0; }
inline int cudaGetDeviceCount(int* n) { *n = 1; return 0; }
inline int cudaDeviceCanAccessPeer(int* capable, int, int) { *capable = 0; return 0; }
inline int cudaStreamSynchronize(void*) { nt::CUDADevice::instance().synchronize(); return 0; }
inline int cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind, void*) {
    nt::CUDADevice::instance().synchronize(); std::memcpy(dst, src, n); return 0;
}
