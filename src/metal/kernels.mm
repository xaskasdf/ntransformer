#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include "cuda/kernels.h"
#include "core/device.h"
#include <unordered_map>
#include <string>
#include <cstdio>

#include "shaders.h"

// Defined in ops.mm
extern id<MTLDevice> metal_get_device();
extern std::pair<id<MTLBuffer>, size_t> metal_find_buffer(const void* ptr);

// Defined in device.mm — batch encoder access
extern id<MTLComputeCommandEncoder> metal_get_batch_encoder(void* queue_ptr);

// Helper: get encoder for a stream, using batch encoder if available.
// Returns (encoder, owns_cmdbuf). If owns_cmdbuf is true, caller must
// call [encoder endEncoding] + [cmdbuf commit] when done.
struct EncoderRef {
    id<MTLComputeCommandEncoder> encoder;
    id<MTLCommandBuffer> cmdbuf;   // nil if using batch encoder
    bool owned;                     // true if caller must end+commit
};

static inline EncoderRef get_encoder(void* stream) {
    @autoreleasepool {
        auto& device = nt::CUDADevice::instance();
        if (stream == device.stream(nt::STREAM_COMPUTE)) device.begin_batch(nt::STREAM_COMPUTE);
        id<MTLComputeCommandEncoder> batch = metal_get_batch_encoder(stream);
        if (batch) {
            return {batch, nil, false};
        }
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)stream;
        id<MTLCommandBuffer> cmdbuf = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [cmdbuf computeCommandEncoder];
        return {encoder, cmdbuf, true};
    }
}

static inline void finish_encoder(const EncoderRef& ref) {
    if (ref.owned) {
        [ref.encoder endEncoding];
        [ref.cmdbuf commit];
    }
}

// ============================================================
// Pipeline cache: compile MSL once, cache pipeline states
// ============================================================

static id<MTLLibrary> g_library = nil;
static std::unordered_map<std::string, id<MTLComputePipelineState>> g_pipeline_cache;

static id<MTLComputePipelineState> get_pipeline(const char* function_name) {
    auto it = g_pipeline_cache.find(function_name);
    if (it != g_pipeline_cache.end()) return it->second;

    id<MTLDevice> device = metal_get_device();

    // First call: compile all shaders
    if (!g_library) {
        NSError* error = nil;
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion3_0;
        opts.mathMode = MTLMathModeFast;

        NSString* src = @(kMetalShaderSource);
        g_library = [device newLibraryWithSource:src options:opts error:&error];

        if (!g_library) {
            fprintf(stderr, "Metal shader compilation failed: %s\n",
                    [[error localizedDescription] UTF8String]);
            abort();
        }
    }

    NSString* name = @(function_name);
    id<MTLFunction> fn = [g_library newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "Metal function '%s' not found in library\n", function_name);
        abort();
    }

    NSError* error = nil;
    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&error];
    if (!pso) {
        fprintf(stderr, "Metal pipeline creation failed for '%s': %s\n",
                function_name, [[error localizedDescription] UTF8String]);
        abort();
    }

    g_pipeline_cache[function_name] = pso;
    return pso;
}

// GEMV pipeline with function constants for smem specialization.
// 3 variants per kernel with full dead-code elimination:
//   (use_smem=false)             → no smem, device memory reads
//   (use_smem=true, half=false)  → float smem (in_features ≤ 7936)
//   (use_smem=true, half=true)   → half smem  (in_features ≤ 15872)
static id<MTLComputePipelineState> get_gemv_pipeline(
    const char* function_name, bool use_smem, bool smem_half
) {
    char suffix = use_smem ? (smem_half ? 'h' : 'f') : 'n';
    std::string key = std::string(function_name) + '_' + suffix;
    auto it = g_pipeline_cache.find(key);
    if (it != g_pipeline_cache.end()) return it->second;

    id<MTLDevice> device = metal_get_device();

    if (!g_library) {
        get_pipeline("add_kernel");  // triggers library compilation
    }

    MTLFunctionConstantValues* constants = [[MTLFunctionConstantValues alloc] init];
    [constants setConstantValue:&use_smem  type:MTLDataTypeBool atIndex:0];
    [constants setConstantValue:&smem_half type:MTLDataTypeBool atIndex:1];

    NSError* error = nil;
    NSString* name = @(function_name);
    id<MTLFunction> fn = [g_library newFunctionWithName:name constantValues:constants error:&error];
    if (!fn) {
        fprintf(stderr, "Metal function '%s' not found (with constants): %s\n",
                function_name, error ? [[error localizedDescription] UTF8String] : "unknown");
        abort();
    }

    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&error];
    if (!pso) {
        fprintf(stderr, "Metal pipeline creation failed for '%s': %s\n",
                function_name, [[error localizedDescription] UTF8String]);
        abort();
    }

    g_pipeline_cache[key] = pso;
    return pso;
}

// ============================================================
// Dispatch helpers
// ============================================================

// Maximum threadgroup memory on Apple Silicon: 32KB
static constexpr size_t MAX_THREADGROUP_MEM = 32 * 1024;

// GEMV: 4 simdgroups × 2 rows = 8 rows per threadgroup = 128 threads
// Threadgroup memory disabled — smem bank conflicts (all lanes access stride-32
// addresses, mapping to the same bank) cause 32-way serialization.
// On Apple Silicon UMA, L1/L2 cache for x-vector is faster.
static constexpr int GEMV_WARPS = 4;
static constexpr int GEMV_THREADS = GEMV_WARPS * 32;  // 128
static constexpr int GEMV_NROWS = 2;  // rows per simdgroup (must match shader)
static constexpr int GEMV_ROWS_PER_TG = GEMV_WARPS * GEMV_NROWS;  // 8

namespace nt {
namespace cuda {

// ============================================================
// Element-wise operations
// ============================================================

void launch_add(float* out, const float* a, const float* b, int size, void* stream) {
    @autoreleasepool {
        auto ref = get_encoder(stream);

        auto [buf_out, off_out] = metal_find_buffer(out);
        auto [buf_a, off_a] = metal_find_buffer(a);
        auto [buf_b, off_b] = metal_find_buffer(b);

        auto pso = get_pipeline("add_kernel");
        [ref.encoder setComputePipelineState:pso];
        [ref.encoder setBuffer:buf_out offset:off_out atIndex:0];
        [ref.encoder setBuffer:buf_a offset:off_a atIndex:1];
        [ref.encoder setBuffer:buf_b offset:off_b atIndex:2];
        [ref.encoder setBytes:&size length:sizeof(int) atIndex:3];

        NSUInteger tw = MIN(256, (NSUInteger)size);
        [ref.encoder dispatchThreads:MTLSizeMake(size, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(tw, 1, 1)];
        finish_encoder(ref);
    }
}

void launch_add_inplace(float* a, const float* b, int size, void* stream) {
    @autoreleasepool {
        auto ref = get_encoder(stream);

        auto [buf_a, off_a] = metal_find_buffer(a);
        auto [buf_b, off_b] = metal_find_buffer(b);

        auto pso = get_pipeline("add_inplace_kernel");
        [ref.encoder setComputePipelineState:pso];
        [ref.encoder setBuffer:buf_a offset:off_a atIndex:0];
        [ref.encoder setBuffer:buf_b offset:off_b atIndex:1];
        [ref.encoder setBytes:&size length:sizeof(int) atIndex:2];

        NSUInteger tw = MIN(256, (NSUInteger)size);
        [ref.encoder dispatchThreads:MTLSizeMake(size, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(tw, 1, 1)];
        finish_encoder(ref);
    }
}

void launch_copy(float* dst, const float* src, int size, void* stream) {
    @autoreleasepool {
        auto ref = get_encoder(stream);

        auto [buf_dst, off_dst] = metal_find_buffer(dst);
        auto [buf_src, off_src] = metal_find_buffer(src);

        auto pso = get_pipeline("copy_kernel");
        [ref.encoder setComputePipelineState:pso];
        [ref.encoder setBuffer:buf_dst offset:off_dst atIndex:0];
        [ref.encoder setBuffer:buf_src offset:off_src atIndex:1];
        [ref.encoder setBytes:&size length:sizeof(int) atIndex:2];

        NSUInteger tw = MIN(256, (NSUInteger)size);
        [ref.encoder dispatchThreads:MTLSizeMake(size, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(tw, 1, 1)];
        finish_encoder(ref);
    }
}

void launch_cosine_similarity(float* result, const float* a, const float* b, int size, void* stream) {
    @autoreleasepool {
        auto ref = get_encoder(stream);

        auto [buf_r, off_r] = metal_find_buffer(result);
        auto [buf_a, off_a] = metal_find_buffer(a);
        auto [buf_b, off_b] = metal_find_buffer(b);

        auto pso = get_pipeline("cosine_similarity_kernel");
        [ref.encoder setComputePipelineState:pso];
        [ref.encoder setBuffer:buf_r offset:off_r atIndex:0];
        [ref.encoder setBuffer:buf_a offset:off_a atIndex:1];
        [ref.encoder setBuffer:buf_b offset:off_b atIndex:2];
        [ref.encoder setBytes:&size length:sizeof(int) atIndex:3];

        [ref.encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        finish_encoder(ref);
    }
}

// ============================================================
// Activation / bias
// ============================================================

void launch_silu_mul(float* output, const float* gate, const float* up, int size, void* stream) {
    @autoreleasepool {
        auto ref = get_encoder(stream);

        auto [buf_o, off_o] = metal_find_buffer(output);
        auto [buf_g, off_g] = metal_find_buffer(gate);
        auto [buf_u, off_u] = metal_find_buffer(up);

        auto pso = get_pipeline("silu_elementwise_mul_kernel");
        [ref.encoder setComputePipelineState:pso];
        [ref.encoder setBuffer:buf_o offset:off_o atIndex:0];
        [ref.encoder setBuffer:buf_g offset:off_g atIndex:1];
        [ref.encoder setBuffer:buf_u offset:off_u atIndex:2];
        [ref.encoder setBytes:&size length:sizeof(int) atIndex:3];

        NSUInteger tw = MIN(256, (NSUInteger)size);
        [ref.encoder dispatchThreads:MTLSizeMake(size, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(tw, 1, 1)];
        finish_encoder(ref);
    }
}

void launch_add_bias(float* y, const float* bias, int size, void* stream) {
    @autoreleasepool {
        auto ref = get_encoder(stream);

        auto [buf_y, off_y] = metal_find_buffer(y);
        auto [buf_b, off_b] = metal_find_buffer(bias);

        auto pso = get_pipeline("add_bias_kernel");
        [ref.encoder setComputePipelineState:pso];
        [ref.encoder setBuffer:buf_y offset:off_y atIndex:0];
        [ref.encoder setBuffer:buf_b offset:off_b atIndex:1];
        [ref.encoder setBytes:&size length:sizeof(int) atIndex:2];

        NSUInteger tw = MIN(256, (NSUInteger)size);
        [ref.encoder dispatchThreads:MTLSizeMake(size, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(tw, 1, 1)];
        finish_encoder(ref);
    }
}

// ============================================================
// RMSNorm
// ============================================================

void launch_rmsnorm(
    float* output, const float* input, const float* weight,
    int batch_size, int hidden_size, float eps, void* stream
) {
    @autoreleasepool {
        auto ref = get_encoder(stream);

        auto [buf_o, off_o] = metal_find_buffer(output);
        auto [buf_i, off_i] = metal_find_buffer(input);
        auto [buf_w, off_w] = metal_find_buffer(weight);

        auto pso = get_pipeline("rmsnorm_kernel");
        [ref.encoder setComputePipelineState:pso];
        [ref.encoder setBuffer:buf_o offset:off_o atIndex:0];
        [ref.encoder setBuffer:buf_i offset:off_i atIndex:1];
        [ref.encoder setBuffer:buf_w offset:off_w atIndex:2];
        [ref.encoder setBytes:&hidden_size length:sizeof(int) atIndex:3];
        [ref.encoder setBytes:&eps length:sizeof(float) atIndex:4];

        int tg_size = (hidden_size <= 1024) ? 256 : ((hidden_size <= 4096) ? 512 : 1024);
        [ref.encoder dispatchThreadgroups:MTLSizeMake(batch_size, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
        finish_encoder(ref);
    }
}

void launch_rmsnorm_f16(
    void* output, const float* input, const float* weight,
    int batch_size, int hidden_size, float eps, void* stream
) {
    @autoreleasepool {
        auto ref = get_encoder(stream);

        auto [buf_o, off_o] = metal_find_buffer(output);
        auto [buf_i, off_i] = metal_find_buffer(input);
        auto [buf_w, off_w] = metal_find_buffer(weight);

        auto pso = get_pipeline("rmsnorm_f16_kernel");
        [ref.encoder setComputePipelineState:pso];
        [ref.encoder setBuffer:buf_o offset:off_o atIndex:0];
        [ref.encoder setBuffer:buf_i offset:off_i atIndex:1];
        [ref.encoder setBuffer:buf_w offset:off_w atIndex:2];
        [ref.encoder setBytes:&hidden_size length:sizeof(int) atIndex:3];
        [ref.encoder setBytes:&eps length:sizeof(float) atIndex:4];

        int tg_size = (hidden_size <= 1024) ? 256 : ((hidden_size <= 4096) ? 512 : 1024);
        [ref.encoder dispatchThreadgroups:MTLSizeMake(batch_size, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
        finish_encoder(ref);
    }
}

// ============================================================
// RoPE
// ============================================================

void launch_rope(
    float* q, float* k, const int* positions,
    int batch_size, int seq_len, int n_heads, int n_kv_heads, int head_dim,
    float theta_base, float freq_scale, bool interleaved, void* stream
) {
    @autoreleasepool {
        (void)batch_size;  // assumed 1

        auto ref = get_encoder(stream);

        auto [buf_q, off_q] = metal_find_buffer(q);
        auto [buf_k, off_k] = metal_find_buffer(k);
        auto [buf_p, off_p] = metal_find_buffer(positions);

        const char* kernel_name = interleaved ? "rope_interleaved_kernel" : "rope_kernel";
        auto pso = get_pipeline(kernel_name);
        [ref.encoder setComputePipelineState:pso];
        [ref.encoder setBuffer:buf_q offset:off_q atIndex:0];
        [ref.encoder setBuffer:buf_k offset:off_k atIndex:1];
        [ref.encoder setBuffer:buf_p offset:off_p atIndex:2];
        [ref.encoder setBytes:&seq_len length:sizeof(int) atIndex:3];
        [ref.encoder setBytes:&n_heads length:sizeof(int) atIndex:4];
        [ref.encoder setBytes:&n_kv_heads length:sizeof(int) atIndex:5];
        [ref.encoder setBytes:&head_dim length:sizeof(int) atIndex:6];
        [ref.encoder setBytes:&theta_base length:sizeof(float) atIndex:7];
        [ref.encoder setBytes:&freq_scale length:sizeof(float) atIndex:8];

        int half_dim = head_dim / 2;
        int total = seq_len * (n_heads + n_kv_heads) * half_dim;
        NSUInteger tw = MIN(256, (NSUInteger)total);
        [ref.encoder dispatchThreads:MTLSizeMake(total, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(tw, 1, 1)];
        finish_encoder(ref);
    }
}

// ============================================================
// Softmax
// ============================================================

void launch_softmax(float* output, const float* input, int rows, int cols, void* stream) {
    @autoreleasepool {
        auto ref = get_encoder(stream);

        auto [buf_o, off_o] = metal_find_buffer(output);
        auto [buf_i, off_i] = metal_find_buffer(input);

        auto pso = get_pipeline("softmax_kernel");
        [ref.encoder setComputePipelineState:pso];
        [ref.encoder setBuffer:buf_o offset:off_o atIndex:0];
        [ref.encoder setBuffer:buf_i offset:off_i atIndex:1];
        [ref.encoder setBytes:&cols length:sizeof(int) atIndex:2];

        int tg_size = (cols <= 1024) ? 256 : ((cols <= 4096) ? 512 : 1024);
        [ref.encoder dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
        finish_encoder(ref);
    }
}

void launch_masked_softmax(
    float* output, const float* input, const bool* mask,
    int rows, int cols, void* stream
) {
    @autoreleasepool {
        auto ref = get_encoder(stream);

        auto [buf_o, off_o] = metal_find_buffer(output);
        auto [buf_i, off_i] = metal_find_buffer(input);

        auto pso = get_pipeline("masked_softmax_kernel");
        [ref.encoder setComputePipelineState:pso];
        [ref.encoder setBuffer:buf_o offset:off_o atIndex:0];
        [ref.encoder setBuffer:buf_i offset:off_i atIndex:1];

        int has_mask = 0;
        if (mask) {
            auto [buf_m, off_m] = metal_find_buffer(mask);
            [ref.encoder setBuffer:buf_m offset:off_m atIndex:2];
            has_mask = 1;
        } else {
            [ref.encoder setBuffer:buf_o offset:off_o atIndex:2];
        }
        [ref.encoder setBytes:&cols length:sizeof(int) atIndex:3];
        [ref.encoder setBytes:&has_mask length:sizeof(int) atIndex:4];

        int tg_size = (cols <= 1024) ? 256 : ((cols <= 4096) ? 512 : 1024);
        [ref.encoder dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
        finish_encoder(ref);
    }
}

// ============================================================
// GEMV — dispatch to dtype-specific Metal kernels
// ============================================================

static void dispatch_gemv(
    id<MTLComputeCommandEncoder> encoder,
    const char* kernel_name,
    id<MTLBuffer> buf_y, size_t off_y,
    id<MTLBuffer> buf_W, size_t off_W,
    id<MTLBuffer> buf_x, size_t off_x,
    int out_features, int in_features,
    int batch_size = 1
) {
    // Two-tier padded smem: stride-33 layout eliminates bank conflicts.
    // Tier 1 (float): full precision, in_features ≤ 7936 (padded ≤ 32KB)
    // Tier 2 (half):  in_features ≤ 15872 (half storage fits 32KB)
    // Fallback: no smem for larger dims (L1/L2 cache)
    size_t padded_count = (size_t)in_features + in_features / 32;
    size_t smem_float = padded_count * sizeof(float);
    size_t smem_half  = padded_count * sizeof(__fp16);
    bool use_smem = false;
    bool smem_is_half = false;
    size_t smem_size = 0;
    if (smem_float <= MAX_THREADGROUP_MEM) {
        use_smem = true; smem_is_half = false; smem_size = smem_float;
    } else if (smem_half <= MAX_THREADGROUP_MEM) {
        use_smem = true; smem_is_half = true;  smem_size = smem_half;
    }

    auto pso = get_gemv_pipeline(kernel_name, use_smem, smem_is_half);
    [encoder setComputePipelineState:pso];
    [encoder setBuffer:buf_y offset:off_y atIndex:0];
    [encoder setBuffer:buf_W offset:off_W atIndex:1];
    [encoder setBuffer:buf_x offset:off_x atIndex:2];
    [encoder setBytes:&out_features length:sizeof(int) atIndex:3];
    [encoder setBytes:&in_features length:sizeof(int) atIndex:4];
    [encoder setThreadgroupMemoryLength:smem_size atIndex:0];

    int grid_x = (out_features + GEMV_ROWS_PER_TG - 1) / GEMV_ROWS_PER_TG;
    [encoder dispatchThreadgroups:MTLSizeMake(grid_x, batch_size, 1)
            threadsPerThreadgroup:MTLSizeMake(GEMV_THREADS, 1, 1)];
}

void launch_gemv(
    float* y, const void* W, const float* x,
    int out_features, int in_features, DType weight_dtype, void* stream
) {
    @autoreleasepool {
        auto ref = get_encoder(stream);

        auto [buf_y, off_y] = metal_find_buffer(y);
        auto [buf_W, off_W] = metal_find_buffer(W);
        auto [buf_x, off_x] = metal_find_buffer(x);

        const char* kernel_name = nullptr;
        switch (weight_dtype) {
            case DType::Q4_0:   kernel_name = "gemv_q4_0_kernel"; break;
            case DType::Q8_0:   kernel_name = "gemv_q8_0_kernel"; break;
            case DType::Q4_K_M: kernel_name = "gemv_q4_k_kernel"; break;
            case DType::Q5_K:   kernel_name = "gemv_q5_k_kernel"; break;
            case DType::Q6_K:   kernel_name = "gemv_q6_k_kernel"; break;
            case DType::F16:    kernel_name = "gemv_f16_kernel";   break;
            case DType::F32:    kernel_name = "gemv_f32_kernel";   break;
            default:
                fprintf(stderr, "Unsupported dtype for Metal GEMV: %s\n", dtype_name(weight_dtype));
                finish_encoder(ref);
                std::abort();
        }

        dispatch_gemv(ref.encoder, kernel_name, buf_y, off_y, buf_W, off_W, buf_x, off_x,
                      out_features, in_features);

        finish_encoder(ref);
    }
}

void launch_gemv_add(
    float* y, const void* W, const float* x,
    int out_features, int in_features, DType weight_dtype, void* stream
) {
    @autoreleasepool {
        auto ref = get_encoder(stream);

        auto [buf_y, off_y] = metal_find_buffer(y);
        auto [buf_W, off_W] = metal_find_buffer(W);
        auto [buf_x, off_x] = metal_find_buffer(x);

        if (weight_dtype != DType::F16) {
            fprintf(stderr, "launch_gemv_add: only F16 supported (got %s)\n", dtype_name(weight_dtype));
            finish_encoder(ref);
            return;
        }

        dispatch_gemv(ref.encoder, "gemv_f16_add_kernel", buf_y, off_y, buf_W, off_W, buf_x, off_x,
                      out_features, in_features);

        finish_encoder(ref);
    }
}

// ============================================================
// GEMM — quantized batched GEMV for prefill
// ============================================================

void launch_gemm(
    float* C, const void* W, const float* A,
    int M, int N, int K, DType weight_dtype, void* stream
) {
    @autoreleasepool {
        // C[M, N] = A[M, K] * W[N, K]^T
        // M = batch/seq_len, N = out_features, K = in_features
        auto ref = get_encoder(stream);
        auto [buf_C, off_C] = metal_find_buffer(C);
        auto [buf_W, off_W] = metal_find_buffer(W);
        auto [buf_A, off_A] = metal_find_buffer(A);

        const char* kernel_name = nullptr;
        switch (weight_dtype) {
            case DType::Q4_0:   kernel_name = "gemv_q4_0_kernel"; break;
            case DType::Q8_0:   kernel_name = "gemv_q8_0_kernel"; break;
            case DType::Q4_K_M: kernel_name = "gemv_q4_k_kernel"; break;
            case DType::Q5_K:   kernel_name = "gemv_q5_k_kernel"; break;
            case DType::Q6_K:   kernel_name = "gemv_q6_k_kernel"; break;
            case DType::F16:    kernel_name = "gemv_f16_kernel";   break;
            case DType::F32:    kernel_name = "gemv_f32_kernel";   break;
            default:
                fprintf(stderr, "Unsupported dtype for Metal GEMM: %s\n", dtype_name(weight_dtype));
                finish_encoder(ref);
                std::abort();
        }

        dispatch_gemv(ref.encoder, kernel_name, buf_C, off_C, buf_W, off_W, buf_A, off_A,
                      N, K, M);  // out_features=N, in_features=K, batch_size=M

        finish_encoder(ref);
    }
}

// ============================================================
// GEMM F32
// ============================================================

void launch_gemm_f32(
    float* C, const float* A, const float* B,
    int M, int N, int K, void* stream
) {
    @autoreleasepool {
        auto ref = get_encoder(stream);

        auto [buf_C, off_C] = metal_find_buffer(C);
        auto [buf_A, off_A] = metal_find_buffer(A);
        auto [buf_B, off_B] = metal_find_buffer(B);

        auto pso = get_pipeline("gemm_f32_kernel");
        [ref.encoder setComputePipelineState:pso];
        [ref.encoder setBuffer:buf_C offset:off_C atIndex:0];
        [ref.encoder setBuffer:buf_A offset:off_A atIndex:1];
        [ref.encoder setBuffer:buf_B offset:off_B atIndex:2];
        [ref.encoder setBytes:&M length:sizeof(int) atIndex:3];
        [ref.encoder setBytes:&N length:sizeof(int) atIndex:4];
        [ref.encoder setBytes:&K length:sizeof(int) atIndex:5];

        constexpr int TILE = 16;
        NSUInteger tw_x = MIN(TILE, (NSUInteger)N);
        NSUInteger tw_y = MIN(TILE, (NSUInteger)M);
        [ref.encoder dispatchThreads:MTLSizeMake(N, M, 1)
           threadsPerThreadgroup:MTLSizeMake(tw_x, tw_y, 1)];
        finish_encoder(ref);
    }
}

// ============================================================
// Attention decode
// ============================================================

void launch_attention_decode(
    float* output, const float* q,
    const void* k_cache_v, const void* v_cache_v,
    int seq_len, int n_heads, int n_kv_heads, int head_dim, int max_seq,
    float scale, void* stream
) {
    @autoreleasepool {
        auto ref = get_encoder(stream);

        auto [buf_o, off_o] = metal_find_buffer(output);
        auto [buf_q, off_q] = metal_find_buffer(q);
        auto [buf_k, off_k] = metal_find_buffer(k_cache_v);
        auto [buf_v, off_v] = metal_find_buffer(v_cache_v);

        auto pso = get_pipeline("attention_decode_generic_kernel");
        [ref.encoder setComputePipelineState:pso];
        [ref.encoder setBuffer:buf_o offset:off_o atIndex:0];
        [ref.encoder setBuffer:buf_q offset:off_q atIndex:1];
        [ref.encoder setBuffer:buf_k offset:off_k atIndex:2];
        [ref.encoder setBuffer:buf_v offset:off_v atIndex:3];
        [ref.encoder setBytes:&seq_len length:sizeof(int) atIndex:4];
        [ref.encoder setBytes:&n_heads length:sizeof(int) atIndex:5];
        [ref.encoder setBytes:&n_kv_heads length:sizeof(int) atIndex:6];
        [ref.encoder setBytes:&head_dim length:sizeof(int) atIndex:7];
        [ref.encoder setBytes:&max_seq length:sizeof(int) atIndex:8];
        [ref.encoder setBytes:&scale length:sizeof(float) atIndex:9];

        size_t smem_size = (size_t)max_seq * sizeof(float);
        [ref.encoder setThreadgroupMemoryLength:smem_size atIndex:0];

        int block_size = (seq_len > 1024) ? 512 : 256;
        [ref.encoder dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(block_size, 1, 1)];
        finish_encoder(ref);
    }
}

// ============================================================
// Attention prefill
// ============================================================

void launch_attention_prefill(
    float* output, const float* Q,
    const void* k_cache_v, const void* v_cache_v,
    int seq_len, int start_pos, int n_heads, int n_kv_heads,
    int head_dim, int max_seq, float scale, void* stream
) {
    @autoreleasepool {
        auto ref = get_encoder(stream);

        auto [buf_o, off_o] = metal_find_buffer(output);
        auto [buf_Q, off_Q] = metal_find_buffer(Q);
        auto [buf_k, off_k] = metal_find_buffer(k_cache_v);
        auto [buf_v, off_v] = metal_find_buffer(v_cache_v);

        auto pso = get_pipeline("attention_prefill_kernel");
        [ref.encoder setComputePipelineState:pso];
        [ref.encoder setBuffer:buf_o offset:off_o atIndex:0];
        [ref.encoder setBuffer:buf_Q offset:off_Q atIndex:1];
        [ref.encoder setBuffer:buf_k offset:off_k atIndex:2];
        [ref.encoder setBuffer:buf_v offset:off_v atIndex:3];
        [ref.encoder setBytes:&seq_len length:sizeof(int) atIndex:4];
        [ref.encoder setBytes:&start_pos length:sizeof(int) atIndex:5];
        [ref.encoder setBytes:&n_heads length:sizeof(int) atIndex:6];
        [ref.encoder setBytes:&n_kv_heads length:sizeof(int) atIndex:7];
        [ref.encoder setBytes:&head_dim length:sizeof(int) atIndex:8];
        [ref.encoder setBytes:&scale length:sizeof(float) atIndex:9];

        int total_seq = start_pos + seq_len;
        size_t smem_size = (size_t)total_seq * sizeof(float);
        [ref.encoder setThreadgroupMemoryLength:smem_size atIndex:0];

        [ref.encoder dispatchThreadgroups:MTLSizeMake(n_heads, seq_len, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        finish_encoder(ref);
    }
}

// ============================================================
// Copy to KV cache
// ============================================================

void launch_copy_to_kv_cache(
    void* k_cache_v, void* v_cache_v,
    const float* k, const float* v,
    int seq_len, int n_kv_heads, int head_dim, int start_pos, int max_seq,
    void* stream
) {
    @autoreleasepool {
        auto ref = get_encoder(stream);

        auto [buf_kc, off_kc] = metal_find_buffer(k_cache_v);
        auto [buf_vc, off_vc] = metal_find_buffer(v_cache_v);
        auto [buf_k, off_k] = metal_find_buffer(k);
        auto [buf_v, off_v] = metal_find_buffer(v);

        auto pso = get_pipeline("copy_to_kv_cache_kernel");
        [ref.encoder setComputePipelineState:pso];
        [ref.encoder setBuffer:buf_kc offset:off_kc atIndex:0];
        [ref.encoder setBuffer:buf_vc offset:off_vc atIndex:1];
        [ref.encoder setBuffer:buf_k offset:off_k atIndex:2];
        [ref.encoder setBuffer:buf_v offset:off_v atIndex:3];
        [ref.encoder setBytes:&seq_len length:sizeof(int) atIndex:4];
        [ref.encoder setBytes:&n_kv_heads length:sizeof(int) atIndex:5];
        [ref.encoder setBytes:&head_dim length:sizeof(int) atIndex:6];
        [ref.encoder setBytes:&start_pos length:sizeof(int) atIndex:7];
        [ref.encoder setBytes:&max_seq length:sizeof(int) atIndex:8];

        int total = seq_len * n_kv_heads * head_dim;
        NSUInteger tw = MIN(256, (NSUInteger)total);
        [ref.encoder dispatchThreads:MTLSizeMake(total, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(tw, 1, 1)];
        finish_encoder(ref);
    }
}

} // namespace cuda
} // namespace nt
