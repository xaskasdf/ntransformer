#pragma once

// ============================================================
// Metal Shading Language kernels for gpu-compute
// All kernel source as a single constexpr string, compiled once
// at runtime via MTLDevice newLibraryWithSource:.
// ============================================================

static constexpr const char* kMetalShaderSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

// ============================================================
// Quantization block structs (must match C++ layout exactly)
// ============================================================

struct BlockQ4_0 {
    ushort d;           // FP16 scale as raw bits
    uchar  qs[16];      // 32 nibbles packed into 16 bytes
};

struct BlockQ8_0 {
    ushort d;           // FP16 scale as raw bits
    char   qs[32];      // 32 int8 quantized weights
};

struct BlockQ4_K {
    ushort d;           // FP16 super-block scale
    ushort dmin;        // FP16 super-block min
    uchar  scales[12];  // sub-block scales and mins
    uchar  qs[128];     // 256 nibbles packed
};

struct BlockQ5_K {
    ushort d;
    ushort dmin;
    uchar  scales[12];
    uchar  qh[32];      // 5th bit for 256 weights
    uchar  ql[128];     // lower 4 bits
};

struct BlockQ6_K {
    uchar  ql[128];     // lower 4 bits
    uchar  qh[64];      // upper 2 bits
    char   scales[16];  // int8 scales
    ushort d;           // FP16 super-block scale
};

// ============================================================
// Helper: decode FP16 from raw ushort bits
// ============================================================

static inline float fp16_to_float(ushort bits) {
    return float(as_type<half>(bits));
}

// ============================================================
// Element-wise kernels
// ============================================================

kernel void add_kernel(
    device float* out       [[buffer(0)]],
    device const float* a   [[buffer(1)]],
    device const float* b   [[buffer(2)]],
    constant int& size      [[buffer(3)]],
    uint tid                [[thread_position_in_grid]]
) {
    if (tid < uint(size)) {
        out[tid] = a[tid] + b[tid];
    }
}

kernel void add_inplace_kernel(
    device float* a         [[buffer(0)]],
    device const float* b   [[buffer(1)]],
    constant int& size      [[buffer(2)]],
    uint tid                [[thread_position_in_grid]]
) {
    if (tid < uint(size)) {
        a[tid] += b[tid];
    }
}

kernel void copy_kernel(
    device float* dst       [[buffer(0)]],
    device const float* src [[buffer(1)]],
    constant int& size      [[buffer(2)]],
    uint tid                [[thread_position_in_grid]]
) {
    if (tid < uint(size)) {
        dst[tid] = src[tid];
    }
}

// ============================================================
// Cosine similarity: single threadgroup, threadgroup reduction
// ============================================================

kernel void cosine_similarity_kernel(
    device float* result        [[buffer(0)]],
    device const float* a       [[buffer(1)]],
    device const float* b       [[buffer(2)]],
    constant int& size          [[buffer(3)]],
    uint tid                    [[thread_position_in_threadgroup]],
    uint tg_size                [[threads_per_threadgroup]]
) {
    threadgroup float s_dot[256];
    threadgroup float s_na[256];
    threadgroup float s_nb[256];

    float dot_val = 0.0f, na = 0.0f, nb = 0.0f;
    for (uint i = tid; i < uint(size); i += tg_size) {
        float ai = a[i], bi = b[i];
        dot_val += ai * bi;
        na += ai * ai;
        nb += bi * bi;
    }

    s_dot[tid] = dot_val;
    s_na[tid] = na;
    s_nb[tid] = nb;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_dot[tid] += s_dot[tid + s];
            s_na[tid] += s_na[tid + s];
            s_nb[tid] += s_nb[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        float denom = sqrt(s_na[0]) * sqrt(s_nb[0]);
        *result = (denom > 1e-8f) ? s_dot[0] / denom : 0.0f;
    }
}

// ============================================================
// SwiGLU: output = SiLU(gate) * up
// ============================================================

kernel void silu_elementwise_mul_kernel(
    device float* output        [[buffer(0)]],
    device const float* gate    [[buffer(1)]],
    device const float* up      [[buffer(2)]],
    constant int& size          [[buffer(3)]],
    uint tid                    [[thread_position_in_grid]]
) {
    if (tid < uint(size)) {
        float g = gate[tid];
        float silu = g / (1.0f + exp(-g));
        output[tid] = silu * up[tid];
    }
}

// ============================================================
// Add bias
// ============================================================

kernel void add_bias_kernel(
    device float* y             [[buffer(0)]],
    device const float* bias    [[buffer(1)]],
    constant int& size          [[buffer(2)]],
    uint tid                    [[thread_position_in_grid]]
) {
    if (tid < uint(size)) {
        y[tid] += bias[tid];
    }
}

// ============================================================
// RMSNorm: y = (x / sqrt(mean(x^2) + eps)) * weight
// One threadgroup per row, simd + threadgroup reduction
// ============================================================

kernel void rmsnorm_kernel(
    device float* output            [[buffer(0)]],
    device const float* input       [[buffer(1)]],
    device const float* weight      [[buffer(2)]],
    constant int& hidden_size       [[buffer(3)]],
    constant float& eps             [[buffer(4)]],
    uint row                        [[threadgroup_position_in_grid]],
    uint tid                        [[thread_position_in_threadgroup]],
    uint tg_size                    [[threads_per_threadgroup]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]]
) {
    device const float* x = input + row * hidden_size;
    device float* y = output + row * hidden_size;

    // Compute sum of squares
    float sum_sq = 0.0f;
    for (uint i = tid; i < uint(hidden_size); i += tg_size) {
        float val = x[i];
        sum_sq += val * val;
    }

    // SIMD (warp) reduction
    sum_sq = simd_sum(sum_sq);

    // Cross-simd reduction via threadgroup memory
    threadgroup float shared[32];
    if (simd_lane == 0) shared[simd_id] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
        uint num_simds = (tg_size + 31) / 32;
        sum_sq = (simd_lane < num_simds) ? shared[simd_lane] : 0.0f;
        sum_sq = simd_sum(sum_sq);
    }

    threadgroup float rms_inv_shared = 0.0f;
    if (tid == 0) {
        float mean_sq = sum_sq / float(hidden_size);
        rms_inv_shared = rsqrt(mean_sq + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rms_inv = rms_inv_shared;

    // Apply normalization and scale
    for (uint i = tid; i < uint(hidden_size); i += tg_size) {
        y[i] = x[i] * rms_inv * weight[i];
    }
}

// RMSNorm with FP16 output
kernel void rmsnorm_f16_kernel(
    device half* output             [[buffer(0)]],
    device const float* input       [[buffer(1)]],
    device const float* weight      [[buffer(2)]],
    constant int& hidden_size       [[buffer(3)]],
    constant float& eps             [[buffer(4)]],
    uint row                        [[threadgroup_position_in_grid]],
    uint tid                        [[thread_position_in_threadgroup]],
    uint tg_size                    [[threads_per_threadgroup]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]]
) {
    device const float* x = input + row * hidden_size;
    device half* y = output + row * hidden_size;

    float sum_sq = 0.0f;
    for (uint i = tid; i < uint(hidden_size); i += tg_size) {
        float val = x[i];
        sum_sq += val * val;
    }

    sum_sq = simd_sum(sum_sq);

    threadgroup float shared[32];
    if (simd_lane == 0) shared[simd_id] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
        uint num_simds = (tg_size + 31) / 32;
        sum_sq = (simd_lane < num_simds) ? shared[simd_lane] : 0.0f;
        sum_sq = simd_sum(sum_sq);
    }

    threadgroup float rms_inv_shared = 0.0f;
    if (tid == 0) {
        float mean_sq = sum_sq / float(hidden_size);
        rms_inv_shared = rsqrt(mean_sq + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rms_inv = rms_inv_shared;

    for (uint i = tid; i < uint(hidden_size); i += tg_size) {
        y[i] = half(x[i] * rms_inv * weight[i]);
    }
}

// ============================================================
// RoPE (Rotary Position Embedding)
// ============================================================

// Llama-style: pairs are (i, i+d/2)
kernel void rope_kernel(
    device float* q                 [[buffer(0)]],
    device float* k                 [[buffer(1)]],
    device const int* positions     [[buffer(2)]],
    constant int& seq_len           [[buffer(3)]],
    constant int& n_heads           [[buffer(4)]],
    constant int& n_kv_heads        [[buffer(5)]],
    constant int& head_dim          [[buffer(6)]],
    constant float& theta_base      [[buffer(7)]],
    constant float& freq_scale      [[buffer(8)]],
    uint idx                        [[thread_position_in_grid]]
) {
    int half_dim = head_dim / 2;
    int total_q = seq_len * n_heads * half_dim;
    int total_k = seq_len * n_kv_heads * half_dim;

    if (int(idx) >= total_q + total_k) return;

    bool is_key = (int(idx) >= total_q);
    int local_idx = is_key ? (int(idx) - total_q) : int(idx);
    int n_h = is_key ? n_kv_heads : n_heads;
    int pair_idx = local_idx % half_dim;
    int head = (local_idx / half_dim) % n_h;
    int seq_pos = local_idx / (half_dim * n_h);

    int pos = positions[seq_pos];
    float freq = 1.0f / pow(theta_base, (2.0f * pair_idx) / float(head_dim));
    float angle = float(pos) * freq * freq_scale;
    float cos_val = cos(angle);
    float sin_val = sin(angle);

    device float* data = is_key ? k : q;
    int stride = n_h * head_dim;
    int base = seq_pos * stride + head * head_dim;

    float x0 = data[base + pair_idx];
    float x1 = data[base + pair_idx + half_dim];

    data[base + pair_idx]            = x0 * cos_val - x1 * sin_val;
    data[base + pair_idx + half_dim] = x1 * cos_val + x0 * sin_val;
}

// Interleaved RoPE: pairs are (2i, 2i+1)
kernel void rope_interleaved_kernel(
    device float* q                 [[buffer(0)]],
    device float* k                 [[buffer(1)]],
    device const int* positions     [[buffer(2)]],
    constant int& seq_len           [[buffer(3)]],
    constant int& n_heads           [[buffer(4)]],
    constant int& n_kv_heads        [[buffer(5)]],
    constant int& head_dim          [[buffer(6)]],
    constant float& theta_base      [[buffer(7)]],
    constant float& freq_scale      [[buffer(8)]],
    uint idx                        [[thread_position_in_grid]]
) {
    int half_dim = head_dim / 2;
    int total_q = seq_len * n_heads * half_dim;
    int total_k = seq_len * n_kv_heads * half_dim;

    if (int(idx) >= total_q + total_k) return;

    bool is_key = (int(idx) >= total_q);
    int local_idx = is_key ? (int(idx) - total_q) : int(idx);
    int n_h = is_key ? n_kv_heads : n_heads;
    int pair_idx = local_idx % half_dim;
    int head = (local_idx / half_dim) % n_h;
    int seq_pos = local_idx / (half_dim * n_h);

    int pos = positions[seq_pos];
    float freq = 1.0f / pow(theta_base, (2.0f * pair_idx) / float(head_dim));
    float angle = float(pos) * freq * freq_scale;
    float cos_val = cos(angle);
    float sin_val = sin(angle);

    device float* data = is_key ? k : q;
    int stride = n_h * head_dim;
    int base = seq_pos * stride + head * head_dim;

    float x0 = data[base + 2 * pair_idx];
    float x1 = data[base + 2 * pair_idx + 1];

    data[base + 2 * pair_idx]     = x0 * cos_val - x1 * sin_val;
    data[base + 2 * pair_idx + 1] = x1 * cos_val + x0 * sin_val;
}

// ============================================================
// Softmax
// ============================================================

kernel void softmax_kernel(
    device float* output            [[buffer(0)]],
    device const float* input       [[buffer(1)]],
    constant int& cols              [[buffer(2)]],
    uint row                        [[threadgroup_position_in_grid]],
    uint tid                        [[thread_position_in_threadgroup]],
    uint tg_size                    [[threads_per_threadgroup]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]]
) {
    device const float* x = input + row * cols;
    device float* y = output + row * cols;

    // Phase 1: find max
    float local_max = -HUGE_VALF;
    for (uint i = tid; i < uint(cols); i += tg_size) {
        local_max = max(local_max, x[i]);
    }

    local_max = simd_max(local_max);
    threadgroup float shared_max[32];
    if (simd_lane == 0) shared_max[simd_id] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0) {
        uint num_simds = (tg_size + 31) / 32;
        local_max = (simd_lane < num_simds) ? shared_max[simd_lane] : -HUGE_VALF;
        local_max = simd_max(local_max);
    }
    threadgroup float row_max = -HUGE_VALF;
    if (tid == 0) row_max = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float max_val = row_max;

    // Phase 2: exp and sum
    float local_sum = 0.0f;
    for (uint i = tid; i < uint(cols); i += tg_size) {
        float val = exp(x[i] - max_val);
        y[i] = val;
        local_sum += val;
    }

    local_sum = simd_sum(local_sum);
    threadgroup float shared_sum[32];
    if (simd_lane == 0) shared_sum[simd_id] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0) {
        uint num_simds = (tg_size + 31) / 32;
        local_sum = (simd_lane < num_simds) ? shared_sum[simd_lane] : 0.0f;
        local_sum = simd_sum(local_sum);
    }
    threadgroup float row_sum_inv = 0.0f;
    if (tid == 0) row_sum_inv = 1.0f / local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum_inv = row_sum_inv;

    // Phase 3: normalize
    for (uint i = tid; i < uint(cols); i += tg_size) {
        y[i] *= sum_inv;
    }
}

kernel void masked_softmax_kernel(
    device float* output            [[buffer(0)]],
    device const float* input       [[buffer(1)]],
    device const bool* mask         [[buffer(2)]],
    constant int& cols              [[buffer(3)]],
    constant int& has_mask          [[buffer(4)]],
    uint row                        [[threadgroup_position_in_grid]],
    uint tid                        [[thread_position_in_threadgroup]],
    uint tg_size                    [[threads_per_threadgroup]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]]
) {
    device const float* x = input + row * cols;
    device float* y = output + row * cols;

    float local_max = -HUGE_VALF;
    for (uint i = tid; i < uint(cols); i += tg_size) {
        bool keep = (has_mask == 0) || mask[row * cols + i];
        float val = keep ? x[i] : -HUGE_VALF;
        local_max = max(local_max, val);
    }

    local_max = simd_max(local_max);
    threadgroup float shared_max[32];
    if (simd_lane == 0) shared_max[simd_id] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0) {
        uint num_simds = (tg_size + 31) / 32;
        local_max = (simd_lane < num_simds) ? shared_max[simd_lane] : -HUGE_VALF;
        local_max = simd_max(local_max);
    }
    threadgroup float row_max = -HUGE_VALF;
    if (tid == 0) row_max = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float max_val = row_max;

    float local_sum = 0.0f;
    for (uint i = tid; i < uint(cols); i += tg_size) {
        bool keep = (has_mask == 0) || mask[row * cols + i];
        float val = keep ? exp(x[i] - max_val) : 0.0f;
        y[i] = val;
        local_sum += val;
    }

    local_sum = simd_sum(local_sum);
    threadgroup float shared_sum[32];
    if (simd_lane == 0) shared_sum[simd_id] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0) {
        uint num_simds = (tg_size + 31) / 32;
        local_sum = (simd_lane < num_simds) ? shared_sum[simd_lane] : 0.0f;
        local_sum = simd_sum(local_sum);
    }
    threadgroup float row_sum_inv = 0.0f;
    if (tid == 0) row_sum_inv = (local_sum > 0.0f) ? (1.0f / local_sum) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum_inv = row_sum_inv;

    for (uint i = tid; i < uint(cols); i += tg_size) {
        y[i] *= sum_inv;
    }
}

// ============================================================
// GEMV kernels (quantized matrix-vector multiply)
// Optimized Metal approach:
//   - 2 output rows per simdgroup (16 rows per threadgroup)
//   - Threadgroup memory for x vector caching
//   - Fallback to device memory reads for large dims
// ============================================================

// Function constants: compile-time smem specialization.
// Metal compiles 3 pipeline variants per kernel with full dead-code elimination:
//   FC_USE_SMEM=false                    → no smem (L1/L2 cache, large dims)
//   FC_USE_SMEM=true,  FC_SMEM_HALF=false → float smem (full precision, ≤7936 features)
//   FC_USE_SMEM=true,  FC_SMEM_HALF=true  → half smem (8192+ features, fits 32KB)
constant bool FC_USE_SMEM  [[function_constant(0)]];
constant bool FC_SMEM_HALF [[function_constant(1)]];

// Bank-conflict-free x-vector read (padded stride-33 layout).
// Float pointer for alignment; cast to half* in half-smem variant.
inline float rx(threadgroup const float* sx, device const float* x, int i) {
    if (!FC_USE_SMEM) return x[i];
    int pi = i + (i >> 5);
    if (FC_SMEM_HALF) {
        return float(((threadgroup const half*)sx)[pi]);
    }
    return sx[pi];
}

// GEMV_NROWS: output rows per simdgroup
constant constexpr int GEMV_NROWS = 2;

// Q4_0 GEMV
kernel void gemv_q4_0_kernel(
    device float* y                     [[buffer(0)]],
    device const BlockQ4_0* W           [[buffer(1)]],
    device const float* x               [[buffer(2)]],
    constant int& out_features          [[buffer(3)]],
    constant int& in_features           [[buffer(4)]],
    threadgroup float* sx               [[threadgroup(0)]],
    uint2 tgpig                         [[threadgroup_position_in_grid]],
    uint  simd_lane                     [[thread_index_in_simdgroup]],
    uint  simd_id                       [[simdgroup_index_in_threadgroup]],
    uint2 tid2                          [[thread_position_in_threadgroup]],
    uint2 tg_size2                      [[threads_per_threadgroup]]
) {
    uint tid = tid2.x;
    uint tg_size = tg_size2.x;
    x += int(tgpig.y) * in_features;
    y += int(tgpig.y) * out_features;

    // Cooperatively load x into threadgroup memory
    if (FC_USE_SMEM) {
        for (uint i = tid; i < uint(in_features); i += tg_size) {
            uint pi = i + (i >> 5u);
            if (FC_SMEM_HALF) {
                ((threadgroup half*)sx)[pi] = half(x[i]);
            } else {
                sx[pi] = x[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    int num_blocks = in_features / 32;
    int row_base = int(tgpig.x) * int(tg_size / 32) * GEMV_NROWS + int(simd_id) * GEMV_NROWS;

    float sums[GEMV_NROWS] = {};

    for (int r = 0; r < GEMV_NROWS; r++) {
        int row = row_base + r;
        if (row >= out_features) break;

        float sum = 0.0f;
        for (int b = int(simd_lane); b < num_blocks; b += 32) {
            device const BlockQ4_0& block = W[row * num_blocks + b];
            float d = fp16_to_float(block.d);
            int base = b * 32;

            float block_sum = 0.0f;
            for (int j = 0; j < 16; j++) {
                uchar byte = block.qs[j];
                int lo = int(byte & 0x0F) - 8;
                int hi = int(byte >> 4) - 8;
                float xlo = rx(sx, x, base + j);
                float xhi = rx(sx, x, base + j + 16);
                block_sum += float(lo) * xlo + float(hi) * xhi;
            }
            sum += d * block_sum;
        }
        sums[r] = sum;
    }

    // Reduce and write
    for (int r = 0; r < GEMV_NROWS; r++) {
        int row = row_base + r;
        if (row >= out_features) break;
        float val = simd_sum(sums[r]);
        if (simd_lane == 0) y[row] = val;
    }
}

// Q8_0 GEMV — 2 rows per simdgroup, vectorized int8 dot
kernel void gemv_q8_0_kernel(
    device float* y                     [[buffer(0)]],
    device const BlockQ8_0* W           [[buffer(1)]],
    device const float* x               [[buffer(2)]],
    constant int& out_features          [[buffer(3)]],
    constant int& in_features           [[buffer(4)]],
    threadgroup float* sx               [[threadgroup(0)]],
    uint2 tgpig                         [[threadgroup_position_in_grid]],
    uint  simd_lane                     [[thread_index_in_simdgroup]],
    uint  simd_id                       [[simdgroup_index_in_threadgroup]],
    uint2 tid2                          [[thread_position_in_threadgroup]],
    uint2 tg_size2                      [[threads_per_threadgroup]]
) {
    uint tid = tid2.x;
    uint tg_size = tg_size2.x;
    x += int(tgpig.y) * in_features;
    y += int(tgpig.y) * out_features;

    if (FC_USE_SMEM) {
        for (uint i = tid; i < uint(in_features); i += tg_size) {
            uint pi = i + (i >> 5u);
            if (FC_SMEM_HALF) {
                ((threadgroup half*)sx)[pi] = half(x[i]);
            } else {
                sx[pi] = x[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    int num_blocks = in_features / 32;
    int row_base = int(tgpig.x) * int(tg_size / 32) * GEMV_NROWS + int(simd_id) * GEMV_NROWS;

    float sums[GEMV_NROWS] = {};

    for (int r = 0; r < GEMV_NROWS; r++) {
        int row = row_base + r;
        if (row >= out_features) break;

        float sum = 0.0f;
        for (int b = int(simd_lane); b < num_blocks; b += 32) {
            device const BlockQ8_0& block = W[row * num_blocks + b];
            float d = fp16_to_float(block.d);
            int base = b * 32;

            // Process 32 int8 weights in groups of 4
            float block_sum = 0.0f;
            for (int j = 0; j < 32; j += 4) {
                char4 q4 = *reinterpret_cast<device const char4*>(&block.qs[j]);
                float xv0 = rx(sx, x, base + j);
                float xv1 = rx(sx, x, base + j + 1);
                float xv2 = rx(sx, x, base + j + 2);
                float xv3 = rx(sx, x, base + j + 3);
                block_sum += float(q4.x) * xv0 + float(q4.y) * xv1
                           + float(q4.z) * xv2 + float(q4.w) * xv3;
            }
            sum += d * block_sum;
        }
        sums[r] = sum;
    }

    for (int r = 0; r < GEMV_NROWS; r++) {
        int row = row_base + r;
        if (row >= out_features) break;
        float val = simd_sum(sums[r]);
        if (simd_lane == 0) y[row] = val;
    }
}

// Q4_K GEMV — 2 rows per simdgroup, pre-decoded scales, vectorized qs
kernel void gemv_q4_k_kernel(
    device float* y                     [[buffer(0)]],
    device const BlockQ4_K* W           [[buffer(1)]],
    device const float* x               [[buffer(2)]],
    constant int& out_features          [[buffer(3)]],
    constant int& in_features           [[buffer(4)]],
    threadgroup float* sx               [[threadgroup(0)]],
    uint2 tgpig                         [[threadgroup_position_in_grid]],
    uint  simd_lane                     [[thread_index_in_simdgroup]],
    uint  simd_id                       [[simdgroup_index_in_threadgroup]],
    uint2 tid2                          [[thread_position_in_threadgroup]],
    uint2 tg_size2                      [[threads_per_threadgroup]]
) {
    uint tid = tid2.x;
    uint tg_size = tg_size2.x;
    x += int(tgpig.y) * in_features;
    y += int(tgpig.y) * out_features;

    if (FC_USE_SMEM) {
        for (uint i = tid; i < uint(in_features); i += tg_size) {
            uint pi = i + (i >> 5u);
            if (FC_SMEM_HALF) {
                ((threadgroup half*)sx)[pi] = half(x[i]);
            } else {
                sx[pi] = x[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    int num_blocks = in_features / 256;
    int row_base = int(tgpig.x) * int(tg_size / 32) * GEMV_NROWS + int(simd_id) * GEMV_NROWS;

    float sums[GEMV_NROWS] = {};

    for (int r = 0; r < GEMV_NROWS; r++) {
        int row = row_base + r;
        if (row >= out_features) break;

        float sum = 0.0f;
        for (int b = int(simd_lane); b < num_blocks; b += 32) {
            device const BlockQ4_K& block = W[row * num_blocks + b];
            float d = fp16_to_float(block.d);
            float dmin_val = fp16_to_float(block.dmin);
            int base = b * 256;

            // Pre-decode all 8 sub-block scales and mins
            float sc[8], mn[8];
            for (int i = 0; i < 8; i++) {
                uchar raw_sc, raw_m;
                if (i < 4) {
                    raw_sc = block.scales[i] & 0x3F;
                    raw_m  = block.scales[i + 4] & 0x3F;
                } else {
                    raw_sc = (block.scales[i + 4] & 0x0F) | ((block.scales[i - 4] >> 6) << 4);
                    raw_m  = (block.scales[i + 4] >> 4)    | ((block.scales[i]     >> 6) << 4);
                }
                sc[i] = d * float(raw_sc);
                mn[i] = dmin_val * float(raw_m);
            }

            float block_sum = 0.0f;
            for (int chunk = 0; chunk < 4; chunk++) {
                int is_lo = chunk * 2;
                int is_hi = chunk * 2 + 1;
                int chunk_base = base + chunk * 64;

                float sum_lo = 0.0f, sum_hi = 0.0f;
                float sumx_lo = 0.0f, sumx_hi = 0.0f;

                // Process 32 bytes = 64 nibbles in groups of 4 bytes
                for (int l = 0; l < 32; l += 4) {
                    uchar4 qs4 = *reinterpret_cast<device const uchar4*>(&block.qs[chunk * 32 + l]);

                    float xl0 = rx(sx, x, chunk_base + l);
                    float xl1 = rx(sx, x, chunk_base + l + 1);
                    float xl2 = rx(sx, x, chunk_base + l + 2);
                    float xl3 = rx(sx, x, chunk_base + l + 3);

                    float xh0 = rx(sx, x, chunk_base + l + 32);
                    float xh1 = rx(sx, x, chunk_base + l + 33);
                    float xh2 = rx(sx, x, chunk_base + l + 34);
                    float xh3 = rx(sx, x, chunk_base + l + 35);

                    sum_lo  += float(qs4.x & 0xF) * xl0 + float(qs4.y & 0xF) * xl1
                             + float(qs4.z & 0xF) * xl2 + float(qs4.w & 0xF) * xl3;
                    sum_hi  += float(qs4.x >> 4) * xh0 + float(qs4.y >> 4) * xh1
                             + float(qs4.z >> 4) * xh2 + float(qs4.w >> 4) * xh3;
                    sumx_lo += xl0 + xl1 + xl2 + xl3;
                    sumx_hi += xh0 + xh1 + xh2 + xh3;
                }
                block_sum += sc[is_lo] * sum_lo - mn[is_lo] * sumx_lo
                           + sc[is_hi] * sum_hi - mn[is_hi] * sumx_hi;
            }
            sum += block_sum;
        }
        sums[r] = sum;
    }

    for (int r = 0; r < GEMV_NROWS; r++) {
        int row = row_base + r;
        if (row >= out_features) break;
        float val = simd_sum(sums[r]);
        if (simd_lane == 0) y[row] = val;
    }
}

// Q5_K GEMV — 2 rows per simdgroup
kernel void gemv_q5_k_kernel(
    device float* y                     [[buffer(0)]],
    device const BlockQ5_K* W           [[buffer(1)]],
    device const float* x               [[buffer(2)]],
    constant int& out_features          [[buffer(3)]],
    constant int& in_features           [[buffer(4)]],
    threadgroup float* sx               [[threadgroup(0)]],
    uint2 tgpig                         [[threadgroup_position_in_grid]],
    uint  simd_lane                     [[thread_index_in_simdgroup]],
    uint  simd_id                       [[simdgroup_index_in_threadgroup]],
    uint2 tid2                          [[thread_position_in_threadgroup]],
    uint2 tg_size2                      [[threads_per_threadgroup]]
) {
    uint tid = tid2.x;
    uint tg_size = tg_size2.x;
    x += int(tgpig.y) * in_features;
    y += int(tgpig.y) * out_features;

    if (FC_USE_SMEM) {
        for (uint i = tid; i < uint(in_features); i += tg_size) {
            uint pi = i + (i >> 5u);
            if (FC_SMEM_HALF) {
                ((threadgroup half*)sx)[pi] = half(x[i]);
            } else {
                sx[pi] = x[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    int num_blocks = in_features / 256;
    int row_base = int(tgpig.x) * int(tg_size / 32) * GEMV_NROWS + int(simd_id) * GEMV_NROWS;

    float sums[GEMV_NROWS] = {};

    for (int r = 0; r < GEMV_NROWS; r++) {
        int row = row_base + r;
        if (row >= out_features) break;

        float sum = 0.0f;
        for (int b = int(simd_lane); b < num_blocks; b += 32) {
            device const BlockQ5_K& block = W[row * num_blocks + b];
            float d = fp16_to_float(block.d);
            float dmin_val = fp16_to_float(block.dmin);
            int base = b * 256;

            // Pre-decode scales
            float sc[8], mn[8];
            for (int i = 0; i < 8; i++) {
                uchar raw_sc, raw_m;
                if (i < 4) {
                    raw_sc = block.scales[i] & 0x3F;
                    raw_m  = block.scales[i + 4] & 0x3F;
                } else {
                    raw_sc = (block.scales[i + 4] & 0x0F) | ((block.scales[i - 4] >> 6) << 4);
                    raw_m  = (block.scales[i + 4] >> 4)    | ((block.scales[i]     >> 6) << 4);
                }
                sc[i] = d * float(raw_sc);
                mn[i] = dmin_val * float(raw_m);
            }

            float block_sum = 0.0f;
            uchar u1 = 1, u2 = 2;
            for (int chunk = 0; chunk < 4; chunk++) {
                int is_lo = chunk * 2;
                int is_hi = chunk * 2 + 1;
                int chunk_base = base + chunk * 64;

                float sum_lo = 0.0f, sum_hi = 0.0f;
                float sumx_lo = 0.0f, sumx_hi = 0.0f;
                for (int l = 0; l < 32; l++) {
                    int lo = int(block.ql[chunk * 32 + l] & 0x0F) + ((block.qh[l] & u1) ? 16 : 0);
                    int hi = int(block.ql[chunk * 32 + l] >> 4)    + ((block.qh[l] & u2) ? 16 : 0);
                    float xvl = rx(sx, x, chunk_base + l);
                    float xvh = rx(sx, x, chunk_base + l + 32);
                    sum_lo  += float(lo) * xvl;
                    sum_hi  += float(hi) * xvh;
                    sumx_lo += xvl;
                    sumx_hi += xvh;
                }
                block_sum += sc[is_lo] * sum_lo - mn[is_lo] * sumx_lo
                           + sc[is_hi] * sum_hi - mn[is_hi] * sumx_hi;
                u1 <<= 2;
                u2 <<= 2;
            }
            sum += block_sum;
        }
        sums[r] = sum;
    }

    for (int r = 0; r < GEMV_NROWS; r++) {
        int row = row_base + r;
        if (row >= out_features) break;
        float val = simd_sum(sums[r]);
        if (simd_lane == 0) y[row] = val;
    }
}

// Q6_K GEMV — 2 rows per simdgroup, vectorized ql/qh loads
kernel void gemv_q6_k_kernel(
    device float* y                     [[buffer(0)]],
    device const BlockQ6_K* W           [[buffer(1)]],
    device const float* x               [[buffer(2)]],
    constant int& out_features          [[buffer(3)]],
    constant int& in_features           [[buffer(4)]],
    threadgroup float* sx               [[threadgroup(0)]],
    uint2 tgpig                         [[threadgroup_position_in_grid]],
    uint  simd_lane                     [[thread_index_in_simdgroup]],
    uint  simd_id                       [[simdgroup_index_in_threadgroup]],
    uint2 tid2                          [[thread_position_in_threadgroup]],
    uint2 tg_size2                      [[threads_per_threadgroup]]
) {
    uint tid = tid2.x;
    uint tg_size = tg_size2.x;
    x += int(tgpig.y) * in_features;
    y += int(tgpig.y) * out_features;

    if (FC_USE_SMEM) {
        for (uint i = tid; i < uint(in_features); i += tg_size) {
            uint pi = i + (i >> 5u);
            if (FC_SMEM_HALF) {
                ((threadgroup half*)sx)[pi] = half(x[i]);
            } else {
                sx[pi] = x[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    int num_blocks = in_features / 256;
    int row_base = int(tgpig.x) * int(tg_size / 32) * GEMV_NROWS + int(simd_id) * GEMV_NROWS;

    float sums[GEMV_NROWS] = {};

    for (int r = 0; r < GEMV_NROWS; r++) {
        int row = row_base + r;
        if (row >= out_features) break;

        float sum = 0.0f;
        for (int b = int(simd_lane); b < num_blocks; b += 32) {
            device const BlockQ6_K& blk = W[row * num_blocks + b];
            float d = fp16_to_float(blk.d);
            int base = b * 256;

            float block_sum = 0.0f;

            // Process two 128-weight halves
            for (int half_idx = 0; half_idx < 2; half_idx++) {
                int half_base = base + half_idx * 128;
                int ql_off = half_idx * 64;
                int qh_off = half_idx * 32;
                int sc_off = half_idx * 8;

                // Pre-load scales for this half
                float s0 = float(blk.scales[sc_off + 0]);
                float s1 = float(blk.scales[sc_off + 1]);
                float s2 = float(blk.scales[sc_off + 2]);
                float s3 = float(blk.scales[sc_off + 3]);
                float s4 = float(blk.scales[sc_off + 4]);
                float s5 = float(blk.scales[sc_off + 5]);
                float s6 = float(blk.scales[sc_off + 6]);
                float s7 = float(blk.scales[sc_off + 7]);

                for (int l = 0; l < 32; l++) {
                    int is = l / 16;  // 0 or 1

                    uchar ql_lo_v = blk.ql[ql_off + l];
                    uchar ql_hi_v = blk.ql[ql_off + l + 32];
                    uchar qh_v    = blk.qh[qh_off + l];

                    int q1 = int((ql_lo_v & 0xF) | (((qh_v >> 0) & 3) << 4)) - 32;
                    int q2 = int((ql_hi_v & 0xF) | (((qh_v >> 2) & 3) << 4)) - 32;
                    int q3 = int((ql_lo_v >> 4)   | (((qh_v >> 4) & 3) << 4)) - 32;
                    int q4 = int((ql_hi_v >> 4)   | (((qh_v >> 6) & 3) << 4)) - 32;

                    float xv0 = rx(sx, x, half_base + l);
                    float xv1 = rx(sx, x, half_base + l + 32);
                    float xv2 = rx(sx, x, half_base + l + 64);
                    float xv3 = rx(sx, x, half_base + l + 96);

                    // Select scale based on is (0 or 1)
                    float s_0 = (is == 0) ? s0 : s1;
                    float s_2 = (is == 0) ? s2 : s3;
                    float s_4 = (is == 0) ? s4 : s5;
                    float s_6 = (is == 0) ? s6 : s7;

                    block_sum += s_0 * float(q1) * xv0
                               + s_2 * float(q2) * xv1
                               + s_4 * float(q3) * xv2
                               + s_6 * float(q4) * xv3;
                }
            }

            sum += d * block_sum;
        }
        sums[r] = sum;
    }

    for (int r = 0; r < GEMV_NROWS; r++) {
        int row = row_base + r;
        if (row >= out_features) break;
        float val = simd_sum(sums[r]);
        if (simd_lane == 0) y[row] = val;
    }
}

// F16 GEMV — 2 rows per simdgroup, vectorized half4 loads
kernel void gemv_f16_kernel(
    device float* y                     [[buffer(0)]],
    device const half* W                [[buffer(1)]],
    device const float* x               [[buffer(2)]],
    constant int& out_features          [[buffer(3)]],
    constant int& in_features           [[buffer(4)]],
    threadgroup float* sx               [[threadgroup(0)]],
    uint2 tgpig                         [[threadgroup_position_in_grid]],
    uint  simd_lane                     [[thread_index_in_simdgroup]],
    uint  simd_id                       [[simdgroup_index_in_threadgroup]],
    uint2 tid2                          [[thread_position_in_threadgroup]],
    uint2 tg_size2                      [[threads_per_threadgroup]]
) {
    uint tid = tid2.x;
    uint tg_size = tg_size2.x;
    x += int(tgpig.y) * in_features;
    y += int(tgpig.y) * out_features;

    if (FC_USE_SMEM) {
        for (uint i = tid; i < uint(in_features); i += tg_size) {
            uint pi = i + (i >> 5u);
            if (FC_SMEM_HALF) {
                ((threadgroup half*)sx)[pi] = half(x[i]);
            } else {
                sx[pi] = x[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    int row_base = int(tgpig.x) * int(tg_size / 32) * GEMV_NROWS + int(simd_id) * GEMV_NROWS;
    float sums[GEMV_NROWS] = {};

    for (int r = 0; r < GEMV_NROWS; r++) {
        int row = row_base + r;
        if (row >= out_features) break;
        device const half* row_w = W + long(row) * long(in_features);

        float sum = 0.0f;
        for (int i = int(simd_lane) * 4; i < in_features; i += 32 * 4) {
            half4 w4 = *reinterpret_cast<device const half4*>(&row_w[i]);
            float xv0 = rx(sx, x, i);
            float xv1 = rx(sx, x, i + 1);
            float xv2 = rx(sx, x, i + 2);
            float xv3 = rx(sx, x, i + 3);
            sum += float(w4.x) * xv0 + float(w4.y) * xv1
                 + float(w4.z) * xv2 + float(w4.w) * xv3;
        }
        sums[r] = sum;
    }

    for (int r = 0; r < GEMV_NROWS; r++) {
        int row = row_base + r;
        if (row >= out_features) break;
        float val = simd_sum(sums[r]);
        if (simd_lane == 0) y[row] = val;
    }
}

// F16 GEMV with accumulate (y += W * x) — 2 rows per simdgroup
kernel void gemv_f16_add_kernel(
    device float* y                     [[buffer(0)]],
    device const half* W                [[buffer(1)]],
    device const float* x               [[buffer(2)]],
    constant int& out_features          [[buffer(3)]],
    constant int& in_features           [[buffer(4)]],
    threadgroup float* sx               [[threadgroup(0)]],
    uint2 tgpig                         [[threadgroup_position_in_grid]],
    uint  simd_lane                     [[thread_index_in_simdgroup]],
    uint  simd_id                       [[simdgroup_index_in_threadgroup]],
    uint2 tid2                          [[thread_position_in_threadgroup]],
    uint2 tg_size2                      [[threads_per_threadgroup]]
) {
    uint tid = tid2.x;
    uint tg_size = tg_size2.x;
    x += int(tgpig.y) * in_features;
    y += int(tgpig.y) * out_features;

    if (FC_USE_SMEM) {
        for (uint i = tid; i < uint(in_features); i += tg_size) {
            uint pi = i + (i >> 5u);
            if (FC_SMEM_HALF) {
                ((threadgroup half*)sx)[pi] = half(x[i]);
            } else {
                sx[pi] = x[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    int row_base = int(tgpig.x) * int(tg_size / 32) * GEMV_NROWS + int(simd_id) * GEMV_NROWS;
    float sums[GEMV_NROWS] = {};

    for (int r = 0; r < GEMV_NROWS; r++) {
        int row = row_base + r;
        if (row >= out_features) break;
        device const half* row_w = W + long(row) * long(in_features);

        float sum = 0.0f;
        for (int i = int(simd_lane) * 4; i < in_features; i += 32 * 4) {
            half4 w4 = *reinterpret_cast<device const half4*>(&row_w[i]);
            float xv0 = rx(sx, x, i);
            float xv1 = rx(sx, x, i + 1);
            float xv2 = rx(sx, x, i + 2);
            float xv3 = rx(sx, x, i + 3);
            sum += float(w4.x) * xv0 + float(w4.y) * xv1
                 + float(w4.z) * xv2 + float(w4.w) * xv3;
        }
        sums[r] = sum;
    }

    for (int r = 0; r < GEMV_NROWS; r++) {
        int row = row_base + r;
        if (row >= out_features) break;
        float val = simd_sum(sums[r]);
        if (simd_lane == 0) y[row] += val;  // accumulate
    }
}

// F32 GEMV — 2 rows per simdgroup, vectorized float4 loads
kernel void gemv_f32_kernel(
    device float* y                     [[buffer(0)]],
    device const float* W               [[buffer(1)]],
    device const float* x               [[buffer(2)]],
    constant int& out_features          [[buffer(3)]],
    constant int& in_features           [[buffer(4)]],
    threadgroup float* sx               [[threadgroup(0)]],
    uint2 tgpig                         [[threadgroup_position_in_grid]],
    uint  simd_lane                     [[thread_index_in_simdgroup]],
    uint  simd_id                       [[simdgroup_index_in_threadgroup]],
    uint2 tid2                          [[thread_position_in_threadgroup]],
    uint2 tg_size2                      [[threads_per_threadgroup]]
) {
    uint tid = tid2.x;
    uint tg_size = tg_size2.x;
    x += int(tgpig.y) * in_features;
    y += int(tgpig.y) * out_features;

    if (FC_USE_SMEM) {
        for (uint i = tid; i < uint(in_features); i += tg_size) {
            uint pi = i + (i >> 5u);
            if (FC_SMEM_HALF) {
                ((threadgroup half*)sx)[pi] = half(x[i]);
            } else {
                sx[pi] = x[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    int row_base = int(tgpig.x) * int(tg_size / 32) * GEMV_NROWS + int(simd_id) * GEMV_NROWS;
    float sums[GEMV_NROWS] = {};

    for (int r = 0; r < GEMV_NROWS; r++) {
        int row = row_base + r;
        if (row >= out_features) break;
        device const float* row_w = W + long(row) * long(in_features);

        float sum = 0.0f;
        for (int i = int(simd_lane) * 4; i < in_features; i += 32 * 4) {
            float4 w4 = *reinterpret_cast<device const float4*>(&row_w[i]);
            float xv0 = rx(sx, x, i);
            float xv1 = rx(sx, x, i + 1);
            float xv2 = rx(sx, x, i + 2);
            float xv3 = rx(sx, x, i + 3);
            sum += w4.x * xv0 + w4.y * xv1 + w4.z * xv2 + w4.w * xv3;
        }
        sums[r] = sum;
    }

    for (int r = 0; r < GEMV_NROWS; r++) {
        int row = row_base + r;
        if (row >= out_features) break;
        float val = simd_sum(sums[r]);
        if (simd_lane == 0) y[row] = val;
    }
}

// ============================================================
// GEMM F32: tiled matrix multiply
// C[M,N] = A[M,K] * B^T[N,K]  (B stored row-major as [N,K])
// ============================================================

kernel void gemm_f32_kernel(
    device float* C                 [[buffer(0)]],
    device const float* A           [[buffer(1)]],
    device const float* B           [[buffer(2)]],
    constant int& M                 [[buffer(3)]],
    constant int& N                 [[buffer(4)]],
    constant int& K                 [[buffer(5)]],
    uint2 gid                       [[thread_position_in_grid]]
) {
    int row = int(gid.y);
    int col = int(gid.x);
    if (row >= M || col >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < K; k++) {
        sum += A[row * K + k] * B[col * K + k];
    }
    C[row * N + col] = sum;
}

// ============================================================
// Attention decode: one threadgroup per head
// Scores in threadgroup memory, simd reduction for softmax
// ============================================================

kernel void attention_decode_generic_kernel(
    device float* output                [[buffer(0)]],
    device const float* q               [[buffer(1)]],
    device const half* k_cache          [[buffer(2)]],
    device const half* v_cache          [[buffer(3)]],
    constant int& seq_len               [[buffer(4)]],
    constant int& n_heads               [[buffer(5)]],
    constant int& n_kv_heads            [[buffer(6)]],
    constant int& head_dim              [[buffer(7)]],
    constant int& max_seq               [[buffer(8)]],
    constant float& scale               [[buffer(9)]],
    threadgroup float* smem             [[threadgroup(0)]],
    uint head                           [[threadgroup_position_in_grid]],
    uint tid                            [[thread_position_in_threadgroup]],
    uint tg_size                        [[threads_per_threadgroup]],
    uint simd_lane                      [[thread_index_in_simdgroup]],
    uint simd_id                        [[simdgroup_index_in_threadgroup]]
) {
    int kv_head = int(head) / (n_heads / n_kv_heads);
    device const float* q_head = q + int(head) * head_dim;

    // Phase 1: compute attention scores
    for (uint pos = tid; pos < uint(seq_len); pos += tg_size) {
        device const half* k_pos = k_cache + pos * uint(n_kv_heads) * uint(head_dim) + uint(kv_head) * uint(head_dim);
        float score = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            score += q_head[d] * float(k_pos[d]);
        }
        smem[pos] = score * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: softmax
    float local_max = -HUGE_VALF;
    for (uint pos = tid; pos < uint(seq_len); pos += tg_size) {
        local_max = max(local_max, smem[pos]);
    }
    local_max = simd_max(local_max);
    threadgroup float shared_vals[32];
    if (simd_lane == 0) shared_vals[simd_id] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0) {
        uint num_simds = (tg_size + 31) / 32;
        local_max = (simd_lane < num_simds) ? shared_vals[simd_lane] : -HUGE_VALF;
        local_max = simd_max(local_max);
    }
    threadgroup float s_max = -HUGE_VALF;
    if (tid == 0) s_max = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_sum = 0.0f;
    for (uint pos = tid; pos < uint(seq_len); pos += tg_size) {
        float val = exp(smem[pos] - s_max);
        smem[pos] = val;
        local_sum += val;
    }
    local_sum = simd_sum(local_sum);
    if (simd_lane == 0) shared_vals[simd_id] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0) {
        uint num_simds = (tg_size + 31) / 32;
        local_sum = (simd_lane < num_simds) ? shared_vals[simd_lane] : 0.0f;
        local_sum = simd_sum(local_sum);
    }
    threadgroup float s_sum_inv = 0.0f;
    if (tid == 0) s_sum_inv = 1.0f / local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pos = tid; pos < uint(seq_len); pos += tg_size) {
        smem[pos] *= s_sum_inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 3: weighted sum of values
    for (uint d = tid; d < uint(head_dim); d += tg_size) {
        float sum = 0.0f;
        for (int pos = 0; pos < seq_len; pos++) {
            device const half* v_pos = v_cache + uint(pos) * uint(n_kv_heads) * uint(head_dim) + uint(kv_head) * uint(head_dim);
            sum += smem[pos] * float(v_pos[d]);
        }
        output[int(head) * head_dim + int(d)] = sum;
    }
}

// ============================================================
// Attention prefill: grid(n_heads, seq_len)
// ============================================================

kernel void attention_prefill_kernel(
    device float* output                [[buffer(0)]],
    device const float* Q               [[buffer(1)]],
    device const half* k_cache          [[buffer(2)]],
    device const half* v_cache          [[buffer(3)]],
    constant int& seq_len               [[buffer(4)]],
    constant int& start_pos             [[buffer(5)]],
    constant int& n_heads               [[buffer(6)]],
    constant int& n_kv_heads            [[buffer(7)]],
    constant int& head_dim              [[buffer(8)]],
    constant float& scale               [[buffer(9)]],
    threadgroup float* smem             [[threadgroup(0)]],
    uint2 tgpig                         [[threadgroup_position_in_grid]],
    uint2 tid2                          [[thread_position_in_threadgroup]],
    uint2 tg_size2                      [[threads_per_threadgroup]],
    uint simd_lane                      [[thread_index_in_simdgroup]],
    uint simd_id                        [[simdgroup_index_in_threadgroup]]
) {
    uint tid = tid2.x;
    uint tg_size = tg_size2.x;
    int head = int(tgpig.x);
    int q_idx = int(tgpig.y);
    int q_abs = start_pos + q_idx;
    int kv_head = head / (n_heads / n_kv_heads);

    device const float* q_vec = Q + q_idx * n_heads * head_dim + head * head_dim;

    int n_keys = q_abs + 1;

    // Compute scores
    for (uint k_pos = tid; k_pos < uint(n_keys); k_pos += tg_size) {
        device const half* k_vec = k_cache + k_pos * uint(n_kv_heads) * uint(head_dim) + uint(kv_head) * uint(head_dim);
        float score = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            score += q_vec[d] * float(k_vec[d]);
        }
        smem[k_pos] = score * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Softmax
    float local_max = -HUGE_VALF;
    for (uint pos = tid; pos < uint(n_keys); pos += tg_size) {
        local_max = max(local_max, smem[pos]);
    }
    local_max = simd_max(local_max);
    threadgroup float sv[32];
    if (simd_lane == 0) sv[simd_id] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0) {
        uint num_simds = (tg_size + 31) / 32;
        local_max = (simd_lane < num_simds) ? sv[simd_lane] : -HUGE_VALF;
        local_max = simd_max(local_max);
    }
    threadgroup float s_max = -HUGE_VALF;
    if (tid == 0) s_max = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_sum = 0.0f;
    for (uint pos = tid; pos < uint(n_keys); pos += tg_size) {
        float val = exp(smem[pos] - s_max);
        smem[pos] = val;
        local_sum += val;
    }
    local_sum = simd_sum(local_sum);
    if (simd_lane == 0) sv[simd_id] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0) {
        uint num_simds = (tg_size + 31) / 32;
        local_sum = (simd_lane < num_simds) ? sv[simd_lane] : 0.0f;
        local_sum = simd_sum(local_sum);
    }
    threadgroup float s_sum_inv = 0.0f;
    if (tid == 0) s_sum_inv = (local_sum > 0.0f) ? (1.0f / local_sum) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pos = tid; pos < uint(n_keys); pos += tg_size) {
        smem[pos] *= s_sum_inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Weighted sum
    device float* out_vec = output + q_idx * n_heads * head_dim + head * head_dim;
    for (uint d = tid; d < uint(head_dim); d += tg_size) {
        float sum = 0.0f;
        for (int pos = 0; pos < n_keys; pos++) {
            device const half* v_vec = v_cache + uint(pos) * uint(n_kv_heads) * uint(head_dim) + uint(kv_head) * uint(head_dim);
            sum += smem[pos] * float(v_vec[d]);
        }
        out_vec[d] = sum;
    }
}

// ============================================================
// Copy to KV cache: float32 input -> float16 cache
// ============================================================

kernel void copy_to_kv_cache_kernel(
    device half* k_cache                [[buffer(0)]],
    device half* v_cache                [[buffer(1)]],
    device const float* k               [[buffer(2)]],
    device const float* v               [[buffer(3)]],
    constant int& seq_len               [[buffer(4)]],
    constant int& n_kv_heads            [[buffer(5)]],
    constant int& head_dim              [[buffer(6)]],
    constant int& start_pos             [[buffer(7)]],
    constant int& max_seq               [[buffer(8)]],
    uint idx                            [[thread_position_in_grid]]
) {
    int total = seq_len * n_kv_heads * head_dim;
    if (int(idx) >= total) return;

    int d = int(idx) % head_dim;
    int kv_head = (int(idx) / head_dim) % n_kv_heads;
    int seq = int(idx) / (head_dim * n_kv_heads);

    int cache_pos = start_pos + seq;
    if (cache_pos < max_seq) {
        int cache_idx = cache_pos * n_kv_heads * head_dim + kv_head * head_dim + d;
        k_cache[cache_idx] = half(k[idx]);
        v_cache[cache_idx] = half(v[idx]);
    }
}

)MSL";
