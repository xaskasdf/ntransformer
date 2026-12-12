#pragma once
#include "core/types.h"
#include <memory>

namespace nt::ane {
// Experimental synchronous ANE SwiGLU. Weights are immutable after compilation.
// Input is [tokens,hidden] FP32. Output has hidden channels for Full,
// intermediate channels for Gated, or 2*intermediate for Projections (gate,up).
// Calls are serialized. The runtime packs channel-major FP16 tiles.
class FusedFFN {
public:
    static constexpr int tile_tokens = 32;
    enum class Output { Full, Gated, Projections };
    static std::shared_ptr<FusedFFN> create(const void* gate, const void* up, const void* down,
        DType gate_type, DType up_type, DType down_type, int hidden, int intermediate,
        Output output = Output::Full);
    ~FusedFFN();
    bool forward(float* output, const float* input, int tokens);
    // Projections only: contiguous [gate tokens*intermediate, up tokens*intermediate]
    // for the Metal FFN workspace. Input/output may alias; failure leaves output unchanged.
    bool forward_projections(float* output, const float* input, int tokens);
    // Separate, non-overlapping gate/up destinations; either may alias input.
    bool forward_projections(float* gate, float* up, const float* input, int tokens);
    static size_t evaluation_count();
    static size_t evaluated_token_count(); // Successful calls, excluding padded tile positions.
    static size_t compilation_attempt_count(); // Includes unsupported/rejected programs.
    FusedFFN(const FusedFFN&) = delete;
    FusedFFN& operator=(const FusedFFN&) = delete;
private:
    FusedFFN() = default;
    bool forward_impl(float* output, const float* input, int tokens, bool planar, float* up = nullptr);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
