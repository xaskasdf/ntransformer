#pragma once
#include "core/types.h"
#include <memory>

namespace nt::ane {
// Experimental synchronous ANE SwiGLU. Weights are immutable after compilation.
// Input is [tokens,hidden] FP32. Output is [tokens,hidden] with fuse_down=true,
// or [tokens,intermediate] otherwise; the latter retains down in Metal.
// Calls are serialized. The runtime packs channel-major FP16 tiles.
class FusedFFN {
public:
    static std::shared_ptr<FusedFFN> create(const void* gate, const void* up, const void* down,
        DType gate_type, DType up_type, DType down_type, int hidden, int intermediate, bool fuse_down = true);
    ~FusedFFN();
    bool forward(float* output, const float* input, int tokens);
    static size_t evaluation_count();
    FusedFFN(const FusedFFN&) = delete;
    FusedFFN& operator=(const FusedFFN&) = delete;
private:
    FusedFFN() = default;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
