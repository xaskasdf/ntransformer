#pragma once
#include "core/types.h"
#include <memory>

namespace nt::ane {
// Experimental synchronous ANE SwiGLU. Weights are immutable after compilation.
// Input is [tokens,hidden] FP32. Output has hidden channels for Full,
// intermediate channels for Gated, or 2*intermediate for Projections (gate,up).
// Calls are serialized. The runtime packs channel-major FP16 tiles.
// Projections split the reduction in two when hidden is divisible by 64;
// the host adds partial outputs in FP32 before publishing gate/up.
class FusedFFN {
public:
    static constexpr int tile_tokens = 32;
    enum class PrefillPolicy { Automatic, FullTiles, AllTiles };
    static PrefillPolicy prefill_policy(); // Captures NT_ANE_PARTIAL_TILES: auto (default), 0, 1.
    static int prefill_tokens(int tokens, PrefillPolicy policy, bool compiled);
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
    struct Profile {
        double metal_wait_ms = 0;
        size_t metal_waits = 0;
        double compilation_ms = 0, weights_ms = 0, bridge_compile_ms = 0;
        double input_ms = 0, write_ms = 0, evaluate_ms = 0, read_ms = 0, output_ms = 0;
        size_t tile_evaluations = 0; // Includes retries and padded tiles.
    };
    // Optional host-wall-clock diagnostics. Enabling resets totals; disabling preserves them.
    // Compilation includes weights and bridge_compile; these fields must not be added together.
    static void set_profiling(bool enabled);
    static Profile profile();
    struct ScratchUsage {
        size_t input_bytes, output_bytes, result_bytes, programs;
    };
    // Allocated CPU staging capacity shared under runtime_mutex, not IOSurface memory.
    static ScratchUsage scratch_usage();
    // Complete preceding Metal work before CPU/ANE access; optionally profile the wait.
    static void synchronize_inputs();
    FusedFFN(const FusedFFN&) = delete;
    FusedFFN& operator=(const FusedFFN&) = delete;
private:
    FusedFFN() = default;
    bool forward_impl(float* output, const float* input, int tokens, bool planar, float* up = nullptr);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
