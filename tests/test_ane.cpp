#include "ane/ffn.h"
#include "core/device.h"
#include "ane/vendor/ane_bridge.h"
#include <vector>
#include <cmath>
#include <cstdio>
#include <limits>
#include <algorithm>

int main() {
    if (ane_bridge_init() != 0) { std::puts("SKIP: private ANE runtime unavailable"); return 77; }
    nt::ane::FusedFFN::set_profiling(true);
    if (!nt::CUDADevice::instance().init()) return 1;
    nt::ane::FusedFFN::synchronize_inputs();
    constexpr int hidden = 64, intermediate = 128, tokens = 35;
    std::vector<float> gate(hidden * intermediate), up(gate.size()), down(gate.size());
    for (size_t i = 0; i < gate.size(); ++i) {
        gate[i] = std::sin(float(i) * .37f) * .07f;
        up[i] = std::cos(float(i) * .19f) * .06f;
        down[i] = std::sin(float(i) * .11f) * .05f;
    }
    if (nt::ane::FusedFFN::create(gate.data(), up.data(), down.data(), nt::DType::F32,
        nt::DType::F32, nt::DType::F32, -1, intermediate)) return 1;
    if (ane_bridge_write_input(nullptr, 0, gate.data(), sizeof(float))) return 1;
    auto ffn = nt::ane::FusedFFN::create(gate.data(), up.data(), down.data(), nt::DType::F32,
        nt::DType::F32, nt::DType::F32, hidden, intermediate);
    if (!ffn) { std::puts("FAIL: ANE compilation"); return 1; }
    float max_error = 0.f;
    for (int iteration = 0; iteration < 3; ++iteration) {
        std::vector<float> input(tokens * hidden), expected(input.size());
        for (size_t i = 0; i < input.size(); ++i) input[i] = std::sin(float(i + iteration * 117) * .13f);
        for (int t = 0; t < tokens; ++t) {
            std::vector<float> act(intermediate);
            for (int r = 0; r < intermediate; ++r) {
                float g = 0, u = 0;
                for (int k = 0; k < hidden; ++k) {
                    g += gate[r * hidden + k] * input[t * hidden + k];
                    u += up[r * hidden + k] * input[t * hidden + k];
                }
                act[r] = g / (1 + std::exp(-g)) * u;
            }
            for (int r = 0; r < hidden; ++r)
                for (int k = 0; k < intermediate; ++k)
                    expected[t * hidden + r] += down[r * intermediate + k] * act[k];
        }
        if (!ffn->forward(input.data(), input.data(), tokens)) return 1;
        for (size_t i = 0; i < input.size(); ++i) {
            float error = std::fabs(input[i] - expected[i]);
            max_error = std::fmax(error, max_error);
            if (!std::isfinite(input[i]) || error > .002f + .015f * std::fabs(expected[i])) {
                std::printf("FAIL: index=%zu expected=%g actual=%g\n", i, expected[i], input[i]); return 1;
            }
        }
    }
    std::vector<float> invalid(hidden, 1.f), output(hidden, 123.f);
    invalid[0] = std::numeric_limits<float>::infinity();
    if (ffn->forward(output.data(), invalid.data(), 1) || output[0] != 123.f) return 1;
    std::printf("PASS: fused ANE FFN, 35 tokens, 3 changing inputs, alias-safe, max abs error=%g\n", max_error);
    auto pair = nt::ane::FusedFFN::create(gate.data(), up.data(), nullptr, nt::DType::F32,
        nt::DType::F32, nt::DType::F32, hidden, intermediate, nt::ane::FusedFFN::Output::Projections);
    if (!pair) return 1;
    for (int count : {1, 31, 32, 33, 65, 7, 32}) {
        // Larger output aliases the input; compare both channels across tile boundaries.
        std::vector<float> values(count * 2 * intermediate), original(count * hidden);
        for (size_t i = 0; i < original.size(); ++i) values[i] = original[i] = std::sin(float(i + count) * .13f);
        if (!pair->forward(values.data(), values.data(), count)) return 1;
        std::vector<float> planar(values.size());
        std::copy(original.begin(), original.end(), planar.begin());
        if (!pair->forward_projections(planar.data(), planar.data(), count)) return 1;
        const size_t half = size_t(count) * intermediate;
        std::vector<float> split_output(values.size() + 17, 123.f);
        std::copy(original.begin(), original.end(), split_output.begin());
        if (!pair->forward_projections(split_output.data(), split_output.data() + half + 17,
            split_output.data(), count)) return 1;
        for (size_t i = 0; i < half; ++i) {
            if (split_output[i] != planar[i] || split_output[half + 17 + i] != planar[half + i]) return 1;
        }
        for (size_t i = half; i < half + 17; ++i) if (split_output[i] != 123.f) return 1;
        auto saved_split = split_output;
        if (pair->forward_projections(split_output.data(), split_output.data() + 1, original.data(), count) ||
            split_output != saved_split) return 1;
        double error2 = 0, reference2 = 0;
        for (int t = 0; t < count; ++t) for (int c = 0; c < 2 * intermediate; ++c) {
            const auto& weights = c < intermediate ? gate : up;
            double expected = 0;
            for (int k = 0; k < hidden; ++k)
                expected += double(weights[(c % intermediate) * hidden + k]) * original[t * hidden + k];
            float actual = values[t * 2 * intermediate + c];
            float split = planar[(size_t(c / intermediate) * count + t) * intermediate + c % intermediate];
            if (!std::isfinite(split) || std::fabs(split - actual) > 1e-6f) return 1;
            if (!std::isfinite(actual)) return 1;
            error2 += (actual - expected) * (actual - expected);
            reference2 += expected * expected;
        }
        double relative = std::sqrt(error2 / reference2);
        std::printf("ANE gate/up tokens=%d relative L2=%g\n", count, relative);
        if (relative > .005) return 1;
    }
    // Fail on a later tile after successful evaluations: neither output layout
    // may publish a partial result, including when input aliases the output.
    for (int layout : {0, 1, 2}) {
        std::vector<float> values(65 * 2 * intermediate, 1.f);
        values[64 * hidden] = std::numeric_limits<float>::infinity();
        auto saved = values;
        size_t before = nt::ane::FusedFFN::evaluation_count();
        bool ok = layout == 2 ? pair->forward_projections(values.data(), values.data() + 65 * intermediate, values.data(), 65)
            : layout == 1 ? pair->forward_projections(values.data(), values.data(), 65)
                          : pair->forward(values.data(), values.data(), 65);
        if (ok || values != saved || nt::ane::FusedFFN::evaluation_count() != before) return 1;
        values[64 * hidden] = 1.f;
        if (!pair->forward_projections(values.data(), values.data(), 65)) return 1;
    }
    if (ffn->forward_projections(output.data(), invalid.data(), 1) || output[0] != 123.f) return 1;
    std::puts("PASS: planar projections, scratch reuse, aliasing and later-tile failure atomicity");
    // Exercise both scaling guards with exactly representable diagonal weights:
    // 1000*16 fits FP16 but 8*1000*16 overflows; 5000*16 overflows at input.
    std::fill(gate.begin(), gate.end(), 0.f);
    for (int c = 0; c < intermediate; ++c) gate[c * hidden + c % hidden] = 8.f;
    auto scaled = nt::ane::FusedFFN::create(gate.data(), gate.data(), nullptr,
        nt::DType::F32, nt::DType::F32, nt::DType::F32, hidden, intermediate,
        nt::ane::FusedFFN::Output::Projections);
    if (!scaled) return 1;
    for (float value : {1.f, 1000.f, 5000.f, 20000.f}) {
        std::vector<float> input(33 * hidden, value), result(33 * 2 * intermediate, 123.f);
        bool ok = scaled->forward_projections(result.data(), input.data(), 33);
        std::printf("ANE scaling input=%g success=%d first=%g expected=%g\n", value, int(ok), result[0], value * 8.f);
        if (value == 20000.f || (value == 5000.f && !ok)) {
            // Some runtimes also reject the large native-scale projection.
            // The engine must receive an atomic failure so Metal can compute it.
            if (ok || !std::all_of(result.begin(), result.end(), [](float v) { return v == 123.f; })) return 1;
        } else {
            if (!ok) return 1;
            for (float v : result) if (v != value * 8.f) return 1;
        }
    }
    std::puts("PASS: projection scaling input guard, output-overflow retry and atomic failure");
    // Identical programs can share private-runtime cache identifiers. Releasing
    // one handle must not invalidate another live handle or its next evaluation.
    for (int iteration = 0; iteration < 3; ++iteration) {
        auto twin = nt::ane::FusedFFN::create(gate.data(), gate.data(), nullptr,
            nt::DType::F32, nt::DType::F32, nt::DType::F32, hidden, intermediate,
            nt::ane::FusedFFN::Output::Projections);
        if (!twin) return 1;
        std::vector<float> input(33 * hidden, float(iteration + 1)), result(33 * 2 * intermediate);
        if (!twin->forward_projections(result.data(), input.data(), 33)) return 1;
        twin.reset();
        if (!scaled->forward_projections(result.data(), input.data(), 33)) return 1;
        for (float value : result) if (value != float(iteration + 1) * 8.f) return 1;
    }
    std::puts("PASS: identical programs survive sibling destruction and recompilation");
    auto profile = nt::ane::FusedFFN::profile();
    if (profile.metal_waits != 1 || profile.metal_wait_ms <= 0) return 1;
    if (profile.tile_evaluations < nt::ane::FusedFFN::evaluation_count() ||
        profile.compilation_ms <= 0 || profile.weights_ms <= 0 || profile.bridge_compile_ms <= 0 ||
        profile.evaluate_ms <= 0 || profile.input_ms <= 0 || profile.output_ms <= 0) return 1;
    nt::ane::FusedFFN::set_profiling(false);
    nt::ane::FusedFFN::synchronize_inputs();
    if (nt::ane::FusedFFN::profile().metal_wait_ms != profile.metal_wait_ms ||
        nt::ane::FusedFFN::profile().metal_waits != profile.metal_waits) return 1;
    std::vector<float> profile_input(hidden, 1.f), profile_output(2 * intermediate);
    if (!pair->forward_projections(profile_output.data(), profile_input.data(), 1) ||
        nt::ane::FusedFFN::profile().tile_evaluations != profile.tile_evaluations) return 1;
    nt::ane::FusedFFN::set_profiling(true);
    if (nt::ane::FusedFFN::profile().tile_evaluations || nt::ane::FusedFFN::profile().compilation_ms) return 1;
    if (nt::ane::FusedFFN::profile().metal_waits || nt::ane::FusedFFN::profile().metal_wait_ms) return 1;
    nt::ane::FusedFFN::set_profiling(false);
    std::puts("PASS: optional profiling, stop and reset");
    return 0;
}
