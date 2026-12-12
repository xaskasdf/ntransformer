#include "ane/ffn.h"
#include "ane/vendor/ane_bridge.h"
#include <vector>
#include <cmath>
#include <cstdio>
#include <limits>

int main() {
    if (ane_bridge_init() != 0) { std::puts("SKIP: private ANE runtime unavailable"); return 77; }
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
    return 0;
}
