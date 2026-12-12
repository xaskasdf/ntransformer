#include "model/transformer.h"
#include "core/device.h"
#ifdef NT_ANE
#include "ane/ffn.h"
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

// Hardware benchmark, deliberately not a CTest: NT_TEST_MODEL selects a small
// Llama GGUF and NT_ANE_LAYERS selects the backend. Loading/compilation is timed
// separately; every sample includes GPU completion, but excludes logits copying.
int main(int argc, char** argv) {
    const char* path = std::getenv("NT_TEST_MODEL");
    int count = argc > 1 ? std::atoi(argv[1]) : 32;
    int repeats = argc > 2 ? std::atoi(argv[2]) : 9;
    if (!path || count < 2 || count > 512 || repeats < 3 || repeats > 100) {
        std::puts("Usage: NT_TEST_MODEL=model.gguf NT_ANE_LAYERS=0|1 benchmark_apple [tokens:2..512] [repeats:3..100]");
        return 1;
    }
    using Clock = std::chrono::steady_clock;
    auto& device = nt::CUDADevice::instance();
    if (!device.init()) return 1;
    auto start = Clock::now();
    nt::Transformer model;
    if (!model.load(path, count, false)) return 1;
    device.synchronize();
    double load_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    std::vector<int> tokens(count);
    for (int i = 0; i < count; ++i) tokens[i] = 1 + (i * 7) % 100;
    std::vector<double> times;
#ifdef NT_ANE
    size_t before = nt::ane::FusedFFN::evaluation_count();
#endif
    float* logits = nullptr;
    for (int i = -2; i < repeats; ++i) {
        start = Clock::now();
        logits = model.forward(tokens.data(), count, 0);
        device.synchronize();
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        if (i >= 0) times.push_back(ms);
    }
    std::vector<float> result(model.config().vocab_size);
    nt_cuda_memcpy_d2h(result.data(), logits, result.size() * sizeof(float));
    for (float value : result) if (!std::isfinite(value)) return 1;
    size_t evaluations = 0;
    const char* layers = std::getenv("NT_ANE_LAYERS");
    int requested = layers ? std::atoi(layers) : 0;
#ifdef NT_ANE
    evaluations = nt::ane::FusedFFN::evaluation_count() - before;
#endif
    if (requested > 0 && evaluations != size_t(requested) * (repeats + 2)) {
        std::puts("FAIL: requested ANE layers did not execute every prefill");
        return 1;
    }
    std::sort(times.begin(), times.end());
    std::printf("BENCH tokens=%d layers=%d repeats=%d load_ms=%.3f min_ms=%.3f median_ms=%.3f p90_ms=%.3f ane_evaluations=%zu\n",
        count, requested, repeats, load_ms, times.front(), times[times.size() / 2],
        times[size_t(std::ceil(.9 * times.size())) - 1], evaluations);
}
