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
#include <cstring>
#include <vector>
#include <memory>
#include <mach/mach.h>

static bool report_memory(const char* phase) {
    task_vm_info_data_t info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS ||
        count < TASK_VM_INFO_REV3_COUNT || info.ledger_phys_footprint_peak < 0) {
        std::puts("FAIL: TASK_VM_INFO with footprint peak is unavailable"); return false;
    }
    std::printf("MEMORY phase=%s footprint_bytes=%llu peak_footprint_bytes=%llu resident_bytes=%llu\n",
        phase, (unsigned long long)info.phys_footprint,
        (unsigned long long)info.ledger_phys_footprint_peak, (unsigned long long)info.resident_size);
#ifdef NT_ANE
    auto scratch = nt::ane::FusedFFN::scratch_usage();
    std::printf("SCRATCH phase=%s input_bytes=%zu output_bytes=%zu result_bytes=%zu programs=%zu\n",
        phase, scratch.input_bytes, scratch.output_bytes, scratch.result_bytes, scratch.programs);
#endif
    return true;
}

// Hardware benchmark, deliberately not a CTest: NT_TEST_MODEL selects a small
// Llama GGUF and NT_ANE_LAYERS selects the backend. Report load, first prefill
// (including lazy compilation), and warmed samples with GPU completion separately.
int main(int argc, char** argv) {
    const char* path = std::getenv("NT_TEST_MODEL");
    int count = argc > 1 ? std::atoi(argv[1]) : 32;
    int repeats = argc > 2 ? std::atoi(argv[2]) : 9;
    bool profile = false, prime = false, memory = false, bad_option = false;
    for (int i = 3; i < argc; ++i) {
        if (std::strcmp(argv[i], "--profile") == 0) profile = true;
        else if (std::strcmp(argv[i], "--prime-ane") == 0) prime = true;
        else if (std::strcmp(argv[i], "--memory") == 0) memory = true;
        else bad_option = true;
    }
    const char* layers = std::getenv("NT_ANE_LAYERS");
    int requested = layers ? std::atoi(layers) : 0;
    if (!path || count < 2 || count > 512 || repeats < 3 || repeats > 100 || bad_option || (prime && requested <= 0)) {
        std::puts("Usage: NT_TEST_MODEL=model.gguf NT_ANE_LAYERS=N benchmark_apple [tokens:2..512] [repeats:3..100] [--profile] [--prime-ane] [--memory]");
        return 1;
    }
#ifdef NT_ANE
    nt::ane::FusedFFN::set_profiling(profile);
#else
    if (profile || prime) { std::puts("FAIL: ANE diagnostics require USE_ANE=ON"); return 1; }
#endif
    using Clock = std::chrono::steady_clock;
    auto& device = nt::CUDADevice::instance();
    if (!device.init()) return 1;
    if (memory && !report_memory("device")) return 1;
#ifdef NT_ANE
    size_t attempts_before = nt::ane::FusedFFN::compilation_attempt_count();
#endif
    auto start = Clock::now();
    auto model = std::make_unique<nt::Transformer>();
    if (!model->load(path, prime ? std::max(count, 32) : count, false)) return 1;
    device.synchronize();
    double load_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    if (memory && !report_memory("loaded")) return 1;
#ifdef NT_ANE
    if (nt::ane::FusedFFN::compilation_attempt_count() != attempts_before) {
        std::puts("FAIL: model load attempted ANE compilation"); return 1;
    }
#endif
    std::vector<int> tokens(count);
    for (int i = 0; i < count; ++i) tokens[i] = 1 + (i * 7) % 100;
    double prime_ms = 0;
#ifdef NT_ANE
    if (prime) {
        std::vector<int> prime_tokens(32);
        for (int i = 0; i < 32; ++i) prime_tokens[i] = 1 + (i * 7) % 100;
        size_t prime_before = nt::ane::FusedFFN::evaluation_count();
        start = Clock::now();
        model->forward(prime_tokens.data(), 32, 0);
        device.synchronize();
        prime_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        if (memory && !report_memory("primed")) return 1;
        if (nt::ane::FusedFFN::evaluation_count() != prime_before + size_t(requested)) {
            std::puts("FAIL: priming did not execute all requested ANE layers"); return 1;
        }
    }
#endif
    std::vector<double> times;
#ifdef NT_ANE
    size_t before = nt::ane::FusedFFN::evaluation_count();
    size_t tokens_before = nt::ane::FusedFFN::evaluated_token_count();
#endif
    float* logits = nullptr;
    double first_prefill_ms = 0, second_prefill_ms = 0;
    for (int i = -2; i < repeats; ++i) {
        start = Clock::now();
        logits = model->forward(tokens.data(), count, 0);
        device.synchronize();
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        if (i == -2) first_prefill_ms = ms;
        if (i == -1) second_prefill_ms = ms;
        if (i >= 0) times.push_back(ms);
        if (i == -2 && memory && !report_memory("first_prefill")) return 1;
    }
    if (memory && !report_memory("steady")) return 1;
    std::vector<float> result(model->config().vocab_size);
    nt_cuda_memcpy_d2h(result.data(), logits, result.size() * sizeof(float));
    for (float value : result) if (!std::isfinite(value)) return 1;
    size_t evaluations = 0;
    size_t evaluated_tokens = 0;
    size_t compilation_attempts = 0;
    const char* partial_env = std::getenv("NT_ANE_PARTIAL_TILES");
    bool partial = partial_env && std::strcmp(partial_env, "1") == 0;
    bool automatic = !partial_env || std::strcmp(partial_env, "auto") == 0;
    int ane_tokens = 0;
#ifdef NT_ANE
    // Short-only benchmarks never compile implicitly. Explicit priming reports
    // its cost separately and includes it in the cold total.
    if (requested > 0) ane_tokens = nt::ane::FusedFFN::prefill_tokens(
        count, nt::ane::FusedFFN::prefill_policy(), prime);
    evaluations = nt::ane::FusedFFN::evaluation_count() - before;
    evaluated_tokens = nt::ane::FusedFFN::evaluated_token_count() - tokens_before;
    compilation_attempts = nt::ane::FusedFFN::compilation_attempt_count() - attempts_before;
#else
    if (requested > 0) { std::puts("FAIL: benchmark was built without ANE"); return 1; }
#endif
    size_t expected = ane_tokens > 0 ? size_t(requested) * (repeats + 2) : 0;
    if (evaluations != expected) {
        std::puts("FAIL: ANE execution count does not match the selected prefill policy");
        return 1;
    }
    if (evaluated_tokens != size_t(ane_tokens) * requested * (repeats + 2)) {
        std::puts("FAIL: ANE token count does not match the selected prefill policy"); return 1;
    }
    if (compilation_attempts != (ane_tokens > 0 || prime ? size_t(requested) : 0)) {
        std::puts("FAIL: lazy compilation count does not match the selected prefill policy"); return 1;
    }
    std::sort(times.begin(), times.end());
    std::printf("BENCH tokens=%d layers=%d repeats=%d load_ms=%.3f min_ms=%.3f median_ms=%.3f p90_ms=%.3f ane_evaluations=%zu ane_tokens=%d partial_tiles=%d first_prefill_ms=%.3f second_prefill_ms=%.3f cold_total_ms=%.3f compilation_attempts=%zu auto_policy=%d primed=%d prime_ms=%.3f\n",
        count, requested, repeats, load_ms, times.front(), times[times.size() / 2],
        times[size_t(std::ceil(.9 * times.size())) - 1], evaluations, ane_tokens, int(partial),
        first_prefill_ms, second_prefill_ms, load_ms + prime_ms + first_prefill_ms, compilation_attempts,
        int(automatic), int(prime), prime_ms);
#ifdef NT_ANE
    if (profile) {
        auto p = nt::ane::FusedFFN::profile();
        for (double value : {p.metal_wait_ms, p.compilation_ms, p.weights_ms, p.bridge_compile_ms, p.input_ms,
            p.write_ms, p.evaluate_ms, p.read_ms, p.output_ms})
            if (!std::isfinite(value) || value < 0) return 1;
        size_t tiles = evaluations * ((ane_tokens + 31) / 32);
        if (prime) tiles += requested;
        if (p.tile_evaluations < tiles || (!tiles && p.tile_evaluations)) return 1;
        if (p.metal_waits != evaluations + (prime ? size_t(requested) : 0)) return 1;
        std::printf("PROFILE compilation_ms=%.3f weights_ms=%.3f bridge_compile_ms=%.3f input_ms=%.3f write_ms=%.3f evaluate_ms=%.3f read_ms=%.3f output_ms=%.3f tile_evaluations=%zu metal_wait_ms=%.3f metal_waits=%zu\n",
            p.compilation_ms, p.weights_ms, p.bridge_compile_ms, p.input_ms, p.write_ms,
            p.evaluate_ms, p.read_ms, p.output_ms, p.tile_evaluations, p.metal_wait_ms, p.metal_waits);
    }
#endif
    model.reset();
    device.synchronize();
    if (memory && !report_memory("destroyed")) return 1;
}
