#include "model/transformer.h"
#include "core/device.h"
#include "inference/tokenizer.h"
#ifdef NT_ANE
#include "ane/vendor/ane_bridge.h"
#endif
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>

#ifdef NT_ANE
enum class PromptKind { Synthetic, Natural, AsciiRegression };
static std::vector<int> layer_token_counts(bool automatic, bool long_context = false, bool regression = false) {
    if (regression) return {255};
    if (long_context) return {255, 256, 257, 511, 512};
    return automatic ? std::vector<int>{7, 24, 28, 31, 32, 23, 24, 27, 28, 31, 33, 55, 56, 63, 65, 128}
                     : std::vector<int>{7, 31, 32, 33, 65, 128};
}
// Expected routing independently specifies cold requests, warmed requests and tails.
static constexpr int automatic_tokens[] = {0, 0, 0, 0, 32, 0, 0, 0, 28, 31, 32, 32, 56, 63, 64, 128};
static constexpr int long_tokens[] = {255, 256, 256, 511, 512};
// Reuse each loaded model across prompts and verify one-shot lazy compilation.
static std::vector<std::vector<float>> run_layers(const char* path, int layers, bool partial = true,
    bool unsupported = false, bool automatic = false, bool long_context = false, PromptKind kind = PromptKind::Synthetic) {
    std::string value = std::to_string(layers);
    setenv("NT_ANE_LAYERS", value.c_str(), 1);
    setenv("NT_ANE_PARTIAL_TILES", automatic ? "auto" : partial ? "1" : "0", 1);
    auto& device = nt::CUDADevice::instance();
    if (!device.init()) return {};
    nt::Transformer model;
    size_t attempts_before = nt::ane::FusedFFN::compilation_attempt_count();
    int compiled_before = ane_bridge_get_compile_count();
    const auto counts = layer_token_counts(automatic, long_context, kind == PromptKind::AsciiRegression);
    const int* expected_routing = long_context ? long_tokens : automatic_tokens;
    if (!model.load(path, (long_context ? 512 : *std::max_element(counts.begin(), counts.end())) + 4, false) || layers > model.config().n_layers) return {};
    if (nt::ane::FusedFFN::compilation_attempt_count() != attempts_before) {
        std::puts("FAIL: model load attempted ANE compilation"); return {};
    }
    std::vector<int> natural_ids;
    if (kind != PromptKind::Synthetic) {
        nt::Tokenizer tokenizer;
        tokenizer.init(model.vocab(), model.config().bos_token_id, model.config().eos_token_id);
        std::string paragraph =
            "A researcher records the temperature every morning and compares the results with the previous week. "
            "Explain which observations support a conclusion and which require another measurement.\n"
            "Pregunta: ¿Cómo distinguirías una tendencia de una variación aleatoria? "
            "Describe un ejemplo sencillo, indica sus límites y conserva las unidades de medida.\n"
            "Review this Python function and explain what happens for an empty list:\n"
            "def average(values):\n    if not values:\n        return None\n    return sum(values) / len(values)\n";
        if (kind == PromptKind::AsciiRegression) {
            // Preserve the input that exposed an L2 failure during initial fixture transfer.
            // Replace each non-ASCII code point once, not each UTF-8 byte.
            std::string ascii;
            for (unsigned char c : paragraph) {
                if (c < 128) ascii += char(c);
                else if ((c & 0xc0) != 0x80) ascii += '?';
            }
            paragraph = std::move(ascii);
        }
        std::string corpus;
        for (int i = 0; i < 8; ++i) corpus += paragraph + "Record " + std::to_string(i) + ".\n";
        natural_ids = tokenizer.encode(corpus);
        if (natural_ids.size() < size_t(*std::max_element(counts.begin(), counts.end()))) return {};
    }
    std::vector<std::vector<float>> results;
    bool eligible_seen = false;
    size_t case_index = 0;
    for (int count : counts) {
        int selected = automatic ? expected_routing[case_index++] : partial ? count : count / 32 * 32;
        std::vector<int> tokens(count);
        for (int i = 0; i < count; ++i) tokens[i] = kind != PromptKind::Synthetic ? natural_ids[i] : 1 + (i * 7) % 100;
        size_t before = nt::ane::FusedFFN::evaluation_count();
        size_t tokens_before = nt::ane::FusedFFN::evaluated_token_count();
        float* logits = model.forward(tokens.data(), count, 0);
        eligible_seen = eligible_seen || selected > 0;
        for (int step = 0; step <= 3; ++step) {
            if (step) {
                int token = 10 + step;
                logits = model.forward(&token, 1, count + step - 1);
            }
            results.emplace_back(model.config().vocab_size);
            nt_cuda_memcpy_d2h(results.back().data(), logits, results.back().size() * sizeof(float));
            size_t expected = !unsupported && selected > 0 ? size_t(layers) : 0;
            if (nt::ane::FusedFFN::evaluation_count() != before + expected) {
                std::puts("FAIL: requested ANE layers did not execute, or decode executed ANE");
                return {};
            }
            size_t expected_tokens = unsupported ? 0 : size_t(layers) * selected;
            if (nt::ane::FusedFFN::evaluated_token_count() != tokens_before + expected_tokens) {
                std::puts("FAIL: incorrect number of tokens sent to ANE"); return {};
            }
            size_t expected_attempts = eligible_seen ? size_t(layers) : 0;
            if (nt::ane::FusedFFN::compilation_attempt_count() != attempts_before + expected_attempts ||
                ane_bridge_get_compile_count() != compiled_before + (unsupported ? 0 : int(expected_attempts))) {
                std::puts("FAIL: ANE compiled too early, repeated compilation or failed to reuse a model"); return {};
            }
        }
    }
    return results;
}
#endif

static std::vector<float> run(const char* path, bool streaming, bool sequential, bool ane,
    const char* prompt = nullptr, int continuation = 0) {
    setenv("NT_ANE_LAYERS", ane ? "1" : "0", 1);
    setenv("NT_ANE_PARTIAL_TILES", "1", 1); // Force ANE even for short precision fixtures.
    auto& device = nt::CUDADevice::instance();
    if (!device.init()) return {};
    size_t free_before = device.free_vram();
    auto model = std::make_unique<nt::Transformer>();
    if (!model->load(path, 64, streaming)) return {};
    std::vector<int> tokens = {1, 7, 15, 19, 21, 35, 11};
    if (prompt) {
        nt::Tokenizer tokenizer;
        tokenizer.init(model->vocab(), model->config().bos_token_id, model->config().eos_token_id);
        tokens = tokenizer.encode(prompt);
    }
    if (tokens.size() < 2 || tokens.size() > 64) return {};
    float* logits = nullptr;
    if (sequential) {
        for (int i = 0; i < int(tokens.size()); ++i) logits = model->forward(tokens.data() + i, 1, i);
    } else logits = model->forward(tokens.data(), int(tokens.size()), 0);
    // Same teacher-forced tokens on both paths isolate propagation through KV
    // state from divergence caused by sampling different tokens.
    for (int step = 0; step < continuation; ++step) {
        int token = 11 + step;
        logits = model->forward(&token, 1, int(tokens.size()) + step);
    }
    std::vector<float> result(model->config().vocab_size);
    nt_cuda_memcpy_d2h(result.data(), logits, result.size() * sizeof(float));
    model.reset();
    device.synchronize();
    // Allow pipeline/runtime overhead, but catch autoreleased command buffers
    // retaining a model's weights across destruction (previously >1 GiB/load).
    if (device.free_vram() + (64ULL << 20) < free_before) {
        std::puts("FAIL: Metal buffers retained after model destruction"); return {};
    }
    return result;
}
static bool compare(const char* name, const std::vector<float>& ref, const std::vector<float>& actual, double tolerance) {
    if (ref.empty() || ref.size() != actual.size()) return false;
    double square_error = 0, square_ref = 0, square_actual = 0, dot = 0, max_error = 0;
    size_t top_ref = 0, top_actual = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(actual[i])) return false;
        double error = actual[i] - ref[i];
        square_error += error * error; square_ref += double(ref[i]) * ref[i];
        square_actual += double(actual[i]) * actual[i]; dot += double(actual[i]) * ref[i];
        if (ref[i] > ref[top_ref]) top_ref = i;
        if (actual[i] > actual[top_actual]) top_actual = i;
        max_error = std::fmax(max_error, std::fabs(error));
    }
    double relative = std::sqrt(square_error / std::fmax(square_ref, 1e-30));
    double cosine = dot / std::sqrt(square_ref * square_actual);
    std::printf("%s relative L2=%g max abs=%g cosine=%g top1=%zu/%zu\n", name, relative, max_error, cosine, top_ref, top_actual);
    return relative < tolerance && cosine > .999 && top_ref == top_actual;
}
int main(int argc, char** argv) {
    bool fallback = argc == 3 && std::string(argv[1]) == "--ane-fallback";
    bool regression = argc == 3 && std::string(argv[1]) == "--ane-regression";
    bool long_context = regression || (argc == 3 && std::string(argv[1]) == "--ane-long");
    bool automatic = long_context || (argc == 3 && std::string(argv[1]) == "--ane-auto");
    const char* path = std::getenv(fallback ? "NT_TEST_Q4_MODEL" : "NT_TEST_MODEL");
    if (!path) { std::puts("SKIP: set NT_TEST_MODEL (Q8) or NT_TEST_Q4_MODEL (fallback test)"); return 77; }
#ifdef NT_ANE
    if (argc == 3 && (std::string(argv[1]) == "--ane-layers" || std::string(argv[1]) == "--ane-policy" || fallback || automatic)) {
        bool policy = automatic || fallback || std::string(argv[1]) == "--ane-policy";
        int layers = std::atoi(argv[2]);
        if (layers < 1 || layers > 32) return 1;
        bool passed = true;
        for (int fixture = 0; fixture < (long_context && !regression ? 2 : 1); ++fixture) {
            PromptKind kind = regression ? PromptKind::AsciiRegression : fixture ? PromptKind::Natural : PromptKind::Synthetic;
            auto reference = run_layers(path, 0, true, false, automatic, long_context, kind);
            auto actual = run_layers(path, layers, !policy, fallback, automatic, long_context, kind);
            if (reference.empty() || actual.size() != reference.size()) return 1;
            size_t index = 0;
            for (int count : layer_token_counts(automatic, long_context, regression)) for (int step = 0; step <= 3; ++step) {
                std::string label = "ANE layers=" + std::to_string(layers) + " tokens=" + std::to_string(count)
                    + " decode=" + std::to_string(step);
                if (long_context) label += regression ? " fixture=ascii-regression" : fixture ? " fixture=natural" : " fixture=synthetic";
                passed = compare(label.c_str(), reference[index], actual[index], .005) && passed;
                bool bypass = fallback || (automatic ? (long_context ? long_tokens : automatic_tokens)[index / 4] == 0 : policy && count < 32);
                if (bypass && reference[index] != actual[index]) {
                    std::puts("FAIL: Metal bypass/fallback must match Metal exactly");
                    passed = false;
                }
                ++index;
            }
        }
        return passed ? 0 : 1;
    }
#endif
    if (argc != 1) return 1;
    auto ref = run(path, false, true, false);
    if (!compare("batched prefill vs sequential", ref, run(path, false, false, false), .003)) return 1;
    // Force disk/staging paths even for a small resident model.
    setenv("GPUNVME_MAX_VRAM_LAYERS", "0", 1);
    setenv("GPUNVME_MAX_RAM_LAYERS", "0", 1);
    if (!compare("streamed vs resident", ref, run(path, true, false, false), .003)) return 1;
#ifdef NT_ANE
    size_t attempts = nt::ane::FusedFFN::compilation_attempt_count();
    if (!compare("streaming ignores requested ANE layers", ref, run(path, true, false, true), .003) ||
        nt::ane::FusedFFN::compilation_attempt_count() != attempts) return 1;
    size_t before = nt::ane::FusedFFN::evaluation_count();
    // This opt-in backend computes gate/up in FP16. Require the same greedy
    // decision and cosine > .999, and separately bound/report relative L2.
    if (!compare("ANE projections vs Metal (approximate FP16)", ref, run(path, false, false, true), .005)) return 1;
    if (nt::ane::FusedFFN::evaluation_count() <= before) { std::puts("FAIL: ANE did not execute; use Q8_0/F16/F32 weights"); return 1; }
    for (const char* prompt : {"The capital of France is", "Explain why the sky appears blue.",
        "One two three four five six seven eight nine ten. One two three four five six seven eight nine ten. One two three four five six seven eight nine ten."}) {
        auto baseline = run(path, false, false, false, prompt);
        before = nt::ane::FusedFFN::evaluation_count();
        if (!compare(prompt, baseline, run(path, false, false, true, prompt), .005) ||
            nt::ane::FusedFFN::evaluation_count() <= before) return 1;
    }
    const char* prompt = "The capital of France is";
    auto continued = run(path, false, false, false, prompt, 3);
    before = nt::ane::FusedFFN::evaluation_count();
    if (!compare("3 decode steps after ANE prefill", continued, run(path, false, false, true, prompt, 3), .005) ||
        nt::ane::FusedFFN::evaluation_count() <= before) return 1;
#endif
    return 0;
}
