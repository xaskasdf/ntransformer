#include "ffn.h"
#include "core/device.h"
#include "vendor/ane_bridge.h"
#import <Foundation/Foundation.h>
#include <cmath>
#include <cstring>
#include <mutex>
#include <vector>
#include <algorithm>
#include <chrono>
#include <cstdlib>

namespace nt::ane {
namespace {
constexpr int spatial = FusedFFN::tile_tokens; // 64-byte rows: no compact single-token IOSurfaces
std::recursive_mutex runtime_mutex;
size_t evaluations = 0;
size_t evaluated_tokens = 0;
size_t compilation_attempts = 0;
bool profiling = false;
FusedFFN::Profile profile_data;
struct Scratch {
    std::vector<__fp16> input, output;
    std::vector<float> result;
};
Scratch scratch; // One call at a time under runtime_mutex; never exposed to callers.
size_t live_programs = 0;
class ProfileScope {
    using Clock = std::chrono::steady_clock;
    double* total_;
    Clock::time_point start_;
public:
    explicit ProfileScope(double& total) : total_(profiling ? &total : nullptr),
        start_(total_ ? Clock::now() : Clock::time_point{}) {}
    ~ProfileScope() {
        if (total_) *total_ += std::chrono::duration<double, std::milli>(Clock::now() - start_).count();
    }
};
float half_value(uint16_t bits) {
    __fp16 value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}
std::vector<float> unpack(const void* weights, DType type, size_t count) {
    if (!weights || (type != DType::F32 && type != DType::F16 && type != DType::Q8_0)) return {};
    if (type == DType::Q8_0 && count % 32) return {};
    std::vector<float> result(count);
    for (size_t i = 0; i < count; ++i) {
        if (type == DType::F32) result[i] = static_cast<const float*>(weights)[i];
        else if (type == DType::F16) result[i] = half_value(static_cast<const uint16_t*>(weights)[i]);
        else {
            const auto* block = static_cast<const uint8_t*>(weights) + (i / 32) * 34;
            uint16_t scale; std::memcpy(&scale, block, 2);
            result[i] = half_value(scale) * reinterpret_cast<const int8_t*>(block + 2)[i % 32];
        }
        if (!std::isfinite(result[i]) || std::fabs(result[i]) > 65504.f) return {};
    }
    return result;
}
NSString* conv(NSString* output, NSString* input, NSString* weight, int out, int in) {
    return [NSString stringWithFormat:
        @"tensor<fp16, [%d,%d,1,1]> %@ = const()[name=string(\"%@\"), val=tensor<fp16, [%d,%d,1,1]>(BLOBFILE(path=string(\"@model_path/weights/%@.bin\"), offset=uint64(64)))];\n"
         "tensor<fp16, [1,%d,1,%d]> %@ = conv(dilations=d, groups=g, pad=p, pad_type=pt, strides=s, weight=%@, x=%@)[name=string(\"%@\")];\n",
        out,in,weight,weight,out,in,weight,out,spatial,output,weight,input,output];
}
}
struct FusedFFN::Impl {
    ANEKernelHandle* kernel = nullptr;
    int hidden = 0, outputs = 0;
    Output mode = Output::Full;
    Impl() { ++live_programs; }
    ~Impl() {
        ane_bridge_free(kernel);
        if (--live_programs == 0) scratch = {}; // Release capacity, not just logical sizes.
    }
};
FusedFFN::~FusedFFN() {
    std::lock_guard<std::recursive_mutex> lock(runtime_mutex);
    impl_.reset();
}
FusedFFN::PrefillPolicy FusedFFN::prefill_policy() {
    const char* value = std::getenv("NT_ANE_PARTIAL_TILES");
    if (!value || std::strcmp(value, "auto") == 0) return PrefillPolicy::Automatic;
    return std::strcmp(value, "1") == 0 ? PrefillPolicy::AllTiles : PrefillPolicy::FullTiles;
}
int FusedFFN::prefill_tokens(int tokens, PrefillPolicy policy, bool compiled) {
    if (tokens <= 1) return 0; // Decode never compiles or evaluates ANE.
    if (policy == PrefillPolicy::AllTiles) return tokens;
    const int full = tokens / tile_tokens * tile_tokens;
    const int tail = tokens - full;
    // M3 measurements after the blocked output transpose. Avoid compiling for
    // a short request alone; reuse a live program when that cost is already paid.
    if (policy == PrefillPolicy::Automatic &&
        ((full > 0 && tail >= 24) || (compiled && full == 0 && tail >= 28))) return tokens;
    return full;
}
size_t FusedFFN::evaluation_count() {
    std::lock_guard<std::recursive_mutex> lock(runtime_mutex);
    return evaluations;
}
size_t FusedFFN::evaluated_token_count() {
    std::lock_guard<std::recursive_mutex> lock(runtime_mutex);
    return evaluated_tokens;
}
size_t FusedFFN::compilation_attempt_count() {
    std::lock_guard<std::recursive_mutex> lock(runtime_mutex);
    return compilation_attempts;
}
void FusedFFN::set_profiling(bool enabled) {
    std::lock_guard<std::recursive_mutex> lock(runtime_mutex);
    if (enabled) profile_data = {};
    profiling = enabled;
}
FusedFFN::Profile FusedFFN::profile() {
    std::lock_guard<std::recursive_mutex> lock(runtime_mutex);
    return profile_data;
}
FusedFFN::ScratchUsage FusedFFN::scratch_usage() {
    std::lock_guard<std::recursive_mutex> lock(runtime_mutex);
    return {scratch.input.capacity() * sizeof(__fp16), scratch.output.capacity() * sizeof(__fp16),
        scratch.result.capacity() * sizeof(float), live_programs};
}
void FusedFFN::synchronize_inputs() {
    std::lock_guard<std::recursive_mutex> lock(runtime_mutex);
    ProfileScope timer(profile_data.metal_wait_ms);
    if (profiling) ++profile_data.metal_waits;
    CUDADevice::instance().synchronize();
}
std::shared_ptr<FusedFFN> FusedFFN::create(const void* gate, const void* up, const void* down,
    DType gt, DType ut, DType dt, int hidden, int intermediate, Output output) {
    std::lock_guard<std::recursive_mutex> lock(runtime_mutex);
    const bool fuse_down = output == Output::Full;
    ProfileScope compilation_time(profile_data.compilation_ms);
    ++compilation_attempts;
    // Bound compilation memory and avoid the historical per-process compile exhaustion.
    if (hidden <= 0 || intermediate <= 0 || hidden % 32 || intermediate % 32 ||
        size_t(hidden) * intermediate > (128ULL << 20) / 6 ||
        ane_bridge_get_compile_count() >= 64 || ane_bridge_init() != 0) return {};
    @autoreleasepool {
        const size_t count = size_t(hidden) * intermediate;
        const void* sources[] = {gate, up, down};
        const DType types[] = {gt, ut, dt};
        std::vector<uint8_t> blobs[3];
        for (int i = 0; i < (fuse_down ? 3 : 2); ++i) {
            ProfileScope weight_time(profile_data.weights_ms);
            auto values = unpack(sources[i], types[i], count);
            if (values.empty()) return {};
            size_t bytes = 0;
            uint8_t* blob = ane_bridge_build_weight_blob(values.data(), i == 2 ? hidden : intermediate,
                i == 2 ? intermediate : hidden, &bytes);
            if (!blob) return {};
            blobs[i].assign(blob, blob + bytes);
            ane_bridge_free_blob(blob);
        }
        NSMutableString* mil = [NSMutableString stringWithFormat:
            @"program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, {\"coremltools-version\", \"9.0\"}})]\n{\nfunc main<ios18>(tensor<fp16, [1,%d,1,%d]> x) {\n"
            "string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"
            "tensor<int32,[2]> s = const()[name=string(\"s\"), val=tensor<int32,[2]>([1,1])];\n"
            "tensor<int32,[2]> d = const()[name=string(\"d\"), val=tensor<int32,[2]>([1,1])];\n"
            "tensor<int32,[4]> p = const()[name=string(\"p\"), val=tensor<int32,[4]>([0,0,0,0])];\n"
            "int32 g = const()[name=string(\"g\"), val=int32(1)];\n", hidden, spatial];
        [mil appendString:conv(@"gate", @"x", @"wg", intermediate, hidden)];
        [mil appendString:conv(@"up", @"x", @"wu", intermediate, hidden)];
        if (output == Output::Projections) {
            [mil appendString:@"int32 axis = const()[name=string(\"axis\"),val=int32(1)];\n"
                "bool interleave = const()[name=string(\"interleave\"),val=bool(false)];\n"];
            [mil appendFormat:@"tensor<fp16,[1,%d,1,%d]> pair = concat(values=(gate,up),axis=axis,interleave=interleave)[name=string(\"pair\")];\n",2*intermediate,spatial];
            [mil appendString:@"} -> (pair);\n}\n"];
        } else {
            [mil appendFormat:@"tensor<fp16,[1,%d,1,%d]> sig = sigmoid(x=gate)[name=string(\"sig\")];\n",intermediate,spatial];
            [mil appendFormat:@"tensor<fp16,[1,%d,1,%d]> silu = mul(x=gate,y=sig)[name=string(\"silu\")];\n",intermediate,spatial];
            [mil appendFormat:@"tensor<fp16,[1,%d,1,%d]> act = mul(x=silu,y=up)[name=string(\"act\")];\n",intermediate,spatial];
            if (fuse_down) {
                [mil appendString:conv(@"out", @"act", @"wd", hidden, intermediate)];
                [mil appendString:@"} -> (out);\n}\n"];
            } else [mil appendString:@"} -> (act);\n}\n"];
        }
        const char* names[] = {"@model_path/weights/wg.bin", "@model_path/weights/wu.bin", "@model_path/weights/wd.bin"};
        const uint8_t* data[] = {blobs[0].data(), blobs[1].data(), blobs[2].data()};
        size_t sizes[] = {blobs[0].size(), blobs[1].size(), blobs[2].size()};
        size_t io_bytes = size_t(hidden) * spatial * sizeof(__fp16);
        auto result = std::shared_ptr<FusedFFN>(new FusedFFN);
        result->impl_ = std::make_unique<Impl>();
        auto& impl = *result->impl_;
        impl.hidden = hidden;
        impl.mode = output;
        impl.outputs = fuse_down ? hidden : intermediate * (output == Output::Projections ? 2 : 1);
        size_t output_bytes = size_t(impl.outputs) * spatial * sizeof(__fp16);
        {
            ProfileScope bridge_time(profile_data.bridge_compile_ms);
            impl.kernel = ane_bridge_compile_multi_weights(mil.UTF8String, [mil lengthOfBytesUsingEncoding:NSUTF8StringEncoding],
                names, data, sizes, fuse_down ? 3 : 2, 1, &io_bytes, 1, &output_bytes);
        }
        if (!impl.kernel) { result->impl_.reset(); return {}; }
        return result;
    }
}
bool FusedFFN::forward(float* output, const float* input, int tokens) {
    return forward_impl(output, input, tokens, false);
}
bool FusedFFN::forward_projections(float* output, const float* input, int tokens) {
    return forward_impl(output, input, tokens, true);
}
bool FusedFFN::forward_projections(float* gate, float* up, const float* input, int tokens) {
    if (!up) return false;
    return forward_impl(gate, input, tokens, true, up);
}
bool FusedFFN::forward_impl(float* output, const float* input, int tokens, bool planar, float* up) {
    if (!output || !input || tokens <= 0) return false;
    std::lock_guard<std::recursive_mutex> lock(runtime_mutex);
    auto& p = *impl_;
    if (planar && p.mode != Output::Projections) return false;
    if (up) {
        size_t bytes = size_t(tokens) * (p.outputs / 2) * sizeof(float);
        uintptr_t gate_address = reinterpret_cast<uintptr_t>(output);
        uintptr_t up_address = reinterpret_cast<uintptr_t>(up);
        if ((gate_address <= up_address ? up_address - gate_address : gate_address - up_address) < bytes)
            return false;
    }
    // Stage the whole result: callers may alias input/output; failures must not partially overwrite input.
    // Reuse process-wide staging across programs; published outputs never refer to it.
    auto& staging = scratch;
    {
        ProfileScope input_time(profile_data.input_ms);
        staging.input.resize(size_t(p.hidden) * spatial);
    }
    {
        ProfileScope output_time(profile_data.output_ms);
        staging.output.resize(size_t(p.outputs) * spatial);
        staging.result.resize(size_t(tokens) * p.outputs);
    }
    for (int start = 0; start < tokens; start += spatial) {
        int n = std::min(spatial, tokens - start);
        // Power-of-two scaling improves small-value projection accuracy on M3.
        // Only linear projections permit undoing this scale after evaluation.
        float scale = p.mode == Output::Projections ? 16.f : 1.f;
        const float* tile = input + size_t(start) * p.hidden;
        {
            ProfileScope input_time(profile_data.input_ms);
            for (size_t i = 0; i < size_t(n) * p.hidden; ++i) {
                float value = tile[i];
                if (!std::isfinite(value) || std::fabs(value) > 65504.f) return false;
                if (std::fabs(value) > 65504.f / 16.f) scale = 1.f;
            }
        }
        for (;;) {
            {
                ProfileScope input_time(profile_data.input_ms);
                std::fill(staging.input.begin(), staging.input.end(), __fp16(0));
                for (int c = 0; c < p.hidden; ++c) for (int t = 0; t < n; ++t)
                    staging.input[size_t(c) * spatial + t] = tile[size_t(t) * p.hidden + c] * scale;
            }
            {
                ProfileScope write_time(profile_data.write_ms);
                if (!ane_bridge_write_input(p.kernel, 0, staging.input.data(), staging.input.size() * sizeof(__fp16))) return false;
            }
            {
                ProfileScope evaluate_time(profile_data.evaluate_ms);
                if (profiling) ++profile_data.tile_evaluations;
                if (!ane_bridge_eval(p.kernel)) return false;
            }
            {
                ProfileScope read_time(profile_data.read_ms);
                if (!ane_bridge_read_output(p.kernel, 0, staging.output.data(), staging.output.size() * sizeof(__fp16))) return false;
            }
            bool finite = true;
            {
                ProfileScope output_time(profile_data.output_ms);
                for (int c = 0; c < p.outputs; ++c) for (int t = 0; t < n; ++t)
                    finite = std::isfinite(float(staging.output[size_t(c) * spatial + t])) && finite;
            }
            if (finite) break;
            // Input may fit FP16 while its projection does not. Retry once at
            // native scale before falling back to Metal; do not publish partial output.
            if (scale == 1.f) return false;
            scale = 1.f;
        }
        const size_t stride = planar ? p.outputs / 2 : p.outputs;
        ProfileScope output_time(profile_data.output_ms);
        // Transpose in small blocks: traversing all 32 token rows per channel
        // can thrash cache sets when output rows have power-of-two strides.
        // The only scales are 1 and 16, so this reciprocal is exact in FP32.
        const float inverse_scale = 1.f / scale;
        for (int plane = 0; plane < (planar ? 2 : 1); ++plane) {
            for (size_t channel = 0; channel < stride; channel += 32) {
                size_t end = std::min(channel + 32, stride);
                for (int tile_token = 0; tile_token < n; tile_token += 4) {
                    for (int t = tile_token; t < std::min(tile_token + 4, n); ++t) {
                        float* row = staging.result.data() + (size_t(plane) * tokens + start + t) * stride;
                        for (size_t c = channel; c < end; ++c)
                            row[c] = float(staging.output[(size_t(plane) * stride + c) * spatial + t]) * inverse_scale;
                    }
                }
            }
        }
    }
    {
        ProfileScope output_time(profile_data.output_ms);
        if (up) {
            auto middle = staging.result.begin() + staging.result.size() / 2;
            std::copy(staging.result.begin(), middle, output);
            std::copy(middle, staging.result.end(), up);
        } else {
            std::copy(staging.result.begin(), staging.result.end(), output);
        }
    }
    ++evaluations;
    evaluated_tokens += tokens;
    return true;
}
}
