#include "acoustics/SimdMath.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {
constexpr size_t count = 1u << 17;
constexpr int repeats = 7;
struct alignas(32) Block {
    float lanes[8];
};

template <class Kernel>
void Measure(const char* name, const std::vector<Block>& input,
             std::vector<Block>& output, Kernel kernel)
{
    double checksum = 0.0;
    kernel(input, output);
    for (int i = 0; i < repeats; ++i) {
        const auto start = std::chrono::steady_clock::now();
        kernel(input, output);
        const auto elapsed = std::chrono::steady_clock::now() - start;
        for (const Block& block : output)
            for (float value : block.lanes)
                checksum += value;
        const double ns = std::chrono::duration<double, std::nano>(elapsed).count();
        std::printf("%s,%d,%zu,%.5f,%.9g\n", name, i + 1, count, ns / count, checksum);
    }
    float maxAbsolute = 0.0f;
    float maxRelative = 0.0f;
    for (size_t i = 0; i < input.size(); ++i) {
        for (size_t lane = 0; lane < 8; ++lane) {
            const float expected = std::exp(input[i].lanes[lane]);
            const float error = std::abs(expected - output[i].lanes[lane]);
            maxAbsolute = std::max(maxAbsolute, error);
            maxRelative = std::max(maxRelative, error / expected);
        }
    }
    std::fprintf(stderr, "%s: max absolute %.9g, max relative %.9g\n",
                 name, maxAbsolute, maxRelative);
}
}

int main()
{
    using namespace acoustics::simd;
    std::vector<Block> input(count / 8);
    std::vector<Block> output(input.size());
    uint32_t state = 42;
    for (Block& block : input) {
        for (float& value : block.lanes) {
            state = 1664525u * state + 1013904223u;
            value = -16.0f * static_cast<float>(state >> 8) / 16777216.0f;
        }
    }
    std::puts("kernel,repeat,elements,ns_per_element,cumulative_checksum");
    Measure("std_exp", input, output, [](const auto& in, auto& out) {
        for (size_t i = 0; i < in.size(); ++i)
            for (size_t lane = 0; lane < 8; ++lane)
                out[i].lanes[lane] = std::exp(in[i].lanes[lane]);
    });
    Measure("Exp4", input, output, [](const auto& in, auto& out) {
        for (size_t i = 0; i < in.size(); ++i) {
            Exp4(Float4::Load(in[i].lanes)).Store(out[i].lanes);
            Exp4(Float4::Load(in[i].lanes + 4)).Store(out[i].lanes + 4);
        }
    });
#if ACOUSTICS_HAS_AVX2
    Measure("Exp8", input, output, [](const auto& in, auto& out) {
        for (size_t i = 0; i < in.size(); ++i)
            Exp8(Float8::Load(in[i].lanes)).Store(out[i].lanes);
    });
#endif
}
