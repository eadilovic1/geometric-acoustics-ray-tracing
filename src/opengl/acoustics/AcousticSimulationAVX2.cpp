#include "acoustics/SimdMath.h"

#include <algorithm>
#include <cmath>

namespace acoustics::simd {

void EvalExp8Batch(const float* input, float* output, size_t count) {
    if (!input || !output || count == 0) {
        return;
    }
#if ACOUSTICS_HAS_AVX2
    ScopedDenormalsOff denormalsGuard;
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        const Float8 x = Float8::LoadU(input + i);
        Exp8(x).StoreU(output + i);
    }
    if (i < count) {
        alignas(32) float tailIn[8] = {};
        alignas(32) float tailOut[8] = {};
        const size_t remaining = count - i;
        for (size_t k = 0; k < remaining; ++k) {
            tailIn[k] = input[i + k];
        }
        Exp8(Float8::Load(tailIn)).Store(tailOut);
        for (size_t k = 0; k < remaining; ++k) {
            output[i + k] = tailOut[k];
        }
    }
#else
    for (size_t i = 0; i < count; ++i) {
        const float clamped = std::min(std::max(input[i], -87.0f), 88.0f);
        output[i] = std::exp(clamped);
    }
#endif
}

bool VerifyFloat8Ops() {
#if ACOUSTICS_HAS_AVX2
    ScopedDenormalsOff denormalsGuard;
    alignas(32) const float aData[8] = {-4.0f, -1.0f, 0.0f, 1.0f, 2.0f, 4.0f, 9.0f, 16.0f};
    alignas(32) const float bData[8] = {2.0f, 3.0f, 4.0f, 5.0f, -2.0f, 2.0f, 3.0f, 4.0f};
    alignas(32) float out[8] = {};

    const Float8 a = Float8::Load(aData);
    const Float8 b = Float8::LoadU(bData);
    const Float8 c = Float8::Set1(1.5f);

    (a + b).Store(out);
    for (int i = 0; i < 8; ++i) {
        if (std::abs(out[i] - (aData[i] + bData[i])) > 1e-6f) return false;
    }

    (a - b).Store(out);
    for (int i = 0; i < 8; ++i) {
        if (std::abs(out[i] - (aData[i] - bData[i])) > 1e-6f) return false;
    }

    Fma(a, b, c).Store(out);
    for (int i = 0; i < 8; ++i) {
        if (std::abs(out[i] - (aData[i] * bData[i] + 1.5f)) > 1e-5f) return false;
    }

    (a / b).Store(out);
    for (int i = 0; i < 8; ++i) {
        if (std::abs(out[i] - (aData[i] / bData[i])) > 1e-6f) return false;
    }

    Min(a, b).Store(out);
    for (int i = 0; i < 8; ++i) {
        if (out[i] != std::min(aData[i], bData[i])) return false;
    }

    Max(a, b).Store(out);
    for (int i = 0; i < 8; ++i) {
        if (out[i] != std::max(aData[i], bData[i])) return false;
    }

    Abs(a).Store(out);
    for (int i = 0; i < 8; ++i) {
        if (out[i] != std::abs(aData[i])) return false;
    }

    Sqrt(Abs(a)).Store(out);
    for (int i = 0; i < 8; ++i) {
        if (std::abs(out[i] - std::sqrt(std::abs(aData[i]))) > 1e-6f) return false;
    }

    Rcp(b).Store(out);
    for (int i = 0; i < 8; ++i) {
        if (std::abs(out[i] - (1.0f / bData[i])) > 2e-3f) return false;
    }

    const Float8 mask = a > Float8::Zero();
    if (MoveMask(mask) != 0b11111000) return false;

    Blend(mask, a, b).Store(out);
    for (int i = 0; i < 8; ++i) {
        const float expected = (aData[i] > 0.0f) ? aData[i] : bData[i];
        if (out[i] != expected) return false;
    }
    return true;
#else
    return false;
#endif
}

} // namespace acoustics::simd
