#include "acoustics/SimdMath.h"
#include "acoustics/AcousticMaterial.h"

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

void AddAlignedFloat8ArraysAvx2(float* dst, const float* src, size_t packetCount) {
    if (!dst || !src || packetCount == 0) {
        return;
    }
#if ACOUSTICS_HAS_AVX2
    for (size_t i = 0; i < packetCount; ++i) {
        const size_t offset = i * 8;
        (Float8::Load(dst + offset) + Float8::Load(src + offset)).Store(dst + offset);
    }
#else
    for (size_t i = 0; i < packetCount; ++i) {
        const size_t offset = i * 8;
        for (size_t k = 0; k < 7; ++k) {
            dst[offset + k] += src[offset + k];
        }
    }
#endif
}

OctaveBands AttenuateAtDistanceAvx2(
    const OctaveBands& energy,
    float dist,
    const OctaveBands& air
) {
    ScopedDenormalsOff denormalsGuard;
    return AttenuateAtDistance(energy, dist, air);
}

bool VerifyOctaveBandsAvx2() {
#if ACOUSTICS_HAS_AVX2
    ScopedDenormalsOff denormalsGuard;
    const OctaveBands a(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f);
    const OctaveBands b(0.5f, 1.5f, 2.0f, 0.25f, 1.0f, 2.0f, 3.0f);

    const OctaveBands sum = a + b;
    const OctaveBands diff = a - b;
    const OctaveBands prod = a * b;
    const OctaveBands scaled = a * 2.0f;
    for (size_t i = 0; i < OctaveBands::Count; ++i) {
        if (std::abs(sum[i] - (a[i] + b[i])) > 1e-6f) return false;
        if (std::abs(diff[i] - (a[i] - b[i])) > 1e-6f) return false;
        if (std::abs(prod[i] - (a[i] * b[i])) > 1e-6f) return false;
        if (std::abs(scaled[i] - (a[i] * 2.0f)) > 1e-6f) return false;
    }
    if (sum.values[7] != 0.0f || diff.values[7] != 0.0f ||
        prod.values[7] != 0.0f || scaled.values[7] != 0.0f) {
        return false;
    }

    OctaveBands accum = a;
    accum += b;
    accum *= 0.5f;
    for (size_t i = 0; i < OctaveBands::Count; ++i) {
        if (std::abs(accum[i] - (a[i] + b[i]) * 0.5f) > 1e-6f) return false;
    }
    if (accum.values[7] != 0.0f) return false;

    const AcousticMaterial mat("Test", OctaveBands(0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f), 0.2f,
                               OctaveBands(0.05f, 0.05f, 0.0f, 0.0f, 0.0f, 0.6f, 0.5f));
    const OctaveBands refl = mat.ReflectedEnergy();
    for (size_t i = 0; i < OctaveBands::Count; ++i) {
        const float expected = std::max(0.0f, 1.0f - mat.absorption[i] - mat.transmission[i]);
        if (std::abs(refl[i] - expected) > 1e-6f) return false;
    }
    if (refl.values[7] != 0.0f) return false;

    return true;
#else
    return false;
#endif
}

} // namespace acoustics::simd
