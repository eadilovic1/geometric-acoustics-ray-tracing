#pragma once

#include "acoustics/SimdMath.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

/// 7 standard octave bands defined by ISO 3382-1:
/// 125 Hz, 250 Hz, 500 Hz, 1000 Hz, 2000 Hz, 4000 Hz, 8000 Hz.
/// Stored as 8 floats (32-byte aligned) with values[7] always kept at 0.0f for SIMD.
struct alignas(32) OctaveBands {
    static constexpr size_t Count = 7;
    static constexpr size_t SimdWidth = 8;
    static constexpr std::array<float, Count> Frequencies = {
        125.0f, 250.0f, 500.0f, 1000.0f, 2000.0f, 4000.0f, 8000.0f
    };

    alignas(32) std::array<float, SimdWidth> values = {
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f
    };

    constexpr OctaveBands() = default;

    constexpr explicit OctaveBands(float all) {
        for (size_t i = 0; i < Count; ++i) {
            values[i] = all;
        }
        values[7] = 0.0f;
    }

    constexpr explicit OctaveBands(const std::array<float, Count>& vals) {
        for (size_t i = 0; i < Count; ++i) {
            values[i] = vals[i];
        }
        values[7] = 0.0f;
    }

    constexpr OctaveBands(float b0, float b1, float b2, float b3, float b4, float b5, float b6)
        : values{b0, b1, b2, b3, b4, b5, b6, 0.0f} {}

    [[nodiscard]] static constexpr OctaveBands Zero() {
        return OctaveBands(0.0f);
    }

    [[nodiscard]] static constexpr OctaveBands One() {
        return OctaveBands(1.0f);
    }

    /// Wavelength λ = c / f for standard speed of sound in air (c = 343 m/s at 20°C).
    [[nodiscard]] static float GetWavelength(size_t bandIndex, float speedOfSound = 343.0f) {
        if (bandIndex >= Count) return 0.0f;
        return speedOfSound / Frequencies[bandIndex];
    }

    float& operator[](size_t index) { return values[index]; }
    const float& operator[](size_t index) const { return values[index]; }

    OctaveBands operator+(const OctaveBands& other) const {
        OctaveBands res;
#if ACOUSTICS_HAS_AVX2
        using acoustics::simd::Float8;
        (Float8::Load(values.data()) + Float8::Load(other.values.data())).Store(res.values.data());
#elif ACOUSTICS_HAS_SSE2
        using acoustics::simd::Float4;
        (Float4::Load(values.data()) + Float4::Load(other.values.data())).Store(res.values.data());
        (Float4::Load(values.data() + 4) + Float4::Load(other.values.data() + 4)).Store(res.values.data() + 4);
#else
        for (size_t i = 0; i < Count; ++i) res.values[i] = values[i] + other.values[i];
#endif
        return res;
    }

    OctaveBands operator-(const OctaveBands& other) const {
        OctaveBands res;
#if ACOUSTICS_HAS_AVX2
        using acoustics::simd::Float8;
        (Float8::Load(values.data()) - Float8::Load(other.values.data())).Store(res.values.data());
#elif ACOUSTICS_HAS_SSE2
        using acoustics::simd::Float4;
        (Float4::Load(values.data()) - Float4::Load(other.values.data())).Store(res.values.data());
        (Float4::Load(values.data() + 4) - Float4::Load(other.values.data() + 4)).Store(res.values.data() + 4);
#else
        for (size_t i = 0; i < Count; ++i) res.values[i] = values[i] - other.values[i];
#endif
        return res;
    }

    /// Component-wise energy multiplication.
    OctaveBands operator*(const OctaveBands& other) const {
        OctaveBands res;
#if ACOUSTICS_HAS_AVX2
        using acoustics::simd::Float8;
        (Float8::Load(values.data()) * Float8::Load(other.values.data())).Store(res.values.data());
#elif ACOUSTICS_HAS_SSE2
        using acoustics::simd::Float4;
        (Float4::Load(values.data()) * Float4::Load(other.values.data())).Store(res.values.data());
        (Float4::Load(values.data() + 4) * Float4::Load(other.values.data() + 4)).Store(res.values.data() + 4);
#else
        for (size_t i = 0; i < Count; ++i) res.values[i] = values[i] * other.values[i];
#endif
        return res;
    }

    OctaveBands operator*(float scalar) const {
        OctaveBands res;
#if ACOUSTICS_HAS_AVX2
        using acoustics::simd::Float8;
        using acoustics::simd::Int8;
        const Float8 mask = acoustics::simd::BitCastToFloat(Int8::Set(-1, -1, -1, -1, -1, -1, -1, 0));
        ((Float8::Load(values.data()) * Float8::Set1(scalar)) & mask).Store(res.values.data());
#elif ACOUSTICS_HAS_SSE2
        using acoustics::simd::Float4;
        using acoustics::simd::Int4;
        const Float4 s = Float4::Set1(scalar);
        const Float4 hiMask = acoustics::simd::BitCastToFloat(Int4::Set(-1, -1, -1, 0));
        (Float4::Load(values.data()) * s).Store(res.values.data());
        ((Float4::Load(values.data() + 4) * s) & hiMask).Store(res.values.data() + 4);
#else
        for (size_t i = 0; i < Count; ++i) res.values[i] = values[i] * scalar;
#endif
        return res;
    }

    friend OctaveBands operator*(float scalar, const OctaveBands& bands) {
        return bands * scalar;
    }

    OctaveBands operator/(float scalar) const {
        const float inv = 1.0f / scalar;
        return *this * inv;
    }

    OctaveBands& operator+=(const OctaveBands& other) {
#if ACOUSTICS_HAS_AVX2
        using acoustics::simd::Float8;
        (Float8::Load(values.data()) + Float8::Load(other.values.data())).Store(values.data());
#elif ACOUSTICS_HAS_SSE2
        using acoustics::simd::Float4;
        (Float4::Load(values.data()) + Float4::Load(other.values.data())).Store(values.data());
        (Float4::Load(values.data() + 4) + Float4::Load(other.values.data() + 4)).Store(values.data() + 4);
#else
        for (size_t i = 0; i < Count; ++i) values[i] += other.values[i];
#endif
        return *this;
    }

    OctaveBands& operator-=(const OctaveBands& other) {
#if ACOUSTICS_HAS_AVX2
        using acoustics::simd::Float8;
        (Float8::Load(values.data()) - Float8::Load(other.values.data())).Store(values.data());
#elif ACOUSTICS_HAS_SSE2
        using acoustics::simd::Float4;
        (Float4::Load(values.data()) - Float4::Load(other.values.data())).Store(values.data());
        (Float4::Load(values.data() + 4) - Float4::Load(other.values.data() + 4)).Store(values.data() + 4);
#else
        for (size_t i = 0; i < Count; ++i) values[i] -= other.values[i];
#endif
        return *this;
    }

    OctaveBands& operator*=(const OctaveBands& other) {
#if ACOUSTICS_HAS_AVX2
        using acoustics::simd::Float8;
        (Float8::Load(values.data()) * Float8::Load(other.values.data())).Store(values.data());
#elif ACOUSTICS_HAS_SSE2
        using acoustics::simd::Float4;
        (Float4::Load(values.data()) * Float4::Load(other.values.data())).Store(values.data());
        (Float4::Load(values.data() + 4) * Float4::Load(other.values.data() + 4)).Store(values.data() + 4);
#else
        for (size_t i = 0; i < Count; ++i) values[i] *= other.values[i];
#endif
        return *this;
    }

    OctaveBands& operator*=(float scalar) {
#if ACOUSTICS_HAS_AVX2
        using acoustics::simd::Float8;
        using acoustics::simd::Int8;
        const Float8 mask = acoustics::simd::BitCastToFloat(Int8::Set(-1, -1, -1, -1, -1, -1, -1, 0));
        ((Float8::Load(values.data()) * Float8::Set1(scalar)) & mask).Store(values.data());
#elif ACOUSTICS_HAS_SSE2
        using acoustics::simd::Float4;
        using acoustics::simd::Int4;
        const Float4 s = Float4::Set1(scalar);
        const Float4 hiMask = acoustics::simd::BitCastToFloat(Int4::Set(-1, -1, -1, 0));
        (Float4::Load(values.data()) * s).Store(values.data());
        ((Float4::Load(values.data() + 4) * s) & hiMask).Store(values.data() + 4);
#else
        for (size_t i = 0; i < Count; ++i) values[i] *= scalar;
#endif
        return *this;
    }

    [[nodiscard]] float Average() const {
        float sum = 0.0f;
        for (size_t i = 0; i < Count; ++i) sum += values[i];
        return sum / static_cast<float>(Count);
    }

    [[nodiscard]] float MaxEnergy() const {
        float m = values[0];
        for (size_t i = 1; i < Count; ++i) {
            m = std::max(m, values[i]);
        }
        return m;
    }

    [[nodiscard]] OctaveBands Clamped(float minVal = 0.0f, float maxVal = 1.0f) const {
        OctaveBands res;
#if ACOUSTICS_HAS_AVX2
        using acoustics::simd::Float8;
        using acoustics::simd::Int8;
        const Float8 v = Float8::Min(Float8::Max(Float8::Load(values.data()), Float8::Set1(minVal)), Float8::Set1(maxVal));
        const Float8 mask = acoustics::simd::BitCastToFloat(Int8::Set(-1, -1, -1, -1, -1, -1, -1, 0));
        (v & mask).Store(res.values.data());
#elif ACOUSTICS_HAS_SSE2
        using acoustics::simd::Float4;
        using acoustics::simd::Int4;
        const Float4 loV = Float4::Set1(minVal);
        const Float4 hiV = Float4::Set1(maxVal);
        const Float4 lo = Float4::Min(Float4::Max(Float4::Load(values.data()), loV), hiV);
        const Float4 hi = Float4::Min(Float4::Max(Float4::Load(values.data() + 4), loV), hiV);
        const Float4 hiMask = acoustics::simd::BitCastToFloat(Int4::Set(-1, -1, -1, 0));
        lo.Store(res.values.data());
        (hi & hiMask).Store(res.values.data() + 4);
#else
        for (size_t i = 0; i < Count; ++i) {
            res.values[i] = std::clamp(values[i], minVal, maxVal);
        }
        res.values[7] = 0.0f;
#endif
        return res;
    }
};

static_assert(sizeof(OctaveBands) == 32, "OctaveBands must be 32 bytes for AVX2 alignment");
static_assert(alignof(OctaveBands) == 32, "OctaveBands must be 32-byte aligned");

/// Exponential air absorption attenuation across all 7 octave bands:
/// E_b = E0_b * exp(-max(0, air_b) * max(0, dist)), keeping values[7] == 0.0f.
[[nodiscard]] inline OctaveBands AttenuateAtDistance(
    const OctaveBands& energy,
    float dist,
    const OctaveBands& air
) {
    OctaveBands res;
    const float d = std::max(0.0f, dist);
#if ACOUSTICS_HAS_AVX2
    using acoustics::simd::Float8;
    using acoustics::simd::Int8;
    const Float8 negD = Float8::Set1(-d);
    const Float8 m = Float8::Max(Float8::Zero(), Float8::Load(air.values.data()));
    const Float8 atten = acoustics::simd::Exp8(m * negD);
    const Float8 mask = acoustics::simd::BitCastToFloat(Int8::Set(-1, -1, -1, -1, -1, -1, -1, 0));
    ((Float8::Load(energy.values.data()) * atten) & mask).Store(res.values.data());
#elif ACOUSTICS_HAS_SSE2
    using acoustics::simd::Float4;
    using acoustics::simd::Int4;
    const Float4 negD = Float4::Set1(-d);
    const Float4 zero = Float4::Zero();
    const Float4 mLo = Float4::Max(zero, Float4::Load(air.values.data()));
    const Float4 mHi = Float4::Max(zero, Float4::Load(air.values.data() + 4));
    const Float4 attenLo = acoustics::simd::Exp4(mLo * negD);
    const Float4 attenHi = acoustics::simd::Exp4(mHi * negD);
    const Float4 hiMask = acoustics::simd::BitCastToFloat(Int4::Set(-1, -1, -1, 0));
    (Float4::Load(energy.values.data()) * attenLo).Store(res.values.data());
    ((Float4::Load(energy.values.data() + 4) * attenHi) & hiMask).Store(res.values.data() + 4);
#else
    for (size_t i = 0; i < OctaveBands::Count; ++i) {
        res.values[i] = energy.values[i] * std::exp(-std::max(0.0f, air.values[i]) * d);
    }
    res.values[7] = 0.0f;
#endif
    return res;
}

/// Acoustic material properties.
/// Direct physical analog to optical PBR:
///   - absorption (α_b) is analogous to albedo (fraction of absorbed vs reflected energy: 1 - α_b)
///   - scattering (s) is analogous to roughness (fraction of diffuse vs specular reflection)
struct AcousticMaterial {
    std::string name = "Default";
    OctaveBands absorption = OctaveBands(0.1f);   // α_b ∈ [0, 1] across 7 octave bands
    float scattering = 0.1f;                    // s ∈ [0, 1] (diffuse vs specular reflection)
    OctaveBands transmission = OctaveBands(0.0f); // Optional transmission through thin partitions

    AcousticMaterial() = default;
    AcousticMaterial(std::string materialName, const OctaveBands& absCoeffs, float scatterCoeff = 0.1f, const OctaveBands& transCoeffs = OctaveBands(0.0f))
        : name(std::move(materialName)), absorption(absCoeffs), scattering(scatterCoeff), transmission(transCoeffs) {}

    /// Returns reflected energy fraction per band: (1 - α_b - τ_b), keeping values[7] == 0.0f.
    [[nodiscard]] OctaveBands ReflectedEnergy() const {
        OctaveBands res;
#if ACOUSTICS_HAS_AVX2
        using acoustics::simd::Float8;
        using acoustics::simd::Int8;
        const Float8 one = Float8::Set1(1.0f);
        const Float8 rem = one - Float8::Load(absorption.values.data())
                               - Float8::Load(transmission.values.data());
        const Float8 clamped = Float8::Max(Float8::Zero(), rem);
        const Float8 mask = acoustics::simd::BitCastToFloat(Int8::Set(-1, -1, -1, -1, -1, -1, -1, 0));
        (clamped & mask).Store(res.values.data());
#elif ACOUSTICS_HAS_SSE2
        using acoustics::simd::Float4;
        using acoustics::simd::Int4;
        const Float4 one = Float4::Set1(1.0f);
        const Float4 zero = Float4::Zero();
        const Float4 lo = Float4::Max(zero,
            one - Float4::Load(absorption.values.data())
                - Float4::Load(transmission.values.data()));
        const Float4 hi = Float4::Max(zero,
            one - Float4::Load(absorption.values.data() + 4)
                - Float4::Load(transmission.values.data() + 4));
        const Float4 hiMask = acoustics::simd::BitCastToFloat(Int4::Set(-1, -1, -1, 0));
        lo.Store(res.values.data());
        (hi & hiMask).Store(res.values.data() + 4);
#else
        for (size_t i = 0; i < OctaveBands::Count; ++i) {
            const float rem = 1.0f - absorption.values[i] - transmission.values[i];
            res.values[i] = std::max(0.0f, rem);
        }
        res.values[7] = 0.0f;
#endif
        return res;
    }
};

/// Predefined standard acoustic material library (based on published architectural acoustics literature).
class AcousticMaterialLibrary {
public:
    AcousticMaterialLibrary();

    /// Global singleton instance.
    static AcousticMaterialLibrary& Instance();

    /// Registers a new material and returns its integer ID.
    uint32_t RegisterMaterial(const AcousticMaterial& material);

    /// Gets a material by ID. Returns default material if ID is invalid.
    [[nodiscard]] const AcousticMaterial& GetMaterial(uint32_t id) const;

    /// Finds material by name (case-insensitive). Returns nullptr if not found.
    [[nodiscard]] const AcousticMaterial* FindByName(const std::string& name) const;

    /// Gets material ID by name. Returns 0 (Default) if not found.
    [[nodiscard]] uint32_t GetMaterialId(const std::string& name) const;

    /// Returns all registered materials.
    [[nodiscard]] const std::vector<AcousticMaterial>& GetAllMaterials() const { return m_materials; }

    /// Total count of registered materials.
    [[nodiscard]] size_t Count() const { return m_materials.size(); }

private:
    void RegisterDefaultPresets();
    std::vector<AcousticMaterial> m_materials;
};

namespace acoustics::simd {

/// Evaluates AttenuateAtDistance inside the AVX2-compiled translation unit (uses Exp8).
/// Caller must verify CpuSupportsAvx2AndFma() before invoking.
[[nodiscard]] OctaveBands AttenuateAtDistanceAvx2(
    const OctaveBands& energy,
    float dist,
    const OctaveBands& air
);

/// Verifies OctaveBands AVX2 operators and ReflectedEnergy() inside the AVX2 unit.
/// Caller must verify CpuSupportsAvx2AndFma() before invoking.
[[nodiscard]] bool VerifyOctaveBandsAvx2();

} // namespace acoustics::simd
