#pragma once

#include "acoustics/SimdMath.h"

#include <array>
#include <bit>
#include <cstdint>

namespace acoustics::simd {

/// 32-bit SplitMix finalizer for independent, deterministic per-ray seeding.
[[nodiscard]] inline uint32_t SplitMix32(uint32_t x) noexcept {
    x += 0x9E3779B9u;
    x = (x ^ (x >> 16)) * 0x85EBCA6Bu;
    x = (x ^ (x >> 13)) * 0xC2B2AE35u;
    return x ^ (x >> 16);
}

/// Computes a non-zero initial Xorshift32 state from (baseSeed, sourceIndex, globalRayIndex).
[[nodiscard]] inline uint32_t SeedRayRng(
    uint32_t baseSeed,
    uint32_t sourceIndex,
    uint32_t globalRayIndex
) noexcept {
    const uint32_t mixed = SplitMix32(
        baseSeed ^ (sourceIndex * 0x85EBCA6Bu) ^ (globalRayIndex * 0x9E3779B9u)
    );
    return mixed != 0u ? mixed : 0x6D2B79F5u;
}

/// Scalar single-lane equivalent of SimdRng8 (Xorshift32 state + odd Weyl output scrambler).
class SimdRngScalar {
public:
    SimdRngScalar() = default;

    explicit SimdRngScalar(uint32_t seed) noexcept
        : state_(seed != 0u ? seed : 0x6D2B79F5u) {}

    void Seed(uint32_t baseSeed, uint32_t sourceIndex, uint32_t globalRayIndex) noexcept {
        state_ = SeedRayRng(baseSeed, sourceIndex, globalRayIndex);
    }

    [[nodiscard]] uint32_t NextU32() noexcept {
        uint32_t x = state_;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        state_ = x;
        return x * 0x9E3779B1u;
    }

    /// Uniform float in [0, 1) using upper 24 bits.
    [[nodiscard]] float NextFloat() noexcept {
        const uint32_t bits = NextU32() >> 8;
        return static_cast<float>(bits) * 0x1.0p-24f;
    }

    [[nodiscard]] uint32_t State() const noexcept { return state_; }

private:
    uint32_t state_ = 0x6D2B79F5u;
};

#if ACOUSTICS_HAS_AVX2

/// 8-wide parallel SIMD RNG running 8 independent Xorshift32 generators in one __m256i register.
/// Every lane has zero cross-lane dependencies, making any [beginRay, endRay) split thread-safe.
class alignas(32) SimdRng8 {
public:
    SimdRng8() noexcept {
        state_ = _mm256_set1_epi32(0x6D2B79F5);
    }

    /// Initializes lanes 0..7 deterministically for consecutive rays [firstRayIndex, firstRayIndex + 8).
    void SeedBatch(uint32_t baseSeed, uint32_t sourceIndex, uint32_t firstRayIndex) noexcept {
        alignas(32) uint32_t seeds[8];
        for (uint32_t lane = 0; lane < 8; ++lane) {
            seeds[lane] = SeedRayRng(baseSeed, sourceIndex, firstRayIndex + lane);
        }
        state_ = _mm256_load_si256(reinterpret_cast<const __m256i*>(seeds));
    }

    /// Initializes lanes 0..7 deterministically from 8 explicit ray indices.
    void SeedIndices(uint32_t baseSeed, uint32_t sourceIndex, const uint32_t* rayIndices) noexcept {
        alignas(32) uint32_t seeds[8];
        for (uint32_t lane = 0; lane < 8; ++lane) {
            seeds[lane] = SeedRayRng(baseSeed, sourceIndex, rayIndices[lane]);
        }
        state_ = _mm256_load_si256(reinterpret_cast<const __m256i*>(seeds));
    }

    /// Initializes only the lanes selected by laneMask (non-selected lanes get safe fallback state).
    void SeedSelected(
        uint32_t baseSeed,
        uint32_t sourceIndex,
        const uint32_t* rayIndices,
        uint32_t laneMask
    ) noexcept {
        alignas(32) uint32_t seeds[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(seeds), _mm256_set1_epi32(0x6D2B79F5));
        uint32_t m = laneMask & 0xFFu;
        while (m != 0u) {
            const int lane = std::countr_zero(m);
            m &= m - 1u;
            seeds[lane] = SeedRayRng(baseSeed, sourceIndex, rayIndices[lane]);
        }
        state_ = _mm256_load_si256(reinterpret_cast<const __m256i*>(seeds));
    }

    /// Replaces lane states where laneMaskVec has MSB set with states from other.
    void BlendFrom(const SimdRng8& other, __m256i laneMaskVec) noexcept {
        state_ = _mm256_blendv_epi8(state_, other.state_, laneMaskVec);
    }

    void StoreStates(uint32_t* outAligned32) const noexcept {
        _mm256_store_si256(reinterpret_cast<__m256i*>(outAligned32), state_);
    }

    void LoadStates(const uint32_t* inAligned32) noexcept {
        state_ = _mm256_load_si256(reinterpret_cast<const __m256i*>(inAligned32));
    }

    /// Re-seeds a single lane (0..7) for partial batches or ray regeneration.
    void SeedLane(int lane, uint32_t baseSeed, uint32_t sourceIndex, uint32_t globalRayIndex) noexcept {
        alignas(32) uint32_t lanes[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), state_);
        lanes[lane] = SeedRayRng(baseSeed, sourceIndex, globalRayIndex);
        state_ = _mm256_load_si256(reinterpret_cast<const __m256i*>(lanes));
    }

    /// Advances all 8 lanes independently and returns scrambled 32-bit integers.
    [[nodiscard]] Int8 NextU32() noexcept {
        __m256i x = state_;
        x = _mm256_xor_si256(x, _mm256_slli_epi32(x, 13));
        x = _mm256_xor_si256(x, _mm256_srli_epi32(x, 17));
        x = _mm256_xor_si256(x, _mm256_slli_epi32(x, 5));
        state_ = x;
        return Int8(_mm256_mullo_epi32(x, _mm256_set1_epi32(static_cast<int32_t>(0x9E3779B1u))));
    }

    /// Advances all 8 lanes independently and returns uniform floats in [0, 1).
    [[nodiscard]] Float8 NextFloat() noexcept {
        const __m256i bits = _mm256_srli_epi32(NextU32().v, 8);
        const __m256 f = _mm256_cvtepi32_ps(bits);
        return Float8(_mm256_mul_ps(f, _mm256_set1_ps(0x1.0p-24f)));
    }

    [[nodiscard]] std::array<uint32_t, 8> States() const noexcept {
        alignas(32) std::array<uint32_t, 8> out{};
        _mm256_store_si256(reinterpret_cast<__m256i*>(out.data()), state_);
        return out;
    }

private:
    __m256i state_{};
};

#endif // ACOUSTICS_HAS_AVX2

/// Verifies SimdRng8 matches SimdRngScalar lane-by-lane and satisfies range/independence invariants.
/// Caller must verify CpuSupportsAvx2AndFma() before invoking.
[[nodiscard]] bool VerifySimdRng8();

} // namespace acoustics::simd
