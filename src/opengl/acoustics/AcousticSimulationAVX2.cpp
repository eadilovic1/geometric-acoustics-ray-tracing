#include "acoustics/SimdMath.h"
#include "acoustics/SimdRng.h"
#include "acoustics/AcousticMaterial.h"
#include "acoustics/AcousticSimulation.h"
#include "acoustics/BVHTraversal.h"
#include "acoustics/PacketGeometry8.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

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
#if ACOUSTICS_HAS_AVX2
    OctaveBands res;
    const float d = std::max(0.0f, dist);
    const Float8 negD = Float8::Set1(-d);
    const Float8 m = Float8::Max(Float8::Zero(), Float8::Load(air.values.data()));
    const Float8 atten = Exp8(m * negD);
    const Float8 mask = BitCastToFloat(Int8::Set(-1, -1, -1, -1, -1, -1, -1, 0));
    ((Float8::Load(energy.values.data()) * atten) & mask).Store(res.values.data());
    return res;
#else
    return AttenuateAtDistance(energy, dist, air);
#endif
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

void EvalSinCos8Batch(const float* input, float* outSin, float* outCos, size_t count) {
    if (!input || !outSin || !outCos || count == 0) {
        return;
    }
#if ACOUSTICS_HAS_AVX2
    ScopedDenormalsOff denormalsGuard;
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        Float8 s, c;
        SinCos8(Float8::LoadU(input + i), s, c);
        s.StoreU(outSin + i);
        c.StoreU(outCos + i);
    }
    if (i < count) {
        alignas(32) float tailIn[8] = {};
        alignas(32) float tailSin[8] = {};
        alignas(32) float tailCos[8] = {};
        const size_t remaining = count - i;
        for (size_t k = 0; k < remaining; ++k) {
            tailIn[k] = input[i + k];
        }
        Float8 s, c;
        SinCos8(Float8::Load(tailIn), s, c);
        s.Store(tailSin);
        c.Store(tailCos);
        for (size_t k = 0; k < remaining; ++k) {
            outSin[i + k] = tailSin[k];
            outCos[i + k] = tailCos[k];
        }
    }
#else
    for (size_t i = 0; i < count; ++i) {
        outSin[i] = std::sin(input[i]);
        outCos[i] = std::cos(input[i]);
    }
#endif
}

void EvalAcos8Batch(const float* input, float* output, size_t count) {
    if (!input || !output || count == 0) {
        return;
    }
#if ACOUSTICS_HAS_AVX2
    ScopedDenormalsOff denormalsGuard;
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        Acos8(Float8::LoadU(input + i)).StoreU(output + i);
    }
    if (i < count) {
        alignas(32) float tailIn[8] = {};
        alignas(32) float tailOut[8] = {};
        const size_t remaining = count - i;
        for (size_t k = 0; k < remaining; ++k) {
            tailIn[k] = input[i + k];
        }
        Acos8(Float8::Load(tailIn)).Store(tailOut);
        for (size_t k = 0; k < remaining; ++k) {
            output[i + k] = tailOut[k];
        }
    }
#else
    for (size_t i = 0; i < count; ++i) {
        output[i] = std::acos(std::clamp(input[i], -1.0f, 1.0f));
    }
#endif
}

bool VerifySimdRng8() {
#if ACOUSTICS_HAS_AVX2
    constexpr uint32_t kSeed = 42u;
    constexpr uint32_t kSource = 3u;
    constexpr uint32_t kFirstRay = 128u;

    SimdRng8 simdRng;
    simdRng.SeedBatch(kSeed, kSource, kFirstRay);

    SimdRngScalar scalarRngs[8];
    for (int lane = 0; lane < 8; ++lane) {
        scalarRngs[lane].Seed(kSeed, kSource, kFirstRay + static_cast<uint32_t>(lane));
    }

    // Verify all 8 initial lane states are distinct and non-zero.
    const auto initStates = simdRng.States();
    for (int a = 0; a < 8; ++a) {
        if (initStates[a] == 0u) return false;
        for (int b = a + 1; b < 8; ++b) {
            if (initStates[a] == initStates[b]) return false;
        }
    }

    for (int step = 0; step < 32; ++step) {
        alignas(32) int32_t uArr[8]{};
        alignas(32) float fArr[8]{};
        simdRng.NextU32().Store(uArr);
        simdRng.NextFloat().Store(fArr);

        for (int lane = 0; lane < 8; ++lane) {
            const uint32_t expectedU = scalarRngs[lane].NextU32();
            const float expectedF = scalarRngs[lane].NextFloat();
            if (static_cast<uint32_t>(uArr[lane]) != expectedU) return false;
            if (fArr[lane] != expectedF) return false;
            if (!(fArr[lane] >= 0.0f && fArr[lane] < 1.0f)) return false;
        }
    }

    // Verify SeedLane updates only the targeted lane.
    const auto beforeStates = simdRng.States();
    simdRng.SeedLane(5, kSeed, kSource + 1u, 999u);
    const auto afterStates = simdRng.States();
    for (int lane = 0; lane < 8; ++lane) {
        if (lane == 5) {
            if (afterStates[lane] != SeedRayRng(kSeed, kSource + 1u, 999u)) return false;
        } else {
            if (afterStates[lane] != beforeStates[lane]) return false;
        }
    }

    // Verify SeedIndices, SeedSelected, StoreStates, LoadStates, and BlendFrom.
    alignas(32) const uint32_t explicitIndices[8] = {10u, 3u, 77u, 1024u, 5u, 888u, 42u, 9001u};
    SimdRng8 idxRng;
    idxRng.SeedIndices(kSeed, kSource, explicitIndices);
    const auto idxStates = idxRng.States();
    for (int lane = 0; lane < 8; ++lane) {
        if (idxStates[lane] != SeedRayRng(kSeed, kSource, explicitIndices[lane])) return false;
    }

    constexpr uint32_t kMask = 0b10100101u;
    SimdRng8 selRng;
    selRng.SeedSelected(kSeed + 1u, kSource, explicitIndices, kMask);
    const __m256i bitPos = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    const __m256i maskVec = _mm256_cmpeq_epi32(
        _mm256_and_si256(_mm256_set1_epi32(static_cast<int32_t>(kMask)), bitPos), bitPos
    );
    idxRng.BlendFrom(selRng, maskVec);
    alignas(32) uint32_t stored[8]{};
    idxRng.StoreStates(stored);
    SimdRng8 reloaded;
    reloaded.LoadStates(stored);
    const auto blendedStates = reloaded.States();
    for (int lane = 0; lane < 8; ++lane) {
        const uint32_t expectedSeed = ((kMask & (1u << lane)) != 0u)
            ? SeedRayRng(kSeed + 1u, kSource, explicitIndices[lane])
            : idxStates[lane];
        if (blendedStates[lane] != expectedSeed) return false;
    }
    return true;
#else
    return false;
#endif
}

} // namespace acoustics::simd

namespace acoustics {

#if ACOUSTICS_HAS_AVX2

namespace {

using simd::Acos8;
using simd::Abs;
using simd::Blend;
using simd::Exp8;
using simd::Float8;
using simd::Fma;
using simd::Int8;
using simd::Max;
using simd::Min;
using simd::MoveMask;
using simd::ScopedDenormalsOff;
using simd::SimdRng8;
using simd::SinCos8;
using simd::Sqrt;

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;
constexpr double kGoldenRatioHalf = 1.6180339887498948482045868343656; // (1 + sqrt(5)) / 2
constexpr double kTwoPiDouble = 6.283185307179586476925286766559;

struct alignas(32) RayBatch8 {
    float ox[8]{}, oy[8]{}, oz[8]{};
    float dx[8]{}, dy[8]{}, dz[8]{};
    float ix[8]{}, iy[8]{}, iz[8]{};
    float energy[7][8]{};
    float distanceTraveled[8]{};
    uint32_t bounceCount[8]{};
    uint32_t activeMask = 0;
    uint32_t inWallMask = 0;
    uint32_t wallMatId[8]{};
};

static_assert(alignof(RayBatch8) == 32, "RayBatch8 must be 32-byte aligned");
static_assert(offsetof(RayBatch8, energy) % 32 == 0, "RayBatch8::energy must be 32-byte aligned");
static_assert(offsetof(RayBatch8, distanceTraveled) % 32 == 0, "RayBatch8::distanceTraveled must be 32-byte aligned");
static_assert(offsetof(RayBatch8, bounceCount) % 32 == 0, "RayBatch8::bounceCount must be 32-byte aligned");

// Closest-hit output for small scenes. Equal-distance candidates
// defer to BVH4 so it retains its traversal-dependent tie rule.
ACOUSTICS_FORCE_INLINE uint32_t TraceDirect8(const RayBatch8& batch, const std::vector<AcousticTriangle>& triangles,
                      const std::vector<packet_geometry::TriangleEdges>& edges, Float8 tMin,
                      float* segments, float* nx, float* ny, float* nz, uint32_t* materials,
                      uint32_t& retry) {
    using packet_geometry::Vector8;
    const Vector8 origin{Float8::Load(batch.ox), Float8::Load(batch.oy), Float8::Load(batch.oz)};
    const Vector8 direction{Float8::Load(batch.dx), Float8::Load(batch.dy), Float8::Load(batch.dz)};
    const Float8 active = packet_geometry::LaneMask8(batch.activeMask);
    Float8 closest = Float8::Load(segments);
    Float8 found = Float8::Zero();
    Float8 ties = Float8::Zero();
    __m256i indices = _mm256_setzero_si256();
    for (size_t i = 0; i < edges.size(); ++i) {
        ACOUSTICS_PROFILE_ADD(triangleTests8, std::popcount(batch.activeMask));
        Float8 distance = closest;
        const Float8 hit = packet_geometry::IntersectTriangle8(edges[i], origin, direction, tMin, closest, active, distance);
        const Float8 tied = hit & found & (distance == closest);
        ties = Blend(hit, tied, ties);
        closest = Blend(hit, distance, closest);
        indices = _mm256_blendv_epi8(indices, _mm256_set1_epi32(static_cast<int>(i)), _mm256_castps_si256(hit.v));
        found = found | hit;
    }
    Blend(active, closest, Float8::Zero()).Store(segments);
    alignas(32) uint32_t winners[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(winners), indices);
    retry = static_cast<uint32_t>(MoveMask(ties));
    const uint32_t hits = static_cast<uint32_t>(MoveMask(found)) & ~retry;
    for (uint32_t m = hits; m != 0; m &= m - 1) {
        const int lane = std::countr_zero(m);
        const AcousticTriangle& triangle = triangles[winners[lane]];
        nx[lane] = triangle.normal.x;
        ny[lane] = triangle.normal.y;
        nz[lane] = triangle.normal.z;
        materials[lane] = triangle.materialId;
    }
    return hits;
}

// Experiments use a separate worker specialization to keep the normal trace's
// direct geometry loop and register allocation independent of packet traversal.
template <bool FastSlabs>
uint32_t TracePacketGeometry8(const RayBatch8& batch, const std::vector<AcousticTriangle>& triangles,
                      const std::vector<packet_geometry::TriangleEdges>& edges,
                      const std::vector<BVHNode>* nodes, unsigned minLanes, Float8 tMin,
                      float* segments, float* nx, float* ny, float* nz, uint32_t* materials,
                      uint32_t& retry) {
    using packet_geometry::Vector8;
    const Vector8 origin{Float8::Load(batch.ox), Float8::Load(batch.oy), Float8::Load(batch.oz)};
    const Vector8 direction{Float8::Load(batch.dx), Float8::Load(batch.dy), Float8::Load(batch.dz)};
    const Float8 active = packet_geometry::LaneMask8(batch.activeMask);
    Float8 closest = Float8::Load(segments);
    Float8 found = Float8::Zero();
    Float8 ties = Float8::Zero();
    __m256i indices = _mm256_setzero_si256();
    uint32_t deferred = 0;
    const auto intersect = [&](size_t i, Float8 lanes) {
        ACOUSTICS_PROFILE_ADD(triangleTests8, std::popcount(static_cast<unsigned>(MoveMask(lanes))));
        Float8 distance = closest;
        const Float8 hit = packet_geometry::IntersectTriangle8(edges[i], origin, direction, tMin, closest, lanes, distance);
        const Float8 tied = hit & found & (distance == closest);
        ties = Blend(hit, tied, ties);
        closest = Blend(hit, distance, closest);
        indices = _mm256_blendv_epi8(indices, _mm256_set1_epi32(static_cast<int>(i)), _mm256_castps_si256(hit.v));
        found = found | hit;
    };

    struct Entry { uint32_t index; uint32_t lanes; };
    Entry stack[128];
    size_t size = 1;
    stack[0] = {0, batch.activeMask};
    const Vector8 inverse{Float8::Load(batch.ix), Float8::Load(batch.iy), Float8::Load(batch.iz)};
    while (size != 0) {
        const Entry entry = stack[--size];
        const uint32_t pending = entry.lanes & ~deferred;
        if (pending == 0)
            continue;
        const BVHNode& node = (*nodes)[entry.index];
        ACOUSTICS_PROFILE_ADD(nodes, 1);
        ACOUSTICS_PROFILE_ADD(packetNodeLanes, std::popcount(pending));
        const Float8 boundsHits = FastSlabs
            ? packet_geometry::IntersectFiniteAABB8(node.bounds, origin, inverse, tMin, closest)
            : packet_geometry::IntersectAABB8(node.bounds, origin, direction, inverse, tMin, closest);
        const uint32_t lanes = pending & static_cast<uint32_t>(MoveMask(boundsHits));
        if (lanes == 0)
            continue;
        if (std::popcount(lanes) < static_cast<int>(minLanes)) {
            deferred |= lanes;
            continue;
        }

        if (node.IsLeaf()) {
            const Float8 mask = packet_geometry::LaneMask8(lanes);
            const size_t end = static_cast<size_t>(node.primitivesOffset) + node.primitiveCount;
            for (size_t i = node.primitivesOffset; i < end; ++i)
                intersect(i, mask);
        } else {
            if (size + 2 > 128) {
                deferred = batch.activeMask;
                break;
            }
            stack[size++] = {node.secondChildOffset, lanes};
            stack[size++] = {entry.index + 1, lanes};
        }
    }
    Blend(active, closest, Float8::Zero()).Store(segments);
    alignas(32) uint32_t winners[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(winners), indices);
    ACOUSTICS_PROFILE_ADD(deferredLanes, std::popcount(deferred));
    retry = deferred | static_cast<uint32_t>(MoveMask(ties));
    const uint32_t hits = static_cast<uint32_t>(MoveMask(found)) & ~retry;
    for (uint32_t m = hits; m != 0; m &= m - 1) {
        const int lane = std::countr_zero(m);
        const AcousticTriangle& triangle = triangles[winners[lane]];
        nx[lane] = triangle.normal.x;
        ny[lane] = triangle.normal.y;
        nz[lane] = triangle.normal.z;
        materials[lane] = triangle.materialId;
    }
    return hits;
}

[[nodiscard]] inline glm::vec3 SafeUnitScalar(glm::vec3 v, glm::vec3 fallback = {0.0f, 0.0f, -1.0f}) noexcept {
    const float len2 = glm::dot(v, v);
    return len2 > 1e-12f ? v * (1.0f / std::sqrt(len2)) : fallback;
}

inline void BasisScalar(const glm::vec3& n, glm::vec3& t, glm::vec3& b) noexcept {
    const glm::vec3 helper = (std::abs(n.z) < 0.999f) ? glm::vec3(0.0f, 0.0f, 1.0f) : glm::vec3(1.0f, 0.0f, 0.0f);
    t = glm::normalize(glm::cross(n, helper));
    b = glm::cross(n, t);
}

ACOUSTICS_FORCE_INLINE void SafeUnit8(
    Float8& vx, Float8& vy, Float8& vz,
    const Float8& fx, const Float8& fy, const Float8& fz
) noexcept {
    const Float8 len2 = Fma(vx, vx, Fma(vy, vy, vz * vz));
    const Float8 valid = len2 > Float8::Set1(1e-12f);
    const Float8 safeLen2 = Blend(valid, len2, Float8::Set1(1.0f));
    const Float8 invLen = Float8::Set1(1.0f) / Sqrt(safeLen2);
    vx = Blend(valid, vx * invLen, fx);
    vy = Blend(valid, vy * invLen, fy);
    vz = Blend(valid, vz * invLen, fz);
}

[[nodiscard]] ACOUSTICS_FORCE_INLINE Float8 ComputeInvDirComponent8(const Float8& d) noexcept {
    const Float8 eps = Float8::Set1(1e-9f);
    const Float8 large = Float8::Set1(1e9f);
    const Float8 valid = Abs(d) > eps;
    const Float8 safeD = Blend(valid, d, Float8::Set1(1.0f));
    const Float8 invD = Float8::Set1(1.0f) / safeD;
    const Float8 fallback = Blend(d >= Float8::Zero(), large, -large);
    return Blend(valid, invD, fallback);
}

inline void UpdateInvDirection8(RayBatch8& batch) noexcept {
    ComputeInvDirComponent8(Float8::Load(batch.dx)).Store(batch.ix);
    ComputeInvDirComponent8(Float8::Load(batch.dy)).Store(batch.iy);
    ComputeInvDirComponent8(Float8::Load(batch.dz)).Store(batch.iz);
}

inline void Basis8(
    const Float8& nx, const Float8& ny, const Float8& nz,
    Float8& tx, Float8& ty, Float8& tz,
    Float8& bx, Float8& by, Float8& bz
) noexcept {
    const Float8 zero = Float8::Zero();
    const Float8 one = Float8::Set1(1.0f);
    const Float8 useZ = Abs(nz) < Float8::Set1(0.999f);
    const Float8 hx = Blend(useZ, zero, one);
    const Float8 hz = Blend(useZ, one, zero);

    // cross(n, helper) where hy == 0
    Float8 cx = ny * hz;
    Float8 cy = nz * hx - nx * hz;
    Float8 cz = -ny * hx;
    SafeUnit8(cx, cy, cz, one, zero, zero);
    tx = cx;
    ty = cy;
    tz = cz;

    // b = cross(n, t)
    bx = ny * tz - nz * ty;
    by = nz * tx - nx * tz;
    bz = nx * ty - ny * tx;
}

ACOUSTICS_FORCE_INLINE void ComputeGoldenIndicesAndAngles8(
    const uint32_t* rayIndices,
    Float8& outIdxF,
    Float8& outPhi
) noexcept {
    const __m128i signBias = _mm_set1_epi32(static_cast<int32_t>(0x80000000u));
    const __m256d dblBias = _mm256_set1_pd(2147483648.0);
    const __m256d halfGolden = _mm256_set1_pd(kGoldenRatioHalf);
    const __m256d twoPi = _mm256_set1_pd(kTwoPiDouble);

    const __m128i loIdx = _mm_xor_si128(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(rayIndices)), signBias
    );
    const __m128i hiIdx = _mm_xor_si128(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(rayIndices + 4)), signBias
    );

    const __m256d loD = _mm256_add_pd(_mm256_cvtepi32_pd(loIdx), dblBias);
    const __m256d hiD = _mm256_add_pd(_mm256_cvtepi32_pd(hiIdx), dblBias);

    const __m256d loTurns = _mm256_mul_pd(loD, halfGolden);
    const __m256d hiTurns = _mm256_mul_pd(hiD, halfGolden);
    const __m256d loFrac = _mm256_sub_pd(loTurns, _mm256_floor_pd(loTurns));
    const __m256d hiFrac = _mm256_sub_pd(hiTurns, _mm256_floor_pd(hiTurns));

    const __m128 loPhi = _mm256_cvtpd_ps(_mm256_mul_pd(loFrac, twoPi));
    const __m128 hiPhi = _mm256_cvtpd_ps(_mm256_mul_pd(hiFrac, twoPi));
    outPhi = Float8(_mm256_insertf128_ps(_mm256_castps128_ps256(loPhi), hiPhi, 1));

    const __m128 loF = _mm256_cvtpd_ps(loD);
    const __m128 hiF = _mm256_cvtpd_ps(hiD);
    outIdxF = Float8(_mm256_insertf128_ps(_mm256_castps128_ps256(loF), hiF, 1));
}

inline void SampleFibonacciSphere8(
    const uint32_t* rayIndices,
    uint32_t totalRays,
    Float8& outDx, Float8& outDy, Float8& outDz
) noexcept {
    Float8 idxF, phi;
    ComputeGoldenIndicesAndAngles8(rayIndices, idxF, phi);

    const Float8 one = Float8::Set1(1.0f);
    const Float8 z = one - (Float8::Set1(2.0f) * (idxF + Float8::Set1(0.5f)))
                         / Float8::Set1(static_cast<float>(totalRays));
    const Float8 sinTheta = Sqrt(Max(Float8::Zero(), one - z * z));

    Float8 sinPhi, cosPhi;
    SinCos8(phi, sinPhi, cosPhi);

    outDx = sinTheta * cosPhi;
    outDy = sinTheta * sinPhi;
    outDz = z;
    SafeUnit8(outDx, outDy, outDz, Float8::Zero(), Float8::Zero(), Float8::Set1(-1.0f));
}

struct SpotSourceCache {
    glm::vec3 axis{0.0f, -1.0f, 0.0f};
    glm::vec3 tangent{1.0f, 0.0f, 0.0f};
    glm::vec3 bitangent{0.0f, 0.0f, -1.0f};
    float innerRad = 0.0f;
    float outerRad = 0.1f;
    float cosOuter = 1.0f;
};

[[nodiscard]] inline SpotSourceCache BuildSpotCache(const Source& s) noexcept {
    SpotSourceCache cache;
    cache.axis = SafeUnitScalar(s.direction, {0.0f, -1.0f, 0.0f});
    BasisScalar(cache.axis, cache.tangent, cache.bitangent);
    const float outerDeg = std::clamp(s.coneOuterAngleDeg, 0.1f, 180.0f);
    const float innerDeg = std::clamp(s.coneInnerAngleDeg, 0.0f, outerDeg);
    cache.outerRad = glm::radians(outerDeg);
    cache.innerRad = glm::radians(innerDeg);
    cache.cosOuter = std::cos(cache.outerRad);
    return cache;
}

inline void SampleSpotCone8(
    const SpotSourceCache& spot,
    SimdRng8& rng,
    Float8& outDx, Float8& outDy, Float8& outDz,
    Float8& outFalloff
) noexcept {
    const Float8 xi1 = rng.NextFloat();
    const Float8 xi2 = rng.NextFloat();

    const Float8 one = Float8::Set1(1.0f);
    const Float8 cosOuter = Float8::Set1(spot.cosOuter);
    const Float8 z = Fma(one - cosOuter, xi1, cosOuter);
    const Float8 sinTheta = Sqrt(Max(Float8::Zero(), one - z * z));

    Float8 sinPhi, cosPhi;
    SinCos8(Float8::Set1(kTwoPi) * xi2, sinPhi, cosPhi);

    const Float8 ux = sinTheta * cosPhi;
    const Float8 uy = sinTheta * sinPhi;

    outDx = Fma(Float8::Set1(spot.tangent.x), ux,
                Fma(Float8::Set1(spot.bitangent.x), uy, Float8::Set1(spot.axis.x) * z));
    outDy = Fma(Float8::Set1(spot.tangent.y), ux,
                Fma(Float8::Set1(spot.bitangent.y), uy, Float8::Set1(spot.axis.y) * z));
    outDz = Fma(Float8::Set1(spot.tangent.z), ux,
                Fma(Float8::Set1(spot.bitangent.z), uy, Float8::Set1(spot.axis.z) * z));
    SafeUnit8(outDx, outDy, outDz,
              Float8::Set1(spot.axis.x), Float8::Set1(spot.axis.y), Float8::Set1(spot.axis.z));

    const Float8 theta = Acos8(Min(Max(z, Float8::Set1(-1.0f)), one));
    const Float8 innerRad = Float8::Set1(spot.innerRad);
    const Float8 outerRad = Float8::Set1(spot.outerRad);
    const Float8 range = Max(outerRad - innerRad, Float8::Set1(1e-7f));
    const Float8 u = (theta - innerRad) / range;

    Float8 sinPiU, cosPiU;
    SinCos8(Float8::Set1(kPi) * u, sinPiU, cosPiU);
    const Float8 smooth = Float8::Set1(0.5f) * (one + cosPiU);

    const Float8 insideInner = theta <= innerRad;
    const Float8 insideOuter = (theta < outerRad) & (outerRad > innerRad);
    outFalloff = Blend(insideInner, one, Blend(insideOuter, smooth, Float8::Zero()));
}

struct ParallelSourceCache {
    glm::vec3 direction{0.0f, -1.0f, 0.0f};
    glm::vec3 tangent{1.0f, 0.0f, 0.0f};
    glm::vec3 bitangent{0.0f, 0.0f, -1.0f};
    glm::vec3 position{0.0f};
    float emitterRadius = 5.0f;
};

[[nodiscard]] inline ParallelSourceCache BuildParallelCache(const Source& s) noexcept {
    ParallelSourceCache cache;
    cache.direction = SafeUnitScalar(s.direction, {0.0f, -1.0f, 0.0f});
    BasisScalar(cache.direction, cache.tangent, cache.bitangent);
    cache.position = s.position;
    cache.emitterRadius = s.emitterRadius;
    return cache;
}

inline void SampleParallelRay8(
    const ParallelSourceCache& parallel,
    const uint32_t* rayIndices,
    uint32_t totalRays,
    Float8& outOx, Float8& outOy, Float8& outOz,
    Float8& outDx, Float8& outDy, Float8& outDz
) noexcept {
    Float8 idxF, phi;
    ComputeGoldenIndicesAndAngles8(rayIndices, idxF, phi);

    const Float8 r = Float8::Set1(parallel.emitterRadius)
                   * Sqrt((idxF + Float8::Set1(0.5f)) / Float8::Set1(static_cast<float>(totalRays)));

    Float8 sinPhi, cosPhi;
    SinCos8(phi, sinPhi, cosPhi);

    const Float8 u = r * cosPhi;
    const Float8 v = r * sinPhi;

    outOx = Fma(Float8::Set1(parallel.tangent.x), u,
                Fma(Float8::Set1(parallel.bitangent.x), v, Float8::Set1(parallel.position.x)));
    outOy = Fma(Float8::Set1(parallel.tangent.y), u,
                Fma(Float8::Set1(parallel.bitangent.y), v, Float8::Set1(parallel.position.y)));
    outOz = Fma(Float8::Set1(parallel.tangent.z), u,
                Fma(Float8::Set1(parallel.bitangent.z), v, Float8::Set1(parallel.position.z)));

    outDx = Float8::Set1(parallel.direction.x);
    outDy = Float8::Set1(parallel.direction.y);
    outDz = Float8::Set1(parallel.direction.z);
}

inline void SampleCosineHemisphere8(
    const Float8& nx, const Float8& ny, const Float8& nz,
    const Float8& xi1, const Float8& xi2,
    Float8& outDx, Float8& outDy, Float8& outDz
) noexcept {
    Float8 tx, ty, tz, bx, by, bz;
    Basis8(nx, ny, nz, tx, ty, tz, bx, by, bz);

    const Float8 r = Sqrt(xi1);
    const Float8 z = Sqrt(Max(Float8::Zero(), Float8::Set1(1.0f) - xi1));

    Float8 sinPhi, cosPhi;
    SinCos8(Float8::Set1(kTwoPi) * xi2, sinPhi, cosPhi);

    const Float8 u = r * cosPhi;
    const Float8 v = r * sinPhi;

    outDx = Fma(tx, u, Fma(bx, v, nx * z));
    outDy = Fma(ty, u, Fma(by, v, ny * z));
    outDz = Fma(tz, u, Fma(bz, v, nz * z));
    SafeUnit8(outDx, outDy, outDz, nx, ny, nz);
}

inline void Reflect8(
    const Float8& dx, const Float8& dy, const Float8& dz,
    const Float8& nx, const Float8& ny, const Float8& nz,
    const Float8& ndotd,
    Float8& outRx, Float8& outRy, Float8& outRz
) noexcept {
    const Float8 twoDot = Float8::Set1(2.0f) * ndotd;
    outRx = Fma(-twoDot, nx, dx);
    outRy = Fma(-twoDot, ny, dy);
    outRz = Fma(-twoDot, nz, dz);
}

inline void AtDistance8(RayBatch8& batch, const Float8& segment8, const Float8 negAir8[7]) noexcept {
    ACOUSTICS_PROFILE_PHASE(attenuation);
    for (int b = 0; b < 7; ++b) {
        const Float8 atten = Exp8(negAir8[b] * segment8);
        (Float8::Load(batch.energy[b]) * atten).Store(batch.energy[b]);
    }
}

[[nodiscard]] inline uint32_t IntersectSphere8(
    const Float8& ox, const Float8& oy, const Float8& oz,
    const Float8& dx, const Float8& dy, const Float8& dz,
    const glm::vec3& center,
    float radiusSq,
    const Float8& segLen8,
    float minChord,
    uint32_t activeMask,
    float* outNearTArr,
    float* outFarTArr
) noexcept {
    const Float8 ocx = ox - Float8::Set1(center.x);
    const Float8 ocy = oy - Float8::Set1(center.y);
    const Float8 ocz = oz - Float8::Set1(center.z);

    const Float8 a = Fma(dx, dx, Fma(dy, dy, dz * dz));
    const Float8 bHalf = Fma(ocx, dx, Fma(ocy, dy, ocz * dz));
    const Float8 c = Fma(ocx, ocx, Fma(ocy, ocy, ocz * ocz)) - Float8::Set1(radiusSq);
    const Float8 disc = Fma(bHalf, bHalf, -(a * c));

    const Float8 zero = Float8::Zero();
    const uint32_t discMask = activeMask & static_cast<uint32_t>(MoveMask(disc >= zero));
    if (discMask == 0u) {
        return 0u;
    }

    const Float8 sqrtD = Sqrt(Max(disc, zero));
    const Float8 invA = Float8::Set1(1.0f) / a;
    const Float8 t1 = (-bHalf - sqrtD) * invA;
    const Float8 t2 = (-bHalf + sqrtD) * invA;

    const Float8 nearT = Max(t1, zero);
    const Float8 farT = Min(t2, segLen8);
    nearT.Store(outNearTArr);
    farT.Store(outFarTArr);

    const Float8 chord = farT - nearT;
    const Float8 chordOk = (minChord > 0.0f) ? (chord > Float8::Set1(minChord)) : (farT >= nearT);
    const Float8 valid = (disc >= zero) & (t2 >= zero) & (t1 <= segLen8) & chordOk;
    return activeMask & static_cast<uint32_t>(MoveMask(valid));
}

inline void CheckReceiver8(
    const RayBatch8& batch,
    const Float8& segment8,
    uint32_t receiverMask,
    const detail::ReceiverCache& cache,
    const Settings& settings,
    bool hasAirAbsorption,
    Echogram& outEchogram,
    TraceStats& outStats
) {
    ACOUSTICS_PROFILE_PHASE(receiver);
    const Float8 ox = Float8::Load(batch.ox);
    const Float8 oy = Float8::Load(batch.oy);
    const Float8 oz = Float8::Load(batch.oz);
    const Float8 dx = Float8::Load(batch.dx);
    const Float8 dy = Float8::Load(batch.dy);
    const Float8 dz = Float8::Load(batch.dz);

    alignas(32) float leftNear[8]{};
    alignas(32) float leftFar[8]{};
    alignas(32) float rightNear[8]{};
    alignas(32) float rightFar[8]{};

    const uint32_t leftMask = IntersectSphere8(
        ox, oy, oz, dx, dy, dz,
        cache.leftEar, cache.earRadiusSq, segment8, 1e-7f, receiverMask, leftNear, leftFar
    );
    const uint32_t rightMask = IntersectSphere8(
        ox, oy, oz, dx, dy, dz,
        cache.rightEar, cache.earRadiusSq, segment8, 1e-7f, receiverMask, rightNear, rightFar
    );

    const uint32_t anyEarMask = leftMask | rightMask;
    if (anyEarMask == 0u) {
        return; // Fast-Path Skip (>99% of segments)
    }

    alignas(32) float headNear[8]{};
    alignas(32) float headFar[8]{};
    uint32_t headMask = 0u;
    if (cache.headShadow) {
        headMask = IntersectSphere8(
            ox, oy, oz, dx, dy, dz,
            cache.headCenter, cache.headRadiusSq, segment8, 0.0f, anyEarMask, headNear, headFar
        );
    }

    const auto depositSide = [&](bool isLeft, uint32_t hitMask, const float* nearArr, const float* farArr) {
        uint32_t m = hitMask;
        while (m != 0u) {
            const int lane = std::countr_zero(m);
            m &= m - 1u;

            ++outStats.earHits;
            if (isLeft) {
                ++outStats.leftEarHits;
            } else {
                ++outStats.rightEarHits;
            }

            const float nearT = nearArr[lane];
            const float farT = farArr[lane];
            const float chord = farT - nearT;
            const float midT = (nearT + farT) * 0.5f;

            bool occluded = false;
            if (cache.headShadow && ((headMask & (1u << lane)) != 0u) && (headNear[lane] + 1e-4f < nearT)) {
                ++outStats.headOcclusions;
                occluded = true;
            }

            OctaveBands rayEnergy;
            for (int b = 0; b < 7; ++b) {
                rayEnergy[b] = batch.energy[b][lane];
            }
            rayEnergy.values[7] = 0.0f;

            OctaveBands arriving = hasAirAbsorption
                ? simd::AttenuateAtDistanceAvx2(rayEnergy, midT, settings.airAbsorption)
                : rayEnergy;
            if (occluded) {
                arriving *= cache.headTransmittance;
            }

            const OctaveBands deposited = arriving * (chord * cache.invSpeedVd);
            const float tStart = (batch.distanceTraveled[lane] + nearT) * cache.invSpeedOfSound;
            const float tEnd = (batch.distanceTraveled[lane] + farT) * cache.invSpeedOfSound;
            outEchogram.DepositChordSpan(isLeft, tStart, tEnd, deposited);
        }
    };

    depositSide(true, leftMask, leftNear, leftFar);
    depositSide(false, rightMask, rightNear, rightFar);
}

ACOUSTICS_FORCE_INLINE void EmitRays8(
    const Source& source,
    const SpotSourceCache& spotCache,
    const ParallelSourceCache& parallelCache,
    const uint32_t* rayIndices,
    uint32_t totalRays,
    SimdRng8& rng,
    Float8& outOx, Float8& outOy, Float8& outOz,
    Float8& outDx, Float8& outDy, Float8& outDz,
    Float8& outIx, Float8& outIy, Float8& outIz,
    Float8& outFalloff
) noexcept {
    outOx = Float8::Set1(source.position.x);
    outOy = Float8::Set1(source.position.y);
    outOz = Float8::Set1(source.position.z);
    outDx = Float8::Zero();
    outDy = Float8::Zero();
    outDz = Float8::Set1(-1.0f);
    outFalloff = Float8::Set1(1.0f);

    if (source.pattern == Source::Pattern::Omni) {
        SampleFibonacciSphere8(rayIndices, totalRays, outDx, outDy, outDz);
    } else if (source.pattern == Source::Pattern::Cone) {
        SampleSpotCone8(spotCache, rng, outDx, outDy, outDz, outFalloff);
    } else if (source.pattern == Source::Pattern::Parallel) {
        SampleParallelRay8(parallelCache, rayIndices, totalRays, outOx, outOy, outOz, outDx, outDy, outDz);
    }

    outIx = ComputeInvDirComponent8(outDx);
    outIy = ComputeInvDirComponent8(outDy);
    outIz = ComputeInvDirComponent8(outDz);
}

} // namespace

#endif // ACOUSTICS_HAS_AVX2

template <bool Experimental>
static void TraceRayRangeAvx2Impl(
    uint32_t sourceIndex,
    uint32_t beginRay,
    uint32_t endRay,
    const Source& source,
    const Receiver& receiver,
    const BVH& bvh,
    const AcousticMaterialLibrary& materials,
    const Settings& settings,
    Echogram& outEchogram,
    TraceStats& outStats,
    std::vector<RayDebugSegment>* outDebugSegments
) {
#if ACOUSTICS_HAS_AVX2
    ACOUSTICS_PROFILE_RANGE("avx2");
    ScopedDenormalsOff denormGuard;

    if (beginRay >= endRay || settings.raysPerSource == 0u) {
        return;
    }

    const OctaveBands rayInitialEnergy = source.power / static_cast<float>(settings.raysPerSource);
    const float initialMaxEnergy = rayInitialEnergy.MaxEnergy();
    if (initialMaxEnergy <= 0.0f) {
        return;
    }

    const detail::ReceiverCache receiverCache = detail::BuildReceiverCache(receiver, settings);
    const SpotSourceCache spotCache = (source.pattern == Source::Pattern::Cone) ? BuildSpotCache(source) : SpotSourceCache{};
    const ParallelSourceCache parallelCache = (source.pattern == Source::Pattern::Parallel) ? BuildParallelCache(source) : ParallelSourceCache{};

    // Cache reflected energy, transmission, attenuation, and scattering per material ID for O(1) lookup.
    const auto& allMats = materials.GetAllMaterials();
    const size_t matCount = allMats.size();
    std::vector<OctaveBands> matReflCache(matCount + 1);
    std::vector<OctaveBands> matTransCache(matCount + 1);
    std::vector<OctaveBands> matAttenCache(matCount + 1);
    std::vector<float> matTransProbCache(matCount + 1);
    std::vector<float> matScatterCache(matCount + 1);
    auto computeTransProb = [&](const OctaveBands& refl, const OctaveBands& trans) -> float {
        if (!settings.enableTransmission) return 0.0f;
        const float maxTrans = trans.MaxEnergy();
        if (maxTrans <= 0.0f) return 0.0f;
        const float maxRefl = refl.MaxEnergy();
        if (maxRefl <= 0.0f) return 1.0f;
        return std::clamp(maxTrans / (maxRefl + maxTrans), 0.05f, 0.50f);
    };
    for (size_t i = 0; i < matCount; ++i) {
        matReflCache[i] = allMats[i].ReflectedEnergy();
        for (int b = 0; b < 7; ++b) {
            matTransCache[i][b] = std::max(0.0f, allMats[i].transmission[b]);
            matAttenCache[i][b] = std::max(0.0f, allMats[i].attenuationPerMeter[b]);
        }
        matTransProbCache[i] = computeTransProb(matReflCache[i], matTransCache[i]);
        matScatterCache[i] = std::clamp(allMats[i].scattering, 0.0f, 1.0f);
    }
    const AcousticMaterial& fallbackMat = materials.GetMaterial(std::numeric_limits<uint32_t>::max());
    matReflCache[matCount] = fallbackMat.ReflectedEnergy();
    for (int b = 0; b < 7; ++b) {
        matTransCache[matCount][b] = std::max(0.0f, fallbackMat.transmission[b]);
        matAttenCache[matCount][b] = std::max(0.0f, fallbackMat.attenuationPerMeter[b]);
    }
    matTransProbCache[matCount] = computeTransProb(matReflCache[matCount], matTransCache[matCount]);
    matScatterCache[matCount] = std::clamp(fallbackMat.scattering, 0.0f, 1.0f);

    const bool hasAirAbsorption = settings.airAbsorption.MaxEnergy() > 0.0f;
    Float8 negAir8[7];
    for (int b = 0; b < 7; ++b) {
        negAir8[b] = Float8::Set1(-std::max(0.0f, settings.airAbsorption[b]));
    }

    const Float8 maxTotalDist8 = Float8::Set1(settings.speedOfSound * settings.maxDuration);
    const Float8 maxSegDist8 = Float8::Set1(settings.maxSegmentDistance);
    const Int8 maxBouncesVec = Int8::Set1(static_cast<int32_t>(
        std::min<uint32_t>(settings.maxBounces, static_cast<uint32_t>(std::numeric_limits<int32_t>::max()))
    ));
    const float rrThreshold = initialMaxEnergy * settings.minEnergyFraction;
    const Float8 rrThreshold8 = Float8::Set1(rrThreshold);
    const Float8 rrProb8 = Float8::Set1(settings.russianRouletteProb);
    const Float8 rrSurviveScale8 = Float8::Set1(
        settings.russianRouletteProb < 1.0f ? (1.0f / (1.0f - settings.russianRouletteProb)) : 0.0f
    );
    const Float8 offset8 = Float8::Set1(settings.rayOffset);
    const bool skipDirectOnBounce0 = settings.enableDirectSound && (source.pattern == Source::Pattern::Omni ||
        (settings.externalDirect && source.pattern == Source::Pattern::Cone));
    const auto& bvh4Nodes = bvh.GetBVH4Nodes();
    const auto& triPackets = bvh.GetTrianglePackets();
    const auto& multiLeaves = bvh.GetMultiPacketLeaves();
    const auto& triangles = bvh.GetTriangles();
    std::vector<packet_geometry::TriangleEdges> directEdges;
    const bool direct = settings.enableSmallScenePacketGeometry &&
        triangles.size() <= settings.directPacketTriangleLimit;
    const auto* packetNodes = Experimental && settings.enablePacketBvh && !direct &&
        !bvh.GetNodes().empty() ? &bvh.GetNodes() : nullptr;
    if (direct || packetNodes) {
        directEdges.reserve(triangles.size());
        for (const AcousticTriangle& triangle : triangles)
            directEdges.emplace_back(triangle);
    }

    RayBatch8 batch{};
    SimdRng8 rng;
    uint32_t nextRay = beginRay;
    uint32_t debugRayMask = 0u;

    while (nextRay < endRay || batch.activeMask != 0u) {
        // Local Ray Regeneration: keep all 8 SIMD lanes populated while rays remain in [beginRay, endRay).
        if (nextRay < endRay && batch.activeMask != 0xFFu) {
            ACOUSTICS_PROFILE_ADD(refills, 1);
            const uint32_t emptyMask = (~batch.activeMask) & 0xFFu;
            const uint32_t remainingRays = endRay - nextRay;

            if (emptyMask == 0xFFu && remainingRays >= 8u) {
                rng.SeedBatch(settings.randomSeed, sourceIndex, nextRay);

                alignas(32) uint32_t rayIndices[8]{};
                for (uint32_t k = 0; k < 8u; ++k) {
                    rayIndices[k] = nextRay + k;
                }

                Float8 ox, oy, oz, dx, dy, dz, ix, iy, iz, falloff;
                EmitRays8(
                    source, spotCache, parallelCache, rayIndices, settings.raysPerSource, rng,
                    ox, oy, oz, dx, dy, dz, ix, iy, iz, falloff
                );

                ox.Store(batch.ox);
                oy.Store(batch.oy);
                oz.Store(batch.oz);
                dx.Store(batch.dx);
                dy.Store(batch.dy);
                dz.Store(batch.dz);
                ix.Store(batch.ix);
                iy.Store(batch.iy);
                iz.Store(batch.iz);
                for (int b = 0; b < 7; ++b) {
                    (Float8::Set1(rayInitialEnergy[b]) * falloff).Store(batch.energy[b]);
                }
                Float8::Zero().Store(batch.distanceTraveled);
                Int8::Zero().Store(reinterpret_cast<int32_t*>(batch.bounceCount));

                batch.activeMask = 0xFFu;
                batch.inWallMask = 0u;
                if (outDebugSegments) {
                    debugRayMask = 0u;
                    for (uint32_t k = 0; k < 8u; ++k) {
                        if (detail::ShouldCaptureDebugRay(nextRay + k, settings.raysPerSource)) {
                            debugRayMask |= (1u << k);
                        }
                    }
                }
                nextRay += 8u;
                outStats.emitted += 8u;
            } else {
                alignas(32) uint32_t rayIndices[8]{};
                uint32_t refillBits = 0u;
                uint32_t count = 0u;
                uint32_t fillMask = emptyMask;
                while (fillMask != 0u && nextRay < endRay) {
                    const int lane = std::countr_zero(fillMask);
                    fillMask &= fillMask - 1u;
                    rayIndices[lane] = nextRay++;
                    refillBits |= (1u << lane);
                    ++count;
                }

                SimdRng8 emitRng;
                emitRng.SeedSelected(settings.randomSeed, sourceIndex, rayIndices, refillBits);

                Float8 ox, oy, oz, dx, dy, dz, ix, iy, iz, falloff;
                EmitRays8(
                    source, spotCache, parallelCache, rayIndices, settings.raysPerSource, emitRng,
                    ox, oy, oz, dx, dy, dz, ix, iy, iz, falloff
                );

                const __m256i bitPositions = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
                const __m256i maskBroadcast = _mm256_set1_epi32(static_cast<int32_t>(refillBits));
                const __m256i refillMaskI = _mm256_cmpeq_epi32(
                    _mm256_and_si256(maskBroadcast, bitPositions), bitPositions
                );
                const Float8 refillMask(_mm256_castsi256_ps(refillMaskI));

                Blend(refillMask, ox, Float8::Load(batch.ox)).Store(batch.ox);
                Blend(refillMask, oy, Float8::Load(batch.oy)).Store(batch.oy);
                Blend(refillMask, oz, Float8::Load(batch.oz)).Store(batch.oz);
                Blend(refillMask, dx, Float8::Load(batch.dx)).Store(batch.dx);
                Blend(refillMask, dy, Float8::Load(batch.dy)).Store(batch.dy);
                Blend(refillMask, dz, Float8::Load(batch.dz)).Store(batch.dz);
                Blend(refillMask, ix, Float8::Load(batch.ix)).Store(batch.ix);
                Blend(refillMask, iy, Float8::Load(batch.iy)).Store(batch.iy);
                Blend(refillMask, iz, Float8::Load(batch.iz)).Store(batch.iz);
                for (int b = 0; b < 7; ++b) {
                    const Float8 initE = Float8::Set1(rayInitialEnergy[b]) * falloff;
                    Blend(refillMask, initE, Float8::Load(batch.energy[b])).Store(batch.energy[b]);
                }
                Blend(refillMask, Float8::Zero(), Float8::Load(batch.distanceTraveled)).Store(batch.distanceTraveled);

                const __m256i curBounces = _mm256_load_si256(reinterpret_cast<const __m256i*>(batch.bounceCount));
                _mm256_store_si256(
                    reinterpret_cast<__m256i*>(batch.bounceCount),
                    _mm256_andnot_si256(refillMaskI, curBounces)
                );

                rng.BlendFrom(emitRng, refillMaskI);
                batch.activeMask |= refillBits;
                batch.inWallMask &= ~refillBits;
                outStats.emitted += count;

                if (outDebugSegments) {
                    uint32_t dm = refillBits;
                    while (dm != 0u) {
                        const int lane = std::countr_zero(dm);
                        dm &= dm - 1u;
                        if (detail::ShouldCaptureDebugRay(rayIndices[lane], settings.raysPerSource)) {
                            debugRayMask |= (1u << lane);
                        } else {
                            debugRayMask &= ~(1u << lane);
                        }
                    }
                }
            }
        }

        if (batch.activeMask == 0u) {
            break;
        }

        ACOUSTICS_PROFILE_ADD(packets, 1);
        ACOUSTICS_PROFILE_ADD(fullPackets, batch.activeMask == 0xFFu);
        ACOUSTICS_PROFILE_ADD(activeLanes, std::popcount(batch.activeMask));

        const Float8 distTraveled = Float8::Load(batch.distanceTraveled);
        const Float8 remaining = maxTotalDist8 - distTraveled;

        alignas(32) float maxTArr[8]{};
        Min(remaining, maxSegDist8).Store(maxTArr);

        alignas(32) float segmentArr[8]{};
        alignas(32) float nxArr[8]{};
        alignas(32) float nyArr[8]{};
        alignas(32) float nzArr[8]{};
        alignas(32) uint32_t matIdArr[8]{};
        uint32_t hitMask = 0u;

        {
            ACOUSTICS_PROFILE_PHASE(geometry);
            uint32_t m = batch.activeMask;
            if (!directEdges.empty()) {
                Float8::Load(maxTArr).Store(segmentArr);
                if constexpr (Experimental) {
                    if (packetNodes && settings.packetBvhFastSlabs) {
                        hitMask = TracePacketGeometry8<true>(batch, triangles, directEdges, packetNodes,
                            settings.packetBvhMinLanes, offset8, segmentArr, nxArr, nyArr, nzArr, matIdArr, m);
                    } else if (packetNodes) {
                        hitMask = TracePacketGeometry8<false>(batch, triangles, directEdges, packetNodes,
                            settings.packetBvhMinLanes, offset8, segmentArr, nxArr, nyArr, nzArr, matIdArr, m);
                    } else {
                        hitMask = TraceDirect8(batch, triangles, directEdges, offset8,
                                               segmentArr, nxArr, nyArr, nzArr, matIdArr, m);
                    }
                } else {
                    hitMask = TraceDirect8(batch, triangles, directEdges, offset8,
                                           segmentArr, nxArr, nyArr, nzArr, matIdArr, m);
                }
            }
            while (m != 0u) {
                const int lane = std::countr_zero(m);
                m &= m - 1u;

                const glm::vec3 origin(batch.ox[lane], batch.oy[lane], batch.oz[lane]);
                const glm::vec3 dir(batch.dx[lane], batch.dy[lane], batch.dz[lane]);
                const glm::vec3 invDir(batch.ix[lane], batch.iy[lane], batch.iz[lane]);

                AcousticHit hit;
                const bool found = Experimental && settings.enableLeanBvh4
                    ? bvh_detail::IntersectBVH4Core<false, false>(bvh4Nodes, triPackets, multiLeaves,
                        origin, dir, invDir, settings.rayOffset, maxTArr[lane], hit)
                    : bvh_detail::IntersectBVH4Core<false>(bvh4Nodes, triPackets, multiLeaves,
                        origin, dir, invDir, settings.rayOffset, maxTArr[lane], hit);
                if (found) {
                    segmentArr[lane] = hit.distance;
                    nxArr[lane] = hit.normal.x;
                    nyArr[lane] = hit.normal.y;
                    nzArr[lane] = hit.normal.z;
                    matIdArr[lane] = hit.materialId;
                    hitMask |= (1u << lane);
                } else {
                    segmentArr[lane] = maxTArr[lane];
                }
            }
        }

        if (outDebugSegments) {
            uint32_t dm = debugRayMask & batch.activeMask;
            while (dm != 0u) {
                const int lane = std::countr_zero(dm);
                dm &= dm - 1u;
                const glm::vec3 origin(batch.ox[lane], batch.oy[lane], batch.oz[lane]);
                const glm::vec3 dir(batch.dx[lane], batch.dy[lane], batch.dz[lane]);
                outDebugSegments->push_back({origin, origin + dir * segmentArr[lane], batch.bounceCount[lane]});
            }
        }

        outStats.segments += static_cast<uint64_t>(std::popcount(batch.activeMask));

        const Float8 segment8 = Float8::Load(segmentArr);

        uint32_t receiverMask = batch.activeMask & ~batch.inWallMask;
        if (skipDirectOnBounce0) {
            const Int8 bounces = Int8::Load(reinterpret_cast<const int32_t*>(batch.bounceCount));
            const uint32_t nonZeroBounce = static_cast<uint32_t>(_mm256_movemask_ps(
                _mm256_castsi256_ps(_mm256_cmpgt_epi32(bounces.v, _mm256_setzero_si256()))
            ));
            receiverMask &= nonZeroBounce;
        }
        if (receiverMask != 0u) {
            CheckReceiver8(batch, segment8, receiverMask, receiverCache, settings, hasAirAbsorption, outEchogram, outStats);
        }

        // Advance origin and accumulate path length.
        const Float8 curDx = Float8::Load(batch.dx);
        const Float8 curDy = Float8::Load(batch.dy);
        const Float8 curDz = Float8::Load(batch.dz);
        Fma(curDx, segment8, Float8::Load(batch.ox)).Store(batch.ox);
        Fma(curDy, segment8, Float8::Load(batch.oy)).Store(batch.oy);
        Fma(curDz, segment8, Float8::Load(batch.oz)).Store(batch.oz);
        const Float8 newDistTraveled = distTraveled + segment8;
        newDistTraveled.Store(batch.distanceTraveled);

        if (batch.inWallMask != 0u) {
            uint32_t wallIter = batch.activeMask & batch.inWallMask;
            while (wallIter != 0u) {
                const int lane = std::countr_zero(wallIter);
                wallIter &= wallIter - 1u;
                const uint32_t wId = batch.wallMatId[lane];
                const size_t wIdx = (wId < matCount) ? static_cast<size_t>(wId) : matCount;
                const OctaveBands& atten = matAttenCache[wIdx];
                const float d = std::max(0.0f, segmentArr[lane]);
                for (int b = 0; b < 7; ++b) {
                    batch.energy[b][lane] *= std::exp(-atten[b] * d);
                }
            }
        }
        if (hasAirAbsorption) {
            const uint32_t airMask = batch.activeMask & ~batch.inWallMask;
            if (airMask == batch.activeMask) {
                AtDistance8(batch, segment8, negAir8);
            } else if (airMask != 0u) {
                uint32_t airIter = airMask;
                while (airIter != 0u) {
                    const int lane = std::countr_zero(airIter);
                    airIter &= airIter - 1u;
                    const float d = std::max(0.0f, segmentArr[lane]);
                    for (int b = 0; b < 7; ++b) {
                        batch.energy[b][lane] *= std::exp(-std::max(0.0f, settings.airAbsorption[b]) * d);
                    }
                }
            }
        }

        const uint32_t escapedMask = batch.activeMask & ~hitMask;
        outStats.escaped += static_cast<uint64_t>(std::popcount(escapedMask));
        batch.inWallMask &= ~escapedMask;

        batch.activeMask &= hitMask;
        if (batch.activeMask == 0u) {
            continue;
        }

        // Handle rays exiting a solid wall: exit cleanly without counting a reflection bounce.
        uint32_t exitedWallMask = 0u;
        if ((batch.activeMask & batch.inWallMask) != 0u) {
            uint32_t exitIter = batch.activeMask & batch.inWallMask;
            while (exitIter != 0u) {
                const int lane = std::countr_zero(exitIter);
                exitIter &= exitIter - 1u;
                batch.inWallMask &= ~(1u << lane);
                batch.ox[lane] += batch.dx[lane] * settings.rayOffset;
                batch.oy[lane] += batch.dy[lane] * settings.rayOffset;
                batch.oz[lane] += batch.dz[lane] * settings.rayOffset;
                exitedWallMask |= (1u << lane);
            }
        }

        uint32_t bounceMask = batch.activeMask & ~exitedWallMask;
        outStats.surfaceHits += static_cast<uint64_t>(std::popcount(bounceMask));
        if (bounceMask == 0u) {
            const Float8 remainingAfter = maxTotalDist8 - newDistTraveled;
            batch.activeMask &= static_cast<uint32_t>(MoveMask(remainingAfter > Float8::Zero()));
            continue;
        }

        const Int8 bounces = Int8::Load(reinterpret_cast<const int32_t*>(batch.bounceCount));
        const uint32_t underMaxBounces = static_cast<uint32_t>(_mm256_movemask_ps(
            _mm256_castsi256_ps(_mm256_cmpgt_epi32(maxBouncesVec.v, bounces.v))
        ));
        batch.activeMask &= (underMaxBounces | exitedWallMask);
        bounceMask &= underMaxBounces;
        if (bounceMask == 0u) {
            const Float8 remainingAfter = maxTotalDist8 - newDistTraveled;
            batch.activeMask &= static_cast<uint32_t>(MoveMask(remainingAfter > Float8::Zero()));
            continue;
        }

        // Draw a fixed set of 5 random vectors per bounce so every lane's RNG state
        // stays 100% independent of all other lanes in the batch.
        const Float8 xiScatter = rng.NextFloat();
        const Float8 xi1 = rng.NextFloat();
        const Float8 xi2 = rng.NextFloat();
        const Float8 xiRR = rng.NextFloat();
        const Float8 xiTrans = rng.NextFloat();

        alignas(32) float xiTransArr[8]{};
        xiTrans.Store(xiTransArr);

        alignas(32) float matScale[7][8]{};
        alignas(32) float scatterArr[8]{};
        uint32_t transMask = 0u;
        uint32_t hitIter = bounceMask;
        while (hitIter != 0u) {
            const int lane = std::countr_zero(hitIter);
            hitIter &= hitIter - 1u;
            const uint32_t id = matIdArr[lane];
            const size_t cacheIdx = (id < matCount) ? static_cast<size_t>(id) : matCount;
            const float pTrans = matTransProbCache[cacheIdx];
            if (pTrans > 0.0f && xiTransArr[lane] < pTrans) {
                transMask |= (1u << lane);
                batch.inWallMask |= (1u << lane);
                batch.wallMatId[lane] = id;
                const float invP = 1.0f / pTrans;
                const OctaveBands& trans = matTransCache[cacheIdx];
                for (int b = 0; b < 7; ++b) {
                    matScale[b][lane] = trans[b] * invP;
                }
            } else {
                const float reflScale = (pTrans > 0.0f) ? (1.0f / (1.0f - pTrans)) : 1.0f;
                const OctaveBands& refl = matReflCache[cacheIdx];
                for (int b = 0; b < 7; ++b) {
                    matScale[b][lane] = refl[b] * reflScale;
                }
            }
            scatterArr[lane] = matScatterCache[cacheIdx];
        }
        outStats.transmissions += static_cast<uint64_t>(std::popcount(transMask));

        Float8 currentMax = Float8::Zero();
        for (int b = 0; b < 7; ++b) {
            const Float8 e = Float8::Load(batch.energy[b]) * Float8::Load(matScale[b]);
            const Float8 orig = Float8::Load(batch.energy[b]);
            const Float8 bounceMaskF(_mm256_castsi256_ps(_mm256_cmpeq_epi32(
                _mm256_and_si256(_mm256_set1_epi32(static_cast<int32_t>(bounceMask)),
                                 _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128)),
                _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128))));
            const Float8 updated = Blend(bounceMaskF, e, orig);
            updated.Store(batch.energy[b]);
            currentMax = (b == 0) ? updated : Max(currentMax, updated);
        }

        // Russian roulette (unbiased termination below -60 dB).
        const Float8 belowThreshold = currentMax < rrThreshold8;
        const Float8 rrKill = belowThreshold & (xiRR < rrProb8);
        const uint32_t rrKillBits = bounceMask & static_cast<uint32_t>(MoveMask(rrKill));
        outStats.russianRouletteKills += static_cast<uint64_t>(std::popcount(rrKillBits));
        batch.activeMask &= ~rrKillBits;
        batch.inWallMask &= ~rrKillBits;
        bounceMask &= ~rrKillBits;
        transMask &= ~rrKillBits;
        if (batch.activeMask == 0u) {
            continue;
        }

        if ((static_cast<uint32_t>(MoveMask(belowThreshold)) & bounceMask) != 0u) {
            const Float8 rrScale = Blend(belowThreshold, rrSurviveScale8, Float8::Set1(1.0f));
            const Float8 bounceMaskF(_mm256_castsi256_ps(_mm256_cmpeq_epi32(
                _mm256_and_si256(_mm256_set1_epi32(static_cast<int32_t>(bounceMask)),
                                 _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128)),
                _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128))));
            for (int b = 0; b < 7; ++b) {
                const Float8 orig = Float8::Load(batch.energy[b]);
                Blend(bounceMaskF, orig * rrScale, orig).Store(batch.energy[b]);
            }
        }

        const uint32_t reflectMask = bounceMask & ~transMask;
        if (reflectMask != 0u) {
            // Orient hit normal towards incoming ray.
            Float8 nx = Float8::Load(nxArr);
            Float8 ny = Float8::Load(nyArr);
            Float8 nz = Float8::Load(nzArr);
            SafeUnit8(nx, ny, nz, Float8::Zero(), Float8::Set1(1.0f), Float8::Zero());

            Float8 ndotd = Fma(nx, curDx, Fma(ny, curDy, nz * curDz));
            const Float8 flipMask = ndotd >= Float8::Zero();
            nx = Blend(flipMask, -nx, nx);
            ny = Blend(flipMask, -ny, ny);
            nz = Blend(flipMask, -nz, nz);
            ndotd = Blend(flipMask, -ndotd, ndotd);

            // Specular reflection vs Lambertian diffuse scattering.
            Float8 specX, specY, specZ;
            Reflect8(curDx, curDy, curDz, nx, ny, nz, ndotd, specX, specY, specZ);

            const Float8 isDiffuse = xiScatter < Float8::Load(scatterArr);
            Float8 nextDx = specX;
            Float8 nextDy = specY;
            Float8 nextDz = specZ;
            if ((static_cast<uint32_t>(MoveMask(isDiffuse)) & reflectMask) != 0u) {
                Float8 diffX, diffY, diffZ;
                SampleCosineHemisphere8(nx, ny, nz, xi1, xi2, diffX, diffY, diffZ);
                nextDx = Blend(isDiffuse, diffX, specX);
                nextDy = Blend(isDiffuse, diffY, specY);
                nextDz = Blend(isDiffuse, diffZ, specZ);
            }
            SafeUnit8(nextDx, nextDy, nextDz, nx, ny, nz);

            const Float8 reflMaskF(_mm256_castsi256_ps(_mm256_cmpeq_epi32(
                _mm256_and_si256(_mm256_set1_epi32(static_cast<int32_t>(reflectMask)),
                                 _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128)),
                _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128))));

            // Offset origin along surface normal to prevent self-intersection.
            Blend(reflMaskF, Fma(nx, offset8, Float8::Load(batch.ox)), Float8::Load(batch.ox)).Store(batch.ox);
            Blend(reflMaskF, Fma(ny, offset8, Float8::Load(batch.oy)), Float8::Load(batch.oy)).Store(batch.oy);
            Blend(reflMaskF, Fma(nz, offset8, Float8::Load(batch.oz)), Float8::Load(batch.oz)).Store(batch.oz);

            Blend(reflMaskF, nextDx, curDx).Store(batch.dx);
            Blend(reflMaskF, nextDy, curDy).Store(batch.dy);
            Blend(reflMaskF, nextDz, curDz).Store(batch.dz);
        }

        if (transMask != 0u) {
            uint32_t tIter = transMask;
            while (tIter != 0u) {
                const int lane = std::countr_zero(tIter);
                tIter &= tIter - 1u;
                batch.ox[lane] += batch.dx[lane] * settings.rayOffset;
                batch.oy[lane] += batch.dy[lane] * settings.rayOffset;
                batch.oz[lane] += batch.dz[lane] * settings.rayOffset;
            }
        }

        if (reflectMask != 0u) {
            UpdateInvDirection8(batch);
        }

        if (bounceMask != 0u) {
            const __m256i bitPos = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
            const __m256i bMaskI = _mm256_cmpeq_epi32(
                _mm256_and_si256(_mm256_set1_epi32(static_cast<int32_t>(bounceMask)), bitPos),
                bitPos);
            const __m256i inc = _mm256_and_si256(bMaskI, _mm256_set1_epi32(1));
            _mm256_store_si256(
                reinterpret_cast<__m256i*>(batch.bounceCount),
                _mm256_add_epi32(bounces.v, inc));
        }

        // Retire lanes that have reached maxDuration immediately so dead slots refill next iteration.
        const Float8 remainingAfter = maxTotalDist8 - newDistTraveled;
        batch.activeMask &= static_cast<uint32_t>(MoveMask(remainingAfter > Float8::Zero()));
    }
#else
    TraceRayRangeSse2(
        sourceIndex, beginRay, endRay, source, receiver, bvh, materials, settings,
        outEchogram, outStats, outDebugSegments
    );
#endif
}

void TraceRayRangeAvx2(
    uint32_t sourceIndex, uint32_t beginRay, uint32_t endRay, const Source& source,
    const Receiver& receiver, const BVH& bvh, const AcousticMaterialLibrary& materials,
    const Settings& settings, Echogram& outEchogram, TraceStats& outStats,
    std::vector<RayDebugSegment>* outDebugSegments
) {
    if (settings.enablePacketBvh || settings.enableLeanBvh4) {
        TraceRayRangeAvx2Impl<true>(sourceIndex, beginRay, endRay, source, receiver, bvh, materials,
                                   settings, outEchogram, outStats, outDebugSegments);
    } else {
        TraceRayRangeAvx2Impl<false>(sourceIndex, beginRay, endRay, source, receiver, bvh, materials,
                                    settings, outEchogram, outStats, outDebugSegments);
    }
}

} // namespace acoustics
