#pragma once

#include "acoustics/AcousticGeometry.h"
#include "acoustics/SimdMath.h"

#include <limits>

#if ACOUSTICS_HAS_AVX2
namespace acoustics::packet_geometry {

using simd::Blend;
using simd::Float8;
using simd::Max;
using simd::Min;

struct Vector8 {
    Float8 x, y, z;

    static Vector8 Broadcast(glm::vec3 v) noexcept {
        return {Float8::Set1(v.x), Float8::Set1(v.y), Float8::Set1(v.z)};
    }
};

inline Vector8 operator-(Vector8 a, Vector8 b) noexcept {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

inline Vector8 Cross(Vector8 a, Vector8 b) noexcept {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

inline Float8 Dot(Vector8 a, Vector8 b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

struct TriangleEdges {
    glm::vec3 origin, edge1, edge2;

    explicit TriangleEdges(const AcousticTriangle& tri) noexcept
        : origin(tri.v0), edge1(tri.v1 - tri.v0), edge2(tri.v2 - tri.v0) {}
};

// Inputs and outputs are arranged by ray. Keep barycentrics as signed numerators
// until the range checks have discarded invalid lanes, as in TrianglePacket4.
inline Float8 IntersectTriangle8(Vector8 vertex, Vector8 edge1, Vector8 edge2,
                                 Vector8 origin, Vector8 direction, Float8 tMin, Float8 closest,
                                 Float8 active, Float8& distance) noexcept {
    const Vector8 p = Cross(direction, edge2);
    const Float8 det = Dot(edge1, p);
    const Float8 sign = det & Float8::Set1(-0.0f);
    const Float8 absDet = det ^ sign;
    const Vector8 delta = origin - vertex;
    const Float8 u = Dot(delta, p) ^ sign;
    const Vector8 q = Cross(delta, edge1);
    const Float8 v = Dot(direction, q) ^ sign;
    const Float8 t = Dot(edge2, q) ^ sign;
    const Float8 zero = Float8::Zero();
    const Float8 hit = active & (absDet >= Float8::Set1(1e-8f))
        & (u >= zero) & (u <= absDet) & (v >= zero) & ((u + v) <= absDet)
        & (t >= tMin * absDet) & (t <= closest * absDet);
    const Float8 one = Float8::Set1(1.0f);
    if (simd::MoveMask(hit) != 0)
        distance = Min(closest, t * (one / Blend(hit, absDet, one)));
    return hit;
}

inline Float8 IntersectTriangle8(const TriangleEdges& triangle, Vector8 origin, Vector8 direction,
                                 Float8 tMin, Float8 closest, Float8 active, Float8& distance) noexcept {
    return IntersectTriangle8(Vector8::Broadcast(triangle.origin), Vector8::Broadcast(triangle.edge1),
                              Vector8::Broadcast(triangle.edge2), origin, direction,
                              tMin, closest, active, distance);
}

inline Float8 ClipSlab8(Float8 lo, Float8 hi, Float8 origin, Float8 direction,
                       Float8 inverse, Float8& enter, Float8& exit) noexcept {
    const Float8 zero = Float8::Zero();
    const Float8 parallel = direction == zero;
    const Float8 inf = Float8::Set1(std::numeric_limits<float>::infinity());
    // Replace the reciprocal for parallel lanes before computing products.
    const Float8 safeInv = Blend(parallel, Float8::Set1(1.0f), inverse);
    const Float8 loDelta = lo - origin;
    const Float8 hiDelta = hi - origin;
    Float8 a = loDelta * safeInv;
    Float8 b = hiDelta * safeInv;
    const Float8 overflow = simd::Abs(safeInv) == inf;
    if (simd::MoveMask(overflow) != 0) {
        const Float8 divisor = Blend(overflow, direction, Float8::Set1(1.0f));
        a = Blend(overflow, loDelta / divisor, a);
        b = Blend(overflow, hiDelta / divisor, b);
    }
    enter = Max(enter, Blend(parallel, -inf, Min(a, b)));
    exit = Min(exit, Blend(parallel, inf, Max(a, b)));
    return (direction < zero) | (direction > zero) | (parallel & (origin >= lo) & (origin <= hi));
}

inline Float8 IntersectAABB8(Vector8 lower, Vector8 upper, Vector8 origin, Vector8 direction,
                             Vector8 inverse, Float8 tMin, Float8 tMax) noexcept {
    const Float8 x = ClipSlab8(lower.x, upper.x, origin.x, direction.x, inverse.x, tMin, tMax);
    const Float8 y = ClipSlab8(lower.y, upper.y, origin.y, direction.y, inverse.y, tMin, tMax);
    const Float8 z = ClipSlab8(lower.z, upper.z, origin.z, direction.z, inverse.z, tMin, tMax);
    return x & y & z & (tMin <= tMax);
}

inline Float8 IntersectAABB8(const AABB& box, Vector8 origin, Vector8 direction,
                             Vector8 inverse, Float8 tMin, Float8 tMax) noexcept {
    return IntersectAABB8(Vector8::Broadcast(box.min), Vector8::Broadcast(box.max),
                          origin, direction, inverse, tMin, tMax);
}

// The tracer has already clamped parallel reciprocals to finite values.
inline Float8 IntersectFiniteAABB8(const AABB& box, Vector8 origin, Vector8 inverse,
                                  Float8 tMin, Float8 tMax) noexcept {
    const Vector8 lo = Vector8::Broadcast(box.min) - origin;
    const Vector8 hi = Vector8::Broadcast(box.max) - origin;
    const Float8 x0 = lo.x * inverse.x, x1 = hi.x * inverse.x;
    const Float8 y0 = lo.y * inverse.y, y1 = hi.y * inverse.y;
    const Float8 z0 = lo.z * inverse.z, z1 = hi.z * inverse.z;
    const Float8 near = Max(tMin, Max(Min(x0, x1), Max(Min(y0, y1), Min(z0, z1))));
    const Float8 far = Min(tMax, Min(Max(x0, x1), Min(Max(y0, y1), Max(z0, z1))));
    return near <= far;
}

inline Float8 LaneMask8(uint32_t bits) noexcept {
    const __m256i lanes = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    return Float8(_mm256_castsi256_ps(_mm256_cmpeq_epi32(
        _mm256_and_si256(_mm256_set1_epi32(static_cast<int>(bits)), lanes), lanes)));
}

} // namespace acoustics::packet_geometry
#endif
