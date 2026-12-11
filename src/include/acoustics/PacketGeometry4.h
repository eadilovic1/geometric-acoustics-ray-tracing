#pragma once

#include "acoustics/BVH.h"
#include "acoustics/SimdMath.h"
#include "acoustics/SimdProfile.h"

#include <bit>

#if ACOUSTICS_HAS_SSE2
namespace acoustics::packet_geometry {
namespace sse2 {

using simd::Float4;

struct Vector4 {
    Float4 x, y, z;

    static Vector4 Broadcast(glm::vec3 v) {
        return {Float4::Set1(v.x), Float4::Set1(v.y), Float4::Set1(v.z)};
    }
};

inline Vector4 Pack(const AcousticRay (&rays)[4], glm::vec3 AcousticRay::*member) {
    const auto& a = rays[0].*member;
    const auto& b = rays[1].*member;
    const auto& c = rays[2].*member;
    const auto& d = rays[3].*member;
    return {Float4(_mm_setr_ps(a.x, b.x, c.x, d.x)),
            Float4(_mm_setr_ps(a.y, b.y, c.y, d.y)),
            Float4(_mm_setr_ps(a.z, b.z, c.z, d.z))};
}

inline Vector4 operator-(Vector4 a, Vector4 b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

inline Vector4 Cross(Vector4 a, Vector4 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

inline Float4 Dot(Vector4 a, Vector4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

} // namespace sse2

struct DirectTriangle4 {
    sse2::Vector4 origin, edge1, edge2;

    explicit DirectTriangle4(const AcousticTriangle& tri)
        : origin(sse2::Vector4::Broadcast(tri.v0)),
          edge1(sse2::Vector4::Broadcast(tri.v1 - tri.v0)),
          edge2(sse2::Vector4::Broadcast(tri.v2 - tri.v0)) {}
};

// The direct experiment leaves distance and winner packed until all triangles
// have been tested. Equal-distance lanes request the regular BVH4 tie rule.
inline unsigned IntersectDirect4(const std::vector<AcousticTriangle>& triangles,
                                 const std::vector<DirectTriangle4>& geometry,
                                 const AcousticRay (&rays)[4], const float (&limit)[4],
                                 float tMin, unsigned active, AcousticHit (&hits)[4]) {
    using namespace sse2;
    using simd::Blend;
    using simd::MoveMask;
    const Vector4 origin = Pack(rays, &AcousticRay::origin);
    const Vector4 direction = Pack(rays, &AcousticRay::direction);
    const auto laneBits = _mm_setr_epi32(1, 2, 4, 8);
    const auto requested = _mm_set1_epi32(static_cast<int>(active));
    const Float4 lanes(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_and_si128(requested, laneBits), laneBits)));
    const Float4 zero = Float4::Zero();
    const Float4 one = Float4::Set1(1.0f);
    Float4 closest = Float4::Load(limit);
    Float4 winner = zero;
    Float4 found = zero;
    Float4 ties = zero;
    for (size_t index = 0; index < triangles.size(); ++index) {
        ACOUSTICS_PROFILE_ADD(triangleTests4Rays, std::popcount(active));
        const DirectTriangle4& tri = geometry[index];
        const Vector4 e1 = tri.edge1;
        const Vector4 e2 = tri.edge2;
        const Vector4 p = Cross(direction, e2);
        const Float4 det = Dot(e1, p);
        const Float4 sign = det & Float4::Set1(-0.0f);
        const Float4 absDet = det ^ sign;
        const Vector4 delta = origin - tri.origin;
        const Vector4 q = Cross(delta, e1);
        const Float4 u = Dot(delta, p) ^ sign;
        const Float4 v = Dot(direction, q) ^ sign;
        const Float4 t = Dot(e2, q) ^ sign;
        const Float4 hit = lanes & (absDet >= Float4::Set1(1e-8f)) &
            (u >= zero) & (u <= absDet) & (v >= zero) & ((u + v) <= absDet) &
            (t >= Float4::Set1(tMin) * absDet) & (t <= closest * absDet);
        if (MoveMask(hit) == 0)
            continue;
        const Float4 distance = Float4::Min(closest, t * (one / Blend(hit, absDet, one)));
        ties = Blend(hit, found & (distance == closest), ties);
        closest = Blend(hit, distance, closest);
        winner = Blend(hit, Float4::Set1(static_cast<float>(index)), winner);
        found = found | hit;
    }

    const unsigned retry = static_cast<unsigned>(MoveMask(ties));
    unsigned pending = static_cast<unsigned>(MoveMask(found)) & ~retry;
    alignas(16) float distances[4], indices[4];
    closest.Store(distances);
    winner.Store(indices);
    for (; pending != 0; pending &= pending - 1) {
        const unsigned lane = std::countr_zero(pending);
        const AcousticTriangle& tri = triangles[static_cast<size_t>(indices[lane])];
        hits[lane].distance = distances[lane];
        hits[lane].normal = glm::dot(tri.normal, rays[lane].direction) < 0.0f ? tri.normal : -tri.normal;
        hits[lane].materialId = tri.materialId;
    }
    return retry;
}

} // namespace acoustics::packet_geometry
#endif
