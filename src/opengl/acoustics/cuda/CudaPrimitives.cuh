#pragma once

#include "CudaTypes.h"
#include <cuda_runtime.h>

namespace acoustics::cuda {

__device__ inline Vec3 Add(Vec3 a, Vec3 b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

__device__ inline Vec3 Subtract(Vec3 a, Vec3 b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

__device__ inline Vec3 Scale(Vec3 v, float scale) {
    return {v.x * scale, v.y * scale, v.z * scale};
}

__device__ inline float Dot(Vec3 a, Vec3 b) {
    return (a.x * b.x + a.y * b.y) + a.z * b.z;
}

__device__ inline Vec3 Cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

__device__ inline Vec3 UnitOr(Vec3 v, Vec3 fallback) {
    const float lengthSquared = Dot(v, v);
    return lengthSquared > 1e-12f ? Scale(v, 1.0f / sqrtf(lengthSquared)) : fallback;
}

__device__ inline Vec3 Reflect(Vec3 direction, Vec3 normal) {
    return Subtract(direction, Scale(normal, 2.0f * Dot(normal, direction)));
}

__device__ inline float Component(Vec3 v, unsigned axis) {
    return axis == 0 ? v.x : (axis == 1 ? v.y : v.z);
}

struct RayRng {
    uint32_t state;

    __device__ static RayRng Seed(uint32_t seed, uint32_t sourceIndex, uint32_t rayIndex) {
        // Match SimdRngScalar, including unsigned wraparound and zero-state replacement.
        uint32_t x = seed ^ (sourceIndex * 0x85EBCA6Bu) ^ (rayIndex * 0x9E3779B9u);
        x += 0x9E3779B9u;
        x = (x ^ (x >> 16)) * 0x85EBCA6Bu;
        x = (x ^ (x >> 13)) * 0xC2B2AE35u;
        x ^= x >> 16;
        return {x != 0u ? x : 0x6D2B79F5u};
    }

    __device__ uint32_t NextU32() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state * 0x9E3779B1u;
    }

    __device__ float NextFloat() {
        return static_cast<float>(NextU32() >> 8) * 0x1.0p-24f;
    }
};

__device__ inline Bands ScaleBands(Bands energy, float scale) {
    for (unsigned band = 0; band < BandCount; ++band) {
        energy.values[band] *= scale;
    }
    return energy;
}

__device__ inline Bands MultiplyBands(Bands energy, const Bands& factors) {
    for (unsigned band = 0; band < BandCount; ++band) {
        energy.values[band] *= factors.values[band];
    }
    return energy;
}

__device__ inline Bands Attenuate(Bands energy, const Bands& air, float distance) {
    const float d = fmaxf(0.0f, distance);
    for (unsigned band = 0; band < BandCount; ++band) {
        energy.values[band] *= expf(-fmaxf(0.0f, air.values[band]) * d);
    }
    return energy;
}

__device__ inline float MaxBand(const Bands& energy) {
    float result = energy.values[0];
    for (unsigned band = 1; band < BandCount; ++band) {
        result = fmaxf(result, energy.values[band]);
    }
    return result;
}

struct TriangleHit {
    float t, u, v;
};

__device__ inline bool IntersectTriangle(Ray ray, const Triangle& tri, float tMin, float tMax,
                                         TriangleHit& hit) {
    const Vec3 p = Cross(ray.direction, tri.edge2);
    const float det = Dot(tri.edge1, p);
    if (fabsf(det) < 1e-8f) return false;

    const float inverse = 1.0f / det;
    const Vec3 delta = Subtract(ray.origin, tri.v0);
    const float u = Dot(delta, p) * inverse;
    if (u < 0.0f || u > 1.0f) return false;

    const Vec3 q = Cross(delta, tri.edge1);
    const float v = Dot(ray.direction, q) * inverse;
    if (v < 0.0f || u + v > 1.0f) return false;

    const float t = Dot(tri.edge2, q) * inverse;
    if (t < tMin || t > tMax) return false;

    hit = {t, u, v};
    return true;
}

__device__ inline Vec3 InverseDirection(Vec3 direction) {
    // Match AcousticRay's finite reciprocal for zero and near-zero components.
    Vec3 inverse{};
    const auto reciprocal = [](float d) {
        return fabsf(d) > 1e-9f ? 1.0f / d : (d >= 0.0f ? 1e9f : -1e9f);
    };
    inverse.x = reciprocal(direction.x);
    inverse.y = reciprocal(direction.y);
    inverse.z = reciprocal(direction.z);
    return inverse;
}

__device__ inline bool IntersectAabb(Vec3 origin, Vec3 inverse, Vec3 min, Vec3 max,
                                     float tMin, float tMax, float& entry) {
    const Vec3 a{(min.x - origin.x) * inverse.x, (min.y - origin.y) * inverse.y,
                 (min.z - origin.z) * inverse.z};
    const Vec3 b{(max.x - origin.x) * inverse.x, (max.y - origin.y) * inverse.y,
                 (max.z - origin.z) * inverse.z};
    entry = fmaxf(tMin, fmaxf(fminf(a.x, b.x), fmaxf(fminf(a.y, b.y), fminf(a.z, b.z))));
    const float exit = fminf(tMax, fminf(fmaxf(a.x, b.x), fminf(fmaxf(a.y, b.y), fmaxf(a.z, b.z))));
    return entry <= exit;
}

struct ClosestHit {
    TraversalStatus status;
    uint32_t triangleIndex, materialId;
    TriangleHit triangle;
    Vec3 normal;
};

template<unsigned StackSize=TraversalStackCapacity>
__device__ inline ClosestHit IntersectClosest(GeometryView geometry, Ray ray, float tMin, float tMax) {
    ClosestHit hit{TraversalStatus::Miss, InvalidIndex, 0, {tMax, 0, 0}, {}};
    if (geometry.nodeCount == 0) return hit;

    const Vec3 inverse = InverseDirection(ray.direction);
    uint32_t pending[StackSize];
    unsigned size = 1;
    pending[0] = 0;
    while (size != 0) {
        const uint32_t index = pending[--size];
        const Node& node = geometry.nodes[index];
        float entry;
        if (!IntersectAabb(ray.origin, inverse, node.min, node.max, tMin, hit.triangle.t, entry)) {
            continue;
        }

        if (node.primitiveCount != 0) {
            for (uint32_t i = 0; i < node.primitiveCount; ++i) {
                const uint32_t triangleIndex = node.offset + i;
                if (IntersectTriangle(ray, geometry.triangles[triangleIndex], tMin, hit.triangle.t,
                                      hit.triangle)) {
                    hit.triangleIndex = triangleIndex;
                }
            }
            continue;
        }

        if (size + 2 > StackSize) {
            hit.status = TraversalStatus::StackOverflow;
            return hit;
        }

        const uint32_t left = index + 1;
        const uint32_t right = node.offset;
        const bool rightFirst = Component(ray.direction, node.axis) < 0.0f;
        pending[size++] = rightFirst ? left : right;
        pending[size++] = rightFirst ? right : left;
    }

    if (hit.triangleIndex != InvalidIndex) {
        const Surface& surface = geometry.surfaces[hit.triangleIndex];
        hit.status = TraversalStatus::Hit;
        hit.materialId = surface.materialId;
        hit.normal = Dot(ray.direction, surface.normal) < 0.0f ? surface.normal : Scale(surface.normal, -1.0f);
    }
    return hit;
}

struct Chord {
    float nearT, farT;
};

__device__ inline bool IntersectSphere(Ray ray, Vec3 center, float radius, float tMin, float tMax,
                                       Chord& chord) {
    const Vec3 offset = Subtract(ray.origin, center);
    const float a = Dot(ray.direction, ray.direction);
    const float b = 2.0f * Dot(offset, ray.direction);
    const float c = Dot(offset, offset) - radius * radius;
    const float discriminant = b * b - 4.0f * a * c;
    if (a <= 0.0f || discriminant < 0.0f) return false;

    const float root = sqrtf(discriminant);
    const float inverse = 0.5f / a;
    const float nearT = (-b - root) * inverse;
    const float farT = (-b + root) * inverse;
    if (farT < tMin || nearT > tMax) return false;
    chord = {fmaxf(nearT, tMin), fminf(farT, tMax)};
    return chord.nearT <= chord.farT;
}

/// Bit 0 is left, bit 1 is right. Tangencies have zero chord length.
__device__ inline uint32_t IntersectEars(Ray ray, const Listener& listener, float tMin, float tMax,
                                         Chord (&chords)[2]) {
    uint32_t mask = 0;
    for (unsigned ear = 0; ear < 2; ++ear) {
        if (IntersectSphere(ray, listener.ears[ear], listener.earRadius, tMin, tMax, chords[ear])) {
            mask |= 1u << ear;
        }
    }
    return mask;
}

} // namespace acoustics::cuda
