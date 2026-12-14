#include "acoustics/BVHTraversal.h"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
using acoustics::simd::Float4;
using acoustics::simd::Blend;
using acoustics::simd::MoveMask;

struct V4 {
    Float4 x, y, z;

    static V4 Broadcast(glm::vec3 v) {
        return {Float4::Set1(v.x), Float4::Set1(v.y), Float4::Set1(v.z)};
    }
};

V4 Cross(V4 a, V4 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

Float4 Dot(V4 a, V4 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

V4 Pack(const std::array<AcousticRay, 4>& rays, glm::vec3 AcousticRay::*member) {
    alignas(16) float x[4], y[4], z[4];
    for (size_t i = 0; i < rays.size(); ++i) {
        const auto& v = rays[i].*member;
        x[i] = v.x;
        y[i] = v.y;
        z[i] = v.z;
    }
    return {Float4::Load(x), Float4::Load(y), Float4::Load(z)};
}

struct Case {
    std::array<AcousticRay, 4> rays;
    std::array<AcousticTriangle, 4> triangles;
    TrianglePacket4 packet;
    V4 origin, direction;
};

Float4 Intersect4Rays(const AcousticTriangle& triangle, V4 origin, V4 direction, Float4 closest) {
    const auto e1 = V4::Broadcast(triangle.v1 - triangle.v0);
    const auto e2 = V4::Broadcast(triangle.v2 - triangle.v0);
    const auto v0 = V4::Broadcast(triangle.v0);
    const V4 p = Cross(direction, e2);
    const Float4 det = Dot(e1, p);
    const Float4 sign = det & Float4::Set1(-0.0f);
    const Float4 absDet = det ^ sign;
    const V4 delta{origin.x - v0.x, origin.y - v0.y, origin.z - v0.z};
    const V4 q = Cross(delta, e1);
    const Float4 u = Dot(delta, p) ^ sign;
    const Float4 v = Dot(direction, q) ^ sign;
    const Float4 t = Dot(e2, q) ^ sign;
    const auto zero = Float4::Zero();
    const auto valid = (absDet >= Float4::Set1(1e-8f)) & (u >= zero) & (v >= zero)
        & ((u + v) <= absDet) & (t >= Float4::Set1(0.001f) * absDet) & (t <= closest * absDet);
    if (MoveMask(valid) == 0)
        return closest;
    const auto one = Float4::Set1(1.0f);
    return Blend(valid, Float4::Min(closest, t * (one / Blend(valid, absDet, one))), closest);
}

std::vector<Case> MakeCases() {
    std::vector<Case> cases(16384);
    uint32_t seed = 42;
    const auto next = [&] {
        seed = seed * 1664525u + 1013904223u;
        return static_cast<float>(seed >> 8) / 16777216.0f;
    };
    for (Case& c : cases) {
        for (size_t i = 0; i < c.rays.size(); ++i) {
            c.rays[i] = AcousticRay({next() * 4 - 2, next() * 4 - 2, 0}, {next() * 0.4f - .2f, next() * 0.4f - .2f, 1});
            const glm::vec3 v0(next() * 4 - 2, next() * 4 - 2, next() * 4 + 1);
            c.triangles[i] = AcousticTriangle(v0, v0 + glm::vec3(2, 0, 0), v0 + glm::vec3(0, 2, 0), 0);
            c.packet.v0x[i] = v0.x;
            c.packet.v0y[i] = v0.y;
            c.packet.v0z[i] = v0.z;
            c.packet.e1x[i] = 2;
            c.packet.e2y[i] = 2;
        }
        c.origin = Pack(c.rays, &AcousticRay::origin);
        c.direction = Pack(c.rays, &AcousticRay::direction);
    }
    return cases;
}

struct Result {
    size_t hits = 0;
    double checksum = 0;
    void Add(float distance) {
        if (distance < 20) {
            ++hits;
            checksum += distance;
        }
    }
};

template <typename Kernel>
Result Measure(const char* label, const std::vector<Case>& cases, Kernel kernel) {
    const auto baseline = kernel(cases);
    for (int i = 1; i <= 9; ++i) {
        const auto start = std::chrono::steady_clock::now();
        const auto result = kernel(cases);
        const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count();
        if (baseline.hits != result.hits || baseline.checksum != result.checksum)
            throw std::runtime_error("Non-deterministic kernel");
        std::printf("%s,%d,%zu,%.6f,%zu,%.9f\n", label, i, cases.size() * 16,
                    ns / (cases.size() * 16), result.hits, result.checksum);
    }
    return baseline;
}
}

int main() {
    const auto cases = MakeCases();
    std::puts("kernel,repeat,pairs,ns_per_pair,hits,checksum");
    const auto scalar = Measure("scalar", cases, [](const auto& input) {
        Result result;
        for (const auto& c : input)
            for (auto ray : c.rays) {
                float closest = 20;
                for (const auto& triangle : c.triangles) {
                    float t, u, v;
                    if (IntersectTriangle(ray, triangle, .001f, closest, t, u, v))
                        closest = t;
                }
                result.Add(closest);
            }
        return result;
    });
    const auto triangles = Measure("four_triangles", cases, [](const auto& input) {
        Result result;
        for (const auto& c : input)
            for (auto ray : c.rays) {
                const auto o = V4::Broadcast(ray.origin);
                const auto d = V4::Broadcast(ray.direction);
                float closest = 20;
                AcousticHit hit;
                (void)acoustics::bvh_detail::IntersectTrianglePacket4Impl<false>(
                    c.packet, o.x, o.y, o.z, d.x, d.y, d.z, Float4::Set1(.001f), closest, &hit);
                result.Add(closest);
            }
        return result;
    });
    const auto rays = Measure("four_rays", cases, [](const auto& input) {
        Result result;
        for (const auto& c : input) {
            auto closest = Float4::Set1(20);
            for (const auto& triangle : c.triangles)
                closest = Intersect4Rays(triangle, c.origin, c.direction, closest);
            alignas(16) float distances[4];
            closest.Store(distances);
            for (float t : distances)
                result.Add(t);
        }
        return result;
    });
    if (scalar.hits != triangles.hits || scalar.hits != rays.hits ||
        std::abs(scalar.checksum - triangles.checksum) > 0.01 ||
        std::abs(scalar.checksum - rays.checksum) > 0.01)
        throw std::runtime_error("Geometry parity failed");
}
