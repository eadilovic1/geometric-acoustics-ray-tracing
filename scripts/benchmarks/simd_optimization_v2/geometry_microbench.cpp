#include "acoustics/BVHTraversal.h"
#include "acoustics/PacketGeometry8.h"

#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
namespace packet = acoustics::packet_geometry;
namespace bvh = acoustics::bvh_detail;
using acoustics::simd::Float4;
using acoustics::simd::Float8;
using acoustics::simd::MoveMask;
using packet::Vector8;

constexpr int groupCount = 2048;
constexpr float minT = 0.001f;
constexpr float maxT = 20.0f;
constexpr int repeats = 7;

struct Group {
    std::array<AcousticRay, 8> rays;
    std::array<AcousticTriangle, 8> triangles;
    std::vector<packet::TriangleEdges> edges;
    std::array<AABB, 8> boxes;
    std::array<TrianglePacket4, 2> triangles4;
    std::array<BVH4Node, 2> boxes4;
    Vector8 origins, directions, inverses, vertices, edge1, edge2, lower, upper;
};

Vector8 Pack(const std::array<glm::vec3, 8>& values) {
    alignas(32) float x[8], y[8], z[8];
    for (size_t i = 0; i < values.size(); ++i) {
        x[i] = values[i].x;
        y[i] = values[i].y;
        z[i] = values[i].z;
    }
    return {Float8::Load(x), Float8::Load(y), Float8::Load(z)};
}

std::vector<Group> MakeInput() {
    uint32_t rng = 42;
    const auto next = [&] {
        rng = rng * 1664525u + 1013904223u;
        return static_cast<float>(rng >> 8) / 16777216.0f;
    };
    std::vector<Group> groups(groupCount);
    for (Group& group : groups) {
        std::array<glm::vec3, 8> origins, dirs, invs, vertices, edges1, edges2, lower, upper;
        for (size_t i = 0; i < 8; ++i) {
            const glm::vec3 v0(next() * 6 - 3, next() * 6 - 3, next() * 10 + 1);
            group.triangles[i] = AcousticTriangle(v0, v0 + glm::vec3(2, 0, 0), v0 + glm::vec3(0, 2, 0), 0);
            group.edges.emplace_back(group.triangles[i]);
            group.boxes[i] = AABB{v0, v0 + glm::vec3(2, 2, 1)};
            group.rays[i] = AcousticRay(glm::vec3(next() * 6 - 3, next() * 6 - 3, 0),
                                        glm::vec3(next() * 0.4f - 0.2f, next() * 0.4f - 0.2f, 1));
            origins[i] = group.rays[i].origin;
            dirs[i] = group.rays[i].direction;
            invs[i] = group.rays[i].invDirection;
            vertices[i] = v0;
            edges1[i] = group.edges.back().edge1;
            edges2[i] = group.edges.back().edge2;
            lower[i] = group.boxes[i].min;
            upper[i] = group.boxes[i].max;

            auto& tri = group.triangles4[i / 4];
            auto& box = group.boxes4[i / 4];
            const size_t lane = i % 4;
            tri.v0x[lane] = v0.x;
            tri.v0y[lane] = v0.y;
            tri.v0z[lane] = v0.z;
            tri.e1x[lane] = 2;
            tri.e2y[lane] = 2;
            box.minX[lane] = lower[i].x;
            box.minY[lane] = lower[i].y;
            box.minZ[lane] = lower[i].z;
            box.maxX[lane] = upper[i].x;
            box.maxY[lane] = upper[i].y;
            box.maxZ[lane] = upper[i].z;
        }
        group.origins = Pack(origins);
        group.directions = Pack(dirs);
        group.inverses = Pack(invs);
        group.vertices = Pack(vertices);
        group.edge1 = Pack(edges1);
        group.edge2 = Pack(edges2);
        group.lower = Pack(lower);
        group.upper = Pack(upper);
    }
    return groups;
}

struct Result {
    uint64_t hits = 0;
    double distances = 0.0;

    void AddDistance(float distance) {
        if (distance < maxT) {
            ++hits;
            distances += distance;
        }
    }
};

template <class Kernel>
Result Measure(const char* label, const std::vector<Group>& groups, Kernel kernel, int testsPerGroup = 64) {
    Result result = kernel(groups);
    for (int repeat = 1; repeat <= repeats; ++repeat) {
        const auto start = std::chrono::steady_clock::now();
        const Result pass = kernel(groups);
        const double ns = std::chrono::duration<double, std::nano>(
            std::chrono::steady_clock::now() - start).count();
        if (pass.hits != result.hits || pass.distances != result.distances)
            throw std::runtime_error("Nonreproducible kernel output");
        const int tests = groupCount * testsPerGroup;
        std::printf("%s,%d,%d,%.6f,%llu,%.9f\n", label, repeat, tests, ns / tests,
                    static_cast<unsigned long long>(pass.hits), pass.distances);
    }
    return result;
}

void Check(Result reference, Result candidate) {
    if (reference.hits != candidate.hits || std::abs(reference.distances - candidate.distances) > 0.01)
        throw std::runtime_error("Scalar and SIMD results disagree");
}

void CheckSlabBoundaries() {
    const Vector8 origin = Pack({glm::vec3(0, 0, -1), glm::vec3(2, 0, -1),
        glm::vec3(1, 1, -1), glm::vec3(-1, 0, -1), glm::vec3(0, 0, 0),
        glm::vec3(0, 0, 2), glm::vec3(0, 0, -5), glm::vec3(0, 0, -1)});
    const Vector8 direction = Pack({glm::vec3(0, 0, 1), glm::vec3(0, 0, 1),
        glm::vec3(-0.0f, 0, 1), glm::vec3(-0.0f, 0, 1), glm::vec3(0, 0, 1),
        glm::vec3(0, 0, -1), glm::vec3(0, 0, 1), glm::vec3(0, 0, -1)});
    const Float8 one = Float8::Set1(1.0f);
    const Vector8 inverse{one / direction.x, one / direction.y, one / direction.z};
    const AABB box{glm::vec3(0), glm::vec3(1)};
    const int hit = MoveMask(packet::IntersectAABB8(box, origin, direction, inverse, one, one));
    if (hit != 0b00110101)
        throw std::runtime_error("AVX2 slab boundary cases failed");
}
}

int main() {
    const std::vector<Group> groups = MakeInput();
    CheckSlabBoundaries();
    const Float8 minimum = Float8::Set1(minT);
    const Float8 maximum = Float8::Set1(maxT);
    const Float8 active = packet::LaneMask8(255);
    std::puts("kernel,repeat,tests,ns_per_test,hits,distance_checksum");

    const Result scalarTri = Measure("triangle_scalar", groups, [](const auto& input) {
        Result result;
        for (const auto& g : input) for (const AcousticRay& ray : g.rays) {
            float closest = maxT;
            for (const auto& tri : g.triangles) {
                float t, u, v;
                if (IntersectTriangle(ray, tri, minT, closest, t, u, v))
                    closest = t;
            }
            result.AddDistance(closest);
        }
        return result;
    });
    Check(scalarTri, Measure("triangle_four_triangles", groups, [](const auto& input) {
        Result result;
        for (const auto& g : input) for (const auto& ray : g.rays) {
            float closest = maxT;
            AcousticHit hit;
            for (const auto& tris : g.triangles4)
                (void)bvh::IntersectTrianglePacket4Impl<false>(tris,
                    Float4::Set1(ray.origin.x), Float4::Set1(ray.origin.y), Float4::Set1(ray.origin.z),
                    Float4::Set1(ray.direction.x), Float4::Set1(ray.direction.y), Float4::Set1(ray.direction.z),
                    Float4::Set1(minT), closest, &hit);
            result.AddDistance(closest);
        }
        return result;
    }));
    Check(scalarTri, Measure("triangle_eight_rays", groups, [&](const auto& input) {
        Result result;
        for (const auto& g : input) {
            Float8 closest = maximum;
            for (const auto& tri : g.edges) {
                Float8 distance = closest;
                const Float8 hit = packet::IntersectTriangle8(tri, g.origins, g.directions,
                                                             minimum, closest, active, distance);
                closest = acoustics::simd::Blend(hit, distance, closest);
            }
            alignas(32) float distances[8];
            closest.Store(distances);
            for (float distance : distances)
                result.AddDistance(distance);
        }
        return result;
    }));
    Check(scalarTri, Measure("triangle_eight_triangles", groups, [&](const auto& input) {
        Result result;
        for (const auto& g : input) for (const auto& ray : g.rays) {
            Float8 distance = maximum;
            const Float8 hit = packet::IntersectTriangle8(g.vertices, g.edge1, g.edge2,
                Vector8::Broadcast(ray.origin), Vector8::Broadcast(ray.direction),
                minimum, maximum, active, distance);
            alignas(32) float distances[8];
            acoustics::simd::Blend(hit, distance, maximum).Store(distances);
            result.AddDistance(*std::min_element(distances, distances + 8));
        }
        return result;
    }));

    const Result scalarBox = Measure("aabb_scalar", groups, [](const auto& input) {
        Result result;
        for (const auto& g : input) for (const auto& ray : g.rays) for (const auto& box : g.boxes) {
            float near;
            result.hits += IntersectAABB(ray, box, minT, maxT, near);
        }
        return result;
    });
    Check(scalarBox, Measure("aabb_four_boxes", groups, [](const auto& input) {
        Result result;
        for (const auto& g : input) for (const auto& ray : g.rays) for (const auto& node : g.boxes4) {
            alignas(16) float near[4];
            unsigned mask = bvh::IntersectAABB4(node,
                Float4::Set1(ray.origin.x), Float4::Set1(ray.origin.y), Float4::Set1(ray.origin.z),
                Float4::Set1(ray.invDirection.x), Float4::Set1(ray.invDirection.y), Float4::Set1(ray.invDirection.z),
                Float4::Set1(minT), Float4::Set1(maxT), near);
            result.hits += std::popcount(mask);
        }
        return result;
    }));
    Check(scalarBox, Measure("aabb_eight_rays", groups, [&](const auto& input) {
        Result result;
        for (const auto& g : input) for (const auto& box : g.boxes) {
            const Float8 hits = packet::IntersectAABB8(box, g.origins, g.directions,
                                                      g.inverses, minimum, maximum);
            result.hits += std::popcount(static_cast<unsigned>(MoveMask(hits)));
        }
        return result;
    }));
    Check(scalarBox, Measure("aabb_eight_boxes", groups, [&](const auto& input) {
        Result result;
        for (const auto& g : input) for (const auto& ray : g.rays) {
            const Float8 hits = packet::IntersectAABB8(g.lower, g.upper, Vector8::Broadcast(ray.origin),
                Vector8::Broadcast(ray.direction), Vector8::Broadcast(ray.invDirection), minimum, maximum);
            result.hits += std::popcount(static_cast<unsigned>(MoveMask(hits)));
        }
        return result;
    }));

    const Result normalization = Measure("normalize_scalar", groups, [](const auto& input) {
        Result result;
        for (const auto& g : input) for (const auto& ray : g.rays) {
            const glm::vec3 v = ray.direction * (1.0f + ray.origin.x);
            const float lengthSquared = glm::dot(v, v);
            const glm::vec3 unit = lengthSquared > 1e-12f ? v * (1.0f / std::sqrt(lengthSquared))
                                                        : glm::vec3(0, 1, 0);
            result.distances += unit.x + unit.y + unit.z;
            ++result.hits;
        }
        return result;
    }, 8);
    Check(normalization, Measure("normalize_eight_rays", groups, [&](const auto& input) {
        using acoustics::simd::Blend;
        using acoustics::simd::Fma;
        using acoustics::simd::Sqrt;
        Result result;
        const Float8 one = Float8::Set1(1.0f);
        const Float8 zero = Float8::Zero();
        for (const auto& g : input) {
            const Float8 scale = one + g.origins.x;
            const Float8 x = g.directions.x * scale;
            const Float8 y = g.directions.y * scale;
            const Float8 z = g.directions.z * scale;
            const Float8 lengthSquared = Fma(x, x, Fma(y, y, z * z));
            const Float8 valid = lengthSquared > Float8::Set1(1e-12f);
            const Float8 inverse = one / Sqrt(Blend(valid, lengthSquared, one));
            alignas(32) float sums[8];
            (Blend(valid, x * inverse, zero) + Blend(valid, y * inverse, one)
                + Blend(valid, z * inverse, zero)).Store(sums);
            for (float sum : sums) {
                ++result.hits;
                result.distances += sum;
            }
        }
        return result;
    }, 8));

    constexpr float receiverRadius = 0.35f;
    const Result reception = Measure("receiver_scalar", groups, [](const auto& input) {
        Result result;
        for (const auto& g : input) for (const auto& ray : g.rays) for (const auto& triangle : g.triangles) {
            float near, far;
            if (IntersectSphere(ray, triangle.v0, receiverRadius, 0.0f, maxT, near, far) &&
                far - near > 1e-7f) {
                ++result.hits;
                result.distances += far - near;
            }
        }
        return result;
    });
    Check(reception, Measure("receiver_eight_rays", groups, [&](const auto& input) {
        using acoustics::simd::Blend;
        using acoustics::simd::Fma;
        using acoustics::simd::Max;
        using acoustics::simd::Min;
        using acoustics::simd::Sqrt;
        Result result;
        const Float8 zero = Float8::Zero();
        const Float8 one = Float8::Set1(1.0f);
        const Float8 radius2 = Float8::Set1(receiverRadius * receiverRadius);
        for (const auto& g : input) {
            const auto& d = g.directions;
            const Float8 a = Fma(d.x, d.x, Fma(d.y, d.y, d.z * d.z));
            for (const auto& triangle : g.triangles) {
                const auto delta = g.origins - Vector8::Broadcast(triangle.v0);
                const Float8 b = Fma(delta.x, d.x, Fma(delta.y, d.y, delta.z * d.z));
                const Float8 c = Fma(delta.x, delta.x, Fma(delta.y, delta.y, delta.z * delta.z)) - radius2;
                const Float8 discriminant = Fma(b, b, -(a * c));
                const Float8 possible = discriminant >= zero;
                if (MoveMask(possible) == 0)
                    continue;
                const Float8 root = Sqrt(Max(discriminant, zero));
                const Float8 inverse = one / a;
                const Float8 chord = Min((-b + root) * inverse, maximum) - Max((-b - root) * inverse, zero);
                const Float8 hit = possible & (chord > Float8::Set1(1e-7f));
                result.hits += std::popcount(static_cast<unsigned>(MoveMask(hit)));
                alignas(32) float chords[8];
                Blend(hit, chord, zero).Store(chords);
                for (float length : chords)
                    result.distances += length;
            }
        }
        return result;
    }));
}
