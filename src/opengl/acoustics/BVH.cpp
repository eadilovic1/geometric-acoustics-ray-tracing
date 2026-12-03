#include "acoustics/BVH.h"
#include "acoustics/SimdMath.h"
#include <spdlog/spdlog.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>

namespace {

[[nodiscard]] inline float ComputeAABBSurfaceArea(const AABB& box) {
    if (!box.IsValid()) return 0.0f;
    const glm::vec3 d = box.max - box.min;
    return 2.0f * (d.x * d.y + d.y * d.z + d.z * d.x);
}

#if ACOUSTICS_HAS_SSE2
template <bool AnyHit>
[[nodiscard]] inline bool IntersectTrianglePacket4Impl(
    const TrianglePacket4& pkt,
    const acoustics::simd::Float4& ox,
    const acoustics::simd::Float4& oy,
    const acoustics::simd::Float4& oz,
    const acoustics::simd::Float4& dx,
    const acoustics::simd::Float4& dy,
    const acoustics::simd::Float4& dz,
    const acoustics::simd::Float4& tMinVec,
    float& closestDistance,
    AcousticHit* closestHit
) {
    using acoustics::simd::Abs;
    using acoustics::simd::Blend;
    using acoustics::simd::Float4;
    using acoustics::simd::MoveMask;

    constexpr float kEpsilon = 1e-8f;
    const Float4 epsVec = Float4::Set1(kEpsilon);
    const Float4 zeroVec = Float4::Zero();
    const Float4 signBit = Float4::Set1(-0.0f);

    const Float4 e1x = Float4::Load(pkt.e1x);
    const Float4 e1y = Float4::Load(pkt.e1y);
    const Float4 e1z = Float4::Load(pkt.e1z);
    const Float4 e2x = Float4::Load(pkt.e2x);
    const Float4 e2y = Float4::Load(pkt.e2y);
    const Float4 e2z = Float4::Load(pkt.e2z);

    // pvec = cross(dir, e2)
    const Float4 pvecX = dy * e2z - dz * e2y;
    const Float4 pvecY = dz * e2x - dx * e2z;
    const Float4 pvecZ = dx * e2y - dy * e2x;

    // det = dot(e1, pvec) — empty zero-padded slots yield det == 0 and are rejected here.
    const Float4 det = e1x * pvecX + e1y * pvecY + e1z * pvecZ;
    const Float4 signMask = det & signBit;
    const Float4 absDet = det ^ signMask;
    const Float4 detValid = absDet >= epsVec;
    if (MoveMask(detValid) == 0) {
        return false;
    }

    const Float4 v0x = Float4::Load(pkt.v0x);
    const Float4 v0y = Float4::Load(pkt.v0y);
    const Float4 v0z = Float4::Load(pkt.v0z);

    // tvec = origin - v0
    const Float4 tvecX = ox - v0x;
    const Float4 tvecY = oy - v0y;
    const Float4 tvecZ = oz - v0z;

    // Division-free barycentric u test: uNum = dot(tvec, pvec) * sign(det) in [0, absDet].
    const Float4 uNum = (tvecX * pvecX + tvecY * pvecY + tvecZ * pvecZ) ^ signMask;
    const Float4 uValid = detValid & (uNum >= zeroVec) & (uNum <= absDet);
    if (MoveMask(uValid) == 0) {
        return false;
    }

    // qvec = cross(tvec, e1)
    const Float4 qvecX = tvecY * e1z - tvecZ * e1y;
    const Float4 qvecY = tvecZ * e1x - tvecX * e1z;
    const Float4 qvecZ = tvecX * e1y - tvecY * e1x;

    // Division-free barycentric v and (u + v <= 1) test.
    const Float4 vNum = (dx * qvecX + dy * qvecY + dz * qvecZ) ^ signMask;
    const Float4 uvValid = uValid & (vNum >= zeroVec) & ((uNum + vNum) <= absDet);
    if (MoveMask(uvValid) == 0) {
        return false;
    }

    // Division-free t range test; IntersectAny finishes with zero divisions.
    const Float4 tNum = (e2x * qvecX + e2y * qvecY + e2z * qvecZ) ^ signMask;
    const Float4 maxDistVec = Float4::Set1(closestDistance);
    const Float4 valid = uvValid & (tNum >= (tMinVec * absDet)) & (tNum <= (maxDistVec * absDet));
    const int hitMask = MoveMask(valid);
    if (hitMask == 0) {
        return false;
    }

    if constexpr (AnyHit) {
        return true;
    } else {
        const Float4 oneVec = Float4::Set1(1.0f);
        const Float4 invAbsDet = oneVec / Blend(valid, absDet, oneVec);
        const Float4 t = tNum * invAbsDet;

        const Float4 infVec = Float4::Set1(std::numeric_limits<float>::infinity());
        const Float4 tCand = Blend(valid, t, infVec);

        // Horizontal min across 4 lanes in pure SSE2.
        const __m128 shuf1  = _mm_shuffle_ps(tCand.v, tCand.v, _MM_SHUFFLE(2, 3, 0, 1));
        const __m128 min1   = _mm_min_ps(tCand.v, shuf1);
        const __m128 shuf2  = _mm_shuffle_ps(min1, min1, _MM_SHUFFLE(1, 0, 3, 2));
        const __m128 minAll = _mm_min_ps(min1, shuf2);

        const int eqMask = _mm_movemask_ps(_mm_cmpeq_ps(tCand.v, minAll));
        const int winner = std::countr_zero(static_cast<unsigned>(eqMask & hitMask));

        const float minDistHit = std::min(closestDistance, _mm_cvtss_f32(minAll));

        alignas(16) float uArr[4], vArr[4], invDetArr[4];
        uNum.Store(uArr);
        vNum.Store(vArr);
        invAbsDet.Store(invDetArr);

        closestDistance = minDistHit;
        closestHit->distance = minDistHit;
        closestHit->u = uArr[winner] * invDetArr[winner];
        closestHit->v = vArr[winner] * invDetArr[winner];
        closestHit->triangleIndex = pkt.originalTriIndex[winner];
        closestHit->materialId = pkt.materialId[winner];
        closestHit->normal = glm::vec3(pkt.nx[winner], pkt.ny[winner], pkt.nz[winner]);
        return true;
    }
}
#else
template <bool AnyHit>
[[nodiscard]] inline bool IntersectTrianglePacketScalarImpl(
    const TrianglePacket4& pkt,
    const AcousticRay& ray,
    float tMin,
    float& closestDistance,
    AcousticHit* closestHit
) {
    constexpr float kEpsilon = 1e-8f;
    bool anyHit = false;
    for (int lane = 0; lane < 4; ++lane) {
        const glm::vec3 e1(pkt.e1x[lane], pkt.e1y[lane], pkt.e1z[lane]);
        const glm::vec3 e2(pkt.e2x[lane], pkt.e2y[lane], pkt.e2z[lane]);
        const glm::vec3 pvec = glm::cross(ray.direction, e2);
        const float det = glm::dot(e1, pvec);
        if (std::abs(det) < kEpsilon) continue;

        const float invDet = 1.0f / det;
        const glm::vec3 v0(pkt.v0x[lane], pkt.v0y[lane], pkt.v0z[lane]);
        const glm::vec3 tvec = ray.origin - v0;
        const float u = glm::dot(tvec, pvec) * invDet;
        if (u < 0.0f || u > 1.0f) continue;

        const glm::vec3 qvec = glm::cross(tvec, e1);
        const float v = glm::dot(ray.direction, qvec) * invDet;
        if (v < 0.0f || (u + v) > 1.0f) continue;

        const float t = glm::dot(e2, qvec) * invDet;
        if (t < tMin || t > closestDistance) continue;

        if constexpr (AnyHit) {
            return true;
        } else {
            closestDistance = t;
            closestHit->distance = t;
            closestHit->u = u;
            closestHit->v = v;
            closestHit->triangleIndex = pkt.originalTriIndex[lane];
            closestHit->materialId = pkt.materialId[lane];
            closestHit->normal = glm::vec3(pkt.nx[lane], pkt.ny[lane], pkt.nz[lane]);
            anyHit = true;
        }
    }
    return anyHit;
}
#endif

} // namespace

void BVH::Clear() {
    m_nodes.clear();
    m_triangles.clear();
    m_trianglePackets.clear();
}

void BVH::Build(const AcousticSceneGeometry& sceneGeometry) {
    Build(sceneGeometry.GetTriangles());
}

void BVH::Build(std::vector<AcousticTriangle> triangles) {
    Clear();
    if (triangles.empty()) {
        spdlog::warn("[BVH] Build called with 0 triangles");
        return;
    }

    const size_t triCount = triangles.size();
    std::vector<BuildPrimitive> prims(triCount);
    for (size_t i = 0; i < triCount; ++i) {
        prims[i].triangleIndex = static_cast<uint32_t>(i);
        prims[i].bounds = triangles[i].GetBounds();
        prims[i].centroid = triangles[i].GetCentroid();
    }

    m_nodes.reserve(2 * triCount + 1);
    m_trianglePackets.reserve((triCount + 3) / 4 + 1);
    std::vector<AcousticTriangle> orderedTriangles;
    orderedTriangles.reserve(triCount);

    RecursiveBuild(prims, 0, static_cast<uint32_t>(triCount), triangles, orderedTriangles, 0);

    m_triangles = std::move(orderedTriangles);

    spdlog::info("[BVH] Built {} nodes (leaves: {}, packets: {}, max depth: {}) for {} triangles. Bounds: [{:.2f}, {:.2f}, {:.2f}] to [{:.2f}, {:.2f}, {:.2f}]",
                 m_nodes.size(), GetLeafCount(), m_trianglePackets.size(), GetMaxDepth(), m_triangles.size(),
                 m_nodes[0].bounds.min.x, m_nodes[0].bounds.min.y, m_nodes[0].bounds.min.z,
                 m_nodes[0].bounds.max.x, m_nodes[0].bounds.max.y, m_nodes[0].bounds.max.z);
}

uint32_t BVH::RecursiveBuild(std::vector<BuildPrimitive>& prims,
                             uint32_t start,
                             uint32_t end,
                             const std::vector<AcousticTriangle>& sourceTriangles,
                             std::vector<AcousticTriangle>& orderedTriangles,
                             uint32_t currentDepth)
{
    const uint32_t count = end - start;
    const uint32_t nodeIndex = static_cast<uint32_t>(m_nodes.size());
    m_nodes.emplace_back();

    // Compute bounding boxes for geometry and centroids
    AABB nodeBounds = AABB::Empty();
    AABB centroidBounds = AABB::Empty();
    for (uint32_t i = start; i < end; ++i) {
        nodeBounds.Expand(prims[i].bounds);
        centroidBounds.Expand(prims[i].centroid);
    }
    m_nodes[nodeIndex].bounds = nodeBounds;

    // Helper to turn current node into a leaf and pack triangles into TrianglePacket4 SoA blocks.
    auto makeLeaf = [&]() -> uint32_t {
        const uint32_t triOffset = static_cast<uint32_t>(orderedTriangles.size());
        for (uint32_t i = start; i < end; ++i) {
            orderedTriangles.push_back(sourceTriangles[prims[i].triangleIndex]);
        }

        const uint32_t firstPacket = static_cast<uint32_t>(m_trianglePackets.size());
        for (uint32_t base = 0; base < count; base += 4) {
            TrianglePacket4 pkt{};
            const uint32_t laneCount = std::min<uint32_t>(4u, count - base);
            for (uint32_t lane = 0; lane < laneCount; ++lane) {
                const uint32_t orderedIdx = triOffset + base + lane;
                const AcousticTriangle& tri = orderedTriangles[orderedIdx];
                const glm::vec3 e1 = tri.v1 - tri.v0;
                const glm::vec3 e2 = tri.v2 - tri.v0;
                pkt.v0x[lane] = tri.v0.x;
                pkt.v0y[lane] = tri.v0.y;
                pkt.v0z[lane] = tri.v0.z;
                pkt.e1x[lane] = e1.x;
                pkt.e1y[lane] = e1.y;
                pkt.e1z[lane] = e1.z;
                pkt.e2x[lane] = e2.x;
                pkt.e2y[lane] = e2.y;
                pkt.e2z[lane] = e2.z;
                pkt.nx[lane]  = tri.normal.x;
                pkt.ny[lane]  = tri.normal.y;
                pkt.nz[lane]  = tri.normal.z;
                pkt.materialId[lane] = tri.materialId;
                pkt.originalTriIndex[lane] = orderedIdx;
            }
            for (uint32_t lane = laneCount; lane < 4; ++lane) {
                pkt.originalTriIndex[lane] = std::numeric_limits<uint32_t>::max();
            }
            m_trianglePackets.push_back(pkt);
        }

        m_nodes[nodeIndex].packetOffset = firstPacket;
        m_nodes[nodeIndex].primitiveCount = static_cast<uint16_t>(count);
        m_nodes[nodeIndex].axis = 0;
        return nodeIndex;
    };

    if (count <= kMaxLeafPrimitives || currentDepth >= 32) {
        return makeLeaf();
    }

    const glm::vec3 centroidExtent = centroidBounds.max - centroidBounds.min;
    if (glm::length(centroidExtent) < 1e-6f) {
        return makeLeaf();
    }

    // Binned SAH across 3 axes
    const float nodeArea = ComputeAABBSurfaceArea(nodeBounds);
    const float leafCost = static_cast<float>(count) * kIntersectionCost;

    float bestCost = std::numeric_limits<float>::max();
    int bestAxis = -1;
    int bestSplitBin = -1;

    for (int axis = 0; axis < 3; ++axis) {
        const float extent = centroidExtent[axis];
        if (extent < 1e-6f) continue;

        Bin bins[kNumBins];
        const float scale = static_cast<float>(kNumBins) / extent;
        const float minVal = centroidBounds.min[axis];

        for (uint32_t i = start; i < end; ++i) {
            const float norm = (prims[i].centroid[axis] - minVal) * scale;
            const int b = std::clamp(static_cast<int>(norm), 0, static_cast<int>(kNumBins - 1));
            bins[b].count++;
            bins[b].bounds.Expand(prims[i].bounds);
        }

        // Forward and backward sweeps for candidate splits
        AABB leftBounds[kNumBins - 1];
        uint32_t leftCounts[kNumBins - 1];
        AABB curLeftBox = AABB::Empty();
        uint32_t curLeftCount = 0;

        for (uint32_t i = 0; i < kNumBins - 1; ++i) {
            curLeftBox.Expand(bins[i].bounds);
            curLeftCount += bins[i].count;
            leftBounds[i] = curLeftBox;
            leftCounts[i] = curLeftCount;
        }

        AABB rightBounds[kNumBins - 1];
        uint32_t rightCounts[kNumBins - 1];
        AABB curRightBox = AABB::Empty();
        uint32_t curRightCount = 0;

        for (int i = static_cast<int>(kNumBins) - 2; i >= 0; --i) {
            curRightBox.Expand(bins[i + 1].bounds);
            curRightCount += bins[i + 1].count;
            rightBounds[i] = curRightBox;
            rightCounts[i] = curRightCount;
        }

        const float invNodeArea = (nodeArea > 1e-7f) ? (1.0f / nodeArea) : 0.0f;
        for (uint32_t i = 0; i < kNumBins - 1; ++i) {
            if (leftCounts[i] == 0 || rightCounts[i] == 0) continue;

            const float leftArea = ComputeAABBSurfaceArea(leftBounds[i]);
            const float rightArea = ComputeAABBSurfaceArea(rightBounds[i]);

            const float cost = kTraversalCost + kIntersectionCost * (leftCounts[i] * leftArea + rightCounts[i] * rightArea) * invNodeArea;

            if (cost < bestCost) {
                bestCost = cost;
                bestAxis = axis;
                bestSplitBin = static_cast<int>(i);
            }
        }
    }

    // If SAH indicates that creating a leaf is cheaper than splitting
    if (bestAxis == -1 || (bestCost >= leafCost && count <= 8)) {
        return makeLeaf();
    }

    // Partition primitives according to best axis and bin
    const float extent = centroidExtent[bestAxis];
    const float scale = static_cast<float>(kNumBins) / extent;
    const float minVal = centroidBounds.min[bestAxis];

    auto midIter = std::partition(prims.begin() + start, prims.begin() + end, [&](const BuildPrimitive& p) {
        const float norm = (p.centroid[bestAxis] - minVal) * scale;
        const int b = std::clamp(static_cast<int>(norm), 0, static_cast<int>(kNumBins - 1));
        return b <= bestSplitBin;
    });

    uint32_t mid = static_cast<uint32_t>(midIter - prims.begin());
    if (mid == start || mid == end) {
        mid = start + (count / 2);
        std::nth_element(prims.begin() + start, prims.begin() + mid, prims.begin() + end,
                         [bestAxis](const BuildPrimitive& a, const BuildPrimitive& b) {
                             return a.centroid[bestAxis] < b.centroid[bestAxis];
                         });
    }

    m_nodes[nodeIndex].primitiveCount = 0; // Interior node
    m_nodes[nodeIndex].axis = static_cast<uint8_t>(bestAxis);

    // Build left child (depth-first: left child will be placed at nodeIndex + 1)
    RecursiveBuild(prims, start, mid, sourceTriangles, orderedTriangles, currentDepth + 1);

    // Build right child
    const uint32_t rightChildIndex = static_cast<uint32_t>(m_nodes.size());
    m_nodes[nodeIndex].secondChildOffset = rightChildIndex;
    RecursiveBuild(prims, mid, end, sourceTriangles, orderedTriangles, currentDepth + 1);

    return nodeIndex;
}

AcousticHit BVH::Intersect(const AcousticRay& ray, float tMin, float tMax) const {
    AcousticHit closestHit;
    if (m_nodes.empty()) return closestHit;

    float closestDistance = tMax;

#if ACOUSTICS_HAS_SSE2
    using acoustics::simd::Float4;
    const Float4 ox = Float4::Set1(ray.origin.x);
    const Float4 oy = Float4::Set1(ray.origin.y);
    const Float4 oz = Float4::Set1(ray.origin.z);
    const Float4 dx = Float4::Set1(ray.direction.x);
    const Float4 dy = Float4::Set1(ray.direction.y);
    const Float4 dz = Float4::Set1(ray.direction.z);
    const Float4 tMinVec = Float4::Set1(tMin);
#endif

    uint32_t stack[64];
    int stackPtr = 0;
    stack[stackPtr++] = 0;

    while (stackPtr > 0) {
        const uint32_t nodeIdx = stack[--stackPtr];
        const BVHNode& node = m_nodes[nodeIdx];

        float tNear = 0.0f;
        if (!IntersectAABB(ray, node.bounds, tMin, closestDistance, tNear)) {
            continue;
        }

        if (node.IsLeaf()) {
            const uint32_t packetBegin = node.packetOffset;
            const uint32_t packetEnd = packetBegin + ((static_cast<uint32_t>(node.primitiveCount) + 3u) >> 2u);
            for (uint32_t p = packetBegin; p < packetEnd; ++p) {
#if ACOUSTICS_HAS_SSE2
                (void)IntersectTrianglePacket4Impl<false>(
                    m_trianglePackets[p], ox, oy, oz, dx, dy, dz, tMinVec, closestDistance, &closestHit
                );
#else
                (void)IntersectTrianglePacketScalarImpl<false>(
                    m_trianglePackets[p], ray, tMin, closestDistance, &closestHit
                );
#endif
            }
        } else {
            const uint32_t leftChild = nodeIdx + 1;
            const uint32_t rightChild = node.secondChildOffset;

            // Front-to-back traversal order: push further child first so nearer child is popped first
            if (stackPtr < 62) {
                if (ray.direction[node.axis] < 0.0f) {
                    stack[stackPtr++] = leftChild;
                    stack[stackPtr++] = rightChild;
                } else {
                    stack[stackPtr++] = rightChild;
                    stack[stackPtr++] = leftChild;
                }
            }
        }
    }

    if (closestHit.HasHit()) {
        closestHit.point = ray.PointAt(closestHit.distance);
        closestHit.normal = (glm::dot(ray.direction, closestHit.normal) < 0.0f)
            ? closestHit.normal
            : -closestHit.normal;
    }

    return closestHit;
}

bool BVH::IntersectAny(const AcousticRay& ray, float tMin, float tMax) const {
    if (m_nodes.empty()) return false;

#if ACOUSTICS_HAS_SSE2
    using acoustics::simd::Float4;
    const Float4 ox = Float4::Set1(ray.origin.x);
    const Float4 oy = Float4::Set1(ray.origin.y);
    const Float4 oz = Float4::Set1(ray.origin.z);
    const Float4 dx = Float4::Set1(ray.direction.x);
    const Float4 dy = Float4::Set1(ray.direction.y);
    const Float4 dz = Float4::Set1(ray.direction.z);
    const Float4 tMinVec = Float4::Set1(tMin);
#endif

    uint32_t stack[64];
    int stackPtr = 0;
    stack[stackPtr++] = 0;

    while (stackPtr > 0) {
        const uint32_t nodeIdx = stack[--stackPtr];
        const BVHNode& node = m_nodes[nodeIdx];

        float tNear = 0.0f;
        if (!IntersectAABB(ray, node.bounds, tMin, tMax, tNear)) {
            continue;
        }

        if (node.IsLeaf()) {
            const uint32_t packetBegin = node.packetOffset;
            const uint32_t packetEnd = packetBegin + ((static_cast<uint32_t>(node.primitiveCount) + 3u) >> 2u);
            for (uint32_t p = packetBegin; p < packetEnd; ++p) {
#if ACOUSTICS_HAS_SSE2
                if (IntersectTrianglePacket4Impl<true>(
                        m_trianglePackets[p], ox, oy, oz, dx, dy, dz, tMinVec, tMax, nullptr)) {
                    return true;
                }
#else
                if (IntersectTrianglePacketScalarImpl<true>(
                        m_trianglePackets[p], ray, tMin, tMax, nullptr)) {
                    return true;
                }
#endif
            }
        } else {
            const uint32_t leftChild = nodeIdx + 1;
            const uint32_t rightChild = node.secondChildOffset;

            if (stackPtr < 62) {
                if (ray.direction[node.axis] < 0.0f) {
                    stack[stackPtr++] = leftChild;
                    stack[stackPtr++] = rightChild;
                } else {
                    stack[stackPtr++] = rightChild;
                    stack[stackPtr++] = leftChild;
                }
            }
        }
    }

    return false;
}

size_t BVH::GetLeafCount() const {
    size_t count = 0;
    for (const auto& node : m_nodes) {
        if (node.IsLeaf()) ++count;
    }
    return count;
}

uint32_t BVH::GetMaxDepth() const {
    if (m_nodes.empty()) return 0;

    struct DepthItem {
        uint32_t nodeIndex;
        uint32_t depth;
    };
    std::vector<DepthItem> stack;
    stack.reserve(64);
    stack.push_back({0, 1});

    uint32_t maxDepth = 1;
    while (!stack.empty()) {
        const DepthItem item = stack.back();
        stack.pop_back();

        maxDepth = std::max(maxDepth, item.depth);
        const auto& node = m_nodes[item.nodeIndex];
        if (!node.IsLeaf()) {
            stack.push_back({item.nodeIndex + 1, item.depth + 1});
            stack.push_back({node.secondChildOffset, item.depth + 1});
        }
    }
    return maxDepth;
}
