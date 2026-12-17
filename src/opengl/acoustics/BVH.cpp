#include "acoustics/BVH.h"
#include "acoustics/BVHTraversal.h"
#include "acoustics/SimdMath.h"
#include <spdlog/spdlog.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>

namespace {

using acoustics::bvh_detail::BVH4StackItem;
using acoustics::bvh_detail::IntersectAABB4;
using acoustics::bvh_detail::IntersectBVH4Core;
using acoustics::bvh_detail::IntersectTrianglePacket4Impl;
using acoustics::bvh_detail::SortStackDescending4;
using acoustics::bvh_detail::TestBVH4LeafRef;

[[nodiscard]] inline float ComputeAABBSurfaceArea(const AABB& box) {
    if (!box.IsValid()) return 0.0f;
    const glm::vec3 d = box.max - box.min;
    return 2.0f * (d.x * d.y + d.y * d.z + d.z * d.x);
}

#if !ACOUSTICS_HAS_SSE2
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
    revision_.Advance();
    m_nodes.clear();
    m_triangles.clear();
    m_leafPacketOffset.clear();
    m_trianglePackets.clear();
    m_bvh4Nodes.clear();
    m_multiPacketLeaves.clear();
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
    PackTrianglePackets();
    ConvertBinaryToBVH4();

    spdlog::info("[BVH] Built {} nodes (bvh4: {}, leaves: {}, packets: {}, max depth: {}) for {} triangles. Bounds: [{:.2f}, {:.2f}, {:.2f}] to [{:.2f}, {:.2f}, {:.2f}]",
                 m_nodes.size(), m_bvh4Nodes.size(), GetLeafCount(), m_trianglePackets.size(), GetMaxDepth(), m_triangles.size(),
                 m_nodes[0].bounds.min.x, m_nodes[0].bounds.min.y, m_nodes[0].bounds.min.z,
                 m_nodes[0].bounds.max.x, m_nodes[0].bounds.max.y, m_nodes[0].bounds.max.z);
}

void BVH::PackTrianglePackets() {
    m_trianglePackets.clear();
    m_leafPacketOffset.assign(m_nodes.size(), 0u);
    for (uint32_t nodeIndex = 0; nodeIndex < static_cast<uint32_t>(m_nodes.size()); ++nodeIndex) {
        const BVHNode& node = m_nodes[nodeIndex];
        if (!node.IsLeaf()) {
            continue;
        }
        const uint32_t triOffset = node.primitivesOffset;
        const uint32_t count = node.primitiveCount;
        const uint32_t firstPacket = static_cast<uint32_t>(m_trianglePackets.size());
        for (uint32_t base = 0; base < count; base += 4) {
            TrianglePacket4 pkt{};
            const uint32_t laneCount = std::min<uint32_t>(4u, count - base);
            for (uint32_t lane = 0; lane < laneCount; ++lane) {
                const uint32_t orderedIdx = triOffset + base + lane;
                const AcousticTriangle& tri = m_triangles[orderedIdx];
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
        m_leafPacketOffset[nodeIndex] = firstPacket;
    }
}

void BVH::ConvertBinaryToBVH4() {
    m_bvh4Nodes.clear();
    m_multiPacketLeaves.clear();
    if (m_nodes.empty()) {
        return;
    }
    m_bvh4Nodes.reserve((m_nodes.size() / 2) + 2);
    (void)ConvertBinaryNodeToBVH4(0);
}

uint32_t BVH::ConvertBinaryNodeToBVH4(uint32_t binIdx) {
    const uint32_t outIdx = static_cast<uint32_t>(m_bvh4Nodes.size());
    m_bvh4Nodes.emplace_back();

    const BVHNode& rootBin = m_nodes[binIdx];
    uint32_t children[4]{};
    int childCount = 0;

    if (rootBin.IsLeaf()) {
        // Single-leaf scene: store it in slot 0 and leave slots 1..3 empty.
        children[childCount++] = binIdx;
    } else {
        children[childCount++] = binIdx + 1;
        children[childCount++] = rootBin.secondChildOffset;

        // Collapse up to 4 grandchildren, greedily expanding the largest-area interior child.
        while (childCount < 4) {
            int bestSlot = -1;
            float bestArea = -1.0f;
            for (int c = 0; c < childCount; ++c) {
                const BVHNode& ch = m_nodes[children[c]];
                if (!ch.IsLeaf()) {
                    const float area = ComputeAABBSurfaceArea(ch.bounds);
                    if (area > bestArea) {
                        bestArea = area;
                        bestSlot = c;
                    }
                }
            }
            if (bestSlot < 0) {
                break;
            }
            const uint32_t expandBin = children[bestSlot];
            children[bestSlot] = expandBin + 1;
            children[childCount++] = m_nodes[expandBin].secondChildOffset;
        }
    }

    BVH4Node node{};
    for (int c = 0; c < childCount; ++c) {
        const BVHNode& ch = m_nodes[children[c]];
        node.minX[c] = ch.bounds.min.x;
        node.maxX[c] = ch.bounds.max.x;
        node.minY[c] = ch.bounds.min.y;
        node.maxY[c] = ch.bounds.max.y;
        node.minZ[c] = ch.bounds.min.z;
        node.maxZ[c] = ch.bounds.max.z;

        if (ch.IsLeaf()) {
            const uint32_t packetCount = (static_cast<uint32_t>(ch.primitiveCount) + 3u) >> 2u;
            const uint32_t packetBegin = m_leafPacketOffset[children[c]];
            if (packetCount == 1) {
                node.childRef[c] = 0xC0000000u | packetBegin;
            } else {
                const uint32_t spanIdx = static_cast<uint32_t>(m_multiPacketLeaves.size());
                m_multiPacketLeaves.push_back({packetBegin, packetCount});
                node.childRef[c] = 0x80000000u | spanIdx;
            }
        } else {
            node.childRef[c] = ConvertBinaryNodeToBVH4(children[c]);
        }
    }
    for (int c = childCount; c < 4; ++c) {
        node.minX[c] = node.minY[c] = node.minZ[c] = 1.0f;
        node.maxX[c] = node.maxY[c] = node.maxZ[c] = -1.0f;
        node.childRef[c] = 0xFFFFFFFFu;
    }

    m_bvh4Nodes[outIdx] = node;
    return outIdx;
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

    // Helper to turn current node into a leaf. Packet packing happens after the
    // scalar tree is finished so this build matches the validated leaf order.
    auto makeLeaf = [&]() -> uint32_t {
        m_nodes[nodeIndex].primitivesOffset = static_cast<uint32_t>(orderedTriangles.size());
        m_nodes[nodeIndex].primitiveCount = static_cast<uint16_t>(count);
        m_nodes[nodeIndex].axis = 0;
        for (uint32_t i = start; i < end; ++i) {
            orderedTriangles.push_back(sourceTriangles[prims[i].triangleIndex]);
        }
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
            for (uint16_t i = 0; i < node.primitiveCount; ++i) {
                const uint32_t triIdx = node.primitivesOffset + i;
                const AcousticTriangle& tri = m_triangles[triIdx];

                float t, u, v;
                if (IntersectTriangle(ray, tri, tMin, closestDistance, t, u, v)) {
                    closestDistance = t;
                    closestHit.distance = t;
                    closestHit.point = ray.PointAt(t);
                    closestHit.u = u;
                    closestHit.v = v;
                    closestHit.triangleIndex = triIdx;
                    closestHit.materialId = tri.materialId;
                    closestHit.normal = (glm::dot(ray.direction, tri.normal) < 0.0f) ? tri.normal : -tri.normal;
                }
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

    return closestHit;
}

bool BVH::IntersectBVH4(const glm::vec3& origin,
                        const glm::vec3& direction,
                        const glm::vec3& invDirection,
                        float tMin,
                        float tMax,
                        float& outDistance,
                        glm::vec3& outNormal,
                        uint32_t& outMaterialId) const {
#if ACOUSTICS_HAS_SSE2
    AcousticHit hit;
    if (!IntersectBVH4Core<false>(
            m_bvh4Nodes, m_trianglePackets, m_multiPacketLeaves,
            origin, direction, invDirection, tMin, tMax, hit)) {
        return false;
    }
    outDistance = hit.distance;
    outNormal = hit.normal;
    outMaterialId = hit.materialId;
    return true;
#else
    AcousticRay ray;
    ray.origin = origin;
    ray.direction = direction;
    ray.invDirection = invDirection;
    const AcousticHit hit = IntersectBinary(ray, tMin, tMax);
    if (!hit.HasHit()) {
        return false;
    }
    outDistance = hit.distance;
    outNormal = hit.normal;
    outMaterialId = hit.materialId;
    return true;
#endif
}

bool BVH::IntersectAny(const AcousticRay& ray, float tMin, float tMax) const {
    if (m_nodes.empty()) return false;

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
            for (uint16_t i = 0; i < node.primitiveCount; ++i) {
                const AcousticTriangle& tri = m_triangles[node.primitivesOffset + i];
                float t, u, v;
                if (IntersectTriangle(ray, tri, tMin, tMax, t, u, v)) {
                    return true;
                }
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

AcousticHit BVH::IntersectBinary(const AcousticRay& ray, float tMin, float tMax) const {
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
            const uint32_t packetBegin = m_leafPacketOffset[nodeIdx];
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

bool BVH::IntersectAnyBinary(const AcousticRay& ray, float tMin, float tMax) const {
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
            const uint32_t packetBegin = m_leafPacketOffset[nodeIdx];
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
