#pragma once

#include "acoustics/ContentRevision.h"

#include "core/AABB.h"
#include "acoustics/AcousticRay.h"
#include "acoustics/AcousticGeometry.h"
#include <vector>
#include <cstdint>
#include <limits>

/// SoA packet of up to 4 triangles for branchless 4-wide SSE2 Möller–Trumbore leaf tests.
/// Unused slots are zero-initialized so det == 0 and |det| >= kEpsilon rejects them branchlessly.
struct alignas(16) TrianglePacket4 {
    float v0x[4]{}, v0y[4]{}, v0z[4]{};
    float e1x[4]{}, e1y[4]{}, e1z[4]{}; // Precomputed: v1 - v0
    float e2x[4]{}, e2y[4]{}, e2z[4]{}; // Precomputed: v2 - v0
    float nx[4]{},  ny[4]{},  nz[4]{};  // Precomputed face normal
    uint32_t materialId[4]{};
    uint32_t originalTriIndex[4]{};
};
static_assert(sizeof(TrianglePacket4) == 224, "TrianglePacket4 must remain packed at 224 bytes");
static_assert(alignof(TrianglePacket4) == 16, "TrianglePacket4 must be 16-byte aligned for SSE2 loads");

/// Wide 4-ary BVH node in SoA layout for 4-wide SSE2 AABB slab testing.
/// Read-only after BVH::Build; safe to share across worker threads.
struct alignas(32) BVH4Node {
    float minX[4]{}, maxX[4]{};
    float minY[4]{}, maxY[4]{};
    float minZ[4]{}, maxZ[4]{};
    /// Bit 31 == 0: interior BVH4Node index.
    /// Bit 31 == 1, Bit 30 == 1: single-packet leaf (lower 30 bits = index in m_trianglePackets).
    /// Bit 31 == 1, Bit 30 == 0: multi-packet leaf (lower 30 bits = index in m_multiPacketLeaves).
    /// 0xFFFFFFFF: empty slot.
    uint32_t childRef[4]{};
};
static_assert(sizeof(BVH4Node) == 128, "BVH4Node must be 128 bytes (2 cache lines)");
static_assert(alignof(BVH4Node) == 32, "BVH4Node must be 32-byte aligned");

struct BVHLeafSpan {
    uint32_t packetOffset = 0;
    uint32_t packetCount = 0;
};

/// Node in the linear BVH acceleration structure.
/// Aligned to 32 bytes for CPU cache line efficiency (exactly 2 nodes per 64-byte cache line).
struct alignas(32) BVHNode {
    AABB bounds; // 24 bytes
    union {
        uint32_t primitivesOffset;   // Leaf: first triangle in m_triangles
        uint32_t secondChildOffset;  // Interior: index of right child (left child is always nodeIndex + 1)
    };                               // 4 bytes
    uint16_t primitiveCount = 0;     // 2 bytes (0 for interior node, >0 for leaf)
    uint8_t axis = 0;                // 1 byte (split axis: 0=X, 1=Y, 2=Z)
    uint8_t padding = 0;             // 1 byte

    [[nodiscard]] bool IsLeaf() const { return primitiveCount > 0; }
};
static_assert(sizeof(BVHNode) == 32, "BVHNode must be exactly 32 bytes for optimal CPU cache utilization");

/// High-performance Binned SAH (Surface Area Heuristic) Bounding Volume Hierarchy.
/// Provides O(log N) ray-scene intersection tests for acoustic ray tracing.
class BVH {
public:
    BVH() = default;
    ~BVH() = default;

    /// Builds the BVH from an AcousticSceneGeometry instance.
    void Build(const AcousticSceneGeometry& sceneGeometry);

    /// Builds the BVH from a vector of AcousticTriangles.
    void Build(std::vector<AcousticTriangle> triangles);

    /// Clears the BVH tree and triangle storage.
    void Clear();

    /// Scalar closest-hit walk of the binary BVH. Leaves use the original
    /// Möller–Trumbore test on m_triangles. SIMD workers call IntersectBVH4.
    [[nodiscard]] AcousticHit Intersect(const AcousticRay& ray,
                                        float tMin = 0.001f,
                                        float tMax = 1e6f) const;

    /// Fast BVH4 closest-hit query taking precomputed invDirection (thread-safe, read-only).
    [[nodiscard]] bool IntersectBVH4(const glm::vec3& origin,
                                     const glm::vec3& direction,
                                     const glm::vec3& invDirection,
                                     float tMin,
                                     float tMax,
                                     float& outDistance,
                                     glm::vec3& outNormal,
                                     uint32_t& outMaterialId) const;

    /// Scalar any-hit walk of the binary BVH, used by direct-sound occlusion.
    [[nodiscard]] bool IntersectAny(const AcousticRay& ray,
                                    float tMin = 0.001f,
                                    float tMax = 1e6f) const;

    /// Binary BVH traversal with TrianglePacket4 leaves (reference / comparison path).
    [[nodiscard]] AcousticHit IntersectBinary(const AcousticRay& ray,
                                              float tMin = 0.001f,
                                              float tMax = 1e6f) const;

    [[nodiscard]] bool IntersectAnyBinary(const AcousticRay& ray,
                                          float tMin = 0.001f,
                                          float tMax = 1e6f) const;

    /// Returns true if the BVH is built and has valid nodes.
    [[nodiscard]] bool IsValid() const { return !m_nodes.empty() && !m_triangles.empty(); }

    /// Returns overall scene bounding box (root node bounds).
    [[nodiscard]] AABB GetBounds() const { return m_nodes.empty() ? AABB::Empty() : m_nodes[0].bounds; }

    /// Statistics
    [[nodiscard]] uint64_t Revision() const noexcept { return revision_.Value(); }
    [[nodiscard]] size_t GetNodeCount() const { return m_nodes.size(); }
    [[nodiscard]] size_t GetTriangleCount() const { return m_triangles.size(); }
    [[nodiscard]] size_t GetLeafCount() const;
    [[nodiscard]] uint32_t GetMaxDepth() const;

    [[nodiscard]] const std::vector<BVHNode>& GetNodes() const { return m_nodes; }
    [[nodiscard]] const std::vector<AcousticTriangle>& GetTriangles() const { return m_triangles; }
    [[nodiscard]] const std::vector<TrianglePacket4>& GetTrianglePackets() const { return m_trianglePackets; }
    [[nodiscard]] const std::vector<BVH4Node>& GetBVH4Nodes() const { return m_bvh4Nodes; }
    [[nodiscard]] const std::vector<BVHLeafSpan>& GetMultiPacketLeaves() const { return m_multiPacketLeaves; }
    [[nodiscard]] size_t GetPacketCount() const { return m_trianglePackets.size(); }
    [[nodiscard]] size_t GetBVH4NodeCount() const { return m_bvh4Nodes.size(); }

private:
    struct BuildPrimitive {
        uint32_t triangleIndex = 0;
        AABB bounds;
        glm::vec3 centroid{0.0f};
    };

    struct Bin {
        uint32_t count = 0;
        AABB bounds = AABB::Empty();
    };

    static constexpr uint32_t kNumBins = 16;
    static constexpr uint32_t kMaxLeafPrimitives = 4;
    static constexpr float kTraversalCost = 1.0f;
    static constexpr float kIntersectionCost = 1.5f;

    uint32_t RecursiveBuild(std::vector<BuildPrimitive>& prims,
                           uint32_t start,
                           uint32_t end,
                           const std::vector<AcousticTriangle>& sourceTriangles,
                           std::vector<AcousticTriangle>& orderedTriangles,
                           uint32_t currentDepth);

    void ConvertBinaryToBVH4();
    uint32_t ConvertBinaryNodeToBVH4(uint32_t binIdx);
    void PackTrianglePackets();

    acoustics::ContentRevision revision_;
    std::vector<BVHNode> m_nodes;
    std::vector<AcousticTriangle> m_triangles;
    /// First TrianglePacket4 of each binary node. Valid for leaves; zero for interior nodes.
    /// Kept beside the node so the 32-byte leaf payload can stay the scalar triangle offset.
    std::vector<uint32_t> m_leafPacketOffset;
    std::vector<TrianglePacket4> m_trianglePackets;
    std::vector<BVH4Node> m_bvh4Nodes;
    std::vector<BVHLeafSpan> m_multiPacketLeaves;
};
