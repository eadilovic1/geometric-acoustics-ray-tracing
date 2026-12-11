#pragma once

#include "acoustics/BVH.h"
#include "acoustics/SimdMath.h"
#include "acoustics/SimdProfile.h"

#include <algorithm>
#include <bit>
#include <limits>
#include <vector>

namespace acoustics::bvh_detail {

#if ACOUSTICS_HAS_AVX2
inline namespace avx2_isa {
#else
inline namespace baseline_isa {
#endif

#if ACOUSTICS_HAS_SSE2

template <bool AnyHit, bool RecordBarycentrics = true>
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
    ACOUSTICS_PROFILE_ADD(trianglePackets, 1);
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

        if constexpr (RecordBarycentrics) {
            alignas(16) float uArr[4], vArr[4], invDetArr[4];
            uNum.Store(uArr);
            vNum.Store(vArr);
            invAbsDet.Store(invDetArr);
            closestHit->u = uArr[winner] * invDetArr[winner];
            closestHit->v = vArr[winner] * invDetArr[winner];
            closestHit->triangleIndex = pkt.originalTriIndex[winner];
        }
        closestDistance = minDistHit;
        closestHit->distance = minDistHit;
        closestHit->materialId = pkt.materialId[winner];
        closestHit->normal = glm::vec3(pkt.nx[winner], pkt.ny[winner], pkt.nz[winner]);
        return true;
    }
}

[[nodiscard]] inline int IntersectAABB4(
    const BVH4Node& node,
    const acoustics::simd::Float4& ox,
    const acoustics::simd::Float4& oy,
    const acoustics::simd::Float4& oz,
    const acoustics::simd::Float4& ix,
    const acoustics::simd::Float4& iy,
    const acoustics::simd::Float4& iz,
    const acoustics::simd::Float4& tMinVec,
    const acoustics::simd::Float4& tMaxVec,
    float* outTNear4
) {
    ACOUSTICS_PROFILE_ADD(nodes, 1);
    using acoustics::simd::AndNot;
    using acoustics::simd::Float4;
    using acoustics::simd::Max;
    using acoustics::simd::Min;
    using acoustics::simd::MoveMask;

    const Float4 t0x = (Float4::Load(node.minX) - ox) * ix;
    const Float4 t1x = (Float4::Load(node.maxX) - ox) * ix;
    const Float4 tNearX = Min(t0x, t1x);
    const Float4 tFarX  = Max(t0x, t1x);

    const Float4 t0y = (Float4::Load(node.minY) - oy) * iy;
    const Float4 t1y = (Float4::Load(node.maxY) - oy) * iy;
    const Float4 tNearY = Min(t0y, t1y);
    const Float4 tFarY  = Max(t0y, t1y);

    const Float4 t0z = (Float4::Load(node.minZ) - oz) * iz;
    const Float4 t1z = (Float4::Load(node.maxZ) - oz) * iz;
    const Float4 tNearZ = Min(t0z, t1z);
    const Float4 tFarZ  = Max(t0z, t1z);

    const Float4 enter = Max(tMinVec, Max(tNearX, Max(tNearY, tNearZ)));
    const Float4 exit  = Min(tMaxVec, Min(tFarX, Min(tFarY, tFarZ)));
    enter.Store(outTNear4);

    // Mask out empty slots (childRef == 0xFFFFFFFF) explicitly so large invDirection never produces false hits.
    const __m128i refs = _mm_load_si128(reinterpret_cast<const __m128i*>(node.childRef));
    const Float4 isEmpty(_mm_castsi128_ps(_mm_cmpeq_epi32(refs, _mm_set1_epi32(-1))));
    return MoveMask(AndNot(isEmpty, enter <= exit));
}

struct BVH4StackItem {
    uint32_t nodeIdx;
    float tNear;
};

inline void SortStackDescending4(BVH4StackItem* items, int count) {
    if (count == 2) {
        if (items[0].tNear < items[1].tNear) std::swap(items[0], items[1]);
    } else if (count >= 3) {
        if (items[0].tNear < items[1].tNear) std::swap(items[0], items[1]);
        if (items[1].tNear < items[2].tNear) std::swap(items[1], items[2]);
        if (items[0].tNear < items[1].tNear) std::swap(items[0], items[1]);
        if (count == 4) {
            if (items[2].tNear < items[3].tNear) std::swap(items[2], items[3]);
            if (items[1].tNear < items[2].tNear) std::swap(items[1], items[2]);
            if (items[0].tNear < items[1].tNear) std::swap(items[0], items[1]);
        }
    }
}

template <bool AnyHit, bool RecordBarycentrics = true>
[[nodiscard]] inline bool TestBVH4LeafRef(
    uint32_t ref,
    const std::vector<TrianglePacket4>& packets,
    const std::vector<BVHLeafSpan>& multiSpans,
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
    if ((ref & 0x40000000u) != 0) {
        return IntersectTrianglePacket4Impl<AnyHit, RecordBarycentrics>(
            packets[ref & 0x3FFFFFFFu], ox, oy, oz, dx, dy, dz, tMinVec, closestDistance, closestHit
        );
    }
    const BVHLeafSpan& span = multiSpans[ref & 0x3FFFFFFFu];
    const uint32_t pEnd = span.packetOffset + span.packetCount;
    bool hit = false;
    for (uint32_t p = span.packetOffset; p < pEnd; ++p) {
        if (IntersectTrianglePacket4Impl<AnyHit, RecordBarycentrics>(
                packets[p], ox, oy, oz, dx, dy, dz, tMinVec, closestDistance, closestHit)) {
            if constexpr (AnyHit) {
                return true;
            }
            hit = true;
        }
    }
    return hit;
}

template <bool ComputePoint, bool RecordBarycentrics = true>
[[nodiscard]] inline bool IntersectBVH4Core(
    const std::vector<BVH4Node>& bvh4Nodes,
    const std::vector<TrianglePacket4>& trianglePackets,
    const std::vector<BVHLeafSpan>& multiPacketLeaves,
    const glm::vec3& origin,
    const glm::vec3& direction,
    const glm::vec3& invDirection,
    float tMin,
    float tMax,
    AcousticHit& closestHit
) {
    if (bvh4Nodes.empty()) return false;

    using acoustics::simd::Float4;
    float closestDistance = tMax;

    const Float4 ox = Float4::Set1(origin.x);
    const Float4 oy = Float4::Set1(origin.y);
    const Float4 oz = Float4::Set1(origin.z);
    const Float4 dx = Float4::Set1(direction.x);
    const Float4 dy = Float4::Set1(direction.y);
    const Float4 dz = Float4::Set1(direction.z);
    const Float4 ix = Float4::Set1(invDirection.x);
    const Float4 iy = Float4::Set1(invDirection.y);
    const Float4 iz = Float4::Set1(invDirection.z);
    const Float4 tMinVec = Float4::Set1(tMin);

    BVH4StackItem stack[128];
    int stackPtr = 0;
    uint32_t curNodeIdx = 0u;

    for (;;) {
        const BVH4Node& node = bvh4Nodes[curNodeIdx];
        alignas(16) float tNearArr[4];
        int hitMask = IntersectAABB4(
            node, ox, oy, oz, ix, iy, iz, tMinVec, Float4::Set1(closestDistance), tNearArr
        );

        if (hitMask != 0) {
            if ((hitMask & (hitMask - 1)) == 0) {
                const int c = std::countr_zero(static_cast<unsigned>(hitMask));
                const uint32_t ref = node.childRef[c];
                if ((ref & 0x80000000u) == 0) {
                    curNodeIdx = ref;
                    continue;
                }
                (void)TestBVH4LeafRef<false, RecordBarycentrics>(
                    ref, trianglePackets, multiPacketLeaves,
                    ox, oy, oz, dx, dy, dz, tMinVec, closestDistance, &closestHit
                );
            } else {
                BVH4StackItem hits[4];
                int hitCount = 0;
                do {
                    const int c = std::countr_zero(static_cast<unsigned>(hitMask));
                    hitMask &= hitMask - 1;
                    hits[hitCount++] = {node.childRef[c], tNearArr[c]};
                } while (hitMask != 0);

                SortStackDescending4(hits, hitCount);
                for (int i = 0; i < hitCount - 1; ++i) {
                    if (stackPtr < 128) {
                        stack[stackPtr++] = hits[i];
                    }
                }
                const uint32_t nearestRef = hits[hitCount - 1].nodeIdx;
                if ((nearestRef & 0x80000000u) == 0) {
                    curNodeIdx = nearestRef;
                    continue;
                }
                (void)TestBVH4LeafRef<false, RecordBarycentrics>(
                    nearestRef, trianglePackets, multiPacketLeaves,
                    ox, oy, oz, dx, dy, dz, tMinVec, closestDistance, &closestHit
                );
            }
        }

        // Pop next unculled item from stack; process popped leaves inline until an interior node is found.
        bool foundInterior = false;
        while (stackPtr > 0) {
            const BVH4StackItem item = stack[--stackPtr];
            if (item.tNear > closestDistance) {
                continue;
            }
            if ((item.nodeIdx & 0x80000000u) == 0) {
                curNodeIdx = item.nodeIdx;
                foundInterior = true;
                break;
            }
            (void)TestBVH4LeafRef<false, RecordBarycentrics>(
                item.nodeIdx, trianglePackets, multiPacketLeaves,
                ox, oy, oz, dx, dy, dz, tMinVec, closestDistance, &closestHit
            );
        }
        if (!foundInterior) {
            break;
        }
    }

    if (closestHit.HasHit()) {
        if constexpr (ComputePoint) {
            closestHit.point = origin + direction * closestHit.distance;
        }
        closestHit.normal = (glm::dot(direction, closestHit.normal) < 0.0f)
            ? closestHit.normal
            : -closestHit.normal;
        return true;
    }

    return false;
}

#endif // ACOUSTICS_HAS_SSE2

} // namespace avx2_isa / baseline_isa

} // namespace acoustics::bvh_detail
