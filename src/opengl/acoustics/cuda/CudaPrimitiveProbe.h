#pragma once

#include "CudaTypes.h"

#include <vector>

namespace acoustics::cuda {

inline constexpr unsigned ProbeDraws = 8;

struct ProbeCase {
    Ray ray;
    float tMin, tMax;
    uint32_t triangleIndex;
    uint32_t sourceIndex, rayIndex;
};

struct ProbeResult {
    uint32_t seedState;
    uint32_t words[ProbeDraws];
    float uniforms[ProbeDraws];
    uint32_t triangleHit, boxHit, earMask;
    TraversalStatus traversalStatus;
    float t, u, v, entry;
    float closestT, closestU, closestV;
    uint32_t closestTriangle, closestMaterial;
    Vec3 normal, reflected, cross, normalized;
    float chords[2][2];
    Material surfaceMaterial;
    Bands energy;
    float maxEnergy;
};

struct UploadProbe {
    Emitter emitters[3];
    Listener listener;
    Parameters parameters;
    Material fallback;
    uint32_t emitterCount, materialCount, nodeCount, debugCapacity;
    float firstBin;
    uint64_t emitted;
    DebugSegment debugSegment;
};

struct ProbeResults {
    std::vector<ProbeResult> rays;
    UploadProbe upload;
};

ProbeResults RunPrimitiveProbe(UploadView view, const std::vector<ProbeCase>& cases);

} // namespace acoustics::cuda
