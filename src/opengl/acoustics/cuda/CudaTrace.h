#pragma once

#include "CudaTypes.h"

namespace acoustics::cuda {

struct TraceLaunch {
    uint32_t sourceIndex;
    uint32_t blockSize;
    uint64_t firstActiveRay;
    uint64_t totalActiveRays;
    uint32_t debugPaths;
    uint32_t debugStride;
    bool direct;
};

void LaunchTrace(UploadView view, TraceLaunch launch);

} // namespace acoustics::cuda
