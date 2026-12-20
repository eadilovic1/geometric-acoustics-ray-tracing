#pragma once

#include "CudaTypes.h"
#include <cuda_runtime_api.h>

namespace acoustics::cuda {

struct TraceLaunch {
    uint32_t sourceIndex;
    uint32_t blockSize;
    uint64_t firstActiveRay;
    uint64_t totalActiveRays;
    uint32_t debugPaths;
    uint32_t debugStride;
    bool direct;
    uint32_t offset=0, count=0;
    cudaStream_t stream=nullptr;
};

struct WaveState {
    Ray ray;
    Bands energy;
    float traveled;
    uint32_t rng, wall, bounce;
};
struct WaveLaunch {
    WaveState* states;
    unsigned* survivors;
    uint32_t slots[8], seeds[8];
    unsigned count, steps, blockSize;
    bool first;
    cudaStream_t stream;
};
void LaunchWave(UploadView view, WaveLaunch launch, bool direct, unsigned depth);

void LaunchTrace(UploadView view, TraceLaunch launch);

} // namespace acoustics::cuda
