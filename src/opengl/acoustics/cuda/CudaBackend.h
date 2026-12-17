#pragma once

#include "acoustics/AcousticSimulation.h"

namespace acoustics::cuda {

TraceStats RunTrace(const BVH& bvh, const AcousticMaterialLibrary& materials,
                    const std::vector<Source>& sources, const Receiver& receiver, const Settings& settings,
                    Echogram& echo, std::vector<RayDebugSegment>* debug, CudaTraceTimings& timings,
                    std::shared_ptr<Resources>& resources);

} // namespace acoustics::cuda
