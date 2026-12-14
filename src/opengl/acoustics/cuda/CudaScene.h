#pragma once

#include "CudaBuffer.h"
#include "CudaTypes.h"

#include <vector>

class AcousticMaterialLibrary;
class BVH;

namespace acoustics {
struct Echogram;
struct Receiver;
struct Settings;
struct Source;

namespace cuda {

/// Select a usable device or throw an error. There is no CPU execution path here.
void SelectDevice(int deviceIndex);

/// Owns an immutable snapshot. Build a new snapshot when geometry or materials change.
/// Views remain valid for the lifetime of the owner, on the selected CUDA device.
class DeviceScene {
public:
    DeviceScene(const BVH& bvh, const AcousticMaterialLibrary& materials, double* h2dMs = nullptr);
    [[nodiscard]] SceneView View() const noexcept;

private:
    DeviceBuffer<Node> nodes_;
    DeviceBuffer<Triangle> triangles_;
    DeviceBuffer<Surface> surfaces_;
    DeviceBuffer<Material> materials_;
    uint32_t nodeCount_;
    uint32_t materialCount_;
};

/// Per-run inputs and output buffers. The scene must outlive all uses of View().
class DeviceRun {
public:
    DeviceRun(const std::vector<Source>& sources, const Receiver& receiver,
              const Settings& settings, const Echogram& echogram, uint32_t debugCapacity = 0,
              double* h2dMs = nullptr);

    [[nodiscard]] UploadView View(const DeviceScene& scene) const noexcept;
    /// Clears on the default stream. Synchronize with any work on other streams first.
    void ClearOutputs();
    void Download(float* energy, Stats& stats, DebugSegment* debug, uint32_t& traversalError) const;

private:
    Parameters parameters_;
    Listener listener_;
    uint32_t emitterCount_;
    uint32_t debugCapacity_;
    DeviceBuffer<Emitter> emitters_;
    DeviceBuffer<float> energy_;
    DeviceBuffer<Stats> stats_;
    DeviceBuffer<DebugSegment> debug_;
    DeviceBuffer<uint32_t> traversalError_;
};

} // namespace cuda
} // namespace acoustics
