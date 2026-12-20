#pragma once

#include "CudaBuffer.h"
#include "CudaTypes.h"

#include <memory>
#include <vector>

class AcousticMaterialLibrary;
class BVH;

namespace acoustics {
struct CudaTraceTimings;
struct Echogram;
struct Receiver;
struct Settings;
struct Source;

namespace cuda {

void SelectDevice(int deviceIndex);
Emitter PackEmitter(const Source&,const Settings&,uint32_t);
Listener PackListener(const Receiver&,const Settings&);
Parameters PackParameters(const Settings&,const Echogram&);

class DeviceGeometry {
public:
    explicit DeviceGeometry(const BVH& bvh, CudaTraceTimings* timings);
    [[nodiscard]] uint32_t Depth() const noexcept { return depth_; }
    [[nodiscard]] GeometryView View() const noexcept;

private:
    DeviceBuffer<Node> nodes_;
    DeviceBuffer<Triangle> triangles_;
    DeviceBuffer<Surface> surfaces_;
    uint32_t nodeCount_;
    uint32_t triangleCount_, depth_;
};

class DeviceMaterials {
public:
    explicit DeviceMaterials(const AcousticMaterialLibrary& materials, CudaTraceTimings* timings);
    [[nodiscard]] const Material* Data() const noexcept { return materials_.Data(); }
    [[nodiscard]] uint32_t Count() const noexcept { return count_; }

private:
    DeviceBuffer<Material> materials_;
    uint32_t count_;
};

class DeviceScene {
public:
    DeviceScene() = default;
    DeviceScene(const BVH& bvh, const AcousticMaterialLibrary& materials);
    /// Replace only the device snapshot whose CPU owner or revision changed.
    void Update(const BVH& bvh, const AcousticMaterialLibrary& materials, CudaTraceTimings* timings);
    [[nodiscard]] uint32_t Depth() const noexcept { return geometry_->Depth(); }
    [[nodiscard]] SceneView View() const noexcept;

private:
    std::unique_ptr<DeviceGeometry> geometry_;
    std::unique_ptr<DeviceMaterials> materials_;
    const BVH* geometryOwner_ = nullptr;
    const AcousticMaterialLibrary* materialOwner_ = nullptr;
    uint64_t geometryRevision_ = 0;
    uint64_t materialRevision_ = 0;
};

/// Owns the per-run buffers, including their retained capacities.
class DeviceRun {
public:
    DeviceRun() = default;
    DeviceRun(const std::vector<Source>& sources, const Receiver& receiver,
              const Settings& settings, const Echogram& echogram, uint32_t debugCapacity = 0);

    void Prepare(const std::vector<Source>& sources, const Receiver& receiver,
                 const Settings& settings, const Echogram& echogram, uint32_t debugCapacity,
                 CudaTraceTimings* timings);
    [[nodiscard]] UploadView View(const DeviceScene& scene) const noexcept;
    void ClearOutputs();
    void Download(float* energy, Stats& stats, DebugSegment* debug, uint32_t& traversalError,
                  BinRange (&ranges)[2], uint64_t& bytes) const;

private:
    Parameters parameters_{};
    Listener listener_{};
    uint32_t emitterCount_ = 0;
    uint32_t debugCapacity_ = 0;
    DeviceBuffer<Emitter> emitters_{0};
    DeviceBuffer<float> energy_{0};
    DeviceBuffer<Stats> stats_{0};
    DeviceBuffer<DebugSegment> debug_{0};
    DeviceBuffer<uint32_t> traversalError_{0};
    DeviceBuffer<BinRange> ranges_{0};
};

} // namespace cuda
} // namespace acoustics
