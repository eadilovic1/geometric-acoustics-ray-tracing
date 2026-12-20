#include "CudaScene.h"

#include "acoustics/AcousticSimulation.h"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <limits>
#include <stdexcept>

namespace acoustics::cuda {
namespace {

using Clock = std::chrono::steady_clock;

void RecordTime(Clock::time_point start, CudaTraceTimings& timings) {
    timings.h2dMs += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

uint32_t Count32(std::size_t count) {
    if (count >= InvalidIndex) {
        throw std::length_error("CUDA scene count exceeds 32-bit index range");
    }
    return static_cast<uint32_t>(count);
}

Vec3 PackVector(const glm::vec3& value) {
    return {value.x, value.y, value.z};
}

Bands PackBands(const OctaveBands& bands) {
    static_assert(BandCount == OctaveBands::Count);
    Bands result{};
    std::copy_n(bands.values.begin(), BandCount, result.values);
    return result;
}

Material PackMaterial(const AcousticMaterial& material) {
    Material result{};
    result.reflection=PackBands(material.ReflectedEnergy());
    result.scattering=std::clamp(material.scattering,0.f,1.f);
    float t=0, r=0;
    for (unsigned b=0;b<BandCount;b++) {
        result.transmission.values[b]=std::max(0.f,material.transmission[b]);
        result.attenuation.values[b]=std::max(0.f,material.attenuationPerMeter[b]);
        t=std::max(t,result.transmission.values[b]);
        r=std::max(r,result.reflection.values[b]);
    }
    // Same importance sampling as ComputeTransmissionProb in the CPU simulator.
    result.probability=t<=0 ? 0.f : r<=0 ? 1.f : std::clamp(t/(r+t),.05f,.5f);
    return result;
}

} // namespace

Parameters PackParameters(const Settings& settings, const Echogram& echo) {
    const float maxPathLength = settings.speedOfSound * settings.maxDuration;
    if (!std::isfinite(maxPathLength) || !(settings.speedOfSound > 0.0f) ||
        !(settings.maxDuration > 0.0f) || !(settings.maxSegmentDistance > 0.0f) ||
        !std::isfinite(settings.rayOffset) || settings.rayOffset < 0.0f ||
        !(settings.russianRouletteProb >= 0.0f && settings.russianRouletteProb <= 1.0f) ||
        settings.raysPerSource == 0 || !std::isfinite(echo.sampleRate) ||
        !(echo.sampleRate > 0.0f) || echo.left.size() != echo.right.size()) {
        throw std::invalid_argument("Invalid CUDA simulation parameters or echogram");
    }

    Bands air = PackBands(settings.airAbsorption);
    for (auto& band : air.values) band = std::max(0.0f, band);
    return {settings.raysPerSource, settings.maxBounces, settings.randomSeed,
            settings.enableDirectSound ? 1u : 0u, settings.speedOfSound, settings.maxDuration,
            maxPathLength, settings.maxSegmentDistance, settings.rayOffset,
            settings.russianRouletteProb, air, echo.sampleRate, Count32(echo.BinCount()),
            unsigned(settings.enableTransmission),unsigned(settings.externalDirect)};
}

Listener PackListener(const Receiver& receiver, const Settings& settings) {
    if (!std::isfinite(receiver.earRadius) || !(receiver.earRadius > 0.0f)) {
        throw std::invalid_argument("Invalid CUDA receiver ear radius");
    }

    const auto cache = detail::BuildReceiverCache(receiver, settings);
    const float denominator = settings.speedOfSound * cache.Vd;
    if (!std::isfinite(denominator) || !(denominator > 0.0f)) {
        throw std::invalid_argument("Invalid CUDA receiver deposit denominator");
    }
    return {{PackVector(cache.leftEar), PackVector(cache.rightEar)}, PackVector(cache.headCenter),
            cache.earRadius, cache.headRadius, denominator, cache.headShadow ? 1u : 0u,
            PackBands(cache.headTransmittance)};
}

namespace {
Pattern PackPattern(Source::Pattern pattern) {
    switch (pattern) {
        case Source::Pattern::Omni: return Pattern::Omni;
        case Source::Pattern::Cone: return Pattern::Cone;
        case Source::Pattern::Parallel: return Pattern::Parallel;
    }
    throw std::invalid_argument("Unknown CUDA source pattern");
}

std::size_t EnergyCount(uint32_t binCount) {
    constexpr std::size_t channelsAndBands = 2 * BandCount;
    if (binCount > std::numeric_limits<std::size_t>::max() / channelsAndBands) {
        throw std::length_error("CUDA echogram element count overflow");
    }
    return channelsAndBands * binCount;
}

} // namespace

Emitter PackEmitter(const Source& source,const Settings& settings,uint32_t index) {
        const OctaveBands energy = source.power / static_cast<float>(settings.raysPerSource);
        const float cutoff = *std::max_element(energy.values.begin(), energy.values.begin() + BandCount) *
                             settings.minEnergyFraction;
        return {PackVector(source.position), PackVector(source.direction), PackPattern(source.pattern),
                            source.coneInnerAngleDeg, source.coneOuterAngleDeg, source.emitterRadius,
                            PackBands(energy), cutoff, index};
}

void SelectDevice(int deviceIndex) {
    int deviceCount = 0;
    CheckCuda(cudaGetDeviceCount(&deviceCount), "cudaGetDeviceCount");
    if (deviceIndex < 0 || deviceIndex >= deviceCount) {
        throw std::runtime_error("Requested CUDA device is unavailable");
    }
    CheckCuda(cudaSetDevice(deviceIndex), "cudaSetDevice");
}

DeviceGeometry::DeviceGeometry(const BVH& bvh, CudaTraceTimings* timings)
    : nodes_(Count32(bvh.GetNodeCount())),
      triangles_(Count32(bvh.GetTriangleCount())),
      surfaces_(bvh.GetTriangleCount()),
      nodeCount_(Count32(bvh.GetNodeCount())),
      triangleCount_(Count32(bvh.GetTriangleCount())), depth_(bvh.GetMaxDepth()) {
    if (depth_ > TraversalStackCapacity) {
        throw std::length_error("CPU BVH exceeds CUDA traversal stack capacity");
    }

    std::vector<Node> nodes;
    nodes.reserve(nodeCount_);
    for (const auto& node : bvh.GetNodes()) {
        const uint32_t offset = node.IsLeaf() ? node.primitivesOffset : node.secondChildOffset;
        nodes.push_back({PackVector(node.bounds.min), offset, PackVector(node.bounds.max),
                         node.primitiveCount, node.axis, 0});
    }

    std::vector<Triangle> triangles;
    std::vector<Surface> surfaces;
    triangles.reserve(bvh.GetTriangleCount());
    surfaces.reserve(bvh.GetTriangleCount());
    for (const auto& triangle : bvh.GetTriangles()) {
        triangles.push_back({PackVector(triangle.v0), PackVector(triangle.v1 - triangle.v0),
                             PackVector(triangle.v2 - triangle.v0)});
        surfaces.push_back({PackVector(triangle.normal), triangle.materialId});
    }

    const auto uploadStart = Clock::now();
    nodes_.Upload(nodes.data());
    triangles_.Upload(triangles.data());
    surfaces_.Upload(surfaces.data());
    if (timings) {
        RecordTime(uploadStart, *timings);
        timings->h2dBytes += nodes.size() * sizeof(Node) + triangles.size() * sizeof(Triangle)
            + surfaces.size() * sizeof(Surface);
        timings->uploadedGeometry = true;
    }
}

GeometryView DeviceGeometry::View() const noexcept {
    return {nodes_.Data(), triangles_.Data(), surfaces_.Data(), nodeCount_, triangleCount_};
}

DeviceMaterials::DeviceMaterials(const AcousticMaterialLibrary& materials, CudaTraceTimings* timings)
    : materials_(static_cast<std::size_t>(Count32(materials.Count())) + 1),
      count_(Count32(materials.Count())) {
    std::vector<Material> packedMaterials;
    packedMaterials.reserve(static_cast<std::size_t>(count_) + 1);
    for (const auto& material : materials.GetAllMaterials()) {
        packedMaterials.push_back(PackMaterial(material));
    }
    packedMaterials.push_back(PackMaterial(materials.GetMaterial(count_)));
    const auto uploadStart = Clock::now();
    materials_.Upload(packedMaterials.data());
    if (timings) {
        RecordTime(uploadStart, *timings);
        timings->h2dBytes += packedMaterials.size() * sizeof(Material);
        timings->uploadedMaterials = true;
    }
}

DeviceScene::DeviceScene(const BVH& bvh, const AcousticMaterialLibrary& materials) {
    Update(bvh, materials, nullptr);
}

void DeviceScene::Update(const BVH& bvh, const AcousticMaterialLibrary& materials, CudaTraceTimings* timings) {
    if (geometryOwner_ != &bvh || geometryRevision_ != bvh.Revision()) {
        geometry_ = std::make_unique<DeviceGeometry>(bvh, timings);
        geometryOwner_ = &bvh;
        geometryRevision_ = bvh.Revision();
    }
    if (materialOwner_ != &materials || materialRevision_ != materials.Revision()) {
        materials_ = std::make_unique<DeviceMaterials>(materials, timings);
        materialOwner_ = &materials;
        materialRevision_ = materials.Revision();
    }
    if (timings && (timings->uploadedGeometry || timings->uploadedMaterials)) {
        const auto waitStart = Clock::now();
        CheckCuda(cudaStreamSynchronize(nullptr), "CUDA acoustic scene H2D transfer");
        RecordTime(waitStart, *timings);
    }
}

SceneView DeviceScene::View() const noexcept {
    return {geometry_->View(), materials_->Data(), materials_->Count()};
}

DeviceRun::DeviceRun(const std::vector<Source>& sources, const Receiver& receiver,
                     const Settings& settings, const Echogram& echogram, uint32_t debugCapacity) {
    Prepare(sources, receiver, settings, echogram, debugCapacity, nullptr);
}

void DeviceRun::Prepare(const std::vector<Source>& sources, const Receiver& receiver,
                        const Settings& settings, const Echogram& echogram, uint32_t debugCapacity,
                        CudaTraceTimings* timings) {
    parameters_ = PackParameters(settings, echogram);
    listener_ = PackListener(receiver, settings);
    emitterCount_ = Count32(sources.size());
    debugCapacity_ = debugCapacity;
    uint32_t allocations = emitters_.Resize(emitterCount_);
    allocations += energy_.Resize(EnergyCount(parameters_.binCount));
    allocations += stats_.Resize(1);
    allocations += debug_.Resize(debugCapacity_);
    allocations += traversalError_.Resize(1);
    allocations += ranges_.Resize(settings.cudaTrimOutput ? 2 : 0);
    if (timings) timings->runAllocations = allocations;
    std::vector<Emitter> emitters;
    emitters.reserve(emitterCount_);
    for (uint32_t index = 0; index < emitterCount_; ++index) {
        const Source& source = sources[index];
        emitters.push_back(PackEmitter(source,settings,index));
    }

    const auto uploadStart = Clock::now();
    emitters_.Upload(emitters.data());
    if (timings) {
        CheckCuda(cudaStreamSynchronize(nullptr), "CUDA acoustic emitter H2D transfer");
        RecordTime(uploadStart, *timings);
        timings->h2dBytes += emitters.size() * sizeof(Emitter);
    }
    ClearOutputs();
}

UploadView DeviceRun::View(const DeviceScene& scene) const noexcept {
    return {scene.View(), emitters_.Data(), emitterCount_, listener_, parameters_,
            {energy_.Data(), stats_.Data(), debug_.Data(), debugCapacity_, traversalError_.Data(), ranges_.Size() ? ranges_.Data() : nullptr}};
}

void DeviceRun::ClearOutputs() {
    energy_.Clear();
    stats_.Clear();
    debug_.Clear();
    traversalError_.Clear();
    ranges_.Clear();
    if (ranges_.Size()) {
        CheckCuda(cudaMemset2D(ranges_.Data(), sizeof(BinRange), 0xff, sizeof(uint32_t), 2),
                  "CUDA clear output range starts");
    }
}

void DeviceRun::Download(float* energy, Stats& stats, DebugSegment* debug, uint32_t& traversalError,
                         BinRange (&ranges)[2], uint64_t& bytes) const {
    traversalError_.Download(&traversalError);
    stats_.Download(&stats);
    debug_.Download(debug);
    bytes += sizeof(traversalError) + sizeof(stats) + debug_.Size() * sizeof(DebugSegment);
    const auto count = parameters_.binCount;
    if (!ranges_.Size()) {
        ranges[0] = ranges[1] = {0, count};
        energy_.Download(energy);
        bytes += energy_.Size() * sizeof(float);
        return;
    }

    ranges_.Download(ranges);
    bytes += sizeof(ranges);
    const std::size_t pitch = count * sizeof(float);
    for (unsigned ear = 0; ear < 2; ++ear) {
        const auto [begin, end] = ranges[ear];
        if (begin >= end) continue;
        if (end > count) throw std::runtime_error("CUDA produced an invalid echogram range");
        const std::size_t offset = static_cast<std::size_t>(ear) * BandCount * count + begin;
        const std::size_t width = (end - begin) * sizeof(float);
        CheckCuda(cudaMemcpy2D(energy + offset, pitch, energy_.Data() + offset, pitch,
                               width, BandCount, cudaMemcpyDeviceToHost), "CUDA D2H echogram range");
        bytes += width * BandCount;
    }
}

} // namespace acoustics::cuda
