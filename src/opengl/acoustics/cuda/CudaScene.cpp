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

void RecordUpload(Clock::time_point start, double* milliseconds) {
    if (milliseconds) {
        CheckCuda(cudaStreamSynchronize(nullptr), "CUDA acoustic H2D transfer");
        *milliseconds += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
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
    return {PackBands(material.ReflectedEnergy()), std::clamp(material.scattering, 0.0f, 1.0f)};
}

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
            settings.russianRouletteProb, air, echo.sampleRate, Count32(echo.BinCount())};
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

void SelectDevice(int deviceIndex) {
    int deviceCount = 0;
    CheckCuda(cudaGetDeviceCount(&deviceCount), "cudaGetDeviceCount");
    if (deviceIndex < 0 || deviceIndex >= deviceCount) {
        throw std::runtime_error("Requested CUDA device is unavailable");
    }
    CheckCuda(cudaSetDevice(deviceIndex), "cudaSetDevice");
}

DeviceScene::DeviceScene(const BVH& bvh, const AcousticMaterialLibrary& materials, double* h2dMs)
    : nodes_(Count32(bvh.GetNodeCount())),
      triangles_(Count32(bvh.GetTriangleCount())),
      surfaces_(bvh.GetTriangleCount()),
      materials_(static_cast<std::size_t>(Count32(materials.Count())) + 1),
      nodeCount_(Count32(bvh.GetNodeCount())),
      materialCount_(Count32(materials.Count())) {
    if (bvh.GetMaxDepth() > TraversalStackCapacity) {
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

    std::vector<Material> packedMaterials;
    packedMaterials.reserve(static_cast<std::size_t>(materialCount_) + 1);
    for (const auto& material : materials.GetAllMaterials()) {
        packedMaterials.push_back(PackMaterial(material));
    }
    packedMaterials.push_back(PackMaterial(materials.GetMaterial(materialCount_)));

    const auto uploadStart = Clock::now();
    nodes_.Upload(nodes.data());
    triangles_.Upload(triangles.data());
    surfaces_.Upload(surfaces.data());
    materials_.Upload(packedMaterials.data());
    RecordUpload(uploadStart, h2dMs);
}

SceneView DeviceScene::View() const noexcept {
    return {{nodes_.Data(), triangles_.Data(), surfaces_.Data(), nodeCount_},
            materials_.Data(), materialCount_};
}

DeviceRun::DeviceRun(const std::vector<Source>& sources, const Receiver& receiver,
                     const Settings& settings, const Echogram& echogram, uint32_t debugCapacity, double* h2dMs)
    : parameters_(PackParameters(settings, echogram)),
      listener_(PackListener(receiver, settings)),
      emitterCount_(Count32(sources.size())),
      debugCapacity_(debugCapacity),
      emitters_(emitterCount_),
      energy_(EnergyCount(parameters_.binCount)),
      stats_(1),
      debug_(debugCapacity_),
      traversalError_(1) {
    std::vector<Emitter> emitters;
    emitters.reserve(emitterCount_);
    for (uint32_t index = 0; index < emitterCount_; ++index) {
        const Source& source = sources[index];
        const OctaveBands energy = source.power / static_cast<float>(settings.raysPerSource);
        const float cutoff = *std::max_element(energy.values.begin(), energy.values.begin() + BandCount) *
                             settings.minEnergyFraction;
        emitters.push_back({PackVector(source.position), PackVector(source.direction), PackPattern(source.pattern),
                            source.coneInnerAngleDeg, source.coneOuterAngleDeg, source.emitterRadius,
                            PackBands(energy), cutoff, index});
    }

    const auto uploadStart = Clock::now();
    emitters_.Upload(emitters.data());
    RecordUpload(uploadStart, h2dMs);
    ClearOutputs();
}

UploadView DeviceRun::View(const DeviceScene& scene) const noexcept {
    return {scene.View(), emitters_.Data(), emitterCount_, listener_, parameters_,
            {energy_.Data(), stats_.Data(), debug_.Data(), debugCapacity_, traversalError_.Data()}};
}

void DeviceRun::ClearOutputs() {
    energy_.Clear();
    stats_.Clear();
    debug_.Clear();
    traversalError_.Clear();
}

void DeviceRun::Download(float* energy, Stats& stats, DebugSegment* debug, uint32_t& traversalError) const {
    traversalError_.Download(&traversalError);
    stats_.Download(&stats);
    energy_.Download(energy);
    debug_.Download(debug);
}

} // namespace acoustics::cuda
