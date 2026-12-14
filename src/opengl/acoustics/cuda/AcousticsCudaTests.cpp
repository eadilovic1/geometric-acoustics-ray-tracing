#include "CudaPrimitiveProbe.h"
#include "CudaScene.h"

#include "acoustics/AcousticSimulation.h"
#include "acoustics/SimdRng.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

namespace gpu = acoustics::cuda;

void Require(bool condition, const char* label) {
    if (!condition) throw std::runtime_error(label);
}

void Near(float actual, float expected, const char* label) {
    const float tolerance = 1e-5f * std::max(1.0f, std::abs(expected));
    if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance) {
        throw std::runtime_error(std::string(label) + ": actual " + std::to_string(actual) +
                                 ", expected " + std::to_string(expected));
    }
}

void CompareVector(gpu::Vec3 actual, glm::vec3 expected, const char* label) {
    Near(actual.x, expected.x, label);
    Near(actual.y, expected.y, label);
    Near(actual.z, expected.z, label);
}

glm::vec3 ToCpu(gpu::Vec3 v) {
    return {v.x, v.y, v.z};
}

void CompareBands(const gpu::Bands& actual, const OctaveBands& expected, const char* label) {
    for (unsigned band = 0; band < gpu::BandCount; ++band) {
        Near(actual.values[band], expected[band], label);
    }
}

void CompareUpload(const gpu::UploadProbe& upload, const BVH& bvh,
                   const AcousticMaterialLibrary& materials, const std::vector<acoustics::Source>& sources,
                   const acoustics::Receiver& receiver, const acoustics::Settings& settings,
                   const acoustics::Echogram& echo) {
    Require(upload.nodeCount == bvh.GetNodeCount(), "Uploaded BVH node count");
    Require(upload.materialCount == materials.Count(), "Uploaded material count");
    Require(upload.emitterCount == sources.size(), "Uploaded source count");
    Require(upload.debugCapacity == 4, "Debug buffer capacity");
    for (unsigned i = 0; i < sources.size(); ++i) {
        const auto& source = sources[i];
        const auto& emitter = upload.emitters[i];
        const gpu::Pattern expected[] = {gpu::Pattern::Omni, gpu::Pattern::Cone, gpu::Pattern::Parallel};
        const auto energy = source.power / static_cast<float>(settings.raysPerSource);
        Require(emitter.sourceIndex == i && emitter.pattern == expected[i], "Uploaded emitter identity");
        CompareVector(emitter.position, source.position, "Uploaded emitter position");
        CompareVector(emitter.direction, source.direction, "Uploaded emitter direction");
        CompareBands(emitter.initialEnergy, energy, "Uploaded emitter energy");
        Near(emitter.energyCutoff, *std::max_element(energy.values.begin(),
            energy.values.begin() + OctaveBands::Count) * settings.minEnergyFraction, "Uploaded cutoff");
        Near(emitter.innerAngleDeg, source.coneInnerAngleDeg, "Uploaded inner cone angle");
        Near(emitter.outerAngleDeg, source.coneOuterAngleDeg, "Uploaded outer cone angle");
        Near(emitter.apertureRadius, source.emitterRadius, "Uploaded aperture radius");
    }

    const auto cache = acoustics::detail::BuildReceiverCache(receiver, settings);
    CompareVector(upload.listener.ears[0], receiver.LeftEar(), "Uploaded left ear");
    CompareVector(upload.listener.ears[1], receiver.RightEar(), "Uploaded right ear");
    CompareVector(upload.listener.headCenter, receiver.headCenter, "Uploaded head center");
    Require(upload.listener.headShadow == 1, "Uploaded head shadow flag");
    Near(upload.listener.earRadius, receiver.earRadius, "Uploaded ear radius");
    Near(upload.listener.headRadius, receiver.headRadius, "Uploaded head radius");
    Near(upload.listener.depositDenominator, settings.speedOfSound * cache.Vd, "Uploaded denominator");
    CompareBands(upload.listener.headTransmission, cache.headTransmittance, "Uploaded head transmission");

    const auto& parameters = upload.parameters;
    Require(parameters.randomSeed == settings.randomSeed && parameters.binCount == echo.BinCount() &&
            parameters.raysPerSource == settings.raysPerSource && parameters.maxBounces == settings.maxBounces &&
            parameters.enableDirectSound == 1, "Uploaded integer parameters");
    Near(parameters.sampleRate, echo.sampleRate, "Uploaded sample rate");
    Near(parameters.speedOfSound, settings.speedOfSound, "Uploaded sound speed");
    Near(parameters.maxDuration, settings.maxDuration, "Uploaded maximum duration");
    Near(parameters.maxPathLength, settings.speedOfSound * settings.maxDuration, "Uploaded path limit");
    Near(parameters.maxSegmentDistance, settings.maxSegmentDistance, "Uploaded segment limit");
    Near(parameters.rayOffset, settings.rayOffset, "Uploaded ray offset");
    Near(parameters.rouletteProbability, settings.russianRouletteProb, "Uploaded roulette probability");
    CompareBands(parameters.airAbsorption, settings.airAbsorption.Clamped(0, std::numeric_limits<float>::max()),
                 "Uploaded air absorption");
    const auto& fallback = materials.GetMaterial(static_cast<uint32_t>(materials.Count()));
    CompareBands(upload.fallback.reflection, fallback.ReflectedEnergy(), "Uploaded fallback reflection");
    Near(upload.fallback.scattering, std::clamp(fallback.scattering, 0.0f, 1.0f), "Uploaded fallback scattering");
}

void CompareOutput(const gpu::UploadProbe& upload, bool populated) {
    Require(upload.emitted == (populated ? 13u : 0u), "Stats buffer initialization/reset");
    Near(upload.firstBin, populated ? 2.5f : 0.0f, "Ehogram buffer initialization/reset");
    const auto& segment = upload.debugSegment;
    Require(segment.sourceIndex == (populated ? 1u : 0u) && segment.rayIndex == (populated ? 5u : 0u) &&
            segment.bounceCount == (populated ? 2u : 0u), "Debug buffer initialization/reset");
    CompareVector(segment.start, populated ? glm::vec3(1, 2, 3) : glm::vec3(0), "Debug buffer start");
    CompareVector(segment.end, populated ? glm::vec3(4, 5, 6) : glm::vec3(0), "Debug buffer end");
}

void CompareRay(const gpu::ProbeCase& input, const gpu::ProbeResult& actual, const BVH& bvh,
                const AcousticMaterialLibrary& materials, const acoustics::Receiver& receiver,
                const acoustics::Settings& settings, const acoustics::Source& source) {
    acoustics::simd::SimdRngScalar rng;
    rng.Seed(settings.randomSeed, input.sourceIndex, input.rayIndex);
    Require(actual.seedState == rng.State(), "RNG seed state");
    for (unsigned i = 0; i < gpu::ProbeDraws; ++i) {
        Require(actual.words[i] == rng.NextU32(), "RNG uint32 sequence");
        Require(actual.uniforms[i] == rng.NextFloat(), "RNG float sequence");
    }

    AcousticRay ray(ToCpu(input.ray.origin), ToCpu(input.ray.direction));
    if (bvh.IsValid()) {
        float t = 0, u = 0, v = 0;
        const bool hit = IntersectTriangle(ray, bvh.GetTriangles()[input.triangleIndex], input.tMin, input.tMax,
                                           t, u, v);
        Require(actual.triangleHit == hit, "Triangle hit/miss");
        if (hit) {
            Near(actual.t, t, "Triangle distance");
            Near(actual.u, u, "Triangle barycentric u");
            Near(actual.v, v, "Triangle barycentric v");
        }
    }

    float entry = 0;
    const AABB box{glm::vec3(-1), glm::vec3(1)};
    Require(actual.boxHit == IntersectAABB(ray, box, input.tMin, input.tMax, entry), "AABB hit/miss");
    if (actual.boxHit) Near(actual.entry, entry, "AABB entry distance");

    const AcousticHit closest = bvh.Intersect(ray, input.tMin, input.tMax);
    const auto expectedStatus = closest.HasHit() ? gpu::TraversalStatus::Hit : gpu::TraversalStatus::Miss;
    Require(actual.traversalStatus == expectedStatus, "BVH traversal status");
    Require(actual.closestTriangle == closest.triangleIndex, "Closest triangle index");
    if (closest.HasHit()) {
        Require(actual.closestMaterial == closest.materialId, "Closest material ID");
        const auto& material = materials.GetMaterial(closest.materialId);
        CompareBands(actual.surfaceMaterial.reflection, material.ReflectedEnergy(), "Uploaded surface reflection");
        Near(actual.surfaceMaterial.scattering, std::clamp(material.scattering, 0.0f, 1.0f),
             "Uploaded surface scattering");
        Near(actual.closestT, closest.distance, "Closest distance");
        Near(actual.closestU, closest.u, "Closest barycentric u");
        Near(actual.closestV, closest.v, "Closest barycentric v");
        CompareVector(actual.normal, closest.normal, "Oriented closest normal");
    }

    const glm::vec3 ears[] = {receiver.LeftEar(), receiver.RightEar()};
    for (unsigned i = 0; i < 2; ++i) {
        float nearT = 0, farT = 0;
        const bool hit = IntersectSphere(ray, ears[i], receiver.earRadius, input.tMin, input.tMax, nearT, farT);
        Require(((actual.earMask >> i) & 1u) == hit, "Ear hit/miss");
        if (hit) {
            Near(actual.chords[i][0], nearT, "Ear chord entry");
            Near(actual.chords[i][1], farT, "Ear chord exit");
        }
    }

    const glm::vec3 y(0, 1, 0);
    CompareVector(actual.reflected, glm::reflect(ray.direction, y), "Reflection");
    CompareVector(actual.cross, glm::cross(ray.direction, y), "Cross product");
    const glm::vec3 v = ray.direction + y;
    CompareVector(actual.normalized, glm::dot(v, v) > 1e-12f ? glm::normalize(v) : glm::vec3(0, 0, 1),
                  "Normalization with fallback");
    const OctaveBands initial = source.power / static_cast<float>(settings.raysPerSource);
    const auto& fallback = materials.GetMaterial(static_cast<uint32_t>(materials.Count()));
    const OctaveBands energy = AttenuateAtDistance(initial, input.tMax, settings.airAbsorption) *
                               fallback.ReflectedEnergy() * 0.5f;
    CompareBands(actual.energy, energy, "Spectral attenuation, product and scaling");
    Near(actual.maxEnergy, *std::max_element(energy.values.begin(), energy.values.begin() + OctaveBands::Count),
         "Spectral maximum");
}

void TestPrimitives() {
    AcousticMaterialLibrary materials;
    const uint32_t material = materials.RegisterMaterial({"CUDA fixture", OctaveBands(0.3f), 0.7f});
    std::vector<AcousticTriangle> triangles;
    for (uint32_t i = 0; i < 8; ++i) {
        const float z = static_cast<float>(i);
        triangles.emplace_back(glm::vec3(0, 0, z), glm::vec3(2, 0, z), glm::vec3(0, 2, z), material);
    }
    BVH bvh;
    bvh.Build(std::move(triangles));
    Require(bvh.GetNodeCount() > 1, "CPU fixture must have internal BVH nodes");
    const auto& ordered = bvh.GetTriangles();
    const auto base = std::find_if(ordered.begin(), ordered.end(),
                                   [](const AcousticTriangle& tri) { return tri.v0.z == 0.0f; });
    Require(base != ordered.end(), "CPU fixture base triangle");
    const auto triangleIndex = static_cast<uint32_t>(base - ordered.begin());

    acoustics::Receiver receiver;
    receiver.headCenter = {0, 1, 1};
    receiver.earRadius = 0.125f;
    receiver.earSpacing = 0.75f;
    acoustics::Settings settings;
    settings.raysPerSource = 16;
    settings.maxBounces = 12;
    settings.maxDuration = 0.25f;
    settings.maxSegmentDistance = 20.0f;
    settings.minEnergyFraction = 0.01f;
    settings.enableDirectSound = true;
    settings.airAbsorption = OctaveBands{-0.01f, 0, 0.01f, 0.02f, 0.03f, 0.04f, 0.05f};
    // SplitMix input -golden-ratio increment produces zero for source/ray zero.
    settings.randomSeed = 0u - 0x9E3779B9u;
    std::vector<acoustics::Source> sources(3);
    sources[0].power = OctaveBands{1, 2, 3, 4, 5, 6, 7};
    sources[1].pattern = acoustics::Source::Pattern::Cone;
    sources[1].position = {-1, 1, 2};
    sources[1].direction = {0, 1, 0};
    sources[1].coneOuterAngleDeg = 37;
    sources[2].pattern = acoustics::Source::Pattern::Parallel;
    sources[2].emitterRadius = 9;
    sources[2].power = OctaveBands::Zero();
    const acoustics::Echogram echo(settings.maxDuration, 8000);
    std::vector<gpu::ProbeCase> cases{
        {{{0.25f, 0.25f, -1}, {0, 0, 1}}, 0.001f, 20, triangleIndex, 0, 0},
        {{{0.25f, 0.25f, 9}, {0, 0, -1}}, 0.001f, 20, triangleIndex, 1, 5},
        {{{3, 3, -1}, {0, 0, 1}}, 0.001f, 20, triangleIndex, 2, UINT32_MAX},
        {{{0.25f, 0.25f, -1}, {0, 0, 1}}, 1.25f, 1.75f, triangleIndex, 0, 2},
        {{{0.25f, 0.25f, -1}, {0, 0, 1}}, 2.0f, 2.0f, triangleIndex, 2, 8},
        {{{-1, 1, 1}, {1, 0, 0}}, 0.0f, 2.0f, triangleIndex, 1, 3},
        {{{-0.375f, 1, 1}, {1, 0, 0}}, 0.0f, 0.0625f, triangleIndex, 1, 9},
        {{{0.375f, 2, 1}, {0, -1, 0}}, 0.0f, 2.0f, triangleIndex, 0, 10},
        {{{0.25f, 0.25f, -1}, {0, 0, 1}}, 0.0f, 1.0f, triangleIndex, 2, 11}
    };
    const glm::vec3 oblique = glm::normalize(glm::vec3(0.10f, -0.05f, 1.0f));
    for (uint32_t i = 0; i < 128; ++i) {
        const float x = 0.071f + static_cast<float>(i % 16) * 0.125f;
        const float y = 0.059f + static_cast<float>(i / 16) * 0.25f;
        const glm::vec3 direction = i % 2 == 0 ? oblique : -oblique;
        const float z = direction.z > 0.0f ? -1.0f : 9.0f;
        cases.push_back({{{x, y, z}, {direction.x, direction.y, direction.z}},
                         0.001f, 15.0f, triangleIndex, i % 3, i});
    }

    gpu::DeviceScene scene(bvh, materials);
    gpu::DeviceRun run(sources, receiver, settings, echo, 4);
    const auto results = gpu::RunPrimitiveProbe(run.View(scene), cases);
    CompareUpload(results.upload, bvh, materials, sources, receiver, settings, echo);
    CompareOutput(results.upload, false);
    Require(results.rays[5].earMask == 3u, "Fixture intersects both ear spheres");
    Require(results.rays[6].earMask == 1u, "Fixture starts in left ear only");
    Require(results.rays[7].earMask == 2u, "Fixture intersects right ear only");
    for (std::size_t i = 0; i < cases.size(); ++i) {
        try {
            CompareRay(cases[i], results.rays[i], bvh, materials, receiver, settings, sources[0]);
        } catch (const std::exception& error) {
            throw std::runtime_error("Ray " + std::to_string(i) + ": " + error.what());
        }
    }

    const std::vector<gpu::ProbeCase> firstRay{cases.front()};
    CompareOutput(gpu::RunPrimitiveProbe(run.View(scene), firstRay).upload, true);
    run.ClearOutputs();
    CompareOutput(gpu::RunPrimitiveProbe(run.View(scene), firstRay).upload, false);

    const BVH empty;
    const gpu::DeviceScene emptyScene(empty, materials);
    gpu::DeviceRun noDebug(sources, receiver, settings, echo);
    const auto emptyResult = gpu::RunPrimitiveProbe(noDebug.View(emptyScene), firstRay);
    Require(emptyResult.upload.nodeCount == 0 && emptyResult.upload.debugCapacity == 0,
            "Empty BVH and disabled debug upload");
    CompareRay(cases.front(), emptyResult.rays.front(), empty, materials, receiver, settings, sources[0]);
}

} // namespace

int main() {
    try {
        gpu::SelectDevice(0);
        cudaDeviceProp properties{};
        gpu::CheckCuda(cudaGetDeviceProperties(&properties, 0), "cudaGetDeviceProperties");
        std::cout << "CUDA device 0: " << properties.name << " (sm_" << properties.major << properties.minor
                  << "). Launching GPU primitive probes." << std::endl;
        TestPrimitives();
        std::cout << "PASS: CUDA kernels executed on device 0 and matched CPU references.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: CUDA device execution and CPU comparison are required: " << error.what() << '\n';
        return 1;
    }
}
