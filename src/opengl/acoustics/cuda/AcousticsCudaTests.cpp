#include "CudaPrimitiveProbe.h"
#include "CudaScene.h"
#include "CudaFrames.h"

#include "acoustics/AcousticSimulation.h"
#include "acoustics/SimdRng.h"
#include "acoustics/SourceResponses.h"

#include <algorithm>
#include <array>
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

using EarEnergy = std::array<std::array<double, OctaveBands::Count>, 2>;

EarEnergy SumEnergy(const acoustics::Echogram& echo) {
    EarEnergy energy{};
    for (unsigned ear = 0; ear < 2; ++ear) {
        const auto& channel = ear == 0 ? echo.left : echo.right;
        for (const auto& bin : channel) {
            for (unsigned band = 0; band < OctaveBands::Count; ++band) {
                Require(std::isfinite(bin[band]) && bin[band] >= 0.0f, "Finite nonnegative echo energy");
                energy[ear][band] += bin[band];
            }
        }
    }
    return energy;
}

void CompareEnergy(const EarEnergy& actual, const EarEnergy& expected, double relative, const char* label) {
    double maxRelative = 0.0;
    for (unsigned ear = 0; ear < 2; ++ear) {
        for (unsigned band = 0; band < OctaveBands::Count; ++band) {
            const double delta = std::abs(actual[ear][band] - expected[ear][band]);
            const double reference = expected[ear][band];
            if (reference > 1e-9) maxRelative = std::max(maxRelative, delta / reference);
            if (delta > 1e-9 + relative * reference) {
                throw std::runtime_error(std::string(label) + " ear " + std::to_string(ear) +
                    " band " + std::to_string(band) + " actual " + std::to_string(actual[ear][band]) +
                    " reference " + std::to_string(reference));
            }
        }
    }
    std::cout << label << " maximum relative energy delta " << maxRelative << '\n';
}

void CompareStats(const acoustics::TraceStats& gpu, const acoustics::TraceStats& cpu) {
    Require(gpu.emitted == cpu.emitted && gpu.segments == cpu.segments && gpu.surfaceHits == cpu.surfaceHits &&
            gpu.earHits == cpu.earHits && gpu.leftEarHits == cpu.leftEarHits && gpu.rightEarHits == cpu.rightEarHits &&
            gpu.headOcclusions == cpu.headOcclusions && gpu.escaped == cpu.escaped &&
            gpu.russianRouletteKills == cpu.russianRouletteKills && gpu.transmissions == cpu.transmissions, "TraceStats CPU/GPU parity");
}

struct TraceFixtureResult {
    acoustics::TraceStats stats;
    EarEnergy energy;
};

TraceFixtureResult CompareTrace(const char* label, const BVH& bvh, const AcousticMaterialLibrary& materials,
                                const std::vector<acoustics::Source>& sources, const acoustics::Receiver& receiver,
                                acoustics::Settings settings, uint32_t expectedLaunches, bool debug) {
    const acoustics::Simulator simulator(bvh, materials);
    acoustics::Echogram expected(settings.maxDuration);
    acoustics::Echogram actual(settings.maxDuration);
    std::vector<acoustics::RayDebugSegment> cpuPaths, gpuPaths;
    settings.backend = acoustics::ExecutionBackend::Serial;
    settings.matchSimdRandomDraws = true;
    settings.matchSimdOmniEmission = true;
    const auto cpu = simulator.Run(sources, receiver, expected, settings, debug ? &cpuPaths : nullptr);
    settings.backend = acoustics::ExecutionBackend::Cuda;
    const auto gpu = simulator.Run(sources, receiver, actual, settings, debug ? &gpuPaths : nullptr);
    Require(simulator.LastCudaTimings().kernelLaunches == expectedLaunches, "Actual CUDA trace launch count");
    CompareStats(gpu, cpu);
    const auto energy = SumEnergy(actual);
    // Integrated energy tolerates FP32 chord-endpoint cancellation and bin-boundary shifts.
    CompareEnergy(energy, SumEnergy(expected), 2e-4, label);
    if (debug) {
        Require(gpuPaths.size() == cpuPaths.size(), "Debug segment count");
        for (std::size_t i = 0; i < cpuPaths.size(); ++i) {
            CompareVector({gpuPaths[i].start.x, gpuPaths[i].start.y, gpuPaths[i].start.z}, cpuPaths[i].start,
                          "Debug segment start");
            CompareVector({gpuPaths[i].end.x, gpuPaths[i].end.y, gpuPaths[i].end.z}, cpuPaths[i].end,
                          "Debug segment end");
            Require(gpuPaths[i].bounceCount == cpuPaths[i].bounceCount, "Debug segment bounce index");
        }
        // For the one-ray fixture, check the time distribution as well as the sum.
        double difference = 0.0;
        double reference = 0.0;
        for (std::size_t bin = 0; bin < expected.BinCount(); ++bin) {
            for (unsigned band = 0; band < OctaveBands::Count; ++band) {
                difference += std::abs(actual.left[bin][band] - expected.left[bin][band]);
                difference += std::abs(actual.right[bin][band] - expected.right[bin][band]);
                reference += expected.left[bin][band] + expected.right[bin][band];
            }
        }
        Require(difference <= 1e-9 + 2e-4 * reference, "Binaural time-bin distribution");
    }
    settings.cudaBlockSize = 256;
    CompareStats(simulator.Run(sources, receiver, actual, settings), gpu);
    CompareEnergy(SumEnergy(actual), energy, 1e-5, "CUDA repeat at block size 256");
    return {gpu, energy};
}

void TestSeparatedSources() {
    using namespace acoustics;
    AcousticMaterialLibrary materials;
    const auto wall = materials.RegisterMaterial({"Reflector", OctaveBands(0.2f), 0.0f});
    AcousticSceneGeometry room;
    room.AddShoeboxRoom({8, 4, 8}, wall, wall, wall, {0, 2, 0});
    BVH bvh;
    bvh.Build(room);
    Simulator sim(bvh, materials);
    Receiver listener;
    listener.headCenter = {0, 1.5f, 0};
    const std::vector<IdentifiedSource> sources{
        {42, Source{.position = {-1, 1.5f, 0}}},
        {13, Source{.position = {1, 1.5f, 0}}},
        {33, Source{.position = {0, 1.5f, 2}}},
        {5, Source{.position = {0, 1.5f, -2}}}
    };
    Settings cfg;
    cfg.raysPerSource = 8192;
    cfg.enableDirectSound = true;
    cfg.maxDuration = 0.05f;
    cfg.maxBounces = 1;
    cfg.matchSimdRandomDraws = true;
    cfg.enableTransmission = false;
    SourceResponses cpu, gpuResults;
    Echogram expected(cfg.maxDuration), actual(cfg.maxDuration);
    TraceSources(sim, sources, listener, expected, cpu, cfg);
    cfg.backend = ExecutionBackend::Cuda;
    for (bool optimized : {false, true}) {
        if (optimized) cfg.UseOptimizedCuda();
        const auto stats = TraceSources(sim, sources, listener, actual, gpuResults, cfg);
        Require(stats.emitted == 4 * cfg.raysPerSource && gpuResults.size() == 4,
                "Four separate CUDA sources emit 4N rays");
        Require(sim.LastCudaTimings().kernelLaunches == 1, "Last source ran on device");
        for (const auto& [id, response] : gpuResults) {
            Require(response.stats.emitted == cfg.raysPerSource, "CUDA per-source ray count");
            CompareEnergy(SumEnergy(response.echogram), SumEnergy(cpu.at(id).echogram),
                          2e-4, "CUDA per-source energy");
        }
        CompareEnergy(SumEnergy(actual), SumEnergy(expected), 2e-4, "CUDA combined energy");
        auto changing=sources;
        for (unsigned i=0;i<4;i++) changing.push_back({100+i,sources[i].emitter});
        for (unsigned n:{8u,4u,2u,1u}) {
            changing.resize(n);
            changing.back().emitter.position.z+=.125f;
            changing.back().emitter.pattern=Source::Pattern::Cone;
            changing.back().emitter.direction={0,0,1};
            changing.back().emitter.power=OctaveBands(.4f);
            auto result=TraceSources(sim,changing,listener,actual,gpuResults,cfg);
            Require(result.emitted==n*cfg.raysPerSource && gpuResults.size()==n,"Source add/remove");
            if (n>1) CompareEnergy(SumEnergy(gpuResults.at(42).echogram),SumEnergy(cpu.at(42).echogram),
                                    2e-4,"Unchanged source");
        }
    }
}

void TestWalls() {
    using namespace acoustics;
    AcousticMaterialLibrary materials;
    const auto glass=materials.RegisterMaterial({"slab",OctaveBands(0.f),0,OctaveBands(1.f),
        OctaveBands{1,2,3,4,5,6,7}});
    const auto mixed=materials.RegisterMaterial({"mixed",OctaveBands(.1f),0,OctaveBands(.35f),OctaveBands(2.f)});
    Receiver listener;
    listener.headCenter={3,0,0};
    listener.headShadow=false;
    Source beam;
    beam.position={0,0,0};
    beam.pattern=Source::Pattern::Parallel;
    beam.direction={1,0,0};
    beam.emitterRadius=0;
    Settings cfg;
    cfg.maxDuration=.03f;
    cfg.raysPerSource=1;
    cfg.airAbsorption=OctaveBands(0.f);
    cfg.enableTransmission=true;
    cfg.maxBounces=2;
    BVH tree;
    auto slab=[&](float thickness,bool second,uint32_t id) {
        AcousticSceneGeometry g;
        g.AddBox({1,-2,-2},{1+thickness,2,2},id,false);
        if (second) g.AddBox({2,-2,-2},{2.1f,2,2},id,false);
        tree.Build(g);
        return CompareTrace("Beer-Lambert",tree,materials,{beam},listener,cfg,1,true);
    };
    auto thin=slab(.1f,false,glass), thick=slab(.5f,false,glass), pair=slab(.1f,true,glass);
    Require(thin.stats.transmissions==1 && pair.stats.transmissions==2,"Wall entry/exit count");
    for (unsigned e=0;e<2;e++) for (unsigned k=0;k<7;k++) {
        Require(thin.energy[e][k]>0 && pair.energy[e][k]<thin.energy[e][k],"Two walls attenuate");
        Require(std::abs(thick.energy[e][k]/thin.energy[e][k]-std::exp(-.4*(k+1)))<.001,
                "Per-band thickness ratio");
    }
    cfg.enableTransmission=false;
    Require(slab(.1f,false,glass).stats.earHits==0,"Disabled transmission");
    cfg.enableTransmission=true;
    cfg.maxBounces=1;
    cfg.raysPerSource=4096;
    cfg.backend=ExecutionBackend::Cuda;
    cfg.UseOptimizedCuda();
    AcousticSceneGeometry g;
    g.AddBox({1,-2,-2},{1.1f,2,2},mixed,false);
    tree.Build(g);
    Simulator sim(tree,materials);
    Echogram out(cfg.maxDuration);
    uint64_t count=0;
    for (unsigned seed=1;seed<=8;seed++) {
        cfg.randomSeed=seed;
        auto stats=sim.Run({beam},listener,out,cfg);
        count+=stats.transmissions;
        Require(stats.earHits==2*stats.transmissions,"Transmitted paths reach both ears");
        Require(!sim.LastCudaTimings().runAllocations || seed==1,"Stable buffer capacity");
        auto energy=SumEnergy(out);
        auto cpu=cfg;
        cpu.backend=ExecutionBackend::Serial;
        sim.Run({beam},listener,out,cpu);
        CompareEnergy(energy,SumEnergy(out),.15,"Mixed slab per seed");
    }
    Require(std::abs(double(count)/(8*4096)-.35/.9)<.02,"Transmission probability");
    cfg.externalDirect=cfg.enableDirectSound=true;
    BVH empty;
    Simulator freeField(empty,materials);
    for (auto pattern:{Source::Pattern::Omni,Source::Pattern::Cone}) {
        beam.pattern=pattern;
        beam.coneOuterAngleDeg=1;
        auto stats=freeField.Run({beam},listener,out,cfg);
        Require(!stats.earHits && SumEnergy(out)[0][0]==0,"No duplicate direct path");
    }
    std::cout<<"PASS wall thickness, multiple walls, seven bands, seeds, external direct\n";
}

void TestFrameOwnership() {
    using namespace acoustics;
    auto model=std::make_shared<live::Model>();
    auto wall=model->materials.RegisterMaterial({"box",OctaveBands(.2f),.4f});
    model->geometry.AddShoeboxRoom({8,4,8},wall,wall,wall,{0,2,0});
    auto tree=std::make_shared<BVH>();
    tree->Build(model->geometry);
    live::Snapshot pose;
    pose.model=model;
    pose.settings.backend=ExecutionBackend::Cuda;
    pose.settings.enableDirectSound=pose.settings.externalDirect=true;
    pose.settings.raysPerSource=2051; // exercise partial block and nonzero offset
    pose.settings.UseOptimizedCuda();
    pose.listener.headCenter={0,1,0};
    pose.listener.earRadius=.2f;
    pose.emitters[0]={19,Source{.position={-1,2,0}}};
    pose.emitters[6]={4,Source{.position={1,2,0}}};
    std::array<std::unique_ptr<Echogram>,live::Capacity> output;
    gpu::Frames scheduler;
    scheduler.Begin(pose,tree);
    auto partial=scheduler.Step(output);
    Require(!partial.complete && !partial.downloaded && partial.offset==0,"First partial GPU batch");
    // Abandon an incomplete pose. Reuse its storage with new IDs and direction.
    pose.revision++;
    pose.listener.headCenter.x=.5f;
    pose.emitters[0].id=71;
    pose.emitters[0].emitter.position.x=2;
    pose.emitters[6].emitter.pattern=Source::Pattern::Cone;
    pose.emitters[6].emitter.direction={0,-1,0};
    Simulator reference(*tree,model->materials);
    uint64_t resident=0;
    for(unsigned rep=0;rep<4;rep++) {
        pose.revision++;
        scheduler.Begin(pose,tree);
        if (rep==2) {
            resident=0;
            Require(!scheduler.Wave(output).complete,"Abandon wave");
            pose.listener.headCenter.z+=.1f;
            scheduler.Begin(pose,tree);
        }
        unsigned completed[live::Capacity]{};
        for (;;) {
            auto f=rep<2?scheduler.Step(output):scheduler.Wave(output);
            if (rep<2) {
                Require(f.offset==completed[f.slot],"Contiguous global ray indices");
                completed[f.slot]+=f.rays;
            } else if (f.downloaded) completed[f.slot]+=pose.settings.raysPerSource;
            Require(f.bytes>0 && (!resident || resident==f.bytes),"Stable scheduler capacity");
            resident=f.bytes;
            if(f.complete) break;
        }
        for(unsigned i:{0u,6u}) {
            auto cfg=pose.settings;
            cfg.randomSeed^=(pose.emitters[i].id-1)*0x9e3779b9u;
            Require(completed[i]==cfg.raysPerSource,"One complete population per ID");
            Echogram expected;
            reference.Run({pose.emitters[i].emitter},pose.listener,expected,cfg);
            auto energy=SumEnergy(expected);
            Require(energy[0][0]>0 && energy[1][0]>0,"Nonempty bilateral reference");
            CompareEnergy(SumEnergy(*output[i]),energy,2e-4,"New pose with retained storage");
        }
    }
}

void TestFullTrace() {
    AcousticMaterialLibrary materials;
    const uint32_t wall = materials.RegisterMaterial(
        {"CUDA reflector", OctaveBands{0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f},
         0.0f, OctaveBands(0.1f)});
    AcousticSceneGeometry geometry;
    geometry.AddQuad({2, -1, -1}, {2, 1, -1}, {2, 1, 1}, {2, -1, 1}, wall);
    BVH bvh;
    bvh.Build(geometry);

    acoustics::Source beam;
    beam.pattern = acoustics::Source::Pattern::Parallel;
    beam.direction = {1, 0, 0};
    beam.emitterRadius = 0.0f;
    acoustics::Receiver receiver;
    receiver.headCenter = {1.0f, 0, 0};
    receiver.earRadius = 0.0625f;
    receiver.earSpacing = 0.25f;
    receiver.headRadius = 0.0625f;
    acoustics::Settings settings;
    settings.raysPerSource = 1;
    settings.maxBounces = 1;
    settings.enableTransmission = false; // isolated reflection fixture on an open quad
    settings.maxSegmentDistance = 4.0f;
    settings.maxDuration = 0.025f;
    const auto reflected = CompareTrace("Parallel single-ray reflection", bvh, materials, {beam}, receiver,
                                        settings, 1, true);
    Require(reflected.stats.surfaceHits == 1 && reflected.stats.earHits == 4 &&
            reflected.stats.headOcclusions == 2, "Single-ray fixture includes reflection and bilateral shadow");

    settings.minEnergyFraction = 1.0f;
    settings.russianRouletteProb = 1.0f;
    const auto killed = CompareTrace("Russian roulette", bvh, materials, {beam}, receiver, settings, 1, true);
    Require(killed.stats.russianRouletteKills == 1 && killed.stats.segments == 1, "Roulette terminates reflection");

    const uint32_t diffuse = materials.RegisterMaterial({"CUDA diffuse", OctaveBands(0.2f), 1.0f});
    AcousticSceneGeometry diffuseGeometry;
    diffuseGeometry.AddQuad({2, -1, -1}, {2, 1, -1}, {2, 1, 1}, {2, -1, 1}, diffuse);
    BVH diffuseBvh;
    diffuseBvh.Build(diffuseGeometry);
    settings.minEnergyFraction = 1e-6f;
    settings.russianRouletteProb = 0.1f;
    const auto scattered = CompareTrace("Deterministic diffuse reflection", diffuseBvh, materials, {beam},
                                         receiver, settings, 1, true);
    Require(scattered.stats.segments == 2 && scattered.stats.surfaceHits == 1, "Diffuse path continued");

    const BVH empty;
    acoustics::Source omni, cone;
    cone.pattern = acoustics::Source::Pattern::Cone;
    cone.direction = beam.direction;
    cone.coneInnerAngleDeg = 1.0f;
    cone.coneOuterAngleDeg = 2.0f;
    acoustics::Source muted = omni;
    muted.power = OctaveBands::Zero();
    settings.raysPerSource = 8192;
    settings.maxBounces = 0;
    settings.russianRouletteProb = 0.1f;
    settings.minEnergyFraction = 1e-6f;
    const auto combined = CompareTrace("Omni, Cone and Parallel in empty BVH", empty, materials,
        {omni, muted, cone, beam}, receiver, settings, 3, false);
    Require(combined.stats.emitted == 3 * settings.raysPerSource &&
            combined.stats.surfaceHits == 0 && combined.stats.earHits > 0, "Multiple-source fixture coverage");

    // Exercise the CPU direct deposit and suppression of the Omni bounce-zero Monte Carlo contribution.
    settings.enableDirectSound = true;
    const auto direct = CompareTrace("Unobstructed deterministic direct", empty, materials,
                                      {omni}, receiver, settings, 1, false);
    Require(direct.stats.earHits == 0 && direct.energy[0][0] > 0.0 && direct.energy[1][0] > 0.0,
            "Direct sound deposited once in each ear");
    receiver.headCenter = {3.0f, 0, 0};
    const auto blocked = CompareTrace("Obstructed deterministic direct", bvh, materials,
                                       {omni}, receiver, settings, 1, false);
    Require(blocked.energy[0][0] == 0.0 && blocked.energy[1][0] == 0.0, "Wall occludes both ears");
}

void TestOptimizations() {
    AcousticMaterialLibrary materials;
    const auto wall = materials.RegisterMaterial({"Cache wall", OctaveBands(0.2f), 0.0f});
    BVH bvh;
    const auto buildWall = [&](float x) {
        AcousticSceneGeometry geometry;
        geometry.AddQuad({x, -1, -1}, {x, 1, -1}, {x, 1, 1}, {x, -1, 1}, wall);
        bvh.Build(geometry);
    };
    buildWall(2.0f);

    const acoustics::Simulator simulator(bvh, materials);
    acoustics::Source beam;
    beam.pattern = acoustics::Source::Pattern::Parallel;
    beam.direction = {1, 0, 0};
    beam.emitterRadius = 0.0f;
    std::vector<acoustics::Source> sources{beam};
    acoustics::Receiver listener;
    listener.headCenter = {1, 0, 0};
    listener.earRadius = 0.0625f;
    listener.earSpacing = 0.25f;
    listener.headRadius = 0.0625f;
    acoustics::Settings settings;
    settings.backend = acoustics::ExecutionBackend::Cuda;
    settings.raysPerSource = 1;
    settings.maxBounces = 1;
    settings.maxDuration = 0.025f;
    settings.maxSegmentDistance = 4.0f;
    settings.cudaCacheScene = true;
    settings.cudaReuseBuffers = true;
    settings.cudaTrimOutput = true;
    settings.cudaTraversal = acoustics::CudaTraversal::Auto;
    settings.cudaDirectTriangleLimit = 2;
    float echoDuration = 0.05f;

    const auto check = [&](bool debug) {
        acoustics::Echogram expected(echoDuration), actual(echoDuration);
        std::vector<acoustics::RayDebugSegment> expectedDebug, actualDebug;
        const acoustics::Simulator reference(bvh, materials);
        auto baseline = settings;
        baseline.cudaCacheScene = baseline.cudaReuseBuffers = baseline.cudaTrimOutput = false;
        baseline.cudaTraversal = acoustics::CudaTraversal::Bvh;
        const auto expectedStats = reference.Run(sources, listener, expected, baseline,
                                                 debug ? &expectedDebug : nullptr);
        const auto actualStats = simulator.Run(sources, listener, actual, settings, debug ? &actualDebug : nullptr);
        const auto timings = simulator.LastCudaTimings();
        Require(timings.kernelLaunches == sources.size(), "Optimized CUDA executed all sources");
        CompareStats(actualStats, expectedStats);
        CompareEnergy(SumEnergy(actual), SumEnergy(expected), 1e-5, "Optimized CUDA energy");
        for (unsigned ear = 0; ear < 2; ++ear) {
            const auto& a = ear == 0 ? actual.left : actual.right;
            const auto& b = ear == 0 ? expected.left : expected.right;
            double error = 0.0, referenceEnergy = 0.0;
            for (std::size_t i = 0; i < a.size(); ++i) {
                for (unsigned band = 0; band < OctaveBands::Count; ++band) {
                    error += std::abs(a[i][band] - b[i][band]);
                    referenceEnergy += b[i][band];
                }
            }
            Require(error <= 1e-9 + 1e-5 * referenceEnergy, "Optimized CUDA preserves time bins");
        }
        Require(actualDebug.size() == expectedDebug.size(), "Optimized CUDA debug path count");
        for (std::size_t i = 0; i < actualDebug.size(); ++i) {
            const auto& a = actualDebug[i];
            const auto& b = expectedDebug[i];
            CompareVector({a.start.x, a.start.y, a.start.z}, b.start, "Optimized CUDA debug start");
            CompareVector({a.end.x, a.end.y, a.end.z}, b.end, "Optimized CUDA debug end");
            Require(a.bounceCount == b.bounceCount, "Optimized CUDA debug bounce");
        }
        Require(timings.d2hBytes < reference.LastCudaTimings().d2hBytes, "Trimmed CUDA transfer saves bytes");
        return timings;
    };

    const auto cold = check(true);
    Require(cold.uploadedGeometry && cold.uploadedMaterials && cold.runAllocations > 0 && cold.usedDirect,
            "CUDA cold uploads and auto direct threshold");
    const auto warm = check(true);
    Require(!warm.uploadedGeometry && !warm.uploadedMaterials && warm.runAllocations == 0 &&
            warm.h2dBytes < cold.h2dBytes, "CUDA warm reuses scene and buffers");

    // Move both ends and keep the source count constant. A stale emitter or receiver changes the echo.
    sources.front().position.y = 0.25f;
    listener.headCenter.y = 0.25f;
    Require(check(true).runAllocations == 0, "Updated source and listener reuse storage");
    listener.headCenter.y = 0.9f;
    check(true); // No ear hits. Previous bins and range metadata must be reset.
    listener.headCenter.y = 0.25f;

    buildWall(1.5f); // Same triangle count and owner, different intersection distances.
    const auto rebuilt = check(true);
    Require(rebuilt.uploadedGeometry && !rebuilt.uploadedMaterials, "BVH rebuild invalidates only geometry");

    AcousticMaterialLibrary replacement;
    Require(replacement.RegisterMaterial({"Cache wall replacement", OctaveBands(0.7f), 0.0f}) == wall,
            "Material replacement fixture keeps the ID");
    materials = replacement;
    const auto rematerialized = check(true);
    Require(!rematerialized.uploadedGeometry && rematerialized.uploadedMaterials,
            "Same-count material assignment invalidates only materials");

    settings.cudaDirectTriangleLimit = 1;
    Require(!check(false).usedDirect, "Auto selects BVH above threshold");
    settings.cudaTraversal = acoustics::CudaTraversal::Direct;
    sources.push_back(beam);
    echoDuration = 0.1f;
    settings.raysPerSource = 1024;
    Require(check(false).runAllocations > 0, "Larger echo and source list grow buffers");
    for (const uint32_t block : {64u, 128u, 256u, 512u}) {
        settings.cudaBlockSize = block;
        Require(check(true).runAllocations == (block == 64 ? 1u : 0u), "CUDA block sweep reuses capacity");
    }

    sources.resize(1);
    settings.raysPerSource = 1;
    echoDuration = 0.05f;
    Require(check(false).runAllocations == 0, "Smaller run uses active extents of retained buffers");
    bvh.Clear();
    Require(check(true).uploadedGeometry, "Clearing BVH invalidates cached geometry");
    simulator.ResetCudaResources();
    const auto reset = check(false);
    Require(reset.uploadedGeometry && reset.uploadedMaterials && reset.runAllocations > 0,
            "Explicit reset restores cold resource behavior");
    sources.front().pattern = acoustics::Source::Pattern::Omni;
    settings.enableDirectSound = true;
    const auto directOnly = check(false);
    Require(directOnly.d2hBytes == sizeof(gpu::Stats) + sizeof(uint32_t) + 2 * sizeof(gpu::BinRange),
            "CPU direct sound survives an empty GPU download interval");

    settings.cudaCacheScene = false;
    const auto reuseOnly = check(false);
    Require(reuseOnly.uploadedGeometry && reuseOnly.uploadedMaterials && reuseOnly.runAllocations == 0,
            "Buffer reuse is independent of scene caching");
    settings.cudaCacheScene = true;
    settings.cudaReuseBuffers = false;
    check(false);
    const auto cacheOnly = check(false);
    Require(!cacheOnly.uploadedGeometry && !cacheOnly.uploadedMaterials && cacheOnly.runAllocations > 0,
            "Scene caching is independent of buffer reuse");

    settings.UseOptimizedCuda();
    Require(settings.cudaBlockSize == 128 && settings.cudaDirectTriangleLimit == 48 &&
            settings.cudaCacheScene && settings.cudaReuseBuffers && settings.cudaTrimOutput &&
            settings.cudaTraversal == acoustics::CudaTraversal::Auto, "Final CUDA preset");
    const auto buildThresholdScene = [&](unsigned count) {
        AcousticSceneGeometry geometry;
        for (unsigned i = 0; i < count; ++i) {
            const float y = 10.0f + static_cast<float>(i);
            geometry.AddTriangle({2, y, 0}, {2, y + 0.5f, 0}, {2, y, 1}, wall);
        }
        bvh.Build(geometry);
    };
    buildThresholdScene(48);
    Require(check(false).usedDirect, "Optimized CUDA uses direct traversal at 48 triangles");
    buildThresholdScene(49);
    Require(!check(false).usedDirect, "Optimized CUDA uses BVH traversal above 48 triangles");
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
        TestSeparatedSources();
        TestFullTrace();
        TestWalls();
        TestFrameOwnership();
        TestOptimizations();
        std::cout << "PASS: CUDA kernels executed on device 0 and matched CPU references.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: CUDA device execution and CPU comparison are required: " << error.what() << '\n';
        return 1;
    }
}
