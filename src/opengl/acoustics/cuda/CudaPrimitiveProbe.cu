#include "CudaPrimitiveProbe.h"

#include "CudaBuffer.h"
#include "CudaPrimitives.cuh"

namespace acoustics::cuda {
namespace {

__global__ void ProbeKernel(UploadView view, const ProbeCase* cases, uint32_t count,
                            ProbeResult* results, UploadProbe* upload) {
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;

    if (index == 0) {
        for (uint32_t i = 0; i < view.emitterCount && i < 3; ++i) {
            upload->emitters[i] = view.emitters[i];
        }
        upload->listener = view.listener;
        upload->parameters = view.parameters;
        upload->fallback = view.scene.materials[view.scene.materialCount];
        upload->emitterCount = view.emitterCount;
        upload->materialCount = view.scene.materialCount;
        upload->nodeCount = view.scene.geometry.nodeCount;
        upload->debugCapacity = view.output.debugCapacity;
        upload->emitted = view.output.stats->emitted;
        view.output.stats->emitted = 13;
        if (view.parameters.binCount != 0) {
            upload->firstBin = view.output.energy[0];
            view.output.energy[0] = 2.5f;
        }
        if (view.output.debugCapacity != 0) {
            upload->debugSegment = view.output.debugSegments[0];
            view.output.debugSegments[0] = {{1, 2, 3}, {4, 5, 6}, 1, 5, 2, 1};
        }
    }

    const ProbeCase input = cases[index];
    ProbeResult out{};
    RayRng rng = RayRng::Seed(view.parameters.randomSeed, input.sourceIndex, input.rayIndex);
    out.seedState = rng.state;
    for (unsigned i = 0; i < ProbeDraws; ++i) {
        out.words[i] = rng.NextU32();
        out.uniforms[i] = rng.NextFloat();
    }

    const auto geometry = view.scene.geometry;
    if (geometry.nodeCount != 0) {
        TriangleHit single{};
        out.triangleHit = IntersectTriangle(input.ray, geometry.triangles[input.triangleIndex],
                                           input.tMin, input.tMax, single);
        out.t = single.t;
        out.u = single.u;
        out.v = single.v;
    }
    out.boxHit = IntersectAabb(input.ray.origin, InverseDirection(input.ray.direction),
                               {-1, -1, -1}, {1, 1, 1}, input.tMin, input.tMax, out.entry);

    const auto hit = IntersectClosest(geometry, input.ray, input.tMin, input.tMax);
    out.traversalStatus = hit.status;
    if (hit.status == TraversalStatus::Hit) {
        const auto materialId = hit.materialId < view.scene.materialCount
            ? hit.materialId : view.scene.materialCount;
        out.surfaceMaterial = view.scene.materials[materialId];
    }
    out.closestT = hit.triangle.t;
    out.closestU = hit.triangle.u;
    out.closestV = hit.triangle.v;
    out.closestTriangle = hit.triangleIndex;
    out.closestMaterial = hit.materialId;
    out.normal = hit.normal;

    Chord chords[2]{};
    out.earMask = IntersectEars(input.ray, view.listener, input.tMin, input.tMax, chords);
    for (unsigned ear = 0; ear < 2; ++ear) {
        out.chords[ear][0] = chords[ear].nearT;
        out.chords[ear][1] = chords[ear].farT;
    }

    const Vec3 y{0, 1, 0};
    out.reflected = Reflect(input.ray.direction, y);
    out.cross = Cross(input.ray.direction, y);
    out.normalized = UnitOr(Add(input.ray.direction, y), {0, 0, 1});
    if (view.emitterCount != 0) {
        const Material material = view.scene.materials[view.scene.materialCount];
        out.energy = ScaleBands(MultiplyBands(Attenuate(view.emitters[0].initialEnergy,
                                 view.parameters.airAbsorption, input.tMax), material.reflection), 0.5f);
        out.maxEnergy = MaxBand(out.energy);
    }
    results[index] = out;
}

} // namespace

ProbeResults RunPrimitiveProbe(UploadView view, const std::vector<ProbeCase>& cases) {
    if (cases.empty() || cases.size() > UINT32_MAX - 63u) {
        throw std::invalid_argument("Invalid CUDA probe case count");
    }
    const auto count = static_cast<uint32_t>(cases.size());
    DeviceBuffer<ProbeCase> inputs(count);
    DeviceBuffer<ProbeResult> outputs(count);
    DeviceBuffer<UploadProbe> upload(1);
    inputs.Upload(cases.data());
    upload.Clear();

    constexpr uint32_t threads = 64;
    ProbeKernel<<<(count + threads - 1) / threads, threads>>>(view, inputs.Data(), count, outputs.Data(),
                                                            upload.Data());
    CheckCuda(cudaGetLastError(), "ProbeKernel launch");
    CheckCuda(cudaDeviceSynchronize(), "ProbeKernel execution");

    ProbeResults result{std::vector<ProbeResult>(count), {}};
    outputs.Download(result.rays.data());
    upload.Download(&result.upload);
    return result;
}

} // namespace acoustics::cuda
