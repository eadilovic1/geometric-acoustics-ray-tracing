#include "CudaTrace.h"

#include "CudaBuffer.h"
#include "CudaPrimitives.cuh"

namespace acoustics::cuda {
namespace {

constexpr float Pi = 3.14159265358979323846f;

__device__ void Basis(Vec3 normal, Vec3& tangent, Vec3& bitangent) {
    const Vec3 helper = fabsf(normal.z) < 0.999f ? Vec3{0, 0, 1} : Vec3{1, 0, 0};
    tangent = UnitOr(Cross(normal, helper), {0, 1, 0});
    bitangent = Cross(normal, tangent);
}

__device__ Vec3 LocalDirection(Vec3 axis, float x, float y, float z) {
    Vec3 tangent, bitangent;
    Basis(axis, tangent, bitangent);
    return Add(Add(Scale(tangent, x), Scale(bitangent, y)), Scale(axis, z));
}

__device__ float FibonacciAngle(uint32_t rayIndex) {
    constexpr double goldenRatio = 1.6180339887498948482045868343656;
    constexpr double twoPi = 6.283185307179586476925286766559;
    const double turns = static_cast<double>(rayIndex) * goldenRatio;
    return static_cast<float>((turns - floor(turns)) * twoPi);
}

__device__ Ray Emit(const Emitter& source, uint32_t index, uint32_t count, RayRng& rng, Bands& energy) {
    Ray ray{source.position, {}};
    const float fraction = (static_cast<float>(index) + 0.5f) / static_cast<float>(count);
    if (source.pattern == Pattern::Omni) {
        const float z = 1.0f - 2.0f * fraction;
        const float radius = sqrtf(fmaxf(0.0f, 1.0f - z * z));
        const float phi = FibonacciAngle(index);
        ray.direction = {radius * cosf(phi), radius * sinf(phi), z};
    } else {
        const Vec3 axis = UnitOr(source.direction, {0, -1, 0});
        if (source.pattern == Pattern::Parallel) {
            const float radius = source.apertureRadius * sqrtf(fraction);
            const float phi = FibonacciAngle(index);
            Vec3 tangent, bitangent;
            Basis(axis, tangent, bitangent);
            ray.origin = Add(Add(ray.origin, Scale(tangent, radius * cosf(phi))),
                             Scale(bitangent, radius * sinf(phi)));
            ray.direction = axis;
        } else {
            const float outerDegrees = fminf(180.0f, fmaxf(0.1f, source.outerAngleDeg));
            const float outer = outerDegrees * (Pi / 180.0f);
            const float inner = fminf(outerDegrees, fmaxf(0.0f, source.innerAngleDeg)) * (Pi / 180.0f);
            const float cosine = cosf(outer);
            const float z = cosine + (1.0f - cosine) * rng.NextFloat();
            const float radius = sqrtf(fmaxf(0.0f, 1.0f - z * z));
            const float phi = (2.0f * Pi) * rng.NextFloat();
            ray.direction = UnitOr(LocalDirection(axis, radius * cosf(phi), radius * sinf(phi), z), {0, 0, -1});
            const float theta = acosf(fminf(1.0f, fmaxf(-1.0f, z)));
            float falloff = 0.0f;
            if (theta <= inner) {
                falloff = 1.0f;
            } else if (theta < outer && outer > inner) {
                falloff = 0.5f * (1.0f + cosf(Pi * ((theta - inner) / (outer - inner))));
            }
            energy = ScaleBands(energy, falloff);
        }
    }
    ray.direction = UnitOr(ray.direction, {0, 0, -1});
    return ray;
}

__device__ void DepositBin(float* bins, uint32_t binCount, unsigned ear, uint32_t bin,
                           const Bands& energy, float weight) {
    for (unsigned band = 0; band < BandCount; ++band) {
        const auto offset = static_cast<uint64_t>(ear * BandCount + band) * binCount + bin;
        atomicAdd(bins + offset, energy.values[band] * weight);
    }
}

__device__ void ExtendRange(BinRange& range, uint32_t begin, uint32_t end) {
    atomicMin(&range.begin, begin);
    atomicMax(&range.end, end);
}

template <bool Trim>
__device__ void DepositChord(UploadView view, unsigned ear, float start, float end, const Bands& energy) {
    const auto& cfg = view.parameters;
    if (!isfinite(start) || !isfinite(end) || end <= start || start < 0.0f || cfg.binCount == 0) return;

    const float duration = end - start;
    const float first = floorf(start * cfg.sampleRate);
    if (static_cast<double>(first) >= cfg.binCount) return;
    const float last = floorf(end * cfg.sampleRate);
    if (duration <= 1e-9f || first == last) {
        const float arrival = duration <= 1e-9f ? ((start + end) * 0.5f) * cfg.sampleRate : first;
        if (static_cast<double>(arrival) < cfg.binCount) {
            const auto bin = static_cast<uint32_t>(arrival);
            DepositBin(view.output.energy, cfg.binCount, ear, bin, energy, 1.0f);
            if constexpr (Trim) ExtendRange(view.output.ranges[ear], bin, bin + 1);
        }
        return;
    }

    const uint32_t stop = static_cast<double>(last) >= cfg.binCount
        ? cfg.binCount - 1 : static_cast<uint32_t>(last);
    if constexpr (Trim) ExtendRange(view.output.ranges[ear], static_cast<uint32_t>(first), stop + 1);
    const float invSampleRate = 1.0f / cfg.sampleRate;
    const float invDuration = 1.0f / duration;
    for (uint32_t bin = static_cast<uint32_t>(first); bin <= stop; ++bin) {
        const float overlapStart = fmaxf(start, static_cast<float>(bin) * invSampleRate);
        const float overlapEnd = fminf(end, static_cast<float>(bin + 1) * invSampleRate);
        if (overlapEnd > overlapStart) {
            DepositBin(view.output.energy, cfg.binCount, ear, bin, energy, (overlapEnd - overlapStart) * invDuration);
        }
    }
}

template <bool Trim>
__device__ void Receive(UploadView view, Ray ray, float segment, float traveled, const Bands& energy, Stats& stats) {
    Chord ears[2]{};
    const auto mask = IntersectEars(ray, view.listener, 0.0f, segment, ears);
    for (unsigned ear = 0; ear < 2; ++ear) {
        if ((mask & (1u << ear)) == 0) continue;
        const auto chord = ears[ear];
        const float length = chord.farT - chord.nearT;
        if (length <= 1e-7f) continue;

        ++stats.earHits;
        if (ear == 0) ++stats.leftEarHits;
        else ++stats.rightEarHits;

        Bands received = Attenuate(energy, view.parameters.airAbsorption, (chord.nearT + chord.farT) * 0.5f);
        Chord head;
        if (view.listener.headShadow &&
            IntersectSphere(ray, view.listener.headCenter, view.listener.headRadius, 0.0f, segment, head) &&
            head.nearT + 1e-4f < chord.nearT) {
            ++stats.headOcclusions;
            received = MultiplyBands(received, view.listener.headTransmission);
        }

        const float speed = view.parameters.speedOfSound;
        DepositChord<Trim>(view, ear, (traveled + chord.nearT) / speed, (traveled + chord.farT) / speed,
                     ScaleBands(received, length / view.listener.depositDenominator));
    }
}

__device__ void AddCounter(unsigned long long& counter, unsigned long long amount) {
    if (amount != 0) atomicAdd(&counter, amount);
}

__device__ void AddStats(Stats& dst, const Stats& src) {
    AddCounter(dst.transmissions, src.transmissions);
    AddCounter(dst.emitted, src.emitted);
    AddCounter(dst.segments, src.segments);
    AddCounter(dst.surfaceHits, src.surfaceHits);
    AddCounter(dst.earHits, src.earHits);
    AddCounter(dst.leftEarHits, src.leftEarHits);
    AddCounter(dst.rightEarHits, src.rightEarHits);
    AddCounter(dst.headOcclusions, src.headOcclusions);
    AddCounter(dst.escaped, src.escaped);
    AddCounter(dst.russianRouletteKills, src.russianRouletteKills);
}

// Rare equal-distance hits use the reference walk to retain its leaf ordering.
__device__ __noinline__ ClosestHit ResolveDirectTie(GeometryView geometry, Ray ray, float tMin, float tMax) {
    return IntersectClosest(geometry, ray, tMin, tMax);
}

__device__ ClosestHit IntersectDirect(GeometryView geometry, Ray ray, float tMin, float tMax) {
    ClosestHit hit{TraversalStatus::Miss, InvalidIndex, 0, {tMax, 0, 0}, {}};
    bool tie = false;
    for (uint32_t index = 0; index < geometry.triangleCount; ++index) {
        TriangleHit candidate;
        if (IntersectTriangle(ray, geometry.triangles[index], tMin, hit.triangle.t, candidate)) {
            tie = hit.triangleIndex != InvalidIndex && candidate.t == hit.triangle.t;
            hit.triangle = candidate;
            hit.triangleIndex = index;
        }
    }
    if (tie) return ResolveDirectTie(geometry, ray, tMin, tMax);
    if (hit.triangleIndex != InvalidIndex) {
        const Surface& surface = geometry.surfaces[hit.triangleIndex];
        hit.status = TraversalStatus::Hit;
        hit.materialId = surface.materialId;
        hit.normal = Dot(ray.direction, surface.normal) < 0.0f ? surface.normal : Scale(surface.normal, -1.0f);
    }
    return hit;
}

// Shared path integrator. A transmission exit costs a segment but no bounce.
// A true return means the ray needs another dispatch.
template<bool Capture, bool Direct, bool Trim, unsigned StackSize=TraversalStackCapacity>
__device__ bool Advance(UploadView view, const Emitter& source, uint32_t rayIndex,
                        Ray& ray, Bands& energy, RayRng& rng, float& traveled,
                        uint32_t& wall, uint32_t& bounce, Stats& stats,
                        DebugSegment* path, unsigned steps) {
    const auto& cfg=view.parameters;
    // Each transmission can add one exit segment without consuming a bounce.
    for (uint32_t segmentIndex=0;segmentIndex<steps; ++segmentIndex) {
        const float remaining = cfg.maxPathLength - traveled;
        if (remaining <= 0.0f) return false;

        const float limit = fminf(remaining, cfg.maxSegmentDistance);
        const auto hit = Direct ? IntersectDirect(view.scene.geometry, ray, cfg.rayOffset, limit)
                                : IntersectClosest<StackSize>(view.scene.geometry, ray, cfg.rayOffset, limit);
        if (hit.status == TraversalStatus::StackOverflow) {
            atomicExch(view.output.traversalError, 1u);
            return false;
        }
        const bool hasHit = hit.status == TraversalStatus::Hit;
        const float segment = hasHit ? hit.triangle.t : limit;
        const Vec3 end = Add(ray.origin, Scale(ray.direction, segment));
        if constexpr (Capture) {
            if (path != nullptr) path[segmentIndex] = {ray.origin, end, source.sourceIndex, rayIndex, bounce, 1u};
        }
        ++stats.segments;
        const bool separated=cfg.enableDirectSound && (source.pattern==Pattern::Omni ||
            (cfg.externalDirect && source.pattern==Pattern::Cone));
        if (wall==InvalidIndex && (!separated || bounce!=0)) {
            Receive<Trim>(view, ray, segment, traveled, energy, stats);
        }

        if (!hasHit) {
            ++stats.escaped;
            return false;
        }
        traveled += segment;
        if (wall!=InvalidIndex) {
            energy=Attenuate(energy,view.scene.materials[wall].attenuation,segment);
            ray.origin=Add(end,Scale(ray.direction,cfg.rayOffset));
            wall=InvalidIndex;
            continue;
        }
        ++stats.surfaceHits;
        if (bounce == cfg.maxBounces) return false;

        ++bounce;
        const uint32_t materialIndex = hit.materialId < view.scene.materialCount
            ? hit.materialId : view.scene.materialCount;
        const Material& material = view.scene.materials[materialIndex];
        energy=Attenuate(energy,cfg.airAbsorption,segment);
        const Vec3 normal = UnitOr(Dot(hit.normal, ray.direction) < 0.0f ? hit.normal : Scale(hit.normal, -1.0f),
                                   {0, 1, 0});
        const bool diffuse = rng.NextFloat() < material.scattering;
        const float xi1 = rng.NextFloat();
        const float xi2 = rng.NextFloat();
        const float roulette = rng.NextFloat();
        const float p=cfg.transmission ? material.probability : 0.f;
        const bool transmit=rng.NextFloat()<p;
        if (transmit) {
            ++stats.transmissions;
            energy=MultiplyBands(energy,ScaleBands(material.transmission,1.f/p));
        } else {
            energy=MultiplyBands(energy,ScaleBands(material.reflection,1.f/(1.f-p)));
        }

        if (MaxBand(energy) < source.energyCutoff) {
            if (roulette < cfg.rouletteProbability) {
                ++stats.russianRouletteKills;
                return false;
            }
            energy = ScaleBands(energy, 1.0f / (1.0f - cfg.rouletteProbability));
        }

        if (transmit) {
            wall=materialIndex;
            ray.origin=Add(end,Scale(ray.direction,cfg.rayOffset));
            continue;
        }
        Vec3 next = Reflect(ray.direction, normal);
        if (diffuse) {
            const float r = sqrtf(xi1);
            const float phi = (2.0f * Pi) * xi2;
            next = UnitOr(LocalDirection(normal, r * cosf(phi), r * sinf(phi),
                                         sqrtf(fmaxf(0.0f, 1.0f - xi1))), {0, 0, -1});
        }
        ray.origin = Add(end, Scale(normal, cfg.rayOffset));
        ray.direction = UnitOr(next, {0, 0, -1});
    }
    return true;
}

template<bool Direct,unsigned StackSize>
__global__ void WaveKernel(UploadView view, WaveLaunch launch) {
    const unsigned index=blockIdx.x*blockDim.x+threadIdx.x;
    if (index>=launch.count) return;
    auto& saved=launch.states[index];
    if (!launch.first && saved.bounce==InvalidIndex) return;
    const unsigned n=view.parameters.raysPerSource;
    const unsigned group=index/n, local=index-group*n;
    const auto slot=launch.slots[group];
    const auto& source=view.emitters[slot];
    view.output.energy+=slot*2*BandCount*view.parameters.binCount;
    WaveState w;
    RayRng rng;
    if (launch.first) {
        rng=RayRng::Seed(launch.seeds[group],source.sourceIndex,local);
        w.energy=source.initialEnergy;
        w.ray=Emit(source,local,n,rng,w.energy);
        w.traveled=0;
        w.wall=InvalidIndex;
        w.bounce=0;
    } else {
        w=saved;
        rng.state=w.rng;
    }
    Stats stats{};
    const bool alive=Advance<false,Direct,false,StackSize>(view,source,local,w.ray,w.energy,
        rng,w.traveled,w.wall,w.bounce,stats,nullptr,launch.steps);
    if (alive) {
        w.rng=rng.state;
        saved=w;
    } else saved.bounce=InvalidIndex;
    // Per-step counters only. No global atomics for unused offline diagnostics.
    auto& totals=*view.output.stats;
    AddCounter(totals.emitted,launch.first);
    AddCounter(totals.segments,stats.segments);
    AddCounter(totals.transmissions,stats.transmissions);
    AddCounter(totals.surfaceHits,stats.surfaceHits);
    if (alive) atomicAdd(launch.survivors,1u);
}

template <bool Capture, bool Direct, bool Trim>
__global__ void TraceKernel(UploadView view, TraceLaunch launch) {
    const uint64_t thread = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto& cfg = view.parameters;
    if (thread >= launch.count) return;
    const auto rayIndex = launch.offset+static_cast<uint32_t>(thread);
    const Emitter& source = view.emitters[launch.sourceIndex];
    auto rng = RayRng::Seed(cfg.randomSeed, source.sourceIndex, rayIndex);
    Bands energy = source.initialEnergy;
    Ray ray = Emit(source, rayIndex, cfg.raysPerSource, rng, energy);

    DebugSegment* path = nullptr;
    if constexpr (Capture) {
        // Same evenly spaced global ray indices as the scalar Simulator.
        const uint64_t global = launch.firstActiveRay + rayIndex;
        const uint64_t slot = (global * launch.debugPaths + launch.totalActiveRays - 1) / launch.totalActiveRays;
        if (slot < launch.debugPaths && slot * launch.totalActiveRays / launch.debugPaths == global) {
            path = view.output.debugSegments + slot * launch.debugStride;
        }
    }

    Stats stats{};
    stats.emitted = 1;
    float traveled = 0.0f;
    uint32_t wall=InvalidIndex, bounce=0;
    Advance<Capture,Direct,Trim>(view,source,rayIndex,ray,energy,rng,traveled,
                                  wall,bounce,stats,path,UINT32_MAX);
    AddStats(*view.output.stats, stats);
}

template <bool Capture, bool Direct>
void LaunchWithOutput(UploadView view, TraceLaunch launch, unsigned blocks) {
    if (view.output.ranges) {
        TraceKernel<Capture, Direct, true><<<blocks, launch.blockSize, 0, launch.stream>>>(view, launch);
    } else {
        TraceKernel<Capture, Direct, false><<<blocks, launch.blockSize, 0, launch.stream>>>(view, launch);
    }
}

template <bool Capture>
void LaunchWithTraversal(UploadView view, TraceLaunch launch, unsigned blocks) {
    if (launch.direct) LaunchWithOutput<Capture, true>(view, launch, blocks);
    else LaunchWithOutput<Capture, false>(view, launch, blocks);
}

} // namespace

void LaunchWave(UploadView view, WaveLaunch launch, bool direct, unsigned depth) {
    if (!launch.blockSize || !launch.steps || !launch.count) throw std::invalid_argument("Invalid wave");
    const unsigned blocks=1+(launch.count-1)/launch.blockSize;
    if (direct) {
        WaveKernel<true,64><<<blocks, launch.blockSize, 0, launch.stream>>>(view,launch);
    } else if (depth<=30) {
        WaveKernel<false,32><<<blocks, launch.blockSize, 0, launch.stream>>>(view,launch);
    } else {
        WaveKernel<false,64><<<blocks, launch.blockSize, 0, launch.stream>>>(view,launch);
    }
    CheckCuda(cudaGetLastError(),"CUDA wave launch");
}

void LaunchTrace(UploadView view, TraceLaunch launch) {
    if (!launch.count) launch.count=view.parameters.raysPerSource;
    if (!launch.blockSize || uint64_t(launch.offset)+launch.count>view.parameters.raysPerSource)
        throw std::invalid_argument("CUDA ray slice out of range");
    const auto blocks = static_cast<unsigned>((static_cast<uint64_t>(launch.count)
                                               + launch.blockSize - 1) / launch.blockSize);
    if (launch.debugPaths == 0) {
        LaunchWithTraversal<false>(view, launch, blocks);
    } else {
        LaunchWithTraversal<true>(view, launch, blocks);
    }
    CheckCuda(cudaGetLastError(), "CUDA acoustic trace kernel launch");
}

} // namespace acoustics::cuda
