#include "CudaBackend.h"

#include "CudaScene.h"
#include "CudaTrace.h"
#include "acoustics/DirectSound.h"

#include <algorithm>
#include <chrono>
#include <limits>

namespace acoustics::cuda {
namespace {

using Clock = std::chrono::steady_clock;

double MillisecondsSince(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

class Event {
public:
    Event() { CheckCuda(cudaEventCreate(&event_), "cudaEventCreate"); }
    ~Event() { (void)cudaEventDestroy(event_); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;

    void Record() const { CheckCuda(cudaEventRecord(event_, nullptr), "cudaEventRecord"); }

    double WaitElapsed(const Event& start) const {
        CheckCuda(cudaEventSynchronize(event_), "CUDA acoustic trace execution");
        float elapsed = 0.0f;
        CheckCuda(cudaEventElapsedTime(&elapsed, start.event_, event_), "cudaEventElapsedTime");
        return elapsed;
    }

private:
    cudaEvent_t event_{};
};

} // namespace

struct RunStorage {
    DeviceRun run;
    std::vector<float> bins;
    std::vector<DebugSegment> segments;
};

struct Resources {
    std::unique_ptr<DeviceScene> scene;
    std::unique_ptr<RunStorage> workspace;

    ~Resources() {
        int previous = 0;
        const bool restore = cudaGetDevice(&previous) == cudaSuccess && previous != 0 &&
            cudaSetDevice(0) == cudaSuccess;
        workspace.reset();
        scene.reset();
        if (restore) (void)cudaSetDevice(previous);
    }
};

TraceStats RunTrace(const BVH& bvh, const AcousticMaterialLibrary& materials,
                    const std::vector<Source>& sources, const Receiver& receiver, const Settings& settings,
                    Echogram& echo, std::vector<RayDebugSegment>* debug, CudaTraceTimings& timings,
                    std::shared_ptr<Resources>& resources) {
    const auto preparationStart = Clock::now();
    SelectDevice(0);
    cudaDeviceProp device{};
    CheckCuda(cudaGetDeviceProperties(&device, 0), "cudaGetDeviceProperties");
    const uint32_t block = settings.cudaBlockSize;
    if (block == 0 || block > static_cast<uint32_t>(device.maxThreadsPerBlock)) {
        throw std::invalid_argument("CUDA acoustic block size exceeds the selected device limits");
    }
    const uint64_t blocks = (static_cast<uint64_t>(settings.raysPerSource) + block - 1) / block;
    if (blocks > static_cast<uint64_t>(device.maxGridSize[0])) {
        throw std::invalid_argument("CUDA acoustic ray count exceeds the selected device grid limit");
    }
    if (sources.size() >= InvalidIndex) {
        throw std::length_error("Too many CUDA acoustic sources");
    }

    std::vector<uint32_t> active;
    for (uint32_t index = 0; index < sources.size(); ++index) {
        const auto power = sources[index].power / static_cast<float>(settings.raysPerSource);
        if (*std::max_element(power.values.begin(), power.values.begin() + BandCount) > 0.0f) {
            active.push_back(index);
        }
    }
    if (active.empty()) {
        timings.preparationMs = MillisecondsSince(preparationStart);
        return {};
    }

    const uint64_t total = static_cast<uint64_t>(active.size()) * settings.raysPerSource;
    const auto paths = debug ? static_cast<uint32_t>(std::min<uint64_t>(200, total)) : 0u;
    uint32_t stride = 0;
    if (paths != 0) {
        if (total > std::numeric_limits<uint64_t>::max() / (paths + 1u) ||
            2ull * settings.maxBounces + 1 > UINT32_MAX / paths) {
            throw std::length_error("CUDA debug path buffer exceeds supported size");
        }
        stride = 2 * settings.maxBounces + 1;
    }

    if (settings.cudaCacheScene || settings.cudaReuseBuffers) {
        if (resources.use_count() != 1) resources = std::make_shared<Resources>();
        if (settings.cudaCacheScene) {
            if (!resources->scene) resources->scene = std::make_unique<DeviceScene>();
        } else {
            resources->scene.reset();
        }
        if (settings.cudaReuseBuffers) {
            if (!resources->workspace) resources->workspace = std::make_unique<RunStorage>();
        } else {
            resources->workspace.reset();
        }
    } else {
        resources.reset();
    }

    DeviceScene localScene;
    RunStorage localWorkspace;
    auto& scene = settings.cudaCacheScene ? *resources->scene : localScene;
    auto& workspace = settings.cudaReuseBuffers ? *resources->workspace : localWorkspace;
    scene.Update(bvh, materials, &timings);
    workspace.run.Prepare(sources, receiver, settings, echo, paths * stride, &timings);
    const auto view = workspace.run.View(scene);
    auto& bins = workspace.bins;
    auto& segments = workspace.segments;
    bins.resize(static_cast<std::size_t>(view.parameters.binCount) * 2 * BandCount);
    segments.resize(view.output.debugCapacity);
    timings.usedDirect = settings.cudaTraversal == CudaTraversal::Direct ||
        (settings.cudaTraversal == CudaTraversal::Auto && bvh.GetTriangleCount() <= settings.cudaDirectTriangleLimit);
    Event start, stop;
    timings.preparationMs = std::max(0.0, MillisecondsSince(preparationStart) - timings.h2dMs);

    start.Record();
    uint64_t first = 0;
    for (const uint32_t index : active) {
        LaunchTrace(view, {index, block, first, total, paths, stride, timings.usedDirect});
        first += settings.raysPerSource;
        ++timings.kernelLaunches;
    }
    stop.Record();
    timings.kernelMs = stop.WaitElapsed(start);

    Stats stats{};
    uint32_t traversalError = 0;
    const auto downloadStart = Clock::now();
    BinRange ranges[2]{};
    workspace.run.Download(bins.data(), stats, segments.data(), traversalError, ranges, timings.d2hBytes);
    timings.d2hMs = MillisecondsSince(downloadStart);
    if (traversalError != 0) {
        throw std::runtime_error("CUDA acoustic traversal stack overflow");
    }

    if (settings.enableDirectSound && !settings.externalDirect) {
        const auto directStart = Clock::now();
        for (const uint32_t index : active) {
            DepositDirectSound(sources[index], receiver, bvh, settings, echo);
        }
        timings.directSoundMs = MillisecondsSince(directStart);
    }
    const auto conversionStart = Clock::now();
    for (unsigned ear = 0; ear < 2; ++ear) {
        auto& channel = ear == 0 ? echo.left : echo.right;
        for (unsigned band = 0; band < BandCount; ++band) {
            const auto offset = (ear * BandCount + band) * channel.size();
            for (std::size_t bin = ranges[ear].begin; bin < ranges[ear].end; ++bin) {
                channel[bin][band] += bins[offset + bin];
            }
        }
    }
    if (debug) {
        for (const auto& segment : segments) {
            if (segment.valid != 0) {
                debug->push_back({{segment.start.x, segment.start.y, segment.start.z},
                                  {segment.end.x, segment.end.y, segment.end.z}, segment.bounceCount});
            }
        }
    }

    timings.conversionMs = MillisecondsSince(conversionStart);
    return {stats.emitted, stats.segments, stats.surfaceHits, stats.earHits,
            stats.leftEarHits, stats.rightEarHits, stats.headOcclusions, stats.escaped,
            stats.russianRouletteKills, stats.transmissions};
}

} // namespace acoustics::cuda
