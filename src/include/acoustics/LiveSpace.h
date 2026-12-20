#pragma once
#include "acoustics/LiveAudio.h"
#include "acoustics/SourceResponses.h"
#include <chrono>
#include <vector>

namespace acoustics::live {
using Clock = std::chrono::steady_clock;

bool CudaAvailable() noexcept;

struct Model {
    AcousticSceneGeometry geometry;
    AcousticMaterialLibrary materials;
};
struct GpuSample {
    uint64_t revision;
    float total,kernel,h2d,reset,d2h,submit,scene;
    unsigned uploaded,cleared;
};
inline constexpr unsigned MaxDelaySize = 131072;

struct Snapshot {
    unsigned liveBlock=64, targetUs=750;
    bool whole=false, legacyWave=false;
    // Optional preallocated trace. Only the worker writes, read after Space joins.
    std::shared_ptr<std::vector<GpuSample>> samples;
    std::shared_ptr<const Model> model;
    Receiver listener;
    std::array<IdentifiedSource,Capacity> emitters{};
    Settings settings;
    unsigned hz=8, fadeMs=35, directDelaySize=16384;
    uint64_t revision=0;
    Clock::time_point captured=Clock::now();
};
struct Ear {
    float delay=0;
    float gain[7]{};
};
struct Direct {
    SourceId id{};
    Ear ears[2];
};
Direct ComputeDirect(const IdentifiedSource& source, const Receiver& receiver,
                     const BVH& bvh, const Settings& cfg, Echogram& scratch,
                     unsigned maxDelaySamples = MaxDelaySize);

class Space final : public Effect {
    struct State;
    std::unique_ptr<State> state_;
public:
    struct Diagnostics {
        std::atomic<int64_t> lastUpdateMs{};
        std::atomic<unsigned> gpuRays{}, gpuMisses{}, gpuFrames{}, discarded{};
        std::atomic<uint64_t> gpuFrame{}, gpuBytes{};
        std::atomic<float> gpuMs{}, kernelMs{}, uploadMs{}, downloadMs{}, setupMs{};
        std::atomic<unsigned> directUs{}, rebuilds{}, updates{}, directUpdates{}, traceUs{}, synthUs{}, error{};
        std::atomic<unsigned> ageMs[Capacity]{}, levels[Capacity][2]{};
        std::atomic<uint64_t> activeRevision[Capacity]{}, transmissions{};
    } info;
    explicit Space(unsigned block=MaxBlock);
    ~Space();
    void Submit(Snapshot snapshot);
    void Process(unsigned slot,SourceId id,const float* input,float* stereo,
                 unsigned frames,bool reset) noexcept override;
};
}
