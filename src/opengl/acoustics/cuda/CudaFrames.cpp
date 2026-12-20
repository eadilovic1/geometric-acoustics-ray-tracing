#include "CudaFrames.h"
#include "CudaTrace.h"
#include "CudaScene.h"
#include <algorithm>
#include <cstring>
#include <cmath>

namespace acoustics::cuda {
namespace {
using live::Clock;
constexpr unsigned bins=2*live::Rate, elements=2*BandCount*bins;
struct Counters { Stats stats; unsigned status[2]; };
struct Host {
    Counters counters;
    float samples[elements];
    Emitter emitter, staging[live::Capacity];
    unsigned status[2]; // traversal error, survivors
    Stats stats;
    unsigned error;
};
struct Stream {
    cudaStream_t stream{};
    cudaEvent_t marks[5]{};
    Host* host{};
    ~Stream() {
        if (stream) cudaStreamSynchronize(stream);
        for(auto mark:marks) if(mark) cudaEventDestroy(mark);
        if(host) cudaFreeHost(host);
        if(stream) cudaStreamDestroy(stream);
    }
    void init() {
        CheckCuda(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"frame stream");
        for(auto& e:marks) CheckCuda(cudaEventCreate(&e),"frame event");
        CheckCuda(cudaMallocHost(reinterpret_cast<void**>(&host),sizeof(Host)),"frame staging");
    }
    void mark(int i) { CheckCuda(cudaEventRecord(marks[i],stream),"record frame"); }
    float ms(int i,int j) {
        float result{};
        CheckCuda(cudaEventElapsedTime(&result,marks[i],marks[j]),"frame time");
        return result;
    }
};
}
struct Frames::State {
    live::Snapshot pose;
    std::shared_ptr<const BVH> tree;
    DeviceScene scene;
    DeviceBuffer<Emitter> emitters{0};
    DeviceBuffer<float> energy{0};
    DeviceBuffer<Stats> stats{0};
    DeviceBuffer<unsigned> errors{0};
    DeviceBuffer<Counters> counters{0};
    DeviceBuffer<WaveState> paths{0};
    unsigned population{}, pathCapacity{}, steps=6, initialSteps=6, drain{};
    WaveLaunch wave{};
    Stream io; // destroyed before device storage, even on a launch failure
    unsigned highWater{}, done[live::Capacity]{}, remaining{}, cursor{}, quantum=1024;
    float setup{}, sceneSpan{};
    uint64_t geometryRevision{}, materialRevision{};
    std::array<Emitter,live::Capacity> uploaded{};
    bool ready[live::Capacity]{};
    uint64_t bytes{};
};
Frames::Frames() : state(std::make_unique<State>()) {
    SelectDevice(0);
    state->io.init();
}
Frames::~Frames()=default;

void Frames::Begin(const live::Snapshot& pose,std::shared_ptr<const BVH> tree) {
    if (!pose.model || !tree || pose.settings.maxDuration!=2.f || !pose.settings.externalDirect ||
        !pose.settings.enableDirectSound || !pose.settings.raysPerSource)
        throw std::invalid_argument("Invalid live CUDA snapshot");
    auto& s=*state;
    unsigned slots=0;
    static_assert(live::Capacity==8);
    s.steps=s.initialSteps;
    s.wave={};
    s.wave.first=true;
    s.drain=0;
    s.remaining=0;
    for(unsigned i=0;i<live::Capacity;i++) {
        s.done[i]=0;
        if (!pose.emitters[i].id) continue;
        for(unsigned j=0;j<i;j++) if(pose.emitters[j].id==pose.emitters[i].id)
            throw std::invalid_argument("Duplicate live CUDA source");
        slots=i+1;
        s.wave.slots[s.remaining]=i;
        s.wave.seeds[s.remaining]=pose.settings.randomSeed^((pose.emitters[i].id-1)*0x9e3779b9u);
        ++s.remaining;
    }
    if (!slots) throw std::invalid_argument("No CUDA sources");
    // Hold both owners until Update has compared addresses and content revisions.
    CudaTraceTimings upload{};
    const bool cold=s.tree!=tree || pose.model!=s.pose.model ||
        tree->Revision()!=s.geometryRevision || pose.model->materials.Revision()!=s.materialRevision;
    if (cold) CheckCuda(cudaEventRecord(s.io.marks[0],nullptr),"begin setup");
    s.scene.Update(*tree,pose.model->materials,&upload);
    if (cold) {
        CheckCuda(cudaEventRecord(s.io.marks[1],nullptr),"end setup");
        CheckCuda(cudaEventSynchronize(s.io.marks[1]),"finish setup");
        s.sceneSpan=s.io.ms(0,1);
        s.geometryRevision=tree->Revision();
        s.materialRevision=pose.model->materials.Revision();
    } else s.sceneSpan=0;
    s.tree=std::move(tree);
    s.pose=pose;
    s.setup=float(upload.h2dMs);
    s.energy.Resize(size_t(slots)*elements);
    if (s.emitters.Resize(slots)) std::fill_n(s.ready,live::Capacity,false);
    s.stats.Resize(slots);
    if (!pose.legacyWave && !pose.whole) s.counters.Resize(1);
    s.errors.Resize(std::max(2u,slots));
    if (pose.settings.raysPerSource>UINT32_MAX/s.remaining)
        throw std::length_error("Wave population exceeds index range");
    s.population=s.remaining*pose.settings.raysPerSource;
    auto scene=s.scene.View();
    auto g=scene.geometry;
    s.highWater=std::max(s.highWater,slots);
    s.bytes=uint64_t(g.nodeCount)*sizeof(Node)+uint64_t(g.triangleCount)*(sizeof(Triangle)+sizeof(Surface))
        +(scene.materialCount+1)*sizeof(Material)+s.highWater*(sizeof(Emitter)+sizeof(Stats)+elements*sizeof(float))
        +std::max(2u,s.highWater)*sizeof(unsigned);
}

FrameCost Frames::Wave(std::array<std::unique_ptr<Echogram>,live::Capacity>& output) {
    auto& s=*state;
    if (!s.remaining) throw std::logic_error("Wave already finished");
    auto& io=s.io;
    auto& h=*io.host;
    const auto stream=io.stream;
    auto& w=s.wave;
    const auto& cfg=s.pose.settings;
    FrameCost cost{};
    if (w.first) {
        if (s.paths.Resize(s.population)) s.pathCapacity=s.population;
        w.count=s.population;
        w.states=s.paths.Data();
        w.survivors=s.errors.Data()+1;
        w.stream=stream;
        w.blockSize=cfg.cudaBlockSize;
        for (unsigned j=0;j<s.remaining;j++) {
            const unsigned i=w.slots[j];
            if (!output[i] || output[i]->BinCount()!=bins) output[i]=std::make_unique<Echogram>(2.f);
            h.staging[i]=PackEmitter(s.pose.emitters[i].emitter,cfg,0);
        }
    }
    cost.bytes=s.bytes+sizeof(WaveState)*s.pathCapacity;
    cost.setup=s.setup;
    s.setup=0;
    cost.scene=s.sceneSpan;
    s.sceneSpan=0;
    cost.downloaded=!w.count;
    cost.slot=cost.downloaded?w.slots[s.drain]:InvalidIndex;
    w.steps=s.steps;
    const auto scene=s.scene.View();
    UploadView view{scene,s.emitters.Data(),unsigned(s.emitters.Size()),PackListener(s.pose.listener,cfg),
        PackParameters(cfg,*output[w.slots[0]]),
        {s.energy.Data(),s.stats.Data(),nullptr,0,s.errors.Data(),nullptr}};
    const bool direct=cfg.cudaTraversal==CudaTraversal::Direct ||
        (cfg.cudaTraversal==CudaTraversal::Auto && scene.geometry.triangleCount<=cfg.cudaDirectTriangleLimit);
    const bool packed=!s.pose.legacyWave && !s.pose.whole;
    if (packed) {
        cost.bytes+=sizeof(Counters);
        view.output.stats=&s.counters.Data()->stats;
        view.output.traversalError=s.counters.Data()->status;
        w.survivors=view.output.traversalError+1;
    }
    const auto start=Clock::now();
    io.mark(0);
    if (w.first) for (unsigned j=0;j<s.remaining;j++) {
        const auto i=w.slots[j];
        if (s.ready[i] && !std::memcmp(&s.uploaded[i],&h.staging[i],sizeof(Emitter))) continue;
        CheckCuda(cudaMemcpyAsync(s.emitters.Data()+i,&h.staging[i],sizeof(Emitter),
                                  cudaMemcpyHostToDevice,stream),"wave emitter");
        cost.uploaded+=sizeof(Emitter);
        s.uploaded[i]=h.staging[i];
        s.ready[i]=true;
    }
    io.mark(1);
    if (w.first) cost.cleared=s.remaining*sizeof(h.samples);
    // Dense slots occupy one continuous range. Never clear inactive holes.
    if (w.first && packed && w.slots[s.remaining-1]+1==s.remaining)
        CheckCuda(cudaMemsetAsync(s.energy.Data(),0,cost.cleared,stream),"wave clear dense");
    else if (w.first) for (unsigned j=0;j<s.remaining;j++)
        CheckCuda(cudaMemsetAsync(s.energy.Data()+size_t(w.slots[j])*elements,0,sizeof(h.samples),stream),"wave clear");
    if (w.count && packed)
        CheckCuda(cudaMemsetAsync(s.counters.Data(),0,sizeof(Counters),stream),"wave metadata");
    else if (w.count) {
        CheckCuda(cudaMemsetAsync(s.stats.Data(),0,sizeof(Stats),stream),"wave stats");
        CheckCuda(cudaMemsetAsync(s.errors.Data(),0,sizeof(h.status),stream),"wave status");
    }
    io.mark(2);
    if (w.count) LaunchWave(view,w,direct,s.scene.Depth());
    io.mark(3);
    if (cost.downloaded) {
        CheckCuda(cudaMemcpyAsync(h.samples,s.energy.Data()+size_t(cost.slot)*elements,
                                  sizeof(h.samples),cudaMemcpyDeviceToHost,stream),"wave bins");
    } else if (packed) {
        CheckCuda(cudaMemcpyAsync(&h.counters,s.counters.Data(),sizeof(Counters),cudaMemcpyDeviceToHost,stream),"wave metadata");
    } else {
        CheckCuda(cudaMemcpyAsync(h.status,s.errors.Data(),sizeof(h.status),cudaMemcpyDeviceToHost,stream),"wave status");
        CheckCuda(cudaMemcpyAsync(&h.stats,s.stats.Data(),sizeof(Stats),cudaMemcpyDeviceToHost,stream),"wave counters");
    }
    io.mark(4);
    cost.submit=std::chrono::duration<float,std::milli>(Clock::now()-start).count();
    CheckCuda(cudaEventSynchronize(io.marks[4]),"finish wave");
    cost.h2d=io.ms(0,1);
    cost.reset=io.ms(1,2);
    cost.kernel=io.ms(2,3);
    cost.d2h=io.ms(3,4);
    cost.gpu=io.ms(0,4)+cost.scene;
    cost.budgetMiss=cost.gpu>1.f;
    if (cost.downloaded) {
        auto& echo=*output[cost.slot];
        for (unsigned e=0;e<2;e++) {
            auto& channel=e ? echo.right : echo.left;
            for (unsigned b=0;b<BandCount;b++) for(unsigned t=0;t<bins;t++)
                channel[t][b]=h.samples[(e*BandCount+b)*bins+t];
        }
        ++s.drain;
        cost.complete=(--s.remaining==0);
    } else {
        if (packed) {
            h.stats=h.counters.stats;
            std::copy_n(h.counters.status,2,h.status);
        }
        if (h.status[0] || h.stats.emitted!=(w.first?w.count:0))
            throw std::runtime_error("Wave traversal overflow or lost rays");
        cost.rays=unsigned(h.stats.emitted);
        cost.steps=w.steps;
        cost.transmissions=h.stats.transmissions;
        cost.segments=h.stats.segments;
        cost.hits=h.stats.surfaceHits;
        cost.alive=h.status[1];
        // Do not train the next pose on the sparse tail of this one.
        const float target=std::clamp(s.pose.targetUs,600u,750u)*.001f*w.steps/std::max(.01f,io.ms(0,4));
        s.steps=std::clamp(unsigned(target+.5f),std::max(1u,w.steps/2),std::min(16u,w.steps+2));
        if (w.first) s.initialSteps=s.steps;
        w.first=false;
        if (!cost.alive) w.count=0;
    }
    cost.next=s.steps;
    return cost;
}

FrameCost Frames::Step(std::array<std::unique_ptr<Echogram>,live::Capacity>& output,bool adaptive) {
    auto& s=*state;
    if (!s.remaining) throw std::logic_error("CUDA accumulation already finished");
    auto& pose=s.pose;
    const auto& cfg=pose.settings;
    unsigned i;
    do { i=s.cursor++%live::Capacity; }
    while (!pose.emitters[i].id || s.done[i]==cfg.raysPerSource);
    FrameCost cost{};
    cost.slot=i;
    cost.offset=s.done[i];
    cost.rays=std::min(adaptive?s.quantum:cfg.raysPerSource,cfg.raysPerSource-cost.offset);
    cost.downloaded=cost.offset+cost.rays==cfg.raysPerSource;
    cost.bytes=s.bytes+sizeof(WaveState)*s.pathCapacity;
    cost.setup=s.setup;
    s.setup=0;
    auto& echo=output[i];
    if (!echo || echo->BinCount()!=bins) echo=std::make_unique<Echogram>(2.f);
    const auto& item=pose.emitters[i];
    auto& io=s.io;
    auto& h=*io.host;
    auto stream=io.stream;
    auto* energy=s.energy.Data()+size_t(i)*elements;
    auto* emitter=s.emitters.Data()+i;
    auto* stats=s.stats.Data()+i;
    auto* error=s.errors.Data()+i;
    auto scene=s.scene.View();
    auto params=PackParameters(cfg,*echo);
    params.randomSeed^=(item.id-1)*0x9e3779b9u;
    UploadView view{scene,emitter,1,PackListener(pose.listener,cfg),params,
                    {energy,stats,nullptr,0,error,nullptr}};
    const auto start=Clock::now();
    io.mark(0);
    if (!cost.offset) {
        h.emitter=PackEmitter(item.emitter,cfg,0);
        static_assert(sizeof(Emitter)==76); // all fields are 32-bit, no padding
        if (!s.ready[i] || std::memcmp(&s.uploaded[i],&h.emitter,sizeof(Emitter))) {
            CheckCuda(cudaMemcpyAsync(emitter,&h.emitter,sizeof(Emitter),cudaMemcpyHostToDevice,stream),"frame emitter");
            s.uploaded[i]=h.emitter;
            s.ready[i]=true;
        }
    }
    io.mark(1);
    if (!cost.offset) {
        CheckCuda(cudaMemsetAsync(energy,0,sizeof(h.samples),stream),"frame clear");
        CheckCuda(cudaMemsetAsync(stats,0,sizeof(Stats),stream),"frame stats");
        CheckCuda(cudaMemsetAsync(error,0,sizeof(unsigned),stream),"frame errors");
    }
    io.mark(2);
    const bool direct=cfg.cudaTraversal==CudaTraversal::Direct ||
        (cfg.cudaTraversal==CudaTraversal::Auto && scene.geometry.triangleCount<=cfg.cudaDirectTriangleLimit);
    LaunchTrace(view,{0,cfg.cudaBlockSize,0,cfg.raysPerSource,0,0,direct,cost.offset,cost.rays,stream});
    io.mark(3);
    if (cost.downloaded) {
        CheckCuda(cudaMemcpyAsync(h.samples,energy,sizeof(h.samples),cudaMemcpyDeviceToHost,stream),"frame bins");
        CheckCuda(cudaMemcpyAsync(&h.stats,stats,sizeof(Stats),cudaMemcpyDeviceToHost,stream),"frame stats");
        CheckCuda(cudaMemcpyAsync(&h.error,error,sizeof(unsigned),cudaMemcpyDeviceToHost,stream),"frame errors");
    }
    io.mark(4);
    cost.submit=std::chrono::duration<float,std::milli>(Clock::now()-start).count();
    // Wait only on our private event, never on the render thread or audio callback.
    CheckCuda(cudaEventSynchronize(io.marks[4]),"finish acoustic frame");
    cost.h2d=io.ms(0,1);
    cost.reset=io.ms(1,2);
    cost.kernel=io.ms(2,3);
    cost.d2h=io.ms(3,4);
    // Cold scene upload is a separate default-stream span. Charge it once,
    // including CPU gaps inside the interval, instead of hiding it in warm data.
    cost.scene=s.sceneSpan;
    s.sceneSpan=0;
    cost.gpu=io.ms(0,4)+cost.scene;
    cost.budgetMiss=cost.gpu>1.f;
    s.done[i]+=cost.rays;
    if (cost.downloaded) {
        if (h.error || h.stats.emitted!=cfg.raysPerSource)
            throw std::runtime_error("CUDA traversal overflow or lost rays");
        cost.transmissions=h.stats.transmissions;
        cost.segments=h.stats.segments;
        cost.hits=h.stats.surfaceHits;
        for (unsigned e=0;e<2;e++) {
            auto& channel=e ? echo->right : echo->left;
            for (unsigned b=0;b<BandCount;b++) for(unsigned t=0;t<bins;t++)
                channel[t][b]=h.samples[(e*BandCount+b)*bins+t];
        }
        --s.remaining;
    }
    // Account for fixed copy costs. A short final slice must not collapse the next quantum.
    if (adaptive && (cost.rays==s.quantum || cost.gpu>.75f || !cost.offset)) {
        const float target=cost.rays*std::max(.03f,.75f-cost.h2d-cost.reset-cost.d2h)/std::max(.001f,cost.kernel);
        const auto bounded=std::clamp(target,s.quantum*.5f,s.quantum*2.f);
        s.quantum=std::clamp(unsigned(bounded/128)*128u,128u,8192u);
    }
    cost.next=s.quantum;
    cost.complete=!s.remaining;
    return cost;
}
}
