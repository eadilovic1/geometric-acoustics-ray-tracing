#include "acoustics/LiveSpace.h"
#include "acoustics/DirectSound.h"
#include "acoustics/BandpassFilter.h"
#include "acoustics/StreamingFFT.h"
#if defined(ACOUSTICS_HAS_CUDA)
#include "cuda/CudaFrames.h"
#include <cuda_runtime_api.h>
#endif
#include <algorithm>
#include <cmath>
#include <mutex>
#include <numbers>
#include <thread>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace acoustics::live {
using namespace std::chrono_literals;
namespace {
constexpr unsigned Tail=2*Rate;
unsigned elapsed(Clock::time_point time) {
    return unsigned(std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-time).count());
}

// The producer never writes the previous bank until the consumer acknowledges
// the end of the crossfade. There is at most one outstanding publication.
template<class T> struct Banks {
    T items[2];
    std::atomic<unsigned> sent{}, done{};
    bool publish(T&& item) {
        unsigned prev=sent.load();
        if (prev!=done.load()) return false;
        items[1-prev]=std::move(item);
        sent=1-prev;
        return true;
    }
};

struct Prepared {
    SourceId id{};
    uint64_t revision{};
    Clock::time_point captured;
    unsigned fade{};
    Filter ir;
};
struct Voice {
    const unsigned B;
    DelayLine history;
    Banks<Prepared> filters;
    Banks<Direct> paths;
    Direct current{};
    unsigned fadePosition{}, write{}, filled{};
    std::vector<float> delay;
    float low[2][6]{}, alpha[6]{};
    float next[2*MaxBlock]{};
    explicit Voice(unsigned block):B(block),history(block,Tail),delay(MaxDelaySize,0.f) {
        for (int k=0;k<6;k++)
            alpha[k]=1-std::exp(-2*std::numbers::pi_v<float>*1.414214f*OctaveBands::Frequencies[k]/Rate);
    }

    void render(SourceId id,const float* input,float* out,bool reset,Space::Diagnostics& info,unsigned slot) {
        if (reset) {
            history.Reset();
            current={};
            filled=write=fadePosition=0;
            for (auto& channel:low) std::fill_n(channel,6,0.f);
            info.activeRevision[slot]=0;
            info.ageMs[slot]=0;
        }
        history.Push(input);
        const unsigned old=filters.done.load(), fresh=filters.sent.load();
        const auto& a=filters.items[old];
        const auto& b=filters.items[fresh];
        if (a.id==id) history.Read(a.ir,out);
        else std::fill_n(out,2*B,0.f);
        if (fresh!=old) {
            if (b.id==id) {
                history.Read(b.ir,next);
                for (unsigned j=0;j<B;++j) {
                    const float w=std::min(1.f,float(++fadePosition)/b.fade);
                    for (unsigned e=0;e<2;e++) {
                        const unsigned k=2*j+e;
                        out[k]+=w*(next[k]-out[k]);
                    }
                }
            }
            if (b.id!=id || fadePosition>=b.fade) {
                fadePosition=0;
                filters.done.store(fresh);
            }
        }
        // Only the acknowledged bank is guaranteed to stay resident.
        const auto& active=filters.items[filters.done.load()];
        if (active.id==id) {
            info.activeRevision[slot]=active.revision;
            info.ageMs[slot]=elapsed(active.captured)/1000;
        }

        const unsigned pathIndex=paths.sent.load();
        Direct target=paths.items[pathIndex];
        paths.done=pathIndex;
        if (target.id!=id) target={};
        if (!current.id) for (int e=0;e<2;++e) current.ears[e].delay=target.ears[e].delay;
        float peaks[2]{};
        for (unsigned j=0;j<B;j++) {
            delay[write]=input[j];
            filled=std::min(filled+1,MaxDelaySize);
            const float w=float(j+1)/B;
            for (unsigned e=0;e<2;e++) {
                const auto& from=current.ears[e];
                const auto& to=target.ears[e];
                const float samples=std::lerp(from.delay,to.delay,w);
                const unsigned d=unsigned(samples);
                const unsigned r=(write-d)&(MaxDelaySize-1);
                const float x=filled>d+1 ? std::lerp(delay[r],delay[(r-1)&(MaxDelaySize-1)],samples-d) : 0;
                // Complementary bands sum back to x for a flat transfer.
                float last=0, direct=0;
                for (unsigned k=0;k<7;++k) {
                    float edge=x;
                    if (k<6) {
                        auto& y=low[e][k];
                        y+=alpha[k]*(x-y);
                        if (std::abs(y)<1e-25f) y=0;
                        edge=y;
                    }
                    direct+=(edge-last)*std::lerp(from.gain[k],to.gain[k],w);
                    last=edge;
                }
                float& sample=out[2*j+e];
                sample=16.f*(sample+direct);
                peaks[e]=std::max(peaks[e],std::abs(sample));
            }
            write=(write+1)&(MaxDelaySize-1);
        }
        current=target;
        for (unsigned e=0;e<2;e++) info.levels[slot][e]=unsigned(10000*std::min(100.f,peaks[e]));
    }
};

// Sparse synthesis of the stochastic envelope. Cache each normalized octave
// filter's impulse kernel. Only positive energy bins excite it.
struct Synthesis {
    static constexpr unsigned taps=2048;
    float kernel[7][taps]{};
    Synthesis() {
        for (unsigned k=0;k<7;k++) {
            ButterworthBandpass filter(Rate,OctaveBands::Frequencies[k]);
            double norm=0;
            for (unsigned t=0;t<taps;t++) {
                float y=filter.Process(t==0 ? 1.f : 0.f);
                kernel[k][t]=y;
                norm+=double(y)*y;
            }
            for (auto& v:kernel[k]) v/=float(std::sqrt(norm));
        }
    }
    void make(const Echogram& echo,SourceId id,StereoAudio& audio,unsigned B) const {
        unsigned length=B;
        for (unsigned e=0;e<2;e++) {
            auto& out=e ? audio.right : audio.left;
            const auto& bins=e ? echo.right : echo.left;
            out.assign(Tail,0.f);
            for (unsigned i=0;i<bins.size();++i) {
                for (unsigned k=0;k<7;++k) {
                    const float energy=bins[i][k];
                    if (!(energy>0)) continue;
                    unsigned hash=(i*2654435761u)^(id*2246822519u)^(k*3266489917u)^(e*668265263u);
                    hash=(hash^(hash>>16))*0x7feb352du;
                    const float gain=(hash&0x80000000u ? -1.f : 1.f)*std::sqrt(energy);
                    unsigned stop=std::min(taps,Tail-i);
                    for (unsigned j=0;j<stop;++j) out[i+j]+=gain*kernel[k][j];
                    length=std::max(length,i+stop);
                }
            }
        }
        audio.left.resize(length);
        audio.right.resize(length);

    }
};
struct Work {
    Snapshot pose;
    std::shared_ptr<const BVH> tree;
};
struct Batch {
    Snapshot pose;
    std::array<std::unique_ptr<Echogram>,Capacity> echoes;
};
} // namespace

Direct ComputeDirect(const IdentifiedSource& item,const Receiver& listener,
                     const BVH& tree,const Settings& cfg,Echogram& scratch,
                     unsigned maxDelaySamples) {
    Direct result{item.id,{}};
    Source omni=item.emitter;
    if (omni.pattern==Source::Pattern::Parallel) return result;
    omni.pattern=Source::Pattern::Omni;
    scratch.Clear();
    DepositDirectSound(omni,listener,tree,cfg,scratch);
    const unsigned delayLimit=std::clamp(maxDelaySamples,4096u,MaxDelaySize);
    for (unsigned e=0;e<2;e++) {
        const glm::vec3 delta=(e ? listener.RightEar() : listener.LeftEar())-omni.position;
        const float distance=glm::length(delta);
        const float delay=distance/cfg.speedOfSound*Rate;
        if (!(delay>=0 && delay<delayLimit-2 && delay<scratch.BinCount())) continue;
        auto& ear=result.ears[e];
        ear.delay=delay;
        float weight=1;
        if (item.emitter.pattern==Source::Pattern::Cone && distance>0) {
            const float theta=std::acos(std::clamp(glm::dot(delta/distance,omni.direction),-1.f,1.f));
            const float outer=glm::radians(std::clamp(omni.coneOuterAngleDeg,.1f,180.f));
            const float inner=glm::radians(std::clamp(omni.coneInnerAngleDeg,0.f,omni.coneOuterAngleDeg));
            // Uniform solid-angle PDF in the existing cone emission kernel.
            weight=2.f/(1.f-std::cos(outer));
            if (theta>outer) weight=0;
            else if (theta>inner) weight*=.5f*(1+std::cos(std::numbers::pi_v<float>*(theta-inner)/(outer-inner)));
        }
        const auto& energy=(e ? scratch.right : scratch.left)[unsigned(delay)];
        for (unsigned k=0;k<7;k++) ear.gain[k]=std::sqrt(std::max(0.f,energy[k]*weight));
    }
    return result;
}

struct Space::State {
    Diagnostics& info;
    const unsigned B;
    std::array<std::unique_ptr<Voice>,Capacity> voices;
    std::mutex lock;
    std::shared_ptr<const Snapshot> input;
    std::shared_ptr<const Work> latest;
    // Recycle the large per-ear arrays. A four-source batch is about 24 MB.
    // Ownership is exclusive while tracing, waiting, preparing or idle.
    std::unique_ptr<Batch> pending, spare;
    std::jthread direct, trace, prepare;

    State(Diagnostics& d,unsigned block) : info(d), B(block) {
        if (B!=MaxBlock && B!=512 && B!=256) throw std::invalid_argument("Invalid spatial block");
        for(auto& v:voices) v=std::make_unique<Voice>(B);
        auto launch=[this](auto method) {
            return std::jthread([this,method](std::stop_token stop) {
                try { (this->*method)(stop); }
                catch (...) { info.error=1; }
            });
        };
        direct=launch(&State::directLoop);
        trace=launch(&State::traceLoop);
        prepare=launch(&State::prepareLoop);
    }
    ~State() {
        direct.request_stop();
        trace.request_stop();
        prepare.request_stop();
    }
    void directLoop(std::stop_token stop) {
        std::shared_ptr<const Model> current;
        std::shared_ptr<BVH> tree;
        uint64_t last=0;
        Echogram scratch(float(MaxDelaySize)/Rate);
        while (!stop.stop_requested()) {
            std::shared_ptr<const Snapshot> pose;
            { std::lock_guard guard(lock); pose=input; }
            if (!pose || pose->revision==last) { std::this_thread::sleep_for(2ms); continue; }
            if (current!=pose->model) {
                current=pose->model;
                tree=std::make_shared<BVH>();
                tree->Build(current->geometry);
                ++info.rebuilds;
            }
            last=pose->revision;
            const auto directStart=Clock::now();
            for (unsigned i=0;i<Capacity;i++) {
                const auto& item=pose->emitters[i];
                if (item.id) voices[i]->paths.publish(ComputeDirect(item,pose->listener,*tree,pose->settings,scratch,pose->directDelaySize));
            }
            info.directUs=unsigned(std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-directStart).count());
            ++info.directUpdates;
            auto work=std::make_shared<Work>(Work{*pose,tree});
            std::lock_guard guard(lock);
            latest=std::move(work);
        }
    }
#if defined(ACOUSTICS_HAS_CUDA)
    // Each GUI submission is one non-bankable frame credit. A missed frame
    // cannot be spent later, and one pose owns all partial histograms.
    bool traceCuda(std::stop_token stop, cuda::Frames& frames, const Work& work,
                   Batch& batch, uint64_t& consumed, uint64_t& transmissions) {
        const auto& pose=work.pose;
        if (std::none_of(pose.emitters.begin(),pose.emitters.end(),[](auto& s){return s.id!=0;}))
            return false;
        frames.Begin(pose,work.tree);
        while (!stop.stop_requested()) {
            std::shared_ptr<const Snapshot> frame;
            { std::lock_guard guard(lock); frame=input; }
            if (frame->model!=pose.model || frame->settings.backend!=ExecutionBackend::Cuda ||
                Clock::now()-pose.captured>2s) return false;
            for (unsigned i=0;i<Capacity;i++)
                if (frame->emitters[i].id!=pose.emitters[i].id) return false;
            if (frame->revision<=consumed) {
                std::this_thread::sleep_for(1ms);
                continue;
            }
            consumed=frame->revision;
            auto cost=pose.whole ? frames.Step(batch.echoes,false) : frames.Wave(batch.echoes);
            if (pose.samples && consumed<pose.samples->size())
                (*pose.samples)[consumed]={consumed,cost.gpu,cost.kernel,cost.h2d,cost.reset,cost.d2h,
                                          cost.submit,cost.scene,cost.uploaded,cost.cleared};
            transmissions+=cost.transmissions;
            info.gpuFrame=consumed;
            info.gpuRays=cost.rays;
            info.gpuMs=cost.gpu;
            info.kernelMs=cost.kernel;
            info.uploadMs=cost.h2d+cost.reset;
            info.downloadMs=cost.d2h;
            if (cost.setup>0) info.setupMs=cost.setup;
            info.gpuBytes=cost.bytes;
            info.gpuMisses+=cost.budgetMiss;
            ++info.gpuFrames;
            if (cost.complete) return Clock::now()-pose.captured<=2s;
        }
        return false;
    }
#endif
    void traceLoop(std::stop_token stop) {
#if defined(ACOUSTICS_HAS_CUDA)
        std::unique_ptr<cuda::Frames> frames;
        uint64_t consumed=0;
#endif
#ifdef _WIN32
        SetThreadPriority(GetCurrentThread(),THREAD_PRIORITY_BELOW_NORMAL);
#endif
        auto deadline=Clock::now();
        uint64_t last=0;
        while (!stop.stop_requested()) {
            std::shared_ptr<const Work> work;
            { std::lock_guard guard(lock); work=latest; }
            if (!work || last==work->pose.revision || Clock::now()<deadline) {
                std::this_thread::sleep_for(2ms);
                continue;
            }
            const auto& pose=work->pose;
            auto start=Clock::now();
            deadline=start+std::chrono::milliseconds(1000/std::clamp(pose.hz,1u,60u));
            last=pose.revision;
            Simulator sim(*work->tree,pose.model->materials);
            std::unique_ptr<Batch> batch;
            { std::lock_guard guard(lock); batch=std::move(spare); }
            if (!batch) batch=std::make_unique<Batch>();
            batch->pose=pose;
            uint64_t transmissions=0;
#if defined(ACOUSTICS_HAS_CUDA)
            if (pose.settings.backend==ExecutionBackend::Cuda) {
                if (!frames) frames=std::make_unique<cuda::Frames>();
                if (!traceCuda(stop,*frames,*work,*batch,consumed,transmissions)) {
                    ++info.discarded;
                    continue;
                }
            } else
#endif
            for (unsigned i=0;i<Capacity;++i) {
                if (stop.stop_requested()) return;
                const auto& item=pose.emitters[i];
                if (!item.id) continue;
                auto cfg=pose.settings;
                cfg.randomSeed^=(item.id-1)*0x9e3779b9u;
                // Simulator::Run clears both channels before each use.
                if (!batch->echoes[i]) batch->echoes[i]=std::make_unique<Echogram>(cfg.maxDuration);
                auto stats=sim.Run({item.emitter},pose.listener,*batch->echoes[i],cfg);
                transmissions+=stats.transmissions;
            }
            info.traceUs=elapsed(start);
            info.transmissions=transmissions;
            std::unique_ptr<Batch> dropped;
            {
                std::lock_guard guard(lock);
                if (input->model!=pose.model || input->settings.backend!=pose.settings.backend) continue;
                dropped=std::move(pending);
                pending=std::move(batch);
            }
        }
    }
    void prepareLoop(std::stop_token stop) {
#ifdef _WIN32
        SetThreadPriority(GetCurrentThread(),THREAD_PRIORITY_BELOW_NORMAL);
#endif
        StereoAudio scratch;
        Synthesis synth;
        Plan plan(B);
        while (!stop.stop_requested()) {
            std::unique_ptr<Batch> job;
            { std::lock_guard guard(lock); job=std::move(pending); }
            if (!job) { std::this_thread::sleep_for(2ms); continue; }
            const auto start=Clock::now();
            auto& pose=job->pose;
            bool published=false;
            for (unsigned i=0;i<Capacity;++i) {
                if (stop.stop_requested()) return;
                SourceId id=pose.emitters[i].id;
                if (!id || !job->echoes[i]) continue;
                auto& banks=voices[i]->filters;
                const unsigned last=banks.sent.load();
                if (last!=banks.done.load()) continue; // fade still owns both banks
                auto& next=banks.items[1-last];
                synth.make(*job->echoes[i],id,scratch,B);
                plan.PrepareInto(scratch,next.ir);
                next.id=id;
                next.revision=pose.revision;
                next.captured=pose.captured;
                next.fade=std::clamp(pose.fadeMs,20u,50u)*48;
                {
                    std::lock_guard guard(lock);
                    if (pose.model!=input->model || input->emitters[i].id!=id ||
                        pose.settings.backend!=input->settings.backend ||
                        (pose.settings.backend==ExecutionBackend::Cuda && Clock::now()-pose.captured>2s)) continue;
                }
                banks.sent.store(1-last);
                published=true;
            }
            {
                std::lock_guard guard(lock);
                if (!spare) spare=std::move(job);
            }
            info.synthUs=elapsed(start);
            if (published) {
                info.lastUpdateMs=std::chrono::duration_cast<std::chrono::milliseconds>(
                    Clock::now().time_since_epoch()).count();
                ++info.updates;
            }
        }
    }
};

bool CudaAvailable() noexcept {
#if defined(ACOUSTICS_HAS_CUDA)
    static const bool available=[] {
        int n=0;
        return cudaGetDeviceCount(&n)==cudaSuccess && n>0;
    }();
    return available;
#else
    return false;
#endif
}

Space::Space(unsigned block) { state_=std::make_unique<State>(info,block); }
Space::~Space() { state_.reset(); }
void Space::Submit(Snapshot pose) {
    if (!pose.model || !pose.revision)
        throw std::invalid_argument("Live acoustics requires a versioned model");
    if (pose.settings.backend==ExecutionBackend::Cuda) {
        if (!CudaAvailable()) throw std::runtime_error("No CUDA device available");
        pose.settings.UseOptimizedCuda();
        if (pose.liveBlock!=64 && pose.liveBlock!=128 && pose.liveBlock!=256)
            throw std::invalid_argument("Invalid CUDA live block size");
        pose.settings.cudaBlockSize=pose.liveBlock;
        pose.settings.enableOpenMP=false;
    }
    pose.settings.enableDirectSound=true;
    pose.settings.externalDirect=true;
    pose.settings.enableTransmission=true;
    pose.settings.maxDuration=2.f;
    auto next=std::make_shared<Snapshot>(std::move(pose));
    std::lock_guard guard(state_->lock);
    if (!state_->input || state_->input->revision<next->revision) state_->input=std::move(next);
}
void Space::Process(unsigned slot,SourceId id,const float* input,float* stereo,
                    unsigned frames,bool reset) noexcept {
    if (frames==state_->B && slot<Capacity) state_->voices[slot]->render(id,input,stereo,reset,info,slot);
    else std::fill_n(stereo,2*frames,0.f);
}
} // namespace acoustics::live
