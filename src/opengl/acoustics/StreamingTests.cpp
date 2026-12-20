#include "acoustics/StreamingFFT.h"
#include "acoustics/LiveAudio.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif
using namespace acoustics;
using namespace acoustics::live;
namespace {
using Clock = std::chrono::steady_clock;
double ms(Clock::time_point t) {
    return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}
double cpuMs() {
#ifdef _WIN32
    FILETIME c,e,k,u;
    if (GetProcessTimes(GetCurrentProcess(), &c,&e,&k,&u))
        return (double(k.dwHighDateTime+u.dwHighDateTime)*4294967296. + k.dwLowDateTime+u.dwLowDateTime)/10000.;
#endif
    return 1000.*std::clock()/CLOCKS_PER_SEC;
}
size_t peakKiB() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS info{};
    if (GetProcessMemoryInfo(GetCurrentProcess(),&info,sizeof info)) return info.PeakWorkingSetSize/1024;
#endif
    return 0;
}
StereoAudio impulse(unsigned n) {
    StereoAudio h;
    std::mt19937 rng(42);
    for (auto channel : {&h.left,&h.right}) {
        for (unsigned i=0;i<n;i++)
            channel->push_back((float(rng())/rng.max()-0.5f)*0.01f*std::exp(-6.f*i/n));
        channel->front()+=channel==&h.left ? .6f : .3f;
        channel->back()+=.02f;
    }
    return h;
}
void check(unsigned b, unsigned n, unsigned length, unsigned type) {
    auto h=impulse(length);
    MonoAudio dry;
    std::mt19937 rng(17);
    for (unsigned j=0;j<n;j++)
        dry.samples.push_back(type==0 ? float(j==0) : type==1 ? std::sin(.047f*j) :
                              type==2 ? float(rng())/rng.max()-.5f : 0.f);
    auto ref=AudioEngine::Convolve(dry,h);
    if (!ref.ok) throw std::runtime_error(ref.message);
    DelayLine line(b,length);
    auto filter=Plan(b).Prepare(h);
    double err=0, energy=0, peak=0;
    float in[MaxBlock], out[2*MaxBlock];
    for (unsigned offset=0;offset<n+length-1;offset+=b) {
        for (unsigned j=0;j<b;j++) in[j]=offset+j<n ? dry.samples[offset+j] : 0.f;
        line.Push(in);
        line.Read(filter,out);
        for (unsigned j=0;j<b;j++) for (unsigned ear=0;ear<2;ear++) {
            const unsigned i=offset+j;
            double target=i<n+length-1 ? (ear ? ref.audio.right : ref.audio.left)[i] : 0;
            if (length<=31 && i<n+length-1) {
                target=0;
                for (unsigned k=0;k<length && k<=i;k++)
                    if (i-k<n) target+=dry.samples[i-k]*(ear ? h.right : h.left)[k];
            }
            double delta=target-out[2*j+ear];
            if (!std::isfinite(delta)) throw std::runtime_error("Non-finite output");
            err+=delta*delta;
            energy+=target*target;
            peak=std::max(peak,std::abs(delta));
        }
    }
    double relative=energy ? std::sqrt(err/energy) : std::sqrt(err);
    std::printf("B=%u n=%u h=%u type=%u abs=%.9g rms=%.9g\n",b,n,length,type,peak,relative);
    if (peak>2e-5 || relative>1e-4) throw std::runtime_error("FFT accuracy");
}

struct StaticEffect : Effect {
    std::vector<DelayLine> lines;
    std::vector<Filter> filters;
    void Process(unsigned i,SourceId,const float* input,float* out,unsigned,bool reset) noexcept override {
        if (reset) lines[i].Reset();
        lines[i].Push(input);
        lines[i].Read(filters[i],out);
    }
};

void measure(unsigned b,unsigned n,unsigned seconds,int rep) {
    const std::string names[]={"ljubi_se_istok_i_zapad","mjerkam_te","romanija","zastave"};
    Mixer mixer;
    mixer.loop=false;
    StaticEffect dsp;
    auto h=impulse(96000);
    auto begin=Clock::now();
    for (unsigned i=0;i<n;i++) {
        auto clip=LoadClip("assets/audio/"+names[i]+(seconds==5 ? "_5s.wav" : ".wav"));
        if (!clip || clip->samples.size()!=seconds*Rate || !mixer.Set(i,i+1,clip))
            throw std::runtime_error("Input");
    }
    double load=ms(begin);
    auto start=Clock::now();
    Plan plan(b);
    for (unsigned i=0;i<n;i++) {
        dsp.lines.emplace_back(b,96000);
        dsp.filters.push_back(plan.Prepare(h));
    }
    mixer.effect=&dsp;
    const double prep=ms(start);
    const unsigned count=((seconds+2)*Rate-1+b-1)/b;
    std::vector<double> times(count);
    double first=0, sum=0;
    float out[2*MaxBlock];
    const double cpu=cpuMs();
    auto run=Clock::now();
    unsigned late=0;
    for (unsigned j=0;j<count;j++) {
        start=Clock::now();
        mixer.Render(out,b);
        times[j]=ms(start);
        if (!j) first=ms(begin);
        late+=times[j]>1000.*b/Rate;
        sum+=times[j];
        if (!std::isfinite(out[0])) throw std::runtime_error("Invalid mix");
    }
    const double total=ms(run);
    const double cpuTime=cpuMs()-cpu;
    std::sort(times.begin(),times.end());
    std::printf("%u,%u,%u,%d,%.4f,%.4f,%.4f,%.5f,%.5f,%.5f,%.5f,%.4f,%.4f,%zu,%.6f,%u,NA\n",
        b,n,seconds,rep,load,prep,first,sum/count,times[count*95/100],times[count*99/100],
        times.back(),total,cpuTime,peakKiB(),total/((seconds+2)*1000.),late);
    std::fflush(stdout);
}
}
int main(int argc,char** argv) {
    if (argc==4) {
        unsigned b=std::stoul(argv[1]), n=std::stoul(argv[2]), seconds=std::stoul(argv[3]);
        if (!b || b>MaxBlock || (b&(b-1)) || !n || n>4 || (seconds!=5 && seconds!=30)) return 2;
        for (int rep=0;rep<=3;rep++) measure(b,n,seconds,rep);
        return 0;
    }
    // A newly published filter must be able to read an impulse from two
    // blocks before the switch. Reading the old filter must not advance time.
    {
        Plan plan(128);
        DelayLine line(128,384);
        StereoAudio ir;
        ir.left=ir.right=std::vector<float>(257);
        ir.left.front()=ir.right.front()=1;
        auto old=plan.Prepare(ir);
        ir.left.front()=ir.right.front()=0;
        ir.left.back()=1;
        ir.right.back()=.5f;
        auto fresh=plan.Prepare(ir);
        float block[128]{1}, pair[256];
        line.Push(block);
        block[0]=0;
        line.Push(block);
        line.Push(block);
        line.Read(old,pair);
        if (std::abs(pair[0])>2e-5f) return 1;
        line.Read(fresh,pair);
        if (std::abs(pair[0]-1)>2e-5f || std::abs(pair[1]-.5f)>2e-5f) return 1;
        // Reusing a longer bank must not leak old tail partitions into a
        // shorter response. Growing again should reuse its storage.
        const auto* storage=fresh.ear[0][2].re.data();
        ir.left.resize(1);
        ir.right.resize(1);
        plan.PrepareInto(ir,fresh);
        line.Read(fresh,pair);
        if (fresh.partitions!=1 || std::abs(pair[0])>2e-5f || std::abs(pair[1])>2e-5f) return 1;
        ir.left.resize(257);
        ir.right.resize(257);
        ir.right.back()=.25f;
        plan.PrepareInto(ir,fresh);
        line.Read(fresh,pair);
        if (storage!=fresh.ear[0][2].re.data() || std::abs(pair[1]-.25f)>2e-5f) return 1;
    }
    // Two complete input loops, with a delay crossing a block and a loop boundary.
    Mixer loop;
    StaticEffect dsp;
    StereoAudio shift;
    shift.left.resize(131);
    shift.left.back()=1;
    shift.right=shift.left;
    dsp.lines.emplace_back(128,131);
    dsp.filters.push_back(Plan(128).Prepare(shift));
    loop.effect=&dsp;
    auto mono=std::make_shared<MonoAudio>();
    mono->samples.assign(71,0.f);
    mono->samples.front()=.25f;
    for (unsigned i=0;i<4;++i) if (!loop.Set(i,i+1,mono)) return 1;
    for (unsigned i=1;i<4;++i) {
        dsp.lines.emplace_back(128,131);
        dsp.filters.push_back(Plan(128).Prepare(shift));
    }
    float out[256];
    for (int j=0;j<6;j++) {
        loop.Render(out,128);
        for (int k=0;k<128;++k) {
            int t=j*128+k-130;
            if (j>=2 && std::abs(out[2*k]-(t%71==0 ? .5f : 0.f))>2e-5f) return 1;
        }
    }
    for (unsigned b : {128u,256u,512u,1024u}) {
        check(b,b+1,31,0);
        check(b,b*2-1,b+1,1);
        check(b,b*2+1,96000,2);
        check(b,b,31,3);
    }
}
