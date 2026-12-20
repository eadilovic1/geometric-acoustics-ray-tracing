#include "acoustics/LiveAudio.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <span>
#include <cmath>
using namespace acoustics::live;
static thread_local bool checking;
static unsigned allocations;
void* operator new(size_t n) {
    if (checking) ++allocations;
    if (auto p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }
#define REQUIRE(x) do { if (!(x)) {std::printf("FAIL line %d\n",__LINE__); return 1;} } while(0)
int main(int argc, char** argv) {
    using Clock = std::chrono::steady_clock;
    const char* files[] = {"ljubi_se_istok_i_zapad","mjerkam_te","romanija","zastave"};
    using namespace std::chrono_literals;
    if (argc==2 && std::string(argv[1])=="--device") {
        acoustics::SoundSources sources;
        for (auto file:files) {
            acoustics::SoundSource src;
            src.dryWavPath=std::string("assets/audio/")+file+".wav";
            sources.Add(src);
        }
        for (int repeat=0;repeat<2;repeat++) {
            Session s;
            s.mixer.master=0;
            s.UseLoader();
            s.Sync(sources);
            s.queue=std::make_unique<Playout>(s.mixer,MaxBlock);
            auto error=s.device.Start(s.mixer,*s.queue,MaxBlock);
            if (!error.empty()) std::puts(error.c_str());
            REQUIRE(error.empty());
            std::this_thread::sleep_for(1s);
            REQUIRE(s.mixer.active==4 && s.mixer.Cursor(3)>MaxBlock*8);
            s.mixer.pause=true;
            std::this_thread::sleep_for(150ms);
            auto cursor=s.mixer.Cursor(3);
            std::this_thread::sleep_for(150ms);
            REQUIRE(cursor==s.mixer.Cursor(3));
            s.mixer.pause=false;
            s.Sync(acoustics::SoundSources{});
            std::this_thread::sleep_for(250ms);
            REQUIRE(s.mixer.active==0);
            s.device.Stop();
            s.device.Stop();
            std::printf("Device %d cursor %u underruns %u late %u\n",repeat,cursor,
                        s.mixer.underruns.load(),s.queue->late.load());
            REQUIRE(!s.mixer.underruns && !s.queue->late);
        }
        return 0;
    }
    std::puts("sources,load_ms,mean_us,max_us,allocations,misses");
    for (unsigned n : {1u,2u,4u}) {
        Mixer m;
        Clip clips[4];
        float out[2*MaxBlock];
        auto start = Clock::now();
        for (unsigned i=0; i<n; ++i) {
            clips[i] = LoadClip(std::string("assets/audio/")+files[i]+".wav");
            REQUIRE(clips[i] && clips[i]->samples.size()==1440000 && m.Set(i,i+1,clips[i]));
        }
        const auto load = std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        double total=0, peak=0;
        for (unsigned j=0; j<5626; ++j) {
            start=Clock::now();
            checking=true;
            m.Render(out,256);
            checking=false;
            double us=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
            peak=std::max(peak,us);
            total+=us;
            for(float v : std::span(out,512)) REQUIRE(std::isfinite(v) && std::abs(v)<=1);
        }
        REQUIRE(!allocations && m.active==n && m.Cursor(0)==256);
        std::printf("%u,%.4f,%.4f,%.4f,%u,%u\n",n,load,total/5626,peak,allocations,m.misses.load());
        m.pause=true;
        m.Render(out,127);
        REQUIRE(m.Cursor(0)==256 && out[1]==0);
        m.pause=false;
        REQUIRE(m.Set(n,99,clips[0]));
        m.Render(out,127);
        REQUIRE(m.Cursor(n)==127 && m.Cursor(0)==383);
        REQUIRE(m.Set(n,0,{}));
        m.Render(out,64);
        REQUIRE(m.Cursor(n)==0 && m.active==n);
        for (unsigned i=0;i<n;i++) m.Controls(i,true,false,1);
        m.Render(out,256);
        m.Render(out,256);
        for (unsigned j=0;j<512;j++) REQUIRE(out[j]==0);
    }
    for (unsigned block:{256u,512u,1024u}) {
        Mixer probe;
        unsigned samples[16]{};
        Playout candidate(probe,block,3,samples);
        while (!candidate.Ready()) std::this_thread::sleep_for(1ms);
        REQUIRE(candidate.Measured()==3);
        Device mismatch;
        REQUIRE(!mismatch.Start(probe,candidate,block/2).empty());
        float data[2*MaxBlock]{};
        candidate.Callback(data);
        while (!candidate.Ready()) std::this_thread::sleep_for(1ms);
        REQUIRE(candidate.Measured()==4 && !probe.underruns);
    }
    Mixer m;
    auto shortClip=std::make_shared<acoustics::MonoAudio>();
    shortClip->samples.assign(16,1.f);
    m.loop=false;
    REQUIRE(m.Set(0,1,shortClip) && m.Set(1,2,shortClip));
    m.Controls(0,false,true,0.5f);
    float out[64];
    m.Render(out,8);
    REQUIRE(out[15]==0.25f);
    m.Render(out,32);
    REQUIRE(out[63]==0 && m.Cursor(0)==16);
    Playout queue(m,MaxBlock);
    while (!queue.Ready()) std::this_thread::sleep_for(1ms);
    float stereo[2*MaxBlock];
    checking=true;
    queue.Callback(stereo);
    checking=false;
    REQUIRE(!allocations && !m.underruns);
    Device d;
    d.Stop();
    d.Stop();
}
