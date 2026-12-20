#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include "ShoeboxAcousticsScene.h"
#include "MaterialRoomsScene.h"
#include "acoustics/LiveSpace.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <thread>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#undef near
#undef far
#endif
using namespace acoustics;
using namespace acoustics::live;
using namespace std::chrono_literals;

namespace {
size_t rss() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS info{};
    if (GetProcessMemoryInfo(GetCurrentProcess(),&info,sizeof info)) return info.WorkingSetSize/1024;
#endif
    return 0;
}
void require(bool ok,const char* name) {
    std::fprintf(stderr,"%s %s\n",ok?"PASS":"FAIL",name);
    if (!ok) throw std::runtime_error(name);
}
void paths() {
    auto room=ShoeboxAcousticsScene::HeadlessGeometry();
    BVH tree;
    tree.Build(room);
    Receiver listener;
    listener.headCenter={-1,1.5f,0};
    Settings cfg;
    Echogram scratch(.35f);
    auto at=[&](glm::vec3 p) {
        return ComputeDirect({1,Source{.position=p}},listener,tree,cfg,scratch);
    };
    auto near=at({-2,1.5f,0}),far=at({-5,1.5f,0});
    require(near.ears[0].gain[3]>far.ears[0].gain[3] && far.ears[0].gain[3]>0,"A approach");
    listener.right=-listener.right;
    listener.forward=-listener.forward;
    auto turn=at({-2,1.5f,0});
    require(near.ears[0].gain[3]>near.ears[1].gain[3] && turn.ears[0].gain[3]<turn.ears[1].gain[3]
            && near.ears[0].delay<near.ears[1].delay && turn.ears[0].delay>turn.ears[1].delay,
            "B ILD and ITD reverse");
    Source cone;
    cone.pattern=Source::Pattern::Cone;
    cone.position={-2,1.5f,0};
    cone.direction={1,0,0};
    auto facing=ComputeDirect({7,cone},listener,tree,cfg,scratch);
    cone.direction=-cone.direction;
    auto away=ComputeDirect({7,cone},listener,tree,cfg,scratch);
    require(facing.ears[0].gain[3]>0 && away.ears[0].gain[3]==0,"D rotating emitter");
    auto opening=at({2,1.5f,0});
    listener.headCenter.z=2;
    auto blocked=at({2,1.5f,2});
    require(opening.ears[0].gain[3]>0 && blocked.ears[0].gain[3]==0,"C door and partition");
    listener.headCenter={1,1.5f,0};
    require(at({2,1.5f,0}).ears[0].gain[3]>opening.ears[0].gain[3] &&
            at({-2,1.5f,0}).ears[0].gain[3]<turn.ears[0].gain[3],"C room crossing");
    // Same slab, same emitter and receiver, only surface coefficients differ.
    AcousticMaterialLibrary slabMats;
    auto slabEnergy=[&](float transmission,float x,ExecutionBackend backend) {
        auto id=slabMats.RegisterMaterial({"slab"+std::to_string(transmission),
            OctaveBands(0.f),0.f,OctaveBands(transmission)});
        AcousticSceneGeometry slab;
        slab.AddBox({-.1f,-3,-3},{.1f,3,3},id,false);
        BVH bvh;
        bvh.Build(slab);
        Simulator simulator(bvh,slabMats);
        Source emitter;
        emitter.position={-1,0,0};
        Receiver ears;
        ears.headCenter={x,0,0};
        ears.right={0,0,-1};
        ears.earRadius=.2f;
        ears.headShadow=false;
        Settings settings;
        settings.maxDuration=.04f;
        settings.backend=backend;
        settings.enableDirectSound=settings.externalDirect=true;
        settings.raysPerSource=8192;
        Echogram response(settings.maxDuration);
        simulator.Run({emitter},ears,response,settings);
        double energy=0;
        for (auto& bin:response.left) energy+=bin[3];
        return energy;
    };
    for (auto backend:{ExecutionBackend::Serial,ExecutionBackend::Sse2,ExecutionBackend::Avx2}) {
        if (ResolveExecutionBackend(backend)!=backend) continue;
        require(slabEnergy(0,-.55f,backend)>0 && slabEnergy(1,-.55f,backend)==0 &&
                slabEnergy(0,1,backend)==0 && slabEnergy(1,1,backend)>0,
                "E live externalDirect isolates reflections and transmission");
    }
    auto isolated=MaterialRoomsScene::HeadlessGeometry();
    tree.Build(isolated);
    AcousticMaterialLibrary mats;
    listener.headCenter={7.7f,1.5f,0};
    listener.earRadius=.22f;
    cfg.enableDirectSound=true;
    cfg.maxDuration=.08f;
    cfg.raysPerSource=64000;
    cfg.maxBounces=5;
    Simulator sim(tree,mats);
    Echogram echo(cfg.maxDuration);
    Source src;
    src.position={2.5f,1.5f,0};
    auto measure=[&] {
        auto stats=sim.Run({src},listener,echo,cfg);
        double energy=0;
        for (auto& bin:echo.left) energy+=bin[0];
        return std::pair{stats.transmissions,energy};
    };
    cfg.enableTransmission=false;
    const auto off=measure();
    cfg.enableTransmission=true;
    const auto enabled=measure();
    // First room uses Default (opaque), second uses Concrete on its side.
    std::swap(listener.headCenter,src.position);
    const auto fromConcrete=measure();
    std::fprintf(stderr,"MaterialRooms %g %g %g\n",off.second,enabled.second,fromConcrete.second);
    require(off.second==0 && enabled.second==0 && fromConcrete.first>0 && fromConcrete.second>0,
            "E MaterialRooms asymmetric material and transmission");
}

double processSeconds() {
#ifdef _WIN32
    FILETIME a,b,k,u;
    if (GetProcessTimes(GetCurrentProcess(),&a,&b,&k,&u)) {
        auto sec=[](FILETIME x){return (x.dwHighDateTime*4294967296.+x.dwLowDateTime)*1e-7;};
        return sec(k)+sec(u);
    }
#endif
    return 0;
}
int motion(unsigned seconds, bool fullScene=false, bool deviceClock=false,const char* exportPath=nullptr,
           unsigned block=MaxBlock,unsigned depth=4,unsigned buffers=3) {
    auto start=Clock::now();
    auto model=std::make_shared<Model>();
    model->geometry=ShoeboxAcousticsScene::HeadlessGeometry();
    ShoeboxAcousticsScene scene;
    if (fullScene) {
        require(scene.Setup(),"GL scene setup");
        // The GUI has already loaded its graphics assets when Start is clicked.
        start=Clock::now();
        AcousticSceneGeometry extracted;
        extracted.ExtractFromScene(scene);
        const auto& triangles=extracted.GetTriangles();
        std::fprintf(stderr,"Architecture and sofa %zu, full scene %zu triangles\n",
                     model->geometry.GetTriangleCount(),triangles.size());
        for (auto& a:model->geometry.GetTriangles()) {
            if (!std::any_of(triangles.begin(),triangles.end(),[&](const AcousticTriangle& b) {
                return a.materialId==b.materialId && glm::distance(a.v0,b.v0)<1e-5f &&
                    glm::distance(a.v1,b.v1)<1e-5f && glm::distance(a.v2,b.v2)<1e-5f;
            })) throw std::runtime_error("Geometry/material mismatch");
        }
        require(triangles.size()>model->geometry.GetTriangleCount(),"Imported furniture present");
        if (exportPath) {
            std::ofstream out(exportPath);
            out<<std::setprecision(9);
            for (const auto& t:triangles) {
                for (const auto& v:{t.v0,t.v1,t.v2}) out<<v.x<<' '<<v.y<<' '<<v.z<<' ';
                out<<t.materialId<<'\n';
            }
            out.close();
            return out && triangles.size()==49944 ? 0 : 7;
        }
        model->geometry=std::move(extracted);
    }
    Snapshot pose;
    pose.model=model;
    pose.settings.backend=ExecutionBackend::Auto;
    pose.settings.raysPerSource=2048;
    pose.settings.SetAirConditions({});
    pose.listener.earRadius=.075f;
    pose.hz=8;
    Space space(block);
    Session session;
    session.Sync(scene.GetSoundSources());
    for (unsigned i=0;i<4;i++) {
        auto id=session.ids[i];
        pose.emitters[i]={id,scene.GetSoundSources().At(id).ToEmitter(pose.settings.rayOffset)};
    }
    auto& mixer=session.mixer;
    mixer.effect=&space;
    auto& d=space.info;
    auto update=[&](double t) {
        pose.listener.headCenter={float(3*std::sin(t*.4)),1.5f,.15f};
        pose.listener.right={float(std::cos(t)),0,float(std::sin(t))};
        pose.listener.forward={pose.listener.right.z,0,-pose.listener.right.x};
        pose.emitters[0].emitter.position.z=float(.6*std::sin(1.2*t));
        pose.captured=Clock::now();
        ++pose.revision;
        space.Submit(pose);
    };
    const auto submitted=Clock::now();
    update(0);
    while (!d.directUpdates && Clock::now()-submitted<5s) std::this_thread::sleep_for(1ms);
    require(d.directUpdates>0,"Initial geometry and direct paths");
    // Always mute before starting the producer in the opt-in device test.
    // All source filters, levels, cursor updates and mixing still execute.
    if (deviceClock) mixer.master=0;
    std::vector<unsigned> timings(deviceClock ? size_t(seconds+5)*Rate/block : 0);
    Playout queue(mixer,block,depth,timings);
    while (!queue.Ready()) std::this_thread::sleep_for(1ms);
    if (deviceClock) {
        Device device; // must join the consumer before destroying the queue
        const auto error=device.Start(mixer,queue,block,buffers);
        if (!error.empty()) throw std::runtime_error(error);
        const auto zero=Clock::now();
        const auto base=processSeconds();
        size_t peak=0;
        unsigned report=0, peakCallback=0, maxAge=0;
        unsigned previous[4]{};
        uint64_t frames[4]{};
        bool signal[4]{};
        std::puts("elapsed_s,frames0,direct,updates,age_max_ms,trace_ms,ir_fft_ms,callback_max_sampled_us,callback_late,dsp_max_us,dsp_late,underruns,rss_KiB,rebuilds,producer_gap_max_us,mmcss");
        for (;;) {
            double t=std::chrono::duration<double>(Clock::now()-zero).count();
            update(t);
            for (unsigned i=0;i<4;i++) {
                const unsigned pos=mixer.Cursor(i);
                frames[i]+=(pos+1440000-previous[i])%1440000;
                previous[i]=pos;
                signal[i] |= d.levels[i][0]>0 || d.levels[i][1]>0;
                maxAge=std::max(maxAge,d.ageMs[i].load());
            }
            peak=std::max(peak,rss());
            peakCallback=std::max(peakCallback,queue.callbackUs.load());
            if (t>=report || t>=seconds) {
                std::printf("%.3f,%llu,%u,%u,%u,%.3f,%.3f,%u,%u,%u,%u,%u,%zu,%u,%u,%u\n",
                    t,(unsigned long long)frames[0],d.directUpdates.load(),d.updates.load(),maxAge,
                    d.traceUs/1000.,d.synthUs/1000.,peakCallback,queue.late.load(),mixer.maxDspUs.load(),
                    mixer.misses.load(),mixer.underruns.load(),rss(),d.rebuilds.load(),
                    queue.maxProducerGapUs.load(),queue.mmcss.load());
                std::fflush(stdout);
                report+=10;
            }
            if (t>=seconds) break;
            std::this_thread::sleep_for(20ms);
        }
        device.Stop();
        const auto used=queue.Measured();
        require(used && used<timings.size(),"Complete DSP timing series");
        std::vector<unsigned> sorted(timings.begin(),timings.begin()+used);
        std::sort(sorted.begin(),sorted.end());
        double total=0;
        for(auto v:sorted) total+=v;
        std::printf("RESULT,%u,%u,%u,%u,%g,%u,%u,%u,%u,%u,%u,%u,%g,%zu,%u,%u,%llu,%llu,%llu,%llu\n",
            block,depth,buffers,seconds,total/used,sorted[used*95/100],sorted[used*99/100],sorted.back(),
            mixer.underruns.load(),mixer.misses.load(),queue.late.load(),queue.maxProducerGapUs.load(),
            (processSeconds()-base)*100/seconds/std::max(1u,std::thread::hardware_concurrency()),peak,maxAge,d.updates.load(),
            (unsigned long long)frames[0],(unsigned long long)frames[1],(unsigned long long)frames[2],(unsigned long long)frames[3]);
        std::fflush(stdout);
        for (unsigned i=0;i<4;++i)
            require(signal[i] && frames[i]>seconds*double(Rate)*.99 && d.activeRevision[i]>1,
                    "WinMM clock, pre-master signal and updated IR");
        require(!d.error && d.rebuilds==1 && mixer.active==4,"WinMM full geometry");
        return queue.late || mixer.underruns || mixer.misses ? 3 : 0;
    }
    unsigned blocks=0, maxUs=0, maxAge=0, maxDsp=0;
    double first=-1;
    uint64_t age=0, ages=0, us=0;
    size_t peak=0;
    auto zero=Clock::now(), target=zero;
    unsigned report=0;
    std::puts("elapsed_s,blocks,direct,updates,age_mean_ms,age_max_ms,trace_ms,ir_fft_ms,callback_mean_us,callback_max_us,callback_late,dsp_max_us,dsp_late,underruns,rss_KiB,peak_sampled_KiB,first_nonzero_ms,rebuilds,revision,cursor,producer_gap_max_us,consumer_gap_max_us,mmcss");
    float output[MaxBlock*2];
    bool changed=false;
    bool heard[4]{};
    auto previous=zero;
    unsigned maxGap=0;
    for (;;) {
        const double t=std::chrono::duration<double>(Clock::now()-zero).count();
        const auto now=Clock::now();
        maxGap=std::max(maxGap,unsigned(std::chrono::duration_cast<std::chrono::microseconds>(now-previous).count()));
        previous=now;
        queue.Callback(output);
        ++blocks;
        us+=queue.callbackUs.load();
        maxUs=std::max(maxUs,queue.callbackUs.load());
        maxDsp=mixer.maxDspUs.load();
        for (float x:output) {
            if (!std::isfinite(x) || std::abs(x)>1) return 2;
            if (first<0 && x!=0) first=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        }
        for (unsigned i=0;i<4;i++) {
            heard[i] |= d.levels[i][0]>0 || d.levels[i][1]>0;
            if (d.activeRevision[i]) {
                const unsigned a=d.ageMs[i];
                age+=a; ++ages; maxAge=std::max(maxAge,a);
            }
        }
        if (!fullScene && seconds<60 && !changed && t>seconds*.5) {
            auto replacement=std::make_shared<Model>();
            replacement->geometry=MaterialRoomsScene::HeadlessGeometry();
            pose.model=replacement;
            changed=true;
        }
        update(t);
        if (t>=report || t>=seconds) {
            auto mem=rss();
            peak=std::max(mem,peak);
            std::printf("%.3f,%u,%u,%u,%.2f,%u,%.3f,%.3f,%.3f,%u,%u,%u,%u,%u,%zu,%zu,%.3f,%u,%llu,%u,%u,%u,%u\n",
                t,blocks,d.directUpdates.load(),d.updates.load(),double(age)/std::max<uint64_t>(1,ages),maxAge,
                d.traceUs/1000.,d.synthUs/1000.,double(us)/blocks,maxUs,queue.late.load(),maxDsp,
                mixer.misses.load(),mixer.underruns.load(),mem,peak,first,d.rebuilds.load(),
                (unsigned long long)d.activeRevision[0].load(),mixer.Cursor(0),
                queue.maxProducerGapUs.load(),maxGap,queue.mmcss.load());
            std::fflush(stdout);
            report+=10;
        }
        if (t>=seconds) break;
        target+=std::chrono::nanoseconds(1000000000ll*MaxBlock/Rate);
        if (Clock::now()>target) target=Clock::now();
        std::this_thread::sleep_until(target);
    }
    require(first>=0 && d.updates>1 && !d.error && mixer.active==4 && d.activeRevision[0]>1,
            "D moving paths and live IR publication");
    require(d.rebuilds==(changed?2u:1u),"BVH invalidated only for model replacement");
    const uint64_t advanced=uint64_t(blocks-mixer.underruns)*MaxBlock;
    for (unsigned i=0;i<4;i++) {
        const unsigned delta=(mixer.Cursor(i)+1440000-advanced%1440000)%1440000;
        require(delta<=5*MaxBlock && heard[i] && d.activeRevision[i]>1,"D voice, IR and continuous looping cursor");
    }
    return queue.late || mixer.underruns ? 3 : 0;
}
}
int main(int argc,char** argv) {
    const bool deviceClock=argc>1 && std::string(argv[1])=="--device-geometry";
    const bool exporting=argc==3 && std::string(argv[1])=="--export-geometry";
    if (deviceClock || exporting || (argc>1 && std::string(argv[1])=="--geometry")) {
        if (!glfwInit()) return 4;
        glfwWindowHint(GLFW_VISIBLE,GLFW_FALSE);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR,4);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR,3);
        glfwWindowHint(GLFW_OPENGL_PROFILE,GLFW_OPENGL_CORE_PROFILE);
        auto window=glfwCreateWindow(64,64,"Geometry validation",nullptr,nullptr);
        if (!window) return 5;
        glfwMakeContextCurrent(window);
        if (!gladLoadGLLoader(reinterpret_cast<GLADloadproc>(glfwGetProcAddress))) return 6;
        int result=0;
        if (deviceClock && argc==6) {
            const auto sec=std::stoul(argv[2]);
            if (!sec || sec>600) return 8;
            try {
                result=motion(sec,true,true,nullptr,std::stoul(argv[3]),std::stoul(argv[4]),std::stoul(argv[5]));
            } catch (const std::exception& e) {
                std::fprintf(stderr,"FAILED %s\n",e.what());
                result=9;
            }
        } else result=exporting ? motion(0,true,false,argv[2]) : motion(argc>2 ? std::stoul(argv[2]) : 10,true,deviceClock);
        glfwDestroyWindow(window);
        glfwTerminate();
        return result;
    }
    if (argc==1) {
        const Snapshot defaults;
        require(defaults.liveBlock==64 && defaults.targetUs==750,"Budgeted GPU defaults");
        paths();
    }
    return motion(argc==1 ? 4 : std::stoul(argv[1]));
}
