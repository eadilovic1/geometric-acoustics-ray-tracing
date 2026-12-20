#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include "core/Renderer.h"
#include "scene/FrameSubmission.h"
#include "ShoeboxAcousticsScene.h"
#include "acoustics/LiveSpace.h"
#include <fstream>
#include <iostream>
#include <algorithm>
#include <cmath>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif
using namespace acoustics;
using namespace acoustics::live;
class IntegratedProbe {
public:
    static Camera& camera(Scene& scene) {return scene.GetCamera();}
    static void submit(Scene& scene,FrameSubmission& sub) {scene.BuildSubmission(sub);}
};
namespace {
double cpu() {
#ifdef _WIN32
    FILETIME a,b,k,u;
    GetProcessTimes(GetCurrentProcess(),&a,&b,&k,&u);
    auto sec=[](FILETIME x){return (x.dwHighDateTime*4294967296.+x.dwLowDateTime)*1e-7;};
    return sec(k)+sec(u);
#else
    return 0;
#endif
}
size_t memory() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS x{};
    if(GetProcessMemoryInfo(GetCurrentProcess(),&x,sizeof x)) return x.WorkingSetSize/1024;
#endif
    return 0;
}
int run(GLFWwindow* window,std::string mode,unsigned seconds,unsigned block,unsigned audioBlock) {
    const auto init=Clock::now();
    Renderer renderer;
    if (!renderer.Initialize()) return 4;
    ShoeboxAcousticsScene scene;
    if (!scene.Setup()) return 5;
    auto model=std::make_shared<Model>();
    model->geometry.ExtractFromScene(scene);
    if(model->geometry.GetTriangleCount()!=49944) return 6;
    const bool audio=mode!="render", gpu=mode=="cuda" || mode=="budget";
    if (gpu && !CudaAvailable()) return 7;
    Snapshot p;
    p.model=model;
    p.settings.backend=gpu?ExecutionBackend::Cuda:ExecutionBackend::Auto;
    p.settings.raysPerSource=2048;
    p.settings.SetAirConditions({});
    p.listener.earRadius=.075f;
    p.liveBlock=block;
    p.whole=mode=="cuda";
    auto samples=std::make_shared<std::vector<GpuSample>>((seconds+10)*1000);
    if(gpu) p.samples=samples;
    std::ofstream csv("integrated-"+mode+".csv");
    if(!csv) return 8;
    csv<<"revision,time_s,frame_ms,direct_us,trace_us,age_ms,updates,underruns,dsp_late,callback_late,c0,c1,c2,c3,cpu_pct,rss_KiB,discarded\n";
    int status=0;
    {
        Space space(audioBlock);
        Session session;
        auto& mixer=session.mixer;
        auto& d=space.info;
        if(audio) {
            session.Sync(scene.GetSoundSources());
            for(unsigned i=0;i<4;i++) {
                auto id=session.ids[i];
                p.emitters[i]={id,scene.GetSoundSources().At(id).ToEmitter(p.settings.rayOffset)};
            }
            mixer.master=0;
            mixer.effect=&space;
            session.queue=std::make_unique<Playout>(mixer,audioBlock,audioBlock==512?3:4);
            auto err=session.device.Start(mixer,*session.queue,audioBlock);
            if(!err.empty()) throw std::runtime_error(err);
        }
        auto zero=Clock::now(),last=zero;
        const auto cpu0=cpu();
        std::cerr<<"GL "<<glGetString(GL_RENDERER)<<" startup_s "<<std::chrono::duration<double>(zero-init).count()<<'\n';
        while(!glfwWindowShouldClose(window)) {
            const auto start=Clock::now();
            const double t=std::chrono::duration<double>(start-zero).count();
            if(t>=seconds+3) break;
            const float u=float(t-3);
            p.listener.headCenter={3*std::sin(.4f*u),1.5f,.15f};
            p.listener.right={std::cos(u),0,std::sin(u)};
            p.listener.forward={p.listener.right.z,0,-p.listener.right.x};
            auto& cam=IntegratedProbe::camera(scene);
            cam.SetPosition(p.listener.headCenter);
            cam.SetTarget(p.listener.headCenter+p.listener.forward);
            cam.SetAspectRatio(1280.f/720);
            p.captured=start;
            if(++p.revision>=samples->size()) return 9;
            if(audio) {
                p.emitters[0].emitter.position.z=.6f*std::sin(1.2f*u);
                space.Submit(p);
            }
            FrameSubmission sub;
            IntegratedProbe::submit(scene,sub);
            sub.time=float(t);
            sub.deltaTime=std::chrono::duration<float>(start-last).count();
            sub.clearInfo.viewport={0,0,1280,720};
            renderer.BeginFrame(sub);
            for(auto& item:sub.objects) renderer.SubmitDraw(item);
            renderer.EndFrame();
            glFinish();
            glfwSwapBuffers(window);
            glfwPollEvents();
            auto end=Clock::now();
            csv<<p.revision<<','<<u<<','<<std::chrono::duration<double,std::milli>(end-last).count()
               <<','<<d.directUs.load()<<','<<d.traceUs.load()<<','<<d.ageMs[0].load()<<','<<d.updates.load()
               <<','<<mixer.underruns.load()<<','<<mixer.misses.load()<<','<<(audio?session.queue->late.load():0);
            for(unsigned i=0;i<4;i++) csv<<','<<mixer.Cursor(i);
            csv<<','<<(cpu()-cpu0)*100/std::max(.001,t)/std::max(1u,std::thread::hardware_concurrency())
               <<','<<memory()<<','<<d.discarded.load()<<'\n';
            last=end;
            if(d.error) return 10;
        }
        session.device.Stop();
        if(audio && (mixer.active!=4 || !d.updates || mixer.underruns || session.queue->late || mixer.misses)) status=11;
    }
    if(gpu) {
        std::ofstream out("credits-"+mode+".csv");
        out<<"revision,gpu_ms,kernel_ms,h2d_ms,reset_ms,d2h_ms,scene_ms\n";
        for(auto& x:*samples) if(x.revision)
            out<<x.revision<<','<<x.total<<','<<x.kernel<<','<<x.h2d<<','<<x.reset<<','<<x.d2h<<','<<x.scene<<'\n';
    }
    renderer.Shutdown();
    return status;
}
}
int main(int argc,char** argv) try {
    if(argc<3 || argc>5) return 1;
    std::string mode=argv[1];
    if(mode!="render" && mode!="cpu" && mode!="cuda" && mode!="budget") return 1;
    unsigned sec=std::stoul(argv[2]);
    if(!sec || sec>600 || !glfwInit()) return 2;
    glfwWindowHint(GLFW_VISIBLE,GLFW_FALSE);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR,4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR,3);
    glfwWindowHint(GLFW_OPENGL_PROFILE,GLFW_OPENGL_CORE_PROFILE);
    auto* w=glfwCreateWindow(1280,720,"PRS validation",nullptr,nullptr);
    if(!w) return 3;
    glfwMakeContextCurrent(w);
    glfwSwapInterval(0);
    if(!gladLoadGLLoader(reinterpret_cast<GLADloadproc>(glfwGetProcAddress))) return 3;
    const unsigned audioBlock=argc==5?std::stoul(argv[4]):MaxBlock;
    if (audioBlock!=MaxBlock && audioBlock!=512) return 1;
    int code=run(w,mode,sec,argc>=4?std::stoul(argv[3]):(mode=="budget"?Snapshot{}.liveBlock:128u),audioBlock);
    glfwDestroyWindow(w);
    glfwTerminate();
    return code;
} catch(const std::exception& e) {std::cerr<<e.what(); return 12;}
