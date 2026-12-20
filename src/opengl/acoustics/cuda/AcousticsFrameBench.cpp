#include "CudaFrames.h"
#include "acoustics/RoomMetrics.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <thread>

using namespace acoustics;
using namespace acoustics::live;
namespace {
using namespace std::chrono_literals;
using Outputs=std::array<std::unique_ptr<Echogram>,Capacity>;
double ms(Clock::time_point t) {
    return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}
void check(bool ok,const char* message) {
    if (!ok) throw std::runtime_error(message);
}
std::shared_ptr<Model> load(const std::string& name,const char* file) {
    auto m=std::make_shared<Model>();
    if (name=="simple") {
        m->geometry.AddShoeboxRoom({20,4,10},0,0,0,{0,2,0});
    } else {
        std::ifstream f(file);
        glm::vec3 a,b,c;
        unsigned id;
        const unsigned n=name=="full" ? 49944 : 110;
        for (unsigned i=0;i<n;i++) {
            f>>a.x>>a.y>>a.z>>b.x>>b.y>>b.z>>c.x>>c.y>>c.z>>id;
            check(bool(f) && id<m->materials.Count(),"Invalid geometry or material mapping");
            m->geometry.AddTriangle(a,b,c,id);
        }
        m->geometry.Finalize();
    }
    return m;
}
Snapshot snapshot(std::shared_ptr<Model> model,unsigned count,unsigned rays) {
    Snapshot p;
    p.model=model;
    p.settings.backend=ExecutionBackend::Cuda;
    p.settings.UseOptimizedCuda();
    p.settings.externalDirect=p.settings.enableDirectSound=p.settings.enableTransmission=true;
    p.settings.raysPerSource=rays;
    p.settings.SetAirConditions({});
    p.listener.earRadius=.075f;
    const glm::vec3 pos[]={{-2.6f,1.6f,-.4f},{-7.8f,1.5f,1.8f},{3.2f,1.6f,0},{5.3f,2.3f,2.3f}};
    for(unsigned i=0;i<count;i++) {
        auto& item=p.emitters[i];
        item.id=i+1;
        auto& src=item.emitter;
        src.position=pos[i%4];
        if (i>=4) src.position.z-=1;
        src.power=OctaveBands(i%4==3 ? 6.f : i%4==1 ? 3.5f : 4.f);
        if (i%4==3) {
            src.pattern=Source::Pattern::Cone;
            src.direction=glm::normalize(glm::vec3(-.5f,1.3f,0)-src.position);
            src.coneInnerAngleDeg=22;
            src.coneOuterAngleDeg=50;
        }
    }
    return p;
}
void movePose(Snapshot& p,float t) {
    p.listener.headCenter={3*std::sin(t*.4f),1.5f,.15f};
    p.listener.right={std::cos(t),0,std::sin(t)};
    p.listener.forward={p.listener.right.z,0,-p.listener.right.x};
    p.emitters[0].emitter.position.z=.6f*std::sin(1.2f*t);
    ++p.revision;
    p.captured=Clock::now();
}
struct Logs {
    std::ofstream raw{"frames.csv"},updates{"updates.csv"},motion{"motion.csv"};
    Logs() {
        check(raw && updates && motion,"CSV open");
        raw<<"scene,sources,rays,mode,block,bounces,rep,update,frame,slot,offset,batch,next,kernel_ms,h2d_ms,reset_ms,d2h_ms,gpu_ms,over,scene_span_ms,scene_upload_host_ms,submit_ms,worker_ms,bytes,tx,uploaded_bytes,cleared_bytes,steps,alive,segments,hits,download\n";
        updates<<"scene,sources,rays,mode,block,bounces,rep,update,frames,gpu_ms,e2e_ms,simulated_60hz_ms,energy,rt60_L,rt60_R,relative_l1\n";
        motion<<"frame,elapsed_ms,revision,age_ms,updates,gpu_frames,over,discarded,direct,rebuilds\n";
    }
};
// Independent comparison against an unsliced launch for the identical frozen pose.
double compare(const Snapshot& p,const BVH& tree,Outputs& result,unsigned count) {
    Simulator sim(tree,p.model->materials);
    double worst=0;
    for(unsigned i=0;i<count;i++) {
        auto cfg=p.settings;
        cfg.randomSeed^=(p.emitters[i].id-1)*0x9e3779b9u;
        Echogram expected;
        auto st=sim.Run({p.emitters[i].emitter},p.listener,expected,cfg);
        check(st.emitted==cfg.raysPerSource,"Reference emission");
        for(unsigned ear=0;ear<2;ear++) for(unsigned k=0;k<7;k++) {
            auto& a=ear?expected.right:expected.left;
            auto& b=ear?result[i]->right:result[i]->left;
            double diff=0,energy=0;
            for(unsigned t=0;t<a.size();t++) {
                diff+=std::abs(a[t][k]-b[t][k]);
                energy+=a[t][k];
            }
            check(diff<=1e-9+2e-4*energy,"Temporal slice drift");
            worst=std::max(worst,diff/std::max(1e-9,energy));
        }
    }
    return worst;
}
float run(Logs& logs,const std::string& name,std::shared_ptr<Model> model,unsigned n,unsigned rays,
          bool adaptive,bool refine=false,unsigned block=128,bool wave=false,int poses=0,unsigned bounces=50,unsigned target=700,bool legacy=false,bool fixed=false) {
    std::vector<float> costs;
    auto p=snapshot(model,n,rays);
    p.whole=!wave;
    p.targetUs=target; p.legacyWave=legacy;
    p.settings.cudaBlockSize=block;
    p.settings.maxBounces=bounces;
    auto tree=std::make_shared<BVH>();
    tree->Build(model->geometry);
    Outputs out;
    const auto cold=Clock::now();
    acoustics::cuda::Frames frames;
    const auto key=name+","+std::to_string(n)+","+std::to_string(rays)+","+
        (wave?"wave":refine?"near_limit":adaptive?"adaptive":"whole")+","+std::to_string(block)+","+std::to_string(bounces);
    const int repeats=poses ? poses : refine ? 32 : adaptive && name=="full" && n==4 && rays==2048 ? 64 : 5;
    // -1 cold, 0 warm-up, 1..3 measured repetitions.
    for(int rep=-1;rep<=3;rep++) for(int u=0;u<=(rep>0?repeats-1:0);u++) {
        movePose(p,fixed || rep<=0?0.f:float(u)*6/repeats);
        auto begin=rep<0 ? cold : Clock::now();
        frames.Begin(p,tree);
        double gpu=0,simulated=0;
        unsigned slices=0, emitted=0;
        std::array<unsigned,Capacity> offsets{};
        for(;;) {
            const auto t=Clock::now();
            const auto c=wave?frames.Wave(out):frames.Step(out,adaptive);
            const double worker=ms(t);
            emitted+=c.rays;
            if (!wave) {
                check(c.slot<n && offsets[c.slot]==c.offset && c.rays,"Duplicate or missing slice");
                offsets[c.slot]+=c.rays;
            } else if (c.downloaded) offsets.at(c.slot)+=rays;
            gpu+=c.gpu;
            if (rep>0) costs.push_back(c.gpu);
            simulated+=c.complete ? worker : std::max(1000./60,worker);
            logs.raw<<key<<','<<rep<<','<<u<<','<<++slices<<','<<c.slot<<','<<c.offset<<','<<c.rays<<','
                <<c.next<<','<<c.kernel<<','<<c.h2d<<','<<c.reset<<','<<c.d2h<<','<<c.gpu<<','<<c.budgetMiss
                <<','<<c.scene<<','<<c.setup<<','<<c.submit<<','<<worker<<','<<c.bytes<<','<<c.transmissions<<','<<c.uploaded<<','<<c.cleared
                <<','<<c.steps<<','<<c.alive<<','<<c.segments<<','<<c.hits<<','<<c.downloaded<<'\n';
            if(c.complete) break;
        }
        double e2e=ms(begin);
        check(emitted==n*rays,"Population mismatch");
        Echogram sum;
        for(unsigned i=0;i<n;i++) {
            check(offsets[i]==rays,"Incomplete source");
            sum.MergeFrom(*out[i]);
        }
        double energy=0;
        for(auto* channel:{&sum.left,&sum.right}) for(auto& bin:*channel)
            for(unsigned k=0;k<7;k++) {
                check(std::isfinite(bin[k]) && bin[k]>=0,"Invalid energy");
                energy+=bin[k];
            }
        auto metrics=RoomMetrics::Compute(sum);
        auto rt=[](const ChannelMetrics& ch) {
            auto m=ch.MidFrequencyRt60();
            return m.IsValid()?std::to_string(m.value):"NA";
        };
        logs.updates<<key<<','<<rep<<','<<u<<','<<slices<<','<<gpu<<','<<e2e<<','<<simulated<<','
            <<energy<<','<<rt(metrics.left)<<','<<rt(metrics.right)<<',';
        if(u==0 || (wave && u==repeats-1)) logs.updates<<compare(p,*tree,out,n);
        else logs.updates<<"NA";
        logs.updates<<std::endl;
        logs.raw.flush();
    }
    std::sort(costs.begin(),costs.end());
    return costs[costs.size()*95/100];
}
void liveTest(Logs& logs,std::shared_ptr<Model> model,unsigned block=128,unsigned target=700,
              unsigned seconds=10,bool legacy=false) {
    auto p=snapshot(model,4,2048);
    p.liveBlock=block;
    p.targetUs=target;
    p.legacyWave=legacy;
    p.samples=std::make_shared<std::vector<GpuSample>>(60*seconds+1);
    {
    Space space;
    auto& d=space.info;
    float input[MaxBlock]{1}, output[MaxBlock*2]{};
    auto zero=Clock::now(),audio=zero;
    for(unsigned frame=0;frame<60*seconds;frame++) {
        std::this_thread::sleep_until(zero+std::chrono::microseconds(frame*1000000LL/60));
        const float t=frame/60.f;
        movePose(p,t);
        auto& cone=p.emitters[3].emitter;
        cone.direction=glm::normalize(glm::vec3(-1.f,.2f*std::sin(t),std::cos(t)));
        space.Submit(p);
        if(Clock::now()>=audio) {
            for(unsigned i=0;i<4;i++) {
                space.Process(i,p.emitters[i].id,input,output,MaxBlock,frame==0);
                for(float v:output) check(std::isfinite(v),"Invalid live output");
            }
            audio+=std::chrono::microseconds(21333);
        }
        check(!d.error,"CUDA live worker failure");
        logs.motion<<frame<<','<<ms(zero)<<','<<d.activeRevision[0].load()<<','<<d.ageMs[0].load()<<','
            <<d.updates.load()<<','<<d.gpuFrames.load()<<','<<d.gpuMisses.load()<<','<<d.discarded.load()
            <<','<<d.directUpdates.load()<<','<<d.rebuilds.load()<<'\n';
    }
    check(d.updates>1 && d.rebuilds==1 && d.gpuFrames>0,"CUDA live updates");
    for(unsigned i=0;i<4;i++) check(d.activeRevision[i]>1,"Missing live IR");
    }
    std::ofstream gpu("active.csv");
    gpu<<"revision,gpu_ms,kernel_ms,h2d_ms,reset_ms,d2h_ms,submit_ms,scene_span_ms,uploaded_bytes,cleared_bytes\n";
    for (const auto& x:*p.samples) if (x.revision)
        gpu<<x.revision<<','<<x.total<<','<<x.kernel<<','<<x.h2d<<','<<x.reset<<','<<x.d2h<<','
           <<x.submit<<','<<x.scene<<','<<x.uploaded<<','<<x.cleared<<'\n';
}
}
int main(int argc,char** argv) try {
    check((argc==2 || argc==3 || argc==6) && CudaAvailable(),"Need CUDA device and path to coupled.tri");
    Logs logs;
    if (argc==6) {
        const std::string mode=argv[2];
        unsigned block=std::stoul(argv[3]),target=std::stoul(argv[4]),seconds=std::stoul(argv[5]);
        check((mode=="ab" || mode=="tune" || mode=="final") && seconds && seconds<=600 &&
              (block==64 || block==128 || block==256) && (target==600 || target==700 || target==750),"Bad sweep");
        auto model=load("full",argv[1]);
        const bool finalRun=mode=="final";
        // At least one trace plus four downloads per update, three repetitions.
        run(logs,"full",model,4,2048,true,false,block,true,finalRun?667:12,50,target,mode=="ab",finalRun);
        liveTest(logs,model,block,target,seconds,mode=="ab");
        if (finalRun) {
            // The functional cache test replaces a used material. Here also exercise
            // a revision change between wave jobs on the same geometry owner.
            auto tree=std::make_shared<BVH>();
            tree->Build(model->geometry);
            auto pose=snapshot(model,4,2048);
            pose.settings.cudaBlockSize=block;
            pose.targetUs=target;
            Outputs output;
            acoustics::cuda::Frames frames;
            std::ofstream cache("cache.csv");
            cache<<"pass,frame,gpu_ms,scene_ms,over,relative_l1\n";
            for (unsigned pass=0;pass<3;pass++) {
                if(pass==1) model->materials.RegisterMaterial({"probe",OctaveBands(.6f),.1f});
                movePose(pose,0);
                frames.Begin(pose,tree);
                unsigned i=0;
                for (;;) {
                    const auto c=frames.Wave(output);
                    cache<<pass<<','<<++i<<','<<c.gpu<<','<<c.scene<<','<<c.budgetMiss<<',';
                    if(i==1) check((pass==2)==(c.scene==0),"Cache invalidation mismatch");
                    if(c.complete) cache<<compare(pose,*tree,output,4);
                    cache<<'\n';
                    if(c.complete) break;
                }
            }
        }
        return 0;
    }
    if (argc==3) {
        const std::string mode=argv[2];
        check(mode=="quick" || mode=="full","Expected quick or full");
        auto m=load("full",argv[1]);
        if (mode=="quick") {
            for (unsigned n:{128,512,2048}) run(logs,"full",m,1,n,false,false,128,false,12);
            run(logs,"full",m,4,2048,true,false,128,false,12);
            run(logs,"full",m,4,2048,false,false,128,false,12);
            for (unsigned block:{64,128,256}) run(logs,"full",m,4,2048,true,false,block,true,12);
            liveTest(logs,m);
        } else {
            for (auto name:{"simple","coupled"}) run(logs,name,load(name,argv[1]),4,2048,true,false,128,true);
            for (unsigned n:{1,2,4,8}) run(logs,"full",m,n,2048,true,false,128,true,n==4?64:5);
            for (unsigned rays:{512,1024,4096,8192,16384,50000})
                run(logs,"full",m,4,rays,true,false,128,true);
            for (unsigned limit:{12,25,75})
                run(logs,"full",m,4,2048,true,false,128,true,5,limit);
        }
        std::cout<<"PASS "<<mode<<" wave comparison\n";
        return 0;
    }
    for(auto name:{"simple","coupled","full"}) {
        auto model=load(name,argv[1]);
        run(logs,name,model,4,2048,true);
        if (std::string(name)!="full") continue;
        float nearest=1e9f;
        unsigned voices=4, budget=1024;
        auto sample=[&](unsigned n,unsigned rays) {
            const float delta=std::abs(run(logs,name,model,n,rays,true)-1.f);
            if (delta<nearest) {
                nearest=delta;
                voices=n;
                budget=rays;
            }
        };
        for (auto n:{1,2,8}) sample(n,2048);
        for (auto rays:{512,1024,4096,8192,16384,50000}) sample(4,rays);
        run(logs,name,model,voices,budget,true,true);
        run(logs,name,model,4,2048,false);
        liveTest(logs,model);
    }
    std::cout<<"PASS CUDA slice parity and live integration\n";
} catch(const std::exception& e) {
    std::cerr<<"FAIL "<<e.what()<<'\n';
    return 1;
}
