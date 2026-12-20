// Standalone Release diagnostic. Include WavIo once to time internal PCM preparation without playback.
#include "../src/opengl/acoustics/WavIo.cpp"
#include "acoustics/SourceResponses.h"
#include <fstream>
#include <chrono>
#include <iostream>
#include <stdexcept>
using namespace acoustics;
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point t){
    return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}
int main(){
    AcousticMaterialLibrary mats;
    auto wall=mats.RegisterMaterial({"Diffuse",OctaveBands(.2f),1.f});
    AcousticSceneGeometry room;
    room.AddShoeboxRoom({10,3,8},wall,wall,wall,{0,1.5f,0});
    BVH bvh;
    bvh.Build(room);
    Simulator sim(bvh,mats);
    Receiver listener;
    listener.headCenter={0,1.5f,1};
    Settings cfg;
    cfg.enableDirectSound=true;
    cfg.SetAirConditions({});
    const std::string names[]={"ljubi_se_istok_i_zapad","mjerkam_te","romanija","zastave"};
    std::ofstream csv("build/phase1/results.csv");
    csv.precision(10);
    csv<<"seconds,n,iteration,emitted,trace_ms,metrics_ms,wav_ms,ir_ms,conv_ms,mix_ms,pcm_ms,total_ms,bytes"<<std::endl;
    for(int iteration=0;iteration<=3;iteration++) for(int seconds:{5,30}) for(int n:{1,4}){
        std::vector<IdentifiedSource> sources(n);
        SourceResponses responses;
        for(int i=0;i<n;i++) sources[i]={SourceId(i+1),Source{.position={float(i)-1.5f,1.5f,-1.5f}}};
        Echogram all(cfg.maxDuration);
        std::vector<RayDebugSegment> debug;
        auto start=Clock::now();
        auto stats=TraceSources(sim,sources,listener,all,responses,cfg,&debug);
        if(stats.emitted!=n*cfg.raysPerSource) return 3;
        double initial=elapsed(start);
        auto t=Clock::now();
        auto metrics=RoomMetrics::Compute(all);
        double metric=elapsed(t),wav=0,ir=0,conv=0,mix=0;
        StereoAudio out;
        std::vector<MonoAudio> dry(n);
        for(int i=0;i<n;i++){
            auto path="assets/audio/"+names[i]+(seconds==5?"_5s.wav":".wav");
            t=Clock::now();
            auto status=AudioEngine::ReadMonoWav(path,dry[i]);
            wav+=elapsed(t);
            if(!status.ok) throw std::runtime_error(status.message);
            std::cerr<<path<<" "<<dry[i].samples.size()<<" @ "<<dry[i].sampleRate<<" IR "<<all.left.size()<<std::endl;
            t=Clock::now();
            auto h=responses.at(i+1).Impulse();
            ir+=elapsed(t);
            if(!h.ok) throw std::runtime_error(h.message);
            t=Clock::now();
            auto wet=AudioEngine::Convolve(dry[i],h.audio);
            conv+=elapsed(t);
            if(!wet.ok) throw std::runtime_error(wet.message);
            t=Clock::now();
            if(!i) out=std::move(wet.audio);
            else {
                auto count=std::max(out.left.size(),wet.audio.left.size());
                out.left.resize(count);
                out.right.resize(count);
                for(size_t j=0;j<wet.audio.left.size();j++){
                    out.left[j]+=wet.audio.left[j];
                    out.right[j]+=wet.audio.right[j];
                }
            }
            mix+=elapsed(t);
        }
        t=Clock::now();
        StereoWavFormat format;
        if(!PrepareStereoWav(out,format).ok) return 2;
        std::ostringstream stream(std::ios::binary);
        WriteStereoPcm16(stream,out,format);
        auto bytes=std::move(stream).str();
        double pcm=elapsed(t), total=elapsed(start);
        csv<<seconds<<','<<n<<','<<iteration<<','<<stats.emitted;
        for(double ms:{initial,metric,wav,ir,conv,mix,pcm,total}) csv<<','<<ms;
        csv<<','<<bytes.size()<<std::endl;
    }
}
