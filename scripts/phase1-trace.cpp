// Interleaved comparison on the phase 0/1 workload. Build from the project root.
#include "acoustics/SourceResponses.h"
#include <chrono>
#include <iostream>
#include <stdexcept>
using namespace acoustics;
using Clock = std::chrono::steady_clock;

int main() {
    AcousticMaterialLibrary materials;
    auto wall = materials.RegisterMaterial({"Diffuse",OctaveBands(.2f),1.f});
    AcousticSceneGeometry room;
    room.AddShoeboxRoom({10,3,8},wall,wall,wall,{0,1.5f,0});
    BVH tree;
    tree.Build(room);
    Simulator sim(tree,materials);
    Receiver receiver;
    receiver.headCenter={0,1.5f,1};
    Settings cfg;
    cfg.enableDirectSound=true;
    cfg.SetAirConditions({});
    Source source;
    source.position={-1.5f,1.5f,-1.5f};
    const std::vector<Source> emitters{source};
    const std::vector<IdentifiedSource> tagged{{1,source}};
    auto ms=[](auto t) {return std::chrono::duration<double,std::milli>(Clock::now()-t).count();};
    std::cout<<"iteration,mode,total_ms,structure_ms,emitted\n";
    for (int rep=0;rep<=12;rep++) {
        Echogram reference(cfg.maxDuration);
        for (int index=0;index<3;index++) {
            // Rotate order and reverse every other triplet.
            const int mode=(rep+(rep/3%2 ? 2-index : index))%3;
            Echogram result(cfg.maxDuration);
            std::vector<RayDebugSegment> paths;
            SourceResponses responses;
            TraceStats stats;
            double overhead=0;
            auto start=Clock::now();
            if (mode==0) {
                stats=sim.Run(emitters,receiver,result,cfg,&paths);
            } else if (mode==1) {
                auto& entry=responses.try_emplace(1,cfg.maxDuration).first->second;
                result.Clear();
                std::vector<RayDebugSegment> temp;
                overhead=ms(start);
                auto settings=cfg;
                entry.stats=sim.Run({source},receiver,entry.echogram,settings,&temp);
                auto endTrace=Clock::now();
                stats+=entry.stats;
                result.MergeFrom(entry.echogram);
                paths.insert(paths.end(),temp.begin(),temp.end());
                overhead+=ms(endTrace);
            } else {
                stats=TraceSources(sim,tagged,receiver,result,responses,cfg,&paths);
            }
            auto total=ms(start);
            if (!index) reference=result;
            for (size_t i=0;i<reference.BinCount();i++) {
                if (result.left[i].values!=reference.left[i].values ||
                    result.right[i].values!=reference.right[i].values)
                    throw std::runtime_error("Echo mismatch");
            }
            if (stats.emitted!=50000) return 1;
            std::cout<<rep<<','<<mode<<','<<total<<','<<overhead<<','<<stats.emitted<<std::endl;
        }
    }
}
