#pragma once
#include "acoustics/LiveSpace.h"

namespace acoustics::cuda {
struct FrameCost {
    float scene{}, gpu{}, kernel{}, h2d{}, reset{}, d2h{}, submit{}, setup{};
    unsigned slot{}, rays{}, offset{}, next{}, budgetMiss{};
    uint64_t bytes{}, transmissions{};
    unsigned steps{}, alive{}, uploaded{}, cleared{};
    uint64_t segments{}, hits{};
    bool complete{}, downloaded{};
};

// One stream, one outstanding slice, one immutable pose per accumulation.
// Called only by the trace worker (or the headless benchmark).
class Frames {
    struct State;
    std::unique_ptr<State> state;
public:
    Frames();
    ~Frames();
    void Begin(const live::Snapshot&, std::shared_ptr<const BVH>);
    FrameCost Wave(std::array<std::unique_ptr<Echogram>,live::Capacity>& output);
    FrameCost Step(std::array<std::unique_ptr<Echogram>,live::Capacity>& output, bool adaptive=true);
};
}
