#include "acoustics/SoundSources.h"
#include "scene/LightEnvironment.h"

#include <atomic>
#include <limits>
#include <stdexcept>

namespace acoustics {

SourceId SoundSources::Add(SoundSource source) {
    static std::atomic<uint64_t> next{1};
    const auto id = next.fetch_add(1, std::memory_order_relaxed);
    if (id > std::numeric_limits<SourceId>::max())
        throw std::overflow_error("Acoustic source ID space exhausted");
    entries_.emplace(static_cast<SourceId>(id), std::move(source));
    initialized_ = true;
    return static_cast<SourceId>(id);
}

void SoundSources::ImportLightsOnce(const LightEnvironment& lights) {
    if (initialized_) return;
    initialized_ = true;
    auto copy = [this](const auto& light) {
        SoundSource source;
        source.name = light.name.empty() ? "Source " + std::to_string(size() + 1) : light.name;
        source.enabled = light.enabled;
        source.position = light.position;
        source.intensity = light.intensity;
        source.color = light.color;
        return source;
    };
    for (const auto& point : lights.GetPointLights()) Add(copy(point));
    for (const auto& spot : lights.GetSpotLights()) {
        auto source = copy(spot);
        source.pattern = Source::Pattern::Cone;
        source.direction = spot.direction;
        source.coneInnerDeg = spot.cone.innerDeg;
        source.coneOuterDeg = spot.cone.outerDeg;
        Add(std::move(source));
    }
}

} // namespace acoustics
