#pragma once

#include "acoustics/AcousticSimulation.h"
#include <algorithm>
#include <map>
#include <string>
#include <utility>

namespace acoustics {

using SourceId = uint32_t; // Zero is reserved for "all sources" in the UI.

struct SoundSource {
    std::string name;
    bool enabled = true;
    Source::Pattern pattern = Source::Pattern::Omni;
    glm::vec3 position{0.0f, 1.5f, 0.0f};
    glm::vec3 direction{0.0f, 0.0f, -1.0f};
    float coneInnerDeg = 22.0f;
    float coneOuterDeg = 50.0f;
    float intensity = 3.5f;
    glm::vec3 color{1.0f, 0.72f, 0.22f};
    std::string dryWavPath = "assets/audio/PhoneSound_5s_mono.wav";
    bool mute = false, solo = false;
    float volume = 1.f;
    bool useCustomWavPath = false;

    [[nodiscard]] Source ToEmitter(float rayOffset, bool solo = false) const {
        Source emitter;
        emitter.pattern = pattern;
        emitter.position = position;
        const float length = glm::length(direction);
        emitter.direction = length > 1e-5f ? direction / length : glm::vec3(0, -1, 0);
        emitter.coneInnerAngleDeg = std::max(0.0f, coneInnerDeg);
        emitter.coneOuterAngleDeg = std::max(emitter.coneInnerAngleDeg, coneOuterDeg);
        emitter.power = OctaveBands((enabled || solo) ? std::max(0.0f, intensity) : 0.0f);
        if (pattern == Source::Pattern::Parallel)
            emitter.position -= emitter.direction * (emitter.emitterRadius + rayOffset);
        return emitter;
    }
};

// Scene-owned. Erasing the last source must not reactivate the legacy import.
class SoundSources {
public:
    SoundSources() = default;
    SoundSources(const SoundSources&) = delete;
    SoundSources& operator=(const SoundSources&) = delete;

    SourceId Add(SoundSource source);
    void Remove(SourceId id) { entries_.erase(id); }
    void ImportLightsOnce(const LightEnvironment& lights);
    SoundSource& At(SourceId id) { return entries_.at(id); }
    const SoundSource& At(SourceId id) const { return entries_.at(id); }
    auto begin() { return entries_.begin(); }
    auto end() { return entries_.end(); }
    auto begin() const { return entries_.begin(); }
    auto end() const { return entries_.end(); }
    auto size() const { return entries_.size(); }
    bool empty() const { return entries_.empty(); }

private:
    bool initialized_ = false;
    std::map<SourceId, SoundSource> entries_;
};

} // namespace acoustics
