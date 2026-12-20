#pragma once
#include "acoustics/AudioEngine.h"
#include "acoustics/SoundSources.h"
#include <map>
#include <stdexcept>

namespace acoustics {

struct IdentifiedSource {
    SourceId id;
    Source emitter;
};

struct SourceResponse {
    Echogram echogram;
    TraceStats stats{};

    explicit SourceResponse(float duration, float rate = 48000.0f) : echogram(duration, rate) {}

    [[nodiscard]] bool HasEnergy() const;

    // Keep the relative gain across the entire mix. Synthesize only on demand.
    [[nodiscard]] SynthResult Impulse() const {
        AudioEngine::SynthOptions options;
        options.peakNormalize = false;
        return AudioEngine::SynthesizeImpulseResponse(echogram, options);
    }
};

using SourceResponses = std::map<SourceId, SourceResponse>;

// Only audio and completed responses enter this stage. Clips may be shared.
[[nodiscard]] ConvolveResult MixResponses(
    const SourceResponses& responses, const std::map<SourceId, const MonoAudio*>& clips);

// Run the selected kernel once per emitter, sharing the simulator's BVH and
// device resources. The singleton's kernel index is always zero, so key the
// seed by persistent identity, independent of order, muting and solo playback.
inline TraceStats TraceSources(const Simulator& simulator,
                               const std::vector<IdentifiedSource>& sources,
                               const Receiver& listener, Echogram& combined,
                               SourceResponses& responses, const Settings& settings,
                               std::vector<RayDebugSegment>* debug = nullptr) {
    responses.clear();
    for (const auto& source : sources) {
        if (!source.id || !responses.try_emplace(source.id, settings.maxDuration, combined.sampleRate).second)
            throw std::invalid_argument("Invalid or duplicate acoustic source ID");
    }
    if (sources.size()==1) {
        // Preserve both outputs without clearing and adding a full zero buffer.
        auto& response=responses.begin()->second;
        const auto& source=sources.front();
        auto cfg=settings;
        cfg.randomSeed ^= (source.id - 1u) * 0x9e3779b9u;
        response.stats=simulator.Run({source.emitter},listener,response.echogram,cfg,debug);
        combined=response.echogram;
        return response.stats;
    }
    combined.Clear();
    if (debug) debug->clear();
    TraceStats total{};
    std::vector<RayDebugSegment> paths;
    for (const auto& source : sources) {
        auto& result = responses.at(source.id);
        auto cfg = settings;
        cfg.randomSeed ^= (source.id - 1u) * 0x9e3779b9u;
        result.stats = simulator.Run({source.emitter}, listener, result.echogram, cfg,
                                     debug ? &paths : nullptr);
        total += result.stats;
        combined.MergeFrom(result.echogram);
        if (debug) debug->insert(debug->end(), paths.begin(), paths.end());
    }
    return total;
}

} // namespace acoustics
