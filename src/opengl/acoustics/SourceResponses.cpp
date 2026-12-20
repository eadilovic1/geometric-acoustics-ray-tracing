#include "acoustics/SourceResponses.h"

#include <algorithm>
#include <cmath>

namespace acoustics {

bool SourceResponse::HasEnergy() const {
    const auto positive = [](const OctaveBands& bin) {
        for (size_t band = 0; band < OctaveBands::Count; ++band)
            if (std::isfinite(bin[band]) && bin[band] > 0.0f) return true;
        return false;
    };
    return std::any_of(echogram.left.begin(), echogram.left.end(), positive) ||
           std::any_of(echogram.right.begin(), echogram.right.end(), positive);
}

ConvolveResult MixResponses(const SourceResponses& responses,
                            const std::map<SourceId, const MonoAudio*>& clips) {
    StereoAudio mix;
    for (const auto& [id, response] : responses) {
        if (!response.HasEnergy()) continue;
        const auto clip = clips.find(id);
        if (clip == clips.end() || !clip->second)
            return {{}, false, "Missing audio for source " + std::to_string(id)};
        const auto impulse = response.Impulse();
        if (!impulse.ok) return {{}, false, impulse.message};
        auto wet = AudioEngine::Convolve(*clip->second, impulse.audio);
        if (!wet.ok) return wet;
        if (mix.left.empty()) {
            mix = std::move(wet.audio);
            continue;
        }
        if (mix.sampleRate != wet.audio.sampleRate)
            return {{}, false, "Incompatible response sample rates"};
        const size_t frames = std::max(mix.left.size(), wet.audio.left.size());
        mix.left.resize(frames);
        mix.right.resize(frames);
        for (size_t i = 0; i < wet.audio.left.size(); ++i) {
            mix.left[i] += wet.audio.left[i];
            mix.right[i] += wet.audio.right[i];
        }
    }
    if (mix.left.empty()) return {{}, false, "No audible source reached the listener."};
    return {std::move(mix), true, {}};
}

} // namespace acoustics
