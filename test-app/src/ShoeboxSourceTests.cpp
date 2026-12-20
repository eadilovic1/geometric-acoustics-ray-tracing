#include "ShoeboxAcousticsScene.h"
#include "acoustics/AudioEngine.h"

#include <iostream>
#include <iterator>
#include <set>

int main() {
    ShoeboxAcousticsScene scene;
    auto& sources = scene.GetSoundSources();
    std::set<std::string> expected{
        "assets/audio/ljubi_se_istok_i_zapad.wav", "assets/audio/mjerkam_te.wav",
        "assets/audio/romanija.wav", "assets/audio/zastave.wav"
    };
    if (sources.size() != expected.size()) return 1;

    unsigned west = 0, cones = 0;
    for (const auto& [id, source] : sources) {
        acoustics::MonoAudio dry;
        if (!id || !source.enabled || source.intensity <= 0 ||
            !expected.erase(source.dryWavPath) ||
            !acoustics::AudioEngine::ReadMonoWav(source.dryWavPath, dry).ok ||
            dry.sampleRate != 48000 || dry.samples.size() != 1440000) {
            std::cerr << "Invalid demo source " << id << " " << source.dryWavPath << '\n';
            return 1;
        }
        west += source.position.x < 0;
        cones += source.pattern == acoustics::Source::Pattern::Cone;
    }
    if (west != 2 || cones != 1) return 1;

    const auto first = sources.begin()->first;
    sources.At(first).position = {1, 2, 3};
    const auto last = std::prev(sources.end())->first;
    sources.Remove(last);
    scene.SetValidationPreset(ShoeboxAcousticsScene::ValidationPreset::Right);
    if (sources.size() != 3 || sources.At(first).position != glm::vec3(1, 2, 3)) return 1;
    std::cout << "PASS Shoebox four full WAVs and source independence across presets\n";
}
