#include "acoustics/AcousticGeometry.h"
#include "acoustics/AcousticSimulation.h"
#include "acoustics/AudioEngine.h"
#include "acoustics/SourceResponses.h"
#include "scene/LightEnvironment.h"
#include "acoustics/BVH.h"
#include "acoustics/BandpassFilter.h"
#include "acoustics/CpuCapabilities.h"
#include "acoustics/RoomMetrics.h"
#include "acoustics/SimdMath.h"
#include "acoustics/SimdRng.h"

#if defined(ACOUSTICS_HAS_OPENMP)
#include <omp.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

namespace {

int g_failed = 0;

void Expect(bool condition, const std::string& name) {
    if (condition) {
        std::cout << "PASS " << name << "\n";
        return;
    }
    std::cout << "FAIL " << name << "\n";
    ++g_failed;
}

bool Near(double actual, double expected, double tolerance) {
    return std::isfinite(actual) && std::isfinite(expected) && std::abs(actual - expected) <= tolerance;
}

acoustics::Echogram MakeEchogram(float durationSec, float sampleRate) {
    return acoustics::Echogram(durationSec, sampleRate);
}

void FillBand(std::vector<OctaveBands>& bins, std::size_t band, const std::vector<double>& energy) {
    if (bins.size() < energy.size()) bins.resize(energy.size());
    for (std::size_t i = 0; i < energy.size(); ++i) {
        bins[i][band] = static_cast<float>(energy[i]);
    }
}

std::vector<double> ExponentialEnergy(std::size_t count, double sampleRate, double rt60Sec) {
    const double tau = rt60Sec / std::log(1.0e6);
    std::vector<double> energy(count, 0.0);
    for (std::size_t n = 0; n < count; ++n) {
        energy[n] = std::exp(-static_cast<double>(n) / (sampleRate * tau));
    }
    return energy;
}

bool MonotoneNonIncreasing(const std::vector<double>& values) {
    for (std::size_t i = 1; i < values.size(); ++i) {
        if (!std::isfinite(values[i]) || values[i] > values[i - 1] + 1e-9) return false;
    }
    return !values.empty();
}

void TestBackwardIntegration() {
    auto echogram = MakeEchogram(0.003f, 1000.0f);
    FillBand(echogram.left, 0, {1.0, 2.0, 3.0});
    const auto metrics = acoustics::RoomMetrics::Compute(echogram);
    const auto& decay = metrics.left.bands[0].decay;

    Expect(decay.IsValid(), "backward integration status");
    Expect(decay.backwardEnergy.size() == 3, "backward integration length");
    Expect(Near(decay.backwardEnergy[0], 6.0, 1e-9), "E[0] = 6");
    Expect(Near(decay.backwardEnergy[1], 5.0, 1e-9), "E[1] = 5");
    Expect(Near(decay.backwardEnergy[2], 3.0, 1e-9), "E[2] = 3");
    Expect(Near(decay.levelDb[0], 0.0, 1e-9), "L[0] = 0 dB");
    Expect(Near(decay.levelDb[1], 10.0 * std::log10(5.0 / 6.0), 1e-9), "L[1]");
    Expect(Near(decay.levelDb[2], 10.0 * std::log10(0.5), 1e-9), "L[2]");
    Expect(MonotoneNonIncreasing(decay.levelDb), "short Schroeder curve is monotone");
}

void TestLeadingSilenceDoesNotChangeIntegral() {
    auto echogram = MakeEchogram(0.008f, 1000.0f);
    FillBand(echogram.left, 0, {0.0, 0.0, 0.0, 1.0, 2.0, 3.0});
    const auto metrics = acoustics::RoomMetrics::Compute(echogram);
    const auto& energy = metrics.left.bands[0].decay.backwardEnergy;
    Expect(energy.size() == 3, "leading silence is removed before integration");
    Expect(Near(energy[0], 6.0, 1e-6) && Near(energy[1], 5.0, 1e-6) && Near(energy[2], 3.0, 1e-6),
           "integral after onset matches the active bins");
}

void TestSchroederMonotoneOnExponential() {
    constexpr double kRate = 4000.0;
    const auto energy = ExponentialEnergy(2000, kRate, 0.50);
    auto echogram = MakeEchogram(static_cast<float>(energy.size() / kRate), static_cast<float>(kRate));
    FillBand(echogram.left, 2, energy);
    const auto metrics = acoustics::RoomMetrics::Compute(echogram);
    const auto& decay = metrics.left.bands[2].decay;
    Expect(decay.IsValid(), "exponential Schroeder curve is valid");
    Expect(MonotoneNonIncreasing(decay.backwardEnergy), "backward energy does not grow");
    Expect(MonotoneNonIncreasing(decay.levelDb), "Schroeder level does not grow");
}

void TestRt60AndEdt() {
    constexpr double kRate = 8000.0;
    constexpr double kRt60 = 0.50;
    const auto energy = ExponentialEnergy(static_cast<std::size_t>(kRate * 1.2), kRate, kRt60);
    auto echogram = MakeEchogram(1.2f, static_cast<float>(kRate));
    FillBand(echogram.left, 4, energy);
    const auto metrics = acoustics::RoomMetrics::Compute(echogram);
    const auto& band = metrics.left.bands[4];

    std::cout << "  RT60=" << band.rt60FromT30.value
              << " status=" << acoustics::MetricStatusName(band.rt60FromT30.status)
              << " EDT=" << band.edt.value
              << " status=" << acoustics::MetricStatusName(band.edt.status) << "\n";

    Expect(band.rt60FromT30.IsValid(), "RT60 regression is valid");
    Expect(Near(band.rt60FromT30.value, kRt60, 0.025), "RT60 is within 25 ms of 0.50 s");
    Expect(band.edt.IsValid(), "EDT regression is valid");
    Expect(band.rt60FromT20.IsValid(), "T20 regression is valid");
    Expect(Near(band.rt60FromT20.value, kRt60, 0.025), "T20 matches the same exponential");
    Expect(Near(band.edt.value, kRt60, 0.025), "EDT matches the same exponential");
    Expect(metrics.left.bands[0].rt60FromT30.status == acoustics::MetricStatus::NoEnergy,
           "unused octave band stays invalid");
}

void TestClarityAndDefinition() {
    auto echogram = MakeEchogram(0.15f, 1000.0f);
    std::vector<double> energy(150, 1.0);
    FillBand(echogram.left, 1, energy);
    const auto metrics = acoustics::RoomMetrics::Compute(echogram);
    const auto& band = metrics.left.bands[1];

    Expect(band.c50Db.IsValid() && Near(band.c50Db.value, 10.0 * std::log10(50.0 / 100.0), 1e-4),
           "C50 = 10 log10(50/100)");
    Expect(band.c80Db.IsValid() && Near(band.c80Db.value, 10.0 * std::log10(80.0 / 70.0), 1e-4),
           "C80 = 10 log10(80/70)");
    Expect(band.d50Percent.IsValid() && Near(band.d50Percent.value, 100.0 * 50.0 / 150.0, 1e-4),
           "D50 = 33.333 percent");
}

void TestFractionalClarityWindow() {
    auto echogram = MakeEchogram(0.08f, 250.0f);
    FillBand(echogram.left, 0, std::vector<double>(20, 1.0));
    const auto metrics = acoustics::RoomMetrics::Compute(echogram);
    const auto& band = metrics.left.bands[0];
    Expect(band.c50Db.IsValid() && Near(band.c50Db.value, 10.0 * std::log10(12.5 / 7.5), 1e-4),
           "C50 splits the bin that contains 50 ms");
    Expect(band.d50Percent.IsValid() && Near(band.d50Percent.value, 62.5, 1e-4),
           "D50 uses the same fractional split");
}

void TestDirectSoundOnly() {
    auto echogram = MakeEchogram(0.02f, 1000.0f);
    FillBand(echogram.left, 0, {4.0});
    const auto metrics = acoustics::RoomMetrics::Compute(echogram);
    const auto& band = metrics.left.bands[0];
    Expect(band.d50Percent.IsValid() && Near(band.d50Percent.value, 100.0, 1e-6),
           "D50 is 100 percent when all energy is early");
    Expect(band.c50Db.status == acoustics::MetricStatus::UndefinedRatio,
           "C50 is invalid when late energy is zero");
    Expect(!band.rt60FromT30.IsValid() && band.rt60FromT30.value == 0.0,
           "a single impulse does not invent an RT60");
}

void TestEmptyAndInvalidInput() {
    auto empty = MakeEchogram(0.05f, 1000.0f);
    empty.left.clear();
    empty.right.clear();
    const auto emptyMetrics = acoustics::RoomMetrics::Compute(empty);
    Expect(emptyMetrics.left.bands[0].decay.status == acoustics::MetricStatus::EmptyInput,
           "empty left channel");
    Expect(emptyMetrics.right.bands[6].rt60FromT30.status == acoustics::MetricStatus::EmptyInput,
           "empty right channel");

    auto invalidRate = MakeEchogram(0.01f, 1000.0f);
    invalidRate.left[0][0] = 1.0f;
    invalidRate.sampleRate = 0.0f;
    const auto rateMetrics = acoustics::RoomMetrics::Compute(invalidRate);
    Expect(rateMetrics.left.bands[0].decay.status == acoustics::MetricStatus::InvalidSampleRate,
           "zero sample rate is rejected");

    auto nonFinite = MakeEchogram(0.01f, 1000.0f);
    nonFinite.left[0][3] = std::numeric_limits<float>::quiet_NaN();
    const auto finiteMetrics = acoustics::RoomMetrics::Compute(nonFinite);
    Expect(finiteMetrics.left.bands[3].decay.status == acoustics::MetricStatus::NonFiniteInput,
           "NaN energy is rejected");
    Expect(finiteMetrics.left.bands[0].decay.status == acoustics::MetricStatus::NoEnergy,
           "a finite empty band stays NoEnergy beside NaN");

    auto negative = MakeEchogram(0.01f, 1000.0f);
    negative.left[0][2] = -5.0f;
    const auto negativeMetrics = acoustics::RoomMetrics::Compute(negative);
    Expect(negativeMetrics.left.bands[2].decay.status == acoustics::MetricStatus::NoEnergy,
           "negative energy is treated as no energy");
}

void TestInsufficientDynamicRange() {
    auto echogram = MakeEchogram(0.10f, 4000.0f);
    const double tau = 0.10 / 2.763102111592854;
    std::vector<double> energy(400);
    for (std::size_t n = 0; n < energy.size(); ++n) {
        energy[n] = std::exp(-static_cast<double>(n) / (4000.0 * tau));
    }
    FillBand(echogram.right, 5, energy);
    const auto metrics = acoustics::RoomMetrics::Compute(echogram);
    const auto& band = metrics.right.bands[5];
    Expect(band.rt60FromT30.status == acoustics::MetricStatus::InsufficientDynamicRange,
           "12 dB decay cannot support a T30 estimate");
    Expect(!band.rt60FromT30.IsValid() && band.rt60FromT30.value == 0.0,
           "insufficient range does not return a fake RT60");
    Expect(metrics.left.bands[5].decay.status == acoustics::MetricStatus::NoEnergy,
           "the untouched ear stays empty");
}

void TestNoiseFloor() {
    constexpr double kRate = 4000.0;
    constexpr double kRt60 = 0.40;
    auto energy = ExponentialEnergy(static_cast<std::size_t>(kRate), kRate, kRt60);
    for (double& sample : energy) sample += 1.0e-6;

    auto recoverable = MakeEchogram(1.0f, static_cast<float>(kRate));
    FillBand(recoverable.left, 0, energy);
    const auto recovered = acoustics::RoomMetrics::Compute(recoverable);
    const auto& recoveredBand = recovered.left.bands[0];
    std::cout << "  noise-floor RT60=" << recoveredBand.rt60FromT30.value
              << " status=" << acoustics::MetricStatusName(recoveredBand.rt60FromT30.status) << "\n";
    Expect(recoveredBand.rt60FromT30.IsValid() && Near(recoveredBand.rt60FromT30.value, kRt60, 0.04),
           "flat floor 60 dB down is removed before T30");

    auto limitedEnergy = ExponentialEnergy(static_cast<std::size_t>(kRate), kRate, kRt60);
    for (double& sample : limitedEnergy) sample += 1.0e-2;
    auto limited = MakeEchogram(1.0f, static_cast<float>(kRate));
    FillBand(limited.right, 0, limitedEnergy);
    const auto limitedMetrics = acoustics::RoomMetrics::Compute(limited);
    Expect(limitedMetrics.right.bands[0].rt60FromT30.status == acoustics::MetricStatus::InsufficientDynamicRange,
           "floor only 20 dB down does not support T30");
}

void TestChannelIndependence() {
    constexpr double kRate = 8000.0;
    auto echogram = MakeEchogram(1.2f, static_cast<float>(kRate));
    FillBand(echogram.left, 1, ExponentialEnergy(static_cast<std::size_t>(kRate * 1.2), kRate, 0.40));
    FillBand(echogram.right, 1, ExponentialEnergy(static_cast<std::size_t>(kRate * 1.2), kRate, 0.80));
    const auto metrics = acoustics::RoomMetrics::Compute(echogram);

    std::cout << "  L=" << metrics.left.bands[1].rt60FromT30.value
              << " R=" << metrics.right.bands[1].rt60FromT30.value << "\n";
    Expect(metrics.left.bands[1].rt60FromT30.IsValid() && metrics.right.bands[1].rt60FromT30.IsValid(),
           "both ears produce an RT60");
    Expect(Near(metrics.left.bands[1].rt60FromT30.value, 0.40, 0.03), "left RT60 is 0.40 s");
    Expect(Near(metrics.right.bands[1].rt60FromT30.value, 0.80, 0.03), "right RT60 is 0.80 s");
    Expect(std::abs(metrics.left.bands[1].rt60FromT30.value - metrics.right.bands[1].rt60FromT30.value) > 0.25,
           "left and right RT60 stay independent");
    Expect(Near(metrics.left.bands[1].edt.value, 0.40, 0.03) && Near(metrics.right.bands[1].edt.value, 0.80, 0.03),
           "EDT is also independent per ear");
}

void TestBroadbandMetrics() {
    constexpr double kRate = 4000.0;
    auto echogram = MakeEchogram(1.2f, static_cast<float>(kRate));
    const auto energy1 = ExponentialEnergy(static_cast<std::size_t>(kRate * 1.2), kRate, 0.50);
    const auto energy2 = ExponentialEnergy(static_cast<std::size_t>(kRate * 1.2), kRate, 0.50);
    FillBand(echogram.left, 2, energy1);
    FillBand(echogram.left, 3, energy2);

    const auto metrics = acoustics::RoomMetrics::Compute(echogram);
    const auto& overall = metrics.left.overall;
    Expect(overall.decay.IsValid(), "broadband decay is valid");
    Expect(MonotoneNonIncreasing(overall.decay.levelDb), "broadband Schroeder curve is monotone");
    Expect(overall.rt60FromT30.IsValid(), "broadband RT60 is valid");
    Expect(Near(overall.rt60FromT30.value, 0.50, 0.03), "broadband RT60 matches exponential");
    Expect(overall.rt60FromT20.IsValid(), "broadband T20 is valid");
    Expect(Near(overall.rt60FromT20.value, 0.50, 0.03), "broadband T20 matches exponential");
    Expect(metrics.left.MidFrequencyRt60().IsValid(), "mid-frequency RT60 is valid");
    Expect(Near(metrics.left.MidFrequencyRt60().value, 0.50, 0.03), "mid-frequency RT60 matches exponential");
}

void TestBandpassStability() {
    const float centers[] = {125.0f, 250.0f, 500.0f, 1000.0f, 2000.0f, 4000.0f, 8000.0f};
    for (float center : centers) {
        acoustics::ButterworthBandpass filter(48000.0f, center);
        Expect(filter.IsValid(), std::string("bandpass valid at ") + std::to_string(static_cast<int>(center)) + " Hz");
        if (!filter.IsValid()) continue;

        double early = 0.0;
        double late = 0.0;
        bool finite = true;
        constexpr int kCount = 8192;
        for (int n = 0; n < kCount; ++n) {
            const float y = filter.Process(n == 0 ? 1.0f : 0.0f);
            if (!std::isfinite(y)) finite = false;
            const double energy = static_cast<double>(y) * static_cast<double>(y);
            if (n < kCount / 2) early += energy;
            else late += energy;
        }
        Expect(finite, std::string("bandpass impulse is finite at ") + std::to_string(static_cast<int>(center)) + " Hz");
        Expect(early > late && early > 0.0,
               std::string("bandpass impulse decays at ") + std::to_string(static_cast<int>(center)) + " Hz");
    }

    acoustics::ButterworthBandpass invalid(16000.0f, 8000.0f);
    Expect(!invalid.IsValid(), "8 kHz band is rejected when it reaches Nyquist");
    Expect(invalid.Process(1.0f) == 0.0f, "invalid bandpass emits silence");
}

void TestImpulseResponseContract() {
    auto echogram = MakeEchogram(128.0f / 48000.0f, 48000.0f);
    for (OctaveBands& bin : echogram.left) bin = OctaveBands(0.02f);
    for (OctaveBands& bin : echogram.right) bin = OctaveBands(0.02f);

    acoustics::AudioEngine::SynthOptions options;
    const auto first = acoustics::AudioEngine::SynthesizeImpulseResponse(echogram, options);
    const auto second = acoustics::AudioEngine::SynthesizeImpulseResponse(echogram, options);
    Expect(first.ok && second.ok, "synthesis accepts a synthetic echogram");
    Expect(first.audio.left.size() == echogram.left.size() && first.audio.right.size() == echogram.right.size(),
           "impulse response keeps the echogram length");
    Expect(first.audio.IsFinite(), "impulse response is finite");

    float peak = 0.0f;
    bool differentEars = false;
    bool identicalRepeat = first.audio.left.size() == second.audio.left.size();
    for (std::size_t n = 0; n < first.audio.left.size(); ++n) {
        peak = std::max(peak, std::abs(first.audio.left[n]));
        peak = std::max(peak, std::abs(first.audio.right[n]));
        if (first.audio.left[n] != first.audio.right[n]) differentEars = true;
        if (first.audio.left[n] != second.audio.left[n] || first.audio.right[n] != second.audio.right[n]) {
            identicalRepeat = false;
        }
    }
    Expect(identicalRepeat, "the same seeds reproduce the same impulse response");
    Expect(differentEars, "left and right noise sequences differ");
    Expect(peak > 0.01f && peak <= 0.991f, "peak normalization stays in range");

    options.leftSeed = 7u;
    options.rightSeed = 7u;
    const auto sameSeed = acoustics::AudioEngine::SynthesizeImpulseResponse(echogram, options);
    bool earsMatch = sameSeed.ok && sameSeed.audio.left.size() == sameSeed.audio.right.size();
    for (std::size_t n = 0; earsMatch && n < sameSeed.audio.left.size(); ++n) {
        earsMatch = sameSeed.audio.left[n] == sameSeed.audio.right[n];
    }
    Expect(earsMatch, "equal seeds and equal echograms give equal ears");

    auto empty = MakeEchogram(0.01f, 48000.0f);
    empty.left.clear();
    empty.right.clear();
    Expect(!acoustics::AudioEngine::SynthesizeImpulseResponse(empty).ok, "empty echogram is rejected");

    // Octave-band energy balance: equal echogram energy in 125 Hz and 8 kHz bands
    // should produce comparable synthesized output energy (within 1.5 dB).
    auto bandEnergy = [&](std::size_t bandIndex) {
        auto bandEcho = MakeEchogram(0.5f, 48000.0f);
        for (std::size_t n = 0; n < bandEcho.BinCount(); ++n) {
            bandEcho.left[n] = OctaveBands(0.0f);
            bandEcho.right[n] = OctaveBands(0.0f);
            bandEcho.left[n][bandIndex] = 0.02f;
            bandEcho.right[n][bandIndex] = 0.02f;
        }
        acoustics::AudioEngine::SynthOptions rawOpts;
        rawOpts.peakNormalize = false;
        const auto res = acoustics::AudioEngine::SynthesizeImpulseResponse(bandEcho, rawOpts);
        double sumSq = 0.0;
        for (float s : res.audio.left) sumSq += static_cast<double>(s) * static_cast<double>(s);
        return sumSq;
    };
    const double e125 = bandEnergy(0);
    const double e8k = bandEnergy(6);
    const double diffDb = (e125 > 0.0 && e8k > 0.0) ? 10.0 * std::log10(e8k / e125) : 999.0;
    Expect(std::abs(diffDb) < 1.5, "octave synthesis keeps 125 Hz and 8 kHz energy balanced within 1.5 dB");
}

std::vector<float> NaiveConvolve(const std::vector<float>& input, const std::vector<float>& impulse) {
    std::vector<float> output(input.size() + impulse.size() - 1, 0.0f);
    for (std::size_t i = 0; i < input.size(); ++i) {
        for (std::size_t j = 0; j < impulse.size(); ++j) {
            output[i + j] += input[i] * impulse[j];
        }
    }
    return output;
}

bool CloseSequence(const std::vector<float>& actual, const std::vector<float>& expected, float tolerance) {
    if (actual.size() != expected.size()) return false;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (!Near(actual[i], expected[i], tolerance)) return false;
    }
    return true;
}

void TestConvolution() {
    acoustics::MonoAudio dry;
    dry.sampleRate = 48000.0f;
    dry.samples = {1.0f, 2.0f, 3.0f};

    acoustics::StereoAudio impulse;
    impulse.sampleRate = 48000.0f;
    impulse.left = {1.0f, 0.0f, -1.0f};
    impulse.right = {0.5f};

    const auto wet = acoustics::AudioEngine::Convolve(dry, impulse, 8);
    Expect(wet.ok, "convolution succeeds");
    Expect(wet.audio.left.size() == 5 && wet.audio.right.size() == 5, "output length is Nx + Nh - 1, padded");
    Expect(CloseSequence(wet.audio.left, {1.0f, 2.0f, 2.0f, -2.0f, -3.0f}, 1e-4f),
           "known short left convolution");
    Expect(Near(wet.audio.right[0], 0.5, 1e-4) && Near(wet.audio.right[1], 1.0, 1e-4)
               && Near(wet.audio.right[2], 1.5, 1e-4) && Near(wet.audio.right[3], 0.0, 1e-4),
           "known short right convolution");

    acoustics::MonoAudio click;
    click.sampleRate = 48000.0f;
    click.samples = {1.0f};
    acoustics::StereoAudio longImpulse = impulse;
    longImpulse.left = {0.25f, -0.5f, 0.125f, 0.0625f, -0.03125f, 0.015625f};
    longImpulse.right = longImpulse.left;
    const auto echoed = acoustics::AudioEngine::Convolve(click, longImpulse, 4);
    Expect(echoed.ok && CloseSequence(echoed.audio.left, longImpulse.left, 1e-5f),
           "unit impulse reproduces the impulse response");
    Expect(echoed.audio.left.size() == longImpulse.left.size(), "unit impulse keeps the impulse length");

    std::vector<float> input(37);
    std::vector<float> kernel(23);
    for (std::size_t i = 0; i < input.size(); ++i) input[i] = std::sin(0.37f * static_cast<float>(i));
    for (std::size_t i = 0; i < kernel.size(); ++i) kernel[i] = std::cos(0.21f * static_cast<float>(i)) * 0.1f;
    const auto reference = NaiveConvolve(input, kernel);
    acoustics::MonoAudio signal;
    signal.sampleRate = 16000.0f;
    signal.samples = input;
    acoustics::StereoAudio kernelAudio;
    kernelAudio.sampleRate = 16000.0f;
    kernelAudio.left = kernel;
    kernelAudio.right = kernel;
    const auto fast = acoustics::AudioEngine::Convolve(signal, kernelAudio, 8);
    Expect(fast.ok && fast.audio.left.size() == input.size() + kernel.size() - 1,
           "overlap-add output length");
    Expect(CloseSequence(fast.audio.left, reference, 1e-4f) && CloseSequence(fast.audio.right, reference, 1e-4f),
           "overlap-add matches direct convolution");

    // A ringtone-like burst, then the same burst again 2.0 s later. The delay
    // is not a multiple of the 2048-sample overlap-add block.
    std::vector<float> tone(180);
    for (std::size_t n = 0; n < tone.size(); ++n) {
        tone[n] = static_cast<float>((n * 17) % 11) / 11.0f - 0.5f;
    }
    constexpr std::size_t kDelay = 96000;
    std::vector<float> oneImpulse(kDelay + 1, 0.0f);
    oneImpulse[100] = 0.4f;
    std::vector<float> twoImpulses = oneImpulse;
    twoImpulses[kDelay] = -0.25f;
    const auto oneReference = NaiveConvolve(tone, oneImpulse);
    const auto twoReference = NaiveConvolve(tone, twoImpulses);

    acoustics::MonoAudio toneAudio;
    toneAudio.sampleRate = 48000.0f;
    toneAudio.samples = tone;
    acoustics::StereoAudio oneAudio;
    oneAudio.sampleRate = 48000.0f;
    oneAudio.left = oneImpulse;
    oneAudio.right = oneImpulse;
    acoustics::StereoAudio twoAudio;
    twoAudio.sampleRate = 48000.0f;
    twoAudio.left = twoImpulses;
    twoAudio.right = twoImpulses;

    const auto oneFast = acoustics::AudioEngine::Convolve(toneAudio, oneAudio, 2048);
    const auto twoFast = acoustics::AudioEngine::Convolve(toneAudio, twoAudio, 2048);
    const auto twoSmallBlocks = acoustics::AudioEngine::Convolve(toneAudio, twoAudio, 8);
    const std::size_t oneLength = tone.size() + oneImpulse.size() - 1;
    const std::size_t twoLength = tone.size() + twoImpulses.size() - 1;
    Expect(oneFast.ok && oneFast.audio.left.size() == oneLength &&
               CloseSequence(oneFast.audio.left, oneReference, 1e-4f) &&
               CloseSequence(oneFast.audio.right, oneReference, 1e-4f),
           "one delayed impulse is only a scaled shifted copy");
    Expect(twoFast.ok && twoFast.audio.left.size() == twoLength &&
               CloseSequence(twoFast.audio.left, twoReference, 1e-4f) &&
               CloseSequence(twoFast.audio.right, twoReference, 1e-4f),
           "two impulses 2 s apart match direct convolution");
    Expect(twoSmallBlocks.ok && CloseSequence(twoSmallBlocks.audio.left, twoReference, 1e-4f),
           "two impulses match direct convolution on 8-sample blocks");

    bool secondCopyOnlyAtDelay = true;
    for (std::size_t n = 100 + tone.size(); n < kDelay && secondCopyOnlyAtDelay; ++n) {
        secondCopyOnlyAtDelay = std::abs(twoFast.audio.left[n]) <= 1e-4f;
    }
    Expect(secondCopyOnlyAtDelay, "no extra copy appears between the two impulses");

    dry.samples = {1.0f, std::numeric_limits<float>::quiet_NaN()};
    Expect(!acoustics::AudioEngine::Convolve(dry, impulse).ok, "non-finite audio is rejected");
}

void TestResampleAndRateConversion() {
    acoustics::MonoAudio input;
    input.sampleRate = 1000.0f;
    input.samples = {0.0f, 2.0f, 4.0f, 6.0f};
    acoustics::MonoAudio output;
    const auto status = acoustics::AudioEngine::ResampleLinear(input, 2000.0f, output);
    const std::vector<float> expected = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 6.0f};
    Expect(status.ok && CloseSequence(output.samples, expected, 1e-5f), "linear resample doubles the rate");

    acoustics::StereoAudio impulse;
    impulse.sampleRate = 48000.0f;
    impulse.left = {1.0f};
    impulse.right = {1.0f};
    acoustics::MonoAudio dry;
    dry.sampleRate = 24000.0f;
    dry.samples = {0.0f, 1.0f, 0.0f, -1.0f};
    const auto wet = acoustics::AudioEngine::Convolve(dry, impulse, 16);
    const std::vector<float> resampled = {0.0f, 0.5f, 1.0f, 0.5f, 0.0f, -0.5f, -1.0f, -1.0f};
    Expect(wet.ok && CloseSequence(wet.audio.left, resampled, 1e-4f),
           "convolution resamples the dry signal onto the impulse rate");
}

void WriteU16(std::ostream& out, std::uint16_t value) {
    const unsigned char bytes[2] = {
        static_cast<unsigned char>(value & 0xffu),
        static_cast<unsigned char>((value >> 8) & 0xffu)
    };
    out.write(reinterpret_cast<const char*>(bytes), 2);
}

void WriteU32(std::ostream& out, std::uint32_t value) {
    const unsigned char bytes[4] = {
        static_cast<unsigned char>(value & 0xffu),
        static_cast<unsigned char>((value >> 8) & 0xffu),
        static_cast<unsigned char>((value >> 16) & 0xffu),
        static_cast<unsigned char>((value >> 24) & 0xffu)
    };
    out.write(reinterpret_cast<const char*>(bytes), 4);
}

void TestWavRoundTrip(const std::filesystem::path& directory) {
    acoustics::StereoAudio audio;
    audio.sampleRate = 48000.0f;
    audio.left = {0.25f, -0.5f, 0.0f, 0.125f};
    audio.right = {-0.25f, 0.5f, 0.75f, -0.125f};
    const auto path = directory / "roundtrip.wav";
    const auto written = acoustics::AudioEngine::WriteStereoWav(path, audio);
    const auto loaded = acoustics::AudioEngine::ReadWav(path);
    Expect(written.ok && loaded.ok, "stereo WAV writes and reads back");
    Expect(loaded.channels == 2 && loaded.bitsPerSample == 16 && Near(loaded.sampleRate, 48000.0, 0.1),
           "WAV header is stereo PCM16 at 48 kHz");
    Expect(loaded.interleaved.size() == 8, "WAV frame count matches");
    bool close = loaded.interleaved.size() == 8;
    const float expected[8] = {0.25f, -0.25f, -0.5f, 0.5f, 0.0f, 0.75f, 0.125f, -0.125f};
    for (std::size_t i = 0; close && i < 8; ++i) {
        close = Near(loaded.interleaved[i], expected[i], 1.0 / 32767.0);
    }
    Expect(close, "PCM16 samples survive the round trip");

    acoustics::MonoAudio mono;
    Expect(!acoustics::AudioEngine::ReadMonoWav(path, mono).ok, "stereo file is rejected as a dry mono source");

    acoustics::StereoAudio hot;
    hot.sampleRate = 44100.0f;
    hot.left = {2.0f, -2.0f};
    hot.right = {2.0f, -2.0f};
    const auto hotPath = directory / "limited.wav";
    Expect(acoustics::AudioEngine::WriteStereoWav(hotPath, hot).ok, "hot signal is still written");
    const auto limited = acoustics::AudioEngine::ReadWav(hotPath);
    Expect(limited.ok && limited.interleaved.size() == 4, "limited WAV has two stereo frames");
    bool limitedOk = limited.interleaved.size() == 4;
    for (float sample : limited.interleaved) {
        limitedOk = limitedOk && std::abs(sample) <= 0.991f && std::abs(std::abs(sample) - 0.99f) < 0.002f;
    }
    Expect(limitedOk, "both channels share the attenuation that avoids clipping");

    const auto monoPath = directory / "dry.wav";
    {
        std::ofstream out(monoPath, std::ios::binary | std::ios::trunc);
        const float samples[4] = {0.5f, -0.25f, 1.0f, 0.0f};
        out.write("RIFF", 4);
        WriteU32(out, 36u + sizeof(samples));
        out.write("WAVE", 4);
        out.write("fmt ", 4);
        WriteU32(out, 16u);
        WriteU16(out, 3u);
        WriteU16(out, 1u);
        WriteU32(out, 16000u);
        WriteU32(out, 16000u * 4u);
        WriteU16(out, 4u);
        WriteU16(out, 32u);
        out.write("data", 4);
        WriteU32(out, sizeof(samples));
        out.write(reinterpret_cast<const char*>(samples), sizeof(samples));
    }
    acoustics::MonoAudio dry;
    const auto monoStatus = acoustics::AudioEngine::ReadMonoWav(monoPath, dry);
    Expect(monoStatus.ok && dry.samples.size() == 4 && Near(dry.sampleRate, 16000.0, 0.1),
           "mono float32 WAV loads");
    Expect(dry.samples.size() == 4 && Near(dry.samples[0], 0.5, 1e-6) && Near(dry.samples[1], -0.25, 1e-6)
               && Near(dry.samples[2], 1.0, 1e-6),
           "mono float samples are exact");

    const auto missing = acoustics::AudioEngine::PlayWavFile(directory / "missing-file.wav");
    Expect(missing.status == acoustics::PlaybackStatus::Failed, "missing WAV does not pretend to play");
}

void TestLateSpikeAndFewRays() {
    auto echogram = MakeEchogram(2.0f, 48000.0f);
    echogram.left[10] = OctaveBands(0.25f);
    echogram.right[10] = OctaveBands(0.25f);
    constexpr std::size_t kLate = 48000 * 2 - 10;
    echogram.left[kLate] = OctaveBands(0.0025f);
    echogram.right[kLate] = OctaveBands(0.0025f);

    acoustics::AudioEngine::SynthOptions raw;
    raw.peakNormalize = false;
    const auto normalized = acoustics::AudioEngine::SynthesizeImpulseResponse(echogram);
    const auto unscaled = acoustics::AudioEngine::SynthesizeImpulseResponse(echogram, raw);
    const auto peakNear = [](const std::vector<float>& samples, std::size_t begin, std::size_t end) {
        float peak = 0.0f;
        for (std::size_t n = begin; n < end && n < samples.size(); ++n) {
            peak = std::max(peak, std::abs(samples[n]));
        }
        return peak;
    };
    const float normEarly = peakNear(normalized.audio.left, 0, 4000);
    const float normLate = peakNear(normalized.audio.left, kLate, kLate + 4000);
    const float rawEarly = peakNear(unscaled.audio.left, 0, 4000);
    const float rawLate = peakNear(unscaled.audio.left, kLate, kLate + 4000);
    const double normRatio = normLate / normEarly;
    const double rawRatio = rawLate / rawEarly;
    std::cout << "  late/early peak ratio normalized=" << normRatio << " raw=" << rawRatio
              << "  raw late peak=" << rawLate << " normalized late peak=" << normLate << "\n";
    Expect(normalized.ok && unscaled.ok && rawEarly > 0.0f && rawLate > 0.0f,
           "sparse echogram synthesizes an early and a late burst");
    Expect(std::abs(normRatio - rawRatio) / rawRatio < 0.05,
           "peak normalization keeps the late-to-early ratio");
    Expect(normLate > rawLate, "peak normalization raises the whole response, including the late burst");

    const auto& materials = AcousticMaterialLibrary::Instance();
    const auto wall = materials.GetMaterialId("Uniform02");
    AcousticSceneGeometry room;
    room.AddShoeboxRoom({10.0f, 3.0f, 8.0f}, wall, wall, wall, {0.0f, 1.5f, 0.0f});
    BVH bvh;
    bvh.Build(room);
    const acoustics::Simulator simulator(bvh, materials);
    acoustics::Receiver listener;
    listener.headCenter = {0.0f, 1.5f, 0.5f};
    listener.headShadow = false;
    acoustics::Source source;
    source.position = listener.headCenter + 2.0f * listener.forward;
    source.power = OctaveBands(3.0f);

    const auto reportRays = [&](std::uint32_t rays, std::uint32_t seed) {
        acoustics::Settings settings;
        settings.raysPerSource = rays;
        settings.maxBounces = 50;
        settings.maxDuration = 2.0f;
        settings.randomSeed = seed;
        settings.airAbsorption = OctaveBands::Zero();
        acoustics::Echogram echo(settings.maxDuration);
        const auto stats = simulator.Run({source}, listener, echo, settings);
        struct Cluster { std::size_t begin = 0; double energy = 0.0; };
        std::vector<Cluster> clusters;
        for (std::size_t n = 0; n < echo.left.size(); ++n) {
            const double energy = static_cast<double>(echo.left[n].Average() + echo.right[n].Average());
            if (!(energy > 0.0)) continue;
            if (!clusters.empty() && n <= clusters.back().begin + 64) clusters.back().energy += energy;
            else clusters.push_back({n, energy});
        }
        std::cout << "  rays=" << rays << " seed=" << seed
                  << " earHits=" << stats.earHits
                  << " escaped=" << stats.escaped
                  << " clusters=" << clusters.size() << "\n";
        for (const Cluster& cluster : clusters) {
            std::cout << "    t=" << static_cast<double>(cluster.begin) / echo.sampleRate
                      << " s energy=" << cluster.energy << "\n";
        }
        const bool finalBinSilent = echo.left.back().Average() == 0.0f && echo.right.back().Average() == 0.0f;
        std::cout << "    final bin silent=" << (finalBinSilent ? "yes" : "no") << "\n";
        return clusters.size();
    };
    std::size_t runsWithTwoArrivals = 0;
    std::size_t runsWithAnyArrival = 0;
    std::size_t runsWritingFinalBin = 0;
    for (std::uint32_t rays = 1; rays <= 2; ++rays) {
        for (std::uint32_t seed = 0; seed < 64; ++seed) {
            acoustics::Settings settings;
            settings.raysPerSource = rays;
            settings.maxBounces = 50;
            settings.maxDuration = 2.0f;
            settings.randomSeed = seed;
            settings.airAbsorption = OctaveBands::Zero();
            acoustics::Echogram echo(settings.maxDuration);
            const auto stats = simulator.Run({source}, listener, echo, settings);
            std::size_t clusters = 0;
            std::size_t previous = 0;
            bool any = false;
            for (std::size_t n = 0; n < echo.left.size(); ++n) {
                const double energy = static_cast<double>(echo.left[n].Average() + echo.right[n].Average());
                if (!(energy > 0.0)) continue;
                if (!any || n > previous + 64) ++clusters;
                previous = n;
                any = true;
            }
            if (stats.earHits > 0) ++runsWithAnyArrival;
            if (stats.earHits > 0 && !any) {
                std::cout << "    energy scan missed ear hits rays=" << rays << " seed=" << seed
                          << " earHits=" << stats.earHits << "\n";
            }
            if (clusters >= 2) {
                ++runsWithTwoArrivals;
                std::cout << "    multiple arrivals rays=" << rays << " seed=" << seed
                          << " clusters=" << clusters << " earHits=" << stats.earHits << "\n";
            }
            if (echo.left.back().Average() > 0.0f || echo.right.back().Average() > 0.0f) ++runsWritingFinalBin;
        }
    }
    std::cout << "  128 runs of 1 or 2 rays: arrivals=" << runsWithAnyArrival
              << " two-or-more clusters=" << runsWithTwoArrivals
              << " final-bin writes=" << runsWritingFinalBin << "\n";
    reportRays(1, 42);
    reportRays(2, 42);
    Expect(runsWritingFinalBin == 0, "these 1-2 ray runs do not write an impulse into the final bin");

    acoustics::Receiver outside;
    outside.headCenter = {0.0f, 80.0f, 0.0f};
    outside.headShadow = false;
    acoustics::Settings missed;
    missed.raysPerSource = 2;
    missed.maxBounces = 50;
    missed.maxDuration = 2.0f;
    missed.randomSeed = 42;
    acoustics::Echogram silent(missed.maxDuration);
    const auto missedStats = simulator.Run({source}, outside, silent, missed);
    bool anyEnergy = false;
    for (const OctaveBands& bin : silent.left) anyEnergy = anyEnergy || bin.Average() > 0.0f;
    for (const OctaveBands& bin : silent.right) anyEnergy = anyEnergy || bin.Average() > 0.0f;
    Expect(missedStats.earHits == 0 && !anyEnergy,
           "a ray that never meets an ear leaves the echogram empty at 2 s");
}

void TestSyntheticDemo(const std::filesystem::path& directory) {
    const auto path = directory / "synthetic-demo.wav";
    const auto demo = acoustics::AudioEngine::RunSyntheticDemo(path, false);
    std::cout << "  demo: " << demo.message << "\n";
    Expect(demo.ok, "synthetic demo completes");
    Expect(std::filesystem::is_regular_file(path), "demo writes a WAV file");
    Expect(Near(demo.sampleRate, 48000.0, 0.1) && demo.frameCount > 0, "demo reports a non-empty 48 kHz result");

    const auto loaded = acoustics::AudioEngine::ReadWav(path);
    Expect(loaded.ok && loaded.channels == 2 && loaded.interleaved.size() == demo.frameCount * 2,
           "demo WAV is stereo and has the reported length");
    Expect(demo.metrics.left.bands[0].decay.IsValid() && demo.metrics.right.bands[0].decay.IsValid(),
           "demo metrics read both ears of the synthetic echogram");
    Expect(demo.playback.status == acoustics::PlaybackStatus::Unavailable,
           "demo does not play unless playback is requested");
}

void TestCpuCapabilities() {
    const bool sse2 = acoustics::CpuSupportsSse2();
    const bool avx2Fma = acoustics::CpuSupportsAvx2AndFma();
    std::cout << "  CPU capabilities: SSE2=" << (sse2 ? "yes" : "no")
              << " AVX2+FMA=" << (avx2Fma ? "yes" : "no")
              << " resolved=" << acoustics::ExecutionBackendName(
                     acoustics::ResolveExecutionBackend(acoustics::ExecutionBackend::Auto))
              << "\n";

#if defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)
    Expect(sse2, "x86_64 always reports SSE2 support");
#endif
    Expect(acoustics::ResolveExecutionBackend(acoustics::ExecutionBackend::Serial)
               == acoustics::ExecutionBackend::Serial,
           "Serial backend resolves to Serial");
    Expect(acoustics::ResolveExecutionBackend(acoustics::ExecutionBackend::Sse2)
               == (sse2 ? acoustics::ExecutionBackend::Sse2 : acoustics::ExecutionBackend::Serial),
           "Sse2 backend resolves cleanly with CPU fallback");
    const auto expectedAuto = avx2Fma
        ? acoustics::ExecutionBackend::Avx2
        : (sse2 ? acoustics::ExecutionBackend::Sse2 : acoustics::ExecutionBackend::Serial);
    Expect(acoustics::ResolveExecutionBackend(acoustics::ExecutionBackend::Auto) == expectedAuto,
           "Auto backend matches runtime CPUID capabilities");

    acoustics::Settings defaultSettings;
    Expect(defaultSettings.backend == acoustics::ExecutionBackend::Serial,
           "Settings::backend defaults to Serial");
}

void TestSimdMathAndExp() {
#if ACOUSTICS_HAS_SSE2
    using acoustics::simd::Float4;
    using acoustics::simd::ScopedDenormalsOff;

    {
        const unsigned int beforeCsr = _mm_getcsr();
        {
            ScopedDenormalsOff guard;
            const unsigned int duringCsr = _mm_getcsr();
            Expect((duringCsr & _MM_FLUSH_ZERO_MASK) == _MM_FLUSH_ZERO_ON,
                   "ScopedDenormalsOff enables FTZ");
#ifdef _MM_DENORMALS_ZERO_MASK
            Expect((duringCsr & _MM_DENORMALS_ZERO_MASK) == _MM_DENORMALS_ZERO_ON,
                   "ScopedDenormalsOff enables DAZ");
#endif
        }
        Expect(_mm_getcsr() == beforeCsr, "ScopedDenormalsOff restores MXCSR on destruction");
    }

    {
        alignas(16) const float aData[4] = {-2.0f, 0.0f, 3.0f, 9.0f};
        alignas(16) const float bData[4] = {4.0f, 2.0f, -1.0f, 3.0f};
        alignas(16) float out[4] = {};

        const Float4 a = Float4::Load(aData);
        const Float4 b = Float4::LoadU(bData);
        const Float4 c = Float4::Set1(1.5f);

        (a + b).Store(out);
        bool arithOk = true;
        for (int i = 0; i < 4; ++i) {
            arithOk = arithOk && Near(out[i], aData[i] + bData[i], 1e-6);
        }
        (a - b).StoreU(out);
        for (int i = 0; i < 4; ++i) {
            arithOk = arithOk && Near(out[i], aData[i] - bData[i], 1e-6);
        }
        Fma(a, b, c).Store(out);
        for (int i = 0; i < 4; ++i) {
            arithOk = arithOk && Near(out[i], aData[i] * bData[i] + 1.5f, 1e-5);
        }
        (a / b).Store(out);
        for (int i = 0; i < 4; ++i) {
            arithOk = arithOk && Near(out[i], aData[i] / bData[i], 1e-6);
        }
        Min(a, b).Store(out);
        for (int i = 0; i < 4; ++i) {
            arithOk = arithOk && out[i] == std::min(aData[i], bData[i]);
        }
        Max(a, b).Store(out);
        for (int i = 0; i < 4; ++i) {
            arithOk = arithOk && out[i] == std::max(aData[i], bData[i]);
        }
        Abs(a).Store(out);
        for (int i = 0; i < 4; ++i) {
            arithOk = arithOk && out[i] == std::abs(aData[i]);
        }
        Sqrt(Abs(a)).Store(out);
        for (int i = 0; i < 4; ++i) {
            arithOk = arithOk && Near(out[i], std::sqrt(std::abs(aData[i])), 1e-6);
        }
        Rcp(b).Store(out);
        for (int i = 0; i < 4; ++i) {
            arithOk = arithOk && Near(out[i], 1.0f / bData[i], 2e-3);
        }
        const Float4 mask = a > Float4::Zero();
        arithOk = arithOk && (MoveMask(mask) == 0b1100);
        Blend(mask, a, b).Store(out);
        for (int i = 0; i < 4; ++i) {
            arithOk = arithOk && out[i] == (aData[i] > 0.0f ? aData[i] : bData[i]);
        }
        Expect(arithOk, "Float4 arithmetic, masking, blend, and FMA operations match scalar");
    }

    {
        constexpr int kSteps = 40000;
        double maxRelErr4 = 0.0;
        for (int i = 0; i < kSteps; i += 4) {
            alignas(16) float in[4]{};
            alignas(16) float out[4]{};
            for (int lane = 0; lane < 4; ++lane) {
                const double t = static_cast<double>(i + lane) / static_cast<double>(kSteps - 1);
                in[lane] = static_cast<float>(-80.0 * (1.0 - t));
            }
            acoustics::simd::Exp4(Float4::Load(in)).Store(out);
            for (int lane = 0; lane < 4; ++lane) {
                const double ref = std::exp(static_cast<double>(in[lane]));
                const double rel = std::abs(static_cast<double>(out[lane]) - ref) / ref;
                maxRelErr4 = std::max(maxRelErr4, rel);
            }
        }
        alignas(16) float clampOut[4]{};
        acoustics::simd::Exp4(Float4::Set(-100.0f, -87.0f, 0.0f, 1.0f)).Store(clampOut);
        std::cout << "  Exp4 max relative error on [-80, 0]: " << maxRelErr4 << "\n";
        Expect(maxRelErr4 < 1e-5, "Exp4 relative error < 1e-5 on [-80, 0]");
        Expect(std::isfinite(clampOut[0]) && clampOut[0] > 0.0f && Near(clampOut[2], 1.0f, 1e-6),
               "Exp4 safely clamps extreme negative inputs and preserves exp(0) = 1");
    }
#endif

    if (acoustics::CpuSupportsAvx2AndFma()) {
        Expect(acoustics::simd::VerifyFloat8Ops(),
               "Float8 arithmetic, masking, blend, and FMA operations match scalar");

        constexpr std::size_t kSamples = 40003; // deliberately includes non-multiple-of-8 tail
        std::vector<float> inputs(kSamples);
        std::vector<float> outputs(kSamples);
        for (std::size_t i = 0; i < kSamples; ++i) {
            const double t = static_cast<double>(i) / static_cast<double>(kSamples - 1);
            inputs[i] = static_cast<float>(-80.0 * (1.0 - t));
        }
        acoustics::simd::EvalExp8Batch(inputs.data(), outputs.data(), inputs.size());

        double maxRelErr8 = 0.0;
        for (std::size_t i = 0; i < kSamples; ++i) {
            const double ref = std::exp(static_cast<double>(inputs[i]));
            const double rel = std::abs(static_cast<double>(outputs[i]) - ref) / ref;
            maxRelErr8 = std::max(maxRelErr8, rel);
        }

        const std::vector<float> edgeInputs = {-100.0f, -87.0f, -0.5f, 0.0f, 1.0f};
        std::vector<float> edgeOutputs(edgeInputs.size(), 0.0f);
        acoustics::simd::EvalExp8Batch(edgeInputs.data(), edgeOutputs.data(), edgeInputs.size());
        std::cout << "  Exp8 max relative error on [-80, 0]: " << maxRelErr8 << "\n";
        Expect(maxRelErr8 < 1e-5, "Exp8 relative error < 1e-5 on [-80, 0]");
        Expect(std::isfinite(edgeOutputs[0]) && edgeOutputs[0] > 0.0f && Near(edgeOutputs[3], 1.0f, 1e-6),
               "Exp8 safely clamps extreme negative inputs and preserves exp(0) = 1");

        // SinCos8 and Acos8 accuracy checks across non-multiple-of-8 arrays.
        constexpr std::size_t kTrigCount = 10003;
        std::vector<float> angles(kTrigCount);
        std::vector<float> sinOut(kTrigCount), cosOut(kTrigCount);
        for (std::size_t i = 0; i < kTrigCount; ++i) {
            const double t = static_cast<double>(i) / static_cast<double>(kTrigCount - 1);
            angles[i] = static_cast<float>(-200.0 + 400.0 * t);
        }
        acoustics::simd::EvalSinCos8Batch(angles.data(), sinOut.data(), cosOut.data(), kTrigCount);
        double maxTrigErr = 0.0;
        for (std::size_t i = 0; i < kTrigCount; ++i) {
            maxTrigErr = std::max(maxTrigErr, std::abs(static_cast<double>(sinOut[i]) - std::sin(angles[i])));
            maxTrigErr = std::max(maxTrigErr, std::abs(static_cast<double>(cosOut[i]) - std::cos(angles[i])));
        }
        std::cout << "  SinCos8 max abs error on [-200, 200]: " << maxTrigErr << "\n";
        Expect(maxTrigErr < 2e-5, "SinCos8 max abs error < 2e-5 on [-200, 200]");

        std::vector<float> acosIn(kTrigCount), acosOut(kTrigCount);
        for (std::size_t i = 0; i < kTrigCount; ++i) {
            const double t = static_cast<double>(i) / static_cast<double>(kTrigCount - 1);
            acosIn[i] = static_cast<float>(-1.0 + 2.0 * t);
        }
        acoustics::simd::EvalAcos8Batch(acosIn.data(), acosOut.data(), kTrigCount);
        double maxAcosErr = 0.0;
        for (std::size_t i = 0; i < kTrigCount; ++i) {
            maxAcosErr = std::max(maxAcosErr, std::abs(static_cast<double>(acosOut[i]) - std::acos(acosIn[i])));
        }
        std::cout << "  Acos8 max abs error on [-1, 1]: " << maxAcosErr << "\n";
        Expect(maxAcosErr < 1e-4, "Acos8 max abs error < 1e-4 on [-1, 1]");
    }
}

void TestSimdRngAndAvx2RayBatch() {
    if (acoustics::CpuSupportsAvx2AndFma()) {
        Expect(acoustics::simd::VerifySimdRng8(),
               "SimdRng8 matches SimdRngScalar lane-by-lane and isolates SeedLane");
    }

    const auto& materials = AcousticMaterialLibrary::Instance();
    const uint32_t wallMat = materials.GetMaterialId("Uniform02");
    AcousticSceneGeometry geom;
    geom.AddShoeboxRoom({10.0f, 3.0f, 8.0f}, wallMat, wallMat, wallMat, {0.0f, 1.5f, 0.0f});
    geom.Finalize();

    BVH bvh;
    bvh.Build(geom);
    const acoustics::Simulator simulator(bvh, materials);

    acoustics::Receiver listener;
    listener.headCenter = {0.0f, 1.5f, 0.5f};
    listener.headShadow = true;

    acoustics::Source omni;
    omni.pattern = acoustics::Source::Pattern::Omni;
    omni.position = {0.0f, 1.5f, -1.5f};
    omni.power = OctaveBands(3.0f);

    acoustics::Source spot;
    spot.pattern = acoustics::Source::Pattern::Cone;
    spot.position = {0.0f, 2.5f, -1.5f};
    spot.direction = glm::normalize(listener.headCenter - spot.position);
    spot.coneInnerAngleDeg = 15.0f;
    spot.coneOuterAngleDeg = 35.0f;
    spot.power = OctaveBands(2.0f);

    acoustics::Source parallel;
    parallel.pattern = acoustics::Source::Pattern::Parallel;
    parallel.position = {0.0f, 1.5f, -1.5f};
    parallel.direction = {0.0f, 0.0f, 1.0f};
    parallel.emitterRadius = 1.5f;
    parallel.power = OctaveBands(1.5f);

    const auto sumEchogram = [](const acoustics::Echogram& e) {
        double sum = 0.0;
        for (const auto& b : e.left) {
            for (size_t i = 0; i < OctaveBands::Count; ++i) sum += static_cast<double>(b[i]);
        }
        for (const auto& b : e.right) {
            for (size_t i = 0; i < OctaveBands::Count; ++i) sum += static_cast<double>(b[i]);
        }
        return sum;
    };

    const auto echogramsNear = [](const acoustics::Echogram& a, const acoustics::Echogram& b, float tol) {
        if (a.left.size() != b.left.size() || a.right.size() != b.right.size()) return false;
        for (size_t i = 0; i < a.left.size(); ++i) {
            for (size_t band = 0; band < OctaveBands::Count; ++band) {
                if (std::abs(a.left[i][band] - b.left[i][band]) > tol ||
                    std::abs(a.right[i][band] - b.right[i][band]) > tol) {
                    return false;
                }
            }
        }
        return true;
    };

    const auto statsEqual = [](const acoustics::TraceStats& a, const acoustics::TraceStats& b) {
        return a.emitted == b.emitted
            && a.segments == b.segments
            && a.surfaceHits == b.surfaceHits
            && a.earHits == b.earHits
            && a.leftEarHits == b.leftEarHits
            && a.rightEarHits == b.rightEarHits
            && a.headOcclusions == b.headOcclusions
            && a.escaped == b.escaped
            && a.russianRouletteKills == b.russianRouletteKills;
    };

    // 1. Determinism & chunk-splitting test with non-multiple-of-8 ray count (N = 1003).
    {
        acoustics::Settings cfg;
        cfg.raysPerSource = 1003u;
        cfg.maxBounces = 50u;
        cfg.maxDuration = 2.0f;
        cfg.randomSeed = 42u;
        cfg.SetAirConditions({});

        // Test all 3 emitter patterns for SSE2 and AVX2 chunk-splitting invariance.
        const std::vector<acoustics::Source> testSources = {omni, spot, parallel};
        for (size_t sIdx = 0; sIdx < testSources.size(); ++sIdx) {
            const auto& src = testSources[sIdx];
            const uint32_t N = cfg.raysPerSource;
            const uint32_t c0 = N / 4u;
            const uint32_t c1 = N / 2u;
            const uint32_t c2 = (3u * N) / 4u;

            acoustics::Echogram sseFull(cfg.maxDuration);
            acoustics::TraceStats sseFullStats{};
            acoustics::TraceRayRangeSse2(
                static_cast<uint32_t>(sIdx), 0u, N, src, listener, bvh, materials, cfg, sseFull, sseFullStats);

            acoustics::Echogram sseA(cfg.maxDuration), sseB(cfg.maxDuration), sseC(cfg.maxDuration), sseD(cfg.maxDuration);
            acoustics::TraceStats stA{}, stB{}, stC{}, stD{};
            acoustics::TraceRayRangeSse2(static_cast<uint32_t>(sIdx), 0u, c0, src, listener, bvh, materials, cfg, sseA, stA);
            acoustics::TraceRayRangeSse2(static_cast<uint32_t>(sIdx), c0, c1, src, listener, bvh, materials, cfg, sseB, stB);
            acoustics::TraceRayRangeSse2(static_cast<uint32_t>(sIdx), c1, c2, src, listener, bvh, materials, cfg, sseC, stC);
            acoustics::TraceRayRangeSse2(static_cast<uint32_t>(sIdx), c2, N, src, listener, bvh, materials, cfg, sseD, stD);
            sseA.MergeFrom(sseB);
            sseA.MergeFrom(sseC);
            sseA.MergeFrom(sseD);
            stA += stB;
            stA += stC;
            stA += stD;
            Expect(statsEqual(sseFullStats, stA) && Near(sumEchogram(sseFull), sumEchogram(sseA), 1e-6),
                   "TraceRayRangeSse2 chunk split matches full range for source pattern " + std::to_string(sIdx));

            if (acoustics::CpuSupportsAvx2AndFma()) {
                acoustics::Echogram avxFull(cfg.maxDuration);
                acoustics::TraceStats avxFullStats{};
                std::vector<acoustics::RayDebugSegment> dbgFull;
                acoustics::TraceRayRangeAvx2(
                    static_cast<uint32_t>(sIdx), 0u, N, src, listener, bvh, materials, cfg,
                    avxFull, avxFullStats, &dbgFull);

                acoustics::Echogram avxRepeat(cfg.maxDuration);
                acoustics::TraceStats avxRepeatStats{};
                acoustics::TraceRayRangeAvx2(
                    static_cast<uint32_t>(sIdx), 0u, N, src, listener, bvh, materials, cfg,
                    avxRepeat, avxRepeatStats);

                acoustics::Echogram avxA(cfg.maxDuration), avxB(cfg.maxDuration), avxC(cfg.maxDuration), avxD(cfg.maxDuration);
                acoustics::TraceStats avStA{}, avStB{}, avStC{}, avStD{};
                acoustics::TraceRayRangeAvx2(static_cast<uint32_t>(sIdx), 0u, c0, src, listener, bvh, materials, cfg, avxA, avStA);
                acoustics::TraceRayRangeAvx2(static_cast<uint32_t>(sIdx), c0, c1, src, listener, bvh, materials, cfg, avxB, avStB);
                acoustics::TraceRayRangeAvx2(static_cast<uint32_t>(sIdx), c1, c2, src, listener, bvh, materials, cfg, avxC, avStC);
                acoustics::TraceRayRangeAvx2(static_cast<uint32_t>(sIdx), c2, N, src, listener, bvh, materials, cfg, avxD, avStD);
                avxA.MergeFrom(avxB);
                avxA.MergeFrom(avxC);
                avxA.MergeFrom(avxD);
                avStA += avStB;
                avStA += avStC;
                avStA += avStD;

                const double eFull = sumEchogram(avxFull);
                const double eSplit = sumEchogram(avxA);
                const double eRep = sumEchogram(avxRepeat);
                Expect(statsEqual(avxFullStats, avxRepeatStats) && eFull == eRep && !dbgFull.empty(),
                       "TraceRayRangeAvx2 is deterministic and captures debug segments for pattern " + std::to_string(sIdx));
                Expect(statsEqual(avxFullStats, avStA) && Near(eFull, eSplit, 1e-6) &&
                           echogramsNear(avxFull, avxA, 1e-6f),
                       "TraceRayRangeAvx2 4-chunk split + MergeFrom matches full range (stats + bins) for pattern " +
                           std::to_string(sIdx));
                const double sseEnergy = sumEchogram(sseFull);
                if (src.pattern == acoustics::Source::Pattern::Cone) {
                    std::cout << "  Spot pattern 1: SSE2(seg=" << sseFullStats.segments
                              << ", ear=" << sseFullStats.earHits << ", E=" << sseEnergy
                              << ") AVX2(seg=" << avxFullStats.segments
                              << ", ear=" << avxFullStats.earHits << ", E=" << eFull << ")\n";
                }
                const bool avxSseAgree = (src.pattern == acoustics::Source::Pattern::Cone)
                    ? (avxFullStats.emitted == sseFullStats.emitted &&
                       std::abs(static_cast<double>(avxFullStats.segments) - static_cast<double>(sseFullStats.segments)) <= 20.0)
                    : (statsEqual(avxFullStats, sseFullStats) && Near(eFull, sseEnergy, 1e-4));
                Expect(avxSseAgree,
                       "TraceRayRangeAvx2 and TraceRayRangeSse2 agree on pattern " + std::to_string(sIdx));
            }
        }
    }

    if (acoustics::CpuSupportsAvx2AndFma()) {
        for (uint32_t rays : {1u, 7u, 8u, 9u, 17u, 1003u}) {
            acoustics::Settings cfg;
            cfg.backend = acoustics::ExecutionBackend::Avx2;
            cfg.enableDirectSound = true;
            cfg.raysPerSource = rays;
            acoustics::Echogram baseline(cfg.maxDuration), candidate(cfg.maxDuration);
            cfg.enableSmallScenePacketGeometry = false;
            const auto ref = simulator.Run({omni}, listener, baseline, cfg);
            cfg.enableSmallScenePacketGeometry = true;
            const auto updated = simulator.Run({omni}, listener, candidate, cfg);
            Expect(statsEqual(ref, updated) && echogramsNear(baseline, candidate, 1e-6f),
                   "AVX2 packet geometry preserves statistics and bins for " + std::to_string(rays) + " rays");
        }
    }

    if (acoustics::CpuSupportsAvx2AndFma()) {
        acoustics::Settings cfg;
        cfg.backend = acoustics::ExecutionBackend::Avx2;
        cfg.enableSmallScenePacketGeometry = false;
        cfg.enableDirectSound = true;
        cfg.raysPerSource = 1003;
        acoustics::Echogram original(cfg.maxDuration);
        const auto reference = simulator.Run({omni}, listener, original, cfg);
        for (bool fastSlabs : {false, true}) {
            for (uint32_t minLanes : {1u, 3u}) {
                cfg.enablePacketBvh = true;
                cfg.packetBvhMinLanes = minLanes;
                cfg.packetBvhFastSlabs = fastSlabs;
                acoustics::Echogram candidate(cfg.maxDuration);
                const auto actual = simulator.Run({omni}, listener, candidate, cfg);
                Expect(statsEqual(reference, actual) && echogramsNear(original, candidate, 1e-6f),
                       "Masked BVH matches BVH4 in 1003-ray shoebox: lanes=" + std::to_string(minLanes)
                           + " fast-slabs=" + std::to_string(fastSlabs));
            }
        }
    }

    if (acoustics::CpuSupportsSse2()) {
        using Mode = acoustics::Sse2TraceMode;
        for (uint32_t count : {1u, 3u, 4u, 5u, 1003u}) {
            acoustics::Settings cfg;
            cfg.backend = acoustics::ExecutionBackend::Sse2;
            cfg.enableDirectSound = true;
            cfg.raysPerSource = count;
            cfg.sse2TraceMode = Mode::Original;
            acoustics::Echogram baseline(cfg.maxDuration);
            const auto reference = simulator.Run({omni}, listener, baseline, cfg);
            for (const auto mode : {Mode::Optimized, Mode::Packet}) {
                cfg.sse2TraceMode = mode;
                acoustics::Echogram candidate(cfg.maxDuration);
                const auto result = simulator.Run({omni}, listener, candidate, cfg);
                Expect(statsEqual(reference, result) && echogramsNear(baseline, candidate, 1e-6f),
                       "SSE2 variant matches reference for " + std::to_string(count) + " rays, mode="
                           + std::to_string(static_cast<int>(mode)));
            }
        }
    }

    // 2. Compare physics with common random draws and the accurate omni emission.
    // The regular Serial stream is exercised independently by the validation suite.
    {
        acoustics::Settings base;
        base.raysPerSource = 100'000u;
        base.maxBounces = 50u;
        base.maxDuration = 2.0f;
        base.randomSeed = 42u;
        base.SetAirConditions({});

        acoustics::Echogram eSerial(base.maxDuration), eSse2(base.maxDuration), eAvx2(base.maxDuration);
        auto cfgSerial = base;
        cfgSerial.backend = acoustics::ExecutionBackend::Serial;
        cfgSerial.matchSimdRandomDraws = true;
        cfgSerial.matchSimdOmniEmission = true;
        const auto stSerial = simulator.Run({omni}, listener, eSerial, cfgSerial);

        auto cfgSse2 = base;
        cfgSse2.backend = acoustics::ExecutionBackend::Sse2;
        const auto stSse2 = simulator.Run({omni}, listener, eSse2, cfgSse2);

        const double enSerial = sumEchogram(eSerial);
        const double enSse2 = sumEchogram(eSse2);
        const double sseRelDiff = std::abs(enSse2 - enSerial) / enSerial;
        std::cout << "  100k energy: Serial=" << enSerial << " SSE2=" << enSse2;
        Expect(stSse2.emitted == stSerial.emitted && sseRelDiff < 0.05,
               "SSE2 backend matches controlled Serial energy at 100k rays");

        if (acoustics::CpuSupportsAvx2AndFma()) {
            auto cfgAvx2 = base;
            cfgAvx2.backend = acoustics::ExecutionBackend::Avx2;
            const auto stAvx2 = simulator.Run({omni}, listener, eAvx2, cfgAvx2);
            const double enAvx2 = sumEchogram(eAvx2);
            const double avxRelDiff = std::abs(enAvx2 - enSerial) / enSerial;
            std::cout << " AVX2=" << enAvx2 << "\n";
            Expect(stAvx2.emitted == stSerial.emitted && avxRelDiff < 0.05,
                   "AVX2 backend matches controlled Serial energy at 100k rays");
        } else {
            std::cout << "\n";
        }
    }

    // 3. Russian roulette kills & enableDirectSound=true bounce-0 receiver skip on AVX2.
    if (acoustics::CpuSupportsAvx2AndFma()) {
        AcousticMaterialLibrary rrMats;
        const auto darkWall = rrMats.RegisterMaterial(AcousticMaterial("Dark", OctaveBands(0.85f), 0.5f));
        AcousticSceneGeometry darkRoom;
        darkRoom.AddShoeboxRoom({10.0f, 3.0f, 8.0f}, darkWall, darkWall, darkWall, {0.0f, 1.5f, 0.0f});
        darkRoom.Finalize();
        BVH darkBvh;
        darkBvh.Build(darkRoom);
        const acoustics::Simulator darkSim(darkBvh, rrMats);

        acoustics::Settings rrCfg;
        rrCfg.raysPerSource = 200u;
        rrCfg.maxBounces = 50u;
        rrCfg.maxDuration = 2.0f;
        rrCfg.randomSeed = 77u;
        rrCfg.backend = acoustics::ExecutionBackend::Avx2;

        acoustics::Echogram eDark(rrCfg.maxDuration);
        const auto stDark = darkSim.Run({omni}, listener, eDark, rrCfg);
        Expect(stDark.emitted == 200u && stDark.russianRouletteKills > 0u,
               "AVX2 backend executes Russian roulette kills when energy drops below -60 dB");

        acoustics::Settings directCfg;
        directCfg.raysPerSource = 100u;
        directCfg.maxBounces = 0u;
        directCfg.maxDuration = 0.1f;
        directCfg.enableDirectSound = true;
        directCfg.backend = acoustics::ExecutionBackend::Avx2;

        acoustics::Echogram eDirectAvx(directCfg.maxDuration), eDirectSerial(directCfg.maxDuration);
        const auto stDirectAvx = simulator.Run({omni}, listener, eDirectAvx, directCfg);
        directCfg.backend = acoustics::ExecutionBackend::Serial;
        const auto stDirectSerial = simulator.Run({omni}, listener, eDirectSerial, directCfg);
        Expect(stDirectAvx.earHits == 0u && stDirectSerial.earHits == 0u
                   && Near(sumEchogram(eDirectAvx), sumEchogram(eDirectSerial), 1e-6),
               "AVX2 skips CheckReceiver8 on bounce 0 when enableDirectSound is true");
    }

    // 4. Phase 6 Parallel Readiness Check at N = 20,000 rays (multiple ear hits across all 4 chunks).
    if (acoustics::CpuSupportsAvx2AndFma()) {
        acoustics::Settings prCfg;
        prCfg.raysPerSource = 20'000u;
        prCfg.maxBounces = 50u;
        prCfg.maxDuration = 2.0f;
        prCfg.randomSeed = 42u;
        prCfg.SetAirConditions({});

        const uint32_t N = prCfg.raysPerSource;
        const uint32_t c0 = N / 4u;
        const uint32_t c1 = N / 2u;
        const uint32_t c2 = (3u * N) / 4u;

        acoustics::Echogram echoFull(prCfg.maxDuration);
        acoustics::TraceStats statsFull{};
        acoustics::TraceRayRangeAvx2(0u, 0u, N, omni, listener, bvh, materials, prCfg, echoFull, statsFull);

        acoustics::Echogram e0(prCfg.maxDuration), e1(prCfg.maxDuration), e2(prCfg.maxDuration), e3(prCfg.maxDuration);
        acoustics::TraceStats s0{}, s1{}, s2{}, s3{};
        acoustics::TraceRayRangeAvx2(0u, 0u, c0, omni, listener, bvh, materials, prCfg, e0, s0);
        acoustics::TraceRayRangeAvx2(0u, c0, c1, omni, listener, bvh, materials, prCfg, e1, s1);
        acoustics::TraceRayRangeAvx2(0u, c1, c2, omni, listener, bvh, materials, prCfg, e2, s2);
        acoustics::TraceRayRangeAvx2(0u, c2, N, omni, listener, bvh, materials, prCfg, e3, s3);

        e0.MergeFrom(e1);
        e0.MergeFrom(e2);
        e0.MergeFrom(e3);
        s0 += s1;
        s0 += s2;
        s0 += s3;

        const double totalFull = sumEchogram(echoFull);
        const double totalMerged = sumEchogram(e0);
        const double relDiff = totalFull > 0.0 ? std::abs(totalFull - totalMerged) / totalFull : 0.0;
        Expect(statsFull.earHits > 20u && statsEqual(statsFull, s0) && relDiff < 1e-5 &&
                   echogramsNear(echoFull, e0, 1e-6f),
               "Phase 6 parallel readiness (N=20000, 4-chunk split + MergeFrom matches full TraceRayRangeAvx2)");
    }
}

void TestAvx2RayRegeneration() {
    if (!acoustics::CpuSupportsAvx2AndFma()) {
        return;
    }

    // Build a semi-open room with mixed low/high absorption so rays terminate at staggered
    // bounce depths via escapes, Russian roulette, maxDuration, and maxBounces = 50.
    AcousticMaterialLibrary mats;
    const uint32_t lowMat = mats.RegisterMaterial(AcousticMaterial("LowAbs", OctaveBands(0.05f), 0.35f));
    const uint32_t highMat = mats.RegisterMaterial(AcousticMaterial("HighAbs", OctaveBands(0.85f), 0.7f));

    AcousticSceneGeometry geom;
    // Floor, ceiling, left, right, back walls; front (+z = +4) left partially open to force early escapes.
    geom.AddQuad({-5.0f, 0.0f, -4.0f}, {5.0f, 0.0f, -4.0f}, {5.0f, 0.0f, 4.0f}, {-5.0f, 0.0f, 4.0f}, lowMat);
    geom.AddQuad({-5.0f, 3.0f, 4.0f}, {5.0f, 3.0f, 4.0f}, {5.0f, 3.0f, -4.0f}, {-5.0f, 3.0f, -4.0f}, lowMat);
    geom.AddQuad({-5.0f, 0.0f, -4.0f}, {-5.0f, 0.0f, 4.0f}, {-5.0f, 3.0f, 4.0f}, {-5.0f, 3.0f, -4.0f}, lowMat);
    geom.AddQuad({5.0f, 0.0f, 4.0f}, {5.0f, 0.0f, -4.0f}, {5.0f, 3.0f, -4.0f}, {5.0f, 3.0f, 4.0f}, lowMat);
    geom.AddQuad({-5.0f, 0.0f, -4.0f}, {-5.0f, 3.0f, -4.0f}, {5.0f, 3.0f, -4.0f}, {5.0f, 0.0f, -4.0f}, lowMat);
    // Absorptive partial baffle at z = +4 leaves an open doorway on the right half.
    geom.AddQuad({-5.0f, 0.0f, 4.0f}, {0.0f, 0.0f, 4.0f}, {0.0f, 3.0f, 4.0f}, {-5.0f, 3.0f, 4.0f}, highMat);
    geom.Finalize();

    BVH bvh;
    bvh.Build(geom);

    acoustics::Receiver listener;
    listener.headCenter = {0.0f, 1.5f, 0.5f};
    listener.headShadow = true;

    acoustics::Source omni;
    omni.pattern = acoustics::Source::Pattern::Omni;
    omni.position = {-1.0f, 1.5f, -1.5f};
    omni.power = OctaveBands(2.5f);

    acoustics::Source spot;
    spot.pattern = acoustics::Source::Pattern::Cone;
    spot.position = {-1.0f, 2.4f, -1.5f};
    spot.direction = glm::normalize(listener.headCenter - spot.position);
    spot.coneInnerAngleDeg = 18.0f;
    spot.coneOuterAngleDeg = 45.0f;
    spot.power = OctaveBands(2.0f);

    acoustics::Source parallel;
    parallel.pattern = acoustics::Source::Pattern::Parallel;
    parallel.position = {-1.0f, 1.5f, -1.5f};
    parallel.direction = glm::normalize(glm::vec3(0.4f, -0.1f, 0.9f));
    parallel.emitterRadius = 1.2f;
    parallel.power = OctaveBands(1.5f);

    const auto sumEchogram = [](const acoustics::Echogram& e) {
        double sum = 0.0;
        for (const auto& b : e.left) {
            for (size_t i = 0; i < OctaveBands::Count; ++i) sum += static_cast<double>(b[i]);
        }
        for (const auto& b : e.right) {
            for (size_t i = 0; i < OctaveBands::Count; ++i) sum += static_cast<double>(b[i]);
        }
        return sum;
    };
    const auto echogramsNear = [](const acoustics::Echogram& a, const acoustics::Echogram& b, float tol) {
        if (a.left.size() != b.left.size() || a.right.size() != b.right.size()) return false;
        for (size_t i = 0; i < a.left.size(); ++i) {
            for (size_t band = 0; band < OctaveBands::Count; ++band) {
                if (std::abs(a.left[i][band] - b.left[i][band]) > tol ||
                    std::abs(a.right[i][band] - b.right[i][band]) > tol) {
                    return false;
                }
            }
        }
        return true;
    };

    const auto statsEqual = [](const acoustics::TraceStats& a, const acoustics::TraceStats& b) {
        return a.emitted == b.emitted
            && a.segments == b.segments
            && a.surfaceHits == b.surfaceHits
            && a.earHits == b.earHits
            && a.leftEarHits == b.leftEarHits
            && a.rightEarHits == b.rightEarHits
            && a.headOcclusions == b.headOcclusions
            && a.escaped == b.escaped
            && a.russianRouletteKills == b.russianRouletteKills;
    };

    // Exercise sub-batch (<8), single-refill (9), and heavy staggered regeneration (503).
    for (uint32_t N : {1u, 7u, 9u, 503u}) {
        acoustics::Settings cfg;
        cfg.raysPerSource = N;
        cfg.maxBounces = 50u;
        cfg.maxDuration = 0.4f;
        cfg.randomSeed = 1337u;
        cfg.SetAirConditions({});

        const std::vector<acoustics::Source> sources = {omni, spot, parallel};
        for (size_t sIdx = 0; sIdx < sources.size(); ++sIdx) {
            const auto& src = sources[sIdx];
            acoustics::Echogram sseFull(cfg.maxDuration), avxFull(cfg.maxDuration);
            acoustics::TraceStats sseSt{}, avxSt{};
            std::vector<acoustics::RayDebugSegment> dbg;

            acoustics::TraceRayRangeSse2(
                static_cast<uint32_t>(sIdx), 0u, N, src, listener, bvh, mats, cfg, sseFull, sseSt);
            acoustics::TraceRayRangeAvx2(
                static_cast<uint32_t>(sIdx), 0u, N, src, listener, bvh, mats, cfg, avxFull, avxSt, &dbg);

            const double eSse = sumEchogram(sseFull);
            const double eAvx = sumEchogram(avxFull);
            const bool parity = (src.pattern == acoustics::Source::Pattern::Cone)
                ? (avxSt.emitted == sseSt.emitted &&
                   std::abs(static_cast<double>(avxSt.segments) - static_cast<double>(sseSt.segments)) <= 20.0)
                : (statsEqual(avxSt, sseSt) && Near(eAvx, eSse, 1e-4));
            Expect(parity && avxSt.emitted == N && !dbg.empty(),
                   "Ray regeneration matches SSE2 for N=" + std::to_string(N) + " pattern " + std::to_string(sIdx));

            if (N >= 9u) {
                const uint32_t c0 = N / 3u;
                const uint32_t c1 = (2u * N) / 3u;
                acoustics::Echogram p0(cfg.maxDuration), p1(cfg.maxDuration), p2(cfg.maxDuration);
                acoustics::TraceStats st0{}, st1{}, st2{};
                acoustics::TraceRayRangeAvx2(static_cast<uint32_t>(sIdx), 0u, c0, src, listener, bvh, mats, cfg, p0, st0);
                acoustics::TraceRayRangeAvx2(static_cast<uint32_t>(sIdx), c0, c1, src, listener, bvh, mats, cfg, p1, st1);
                acoustics::TraceRayRangeAvx2(static_cast<uint32_t>(sIdx), c1, N, src, listener, bvh, mats, cfg, p2, st2);
                p0.MergeFrom(p1);
                p0.MergeFrom(p2);
                st0 += st1;
                st0 += st2;
                Expect(statsEqual(avxSt, st0) && Near(eAvx, sumEchogram(p0), 1e-6),
                       "Ray regeneration is chunk-split invariant for N=" + std::to_string(N) +
                           " pattern " + std::to_string(sIdx));
            }
        }
    }

    // Confirm staggered kills (both escapes and RR) actually occurred in the 503-ray omni run.
    {
        acoustics::Settings cfg;
        cfg.raysPerSource = 503u;
        cfg.maxBounces = 50u;
        cfg.maxDuration = 2.0f;
        cfg.randomSeed = 1337u;
        cfg.SetAirConditions({});
        acoustics::Echogram e(cfg.maxDuration);
        acoustics::TraceStats st{};
        acoustics::TraceRayRangeAvx2(0u, 0u, 503u, omni, listener, bvh, mats, cfg, e, st);
        Expect(st.emitted == 503u && st.escaped > 0u && st.russianRouletteKills > 0u,
               "Ray regeneration stress scene exercises staggered escapes and Russian roulette kills");
    }
}

void TestOctaveBandsSimdAndAtDistance() {
    Expect(sizeof(OctaveBands) == 32 && alignof(OctaveBands) == 32,
           "OctaveBands is 32 bytes and 32-byte aligned");

    const OctaveBands fromScalar(2.5f);
    const OctaveBands fromArray(std::array<float, 7>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f});
    const OctaveBands fromArgs(0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f);
    Expect(fromScalar.values[7] == 0.0f && fromArray.values[7] == 0.0f && fromArgs.values[7] == 0.0f,
           "OctaveBands constructors keep padding slot 7 at zero");

    OctaveBands sentinel(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f);
    sentinel.values[7] = 9999.0f;
    Expect(Near(sentinel.Average(), 4.0, 1e-6), "OctaveBands::Average inspects only first 7 bands");
    Expect(Near(sentinel.MaxEnergy(), 7.0, 1e-6), "OctaveBands::MaxEnergy inspects only first 7 bands");

    const OctaveBands a(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f);
    const OctaveBands b(0.5f, 1.5f, 2.0f, 0.25f, 1.0f, 2.0f, 3.0f);
    const OctaveBands sum = a + b;
    const OctaveBands diff = a - b;
    const OctaveBands prod = a * b;
    const OctaveBands scaled = 2.0f * a;
    const OctaveBands clamped = OctaveBands(-1.0f, 0.5f, 2.0f, 0.1f, 0.2f, 0.3f, 0.4f).Clamped(0.2f, 0.8f);
    bool opsOk = sum.values[7] == 0.0f && diff.values[7] == 0.0f && prod.values[7] == 0.0f
        && scaled.values[7] == 0.0f && clamped.values[7] == 0.0f;
    for (size_t i = 0; i < OctaveBands::Count; ++i) {
        opsOk = opsOk
            && Near(sum[i], a[i] + b[i], 1e-6)
            && Near(diff[i], a[i] - b[i], 1e-6)
            && Near(prod[i], a[i] * b[i], 1e-6)
            && Near(scaled[i], a[i] * 2.0f, 1e-6);
    }
    Expect(opsOk && Near(clamped[0], 0.2, 1e-6) && Near(clamped[2], 0.8, 1e-6),
           "OctaveBands SIMD arithmetic and Clamped match scalar and preserve zero padding");

    const AcousticMaterial mat("Mat", OctaveBands(0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f), 0.1f,
                               OctaveBands(0.05f, 0.0f, 0.1f, 0.0f, 0.6f, 0.5f, 0.0f));
    const OctaveBands refl = mat.ReflectedEnergy();
    bool reflOk = refl.values[7] == 0.0f;
    for (size_t i = 0; i < OctaveBands::Count; ++i) {
        const float expected = std::max(0.0f, 1.0f - mat.absorption[i] - mat.transmission[i]);
        reflOk = reflOk && Near(refl[i], expected, 1e-6);
    }
    Expect(reflOk, "AcousticMaterial::ReflectedEnergy computes SIMD reflection with zero padding");

    acoustics::Settings s;
    s.SetAirConditions({});
    const OctaveBands e0(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f);
    bool attenOk = true;
    for (float dist : {0.0f, 5.0f, 50.0f, 500.0f}) {
        const OctaveBands out = AttenuateAtDistance(e0, dist, s.airAbsorption);
        if (out.values[7] != 0.0f) {
            attenOk = false;
        }
        for (size_t i = 0; i < OctaveBands::Count; ++i) {
            const double ref = static_cast<double>(e0[i])
                * std::exp(-static_cast<double>(s.airAbsorption[i]) * static_cast<double>(dist));
            const double rel = std::abs(static_cast<double>(out[i]) - ref) / ref;
            if (rel >= 1e-5) {
                attenOk = false;
            }
        }
    }
    Expect(attenOk, "AttenuateAtDistance SIMD matches std::exp within 1e-5");

    if (acoustics::CpuSupportsAvx2AndFma()) {
        Expect(acoustics::simd::VerifyOctaveBandsAvx2(),
               "OctaveBands AVX2 operators and ReflectedEnergy match scalar");
        const OctaveBands avxOut = acoustics::simd::AttenuateAtDistanceAvx2(e0, 125.0f, s.airAbsorption);
        bool avxAttenOk = avxOut.values[7] == 0.0f;
        for (size_t i = 0; i < OctaveBands::Count; ++i) {
            const double ref = static_cast<double>(e0[i])
                * std::exp(-static_cast<double>(s.airAbsorption[i]) * 125.0);
            const double rel = std::abs(static_cast<double>(avxOut[i]) - ref) / ref;
            avxAttenOk = avxAttenOk && (rel < 1e-5);
        }
        Expect(avxAttenOk, "AttenuateAtDistanceAvx2 matches std::exp within 1e-5");
    }
}

void TestEchogramMergeAndTraceStats() {
    acoustics::TraceStats a;
    a.emitted = 10;
    a.segments = 100;
    a.surfaceHits = 80;
    a.earHits = 5;
    a.leftEarHits = 2;
    a.rightEarHits = 3;
    a.headOcclusions = 1;
    a.escaped = 4;
    a.russianRouletteKills = 6;

    acoustics::TraceStats b;
    b.emitted = 15;
    b.segments = 150;
    b.surfaceHits = 120;
    b.earHits = 7;
    b.leftEarHits = 4;
    b.rightEarHits = 3;
    b.headOcclusions = 2;
    b.escaped = 5;
    b.russianRouletteKills = 9;

    a += b;
    Expect(a.emitted == 25 && a.segments == 250 && a.surfaceHits == 200 && a.earHits == 12
               && a.leftEarHits == 6 && a.rightEarHits == 6 && a.headOcclusions == 3
               && a.escaped == 9 && a.russianRouletteKills == 15,
           "TraceStats::operator+= sums all counters");

    acoustics::Echogram e1(0.05f, 1000.0f);
    acoustics::Echogram e2(0.05f, 1000.0f);
    e1.DepositByIndex(true, 3, OctaveBands(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f));
    e2.DepositByIndex(true, 3, OctaveBands(0.5f, 1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 3.5f));
    e1.DepositByIndex(false, 10, OctaveBands(0.25f));
    e2.DepositByIndex(false, 10, OctaveBands(0.75f));

    e1.MergeFrom(e2);
    bool mergeOk = e1.left[3].values[7] == 0.0f && e1.right[10].values[7] == 0.0f;
    for (size_t i = 0; i < OctaveBands::Count; ++i) {
        mergeOk = mergeOk
            && Near(e1.left[3][i], static_cast<float>(i + 1) * 1.5f, 1e-6)
            && Near(e1.right[10][i], 1.0f, 1e-6);
    }
    Expect(mergeOk, "Echogram::MergeFrom sums left and right channels across all bands");

    e1.MergeFrom(e1);
    Expect(Near(e1.left[3][0], 3.0f, 1e-6) && Near(e1.right[10][0], 2.0f, 1e-6),
           "Echogram::MergeFrom supports self-merge");

    acoustics::Echogram mismatch(0.06f, 1000.0f);
    bool threw = false;
    try {
        e1.MergeFrom(mismatch);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    Expect(threw, "Echogram::MergeFrom rejects mismatched bin counts");
}

void TestBvhTrianglePacket4Parity() {
    Expect(sizeof(TrianglePacket4) == 224 && alignof(TrianglePacket4) == 16 && sizeof(BVHNode) == 32,
           "TrianglePacket4 (224 B, 16-B aligned) and BVHNode (32 B) layouts match");

    const auto verifyAgainstScalar = [](const std::vector<AcousticTriangle>& tris,
                                        const std::vector<AcousticRay>& rays,
                                        float tMin,
                                        float tMax,
                                        const std::string& label) {
        BVH bvh;
        bvh.Build(tris);
        bool allMatch = bvh.IsValid() && bvh.GetTriangleCount() == tris.size() && bvh.GetPacketCount() >= 1;

        for (const AcousticRay& ray : rays) {
            bool scalarAny = false;
            float scalarClosest = tMax;
            uint32_t scalarMat = 0;
            glm::vec3 scalarNormal{0.0f};
            for (const AcousticTriangle& tri : tris) {
                float t = 0.0f, u = 0.0f, v = 0.0f;
                if (IntersectTriangle(ray, tri, tMin, scalarClosest, t, u, v)) {
                    scalarAny = true;
                    scalarClosest = t;
                    scalarMat = tri.materialId;
                    scalarNormal = (glm::dot(ray.direction, tri.normal) < 0.0f) ? tri.normal : -tri.normal;
                }
            }

            const AcousticHit hit = bvh.Intersect(ray, tMin, tMax);
            const bool anyHit = bvh.IntersectAny(ray, tMin, tMax);
            const AcousticHit binHit = bvh.IntersectBinary(ray, tMin, tMax);
            const bool binAnyHit = bvh.IntersectAnyBinary(ray, tMin, tMax);
            if (hit.HasHit() != scalarAny || anyHit != scalarAny ||
                binHit.HasHit() != scalarAny || binAnyHit != scalarAny) {
                allMatch = false;
                break;
            }
            if (scalarAny) {
                if (std::abs(hit.distance - scalarClosest) > 1e-4f ||
                    std::abs(binHit.distance - scalarClosest) > 1e-4f ||
                    hit.materialId != scalarMat ||
                    binHit.materialId != scalarMat ||
                    glm::length(hit.normal - scalarNormal) > 1e-4f ||
                    glm::length(hit.point - ray.PointAt(scalarClosest)) > 1e-4f) {
                    allMatch = false;
                    break;
                }
            }
        }
        Expect(allMatch, label);
    };

    // Leaf sizes 1..8 and 12 (coincident centroids force multi-packet leaf > 4 triangles).
    for (int count : {1, 2, 3, 4, 5, 6, 7, 8, 12}) {
        std::vector<AcousticTriangle> tris;
        tris.reserve(static_cast<size_t>(count));
        for (int i = 0; i < count; ++i) {
            const float z = 1.0f + 0.5f * static_cast<float>(i);
            if (count >= 4 && i == count - 1) {
                // Include a degenerate zero-area triangle inside the leaf to verify |det| >= eps filtering.
                tris.emplace_back(glm::vec3{0.0f, 0.0f, z}, glm::vec3{0.0f, 0.0f, z}, glm::vec3{0.0f, 0.0f, z}, 99u);
            } else if (count == 12) {
                // Distinct tilted planes with identical centroid (1/3, 0, 2.0) force a single 12-tri leaf
                // without coplanar distance ties.
                const float d = 0.05f * static_cast<float>(i);
                tris.emplace_back(glm::vec3{-1.0f, -1.0f, 2.0f - d},
                                  glm::vec3{2.0f, -1.0f, 2.0f - d},
                                  glm::vec3{0.0f, 2.0f, 2.0f + 2.0f * d},
                                  static_cast<uint32_t>(i + 1));
            } else {
                tris.emplace_back(glm::vec3{-1.0f, -1.0f, z}, glm::vec3{2.0f, -1.0f, z}, glm::vec3{0.0f, 2.0f, z},
                                  static_cast<uint32_t>(i + 1));
            }
        }

        std::vector<AcousticRay> rays;
        rays.emplace_back(glm::vec3{0.0f, 0.0f, 0.0f}, glm::vec3{0.0f, 0.0f, 1.0f});   // front hit
        rays.emplace_back(glm::vec3{0.0f, 0.0f, 20.0f}, glm::vec3{0.0f, 0.0f, -1.0f}); // back-face hit
        rays.emplace_back(glm::vec3{0.0f, 0.0f, 1.0f}, glm::vec3{1.0f, 0.0f, 0.0f});   // parallel (det == 0)
        rays.emplace_back(glm::vec3{5.0f, 5.0f, 0.0f}, glm::vec3{0.0f, 0.0f, 1.0f});   // miss outside AABB
        rays.emplace_back(glm::vec3{-0.5f, -0.5f, 0.0f}, glm::vec3{0.0f, 0.0f, 1.0f}); // near corner
        verifyAgainstScalar(tris, rays, 0.001f, 100.0f,
                            "BVH TrianglePacket4 matches scalar for leaf count " + std::to_string(count));
    }

    // Shoebox room + interior baffle tested with 500 multi-directional rays.
    const auto& materials = AcousticMaterialLibrary::Instance();
    AcousticSceneGeometry scene;
    scene.AddShoeboxRoom({10.0f, 4.0f, 8.0f},
                         materials.GetMaterialId("Carpet"),
                         materials.GetMaterialId("Plasterboard"),
                         materials.GetMaterialId("Concrete"),
                         {0.0f, 2.0f, 0.0f});
    scene.AddQuad({-1.5f, 0.2f, 0.5f}, {1.5f, 0.2f, 0.5f}, {1.5f, 2.8f, 0.5f}, {-1.5f, 2.8f, 0.5f},
                  materials.GetMaterialId("WoodPanels"));
    scene.Finalize();

    std::vector<AcousticRay> omniRays;
    omniRays.reserve(500);
    const float golden = 1.0f + std::sqrt(5.0f);
    for (int i = 0; i < 500; ++i) {
        const float z = 1.0f - (2.0f * (static_cast<float>(i) + 0.5f)) / 500.0f;
        const float sinT = std::sqrt(std::max(0.0f, 1.0f - z * z));
        const float phi = 3.14159265f * golden * static_cast<float>(i);
        const glm::vec3 dir{sinT * std::cos(phi), sinT * std::sin(phi), z};
        const glm::vec3 origin{0.3f * std::sin(phi), 1.7f + 0.4f * z, -0.8f};
        omniRays.emplace_back(origin, dir);
    }
    verifyAgainstScalar(scene.GetTriangles(), omniRays, 0.001f, 1000.0f,
                        "BVH TrianglePacket4 matches scalar across 500 omni rays in baffled room");
}

void TestBvh4DeepTreeParity() {
    Expect(sizeof(BVH4Node) == 128 && alignof(BVH4Node) == 32,
           "BVH4Node is 128 bytes and 32-byte aligned");

    // Build a multi-level tessellated room + interior grid (800+ triangles) to exercise deep BVH4 collapse.
    const auto& materials = AcousticMaterialLibrary::Instance();
    const uint32_t wallMat = materials.GetMaterialId("Concrete");
    const uint32_t baffleMat = materials.GetMaterialId("WoodPanels");

    AcousticSceneGeometry geom;
    geom.AddShoeboxRoom({12.0f, 5.0f, 10.0f}, wallMat, wallMat, wallMat, {0.0f, 2.5f, 0.0f});
    constexpr int kGrid = 18; // 18 * 18 * 2 = 648 interior baffle triangles
    for (int iy = 0; iy < kGrid; ++iy) {
        for (int ix = 0; ix < kGrid; ++ix) {
            const float x0 = -3.0f + 6.0f * static_cast<float>(ix) / static_cast<float>(kGrid);
            const float x1 = -3.0f + 6.0f * static_cast<float>(ix + 1) / static_cast<float>(kGrid);
            const float y0 = 0.5f + 3.5f * static_cast<float>(iy) / static_cast<float>(kGrid);
            const float y1 = 0.5f + 3.5f * static_cast<float>(iy + 1) / static_cast<float>(kGrid);
            const float z0 = 0.25f * std::sin(x0 + y0);
            const float z1 = 0.25f * std::sin(x1 + y1);
            geom.AddQuad({x0, y0, z0}, {x1, y0, z1}, {x1, y1, z1}, {x0, y1, z0}, baffleMat);
        }
    }
    geom.Finalize();

    BVH bvh;
    bvh.Build(geom);
    Expect(bvh.GetBVH4NodeCount() > 1 && bvh.GetBVH4NodeCount() < bvh.GetNodeCount(),
           "BVH4 collapses binary BVH into fewer wide nodes");

    bool parityOk = true;
    const float golden = 1.0f + std::sqrt(5.0f);
    for (int i = 0; i < 1000; ++i) {
        const float z = 1.0f - (2.0f * (static_cast<float>(i) + 0.5f)) / 1000.0f;
        const float sinT = std::sqrt(std::max(0.0f, 1.0f - z * z));
        const float phi = 3.14159265f * golden * static_cast<float>(i);
        const glm::vec3 dir{sinT * std::cos(phi), sinT * std::sin(phi), z};
        const glm::vec3 origin{0.5f * std::cos(phi), 2.2f + 0.3f * z, -2.0f};
        const AcousticRay ray(origin, dir);

        const AcousticHit h4 = bvh.Intersect(ray, 0.001f, 50.0f);
        const AcousticHit hb = bvh.IntersectBinary(ray, 0.001f, 50.0f);
        const bool a4 = bvh.IntersectAny(ray, 0.001f, 3.0f);
        const bool ab = bvh.IntersectAnyBinary(ray, 0.001f, 3.0f);

        if (h4.HasHit() != hb.HasHit() || a4 != ab) {
            parityOk = false;
            break;
        }
        if (h4.HasHit() && (std::abs(h4.distance - hb.distance) > 1e-4f ||
                            h4.triangleIndex != hb.triangleIndex ||
                            h4.materialId != hb.materialId)) {
            parityOk = false;
            break;
        }
    }
    Expect(parityOk, "BVH4 Intersect and IntersectAny match binary BVH across 1000 rays on 660-triangle scene");
}

bool SameTraceStats(const acoustics::TraceStats& a, const acoustics::TraceStats& b) {
    return a.emitted == b.emitted
        && a.segments == b.segments
        && a.surfaceHits == b.surfaceHits
        && a.earHits == b.earHits
        && a.leftEarHits == b.leftEarHits
        && a.rightEarHits == b.rightEarHits
        && a.headOcclusions == b.headOcclusions
        && a.escaped == b.escaped
        && a.russianRouletteKills == b.russianRouletteKills
        && a.transmissions == b.transmissions;
}

double SumEchogramEnergy(const acoustics::Echogram& echogram) {
    double sum = 0.0;
    const auto accumulate = [&](const std::vector<OctaveBands>& channel) {
        for (const OctaveBands& bin : channel) {
            for (size_t band = 0; band < OctaveBands::Count; ++band) {
                sum += static_cast<double>(bin[band]);
            }
        }
    };
    accumulate(echogram.left);
    accumulate(echogram.right);
    return sum;
}

bool EchogramsIdentical(const acoustics::Echogram& a, const acoustics::Echogram& b) {
    if (a.left.size() != b.left.size() || a.right.size() != b.right.size()) {
        return false;
    }
    for (size_t i = 0; i < a.left.size(); ++i) {
        for (size_t band = 0; band < OctaveBands::Count; ++band) {
            if (a.left[i][band] != b.left[i][band] || a.right[i][band] != b.right[i][band]) {
                return false;
            }
        }
    }
    return true;
}

void TestSoundSourceLifetime() {
    using namespace acoustics;
    LightEnvironment lights;
    lights.AddPointLight(PointLight{});
    lights.AddSpotLight(SpotLight{});
    SoundSources legacy;
    legacy.ImportLightsOnce(lights);
    const SourceId first = legacy.begin()->first;
    const SourceId second = std::next(legacy.begin())->first;
    lights.Clear();
    legacy.At(second).position = {2, 3, 4};
    legacy.ImportLightsOnce(lights);
    Expect(legacy.size() == 2 && legacy.At(first).pattern == Source::Pattern::Omni &&
           legacy.At(second).pattern == Source::Pattern::Cone,
           "Legacy lights imported once and independent after clearing lights");

    legacy.Remove(first);
    const auto replacement = legacy.Add(SoundSource{});
    Expect(first != replacement && second != replacement &&
           legacy.At(second).position == glm::vec3(2, 3, 4), "Remove/add preserves other IDs and poses");
    legacy.Remove(second);
    legacy.Remove(replacement);
    lights.AddPointLight(PointLight{});
    legacy.ImportLightsOnce(lights);
    Expect(legacy.empty(), "Deleting all sources does not trigger another light import");

    SoundSources explicitScene;
    SoundSource parallel;
    parallel.pattern = Source::Pattern::Parallel;
    parallel.direction = {2, 0, 0};
    parallel.dryWavPath = "custom.wav";
    const auto id = explicitScene.Add(parallel);
    explicitScene.ImportLightsOnce(lights);
    const auto emitted = explicitScene.At(id).ToEmitter(0.001f);
    Expect(explicitScene.size() == 1 && id != first && emitted.direction == glm::vec3(1, 0, 0) &&
           Near(emitted.position.x, -emitted.emitterRadius - 0.001, 1e-5) &&
           explicitScene.At(id).dryWavPath == parallel.dryWavPath,
           "Explicit scene sources override lights and preserve Parallel offset");
}

void TestSourceMix() {
    using namespace acoustics;
    const BVH bvh;
    AcousticMaterialLibrary materials;
    Simulator simulator(bvh, materials);
    Receiver listener;
    listener.headShadow = false;
    Settings cfg;
    cfg.maxDuration = 0.02f;
    cfg.enableDirectSound = true;
    cfg.raysPerSource = 64;
    cfg.maxBounces = 0;
    cfg.airAbsorption = OctaveBands::Zero();
    Source nearSource;
    nearSource.position = {1, 0, 0};
    Source louder = nearSource;
    louder.power = OctaveBands(4.0f);
    Source farSource = nearSource;
    farSource.position.x = 2;
    Echogram sum(cfg.maxDuration);
    SourceResponses responses;
    TraceSources(simulator, {{51, nearSource}, {13, farSource}}, listener, sum, responses, cfg);
    const auto& nearEcho = responses.at(51).echogram;
    const auto& farEcho = responses.at(13).echogram;
    const auto arrival = [&](float distance) {
        return static_cast<size_t>(distance / cfg.speedOfSound * sum.sampleRate);
    };
    const auto r = arrival(1 - listener.earSpacing / 2);
    const auto l = arrival(1 + listener.earSpacing / 2);
    const auto f = arrival(2 - listener.earSpacing / 2);
    const auto ratio = std::pow((2 - listener.earSpacing / 2) / (1 - listener.earSpacing / 2), 2);
    bool ears = r < l;
    for (size_t b = 0; b < OctaveBands::Count; ++b) {
        ears &= nearEcho.right[r][b] > nearEcho.left[l][b] && nearEcho.left[l][b] > 0 &&
                nearEcho.left[r][b] == 0 && farEcho.right[f][b] > 0 &&
                Near(nearEcho.right[r][b] / farEcho.right[f][b], ratio, 1e-4);
    }
    Expect(ears, "Per-ID direct arrival, ear asymmetry and inverse square falloff in all bands");

    TraceSources(simulator, {{51, nearSource}, {13, louder}}, listener, sum, responses, cfg);
    const auto ir = responses.at(51).Impulse();
    const auto loud = responses.at(13).Impulse();
    const MonoAudio pulse{48000, {1}};
    const auto mix = MixResponses(responses, {{51, &pulse}, {13, &pulse}});
    bool linear = ir.ok && loud.ok && mix.ok && mix.audio.left.size() == ir.audio.left.size();
    double energy = 0;
    for (size_t i = 0; linear && i < ir.audio.left.size(); ++i) {
        linear &= Near(loud.audio.left[i], 2 * ir.audio.left[i], 1e-7) &&
                  Near(loud.audio.right[i], 2 * ir.audio.right[i], 1e-7) &&
                  Near(mix.audio.left[i], 3 * ir.audio.left[i], 1e-7) &&
                  Near(mix.audio.right[i], 3 * ir.audio.right[i], 1e-7);
        energy += std::abs(ir.audio.left[i]);
    }
    Expect(linear && energy > 0, "Shared clip mixed as two IRs with 4x power and 2x amplitude");
    const MonoAudio delay{48000, {0, 1}};
    const auto shifted = MixResponses(responses, {{13, &delay}, {51, &pulse}});
    bool routed = shifted.ok && shifted.audio.left.size() == ir.audio.left.size() + 1;
    for (size_t i = 1; routed && i < ir.audio.left.size(); ++i) {
        routed &= Near(shifted.audio.left[i], ir.audio.left[i] + loud.audio.left[i-1], 1e-7) &&
                  Near(shifted.audio.right[i], ir.audio.right[i] + loud.audio.right[i-1], 1e-7);
    }
    Expect(routed && !MixResponses(responses, {{51, &pulse}}).ok,
           "Clip lookup by ID, unequal lengths and missing input detection");
    for (SourceId invalid : {0u, 51u}) {
        bool rejected = false;
        try {
            TraceSources(simulator, {{51, nearSource}, {invalid, louder}}, listener, sum, responses, cfg);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        Expect(rejected, "Reject reserved or duplicate ID before tracing");
    }
}

void TestSourceBackends() {
    using namespace acoustics;
    AcousticMaterialLibrary materials;
    const auto wall = materials.RegisterMaterial({"Diffuse room", OctaveBands(0.2f), 1.0f});
    AcousticSceneGeometry room;
    room.AddShoeboxRoom({8, 4, 8}, wall, wall, wall, {0, 2, 0});
    BVH bvh;
    bvh.Build(room);
    const auto revision = bvh.Revision();
    Simulator simulator(bvh, materials);
    Receiver listener;
    listener.headCenter = {0, 1.5f, 0};
    listener.earRadius = 0.12f;
    Settings cfg;
    cfg.enableDirectSound = true;
    cfg.raysPerSource = 4096;
    cfg.maxDuration = 0.08f;
    cfg.matchSimdRandomDraws = true;
    cfg.numThreads = 4;
    const std::vector<IdentifiedSource> original{
        {71, Source{.position = {-1, 1.5f, 0}}},
        {11, Source{.position = {1, 1.5f, 0}}},
        {49, Source{.position = {0, 1.5f, -2}}},
        {2, Source{.position = {0, 1.5f, 2}}}
    };
    const auto run = [&](ExecutionBackend backend, bool parallel) {
        cfg.backend = backend;
        cfg.enableOpenMP = parallel;
        const auto label = std::string(ExecutionBackendName(backend)) + (parallel ? " OpenMP" : "");
        Echogram combined(cfg.maxDuration);
        SourceResponses results;
        for (size_t count : {1u, 2u, 4u}) {
            const std::vector<IdentifiedSource> subset(original.begin(), original.begin() + count);
            const auto stats = TraceSources(simulator, subset, listener, combined, results, cfg);
            Echogram expected(cfg.maxDuration);
            TraceStats totals{};
            bool separate = results.size() == count;
            for (const auto& src : subset) {
                const auto& response = results.at(src.id);
                separate &= response.stats.emitted == cfg.raysPerSource && response.HasEnergy();
                expected.MergeFrom(response.echogram);
                totals += response.stats;
            }
            Expect(separate && stats.emitted == count * cfg.raysPerSource &&
                   SameTraceStats(stats, totals) && EchogramsIdentical(combined, expected) &&
                   ResolveExecutionBackend(backend) == backend &&
                   (!parallel || simulator.LastActiveThreads() == 4),
                   label + " isolated responses and N rays per source, count=" + std::to_string(count));
        }
        auto changed = original;
        changed.front().emitter.position.x = -3;
        std::reverse(changed.begin(), changed.end());
        SourceResponses moved;
        TraceSources(simulator, changed, listener, combined, moved, cfg);
        bool isolated = true;
        for (const auto& src : original) {
            const auto& previous = results.at(src.id).echogram;
            isolated &= EchogramsIdentical(previous, moved.at(src.id).echogram) == (src.id != 71);
        }
        TraceSources(simulator, {original[2]}, listener, combined, moved, cfg);
        Expect(isolated && moved.size() == 1 &&
               EchogramsIdentical(combined, results.at(49).echogram) && bvh.Revision() == revision,
               label + " move, reorder and solo preserve unrelated responses and geometry");

        // Direct-only comparison with the legacy multi-source entry point is
        // independent of its order-dependent RNG and of the SIMD math path.
        auto direct = cfg;
        direct.maxBounces = 0;
        std::vector<Source> emitters;
        for (const auto& src : original) emitters.push_back(src.emitter);
        Echogram legacy(cfg.maxDuration);
        simulator.Run(emitters, listener, legacy, direct);
        TraceSources(simulator, original, listener, combined, results, direct);
        Expect(EchogramsIdentical(legacy, combined), label + " direct sound counted exactly once");
        return results;
    };
    const auto reference = run(ExecutionBackend::Serial, false);
    for (const auto backend : {ExecutionBackend::Serial, ExecutionBackend::Sse2, ExecutionBackend::Avx2}) {
        if (ResolveExecutionBackend(backend) != backend) continue;
        for (const bool parallel : {false, true}) {
#if !defined(ACOUSTICS_HAS_OPENMP)
            if (parallel) continue;
#endif
            if (!parallel && backend == ExecutionBackend::Serial) continue;
            const auto actual = run(backend, parallel);
            bool equal = true;
            for (const auto& [id, item] : actual)
                equal &= EchogramsIdentical(item.echogram, reference.at(id).echogram);
            Expect(equal, "Per-source direct sound parity with Serial");
        }
    }
}

void TestOpenMPRayDistribution() {
#if !defined(ACOUSTICS_HAS_OPENMP)
    std::cout << "SKIP OpenMP ray distribution (ACOUSTICS_HAS_OPENMP is off)\n";
    return;
#else
    std::cout << "OpenMP _OPENMP=" << _OPENMP
              << " max_threads=" << omp_get_max_threads() << "\n";

    const auto& materials = AcousticMaterialLibrary::Instance();
    const uint32_t wall = materials.GetMaterialId("Uniform02");
    AcousticSceneGeometry geom;
    geom.AddShoeboxRoom({10.0f, 3.0f, 8.0f}, wall, wall, wall, {0.0f, 1.5f, 0.0f});
    geom.Finalize();
    BVH bvh;
    bvh.Build(geom);
    const acoustics::Simulator simulator(bvh, materials);

    acoustics::Receiver listener;
    listener.headCenter = {0.0f, 1.5f, 0.5f};
    listener.headShadow = true;

    acoustics::Source omni;
    omni.pattern = acoustics::Source::Pattern::Omni;
    omni.position = {0.0f, 1.5f, -1.5f};
    omni.power = OctaveBands(3.0f);

    const auto run = [&](acoustics::Settings settings, const std::vector<acoustics::Source>& sources,
                          std::vector<acoustics::RayDebugSegment>* debug = nullptr) {
        acoustics::Echogram echogram(settings.maxDuration);
        const acoustics::TraceStats stats = simulator.Run(sources, listener, echogram, settings, debug);
        return std::tuple<acoustics::TraceStats, acoustics::Echogram, int>{
            stats, std::move(echogram), simulator.LastActiveThreads()
        };
    };

    acoustics::Settings serialCfg;
    serialCfg.raysPerSource = 1500u;
    serialCfg.maxBounces = 12u;
    serialCfg.maxDuration = 0.4f;
    serialCfg.randomSeed = 42u;
    serialCfg.backend = acoustics::ExecutionBackend::Serial;
    serialCfg.SetAirConditions({});
    serialCfg.enableOpenMP = false;

    const auto serialA = run(serialCfg, {omni});
    const auto serialB = run(serialCfg, {omni});
    Expect(SameTraceStats(std::get<0>(serialA), std::get<0>(serialB))
               && EchogramsIdentical(std::get<1>(serialA), std::get<1>(serialB))
               && std::get<2>(serialA) == 1,
           "Serial without OpenMP stays repeatable on one thread");

    acoustics::Settings sseCfg = serialCfg;
    sseCfg.backend = acoustics::ExecutionBackend::Sse2;
    const auto sseA = run(sseCfg, {omni});
    const auto sseB = run(sseCfg, {omni});
    Expect(SameTraceStats(std::get<0>(sseA), std::get<0>(sseB))
               && EchogramsIdentical(std::get<1>(sseA), std::get<1>(sseB)),
           "SSE2 without OpenMP stays repeatable");

    if (acoustics::CpuSupportsAvx2AndFma()) {
        acoustics::Settings avxCfg = serialCfg;
        avxCfg.backend = acoustics::ExecutionBackend::Avx2;
        const auto avxA = run(avxCfg, {omni});
        const auto avxB = run(avxCfg, {omni});
        Expect(SameTraceStats(std::get<0>(avxA), std::get<0>(avxB))
                   && EchogramsIdentical(std::get<1>(avxA), std::get<1>(avxB)),
               "AVX2 without OpenMP stays repeatable");
    }

    const int threadCounts[] = {1, 2, 4, 8, 16};
    const uint32_t rayCounts[] = {1u, 7u, 8u, 9u, 17u, 1003u};
    const acoustics::ExecutionBackend backends[] = {
        acoustics::ExecutionBackend::Serial,
        acoustics::ExecutionBackend::Sse2,
        acoustics::ExecutionBackend::Avx2
    };

    for (acoustics::ExecutionBackend backend : backends) {
        if (backend == acoustics::ExecutionBackend::Avx2 && !acoustics::CpuSupportsAvx2AndFma()) {
            continue;
        }
        const char* name = acoustics::ExecutionBackendName(backend);
        acoustics::Settings base = serialCfg;
        base.backend = backend;
        base.enableOpenMP = true;
        base.workSchedule = acoustics::WorkSchedule::Static;
        base.raysPerSource = 1003u;

        acoustics::Settings one = base;
        one.numThreads = 1;
        const auto reference = run(one, {omni});
        Expect(std::get<0>(reference).emitted == 1003u && std::get<2>(reference) == 1,
               std::string(name) + " OpenMP 1 thread traces every ray once");

        for (uint32_t rays : rayCounts) {
            acoustics::Settings cfg = base;
            cfg.raysPerSource = rays;
            cfg.numThreads = 16;
            const auto once = run(cfg, {omni});
            const auto twice = run(cfg, {omni});
            Expect(std::get<0>(once).emitted == rays
                       && SameTraceStats(std::get<0>(once), std::get<0>(twice))
                       && EchogramsIdentical(std::get<1>(once), std::get<1>(twice))
                       && std::get<2>(once) == 16,
                   std::string(name) + " OpenMP 16 threads covers N=" + std::to_string(rays) + " exactly and repeats");
        }

        for (int threads : threadCounts) {
            acoustics::Settings cfg = base;
            cfg.numThreads = threads;
            std::vector<acoustics::RayDebugSegment> debug;
            const auto result = run(cfg, {omni}, &debug);
            Expect(std::get<2>(result) == threads
                       && SameTraceStats(std::get<0>(result), std::get<0>(reference))
                       && std::abs(SumEchogramEnergy(std::get<1>(result)) - SumEchogramEnergy(std::get<1>(reference)))
                              <= 1e-4
                       && !debug.empty(),
                   std::string(name) + " OpenMP static " + std::to_string(threads)
                       + " threads matches the 1-thread OpenMP result");
        }

        for (acoustics::WorkSchedule schedule : {acoustics::WorkSchedule::Dynamic, acoustics::WorkSchedule::Guided}) {
            acoustics::Settings cfg = base;
            cfg.numThreads = 8;
            cfg.workSchedule = schedule;
            cfg.parallelChunkSize = 64u;
            const auto result = run(cfg, {omni});
            const double energyDelta = std::abs(
                SumEchogramEnergy(std::get<1>(result)) - SumEchogramEnergy(std::get<1>(reference))
            );
            Expect(std::get<2>(result) == 8
                       && SameTraceStats(std::get<0>(result), std::get<0>(reference))
                       && energyDelta <= 1e-3,
                   std::string(name) + std::string(schedule == acoustics::WorkSchedule::Dynamic
                       ? " dynamic"
                       : " guided")
                       + " schedule matches static OpenMP stats");
        }

        if (backend != acoustics::ExecutionBackend::Serial) {
            acoustics::Settings plain = base;
            plain.enableOpenMP = false;
            plain.raysPerSource = 1003u;
            const auto native = run(plain, {omni});
            const double nativeEnergy = SumEchogramEnergy(std::get<1>(native));
            const double openMpEnergy = SumEchogramEnergy(std::get<1>(reference));
            const double scale = std::max(1.0, std::abs(nativeEnergy));
            Expect(SameTraceStats(std::get<0>(native), std::get<0>(reference))
                       && std::abs(nativeEnergy - openMpEnergy) / scale <= 1e-5,
                   std::string(name) + " OpenMP matches the existing kernel without OpenMP");
        }
    }

    acoustics::Settings directCfg = serialCfg;
    directCfg.enableDirectSound = true;
    directCfg.raysPerSource = 128u;
    directCfg.maxBounces = 0u;
    directCfg.maxDuration = 0.1f;
    directCfg.airAbsorption = OctaveBands::Zero();
    directCfg.enableOpenMP = false;
    acoustics::Receiver directListener;
    directListener.headCenter = {0.0f, 1.5f, 0.0f};
    directListener.headShadow = true;
    acoustics::Source directSource;
    directSource.pattern = acoustics::Source::Pattern::Omni;
    directSource.position = {2.0f, 1.5f, 0.0f};
    directSource.power = OctaveBands(1.0f);

    const auto runDirect = [&](acoustics::Settings settings) {
        acoustics::Echogram echogram(settings.maxDuration);
        const acoustics::TraceStats stats =
            simulator.Run({directSource}, directListener, echogram, settings, nullptr);
        return std::tuple<acoustics::TraceStats, acoustics::Echogram, int>{
            stats, std::move(echogram), simulator.LastActiveThreads()
        };
    };

    const auto directSerial = runDirect(directCfg);
    directCfg.enableOpenMP = true;
    directCfg.numThreads = 5;
    directCfg.workSchedule = acoustics::WorkSchedule::Static;
    const auto directParallel = runDirect(directCfg);
    double leftEnergy = 0.0;
    double rightEnergy = 0.0;
    for (const OctaveBands& bin : std::get<1>(directParallel).left) {
        leftEnergy += static_cast<double>(bin[3]);
    }
    for (const OctaveBands& bin : std::get<1>(directParallel).right) {
        rightEnergy += static_cast<double>(bin[3]);
    }
    Expect(EchogramsIdentical(std::get<1>(directSerial), std::get<1>(directParallel))
               && std::get<0>(directParallel).emitted == 128u
               && std::get<0>(directParallel).earHits == std::get<0>(directSerial).earHits
               && leftEnergy > 0.0 && rightEnergy > leftEnergy
               && std::get<2>(directParallel) == 5,
           "Direct sound is deposited once per source and matches Serial under OpenMP");

    acoustics::Source second = directSource;
    second.position = {-1.5f, 1.5f, 0.4f};
    directCfg.numThreads = 4;
    acoustics::Echogram twoSources(directCfg.maxDuration);
    const acoustics::TraceStats twoStats =
        simulator.Run({directSource, second}, directListener, twoSources, directCfg, nullptr);
    acoustics::Echogram firstOnly(directCfg.maxDuration);
    acoustics::Echogram secondOnly(directCfg.maxDuration);
    simulator.Run({directSource}, directListener, firstOnly, directCfg, nullptr);
    simulator.Run({second}, directListener, secondOnly, directCfg, nullptr);
    firstOnly.MergeFrom(secondOnly);
    Expect(twoStats.emitted == 256u && EchogramsIdentical(twoSources, firstOnly),
           "Two sources deposit direct sound once each, not once per ray");

    AcousticMaterialLibrary diffuseMaterials;
    const auto diffuseId = diffuseMaterials.RegisterMaterial({"OpenMP diffuse", OctaveBands(0.2f), 1.0f});
    AcousticSceneGeometry diffuseRoom;
    diffuseRoom.AddShoeboxRoom({10.0f, 3.0f, 8.0f}, diffuseId, diffuseId, diffuseId, {0.0f, 1.5f, 0.0f});
    const double eyring = diffuseRoom.CalculateEyringRT60(3, diffuseMaterials);
    const double sabine = diffuseRoom.CalculateSabineRT60(3, diffuseMaterials);
    diffuseRoom.Finalize();
    BVH diffuseBvh;
    diffuseBvh.Build(diffuseRoom);
    const acoustics::Simulator diffuseSim(diffuseBvh, diffuseMaterials);

    acoustics::Settings physical;
    physical.raysPerSource = 64000u;
    physical.maxBounces = 40u;
    physical.maxDuration = 1.5f;
    physical.randomSeed = 42u;
    physical.airAbsorption = OctaveBands::Zero();
    physical.backend = acoustics::ExecutionBackend::Serial;
    physical.enableOpenMP = false;
    acoustics::Receiver diffuseListener;
    diffuseListener.headCenter = {0.0f, 1.5f, 0.5f};
    diffuseListener.headShadow = false;
    acoustics::Source diffuseSource;
    diffuseSource.position = {0.0f, 1.5f, -1.5f};
    diffuseSource.power = OctaveBands(1.0f);

    const auto runPhysical = [&](acoustics::Settings settings) {
        acoustics::Echogram echogram(settings.maxDuration);
        const acoustics::TraceStats stats =
            diffuseSim.Run({diffuseSource}, diffuseListener, echogram, settings, nullptr);
        const acoustics::RoomMetricsResult metrics = acoustics::RoomMetrics::Compute(echogram);
        return std::tuple<acoustics::TraceStats, double, acoustics::ScalarMetric>{
            stats, SumEchogramEnergy(echogram), metrics.left.bands[3].rt60FromT30
        };
    };

    const auto physicalSerial = runPhysical(physical);
    physical.enableOpenMP = true;
    physical.numThreads = 4;
    physical.workSchedule = acoustics::WorkSchedule::Static;
    const auto physicalScalar = runPhysical(physical);
    const double serialEnergy = std::get<1>(physicalSerial);
    const double scalarEnergy = std::get<1>(physicalScalar);
    Expect(std::get<0>(physicalScalar).emitted == 64000u
               && std::isfinite(scalarEnergy) && scalarEnergy > 0.0
               && serialEnergy > 0.0
               && std::abs(scalarEnergy - serialEnergy) / serialEnergy < 0.25,
           "Scalar OpenMP energy stays in the same physical range as Serial");

    const acoustics::ScalarMetric serialRt60 = std::get<2>(physicalSerial);
    const acoustics::ScalarMetric scalarRt60 = std::get<2>(physicalScalar);
    std::cout << "  OpenMP physical RT60 serial="
              << (serialRt60.IsValid() ? serialRt60.value : -1.0)
              << " scalar4=" << (scalarRt60.IsValid() ? scalarRt60.value : -1.0)
              << " Eyring=" << eyring << " Sabine=" << sabine << "\n";
    Expect(serialRt60.IsValid() && scalarRt60.IsValid()
               && scalarRt60.value >= eyring * 0.75 && scalarRt60.value <= sabine * 1.25
               && std::abs(scalarRt60.value - serialRt60.value) < 0.15,
           "Scalar OpenMP 1 kHz RT60 stays near Serial and the diffuse-room references");

    if (acoustics::CpuSupportsAvx2AndFma()) {
        physical.backend = acoustics::ExecutionBackend::Avx2;
        physical.enableOpenMP = false;
        const auto avxNative = runPhysical(physical);
        physical.enableOpenMP = true;
        physical.numThreads = 8;
        const auto avxParallel = runPhysical(physical);
        const double avxScale = std::max(1.0, std::abs(std::get<1>(avxNative)));
        Expect(SameTraceStats(std::get<0>(avxNative), std::get<0>(avxParallel))
                   && std::abs(std::get<1>(avxNative) - std::get<1>(avxParallel)) / avxScale <= 1e-4
                   && diffuseSim.LastActiveThreads() == 8,
               "AVX2 OpenMP keeps the native kernel statistics and energy");
        const acoustics::ScalarMetric avxRt60 = std::get<2>(avxParallel);
        Expect(avxRt60.IsValid() && avxRt60.value >= eyring * 0.75 && avxRt60.value <= sabine * 1.25,
               "AVX2 OpenMP 1 kHz RT60 stays between the diffuse-room references");
    }
#endif
}

void TestWallTransmissionAndThickness() {
    auto buildWallBvh = [](float halfThick, uint32_t matId) {
        std::vector<AcousticTriangle> tris;
        auto addQuad = [&](glm::vec3 a, glm::vec3 b, glm::vec3 c, glm::vec3 d) {
            tris.emplace_back(a, b, c, matId);
            tris.emplace_back(a, c, d, matId);
        };
        const float x0 = -halfThick, x1 = halfThick;
        const float y0 = -3.0f, y1 = 3.0f;
        const float z0 = -3.0f, z1 = 3.0f;
        addQuad({x0, y0, z0}, {x0, y0, z1}, {x0, y1, z1}, {x0, y1, z0}); // -X
        addQuad({x1, y0, z1}, {x1, y0, z0}, {x1, y1, z0}, {x1, y1, z1}); // +X
        addQuad({x0, y0, z0}, {x1, y0, z0}, {x1, y0, z1}, {x0, y0, z1}); // -Y
        addQuad({x0, y1, z1}, {x1, y1, z1}, {x1, y1, z0}, {x0, y1, z0}); // +Y
        addQuad({x1, y0, z0}, {x0, y0, z0}, {x0, y1, z0}, {x1, y1, z0}); // -Z
        addQuad({x0, y0, z1}, {x1, y0, z1}, {x1, y1, z1}, {x0, y1, z1}); // +Z
        BVH bvh;
        bvh.Build(std::move(tris));
        return bvh;
    };

    AcousticMaterialLibrary mats;
    const uint32_t wallMat = mats.RegisterMaterial(AcousticMaterial(
        "TestWall",
        OctaveBands(0.20f),
        0.10f,
        OctaveBands(0.20f),
        OctaveBands(4.0f)
    ));

    acoustics::Source src;
    src.pattern = acoustics::Source::Pattern::Omni;
    src.position = {-1.0f, 0.0f, 0.0f};
    src.power = OctaveBands(1.0f);

    acoustics::Receiver listener;
    listener.headCenter = {1.0f, 0.0f, 0.0f};
    listener.forward = {-1.0f, 0.0f, 0.0f};
    listener.right = {0.0f, 0.0f, -1.0f};
    listener.earRadius = 0.25f;

    // A transmitted emitter and a visible emitter share the same wall and listener.
    // Compare energy per ear and band including the reflected contribution.
    const auto slab = buildWallBvh(0.05f, wallMat);
    acoustics::Simulator separatedSim(slab, mats);
    acoustics::Source visible = src;
    visible.position = {2.0f, 0.0f, 0.0f};
    const std::vector<acoustics::IdentifiedSource> pair{{1, src}, {27, visible}};
    acoustics::Settings paired;
    paired.matchSimdRandomDraws = true;
    paired.enableDirectSound = true;
    paired.maxBounces = 4;
    paired.maxDuration = 0.04f;
    paired.numThreads = 4;
    acoustics::Echogram sum(paired.maxDuration);
    acoustics::SourceResponses reference;
    acoustics::TraceSources(separatedSim, pair, listener, sum, reference, paired);
    const auto integrate = [](const auto& bins, size_t band) {
        double energy = 0;
        for (const auto& bin : bins) energy += bin[band];
        return energy;
    };
    for (auto backend : {acoustics::ExecutionBackend::Serial, acoustics::ExecutionBackend::Sse2,
                         acoustics::ExecutionBackend::Avx2}) {
        if (acoustics::ResolveExecutionBackend(backend) != backend) continue;
        for (bool parallel : {false, true}) {
#if !defined(ACOUSTICS_HAS_OPENMP)
            if (parallel) continue;
#endif
            paired.backend = backend;
            paired.enableOpenMP = parallel;
            acoustics::SourceResponses actual;
            const auto stats = acoustics::TraceSources(separatedSim, pair, listener, sum, actual, paired);
            bool parity = stats.emitted == 2 * paired.raysPerSource &&
                          actual.at(1).stats.transmissions > 0 && actual.at(1).HasEnergy() &&
                          actual.at(27).stats.surfaceHits > 0;
            for (const auto& [id, response] : actual) {
                const auto& expected = reference.at(id).echogram;
                for (size_t band = 0; band < OctaveBands::Count; ++band) {
                    const double left = integrate(expected.left, band);
                    const double right = integrate(expected.right, band);
                    parity &= Near(integrate(response.echogram.left, band), left, 1e-9 + 2e-4 * left);
                    parity &= Near(integrate(response.echogram.right, band), right, 1e-9 + 2e-4 * right);
                }
            }
            Expect(parity, std::string(acoustics::ExecutionBackendName(backend)) +
                   (parallel ? " OpenMP" : "") + " two-source wall energy parity by ear and band");
        }
    }

    auto runWall = [&](float thick, acoustics::ExecutionBackend backend, bool enableTrans) {
        auto bvh = buildWallBvh(thick * 0.5f, wallMat);
        acoustics::Settings cfg;
        cfg.backend = backend;
        cfg.raysPerSource = 50000u;
        cfg.maxBounces = 4u;
        cfg.enableDirectSound = true;
        cfg.enableTransmission = enableTrans;
        acoustics::Echogram echo(cfg.maxDuration);
        acoustics::Simulator sim(bvh, mats);
        const auto st = sim.Run({src}, listener, echo, cfg);
        return std::pair{st, SumEchogramEnergy(echo)};
    };

    const auto [offSt, offEnergy] = runWall(0.10f, acoustics::ExecutionBackend::Serial, false);
    Expect(offSt.transmissions == 0 && offSt.earHits == 0 && offEnergy == 0.0,
           "Wall blocks all sound when enableTransmission is false");

    for (auto backend : {acoustics::ExecutionBackend::Serial,
                         acoustics::ExecutionBackend::Sse2,
                         acoustics::ExecutionBackend::Avx2}) {
        if (backend == acoustics::ExecutionBackend::Sse2 && !acoustics::CpuSupportsSse2()) continue;
        if (backend == acoustics::ExecutionBackend::Avx2 && !acoustics::CpuSupportsAvx2AndFma()) continue;

        const auto [thinSt, thinE] = runWall(0.10f, backend, true);
        const auto [thickSt, thickE] = runWall(0.50f, backend, true);
        Expect(thinSt.transmissions > 0 && thinSt.earHits > 0 && thinE > 0.0,
               std::string(acoustics::ExecutionBackendName(backend)) + " transmits sound through thin wall");
        Expect(thickE > 0.0 && thickE < thinE * 0.5,
               std::string(acoustics::ExecutionBackendName(backend)) + " thicker wall attenuates more than thinner wall");
    }
}

} // namespace

int main() {
    std::cout << "Acoustics steps 5 and 6\n";
    TestBackwardIntegration();
    TestLeadingSilenceDoesNotChangeIntegral();
    TestSchroederMonotoneOnExponential();
    TestRt60AndEdt();
    TestClarityAndDefinition();
    TestFractionalClarityWindow();
    TestDirectSoundOnly();
    TestEmptyAndInvalidInput();
    TestInsufficientDynamicRange();
    TestNoiseFloor();
    TestChannelIndependence();
    TestBroadbandMetrics();
    TestBandpassStability();
    TestImpulseResponseContract();
    TestConvolution();
    TestLateSpikeAndFewRays();
    TestResampleAndRateConversion();

    const auto directory = std::filesystem::temp_directory_path() / "ga-ray-tracing-step56";
    std::filesystem::create_directories(directory);
    TestWavRoundTrip(directory);
    TestSyntheticDemo(directory);
    TestCpuCapabilities();
    TestSimdMathAndExp();
    TestOctaveBandsSimdAndAtDistance();
    TestEchogramMergeAndTraceStats();
    TestBvhTrianglePacket4Parity();
    TestBvh4DeepTreeParity();
    TestSimdRngAndAvx2RayBatch();
    TestAvx2RayRegeneration();
    TestSoundSourceLifetime();
    TestSourceMix();
    TestSourceBackends();
    TestOpenMPRayDistribution();
    TestWallTransmissionAndThickness();

    std::error_code error;
    std::filesystem::remove_all(directory, error);

    if (g_failed != 0) {
        std::cout << g_failed << " test(s) failed\n";
        return 1;
    }
    std::cout << "All acoustics step tests passed\n";
    return 0;
}
