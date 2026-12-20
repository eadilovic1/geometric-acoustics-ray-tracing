#pragma once
#include "acoustics/AudioEngine.h"
#include <complex>

namespace acoustics::live {
struct Spectrum {
    std::vector<float> re, im;
    explicit Spectrum(unsigned bins) : re(bins), im(bins) {}
};

struct Filter {
    unsigned block = 0, partitions = 0;
    std::vector<Spectrum> ear[2];
};

class Plan {
    using Complex = std::complex<float>;
    unsigned b_;
    std::vector<unsigned> reverse_;
    std::vector<Complex> roots_, work_;
    void Transform(bool inverse);
public:
    explicit Plan(unsigned block);
    void PrepareInto(const StereoAudio& ir, Filter& filter);
    Filter Prepare(const StereoAudio& ir);
    friend class DelayLine;
};

// One Push per mono input block. Multiple filters may read the same history.
class DelayLine {
    Plan plan_;
    std::vector<Spectrum> ring_;
    Spectrum sum_;
    std::vector<float> previous_;
    unsigned head_ = 0, valid_ = 0;
public:
    DelayLine(unsigned block, unsigned maxFrames);
    void Reset() noexcept;
    void Push(const float* input) noexcept;
    void Read(const Filter& filter, float* interleaved) noexcept;
};
}
