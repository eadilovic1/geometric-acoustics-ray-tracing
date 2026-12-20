#include "acoustics/StreamingFFT.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace acoustics::live {
Plan::Plan(unsigned b) : b_(b), reverse_(2*b), roots_(b), work_(2*b) {
    if (!std::has_single_bit(b)) throw std::invalid_argument("FFT block must be power of two");
    for (unsigned i=1; i<2*b; ++i)
        reverse_[i] = reverse_[i/2]/2 + (i&1)*b;
    for (unsigned i=0; i<b; ++i) {
        const double angle = -std::numbers::pi*i/b;
        roots_[i] = {float(std::cos(angle)),float(std::sin(angle))};
    }
}

void Plan::Transform(bool inverse) {
    const unsigned n = b_*2;
    for (unsigned i=0; i<n; ++i)
        if (reverse_[i]>i) std::swap(work_[i],work_[reverse_[i]]);
    for (unsigned half=1; half<n; half*=2) {
        const unsigned stride=b_/half;
        for (unsigned base=0; base<n; base+=2*half) {
            for (unsigned i=0; i<half; ++i) {
                const auto w=roots_[i*stride];
                auto& a=work_[base+i];
                auto& b=work_[base+i+half];
                const Complex tw(w.real(), inverse ? -w.imag() : w.imag());
                const Complex t(tw.real()*b.real()-tw.imag()*b.imag(),
                                tw.imag()*b.real()+tw.real()*b.imag());
                b=a-t;
                a+=t;
            }
        }
    }
    if (inverse) for (auto& x : work_) x *= 1.f/n;
}

Filter Plan::Prepare(const StereoAudio& ir) {
    Filter filter;
    PrepareInto(ir,filter);
    return filter;
}

// Only called on an unpublished bank. Keep the high-water allocation across
// different IR lengths, but never read stale partitions after a shorter IR.
void Plan::PrepareInto(const StereoAudio& ir, Filter& filter) {
    if (filter.block && filter.block!=b_) filter={};
    if (!ir.IsFinite() || ir.left.size()!=ir.right.size() || ir.sampleRate!=48000)
        throw std::invalid_argument("Invalid 48 kHz stereo impulse");
    filter.block=b_;
    filter.partitions=unsigned((ir.left.size()+b_-1)/b_);
    for (unsigned e=0; e<2; ++e) {
        const auto& channel=e ? ir.right : ir.left;
        auto& parts=filter.ear[e];
        parts.reserve((channel.size()+b_-1)/b_);
        for (size_t offset=0; offset<channel.size(); offset+=b_) {
            std::fill(work_.begin(),work_.end(),Complex{});
            std::copy_n(channel.begin()+offset,std::min<size_t>(b_,channel.size()-offset),work_.begin());
            Transform(false);
            if (offset/b_==parts.size()) parts.emplace_back(b_+1);
            auto& h=parts[offset/b_];
            for (unsigned k=0; k<=b_; ++k) {
                h.re[k]=work_[k].real();
                h.im[k]=work_[k].imag();
            }
        }
    }
}

DelayLine::DelayLine(unsigned b, unsigned maxFrames)
    : plan_(b), ring_(std::max(1u,(maxFrames+b-1)/b), Spectrum(b+1)), sum_(b+1), previous_(b) {}

void DelayLine::Reset() noexcept {
    valid_=head_=0;
    std::fill(previous_.begin(),previous_.end(),0.f);
}

void DelayLine::Push(const float* input) noexcept {
    const unsigned b=plan_.b_;
    auto& x=plan_.work_;
    std::copy_n(previous_.data(),b,x.begin());
    std::copy_n(input,b,x.begin()+b);
    std::copy_n(input,b,previous_.data());
    plan_.Transform(false);
    head_=head_ ? head_-1 : unsigned(ring_.size()-1);
    if (valid_<ring_.size()) ++valid_;
    auto& spectrum=ring_[head_];
    for (unsigned k=0; k<=b; ++k) {
        spectrum.re[k]=x[k].real();
        spectrum.im[k]=x[k].imag();
    }
}

void DelayLine::Read(const Filter& filter, float* out) noexcept {
    const unsigned b=plan_.b_;
    if (filter.block!=b || filter.partitions>ring_.size()) {
        std::fill_n(out,2*b,0.f);
        return;
    }
    for (unsigned e=0; e<2; ++e) {
        std::fill_n(sum_.re.data(),b+1,0.f);
        std::fill_n(sum_.im.data(),b+1,0.f);
        unsigned pos=head_;
        for (unsigned p=0; p<valid_ && p<filter.partitions; ++p) {
            const auto& h=filter.ear[e][p];
            const auto& x=ring_[pos];
            for (unsigned k=0; k<=b; ++k) {
                sum_.re[k]+=x.re[k]*h.re[k]-x.im[k]*h.im[k];
                sum_.im[k]+=x.re[k]*h.im[k]+x.im[k]*h.re[k];
            }
            if (++pos==ring_.size()) pos=0;
        }
        auto& y=plan_.work_;
        for (unsigned k=0; k<=b; ++k) y[k]={sum_.re[k],sum_.im[k]};
        for (unsigned k=1; k<b; ++k) y[2*b-k]=std::conj(y[k]);
        plan_.Transform(true);
        // Overlap-save discards the circularly aliased first half.
        for (unsigned k=0; k<b; ++k) out[2*k+e]=y[b+k].real();
    }
}
}
