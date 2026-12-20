#include "acoustics/LiveAudio.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <thread>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <mmsystem.h>
#include <avrt.h>
#endif

namespace acoustics::live {
static_assert(std::atomic<float>::is_always_lock_free && std::atomic<unsigned>::is_always_lock_free &&
              std::atomic<bool>::is_always_lock_free);
#ifdef _WIN32
namespace {
// Request multimedia scheduling for this thread only. Revert on this same
// thread, including on waveOutWrite failure. Some hosts disable MMCSS.
struct AudioScheduling {
    DWORD task{};
    HANDLE handle=AvSetMmThreadCharacteristicsW(L"Pro Audio",&task);
    AudioScheduling() {
        if (handle) AvSetMmThreadPriority(handle,AVRT_PRIORITY_HIGH);
        else SetThreadPriority(GetCurrentThread(),THREAD_PRIORITY_ABOVE_NORMAL);
    }
    ~AudioScheduling() {
        if (handle) AvRevertMmThreadCharacteristics(handle);
    }
};
}
#endif
Clip LoadClip(const std::string& file) {
    auto pcm = std::make_shared<MonoAudio>();
    if (!AudioEngine::ReadMonoWav(std::filesystem::path(reinterpret_cast<const char8_t*>(file.c_str())), *pcm).ok || pcm->samples.empty()) return {};
    if (pcm->sampleRate == Rate) return pcm;
    auto aligned = std::make_shared<MonoAudio>();
    if (!AudioEngine::ResampleLinear(*pcm, Rate, *aligned).ok || aligned->samples.empty()) return {};
    return aligned;
}

bool Mixer::Set(unsigned index, SourceId id, Clip clip) {
    if (index >= Capacity || (id && (!clip || clip->samples.empty() || clip->sampleRate != Rate))) return false;
    auto& slot = slots_[index];
    const unsigned old = slot.published.load();
    if (slot.consumed.load() != old) return false;
    slot.tracks[1-old] = {id, std::move(clip)};
    slot.published.store(1-old);
    return true;
}

void Mixer::Controls(unsigned i, bool mute, bool solo, float volume) {
    auto& slot = slots_.at(i);
    slot.mute = mute;
    slot.solo = solo;
    slot.volume = volume;
}

void Mixer::Render(float* out, unsigned frames) noexcept {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    if (!frames || frames > MaxBlock) return;
    std::fill_n(out, frames*2, 0.f);
    if (pause) return;
    bool anySolo = false;
    unsigned count = 0;
    unsigned bank[Capacity];
    for (unsigned i = 0; i < Capacity; ++i) {
        auto& s = slots_[i];
        bank[i] = s.published.load();
        anySolo |= s.tracks[bank[i]].id && s.solo.load();
    }
    const bool repeat = loop.load();
    for (unsigned i = 0; i < Capacity; ++i) {
        auto& s = slots_[i];
        const auto& track = s.tracks[bank[i]];
        const bool reset = s.consumed.load() != bank[i];
        if (reset) {
            s.gain = 0;
            s.position = 0;
            s.cursor = 0;
            s.consumed.store(bank[i]);
        }
        if (!track.id) continue;
        const auto& pcm = track.clip->samples;
        count += repeat || s.position < pcm.size();
        for (unsigned j = 0; j < frames; ++j) {
            if (repeat && s.position >= pcm.size()) s.position = 0;
            input_[j] = s.position < pcm.size() ? pcm[s.position++] : 0.f;
        }
        s.cursor.store(s.position);
        if (effect) effect->Process(i, track.id, input_.data(), wet_.data(), frames, reset);
        const float target = s.mute || (anySolo && !s.solo) ? 0.f : s.volume.load();
        const float step = (target - s.gain) / frames;
        for (unsigned j = 0; j < frames; ++j) {
            s.gain += step;
            for (unsigned ear = 0; ear < 2; ++ear)
                out[2*j+ear] += s.gain * (effect ? wet_[2*j+ear] : input_[j]);
        }
        s.gain = target;
    }
    active = count;
    const float gain = master.load();
    for (unsigned j = 0; j < frames; ++j) {
        const float l = out[2*j]*gain, r = out[2*j+1]*gain;
        const float peak = std::max(std::abs(l), std::abs(r));
        limiter_ = std::min(limiter_ + 0.0001f, peak > 0.98f ? 0.98f/peak : 1.f);
        out[2*j] = l*limiter_;
        out[2*j+1] = r*limiter_;
    }
    const auto elapsed = Clock::now()-start;
    callbackUs = static_cast<unsigned>(std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count());
    if (callbackUs.load()>maxDspUs.load()) maxDspUs=callbackUs.load();
    if (std::chrono::duration<double>(elapsed).count() > double(frames)/Rate) ++misses;
}

Playout::Playout(Mixer& mixer, unsigned block, unsigned depth, std::span<unsigned> timings)
    : mixer_(mixer), block_(block), depth_(depth), timings_(timings) {
    if (depth<3 || depth>Depth) throw std::invalid_argument("Invalid playout depth");
    if (!block || block>MaxBlock) throw std::invalid_argument("Invalid playout block");
    producer_=std::jthread([this](std::stop_token token) {
#ifdef _WIN32
        // This worker supplies the output queue. Keep it ahead of trace/IR jobs
        // and avoid rounding its 1 ms sleep up to a whole scheduler tick.
        AudioScheduling scheduling;
        mmcss=scheduling.handle ? 1u : 0u;
        const bool timer = timeBeginPeriod(1)==TIMERR_NOERROR;
#endif
        using Clock=std::chrono::steady_clock;
        auto previous=Clock::now();
        while (!token.stop_requested()) {
            const unsigned next=write_.load();
            if (next-read_.load()==depth_) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                continue;
            }
            mixer_.Render(blocks_[next%Depth].data(),block_);
            // Optional caller-owned, fixed storage. Publish only immutable samples.
            if (!timings_.empty() && next<timings_.size()) {
                timings_[next]=mixer_.callbackUs.load();
                measured_.store(next+1);
            }
            write_.store(next+1);
            const auto now=Clock::now();
            const auto us=unsigned(std::chrono::duration_cast<std::chrono::microseconds>(now-previous).count());
            previous=now;
            if (us>maxProducerGapUs.load()) maxProducerGapUs=us;
        }
#ifdef _WIN32
        if (timer) timeEndPeriod(1);
#endif
    });
}
Playout::~Playout() {
    producer_.request_stop();
    producer_.join();
}
void Playout::Callback(float* out) noexcept {
    using Clock=std::chrono::steady_clock;
    const auto start=Clock::now();
    const unsigned index=read_.load();
    if (index==write_.load()) {
        std::fill_n(out,2*block_,0.f);
        ++mixer_.underruns;
    } else {
        std::copy_n(blocks_[index%Depth].data(),2*block_,out);
        read_.store(index+1);
    }
    auto duration=Clock::now()-start;
    callbackUs=unsigned(std::chrono::duration_cast<std::chrono::microseconds>(duration).count());
    if (std::chrono::duration<double>(duration).count()>double(block_)/Rate) ++late;
}

struct Device::Impl {
#ifdef _WIN32
    HWAVEOUT wave{};
    HANDLE event{};
    WAVEHDR headers[3]{};
    short pcm[3][2*MaxBlock]{};
    float buffer[2*MaxBlock]{};
    unsigned prepared{};
    std::atomic<bool> quit{};
    std::thread pump;
    ~Impl() {
        quit = true;
        if (event) SetEvent(event);
        if (pump.joinable()) pump.join();
        if (wave) {
            waveOutReset(wave);
            for (unsigned i = 0; i < prepared; ++i)
                waveOutUnprepareHeader(wave, &headers[i], sizeof(WAVEHDR));
            waveOutClose(wave);
        }
        if (event) CloseHandle(event);
    }
#endif
};

Device::Device() = default;
Device::~Device() = default;
void Device::Stop() { impl_.reset(); }

std::string Device::Start(Mixer& mixer, Playout& queue, unsigned block, unsigned buffers) {
    Stop();
#ifdef _WIN32
    if (buffers<2 || buffers>3 || buffers>queue.depth_ || block!=queue.block_ || &mixer!=&queue.mixer_)
        return "Mismatched device and queue";
    auto impl = std::make_unique<Impl>();
    auto* p = impl.get();
    p->event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    WAVEFORMATEX format{WAVE_FORMAT_PCM, 2, Rate, Rate*4, 4, 16, 0};
    if (!p->event || waveOutOpen(&p->wave, WAVE_MAPPER, &format,
        reinterpret_cast<DWORD_PTR>(p->event), 0, CALLBACK_EVENT) != MMSYSERR_NOERROR)
        return "No Windows output accepting 48 kHz stereo PCM16";
    for (unsigned i = 0; i < buffers; ++i) {
        auto& h = p->headers[i];
        h.lpData = reinterpret_cast<char*>(p->pcm[i]);
        h.dwBufferLength = block*4;
        if (waveOutPrepareHeader(p->wave, &h, sizeof h) != MMSYSERR_NOERROR)
            return "Cannot prepare Windows audio buffers";
        ++p->prepared;
    }
    p->pump = std::thread([p, block, buffers, &mixer, &queue] {
        while (!p->quit && !queue.Ready()) Sleep(1);
        AudioScheduling scheduling;
        unsigned next = 0, queued = 0;
        while (!p->quit) {
            if (queued == buffers) {
                WaitForSingleObject(p->event, 100);
                if (p->quit) break;
                while (queued && (p->headers[(next+buffers-queued)%buffers].dwFlags & WHDR_DONE)) --queued;
                if (!queued) ++mixer.underruns;
            }
            while (queued < buffers && !p->quit) {
                queue.Callback(p->buffer);
                for (unsigned j = 0; j < 2*block; ++j)
                    p->pcm[next][j] = static_cast<short>(32767*p->buffer[j]);
                if (waveOutWrite(p->wave, &p->headers[next], sizeof(WAVEHDR)) != MMSYSERR_NOERROR) {
                    ++mixer.underruns;
                    return;
                }
                ++queued;
                next = (next+1)%buffers;
            }
        }
    });
    impl_ = std::move(impl);
    return {};
#else
    return "This build supports simulated callbacks only";
#endif
}
bool Session::Change(unsigned i, SourceId id, const std::string& path) {
    if (!loader_.joinable()) {
        Clip clip = id ? LoadClip(path) : nullptr;
        if (id && !clip) failedClip = id;
        return mixer.Set(i, clip ? id : 0, clip);
    }
    std::lock_guard guard(requestLock_);
    requests_[i] = {id, path, requests_[i].revision+1};
    return true;
}

void Session::UseLoader() {
    loader_ = std::jthread([this](std::stop_token stop) {
        uint64_t accepted[Capacity]{};
        while (!stop.stop_requested()) {
            for (unsigned i=0; i<Capacity && !stop.stop_requested(); ++i) {
                Request request;
                {
                    std::lock_guard guard(requestLock_);
                    if (accepted[i]==requests_[i].revision) continue;
                    request=requests_[i];
                }
                Clip clip;
                try { if (request.id) clip=LoadClip(request.path); }
                catch (const std::exception&) { clip.reset(); }
                while (!stop.stop_requested()) {
                    {
                        std::lock_guard guard(requestLock_);
                        if (request.revision!=requests_[i].revision) break;
                        if (mixer.Set(i,clip ? request.id : 0,clip)) {
                            accepted[i]=request.revision;
                            if (request.id && !clip) failedClip=request.id;
                            else if (failedClip==request.id) failedClip=0;
                            break;
                        }
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    });
}

void Session::Sync(const SoundSources& sources) {
    status.clear();
    for (unsigned i=0; i<Capacity; ++i) {
        if (!ids[i]) continue;
        bool found=false;
        for (const auto& [id, src] : sources) found |= id == ids[i];
        if (!found && Change(i,0,{})) {
            ids[i]=0;
            files[i].clear();
        }
    }
    for (const auto& [id, src] : sources) {
        unsigned i = 0;
        while (i<Capacity && ids[i]!=id) ++i;
        if (i==Capacity) {
            i=0;
            while (i<Capacity && ids[i]) ++i;
        }
        if (i==Capacity) { status="Maximum eight live sources"; continue; }
        if (!ids[i] || files[i]!=src.dryWavPath) {
            if (!Change(i,id,src.dryWavPath)) continue;
            ids[i]=id;
            files[i]=src.dryWavPath;
        }
        mixer.Controls(i,!src.enabled || src.mute,src.enabled && src.solo,src.volume);
    }
}
} // namespace acoustics::live
