#pragma once
#include "acoustics/AudioEngine.h"
#include "acoustics/SoundSources.h"
#include <atomic>
#include <array>
#include <memory>
#include <thread>
#include <mutex>
#include <string>
#include <span>

namespace acoustics::live {
constexpr unsigned Rate = 48000, MaxBlock = 1024, Capacity = 8;
using Clip = std::shared_ptr<const MonoAudio>;
Clip LoadClip(const std::string& file);

struct Effect {
    virtual ~Effect() = default;
    virtual void Process(unsigned slot, SourceId id, const float* input, float* stereo,
                         unsigned frames, bool reset) noexcept = 0;
};

// Single control producer, single audio consumer. The inactive bank may only
// be overwritten after the consumer has finished using the preceding bank.
class Mixer {
    struct Track { SourceId id{}; Clip clip; };
    struct Slot {
        Track tracks[2];
        std::atomic<unsigned> published{}, consumed{}, cursor{};
        std::atomic<bool> mute{}, solo{};
        std::atomic<float> volume{1};
        unsigned position{};
        float gain{};
    };
    std::array<Slot, Capacity> slots_;
    float limiter_ = 1;
    std::array<float, MaxBlock> input_{};
    std::array<float, 2*MaxBlock> wet_{};
public:
    std::atomic<bool> pause{}, loop{true};
    std::atomic<float> master{0.5f};
    std::atomic<unsigned> active{}, callbackUs{}, maxDspUs{}, misses{}, underruns{};
    Effect* effect = nullptr; // set before starting the consumer
    bool Set(unsigned slot, SourceId id, Clip clip);
    void Controls(unsigned slot, bool mute, bool solo, float volume);
    unsigned Cursor(unsigned slot) const { return slots_.at(slot).cursor.load(); }
    void Render(float* stereo, unsigned frames) noexcept;
};

// SPSC queue. The device consumes only complete stereo blocks.
class Playout {
    static constexpr unsigned Depth = 4;
    std::array<std::array<float,MaxBlock*2>,Depth> blocks_{};
    alignas(64) std::atomic<unsigned> write_{};
    alignas(64) std::atomic<unsigned> read_{};
    std::jthread producer_;
    Mixer& mixer_;
    const unsigned block_, depth_;
    std::span<unsigned> timings_;
    std::atomic<unsigned> measured_{};
    friend class Device;
public:
    std::atomic<unsigned> callbackUs{}, late{}, maxProducerGapUs{}, mmcss{};
    Playout(Mixer& mixer, unsigned block, unsigned depth=Depth, std::span<unsigned> timings={});
    unsigned Measured() const { return measured_.load(); }
    ~Playout();
    bool Ready() const { return write_.load()-read_.load() >= depth_; }
    void Callback(float* output) noexcept;
};

class Device {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    Device();
    ~Device();
    std::string Start(Mixer& mixer, Playout& queue, unsigned block, unsigned buffers=3);
    void Stop();
};
struct Session {
    Mixer mixer;
    std::unique_ptr<Playout> queue;
    Device device;
    SourceId ids[Capacity]{};
    std::string files[Capacity];
    std::string status;
    void Sync(const SoundSources& sources);
    void UseLoader();
    std::atomic<unsigned> failedClip{};
private:
    struct Request { SourceId id{}; std::string path; uint64_t revision{}; };
    std::mutex requestLock_;
    Request requests_[Capacity];
    std::jthread loader_;
    bool Change(unsigned i, SourceId id, const std::string& path);
};
} // namespace acoustics::live
