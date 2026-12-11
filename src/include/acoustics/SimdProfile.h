#pragma once

#if defined(ACOUSTICS_SIMD_PROFILE)
#include <chrono>
#include <cstdint>
#include <cstdio>

namespace acoustics::simd_profile {

using Clock = std::chrono::steady_clock;

struct Phase {
    uint64_t calls = 0;
    uint64_t nanoseconds = 0;
};

struct Counters;
inline thread_local Counters* current = nullptr;

struct Counters {
    explicit Counters(const char* backend) : label(backend), previous(current) {
        current = this;
    }

    ~Counters() {
        current = previous;
        const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
        std::fprintf(stderr,
            "SIMD_PROFILE %s total_ns=%lld attenuation_calls=%llu attenuation_ns=%llu "
            "receiver_calls=%llu receiver_ns=%llu geometry_calls=%llu geometry_ns=%llu "
            "node_visits=%llu triangle_packets4=%llu triangle_tests8=%llu "
            "packets=%llu full_packets=%llu active_lanes=%llu refills=%llu "
            "packet_node_lanes=%llu deferred_lanes=%llu triangle_tests4_rays=%llu\n",
            label, static_cast<long long>(elapsed), U(attenuation.calls), U(attenuation.nanoseconds),
            U(receiver.calls), U(receiver.nanoseconds), U(geometry.calls), U(geometry.nanoseconds),
            U(nodes), U(trianglePackets), U(triangleTests8), U(packets), U(fullPackets),
            U(activeLanes), U(refills), U(packetNodeLanes), U(deferredLanes), U(triangleTests4Rays));
    }

    static unsigned long long U(uint64_t value) { return static_cast<unsigned long long>(value); }

    const char* label;
    Counters* previous;
    const Clock::time_point start = Clock::now();
    Phase attenuation, receiver, geometry;
    uint64_t packetNodeLanes = 0, deferredLanes = 0, triangleTests4Rays = 0;
    uint64_t nodes = 0, trianglePackets = 0, triangleTests8 = 0;
    uint64_t packets = 0, fullPackets = 0, activeLanes = 0, refills = 0;
};

class Scope {
public:
    explicit Scope(Phase Counters::*phase)
        : phase_(current ? &(current->*phase) : nullptr) {
        if (phase_)
            start_ = Clock::now();
    }

    ~Scope() {
        if (phase_) {
            ++phase_->calls;
            phase_->nanoseconds += static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start_).count());
        }
    }

private:
    Phase* phase_;
    Clock::time_point start_;
};

} // namespace acoustics::simd_profile

#define ACOUSTICS_PROFILE_RANGE(backend) ::acoustics::simd_profile::Counters trace_profile(backend)
#define ACOUSTICS_PROFILE_PHASE(phase) \
    ::acoustics::simd_profile::Scope phase##_profile(&::acoustics::simd_profile::Counters::phase)
#define ACOUSTICS_PROFILE_ADD(counter, count) \
    do { if (::acoustics::simd_profile::current) ::acoustics::simd_profile::current->counter += (count); } while (false)

#else

#define ACOUSTICS_PROFILE_RANGE(backend) do {} while (false)
#define ACOUSTICS_PROFILE_PHASE(phase) do {} while (false)
#define ACOUSTICS_PROFILE_ADD(counter, count) do {} while (false)

#endif
