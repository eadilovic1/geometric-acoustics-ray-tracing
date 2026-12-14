#pragma once

#include <cstdint>

namespace acoustics {

// A generation belongs to the containing object, including across assignment.
class ContentRevision {
public:
    ContentRevision() = default;
    ContentRevision(const ContentRevision&) noexcept {}
    ContentRevision(ContentRevision&& other) noexcept { other.Advance(); }
    ContentRevision& operator=(const ContentRevision&) noexcept { Advance(); return *this; }
    ContentRevision& operator=(ContentRevision&& other) noexcept {
        Advance();
        other.Advance();
        return *this;
    }

    void Advance() noexcept { ++value_; }
    [[nodiscard]] uint64_t Value() const noexcept { return value_; }

private:
    uint64_t value_ = 0;
};

} // namespace acoustics
