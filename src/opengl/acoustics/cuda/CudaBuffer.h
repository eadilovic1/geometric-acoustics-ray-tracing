#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace acoustics::cuda {

inline void CheckCuda(cudaError_t result, const char* operation) {
    if (result != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result));
    }
}

/// Synchronous device buffer. Use and destroy on the CUDA device selected at allocation.
template <typename T>
class DeviceBuffer {
    static_assert(std::is_trivially_copyable_v<T>);

public:
    explicit DeviceBuffer(std::size_t count) { Resize(count); }

    // Retain capacity while copies and clears are limited to the active size.
    bool Resize(std::size_t count) {
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::length_error("CUDA buffer byte size overflow");
        }
        const bool grow = count > capacity_;
        if (grow) {
            void* allocation = nullptr;
            CheckCuda(cudaMalloc(&allocation, count * sizeof(T)), "cudaMalloc");
            if (data_) {
                const auto result = cudaFree(data_);
                if (result != cudaSuccess) {
                    (void)cudaFree(allocation);
                    CheckCuda(result, "cudaFree while resizing buffer");
                }
            }
            data_ = static_cast<T*>(allocation);
            capacity_ = count;
        }
        count_ = count;
        return grow;
    }

    ~DeviceBuffer() {
        if (data_) {
            // Destructors cannot propagate CUDA errors during stack unwinding.
            (void)cudaFree(data_);
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    [[nodiscard]] T* Data() const noexcept { return data_; }
    [[nodiscard]] std::size_t Size() const noexcept { return count_; }

    void Upload(const T* host) {
        if (count_) CheckCuda(cudaMemcpy(data_, host, Bytes(), cudaMemcpyHostToDevice), "CUDA H2D copy");
    }

    void Download(T* host) const {
        if (count_) CheckCuda(cudaMemcpy(host, data_, Bytes(), cudaMemcpyDeviceToHost), "CUDA D2H copy");
    }

    void Clear() {
        if (count_) CheckCuda(cudaMemset(data_, 0, Bytes()), "cudaMemset");
    }

private:
    [[nodiscard]] std::size_t Bytes() const noexcept { return count_ * sizeof(T); }

    T* data_ = nullptr;
    std::size_t count_ = 0;
    std::size_t capacity_ = 0;
};

} // namespace acoustics::cuda
