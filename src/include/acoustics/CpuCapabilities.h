#pragma once

namespace acoustics {

enum class ExecutionBackend {
    Auto,
    Serial,
    Sse2,
    Avx2,
    Cuda
};

/// Returns true if the current CPU supports SSE2 instructions (always true on x86_64).
[[nodiscard]] bool CpuSupportsSse2() noexcept;

/// Returns true if the current CPU and OS support both AVX2 and FMA3 instructions.
[[nodiscard]] bool CpuSupportsAvx2AndFma() noexcept;

/// Resolves a requested execution backend against runtime CPU capabilities. Explicit CUDA is checked by Simulator::Run.
[[nodiscard]] ExecutionBackend ResolveExecutionBackend(ExecutionBackend requested) noexcept;

/// Returns a human-readable backend label.
[[nodiscard]] const char* ExecutionBackendName(ExecutionBackend backend) noexcept;

} // namespace acoustics
