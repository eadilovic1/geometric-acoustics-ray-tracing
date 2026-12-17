#include "acoustics/CpuCapabilities.h"

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_AMD64) || defined(_M_IX86))
#  include <intrin.h>
#endif

namespace acoustics {
namespace {

bool DetectSse2() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)
    return true;
#elif defined(_MSC_VER) && defined(_M_IX86)
#  if defined(_M_IX86_FP) && _M_IX86_FP >= 2
    return true;
#  else
    int info[4]{};
    __cpuid(info, 0);
    if (info[0] < 1) {
        return false;
    }
    __cpuid(info, 1);
    return (info[3] & (1 << 26)) != 0;
#  endif
#elif (defined(__GNUC__) || defined(__clang__)) && defined(__i386__)
#  if defined(__SSE2__)
    return true;
#  else
    return __builtin_cpu_supports("sse2") != 0;
#  endif
#else
    return false;
#endif
}

bool DetectAvx2AndFma() noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_AMD64) || defined(_M_IX86))
    int info[4]{};
    __cpuid(info, 0);
    if (info[0] < 7) {
        return false;
    }

    __cpuid(info, 1);
    const bool hasFma     = (info[2] & (1 << 12)) != 0;
    const bool hasOsxsave = (info[2] & (1 << 27)) != 0;
    const bool hasAvx     = (info[2] & (1 << 28)) != 0;
    if (!hasFma || !hasOsxsave || !hasAvx) {
        return false;
    }

    // Verify the OS saves and restores XMM (bit 1) and YMM (bit 2) register state.
    const unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0x6ULL) != 0x6ULL) {
        return false;
    }

    __cpuidex(info, 7, 0);
    const bool hasAvx2 = (info[1] & (1 << 5)) != 0;
    return hasAvx2;
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#  if defined(__has_builtin)
#    if __has_builtin(__builtin_cpu_init)
    __builtin_cpu_init();
#    endif
#  elif defined(__GNUC__) && !defined(__clang__)
    __builtin_cpu_init();
#  endif
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return false;
#endif
}

} // namespace

bool CpuSupportsSse2() noexcept {
    static const bool supported = DetectSse2();
    return supported;
}

bool CpuSupportsAvx2AndFma() noexcept {
    static const bool supported = DetectAvx2AndFma();
    return supported;
}

ExecutionBackend ResolveExecutionBackend(ExecutionBackend requested) noexcept {
    switch (requested) {
        case ExecutionBackend::Cuda:
            return ExecutionBackend::Cuda;
        case ExecutionBackend::Serial:
            return ExecutionBackend::Serial;
        case ExecutionBackend::Sse2:
            return CpuSupportsSse2() ? ExecutionBackend::Sse2 : ExecutionBackend::Serial;
        case ExecutionBackend::Avx2:
            if (CpuSupportsAvx2AndFma()) {
                return ExecutionBackend::Avx2;
            }
            return CpuSupportsSse2() ? ExecutionBackend::Sse2 : ExecutionBackend::Serial;
        case ExecutionBackend::Auto:
        default:
            if (CpuSupportsAvx2AndFma()) {
                return ExecutionBackend::Avx2;
            }
            return CpuSupportsSse2() ? ExecutionBackend::Sse2 : ExecutionBackend::Serial;
    }
}

const char* ExecutionBackendName(ExecutionBackend backend) noexcept {
    switch (backend) {
        case ExecutionBackend::Auto:   return "Auto";
        case ExecutionBackend::Serial: return "Serial";
        case ExecutionBackend::Sse2:   return "SSE2";
        case ExecutionBackend::Avx2:   return "AVX2";
        case ExecutionBackend::Cuda:   return "CUDA";
        default:                       return "Unknown";
    }
}

} // namespace acoustics
