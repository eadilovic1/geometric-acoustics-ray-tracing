#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64) || defined(__SSE2__) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#  define ACOUSTICS_HAS_SSE2 1
#  include <immintrin.h>
#  if defined(__AVX2__)
#    define ACOUSTICS_HAS_AVX2 1
#  else
#    define ACOUSTICS_HAS_AVX2 0
#  endif
#else
#  define ACOUSTICS_HAS_SSE2 0
#  define ACOUSTICS_HAS_AVX2 0
#endif

#if defined(_MSC_VER)
#  define ACOUSTICS_FORCE_INLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#  define ACOUSTICS_FORCE_INLINE __attribute__((always_inline)) inline
#else
#  define ACOUSTICS_FORCE_INLINE inline
#endif

namespace acoustics::simd {

/// RAII guard that enables Flush-To-Zero (FTZ) and Denormals-Are-Zero (DAZ)
/// in the calling thread's MXCSR register and restores the previous state on exit.
class ScopedDenormalsOff {
public:
    ScopedDenormalsOff() noexcept {
#if ACOUSTICS_HAS_SSE2
        prevCsr_ = _mm_getcsr();
        _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
#  ifdef _MM_DENORMALS_ZERO_ON
        _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
#  else
        _mm_setcsr(_mm_getcsr() | 0x0040u);
#  endif
#endif
    }

    ~ScopedDenormalsOff() noexcept {
#if ACOUSTICS_HAS_SSE2
        _mm_setcsr(prevCsr_);
#endif
    }

    ScopedDenormalsOff(const ScopedDenormalsOff&) = delete;
    ScopedDenormalsOff& operator=(const ScopedDenormalsOff&) = delete;
    ScopedDenormalsOff(ScopedDenormalsOff&&) = delete;
    ScopedDenormalsOff& operator=(ScopedDenormalsOff&&) = delete;

private:
#if ACOUSTICS_HAS_SSE2
    unsigned int prevCsr_ = 0;
#endif
};

#if ACOUSTICS_HAS_SSE2

// ===========================================================================
// 128-bit SSE2 Types (Int4 / Float4)
// ===========================================================================

struct alignas(16) Int4 {
    __m128i v{};

    Int4() = default;
    explicit Int4(__m128i value) : v(value) {}

    [[nodiscard]] static Int4 Zero() { return Int4(_mm_setzero_si128()); }
    [[nodiscard]] static Int4 Set1(int32_t s) { return Int4(_mm_set1_epi32(s)); }
    [[nodiscard]] static Int4 Set(int32_t a, int32_t b, int32_t c, int32_t d) {
        return Int4(_mm_setr_epi32(a, b, c, d));
    }
    [[nodiscard]] static Int4 Load(const int32_t* ptr) {
        return Int4(_mm_load_si128(reinterpret_cast<const __m128i*>(ptr)));
    }
    [[nodiscard]] static Int4 LoadU(const int32_t* ptr) {
        return Int4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr)));
    }
    static void Store(int32_t* ptr, Int4 val) {
        _mm_store_si128(reinterpret_cast<__m128i*>(ptr), val.v);
    }
    static void StoreU(int32_t* ptr, Int4 val) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(ptr), val.v);
    }
    void Store(int32_t* ptr) const { Store(ptr, *this); }
    void StoreU(int32_t* ptr) const { StoreU(ptr, *this); }

    template <int Shift>
    [[nodiscard]] Int4 ShiftLeftImm() const {
        return Int4(_mm_slli_epi32(v, Shift));
    }

    template <int Shift>
    [[nodiscard]] Int4 ShiftRightLogicalImm() const {
        return Int4(_mm_srli_epi32(v, Shift));
    }

    template <int Shift>
    [[nodiscard]] Int4 ShiftRightArithImm() const {
        return Int4(_mm_srai_epi32(v, Shift));
    }
};

[[nodiscard]] inline Int4 operator+(Int4 a, Int4 b) { return Int4(_mm_add_epi32(a.v, b.v)); }
[[nodiscard]] inline Int4 operator-(Int4 a, Int4 b) { return Int4(_mm_sub_epi32(a.v, b.v)); }
[[nodiscard]] inline Int4 operator&(Int4 a, Int4 b) { return Int4(_mm_and_si128(a.v, b.v)); }
[[nodiscard]] inline Int4 operator|(Int4 a, Int4 b) { return Int4(_mm_or_si128(a.v, b.v)); }
[[nodiscard]] inline Int4 operator^(Int4 a, Int4 b) { return Int4(_mm_xor_si128(a.v, b.v)); }
[[nodiscard]] inline Int4 operator==(Int4 a, Int4 b) { return Int4(_mm_cmpeq_epi32(a.v, b.v)); }
[[nodiscard]] inline Int4 operator>(Int4 a, Int4 b) { return Int4(_mm_cmpgt_epi32(a.v, b.v)); }
[[nodiscard]] inline Int4 AndNot(Int4 a, Int4 b) { return Int4(_mm_andnot_si128(a.v, b.v)); }

struct alignas(16) Float4 {
    __m128 v{};

    Float4() = default;
    explicit Float4(__m128 value) : v(value) {}

    [[nodiscard]] static Float4 Zero() { return Float4(_mm_setzero_ps()); }
    [[nodiscard]] static Float4 Set1(float s) { return Float4(_mm_set1_ps(s)); }
    [[nodiscard]] static Float4 Set(float a, float b, float c, float d) {
        return Float4(_mm_setr_ps(a, b, c, d));
    }
    [[nodiscard]] static Float4 Load(const float* ptr) { return Float4(_mm_load_ps(ptr)); }
    [[nodiscard]] static Float4 LoadU(const float* ptr) { return Float4(_mm_loadu_ps(ptr)); }

    static void Store(float* ptr, Float4 val) { _mm_store_ps(ptr, val.v); }
    static void StoreU(float* ptr, Float4 val) { _mm_storeu_ps(ptr, val.v); }
    void Store(float* ptr) const { _mm_store_ps(ptr, v); }
    void StoreU(float* ptr) const { _mm_storeu_ps(ptr, v); }

    [[nodiscard]] static Float4 Min(Float4 a, Float4 b) { return Float4(_mm_min_ps(a.v, b.v)); }
    [[nodiscard]] static Float4 Max(Float4 a, Float4 b) { return Float4(_mm_max_ps(a.v, b.v)); }
    [[nodiscard]] static Float4 Abs(Float4 a) {
        return Float4(_mm_andnot_ps(_mm_set1_ps(-0.0f), a.v));
    }
    [[nodiscard]] static Float4 Sqrt(Float4 a) { return Float4(_mm_sqrt_ps(a.v)); }
    [[nodiscard]] static Float4 Rcp(Float4 a) { return Float4(_mm_rcp_ps(a.v)); }

    /// Returns a where mask sign bit is set, and b otherwise: mask ? a : b.
    [[nodiscard]] static Float4 Blend(Float4 mask, Float4 a, Float4 b) {
#if defined(__SSE4_1__)
        return Float4(_mm_blendv_ps(b.v, a.v, mask.v));
#else
        return Float4(_mm_or_ps(_mm_and_ps(mask.v, a.v), _mm_andnot_ps(mask.v, b.v)));
#endif
    }

    [[nodiscard]] static int MoveMask(Float4 a) { return _mm_movemask_ps(a.v); }

    [[nodiscard]] static Float4 Fma(Float4 a, Float4 b, Float4 c) {
#if defined(__FMA__) || (defined(_MSC_VER) && defined(__AVX2__))
        return Float4(_mm_fmadd_ps(a.v, b.v, c.v));
#else
        return Float4(_mm_add_ps(_mm_mul_ps(a.v, b.v), c.v));
#endif
    }

    Float4& operator+=(Float4 rhs) { v = _mm_add_ps(v, rhs.v); return *this; }
    Float4& operator-=(Float4 rhs) { v = _mm_sub_ps(v, rhs.v); return *this; }
    Float4& operator*=(Float4 rhs) { v = _mm_mul_ps(v, rhs.v); return *this; }
    Float4& operator/=(Float4 rhs) { v = _mm_div_ps(v, rhs.v); return *this; }
};

[[nodiscard]] inline Float4 operator+(Float4 a, Float4 b) { return Float4(_mm_add_ps(a.v, b.v)); }
[[nodiscard]] inline Float4 operator-(Float4 a, Float4 b) { return Float4(_mm_sub_ps(a.v, b.v)); }
[[nodiscard]] inline Float4 operator*(Float4 a, Float4 b) { return Float4(_mm_mul_ps(a.v, b.v)); }
[[nodiscard]] inline Float4 operator/(Float4 a, Float4 b) { return Float4(_mm_div_ps(a.v, b.v)); }
[[nodiscard]] inline Float4 operator-(Float4 a) {
    return Float4(_mm_xor_ps(a.v, _mm_set1_ps(-0.0f)));
}

[[nodiscard]] inline Float4 operator&(Float4 a, Float4 b) { return Float4(_mm_and_ps(a.v, b.v)); }
[[nodiscard]] inline Float4 operator|(Float4 a, Float4 b) { return Float4(_mm_or_ps(a.v, b.v)); }
[[nodiscard]] inline Float4 operator^(Float4 a, Float4 b) { return Float4(_mm_xor_ps(a.v, b.v)); }
[[nodiscard]] inline Float4 AndNot(Float4 a, Float4 b) { return Float4(_mm_andnot_ps(a.v, b.v)); }

[[nodiscard]] inline Float4 operator<(Float4 a, Float4 b)  { return Float4(_mm_cmplt_ps(a.v, b.v)); }
[[nodiscard]] inline Float4 operator<=(Float4 a, Float4 b) { return Float4(_mm_cmple_ps(a.v, b.v)); }
[[nodiscard]] inline Float4 operator>(Float4 a, Float4 b)  { return Float4(_mm_cmpgt_ps(a.v, b.v)); }
[[nodiscard]] inline Float4 operator>=(Float4 a, Float4 b) { return Float4(_mm_cmpge_ps(a.v, b.v)); }
[[nodiscard]] inline Float4 operator==(Float4 a, Float4 b) { return Float4(_mm_cmpeq_ps(a.v, b.v)); }
[[nodiscard]] inline Float4 operator!=(Float4 a, Float4 b) { return Float4(_mm_cmpneq_ps(a.v, b.v)); }

[[nodiscard]] inline Float4 Min(Float4 a, Float4 b) { return Float4::Min(a, b); }
[[nodiscard]] inline Float4 Max(Float4 a, Float4 b) { return Float4::Max(a, b); }
[[nodiscard]] inline Float4 Abs(Float4 a) { return Float4::Abs(a); }
[[nodiscard]] inline Float4 Sqrt(Float4 a) { return Float4::Sqrt(a); }
[[nodiscard]] inline Float4 Rcp(Float4 a) { return Float4::Rcp(a); }
[[nodiscard]] inline Float4 Blend(Float4 mask, Float4 a, Float4 b) { return Float4::Blend(mask, a, b); }
[[nodiscard]] inline int MoveMask(Float4 a) { return Float4::MoveMask(a); }
[[nodiscard]] inline Float4 Fma(Float4 a, Float4 b, Float4 c) { return Float4::Fma(a, b, c); }

[[nodiscard]] inline Float4 BitCastToFloat(Int4 a) { return Float4(_mm_castsi128_ps(a.v)); }
[[nodiscard]] inline Int4 BitCastToInt(Float4 a) { return Int4(_mm_castps_si128(a.v)); }
[[nodiscard]] inline Float4 ConvertToFloat(Int4 a) { return Float4(_mm_cvtepi32_ps(a.v)); }
[[nodiscard]] inline Int4 RoundToInt(Float4 a) { return Int4(_mm_cvtps_epi32(a.v)); }
[[nodiscard]] inline Int4 TruncateToInt(Float4 a) { return Int4(_mm_cvttps_epi32(a.v)); }

namespace detail {

template <typename FloatVec, typename IntVec>
[[nodiscard]] ACOUSTICS_FORCE_INLINE FloatVec ExpImpl(FloatVec x) {
    // Clamp to avoid integer exponent underflow/overflow; Max(x, -87) prevents denormals.
    x = FloatVec::Min(FloatVec::Max(x, FloatVec::Set1(-87.0f)), FloatVec::Set1(88.0f));

    const FloatVec kLog2E = FloatVec::Set1(1.4426950408889634f);
    // Cody-Waite split of ln(2): kLn2Hi has bottom 11 bits cleared so n * kLn2Hi is exact in float32.
    const FloatVec kLn2Hi = FloatVec::Set1(0.693145751953125f);
    const FloatVec kLn2Lo = FloatVec::Set1(1.428606765330187045e-6f);

    const IntVec ni = RoundToInt(x * kLog2E);
    const FloatVec n = ConvertToFloat(ni);
    const FloatVec r = FloatVec::Fma(-n, kLn2Lo, FloatVec::Fma(-n, kLn2Hi, x));
    const FloatVec f = r * kLog2E;

    // Degree-5 Remez minimax polynomial for 2^f on [-0.5, 0.5] (c0 = 1.0 preserves exp(0) == 1.0).
    FloatVec p = FloatVec::Set1(1.3410005288e-03f);
    p = FloatVec::Fma(p, f, FloatVec::Set1(9.6760363571e-03f));
    p = FloatVec::Fma(p, f, FloatVec::Set1(5.5502972979e-02f));
    p = FloatVec::Fma(p, f, FloatVec::Set1(2.4022107374e-01f));
    p = FloatVec::Fma(p, f, FloatVec::Set1(6.9314722541e-01f));
    p = FloatVec::Fma(p, f, FloatVec::Set1(1.0f));

    const FloatVec pow2n = BitCastToFloat((ni + IntVec::Set1(127)).template ShiftLeftImm<23>());
    return p * pow2n;
}

template <typename FloatVec, typename IntVec>
ACOUSTICS_FORCE_INLINE void SinCosImpl(const FloatVec& x, FloatVec& outSin, FloatVec& outCos) {
    // Cephes / sse_mathfun 3-stage Cody-Waite range reduction by pi/4.
    const FloatVec signMask = FloatVec::Set1(-0.0f);
    IntVec signBitSin = BitCastToInt(x & signMask);
    const FloatVec absX = FloatVec::Abs(x);

    const FloatVec kInvPiOver4 = FloatVec::Set1(1.2732395447351627f);
    IntVec j = TruncateToInt(absX * kInvPiOver4);
    j = (j + IntVec::Set1(1)) & IntVec::Set1(~1);
    const FloatVec y = ConvertToFloat(j);

    // Quadrant sign bits and polynomial swap mask.
    const IntVec four = IntVec::Set1(4);
    const IntVec two = IntVec::Set1(2);
    signBitSin = signBitSin ^ (j & four).template ShiftLeftImm<29>();
    const IntVec signBitCos = ((j + two) & four).template ShiftLeftImm<29>();
    const FloatVec polyMask = BitCastToFloat((j & two) == IntVec::Zero());

    // Extended-precision reduction: r = |x| - y * (pi/4).
    const FloatVec kDP1 = FloatVec::Set1(-0.78515625f);
    const FloatVec kDP2 = FloatVec::Set1(-2.4187564849853515625e-4f);
    const FloatVec kDP3 = FloatVec::Set1(-3.77489497744594108e-8f);
    FloatVec r = FloatVec::Fma(y, kDP1, absX);
    r = FloatVec::Fma(y, kDP2, r);
    r = FloatVec::Fma(y, kDP3, r);

    const FloatVec z = r * r;

    // Cosine minimax polynomial on [-pi/4, pi/4].
    FloatVec pCos = FloatVec::Set1(2.443315711809948e-5f);
    pCos = FloatVec::Fma(pCos, z, FloatVec::Set1(-1.388731625493765e-3f));
    pCos = FloatVec::Fma(pCos, z, FloatVec::Set1(4.166664568298827e-2f));
    pCos = pCos * z * z;
    pCos = FloatVec::Fma(FloatVec::Set1(-0.5f), z, pCos) + FloatVec::Set1(1.0f);

    // Sine minimax polynomial on [-pi/4, pi/4].
    FloatVec pSin = FloatVec::Set1(-1.9515295891e-4f);
    pSin = FloatVec::Fma(pSin, z, FloatVec::Set1(8.3321608736e-3f));
    pSin = FloatVec::Fma(pSin, z, FloatVec::Set1(-1.6666654611e-1f));
    pSin = FloatVec::Fma(pSin * z, r, r);

    const FloatVec sinAbs = FloatVec::Blend(polyMask, pSin, pCos);
    const FloatVec cosAbs = FloatVec::Blend(polyMask, pCos, pSin);

    outSin = sinAbs ^ BitCastToFloat(signBitSin);
    outCos = cosAbs ^ BitCastToFloat(signBitCos);
}

template <typename FloatVec>
[[nodiscard]] ACOUSTICS_FORCE_INLINE FloatVec AcosImpl(const FloatVec& x) {
    const FloatVec one = FloatVec::Set1(1.0f);
    const FloatVec clamped = FloatVec::Min(FloatVec::Max(x, FloatVec::Set1(-1.0f)), one);
    const FloatVec a = FloatVec::Abs(clamped);

    FloatVec p = FloatVec::Set1(-0.0187293f);
    p = FloatVec::Fma(p, a, FloatVec::Set1(0.0742610f));
    p = FloatVec::Fma(p, a, FloatVec::Set1(-0.2121144f));
    p = FloatVec::Fma(p, a, FloatVec::Set1(1.5707288f));
    p = p * FloatVec::Sqrt(FloatVec::Max(FloatVec::Zero(), one - a));

    const FloatVec kPi = FloatVec::Set1(3.14159265358979323846f);
    return FloatVec::Blend(clamped < FloatVec::Zero(), kPi - p, p);
}

} // namespace detail

/// Fast 4-wide exponential e^x using Cody-Waite range reduction, a degree-5 Remez
/// polynomial for 2^f on [-0.5, 0.5], and IEEE-754 exponent bit-shift for 2^n.
[[nodiscard]] ACOUSTICS_FORCE_INLINE Float4 Exp4(const Float4& x) {
    return detail::ExpImpl<Float4, Int4>(x);
}

/// Fast 4-wide simultaneous sine and cosine on [-1000, 1000].
ACOUSTICS_FORCE_INLINE void SinCos4(const Float4& x, Float4& outSin, Float4& outCos) {
    detail::SinCosImpl<Float4, Int4>(x, outSin, outCos);
}

/// Fast 4-wide arccosine on [-1, 1].
[[nodiscard]] ACOUSTICS_FORCE_INLINE Float4 Acos4(const Float4& x) {
    return detail::AcosImpl<Float4>(x);
}

#if ACOUSTICS_HAS_AVX2

// ===========================================================================
// 256-bit AVX2 Types (Int8 / Float8)
// ===========================================================================

struct alignas(32) Int8 {
    __m256i v{};

    Int8() = default;
    explicit Int8(__m256i value) : v(value) {}

    [[nodiscard]] static Int8 Zero() { return Int8(_mm256_setzero_si256()); }
    [[nodiscard]] static Int8 Set1(int32_t s) { return Int8(_mm256_set1_epi32(s)); }
    [[nodiscard]] static Int8 Set(
        int32_t e0, int32_t e1, int32_t e2, int32_t e3,
        int32_t e4, int32_t e5, int32_t e6, int32_t e7
    ) {
        return Int8(_mm256_setr_epi32(e0, e1, e2, e3, e4, e5, e6, e7));
    }
    [[nodiscard]] static Int8 Load(const int32_t* ptr) {
        return Int8(_mm256_load_si256(reinterpret_cast<const __m256i*>(ptr)));
    }
    [[nodiscard]] static Int8 LoadU(const int32_t* ptr) {
        return Int8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr)));
    }
    static void Store(int32_t* ptr, Int8 val) {
        _mm256_store_si256(reinterpret_cast<__m256i*>(ptr), val.v);
    }
    static void StoreU(int32_t* ptr, Int8 val) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr), val.v);
    }
    void Store(int32_t* ptr) const { Store(ptr, *this); }
    void StoreU(int32_t* ptr) const { StoreU(ptr, *this); }

    template <int Shift>
    [[nodiscard]] Int8 ShiftLeftImm() const {
        return Int8(_mm256_slli_epi32(v, Shift));
    }

    template <int Shift>
    [[nodiscard]] Int8 ShiftRightLogicalImm() const {
        return Int8(_mm256_srli_epi32(v, Shift));
    }

    template <int Shift>
    [[nodiscard]] Int8 ShiftRightArithImm() const {
        return Int8(_mm256_srai_epi32(v, Shift));
    }
};

[[nodiscard]] inline Int8 operator+(Int8 a, Int8 b) { return Int8(_mm256_add_epi32(a.v, b.v)); }
[[nodiscard]] inline Int8 operator-(Int8 a, Int8 b) { return Int8(_mm256_sub_epi32(a.v, b.v)); }
[[nodiscard]] inline Int8 operator&(Int8 a, Int8 b) { return Int8(_mm256_and_si256(a.v, b.v)); }
[[nodiscard]] inline Int8 operator|(Int8 a, Int8 b) { return Int8(_mm256_or_si256(a.v, b.v)); }
[[nodiscard]] inline Int8 operator^(Int8 a, Int8 b) { return Int8(_mm256_xor_si256(a.v, b.v)); }
[[nodiscard]] inline Int8 operator==(Int8 a, Int8 b) { return Int8(_mm256_cmpeq_epi32(a.v, b.v)); }
[[nodiscard]] inline Int8 operator>(Int8 a, Int8 b) { return Int8(_mm256_cmpgt_epi32(a.v, b.v)); }
[[nodiscard]] inline Int8 AndNot(Int8 a, Int8 b) { return Int8(_mm256_andnot_si256(a.v, b.v)); }

struct alignas(32) Float8 {
    __m256 v{};

    Float8() = default;
    explicit Float8(__m256 value) : v(value) {}

    [[nodiscard]] static Float8 Zero() { return Float8(_mm256_setzero_ps()); }
    [[nodiscard]] static Float8 Set1(float s) { return Float8(_mm256_set1_ps(s)); }
    [[nodiscard]] static Float8 Set(
        float e0, float e1, float e2, float e3,
        float e4, float e5, float e6, float e7
    ) {
        return Float8(_mm256_setr_ps(e0, e1, e2, e3, e4, e5, e6, e7));
    }
    [[nodiscard]] static Float8 Load(const float* ptr) { return Float8(_mm256_load_ps(ptr)); }
    [[nodiscard]] static Float8 LoadU(const float* ptr) { return Float8(_mm256_loadu_ps(ptr)); }

    static void Store(float* ptr, Float8 val) { _mm256_store_ps(ptr, val.v); }
    static void StoreU(float* ptr, Float8 val) { _mm256_storeu_ps(ptr, val.v); }
    void Store(float* ptr) const { _mm256_store_ps(ptr, v); }
    void StoreU(float* ptr) const { _mm256_storeu_ps(ptr, v); }

    [[nodiscard]] static Float8 Min(Float8 a, Float8 b) { return Float8(_mm256_min_ps(a.v, b.v)); }
    [[nodiscard]] static Float8 Max(Float8 a, Float8 b) { return Float8(_mm256_max_ps(a.v, b.v)); }
    [[nodiscard]] static Float8 Abs(Float8 a) {
        return Float8(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), a.v));
    }
    [[nodiscard]] static Float8 Sqrt(Float8 a) { return Float8(_mm256_sqrt_ps(a.v)); }
    [[nodiscard]] static Float8 Rcp(Float8 a) { return Float8(_mm256_rcp_ps(a.v)); }

    /// Returns a where mask sign bit is set, and b otherwise: mask ? a : b.
    [[nodiscard]] static Float8 Blend(Float8 mask, Float8 a, Float8 b) {
        return Float8(_mm256_blendv_ps(b.v, a.v, mask.v));
    }

    [[nodiscard]] static int MoveMask(Float8 a) { return _mm256_movemask_ps(a.v); }

    [[nodiscard]] static Float8 Fma(Float8 a, Float8 b, Float8 c) {
#if defined(__FMA__) || (defined(_MSC_VER) && defined(__AVX2__))
        return Float8(_mm256_fmadd_ps(a.v, b.v, c.v));
#else
        return Float8(_mm256_add_ps(_mm256_mul_ps(a.v, b.v), c.v));
#endif
    }

    Float8& operator+=(Float8 rhs) { v = _mm256_add_ps(v, rhs.v); return *this; }
    Float8& operator-=(Float8 rhs) { v = _mm256_sub_ps(v, rhs.v); return *this; }
    Float8& operator*=(Float8 rhs) { v = _mm256_mul_ps(v, rhs.v); return *this; }
    Float8& operator/=(Float8 rhs) { v = _mm256_div_ps(v, rhs.v); return *this; }
};

[[nodiscard]] inline Float8 operator+(Float8 a, Float8 b) { return Float8(_mm256_add_ps(a.v, b.v)); }
[[nodiscard]] inline Float8 operator-(Float8 a, Float8 b) { return Float8(_mm256_sub_ps(a.v, b.v)); }
[[nodiscard]] inline Float8 operator*(Float8 a, Float8 b) { return Float8(_mm256_mul_ps(a.v, b.v)); }
[[nodiscard]] inline Float8 operator/(Float8 a, Float8 b) { return Float8(_mm256_div_ps(a.v, b.v)); }
[[nodiscard]] inline Float8 operator-(Float8 a) {
    return Float8(_mm256_xor_ps(a.v, _mm256_set1_ps(-0.0f)));
}

[[nodiscard]] inline Float8 operator&(Float8 a, Float8 b) { return Float8(_mm256_and_ps(a.v, b.v)); }
[[nodiscard]] inline Float8 operator|(Float8 a, Float8 b) { return Float8(_mm256_or_ps(a.v, b.v)); }
[[nodiscard]] inline Float8 operator^(Float8 a, Float8 b) { return Float8(_mm256_xor_ps(a.v, b.v)); }
[[nodiscard]] inline Float8 AndNot(Float8 a, Float8 b) { return Float8(_mm256_andnot_ps(a.v, b.v)); }

[[nodiscard]] inline Float8 operator<(Float8 a, Float8 b)  { return Float8(_mm256_cmp_ps(a.v, b.v, _CMP_LT_OQ)); }
[[nodiscard]] inline Float8 operator<=(Float8 a, Float8 b) { return Float8(_mm256_cmp_ps(a.v, b.v, _CMP_LE_OQ)); }
[[nodiscard]] inline Float8 operator>(Float8 a, Float8 b)  { return Float8(_mm256_cmp_ps(a.v, b.v, _CMP_GT_OQ)); }
[[nodiscard]] inline Float8 operator>=(Float8 a, Float8 b) { return Float8(_mm256_cmp_ps(a.v, b.v, _CMP_GE_OQ)); }
[[nodiscard]] inline Float8 operator==(Float8 a, Float8 b) { return Float8(_mm256_cmp_ps(a.v, b.v, _CMP_EQ_OQ)); }
[[nodiscard]] inline Float8 operator!=(Float8 a, Float8 b) { return Float8(_mm256_cmp_ps(a.v, b.v, _CMP_NEQ_OQ)); }

[[nodiscard]] inline Float8 Min(Float8 a, Float8 b) { return Float8::Min(a, b); }
[[nodiscard]] inline Float8 Max(Float8 a, Float8 b) { return Float8::Max(a, b); }
[[nodiscard]] inline Float8 Abs(Float8 a) { return Float8::Abs(a); }
[[nodiscard]] inline Float8 Sqrt(Float8 a) { return Float8::Sqrt(a); }
[[nodiscard]] inline Float8 Rcp(Float8 a) { return Float8::Rcp(a); }
[[nodiscard]] inline Float8 Blend(Float8 mask, Float8 a, Float8 b) { return Float8::Blend(mask, a, b); }
[[nodiscard]] inline int MoveMask(Float8 a) { return Float8::MoveMask(a); }
[[nodiscard]] inline Float8 Fma(Float8 a, Float8 b, Float8 c) { return Float8::Fma(a, b, c); }

[[nodiscard]] inline Float8 BitCastToFloat(Int8 a) { return Float8(_mm256_castsi256_ps(a.v)); }
[[nodiscard]] inline Int8 BitCastToInt(Float8 a) { return Int8(_mm256_castps_si256(a.v)); }
[[nodiscard]] inline Float8 ConvertToFloat(Int8 a) { return Float8(_mm256_cvtepi32_ps(a.v)); }
[[nodiscard]] inline Int8 RoundToInt(Float8 a) { return Int8(_mm256_cvtps_epi32(a.v)); }
[[nodiscard]] inline Int8 TruncateToInt(Float8 a) { return Int8(_mm256_cvttps_epi32(a.v)); }

/// Fast 8-wide exponential e^x using Cody-Waite range reduction, a degree-5 Remez
/// polynomial for 2^f on [-0.5, 0.5], and IEEE-754 exponent bit-shift for 2^n.
[[nodiscard]] ACOUSTICS_FORCE_INLINE Float8 Exp8(const Float8& x) {
    return detail::ExpImpl<Float8, Int8>(x);
}

/// Fast 8-wide simultaneous sine and cosine on [-1000, 1000].
ACOUSTICS_FORCE_INLINE void SinCos8(const Float8& x, Float8& outSin, Float8& outCos) {
    detail::SinCosImpl<Float8, Int8>(x, outSin, outCos);
}

/// Fast 8-wide arccosine on [-1, 1].
[[nodiscard]] ACOUSTICS_FORCE_INLINE Float8 Acos8(const Float8& x) {
    return detail::AcosImpl<Float8>(x);
}

#endif // ACOUSTICS_HAS_AVX2
#endif // ACOUSTICS_HAS_SSE2

/// Evaluates Exp8 across `count` elements inside the AVX2-compiled translation unit.
/// Caller must verify CpuSupportsAvx2AndFma() before invoking.
void EvalExp8Batch(const float* input, float* output, size_t count);

/// Evaluates SinCos8 across `count` elements inside the AVX2-compiled translation unit.
/// Caller must verify CpuSupportsAvx2AndFma() before invoking.
void EvalSinCos8Batch(const float* input, float* outSin, float* outCos, size_t count);

/// Evaluates Acos8 across `count` elements inside the AVX2-compiled translation unit.
/// Caller must verify CpuSupportsAvx2AndFma() before invoking.
void EvalAcos8Batch(const float* input, float* output, size_t count);

/// Verifies Float8 arithmetic, masking, blend, and FMA operations inside the AVX2 unit.
/// Caller must verify CpuSupportsAvx2AndFma() before invoking.
[[nodiscard]] bool VerifyFloat8Ops();

/// Accumulates `count` 32-byte-aligned 8-float packets (`dst[i] += src[i]`) using AVX2.
/// Caller must verify CpuSupportsAvx2AndFma() before invoking.
void AddAlignedFloat8ArraysAvx2(float* dst, const float* src, size_t packetCount);

} // namespace acoustics::simd
