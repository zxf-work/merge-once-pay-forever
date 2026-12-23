// Space: n x d C-contiguous vectors, squared-L2 distances, per-thread distance counters.
// Port of mvi/graph.py::Space (distances are computed directly as sum((a-b)^2) rather than
// through the |a|^2 - 2ab + |b|^2 expansion the prototype uses; float rounding only).
//
// Storage modes (dtype):
//   float32  : 4 B/dim, fp32 kernel (the default; parity with the prototype).
//   uint8    : 1 B/dim (BigANN SIFT1B is uint8). Kernel accumulates in int32 (exact: d*255^2 <
//              2^31 for d <= 33K); gcc vectorises it with AVX2/AVX-512 integer lanes. Over
//              integer-valued data the neighbour sets are bit-identical to float32.
//   float16  : 2 B/dim IEEE half storage, converted to fp32 in the kernel (F16C `vcvtph2ps` with
//              AVX2 / AVX-512F, scalar bit conversion otherwise) and accumulated in fp32; queries
//              are rounded to half (round-to-nearest-even, as numpy's astype(float16)).
//   int8     : 1 B/dim affine quantisation x_j ~= code_j * scale_j + offset_j, one (scale,
//              offset) per dimension fitted on a sample (quantize_int8_table: offset = mid-range,
//              scale = range/254, codes in [-127, 127]). d(a,b) = sum_j scale_j^2 (a_j - b_j)^2:
//              the per-dimension difference and its square are exact in int32, the weighted sum
//              accumulates in fp32 (so the result is the fp32 L2 of the dequantised vectors up to
//              rounding). Approximate: queries are quantised too (to_native).
// Distances are always returned as float. Queries are given in the Space's dtype (`const void*`):
// the Python layer converts float32 query vectors with to_native() (NativeQuery below).
#pragma once
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <vector>
#include <stdexcept>
#include <cstring>
#include "omp_shim.h"
#if defined(__AVX2__) || defined(__AVX512BW__) || defined(__F16C__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace mb {

constexpr int MB_MAX_THREADS = 256;

struct alignas(64) PaddedCounter {
    uint64_t n = 0;
    char pad[56];
};

enum class DType : int { F32 = 0, U8 = 1, I8 = 2, F16 = 3 };

// ---- IEEE half <-> float (scalar; round-to-nearest-even on the way down, like numpy) ----
static inline float half_to_float(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x3ffu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) {
            f = s;
        } else {   // subnormal half -> normal float
            e = 1;
            while (!(m & 0x400u)) { m <<= 1; --e; }
            m &= 0x3ffu;
            f = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7f800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}
static inline uint16_t float_to_half(float x) {
    uint32_t f;
    std::memcpy(&f, &x, 4);
    uint32_t s = (f >> 16) & 0x8000u;
    uint32_t fe = (f >> 23) & 0xffu;
    uint32_t m = f & 0x7fffffu;
    if (fe == 0xffu) return (uint16_t)(s | 0x7c00u | (m ? 0x200u : 0u));   // inf / nan
    int32_t e = (int32_t)fe - 112;
    if (e >= 31) return (uint16_t)(s | 0x7c00u);   // overflow -> inf
    if (e <= 0) {   // subnormal half (or zero)
        if (e < -10) return (uint16_t)s;
        m |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - e);
        uint32_t hm = m >> shift;
        uint32_t rem = m & ((1u << shift) - 1u), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (hm & 1u))) ++hm;
        return (uint16_t)(s | hm);
    }
    uint32_t hm = m >> 13, rem = m & 0x1fffu;
    uint32_t h = s | ((uint32_t)e << 10) | hm;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) ++h;   // a carry rolls into the exponent correctly
    return (uint16_t)h;
}

static inline float l2sq(const float* __restrict a, const float* __restrict b, size_t d) {
    float s = 0.f;
#pragma omp simd reduction(+ : s)
    for (size_t i = 0; i < d; ++i) {
        float t = a[i] - b[i];
        s += t * t;
    }
    return s;
}

// uint8 x uint8, int32 accumulation (exact). With AVX-512BW / AVX2 (-march=native on x86):
// bytes widened to int16, difference, vpmaddwd (16-bit products summed in pairs into int32),
// 32 / 16 dimensions per step; otherwise the auto-vectorised int32 loop. All variants are exact
// integer arithmetic (|a-b| <= 255, 255^2 * 2 < 2^31), so the result is identical.
static inline int32_t l2sq_u8(const uint8_t* __restrict a, const uint8_t* __restrict b, size_t d) {
    int32_t s = 0;
    size_t i = 0;
#if defined(__AVX512BW__)
    {
        __m512i acc = _mm512_setzero_si512();
        for (; i + 32 <= d; i += 32) {
            __m512i va = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(a + i)));
            __m512i vb = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(b + i)));
            __m512i df = _mm512_sub_epi16(va, vb);
            acc = _mm512_add_epi32(acc, _mm512_madd_epi16(df, df));
        }
        s = _mm512_reduce_add_epi32(acc);
    }
#elif defined(__AVX2__)
    {
        __m256i acc = _mm256_setzero_si256();
        for (; i + 16 <= d; i += 16) {
            __m256i va = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(a + i)));
            __m256i vb = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(b + i)));
            __m256i df = _mm256_sub_epi16(va, vb);
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(df, df));
        }
        __m128i h = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
        h = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0x4e));
        h = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0xb1));
        s = _mm_cvtsi128_si32(h);
    }
#endif
    int32_t t2 = 0;
#pragma omp simd reduction(+ : t2)
    for (size_t j = i; j < d; ++j) {
        int32_t t = (int32_t)a[j] - (int32_t)b[j];
        t2 += t * t;
    }
    return s + t2;
}

// float16 x float16 -> fp32 accumulate (F16C / AVX-512F conversion, scalar fallback)
static inline float l2sq_f16(const uint16_t* __restrict a, const uint16_t* __restrict b, size_t d) {
    float s = 0.f;
    size_t i = 0;
#if defined(__AVX512F__)
    {
        __m512 acc = _mm512_setzero_ps();
        for (; i + 16 <= d; i += 16) {
            __m512 va = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(a + i)));
            __m512 vb = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(b + i)));
            __m512 df = _mm512_sub_ps(va, vb);
            acc = _mm512_add_ps(acc, _mm512_mul_ps(df, df));
        }
        s = _mm512_reduce_add_ps(acc);
    }
#elif defined(__F16C__) && defined(__AVX2__)
    {
        __m256 acc = _mm256_setzero_ps();
        for (; i + 8 <= d; i += 8) {
            __m256 va = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(a + i)));
            __m256 vb = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(b + i)));
            __m256 df = _mm256_sub_ps(va, vb);
            acc = _mm256_add_ps(acc, _mm256_mul_ps(df, df));
        }
        __m128 h = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        h = _mm_add_ps(h, _mm_movehl_ps(h, h));
        h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 1));
        s = _mm_cvtss_f32(h);
    }
#endif
    for (size_t j = i; j < d; ++j) {
        float t = half_to_float(a[j]) - half_to_float(b[j]);
        s += t * t;
    }
    return s;
}

// int8 codes with per-dimension weights w_j = scale_j^2: exact int32 square, fp32 weighted sum
static inline float l2sq_i8w(const int8_t* __restrict a, const int8_t* __restrict b, const float* __restrict w, size_t d) {
    float s = 0.f;
#pragma omp simd reduction(+ : s)
    for (size_t i = 0; i < d; ++i) {
        int32_t t = (int32_t)a[i] - (int32_t)b[i];
        s += w[i] * (float)(t * t);
    }
    return s;
}

class Space {
public:
    // The caller guarantees `X` (and scale/offset) stay alive for the lifetime of the Space (the
    // pybind11 wrapper keeps references to the numpy arrays).
    Space(const float* X, size_t n, size_t d) : X_(X), dtype_(DType::F32), n_(n), d_(d), counters_(MB_MAX_THREADS) {}
    Space(const uint8_t* X, size_t n, size_t d) : X_(X), dtype_(DType::U8), n_(n), d_(d), counters_(MB_MAX_THREADS) {}
    Space(const uint16_t* X_half, size_t n, size_t d) : X_(X_half), dtype_(DType::F16), n_(n), d_(d), counters_(MB_MAX_THREADS) {}
    Space(const int8_t* X, size_t n, size_t d, const float* scale, const float* offset)
        : X_(X), dtype_(DType::I8), n_(n), d_(d), counters_(MB_MAX_THREADS), scale_(scale, scale + d),
          offset_(offset, offset + d), w_(d) {
        for (size_t j = 0; j < d; ++j) w_[j] = scale[j] * scale[j];
    }

    size_t n() const { return n_; }
    size_t d() const { return d_; }
    DType dtype() const { return dtype_; }
    bool is_u8() const { return dtype_ == DType::U8; }
    bool is_i8() const { return dtype_ == DType::I8; }
    bool is_f32() const { return dtype_ == DType::F32; }
    bool is_f16() const { return dtype_ == DType::F16; }
    size_t elem_bytes() const { return dtype_ == DType::F32 ? 4 : (dtype_ == DType::F16 ? 2 : 1); }
    size_t row_bytes() const { return d_ * elem_bytes(); }
    const char* dtype_name() const {
        return dtype_ == DType::F32 ? "float32" : dtype_ == DType::U8 ? "uint8" : dtype_ == DType::I8 ? "int8" : "float16";
    }
    // raw pointer to row i in the Space's dtype
    const void* row(size_t i) const { return (const char*)X_ + i * row_bytes(); }
    const void* data() const { return X_; }
    const std::vector<float>& scale() const { return scale_; }
    const std::vector<float>& offset() const { return offset_; }

    // convert a float32 vector into the Space's dtype (out: row_bytes() bytes)
    void to_native(const float* q, void* out) const {
        if (dtype_ == DType::F32) {
            float* o = (float*)out;
            for (size_t i = 0; i < d_; ++i) o[i] = q[i];
        } else if (dtype_ == DType::U8) {
            uint8_t* o = (uint8_t*)out;
            for (size_t i = 0; i < d_; ++i) {
                float v = std::nearbyint(q[i]);
                o[i] = (uint8_t)(v < 0.f ? 0.f : (v > 255.f ? 255.f : v));
            }
        } else if (dtype_ == DType::F16) {
            uint16_t* o = (uint16_t*)out;
            for (size_t i = 0; i < d_; ++i) o[i] = float_to_half(q[i]);
        } else {
            int8_t* o = (int8_t*)out;
            for (size_t i = 0; i < d_; ++i) {
                float v = scale_[i] > 0.f ? std::nearbyint((q[i] - offset_[i]) / scale_[i]) : 0.f;
                o[i] = (int8_t)(v < -127.f ? -127.f : (v > 127.f ? 127.f : v));
            }
        }
    }
    // dequantise row v into out[d] (float32)
    void row_f32(int64_t v, float* out) const {
        const void* x = row(v);
        if (dtype_ == DType::F32)
            for (size_t j = 0; j < d_; ++j) out[j] = ((const float*)x)[j];
        else if (dtype_ == DType::U8)
            for (size_t j = 0; j < d_; ++j) out[j] = (float)((const uint8_t*)x)[j];
        else if (dtype_ == DType::F16)
            for (size_t j = 0; j < d_; ++j) out[j] = half_to_float(((const uint16_t*)x)[j]);
        else
            for (size_t j = 0; j < d_; ++j) out[j] = (float)((const int8_t*)x)[j] * scale_[j] + offset_[j];
    }

    inline void count(uint64_t k) {
        int t = omp_get_thread_num();
        counters_[t].n += k;
    }
    // uncounted raw distance between two vectors in the Space's dtype
    inline float dist_raw(const void* a, const void* b) const {
        if (dtype_ == DType::F32) return l2sq((const float*)a, (const float*)b, d_);
        if (dtype_ == DType::U8) return (float)l2sq_u8((const uint8_t*)a, (const uint8_t*)b, d_);
        if (dtype_ == DType::F16) return l2sq_f16((const uint16_t*)a, (const uint16_t*)b, d_);
        return l2sq_i8w((const int8_t*)a, (const int8_t*)b, w_.data(), d_);
    }
    // uncounted float32 vector vs stored (dequantised) row; medoid computation only, not vectorised
    inline float dist_f32_raw(const float* q, int64_t v) const {
        if (dtype_ == DType::F32) return l2sq(q, (const float*)row(v), d_);
        float s = 0.f;
        const void* x = row(v);
        for (size_t j = 0; j < d_; ++j) {
            float xj = dtype_ == DType::U8 ? (float)((const uint8_t*)x)[j]
                     : dtype_ == DType::F16 ? half_to_float(((const uint16_t*)x)[j])
                                            : (float)((const int8_t*)x)[j] * scale_[j] + offset_[j];
            float t = q[j] - xj;
            s += t * t;
        }
        return s;
    }
    // counted distance between two stored points
    inline float dist(int64_t u, int64_t v) {
        count(1);
        return dist_raw(row(u), row(v));
    }
    // counted distance between a query (Space dtype) and a stored point
    inline float dist_q(const void* q, int64_t v) {
        count(1);
        return dist_raw(q, row(v));
    }

    uint64_t dcs() const {
        uint64_t s = 0;
        for (const auto& c : counters_) s += c.n;
        return s;
    }
    uint64_t dcs_thread(int t) const { return counters_[t].n; }
    void reset() {
        for (auto& c : counters_) c.n = 0;
    }

private:
    const void* X_;
    DType dtype_;
    size_t n_, d_;
    std::vector<PaddedCounter> counters_;
    std::vector<float> scale_, offset_, w_;   // int8 only
};

// Query buffer in a Space's dtype: float32 queries pass through untouched, uint8/int8 Spaces get
// a rounded/clamped (quantised) copy (one small buffer per thread / call site).
struct NativeQuery {
    std::vector<uint8_t> buf;
    const void* get(const Space& sp, const float* q) {
        if (sp.is_f32()) return q;
        buf.resize(sp.row_bytes());   // d bytes for uint8/int8, 2d for float16
        sp.to_native(q, buf.data());
        return buf.data();
    }
};

}  // namespace mb
