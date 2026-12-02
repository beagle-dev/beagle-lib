/*
 *  BeagleCPUMtbd.hpp
 *  BEAGLE
 *
 * Copyright 2026 Phylogenetic Likelihood Working Group
 *
 * This file is part of BEAGLE.
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 */

#ifndef BEAGLE_CPU_MTBD_HPP
#define BEAGLE_CPU_MTBD_HPP

#include <float.h>
#include <stdint.h>
#include <string.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <vector>
#if defined(_OPENMP)
#include <omp.h>
#endif

namespace beagle {
namespace cpu {

BEAGLE_MTBD_FP_BEGIN

inline int mtbdTypeSumWidth(int d) { return 3 + 2 * ((d + 7) & ~7); }

inline int mtbdJavaInt(double value) {
    if (value != value) return 0;
    if (value >= 2147483647.0) return INT_MAX;
    if (value <= -2147483648.0) return INT_MIN;
    return (int) value;
}

inline size_t mtbdSliceStride(size_t n, size_t perLine) {
    return (n + perLine - 1) / perLine * perLine + perLine;
}

inline uint64_t mtbdJavaBits(double x) {
    uint64_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

inline double mtbdJavaDouble(uint64_t u) {
    double x;
    memcpy(&x, &u, sizeof(x));
    return x;
}

inline double mtbdJavaMax(double a, double b) {
    if (a != a) return a;
    if ((a == 0.0) && (b == 0.0) && (mtbdJavaBits(a) == 0x8000000000000000ULL)) return b;
    return (a >= b) ? a : b;
}

inline double mtbdJavaMin(double a, double b) {
    if (a != a) return a;
    if ((a == 0.0) && (b == 0.0) && (mtbdJavaBits(b) == 0x8000000000000000ULL)) return b;
    return (a <= b) ? a : b;
}

inline int mtbdJavaMaxInt(int a, int b) { return (a >= b) ? a : b; }
inline int mtbdJavaMinInt(int a, int b) { return (a <= b) ? a : b; }

inline bool mtbdIsNaN(double x) { return x != x; }
inline bool mtbdIsInfinite(double x) { return x == HUGE_VAL || x == -HUGE_VAL; }
inline bool mtbdIsFinite(double x) { return !mtbdIsNaN(x) && !mtbdIsInfinite(x); }

inline int32_t mtbdJavaHighWord(double x) {
    return (int32_t) (uint32_t) (mtbdJavaBits(x) >> 32);
}

inline double mtbdJavaWithHighWord(double x, int32_t high) {
    return mtbdJavaDouble((mtbdJavaBits(x) & 0x00000000FFFFFFFFULL) | ((uint64_t) (uint32_t) high << 32));
}

inline double mtbdJavaPowerOfTwo(int n) {
    return mtbdJavaDouble((((uint64_t) (int64_t) (n + 1023)) << 52) & 0x7FF0000000000000ULL);
}

inline double mtbdJavaHypot(double x, double y) {
    const double INFINITY_ = HUGE_VAL;
    const double TWO_MINUS_600 = mtbdJavaDouble(0x1A70000000000000ULL);
    const double TWO_PLUS_600 = mtbdJavaDouble(0x6570000000000000ULL);
    const double A_LIMIT = mtbdJavaDouble(0x5F300000FFFFFFFFULL);
    const double B_LIMIT = mtbdJavaDouble(0x20B0000000000000ULL);
    const double TWO_1022 = mtbdJavaDouble(0x7FD0000000000000ULL);

    double a = std::fabs(x);
    double b = std::fabs(y);

    if (!mtbdIsFinite(a) || !mtbdIsFinite(b)) {
        if (a == INFINITY_ || b == INFINITY_)
            return INFINITY_;
        else
            return a + b;
    }

    if (b > a) {
        double tmp = a;
        a = b;
        b = tmp;
    }

    int32_t ha = mtbdJavaHighWord(a);
    int32_t hb = mtbdJavaHighWord(b);

    if ((ha - hb) > 0x3c00000) {
        return a + b;
    }

    int k = 0;
    if (a > A_LIMIT) {
        ha -= 0x25800000;
        hb -= 0x25800000;
        a = a * TWO_MINUS_600;
        b = b * TWO_MINUS_600;
        k += 600;
    }
    double t1, t2;
    if (b < B_LIMIT) {
        if (b < DBL_MIN) {
            if (b == 0.0)
                return a;
            t1 = TWO_1022;
            b *= t1;
            a *= t1;
            k -= 1022;
        } else {
            ha += 0x25800000;
            hb += 0x25800000;
            a = a * TWO_PLUS_600;
            b = b * TWO_PLUS_600;
            k -= 600;
        }
    }
    double w = a - b;
    if (w > b) {
        t1 = 0;
        t1 = mtbdJavaWithHighWord(t1, ha);
        t2 = a - t1;
        w  = std::sqrt(t1*t1 - (b*(-b) - t2 * (a + t1)));
    } else {
        double y1, y2;
        a  = a + a;
        y1 = 0;
        y1 = mtbdJavaWithHighWord(y1, hb);
        y2 = b - y1;
        t1 = 0;
        t1 = mtbdJavaWithHighWord(t1, ha + 0x00100000);
        t2 = a - t1;
        w  = std::sqrt(t1*y1 - (w*(-w) - (t1*y2 + t2*b)));
    }
    if (k != 0) {
        return mtbdJavaPowerOfTwo(k) * w;
    } else
        return w;
}

inline double mtbdBeastHypot(double a, double b) {
    double r;
    if (std::fabs(a) > std::fabs(b)) {
        r = b / a;
        r = std::fabs(a) * std::sqrt(1 + r * r);
    } else if (b != 0) {
        r = a / b;
        r = std::fabs(b) * std::sqrt(1 + r * r);
    } else {
        r = 0.0;
    }
    return r;
}

inline double mtbdLnGamma(double alpha) {
    double x = alpha, f = 0.0, z;

    if (x < 7) {
        f = 1;
        z = x - 1;
        while (++z < 7) {
            f *= z;
        }
        x = z;
        f = -std::log(f);
    }
    z = 1 / (x * x);

    return
            f + (x - 0.5) * std::log(x) - x + 0.918938533204673 +
                    (((-0.000595238095238 * z + 0.000793650793651) *
                            z - 0.002777777777778) * z + 0.083333333333333) / x;
}

inline double mtbdHeightTolerance(double rootAge) {
    return 1e-8 * mtbdJavaMax(1.0, rootAge);
}

inline int mtbdLeafBase(int nodeCount) {
    unsigned int v = (unsigned int) (nodeCount - 1 > 1 ? nodeCount - 1 : 1);
    unsigned int high = 1u;
    while (v >>= 1) high <<= 1;
    return (int) (high << 1);
}

inline double mtbdLogScaleSum(const double* leaves, int nodeCount, std::vector<double>& work) {
    const int leafBase = mtbdLeafBase(nodeCount);
    work.assign((size_t) 2 * leafBase, 0.0);
    for (int node = 0; node < nodeCount; node++) work[(size_t) leafBase + node] = leaves[node];
    for (int i = leafBase - 1; i >= 1; i--) work[i] = work[2 * i] + work[2 * i + 1];
    return work[1];
}

inline void mtbdCalcHermiteWeights(double theta, double* out) {
    double t2 = theta * theta;
    double t3 = t2 * theta;
    out[0] = 2.0 * t3 - 3.0 * t2 + 1.0;
    out[1] = -2.0 * t3 + 3.0 * t2;
    out[2] = t3 - 2.0 * t2 + theta;
    out[3] = t3 - t2;
}

inline int mtbdGetEpochIndex(const double* changeTimes, int epochCount, double age) {
    for (int e = 0; e < epochCount - 1; e++) {
        if (age < changeTimes[e]) return e;
    }
    return epochCount - 1;
}

inline int mtbdGetBoundariesWithin(const double* changeTimes, int epochCount, double lower, double upper,
                                   double* out) {
    int at = 0;
    for (int e = 0; e < epochCount - 1; e++) {
        const double t = changeTimes[e];
        if (t > lower && t < upper) out[at++] = t;
    }
    return at;
}

inline void mtbdGetPieceBounds(const double* changeTimes, int epochCount, double maxAge,
                               std::vector<double>& out) {
    std::vector<double> inner((size_t) (epochCount > 1 ? epochCount - 1 : 0));
    const int count = inner.empty() ? 0 : mtbdGetBoundariesWithin(changeTimes, epochCount, 0.0, maxAge, inner.data());
    if (count == 0) {
        out.assign(2, 0.0);
        out[1] = maxAge;
        return;
    }
    inner.resize((size_t) count);
    std::sort(inner.begin(), inner.end());
    int distinct = 0;
    for (int k = 0; k < count; k++) {
        if (distinct == 0 || inner[k] != inner[distinct - 1]) inner[distinct++] = inner[k];
    }
    out.assign((size_t) distinct + 2, 0.0);
    for (int k = 0; k < distinct; k++) out[k + 1] = inner[k];
    out[distinct + 1] = maxAge;
}

inline void mtbdAddScaled(const double* base, const double* delta, double scale, double* out, int length) {
    for (int k = 0; k < length; k++) out[k] = base[k] + scale * delta[k];
}

inline bool mtbdSameBits(const std::vector<double>& a, const std::vector<double>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(&a[0], &b[0], a.size() * sizeof(double)) == 0);
}

#if defined(BEAGLE_MTBD_VECTORS)
#if !defined(__AVX__)

typedef __m128d MtbdVector;
#define MTBD_REALS_PER_VEC 2
#define MTBD_VEC_SETZERO()    _mm_setzero_pd()
#define MTBD_VEC_SPLAT(a)     _mm_set1_pd(a)
#define MTBD_VEC_LOADU(a)     _mm_loadu_pd(a)
#define MTBD_VEC_STOREU(a, b) _mm_storeu_pd((a), (b))
#define MTBD_VEC_ADD(a, b)    _mm_add_pd((a), (b))
#define MTBD_VEC_SUB(a, b)    _mm_sub_pd((a), (b))
#define MTBD_VEC_MULT(a, b)   _mm_mul_pd((a), (b))
typedef __m128d MtbdVectorMask;
static BEAGLE_MTBD_INLINE MtbdVector mtbdVectorLoadN(const double* p, int n) { return n == 2 ? _mm_loadu_pd(p) : _mm_load_sd(p); }
static BEAGLE_MTBD_INLINE void mtbdVectorStoreN(double* p, MtbdVector v, int n) { if (n == 2) _mm_storeu_pd(p, v); else _mm_store_sd(p, v); }
static BEAGLE_MTBD_INLINE MtbdVector mtbdVectorBlend(MtbdVectorMask m, MtbdVector a, MtbdVector b) { return _mm_or_pd(_mm_and_pd(m, b), _mm_andnot_pd(m, a)); }
static BEAGLE_MTBD_INLINE MtbdVector mtbdVectorBlendLane(MtbdVector a, MtbdVector b, int l) {
    const __m128d hot = l == 0 ? _mm_castsi128_pd(_mm_set_epi64x(0, -1)) : _mm_castsi128_pd(_mm_set_epi64x(-1, 0));
    return mtbdVectorBlend(hot, a, b);
}
static BEAGLE_MTBD_INLINE MtbdVector mtbdVectorBroadcastLane(MtbdVector v, int l) { return l == 0 ? _mm_unpacklo_pd(v, v) : _mm_unpackhi_pd(v, v); }
static BEAGLE_MTBD_INLINE MtbdVectorMask mtbdVectorNonzero(MtbdVector v) { return _mm_cmpneq_pd(v, _mm_setzero_pd()); }

#elif !defined(__AVX512F__)

typedef __m256d MtbdVector;
#define MTBD_REALS_PER_VEC 4
#define MTBD_VEC_SETZERO()    _mm256_setzero_pd()
#define MTBD_VEC_SPLAT(a)     _mm256_set1_pd(a)
#define MTBD_VEC_LOADU(a)     _mm256_loadu_pd(a)
#define MTBD_VEC_STOREU(a, b) _mm256_storeu_pd((a), (b))
#define MTBD_VEC_ADD(a, b)    _mm256_add_pd((a), (b))
#define MTBD_VEC_SUB(a, b)    _mm256_sub_pd((a), (b))
#define MTBD_VEC_MULT(a, b)   _mm256_mul_pd((a), (b))
typedef __m256d MtbdVectorMask;
static BEAGLE_MTBD_INLINE __m256i mtbdVectorMask(int n) {
    static const long long bits[8] = {-1, -1, -1, -1, 0, 0, 0, 0};
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bits + 4 - n));
}
static BEAGLE_MTBD_INLINE MtbdVector mtbdVectorLoadN(const double* p, int n) { return n == 4 ? _mm256_loadu_pd(p) : _mm256_maskload_pd(p, mtbdVectorMask(n)); }
static BEAGLE_MTBD_INLINE void mtbdVectorStoreN(double* p, MtbdVector v, int n) {
    if (n == 4) _mm256_storeu_pd(p, v); else _mm256_maskstore_pd(p, mtbdVectorMask(n), v);
}
static BEAGLE_MTBD_INLINE MtbdVector mtbdVectorBlend(MtbdVectorMask m, MtbdVector a, MtbdVector b) { return _mm256_blendv_pd(a, b, m); }
static BEAGLE_MTBD_INLINE MtbdVector mtbdVectorBlendLane(MtbdVector a, MtbdVector b, int l) {
    static const long long hot[16] = {-1, 0, 0, 0, 0, -1, 0, 0, 0, 0, -1, 0, 0, 0, 0, -1};
    return _mm256_blendv_pd(a, b, _mm256_castsi256_pd(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hot + 4 * l))));
}
#if defined(__AVX2__)
static BEAGLE_MTBD_INLINE MtbdVector mtbdVectorBroadcastLane(MtbdVector v, int l) {
    const __m256i index = _mm256_set1_epi64x(((long long) (2 * l + 1) << 32) | (long long) (2 * l));
    return _mm256_castps_pd(_mm256_permutevar8x32_ps(_mm256_castpd_ps(v), index));
}
#else
static BEAGLE_MTBD_INLINE MtbdVector mtbdVectorBroadcastLane(MtbdVector v, int l) {
    const __m256d half = l < 2 ? _mm256_permute2f128_pd(v, v, 0x00) : _mm256_permute2f128_pd(v, v, 0x11);
    return (l & 1) ? _mm256_permute_pd(half, 0xF) : _mm256_permute_pd(half, 0x0);
}
#endif
static BEAGLE_MTBD_INLINE MtbdVectorMask mtbdVectorNonzero(MtbdVector v) { return _mm256_cmp_pd(v, _mm256_setzero_pd(), _CMP_NEQ_UQ); }

#else

typedef __m512d MtbdVector;
#define MTBD_REALS_PER_VEC 8
#define MTBD_VEC_SETZERO()    _mm512_setzero_pd()
#define MTBD_VEC_SPLAT(a)     _mm512_set1_pd(a)
#define MTBD_VEC_LOADU(a)     _mm512_loadu_pd(a)
#define MTBD_VEC_STOREU(a, b) _mm512_storeu_pd((a), (b))
#define MTBD_VEC_ADD(a, b)    _mm512_add_pd((a), (b))
#define MTBD_VEC_SUB(a, b)    _mm512_sub_pd((a), (b))
#define MTBD_VEC_MULT(a, b)   _mm512_mul_pd((a), (b))
typedef __mmask8 MtbdVectorMask;
static BEAGLE_MTBD_INLINE __mmask8 mtbdVectorMask(int n) { return (__mmask8) ((1u << n) - 1u); }
static BEAGLE_MTBD_INLINE MtbdVector mtbdVectorLoadN(const double* p, int n) { return n == 8 ? _mm512_loadu_pd(p) : _mm512_maskz_loadu_pd(mtbdVectorMask(n), p); }
static BEAGLE_MTBD_INLINE void mtbdVectorStoreN(double* p, MtbdVector v, int n) {
    if (n == 8) _mm512_storeu_pd(p, v); else _mm512_mask_storeu_pd(p, mtbdVectorMask(n), v);
}
static BEAGLE_MTBD_INLINE MtbdVector mtbdVectorBlend(MtbdVectorMask m, MtbdVector a, MtbdVector b) { return _mm512_mask_blend_pd(m, a, b); }
static BEAGLE_MTBD_INLINE MtbdVector mtbdVectorBlendLane(MtbdVector a, MtbdVector b, int l) { return _mm512_mask_blend_pd((__mmask8) (1u << l), a, b); }
static BEAGLE_MTBD_INLINE MtbdVector mtbdVectorBroadcastLane(MtbdVector v, int l) { return _mm512_permutexvar_pd(_mm512_set1_epi64(l), v); }
static BEAGLE_MTBD_INLINE MtbdVectorMask mtbdVectorNonzero(MtbdVector v) { return _mm512_cmp_pd_mask(v, _mm512_setzero_pd(), _CMP_NEQ_UQ); }

#endif

#define MTBD_VEC_MADD(a, b, c) MTBD_VEC_ADD((c), MTBD_VEC_MULT((a), (b)))

static BEAGLE_MTBD_INLINE int mtbdVectorLanes(int d, int c) {
    const int n = d - c * MTBD_REALS_PER_VEC;
    return n < MTBD_REALS_PER_VEC ? n : MTBD_REALS_PER_VEC;
}
static BEAGLE_MTBD_INLINE int mtbdVectorCount(int d) { return (d + MTBD_REALS_PER_VEC - 1) / MTBD_REALS_PER_VEC; }

template<int NV>
static BEAGLE_MTBD_INLINE void mtbdCalcDerivativeVectors(const MtbdKernelRates& p, int epoch, const MtbdVector* ea, MtbdVector* v) {
    const int d = p.d;
    const int ld = p.ld;
    const double* death = &p.death[(size_t) epoch * ld];
    const double* total = &p.total[(size_t) epoch * ld];
    const double* birth = &p.birth[(size_t) epoch * ld];
    for (int c = 0; c < NV; c++) {
        const int o = c * MTBD_REALS_PER_VEC;
        v[c] = MTBD_VEC_ADD(MTBD_VEC_SUB(MTBD_VEC_LOADU(death + o), MTBD_VEC_MULT(MTBD_VEC_LOADU(total + o), ea[c])),
                      MTBD_VEC_MULT(MTBD_VEC_MULT(MTBD_VEC_LOADU(birth + o), ea[c]), ea[c]));
    }
    const double* mT = &p.mT[(size_t) epoch * d * ld];
    if (p.cladogenetic) {
        const double* cT = &p.cT[(size_t) epoch * d * ld];
        for (int b = 0; b < d; b++) {
            const int cb = b / MTBD_REALS_PER_VEC;
            const MtbdVector eb = mtbdVectorBroadcastLane(ea[cb], b - cb * MTBD_REALS_PER_VEC);
            const double* mrow = mT + (size_t) b * ld;
            const double* crow = cT + (size_t) b * ld;
            for (int c = 0; c < NV; c++) {
                const int o = c * MTBD_REALS_PER_VEC;
                v[c] = MTBD_VEC_ADD(v[c], MTBD_VEC_ADD(MTBD_VEC_MULT(MTBD_VEC_LOADU(mrow + o), eb), MTBD_VEC_MULT(MTBD_VEC_MULT(MTBD_VEC_LOADU(crow + o), ea[c]), eb)));
            }
        }
    } else {
        for (int b = 0; b < d; b++) {
            const int cb = b / MTBD_REALS_PER_VEC;
            const MtbdVector eb = mtbdVectorBroadcastLane(ea[cb], b - cb * MTBD_REALS_PER_VEC);
            const double* mrow = mT + (size_t) b * ld;
            for (int c = 0; c < NV; c++) v[c] = MTBD_VEC_MADD(MTBD_VEC_LOADU(mrow + c * MTBD_REALS_PER_VEC), eb, v[c]);
        }
    }
}

template<int NV>
static inline void mtbdCalcDerivative(const MtbdKernelRates& p, int epoch, const double* e, double* out) {
    MtbdVector ea[NV], v[NV];
    for (int c = 0; c < NV; c++) ea[c] = mtbdVectorLoadN(e + c * MTBD_REALS_PER_VEC, mtbdVectorLanes(p.d, c));
    mtbdCalcDerivativeVectors<NV>(p, epoch, ea, v);
    for (int c = 0; c < NV; c++) mtbdVectorStoreN(out + c * MTBD_REALS_PER_VEC, v[c], mtbdVectorLanes(p.d, c));
}

template<int NV>
static inline void mtbdIntegrate(const MtbdKernelRates& p, const int* stepEpoch, const double* stepH, const unsigned char* skip,
                                 int G, double* e) {
    const int d = p.d;
    MtbdVector state[NV], k1[NV], k2[NV], k3[NV], k4[NV], tmp[NV];
    for (int c = 0; c < NV; c++) state[c] = mtbdVectorLoadN(e + c * MTBD_REALS_PER_VEC, mtbdVectorLanes(d, c));
    const MtbdVector two = MTBD_VEC_SPLAT(2.0);
    for (int n = 0; n < G; n++) {
        if (!skip[n]) {
            const double h = stepH[n];
            const int epoch = stepEpoch[n];
            const MtbdVector half = MTBD_VEC_SPLAT(0.5 * h);
            const MtbdVector whole = MTBD_VEC_SPLAT(h);
            const MtbdVector sixth = MTBD_VEC_SPLAT(h / 6.0);
            mtbdCalcDerivativeVectors<NV>(p, epoch, state, k1);
            for (int c = 0; c < NV; c++) tmp[c] = MTBD_VEC_ADD(state[c], MTBD_VEC_MULT(half, k1[c]));
            mtbdCalcDerivativeVectors<NV>(p, epoch, tmp, k2);
            for (int c = 0; c < NV; c++) tmp[c] = MTBD_VEC_ADD(state[c], MTBD_VEC_MULT(half, k2[c]));
            mtbdCalcDerivativeVectors<NV>(p, epoch, tmp, k3);
            for (int c = 0; c < NV; c++) tmp[c] = MTBD_VEC_ADD(state[c], MTBD_VEC_MULT(whole, k3[c]));
            mtbdCalcDerivativeVectors<NV>(p, epoch, tmp, k4);
            for (int c = 0; c < NV; c++) {
                const MtbdVector sum = MTBD_VEC_ADD(MTBD_VEC_ADD(MTBD_VEC_ADD(k1[c], MTBD_VEC_MULT(two, k2[c])), MTBD_VEC_MULT(two, k3[c])), k4[c]);
                state[c] = MTBD_VEC_ADD(state[c], MTBD_VEC_MULT(sixth, sum));
            }
        }
        double* out = e + (size_t) (n + 1) * d;
        for (int c = 0; c < NV; c++) mtbdVectorStoreN(out + c * MTBD_REALS_PER_VEC, state[c], mtbdVectorLanes(d, c));
    }
}

template<int NV>
static BEAGLE_MTBD_INLINE void mtbdCalcShiftVectors(const MtbdKernelRates& p, int epoch, const double* e, MtbdVector* out) {
    const int d = p.d;
    const int ld = p.ld;
    const double* v = &p.v[(size_t) epoch * d * ld];
    for (int c = 0; c < NV; c++) out[c] = MTBD_VEC_SETZERO();
    for (int k = 0; k < d; k++) {
        const MtbdVector ek = MTBD_VEC_SPLAT(e[k]);
        const double* vk = v + (size_t) k * ld;
        for (int c = 0; c < NV; c++) out[c] = MTBD_VEC_MADD(ek, MTBD_VEC_LOADU(vk + c * MTBD_REALS_PER_VEC), out[c]);
    }
}

template<int NV>
static BEAGLE_MTBD_INLINE void mtbdMultiplyJacobianTransposedVectors(const MtbdKernelRates& p, int epoch, const double* e, const MtbdVector* eVec,
                                                              const double* shift, const MtbdVector* u, MtbdVector* out) {
    const int d = p.d;
    const int ld = p.ld;
    for (int c = 0; c < NV; c++) out[c] = MTBD_VEC_SETZERO();
    const double* a0 = &p.a0[(size_t) epoch * d * ld];
    if (p.cladogenetic) {
        const double* r = &p.r[(size_t) epoch * d * ld];
        for (int j = 0; j < d; j++) {
            const int cj = j / MTBD_REALS_PER_VEC;
            const int lj = j - cj * MTBD_REALS_PER_VEC;
            const MtbdVector ujv = mtbdVectorBroadcastLane(u[cj], lj);
            const MtbdVectorMask nz = mtbdVectorNonzero(ujv);
            const double ej = e[j];
            const double* row = a0 + (size_t) j * ld;
            const double* rj = r + (size_t) j * ld;
            const double entry = (row[j] + ej * rj[j]) + shift[j];
            const MtbdVector ejv = MTBD_VEC_SPLAT(ej);
            for (int c = 0; c < NV; c++) {
                const int o = c * MTBD_REALS_PER_VEC;
                MtbdVector t = MTBD_VEC_ADD(MTBD_VEC_LOADU(row + o), MTBD_VEC_MULT(ejv, MTBD_VEC_LOADU(rj + o)));
                if (c == cj) t = mtbdVectorBlendLane(t, MTBD_VEC_SPLAT(entry), lj);
                out[c] = mtbdVectorBlend(nz, out[c], MTBD_VEC_MADD(t, ujv, out[c]));
            }
        }
    } else {
        for (int j = 0; j < d; j++) {
            const int cj = j / MTBD_REALS_PER_VEC;
            const MtbdVector ujv = mtbdVectorBroadcastLane(u[cj], j - cj * MTBD_REALS_PER_VEC);
            const MtbdVectorMask nz = mtbdVectorNonzero(ujv);
            const double* row = a0 + (size_t) j * ld;
            for (int c = 0; c < NV; c++) out[c] = mtbdVectorBlend(nz, out[c], MTBD_VEC_MADD(MTBD_VEC_LOADU(row + c * MTBD_REALS_PER_VEC), ujv, out[c]));
        }
        const double* birth = &p.birth[(size_t) epoch * ld];
        const MtbdVector two = MTBD_VEC_SPLAT(2.0);
        for (int c = 0; c < NV; c++) {
            out[c] = MTBD_VEC_ADD(out[c], MTBD_VEC_MULT(MTBD_VEC_MULT(MTBD_VEC_MULT(two, MTBD_VEC_LOADU(birth + c * MTBD_REALS_PER_VEC)), eVec[c]), u[c]));
        }
    }
}

template<int NV>
static inline void mtbdIntegrateCostate(const MtbdKernelRates& p, const MtbdCostateArguments& w, int upper, int lower) {
    const int d = w.d;
    MtbdVector state[NV], k1[NV], k2[NV], k3[NV], k4[NV], y[NV], e0[NV], em[NV], e1[NV];
    for (int c = 0; c < NV; c++) state[c] = mtbdVectorLoadN(w.state + c * MTBD_REALS_PER_VEC, mtbdVectorLanes(d, c));
    const MtbdVector two = MTBD_VEC_SPLAT(2.0);
    const bool shifts = w.stageShift != NULL;
    for (int n = upper; n > lower; n--) {
        if (n > 8) {
            const size_t ahead = (size_t) n - 9;
            const char* ea = reinterpret_cast<const char*>(w.stageE + ahead * 3 * d);
            for (int off = 0; off < 3 * d * 8; off += 64) _mm_prefetch(ea + off, _MM_HINT_T0);
            if (shifts) {
                const char* sa = reinterpret_cast<const char*>(w.stageShift + ahead * 3 * d);
                for (int off = 0; off < 3 * d * 8; off += 64) _mm_prefetch(sa + off, _MM_HINT_T0);
            }
            if (w.pointActive) _mm_prefetch(reinterpret_cast<const char*>(w.point + (ahead + 1) * d), _MM_HINT_T0);
        }
        if (w.pointActive) {
            double* at = w.point + (size_t) n * d;
            const bool own = w.rowNonzero[n] != 0;
            const int b = w.boundaryRow[n];
            const bool boundary = b >= 0 && w.rowNonzero[b] != 0;
            const double* t0 = w.rowTransposed + (size_t) n * d;
            const double* t1 = boundary ? w.rowTransposed + (size_t) b * d : t0;
            for (int c = 0; c < NV; c++) {
                const int m = mtbdVectorLanes(d, c);
                const int o = c * MTBD_REALS_PER_VEC;
                MtbdVector v = mtbdVectorLoadN(at + o, m);
                if (own) v = MTBD_VEC_ADD(v, mtbdVectorLoadN(t0 + o, m));
                if (boundary) v = MTBD_VEC_ADD(v, mtbdVectorLoadN(t1 + o, m));
                mtbdVectorStoreN(at + o, v, m);
                state[c] = MTBD_VEC_ADD(state[c], v);
            }
        }
        const size_t step = (size_t) n - 1;
        if (w.stepSkip[step]) continue;
        const double h = w.stepH[step];
        const int epoch = w.stepEpoch[step];
        const double* e = w.stageE + step * 3 * d;
        const double* s = shifts ? w.stageShift + step * 3 * d : e;
        double* ys = w.stepY + step * 4 * d;
        const MtbdVector half = MTBD_VEC_SPLAT(0.5 * h);
        const MtbdVector whole = MTBD_VEC_SPLAT(h);
        const MtbdVector sixth = MTBD_VEC_SPLAT(h / 6.0);
        for (int c = 0; c < NV; c++) {
            const int m = mtbdVectorLanes(d, c);
            const int o = c * MTBD_REALS_PER_VEC;
            e0[c] = mtbdVectorLoadN(e + o, m);
            em[c] = mtbdVectorLoadN(e + d + o, m);
            e1[c] = mtbdVectorLoadN(e + 2 * d + o, m);
            mtbdVectorStoreN(ys + o, state[c], m);
        }
        mtbdMultiplyJacobianTransposedVectors<NV>(p, epoch, e, e0, s, state, k1);
        for (int c = 0; c < NV; c++) {
            y[c] = MTBD_VEC_ADD(state[c], MTBD_VEC_MULT(half, k1[c]));
            mtbdVectorStoreN(ys + d + c * MTBD_REALS_PER_VEC, y[c], mtbdVectorLanes(d, c));
        }
        mtbdMultiplyJacobianTransposedVectors<NV>(p, epoch, e + d, em, s + d, y, k2);
        for (int c = 0; c < NV; c++) {
            y[c] = MTBD_VEC_ADD(state[c], MTBD_VEC_MULT(half, k2[c]));
            mtbdVectorStoreN(ys + 2 * d + c * MTBD_REALS_PER_VEC, y[c], mtbdVectorLanes(d, c));
        }
        mtbdMultiplyJacobianTransposedVectors<NV>(p, epoch, e + d, em, s + d, y, k3);
        for (int c = 0; c < NV; c++) {
            y[c] = MTBD_VEC_ADD(state[c], MTBD_VEC_MULT(whole, k3[c]));
            mtbdVectorStoreN(ys + 3 * d + c * MTBD_REALS_PER_VEC, y[c], mtbdVectorLanes(d, c));
        }
        mtbdMultiplyJacobianTransposedVectors<NV>(p, epoch, e + 2 * d, e1, s + 2 * d, y, k4);
        for (int c = 0; c < NV; c++) {
            const MtbdVector sum = MTBD_VEC_ADD(MTBD_VEC_ADD(MTBD_VEC_ADD(k1[c], MTBD_VEC_MULT(two, k2[c])), MTBD_VEC_MULT(two, k3[c])), k4[c]);
            state[c] = MTBD_VEC_ADD(state[c], MTBD_VEC_MULT(sixth, sum));
        }
    }
    for (int c = 0; c < NV; c++) mtbdVectorStoreN(w.state + c * MTBD_REALS_PER_VEC, state[c], mtbdVectorLanes(d, c));
}

template<int NV>
static inline void mtbdAddTypeTerms(int a, const double* e, const double* y, double weight, double* x, int d, int ld, bool clado) {
    const double w = weight * y[a];
    if (w == 0.0) return;
    const double ea = e[a];
    x[0] += w * (ea * ea - ea);
    x[1] += w * (1.0 - ea);
    x[2] -= w * ea;
    const MtbdVector wv = MTBD_VEC_SPLAT(w);
    const MtbdVector eav = MTBD_VEC_SPLAT(ea);
    double* m = x + 3;
    if (clado) {
        double* cr = x + 3 + ld;
        const MtbdVector weav = MTBD_VEC_SPLAT(w * ea);
        const MtbdVector one = MTBD_VEC_SPLAT(1.0);
        for (int c = 0; c < NV; c++) {
            const int o = c * MTBD_REALS_PER_VEC;
            const MtbdVector eb = mtbdVectorLoadN(e + o, mtbdVectorLanes(d, c));
            MTBD_VEC_STOREU(m + o, MTBD_VEC_MADD(wv, MTBD_VEC_SUB(eb, eav), MTBD_VEC_LOADU(m + o)));
            MTBD_VEC_STOREU(cr + o, MTBD_VEC_MADD(weav, MTBD_VEC_SUB(eb, one), MTBD_VEC_LOADU(cr + o)));
        }
    } else {
        for (int c = 0; c < NV; c++) {
            const int o = c * MTBD_REALS_PER_VEC;
            const MtbdVector eb = mtbdVectorLoadN(e + o, mtbdVectorLanes(d, c));
            MTBD_VEC_STOREU(m + o, MTBD_VEC_MADD(wv, MTBD_VEC_SUB(eb, eav), MTBD_VEC_LOADU(m + o)));
        }
    }
}

template<int NV>
static inline void mtbdInterpolateHermite(const double* low, const double* high, const double* sl, const double* sh, double w00in, double w01in,
                                          double w10in, double w11in, double stepin, double* out, int d) {
    const MtbdVector w00 = MTBD_VEC_SPLAT(w00in), w01 = MTBD_VEC_SPLAT(w01in), w10 = MTBD_VEC_SPLAT(w10in), w11 = MTBD_VEC_SPLAT(w11in), step = MTBD_VEC_SPLAT(stepin);
    for (int c = 0; c < NV; c++) {
        const int m = mtbdVectorLanes(d, c);
        const int o = c * MTBD_REALS_PER_VEC;
        const MtbdVector v = MTBD_VEC_ADD(MTBD_VEC_ADD(MTBD_VEC_MULT(w00, mtbdVectorLoadN(low + o, m)), MTBD_VEC_MULT(w01, mtbdVectorLoadN(high + o, m))),
                                 MTBD_VEC_MULT(step, MTBD_VEC_ADD(MTBD_VEC_MULT(w10, mtbdVectorLoadN(sl + o, m)), MTBD_VEC_MULT(w11, mtbdVectorLoadN(sh + o, m)))));
        mtbdVectorStoreN(out + o, v, m);
    }
}

template<int NV>
static inline void mtbdCalcShift(const MtbdKernelRates& p, int epoch, const double* e, double* out) {
    MtbdVector s[NV];
    mtbdCalcShiftVectors<NV>(p, epoch, e, s);
    for (int c = 0; c < NV; c++) mtbdVectorStoreN(out + c * MTBD_REALS_PER_VEC, s[c], mtbdVectorLanes(p.d, c));
}

template<int NV>
static inline void mtbdMultiplyGeneratorTransposed(const MtbdKernelRates& p, int epoch, const double* e, const double* s, const double* u, double* out) {
    MtbdVector ev[NV], uv[NV], o[NV];
    for (int c = 0; c < NV; c++) {
        ev[c] = mtbdVectorLoadN(e + c * MTBD_REALS_PER_VEC, mtbdVectorLanes(p.d, c));
        uv[c] = mtbdVectorLoadN(u + c * MTBD_REALS_PER_VEC, mtbdVectorLanes(p.d, c));
    }
    mtbdMultiplyJacobianTransposedVectors<NV>(p, epoch, e, ev, s, uv, o);
    for (int c = 0; c < NV; c++) mtbdVectorStoreN(out + c * MTBD_REALS_PER_VEC, o[c], mtbdVectorLanes(p.d, c));
}

template<int NV>
static inline void mtbdMultiply(const double* a, const double* b, double* out, int d) {
    enum { KEEP = NV * MTBD_REALS_PER_VEC <= 16 };
    MtbdVector brow[KEEP ? 16 * NV : 1];
    if (KEEP) {
        for (int k = 0; k < d; k++) {
            for (int c = 0; c < NV; c++) brow[k * NV + c] = mtbdVectorLoadN(b + (size_t) k * d + c * MTBD_REALS_PER_VEC, mtbdVectorLanes(d, c));
        }
    }
    for (int i = 0; i < d; i++) {
        MtbdVector acc[NV];
        for (int c = 0; c < NV; c++) acc[c] = MTBD_VEC_SETZERO();
        const double* arow = a + (size_t) i * d;
        for (int k = 0; k < d; k++) {
            const double aik = arow[k];
            if (aik == 0.0) continue;
            const MtbdVector s = MTBD_VEC_SPLAT(aik);
            for (int c = 0; c < NV; c++) acc[c] = MTBD_VEC_MADD(s, KEEP ? brow[k * NV + c] : mtbdVectorLoadN(b + (size_t) k * d + c * MTBD_REALS_PER_VEC, mtbdVectorLanes(d, c)), acc[c]);
        }
        for (int c = 0; c < NV; c++) mtbdVectorStoreN(out + (size_t) i * d + c * MTBD_REALS_PER_VEC, acc[c], mtbdVectorLanes(d, c));
    }
}

template<int NV>
static inline void mtbdMultiplyNoSkip(const double* a, const double* b, double* out, int d) {
    enum { KEEP = NV * MTBD_REALS_PER_VEC <= 16 };
    MtbdVector brow[KEEP ? 16 * NV : 1];
    if (KEEP) {
        for (int k = 0; k < d; k++) {
            for (int c = 0; c < NV; c++) brow[k * NV + c] = mtbdVectorLoadN(b + (size_t) k * d + c * MTBD_REALS_PER_VEC, mtbdVectorLanes(d, c));
        }
    }
    for (int i = 0; i < d; i++) {
        MtbdVector acc[NV];
        for (int c = 0; c < NV; c++) acc[c] = MTBD_VEC_SETZERO();
        const double* arow = a + (size_t) i * d;
        for (int k = 0; k < d; k++) {
            const MtbdVector s = MTBD_VEC_SPLAT(arow[k]);
            for (int c = 0; c < NV; c++) acc[c] = MTBD_VEC_MADD(s, KEEP ? brow[k * NV + c] : mtbdVectorLoadN(b + (size_t) k * d + c * MTBD_REALS_PER_VEC, mtbdVectorLanes(d, c)), acc[c]);
        }
        for (int c = 0; c < NV; c++) mtbdVectorStoreN(out + (size_t) i * d + c * MTBD_REALS_PER_VEC, acc[c], mtbdVectorLanes(d, c));
    }
}

template<int NV>
static inline void mtbdMultiplyTransposedFirst(const double* a, const double* b, double* out, int d) {
    for (int i = 0; i < d; i++) {
        MtbdVector acc[NV];
        for (int c = 0; c < NV; c++) acc[c] = MTBD_VEC_SETZERO();
        for (int k = 0; k < d; k++) {
            const double aki = a[(size_t) k * d + i];
            if (aki == 0.0) continue;
            const MtbdVector s = MTBD_VEC_SPLAT(aki);
            for (int c = 0; c < NV; c++) acc[c] = MTBD_VEC_MADD(s, mtbdVectorLoadN(b + (size_t) k * d + c * MTBD_REALS_PER_VEC, mtbdVectorLanes(d, c)), acc[c]);
        }
        for (int c = 0; c < NV; c++) mtbdVectorStoreN(out + (size_t) i * d + c * MTBD_REALS_PER_VEC, acc[c], mtbdVectorLanes(d, c));
    }
}

template<int NV>
static inline void mtbdMultiplyTransposedLeft(const double* a, const double* b, double* out, int d) {
    double stack[16 * 4 * 8];
    std::vector<double> heap;
    double* bt = stack;
    const int ld = NV * MTBD_REALS_PER_VEC;
    if (ld > 16) {
        heap.resize((size_t) d * ld);
        bt = &heap[0];
    }
    for (int k = 0; k < d; k++) {
        for (int j = 0; j < ld; j++) bt[k * ld + j] = j < d ? b[(size_t) j * d + k] : 0.0;
    }
    for (int i = 0; i < d; i++) {
        MtbdVector acc[NV];
        for (int c = 0; c < NV; c++) acc[c] = MTBD_VEC_SETZERO();
        const double* arow = a + (size_t) i * d;
        for (int k = 0; k < d; k++) {
            const MtbdVector s = MTBD_VEC_SPLAT(arow[k]);
            for (int c = 0; c < NV; c++) acc[c] = MTBD_VEC_MADD(s, MTBD_VEC_LOADU(bt + k * ld + c * MTBD_REALS_PER_VEC), acc[c]);
        }
        for (int c = 0; c < NV; c++) mtbdVectorStoreN(out + (size_t) i * d + c * MTBD_REALS_PER_VEC, acc[c], mtbdVectorLanes(d, c));
    }
}

template<int NV>
static inline void mtbdRead(const double* const* matricesT, const double* weights, int count, const double* in, double* out, int d) {
    MtbdVector o[NV], s[NV];
    for (int c = 0; c < NV; c++) o[c] = MTBD_VEC_SETZERO();
    for (int m = 0; m < count; m++) {
        const double* t = matricesT[m];
        for (int c = 0; c < NV; c++) s[c] = MTBD_VEC_SETZERO();
        for (int l = 0; l < d; l++) {
            const MtbdVector b = MTBD_VEC_SPLAT(in[l]);
            for (int c = 0; c < NV; c++) s[c] = MTBD_VEC_MADD(mtbdVectorLoadN(t + (size_t) l * d + c * MTBD_REALS_PER_VEC, mtbdVectorLanes(d, c)), b, s[c]);
        }
        const MtbdVector w = MTBD_VEC_SPLAT(weights[m]);
        for (int c = 0; c < NV; c++) o[c] = MTBD_VEC_MADD(w, s[c], o[c]);
    }
    for (int c = 0; c < NV; c++) mtbdVectorStoreN(out + c * MTBD_REALS_PER_VEC, o[c], mtbdVectorLanes(d, c));
}

template<int NV>
static inline void mtbdReadTransposed(const double* const* matrices, const double* weights, int count, const double* in, double* out, int d) {
    MtbdVector o[NV];
    for (int c = 0; c < NV; c++) o[c] = MTBD_VEC_SETZERO();
    for (int m = 0; m < count; m++) {
        const double* t = matrices[m];
        const double weight = weights[m];
        for (int i = 0; i < d; i++) {
            const double ui = weight * in[i];
            if (ui == 0.0) continue;
            const MtbdVector u = MTBD_VEC_SPLAT(ui);
            for (int c = 0; c < NV; c++) o[c] = MTBD_VEC_MADD(mtbdVectorLoadN(t + (size_t) i * d + c * MTBD_REALS_PER_VEC, mtbdVectorLanes(d, c)), u, o[c]);
        }
    }
    for (int c = 0; c < NV; c++) mtbdVectorStoreN(out + c * MTBD_REALS_PER_VEC, o[c], mtbdVectorLanes(d, c));
}

template<int NV>
static inline void mtbdMultiplyVector(const double* matrixT, const double* in, double* out, int d) {
    MtbdVector s[NV];
    for (int c = 0; c < NV; c++) s[c] = MTBD_VEC_SETZERO();
    for (int l = 0; l < d; l++) {
        const MtbdVector b = MTBD_VEC_SPLAT(in[l]);
        for (int c = 0; c < NV; c++) s[c] = MTBD_VEC_MADD(mtbdVectorLoadN(matrixT + (size_t) l * d + c * MTBD_REALS_PER_VEC, mtbdVectorLanes(d, c)), b, s[c]);
    }
    for (int c = 0; c < NV; c++) mtbdVectorStoreN(out + c * MTBD_REALS_PER_VEC, s[c], mtbdVectorLanes(d, c));
}

template<int NV>
static inline void mtbdMultiplyTransposedVector(const double* matrix, const double* in, double* out, int d) {
    MtbdVector o[NV];
    for (int c = 0; c < NV; c++) o[c] = MTBD_VEC_SETZERO();
    for (int i = 0; i < d; i++) {
        const double ui = in[i];
        if (ui == 0.0) continue;
        const MtbdVector u = MTBD_VEC_SPLAT(ui);
        for (int c = 0; c < NV; c++) o[c] = MTBD_VEC_MADD(mtbdVectorLoadN(matrix + (size_t) i * d + c * MTBD_REALS_PER_VEC, mtbdVectorLanes(d, c)), u, o[c]);
    }
    for (int c = 0; c < NV; c++) mtbdVectorStoreN(out + c * MTBD_REALS_PER_VEC, o[c], mtbdVectorLanes(d, c));
}

template<int NV>
static inline void mtbdAddRankOnes(double* acc, size_t stride, const MtbdRankOneTerm* terms, int count, int d) {
    enum { KEEP = NV * MTBD_REALS_PER_VEC <= 16 };
    MtbdVector a[KEEP ? 16 * NV : 1];
    if (KEEP) {
        for (int i = 0; i < d; i++) {
            for (int c = 0; c < NV; c++) a[i * NV + c] = mtbdVectorLoadN(acc + (size_t) i * stride + c * MTBD_REALS_PER_VEC, mtbdVectorLanes(d, c));
        }
    }
    for (int t = 0; t < count; t++) {
        const double* in = terms[t].y;
        const double weight = terms[t].weight;
        MtbdVector r[NV];
        for (int c = 0; c < NV; c++) r[c] = mtbdVectorLoadN(terms[t].right + c * MTBD_REALS_PER_VEC, mtbdVectorLanes(d, c));
        for (int i = 0; i < d; i++) {
            const double ui = weight * in[i];
            if (ui == 0.0) continue;
            const MtbdVector u = MTBD_VEC_SPLAT(ui);
            if (KEEP) {
                for (int c = 0; c < NV; c++) a[i * NV + c] = MTBD_VEC_MADD(u, r[c], a[i * NV + c]);
            } else {
                double* row = acc + (size_t) i * stride;
                for (int c = 0; c < NV - 1; c++) {
                    const int o = c * MTBD_REALS_PER_VEC;
                    MTBD_VEC_STOREU(row + o, MTBD_VEC_MADD(u, r[c], MTBD_VEC_LOADU(row + o)));
                }
                const int tail = mtbdVectorLanes(d, NV - 1);
                const int o = (NV - 1) * MTBD_REALS_PER_VEC;
                mtbdVectorStoreN(row + o, MTBD_VEC_MADD(u, r[NV - 1], mtbdVectorLoadN(row + o, tail)), tail);
            }
        }
    }
    if (KEEP) {
        for (int i = 0; i < d; i++) {
            for (int c = 0; c < NV; c++) mtbdVectorStoreN(acc + (size_t) i * stride + c * MTBD_REALS_PER_VEC, a[i * NV + c], mtbdVectorLanes(d, c));
        }
    }
}

#define MTBD_VEC_DISPATCH(D, CALL)                            \
    switch (mtbdVectorCount(D)) {                             \
        case 1: { const int NV = 1; CALL; return; }           \
        case 2: { const int NV = 2; CALL; return; }           \
        case 3: { const int NV = 3; CALL; return; }           \
        case 4: { const int NV = 4; CALL; return; }           \
        case 5: { const int NV = 5; CALL; return; }           \
        case 6: { const int NV = 6; CALL; return; }           \
        case 7: { const int NV = 7; CALL; return; }           \
        case 8: { const int NV = 8; CALL; return; }           \
        default: break;                                       \
    }
#endif

inline void mtbdRead(const double* const* cols, const double* weights, int count, const double* BEAGLE_RESTRICT in,
                     double* BEAGLE_RESTRICT out, int d) {
#if defined(BEAGLE_MTBD_VECTORS)
    if (d >= 3) {
        MTBD_VEC_DISPATCH(d, (mtbdRead<NV>(cols, weights, count, in, out, d)))
    }
#endif
    double stack[64];
    std::vector<double> heap;
    double* BEAGLE_RESTRICT s = stack;
    if (d > 64) { heap.resize((size_t) d); s = &heap[0]; }
    for (int i = 0; i < d; i++) out[i] = 0.0;
    for (int m = 0; m < count; m++) {
        const double* t = cols[m];
        for (int i = 0; i < d; i++) s[i] = 0.0;
        for (int l = 0; l < d; l++) {
            const double* BEAGLE_RESTRICT c = t + (size_t) l * d;
            const double b = in[l];
            for (int i = 0; i < d; i++) s[i] += c[i] * b;
        }
        const double w = weights[m];
        for (int i = 0; i < d; i++) out[i] += w * s[i];
    }
}

inline void mtbdReadTransposed(const double* const* rows, const double* weights, int count, const double* BEAGLE_RESTRICT in,
                               double* BEAGLE_RESTRICT out, int d) {
#if defined(BEAGLE_MTBD_VECTORS)
    if (d >= 3) {
        MTBD_VEC_DISPATCH(d, (mtbdReadTransposed<NV>(rows, weights, count, in, out, d)))
    }
#endif
    for (int l = 0; l < d; l++) out[l] = 0.0;
    for (int m = 0; m < count; m++) {
        const double* t = rows[m];
        const double w = weights[m];
        for (int i = 0; i < d; i++) {
            const double u = w * in[i];
            if (u == 0.0) continue;
            const double* BEAGLE_RESTRICT r = t + (size_t) i * d;
            for (int l = 0; l < d; l++) out[l] += r[l] * u;
        }
    }
}

inline void mtbdMultiplyVector(const double* t, const double* BEAGLE_RESTRICT in, double* BEAGLE_RESTRICT out, int d) {
#if defined(BEAGLE_MTBD_VECTORS)
    if (d >= 3) {
        MTBD_VEC_DISPATCH(d, (mtbdMultiplyVector<NV>(t, in, out, d)))
    }
#endif
    for (int i = 0; i < d; i++) out[i] = 0.0;
    for (int l = 0; l < d; l++) {
        const double* BEAGLE_RESTRICT c = t + (size_t) l * d;
        const double b = in[l];
        for (int i = 0; i < d; i++) out[i] += c[i] * b;
    }
}

inline void mtbdMultiplyTransposedVector(const double* t, const double* BEAGLE_RESTRICT in, double* BEAGLE_RESTRICT out, int d) {
#if defined(BEAGLE_MTBD_VECTORS)
    if (d >= 3) {
        MTBD_VEC_DISPATCH(d, (mtbdMultiplyTransposedVector<NV>(t, in, out, d)))
    }
#endif
    for (int l = 0; l < d; l++) out[l] = 0.0;
    for (int i = 0; i < d; i++) {
        const double u = in[i];
        if (u == 0.0) continue;
        const double* BEAGLE_RESTRICT r = t + (size_t) i * d;
        for (int l = 0; l < d; l++) out[l] += r[l] * u;
    }
}

inline void mtbdAddRankOnes(double* acc, size_t stride, const MtbdRankOneTerm* terms, int count, int d) {
#if defined(BEAGLE_MTBD_VECTORS)
    if (d >= 3) {
        MTBD_VEC_DISPATCH(d, (mtbdAddRankOnes<NV>(acc, stride, terms, count, d)))
    }
#endif
    for (int t = 0; t < count; t++) {
        const double* in = terms[t].y;
        const double* BEAGLE_RESTRICT right = terms[t].right;
        const double weight = terms[t].weight;
        for (int i = 0; i < d; i++) {
            const double u = weight * in[i];
            if (u == 0.0) continue;
            double* BEAGLE_RESTRICT row = acc + (size_t) i * stride;
            for (int l = 0; l < d; l++) row[l] += u * right[l];
        }
    }
}

inline void mtbdMultiply(const double* a, const double* b, double* BEAGLE_RESTRICT out, int d) {
#if defined(BEAGLE_MTBD_VECTORS)
    if (d >= 3) {
        MTBD_VEC_DISPATCH(d, (mtbdMultiply<NV>(a, b, out, d)))
    }
#endif
    for (int i = 0; i < d; i++) {
        double* BEAGLE_RESTRICT o = out + (size_t) i * d;
        const double* ar = a + (size_t) i * d;
        for (int j = 0; j < d; j++) o[j] = 0.0;
        for (int k = 0; k < d; k++) {
            const double aik = ar[k];
            if (aik == 0.0) continue;
            const double* BEAGLE_RESTRICT br = b + (size_t) k * d;
            for (int j = 0; j < d; j++) o[j] += aik * br[j];
        }
    }
}

inline void mtbdMultiplyNoSkip(const double* a, const double* b, double* BEAGLE_RESTRICT out, int d) {
#if defined(BEAGLE_MTBD_VECTORS)
    MTBD_VEC_DISPATCH(d, (mtbdMultiplyNoSkip<NV>(a, b, out, d)))
#endif
    for (int i = 0; i < d; i++) {
        double* BEAGLE_RESTRICT o = out + (size_t) i * d;
        const double* ar = a + (size_t) i * d;
        for (int j = 0; j < d; j++) o[j] = 0.0;
        for (int k = 0; k < d; k++) {
            const double aik = ar[k];
            const double* BEAGLE_RESTRICT br = b + (size_t) k * d;
            for (int j = 0; j < d; j++) o[j] += aik * br[j];
        }
    }
}

inline void mtbdMultiplyTransposedFirst(const double* a, const double* b, double* BEAGLE_RESTRICT out, int d) {
#if defined(BEAGLE_MTBD_VECTORS)
    if (d >= 3) {
        MTBD_VEC_DISPATCH(d, (mtbdMultiplyTransposedFirst<NV>(a, b, out, d)))
    }
#endif
    const int dd = d * d;
    for (int k = 0; k < dd; k++) out[k] = 0.0;
    for (int k = 0; k < d; k++) {
        const double* ar = a + (size_t) k * d;
        const double* BEAGLE_RESTRICT br = b + (size_t) k * d;
        for (int i = 0; i < d; i++) {
            const double aki = ar[i];
            if (aki == 0.0) continue;
            double* BEAGLE_RESTRICT o = out + (size_t) i * d;
            for (int j = 0; j < d; j++) o[j] += aki * br[j];
        }
    }
}

inline void mtbdMultiplyTransposedLeft(const double* a, const double* b, double* BEAGLE_RESTRICT out, int d) {
#if defined(BEAGLE_MTBD_VECTORS)
    if (d >= 3) {
        MTBD_VEC_DISPATCH(d, (mtbdMultiplyTransposedLeft<NV>(a, b, out, d)))
    }
#endif
    if (d < 3) {
        for (int i = 0; i < d; i++) {
            const int arow = i * d;
            for (int j = 0; j < d; j++) {
                const int brow = j * d;
                double sum = 0.0;
                for (int k = 0; k < d; k++) sum += a[arow + k] * b[brow + k];
                out[arow + j] = sum;
            }
        }
        return;
    }
    double stack[16 * 16];
    std::vector<double> heap;
    double* BEAGLE_RESTRICT bt = stack;
    if (d > 16) { heap.resize((size_t) d * d); bt = &heap[0]; }
    for (int k = 0; k < d; k++) {
        for (int j = 0; j < d; j++) bt[(size_t) k * d + j] = b[(size_t) j * d + k];
    }
    for (int i = 0; i < d; i++) {
        double* BEAGLE_RESTRICT o = out + (size_t) i * d;
        const double* ar = a + (size_t) i * d;
        for (int j = 0; j < d; j++) o[j] = 0.0;
        for (int k = 0; k < d; k++) {
            const double aik = ar[k];
            const double* BEAGLE_RESTRICT c = bt + (size_t) k * d;
            for (int j = 0; j < d; j++) o[j] += aik * c[j];
        }
    }
}

inline void mtbdCalcDerivative(const MtbdKernelRates& p, int epoch, const double* BEAGLE_RESTRICT e, double* BEAGLE_RESTRICT out) {
#if defined(BEAGLE_MTBD_VECTORS)
    MTBD_VEC_DISPATCH(p.d, (mtbdCalcDerivative<NV>(p, epoch, e, out)))
#endif
    const int d = p.d;
    const int ld = p.ld;
    const double* BEAGLE_RESTRICT death = &p.death[(size_t) epoch * ld];
    const double* BEAGLE_RESTRICT total = &p.total[(size_t) epoch * ld];
    const double* BEAGLE_RESTRICT birth = &p.birth[(size_t) epoch * ld];
    for (int a = 0; a < d; a++) out[a] = death[a] - total[a] * e[a] + birth[a] * e[a] * e[a];
    const double* mT = &p.mT[(size_t) epoch * d * ld];
    if (p.cladogenetic) {
        const double* cT = &p.cT[(size_t) epoch * d * ld];
        for (int b = 0; b < d; b++) {
            const double eb = e[b];
            const double* BEAGLE_RESTRICT mb = mT + (size_t) b * ld;
            const double* BEAGLE_RESTRICT cb = cT + (size_t) b * ld;
            for (int a = 0; a < d; a++) out[a] += mb[a] * eb + cb[a] * e[a] * eb;
        }
    } else {
        for (int b = 0; b < d; b++) {
            const double eb = e[b];
            const double* BEAGLE_RESTRICT mb = mT + (size_t) b * ld;
            for (int a = 0; a < d; a++) out[a] += mb[a] * eb;
        }
    }
}

inline void mtbdIntegrate(const MtbdKernelRates& p, const int* stepEpoch, const double* stepH, const unsigned char* skip,
                          int G, double* e) {
#if defined(BEAGLE_MTBD_VECTORS)
    MTBD_VEC_DISPATCH(p.d, (mtbdIntegrate<NV>(p, stepEpoch, stepH, skip, G, e)))
#endif
    const int d = p.d;
    std::vector<double> work((size_t) 6 * d);
    double* BEAGLE_RESTRICT state = &work[0];
    double* BEAGLE_RESTRICT k1 = state + d;
    double* BEAGLE_RESTRICT k2 = k1 + d;
    double* BEAGLE_RESTRICT k3 = k2 + d;
    double* BEAGLE_RESTRICT k4 = k3 + d;
    double* BEAGLE_RESTRICT tmp = k4 + d;
    for (int i = 0; i < d; i++) state[i] = e[i];
    for (int n = 0; n < G; n++) {
        if (!skip[n]) {
            const double h = stepH[n];
            const int epoch = stepEpoch[n];
            const double half = 0.5 * h;
            const double sixth = h / 6.0;
            mtbdCalcDerivative(p, epoch, state, k1);
            for (int i = 0; i < d; i++) tmp[i] = state[i] + half * k1[i];
            mtbdCalcDerivative(p, epoch, tmp, k2);
            for (int i = 0; i < d; i++) tmp[i] = state[i] + half * k2[i];
            mtbdCalcDerivative(p, epoch, tmp, k3);
            for (int i = 0; i < d; i++) tmp[i] = state[i] + h * k3[i];
            mtbdCalcDerivative(p, epoch, tmp, k4);
            for (int i = 0; i < d; i++) state[i] += sixth * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
        double* BEAGLE_RESTRICT to = e + (size_t) (n + 1) * d;
        for (int i = 0; i < d; i++) to[i] = state[i];
    }
}

inline void mtbdCalcShift(const MtbdKernelRates& p, int epoch, const double* BEAGLE_RESTRICT e, double* BEAGLE_RESTRICT out) {
#if defined(BEAGLE_MTBD_VECTORS)
    MTBD_VEC_DISPATCH(p.d, (mtbdCalcShift<NV>(p, epoch, e, out)))
#endif
    const int d = p.d;
    const int ld = p.ld;
    const double* v = &p.v[(size_t) epoch * d * ld];
    for (int m = 0; m < d; m++) out[m] = 0.0;
    for (int k = 0; k < d; k++) {
        const double ek = e[k];
        const double* BEAGLE_RESTRICT vk = v + (size_t) k * ld;
        for (int m = 0; m < d; m++) out[m] += ek * vk[m];
    }
}

inline void mtbdMultiplyGeneratorTransposed(const MtbdKernelRates& p, int epoch, const double* BEAGLE_RESTRICT e, const double* BEAGLE_RESTRICT s,
                                            const double* BEAGLE_RESTRICT u, double* BEAGLE_RESTRICT out) {
#if defined(BEAGLE_MTBD_VECTORS)
    MTBD_VEC_DISPATCH(p.d, (mtbdMultiplyGeneratorTransposed<NV>(p, epoch, e, s, u, out)))
#endif
    const int d = p.d;
    const int ld = p.ld;
    const double* a0 = &p.a0[(size_t) epoch * d * ld];
    for (int i = 0; i < d; i++) out[i] = 0.0;
    if (p.cladogenetic) {
        const double* r = &p.r[(size_t) epoch * d * ld];
        for (int j = 0; j < d; j++) {
            const double uj = u[j];
            if (uj == 0.0) continue;
            const double* BEAGLE_RESTRICT row = a0 + (size_t) j * ld;
            const double* BEAGLE_RESTRICT rj = r + (size_t) j * ld;
            const double ej = e[j];
            const double entry = (row[j] + ej * rj[j]) + s[j];
            const double keep = out[j];
            for (int i = 0; i < d; i++) out[i] += (row[i] + ej * rj[i]) * uj;
            out[j] = keep + entry * uj;
        }
    } else {
        for (int j = 0; j < d; j++) {
            const double uj = u[j];
            if (uj == 0.0) continue;
            const double* BEAGLE_RESTRICT row = a0 + (size_t) j * ld;
            for (int i = 0; i < d; i++) out[i] += row[i] * uj;
        }
        const double* BEAGLE_RESTRICT birth = &p.birth[(size_t) epoch * ld];
        for (int i = 0; i < d; i++) out[i] += 2.0 * birth[i] * e[i] * u[i];
    }
}

inline void mtbdInterpolateHermite(const double* BEAGLE_RESTRICT low, const double* BEAGLE_RESTRICT high, const double* BEAGLE_RESTRICT sl,
                                   const double* BEAGLE_RESTRICT sh, double w00, double w01, double w10, double w11, double step,
                                   double* BEAGLE_RESTRICT out, int d) {
#if defined(BEAGLE_MTBD_VECTORS)
    MTBD_VEC_DISPATCH(d, (mtbdInterpolateHermite<NV>(low, high, sl, sh, w00, w01, w10, w11, step, out, d)))
#endif
    for (int t = 0; t < d; t++) out[t] = w00 * low[t] + w01 * high[t] + step * (w10 * sl[t] + w11 * sh[t]);
}

inline void mtbdIntegrateCostate(const MtbdKernelRates& p, const MtbdCostateArguments& w, int upper, int lower) {
#if defined(BEAGLE_MTBD_VECTORS)
    MTBD_VEC_DISPATCH(p.d, (mtbdIntegrateCostate<NV>(p, w, upper, lower)))
#endif
    const int d = w.d;
    std::vector<double> work((size_t) 4 * d);
    double* BEAGLE_RESTRICT k1 = &work[0];
    double* BEAGLE_RESTRICT k2 = k1 + d;
    double* BEAGLE_RESTRICT k3 = k2 + d;
    double* BEAGLE_RESTRICT k4 = k3 + d;
    double* BEAGLE_RESTRICT state = w.state;
    const bool shifts = w.stageShift != NULL;
    for (int n = upper; n > lower; n--) {
        if (w.pointActive) {
            double* BEAGLE_RESTRICT at = w.point + (size_t) n * d;
            if (w.rowNonzero[n]) {
                const double* BEAGLE_RESTRICT t0 = w.rowTransposed + (size_t) n * d;
                for (int j = 0; j < d; j++) at[j] += t0[j];
            }
            const int b = w.boundaryRow[n];
            if (b >= 0 && w.rowNonzero[b]) {
                const double* BEAGLE_RESTRICT t1 = w.rowTransposed + (size_t) b * d;
                for (int j = 0; j < d; j++) at[j] += t1[j];
            }
            for (int j = 0; j < d; j++) state[j] += at[j];
        }
        const size_t step = (size_t) n - 1;
        if (w.stepSkip[step]) continue;
        const double h = w.stepH[step];
        const int epoch = w.stepEpoch[step];
        const double* e = w.stageE + step * 3 * d;
        const double* s = shifts ? w.stageShift + step * 3 * d : e;
        double* BEAGLE_RESTRICT y = w.stepY + step * 4 * d;
        const double half = 0.5 * h;
        const double sixth = h / 6.0;
        for (int i = 0; i < d; i++) y[i] = state[i];
        mtbdMultiplyGeneratorTransposed(p, epoch, e, s, state, k1);
        double* BEAGLE_RESTRICT y1 = y + d;
        for (int i = 0; i < d; i++) y1[i] = state[i] + half * k1[i];
        mtbdMultiplyGeneratorTransposed(p, epoch, e + d, s + d, y1, k2);
        double* BEAGLE_RESTRICT y2 = y + 2 * d;
        for (int i = 0; i < d; i++) y2[i] = state[i] + half * k2[i];
        mtbdMultiplyGeneratorTransposed(p, epoch, e + d, s + d, y2, k3);
        double* BEAGLE_RESTRICT y3 = y + 3 * d;
        for (int i = 0; i < d; i++) y3[i] = state[i] + h * k3[i];
        mtbdMultiplyGeneratorTransposed(p, epoch, e + 2 * d, s + 2 * d, y3, k4);
        for (int i = 0; i < d; i++) state[i] += sixth * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
    }
}

inline void mtbdAddTypeTerms(int a, const double* BEAGLE_RESTRICT e, const double* y, double weight, double* BEAGLE_RESTRICT x, int d,
                             int ld, bool clado) {
#if defined(BEAGLE_MTBD_VECTORS)
    MTBD_VEC_DISPATCH(d, (mtbdAddTypeTerms<NV>(a, e, y, weight, x, d, ld, clado)))
#endif
    const double w = weight * y[a];
    if (w == 0.0) return;
    const double ea = e[a];
    x[0] += w * (ea * ea - ea);
    x[1] += w * (1.0 - ea);
    x[2] -= w * ea;
    double* BEAGLE_RESTRICT m = x + 3;
    if (clado) {
        double* BEAGLE_RESTRICT c = x + 3 + ld;
        const double wea = w * ea;
        for (int b = 0; b < d; b++) {
            m[b] += w * (e[b] - ea);
            c[b] += wea * (e[b] - 1.0);
        }
    } else {
        for (int b = 0; b < d; b++) m[b] += w * (e[b] - ea);
    }
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::prepareMtbdThreads() {
#if defined(_OPENMP)
    kMtbdThreadCount = kBastaNumThreads > 1 ? kBastaNumThreads : 1;
#else
    kMtbdThreadCount = 1;
#endif
    const int d = kStateCount;
    const size_t dd = (size_t) d * d;
    const size_t n = (size_t) (d > 0 ? d : 0);
    while ((int) gMtbdThreadData.size() < kMtbdThreadCount) {
        gMtbdThreadData.emplace_back();
        MtbdThreadData& t = gMtbdThreadData.back();
        t.magnusAlpha1.assign(dd, 0.0);
        t.magnusAlpha2.assign(dd, 0.0);
        t.magnusAlpha3.assign(dd, 0.0);
        t.magnusC1.assign(dd, 0.0);
        t.magnusP.assign(dd, 0.0);
        t.magnusQ.assign(dd, 0.0);
        t.magnusR.assign(dd, 0.0);
        t.magnusT1.assign(dd, 0.0);
        t.magnusT2.assign(dd, 0.0);
        t.magnusYx.assign(dd, 0.0);
        t.adjointAlpha1.assign(dd, 0.0);
        t.adjointAlpha2.assign(dd, 0.0);
        t.adjointAlpha3.assign(dd, 0.0);
        t.adjointC1.assign(dd, 0.0);
        t.adjointP.assign(dd, 0.0);
        t.adjointQ.assign(dd, 0.0);
        t.adjointR.assign(dd, 0.0);
        t.adjointT1.assign(dd, 0.0);
        t.adjointT2.assign(dd, 0.0);
        t.alpha1Bar.assign(dd, 0.0);
        t.alpha2Bar.assign(dd, 0.0);
        t.alpha3Bar.assign(dd, 0.0);
        t.c1Bar.assign(dd, 0.0);
        t.pBar.assign(dd, 0.0);
        t.qBar.assign(dd, 0.0);
        t.rBar.assign(dd, 0.0);
        t.adjointYx.assign(dd, 0.0);
        t.adjointU.assign(dd, 0.0);
        t.cellSimilar.assign(dd, 0.0);
        t.cellNegated.assign(dd, 0.0);
        t.cellV.assign(dd, 0.0);
        t.cellVInverse.assign(dd, 0.0);
        t.cellValues.assign((size_t) 2 * d, 0.0);
        t.cellIexp.assign(dd, 0.0);
        t.cellScaled.assign(dd, 0.0);
        t.cellTerm.assign(dd, 0.0);
        t.cellProduct.assign(dd, 0.0);
        t.frechetBlock.assign(4 * dd, 0.0);
        t.frechetBlockResult.assign(4 * dd, 0.0);
        t.frechetScaled.assign(4 * dd, 0.0);
        t.frechetTerm.assign(4 * dd, 0.0);
        t.frechetProduct.assign(4 * dd, 0.0);
        t.frechetResult.assign(dd, 0.0);
        t.tableT1.assign(dd, 0.0);
        t.tableT2.assign(dd, 0.0);
        t.tableT3.assign(dd, 0.0);
        t.tableT4.assign(dd, 0.0);
        t.tableSlope.assign(dd, 0.0);
        t.passTarget.assign(n, 0.0);
        t.passE.assign(n, 0.0);
        t.passUnscaled.assign(n, 0.0);
        t.passLifted.assign(n, 0.0);
        t.passTipSource.assign(n, 0.0);
        t.passSeed.assign(n, 0.0);
        t.passX.assign(n, 0.0);
        t.passY.assign(n, 0.0);
        t.sinkPointDiagonal.assign((size_t) d, 0.0);
        t.sinkRowTimesR.assign((size_t) d, 0.0);
        t.sinkShift.assign((size_t) d, 0.0);
        t.matrix.assign((size_t) 2 * d * d, 0.0);
    }
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::getMtbdThreadNumber() {
#if defined(_OPENMP)
    return omp_get_thread_num();
#else
    return 0;
#endif
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::getMtbdChunk(long long items) const {
    if (kMtbdArithmetic == BEAGLE_MTBD_ARITHMETIC_REFERENCE) return 1;
    const long long c = items / ((long long) (kMtbdThreadCount > 0 ? kMtbdThreadCount : 1) * 16);
    return c < 1 ? 1 : (c > 64 ? 64 : (int) c);
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::dropMtbdPasses() {
    kMtbdForwardValid = false;
    kMtbdLogLikelihoodValid = false;
    kMtbdReverseValid = false;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::dropMtbdTable() {
    kMtbdTableValid = false;
    kMtbdProductsValid = false;
    kMtbdNeededNodes = -1;
    kMtbdNeededBlocks = -1;
    dropMtbdPasses();
    resetMtbdRows();
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::readMtbdRates(const MtbdRateBuffers* rates, MtbdRateRead* out) {
    if (rates == NULL || rates->epochCount < 1 || (rates->cladogenetic != 0 && rates->cladogenetic != 1)) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    const int d = kStateCount;
    const int stride = kTransPaddedStateCount;
    const int epochs = rates->epochCount;
    const bool clado = rates->cladogenetic == 1;
    const long long base = rates->rateFrequencyBase;
    if (base < 0 || base + 4LL * epochs + 1 > kEigenDecompCount) return BEAGLE_ERROR_OUT_OF_RANGE;
    if (rates->migrationMatrixBase < 0 || (long long) rates->migrationMatrixBase + epochs > kMatrixCount) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    if (clado && (rates->crossBirthMatrixBase < 0 || (long long) rates->crossBirthMatrixBase + epochs > kMatrixCount)) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    for (long long k = base; k <= base + 4LL * epochs; k++) {
        if (gStateFrequencies[k] == NULL) return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    const size_t perType = (size_t) epochs * d;
    out->typeCount = d;
    out->epochCount = epochs;
    out->cladogenetic = clado;
    out->birth.assign(perType, 0.0);
    out->death.assign(perType, 0.0);
    out->sampling.assign(perType, 0.0);
    out->removal.assign(perType, 0.0);
    out->rho.assign((size_t) d, 0.0);
    out->migration.assign(perType * d, 0.0);
    out->crossBirth.assign(perType * d, 0.0);
    out->changeTimes.clear();
    for (int e = 0; e < epochs; e++) {
        REALTYPE* const* f = gStateFrequencies + base + 4 * e;
        const REALTYPE* m = gTransitionMatrices[rates->migrationMatrixBase + e];
        const REALTYPE* c = clado ? gTransitionMatrices[rates->crossBirthMatrixBase + e] : NULL;
        for (int i = 0; i < d; i++) {
            out->birth[(size_t) e * d + i] = (double) f[0][i];
            out->death[(size_t) e * d + i] = (double) f[1][i];
            out->sampling[(size_t) e * d + i] = (double) f[2][i];
            out->removal[(size_t) e * d + i] = (double) f[3][i];
            for (int j = 0; j < d; j++) {
                if (i == j) continue;
                out->migration[((size_t) e * d + i) * d + j] = (double) m[i * stride + j];
                if (clado) out->crossBirth[((size_t) e * d + i) * d + j] = (double) c[i * stride + j];
            }
        }
    }
    for (int i = 0; i < d; i++) out->rho[i] = (double) gStateFrequencies[base + 4LL * epochs][i];
    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::checkMtbdRates(const MtbdRateBuffers* rates) {
    const int rc = readMtbdRates(rates, &gMtbdRateScratch);
    if (rc != BEAGLE_SUCCESS) return rc;
    const MtbdRateRead& read = gMtbdRateScratch;
    const bool same = read.typeCount == kStateCount && read.epochCount == kMtbdEpochCount
                      && read.cladogenetic == kMtbdCladogenetic && mtbdSameBits(read.birth, gMtbdBirth)
                      && mtbdSameBits(read.death, gMtbdDeath) && mtbdSameBits(read.sampling, gMtbdSampling)
                      && mtbdSameBits(read.removal, gMtbdRemoval) && mtbdSameBits(read.rho, gMtbdRho)
                      && mtbdSameBits(read.migration, gMtbdMigration)
                      && mtbdSameBits(read.crossBirth, gMtbdCrossBirth);
    return same ? (int) BEAGLE_SUCCESS : (int) BEAGLE_ERROR_OUT_OF_RANGE;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::writeMtbdMatrix(long long index, const double* in) {
    const int d = kStateCount;
    const int stride = kTransPaddedStateCount;
    REALTYPE* slot = gTransitionMatrices[index];
    for (int i = 0; i < d; i++) {
        for (int j = 0; j < d; j++) slot[i * stride + j] = (REALTYPE) in[i * d + j];
        for (int j = d; j < stride; j++) slot[i * stride + j] = (REALTYPE) 0.0;
    }
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::readMtbdMatrix(long long index, double* out) {
    const int d = kStateCount;
    const int stride = kTransPaddedStateCount;
    const REALTYPE* slot = gTransitionMatrices[index];
    for (int i = 0; i < d; i++) {
        for (int j = 0; j < d; j++) out[i * d + j] = (double) slot[i * stride + j];
    }
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::prepareMtbdOperations(const int* operations, int count, const double* opAges,
                                                             std::vector<MtbdOperationRecord>& passOps,
                                                             std::vector<double>& allowedRows) {
    if (count < 0 || (count > 0 && (operations == NULL || opAges == NULL))) return BEAGLE_ERROR_OUT_OF_RANGE;
    if (count > kMtbdOperationCapacity) return BEAGLE_ERROR_OUT_OF_MEMORY;
    const int d = kStateCount;
    const int numOps = BEAGLE_MTBD_OP_COUNT;
    passOps.assign((size_t) count, MtbdOperationRecord());
    allowedRows.assign((size_t) count * d, 0.0);
    for (int k = 0; k < count; k++) {
        const int destinationPartials = operations[k * numOps];
        const int child1Partials = operations[k * numOps + 1];
        const int child2Partials = operations[k * numOps + 2];
        const int accumulation1Partials = operations[k * numOps + 3];
        const int accumulation2Partials = operations[k * numOps + 4];
        const int nodeKind = operations[k * numOps + 5];
        const int tipType = operations[k * numOps + 6];
        const int tipRowPartials = operations[k * numOps + 7];
        const int destinationScaleWrite = operations[k * numOps + 8];
        const int epoch = operations[k * numOps + 9];
        const int nodeNumber = operations[k * numOps + 10];
        MtbdOperationRecord& p = passOps[k];
        if (destinationPartials < 0 || destinationPartials >= kBufferCount || gPartials[destinationPartials] == NULL
            || nodeNumber < 0 || nodeKind < BEAGLE_MTBD_NODE_TIP || nodeKind > BEAGLE_MTBD_NODE_TIP_PRESENT) {
            return BEAGLE_ERROR_OUT_OF_RANGE;
        }
        const int children[2] = {child1Partials, child2Partials};
        const int tops[2] = {accumulation1Partials, accumulation2Partials};
        for (int c = 0; c < 2; c++) {
            if (children[c] != BEAGLE_OP_NONE && (children[c] < 0 || children[c] >= kBufferCount)) {
                return BEAGLE_ERROR_OUT_OF_RANGE;
            }
            if (tops[c] != BEAGLE_OP_NONE && (tops[c] < 0 || tops[c] >= kBufferCount || gPartials[tops[c]] == NULL)) {
                return BEAGLE_ERROR_OUT_OF_RANGE;
            }
            p.child[c] = children[c] == BEAGLE_OP_NONE ? -1 : children[c];
            p.childAge[c] = opAges[(size_t) BEAGLE_MTBD_OP_AGE_COUNT * k + 1 + c];
        }
        if (destinationScaleWrite != BEAGLE_OP_NONE
            && (destinationScaleWrite < 0 || destinationScaleWrite >= kScaleBufferCount)) {
            return BEAGLE_ERROR_OUT_OF_RANGE;
        }
        p.kind = nodeKind;
        p.node = destinationPartials;
        p.number = nodeNumber;
        p.epoch = epoch;
        p.age = opAges[(size_t) BEAGLE_MTBD_OP_AGE_COUNT * k];
        p.type = -1;
        p.allowed = NULL;
        if (nodeKind != BEAGLE_MTBD_NODE_BIRTH) {
            if (tipRowPartials != BEAGLE_OP_NONE) {
                if (tipRowPartials < 0 || tipRowPartials >= kBufferCount || gPartials[tipRowPartials] == NULL) {
                    return BEAGLE_ERROR_OUT_OF_RANGE;
                }
                double* row = &allowedRows[(size_t) k * d];
                for (int i = 0; i < d; i++) row[i] = (double) gPartials[tipRowPartials][i];
                p.allowed = row;
            } else {
                if (tipType < 0 || tipType >= d) return BEAGLE_ERROR_OUT_OF_RANGE;
                p.type = tipType;
            }
        }
    }
    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::prepareMtbdTrees(const int* operations, int opCount, const int* trees,
                                                        int treeCount, const double* treeAges) {
    if (treeCount < 1 || trees == NULL || treeAges == NULL || (int) gMtbdOperations.size() != opCount) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    const int d = kStateCount;
    const int numOps = BEAGLE_MTBD_OP_COUNT;
    const int numTreeOps = BEAGLE_MTBD_TREE_OP_COUNT;
    gMtbdTrees.assign((size_t) treeCount, MtbdTreeRecord());
    gMtbdRootPriors.assign((size_t) treeCount * d, 0.0);
    for (int t = 0; t < treeCount; t++) {
        const int rootPartials = trees[t * numTreeOps];
        const int stemAccumulationPartials = trees[t * numTreeOps + 1];
        const int topTerm = trees[t * numTreeOps + 2];
        const int rootFrequenciesIndex = trees[t * numTreeOps + 3];
        const int leafCount = trees[t * numTreeOps + 4];
        const int sampledAncestorCount = trees[t * numTreeOps + 5];
        const int firstOperation = trees[t * numTreeOps + 6];
        const int operationCount = trees[t * numTreeOps + 7];
        const int nodeCount = trees[t * numTreeOps + 8];
        const bool stem = stemAccumulationPartials != BEAGLE_OP_NONE;
        if ((topTerm != BEAGLE_MTBD_TOP_AUTO && topTerm != BEAGLE_MTBD_TOP_UNCONDITIONED)
            || (topTerm == BEAGLE_MTBD_TOP_UNCONDITIONED && !stem)
            || (stem && (stemAccumulationPartials < 0 || stemAccumulationPartials >= kBufferCount))
            || rootFrequenciesIndex < 0 || rootFrequenciesIndex >= kEigenDecompCount
            || gStateFrequencies[rootFrequenciesIndex] == NULL
            || firstOperation < 0 || operationCount < 1 || firstOperation > opCount - operationCount
            || nodeCount < 1 || leafCount < 0 || sampledAncestorCount < 0) {
            return BEAGLE_ERROR_OUT_OF_RANGE;
        }
        const int first = firstOperation;
        const int last = first + operationCount - 1;
        long long base = (long long) operations[first * numOps] - operations[first * numOps + 10];
        for (int k = first + 1; k <= last; k++) {
            const long long at = (long long) operations[k * numOps] - operations[k * numOps + 10];
            if (at < base) base = at;
        }
        bool upper = false;
        for (int k = first; k <= last; k++) {
            const int nodeNumber = operations[k * numOps + 10];
            const long long at = (long long) operations[k * numOps] - nodeNumber - base;
            if (nodeNumber >= nodeCount || (at != 0 && at != nodeCount)) return BEAGLE_ERROR_OUT_OF_RANGE;
            upper = upper || at != 0;
        }
        const long long span = upper ? 2LL * nodeCount : (long long) nodeCount;
        if (base < 0 || base + span > kBufferCount || operations[last * numOps] != rootPartials) {
            return BEAGLE_ERROR_OUT_OF_RANGE;
        }
        for (int k = first; k <= last; k++) {
            const MtbdOperationRecord& p = gMtbdOperations[k];
            for (int c = 0; c < 2; c++) {
                if (p.child[c] >= 0 && (p.child[c] < base || p.child[c] >= base + span)) {
                    return BEAGLE_ERROR_OUT_OF_RANGE;
                }
            }
        }
        const double originAge = stem ? treeAges[(size_t) BEAGLE_MTBD_TREE_AGE_COUNT * t + 1] : 0.0;
        if (stem && !(originAge > 0.0)) return BEAGLE_ERROR_OUT_OF_RANGE;
        double* prior = &gMtbdRootPriors[(size_t) t * d];
        for (int i = 0; i < d; i++) prior[i] = (double) gStateFrequencies[rootFrequenciesIndex][i];
        MtbdTreeRecord& tree = gMtbdTrees[t];
        tree.rootNode = rootPartials;
        tree.nodeBase = (int) base;
        tree.nodeCount = nodeCount;
        tree.rowSpan = (int) span;
        tree.leafCount = leafCount;
        tree.sampledAncestorCount = sampledAncestorCount;
        tree.firstOperation = first;
        tree.operationCount = operationCount;
        tree.rootAge = treeAges[(size_t) BEAGLE_MTBD_TREE_AGE_COUNT * t];
        tree.originAge = originAge;
        tree.rootPrior = prior;
        tree.survivalConditioned = topTerm == BEAGLE_MTBD_TOP_UNCONDITIONED ? 0 : 1;
    }
    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_TEMPLATE
bool BeagleCPUImpl<BEAGLE_CPU_GENERIC>::scheduleMtbdLevels(const MtbdOperationRecord* operations, int count, int rows,
                                                           std::vector<int>& maker, std::vector<unsigned char>& used,
                                                           int* level, int* levelCount) {
    maker.assign((size_t) (rows > 0 ? rows : 0), -1);
    used.assign((size_t) (rows > 0 ? rows : 0), 0);
    int top = -1;
    for (int k = 0; k < count; k++) {
        const MtbdOperationRecord& op = operations[k];
        if (op.node < 0 || op.node >= rows || maker[(size_t) op.node] >= 0) return false;
        int at = 0;
        for (int c = 0; c < 2; c++) {
            const int child = op.child[c];
            if (child < 0) continue;
            if (child >= rows || child == op.node || used[(size_t) child]) return false;
            used[(size_t) child] = 1;
            const int from = maker[(size_t) child];
            if (from >= 0 && level[from] + 1 > at) at = level[from] + 1;
        }
        level[k] = at;
        maker[(size_t) op.node] = k;
        if (at > top) top = at;
    }
    for (int k = 0; k < count; k++) {
        for (int c = 0; c < 2; c++) {
            const int child = operations[k].child[c];
            if (child >= 0 && maker[(size_t) child] > k) return false;
        }
    }
    *levelCount = top + 1;
    return true;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::getMtbdTreeSpan(const MtbdTreeRecord& tree) {
    return tree.rowSpan > 0 ? tree.rowSpan : tree.nodeCount;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::countMtbdChildren(int kind) {
    return kind == BEAGLE_MTBD_NODE_BIRTH ? 2 : (kind == BEAGLE_MTBD_NODE_SAMPLED_ANCESTOR ? 1 : 0);
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::copyMtbdForwardOutputs(const int* operations, int k) {
    const int d = kStateCount;
    const int numOps = BEAGLE_MTBD_OP_COUNT;
    const int destinationPartials = operations[k * numOps];
    const int child1Partials = operations[k * numOps + 1];
    const int child2Partials = operations[k * numOps + 2];
    const int accumulation1Partials = operations[k * numOps + 3];
    const int accumulation2Partials = operations[k * numOps + 4];
    const int destinationScaleWrite = operations[k * numOps + 8];
    const int row = destinationPartials;
    gMtbdLastRows[k] = row;
    const double* density = &gMtbdDensity[(size_t) row * d];
    beagleMemCpy(gPartials[row], density, d);
    const int children[2] = {child1Partials, child2Partials};
    const int tops[2] = {accumulation1Partials, accumulation2Partials};
    for (int c = 0; c < 2; c++) {
        if (children[c] == BEAGLE_OP_NONE || tops[c] == BEAGLE_OP_NONE) continue;
        const double* top = &gMtbdTop[(size_t) children[c] * d];
        beagleMemCpy(gPartials[tops[c]], top, d);
    }
    if (destinationScaleWrite != BEAGLE_OP_NONE) {
        gScaleBuffers[destinationScaleWrite][0] = (REALTYPE) gMtbdLogNorm[row];
    }
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::checkMtbdOperations(const int* operations, int operationCount) const {
    if (operationCount < 1 || operations == NULL || (size_t) operationCount != gMtbdLastRows.size()) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    const int numOps = BEAGLE_MTBD_OP_COUNT;
    for (int k = 0; k < operationCount; k++) {
        if (operations[k * numOps] != gMtbdLastRows[k]) return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::scheduleMtbdTasks(int count) {
    gMtbdTaskRoots.clear();
    gMtbdTaskStart.assign(1, 0);
    gMtbdTaskOps.clear();
    gMtbdTopOps.clear();
    if (!kMtbdLevelsValid) {
        for (int k = 0; k < count; k++) gMtbdTopOps.push_back(k);
        return;
    }
    gMtbdParentOp.assign((size_t) count, -1);
    for (int k = 0; k < count; k++) {
        for (int c = 0; c < 2; c++) {
            const int child = gMtbdOperations[k].child[c];
            if (child < 0) continue;
            const int m = gMtbdMaker[(size_t) child];
            if (m >= 0) gMtbdParentOp[m] = k;
        }
    }
    gMtbdSubtreeSize.assign((size_t) count, 1);
    for (int k = 0; k < count; k++) {
        if (gMtbdParentOp[k] >= 0) gMtbdSubtreeSize[gMtbdParentOp[k]] += gMtbdSubtreeSize[k];
    }
    int grain = count / (4 * (kMtbdThreadCount > 0 ? kMtbdThreadCount : 1));
    if (grain < 128) grain = 128;
    gMtbdTaskOf.assign((size_t) count, -1);
    for (int k = count - 1; k >= 0; k--) {
        const int p = gMtbdParentOp[k];
        if (gMtbdSubtreeSize[k] <= grain && (p < 0 || gMtbdSubtreeSize[p] > grain)) {
            gMtbdTaskOf[k] = k;
            gMtbdTaskRoots.push_back(k);
        } else if (p >= 0) {
            gMtbdTaskOf[k] = gMtbdTaskOf[p];
        }
    }
    const std::vector<int>& size = gMtbdSubtreeSize;
    std::sort(gMtbdTaskRoots.begin(), gMtbdTaskRoots.end(),
              [&size](int a, int b) { return size[a] != size[b] ? size[a] > size[b] : a < b; });
    const int tasks = (int) gMtbdTaskRoots.size();
    gMtbdScratchLevels.assign((size_t) count, -1);
    for (int i = 0; i < tasks; i++) gMtbdScratchLevels[gMtbdTaskRoots[i]] = i;
    gMtbdTaskStart.assign((size_t) tasks + 1, 0);
    for (int k = 0; k < count; k++) {
        if (gMtbdTaskOf[k] >= 0) {
            gMtbdTaskOf[k] = gMtbdScratchLevels[gMtbdTaskOf[k]];
            gMtbdTaskStart[(size_t) gMtbdTaskOf[k] + 1]++;
        } else {
            gMtbdTopOps.push_back(k);
        }
    }
    for (int i = 0; i < tasks; i++) gMtbdTaskStart[(size_t) i + 1] += gMtbdTaskStart[i];
    gMtbdTaskOps.assign((size_t) gMtbdTaskStart[tasks], 0);
    std::vector<int> fill(gMtbdTaskStart.begin(), gMtbdTaskStart.end() - 1);
    for (int k = 0; k < count; k++) {
        if (gMtbdTaskOf[k] >= 0) gMtbdTaskOps[(size_t) fill[(size_t) gMtbdTaskOf[k]]++] = k;
    }
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::scheduleMtbdPhases(const std::vector<int>& ops, bool downwards,
                                                           int minParallel) {
    const int n = (int) ops.size();
    if (!kMtbdLevelsValid) {
        gMtbdPhaseOrder = ops;
        gMtbdPhaseStart.assign(1, 0);
        gMtbdPhaseStart.push_back(n);
        gMtbdPhaseParallel.assign(1, 0);
        return;
    }
    gMtbdScratchLevels.resize((size_t) n);
    for (int i = 0; i < n; i++) gMtbdScratchLevels[i] = gMtbdOpLevel[ops[i]];
    gMtbdLevelStart.assign((size_t) kMtbdLevelCount + 1, 0);
    for (int k = 0; k < n; k++) gMtbdLevelStart[(size_t) gMtbdScratchLevels[k] + 1]++;
    for (int l = 0; l < kMtbdLevelCount; l++) gMtbdLevelStart[(size_t) l + 1] += gMtbdLevelStart[l];
    gMtbdPhaseOrder.assign((size_t) n, 0);
    std::vector<int> fill(gMtbdLevelStart.begin(), gMtbdLevelStart.end() - 1);
    for (int k = 0; k < n; k++) gMtbdPhaseOrder[(size_t) fill[(size_t) gMtbdScratchLevels[k]]++] = k;
    std::vector<int> runOrder;
    runOrder.reserve((size_t) n);
    gMtbdPhaseStart.assign(1, 0);
    gMtbdPhaseParallel.clear();
    bool open = false;
    for (int i = 0; i < kMtbdLevelCount; i++) {
        const int l = downwards ? kMtbdLevelCount - 1 - i : i;
        const int from = gMtbdLevelStart[l], to = gMtbdLevelStart[(size_t) l + 1];
        if (from == to) continue;
        const bool wide = to - from >= minParallel;
        if (wide || !open) {
            if (open || !gMtbdPhaseParallel.empty()) gMtbdPhaseStart.push_back((int) runOrder.size());
            gMtbdPhaseParallel.push_back(wide ? 1 : 0);
            open = !wide;
        }
        runOrder.insert(runOrder.end(), gMtbdPhaseOrder.begin() + from, gMtbdPhaseOrder.begin() + to);
        if (wide) open = false;
    }
    gMtbdPhaseStart.push_back((int) runOrder.size());
    if (gMtbdPhaseParallel.empty()) gMtbdPhaseStart.assign(1, 0);
    gMtbdPhaseOrder.swap(runOrder);
    for (int i = 0; i < n; i++) gMtbdPhaseOrder[i] = ops[gMtbdPhaseOrder[i]];
}

BEAGLE_CPU_TEMPLATE
bool BeagleCPUImpl<BEAGLE_CPU_GENERIC>::isMtbdTreeSetDisjoint() {
    gMtbdRowMark.assign((size_t) kMtbdRowCount, 0);
    for (size_t t = 0; t < gMtbdTrees.size(); t++) {
        const MtbdTreeRecord& tree = gMtbdTrees[t];
        for (int r = tree.nodeBase; r < tree.nodeBase + getMtbdTreeSpan(tree); r++) {
            if (r < 0 || r >= (int) gMtbdRowMark.size() || gMtbdRowMark[(size_t) r]) return false;
            gMtbdRowMark[(size_t) r] = 1;
        }
    }
    return true;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::addMtbdReverseRecord(MtbdThreadData& w, int item, int status,
                                                             const MtbdJournalMark& from) {
    MtbdReverseRecord record;
    record.item = item;
    record.from = from;
    record.status = status;
    record.to = getMtbdJournalMark(w.journal);
    w.records.push_back(record);
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::setMtbdFirstFailure(MtbdThreadData& w, int item, int status) {
    if (status != BEAGLE_SUCCESS && (w.firstFailure < 0 || item < w.firstFailure)) {
        w.firstFailure = item;
        w.failureStatus = status;
    }
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::bindMtbdSources() {
    return isMtbdSourcesBound() ? (int) BEAGLE_SUCCESS : bindMtbdExtinctionSources();
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::allocateMtbdBuffers(int extinctionPointCapacity, int tableNodeCapacity,
                                                            int operationCapacity, double cellRateTime,
                                                            double blockRateTime, int tableReadOrder,
                                                            int magnusOrder, const MtbdTableIndexPlan* plan) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleCPUImpl::allocateMtbdBuffers\n");
#endif

    if constexpr (!std::is_same_v<REALTYPE, double>) {
        return denseMatricesOnDemand() ? BEAGLE_ERROR_NO_IMPLEMENTATION : BEAGLE_ERROR_OUT_OF_RANGE;
    } else {
        if (denseMatricesOnDemand()) return BEAGLE_ERROR_NO_IMPLEMENTATION;
        if (!(kFlags & BEAGLE_FLAG_EIGEN_COMPLEX) || !(kFlags & BEAGLE_FLAG_SCALERS_LOG) || !DOUBLE_PRECISION) {
            return BEAGLE_ERROR_OUT_OF_RANGE;
        }
        if (!kAdjointBuffersAllocated) return BEAGLE_ERROR_GENERAL;
        if (plan == NULL || extinctionPointCapacity < 2 || tableNodeCapacity < 2 || operationCapacity < 0) {
            return BEAGLE_ERROR_OUT_OF_RANGE;
        }
        if (!(cellRateTime > 0.0) || !(blockRateTime >= cellRateTime) || (tableReadOrder != 3 && tableReadOrder != 5)
            || (magnusOrder != 4 && magnusOrder != 6)) {
            return BEAGLE_ERROR_OUT_OF_RANGE;
        }
        const int levels = (tableReadOrder == 5 ? 2 : 1) + 1;
        if (plan->levelCount != levels || (plan->diagonalSlope != 0 && plan->diagonalSlope != 1)) {
            return BEAGLE_ERROR_OUT_OF_RANGE;
        }
        const long long nodes = tableNodeCapacity;
        if (plan->eigenIndexBase < 0 || plan->eigenIndexBase + nodes > kEigenDecompCount) {
            return BEAGLE_ERROR_OUT_OF_RANGE;
        }
        const long long start[4] = {plan->propagatorMatrixBase, plan->forwardProductMatrixBase,
                                    plan->inverseProductMatrixBase, plan->generatorMatrixBase};
        const long long length[4] = {2 * nodes, levels * nodes, levels * nodes, 2 * nodes};
        for (int r = 0; r < 4; r++) {
            if (start[r] < 0 || start[r] + length[r] > kMatrixCount) return BEAGLE_ERROR_OUT_OF_RANGE;
            for (int s = 0; s < r; s++) {
                if (start[r] < start[s] + length[s] && start[s] < start[r] + length[r]) {
                    return BEAGLE_ERROR_OUT_OF_RANGE;
                }
            }
        }
        if (kStateCount < 1 || kBufferCount < 1) return BEAGLE_ERROR_OUT_OF_RANGE;
        gMtbdThreadData.clear();
        kMtbdPointCapacity = extinctionPointCapacity;
        kMtbdNodeCapacity = tableNodeCapacity;
        kMtbdOperationCapacity = operationCapacity;
        kMtbdCellRateTime = cellRateTime;
        kMtbdBlockRateTime = blockRateTime;
        kMtbdReadOrder = tableReadOrder;
        kMtbdMagnusOrder = magnusOrder;
        kMtbdDerivatives = tableReadOrder == 5 ? 2 : 1;
        kMtbdGaussPoints = magnusOrder == 4 ? 2 : 3;
        const double spread = kMtbdGaussPoints == 2 ? std::sqrt(3.0) / 6.0 : std::sqrt(15.0) / 10.0;
        kMtbdGaussNodes[0] = 0.5 - spread;
        kMtbdGaussNodes[1] = kMtbdGaussPoints == 2 ? 0.5 + spread : 0.5;
        kMtbdGaussNodes[2] = 0.5 + spread;
        kMtbdRoot3 = std::sqrt(3.0);
        kMtbdRoot15 = std::sqrt(15.0);
        kMtbdPlan = *plan;
        kMtbdArithmetic = BEAGLE_MTBD_ARITHMETIC_REFERENCE;
        kMtbdParallelMinOperations = mtbdDefaultParallelMinOperations(kStateCount);
        kMtbdExtinctionValid = false;
        kMtbdLayoutValid = false;
        allocateMtbdRows(kBufferCount);
        kMtbdLevelsValid = false;
        kMtbdLevelCount = 0;
        dropMtbdTable();
        prepareMtbdThreads();
        kMtbdAllocated = true;

#ifdef BEAGLE_DEBUG_FLOW
        fprintf(stderr, "\tLeaving  BeagleCPUImpl::allocateMtbdBuffers\n");
#endif

        return BEAGLE_SUCCESS;
    }
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::updateMtbdExtinction(const MtbdExtinctionGrid* grid, const double* pieceAges,
                                                             const int* pieceSteps, const int* pieceEpochs,
                                                             const double* changeTimes,
                                                             const MtbdRateBuffers* rates) {
    if (!kMtbdAllocated) return BEAGLE_ERROR_GENERAL;
    MtbdRateRead read;
    int rc = readMtbdRates(rates, &read);
    if (rc != BEAGLE_SUCCESS) return rc;
    prepareMtbdThreads();
    rc = prepareMtbdExtinction(grid, pieceAges, pieceSteps, pieceEpochs, changeTimes, read);
    if (rc != BEAGLE_SUCCESS) return rc;
    const int epochs = read.epochCount;
    read.changeTimes.assign(changeTimes, changeTimes + (epochs > 1 ? epochs - 1 : 0));
    kMtbdExtinctionValid = false;
    dropMtbdTable();
    setMtbdRates(read);
    const int pieces = grid->pieceCount;
    setMtbdExtinctionGeometry(pieceSteps, pieces, pieceAges[pieces], grid->readOrder);
    if (kMtbdArithmetic == BEAGLE_MTBD_ARITHMETIC_REFERENCE) {
        integrateMtbdExtinction();
        updateMtbdExtinctionSlopes();
    } else {
        if (!integrateMtbdExtinctionFast()) integrateMtbdExtinction();
        const int rows = kMtbdSlopeRowCount;
        const int threads = kMtbdThreadCount;
#pragma omp parallel for num_threads(threads) schedule(static) if(threads > 1 && rows >= 512)
        for (int r = 0; r < rows; r++) {
            const size_t d = (size_t) kStateCount;
            mtbdCalcDerivative(getMtbdKernelRates(), getMtbdSlopeEpoch(r),
                               &gMtbdEGrid[(size_t) getMtbdSlopeNode(r) * d], &gMtbdEGridSlopes[(size_t) r * d]);
        }
    }
    ++kMtbdGeneration;
    kMtbdExtinctionValid = true;
    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::setMtbdRates(const MtbdRateRead& read) {
    const int d = kStateCount;
    const size_t perType = (size_t) read.epochCount * d;
    const size_t perPair = perType * d;
    kMtbdEpochCount = read.epochCount;
    kMtbdCladogenetic = read.cladogenetic;
    kMtbdRatesPerEpoch = mtbdRatesPerEpoch(d, read.cladogenetic);
    gMtbdBirth.assign(read.birth.data(), read.birth.data() + perType);
    gMtbdDeath.assign(read.death.data(), read.death.data() + perType);
    gMtbdSampling.assign(read.sampling.data(), read.sampling.data() + perType);
    gMtbdRemoval.assign(read.removal.data(), read.removal.data() + perType);
    gMtbdRho.assign(read.rho.data(), read.rho.data() + d);
    gMtbdMigration.assign(read.migration.data(), read.migration.data() + perPair);
    if (read.cladogenetic) {
        gMtbdCrossBirth.assign(read.crossBirth.data(), read.crossBirth.data() + perPair);
    } else {
        gMtbdCrossBirth.assign(perPair, 0.0);
    }
    if (read.epochCount > 1) {
        gMtbdChangeTimes.assign(read.changeTimes.data(), read.changeTimes.data() + (read.epochCount - 1));
    } else {
        gMtbdChangeTimes.clear();
    }
    gMtbdTotalRate.assign(perType, 0.0);
    gMtbdA0.assign(perPair, 0.0);
    gMtbdV.assign(perPair, 0.0);
    gMtbdR.assign(perPair, 0.0);
    for (int e = 0; e < read.epochCount; e++) {
        for (int i = 0; i < d; i++) {
            double outward = 0.0;
            double cross = 0.0;
            for (int j = 0; j < d; j++) {
                if (i != j) {
                    outward += gMtbdMigration[((size_t) e * d + i) * d + j];
                    cross += gMtbdCrossBirth[((size_t) e * d + i) * d + j];
                }
            }
            gMtbdTotalRate[(size_t) e * d + i] = gMtbdBirth[(size_t) e * d + i] + cross + gMtbdDeath[(size_t) e * d + i]
                    + gMtbdSampling[(size_t) e * d + i] + outward;
        }

        for (int i = 0; i < d; i++) {
            for (int j = 0; j < d; j++) {
                gMtbdA0[((size_t) e * d + i) * d + j] = (i == j) ? -gMtbdTotalRate[(size_t) e * d + i]
                                                                 : gMtbdMigration[((size_t) e * d + i) * d + j];
            }
        }

        for (int k = 0; k < d; k++) {
            for (int i = 0; i < d; i++) {
                gMtbdV[((size_t) e * d + k) * d + i] = (i == k) ? gMtbdBirth[(size_t) e * d + k]
                                                                : gMtbdCrossBirth[((size_t) e * d + i) * d + k];
                gMtbdR[((size_t) e * d + k) * d + i] = (i == k) ? gMtbdBirth[(size_t) e * d + k]
                                                                : gMtbdCrossBirth[((size_t) e * d + k) * d + i];
            }
        }
    }
    const int ld = (d + 7) & ~7;
    const size_t block = (size_t) d * ld;
    kMtbdPaddedLength = ld;
    gMtbdPaddedDeath.assign((size_t) kMtbdEpochCount * ld, 0.0);
    gMtbdPaddedTotal.assign((size_t) kMtbdEpochCount * ld, 0.0);
    gMtbdPaddedBirth.assign((size_t) kMtbdEpochCount * ld, 0.0);
    gMtbdPaddedMT.assign((size_t) kMtbdEpochCount * block, 0.0);
    gMtbdPaddedCT.assign((size_t) kMtbdEpochCount * block, 0.0);
    gMtbdPaddedA0.assign((size_t) kMtbdEpochCount * block, 0.0);
    gMtbdPaddedR.assign((size_t) kMtbdEpochCount * block, 0.0);
    gMtbdPaddedV.assign((size_t) kMtbdEpochCount * block, 0.0);
    for (int e = 0; e < kMtbdEpochCount; e++) {
        for (int a = 0; a < d; a++) {
            gMtbdPaddedDeath[(size_t) e * ld + a] = gMtbdDeath[(size_t) e * d + a];
            gMtbdPaddedTotal[(size_t) e * ld + a] = gMtbdTotalRate[(size_t) e * d + a];
            gMtbdPaddedBirth[(size_t) e * ld + a] = gMtbdBirth[(size_t) e * d + a];
            for (int b = 0; b < d; b++) {
                const size_t byRow = (size_t) e * block + (size_t) a * ld + b;
                const size_t byColumn = (size_t) e * block + (size_t) b * ld + a;
                const size_t at = ((size_t) e * d + a) * d + b;
                gMtbdPaddedMT[byColumn] = a == b ? 0.0 : gMtbdMigration[at];
                gMtbdPaddedCT[byColumn] = a == b ? 0.0 : gMtbdCrossBirth[at];
                gMtbdPaddedA0[byRow] = gMtbdA0[at];
                gMtbdPaddedR[byRow] = gMtbdR[at];
                gMtbdPaddedV[byRow] = gMtbdV[at];
            }
        }
    }
    gMtbdKernelRates = {kStateCount, kMtbdPaddedLength, kMtbdEpochCount, kMtbdCladogenetic,
                        gMtbdPaddedDeath.data(), gMtbdPaddedTotal.data(), gMtbdPaddedBirth.data(),
                        gMtbdPaddedMT.data(), gMtbdPaddedCT.data(),
                        gMtbdPaddedA0.data(), gMtbdPaddedR.data(), gMtbdPaddedV.data()};
}

BEAGLE_CPU_TEMPLATE
const MtbdKernelRates& BeagleCPUImpl<BEAGLE_CPU_GENERIC>::getMtbdKernelRates() const {
    return gMtbdKernelRates;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdExtinctionDerivative(const double* e, int epoch, double* out) const {
    const int d = kStateCount;
    const double* death = &gMtbdDeath[(size_t) epoch * d];
    const double* total = &gMtbdTotalRate[(size_t) epoch * d];
    const double* birth = &gMtbdBirth[(size_t) epoch * d];
    for (int a = 0; a < d; a++) {
        double ea = e[a];
        double v = death[a]
                - total[a] * ea
                + birth[a] * ea * ea;
        const double* m = &gMtbdMigration[((size_t) epoch * d + a) * d];
        if (kMtbdCladogenetic) {
            const double* c = &gMtbdCrossBirth[((size_t) epoch * d + a) * d];
            for (int b = 0; b < d; b++) {
                if (a != b) v += m[b] * e[b] + c[b] * ea * e[b];
            }
        } else {
            for (int b = 0; b < d; b++) {
                if (a != b) v += m[b] * e[b];
            }
        }
        out[a] = v;
    }
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdGenerator(int epoch, double scale, const double* w, double* out) const {
    const int d = kStateCount;
    const double* a = &gMtbdA0[(size_t) epoch * d * d];
    const double* rs = &gMtbdR[(size_t) epoch * d * d];
    if (kMtbdCladogenetic && d <= 64) {
        double shifts[64];
        mtbdCalcShift(getMtbdKernelRates(), epoch, w, shifts);
        for (int i = 0; i < d; i++) {
            const double* a0Row = a + i * d;
            const double* rRow = rs + i * d;
            double* rowFirst = out + i * d;
            const double wf = w[i];
            const double scaledDiagonal = scale * a0Row[i];
            for (int j = 0; j < d; j++) rowFirst[j] = scale * a0Row[j] + wf * rRow[j];
            rowFirst[i] = calcMtbdGeneratorDiagonal(scaledDiagonal, wf, rRow[i], shifts[i]);
        }
        return;
    }
    for (int i = 0; i < d; i++) {
        const double* a0Row = a + i * d;
        const double* rRow = rs + i * d;
        double* rowFirst = out + i * d;
        const double wf = w[i];
        const double scaledDiagonal = scale * a0Row[i];
        if (kMtbdCladogenetic) {
            for (int j = 0; j < d; j++) rowFirst[j] = scale * a0Row[j] + wf * rRow[j];
        } else {
            for (int j = 0; j < d; j++) rowFirst[j] = scale * a0Row[j];
        }
        rowFirst[i] = calcMtbdGeneratorDiagonal(scaledDiagonal, wf, rRow[i], calcMtbdShiftAt(epoch, w, i));
    }
}

BEAGLE_CPU_TEMPLATE
double BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdShiftAt(int epoch, const double* w, int m) const {
    const int d = kStateCount;
    if (!kMtbdCladogenetic) return 0.0 + w[m] * gMtbdBirth[(size_t) epoch * d + m];
    double sum = 0.0;
    for (int k = 0; k < d; k++) sum += w[k] * gMtbdV[((size_t) epoch * d + k) * d + m];
    return sum;
}

BEAGLE_CPU_TEMPLATE
double BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdGeneratorDiagonal(double scaledA0, double wi, double rii,
                                                                    double shift) {
    return (scaledA0 + wi * rii) + shift;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdGeneratorShift(int epoch, const double* e, double* shift) const {
    if (kMtbdCladogenetic) {
        mtbdCalcShift(getMtbdKernelRates(), epoch, e, shift);
        return;
    }
    for (int m = 0; m < kStateCount; m++) shift[m] = calcMtbdShiftAt(epoch, e, m);
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::multiplyMtbdGeneratorTransposed(int epoch, const double* e,
                                                                        const double* shift, const double* u,
                                                                        double* out) const {
    mtbdMultiplyGeneratorTransposed(getMtbdKernelRates(), epoch, e, shift, u, out);
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::accumulateMtbdRateDerivatives(int epoch, const double* e,
                                                                      const double* adjointE, double weight,
                                                                      double* gradient) const {
    const int d = kStateCount;
    const int base = epoch * kMtbdRatesPerEpoch;
    const int migrationBase = base + 3 * d;
    const int crossBase = migrationBase + d * (d - 1);
    double* g = gradient;

    for (int a = 0; a < d; a++) {
        double w = weight * adjointE[a];
        if (w == 0.0) continue;

        double ea = e[a];
        g[base + a] += w * (ea * ea - ea);
        g[base + d + a] += w * (1.0 - ea);
        g[base + 2 * d + a] -= w * ea;

        int offset = a * (d - 1);
        if (kMtbdCladogenetic) {
            double wea = w * ea;
            for (int b = 0; b < d; b++) {
                if (b == a) continue;
                double eb = e[b];
                g[migrationBase + offset] += w * (eb - ea);
                g[crossBase + offset] += wea * (eb - 1.0);
                offset++;
            }
        } else {
            for (int b = 0; b < d; b++) {
                if (b == a) continue;
                g[migrationBase + offset] += w * (e[b] - ea);
                offset++;
            }
        }
    }
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::getMtbdTypeEntryCount() const {
    return 3 + (kMtbdCladogenetic ? 2 : 1) * (kStateCount - 1);
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::getMtbdTypeEntries(int a, int epoch, int* index) const {
    const int d = kStateCount;
    const int base = epoch * kMtbdRatesPerEpoch;
    const int rowLength = d - 1;
    index[0] = base + a;
    index[1] = base + d + a;
    index[2] = base + 2 * d + a;
    for (int k = 0; k < rowLength; k++) {
        index[3 + k] = base + 3 * d + a * rowLength + k;
        if (kMtbdCladogenetic) index[3 + rowLength + k] = base + 3 * d + d * rowLength + a * rowLength + k;
    }
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::readMtbdTypeSums(int a, const double* gradient, int* index, double* acc) const {
    const int d = kStateCount;
    const int per = mtbdTypeSumWidth(d);
    const int ld = (d + 7) & ~7;
    const int rowLength = d - 1;
    const bool clado = kMtbdCladogenetic;
    for (int e = 0; e < kMtbdEpochCount; e++) {
        getMtbdTypeEntries(a, e, index);
        double* x = acc + (size_t) e * per;
        for (int k = 0; k < per; k++) x[k] = 0.0;
        x[0] = gradient[index[0]];
        x[1] = gradient[index[1]];
        x[2] = gradient[index[2]];
        int k = 0;
        for (int b = 0; b < d; b++) {
            if (b == a) continue;
            x[3 + b] = gradient[index[3 + k]];
            if (clado) x[3 + ld + b] = gradient[index[3 + rowLength + k]];
            k++;
        }
    }
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::writeMtbdTypeSums(int a, const double* acc, int* index,
                                                          double* gradient) const {
    const int d = kStateCount;
    const int per = mtbdTypeSumWidth(d);
    const int ld = (d + 7) & ~7;
    const int rowLength = d - 1;
    const bool clado = kMtbdCladogenetic;
    for (int e = 0; e < kMtbdEpochCount; e++) {
        getMtbdTypeEntries(a, e, index);
        const double* x = acc + (size_t) e * per;
        gradient[index[0]] = x[0];
        gradient[index[1]] = x[1];
        gradient[index[2]] = x[2];
        int k = 0;
        for (int b = 0; b < d; b++) {
            if (b == a) continue;
            gradient[index[3 + k]] = x[3 + b];
            if (clado) gradient[index[3 + rowLength + k]] = x[3 + ld + b];
            k++;
        }
    }
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::prepareMtbdExtinction(const MtbdExtinctionGrid* grid, const double* pieceAges,
                                                             const int* pieceSteps, const int* pieceEpochs,
                                                             const double* changeTimes,
                                                             const MtbdRateRead& read) {
    if (grid == NULL || grid->rowCount != 1) return BEAGLE_ERROR_OUT_OF_RANGE;
    if (grid->pointCount > kMtbdPointCapacity) return BEAGLE_ERROR_OUT_OF_MEMORY;
    const int epochs = read.epochCount;
    if (epochs > 1 && changeTimes == NULL) return BEAGLE_ERROR_OUT_OF_RANGE;
    if (kStateCount < 1 || epochs < 1 || read.birth.data() == NULL || read.death.data() == NULL
            || read.sampling.data() == NULL || read.removal.data() == NULL || read.rho.data() == NULL
            || read.migration.data() == NULL || (read.cladogenetic && read.crossBirth.data() == NULL)
            || (epochs > 1 && changeTimes == NULL)) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    if (grid == NULL || pieceAges == NULL || pieceSteps == NULL || pieceEpochs == NULL) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    const int pieces = grid->pieceCount;
    if (pieces < 1 || grid->rowCount != 1 || (grid->readOrder != 1 && grid->readOrder != 3)) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    const double maxAge = pieceAges[pieces];
    std::vector<double> bounds;
    mtbdGetPieceBounds(changeTimes, epochs, maxAge, bounds);
    if ((int) bounds.size() != pieces + 1) return BEAGLE_ERROR_OUT_OF_RANGE;
    long long total = 0;
    for (int k = 0; k <= pieces; k++) {
        if (std::memcmp(&bounds[k], &pieceAges[k], sizeof(double)) != 0) return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    for (int k = 0; k < pieces; k++) {
        if (mtbdGetEpochIndex(changeTimes, epochs, 0.5 * (bounds[k] + bounds[k + 1]))
            != pieceEpochs[k]) return BEAGLE_ERROR_OUT_OF_RANGE;
        if (pieceSteps[k] < 1) return BEAGLE_ERROR_OUT_OF_RANGE;
        total += pieceSteps[k];
    }
    if (total + 1 != (long long) grid->pointCount || total + pieces != (long long) grid->slopeRowCount) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    if (kStateCount < 1) return BEAGLE_ERROR_OUT_OF_RANGE;
    total = 0;
    for (int k = 0; k < pieces; k++) {
        if (pieceSteps[k] < 1) return BEAGLE_ERROR_OUT_OF_RANGE;
        total += pieceSteps[k];
        if (total > INT_MAX - 2LL * pieces) return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::setMtbdExtinctionGeometry(const int* pieceSteps, int pieceCount, double maxAge,
                                                                  int readOrder) {
    std::vector<double> bounds;
    mtbdGetPieceBounds(gMtbdChangeTimes.data(), kMtbdEpochCount, maxAge, bounds);
    const int pieces = (int) bounds.size() - 1;

    kMtbdMaxAge = maxAge;
    kMtbdEReadOrder = readOrder;
    kMtbdPieceCount = pieces;
    gMtbdPieceStart = bounds;
    gMtbdPieceCells.assign(pieceSteps, pieceSteps + pieceCount);
    gMtbdPieceFirstNode.assign((size_t) pieces + 1, 0);
    gMtbdPieceStep.assign((size_t) pieces, 0.0);
    gMtbdPieceEpoch.assign((size_t) pieces, 0);
    long long total = 0;
    for (int k = 0; k < pieces; k++) {
        gMtbdPieceFirstNode[k] = (int) total;
        total += gMtbdPieceCells[k];
        gMtbdPieceStep[k] = (bounds[k + 1] - bounds[k]) / gMtbdPieceCells[k];
        gMtbdPieceEpoch[k] = mtbdGetEpochIndex(gMtbdChangeTimes.data(), kMtbdEpochCount,
                                               0.5 * (bounds[k] + bounds[k + 1]));
    }
    kMtbdGridSize = (int) total;
    gMtbdPieceFirstNode[pieces] = kMtbdGridSize;
    kMtbdSlopeRowCount = kMtbdGridSize + kMtbdPieceCount;

    gMtbdNodeAge.assign((size_t) kMtbdGridSize + 1, 0.0);
    for (int k = 0; k < pieces; k++) {
        int top = k == pieces - 1 ? gMtbdPieceCells[k] : gMtbdPieceCells[k] - 1;
        for (int m = 0; m <= top; m++) gMtbdNodeAge[gMtbdPieceFirstNode[k] + m] = bounds[k] + m * gMtbdPieceStep[k];
    }

    const size_t d = (size_t) kStateCount;
    gMtbdEGrid.assign(((size_t) kMtbdGridSize + 1) * d, 0.0);
    gMtbdEGridSlopes.assign(((size_t) kMtbdGridSize + pieces) * d, 0.0);
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::integrateMtbdExtinction() {
    const int d = kStateCount;
    std::vector<double> state((size_t) d);
    gMtbdK1.assign((size_t) d, 0.0);
    gMtbdK2.assign((size_t) d, 0.0);
    gMtbdK3.assign((size_t) d, 0.0);
    gMtbdK4.assign((size_t) d, 0.0);
    gMtbdKTmp.assign((size_t) d, 0.0);
    std::vector<double> inner((size_t) (kMtbdEpochCount > 1 ? kMtbdEpochCount - 1 : 1));

    for (int t = 0; t < d; t++) state[t] = 1.0 - gMtbdRho[t];
    setMtbdExtinctionRow(0, state.data());

    for (int n = 0; n < kMtbdGridSize; n++) {
        double from = gMtbdNodeAge[n];
        double to = gMtbdNodeAge[n + 1];
        int count = mtbdGetBoundariesWithin(gMtbdChangeTimes.data(), kMtbdEpochCount, from, to, inner.data());

        double at = from;
        for (int b = 0; b < count; b++) {
            integrateMtbdExtinctionStep(state.data(), at, inner[b]);
            at = inner[b];
        }
        integrateMtbdExtinctionStep(state.data(), at, to);

        setMtbdExtinctionRow(n + 1, state.data());
    }
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::integrateMtbdExtinctionStep(double* state, double from, double to) {
    double h = to - from;
    if (h <= 0.0) return;
    int epoch = mtbdGetEpochIndex(gMtbdChangeTimes.data(), kMtbdEpochCount, 0.5 * (from + to));

    const int dim = kStateCount;
    double* k1 = gMtbdK1.data();
    double* k2 = gMtbdK2.data();
    double* k3 = gMtbdK3.data();
    double* k4 = gMtbdK4.data();
    double* tmp = gMtbdKTmp.data();

    calcMtbdExtinctionDerivative(state, epoch, k1);
    mtbdAddScaled(state, k1, 0.5 * h, tmp, dim); calcMtbdExtinctionDerivative(tmp, epoch, k2);
    mtbdAddScaled(state, k2, 0.5 * h, tmp, dim); calcMtbdExtinctionDerivative(tmp, epoch, k3);
    mtbdAddScaled(state, k3, h, tmp, dim);       calcMtbdExtinctionDerivative(tmp, epoch, k4);

    for (int k = 0; k < dim; k++) {
        state[k] += h / 6.0 * (k1[k] + 2.0 * k2[k] + 2.0 * k3[k] + k4[k]);
    }
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::setMtbdExtinctionRow(int node, const double* state) {
    const size_t d = (size_t) kStateCount;
    for (size_t t = 0; t < d; t++) gMtbdEGrid[(size_t) node * d + t] = state[t];
}

BEAGLE_CPU_TEMPLATE
bool BeagleCPUImpl<BEAGLE_CPU_GENERIC>::integrateMtbdExtinctionFast() {
    const int d = kStateCount;
    const int G = kMtbdGridSize;
    std::vector<int> stepEpoch((size_t) G);
    std::vector<double> stepH((size_t) G);
    std::vector<unsigned char> skip((size_t) G);
    std::vector<double> inner((size_t) (kMtbdEpochCount > 1 ? kMtbdEpochCount - 1 : 1));
    for (int n = 0; n < G; n++) {
        const double from = gMtbdNodeAge[n];
        const double to = gMtbdNodeAge[n + 1];
        if (mtbdGetBoundariesWithin(gMtbdChangeTimes.data(), kMtbdEpochCount, from, to,
                                    inner.data()) > 0) return false;
        const double h = to - from;
        stepH[n] = h;
        skip[n] = h <= 0.0 ? 1 : 0;
        stepEpoch[n] = mtbdGetEpochIndex(gMtbdChangeTimes.data(), kMtbdEpochCount, 0.5 * (from + to));
    }
    for (int t = 0; t < d; t++) gMtbdEGrid[t] = 1.0 - gMtbdRho[t];
    mtbdIntegrate(getMtbdKernelRates(), stepEpoch.data(), stepH.data(), skip.data(), G, gMtbdEGrid.data());
    return true;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::updateMtbdExtinctionSlopes() {
    const size_t d = (size_t) kStateCount;
    for (int k = 0; k < kMtbdPieceCount; k++) {
        int top = k == kMtbdPieceCount - 1 ? kMtbdGridSize : gMtbdPieceFirstNode[k + 1] - 1;
        for (int n = gMtbdPieceFirstNode[k]; n <= top; n++) {
            calcMtbdExtinctionDerivative(&gMtbdEGrid[n * d], gMtbdPieceEpoch[k], &gMtbdEGridSlopes[n * d]);
        }
        if (k < kMtbdPieceCount - 1) {
            calcMtbdExtinctionDerivative(&gMtbdEGrid[gMtbdPieceFirstNode[k + 1] * d], gMtbdPieceEpoch[k],
                                         &gMtbdEGridSlopes[((size_t) kMtbdGridSize + 1 + k) * d]);
        }
    }
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::getMtbdExtinction(double age, double* out) const {
    const size_t d = (size_t) kStateCount;
    MtbdExtinctionRead read;
    if (!locateMtbdExtinction(age, read)) {
        for (size_t t = 0; t < d; t++) out[t] = gMtbdEGrid[(size_t) read.node * d + t];
        return;
    }
    const double* w = read.weights;
    mtbdInterpolateHermite(&gMtbdEGrid[(size_t) read.node * d], &gMtbdEGrid[(size_t) (read.node + 1) * d],
                           &gMtbdEGridSlopes[(size_t) read.slopeLow * d],
                           &gMtbdEGridSlopes[(size_t) read.slopeHigh * d], w[0], w[1], w[2], w[3], read.step, out,
                           kStateCount);
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::readMtbdExtinction(double age, double* out) const {
    if (kMtbdEReadOrder != 1) {
        getMtbdExtinction(age, out);
        return;
    }
    const size_t d = (size_t) kStateCount;
    MtbdExtinctionRead read;
    if (!locateMtbdExtinction(age, read)) {
        for (size_t t = 0; t < d; t++) out[t] = gMtbdEGrid[(size_t) read.node * d + t];
        return;
    }
    double frac = read.theta;
    int n = read.node;
    for (size_t t = 0; t < d; t++) {
        out[t] = (1.0 - frac) * gMtbdEGrid[(size_t) n * d + t] + frac * gMtbdEGrid[(size_t) (n + 1) * d + t];
    }
}

BEAGLE_CPU_TEMPLATE
bool BeagleCPUImpl<BEAGLE_CPU_GENERIC>::locateMtbdExtinction(double age, MtbdExtinctionRead& out) const {
    int k = findMtbdExtinctionPiece(age);
    double x = (age - gMtbdPieceStart[k]) / gMtbdPieceStep[k];
    if (x <= 0.0 && k == 0) {
        out.interior = false;
        out.node = 0;
        return false;
    }
    int cells = gMtbdPieceCells[k];
    if (x >= cells && k == kMtbdPieceCount - 1) {
        out.interior = false;
        out.node = kMtbdGridSize;
        return false;
    }
    int lower = mtbdJavaInt(std::floor(x));
    if (lower >= cells) lower = cells - 1;
    int n = gMtbdPieceFirstNode[k] + lower;
    out.interior = true;
    out.node = n;
    out.step = gMtbdPieceStep[k];
    out.theta = x - lower;
    mtbdCalcHermiteWeights(out.theta, out.weights);
    out.slopeLow = n;
    out.slopeHigh = k < kMtbdPieceCount - 1 && n + 1 == gMtbdPieceFirstNode[k + 1] ? kMtbdGridSize + 1 + k : n + 1;
    return true;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::findMtbdExtinctionPiece(double age) const {
    if (kMtbdPieceCount == 1) return 0;
    int low = 0, high = kMtbdPieceCount - 1;
    while (low < high) {
        int middle = (int) ((unsigned int) (low + high + 1) >> 1);
        if (gMtbdPieceStart[middle] <= age) low = middle; else high = middle - 1;
    }
    return low;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::findMtbdNodePiece(int n) const {
    if (kMtbdPieceCount == 1) return 0;
    int low = 0, high = kMtbdPieceCount - 1;
    while (low < high) {
        int middle = (int) ((unsigned int) (low + high + 1) >> 1);
        if (gMtbdPieceFirstNode[middle] <= n) low = middle; else high = middle - 1;
    }
    return low;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::getMtbdSlopeNode(int row) const {
    return row <= kMtbdGridSize ? row : gMtbdPieceFirstNode[row - kMtbdGridSize];
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::getMtbdSlopeEpoch(int row) const {
    return row <= kMtbdGridSize ? gMtbdPieceEpoch[findMtbdNodePiece(row)] : gMtbdPieceEpoch[row - kMtbdGridSize - 1];
}

BEAGLE_CPU_TEMPLATE
bool BeagleCPUImpl<BEAGLE_CPU_GENERIC>::isMtbdSourcesBound() const {
    return kMtbdSourcesGeneration != 0 && kMtbdGeneration == kMtbdSourcesGeneration;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::bindMtbdExtinctionSources() {
    kMtbdSourcesGeneration = 0;
    if (kMtbdGeneration == 0) return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    const int rows = kMtbdGridSize + 1;
    const int slopeRows = kMtbdSlopeRowCount;
    kMtbdSourcesGeneration = kMtbdGeneration;
    kMtbdSourcePointRows = rows;
    kMtbdSourceSlopeRows = slopeRows;
    gMtbdPointSources.assign((size_t) kMtbdSourcePointRows * kStateCount, 0.0);
    gMtbdSlopeSources.assign((size_t) kMtbdSourceSlopeRows * kStateCount, 0.0);
    kMtbdPointSourcesValid = kMtbdSlopeSourcesValid = false;
    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::addMtbdExtinctionSource(double age, int type, double value) {
    if (!isMtbdSourcesBound()) return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    if (type < 0 || type >= kStateCount) return BEAGLE_ERROR_OUT_OF_RANGE;
    MtbdExtinctionRead read;
    locateMtbdExtinction(age, read);
    if (!read.interior) {
        addMtbdPointSource(read.node, type, value);
        return BEAGLE_SUCCESS;
    }
    if (kMtbdEReadOrder == 1) {
        const double frac = read.theta;
        addMtbdPointSource(read.node, type, (1.0 - frac) * value);
        addMtbdPointSource(read.node + 1, type, frac * value);
        return BEAGLE_SUCCESS;
    }
    const double* w = read.weights;
    addMtbdPointSource(read.node, type, w[0] * value);
    addMtbdPointSource(read.node + 1, type, w[1] * value);
    ensureMtbdSlopeSources();
    double* slope = gMtbdSlopeSources.data();
    slope[(size_t) read.slopeLow * kStateCount + type] += read.step * w[2] * value;
    slope[(size_t) read.slopeHigh * kStateCount + type] += read.step * w[3] * value;
    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::addMtbdPointSource(int node, int type, double value) {
    ensureMtbdPointSources();
    gMtbdPointSources[(size_t) node * kStateCount + type] += value;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::ensureMtbdPointSources() {
    if (kMtbdPointSourcesValid) return;
    std::fill(gMtbdPointSources.begin(), gMtbdPointSources.end(), 0.0);
    kMtbdPointSourcesValid = true;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::ensureMtbdSlopeSources() {
    if (kMtbdSlopeSourcesValid) return;
    std::fill(gMtbdSlopeSources.begin(), gMtbdSlopeSources.end(), 0.0);
    kMtbdSlopeSourcesValid = true;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::flushMtbdDerivativeSources(double* gradient) {
    if (!isMtbdSourcesBound()) return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    if (!kMtbdSlopeSourcesValid) return BEAGLE_SUCCESS;
    const int d = kStateCount;
    gMtbdAdjointWork.assign((size_t) 2 * d, 0.0);
    double* transposed = &gMtbdAdjointWork[0];
    double* shift = &gMtbdAdjointWork[(size_t) d];
    const double* slope = gMtbdSlopeSources.data();
    for (int slopeRow = 0; slopeRow < kMtbdSourceSlopeRows; slopeRow++) {
        const double* row = &slope[(size_t) slopeRow * d];
        bool any = false;
        for (int k = 0; k < d && !any; k++) any = row[k] != 0.0;
        if (!any) continue;

        int node = getMtbdSlopeNode(slopeRow);
        int epoch = getMtbdSlopeEpoch(slopeRow);
        const double* atNode = &gMtbdEGrid[(size_t) node * kStateCount];
        calcMtbdGeneratorShift(epoch, atNode, shift);
        multiplyMtbdGeneratorTransposed(epoch, atNode, shift, row, transposed);
        for (int j = 0; j < d; j++) addMtbdPointSource(node, j, transposed[j]);
        accumulateMtbdRateDerivatives(epoch, atNode, row, 1.0, gradient);
    }
    kMtbdSlopeSourcesValid = false;
    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::accumulateMtbdExtinctionAdjoint(double* gradient) {
    if (!isMtbdSourcesBound()) return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    const int d = kStateCount;
    const int gridSize = kMtbdGridSize;

    flushMtbdDerivativeSources(gradient);
    gMtbdAdjointWork.assign((size_t) 10 * d + (kMtbdEpochCount > 1 ? kMtbdEpochCount - 1 : 1), 0.0);
    double* state = &gMtbdAdjointWork[0];
    double* inner = &gMtbdAdjointWork[(size_t) 10 * d];
    const double* point = kMtbdPointSourcesValid ? gMtbdPointSources.data() : NULL;

    for (int n = gridSize; n >= 1; n--) {
        for (int i = 0; i < d; i++) {
            if (point != NULL) state[i] += point[(size_t) n * d + i];
        }

        double upper = gMtbdNodeAge[n];
        double lower = gMtbdNodeAge[n - 1];

        int count = mtbdGetBoundariesWithin(gMtbdChangeTimes.data(), kMtbdEpochCount, lower, upper, inner);
        double at = upper;
        for (int b = count - 1; b >= 0; b--) {
            reverseMtbdExtinctionStep(at, at - inner[b], gradient);
            at = inner[b];
        }
        reverseMtbdExtinctionStep(at, at - lower, gradient);
    }
    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::reverseMtbdExtinctionStep(double upper, double h, double* gradient) {
    if (h <= 0.0) return;

    const int dim = kStateCount;
    int epoch = mtbdGetEpochIndex(gMtbdChangeTimes.data(), kMtbdEpochCount, upper - 0.5 * h);
    double* state = &gMtbdAdjointWork[0];
    double* stageY = &gMtbdAdjointWork[(size_t) dim];
    double* k1 = &gMtbdAdjointWork[(size_t) 2 * dim];
    double* k2 = &gMtbdAdjointWork[(size_t) 3 * dim];
    double* k3 = &gMtbdAdjointWork[(size_t) 4 * dim];
    double* k4 = &gMtbdAdjointWork[(size_t) 5 * dim];
    double* stageE0 = &gMtbdAdjointWork[(size_t) 6 * dim];
    double* stageEMid = &gMtbdAdjointWork[(size_t) 7 * dim];
    double* stageE1 = &gMtbdAdjointWork[(size_t) 8 * dim];

    getMtbdExtinction(upper, stageE0);
    getMtbdExtinction(upper - 0.5 * h, stageEMid);
    getMtbdExtinction(upper - h, stageE1);

    calcMtbdAdjointDerivatives(state, stageE0, epoch, k1);
    accumulateMtbdRateDerivatives(epoch, stageE0, state, h / 6.0, gradient);

    mtbdAddScaled(state, k1, 0.5 * h, stageY, dim);
    calcMtbdAdjointDerivatives(stageY, stageEMid, epoch, k2);
    accumulateMtbdRateDerivatives(epoch, stageEMid, stageY, h / 3.0, gradient);

    mtbdAddScaled(state, k2, 0.5 * h, stageY, dim);
    calcMtbdAdjointDerivatives(stageY, stageEMid, epoch, k3);
    accumulateMtbdRateDerivatives(epoch, stageEMid, stageY, h / 3.0, gradient);

    mtbdAddScaled(state, k3, h, stageY, dim);
    calcMtbdAdjointDerivatives(stageY, stageE1, epoch, k4);
    accumulateMtbdRateDerivatives(epoch, stageE1, stageY, h / 6.0, gradient);

    for (int k = 0; k < dim; k++) {
        state[k] += h / 6.0 * (k1[k] + 2.0 * k2[k] + 2.0 * k3[k] + k4[k]);
    }
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdAdjointDerivatives(const double* y, const double* e, int epoch,
                                                                   double* out) {
    double* shift = &gMtbdAdjointWork[(size_t) 9 * kStateCount];
    calcMtbdGeneratorShift(epoch, e, shift);
    multiplyMtbdGeneratorTransposed(epoch, e, shift, y, out);
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::prepareMtbdExtinctionSweep() {
    if (!isMtbdSourcesBound()) return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    const int d = kStateCount;
    const int gridSize = kMtbdGridSize;
    MtbdExtinctionSweep& sweep = gMtbdExtinctionSweep;
    sweep.state.assign((size_t) d, 0.0);
    sweep.inner.assign((size_t) (kMtbdEpochCount > 1 ? kMtbdEpochCount - 1 : 1), 0.0);
    for (int n = 1; n <= gridSize; n++) {
        if (mtbdGetBoundariesWithin(gMtbdChangeTimes.data(), kMtbdEpochCount, gMtbdNodeAge[n - 1], gMtbdNodeAge[n],
                                    sweep.inner.data()) > 0) return 1;
    }
    const size_t rows = (size_t) kMtbdSourceSlopeRows;
    sweep.rowNonzero.resize(rows);
    sweep.rowNode.resize(rows);
    sweep.rowEpoch.resize(rows);
    sweep.rowShift.resize(rows * d);
    sweep.rowTransposed.resize(rows * d);
    sweep.boundaryRow.assign((size_t) gridSize + 1, -1);
    for (int r = gridSize + 1; r < kMtbdSourceSlopeRows; r++) sweep.boundaryRow[getMtbdSlopeNode(r)] = r;
    sweep.stepSkip.resize((size_t) gridSize);
    sweep.stepEpoch.resize((size_t) gridSize);
    sweep.stepH.resize((size_t) gridSize);
    sweep.stageE.resize((size_t) gridSize * 3 * d);
    sweep.stageShift.resize(kMtbdCladogenetic ? (size_t) gridSize * 3 * d : 0);
    sweep.stepY.resize((size_t) gridSize * 4 * d);
    const int per = getMtbdTypeEntryCount();
    sweep.typeSums.resize((size_t) d * mtbdSliceStride((size_t) kMtbdEpochCount * mtbdTypeSumWidth(d), 8));
    sweep.typeIndex.resize((size_t) d * mtbdSliceStride((size_t) per, 16));
    if (!kMtbdPointSourcesValid && kMtbdSlopeSourcesValid) {
        const double* s = gMtbdSlopeSources.data();
        bool any = false;
        for (size_t i = 0; i < rows * d && !any; i++) any = s[i] != 0.0;
        if (any) ensureMtbdPointSources();
    }
    sweep.sweepSlope = kMtbdSlopeSourcesValid;
    kMtbdSlopeSourcesValid = false;
    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::sweepMtbdExtinctionNode(int n) {
    const MtbdExtinctionSweep& sweep = gMtbdExtinctionSweep;
    flushMtbdSweepRow(n);
    if (sweep.boundaryRow[n] >= 0) flushMtbdSweepRow(sweep.boundaryRow[n]);
    if (n >= 1) sweepMtbdStep(n);
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::sweepMtbdExtinctionCostate(int upper, int lower) {
    MtbdExtinctionSweep& sweep = gMtbdExtinctionSweep;
    const int d = kStateCount;
    MtbdCostateArguments w;
    w.d = d;
    w.pointActive = kMtbdPointSourcesValid;
    w.point = kMtbdPointSourcesValid ? gMtbdPointSources.data() : NULL;
    w.state = sweep.state.data();
    w.rowNonzero = sweep.rowNonzero.data();
    w.rowTransposed = sweep.rowTransposed.data();
    w.boundaryRow = sweep.boundaryRow.data();
    w.stepSkip = sweep.stepSkip.data();
    w.stepEpoch = sweep.stepEpoch.data();
    w.stepH = sweep.stepH.data();
    w.stageE = sweep.stageE.data();
    w.stageShift = sweep.stageShift.empty() ? NULL : sweep.stageShift.data();
    w.stepY = sweep.stepY.data();
    mtbdIntegrateCostate(getMtbdKernelRates(), w, upper, lower);
    if (lower == 0) addMtbdSweepPoint(0, NULL);
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::sweepMtbdExtinctionType(int a, int upper, int lower, double* gradient) {
    MtbdExtinctionSweep& sweep = gMtbdExtinctionSweep;
    const int d = kStateCount;
    const int epochs = kMtbdEpochCount;
    const int per = mtbdTypeSumWidth(d);
    const int entries = getMtbdTypeEntryCount();
    const int ld = (d + 7) & ~7;
    const bool clado = kMtbdCladogenetic;
    double* acc = &sweep.typeSums[a * mtbdSliceStride((size_t) epochs * per, 8)];
    int* index = &sweep.typeIndex[a * mtbdSliceStride((size_t) entries, 16)];
    if (upper == kMtbdGridSize) {
        readMtbdTypeSums(a, gradient, index, acc);
        if (sweep.sweepSlope) {
            const double* slope = gMtbdSlopeSources.data();
            for (int r = 0; r < kMtbdSourceSlopeRows; r++) {
                if (!sweep.rowNonzero[r]) continue;
                mtbdAddTypeTerms(a, &gMtbdEGrid[(size_t) sweep.rowNode[r] * kStateCount], &slope[(size_t) r * d], 1.0,
                                 acc + (size_t) sweep.rowEpoch[r] * per, d, ld, clado);
            }
        }
    }
    for (int n = upper; n > lower; n--) {
        const size_t at = (size_t) n - 1;
        if (sweep.stepSkip[at]) continue;
        const double h = sweep.stepH[at];
        double* x = acc + (size_t) sweep.stepEpoch[at] * per;
        const double* e = &sweep.stageE[at * 3 * d];
        const double* y = &sweep.stepY[at * 4 * d];
        mtbdAddTypeTerms(a, e, y, h / 6.0, x, d, ld, clado);
        mtbdAddTypeTerms(a, e + d, y + d, h / 3.0, x, d, ld, clado);
        mtbdAddTypeTerms(a, e + d, y + 2 * d, h / 3.0, x, d, ld, clado);
        mtbdAddTypeTerms(a, e + 2 * d, y + 3 * d, h / 6.0, x, d, ld, clado);
    }
    if (lower == 0) writeMtbdTypeSums(a, acc, index, gradient);
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::flushMtbdSweepRow(int r) {
    MtbdExtinctionSweep& sweep = gMtbdExtinctionSweep;
    const int d = kStateCount;
    sweep.rowNonzero[r] = 0;
    if (!sweep.sweepSlope) return;
    const double* row = &gMtbdSlopeSources[(size_t) r * d];
    bool any = false;
    for (int k = 0; k < d && !any; k++) any = row[k] != 0.0;
    if (!any) return;
    const int node = getMtbdSlopeNode(r);
    const int epoch = getMtbdSlopeEpoch(r);
    const double* atNode = &gMtbdEGrid[(size_t) node * kStateCount];
    double* shift = &sweep.rowShift[(size_t) r * d];
    calcMtbdGeneratorShift(epoch, atNode, shift);
    multiplyMtbdGeneratorTransposed(epoch, atNode, shift, row, &sweep.rowTransposed[(size_t) r * d]);
    sweep.rowNode[r] = node;
    sweep.rowEpoch[r] = epoch;
    sweep.rowNonzero[r] = 1;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::sweepMtbdStep(int n) {
    MtbdExtinctionSweep& sweep = gMtbdExtinctionSweep;
    const int d = kStateCount;
    const size_t at = (size_t) n - 1;
    const double upper = gMtbdNodeAge[n];
    const double h = upper - gMtbdNodeAge[n - 1];
    sweep.stepH[at] = h;
    sweep.stepSkip[at] = h <= 0.0 ? 1 : 0;
    if (h <= 0.0) return;
    const int epoch = mtbdGetEpochIndex(gMtbdChangeTimes.data(), kMtbdEpochCount, upper - 0.5 * h);
    sweep.stepEpoch[at] = epoch;
    double* e = &sweep.stageE[at * 3 * d];
    getMtbdExtinction(upper, e);
    getMtbdExtinction(upper - 0.5 * h, e + d);
    getMtbdExtinction(upper - h, e + 2 * d);
    if (!sweep.stageShift.empty()) {
        double* s = &sweep.stageShift[at * 3 * d];
        for (int j = 0; j < 3; j++) calcMtbdGeneratorShift(epoch, e + j * d, s + j * d);
    }
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::addMtbdSweepPoint(int n, double* state) {
    if (!kMtbdPointSourcesValid) return;
    const int d = kStateCount;
    const MtbdExtinctionSweep& sweep = gMtbdExtinctionSweep;
    double* at = &gMtbdPointSources[(size_t) n * d];
    const bool own = sweep.rowNonzero[n] != 0;
    const int b = sweep.boundaryRow[n];
    const bool boundary = b >= 0 && sweep.rowNonzero[b] != 0;
    const double* t0 = &sweep.rowTransposed[(size_t) n * d];
    const double* t1 = boundary ? &sweep.rowTransposed[(size_t) b * d] : t0;
    for (int j = 0; j < d; j++) {
        double v = at[j];
        if (own) v += t0[j];
        if (boundary) v += t1[j];
        at[j] = v;
        if (state != NULL) state[j] += v;
    }
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::updateMtbdTable(const MtbdExtinctionGrid* grid, const double* pieceAges,
                                                        const int* pieceSteps, const int* pieceEpochs,
                                                        const double* changeTimes, const MtbdRateBuffers* rates) {
    if constexpr (!std::is_same_v<REALTYPE, double>) {
        return denseMatricesOnDemand() ? BEAGLE_ERROR_NO_IMPLEMENTATION : BEAGLE_ERROR_GENERAL;
    } else {
        if (denseMatricesOnDemand()) return BEAGLE_ERROR_NO_IMPLEMENTATION;
        int rc = updateMtbdExtinction(grid, pieceAges, pieceSteps, pieceEpochs, changeTimes, rates);
        if (rc == BEAGLE_SUCCESS) rc = updateMtbdFlowCells();
        if (rc == BEAGLE_SUCCESS) rc = updateMtbdFlowTable();
        return rc;
    }
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::updateMtbdFlowCells() {
    if (!kMtbdAllocated) return BEAGLE_ERROR_GENERAL;
    if (!kMtbdExtinctionValid) return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    dropMtbdTable();
    MtbdTableLayout plannedLayout;
    const int status = calcMtbdTableLayout(plannedLayout);
    if (status != BEAGLE_SUCCESS) return status;
    if ((kMtbdPlan.diagonalSlope != 0) != plannedLayout.slopeDiagonal) return BEAGLE_ERROR_OUT_OF_RANGE;
    if (plannedLayout.nodeCount > kMtbdNodeCapacity) {
        kMtbdNeededNodes = plannedLayout.nodeCount;
        kMtbdNeededBlocks = plannedLayout.blockCount;
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    const bool keeping = kMtbdArithmetic != BEAGLE_MTBD_ARITHMETIC_REFERENCE;
    const int set = setMtbdTableLayout(plannedLayout, keeping);
    if (set != BEAGLE_SUCCESS) return BEAGLE_ERROR_GENERAL;
    if (kStateCount != gMtbdLayout.typeCount) return BEAGLE_ERROR_GENERAL;
    const MtbdTableLayout& layout = gMtbdLayout;
    gMtbdNodeBlock.assign((size_t) layout.nodeCount, 0);
    for (int b = 0; b < layout.blockCount; b++) {
        for (int j = 0; j <= layout.blockCells[b]; j++) gMtbdNodeBlock[(size_t) layout.blockFirstNode[b] + j] = b;
    }
    gMtbdCellStatus.assign((size_t) layout.nodeCount, BEAGLE_SUCCESS);
    prepareMtbdThreads();

    const MtbdTableIndexPlan& plan = kMtbdPlan;
    const int d = kStateCount;
    const size_t dd = (size_t) d * d;
    const std::vector<double> zero(dd, 0.0);
    const int nodes = layout.nodeCount;
    const int cells = layout.cellCount;
    const int threads = kMtbdThreadCount;
    const int cellChunk = getMtbdChunk(cells);
    int failed = -1;
#pragma omp parallel num_threads(threads) if(threads > 1)
    {
        MtbdThreadData& w = gMtbdThreadData[getMtbdThreadNumber()];
#pragma omp for schedule(static)
        for (int n = 0; n < nodes; n++) updateMtbdTableNode(gMtbdNodeBlock[n], n, w);
#pragma omp for schedule(dynamic, cellChunk)
        for (int c = 0; c < cells; c++) {
            gMtbdCellStatus[c] = updateMtbdCell(c, w);
            if (keeping && !gMtbdCellEigen[layout.cellNode[c]]) resetMtbdEigenSystem(layout.cellNode[c]);
        }
#pragma omp single
        {
            for (int c = 0; c < cells && failed < 0; c++) {
                if (gMtbdCellStatus[c] != BEAGLE_SUCCESS) failed = c;
            }
        }
        if (failed < 0) {
#pragma omp for schedule(static)
            for (int c = 0; c < cells; c++) {
                const int n = layout.cellNode[c];
                if (gMtbdCellEigen[n]) {
#pragma omp critical(beagleMtbdSetEigen)
                    gEigenDecomposition->setEigenDecomposition(plan.eigenIndexBase + n, &gMtbdEigenVectors[n * dd],
                                                               &gMtbdInverseEigenVectors[n * dd],
                                                               &gMtbdEigenValues[n * 2 * d]);
                }
                writeMtbdMatrix(plan.propagatorMatrixBase + 2 * n, &gMtbdCellM[n * dd]);
                writeMtbdMatrix(plan.propagatorMatrixBase + 2 * n + 1, &gMtbdCellMInverse[n * dd]);
            }
#pragma omp for schedule(static)
            for (int n = 0; n < nodes; n++) {
                writeMtbdMatrix(plan.generatorMatrixBase + 2 * n, &gMtbdNodeA[n * dd]);
                writeMtbdMatrix(plan.generatorMatrixBase + 2 * n + 1,
                                gMtbdLayout.derivatives == 2 ? &gMtbdNodeASlope[n * dd] : &zero[0]);
            }
        }
    }
    if (failed >= 0) return gMtbdCellStatus[failed];
    kMtbdTableValid = true;
    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::updateMtbdFlowTable() {
    if (!kMtbdAllocated) return BEAGLE_ERROR_GENERAL;
    if (!kMtbdTableValid) return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    const MtbdTableLayout& layout = gMtbdLayout;
    prepareMtbdThreads();
    const MtbdTableIndexPlan& plan = kMtbdPlan;
    const int d = kStateCount;
    const size_t dd = (size_t) d * d;
    const int nodes = layout.nodeCount;
    const int blocks = layout.blockCount;
    const int threads = kMtbdThreadCount;
#pragma omp parallel num_threads(threads) if(threads > 1)
    {
        MtbdThreadData& w = gMtbdThreadData[getMtbdThreadNumber()];
        double* first = &w.matrix[0];
        double* second = &w.matrix[dd];
#pragma omp for schedule(dynamic, 1)
        for (int b = 0; b < blocks; b++) updateMtbdBlockProducts(b);
#pragma omp for schedule(static)
        for (int n = 0; n < nodes; n++) updateMtbdNodeLevels(gMtbdNodeBlock[n], n, first, second);
#pragma omp for schedule(static)
        for (int n = 0; n < nodes; n++) {
            for (int k = 0; k <= gMtbdLayout.derivatives; k++) {
                writeMtbdMatrix(plan.forwardProductMatrixBase + plan.levelCount * n + k, &gMtbdF[k][(size_t) n * dd]);
                writeMtbdMatrix(plan.inverseProductMatrixBase + plan.levelCount * n + k, &gMtbdG[k][(size_t) n * dd]);
            }
        }
    }
    dropMtbdPasses();
    resetMtbdRows();
    kMtbdProductsValid = true;
    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdTableLayout(MtbdTableLayout& out) const {
    const double maxAge = kMtbdMaxAge;
    const int d = kStateCount;
    out.typeCount = d;
    out.derivatives = kMtbdDerivatives;
    out.slopeDiagonal = !kMtbdCladogenetic;
    out.maxAge = maxAge;
    out.magnusOrder = kMtbdMagnusOrder;

    double sigma = 0.0;
    for (size_t k = 0; k < gMtbdTotalRate.size(); k++) {
        if (gMtbdTotalRate[k] > sigma) sigma = gMtbdTotalRate[k];
    }
    out.sigmaMax = sigma;
    if (!(sigma > 0.0) || std::isinf(sigma)) return BEAGLE_ERROR_FLOATING_POINT;
    const double cellLength = kMtbdCellRateTime / sigma;
    const double blockLength = kMtbdBlockRateTime / sigma;
    out.cellLength = cellLength;
    out.blockLength = blockLength;

    std::vector<double> changes((size_t) (kMtbdEpochCount > 1 ? kMtbdEpochCount - 1 : 1));
    changes.resize((size_t) mtbdGetBoundariesWithin(gMtbdChangeTimes.data(), kMtbdEpochCount, 0.0, maxAge,
                                                    &changes[0]));
    const int changeCount = (int) changes.size();
    double bound = 0.0;
    for (int s = 0; s <= changeCount; s++) {
        const double length = (s == changeCount ? maxAge : changes[s]) - (s == 0 ? 0.0 : changes[s - 1]);
        const double blocks = mtbdJavaMax(1.0, std::ceil(length / blockLength));
        const double cells = mtbdJavaMax(1.0, std::ceil(length / blocks / cellLength)) + 1.0;
        bound += blocks * (cells + 1.0);
    }
    out.nodeBound = bound;
    const long long MTBD_MAX_TABLE_BYTES = 1LL << 29;
    if (!(bound * (176.0 * d * d + 16.0 * d + 760.0) <= (double) MTBD_MAX_TABLE_BYTES)) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }

    int blocks = 0;
    std::vector<double> segmentStart(changeCount + 1);
    std::vector<double> segmentEnd(changeCount + 1);
    std::vector<int> segmentBlocks(changeCount + 1);
    for (int s = 0; s <= changeCount; s++) {
        segmentStart[s] = s == 0 ? 0.0 : changes[s - 1];
        segmentEnd[s] = s == changeCount ? maxAge : changes[s];
        segmentBlocks[s] = std::max(1, mtbdJavaInt(std::ceil((segmentEnd[s] - segmentStart[s]) / blockLength)));
        blocks += segmentBlocks[s];
    }

    out.blockCount = blocks;
    out.blockStart.assign(blocks, 0.0);
    out.blockEnd.assign(blocks, 0.0);
    out.blockStep.assign(blocks, 0.0);
    out.blockCells.assign(blocks, 0);
    out.blockFirstNode.assign(blocks, 0);
    out.blockEpoch.assign(blocks, 0);
    int b = 0;
    int nodes = 0;
    for (int s = 0; s <= changeCount; s++) {
        const double width = (segmentEnd[s] - segmentStart[s]) / segmentBlocks[s];
        for (int k = 0; k < segmentBlocks[s]; k++) {
            out.blockStart[b] = segmentStart[s] + k * width;
            out.blockEnd[b] = k == segmentBlocks[s] - 1 ? segmentEnd[s] : segmentStart[s] + (k + 1) * width;
            const double length = out.blockEnd[b] - out.blockStart[b];
            out.blockEpoch[b] = mtbdGetEpochIndex(gMtbdChangeTimes.data(), kMtbdEpochCount,
                                                  0.5 * (out.blockStart[b] + out.blockEnd[b]));
            out.blockCells[b] = std::max(1, mtbdJavaInt(std::ceil(length / cellLength)));
            out.blockStep[b] = length / out.blockCells[b];
            out.blockFirstNode[b] = nodes;
            const long long next = (long long) nodes + out.blockCells[b] + 1;
            if ((double) next > bound) return BEAGLE_ERROR_GENERAL;
            nodes = (int) next;
            b++;
        }
    }

    out.nodeCount = nodes;
    out.nodeAge.assign(nodes, 0.0);
    int cells = 0;
    for (b = 0; b < blocks; b++) {
        const double h = out.blockStep[b];
        const int base = out.blockFirstNode[b];
        const int blockCells = out.blockCells[b];
        for (int j = 0; j <= blockCells; j++) {
            out.nodeAge[base + j] = j == blockCells ? out.blockEnd[b] : out.blockStart[b] + j * h;
        }
        cells += blockCells;
    }

    out.cellCount = cells;
    out.cellNode.assign(cells, 0);
    out.cellBlock.assign(cells, 0);
    int at = 0;
    for (b = 0; b < blocks; b++) {
        for (int j = 0; j < out.blockCells[b]; j++) {
            out.cellNode[at] = out.blockFirstNode[b] + j;
            out.cellBlock[at++] = b;
        }
    }
    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::setMtbdTableLayout(const MtbdTableLayout& from, bool keepArrays) {
    const bool fresh = !keepArrays || !kMtbdLayoutValid || from.typeCount != gMtbdLayout.typeCount
                       || from.derivatives != gMtbdLayout.derivatives || from.magnusOrder != gMtbdLayout.magnusOrder
                       || from.slopeDiagonal != gMtbdLayout.slopeDiagonal || from.blockCount != gMtbdLayout.blockCount
                       || from.nodeCount != gMtbdLayout.nodeCount || from.cellCount != gMtbdLayout.cellCount
                       || from.blockCells != gMtbdLayout.blockCells
                       || from.blockFirstNode != gMtbdLayout.blockFirstNode;
    if (fresh) {
        kMtbdLayoutValid = false;
        if (from.typeCount < 1 || from.blockCount < 1 || from.nodeCount < 2
            || (from.derivatives != 1 && from.derivatives != 2)
            || (from.magnusOrder != 4 && from.magnusOrder != 6)) {
            return BEAGLE_ERROR_GENERAL;
        }
    }
    gMtbdLayout = from;
    if (fresh) {
        const int d = gMtbdLayout.typeCount;
        const int dd = d * d;
        const int derivatives = gMtbdLayout.derivatives;
        const size_t nodes = (size_t) gMtbdLayout.nodeCount;
        gMtbdNodeE.assign(nodes * d, 0.0);
        gMtbdNodeSlope.assign(nodes * d, 0.0);
        gMtbdNodeA.assign(nodes * dd, 0.0);
        gMtbdNodeASlope.assign(derivatives == 2 ? nodes * dd : 0, 0.0);
        for (int k = 0; k < 3; k++) {
            gMtbdF[k].assign(k <= derivatives ? nodes * dd : 0, 0.0);
            gMtbdG[k].assign(k <= derivatives ? nodes * dd : 0, 0.0);
            gMtbdFT[k].assign(d >= 3 && k <= derivatives ? nodes * dd : 0, 0.0);
            gMtbdGT[k].assign(d >= 3 && k <= derivatives ? nodes * dd : 0, 0.0);
        }
        gMtbdCellM.assign(nodes * dd, 0.0);
        gMtbdCellMInverse.assign(nodes * dd, 0.0);
        gMtbdCellOmega.assign(nodes * dd, 0.0);
        gMtbdGaussAge.assign(nodes * kMtbdGaussPoints, 0.0);
        gMtbdGaussE.assign(nodes * kMtbdGaussPoints * d, 0.0);
        gMtbdGaussA.assign(nodes * kMtbdGaussPoints * dd, 0.0);
        gMtbdEigenValues.assign(nodes * 2 * d, 0.0);
        gMtbdEigenVectors.assign(nodes * dd, 0.0);
        gMtbdInverseEigenVectors.assign(nodes * dd, 0.0);
        gMtbdCellRoute.assign(nodes, (int) kMtbdRouteNone);
        gMtbdCellEigen.assign(nodes, 0);
    }
    kMtbdLowerMonotone = true;
    kMtbdUpperMonotone = true;
    for (int b = 0; b + 1 < gMtbdLayout.blockCount; b++) {
        if (!(gMtbdLayout.blockStart[b] <= gMtbdLayout.blockStart[b + 1])) kMtbdLowerMonotone = false;
        if (!(gMtbdLayout.blockEnd[b] <= gMtbdLayout.blockEnd[b + 1])) kMtbdUpperMonotone = false;
    }
    kMtbdLayoutValid = true;
    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::findMtbdLowerBlock(double age) const {
    const int count = gMtbdLayout.blockCount;
    if (!kMtbdLowerMonotone) {
        int b = 0;
        while (b + 1 < count && gMtbdLayout.blockStart[b + 1] <= age) b++;
        return b;
    }
    int low = 0, high = count - 1;
    while (low < high) {
        const int middle = low + (high - low) / 2;
        if (gMtbdLayout.blockStart[middle + 1] <= age) low = middle + 1; else high = middle;
    }
    return low;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::findMtbdUpperBlock(double age) const {
    const int count = gMtbdLayout.blockCount;
    if (!kMtbdUpperMonotone) {
        int b = 0;
        while (b + 1 < count && gMtbdLayout.blockEnd[b] < age) b++;
        return b;
    }
    int low = 0, high = count - 1;
    while (low < high) {
        const int middle = low + (high - low) / 2;
        if (gMtbdLayout.blockEnd[middle] < age) low = middle + 1; else high = middle;
    }
    return low;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::getMtbdLastNode(int block) const {
    return gMtbdLayout.blockFirstNode[block] + gMtbdLayout.blockCells[block];
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::locateMtbdCell(int block, double age, double weights[2][3]) const {
    const double h = gMtbdLayout.blockStep[block];
    const double x = (age - gMtbdLayout.blockStart[block]) / h;
    const int cells = gMtbdLayout.blockCells[block];
    int cell = mtbdJavaInt(std::floor(x));
    if (cell < 0) cell = 0;
    if (cell > cells - 1) cell = cells - 1;
    double theta = x - cell;
    if (theta < 0.0) theta = 0.0;
    if (theta > 1.0) theta = 1.0;
    if (gMtbdLayout.derivatives == 1) {
        double cubic[4];
        mtbdCalcHermiteWeights(theta, cubic);
        weights[0][0] = cubic[0];
        weights[0][1] = cubic[2];
        weights[1][0] = cubic[1];
        weights[1][1] = cubic[3];
    } else {
        const double t2 = theta * theta;
        const double t3 = t2 * theta;
        const double t4 = t3 * theta;
        const double t5 = t4 * theta;
        weights[0][0] = 1.0 - 10.0 * t3 + 15.0 * t4 - 6.0 * t5;
        weights[0][1] = theta - 6.0 * t3 + 8.0 * t4 - 3.0 * t5;
        weights[0][2] = 0.5 * (t2 - 3.0 * t3 + 3.0 * t4 - t5);
        weights[1][0] = 10.0 * t3 - 15.0 * t4 + 6.0 * t5;
        weights[1][1] = -4.0 * t3 + 7.0 * t4 - 3.0 * t5;
        weights[1][2] = 0.5 * (t3 - 2.0 * t4 + t5);
    }
    return gMtbdLayout.blockFirstNode[block] + cell;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::resetMtbdEigenSystem(int n) {
    const int d = kStateCount;
    const int dd = d * d;
    const size_t square = (size_t) n * dd;
    const size_t pair = (size_t) n * 2 * d;
    for (int k = 0; k < dd; k++) {
        gMtbdEigenVectors[square + k] = 0.0;
        gMtbdInverseEigenVectors[square + k] = 0.0;
    }
    for (int k = 0; k < 2 * d; k++) gMtbdEigenValues[pair + k] = 0.0;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::updateMtbdTableNode(int block, int node, MtbdThreadData& w) {
    const int d = kStateCount;
    const int dd = d * d;
    const size_t at = (size_t) node;
    double* nodeE = &gMtbdNodeE[at * d];
    double* nodeSlope = &gMtbdNodeSlope[at * d];
    double* nodeA = &gMtbdNodeA[at * dd];
    double* nodeASlope = gMtbdLayout.derivatives == 2 ? &gMtbdNodeASlope[at * dd] : &w.matrix[0];
    const int epoch = gMtbdLayout.blockEpoch[block];
    getMtbdExtinction(gMtbdLayout.nodeAge[node], nodeE);
    calcMtbdGenerator(epoch, 1.0, nodeE, nodeA);
    if (gMtbdLayout.derivatives == 2) {
        calcMtbdExtinctionDerivative(nodeE, epoch, nodeSlope);
        calcMtbdGenerator(epoch, 0.0, nodeSlope, nodeASlope);
    } else {
        for (int t = 0; t < d; t++) nodeSlope[t] = 0.0;
    }
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::updateMtbdCell(int c, MtbdThreadData& w) {
    const int d = kStateCount;
    const int dd = d * d;
    const size_t points = (size_t) kMtbdGaussPoints;
    const size_t n = (size_t) gMtbdLayout.cellNode[c];
    calcMtbdCellOmega(c, w, &gMtbdGaussAge[n * points], &gMtbdGaussE[n * points * d], &gMtbdGaussA[n * points * dd],
                      &gMtbdCellOmega[n * dd]);
    return decomposeMtbdCell((int) n, w);
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::decomposeMtbdCell(int n, MtbdThreadData& w) {
    const int d = kStateCount;
    const int dd = d * d;
    if (!kMtbdLayoutValid) return BEAGLE_ERROR_GENERAL;
    if (n < 0 || n >= gMtbdLayout.nodeCount) return BEAGLE_ERROR_GENERAL;
    const size_t at = (size_t) n;
    int route = kMtbdRouteNone;
    const int status = checkMtbdCell(&gMtbdCellOmega[at * dd], &route, &gMtbdEigenVectors[at * dd],
                                     &gMtbdInverseEigenVectors[at * dd], &gMtbdEigenValues[at * 2 * d],
                                     &gMtbdCellM[at * dd], &gMtbdCellMInverse[at * dd], w);
    gMtbdCellRoute[at] = route;
    gMtbdCellEigen[at] = isMtbdEigenRoute(route) ? 1 : 0;
    return status;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdGaussAges(int cell, double* gaussAge) const {
    const int n = gMtbdLayout.cellNode[cell];
    const double h = gMtbdLayout.blockStep[gMtbdLayout.cellBlock[cell]];
    const double lower = gMtbdLayout.nodeAge[n];
    for (int q = 0; q < kMtbdGaussPoints; q++) gaussAge[q] = lower + kMtbdGaussNodes[q] * h;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdCellOmega(int cell, MtbdThreadData& w, double* gaussAge,
                                                          double* gaussE, double* gaussA, double* omega) {
    const int d = kStateCount;
    const int block = gMtbdLayout.cellBlock[cell];
    const int epoch = gMtbdLayout.blockEpoch[block];
    const double h = gMtbdLayout.blockStep[block];
    calcMtbdGaussAges(cell, gaussAge);
    for (int q = 0; q < kMtbdGaussPoints; q++) {
        getMtbdExtinction(gaussAge[q], gaussE + (size_t) q * d);
        calcMtbdGenerator(epoch, 1.0, gaussE + (size_t) q * d, gaussA + (size_t) q * d * d);
    }
    calcMtbdMagnusExponent(h, gaussA, omega, w);
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::updateMtbdBlockProducts(int b) {
    const int d = kStateCount;
    const int dd = d * d;
    const int base = gMtbdLayout.blockFirstNode[b];
    const int cells = gMtbdLayout.blockCells[b];

    setMtbdIdentity(&gMtbdF[0][(size_t) base * dd]);
    setMtbdIdentity(&gMtbdG[0][(size_t) base * dd]);
    for (int j = 0; j < cells; j++) {
        const int n = base + j;
        mtbdMultiply(&gMtbdCellM[(size_t) n * dd], &gMtbdF[0][(size_t) n * dd], &gMtbdF[0][(size_t) (n + 1) * dd], d);
        mtbdMultiply(&gMtbdG[0][(size_t) n * dd], &gMtbdCellMInverse[(size_t) n * dd],
                     &gMtbdG[0][(size_t) (n + 1) * dd], d);
    }
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::updateMtbdNodeLevels(int b, int n, double* prod, double* oth) {
    const int d = kStateCount;
    const int dd = d * d;
    const int derivatives = gMtbdLayout.derivatives;
    const double h = gMtbdLayout.blockStep[b];
    const double* a = &gMtbdNodeA[(size_t) n * dd];
    mtbdMultiply(a, &gMtbdF[0][(size_t) n * dd], prod, d);
    multiplyMtbdScalar(prod, h, &gMtbdF[1][(size_t) n * dd]);
    mtbdMultiply(&gMtbdG[0][(size_t) n * dd], a, oth, d);
    multiplyMtbdScalar(oth, -h, &gMtbdG[1][(size_t) n * dd]);
    if (derivatives == 2) {
        const double* slope = &gMtbdNodeASlope[(size_t) n * dd];
        const double h2 = h * h;
        double* f2 = &gMtbdF[2][(size_t) n * dd];
        mtbdMultiply(a, prod, f2, d);
        multiplyMtbdSlopeLeft(slope, &gMtbdF[0][(size_t) n * dd], prod);
        const int count = dd;
        for (int k = 0; k < count; k++) f2[k] = h2 * (f2[k] + prod[k]);
        double* g2 = &gMtbdG[2][(size_t) n * dd];
        mtbdMultiply(oth, a, g2, d);
        multiplyMtbdSlopeRight(&gMtbdG[0][(size_t) n * dd], slope, prod);
        for (int k = 0; k < count; k++) g2[k] = h2 * (g2[k] - prod[k]);
    }
    const int dim = d;
    for (int k = 0; dim >= 3 && k <= derivatives; k++) {
        const double* fk = &gMtbdF[k][(size_t) n * dd];
        const double* gk = &gMtbdG[k][(size_t) n * dd];
        double* fkT = &gMtbdFT[k][(size_t) n * dd];
        double* gkT = &gMtbdGT[k][(size_t) n * dd];
        for (int i = 0; i < dim; i++) {
            for (int j = 0; j < dim; j++) {
                fkT[j * dim + i] = fk[i * dim + j];
                gkT[j * dim + i] = gk[i * dim + j];
            }
        }
    }
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::readMtbdTable(bool forward, int cell, const double w[2][3], const double* in,
                                                      double* out) const {
    const int d = kStateCount;
    const int dd = d * d;
    const int derivatives = gMtbdLayout.derivatives;
    if (d >= 3) {
        const std::vector<double>* tabT = forward ? gMtbdFT : gMtbdGT;
        const double* matrices[6];
        double weights[6];
        int count = 0;
        for (int s = 0; s < 2; s++) {
            for (int k = 0; k <= derivatives; k++) {
                if (w[s][k] == 0.0) continue;
                matrices[count] = &tabT[k][((size_t) cell + s) * dd];
                weights[count++] = w[s][k];
            }
        }
        mtbdRead(matrices, weights, count, in, out, d);
        return;
    }
    const std::vector<double>* tab = forward ? gMtbdF : gMtbdG;
    for (int i = 0; i < d; i++) out[i] = 0.0;
    for (int s = 0; s < 2; s++) {
        for (int k = 0; k <= derivatives; k++) {
            const double weight = w[s][k];
            if (weight == 0.0) continue;
            const double* mat = &tab[k][((size_t) cell + s) * dd];
            for (int i = 0; i < d; i++) {
                const int row = i * d;
                double sum = 0.0;
                for (int l = 0; l < d; l++) sum += mat[row + l] * in[l];
                out[i] += weight * sum;
            }
        }
    }
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::multiplyMtbdRows(const double* mat, const double* in, double* out) const {
    const int d = kStateCount;
    for (int i = 0; i < d; i++) {
        const int row = i * d;
        double sum = 0.0;
        for (int l = 0; l < d; l++) sum += mat[row + l] * in[l];
        out[i] = sum;
    }
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::propagateMtbdBranch(double lower, double upper, const double* in, double* out,
                                                            MtbdBranchRecord* record) const {
    const int d = kStateCount;
    if (!(upper > lower)) {
        record->identity = true;
        for (int i = 0; i < d; i++) out[i] = in[i];
        return;
    }
    record->identity = false;
    record->lowerBlock = findMtbdLowerBlock(lower);
    record->upperBlock = findMtbdUpperBlock(upper);
    liftMtbdBranch(record->lowerBlock, record->upperBlock, lower, in, record);
    record->upperCell = locateMtbdCell(record->upperBlock, upper, record->upperWeights);
    readMtbdTable(true, record->upperCell, record->upperWeights, &record->x[0], out);
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::liftMtbdBranch(int lowerBlock, int upperBlock, double lower, const double* in,
                                                      MtbdBranchRecord* record) const {
    const int d = kStateCount;
    const int dd = d * d;
    const int crossings = upperBlock - lowerBlock;
    record->crossings = crossings;
    if ((int) record->x.size() < d) record->x.assign(d, 0.0);
    if ((int) record->y.size() < d) record->y.assign(d, 0.0);
    if (crossings > 0 && record->crossingInputs.size() < (size_t) crossings * d) {
        record->crossingInputs.assign((size_t) crossings * d, 0.0);
    }
    double* x = &record->x[0];
    double* y = &record->y[0];
    const int lowerCell = locateMtbdCell(lowerBlock, lower, record->lowerWeights);
    record->lowerCell = lowerCell;
    readMtbdTable(false, lowerCell, record->lowerWeights, in, x);
    for (int c = 0; c < crossings; c++) {
        double* entering = &record->crossingInputs[(size_t) c * d];
        for (int i = 0; i < d; i++) entering[i] = x[i];
        const int last = getMtbdLastNode(lowerBlock + c);
        if (d >= 3) mtbdMultiplyVector(&gMtbdFT[0][(size_t) last * dd], x, y, d);
        else multiplyMtbdRows(&gMtbdF[0][(size_t) last * dd], x, y);
        for (int i = 0; i < d; i++) x[i] = y[i];
    }
    return lowerCell;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::setMtbdIdentity(double* out) const {
    const int d = kStateCount;
    const int dd = d * d;
    const int n = dd;
    for (int k = 0; k < n; k++) out[k] = 0.0;
    for (int i = 0; i < d; i++) out[i * d + i] = 1.0;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::multiplyMtbdScalar(const double* in, double factor, double* out) const {
    const int d = kStateCount;
    const int dd = d * d;
    const int n = dd;
    for (int k = 0; k < n; k++) out[k] = factor * in[k];
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::multiplyMtbdSlopeLeft(const double* slope, const double* b, double* out) const {
    const int d = kStateCount;
    const int dim = d;
    if (!gMtbdLayout.slopeDiagonal) {
        mtbdMultiply(slope, b, out, dim);
        return;
    }
    for (int i = 0; i < dim; i++) {
        const double s = slope[i * dim + i];
        const int row = i * dim;
        for (int j = 0; j < dim; j++) out[row + j] = s * b[row + j];
    }
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::multiplyMtbdSlopeRight(const double* a, const double* slope,
                                                               double* out) const {
    const int d = kStateCount;
    const int dim = d;
    if (!gMtbdLayout.slopeDiagonal) {
        mtbdMultiply(a, slope, out, dim);
        return;
    }
    for (int i = 0; i < dim; i++) {
        const int row = i * dim;
        for (int j = 0; j < dim; j++) out[row + j] = a[row + j] * slope[j * dim + j];
    }
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::allocateMtbdRows(int rows) {
    const int d = kStateCount;
    if (d < 1 || rows < 1) return BEAGLE_ERROR_OUT_OF_RANGE;
    kMtbdRowCount = rows;
    const size_t n = (size_t) rows;
    gMtbdDensity.assign(n * d, 0.0);
    gMtbdScale.assign(n, 0.0);
    gMtbdLogNorm.assign(n, 0.0);
    gMtbdTop.assign(n * d, 0.0);
    gMtbdHasBranch.assign(n, 0);
    gMtbdBranchLower.assign(n, 0.0);
    gMtbdBranchUpper.assign(n, 0.0);
    gMtbdBranches.assign(n, MtbdBranchRecord());
    gMtbdRowLogL.assign(n, std::numeric_limits<double>::quiet_NaN());
    gMtbdAdjoint.assign(n * d, 0.0);
    gMtbdHasAdjoint.assign(n, 0);
    gMtbdRowValid.assign(n, 0);
    gMtbdRowKind.assign(n, 0);
    gMtbdRowAge.assign(n, 0.0);
    gMtbdRowChildAge.assign(2 * n, 0.0);
    gMtbdSegments.clear();
    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::resetMtbdRows() {
    std::fill(gMtbdRowValid.begin(), gMtbdRowValid.end(), (unsigned char) 0);
}

BEAGLE_CPU_TEMPLATE
bool BeagleCPUImpl<BEAGLE_CPU_GENERIC>::isMtbdRowValid(int row) const {
    return isMtbdRowInRange(row) && gMtbdRowValid[row] != 0;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::updateMtbdOperation(const MtbdOperationRecord& op,
                                                           MtbdThreadData& w) {
    const int d = kStateCount;
    if (d < 1 || gMtbdLayout.typeCount != d) return BEAGLE_ERROR_OUT_OF_RANGE;
    if (!isMtbdRowInRange(op.node) || op.epoch < 0 || op.epoch >= kMtbdEpochCount) return BEAGLE_ERROR_OUT_OF_RANGE;
    double* result = &w.passTarget[0];
    int rc;
    switch (op.kind) {
        case BEAGLE_MTBD_NODE_TIP:
        case BEAGLE_MTBD_NODE_TIP_PRESENT:
            rc = calcMtbdTipDensity(op, result, w);
            break;
        case BEAGLE_MTBD_NODE_SAMPLED_ANCESTOR:
            rc = calcMtbdSampledAncestorDensity(op, result);
            break;
        case BEAGLE_MTBD_NODE_BIRTH:
            rc = calcMtbdBirthDensity(op, result);
            break;
        default:
            rc = BEAGLE_ERROR_OUT_OF_RANGE;
            break;
    }
    if (rc != BEAGLE_SUCCESS) return rc;
    double* density = &gMtbdDensity[(size_t) op.node * d];
    for (int i = 0; i < d; i++) density[i] = result[i];
    rescaleMtbdRow(density, op.node);
    gMtbdRowValid[op.node] = 1;
    gMtbdRowKind[op.node] = (unsigned char) op.kind;
    gMtbdRowAge[op.node] = op.age;
    gMtbdRowChildAge[2 * (size_t) op.node] = op.childAge[0];
    gMtbdRowChildAge[2 * (size_t) op.node + 1] = op.childAge[1];
    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdTipDensity(const MtbdOperationRecord& op,
                                                          double* result,
                                                          MtbdThreadData& w) {
    const int d = kStateCount;
    const int epoch = op.epoch;
    for (int i = 0; i < d; i++) result[i] = 0.0;
    if (op.allowed != NULL) {
        if (op.kind == BEAGLE_MTBD_NODE_TIP_PRESENT) {
            for (int i = 0; i < d; i++) {
                if (op.allowed[i] == 0.0) continue;
                result[i] = gMtbdRho[i];
            }
            return BEAGLE_SUCCESS;
        }
        double* local = &w.passE[0];
        readMtbdExtinction(op.age, local);
        for (int i = 0; i < d; i++) {
            if (op.allowed[i] == 0.0) continue;
            double removal = gMtbdRemoval[(size_t) epoch * kStateCount + i];
            result[i] = (removal + local[i] * (1.0 - removal))
                    * gMtbdSampling[(size_t) epoch * kStateCount + i];
        }
        return BEAGLE_SUCCESS;
    }
    const int type = op.type;
    if (type < 0 || type >= d) return BEAGLE_ERROR_OUT_OF_RANGE;
    if (op.kind == BEAGLE_MTBD_NODE_TIP_PRESENT) {
        result[type] = gMtbdRho[type];
    } else {
        double removal = gMtbdRemoval[(size_t) epoch * kStateCount + type];
        double* local = &w.passE[0];
        readMtbdExtinction(op.age, local);
        result[type] = (removal + local[type] * (1.0 - removal))
                * gMtbdSampling[(size_t) epoch * kStateCount + type];
    }
    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdSampledAncestorDensity(const MtbdOperationRecord& op,
                                                                      double* result) {
    const int d = kStateCount;
    if (!isMtbdRowInRange(op.child[0])) return BEAGLE_ERROR_GENERAL;
    const double* lifted = propagateMtbdToParent(op, 0);
    const int epoch = op.epoch;
    for (int i = 0; i < d; i++) result[i] = 0.0;
    if (op.allowed != NULL) {
        for (int i = 0; i < d; i++) {
            if (op.allowed[i] == 0.0) continue;
            result[i] = gMtbdSampling[(size_t) epoch * kStateCount + i]
                    * (1.0 - gMtbdRemoval[(size_t) epoch * kStateCount + i])
                    * lifted[i];
        }
        return BEAGLE_SUCCESS;
    }
    const int type = op.type;
    if (type < 0 || type >= d) return BEAGLE_ERROR_OUT_OF_RANGE;
    result[type] = gMtbdSampling[(size_t) epoch * kStateCount + type]
            * (1.0 - gMtbdRemoval[(size_t) epoch * kStateCount + type])
            * lifted[type];
    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdBirthDensity(const MtbdOperationRecord& op,
                                                            double* result) {
    const int d = kStateCount;
    const int epoch = op.epoch;
    if (!isMtbdRowInRange(op.child[0]) || !isMtbdRowInRange(op.child[1])) return BEAGLE_ERROR_GENERAL;
    const double* first = propagateMtbdToParent(op, 0);
    const double* second = propagateMtbdToParent(op, 1);

    for (int i = 0; i < d; i++) {
        result[i] = gMtbdBirth[(size_t) epoch * kStateCount + i] * first[i] * second[i];
    }
    if (!kMtbdCladogenetic) return BEAGLE_SUCCESS;

    for (int i = 0; i < d; i++) {
        double cross = 0.0;
        for (int j = 0; j < d; j++) {
            if (i == j) continue;
            cross += gMtbdCrossBirth[((size_t) epoch * kStateCount + i) * kStateCount + j]
                    * (first[i] * second[j] + first[j] * second[i]);
        }
        result[i] += 0.5 * cross;
    }
    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_TEMPLATE
const double* BeagleCPUImpl<BEAGLE_CPU_GENERIC>::propagateMtbdToParent(const MtbdOperationRecord& op, int child) {
    const int d = kStateCount;
    const int row = op.child[child];
    double* top = &gMtbdTop[(size_t) row * d];
    carryMtbdBranch(row, op.childAge[child], op.age, &gMtbdDensity[(size_t) row * d], top);
    return top;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::carryMtbdBranch(int row, double lower, double upper, const double* in,
                                                        double* top) {
    propagateMtbdBranch(lower, upper, in, top, &gMtbdBranches[row]);
    gMtbdHasBranch[row] = 1;
    gMtbdBranchLower[row] = lower;
    gMtbdBranchUpper[row] = upper;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::rescaleMtbdRow(double* values, int row) {
    const int d = kStateCount;
    gMtbdLogNorm[row] = 0.0;
    double norm = 0.0;
    for (int i = 0; i < d; i++) norm += std::fabs(values[i]);
    gMtbdScale[row] = norm;
    if (norm > 0.0) {
        for (int i = 0; i < d; i++) values[i] /= norm;
        gMtbdLogNorm[row] = std::log(norm);
    }
}

BEAGLE_CPU_TEMPLATE
double BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdTreeLogLikelihood(const MtbdTreeRecord& tree,
                                                                    const MtbdOperationRecord* operations,
                                                                    MtbdThreadData& w) {
    const int d = kStateCount;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    if (d < 1 || gMtbdLayout.typeCount != d || !isMtbdRowInRange(tree.rootNode)
        || tree.nodeCount < 1 || tree.nodeBase < 0 || tree.nodeBase + getMtbdTreeSpan(tree) > kMtbdRowCount
        || tree.rootPrior == NULL) {
        return nan;
    }
    double& kept = gMtbdRowLogL[tree.rootNode];
    kept = nan;

    const double span = mtbdJavaMax(kMtbdMaxAge, mtbdJavaMax(tree.rootAge, tree.originAge));
    if (!(span <= gMtbdLayout.maxAge)) return kept = -std::numeric_limits<double>::infinity();

    const double tolerance = mtbdHeightTolerance(tree.rootAge);
    w.passLeaves.assign((size_t) tree.nodeCount, 0.0);
    for (int k = tree.firstOperation; k < tree.firstOperation + tree.operationCount; k++) {
        const MtbdOperationRecord& op = operations[k];
        const int children = countMtbdChildren(op.kind);
        for (int c = 0; c < children; c++) {
            if (op.childAge[c] > op.age + tolerance) return kept = -std::numeric_limits<double>::infinity();
        }
        const int leaf = op.number >= 0 ? op.number : op.node - tree.nodeBase;
        if (leaf < 0 || leaf >= tree.nodeCount) return nan;
        w.passLeaves[leaf] = gMtbdLogNorm[op.node];
    }
    return calcMtbdRootLogLikelihood(tree, mtbdLogScaleSum(&w.passLeaves[0], tree.nodeCount, w.passSumWork), w, kept);
}

BEAGLE_CPU_TEMPLATE
double BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdTreeLogLikelihoodRows(const MtbdTreeRecord& tree,
                                                                        const int* nodeRows, MtbdThreadData& w) {
    const int d = kStateCount;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    if (d < 1 || gMtbdLayout.typeCount != d || !isMtbdRowValid(tree.rootNode)
        || tree.nodeCount < 1 || nodeRows == NULL || tree.rootPrior == NULL) {
        return nan;
    }
    double& kept = gMtbdRowLogL[tree.rootNode];
    kept = nan;

    const double span = mtbdJavaMax(kMtbdMaxAge, mtbdJavaMax(tree.rootAge, tree.originAge));
    if (!(span <= gMtbdLayout.maxAge)) return kept = -std::numeric_limits<double>::infinity();

    const double tolerance = mtbdHeightTolerance(tree.rootAge);
    w.passLeaves.assign((size_t) tree.nodeCount, 0.0);
    bool ordered = true;
    for (int number = 0; number < tree.nodeCount; number++) {
        const int row = nodeRows[number];
        if (row < 0) continue;
        if (!isMtbdRowValid(row)) return nan;
        const int children = countMtbdChildren(gMtbdRowKind[row]);
        for (int c = 0; c < children; c++) {
            if (gMtbdRowChildAge[2 * (size_t) row + c] > gMtbdRowAge[row] + tolerance) ordered = false;
        }
        w.passLeaves[number] = gMtbdLogNorm[row];
    }
    if (!ordered) return kept = -std::numeric_limits<double>::infinity();
    return calcMtbdRootLogLikelihood(tree, mtbdLogScaleSum(&w.passLeaves[0], tree.nodeCount, w.passSumWork), w, kept);
}

BEAGLE_CPU_TEMPLATE
double BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdRootLogLikelihood(const MtbdTreeRecord& tree,
                                                                    double logScaleFactor, MtbdThreadData& w,
                                                                    double& kept) {
    const int d = kStateCount;
    const double* atRoot = &gMtbdDensity[(size_t) tree.rootNode * d];
    if (tree.originAge > 0.0) {
        kept = carryMtbdToOrigin(tree, atRoot, logScaleFactor, w);
        return kept;
    }
    double sum = 0.0;
    for (int i = 0; i < d; i++) {
        sum += tree.rootPrior[i] * atRoot[i];
    }
    kept = std::log(sum) + logScaleFactor
            + calcMtbdLabelledTreeCorrection(tree.rootPrior, tree.leafCount, tree.sampledAncestorCount,
                                             tree.rootAge, w);
    return kept;
}

BEAGLE_CPU_TEMPLATE
double BeagleCPUImpl<BEAGLE_CPU_GENERIC>::carryMtbdToOrigin(const MtbdTreeRecord& tree, const double* atRoot,
                                                            double logScaleFactor, MtbdThreadData& w) {
    const int d = kStateCount;
    const double originAge = tree.originAge;
    const double rootAge = tree.rootAge;
    if (originAge < rootAge) return -std::numeric_limits<double>::infinity();
    double* stemTop = &gMtbdTop[(size_t) tree.rootNode * d];
    carryMtbdBranch(tree.rootNode, rootAge, originAge, atRoot, stemTop);

    double sum = 0.0;
    double* e = &w.passE[0];
    readMtbdExtinction(originAge, e);
    for (int i = 0; i < d; i++) {
        sum += tree.rootPrior[i] * stemTop[i];
    }
    double extinct = calcMtbdOriginExtinction(tree.rootPrior, e);
    int internalNodeCount = tree.leafCount - tree.sampledAncestorCount - 1;
    if (!tree.survivalConditioned) {
        return std::log(sum) + logScaleFactor
                + internalNodeCount * std::log(2.0)
                - mtbdLnGamma(tree.leafCount + 1);
    }
    return std::log(sum) + logScaleFactor
            + internalNodeCount * std::log(2.0)
            - mtbdLnGamma(tree.leafCount + 1)
            - std::log(1.0 - extinct);
}

BEAGLE_CPU_TEMPLATE
double BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdOriginExtinction(const double* rootPrior, const double* e) const {
    const int d = kStateCount;
    double extinct = 0.0;
    for (int i = 0; i < d; i++) extinct += rootPrior[i] * e[i];
    return extinct;
}

BEAGLE_CPU_TEMPLATE
double BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdLabelledTreeCorrection(const double* rootPrior, int leafCount,
                                                                         int sampledAncestorCount, double rootAge,
                                                                         MtbdThreadData& w) {
    int internalNodeCount = leafCount - sampledAncestorCount - 1;

    double* e = &w.passE[0];
    readMtbdExtinction(rootAge, e);
    int rootEpoch = mtbdGetEpochIndex(gMtbdChangeTimes.data(), kMtbdEpochCount, rootAge);

    double conditionDensity = calcMtbdConditionDensity(rootEpoch, rootPrior, e);

    return internalNodeCount * std::log(2.0)
            - mtbdLnGamma(leafCount + 1)
            - std::log(conditionDensity);
}

BEAGLE_CPU_TEMPLATE
double BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdConditionDensity(int rootEpoch,
                                                                   const double* rootPrior, const double* e) const {
    const int d = kStateCount;
    double conditionDensity = 0.0;
    for (int i = 0; i < d; i++) {
        double surviveI = 1.0 - e[i];
        conditionDensity += gMtbdBirth[(size_t) rootEpoch * kStateCount + i] * rootPrior[i] * surviveI * surviveI;
        if (!kMtbdCladogenetic) continue;
        for (int j = 0; j < d; j++) {
            if (i == j) continue;
            conditionDensity += gMtbdCrossBirth[((size_t) rootEpoch * kStateCount + i) * kStateCount + j]
                    * rootPrior[i] * surviveI * (1.0 - e[j]);
        }
    }
    return conditionDensity;
}

BEAGLE_CPU_TEMPLATE
bool BeagleCPUImpl<BEAGLE_CPU_GENERIC>::isMtbdRowInRange(int row) const {
    return row >= 0 && row < kMtbdRowCount;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::prepareMtbdReverse() {
    std::fill(gMtbdHasAdjoint.begin(), gMtbdHasAdjoint.end(), (unsigned char) 0);
    gMtbdSegments.clear();
    kMtbdReverseNodeCount = gMtbdLayout.nodeCount;
    kMtbdReverseLevelCount = gMtbdLayout.derivatives + 1;
}

BEAGLE_CPU_TEMPLATE
bool BeagleCPUImpl<BEAGLE_CPU_GENERIC>::isMtbdReverseCurrent() const {
    return kMtbdReverseNodeCount == gMtbdLayout.nodeCount && kMtbdReverseLevelCount == gMtbdLayout.derivatives + 1;
}

BEAGLE_CPU_TEMPLATE
bool BeagleCPUImpl<BEAGLE_CPU_GENERIC>::isMtbdReplayCurrent(const MtbdOperationRecord& op, int child) const {
    const int row = op.child[child];
    return isMtbdRowInRange(row) && gMtbdHasBranch[row] != 0 && gMtbdBranchLower[row] == op.childAge[child]
           && gMtbdBranchUpper[row] == op.age;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::seedMtbdTree(const MtbdTreeRecord& tree, MtbdThreadData& w) {
    MtbdJournal& o = w.journal;
    const int d = kStateCount;
    if (d < 1 || gMtbdLayout.typeCount != d || !isMtbdRowInRange(tree.rootNode)
        || tree.rootPrior == NULL || !isMtbdReverseCurrent()) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    const double logL = gMtbdRowLogL[tree.rootNode];
    if (logL != logL || logL == std::numeric_limits<double>::infinity()
        || logL == -std::numeric_limits<double>::infinity()) {
        return BEAGLE_ERROR_FLOATING_POINT;
    }
    if (tree.originAge > 0.0) return seedMtbdOrigin(tree, w, o);
    return seedMtbdRoot(tree, w, o);
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::seedMtbdRoot(const MtbdTreeRecord& tree, MtbdThreadData& w,
                                                    MtbdJournal& o) {
    const int d = kStateCount;
    const bool cladogenetic = kMtbdCladogenetic;
    const double* rootPrior = tree.rootPrior;
    const double* atRoot = &gMtbdDensity[(size_t) tree.rootNode * d];

    double sum = 0.0;
    for (int i = 0; i < d; i++) sum += rootPrior[i] * atRoot[i];

    double* seed = &gMtbdAdjoint[(size_t) tree.rootNode * d];
    for (int i = 0; i < d; i++) seed[i] = rootPrior[i] / sum;
    gMtbdHasAdjoint[tree.rootNode] = 1;

    double rootAge = tree.rootAge;
    int rootEpoch = mtbdGetEpochIndex(gMtbdChangeTimes.data(), kMtbdEpochCount, rootAge);
    double* bufferE = &w.passE[0];
    readMtbdExtinction(rootAge, bufferE);

    double conditionDensity = calcMtbdConditionDensity(rootEpoch, rootPrior, bufferE);

    for (int i = 0; i < d; i++) {
        double survive = 1.0 - bufferE[i];
        addMtbdGradient(o, getMtbdBirthIndex(rootEpoch, i), -(rootPrior[i] * survive * survive / conditionDensity));

        double toExtinction = 2.0 * gMtbdBirth[(size_t) rootEpoch * kStateCount + i]
                * rootPrior[i] * survive;
        if (cladogenetic) {
            for (int j = 0; j < d; j++) {
                if (i == j) continue;
                toExtinction += gMtbdCrossBirth[((size_t) rootEpoch * kStateCount + i) * kStateCount + j]
                        * rootPrior[i] * (1.0 - bufferE[j]);
                toExtinction += gMtbdCrossBirth[((size_t) rootEpoch * kStateCount + j) * kStateCount + i]
                        * rootPrior[j] * (1.0 - bufferE[j]);
                addMtbdGradient(o, getMtbdCrossBirthIndex(rootEpoch, i, j),
                        -(rootPrior[i] * survive * (1.0 - bufferE[j]) / conditionDensity));
            }
        }
        const int rc = addMtbdSource(o, rootAge, i, toExtinction / conditionDensity);
        if (rc != BEAGLE_SUCCESS) return rc;
    }
    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::seedMtbdOrigin(const MtbdTreeRecord& tree, MtbdThreadData& w,
                                                      MtbdJournal& o) {
    const int d = kStateCount;
    const int root = tree.rootNode;
    const double originAge = tree.originAge;
    const double* rootPrior = tree.rootPrior;
    if (!gMtbdHasBranch[root] || gMtbdBranchLower[root] != tree.rootAge || gMtbdBranchUpper[root] != originAge) {
        return BEAGLE_ERROR_GENERAL;
    }
    const double* top = &gMtbdTop[(size_t) root * d];
    double sum = 0.0;
    for (int i = 0; i < d; i++) sum += rootPrior[i] * top[i];

    double* seed = &w.passSeed[0];
    for (int i = 0; i < d; i++) seed[i] = rootPrior[i] / sum;
    transposeMtbdBranch(root, seed, &gMtbdDensity[(size_t) root * d], &gMtbdAdjoint[(size_t) root * d], w, o);
    gMtbdHasAdjoint[root] = 1;
    if (!tree.survivalConditioned) return BEAGLE_SUCCESS;

    double* bufferE = &w.passE[0];
    readMtbdExtinction(originAge, bufferE);
    double extinct = calcMtbdOriginExtinction(rootPrior, bufferE);
    for (int i = 0; i < d; i++) {
        const int rc = addMtbdSource(o, originAge, i, rootPrior[i] / (1.0 - extinct));
        if (rc != BEAGLE_SUCCESS) return rc;
    }
    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::reverseMtbdOperation(const MtbdOperationRecord& op, MtbdThreadData& w) {
    MtbdJournal& journal = w.journal;
    const int d = kStateCount;
    if (d < 1 || gMtbdLayout.typeCount != d || !isMtbdReverseCurrent()) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    const int node = op.node;
    if (!isMtbdRowInRange(node) || op.epoch < 0 || op.epoch >= kMtbdEpochCount) return BEAGLE_ERROR_OUT_OF_RANGE;
    if (!gMtbdHasAdjoint[node]) return BEAGLE_ERROR_GENERAL;
    const double* unscaled = getMtbdUnscaledRow(node, w);

    switch (op.kind) {
        case BEAGLE_MTBD_NODE_TIP:
            return reverseMtbdTip(op, unscaled, w, journal);
        case BEAGLE_MTBD_NODE_TIP_PRESENT:
            return BEAGLE_SUCCESS;
        case BEAGLE_MTBD_NODE_SAMPLED_ANCESTOR:
            return reverseMtbdSampledAncestor(op, unscaled, w, journal);
        case BEAGLE_MTBD_NODE_BIRTH:
            return reverseMtbdBirth(op, unscaled, w, journal);
        default:
            return BEAGLE_ERROR_OUT_OF_RANGE;
    }
}

BEAGLE_CPU_TEMPLATE
const double* BeagleCPUImpl<BEAGLE_CPU_GENERIC>::getMtbdUnscaledRow(int node, MtbdThreadData& w) {
    const int d = kStateCount;
    const double* scaledAdjoint = &gMtbdAdjoint[(size_t) node * d];
    double norm = gMtbdScale[node];
    const double* value = &gMtbdDensity[(size_t) node * d];

    double inner = 0.0;
    for (int i = 0; i < d; i++) inner += scaledAdjoint[i] * value[i];

    double* out = &w.passUnscaled[0];
    for (int i = 0; i < d; i++) {
        out[i] = (scaledAdjoint[i] - inner + 1.0) / norm;
    }
    return out;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::reverseMtbdTip(const MtbdOperationRecord& op,
                                                      const double* adjoint, MtbdThreadData& w,
                                                      MtbdJournal& o) {
    const int d = kStateCount;
    const int epoch = op.epoch;
    const double age = op.age;
    double* bufferE = &w.passE[0];
    if (op.allowed != NULL) {
        readMtbdExtinction(age, bufferE);
        double* tipExtinctionSource = &w.passTipSource[0];
        for (int i = 0; i < d; i++) tipExtinctionSource[i] = 0.0;
        for (int i = 0; i < d; i++) {
            if (op.allowed[i] == 0.0) continue;
            double removal = gMtbdRemoval[(size_t) epoch * kStateCount + i];
            double sampling = gMtbdSampling[(size_t) epoch * kStateCount + i];
            double factor = removal + bufferE[i] * (1.0 - removal);
            addMtbdGradient(o, getMtbdSamplingIndex(epoch, i), adjoint[i] * factor);
            tipExtinctionSource[i] = adjoint[i] * sampling * (1.0 - removal);
        }
        for (int i = 0; i < d; i++) {
            if (op.allowed[i] == 0.0) continue;
            const int rc = addMtbdSource(o, age, i, tipExtinctionSource[i]);
            if (rc != BEAGLE_SUCCESS) return rc;
        }
        return BEAGLE_SUCCESS;
    }
    const int type = op.type;
    if (type < 0 || type >= d) return BEAGLE_ERROR_OUT_OF_RANGE;
    double removal = gMtbdRemoval[(size_t) epoch * kStateCount + type];
    double sampling = gMtbdSampling[(size_t) epoch * kStateCount + type];
    readMtbdExtinction(age, bufferE);

    double factor = removal + bufferE[type] * (1.0 - removal);
    addMtbdGradient(o, getMtbdSamplingIndex(epoch, type), adjoint[type] * factor);
    return addMtbdSource(o, age, type, adjoint[type] * sampling * (1.0 - removal));
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::reverseMtbdSampledAncestor(const MtbdOperationRecord& op,
                                                                  const double* adjoint,
                                                                  MtbdThreadData& w,
                                                                  MtbdJournal& o) {
    const int d = kStateCount;
    const int epoch = op.epoch;
    const int child = op.child[0];
    if (!isMtbdReplayCurrent(op, 0)) return BEAGLE_ERROR_GENERAL;
    const double* top = &gMtbdTop[(size_t) child * d];
    double* liftedAdjoint = &w.passLifted[0];
    for (int i = 0; i < d; i++) liftedAdjoint[i] = 0.0;
    if (op.allowed != NULL) {
        for (int i = 0; i < d; i++) {
            if (op.allowed[i] == 0.0) continue;
            double sampling = gMtbdSampling[(size_t) epoch * kStateCount + i];
            double removal = gMtbdRemoval[(size_t) epoch * kStateCount + i];
            addMtbdGradient(o, getMtbdSamplingIndex(epoch, i), adjoint[i] * (1.0 - removal) * top[i]);
            liftedAdjoint[i] = adjoint[i] * sampling * (1.0 - removal);
        }
    } else {
        const int type = op.type;
        if (type < 0 || type >= d) return BEAGLE_ERROR_OUT_OF_RANGE;
        double sampling = gMtbdSampling[(size_t) epoch * kStateCount + type];
        double removal = gMtbdRemoval[(size_t) epoch * kStateCount + type];
        addMtbdGradient(o, getMtbdSamplingIndex(epoch, type),
                adjoint[type] * (1.0 - removal) * top[type]);
        liftedAdjoint[type] = adjoint[type] * sampling * (1.0 - removal);
    }
    reverseMtbdBranch(op, 0, liftedAdjoint, w, o);
    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::reverseMtbdBirth(const MtbdOperationRecord& op,
                                                        const double* adjoint, MtbdThreadData& w,
                                                        MtbdJournal& o) {
    const int d = kStateCount;
    const int epoch = op.epoch;
    if (!isMtbdReplayCurrent(op, 0) || !isMtbdReplayCurrent(op, 1)) return BEAGLE_ERROR_GENERAL;
    const double* first = &gMtbdTop[(size_t) op.child[0] * d];
    const double* second = &gMtbdTop[(size_t) op.child[1] * d];
    const bool cladogenetic = kMtbdCladogenetic;

    for (int i = 0; i < d; i++) {
        addMtbdGradient(o, getMtbdBirthIndex(epoch, i), adjoint[i] * first[i] * second[i]);
    }
    if (cladogenetic) {
        for (int i = 0; i < d; i++) {
            for (int j = 0; j < d; j++) {
                if (i == j) continue;
                addMtbdGradient(o, getMtbdCrossBirthIndex(epoch, i, j),
                        adjoint[i] * 0.5 * (first[i] * second[j] + first[j] * second[i]));
            }
        }
    }

    liftMtbdBirthAdjoint(epoch, adjoint, second, w);
    reverseMtbdBranch(op, 0, &w.passLifted[0], w, o);

    liftMtbdBirthAdjoint(epoch, adjoint, first, w);
    reverseMtbdBranch(op, 1, &w.passLifted[0], w, o);
    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::liftMtbdBirthAdjoint(int epoch,
                                                             const double* adjoint, const double* other,
                                                             MtbdThreadData& w) {
    const int d = kStateCount;
    double* liftedAdjoint = &w.passLifted[0];
    for (int m = 0; m < d; m++) {
        liftedAdjoint[m] = adjoint[m] * gMtbdBirth[(size_t) epoch * kStateCount + m] * other[m];
    }
    if (!kMtbdCladogenetic) return;

    for (int m = 0; m < d; m++) {
        double sum = 0.0;
        for (int j = 0; j < d; j++) {
            if (j == m) continue;
            sum += adjoint[m] * gMtbdCrossBirth[((size_t) epoch * kStateCount + m) * kStateCount + j] * other[j]
                    + adjoint[j] * gMtbdCrossBirth[((size_t) epoch * kStateCount + j) * kStateCount + m] * other[j];
        }
        liftedAdjoint[m] += 0.5 * sum;
    }
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::reverseMtbdBranch(const MtbdOperationRecord& op, int child, const double* seed,
                                                          MtbdThreadData& w, MtbdJournal& o) {
    const int d = kStateCount;
    const int row = op.child[child];
    transposeMtbdBranch(row, seed, &gMtbdDensity[(size_t) row * d], &gMtbdAdjoint[(size_t) row * d], w, o);
    gMtbdHasAdjoint[row] = 1;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::transposeMtbdBranch(int row, const double* adjointAtUpper,
                                                            const double* stateAtLower, double* adjointOut,
                                                            MtbdThreadData& w, MtbdJournal& o) {
    const int d = kStateCount;
    const int dd = d * d;
    const MtbdBranchRecord& record = gMtbdBranches[row];
    if (record.identity) {
        for (int i = 0; i < d; i++) adjointOut[i] = adjointAtUpper[i];
        return;
    }
    const int derivatives = gMtbdLayout.derivatives;
    double* y = &w.passY[0];
    double* x = &w.passX[0];

    int pair = addMtbdPair(o, adjointAtUpper, &record.x[0]);
    for (int s = 0; s < 2; s++) {
        for (int k = 0; k <= derivatives; k++) {
            const double weight = record.upperWeights[s][k];
            if (weight == 0.0) continue;
            addMtbdDeposit(o, 0, k, record.upperCell + s, weight, pair);
        }
    }
    readMtbdTableTransposed(true, record.upperCell, record.upperWeights, adjointAtUpper, y);

    for (int c = record.crossings - 1; c >= 0; c--) {
        const int last = getMtbdLastNode(record.lowerBlock + c);
        pair = addMtbdPair(o, y, &record.crossingInputs[(size_t) c * d]);
        addMtbdDeposit(o, 0, 0, last, 1.0, pair);
        mtbdMultiplyTransposedVector(&gMtbdF[0][(size_t) last * dd], y, x, d);
        for (int i = 0; i < d; i++) y[i] = x[i];
    }

    pair = addMtbdPair(o, y, stateAtLower);
    for (int s = 0; s < 2; s++) {
        for (int k = 0; k <= derivatives; k++) {
            const double weight = record.lowerWeights[s][k];
            if (weight == 0.0) continue;
            addMtbdDeposit(o, 1, k, record.lowerCell + s, weight, pair);
        }
    }
    readMtbdTableTransposed(false, record.lowerCell, record.lowerWeights, y, adjointOut);
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::readMtbdTableTransposed(bool forward, int cell, const double w[2][3],
                                                                const double* in, double* out) const {
    const int d = kStateCount;
    const int dd = d * d;
    if (d >= 3) {
        const double* matrices[6];
        double weights[6];
        int count = 0;
        for (int s = 0; s < 2; s++) {
            for (int k = 0; k <= gMtbdLayout.derivatives; k++) {
                if (w[s][k] == 0.0) continue;
                matrices[count] = forward ? &gMtbdF[k][(size_t) (cell + s) * dd] : &gMtbdG[k][(size_t) (cell + s) * dd];
                weights[count++] = w[s][k];
            }
        }
        mtbdReadTransposed(matrices, weights, count, in, out, d);
        return;
    }
    for (int l = 0; l < d; l++) out[l] = 0.0;
    for (int s = 0; s < 2; s++) {
        for (int k = 0; k <= gMtbdLayout.derivatives; k++) {
            double weight = w[s][k];
            if (weight == 0.0) continue;
            const double* mat = forward ? &gMtbdF[k][(size_t) (cell + s) * dd] : &gMtbdG[k][(size_t) (cell + s) * dd];
            for (int i = 0; i < d; i++) {
                double ui = weight * in[i];
                if (ui == 0.0) continue;
                int row = i * d;
                for (int l = 0; l < d; l++) {
                    out[l] += mat[row + l] * ui;
                }
            }
        }
    }
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::addMtbdPair(MtbdJournal& o, const double* y, const double* right) {
    const int d = kStateCount;
    MtbdJournalPair pair;
    pair.y = o.pool.size();
    o.pool.insert(o.pool.end(), y, y + d);
    pair.right = o.pool.size();
    o.pool.insert(o.pool.end(), right, right + d);
    o.pairs.push_back(pair);
    return (int) o.pairs.size() - 1;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::addMtbdDeposit(MtbdJournal& o, int which, int level, int node,
                                                       double weight, int pair) {
    MtbdJournalDeposit deposit;
    deposit.slot = (which * kMtbdReverseLevelCount + level) * kMtbdReverseNodeCount + node;
    deposit.pair = pair;
    deposit.weight = weight;
    o.deposits.push_back(deposit);
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::addMtbdGradient(MtbdJournal& o, int index, double value) {
    MtbdGradientTerm term;
    term.index = index;
    term.value = value;
    o.gradients.push_back(term);
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::addMtbdSource(MtbdJournal& o, double age, int type, double value) {
    MtbdSourceTerm term;
    term.age = age;
    term.type = type;
    term.value = value;
    o.sources.push_back(term);
    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_TEMPLATE
typename BeagleCPUImpl<BEAGLE_CPU_GENERIC>::MtbdJournalMark
BeagleCPUImpl<BEAGLE_CPU_GENERIC>::getMtbdJournalMark(const MtbdJournal& journal) {
    MtbdJournalMark mark;
    mark.gradient = journal.gradients.size();
    mark.source = journal.sources.size();
    mark.deposit = journal.deposits.size();
    return mark;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::replayMtbdJournal(int thread, const MtbdJournalMark& from,
                                                         const MtbdJournalMark& to, double* gradient) {
    const MtbdJournal& journal = gMtbdThreadData[thread].journal;
    if (to.gradient > from.gradient && gradient == NULL) return BEAGLE_ERROR_OUT_OF_RANGE;
    for (size_t k = from.gradient; k < to.gradient; k++) {
        const MtbdGradientTerm& term = journal.gradients[k];
        gradient[term.index] += term.value;
    }
    addMtbdSegment(thread, from.deposit, to.deposit);
    for (size_t k = from.source; k < to.source; k++) {
        const MtbdSourceTerm& term = journal.sources[k];
        const int rc = addMtbdExtinctionSource(term.age, term.type, term.value);
        if (rc != BEAGLE_SUCCESS) return rc;
    }
    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::getMtbdBirthIndex(int epoch, int type) const {
    return epoch * kMtbdRatesPerEpoch + type;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::getMtbdSamplingIndex(int epoch, int type) const {
    const int d = kStateCount;
    return epoch * kMtbdRatesPerEpoch + 2 * d + type;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::getMtbdCrossBirthIndex(int epoch, int from,
                                                              int to) const {
    const int d = kStateCount;
    const int offset = from * (d - 1) + (to > from ? to - 1 : to);
    return epoch * kMtbdRatesPerEpoch + 3 * d + d * (d - 1) + offset;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::prepareMtbdGather() {
    gMtbdSegmentFirst.assign(gMtbdSegments.size() + 1, 0);
    for (size_t g = 0; g < gMtbdSegments.size(); g++) {
        gMtbdSegmentFirst[g + 1] = gMtbdSegmentFirst[g] + (gMtbdSegments[g].to - gMtbdSegments[g].from);
    }
    const size_t total = gMtbdSegmentFirst.back();
    if (kMtbdPlan.levelCount != kMtbdReverseLevelCount) {
        gMtbdSlotStart.assign(1, 0);
        gMtbdSlotEntries.clear();
        return total == 0 ? BEAGLE_SUCCESS : BEAGLE_ERROR_OUT_OF_RANGE;
    }
    const int slots = 2 * kMtbdReverseLevelCount * kMtbdReverseNodeCount;
    gMtbdSlotStart.assign((size_t) slots + 1, 0);
    gMtbdSlotEntries.resize(total);
    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::countMtbdDeposits(size_t from, size_t to, int* counts) const {
    for (size_t g = findMtbdSegment(from); from < to && g < gMtbdSegments.size(); g++) {
        const MtbdDepositSegment& segment = gMtbdSegments[g];
        const std::vector<MtbdJournalDeposit>& deposits = gMtbdThreadData[segment.thread].journal.deposits;
        const size_t first = segment.from + (from - gMtbdSegmentFirst[g]);
        const size_t last = segment.from + (std::min(to, gMtbdSegmentFirst[g + 1]) - gMtbdSegmentFirst[g]);
        for (size_t r = first; r < last; r++) counts[deposits[r].slot]++;
        from = gMtbdSegmentFirst[g + 1];
    }
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::setMtbdSlotStarts(const int* totals) {
    const int slots = getMtbdSlotCount();
    gMtbdSlotStart[0] = 0;
    for (int s = 0; s < slots; s++) gMtbdSlotStart[(size_t) s + 1] = gMtbdSlotStart[s] + totals[s];
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::placeMtbdDeposits(size_t from, size_t to, int* fill) {
    for (size_t g = findMtbdSegment(from); from < to && g < gMtbdSegments.size(); g++) {
        const MtbdDepositSegment& segment = gMtbdSegments[g];
        const MtbdJournal& journal = gMtbdThreadData[segment.thread].journal;
        const size_t first = segment.from + (from - gMtbdSegmentFirst[g]);
        const size_t last = segment.from + (std::min(to, gMtbdSegmentFirst[g + 1]) - gMtbdSegmentFirst[g]);
        for (size_t r = first; r < last; r++) {
            const MtbdJournalDeposit& deposit = journal.deposits[r];
            const MtbdJournalPair& pair = journal.pairs[(size_t) deposit.pair];
            MtbdRankOneTerm& entry = gMtbdSlotEntries[(size_t) fill[deposit.slot]++];
            entry.y = &journal.pool[pair.y];
            entry.right = &journal.pool[pair.right];
            entry.weight = deposit.weight;
        }
        from = gMtbdSegmentFirst[g + 1];
    }
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::getMtbdSlotCount() const {
    return gMtbdSlotStart.empty() ? 0 : (int) gMtbdSlotStart.size() - 1;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::gatherMtbdSlot(int s) {
    const int d = kStateCount;
    const int dd = d * d;
    const int from = gMtbdSlotStart[s];
    const int to = gMtbdSlotStart[(size_t) s + 1];
    if (from == to) return;
    const int perWhich = kMtbdReverseLevelCount * kMtbdReverseNodeCount;
    const int which = s / perWhich;
    const int level = (s % perWhich) / kMtbdReverseNodeCount;
    const int n = s % kMtbdReverseNodeCount;
    double* acc = &(which == 0 ? gMtbdFBar : gMtbdGBar)[level][(size_t) n * dd];
    mtbdAddRankOnes(acc, d, &gMtbdSlotEntries[(size_t) from], to - from, d);
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::addMtbdSegment(int thread, size_t from, size_t to) {
    if (to <= from) return;
    if (!gMtbdSegments.empty() && gMtbdSegments.back().thread == thread && gMtbdSegments.back().to == from) {
        gMtbdSegments.back().to = to;
        return;
    }
    MtbdDepositSegment segment;
    segment.thread = thread;
    segment.from = from;
    segment.to = to;
    gMtbdSegments.push_back(segment);
}

BEAGLE_CPU_TEMPLATE
size_t BeagleCPUImpl<BEAGLE_CPU_GENERIC>::findMtbdSegment(size_t pos) const {
    if (gMtbdSegments.empty()) return 0;
    const std::vector<size_t>::const_iterator at =
            std::upper_bound(gMtbdSegmentFirst.begin(), gMtbdSegmentFirst.end() - 1, pos);
    return (size_t) (at - gMtbdSegmentFirst.begin()) - 1;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::ensureMtbdTableAdjoint() {
    if (!kMtbdLayoutValid) return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    const int d = kStateCount;
    const int dd = d * d;
    kMtbdTableAdjointNodes = gMtbdLayout.nodeCount;
    const int derivatives = gMtbdLayout.derivatives;
    kMtbdTableAdjointLevels = derivatives + 1;
    const size_t n = (size_t) kMtbdTableAdjointNodes * dd;
    for (int k = 0; k < 3; k++) {
        gMtbdFBar[k].assign(k <= derivatives ? n : 0, 0.0);
        gMtbdGBar[k].assign(k <= derivatives ? n : 0, 0.0);
    }
    gMtbdTableABar.assign(n, 0.0);
    gMtbdTableASlopeBar.assign(derivatives == 2 ? n : 0, 0.0);
    gMtbdTableMBar.assign(n, 0.0);
    gMtbdTableMInverseBar.assign(n, 0.0);
    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::resetMtbdTableAdjointNode(int n) {
    const int d = kStateCount;
    const int dd = d * d;
    const size_t at = (size_t) n * dd;
    for (int k = 0; k < 3; k++) {
        if (!gMtbdFBar[k].empty()) std::fill(&gMtbdFBar[k][at], &gMtbdFBar[k][at] + dd, 0.0);
        if (!gMtbdGBar[k].empty()) std::fill(&gMtbdGBar[k][at], &gMtbdGBar[k][at] + dd, 0.0);
    }
    std::fill(&gMtbdTableABar[at], &gMtbdTableABar[at] + dd, 0.0);
    if (!gMtbdTableASlopeBar.empty()) std::fill(&gMtbdTableASlopeBar[at], &gMtbdTableASlopeBar[at] + dd, 0.0);
    std::fill(&gMtbdTableMBar[at], &gMtbdTableMBar[at] + dd, 0.0);
    std::fill(&gMtbdTableMInverseBar[at], &gMtbdTableMInverseBar[at] + dd, 0.0);
}

BEAGLE_CPU_TEMPLATE
bool BeagleCPUImpl<BEAGLE_CPU_GENERIC>::isMtbdTableAdjointCurrent() const {
    return kMtbdLayoutValid && kMtbdTableAdjointNodes == gMtbdLayout.nodeCount
           && kMtbdTableAdjointLevels == gMtbdLayout.derivatives + 1;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::sweepMtbdTableBlock(int b, MtbdThreadData& w) {
    const int d = kStateCount;
    const size_t dd = (size_t) d * d;
    const int derivatives = gMtbdLayout.derivatives;
    const bool two = derivatives == 2;
    const double h = gMtbdLayout.blockStep[(size_t) b];
    const int base = gMtbdLayout.blockFirstNode[(size_t) b];
    for (int j = gMtbdLayout.blockCells[(size_t) b]; j >= 0; j--) {
        const int n = base + j;
        const size_t at = (size_t) n * dd;
        double* fBar0 = &gMtbdFBar[0][0];
        double* gBar0 = &gMtbdGBar[0][0];
        double* aBar = &gMtbdTableABar[0] + at;
        for (size_t k = 0; k < dd; k++) aBar[k] = 0.0;
        calcMtbdNodeGeneratorAdjoint(d, derivatives, gMtbdLayout.slopeDiagonal, h, &gMtbdNodeA[(size_t) n * dd],
                                     two ? &gMtbdNodeASlope[(size_t) n * dd] : NULL, &gMtbdF[0][(size_t) n * dd],
                                     &gMtbdG[0][(size_t) n * dd], &gMtbdF[1][(size_t) n * dd],
                                     &gMtbdG[1][(size_t) n * dd], fBar0 + at, gBar0 + at, &gMtbdFBar[1][0] + at,
                                     &gMtbdGBar[1][0] + at, two ? &gMtbdFBar[2][0] + at : NULL,
                                     two ? &gMtbdGBar[2][0] + at : NULL, aBar,
                                     two ? &gMtbdTableASlopeBar[0] + at : NULL, w);
        if (j == 0) break;

        const int c = n - 1;
        const size_t below = (size_t) c * dd;
        calcMtbdCellProductAdjoint(d, fBar0 + at, gBar0 + at, &gMtbdF[0][(size_t) c * dd],
                                   &gMtbdG[0][(size_t) c * dd], &gMtbdCellM[(size_t) c * dd],
                                   &gMtbdCellMInverse[(size_t) c * dd], fBar0 + below, gBar0 + below,
                                   &gMtbdTableMBar[0] + below, &gMtbdTableMInverseBar[0] + below, &w.tableT4[0]);
    }
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdNodeGeneratorAdjoint(int d, int derivatives, bool slopeDiagonal,
                                                                     double h, const double* a, const double* slope,
                                                                     const double* fn, const double* gn,
                                                                     const double* f1, const double* g1,
                                                                     double* fValueBar, double* gValueBar,
                                                                     const double* f1Bar, const double* g1Bar,
                                                                     const double* f2Bar, const double* g2Bar,
                                                                     double* aBar, double* aSlopeBar,
                                                                     MtbdThreadData& w) {
    const int dd = d * d;
    double* t1 = w.tableT1.data();
    double* t2 = w.tableT2.data();
    double* t3 = w.tableT3.data();

    if (derivatives < 2) {
        mtbdMultiplyTransposedFirst(a, f1Bar, t1, d);
        for (int k = 0; k < dd; k++) fValueBar[k] += h * t1[k];
        mtbdMultiplyTransposedLeft(f1Bar, fn, t1, d);
        for (int k = 0; k < dd; k++) aBar[k] += h * t1[k];
        mtbdMultiplyTransposedLeft(g1Bar, a, t1, d);
        for (int k = 0; k < dd; k++) gValueBar[k] -= h * t1[k];
        mtbdMultiplyTransposedFirst(gn, g1Bar, t1, d);
        for (int k = 0; k < dd; k++) aBar[k] -= h * t1[k];
        return;
    }

    double h2 = h * h;

    mtbdMultiplyTransposedFirst(a, f2Bar, t1, d);
    for (int k = 0; k < dd; k++) t1[k] = h * f1Bar[k] + h2 * t1[k];
    mtbdMultiplyTransposedFirst(a, t1, t2, d);
    multiplyMtbdSlopeTransposed(slope, f2Bar, t3, d, slopeDiagonal);
    for (int k = 0; k < dd; k++) fValueBar[k] += t2[k] + h2 * t3[k];
    mtbdMultiplyTransposedLeft(t1, fn, t2, d);
    mtbdMultiplyTransposedLeft(f2Bar, f1, t3, d);
    for (int k = 0; k < dd; k++) aBar[k] += t2[k] + h * t3[k];
    addMtbdSlopeOuter(f2Bar, fn, h2, aSlopeBar, false, d, slopeDiagonal, w.tableSlope.data());

    mtbdMultiplyTransposedLeft(g2Bar, a, t1, d);
    for (int k = 0; k < dd; k++) t1[k] = h2 * t1[k] - h * g1Bar[k];
    mtbdMultiplyTransposedLeft(t1, a, t2, d);
    multiplyByMtbdSlopeTransposed(g2Bar, slope, t3, d, slopeDiagonal);
    for (int k = 0; k < dd; k++) gValueBar[k] += t2[k] - h2 * t3[k];
    mtbdMultiplyTransposedFirst(gn, t1, t2, d);
    mtbdMultiplyTransposedFirst(g1, g2Bar, t3, d);
    for (int k = 0; k < dd; k++) aBar[k] += t2[k] - h * t3[k];
    addMtbdSlopeOuter(gn, g2Bar, -h2, aSlopeBar, true, d, slopeDiagonal, w.tableSlope.data());
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdCellProductAdjoint(int d, const double* fNext, const double* gNext,
                                                                   const double* fc, const double* gc, const double* m,
                                                                   const double* mInverse, double* fBarC, double* gBarC,
                                                                   double* mBar, double* mInverseBar, double* t1) {
    const int dd = d * d;
    mtbdMultiplyTransposedLeft(fNext, fc, mBar, d);
    mtbdMultiplyTransposedFirst(gc, gNext, mInverseBar, d);
    mtbdMultiplyTransposedFirst(m, fNext, t1, d);
    for (int k = 0; k < dd; k++) fBarC[k] += t1[k];
    mtbdMultiplyTransposedLeft(gNext, mInverse, t1, d);
    for (int k = 0; k < dd; k++) gBarC[k] += t1[k];
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::multiplyMtbdSlopeTransposed(const double* slope, const double* x, double* out,
                                                                    int d, bool slopeDiagonal) {
    if (!slopeDiagonal) {
        mtbdMultiplyTransposedFirst(slope, x, out, d);
        return;
    }
    for (int i = 0; i < d; i++) {
        double s = slope[i * d + i];
        int row = i * d;
        for (int j = 0; j < d; j++) out[row + j] = s * x[row + j];
    }
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::multiplyByMtbdSlopeTransposed(const double* x, const double* slope, double* out,
                                                                      int d, bool slopeDiagonal) {
    if (!slopeDiagonal) {
        mtbdMultiplyTransposedLeft(x, slope, out, d);
        return;
    }
    for (int i = 0; i < d; i++) {
        int row = i * d;
        for (int j = 0; j < d; j++) out[row + j] = x[row + j] * slope[j * d + j];
    }
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::addMtbdSlopeOuter(const double* left, const double* right, double weight,
                                                          double* out, bool accumulate, int d, bool slopeDiagonal,
                                                          double* s) {
    if (!slopeDiagonal) {
        if (!accumulate) for (int k = 0; k < d * d; k++) out[k] = 0.0;
        if (accumulate) {
            mtbdMultiplyTransposedFirst(left, right, s, d);
        } else {
            mtbdMultiplyTransposedLeft(left, right, s, d);
        }
        for (int k = 0; k < d * d; k++) out[k] += weight * s[k];
        return;
    }
    if (!accumulate) for (int k = 0; k < d * d; k++) out[k] = 0.0;
    for (int a = 0; a < d; a++) {
        double sum = 0.0;
        if (accumulate) {
            for (int i = 0; i < d; i++) sum += left[i * d + a] * right[i * d + a];
        } else {
            int row = a * d;
            for (int j = 0; j < d; j++) sum += left[row + j] * right[row + j];
        }
        out[a * d + a] += weight * sum;
    }
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::prepareMtbdSinkCalls(int points) {
    const double* nodeAbar = &gMtbdNodeABar[0];
    const double* nodeASlopeBar = kMtbdDerivatives == 2 ? &gMtbdNodeASlopeBar[0] : NULL;
    const double* cellGaussBar = &gMtbdCellGaussBar[0];
    const int* cellStatus = &gMtbdCellStatus[0];
    std::vector<MtbdSinkCall>& calls = gMtbdSinkCalls;
    const MtbdTableLayout& layout = gMtbdLayout;
    const int d = layout.typeCount;
    const size_t dd = (size_t) d * d;
    calls.clear();
    MtbdSinkCall call;
    for (int b = 0; b < layout.blockCount; b++) {
        const int epoch = layout.blockEpoch[b];
        const int base = layout.blockFirstNode[b];
        for (int j = layout.blockCells[b]; j >= 0; j--) {
            const int n = base + j;
            call.epoch = epoch;
            call.age = layout.nodeAge[n];
            call.extinction = &gMtbdNodeE[0] + (size_t) n * d;
            call.slope = 0;
            call.adjoint = nodeAbar + n * dd;
            call.slopeE = NULL;
            calls.push_back(call);
            if (layout.derivatives == 2) {
                call.slope = 1;
                call.adjoint = nodeASlopeBar + n * dd;
                call.slopeE = &gMtbdNodeSlope[0] + (size_t) n * d;
                calls.push_back(call);
            }
            if (j == 0) break;
            const int c = n - 1;
            if (cellStatus[c] != BEAGLE_SUCCESS) return cellStatus[c];
            for (int q = 0; q < points; q++) {
                call.slope = 0;
                call.age = gMtbdGaussAge[(size_t) c * points + q];
                call.extinction = &gMtbdGaussE[0] + ((size_t) c * points + q) * d;
                call.adjoint = cellGaussBar + ((size_t) c * points + q) * dd;
                call.slopeE = NULL;
                calls.push_back(call);
            }
        }
    }
    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::updateMtbdPartials(const int* operations, int operationCount,
                                                           const double* opAges, const MtbdRateBuffers* rates) {
    if constexpr (!std::is_same_v<REALTYPE, double>) {
        return denseMatricesOnDemand() ? BEAGLE_ERROR_NO_IMPLEMENTATION : BEAGLE_ERROR_GENERAL;
    } else {
        if (denseMatricesOnDemand()) return BEAGLE_ERROR_NO_IMPLEMENTATION;
        if (!kMtbdAllocated) return BEAGLE_ERROR_GENERAL;
        if (!kMtbdExtinctionValid || !kMtbdTableValid || !kMtbdProductsValid) {
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        }
        int rc = checkMtbdRates(rates);
        if (rc != BEAGLE_SUCCESS) return rc;
        if (operationCount > kMtbdOperationCapacity) return BEAGLE_ERROR_OUT_OF_MEMORY;
        dropMtbdPasses();
        rc = prepareMtbdOperations(operations, operationCount, opAges, gMtbdOperations, gMtbdAllowed);
        if (rc != BEAGLE_SUCCESS) return rc;
        prepareMtbdThreads();
        if (kStateCount < 1 || gMtbdLayout.typeCount != kStateCount) {
            return BEAGLE_ERROR_OUT_OF_RANGE;
        }
        const int count = operationCount;
        const bool wide = kMtbdThreadCount > 1 && count >= kMtbdParallelMinOperations;
        gMtbdOpLevel.assign((size_t) count, 0);
        kMtbdLevelsValid = wide && count > 0
                           && scheduleMtbdLevels(&gMtbdOperations[0], count, kMtbdRowCount, gMtbdMaker, gMtbdUsed,
                                                 &gMtbdOpLevel[0], &kMtbdLevelCount);
        if (!kMtbdLevelsValid) {
            int firstFailure = BEAGLE_SUCCESS;
            for (int k = 0; k < count; k++) {
                const int status = updateMtbdOperation(gMtbdOperations[k], gMtbdThreadData[0]);
                if (status != BEAGLE_SUCCESS && firstFailure == BEAGLE_SUCCESS) firstFailure = status;
            }
            if (firstFailure != BEAGLE_SUCCESS) return firstFailure;
            gMtbdLastRows.assign((size_t) count, 0);
            for (int k = 0; k < count; k++) copyMtbdForwardOutputs(operations, k);
            kMtbdForwardValid = true;
            return BEAGLE_SUCCESS;
        }
        const int threads = kMtbdThreadCount;
        scheduleMtbdTasks(count);
        scheduleMtbdPhases(gMtbdTopOps, false, 2 * threads);
        const int tasks = (int) gMtbdTaskRoots.size();
        const int phases = (int) gMtbdPhaseParallel.size();
        int failed = -1;
        int failure = BEAGLE_SUCCESS;
        for (int k = 0; k < threads; k++) gMtbdThreadData[k].firstFailure = -1;
#pragma omp parallel num_threads(threads) if(threads > 1)
        {
            MtbdThreadData& w = gMtbdThreadData[getMtbdThreadNumber()];
#pragma omp for schedule(static, 1)
            for (int i = 0; i < tasks; i++) {
                for (int j = gMtbdTaskStart[i]; j < gMtbdTaskStart[i + 1]; j++) {
                    const int k = gMtbdTaskOps[j];
                    const int status = updateMtbdOperation(gMtbdOperations[k], w);
                    setMtbdFirstFailure(w, k, status);
                }
            }
            for (int ph = 0; ph < phases; ph++) {
                const int from = gMtbdPhaseStart[ph];
                const int to = gMtbdPhaseStart[ph + 1];
                if (gMtbdPhaseParallel[ph]) {
#pragma omp for schedule(static)
                    for (int i = from; i < to; i++) {
                        const int k = gMtbdPhaseOrder[i];
                        const int status = updateMtbdOperation(gMtbdOperations[k], w);
                        setMtbdFirstFailure(w, k, status);
                    }
                } else {
#pragma omp single
                    {
                        for (int i = from; i < to; i++) {
                            const int k = gMtbdPhaseOrder[i];
                            const int status = updateMtbdOperation(gMtbdOperations[k], w);
                            setMtbdFirstFailure(w, k, status);
                        }
                    }
                }
            }
#pragma omp single
            {
                for (int k = 0; k < threads; k++) {
                    const MtbdThreadData& other = gMtbdThreadData[k];
                    if (other.firstFailure >= 0 && (failed < 0 || other.firstFailure < failed)) {
                        failed = other.firstFailure;
                        failure = other.failureStatus;
                    }
                }
            }
        }
        if (failed >= 0) return failure;
        gMtbdLastRows.assign((size_t) count, 0);
        for (int k = 0; k < count; k++) copyMtbdForwardOutputs(operations, k);
        kMtbdForwardValid = true;
        return BEAGLE_SUCCESS;
    }
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::accumulateMtbdPartials(const int* operations, int operationCount,
                                                               const int* trees, int treeCount,
                                                               const double* treeAges, const MtbdRateBuffers* rates,
                                                               double* outTreeLogLikelihoods) {
    if constexpr (!std::is_same_v<REALTYPE, double>) {
        return denseMatricesOnDemand() ? BEAGLE_ERROR_NO_IMPLEMENTATION : BEAGLE_ERROR_GENERAL;
    } else {
        if (denseMatricesOnDemand()) return BEAGLE_ERROR_NO_IMPLEMENTATION;
        if (!kMtbdAllocated) return BEAGLE_ERROR_GENERAL;
        if (!kMtbdForwardValid) return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int rc = checkMtbdRates(rates);
        if (rc != BEAGLE_SUCCESS) return rc;
        rc = checkMtbdOperations(operations, operationCount);
        if (rc != BEAGLE_SUCCESS) return rc;
        rc = prepareMtbdTrees(operations, operationCount, trees, treeCount, treeAges);
        if (rc != BEAGLE_SUCCESS) return rc;
        const int numTreeOps = BEAGLE_MTBD_TREE_OP_COUNT;
        for (int t = 0; t < treeCount; t++) {
            const int stem = trees[t * numTreeOps + 1];
            if (stem != BEAGLE_OP_NONE && gPartials[stem] == NULL) return BEAGLE_ERROR_OUT_OF_RANGE;
        }
        kMtbdLogLikelihoodValid = false;
        kMtbdReverseValid = false;
        prepareMtbdThreads();
        const int d = kStateCount;
        const bool wide = kMtbdThreadCount > 1 && treeCount > 1 && operationCount >= kMtbdParallelMinOperations;
        const int threads = wide && isMtbdTreeSetDisjoint() ? kMtbdThreadCount : 1;
        gMtbdTreeLogL.assign((size_t) treeCount, 0.0);
        if (threads == 1) {
            for (int t = 0; t < treeCount; t++) {
                gMtbdTreeLogL[t] = calcMtbdTreeLogLikelihood(gMtbdTrees[t], &gMtbdOperations[0], gMtbdThreadData[0]);
            }
        } else {
#pragma omp parallel num_threads(threads)
            {
                MtbdThreadData& w = gMtbdThreadData[getMtbdThreadNumber()];
#pragma omp for schedule(dynamic, 1)
                for (int t = 0; t < treeCount; t++) {
                    gMtbdTreeLogL[t] = calcMtbdTreeLogLikelihood(gMtbdTrees[t], &gMtbdOperations[0], w);
                }
            }
        }
        for (int t = 0; t < treeCount; t++) {
            const MtbdTreeRecord& tree = gMtbdTrees[t];
            const int stem = trees[t * numTreeOps + 1];
            if (stem != BEAGLE_OP_NONE && gMtbdHasBranch[tree.rootNode]) {
                const double* top = &gMtbdTop[(size_t) tree.rootNode * d];
                for (int i = 0; i < d; i++) gPartials[stem][i] = (REALTYPE) top[i];
            }
        }
        if (outTreeLogLikelihoods != NULL) {
            for (int t = 0; t < treeCount; t++) outTreeLogLikelihoods[t] = gMtbdTreeLogL[t];
        }
        kMtbdLogLikelihoodValid = true;
        return BEAGLE_SUCCESS;
    }
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::updateMtbdPartialsIncremental(const int* operations, int operationCount,
                                                                      const double* opAges, const int* trees,
                                                                      int treeCount, const double* treeAges,
                                                                      const int* nodeRows,
                                                                      const MtbdRateBuffers* rates,
                                                                      double* outTreeLogLikelihoods) {
    if constexpr (!std::is_same_v<REALTYPE, double>) {
        return denseMatricesOnDemand() ? BEAGLE_ERROR_NO_IMPLEMENTATION : BEAGLE_ERROR_GENERAL;
    } else {
        if (denseMatricesOnDemand()) return BEAGLE_ERROR_NO_IMPLEMENTATION;
        if (!kMtbdAllocated) return BEAGLE_ERROR_GENERAL;
        if (!kMtbdExtinctionValid || !kMtbdTableValid || !kMtbdProductsValid) {
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        }
        int rc = checkMtbdRates(rates);
        if (rc != BEAGLE_SUCCESS) return rc;
        if (treeCount < 1 || trees == NULL || treeAges == NULL || nodeRows == NULL) return BEAGLE_ERROR_OUT_OF_RANGE;
        rc = prepareMtbdOperations(operations, operationCount, opAges, gMtbdIncrementalOperations,
                                   gMtbdIncrementalAllowed);
        if (rc != BEAGLE_SUCCESS) return rc;
        if (kStateCount < 1 || gMtbdLayout.typeCount != kStateCount) {
            return BEAGLE_ERROR_OUT_OF_RANGE;
        }
        const int d = kStateCount;
        const int numOps = BEAGLE_MTBD_OP_COUNT;
        const int numTreeOps = BEAGLE_MTBD_TREE_OP_COUNT;
        gMtbdIncrementalTrees.assign((size_t) treeCount, MtbdTreeRecord());
        gMtbdIncrementalPriors.assign((size_t) treeCount * d, 0.0);
        long long rowsAt = 0;
        for (int tr = 0; tr < treeCount; tr++) {
            const int rootPartials = trees[tr * numTreeOps];
            const int stemAccumulationPartials = trees[tr * numTreeOps + 1];
            const int topTerm = trees[tr * numTreeOps + 2];
            const int rootFrequenciesIndex = trees[tr * numTreeOps + 3];
            const int leafCount = trees[tr * numTreeOps + 4];
            const int sampledAncestorCount = trees[tr * numTreeOps + 5];
            const int firstOperation = trees[tr * numTreeOps + 6];
            const int treeOperationCount = trees[tr * numTreeOps + 7];
            const int nodeCount = trees[tr * numTreeOps + 8];
            const bool stem = stemAccumulationPartials != BEAGLE_OP_NONE;
            if ((topTerm != BEAGLE_MTBD_TOP_AUTO && topTerm != BEAGLE_MTBD_TOP_UNCONDITIONED)
                || (topTerm == BEAGLE_MTBD_TOP_UNCONDITIONED && !stem)
                || (stem && (stemAccumulationPartials < 0 || stemAccumulationPartials >= kBufferCount
                             || gPartials[stemAccumulationPartials] == NULL))
                || rootFrequenciesIndex < 0 || rootFrequenciesIndex >= kEigenDecompCount
                || gStateFrequencies[rootFrequenciesIndex] == NULL
                || firstOperation < 0 || treeOperationCount < 0 || firstOperation > operationCount - treeOperationCount
                || nodeCount < 1 || leafCount < 0 || sampledAncestorCount < 0
                || rootPartials < 0 || rootPartials >= kBufferCount) {
                return BEAGLE_ERROR_OUT_OF_RANGE;
            }
            const int* rows = nodeRows + rowsAt;
            bool rootListed = false;
            for (int number = 0; number < nodeCount; number++) {
                if (rows[number] < 0) continue;
                if (rows[number] >= kBufferCount) return BEAGLE_ERROR_OUT_OF_RANGE;
                rootListed = rootListed || rows[number] == rootPartials;
            }
            if (!rootListed) return BEAGLE_ERROR_OUT_OF_RANGE;
            for (int k = firstOperation; k < firstOperation + treeOperationCount; k++) {
                const int nodeNumber = operations[k * numOps + 10];
                if (nodeNumber >= nodeCount || rows[nodeNumber] != operations[k * numOps]) {
                    return BEAGLE_ERROR_OUT_OF_RANGE;
                }
            }
            const double originAge = stem ? treeAges[(size_t) BEAGLE_MTBD_TREE_AGE_COUNT * tr + 1] : 0.0;
            if (stem && !(originAge > 0.0)) return BEAGLE_ERROR_OUT_OF_RANGE;
            double* prior = &gMtbdIncrementalPriors[(size_t) tr * d];
            for (int i = 0; i < d; i++) prior[i] = (double) gStateFrequencies[rootFrequenciesIndex][i];
            MtbdTreeRecord& tree = gMtbdIncrementalTrees[tr];
            tree.rootNode = rootPartials;
            tree.nodeBase = 0;
            tree.nodeCount = nodeCount;
            tree.leafCount = leafCount;
            tree.sampledAncestorCount = sampledAncestorCount;
            tree.firstOperation = firstOperation;
            tree.operationCount = treeOperationCount;
            tree.rootAge = treeAges[(size_t) BEAGLE_MTBD_TREE_AGE_COUNT * tr];
            tree.originAge = originAge;
            tree.rootPrior = prior;
            tree.survivalConditioned = topTerm == BEAGLE_MTBD_TOP_UNCONDITIONED ? 0 : 1;
            rowsAt += nodeCount;
        }

        dropMtbdPasses();
        MtbdThreadData& scratch = gMtbdThreadData[0];
        for (int k = 0; k < operationCount; k++) {
            const MtbdOperationRecord& op = gMtbdIncrementalOperations[k];
            for (int c = 0; c < 2; c++) {
                if (op.child[c] >= 0 && !isMtbdRowValid(op.child[c])) return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
            }
            rc = updateMtbdOperation(op, scratch);
            if (rc != BEAGLE_SUCCESS) return rc;
            const int destinationPartials = operations[k * numOps];
            const int destinationScaleWrite = operations[k * numOps + 8];
            const double* density = &gMtbdDensity[(size_t) destinationPartials * d];
            beagleMemCpy(gPartials[destinationPartials], density, d);
            if (destinationScaleWrite != BEAGLE_OP_NONE) {
                gScaleBuffers[destinationScaleWrite][0] = (REALTYPE) gMtbdLogNorm[destinationPartials];
            }
        }

        rowsAt = 0;
        for (int tr = 0; tr < treeCount; tr++) {
            const MtbdTreeRecord& tree = gMtbdIncrementalTrees[tr];
            const int* rows = nodeRows + rowsAt;
            for (int number = 0; number < tree.nodeCount; number++) {
                if (rows[number] >= 0 && !isMtbdRowValid(rows[number])) return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
            }
            const double logL = calcMtbdTreeLogLikelihoodRows(tree, rows, scratch);
            const int stem = trees[tr * numTreeOps + 1];
            if (stem != BEAGLE_OP_NONE && gMtbdHasBranch[tree.rootNode]) {
                const double* top = &gMtbdTop[(size_t) tree.rootNode * d];
                for (int i = 0; i < d; i++) gPartials[stem][i] = (REALTYPE) top[i];
            }
            if (outTreeLogLikelihoods != NULL) outTreeLogLikelihoods[tr] = logL;
            rowsAt += tree.nodeCount;
        }
        return BEAGLE_SUCCESS;
    }
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::accumulateMtbdPartialsGrad(const int* operations, int operationCount,
                                                                   const int* trees, int treeCount,
                                                                   const double* treeAges,
                                                                   const MtbdRateBuffers* rates,
                                                                   int partialAdjointBufferBase,
                                                                   int matrixAdjointBufferBase,
                                                                   double* treeRateGradients) {
    if constexpr (!std::is_same_v<REALTYPE, double>) {
        return denseMatricesOnDemand() ? BEAGLE_ERROR_NO_IMPLEMENTATION : BEAGLE_ERROR_GENERAL;
    } else {
        if (denseMatricesOnDemand()) return BEAGLE_ERROR_NO_IMPLEMENTATION;
        int rc = reverseMtbdPartials(operations, operationCount, trees, treeCount, treeAges, rates,
                                     partialAdjointBufferBase, treeRateGradients);
        if (rc == BEAGLE_SUCCESS) rc = gatherMtbdDeposits(matrixAdjointBufferBase);
        if (rc == BEAGLE_SUCCESS) rc = updateMtbdFlowTableGrad(matrixAdjointBufferBase);
        return rc;
    }
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::reverseMtbdPartials(const int* operations, int operationCount,
                                                            const int* trees, int treeCount,
                                                            const double* treeAges, const MtbdRateBuffers* rates,
                                                            int partialAdjointBufferBase,
                                                            double* treeRateGradients) {
    if (!kMtbdAllocated) return BEAGLE_ERROR_GENERAL;
    if (!kMtbdLogLikelihoodValid) return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    int rc = checkMtbdRates(rates);
    if (rc != BEAGLE_SUCCESS) return rc;
    if (treeRateGradients == NULL || checkMtbdOperations(operations, operationCount) != BEAGLE_SUCCESS) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    double* rateGradient = treeRateGradients;
    const long long treeStride = mtbdRateGradientLength(kStateCount, kMtbdEpochCount, kMtbdCladogenetic);
    rc = prepareMtbdTrees(operations, operationCount, trees, treeCount, treeAges);
    if (rc != BEAGLE_SUCCESS) return rc;
    bool starts = false;
    for (int t = 0; t < treeCount; t++) {
        const MtbdTreeRecord& tree = gMtbdTrees[t];
        starts = starts || tree.firstOperation == 0;
        if (partialAdjointBufferBase != BEAGLE_OP_NONE
            && (partialAdjointBufferBase < 0
                || (long long) partialAdjointBufferBase + tree.nodeBase + getMtbdTreeSpan(tree) > kBufferCount)) {
            return BEAGLE_ERROR_OUT_OF_RANGE;
        }
    }
    if (!starts && !kMtbdReverseValid) return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    kMtbdReverseValid = false;
    prepareMtbdThreads();
    if (starts) {
        prepareMtbdReverse();
        for (size_t t = 0; t < gMtbdThreadData.size(); t++) {
            MtbdJournal& journal = gMtbdThreadData[t].journal;
            journal.gradients.clear();
            journal.sources.clear();
            journal.deposits.clear();
            journal.pairs.clear();
            journal.pool.clear();
        }
        rc = bindMtbdExtinctionSources();
        if (rc != BEAGLE_SUCCESS) return rc;
    }
    const int count = operationCount;
    const bool scheduled = kMtbdLevelsValid && isMtbdTreeSetDisjoint();
    const int threads = scheduled ? kMtbdThreadCount : 1;
    for (int t = 0; t < threads; t++) {
        gMtbdThreadData[t].records.clear();
        gMtbdThreadData[t].records.reserve((size_t) count + treeCount);
    }
    int replayed = BEAGLE_SUCCESS;

    if (!scheduled) {
        MtbdJournal& journal = gMtbdThreadData[0].journal;
        MtbdThreadData& scratch = gMtbdThreadData[0];
        for (int t = 0; t < treeCount && replayed == BEAGLE_SUCCESS; t++) {
            const MtbdTreeRecord& tree = gMtbdTrees[t];
            double* treeGradient = rateGradient + (size_t) t * (size_t) treeStride;
            MtbdJournalMark from = getMtbdJournalMark(journal);
            replayed = seedMtbdTree(tree, scratch);
            if (replayed == BEAGLE_SUCCESS) {
                replayed = replayMtbdJournal(0, from, getMtbdJournalMark(journal), treeGradient);
            }
            for (int k = tree.firstOperation + tree.operationCount - 1;
                 k >= tree.firstOperation && replayed == BEAGLE_SUCCESS; k--) {
                from = getMtbdJournalMark(journal);
                replayed = reverseMtbdOperation(gMtbdOperations[k], scratch);
                if (replayed == BEAGLE_SUCCESS) {
                    replayed = replayMtbdJournal(0, from, getMtbdJournalMark(journal), treeGradient);
                }
            }
        }
    } else {
        gMtbdOpInCall.assign((size_t) count, 0);
        gMtbdRootTree.assign((size_t) count, -1);
        for (int t = 0; t < treeCount; t++) {
            const MtbdTreeRecord& tree = gMtbdTrees[t];
            for (int k = tree.firstOperation; k < tree.firstOperation + tree.operationCount; k++) gMtbdOpInCall[k] = 1;
            gMtbdRootTree[tree.firstOperation + tree.operationCount - 1] = t;
        }
        gMtbdTopTrees.clear();
        for (int t = 0; t < treeCount; t++) {
            const MtbdTreeRecord& tree = gMtbdTrees[t];
            if (gMtbdTaskOf[tree.firstOperation + tree.operationCount - 1] < 0) gMtbdTopTrees.push_back(t);
        }
        gMtbdListedTop.clear();
        for (size_t i = 0; i < gMtbdTopOps.size(); i++) {
            if (gMtbdOpInCall[gMtbdTopOps[i]]) gMtbdListedTop.push_back(gMtbdTopOps[i]);
        }
        gMtbdListedTasks.clear();
        for (size_t i = 0; i < gMtbdTaskRoots.size(); i++) {
            if (gMtbdOpInCall[gMtbdTaskRoots[i]]) gMtbdListedTasks.push_back((int) i);
        }
        scheduleMtbdPhases(gMtbdListedTop, true, 2 * threads);
        const int phases = (int) gMtbdPhaseParallel.size();
        const int topTrees = (int) gMtbdTopTrees.size();
        const int tasks = (int) gMtbdListedTasks.size();
#pragma omp parallel num_threads(threads) if(threads > 1)
        {
            MtbdThreadData& w = gMtbdThreadData[getMtbdThreadNumber()];
#pragma omp for schedule(dynamic, 1)
            for (int i = 0; i < topTrees; i++) {
                const int t = gMtbdTopTrees[i];
                const MtbdJournalMark mark = getMtbdJournalMark(w.journal);
                addMtbdReverseRecord(w, -1 - t, seedMtbdTree(gMtbdTrees[t], w), mark);
            }
            for (int ph = 0; ph < phases; ph++) {
                const int from = gMtbdPhaseStart[ph];
                const int to = gMtbdPhaseStart[ph + 1];
                if (gMtbdPhaseParallel[ph]) {
#pragma omp for schedule(static)
                    for (int i = from; i < to; i++) {
                        const int item = gMtbdPhaseOrder[i];
                        const MtbdJournalMark mark = getMtbdJournalMark(w.journal);
                        addMtbdReverseRecord(w, item, reverseMtbdOperation(gMtbdOperations[item], w), mark);
                    }
                } else {
#pragma omp single
                    {
                        for (int i = from; i < to; i++) {
                            const int item = gMtbdPhaseOrder[i];
                            const MtbdJournalMark mark = getMtbdJournalMark(w.journal);
                            addMtbdReverseRecord(w, item, reverseMtbdOperation(gMtbdOperations[item], w), mark);
                        }
                    }
                }
            }
#pragma omp for schedule(static, 1)
            for (int i = 0; i < tasks; i++) {
                const int task = gMtbdListedTasks[i];
                const int root = gMtbdTaskRoots[task];
                if (gMtbdRootTree[root] >= 0) {
                    const int t = gMtbdRootTree[root];
                    const MtbdJournalMark mark = getMtbdJournalMark(w.journal);
                    addMtbdReverseRecord(w, -1 - t, seedMtbdTree(gMtbdTrees[t], w), mark);
                }
                for (int j = gMtbdTaskStart[task + 1] - 1; j >= gMtbdTaskStart[task]; j--) {
                    const int item = gMtbdTaskOps[j];
                    const MtbdJournalMark mark = getMtbdJournalMark(w.journal);
                    addMtbdReverseRecord(w, item, reverseMtbdOperation(gMtbdOperations[item], w), mark);
                }
            }
        }
        gMtbdOpThread.assign((size_t) count, -1);
        gMtbdOpRecord.assign((size_t) count, -1);
        gMtbdSeedThread.assign((size_t) treeCount, -1);
        gMtbdSeedRecord.assign((size_t) treeCount, -1);
        for (int t = 0; t < threads; t++) {
            const std::vector<MtbdReverseRecord>& made = gMtbdThreadData[t].records;
            for (size_t r = 0; r < made.size(); r++) {
                const int item = made[r].item;
                if (item >= 0) {
                    gMtbdOpThread[item] = t;
                    gMtbdOpRecord[item] = (int) r;
                } else {
                    gMtbdSeedThread[-1 - item] = t;
                    gMtbdSeedRecord[-1 - item] = (int) r;
                }
            }
        }
        for (int t = 0; t < treeCount && replayed == BEAGLE_SUCCESS; t++) {
            const MtbdTreeRecord& tree = gMtbdTrees[t];
            double* treeGradient = rateGradient + (size_t) t * (size_t) treeStride;
            const MtbdReverseRecord& seed = gMtbdThreadData[gMtbdSeedThread[t]].records[gMtbdSeedRecord[t]];
            replayed = seed.status;
            if (replayed == BEAGLE_SUCCESS) {
                replayed = replayMtbdJournal(gMtbdSeedThread[t], seed.from, seed.to, treeGradient);
            }
            for (int k = tree.firstOperation + tree.operationCount - 1;
                 k >= tree.firstOperation && replayed == BEAGLE_SUCCESS; k--) {
                const MtbdReverseRecord& record = gMtbdThreadData[gMtbdOpThread[k]].records[gMtbdOpRecord[k]];
                replayed = record.status;
                if (replayed == BEAGLE_SUCCESS) {
                    replayed = replayMtbdJournal(gMtbdOpThread[k], record.from, record.to, treeGradient);
                }
            }
        }
    }
    if (replayed != BEAGLE_SUCCESS) return replayed;

    if (partialAdjointBufferBase != BEAGLE_OP_NONE) {
        const int d = kStateCount;
        for (int t = 0; t < treeCount; t++) {
            const MtbdTreeRecord& tree = gMtbdTrees[t];
            for (int k = tree.firstOperation; k < tree.firstOperation + tree.operationCount; k++) {
                const int row = gMtbdOperations[k].node;
                REALTYPE* target = gPartials[partialAdjointBufferBase + row];
                if (target == NULL || !gMtbdHasAdjoint[row]) continue;
                const double* adjoint = &gMtbdAdjoint[(size_t) row * d];
                for (int i = 0; i < d; i++) target[i] = (REALTYPE) adjoint[i];
            }
        }
    }
    kMtbdReverseValid = true;
    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::gatherMtbdDeposits(int matrixAdjointBufferBase) {
    if (!kMtbdAllocated) return BEAGLE_ERROR_GENERAL;
    if (!kMtbdReverseValid) return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    const MtbdTableIndexPlan& plan = kMtbdPlan;
    const int nodes = gMtbdLayout.nodeCount;
    const int levels = plan.levelCount;
    const long long base = matrixAdjointBufferBase;
    if (base < 0 || base + plan.forwardProductMatrixBase + (long long) levels * nodes > kMatrixCount
        || base + plan.inverseProductMatrixBase + (long long) levels * nodes > kMatrixCount) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    prepareMtbdThreads();
    const bool zeroed = !isMtbdTableAdjointCurrent();
    if (zeroed) {
        const int rc = ensureMtbdTableAdjoint();
        if (rc != BEAGLE_SUCCESS) return rc;
    }
    const int rc = prepareMtbdGather();
    if (rc != BEAGLE_SUCCESS) return rc;
    const int slots = getMtbdSlotCount();
    const int threads = kMtbdThreadCount;
    size_t total = 0;
    for (size_t g = 0; g < gMtbdSegments.size(); g++) total += gMtbdSegments[g].to - gMtbdSegments[g].from;
    const int stretches = slots > 0 && total > 0 ? threads : 0;
    gMtbdGatherCounts.assign((size_t) stretches * slots, 0);
    gMtbdGatherTotals.assign((size_t) slots, 0);
    const int dd = kStateCount * kStateCount;
#pragma omp parallel num_threads(threads) if(threads > 1)
    {
#pragma omp for schedule(static)
        for (int c = 0; c < stretches; c++) {
            countMtbdDeposits(total * c / stretches, total * (c + 1) / stretches,
                              &gMtbdGatherCounts[(size_t) c * slots]);
        }
#pragma omp for schedule(static)
        for (int slot = 0; slot < slots; slot++) {
            int sum = 0;
            for (int c = 0; c < stretches; c++) sum += gMtbdGatherCounts[(size_t) c * slots + slot];
            gMtbdGatherTotals[slot] = sum;
        }
#pragma omp single
        setMtbdSlotStarts(slots > 0 ? &gMtbdGatherTotals[0] : NULL);
#pragma omp for schedule(static)
        for (int slot = 0; slot < slots; slot++) {
            int fill = gMtbdSlotStart[slot];
            for (int c = 0; c < stretches; c++) {
                const int count = gMtbdGatherCounts[(size_t) c * slots + slot];
                gMtbdGatherCounts[(size_t) c * slots + slot] = fill;
                fill += count;
            }
        }
#pragma omp for schedule(static)
        for (int c = 0; c < stretches; c++) {
            placeMtbdDeposits(total * c / stretches, total * (c + 1) / stretches,
                              &gMtbdGatherCounts[(size_t) c * slots]);
        }
        if (!zeroed) {
#pragma omp for schedule(static)
            for (int n = 0; n < nodes; n++) resetMtbdTableAdjointNode(n);
        }
#pragma omp for schedule(dynamic, 4)
        for (int slot = 0; slot < slots; slot++) gatherMtbdSlot(slot);
#pragma omp for schedule(static)
        for (int n = 0; n < nodes; n++) {
            for (int k = 0; k < levels; k++) {
                writeMtbdMatrix(base + plan.forwardProductMatrixBase + levels * n + k, &gMtbdFBar[k][(size_t) n * dd]);
                writeMtbdMatrix(base + plan.inverseProductMatrixBase + levels * n + k, &gMtbdGBar[k][(size_t) n * dd]);
            }
        }
    }
    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::updateMtbdFlowTableGrad(int matrixAdjointBufferBase) {
    if (!kMtbdAllocated) return BEAGLE_ERROR_GENERAL;
    if (!kMtbdTableValid) return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    const MtbdTableLayout& layout = gMtbdLayout;
    const MtbdTableIndexPlan& plan = kMtbdPlan;
    const int nodes = layout.nodeCount;
    const int blocks = layout.blockCount;
    const int levels = plan.levelCount;
    const long long base = matrixAdjointBufferBase;
    if (base < 0 || base + plan.propagatorMatrixBase + 2LL * nodes > kMatrixCount
        || base + plan.forwardProductMatrixBase + (long long) levels * nodes > kMatrixCount
        || base + plan.inverseProductMatrixBase + (long long) levels * nodes > kMatrixCount
        || base + plan.generatorMatrixBase + 2LL * nodes > kMatrixCount) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    if (!kMtbdProductsValid) return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    prepareMtbdThreads();
    const int d = kStateCount;
    const int dd = d * d;
    const bool zeroed = !isMtbdTableAdjointCurrent();
    if (zeroed) {
        const int rc = ensureMtbdTableAdjoint();
        if (rc != BEAGLE_SUCCESS) return rc;
    }
    if (gMtbdLayout.derivatives < 1 || gMtbdLayout.derivatives > 2) return BEAGLE_ERROR_OUT_OF_RANGE;
    const std::vector<double> zero((size_t) d * d, 0.0);
    const int threads = kMtbdThreadCount;
#pragma omp parallel num_threads(threads) if(threads > 1)
    {
        MtbdThreadData& w = gMtbdThreadData[getMtbdThreadNumber()];
#pragma omp for schedule(static)
        for (int n = 0; n < nodes; n++) {
            if (!zeroed) resetMtbdTableAdjointNode(n);
            for (int k = 0; k < levels; k++) {
                readMtbdMatrix(base + plan.forwardProductMatrixBase + levels * n + k, &gMtbdFBar[k][(size_t) n * dd]);
                readMtbdMatrix(base + plan.inverseProductMatrixBase + levels * n + k, &gMtbdGBar[k][(size_t) n * dd]);
            }
        }
#pragma omp for schedule(dynamic, 1)
        for (int b = 0; b < blocks; b++) sweepMtbdTableBlock(b, w);
#pragma omp for schedule(static)
        for (int n = 0; n < nodes; n++) {
            writeMtbdMatrix(base + plan.forwardProductMatrixBase + levels * n, &gMtbdFBar[0][(size_t) n * dd]);
            writeMtbdMatrix(base + plan.inverseProductMatrixBase + levels * n, &gMtbdGBar[0][(size_t) n * dd]);
            writeMtbdMatrix(base + plan.generatorMatrixBase + 2 * n, &gMtbdTableABar[(size_t) n * dd]);
            writeMtbdMatrix(base + plan.generatorMatrixBase + 2 * n + 1,
                            gMtbdLayout.derivatives == 2 ? &gMtbdTableASlopeBar[(size_t) n * dd] : &zero[0]);
            writeMtbdMatrix(base + plan.propagatorMatrixBase + 2 * n, &gMtbdTableMBar[(size_t) n * dd]);
            writeMtbdMatrix(base + plan.propagatorMatrixBase + 2 * n + 1, &gMtbdTableMInverseBar[(size_t) n * dd]);
        }
    }
    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::resetMtbdRateSums() {
    const size_t d = (size_t) kStateCount;
    gMtbdRateSumsOuter.assign((size_t) kMtbdEpochCount * d * d, 0.0);
    gMtbdRateSumsCombined.assign((size_t) kMtbdEpochCount * (kMtbdCladogenetic ? d * d : d), 0.0);
    kMtbdRateSumsValid = false;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdSinkTerms(int slopeCall, int epoch,
                                                          const double* adjoint, const double* slope,
                                                          const double* extinction, double* combinedTerms,
                                                          double* source, double* cotangent,
                                                          MtbdThreadData& w) const {
    const int d = kStateCount;
    double* pointDiagonal = w.sinkPointDiagonal.data();
    double* pointRowTimesR = w.sinkRowTimesR.data();
    if (!slopeCall) {
        for (int a = 0; a < d; a++) {
            const double* adjointRow = adjoint + (size_t) a * d;
            double daa = adjointRow[a];
            double ea = extinction[a];
            int row = a * d;
            if (kMtbdCladogenetic) {
                const double* ra = &gMtbdR[((size_t) epoch * kStateCount + a) * kStateCount];
                double rowTimesR = 0.0;
                for (int b = 0; b < d; b++) {
                    double entry = adjointRow[b];
                    combinedTerms[row + b] = daa * (extinction[b] - 1.0) + ea * entry;
                    rowTimesR += entry * ra[b];
                }
                pointRowTimesR[a] = rowTimesR;
            } else {
                combinedTerms[a] = daa * (ea - 1.0) + ea * daa;
            }
            pointDiagonal[a] = daa;
        }
        multiplyMtbdBirth(epoch, pointDiagonal, pointRowTimesR, source);
        return;
    }
    for (int a = 0; a < d; a++) {
        const double* x = adjoint + (size_t) a * d;
        double xaa = x[a];
        if (kMtbdCladogenetic) {
            const double* ra = &gMtbdR[((size_t) epoch * kStateCount + a) * kStateCount];
            double rowTimesR = 0.0;
            for (int b = 0; b < d; b++) {
                combinedTerms[a * d + b] = xaa * slope[b] + slope[a] * x[b];
                rowTimesR += x[b] * ra[b];
            }
            pointRowTimesR[a] = rowTimesR;
        } else {
            combinedTerms[a] = 2.0 * slope[a] * xaa;
        }
        pointDiagonal[a] = xaa;
    }
    multiplyMtbdBirth(epoch, pointDiagonal, pointRowTimesR, cotangent);
    calcMtbdGeneratorShift(epoch, extinction, w.sinkShift.data());
    multiplyMtbdGeneratorTransposed(epoch, extinction, w.sinkShift.data(), cotangent, source);
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::multiplyMtbdBirth(int epoch,
                                                          const double* pointDiagonal, const double* pointRowTimesR,
                                                          double* out) const {
    const int d = kStateCount;
    if (!kMtbdCladogenetic) {
        for (int k = 0; k < d; k++) {
            out[k] = 2.0 * gMtbdBirth[(size_t) epoch * kStateCount + k] * pointDiagonal[k];
        }
    } else {
        for (int k = 0; k < d; k++) {
            const double* vk = &gMtbdV[((size_t) epoch * kStateCount + k) * kStateCount];
            double viaDiagonal = 0.0;
            for (int i = 0; i < d; i++) viaDiagonal += vk[i] * pointDiagonal[i];
            out[k] = viaDiagonal + pointRowTimesR[k];
        }
    }
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdHermiteTerms(double age, const double* value, int* rows,
                                                             double* terms) const {
    const int d = kStateCount;
    MtbdExtinctionRead read;
    locateMtbdExtinction(age, read);
    rows[1] = rows[2] = rows[3] = -1;
    if (!read.interior) {
        rows[0] = read.node;
        for (int k = 0; k < d; k++) terms[k] = value[k];
        return;
    }
    const double* w = read.weights;
    rows[0] = read.node;
    rows[1] = read.node + 1;
    for (int k = 0; k < d; k++) {
        terms[k] = w[0] * value[k];
        terms[d + k] = w[1] * value[k];
    }
    const double low = read.step * w[2];
    const double high = read.step * w[3];
    if (low != 0.0) {
        rows[2] = read.slopeLow;
        for (int k = 0; k < d; k++) terms[2 * d + k] = low * value[k];
    }
    if (high != 0.0) {
        rows[3] = read.slopeHigh;
        for (int k = 0; k < d; k++) terms[3 * d + k] = high * value[k];
    }
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::accumulateMtbdSinkCalls(double* gradient) {
    const int d = kStateCount;
    const size_t dd = (size_t) d * d;
    const int calls = (int) gMtbdSinkCalls.size();
    const int width = (int) (kMtbdCladogenetic ? dd : (size_t) d);
    const int epochs = kMtbdEpochCount;
    gMtbdSinkKind.resize((size_t) calls);
    const int entries = (int) dd + width;
    gMtbdSinkTerms.resize((size_t) calls * entries);
    gMtbdSinkRows.resize((size_t) 4 * calls);
    gMtbdSinkSource.resize((size_t) 4 * d * calls);
    gMtbdSinkCotangent.resize((size_t) d * calls);
    if (calls == 0) return;
    if (!kMtbdRateSumsValid) {
        std::fill(gMtbdRateSumsOuter.begin(), gMtbdRateSumsOuter.end(), 0.0);
        std::fill(gMtbdRateSumsCombined.begin(), gMtbdRateSumsCombined.end(), 0.0);
        kMtbdRateSumsValid = true;
    }
    ensureMtbdPointSources();
    double* point = gMtbdPointSources.data();
    const int count = kMtbdThreadCount;
#pragma omp parallel num_threads(count) if(count > 1)
    {
        MtbdThreadData& w = gMtbdThreadData[getMtbdThreadNumber()];
        double* source = &w.matrix[dd];
#pragma omp for schedule(static)
        for (int i = 0; i < calls; i++) {
            const MtbdSinkCall& call = gMtbdSinkCalls[i];
            gMtbdSinkKind[i] = 2 * call.epoch + call.slope;
            double* row = &gMtbdSinkTerms[(size_t) i * entries];
            if (!call.slope) {
                for (size_t k = 0; k < dd; k++) row[k] = call.adjoint[k];
            }
            calcMtbdSinkTerms(call.slope, call.epoch, call.adjoint, call.slopeE, call.extinction, row + dd,
                              source, call.slope ? &gMtbdSinkCotangent[(size_t) i * d] : NULL, w);
            calcMtbdHermiteTerms(call.age, source, &gMtbdSinkRows[(size_t) 4 * i],
                                 &gMtbdSinkSource[(size_t) 4 * d * i]);
        }
    }
    bool slopeRows = false, slopeCalls = false;
    for (int i = 0; i < calls; i++) {
        slopeRows = slopeRows || gMtbdSinkRows[(size_t) 4 * i + 2] >= 0 || gMtbdSinkRows[(size_t) 4 * i + 3] >= 0;
        slopeCalls = slopeCalls || (gMtbdSinkKind[i] & 1) != 0;
    }
    if (slopeRows) ensureMtbdSlopeSources();
    double* slope = slopeRows ? gMtbdSlopeSources.data() : NULL;
    const int pointRows = kMtbdSourcePointRows;
    const int rowsTotal = pointRows + (slopeRows ? kMtbdSourceSlopeRows : 0);
    const int chunk = 8;
    const int outerChunks = (int) ((dd + chunk - 1) / chunk);
    const int combinedChunks = (width + chunk - 1) / chunk;
    const int sumTasks = epochs * (outerChunks + combinedChunks);
    const int rowTasks = count > 1 ? count : 1;
    const int typeTasks = slopeCalls ? d : 0;
    const int tasks = sumTasks + rowTasks + typeTasks;
    const int perType = mtbdTypeSumWidth(d);
    const int ld = (d + 7) & ~7;
    const size_t sumStride = mtbdSliceStride((size_t) epochs * perType, 8);
    const size_t indexStride = mtbdSliceStride((size_t) getMtbdTypeEntryCount(), 16);
    gMtbdTypeSums.resize(typeTasks * sumStride);
    gMtbdTypeIndex.resize(typeTasks * indexStride);
#pragma omp parallel for num_threads(count) schedule(dynamic, 1) if(count > 1)
    for (int task = 0; task < tasks; task++) {
        if (task < sumTasks) {
            const int e = task / (outerChunks + combinedChunks);
            const int c = task % (outerChunks + combinedChunks);
            const bool outer = c < outerChunks;
            const int k0 = (outer ? c : c - outerChunks) * chunk;
            const int limit = outer ? (int) dd : width;
            const int k1 = k0 + chunk < limit ? k0 + chunk : limit;
            double* sum = outer ? &gMtbdRateSumsOuter[(size_t) e * dd] : &gMtbdRateSumsCombined[(size_t) e * width];
            double acc[8];
            for (int k = k0; k < k1; k++) acc[k - k0] = sum[k];
            for (int i = 0; i < calls; i++) {
                const int kind = gMtbdSinkKind[i];
                if ((kind >> 1) != e || (outer && (kind & 1))) continue;
                const double* term = &gMtbdSinkTerms[(size_t) i * entries + (outer ? 0 : dd)];
                for (int k = k0; k < k1; k++) acc[k - k0] += term[k];
            }
            for (int k = k0; k < k1; k++) sum[k] = acc[k - k0];
        } else if (task < sumTasks + rowTasks) {
            const int r = task - sumTasks;
            const int lo = (int) ((long long) rowsTotal * r / rowTasks);
            const int hi = (int) ((long long) rowsTotal * (r + 1) / rowTasks);
            for (int i = 0; i < calls; i++) {
                const int* rows = &gMtbdSinkRows[(size_t) 4 * i];
                const double* terms = &gMtbdSinkSource[(size_t) 4 * d * i];
                for (int s = 0; s < 4; s++) {
                    const int row = rows[s];
                    if (row < 0) continue;
                    const int at = s < 2 ? row : pointRows + row;
                    if (at < lo || at >= hi) continue;
                    double* to = (s < 2 ? point : slope) + (size_t) row * d;
                    const double* from = terms + (size_t) s * d;
                    for (int k = 0; k < d; k++) to[k] += from[k];
                }
            }
        } else {
            const int a = task - sumTasks - rowTasks;
            double* acc = &gMtbdTypeSums[a * sumStride];
            int* index = &gMtbdTypeIndex[a * indexStride];
            readMtbdTypeSums(a, gradient, index, acc);
            for (int i = 0; i < calls; i++) {
                if (!(gMtbdSinkKind[i] & 1)) continue;
                const MtbdSinkCall& call = gMtbdSinkCalls[i];
                mtbdAddTypeTerms(a, call.extinction, &gMtbdSinkCotangent[(size_t) i * d], 1.0,
                                 acc + (size_t) call.epoch * perType, d, ld, kMtbdCladogenetic);
            }
            writeMtbdTypeSums(a, acc, index, gradient);
        }
    }
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::flushMtbdRateSums(double* gradient) {
    if (!kMtbdRateSumsValid) return;
    const int d = kStateCount;
    const int perEpoch = kMtbdRatesPerEpoch;
    for (int epoch = 0; epoch < kMtbdEpochCount; epoch++) {
        const double* outer = &gMtbdRateSumsOuter[(size_t) epoch * kStateCount * kStateCount];
        const double* combined = &gMtbdRateSumsCombined[(size_t) epoch * (kMtbdCladogenetic
                                                                          ? (size_t) kStateCount * kStateCount
                                                                          : (size_t) kStateCount)];
        const int base = epoch * perEpoch;
        int migrationAt = d > 1 ? base + 3 * d : 0;
        int crossAt = kMtbdCladogenetic && d > 1 ? base + 3 * d + d * (d - 1) : 0;
        for (int a = 0; a < d; a++) {
            double diagonal = outer[a * d + a];
            gradient[base + a] += combined[kMtbdCladogenetic ? a * d + a : a];
            gradient[base + d + a] -= diagonal;
            gradient[base + 2 * d + a] -= diagonal;
            for (int b = 0; b < d; b++) {
                if (a == b) continue;
                gradient[migrationAt++] += outer[a * d + b] - diagonal;
                if (kMtbdCladogenetic) gradient[crossAt++] += combined[a * d + b];
            }
        }
    }
    std::fill(gMtbdRateSumsOuter.begin(), gMtbdRateSumsOuter.end(), 0.0);
    std::fill(gMtbdRateSumsCombined.begin(), gMtbdRateSumsCombined.end(), 0.0);
    kMtbdRateSumsValid = false;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::updateMtbdFlowCellsGrad(const MtbdRateBuffers* rates,
                                                                int matrixAdjointBufferBase, double* rateGradient) {
    if constexpr (!std::is_same_v<REALTYPE, double>) {
        return denseMatricesOnDemand() ? BEAGLE_ERROR_NO_IMPLEMENTATION : BEAGLE_ERROR_GENERAL;
    } else {
        if (denseMatricesOnDemand()) return BEAGLE_ERROR_NO_IMPLEMENTATION;
        if (!kMtbdAllocated) return BEAGLE_ERROR_GENERAL;
        if (!kMtbdTableValid) return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int rc = checkMtbdRates(rates);
        if (rc != BEAGLE_SUCCESS) return rc;
        const MtbdTableLayout& layout = gMtbdLayout;
        const MtbdTableIndexPlan& plan = kMtbdPlan;
        const long long nodes = layout.nodeCount;
        const long long base = matrixAdjointBufferBase;
        if (rateGradient == NULL || base < 0 || base + plan.propagatorMatrixBase + 2 * nodes > kMatrixCount
            || base + plan.generatorMatrixBase + 2 * nodes > kMatrixCount) {
            return BEAGLE_ERROR_OUT_OF_RANGE;
        }
        prepareMtbdThreads();
        const int d = kStateCount;
        const size_t dd = (size_t) d * d;
        const int nodeCount = layout.nodeCount;
        const int cells = layout.cellCount;
        const bool slope = kMtbdDerivatives == 2;
        const int threads = kMtbdThreadCount;
        const int cellChunk = getMtbdChunk(cells);

        const size_t size = (size_t) nodeCount * dd;
        const bool sized = gMtbdNodeABar.size() == size;
        if (!sized) {
            gMtbdNodeABar.assign(size, 0.0);
            gMtbdNodeASlopeBar.assign(size, 0.0);
            gMtbdCellMBar.assign(size, 0.0);
            gMtbdCellMInvBar.assign(size, 0.0);
        }
        gMtbdCellStatus.assign((size_t) nodeCount, BEAGLE_SUCCESS);
        int failed = -1;
#pragma omp parallel num_threads(threads) if(threads > 1)
        {
#pragma omp for schedule(static)
            for (int n = 0; n < nodeCount; n++) {
                if (sized) {
                    std::fill(gMtbdNodeASlopeBar.begin() + (std::ptrdiff_t) (n * dd),
                              gMtbdNodeASlopeBar.begin() + (std::ptrdiff_t) ((n + 1) * dd), 0.0);
                    std::fill(gMtbdCellMBar.begin() + (std::ptrdiff_t) (n * dd),
                              gMtbdCellMBar.begin() + (std::ptrdiff_t) ((n + 1) * dd), 0.0);
                    std::fill(gMtbdCellMInvBar.begin() + (std::ptrdiff_t) (n * dd),
                              gMtbdCellMInvBar.begin() + (std::ptrdiff_t) ((n + 1) * dd), 0.0);
                }
                readMtbdMatrix(base + plan.generatorMatrixBase + 2 * n, &gMtbdNodeABar[n * dd]);
                if (slope) readMtbdMatrix(base + plan.generatorMatrixBase + 2 * n + 1, &gMtbdNodeASlopeBar[n * dd]);
            }
#pragma omp for schedule(static)
            for (int c = 0; c < cells; c++) {
                const int n = layout.cellNode[c];
                readMtbdMatrix(base + plan.propagatorMatrixBase + 2 * n, &gMtbdCellMBar[n * dd]);
                readMtbdMatrix(base + plan.propagatorMatrixBase + 2 * n + 1, &gMtbdCellMInvBar[n * dd]);
                if (!isMtbdEigenRoute(gMtbdCellRoute[n])) continue;
                const REALTYPE* evec = NULL;
                const REALTYPE* ievc = NULL;
                const REALTYPE* evals = NULL;
                const int got = gEigenDecomposition->getRawEigenDecomposition(plan.eigenIndexBase + n, &evec, &ievc,
                                                                              &evals);
                if (got != BEAGLE_SUCCESS || evec == NULL || ievc == NULL || evals == NULL) {
                    gMtbdCellStatus[n] = BEAGLE_ERROR_GENERAL;
                }
            }
#pragma omp single
            {
                for (int c = 0; c < cells && failed < 0; c++) {
                    if (gMtbdCellStatus[layout.cellNode[c]] != BEAGLE_SUCCESS) failed = layout.cellNode[c];
                }
            }
        }
        if (failed >= 0) return gMtbdCellStatus[failed];

        rc = bindMtbdSources();
        if (rc != BEAGLE_SUCCESS) return rc;
        if (kMtbdMagnusOrder != layout.magnusOrder) return BEAGLE_ERROR_GENERAL;
        const int points = kMtbdGaussPoints;
        if (gMtbdOmegaBar.size() != size) gMtbdOmegaBar.assign(size, 0.0);
        if (gMtbdCellGaussBar.size() != (size_t) nodeCount * points * dd) {
            gMtbdCellGaussBar.assign((size_t) nodeCount * points * dd, 0.0);
        }
        const size_t blockStride = mtbdSliceStride((size_t) 2 * d, 16);
        const size_t scratchStride = mtbdSliceStride(4 * dd, 8);
        const size_t ratesStride = mtbdSliceStride(dd, 8);
        gMtbdBasisBlocks.resize(threads * blockStride);
        gMtbdBasisScratch.resize(threads * scratchStride);
        gMtbdBasisRates.resize(threads * ratesStride);
#pragma omp parallel num_threads(threads) if(threads > 1)
        {
            const int me = getMtbdThreadNumber();
            MtbdThreadData& w = gMtbdThreadData[me];
            int* blockStarts = &gMtbdBasisBlocks[me * blockStride];
            int* blockDims = blockStarts + d;
            REALTYPE* localTemp = &gMtbdBasisScratch[me * scratchStride];
            REALTYPE* transformed = localTemp + dd;
            REALTYPE* basis = transformed + dd;
            REALTYPE* shared = basis + dd;
            double* basisRates = &gMtbdBasisRates[me * ratesStride];
#pragma omp for schedule(static)
            for (int n = 0; n < nodeCount; n++) {
                std::fill(&gMtbdOmegaBar[n * dd], &gMtbdOmegaBar[n * dd] + dd, 0.0);
            }
#pragma omp for schedule(dynamic, cellChunk)
            for (int c = 0; c < cells; c++) {
                const int n = layout.cellNode[c];
                double* omegaBar = &gMtbdOmegaBar[n * dd];
                if (isMtbdEigenRoute(gMtbdCellRoute[n])) {
                    const REALTYPE* evec = NULL;
                    const REALTYPE* ievc = NULL;
                    const REALTYPE* evals = NULL;
                    gEigenDecomposition->getRawEigenDecomposition(plan.eigenIndexBase + n, &evec, &ievc, &evals);
                    const int blocks = eigenBasisBlocks(evals, 1, blockStarts, blockDims);
                    std::fill(basis, basis + dd, REALTYPE(0));
                    addEigenBasisTerms(evec, ievc, evals, blockStarts, blockDims, blocks,
                                       gTransitionMatrices[base + plan.propagatorMatrixBase + 2 * n],
                                       kTransPaddedStateCount, (REALTYPE) 1.0, localTemp, transformed, basis);
                    addEigenBasisTerms(evec, ievc, evals, blockStarts, blockDims, blocks,
                                       gTransitionMatrices[base + plan.propagatorMatrixBase + 2 * n + 1],
                                       kTransPaddedStateCount, (REALTYPE) -1.0, localTemp, transformed, basis);
                    std::fill(shared, shared + dd, REALTYPE(0));
                    for (size_t k = 0; k < dd; k++) shared[k] += basis[k];
                    eigenBasisToRates(evec, ievc, shared, localTemp, basisRates);
                    for (int i = 0; i < d; i++) {
                        for (int j = 0; j < d; j++) omegaBar[i * d + j] = 0.0 + basisRates[j * d + i];
                    }
                } else if (!calcMtbdOmegaBarFrechet(&gMtbdCellOmega[0] + n * dd, &gMtbdCellMBar[n * dd],
                                                    &gMtbdCellMInvBar[n * dd], d, w, omegaBar)) {
                    gMtbdCellStatus[n] = BEAGLE_ERROR_FLOATING_POINT;
                    continue;
                }
                calcMtbdMagnusAdjoint(layout.blockStep[layout.cellBlock[c]], &gMtbdGaussA[0] + n * points * dd,
                                      omegaBar, &gMtbdCellGaussBar[(size_t) n * points * dd], w);
                gMtbdCellStatus[n] = BEAGLE_SUCCESS;
            }
        }
        resetMtbdRateSums();
        const int stopped = prepareMtbdSinkCalls(points);
        accumulateMtbdSinkCalls(rateGradient);
        if (stopped != BEAGLE_SUCCESS) return stopped;
        flushMtbdRateSums(rateGradient);
        return BEAGLE_SUCCESS;
    }
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::updateMtbdExtinctionGrad(const MtbdRateBuffers* rates, double* rateGradient) {
    if constexpr (!std::is_same_v<REALTYPE, double>) {
        return denseMatricesOnDemand() ? BEAGLE_ERROR_NO_IMPLEMENTATION : BEAGLE_ERROR_GENERAL;
    } else {
        if (denseMatricesOnDemand()) return BEAGLE_ERROR_NO_IMPLEMENTATION;
        if (!kMtbdAllocated) return BEAGLE_ERROR_GENERAL;
        if (!kMtbdExtinctionValid) return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int rc = checkMtbdRates(rates);
        if (rc != BEAGLE_SUCCESS) return rc;
        if (rateGradient == NULL) return BEAGLE_ERROR_OUT_OF_RANGE;
        prepareMtbdThreads();
        rc = bindMtbdSources();
        if (rc != BEAGLE_SUCCESS) return rc;
        if (kMtbdArithmetic == BEAGLE_MTBD_ARITHMETIC_REFERENCE) {
            return accumulateMtbdExtinctionAdjoint(rateGradient);
        }
        rc = prepareMtbdExtinctionSweep();
        if (rc == 1) return accumulateMtbdExtinctionAdjoint(rateGradient);
        if (rc != BEAGLE_SUCCESS) return rc;
        const int steps = kMtbdGridSize;
        const int types = kStateCount;
        const int threads = kMtbdThreadCount;
        const int ranges = threads > 1 ? std::min(32, std::max(1, steps / 512)) : 1;
        const auto top = [steps, ranges](int w) { return steps - (int) ((long long) steps * w / ranges); };
#pragma omp parallel num_threads(threads) if(threads > 1)
        {
#pragma omp for schedule(static)
            for (int n = 0; n <= steps; n++) sweepMtbdExtinctionNode(n);
            for (int w = 0; w <= ranges; w++) {
#pragma omp for schedule(dynamic, 1)
                for (int task = 0; task <= types; task++) {
                    if (task == 0 && w < ranges) {
                        sweepMtbdExtinctionCostate(top(w), top(w + 1));
                    } else if (task > 0 && w > 0) {
                        sweepMtbdExtinctionType(task - 1, top(w - 1), top(w), rateGradient);
                    }
                }
            }
        }
        return BEAGLE_SUCCESS;
    }
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::getMtbdBuffer(int bufferIndex, double* out) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleCPUImpl::getMtbdBuffer\n");
#endif

    if constexpr (!std::is_same_v<REALTYPE, double>) {
        return denseMatricesOnDemand() ? BEAGLE_ERROR_NO_IMPLEMENTATION : BEAGLE_ERROR_GENERAL;
    } else {
        if (denseMatricesOnDemand()) return BEAGLE_ERROR_NO_IMPLEMENTATION;
        if (!kMtbdAllocated) return BEAGLE_ERROR_GENERAL;
        if (out == NULL) return BEAGLE_ERROR_OUT_OF_RANGE;
        const size_t d = (size_t) kStateCount;
        switch (bufferIndex) {
            case BEAGLE_MTBD_BUFFER_ARITHMETIC:
                out[0] = (double) kMtbdArithmetic;
                return BEAGLE_SUCCESS;
            case BEAGLE_MTBD_BUFFER_PASS_PARALLEL_MIN_OPERATIONS:
                out[0] = (double) kMtbdParallelMinOperations;
                return BEAGLE_SUCCESS;
            case BEAGLE_MTBD_BUFFER_EXTINCTION_POINT_SOURCES:
            case BEAGLE_MTBD_BUFFER_EXTINCTION_SLOPE_SOURCES: {
                if (!kMtbdExtinctionValid) return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
                const bool point = bufferIndex == BEAGLE_MTBD_BUFFER_EXTINCTION_POINT_SOURCES;
                const size_t count = (size_t) (point ? kMtbdGridSize + 1 : kMtbdSlopeRowCount) * d;
                const bool present = isMtbdSourcesBound()
                                     && (point ? kMtbdPointSourcesValid : kMtbdSlopeSourcesValid);
                if (present) {
                    if (count > 0) {
                        std::memcpy(out, point ? gMtbdPointSources.data() : gMtbdSlopeSources.data(),
                                    count * sizeof(double));
                    }
                } else {
                    for (size_t k = 0; k < count; k++) out[k] = 0.0;
                }
                return BEAGLE_SUCCESS;
            }
            case BEAGLE_MTBD_BUFFER_TABLE_COUNTS:
                if (kMtbdNeededNodes >= 0) {
                    out[0] = kMtbdNeededNodes;
                    out[1] = kMtbdNeededBlocks;
                    return BEAGLE_SUCCESS;
                }
                if (!kMtbdTableValid) return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
                out[0] = gMtbdLayout.nodeCount;
                out[1] = gMtbdLayout.blockCount;
                return BEAGLE_SUCCESS;
            default:
                return BEAGLE_ERROR_OUT_OF_RANGE;
        }
    }
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::setMtbdBuffer(int bufferIndex, const double* in) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleCPUImpl::setMtbdBuffer\n");
#endif

    if constexpr (!std::is_same_v<REALTYPE, double>) {
        return denseMatricesOnDemand() ? BEAGLE_ERROR_NO_IMPLEMENTATION : BEAGLE_ERROR_GENERAL;
    } else {
        if (denseMatricesOnDemand()) return BEAGLE_ERROR_NO_IMPLEMENTATION;
        if (!kMtbdAllocated) return BEAGLE_ERROR_GENERAL;
        if (in == NULL) return BEAGLE_ERROR_OUT_OF_RANGE;
        const size_t d = (size_t) kStateCount;
        switch (bufferIndex) {
            case BEAGLE_MTBD_BUFFER_EXTINCTION_POINT_SOURCES:
            case BEAGLE_MTBD_BUFFER_EXTINCTION_SLOPE_SOURCES: {
                if (!kMtbdExtinctionValid) return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
                const int rc = bindMtbdSources();
                if (rc != BEAGLE_SUCCESS) return rc;
                const bool point = bufferIndex == BEAGLE_MTBD_BUFFER_EXTINCTION_POINT_SOURCES;
                const size_t count = (size_t) (point ? kMtbdSourcePointRows : kMtbdSourceSlopeRows) * d;
                if (point) {
                    ensureMtbdPointSources();
                } else {
                    ensureMtbdSlopeSources();
                }
                std::copy(in, in + count, point ? gMtbdPointSources.data() : gMtbdSlopeSources.data());
                return BEAGLE_SUCCESS;
            }
            case BEAGLE_MTBD_BUFFER_ARITHMETIC: {
                const double mode = in[0];
                if (mode != (double) BEAGLE_MTBD_ARITHMETIC_REFERENCE && mode != (double) BEAGLE_MTBD_ARITHMETIC_FAST) {
                    return BEAGLE_ERROR_OUT_OF_RANGE;
                }
                kMtbdArithmetic = (int) mode;
                return BEAGLE_SUCCESS;
            }
            case BEAGLE_MTBD_BUFFER_PASS_PARALLEL_MIN_OPERATIONS: {
                const double count = in[0];
                if (!(count >= -1.0 && count <= 2147483647.0) || count != (double) (long long) count) {
                    return BEAGLE_ERROR_OUT_OF_RANGE;
                }
                kMtbdParallelMinOperations = count < 0.0 ? mtbdDefaultParallelMinOperations(kStateCount) : (int) count;
                return BEAGLE_SUCCESS;
            }
            default:
                return BEAGLE_ERROR_OUT_OF_RANGE;
        }
    }
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::checkMtbdCell(const double* omega, int* route, double* V, double* Vinv,
                                                     double* values, double* M, double* Minv, MtbdThreadData& w) {
    const int d = kStateCount;
    int status = decomposeMtbdCellMatrix(omega, route, w);
    if (status != BEAGLE_SUCCESS) return status;
    if (isMtbdEigenRoute(*route)) {
        const size_t dd = (size_t) d * d;
        for (size_t k = 0; k < dd; k++) {
            V[k] = w.cellV[k];
            Vinv[k] = w.cellVInverse[k];
        }
        for (int k = 0; k < 2 * d; k++) values[k] = w.cellValues[k];

        if (!calcMtbdSpectralExponential(1.0, V, Vinv, values, 2 * d, d, M, w.cellIexp.data()))
            return BEAGLE_ERROR_FLOATING_POINT;
        if (!calcMtbdSpectralExponential(-1.0, V, Vinv, values, 2 * d, d, Minv, w.cellIexp.data()))
            return BEAGLE_ERROR_FLOATING_POINT;
    } else {
        if (!calcMtbdTaylorExponential(omega, d, M, w.cellScaled.data(), w.cellTerm.data(), w.cellProduct.data()))
            return BEAGLE_ERROR_FLOATING_POINT;
        for (int k = 0; k < d * d; k++) w.cellNegated[k] = -omega[k];
        if (!calcMtbdTaylorExponential(w.cellNegated.data(), d, Minv, w.cellScaled.data(), w.cellTerm.data(),
                                       w.cellProduct.data()))
            return BEAGLE_ERROR_FLOATING_POINT;
    }
    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::decomposeMtbdCellMatrix(const double* matrix, int* route, MtbdThreadData& w) {
    const int d = kStateCount;
    if (isMtbdNearlySymmetric(matrix, d)) return decomposeMtbdNearlySymmetric(matrix, route, w);
    int status = decomposeMtbdMatrix(matrix, w);
    if (status == kMtbdColtNotConverged) {
        *route = kMtbdRoutePadeSolver;
        return BEAGLE_SUCCESS;
    }
    if (status != kMtbdColtConverged) return BEAGLE_ERROR_FLOATING_POINT;
    double condition = calcMtbdOneNorm(w.cellV.data(), d) * calcMtbdOneNorm(w.cellVInverse.data(), d);
    if (!(condition <= kMtbdMaxEigenvectorCondition)) {
        *route = kMtbdRoutePadeKappa;
        return BEAGLE_SUCCESS;
    }
    for (int k = 0; k < 2 * d; k++) {
        double x = w.cellValues[k];
        if (mtbdIsNaN(x) || mtbdIsInfinite(x)) {
            *route = kMtbdRoutePadeNonfinite;
            return BEAGLE_SUCCESS;
        }
    }
    const bool hasComplex = hasMtbdComplexEigenvalues(w.cellValues.data(), 2 * d, d);
    *route = isMtbdExactlySymmetric(matrix, d) ? kMtbdRouteEigenSymmetric
            : hasComplex ? kMtbdRouteEigenComplex : kMtbdRouteEigen;
    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::decomposeMtbdNearlySymmetric(const double* matrix, int* route,
                                                                    MtbdThreadData& w) {
    const int d = kStateCount;
    bool decomposed = false;
    int status = decomposeMtbdSimilar(matrix, route, &decomposed, w);
    if (status != BEAGLE_SUCCESS || !decomposed) return status;
    const int dim = d;
    double condition = calcMtbdOneNorm(w.cellV.data(), dim) * calcMtbdOneNorm(w.cellVInverse.data(), dim);
    if (!(condition <= kMtbdMaxEigenvectorCondition) || !isMtbdFinite(w.cellV.data(), dim * dim)
            || !isMtbdFinite(w.cellVInverse.data(), dim * dim)) {
        *route = condition <= kMtbdMaxEigenvectorCondition ? kMtbdRoutePadeNonfinite
                : kMtbdRoutePadeKappa;
        return BEAGLE_SUCCESS;
    }
    const double* vals = w.cellValues.data();
    if (!isMtbdFinite(vals, 2 * dim)) {
        *route = kMtbdRoutePadeNonfinite;
        return BEAGLE_SUCCESS;
    }
    bool complex = 2 * dim > dim;
    double radius = 0.0;
    double gap = HUGE_VAL;
    for (int a = 0; a < dim; a++) {
        double imaginaryA = complex ? vals[dim + a] : 0.0;
        radius = mtbdJavaMax(radius, mtbdJavaHypot(vals[a], imaginaryA));
        for (int b = a + 1; b < dim; b++) {
            double imaginaryB = complex ? vals[dim + b] : 0.0;
            gap = mtbdJavaMin(gap, mtbdJavaHypot(vals[a] - vals[b], imaginaryA - imaginaryB));
        }
    }
    if (!(gap > 0.0 && gap >= kMtbdMinEigenvalueGap * radius)) {
        *route = kMtbdRoutePadeGap;
        return BEAGLE_SUCCESS;
    }
    const bool hasComplex = hasMtbdComplexEigenvalues(vals, 2 * dim, dim);
    *route = hasComplex ? kMtbdRouteSimilarComplex : kMtbdRouteSimilar;
    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::decomposeMtbdSimilar(const double* matrix, int* route, bool* decomposed,
                                                            MtbdThreadData& w) {
    const int d = kStateCount;
    const int dim = d;
    for (int i = 0; i < dim; i++) {
        for (int j = 0; j < dim; j++) {
            w.cellSimilar[i * dim + j] = matrix[i * dim + j] * (getMtbdSimilarityScale(i) / getMtbdSimilarityScale(j));
        }
    }
    for (int i = 0; i < dim; i++) {
        for (int j = 0; j < i; j++) {
            if (!(std::fabs(w.cellSimilar[i * dim + j] - w.cellSimilar[j * dim + i]) <= kMtbdSymmetryTolerance)) {
                return rescaleMtbdDecomposition(route, decomposed, w);
            }
        }
    }
    *route = kMtbdRoutePadeSimilarSymmetric;
    *decomposed = false;
    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::rescaleMtbdDecomposition(int* route, bool* decomposed, MtbdThreadData& w) {
    const int d = kStateCount;
    const int dim = d;
    int status = decomposeMtbdMatrix(w.cellSimilar.data(), w);
    if (status == kMtbdColtNotConverged) {
        *route = kMtbdRoutePadeSolver;
        *decomposed = false;
        return BEAGLE_SUCCESS;
    }
    if (status != kMtbdColtConverged) return BEAGLE_ERROR_FLOATING_POINT;
    for (int i = 0; i < dim; i++) {
        double scale = getMtbdSimilarityScale(i);
        for (int k = 0; k < dim; k++) {
            w.cellV[i * dim + k] = w.cellV[i * dim + k] / scale;
            w.cellVInverse[k * dim + i] = w.cellVInverse[k * dim + i] * scale;
        }
    }
    *decomposed = true;
    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::decomposeMtbdMatrix(const double* matrix, MtbdThreadData& w) {
    const int d = kStateCount;
    int status = decomposeMtbdEigen(matrix, d, kMtbdMaxIterations, w);
    if (status != kMtbdColtConverged) return status;

    const size_t dd = (size_t) d * d;
    const double* eigenV = w.coltV.data();
    for (size_t k = 0; k < dd; k++) w.cellV[k] = eigenV[k];
    bool inverted = invertMtbdMatrix(w.cellV.data(), d, kMtbdSymmetryTolerance, w.cellVInverse.data(), w);
    if (!inverted) {
        for (size_t k = 0; k < dd; k++) {
            w.cellV[k] = 0.0;
            w.cellVInverse[k] = 0.0;
        }
        for (int k = 0; k < 2 * d; k++) w.cellValues[k] = 0.0;
        return kMtbdColtConverged;
    }
    for (int k = 0; k < d; k++) {
        w.cellValues[k] = w.coltD[k];
        w.cellValues[d + k] = w.coltE[k];
    }
    return kMtbdColtConverged;
}

BEAGLE_CPU_TEMPLATE
bool BeagleCPUImpl<BEAGLE_CPU_GENERIC>::isMtbdNearlySymmetric(const double* m, int n) {
    bool exact = true;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < i; j++) {
            double difference = std::fabs(m[i * n + j] - m[j * n + i]);
            if (!(difference <= kMtbdSymmetryTolerance)) return false;
            if (difference != 0.0) exact = false;
        }
    }
    return !exact;
}

BEAGLE_CPU_TEMPLATE
bool BeagleCPUImpl<BEAGLE_CPU_GENERIC>::isMtbdExactlySymmetric(const double* m, int n) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < i; j++) if (m[i * n + j] != m[j * n + i]) return false;
    }
    return true;
}

BEAGLE_CPU_TEMPLATE
double BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdOneNorm(const double* a, int dim) {
    double max = 0.0;
    for (int j = 0; j < dim; j++) {
        double sum = 0.0;
        for (int i = 0; i < dim; i++) sum += std::fabs(a[i * dim + j]);
        if (sum > max) max = sum;
    }
    return max;
}

BEAGLE_CPU_TEMPLATE
bool BeagleCPUImpl<BEAGLE_CPU_GENERIC>::hasMtbdComplexEigenvalues(const double* eigenValues, int valueCount,
                                                                  int stateCount) {
    if (valueCount <= stateCount) return false;
    for (int i = 0; i < stateCount; ++i) {
        if (std::fabs(eigenValues[stateCount + i]) > kMtbdComplexTolerance) return true;
    }
    return false;
}

BEAGLE_CPU_TEMPLATE
bool BeagleCPUImpl<BEAGLE_CPU_GENERIC>::isMtbdFinite(const double* values, int count) {
    for (int k = 0; k < count; k++) if (!mtbdIsFinite(values[k])) return false;
    return true;
}

BEAGLE_CPU_TEMPLATE
double BeagleCPUImpl<BEAGLE_CPU_GENERIC>::getMtbdSimilarityScale(int i) {
    return (i & 1) == 0 ? 1.0 : 2.0;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::decomposeMtbdEigen(const double* A, int dimension, int iterationLimit,
                                                          MtbdThreadData& w) {
    w.coltMaxIterations = iterationLimit;
    w.coltN = dimension;
    const int n = w.coltN;
    w.coltV.assign((size_t) n * n, 0.0);
    w.coltD.assign(n, 0.0);
    w.coltE.assign(n, 0.0);

    w.coltSymmetric = isMtbdColtSymmetric(A, n, 1.0e-9);

    if (w.coltSymmetric) {
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                w.coltV[(size_t) i * n + j] = A[(size_t) i * n + j];
            }
        }
        calcMtbdTred2(w);
        return calcMtbdTql2(w);
    } else {
        w.coltH.assign((size_t) n * n, 0.0);
        w.coltOrt.assign(n, 0.0);
        for (int j = 0; j < n; j++) {
            for (int i = 0; i < n; i++) {
                w.coltH[(size_t) i * n + j] = A[(size_t) i * n + j];
            }
        }
        calcMtbdOrthes(w);
        return calcMtbdHqr2(w);
    }
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdHqr2(MtbdThreadData& thread) {
    auto hAt = [h = thread.coltH.data(), n = thread.coltN](int i, int j) -> double& { return h[(size_t) i * n + j]; };
    auto vAt = [v = thread.coltV.data(), n = thread.coltN](int i, int j) -> double& { return v[(size_t) i * n + j]; };
    double* const dv = thread.coltD.data();
    double* const ev = thread.coltE.data();

    int nn = thread.coltN;
    int n = nn-1;
    int low = 0;
    int high = nn-1;
    double eps = mtbdJavaDouble(0x3CB0000000000000ULL);
    double exshift = 0.0;
    double p=0,q=0,r=0,s=0,z=0,t=0,w=0,x=0,y=0;

    double norm = 0.0;
    for (int i = 0; i < nn; i++) {
        if ((i < low) | (i > high)) {
            dv[i] = hAt(i,i);
            ev[i] = 0.0;
        }
        for (int j = mtbdJavaMaxInt(i-1,0); j < nn; j++) {
            norm = norm + std::fabs(hAt(i,j));
        }
    }

    int iter = 0;
    while (n >= low) {
        int l = n;
        while (l > low) {
            s = std::fabs(hAt(l-1,l-1)) + std::fabs(hAt(l,l));
            if (s == 0.0) {
                s = norm;
            }
            if (std::fabs(hAt(l,l-1)) < eps * s) {
                break;
            }
            l--;
        }

        if (l == n) {
            hAt(n,n) = hAt(n,n) + exshift;
            dv[n] = hAt(n,n);
            ev[n] = 0.0;
            n--;
            iter = 0;
        } else if (l == n-1) {
            w = hAt(n,n-1) * hAt(n-1,n);
            p = (hAt(n-1,n-1) - hAt(n,n)) / 2.0;
            q = p * p + w;
            z = std::sqrt(std::fabs(q));
            hAt(n,n) = hAt(n,n) + exshift;
            hAt(n-1,n-1) = hAt(n-1,n-1) + exshift;
            x = hAt(n,n);

            if (q >= 0) {
                if (p >= 0) {
                    z = p + z;
                } else {
                    z = p - z;
                }
                dv[n-1] = x + z;
                dv[n] = dv[n-1];
                if (z != 0.0) {
                    dv[n] = x - w / z;
                }
                ev[n-1] = 0.0;
                ev[n] = 0.0;
                x = hAt(n,n-1);
                s = std::fabs(x) + std::fabs(z);
                p = x / s;
                q = z / s;
                r = std::sqrt(p * p+q * q);
                p = p / r;
                q = q / r;

                for (int j = n-1; j < nn; j++) {
                    z = hAt(n-1,j);
                    hAt(n-1,j) = q * z + p * hAt(n,j);
                    hAt(n,j) = q * hAt(n,j) - p * z;
                }

                for (int i = 0; i <= n; i++) {
                    z = hAt(i,n-1);
                    hAt(i,n-1) = q * z + p * hAt(i,n);
                    hAt(i,n) = q * hAt(i,n) - p * z;
                }

                for (int i = low; i <= high; i++) {
                    z = vAt(i,n-1);
                    vAt(i,n-1) = q * z + p * vAt(i,n);
                    vAt(i,n) = q * vAt(i,n) - p * z;
                }
            } else {
                dv[n-1] = x + p;
                dv[n] = x + p;
                ev[n-1] = z;
                ev[n] = -z;
            }
            n = n - 2;
            iter = 0;
        } else {
            x = hAt(n,n);
            y = 0.0;
            w = 0.0;
            if (l < n) {
                y = hAt(n-1,n-1);
                w = hAt(n,n-1) * hAt(n-1,n);
            }

            if (iter == 10) {
                exshift += x;
                for (int i = low; i <= n; i++) {
                    hAt(i,i) -= x;
                }
                s = std::fabs(hAt(n,n-1)) + std::fabs(hAt(n-1,n-2));
                x = y = 0.75 * s;
                w = -0.4375 * s * s;
            }

            if (iter == 30) {
                s = (y - x) / 2.0;
                s = s * s + w;
                if (s > 0) {
                    s = std::sqrt(s);
                    if (y < x) {
                        s = -s;
                    }
                    s = x - w / ((y - x) / 2.0 + s);
                    for (int i = low; i <= n; i++) {
                        hAt(i,i) -= s;
                    }
                    exshift += s;
                    x = y = w = 0.964;
                }
            }

            iter = iter + 1;
            if (iter > thread.coltMaxIterations)
                return kMtbdColtNotConverged;

            int m = n-2;
            while (m >= l) {
                z = hAt(m,m);
                r = x - z;
                s = y - z;
                p = (r * s - w) / hAt(m+1,m) + hAt(m,m+1);
                q = hAt(m+1,m+1) - z - r - s;
                r = hAt(m+2,m+1);
                s = std::fabs(p) + std::fabs(q) + std::fabs(r);
                p = p / s;
                q = q / s;
                r = r / s;
                if (m == l) {
                    break;
                }
                if (std::fabs(hAt(m,m-1)) * (std::fabs(q) + std::fabs(r)) <
                    eps * (std::fabs(p) * (std::fabs(hAt(m-1,m-1)) + std::fabs(z) +
                    std::fabs(hAt(m+1,m+1))))) {
                    break;
                }
                m--;
            }

            for (int i = m+2; i <= n; i++) {
                hAt(i,i-2) = 0.0;
                if (i > m+2) {
                    hAt(i,i-3) = 0.0;
                }
            }

            for (int k = m; k <= n-1; k++) {
                bool notlast = (k != n-1);
                if (k != m) {
                    p = hAt(k,k-1);
                    q = hAt(k+1,k-1);
                    r = (notlast ? hAt(k+2,k-1) : 0.0);
                    x = std::fabs(p) + std::fabs(q) + std::fabs(r);
                    if (x != 0.0) {
                        p = p / x;
                        q = q / x;
                        r = r / x;
                    }
                }
                if (x == 0.0) {
                    break;
                }
                s = std::sqrt(p * p + q * q + r * r);
                if (p < 0) {
                    s = -s;
                }
                if (s != 0) {
                    if (k != m) {
                        hAt(k,k-1) = -s * x;
                    } else if (l != m) {
                        hAt(k,k-1) = -hAt(k,k-1);
                    }
                    p = p + s;
                    x = p / s;
                    y = q / s;
                    z = r / s;
                    q = q / p;
                    r = r / p;

                    for (int j = k; j < nn; j++) {
                        p = hAt(k,j) + q * hAt(k+1,j);
                        if (notlast) {
                            p = p + r * hAt(k+2,j);
                            hAt(k+2,j) = hAt(k+2,j) - p * z;
                        }
                        hAt(k,j) = hAt(k,j) - p * x;
                        hAt(k+1,j) = hAt(k+1,j) - p * y;
                    }

                    for (int i = 0; i <= mtbdJavaMinInt(n,k+3); i++) {
                        p = x * hAt(i,k) + y * hAt(i,k+1);
                        if (notlast) {
                            p = p + z * hAt(i,k+2);
                            hAt(i,k+2) = hAt(i,k+2) - p * r;
                        }
                        hAt(i,k) = hAt(i,k) - p;
                        hAt(i,k+1) = hAt(i,k+1) - p * q;
                    }

                    for (int i = low; i <= high; i++) {
                        p = x * vAt(i,k) + y * vAt(i,k+1);
                        if (notlast) {
                            p = p + z * vAt(i,k+2);
                            vAt(i,k+2) = vAt(i,k+2) - p * r;
                        }
                        vAt(i,k) = vAt(i,k) - p;
                        vAt(i,k+1) = vAt(i,k+1) - p * q;
                    }
                }
            }
        }
    }

    if (norm == 0.0) {
        return kMtbdColtConverged;
    }

    for (n = nn-1; n >= 0; n--) {
        p = dv[n];
        q = ev[n];

        if (q == 0) {
            int l = n;
            hAt(n,n) = 1.0;
            for (int i = n-1; i >= 0; i--) {
                w = hAt(i,i) - p;
                r = 0.0;
                for (int j = l; j <= n; j++) {
                    r = r + hAt(i,j) * hAt(j,n);
                }
                if (ev[i] < 0.0) {
                    z = w;
                    s = r;
                } else {
                    l = i;
                    if (ev[i] == 0.0) {
                        if (w != 0.0) {
                            hAt(i,n) = -r / w;
                        } else {
                            hAt(i,n) = -r / (eps * norm);
                        }
                    } else {
                        x = hAt(i,i+1);
                        y = hAt(i+1,i);
                        q = (dv[i] - p) * (dv[i] - p) + ev[i] * ev[i];
                        t = (x * s - z * r) / q;
                        hAt(i,n) = t;
                        if (std::fabs(x) > std::fabs(z)) {
                            hAt(i+1,n) = (-r - w * t) / x;
                        } else {
                            hAt(i+1,n) = (-s - y * t) / z;
                        }
                    }

                    t = std::fabs(hAt(i,n));
                    if ((eps * t) * t > 1) {
                        for (int j = i; j <= n; j++) {
                            hAt(j,n) = hAt(j,n) / t;
                        }
                    }
                }
            }
        } else if (q < 0) {
            int l = n-1;

            if (std::fabs(hAt(n,n-1)) > std::fabs(hAt(n-1,n))) {
                hAt(n-1,n-1) = q / hAt(n,n-1);
                hAt(n-1,n) = -(hAt(n,n) - p) / hAt(n,n-1);
            } else {
                calcMtbdComplexDivision(0.0,-hAt(n-1,n),hAt(n-1,n-1)-p,q, thread);
                hAt(n-1,n-1) = thread.coltCdivr;
                hAt(n-1,n) = thread.coltCdivi;
            }
            hAt(n,n-1) = 0.0;
            hAt(n,n) = 1.0;
            for (int i = n-2; i >= 0; i--) {
                double ra,sa,vr,vi;
                ra = 0.0;
                sa = 0.0;
                for (int j = l; j <= n; j++) {
                    ra = ra + hAt(i,j) * hAt(j,n-1);
                    sa = sa + hAt(i,j) * hAt(j,n);
                }
                w = hAt(i,i) - p;

                if (ev[i] < 0.0) {
                    z = w;
                    r = ra;
                    s = sa;
                } else {
                    l = i;
                    if (ev[i] == 0) {
                        calcMtbdComplexDivision(-ra,-sa,w,q, thread);
                        hAt(i,n-1) = thread.coltCdivr;
                        hAt(i,n) = thread.coltCdivi;
                    } else {
                        x = hAt(i,i+1);
                        y = hAt(i+1,i);
                        vr = (dv[i] - p) * (dv[i] - p) + ev[i] * ev[i] - q * q;
                        vi = (dv[i] - p) * 2.0 * q;
                        if ((vr == 0.0) & (vi == 0.0)) {
                            vr = eps * norm * (std::fabs(w) + std::fabs(q) +
                            std::fabs(x) + std::fabs(y) + std::fabs(z));
                        }
                        calcMtbdComplexDivision(x*r-z*ra+q*sa,x*s-z*sa-q*ra,vr,vi, thread);
                        hAt(i,n-1) = thread.coltCdivr;
                        hAt(i,n) = thread.coltCdivi;
                        if (std::fabs(x) > (std::fabs(z) + std::fabs(q))) {
                            hAt(i+1,n-1) = (-ra - w * hAt(i,n-1) + q * hAt(i,n)) / x;
                            hAt(i+1,n) = (-sa - w * hAt(i,n) - q * hAt(i,n-1)) / x;
                        } else {
                            calcMtbdComplexDivision(-r-y*hAt(i,n-1),-s-y*hAt(i,n),z,q, thread);
                            hAt(i+1,n-1) = thread.coltCdivr;
                            hAt(i+1,n) = thread.coltCdivi;
                        }
                    }

                    t = mtbdJavaMax(std::fabs(hAt(i,n-1)),std::fabs(hAt(i,n)));
                    if ((eps * t) * t > 1) {
                        for (int j = i; j <= n; j++) {
                            hAt(j,n-1) = hAt(j,n-1) / t;
                            hAt(j,n) = hAt(j,n) / t;
                        }
                    }
                }
            }
        }
    }

    for (int i = 0; i < nn; i++) {
        if ((i < low) | (i > high)) {
            for (int j = i; j < nn; j++) {
                vAt(i,j) = hAt(i,j);
            }
        }
    }

    for (int j = nn-1; j >= low; j--) {
        for (int i = low; i <= high; i++) {
            z = 0.0;
            for (int k = low; k <= mtbdJavaMinInt(j,high); k++) {
                z = z + vAt(i,k) * hAt(k,j);
            }
            vAt(i,j) = z;
        }
    }
    return kMtbdColtConverged;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdOrthes(MtbdThreadData& w) {
    const int n = w.coltN;
    auto hAt = [h = w.coltH.data(), n](int i, int j) -> double& { return h[(size_t) i * n + j]; };
    auto vAt = [v = w.coltV.data(), n](int i, int j) -> double& { return v[(size_t) i * n + j]; };
    double* const o = w.coltOrt.data();

    int low = 0;
    int high = n-1;

    for (int m = low+1; m <= high-1; m++) {
        double scale = 0.0;
        for (int i = m; i <= high; i++) {
            scale = scale + std::fabs(hAt(i,m-1));
        }
        if (scale != 0.0) {
            double h = 0.0;
            for (int i = high; i >= m; i--) {
                o[i] = hAt(i,m-1)/scale;
                h += o[i] * o[i];
            }
            double g = std::sqrt(h);
            if (o[m] > 0) {
                g = -g;
            }
            h = h - o[m] * g;
            o[m] = o[m] - g;

            for (int j = m; j < n; j++) {
                double f = 0.0;
                for (int i = high; i >= m; i--) {
                    f += o[i]*hAt(i,j);
                }
                f = f/h;
                for (int i = m; i <= high; i++) {
                    hAt(i,j) -= f*o[i];
                }
            }

            for (int i = 0; i <= high; i++) {
                double f = 0.0;
                for (int j = high; j >= m; j--) {
                    f += o[j]*hAt(i,j);
                }
                f = f/h;
                for (int j = m; j <= high; j++) {
                    hAt(i,j) -= f*o[j];
                }
            }
            o[m] = scale*o[m];
            hAt(m,m-1) = scale*g;
        }
    }

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            vAt(i,j) = (i == j ? 1.0 : 0.0);
        }
    }

    for (int m = high-1; m >= low+1; m--) {
        if (hAt(m,m-1) != 0.0) {
            for (int i = m+1; i <= high; i++) {
                o[i] = hAt(i,m-1);
            }
            for (int j = m; j <= high; j++) {
                double g = 0.0;
                for (int i = m; i <= high; i++) {
                    g += o[i] * vAt(i,j);
                }
                g = (g / o[m]) / hAt(m,m-1);
                for (int i = m; i <= high; i++) {
                    vAt(i,j) += g * o[i];
                }
            }
        }
    }
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdTql2(MtbdThreadData& w) {
    const int n = w.coltN;
    auto vAt = [v = w.coltV.data(), n](int i, int j) -> double& { return v[(size_t) i * n + j]; };
    double* const dv = w.coltD.data();
    double* const ev = w.coltE.data();

    for (int i = 1; i < n; i++) {
        ev[i-1] = ev[i];
    }
    ev[n-1] = 0.0;

    double f = 0.0;
    double tst1 = 0.0;
    double eps = mtbdJavaDouble(0x3CB0000000000000ULL);
    for (int l = 0; l < n; l++) {
        tst1 = mtbdJavaMax(tst1,std::fabs(dv[l]) + std::fabs(ev[l]));
        int m = l;
        while (m < n) {
            if (std::fabs(ev[m]) <= eps*tst1) {
                break;
            }
            m++;
        }

        if (m > l) {
            int iter = 0;
            do {
                iter = iter + 1;
                if (iter > w.coltMaxIterations)
                    return kMtbdColtNotConverged;

                double g = dv[l];
                if (l+1 >= n)
                    return kMtbdColtOutOfBounds;
                double p = (dv[l+1] - g) / (2.0 * ev[l]);
                double r = mtbdBeastHypot(p,1.0);
                if (p < 0) {
                    r = -r;
                }
                dv[l] = ev[l] / (p + r);
                dv[l+1] = ev[l] * (p + r);
                double dl1 = dv[l+1];
                double h = g - dv[l];
                for (int i = l+2; i < n; i++) {
                    dv[i] -= h;
                }
                f = f + h;

                if (m >= n) {
                    return kMtbdColtNotConverged;
                }

                p = dv[m];
                double c = 1.0;
                double c2 = c;
                double c3 = c;
                double el1 = ev[l+1];
                double s = 0.0;
                double s2 = 0.0;
                for (int i = m-1; i >= l; i--) {
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    g = c * ev[i];
                    h = c * p;
                    r = mtbdBeastHypot(p,ev[i]);
                    ev[i+1] = s * r;
                    s = ev[i] / r;
                    c = p / r;
                    p = c * dv[i] - s * g;
                    dv[i+1] = h + s * (c * g + s * dv[i]);

                    for (int k = 0; k < n; k++) {
                        h = vAt(k,i+1);
                        vAt(k,i+1) = s * vAt(k,i) + c * h;
                        vAt(k,i) = c * vAt(k,i) - s * h;
                    }
                }
                p = -s * s2 * c3 * el1 * ev[l] / dl1;
                ev[l] = s * p;
                dv[l] = c * p;
            } while (std::fabs(ev[l]) > eps*tst1);
        }
        dv[l] = dv[l] + f;
        ev[l] = 0.0;
    }

    for (int i = 0; i < n-1; i++) {
        int k = i;
        double p = dv[i];
        for (int j = i+1; j < n; j++) {
            if (dv[j] < p) {
                k = j;
                p = dv[j];
            }
        }
        if (k != i) {
            dv[k] = dv[i];
            dv[i] = p;
            for (int j = 0; j < n; j++) {
                p = vAt(j,i);
                vAt(j,i) = vAt(j,k);
                vAt(j,k) = p;
            }
        }
    }
    return kMtbdColtConverged;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdTred2(MtbdThreadData& w) {
    const int n = w.coltN;
    auto vAt = [v = w.coltV.data(), n](int i, int j) -> double& { return v[(size_t) i * n + j]; };
    double* const dv = w.coltD.data();
    double* const ev = w.coltE.data();

    for (int j = 0; j < n; j++) {
        dv[j] = vAt(n-1,j);
    }

    for (int i = n-1; i > 0; i--) {
        double scale = 0.0;
        double h = 0.0;
        for (int k = 0; k < i; k++) {
            scale = scale + std::fabs(dv[k]);
        }
        if (scale == 0.0) {
            ev[i] = dv[i-1];
            for (int j = 0; j < i; j++) {
                dv[j] = vAt(i-1,j);
                vAt(i,j) = 0.0;
                vAt(j,i) = 0.0;
            }
        } else {
            for (int k = 0; k < i; k++) {
                dv[k] /= scale;
                h += dv[k] * dv[k];
            }
            double f = dv[i-1];
            double g = std::sqrt(h);
            if (f > 0) {
                g = -g;
            }
            ev[i] = scale * g;
            h = h - f * g;
            dv[i-1] = f - g;
            for (int j = 0; j < i; j++) {
                ev[j] = 0.0;
            }

            for (int j = 0; j < i; j++) {
                f = dv[j];
                vAt(j,i) = f;
                g = ev[j] + vAt(j,j) * f;
                for (int k = j+1; k <= i-1; k++) {
                    g += vAt(k,j) * dv[k];
                    ev[k] += vAt(k,j) * f;
                }
                ev[j] = g;
            }
            f = 0.0;
            for (int j = 0; j < i; j++) {
                ev[j] /= h;
                f += ev[j] * dv[j];
            }
            double hh = f / (h + h);
            for (int j = 0; j < i; j++) {
                ev[j] -= hh * dv[j];
            }
            for (int j = 0; j < i; j++) {
                f = dv[j];
                g = ev[j];
                for (int k = j; k <= i-1; k++) {
                    vAt(k,j) -= (f * ev[k] + g * dv[k]);
                }
                dv[j] = vAt(i-1,j);
                vAt(i,j) = 0.0;
            }
        }
        dv[i] = h;
    }

    for (int i = 0; i < n-1; i++) {
        vAt(n-1,i) = vAt(i,i);
        vAt(i,i) = 1.0;
        double h = dv[i+1];
        if (h != 0.0) {
            for (int k = 0; k <= i; k++) {
                dv[k] = vAt(k,i+1) / h;
            }
            for (int j = 0; j <= i; j++) {
                double g = 0.0;
                for (int k = 0; k <= i; k++) {
                    g += vAt(k,i+1) * vAt(k,j);
                }
                for (int k = 0; k <= i; k++) {
                    vAt(k,j) -= g * dv[k];
                }
            }
        }
        for (int k = 0; k <= i; k++) {
            vAt(k,i+1) = 0.0;
        }
    }
    for (int j = 0; j < n; j++) {
        dv[j] = vAt(n-1,j);
        vAt(n-1,j) = 0.0;
    }
    vAt(n-1,n-1) = 1.0;
    ev[0] = 0.0;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdComplexDivision(double xr, double xi, double yr, double yi,
                                                                MtbdThreadData& w) {
    double r, dd;
    if (std::fabs(yr) > std::fabs(yi)) {
        r = yi/yr;
        dd = yr + r*yi;
        w.coltCdivr = (xr + r*xi)/dd;
        w.coltCdivi = (xi - r*xr)/dd;
    }
    else {
        r = yr/yi;
        dd = yi + r*yr;
        w.coltCdivr = (r*xr + xi)/dd;
        w.coltCdivi = (r*xi - xr)/dd;
    }
}

BEAGLE_CPU_TEMPLATE
bool BeagleCPUImpl<BEAGLE_CPU_GENERIC>::isMtbdColtSymmetric(const double* A, int n, double tolerance) {
    for (int row = n; --row >= 0; ) {
        for (int column = n; --column >= 0; ) {
            double x = A[row * n + column];
            double value = A[column * n + row];
            double diff = std::fabs(value - x);
            if ((diff != diff) && ((value != value && x != x) || value == x)) diff = 0;
            if (!(diff <= tolerance)) return false;
        }
    }
    return true;
}

BEAGLE_CPU_TEMPLATE
bool BeagleCPUImpl<BEAGLE_CPU_GENERIC>::isMtbdColtDiagonal(const double* A, int n, double tolerance) {
    for (int row = n; --row >= 0; ) {
        for (int column = n; --column >= 0; ) {
            if (row != column && !(std::fabs(A[row * n + column]) <= tolerance)) return false;
        }
    }
    return true;
}

BEAGLE_CPU_TEMPLATE
bool BeagleCPUImpl<BEAGLE_CPU_GENERIC>::invertMtbdMatrix(const double* A, int dimension, double tolerance, double* out,
                                                         MtbdThreadData& w) {
    w.luN = dimension;
    const int n = w.luN;
    if (isMtbdColtDiagonal(A, n, tolerance)) {
        for (int k = 0; k < n * n; k++) out[k] = A[k];
        bool nonSingular = true;
        for (int i = n; --i >= 0; ) {
            double v = out[i * n + i];
            nonSingular &= (v != 0);
            out[i * n + i] = 1 / v;
        }
        return nonSingular;
    }
    decomposeMtbdLu(A, w);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) out[i * n + j] = (i == j) ? 1.0 : 0.0;
    }
    return calcMtbdLuSolve(out, w);
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::decomposeMtbdLu(const double* A, MtbdThreadData& w) {
    const int n = w.luN;
    const int m = n;
    w.lu.assign(A, A + (size_t) n * n);
    w.luPivots.resize(m);
    for (int i = m; --i >= 0; ) w.luPivots[i] = i;
    w.luPivotSign = 1;
    if (m * n == 0) {
        w.luNonSingular = isMtbdLuNonsingular(w);
        return;
    }
    w.luNonZeros.clear();
    w.luColumn.assign(m, 0.0);
    for (int j = 0; j < n; j++) {
        for (int i = 0; i < m; i++) w.luColumn[i] = w.lu[(size_t) i * n + j];

        int maxCardinality = m / 10;
        getMtbdNonZeros(w.luColumn.data(), m, maxCardinality, w);
        int cardinality = (int) w.luNonZeros.size();
        bool sparse = (cardinality < maxCardinality);

        for (int i = 0; i < m; i++) {
            int kmax = mtbdJavaMinInt(i, j);
            double s;
            if (sparse) {
                s = calcMtbdSparseDot(&w.lu[(size_t) i * n], w.luColumn.data(), 0, kmax, w);
            } else {
                s = calcMtbdDenseDot(&w.lu[(size_t) i * n], w.luColumn.data(), 0, kmax, w);
            }
            double before = w.luColumn[i];
            double after = before - s;
            w.luColumn[i] = after;
            w.lu[(size_t) i * n + j] = after;
            if (sparse) {
                if (before == 0 && after != 0) {
                    int pos = findMtbdNonZero(i, w);
                    pos = -pos - 1;
                    w.luNonZeros.insert(w.luNonZeros.begin() + pos, i);
                }
                if (before != 0 && after == 0) {
                    w.luNonZeros.erase(w.luNonZeros.begin() + findMtbdNonZero(i, w));
                }
            }
        }

        int p = j;
        if (p < m) {
            double max = std::fabs(w.luColumn[p]);
            for (int i = j + 1; i < m; i++) {
                double v = std::fabs(w.luColumn[i]);
                if (v > max) {
                    p = i;
                    max = v;
                }
            }
        }
        if (p != j) {
            for (int k = 0; k < n; k++) {
                double tmp = w.lu[(size_t) p * n + k];
                w.lu[(size_t) p * n + k] = w.lu[(size_t) j * n + k];
                w.lu[(size_t) j * n + k] = tmp;
            }
            int k = w.luPivots[p]; w.luPivots[p] = w.luPivots[j]; w.luPivots[j] = k;
            w.luPivotSign = -w.luPivotSign;
        }

        double jj;
        if (j < m && (jj = w.lu[(size_t) j * n + j]) != 0.0) {
            double multiplicator = 1 / jj;
            if (!(multiplicator == 1)) {
                for (int i = j + 1; i < m; i++) w.lu[(size_t) i * n + j] *= multiplicator;
            }
        }
    }
    w.luNonSingular = isMtbdLuNonsingular(w);
}

BEAGLE_CPU_TEMPLATE
bool BeagleCPUImpl<BEAGLE_CPU_GENERIC>::isMtbdLuNonsingular(const MtbdThreadData& w) const {
    const int n = w.luN;
    const double epsilon = 0.0;
    for (int j = n; --j >= 0; ) {
        double v = std::fabs(w.lu[(size_t) j * n + j]);
        if (!(v > epsilon) && !(v != v)) return false;
    }
    return true;
}

BEAGLE_CPU_TEMPLATE
bool BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdLuSolve(double* B, MtbdThreadData& w) {
    const int n = w.luN;
    const int m = n;
    const int nx = n;
    if (!w.luNonSingular) return false;

    w.luPermuted.assign(B, B + (size_t) m * nx);
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < nx; j++) B[(size_t) i * nx + j] = w.luPermuted[(size_t) w.luPivots[i] * nx + j];
    }
    if (m * n == 0) return true;

    w.luNonZeros.clear();
    w.luRow.assign(nx, 0.0);

    for (int k = 0; k < n; k++) {
        for (int j = 0; j < nx; j++) w.luRow[j] = B[(size_t) k * nx + j];
        int maxCardinality = nx / 10;
        getMtbdNonZeros(w.luRow.data(), nx, maxCardinality, w);
        int cardinality = (int) w.luNonZeros.size();
        bool sparse = (cardinality < maxCardinality);
        for (int i = k + 1; i < n; i++) {
            double multiplicator = -w.lu[(size_t) i * n + k];
            if (multiplicator != 0) {
                if (sparse) {
                    addMtbdScaledSparse(&B[(size_t) i * nx], w.luRow.data(), multiplicator, w);
                } else {
                    addMtbdScaledDense(&B[(size_t) i * nx], w.luRow.data(), multiplicator, w);
                }
            }
        }
    }

    for (int k = n - 1; k >= 0; k--) {
        double multiplicator = 1 / w.lu[(size_t) k * n + k];
        if (!(multiplicator == 1)) {
            for (int j = 0; j < nx; j++) B[(size_t) k * nx + j] *= multiplicator;
        }
        for (int j = 0; j < nx; j++) w.luRow[j] = B[(size_t) k * nx + j];
        int maxCardinality = nx / 10;
        getMtbdNonZeros(w.luRow.data(), nx, maxCardinality, w);
        int cardinality = (int) w.luNonZeros.size();
        bool sparse = (cardinality < maxCardinality);
        for (int i = 0; i < k; i++) {
            double minus = -w.lu[(size_t) i * n + k];
            if (minus != 0) {
                if (sparse) {
                    addMtbdScaledSparse(&B[(size_t) i * nx], w.luRow.data(), minus, w);
                } else {
                    addMtbdScaledDense(&B[(size_t) i * nx], w.luRow.data(), minus, w);
                }
            }
        }
    }
    return true;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUImpl<BEAGLE_CPU_GENERIC>::findMtbdNonZero(int key, const MtbdThreadData& w) const {
    int from = 0;
    int to = (int) w.luNonZeros.size() - 1;
    while (from <= to) {
        int mid = (from + to) / 2;
        int midVal = w.luNonZeros[mid];
        if (midVal < key) from = mid + 1;
        else if (midVal > key) to = mid - 1;
        else return mid;
    }
    return -(from + 1);
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::getMtbdNonZeros(const double* v, int size, int maxCardinality,
                                                        MtbdThreadData& w) {
    int card = 0;
    for (int i = 0; i < size && card < maxCardinality; i++) {
        if (v[i] != 0) card++;
    }
    if (!(card < maxCardinality)) {
        w.luNonZeros.resize(card);
        return;
    }
    w.luNonZeros.clear();
    for (int i = 0; i < size; i++) {
        if (v[i] != 0) w.luNonZeros.push_back(i);
    }
}

BEAGLE_CPU_TEMPLATE
double BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdDenseDot(const double* x, const double* y, int from, int length,
                                                           const MtbdThreadData& w) const {
    const int n = w.luN;
    int tail = from + length;
    if (from < 0 || length < 0) return 0;
    if (n < tail) tail = n;
    if (n < tail) tail = n;
    int min = tail - from;
    int i = from;
    double sum = 0;
    for (int k = min / 4; --k >= 0; ) {
        double p0 = x[i] * y[i];
        double p1 = x[i + 1] * y[i + 1];
        double p2 = x[i + 2] * y[i + 2];
        double p3 = x[i + 3] * y[i + 3];
        sum = sum + (((p0 + p1) + p2) + p3);
        i += 4;
    }
    for (int k = min % 4; --k >= 0; ) {
        sum = sum + x[i] * y[i];
        i++;
    }
    return sum;
}

BEAGLE_CPU_TEMPLATE
double BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdSparseDot(const double* x, const double* y, int from, int length,
                                                            const MtbdThreadData& w) const {
    const int n = w.luN;
    if (from < 0 || length <= 0) return 0;
    int tail = from + length;
    if (n < tail) tail = n;
    if (n < tail) tail = n;
    length = tail - from;
    if (length <= 0) return 0;
    int index = 0;
    int s = (int) w.luNonZeros.size();
    while ((index < s) && w.luNonZeros[index] < from) index++;
    int i;
    double sum = 0;
    while ((--length >= 0) && (index < s) && ((i = w.luNonZeros[index]) < tail)) {
        sum = sum + x[i] * y[i];
        index++;
    }
    return sum;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::addMtbdScaledDense(double* x, const double* y, double multiplicator,
                                                           const MtbdThreadData& w) const {
    const int n = w.luN;
    if (multiplicator == 0) {
        return;
    } else if (multiplicator == 1) {
        for (int k = 0; k < n; k++) x[k] = x[k] + y[k];
    } else if (multiplicator == -1) {
        for (int k = 0; k < n; k++) x[k] = x[k] - y[k];
    } else {
        for (int k = 0; k < n; k++) x[k] = x[k] + multiplicator * y[k];
    }
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::addMtbdScaledSparse(double* x, const double* y, double multiplicator,
                                                            const MtbdThreadData& w) const {
    if (multiplicator == 0) {
        return;
    } else if (multiplicator == 1) {
        for (int index = (int) w.luNonZeros.size(); --index >= 0; ) {
            int i = w.luNonZeros[index];
            x[i] = x[i] + y[i];
        }
    } else if (multiplicator == -1) {
        for (int index = (int) w.luNonZeros.size(); --index >= 0; ) {
            int i = w.luNonZeros[index];
            x[i] = x[i] - y[i];
        }
    } else {
        for (int index = (int) w.luNonZeros.size(); --index >= 0; ) {
            int i = w.luNonZeros[index];
            x[i] = x[i] + multiplicator * y[i];
        }
    }
}

BEAGLE_CPU_TEMPLATE
bool BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdSpectralExponential(double time, const double* evec, const double* ievc,
                                                                    const double* eval, int valueCount, int stateCount,
                                                                    double* target, double* iexp) {
    bool real = valueCount == stateCount;

    for (int i = 0; i < stateCount; i++) {
        if (real || eval[stateCount + i] == 0.0) {
            double ex = std::exp(time * eval[i]);
            for (int j = 0; j < stateCount; j++) {
                iexp[i * stateCount + j] = ievc[i * stateCount + j] * ex;
            }
        } else {
            int i2 = i + 1;
            if (i2 >= stateCount) return false;
            double b = eval[stateCount + i];
            double expat = std::exp(time * eval[i]);
            double expatcosbt = expat * std::cos(time * b);
            double expatsinbt = expat * std::sin(time * b);
            for (int j = 0; j < stateCount; j++) {
                iexp[i * stateCount + j] = expatcosbt * ievc[i * stateCount + j] +
                        expatsinbt * ievc[i2 * stateCount + j];
                iexp[i2 * stateCount + j] = expatcosbt * ievc[i2 * stateCount + j] -
                        expatsinbt * ievc[i * stateCount + j];
            }
            i++;
        }
    }

    if (stateCount >= 3) {
        mtbdMultiplyNoSkip(evec, iexp, target, stateCount);
        return true;
    }
    for (int i = 0; i < stateCount; i++) {
        for (int j = 0; j < stateCount; j++) {
            double sum = 0.0;
            for (int k = 0; k < stateCount; k++) {
                sum += evec[i * stateCount + k] * iexp[k * stateCount + j];
            }
            target[i * stateCount + j] = sum;
        }
    }
    return true;
}

BEAGLE_CPU_TEMPLATE
double BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdExpmOneNorm(const double* a, int n) {
    double max = 0.0;
    for (int j = 0; j < n; j++) {
        double sum = 0.0;
        for (int i = 0; i < n; i++) {
            sum += std::fabs(a[i * n + j]);
        }
        max = mtbdJavaMax(max, sum);
    }
    return max;
}

BEAGLE_CPU_TEMPLATE
bool BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdTaylorExponential(const double* a, int n, double* out, double* scaled,
                                                                  double* term, double* product) {
    double norm = calcMtbdExpmOneNorm(a, n);
    if (norm == HUGE_VAL) return false;
    int squarings = 0;
    while (norm > 0.5) {
        norm *= 0.5;
        squarings++;
    }
    const double factor = std::ldexp(1.0, -squarings);

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            scaled[i * n + j] = factor * a[i * n + j];
            term[i * n + j] = (i == j) ? 1.0 : 0.0;
            out[i * n + j] = (i == j) ? 1.0 : 0.0;
        }
    }

    for (int k = 1; k <= 30; k++) {
        double largestTerm = 0.0;
        double largestOut = 0.0;
        const double inverse = 1.0 / k;

        mtbdMultiplyNoSkip(term, scaled, product, n);
        for (int m = 0; m < n * n; m++) product[m] = product[m] * inverse;

        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                const double value = product[i * n + j];
                term[i * n + j] = value;
                out[i * n + j] += value;
                const double magnitude = std::fabs(value);
                if (magnitude > largestTerm) largestTerm = magnitude;
                const double outMagnitude = std::fabs(out[i * n + j]);
                if (outMagnitude > largestOut) largestOut = outMagnitude;
            }
        }

        if (largestTerm <= 1.0e-17 * largestOut) break;
    }

    for (int s = 0; s < squarings; s++) {
        mtbdMultiplyNoSkip(out, out, product, n);
        for (int k = 0; k < n * n; k++) out[k] = product[k];
    }
    return true;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdMagnusExponent(double h, const double* a, double* out,
                                                               MtbdThreadData& w) {
    const int d = kStateCount;
    const int dd = d * d;
    if (kMtbdMagnusOrder == 4) {
        const double* a0 = a;
        const double* a1 = a + dd;
        const double half = 0.5 * h;
        const double kappa = kMtbdRoot3 * h * h / 12.0;
        calcMtbdCommutator(a1, a0, &w.magnusT1[0], &w.magnusYx[0]);
        const int n = dd;
        const double* tt = &w.magnusT1[0];
        for (int k = 0; k < n; k++) out[k] = half * (a0[k] + a1[k]) + kappa * tt[k];
        return;
    }
    prepareMtbdMagnusSixth(h, a, &w.magnusAlpha1[0], &w.magnusAlpha2[0], &w.magnusAlpha3[0], &w.magnusC1[0],
                           &w.magnusP[0], &w.magnusQ[0], &w.magnusR[0], &w.magnusT2[0], &w.magnusYx[0]);
    const int n = dd;
    const double* al1 = &w.magnusAlpha1[0];
    const double* al3 = &w.magnusAlpha3[0];
    for (int k = 0; k < n; k++) out[k] = al1[k] + al3[k] / 12.0;
    calcMtbdCommutator(&w.magnusP[0], &w.magnusQ[0], &w.magnusT1[0], &w.magnusYx[0]);
    const double* tt = &w.magnusT1[0];
    for (int k = 0; k < n; k++) out[k] += tt[k] / 240.0;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::prepareMtbdMagnusSixth(double h, const double* a, double* alpha1,
                                                               double* alpha2, double* alpha3, double* c1, double* p,
                                                               double* q, double* r, double* t2, double* yx) {
    const int d = kStateCount;
    const int dd = d * d;
    const double* a0 = a;
    const double* a1 = a + dd;
    const double* a2 = a + 2 * dd;
    const double s2 = kMtbdRoot15 * h / 3.0;
    const double s3 = 10.0 * h / 3.0;
    const int n = dd;
    double* al1 = &alpha1[0];
    double* al2 = &alpha2[0];
    double* al3 = &alpha3[0];
    double* cc = &c1[0];
    double* rr = &r[0];
    double* tt = &t2[0];
    double* qq = &q[0];
    double* pp = &p[0];
    for (int k = 0; k < n; k++) {
        al1[k] = h * a1[k];
        al2[k] = s2 * (a2[k] - a0[k]);
        al3[k] = s3 * (a2[k] - 2.0 * a1[k] + a0[k]);
    }
    calcMtbdCommutator(al1, al2, cc, yx);
    for (int k = 0; k < n; k++) rr[k] = 2.0 * al3[k] + cc[k];
    calcMtbdCommutator(al1, rr, tt, yx);
    for (int k = 0; k < n; k++) {
        qq[k] = al2[k] - tt[k] / 60.0;
        pp[k] = -20.0 * al1[k] - al3[k] + cc[k];
    }
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdCommutator(const double* x, const double* y, double* out, double* yx) {
    const int d = kStateCount;
    const int dd = d * d;
    mtbdMultiply(x, y, out, d);
    mtbdMultiply(y, x, &yx[0], d);
    const int n = dd;
    const double* yxp = &yx[0];
    for (int k = 0; k < n; k++) out[k] -= yxp[k];
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdMagnusAdjoint(double h, const double* a, const double* omegaBar,
                                                              double* aBar, MtbdThreadData& w) {
    const int d = kStateCount;
    const int dd = d * d;
    if (kMtbdMagnusOrder == 4) {
        double* aBar0 = aBar;
        double* aBar1 = aBar + dd;
        const int n = dd;
        for (int k = 0; k < n; k++) aBar0[k] = 0.0;
        for (int k = 0; k < n; k++) aBar1[k] = 0.0;
        double half = 0.5 * h;
        double kappa = kMtbdRoot3 * h * h / 12.0;
        calcMtbdCommutatorAdjoint(a + dd, a, omegaBar, aBar1, aBar0, kappa, half, &w.adjointU[0]);
        return;
    }
    prepareMtbdMagnusSixth(h, a, &w.adjointAlpha1[0], &w.adjointAlpha2[0], &w.adjointAlpha3[0], &w.adjointC1[0],
                           &w.adjointP[0], &w.adjointQ[0], &w.adjointR[0], &w.adjointT2[0], &w.adjointYx[0]);
    std::fill(w.alpha1Bar.begin(), w.alpha1Bar.end(), 0.0);
    std::fill(w.alpha2Bar.begin(), w.alpha2Bar.end(), 0.0);
    std::fill(w.alpha3Bar.begin(), w.alpha3Bar.end(), 0.0);
    std::fill(w.c1Bar.begin(), w.c1Bar.end(), 0.0);
    std::fill(w.pBar.begin(), w.pBar.end(), 0.0);
    std::fill(w.qBar.begin(), w.qBar.end(), 0.0);
    std::fill(w.rBar.begin(), w.rBar.end(), 0.0);

    const int n = dd;
    double* al1B = &w.alpha1Bar[0];
    double* al2B = &w.alpha2Bar[0];
    double* al3B = &w.alpha3Bar[0];
    double* cB = &w.c1Bar[0];
    double* pB = &w.pBar[0];
    double* qB = &w.qBar[0];
    double* rB = &w.rBar[0];
    double* tt2 = &w.adjointT2[0];
    double* tt1 = &w.adjointT1[0];
    calcMtbdCommutatorAdjoint(&w.adjointP[0], &w.adjointQ[0], omegaBar, pB, qB, 1.0 / 240.0, 0.0, &w.adjointU[0]);
    for (int k = 0; k < n; k++) {
        al1B[k] = omegaBar[k] - 20.0 * pB[k];
        al3B[k] = omegaBar[k] / 12.0 - pB[k];
        cB[k] = pB[k];
        al2B[k] = qB[k];
    }
    std::fill(w.adjointT2.begin(), w.adjointT2.end(), 0.0);
    calcMtbdCommutatorAdjoint(&w.adjointAlpha1[0], &w.adjointR[0], qB, tt2, rB, -1.0 / 60.0, 0.0, &w.adjointU[0]);
    for (int k = 0; k < n; k++) {
        al1B[k] += tt2[k];
        al3B[k] += 2.0 * rB[k];
        cB[k] += rB[k];
    }
    std::fill(w.adjointT2.begin(), w.adjointT2.end(), 0.0);
    std::fill(w.adjointT1.begin(), w.adjointT1.end(), 0.0);
    calcMtbdCommutatorAdjoint(&w.adjointAlpha1[0], &w.adjointAlpha2[0], cB, tt2, tt1, 1.0, 0.0, &w.adjointU[0]);
    for (int k = 0; k < n; k++) {
        al1B[k] += tt2[k];
        al2B[k] += tt1[k];
    }

    double s2 = kMtbdRoot15 * h / 3.0;
    double s3 = 10.0 * h / 3.0;
    double* aBar0 = aBar;
    double* aBar1 = aBar + dd;
    double* aBar2 = aBar + 2 * dd;
    for (int k = 0; k < n; k++) {
        aBar0[k] = -s2 * al2B[k] + s3 * al3B[k];
        aBar1[k] = h * al1B[k] - 2.0 * s3 * al3B[k];
        aBar2[k] = s2 * al2B[k] + s3 * al3B[k];
    }
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdCommutatorAdjoint(const double* x, const double* y, const double* bar,
                                                                  double* xBar, double* yBar, double weight,
                                                                  double linear, double* u) {
    const int d = kStateCount;
    const int dd = d * d;
    double* w = &u[0];
    const int n = dd;
    mtbdMultiplyTransposedLeft(bar, y, w, d);
    for (int k = 0; k < n; k++) xBar[k] += linear * bar[k] + weight * w[k];
    mtbdMultiplyTransposedFirst(y, bar, w, d);
    for (int k = 0; k < n; k++) xBar[k] -= weight * w[k];
    mtbdMultiplyTransposedFirst(x, bar, w, d);
    for (int k = 0; k < n; k++) yBar[k] += linear * bar[k] + weight * w[k];
    mtbdMultiplyTransposedLeft(bar, x, w, d);
    for (int k = 0; k < n; k++) yBar[k] -= weight * w[k];
}

BEAGLE_CPU_TEMPLATE
bool BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdFrechetTransposed(const double* q, double time, const double* direction,
                                                                  int n, MtbdThreadData& w, double* out) {
    const int n2 = 2 * n;
    double* block = w.frechetBlock.data();
    for (int k = 0; k < n2 * n2; k++) block[k] = 0.0;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            double scaledTranspose = time * q[j * n + i];
            block[i * n2 + j] = scaledTranspose;
            block[i * n2 + n + j] = direction[i * n + j];
            block[(n + i) * n2 + n + j] = scaledTranspose;
        }
    }
    if (!calcMtbdTaylorExponential(block, n2, w.frechetBlockResult.data(), w.frechetScaled.data(),
                                   w.frechetTerm.data(), w.frechetProduct.data())) {
        return false;
    }
    const double* blockResult = w.frechetBlockResult.data();
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) out[i * n + j] = blockResult[i * n2 + n + j];
    }
    return true;
}

BEAGLE_CPU_TEMPLATE
bool BeagleCPUImpl<BEAGLE_CPU_GENERIC>::calcMtbdOmegaBarFrechet(const double* omega, const double* mBar,
                                                                const double* mInverseBar, int d, MtbdThreadData& w,
                                                                double* omegaBar) {
    const int dd = d * d;
    double* result = w.frechetResult.data();
    for (int k = 0; k < dd; k++) omegaBar[k] = 0.0;
    if (!calcMtbdFrechetTransposed(omega, 1.0, mBar, d, w, result)) return false;
    for (int i = 0; i < d; i++) {
        for (int j = 0; j < d; j++) omegaBar[i * d + j] += 1.0 * result[i * d + j];
    }
    if (!calcMtbdFrechetTransposed(omega, -1.0, mInverseBar, d, w, result)) return false;
    for (int i = 0; i < d; i++) {
        for (int j = 0; j < d; j++) omegaBar[i * d + j] += -1.0 * result[i * d + j];
    }
    return true;
}

BEAGLE_CPU_TEMPLATE
bool BeagleCPUImpl<BEAGLE_CPU_GENERIC>::isMtbdEigenRoute(int route) {
    return route >= kMtbdRouteEigen && route <= kMtbdRouteSimilarComplex;
}

#if defined(BEAGLE_MTBD_VECTORS)
#undef MTBD_REALS_PER_VEC
#undef MTBD_VEC_SETZERO
#undef MTBD_VEC_SPLAT
#undef MTBD_VEC_LOADU
#undef MTBD_VEC_STOREU
#undef MTBD_VEC_ADD
#undef MTBD_VEC_SUB
#undef MTBD_VEC_MULT
#undef MTBD_VEC_MADD
#undef MTBD_VEC_DISPATCH
#endif

BEAGLE_MTBD_FP_END

}
}

#endif
