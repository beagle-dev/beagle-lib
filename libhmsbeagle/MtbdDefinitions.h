#ifndef __mtbd_definitions__
#define __mtbd_definitions__

#if defined(__clang__)
#define BEAGLE_MTBD_FP_BEGIN _Pragma("float_control(precise, on, push)") _Pragma("clang fp contract(off)")
#define BEAGLE_MTBD_FP_END _Pragma("float_control(pop)")
#elif defined(_MSC_VER)
#define BEAGLE_MTBD_FP_BEGIN __pragma(float_control(precise, on, push)) __pragma(fp_contract(off))
#define BEAGLE_MTBD_FP_END __pragma(float_control(pop)) __pragma(fp_contract(off))
#elif defined(__GNUC__)
#define BEAGLE_MTBD_FP_BEGIN _Pragma("GCC push_options") _Pragma("GCC optimize(\"fp-contract=off\")")
#define BEAGLE_MTBD_FP_END _Pragma("GCC pop_options")
#else
#define BEAGLE_MTBD_FP_BEGIN
#define BEAGLE_MTBD_FP_END
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#elif defined(__aarch64__)
#include "libhmsbeagle/CPU/sse2neon.h"
#endif

#if defined(_MSC_VER)
#define BEAGLE_MTBD_INLINE __forceinline
#else
#define BEAGLE_MTBD_INLINE inline __attribute__((always_inline))
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__aarch64__)
#define BEAGLE_MTBD_VECTORS
#endif

#ifndef BEAGLE_RESTRICT
#if defined(__GNUC__) || defined(__clang__)
#define BEAGLE_RESTRICT __restrict__
#else
#define BEAGLE_RESTRICT __restrict
#endif
#endif

BEAGLE_MTBD_FP_BEGIN

namespace beagle {

inline int mtbdRatesPerEpoch(int d, bool cladogenetic) {
    return 3 * d + d * (d - 1) + (cladogenetic ? d * (d - 1) : 0);
}

inline int mtbdRateGradientLength(int d, int epochCount, bool cladogenetic) {
    return epochCount * mtbdRatesPerEpoch(d, cladogenetic) + (epochCount + 2) * d + epochCount - 1;
}

inline int mtbdDefaultParallelMinOperations(int d) {
    const int units = d > 0 ? d * d : 1;
    const int count = (8192 + units - 1) / units;
    return count < 32 ? 32 : count;
}

}

BEAGLE_MTBD_FP_END

#endif
