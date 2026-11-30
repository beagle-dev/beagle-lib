/*
 *  BeagleCPUSSEImpl.hpp
 *  BEAGLE
 *
 * Copyright 2010 Phylogenetic Likelihood Working Group
 *
 * This file is part of BEAGLE.
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 *
 * @author Marc Suchard
 * @author David Swofford
 */

#ifndef BEAGLE_CPU_SSE_IMPL_HPP
#define BEAGLE_CPU_SSE_IMPL_HPP


#ifdef HAVE_CONFIG_H
#include "libhmsbeagle/config.h"
#endif

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <cstring>
#include <cmath>
#include <cassert>
#include <algorithm>
#include <vector>

#include "libhmsbeagle/beagle.h"
#include "libhmsbeagle/CPU/BeagleCPUImpl.h"
#include "libhmsbeagle/CPU/BeagleCPUSSEImpl.h"
#include "libhmsbeagle/CPU/SSEDefinitions.h"
#include "libhmsbeagle/CPU/SSEKernels.h"

namespace beagle {
namespace cpu {

BEAGLE_CPU_FACTORY_TEMPLATE
inline const char* getBeagleCPUSSEName(){ return "CPU-SSE-Unknown"; };

template<>
inline const char* getBeagleCPUSSEName<double>(){ return "CPU-SSE-Double"; };

template<>
inline const char* getBeagleCPUSSEName<float>(){ return "CPU-SSE-Single"; };

/*
 * Calculates partial likelihoods at a node when both children have states.
 */

BEAGLE_CPU_SSE_TEMPLATE
void BeagleCPUSSEImpl<BEAGLE_CPU_SSE_DOUBLE>::calcStatesStates(double* destP,
                                                               const int* states_q,
                                                               const double* matrices_q,
                                                               const int* states_r,
                                                               const double* matrices_r,
                                                               int startPattern,
                                                               int endPattern) {

	BeagleCPUImpl<BEAGLE_CPU_SSE_DOUBLE>::calcStatesStates(destP,
                                                           states_q,
                                                           matrices_q,
                                                           states_r,
                                                           matrices_r,
                                                           startPattern,
                                                           endPattern);
}


//template <>
//void BeagleCPUSSEImpl<double>::calcStatesStates(double* destP,
//                                     const int* states_q,
//                                     const double* matrices_q,
//                                     const int* states_r,
//                                     const double* matrices_r) {
//
//	VecUnion vu_mq[OFFSET][2], vu_mr[OFFSET][2];
//
//    int w = 0;
//	V_Real *destPvec = (V_Real *)destP;
//
//    for (int l = 0; l < kCategoryCount; l++) {
//
//    	SSE_PREFETCH_MATRICES(matrices_q + w, matrices_r + w, vu_mq, vu_mr);
//
//        for (int k = 0; k < kPatternCount; k++) {
//
//            const int state_q = states_q[k];
//            const int state_r = states_r[k];
//
//            *destPvec++ = VEC_MULT(vu_mq[state_q][0].vx, vu_mr[state_r][0].vx);
//            *destPvec++ = VEC_MULT(vu_mq[state_q][1].vx, vu_mr[state_r][1].vx);
//
//        }
//
//        w += OFFSET*4;
//        if (kExtraPatterns)
//        	destPvec += kExtraPatterns * 2;
//    }
//}

/*
 * Calculates partial likelihoods at a node when one child has states and one has partials.
   SSE version
 */
BEAGLE_CPU_SSE_TEMPLATE
void BeagleCPUSSEImpl<BEAGLE_CPU_SSE_DOUBLE>::calcStatesPartials(double* destP,
                                                                 const int* states_q,
                                                                 const double* matrices_q,
                                                                 const double* partials_r,
                                                                 const double* matrices_r,
                                                                 int startPattern,
                                                                 int endPattern) {
    statesPartials(destP, states_q, matrices_q, partials_r, matrices_r, NULL, startPattern, endPattern);
}

BEAGLE_CPU_SSE_TEMPLATE
void BeagleCPUSSEImpl<BEAGLE_CPU_SSE_DOUBLE>::calcStatesPartialsFixedScaling(double* destP,
                                                                             const int* states1,
                                                                             const double* matrices1,
                                                                             const double* partials2,
                                                                             const double* matrices2,
                                                                             const double* scaleFactors,
                                                                             int startPattern,
                                                                             int endPattern) {
    statesPartials(destP, states1, matrices1, partials2, matrices2, scaleFactors, startPattern, endPattern);
}

BEAGLE_CPU_SSE_TEMPLATE
void BeagleCPUSSEImpl<BEAGLE_CPU_SSE_DOUBLE>::statesPartials(double* destP,
                                                             const int* states1,
                                                             const double* matrices1,
                                                             const double* partials2,
                                                             const double* matrices2,
                                                             const double* scaleFactors,
                                                             int startPattern,
                                                             int endPattern) {
    const int S = kStateCount;
    const int stride = kStateCount + T_PAD;
#pragma omp parallel for num_threads(kCategoryCount)
    for (int l = 0; l < kCategoryCount; l++) {
        const double* m1 = matrices1 + l * kMatrixSize;
        const double* m2 = matrices2 + l * kMatrixSize;
        for (int k = startPattern; k < endPattern; k++) {
            const int v = l * kPartialsPaddedStateCount * kPaddedPatternCount + kPartialsPaddedStateCount * k;
            double* dest = destP + v;
            const int state1 = states1[k]; // a missing state, kStateCount, reads the pad column of 1s
            const V_Real oneOverScaleFactor = VEC_SPLAT((scaleFactors != NULL) ? 1.0 / scaleFactors[k] : 1.0);
            simd::dot(m2, stride, partials2 + v, S, [&](int i, V_Real value) {
                V_Real product = VEC_MULT(value, simd::loadColumn(m1, stride, i, state1, S));
                if (scaleFactors != NULL) {
                    product = VEC_MULT(product, oneOverScaleFactor);
                }
                simd::storeVector(dest, i, S, product);
            });
            for (int pad = 0; pad < P_PAD; pad++) {
                dest[S + pad] = 0.0;
            }
        }
    }
}

/*
 * Calculates partial likelihoods at a degree-2 node, whose only child has partials. SSE version
 */
BEAGLE_CPU_SSE_TEMPLATE
void BeagleCPUSSEImpl<BEAGLE_CPU_SSE_DOUBLE>::calcPartialsDegree2(double* destP,
                                                                  const double* partials1,
                                                                  const double* matrices1,
                                                                  const double* scaleFactors,
                                                                  int startPattern,
                                                                  int endPattern) {
    const int S = kStateCount;
    const int stride = kStateCount + T_PAD;
#pragma omp parallel for num_threads(kCategoryCount)
    for (int l = 0; l < kCategoryCount; l++) {
        const double* m1 = matrices1 + l * kMatrixSize;
        for (int k = startPattern; k < endPattern; k++) {
            const int v = l * kPartialsPaddedStateCount * kPaddedPatternCount + kPartialsPaddedStateCount * k;
            double* dest = destP + v;
            const V_Real oneOverScaleFactor = VEC_SPLAT((scaleFactors != NULL) ? 1.0 / scaleFactors[k] : 1.0);
            simd::dot(m1, stride, partials1 + v, S, [&](int i, V_Real value) {
                simd::storeVector(dest, i, S, (scaleFactors != NULL) ? VEC_MULT(value, oneOverScaleFactor) : value);
            });
            for (int pad = 0; pad < P_PAD; pad++) {
                dest[S + pad] = 0.0;
            }
        }
    }
}

/*
 * Calculates pre-order partial likelihoods. SSE version: matrices^T x from the rows of the matrix with a block of
 * states in vector registers (simd::axpy), matrices x from dot products (simd::dot). Only patterns startPattern to
 * endPattern are written, so pattern partitions can be computed at the same time.
 */
BEAGLE_CPU_SSE_TEMPLATE
void BeagleCPUSSEImpl<BEAGLE_CPU_SSE_DOUBLE>::preOrder(double* destP,
                                                       PreOrder type,
                                                       const double* partials1,
                                                       const double* matrices1,
                                                       const int* states2,
                                                       const double* partials2,
                                                       const double* matrices2,
                                                       int startPattern,
                                                       int endPattern) {
    const int S = kStateCount;
    const int stride = kStateCount + T_PAD;
    const bool sibling = (matrices2 != NULL);
    // bottom partials with a sibling need partials1 * s in full before the product with matrices1^T
    const bool product = (type == PreOrder::Bottom && sibling && matrices1 != NULL);
    constexpr int stackSize = 256;

#pragma omp parallel for num_threads(kCategoryCount)
    for (int l = 0; l < kCategoryCount; l++) {
        alignas(16) double stackTmp[stackSize];
        std::vector<double> heapTmp;
        double* tmp = stackTmp;
        if (product && S + 1 > stackSize) { // room for a full last vector when S is odd
            heapTmp.resize(S + 1);
            tmp = heapTmp.data();
        }
        const double* m1 = (matrices1 != NULL) ? matrices1 + l * kMatrixSize : NULL;
        const double* m2 = sibling ? matrices2 + l * kMatrixSize : NULL;

        for (int k = startPattern; k < endPattern; k++) {
            const int v = l * kPartialsPaddedStateCount * kPaddedPatternCount + kPartialsPaddedStateCount * k;
            double* dest = destP + v;
            const double* parent = partials1 + v;
            const double* x2 = (partials2 != NULL) ? partials2 + v : NULL;
            const int state2 = (states2 != NULL) ? states2[k] : 0; // kStateCount (missing) reads the pad column of 1s

            if (m1 == NULL) {          // below the root: partials1 * s
                if (!sibling) {
                    std::copy(parent, parent + S, dest);
                } else if (x2 != NULL) {
                    simd::dot(m2, stride, x2, S, [&](int i, V_Real value) {
                        simd::storeVector(dest, i, S, VEC_MULT(value, simd::loadVector(parent, i, S)));
                    });
                } else {
                    for (int i = 0; i < S; i++) {
                        dest[i] = parent[i] * m2[i * stride + state2];
                    }
                }
            } else if (!sibling) {     // a degree-2 node: matrices1^T partials1
                simd::axpy(m1, stride, parent, S, [&](int i, V_Real value) {
                    simd::storeVector(dest, i, S, value);
                });
            } else if (product) {      // bottom: matrices1^T (partials1 * s)
                if (x2 != NULL) {
                    simd::dot(m2, stride, x2, S, [&](int i, V_Real value) {
                        VEC_STOREU(tmp + i, VEC_MULT(value, simd::loadVector(parent, i, S)));
                    });
                } else {
                    for (int i = 0; i < S; i++) {
                        tmp[i] = parent[i] * m2[i * stride + state2];
                    }
                }
                simd::axpy(m1, stride, tmp, S, [&](int i, V_Real value) {
                    simd::storeVector(dest, i, S, value);
                });
            } else if (x2 != NULL) {   // top: (matrices1^T partials1) * s, with s first stored in dest
                simd::dot(m2, stride, x2, S, [&](int i, V_Real value) {
                    simd::storeVector(dest, i, S, value);
                });
                simd::axpy(m1, stride, parent, S, [&](int i, V_Real value) {
                    simd::storeVector(dest, i, S, VEC_MULT(value, simd::loadVector(dest, i, S)));
                });
            } else {
                simd::axpy(m1, stride, parent, S, [&](int i, V_Real value) {
                    simd::storeVector(dest, i, S, VEC_MULT(value, simd::loadColumn(m2, stride, i, state2, S)));
                });
            }
            for (int pad = 0; pad < P_PAD; pad++) {
                dest[S + pad] = 0.0;
            }
        }
    }
}

BEAGLE_CPU_SSE_TEMPLATE
void BeagleCPUSSEImpl<BEAGLE_CPU_SSE_DOUBLE>::calcPrePartialsPartials(double* destP,
                                                                      const double* partials1,
                                                                      const double* matrices1,
                                                                      const double* partials2,
                                                                      const double* matrices2,
                                                                      int startPattern,
                                                                      int endPattern) {
    preOrder(destP, PreOrder::Bottom, partials1, matrices1, NULL, partials2, matrices2, startPattern, endPattern);
}

BEAGLE_CPU_SSE_TEMPLATE
void BeagleCPUSSEImpl<BEAGLE_CPU_SSE_DOUBLE>::calcPrePartialsStates(double* destP,
                                                                    const double* partials1,
                                                                    const double* matrices1,
                                                                    const int* states2,
                                                                    const double* matrices2,
                                                                    int startPattern,
                                                                    int endPattern) {
    preOrder(destP, PreOrder::Bottom, partials1, matrices1, states2, NULL, matrices2, startPattern, endPattern);
}

BEAGLE_CPU_SSE_TEMPLATE
void BeagleCPUSSEImpl<BEAGLE_CPU_SSE_DOUBLE>::calcPrePartialsPartialsTop(double* destP,
                                                                         const double* partials1,
                                                                         const double* matrices1,
                                                                         const double* partials2,
                                                                         const double* matrices2,
                                                                         int startPattern,
                                                                         int endPattern) {
    preOrder(destP, PreOrder::Top, partials1, matrices1, NULL, partials2, matrices2, startPattern, endPattern);
}

BEAGLE_CPU_SSE_TEMPLATE
void BeagleCPUSSEImpl<BEAGLE_CPU_SSE_DOUBLE>::calcPrePartialsStatesTop(double* destP,
                                                                       const double* partials1,
                                                                       const double* matrices1,
                                                                       const int* states2,
                                                                       const double* matrices2,
                                                                       int startPattern,
                                                                       int endPattern) {
    preOrder(destP, PreOrder::Top, partials1, matrices1, states2, NULL, matrices2, startPattern, endPattern);
}

BEAGLE_CPU_SSE_TEMPLATE
void BeagleCPUSSEImpl<BEAGLE_CPU_SSE_DOUBLE>::calcPrePartialsPartialsTopRoot(double* destP,
                                                                             const double* partials1,
                                                                             const double* matrices1,
                                                                             const double* partials2,
                                                                             const double* matrices2,
                                                                             int startPattern,
                                                                             int endPattern) {
    preOrder(destP, PreOrder::Top, partials1, NULL, NULL, partials2, matrices2, startPattern, endPattern);
}

BEAGLE_CPU_SSE_TEMPLATE
void BeagleCPUSSEImpl<BEAGLE_CPU_SSE_DOUBLE>::calcPrePartialsStatesTopRoot(double* destP,
                                                                           const double* partials1,
                                                                           const double* matrices1,
                                                                           const int* states2,
                                                                           const double* matrices2,
                                                                           int startPattern,
                                                                           int endPattern) {
    preOrder(destP, PreOrder::Top, partials1, NULL, states2, NULL, matrices2, startPattern, endPattern);
}

BEAGLE_CPU_SSE_TEMPLATE
void BeagleCPUSSEImpl<BEAGLE_CPU_SSE_DOUBLE>::calcDegree2PrePartials(double* destP,
                                                                     const double* partials1,
                                                                     const double* matrices1,
                                                                     int startPattern,
                                                                     int endPattern) {
    preOrder(destP, PreOrder::Bottom, partials1, matrices1, NULL, NULL, NULL, startPattern, endPattern);
}

//
//
//template <>
//void BeagleCPUSSEImpl<double>::calcStatesPartials(double* destP,
//                                       const int* states_q,
//                                       const double* matrices_q,
//                                       const double* partials_r,
//                                       const double* matrices_r) {
//
//    int v = 0;
//    int w = 0;
//
// 	VecUnion vu_mq[OFFSET][2], vu_mr[OFFSET][2];
//	V_Real *destPvec = (V_Real *)destP;
//	V_Real destr_01, destr_23;
//
//    for (int l = 0; l < kCategoryCount; l++) {
//
//    	SSE_PREFETCH_MATRICES(matrices_q + w, matrices_r + w, vu_mq, vu_mr);
//
//        for (int k = 0; k < kPatternCount; k++) {
//
//            const int state_q = states_q[k];
//            V_Real vp0, vp1, vp2, vp3;
//            SSE_PREFETCH_PARTIALS(vp,partials_r,v);
//
//			destr_01 = VEC_MULT(vp0, vu_mr[0][0].vx);
//			destr_01 = VEC_MADD(vp1, vu_mr[1][0].vx, destr_01);
//			destr_01 = VEC_MADD(vp2, vu_mr[2][0].vx, destr_01);
//			destr_01 = VEC_MADD(vp3, vu_mr[3][0].vx, destr_01);
//			destr_23 = VEC_MULT(vp0, vu_mr[0][1].vx);
//			destr_23 = VEC_MADD(vp1, vu_mr[1][1].vx, destr_23);
//			destr_23 = VEC_MADD(vp2, vu_mr[2][1].vx, destr_23);
//			destr_23 = VEC_MADD(vp3, vu_mr[3][1].vx, destr_23);
//
//            *destPvec++ = VEC_MULT(vu_mq[state_q][0].vx, destr_01);
//            *destPvec++ = VEC_MULT(vu_mq[state_q][1].vx, destr_23);
//
//            v += 4;
//        }
//        w += OFFSET*4;
//        if (kExtraPatterns) {
//        	destPvec += kExtraPatterns * 2;
//        	v += kExtraPatterns * 4;
//        }
//    }
//}

//template<>
//void inline BeagleCPUSSEImpl<double>::innerPartialsPartals(
//		const double* __restrict partials1,
//		const double* __restrict matrices1,
//		const double* __restrict partials2,
//		const double* __restrict matrices2,
//		V_Real& sum1_vec,
//		V_Real& sum2_vec,
//		V_Real& out,
//		int& v,
//		int& w) {
//	int j = 0;
//	sum1_vec = VEC_SETZERO();
//	sum2_vec = VEC_SETZERO();
//	for (; j < kStateCountMinusOne; j += 2) {
//		sum1_vec = VEC_MADD(
//				VEC_LOAD(matrices1 + w + j), // TODO This only works if w is even
//				VEC_LOAD(partials1 + v + j), // TODO This only works if v is even
//				sum1_vec);
//		sum2_vec = VEC_MADD(
//				VEC_LOAD(matrices2 + w + j),
//				VEC_LOAD(partials2 + v + j),
//				sum2_vec);
//	}
//
//	out = VEC_MULT(
//			VEC_ADD(sum1_vec, VEC_SWAP(sum1_vec)),
//			VEC_ADD(sum2_vec, VEC_SWAP(sum2_vec))
//	);
//}

//#define DOUBLE_UNROLL // Does not appear to save any time

BEAGLE_CPU_SSE_TEMPLATE
void BeagleCPUSSEImpl<BEAGLE_CPU_SSE_DOUBLE>::calcPartialsPartials(double* __restrict destP,
                                                                   const double* __restrict partials1,
                                                                   const double* __restrict matrices1,
                                                                   const double* __restrict partials2,
                                                                   const double* __restrict matrices2,
                                                                   int startPattern,
                                                                   int endPattern) {
    int stateCountMinusOne = kPartialsPaddedStateCount - 1;
#pragma omp parallel for num_threads(kCategoryCount)
    for (int l = 0; l < kCategoryCount; l++) {
    	int v = l*kPartialsPaddedStateCount*kPatternCount + kPartialsPaddedStateCount*startPattern;
    	double* destPu = destP + v;
        for (int k = startPattern; k < endPattern; k++) {
            int w = l * kMatrixSize;
            for (int i = 0; i < kStateCount;
#ifdef DOUBLE_UNROLL
            		i += 2 // TODO This only works if stateCount is even
#else
            		++i
#endif
            ) {
            	V_Real sum1_vecA = VEC_SETZERO();
            	V_Real sum2_vecA = VEC_SETZERO();
            	for (int j = 0; j < stateCountMinusOne; j += 2) {
            		sum1_vecA = VEC_MADD(
								 VEC_LOAD(matrices1 + w + j),  // TODO This only works if w is even
								 VEC_LOAD(partials1 + v + j),  // TODO This only works if v is even
								 sum1_vecA);
            		sum2_vecA = VEC_MADD(
								 VEC_LOAD(matrices2 + w + j),
								 VEC_LOAD(partials2 + v + j),
								 sum2_vecA);
            	}

            	sum1_vecA = VEC_MULT(
            	               VEC_ADD(sum1_vecA, VEC_SWAP(sum1_vecA)),
            	               VEC_ADD(sum2_vecA, VEC_SWAP(sum2_vecA))
            	           );

                // increment for the extra column at the end
                w += kStateCount + T_PAD;

#ifndef DOUBLE_UNROLL
                // Store single value
                VEC_STORE_SCALAR(destPu, sum1_vecA);
                destPu++;
#endif

#ifdef DOUBLE_UNROLL
            	V_Real sum1_vecB = VEC_SETZERO();
            	V_Real sum2_vecB = VEC_SETZERO();
            	for (int j = 0; j < stateCountMinusOne; j += 2) {
            		sum1_vecB = VEC_MADD(
								 VEC_LOAD(matrices1 + w + j),  // TODO This only works if w is even
								 VEC_LOAD(partials1 + v + j),  // TODO This only works if v is even
								 sum1_vecB);
            		sum2_vecB = VEC_MADD(
								 VEC_LOAD(matrices2 + w + j),
								 VEC_LOAD(partials2 + v + j),
								 sum2_vecB);
            	}

            	sum1_vecB = VEC_MULT(
            	               VEC_ADD(sum1_vecB, VEC_SWAP(sum1_vecB)),
            	               VEC_ADD(sum2_vecB, VEC_SWAP(sum2_vecB))
            	           );

                // increment for the extra column at the end
                w += kStateCount + T_PAD;

                // Store both partials in one transaction
                VEC_STORE(destPu, VEC_MOVE(sum1_vecA, sum1_vecB));
                destPu += 2;
#endif

            }
            if (P_PAD) {
                for (int pad = 0; pad < P_PAD; pad++)  {
                    *(destPu++) = 0.0;
                }
            }
            v += kPartialsPaddedStateCount;
        }
    }
}

BEAGLE_CPU_SSE_TEMPLATE
void BeagleCPUSSEImpl<BEAGLE_CPU_SSE_DOUBLE>::calcPartialsPartialsFixedScaling(double* __restrict destP,
                                                                               const double* __restrict  partials1,
                                                                               const double*  __restrict  matrices1,
                                                                               const double*  __restrict  partials2,
                                                                               const double* __restrict  matrices2,
                                                                               const double* __restrict scaleFactors,
                                                                               int startPattern,
                                                                               int endPattern) {

    int stateCountMinusOne = kPartialsPaddedStateCount - 1;
#pragma omp parallel for num_threads(kCategoryCount)
    for (int l = 0; l < kCategoryCount; l++) {
      int v = l*kPartialsPaddedStateCount*kPatternCount + kPartialsPaddedStateCount*startPattern;
      double* destPu = destP + v;
        for (int k = startPattern; k < endPattern; k++) {
            int w = l * kMatrixSize;
            const V_Real scalar = VEC_SPLAT(scaleFactors[k]);
            for (int i = 0; i < kStateCount; i++) {

            	V_Real sum1_vec;
            	V_Real sum2_vec;

              	int j = 0;
            	sum1_vec = VEC_SETZERO();
            	sum2_vec = VEC_SETZERO();
            	for ( ; j < stateCountMinusOne; j += 2) {
            		sum1_vec = VEC_MADD(
								 VEC_LOAD(matrices1 + w + j),  // TODO This only works if w is even
								 VEC_LOAD(partials1 + v + j),  // TODO This only works if v is even
								 sum1_vec);
            		sum2_vec = VEC_MADD(
								 VEC_LOAD(matrices2 + w + j),
								 VEC_LOAD(partials2 + v + j),
								 sum2_vec);
            	}
                VEC_STORE_SCALAR(destPu,
                		VEC_DIV(VEC_MULT(
                				VEC_ADD(sum1_vec, VEC_SWAP(sum1_vec)),
                				VEC_ADD(sum2_vec, VEC_SWAP(sum2_vec))
                		), scalar));


                // increment for the extra column at the end
                w += kStateCount + T_PAD;

                destPu++;
            }
            if (P_PAD) {
                for (int pad = 0; pad < P_PAD; pad++)  {
                    *(destPu++) = 0.0;
                }
            }
            v += kPartialsPaddedStateCount;
        }
    }
}


BEAGLE_CPU_SSE_TEMPLATE
void BeagleCPUSSEImpl<BEAGLE_CPU_SSE_DOUBLE>::calcPartialsPartialsAutoScaling(double* destP,
                                                         const double*  partials_q,
                                                         const double*  matrices_q,
                                                         const double*  partials_r,
                                                         const double*  matrices_r,
                                                                  int* activateScaling) {
    BeagleCPUImpl<BEAGLE_CPU_SSE_DOUBLE>::calcPartialsPartialsAutoScaling(destP,
                                                     partials_q,
                                                     matrices_q,
                                                     partials_r,
                                                     matrices_r,
                                                     activateScaling);
}

//template <>
//void BeagleCPUSSEImpl<double>::calcPartialsPartialsAutoScaling(double* destP,
//                                                                    const double*  partials_q,
//                                                                    const double*  matrices_q,
//                                                                    const double*  partials_r,
//                                                                    const double*  matrices_r,
//                                                                    int* activateScaling) {
//    // TODO: implement calcPartialsPartialsAutoScaling with SSE
//    BeagleCPUImpl<double>::calcPartialsPartialsAutoScaling(destP,
//                                                                partials_q,
//                                                                matrices_q,
//                                                                partials_r,
//                                                                matrices_r,
//                                                                activateScaling);
//}

BEAGLE_CPU_SSE_TEMPLATE
int BeagleCPUSSEImpl<BEAGLE_CPU_SSE_DOUBLE>::calcEdgeLogLikelihoods(const int parIndex,
                                                           const int childIndex,
                                                           const int probIndex,
                                                           const int categoryWeightsIndex,
                                                           const int stateFrequenciesIndex,
                                                           const int scalingFactorsIndex,
                                                           double* outSumLogLikelihood) {
return BeagleCPUImpl<BEAGLE_CPU_SSE_DOUBLE>::calcEdgeLogLikelihoods(
                                                    parIndex,
                                                    childIndex,
                                                    probIndex,
                                                    categoryWeightsIndex,
                                                    stateFrequenciesIndex,
                                                    scalingFactorsIndex,
                                                    outSumLogLikelihood);
}

//template <>
//    int BeagleCPUSSEImpl<double>::calcEdgeLogLikelihoods(const int parIndex,
//                                                                const int childIndex,
//                                                                const int probIndex,
//                                                                const int categoryWeightsIndex,
//                                                                const int stateFrequenciesIndex,
//                                                                const int scalingFactorsIndex,
//                                                                double* outSumLogLikelihood) {
//    // TODO: implement derivatives for calculateEdgeLnL
//
//    int returnCode = BEAGLE_SUCCESS;
//
//    assert(parIndex >= kTipCount);
//
//    const double* cl_r = gPartials[parIndex];
//    double* cl_p = integrationTmp;
//    const double* transMatrix = gTransitionMatrices[probIndex];
//    const double* wt = gCategoryWeights[categoryWeightsIndex];
//    const double* freqs = gStateFrequencies[stateFrequenciesIndex];
//
//    memset(cl_p, 0, (kPatternCount * kStateCount)*sizeof(double));
//
//    if (childIndex < kTipCount && gTipStates[childIndex]) { // Integrate against a state at the child
//
//        const int* statesChild = gTipStates[childIndex];
//
//		int w = 0;
//		V_Real *vcl_r = (V_Real *)cl_r;
//		for(int l = 0; l < kCategoryCount; l++) {
//
// 			VecUnion vu_m[OFFSET][2];
// 			SSE_PREFETCH_MATRIX(transMatrix + w, vu_m)
//
//           V_Real *vcl_p = (V_Real *)cl_p;
//
//           for(int k = 0; k < kPatternCount; k++) {
//
//                const int stateChild = statesChild[k];
//				V_Real vwt = VEC_SPLAT(wt[l]);
//
//				V_Real wtdPartials = VEC_MULT(*vcl_r++, vwt);
//                *vcl_p++ = VEC_MADD(vu_m[stateChild][0].vx, wtdPartials, *vcl_p);
//
//				wtdPartials = VEC_MULT(*vcl_r++, vwt);
//                *vcl_p++ = VEC_MADD(vu_m[stateChild][1].vx, wtdPartials, *vcl_p);
//            }
//           w += OFFSET*4;
//           vcl_r += 2 * kExtraPatterns;
//        }
//    } else { // Integrate against a partial at the child
//
//        const double* cl_q = gPartials[childIndex];
//        V_Real * vcl_r = (V_Real *)cl_r;
//        int v = 0;
//        int w = 0;
//
//        for(int l = 0; l < kCategoryCount; l++) {
//
//	        V_Real * vcl_p = (V_Real *)cl_p;
//
// 			VecUnion vu_m[OFFSET][2];
//			SSE_PREFETCH_MATRIX(transMatrix + w, vu_m)
//
//            for(int k = 0; k < kPatternCount; k++) {
//                V_Real vclp_01, vclp_23;
//				V_Real vwt = VEC_SPLAT(wt[l]);
//
//				V_Real vcl_q0, vcl_q1, vcl_q2, vcl_q3;
//				SSE_PREFETCH_PARTIALS(vcl_q,cl_q,v);
//
//				vclp_01 = VEC_MULT(vcl_q0, vu_m[0][0].vx);
//				vclp_01 = VEC_MADD(vcl_q1, vu_m[1][0].vx, vclp_01);
//				vclp_01 = VEC_MADD(vcl_q2, vu_m[2][0].vx, vclp_01);
//				vclp_01 = VEC_MADD(vcl_q3, vu_m[3][0].vx, vclp_01);
//				vclp_23 = VEC_MULT(vcl_q0, vu_m[0][1].vx);
//				vclp_23 = VEC_MADD(vcl_q1, vu_m[1][1].vx, vclp_23);
//				vclp_23 = VEC_MADD(vcl_q2, vu_m[2][1].vx, vclp_23);
//				vclp_23 = VEC_MADD(vcl_q3, vu_m[3][1].vx, vclp_23);
//				vclp_01 = VEC_MULT(vclp_01, vwt);
//				vclp_23 = VEC_MULT(vclp_23, vwt);
//
//				*vcl_p++ = VEC_MADD(vclp_01, *vcl_r++, *vcl_p);
//				*vcl_p++ = VEC_MADD(vclp_23, *vcl_r++, *vcl_p);
//
//                v += 4;
//            }
//            w += 4*OFFSET;
//            if (kExtraPatterns) {
//            	vcl_r += 2 * kExtraPatterns;
//            	v += 4 * kExtraPatterns;
//            }
//
//        }
//    }
//
//    int u = 0;
//    for(int k = 0; k < kPatternCount; k++) {
//        double sumOverI = 0.0;
//        for(int i = 0; i < kStateCount; i++) {
//            sumOverI += freqs[i] * cl_p[u];
//            u++;
//        }
//
//        outLogLikelihoodsTmp[k] = log(sumOverI);
//    }
//
//
//    if (scalingFactorsIndex != BEAGLE_OP_NONE) {
//        const double* scalingFactors = gScaleBuffers[scalingFactorsIndex];
//        for(int k=0; k < kPatternCount; k++)
//            outLogLikelihoodsTmp[k] += scalingFactors[k];
//    }
//
//    *outSumLogLikelihood = 0.0;
//    for (int i = 0; i < kPatternCount; i++) {
//        *outSumLogLikelihood += outLogLikelihoodsTmp[i] * gPatternWeights[i];
//    }
//
//    if (!(*outSumLogLikelihood - *outSumLogLikelihood == 0.0))
//        returnCode = BEAGLE_ERROR_FLOATING_POINT;
//
//    return returnCode;
//}

BEAGLE_CPU_SSE_TEMPLATE
int BeagleCPUSSEImpl<BEAGLE_CPU_SSE_DOUBLE>::getPaddedPatternsModulus() {
	return 1;  // We currently do not vectorize across patterns
}

BEAGLE_CPU_SSE_TEMPLATE
const char* BeagleCPUSSEImpl<BEAGLE_CPU_SSE_FLOAT>::getName() {
	return  getBeagleCPUSSEName<float>();
}

BEAGLE_CPU_SSE_TEMPLATE
const char* BeagleCPUSSEImpl<BEAGLE_CPU_SSE_DOUBLE>::getName() {
    return  getBeagleCPUSSEName<double>();
}

BEAGLE_CPU_SSE_TEMPLATE
const long long BeagleCPUSSEImpl<BEAGLE_CPU_SSE_FLOAT>::getFlags() {
	return  BEAGLE_FLAG_COMPUTATION_SYNCH |
            BEAGLE_FLAG_PROCESSOR_CPU |
            BEAGLE_FLAG_PRECISION_SINGLE |
            BEAGLE_FLAG_VECTOR_SSE |
            BEAGLE_FLAG_FRAMEWORK_CPU;
}

BEAGLE_CPU_SSE_TEMPLATE
const long long BeagleCPUSSEImpl<BEAGLE_CPU_SSE_DOUBLE>::getFlags() {
    return  BEAGLE_FLAG_COMPUTATION_SYNCH |
            BEAGLE_FLAG_PROCESSOR_CPU |
            BEAGLE_FLAG_PRECISION_DOUBLE |
            BEAGLE_FLAG_VECTOR_SSE |
            BEAGLE_FLAG_FRAMEWORK_CPU;
}


///////////////////////////////////////////////////////////////////////////////
// beagleCalculateEdgeHessian: the slot passes (HessianSlotPass, BeagleCPUImpl.hpp) in SSE2 / NEON for any state
// count. The lift takes rows of P_c against pairs of a pattern row, as calcPartialsPartials does, for four outputs
// of two pattern rows at a time (eight running sums, each loaded pair used four times); the slot (rows x S, in L1)
// then gets one flat pass for the case-2 sums, the pdot and case 1, two vectors per step

template <bool LIFT, int NX, bool PDOT>
struct HessianSSESlots {
    // y0 = P z0, y1 = P z1 for two pattern rows (z1 may be z0), P S x S with row stride ld; y0, y1 hold S each
    static inline void liftRows(int S, const double* P, int ld, const double* z0, const double* z1,
                                double* y0, double* y1) {
        const int S2 = S & ~1; // the pairs; an odd S has one more column
        int a = 0;
        for (; a + 4 <= S; a += 4) {
            const double* p0 = P + (size_t) a * ld;
            const double* p1 = p0 + ld;
            const double* p2 = p1 + ld;
            const double* p3 = p2 + ld;
            V_Real s00 = VEC_SETZERO(), s01 = VEC_SETZERO(), s02 = VEC_SETZERO(), s03 = VEC_SETZERO();
            V_Real s10 = VEC_SETZERO(), s11 = VEC_SETZERO(), s12 = VEC_SETZERO(), s13 = VEC_SETZERO();
            for (int j = 0; j < S2; j += 2) {
                const V_Real u0 = VEC_LOADU(z0 + j), u1 = VEC_LOADU(z1 + j);
                const V_Real q0 = VEC_LOADU(p0 + j), q1 = VEC_LOADU(p1 + j);
                const V_Real q2 = VEC_LOADU(p2 + j), q3 = VEC_LOADU(p3 + j);
                s00 = VEC_MADD(q0, u0, s00); s01 = VEC_MADD(q1, u0, s01);
                s02 = VEC_MADD(q2, u0, s02); s03 = VEC_MADD(q3, u0, s03);
                s10 = VEC_MADD(q0, u1, s10); s11 = VEC_MADD(q1, u1, s11);
                s12 = VEC_MADD(q2, u1, s12); s13 = VEC_MADD(q3, u1, s13);
            }
            double h[8];
            VEC_STOREU(h,     VEC_ADD(s00, VEC_SWAP(s00)));
            VEC_STOREU(h + 2, VEC_ADD(s01, VEC_SWAP(s01)));
            VEC_STOREU(h + 4, VEC_ADD(s02, VEC_SWAP(s02)));
            VEC_STOREU(h + 6, VEC_ADD(s03, VEC_SWAP(s03)));
            y0[a] = h[0]; y0[a + 1] = h[2]; y0[a + 2] = h[4]; y0[a + 3] = h[6];
            VEC_STOREU(h,     VEC_ADD(s10, VEC_SWAP(s10)));
            VEC_STOREU(h + 2, VEC_ADD(s11, VEC_SWAP(s11)));
            VEC_STOREU(h + 4, VEC_ADD(s12, VEC_SWAP(s12)));
            VEC_STOREU(h + 6, VEC_ADD(s13, VEC_SWAP(s13)));
            y1[a] = h[0]; y1[a + 1] = h[2]; y1[a + 2] = h[4]; y1[a + 3] = h[6];
            if (S2 < S) {
                const double t0 = z0[S - 1], t1 = z1[S - 1];
                const double r0 = p0[S - 1], r1 = p1[S - 1], r2 = p2[S - 1], r3 = p3[S - 1];
                y0[a] += r0 * t0; y0[a + 1] += r1 * t0; y0[a + 2] += r2 * t0; y0[a + 3] += r3 * t0;
                y1[a] += r0 * t1; y1[a + 1] += r1 * t1; y1[a + 2] += r2 * t1; y1[a + 3] += r3 * t1;
            }
        }
        for (; a < S; a++) { // the last S mod 4 outputs
            const double* pa = P + (size_t) a * ld;
            double v0 = 0.0, v1 = 0.0;
            for (int j = 0; j < S; j++) { v0 += pa[j] * z0[j]; v1 += pa[j] * z1[j]; }
            y0[a] = v0; y1[a] = v1;
        }
    }

    struct Sums { V_Real x[4], c; };

    // the flat pass from element o, two elements: case 2, pdot, case 1
    static inline void pair(size_t o, double* z, const double* const* X, const double* f, const double* sv, Sums& a) {
        V_Real y = VEC_LOADU(z + o);
        for (int r = 0; r < NX; r++) a.x[r] = VEC_MADD(VEC_LOADU(X[r] + o), y, a.x[r]);
        if (PDOT) {
            y = VEC_MULT(y, VEC_LOADU(f + o));
            a.c = VEC_MADD(y, VEC_LOADU(sv + o), a.c);
            VEC_STOREU(z + o, y);
        }
    }

    static inline double total(V_Real u, V_Real v) {
        double lanes[2];
        VEC_STOREU(lanes, VEC_ADD(u, v));
        return lanes[0] + lanes[1];
    }

    static void run(const HessianSlotPass& p, int s0, int s1) {
        const int S = p.states;
        const size_t R = (size_t) p.rows * S;
        const double* X[4] = {p.X, p.X + R, p.X + 2 * R, p.X + 3 * R};
        double* y0 = p.scratch; // two pattern rows
        double* y1 = p.scratch + S;
        for (int s = s0; s < s1; s++) {
            double* z = p.Z + (size_t) s * R;
            if (LIFT) {
                int l = 0;
                for (; l + 2 <= p.rows; l += 2) {
                    double* z0 = z + (size_t) l * S;
                    liftRows(S, p.P, p.ldP, z0, z0 + S, y0, y1);
                    std::copy(y0, y0 + S, z0);
                    std::copy(y1, y1 + S, z0 + S);
                }
                if (l < p.rows) {
                    double* z0 = z + (size_t) l * S;
                    liftRows(S, p.P, p.ldP, z0, z0, y0, y1);
                    std::copy(y0, y0 + S, z0);
                }
            }
            if (NX == 0 && !PDOT)
                continue;
            Sums a, b;
            for (int r = 0; r < 4; r++) a.x[r] = b.x[r] = VEC_SETZERO();
            a.c = b.c = VEC_SETZERO();
            size_t o = 0;
            for (; o + 4 <= R; o += 4) {
                pair(o, z, X, p.f, p.sv, a);
                pair(o + 2, z, X, p.f, p.sv, b);
            }
            if (o + 2 <= R) { pair(o, z, X, p.f, p.sv, a); o += 2; }
            double xs[4], c1 = 0.0;
            for (int r = 0; r < NX; r++) xs[r] = total(a.x[r], b.x[r]);
            if (PDOT) c1 = total(a.c, b.c);
            if (o < R) { // an odd R
                double y = z[o];
                for (int r = 0; r < NX; r++) xs[r] += X[r][o] * y;
                if (PDOT) { y *= p.f[o]; c1 += y * p.sv[o]; z[o] = y; }
            }
            double* xa = p.xAcc + (size_t) 4 * s;
            for (int r = 0; r < NX; r++) xa[r] += xs[r];
            if (PDOT) p.c1Acc[s] += c1;
        }
    }
};

// With a BLAS (BEAGLE_HAVE_BLAS, BeagleCPUAdjointBatched.hpp) the lift is the base class's GEMM, which is faster
// than the SSE lift above for S > 4 (Accelerate: about 4x at S = 20 and 61); the rest of the pass is SSE either way
BEAGLE_CPU_SSE_TEMPLATE
void BeagleCPUSSEImpl<BEAGLE_CPU_SSE_DOUBLE>::calcHessianSlots(const HessianSlotPass& p) {
#if defined(BEAGLE_HAVE_BLAS)
    if (p.lifted > 0 && p.states > 4) {
        HessianSlotPass lift = p;
        lift.n = p.lifted; lift.nX = 0; lift.f = nullptr;
        BeagleCPUImpl<BEAGLE_CPU_SSE_DOUBLE>::calcHessianSlots(lift);
        HessianSlotPass rest = p;
        rest.lifted = 0;
        hessianSlotsDispatch<HessianSSESlots>(rest);
        return;
    }
#endif
    hessianSlotsDispatch<HessianSSESlots>(p);
}

///////////////////////////////////////////////////////////////////////////////
// BeagleImplFactory public methods

BEAGLE_CPU_FACTORY_TEMPLATE
BeagleImpl* BeagleCPUSSEImplFactory<BEAGLE_CPU_FACTORY_GENERIC>::createImpl(int tipCount,
                                             int partialsBufferCount,
                                             int compactBufferCount,
                                             int stateCount,
                                             int patternCount,
                                             int eigenBufferCount,
                                             int matrixBufferCount,
                                             int categoryCount,
                                             int scaleBufferCount,
                                             int resourceNumber,
                                             int pluginResourceNumber,
                                             long long preferenceFlags,
                                             long long requirementFlags,
                                             int* errorCode) {

    if (!CPUSupportsSSE())
        return NULL;

	if (stateCount & 1) { // is odd
        BeagleCPUSSEImpl<REALTYPE, T_PAD_SSE_ODD, P_PAD_SSE_ODD>* impl =
        new BeagleCPUSSEImpl<REALTYPE, T_PAD_SSE_ODD, P_PAD_SSE_ODD>();


        try {
            if (impl->createInstance(tipCount, partialsBufferCount, compactBufferCount, stateCount,
                                     patternCount, eigenBufferCount, matrixBufferCount,
                                     categoryCount,scaleBufferCount, resourceNumber,
                                     pluginResourceNumber,
                                     preferenceFlags, requirementFlags) == 0)
                return impl;
        }
        catch(...) {
            if (DEBUGGING_OUTPUT)
                std::cerr << "exception in initialize\n";
            delete impl;
            throw;
        }

        delete impl;
	} else {
        BeagleCPUSSEImpl<REALTYPE, T_PAD_SSE_EVEN, P_PAD_SSE_EVEN>* impl =
                new BeagleCPUSSEImpl<REALTYPE, T_PAD_SSE_EVEN, P_PAD_SSE_EVEN>();


        try {
            if (impl->createInstance(tipCount, partialsBufferCount, compactBufferCount, stateCount,
                                     patternCount, eigenBufferCount, matrixBufferCount,
                                     categoryCount,scaleBufferCount, resourceNumber,
                                     pluginResourceNumber,
                                     preferenceFlags, requirementFlags) == 0)
                return impl;
        }
        catch(...) {
            if (DEBUGGING_OUTPUT)
                std::cerr << "exception in initialize\n";
            delete impl;
            throw;
        }

        delete impl;
    }

    return NULL;
}

BEAGLE_CPU_FACTORY_TEMPLATE
const char* BeagleCPUSSEImplFactory<BEAGLE_CPU_FACTORY_GENERIC>::getName() {
	return getBeagleCPUSSEName<BEAGLE_CPU_FACTORY_GENERIC>();
}

template <>
const long long BeagleCPUSSEImplFactory<double>::getFlags() {
    long long flags = BEAGLE_FLAG_COMPUTATION_SYNCH |
           BEAGLE_FLAG_SCALING_MANUAL | BEAGLE_FLAG_SCALING_ALWAYS | BEAGLE_FLAG_SCALING_AUTO |
           BEAGLE_FLAG_THREADING_NONE | BEAGLE_FLAG_THREADING_CPP |
           BEAGLE_FLAG_PROCESSOR_CPU |
           BEAGLE_FLAG_VECTOR_SSE |
           BEAGLE_FLAG_PRECISION_DOUBLE | BEAGLE_FLAG_ADJOINT_BATCHED |
           BEAGLE_FLAG_SCALERS_LOG | BEAGLE_FLAG_SCALERS_RAW |
           BEAGLE_FLAG_EIGEN_COMPLEX | BEAGLE_FLAG_EIGEN_REAL |
           BEAGLE_FLAG_INVEVEC_STANDARD | BEAGLE_FLAG_INVEVEC_TRANSPOSED |
           BEAGLE_FLAG_PREORDER_TRANSPOSE_MANUAL | BEAGLE_FLAG_PREORDER_TRANSPOSE_AUTO |
           BEAGLE_FLAG_FRAMEWORK_CPU;
#ifdef BEAGLE_OPENMP_ENABLED
    flags |= BEAGLE_FLAG_THREADING_OPENMP;
#endif
    return flags;
}

template <>
const long long BeagleCPUSSEImplFactory<float>::getFlags() {
    long long flags = BEAGLE_FLAG_COMPUTATION_SYNCH |
           BEAGLE_FLAG_SCALING_MANUAL | BEAGLE_FLAG_SCALING_ALWAYS | BEAGLE_FLAG_SCALING_AUTO |
           BEAGLE_FLAG_THREADING_NONE | BEAGLE_FLAG_THREADING_CPP |
           BEAGLE_FLAG_PROCESSOR_CPU |
           BEAGLE_FLAG_VECTOR_SSE |
           BEAGLE_FLAG_PRECISION_SINGLE |
           BEAGLE_FLAG_SCALERS_LOG | BEAGLE_FLAG_SCALERS_RAW |
           BEAGLE_FLAG_EIGEN_COMPLEX | BEAGLE_FLAG_EIGEN_REAL |
           BEAGLE_FLAG_INVEVEC_STANDARD | BEAGLE_FLAG_INVEVEC_TRANSPOSED |
           BEAGLE_FLAG_PREORDER_TRANSPOSE_MANUAL | BEAGLE_FLAG_PREORDER_TRANSPOSE_AUTO |
           BEAGLE_FLAG_FRAMEWORK_CPU;
#ifdef BEAGLE_OPENMP_ENABLED
    flags |= BEAGLE_FLAG_THREADING_OPENMP;
#endif
    return flags;
}

// Code to save:
//	int j = 0;
////              	fprintf(stderr,"v = %d, w = %d\n",v,w);
////            	if (kOddStateCount) { // TODO Template for compiler-time optimization
////            		// Need to either unroll first or last entry
////            		double sum1_end;
////            		double sum2_end;
////            		if (w & 1) { // v and w are odd, unroll first element
////            			fprintf(stderr,"unroll head\n");
////            			sum1_end = matrices1[w] * partials1[v];
////            			sum2_end = matrices2[w] * partials2[v];
////            			j++;
////            		} else { // unroll last element
////            			fprintf(stderr,"unroll tail\n");
////               			sum1_end = matrices1[w + kStateCountMinusOne] *
////               					   partials1[v + kStateCountMinusOne];
////                		sum2_end = matrices2[w + kStateCountMinusOne] *
////               					   partials2[v + kStateCountMinusOne];
////            		}
////            		sum1_vec = VEC_SET1(sum1_end);
////            		sum2_vec = VEC_SET1(sum2_end);
////            	} else {
//	sum1_vec = VEC_SETZERO();
//	sum2_vec = VEC_SETZERO();
////            	}
////            	fprintf(stderr,"Done with head/tail\n");
////            	fprintf(stderr,"starting SSE at %d:%d\n",(v+j),(w+j));
// Next snippet
//#if 1
//                VEC_STORE_SCALAR(destP + u,
//                		VEC_MULT(
//                				VEC_ADD(sum1_vec, VEC_SWAP(sum1_vec)),
//                				VEC_ADD(sum2_vec, VEC_SWAP(sum2_vec))
//                		));
//#else
//                VecUnion t1, t2;
//                t1.vx = sum1_vec;
//                t2.vx = sum2_vec;
//                destP[u] = (t1.x[0] + t1.x[1] //+ endSum1
//                		) * (t2.x[0] + t2.x[1] //+ endSum2
//                				);
//#endif

}
}

#endif //BEAGLE_CPU_SSE_IMPL_HPP
