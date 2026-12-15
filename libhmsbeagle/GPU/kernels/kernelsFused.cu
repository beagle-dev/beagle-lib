/*
 *
 * Copyright 2026 Phylogenetic Likelihood Working Group
 *
 * This file is part of BEAGLE.
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 *
 * @author Marc Suchard
 *
 * TEST: kernelUpPartialsFused, the one launch of BeagleGPUFusedImpl::updatePartials (BEAGLE_FLAG_PARALLELOPS_FUSED).
 * The loop over the operations and the partials-partials (PP), states-partials (SP) and states-states (SS) dispatch
 * run inside the kernel; every per-operation body is a split macro of kernels4.cu or kernelsX.cu. Like
 * kernelsSpectralIfDef4.cu, this file has no preamble of its own. For OpenCL, make_opencl_fused_kernels.sh appends it
 * to every string of BeagleOpenCLFused_kernels.h; for CUDA, kernels4.cu and kernelsX.cu include it (inside their
 * extern "C") when CUDA_FUSED is defined.
 *
 * Op table: 8 unsigned ints per operation, ptrOffsets[8 * k + ...]:
 *   0  kind | mode << 2; kind 1 PP, 2 SP, 3 SS; mode 0 none, 1 read, 2 write
 *   1  0
 *   2  child 1 slot (partials for PP; states for SP, SS)
 *   3  child 2 slot (partials for PP, SP; states for SS)
 *   4  parent partials slot
 *   5  child-1 matrix offset (SP: the states child's)
 *   6  child-2 matrix offset
 *   7  scale buffer offset (the written or read factors)
 * Slots 2-7 are the multigrid record's, read by DETERMINE_INDICES_4_MULTI_2_GPU. One cumulative scale buffer per call
 * (cumulativeOffset, fusedFlags & FUSED_HAS_CUMULATIVE); factors are log(max) under fusedFlags & FUSED_SCALERS_LOG.
 *
 * Every read of an earlier operation's output in the same launch is a same-work-item read-after-write, except the
 * factors a write operation stores, which other work-items of the same group read in later read operations:
 * KW_GLOBAL_FENCE closes every write operation.
 *
 * kernelUpPartialsFusedLevels runs the same operations by level of the forest (height above the tips), so the operations
 * of a level, which are independent, share the group's work-items without a barrier between them (above 4 states, unless
 * some operation of the call writes factors); a group fence closes each level. Its table starts with the first operation
 * of every level (levels + 1 ints, padded to whole records) and goes on with the records above in level order.
 *
 * kernelPrePartialsFusedLevels is the one launch of BeagleGPUFusedImpl::updatePrePartials: the pre-order operations of
 * kernelPartials{Partials,States}Growing by level from the root, with the table and the fences of
 * kernelUpPartialsFusedLevels. A record:
 *   0  kind: 1 the sibling has partials, 2 states; bit 2: the operation reads scale factors
 *   2  the parent's pre-order partials slot
 *   3  the sibling's slot (post-order partials, or states)
 *   4  self's pre-order partials slot
 *   5  self's matrix offset (4 states: as updatePartials uses it, read transposed here; above: transposed)
 *   6  the sibling's matrix offset
 *   7  the scale factors' offset
 *
 * kernelEdgeDerivativesFused is the one launch of BeagleGPUFusedImpl::calculateEdgeDerivatives: the branches' derivatives of
 * kernelPartials{Partials,States}EdgeFirstDerivatives with the sums over the patterns of
 * kernelMultipleNodeSite{,Squared}Reduction, bit for bit. A branch's record is 4 unsigned ints:
 *   0  the post-order end: 1 partials, 2 states
 *   1  its slot
 *   2  the pre-order partials slot
 *   3  the derivative matrix's offset
 */

#ifndef FW_OPENCL_CPU

#if defined(FW_OPENCL) && !defined(FW_TINYGPU_AMD)
#define KW_GLOBAL_FENCE barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE)
#else
#define KW_GLOBAL_FENCE KW_LOCAL_FENCE        /* __syncthreads(): orders global and shared within the block */
#endif
#define FUSED_KIND(W) ((W) & 3)
#define FUSED_MODE(W) (((W) >> 2) & 3)
#define FUSED_HAS_CUMULATIVE 1
#define FUSED_SCALERS_LOG    2
#define FUSED_HAS_WRITES     4                /* kernelUpPartialsFusedLevels above 4 states */
#define FUSED_RECIPROCAL     8                /* kernelUpPartialsFusedLevels: FUSED_LEVEL_DIVIDE4's fast way */
/* the factor of kernelPartialsDynamicScaling{,ScalersLog,Accumulate,AccumulateScalersLog}; MAXV is the raw max. The
   cumulative add is skipped when MAXV == 0, which equals the base's (it adds log(1.0) = 0, or skips it) */
#define FUSED_WRITE_SCALE_FACTOR_GPU(MAXV, PAT) \
    if (MAXV == 0) { scaleOut[PAT] = (fusedFlags & FUSED_SCALERS_LOG) ? 0.0 : 1.0; } \
    else { REAL logMax = log(MAXV); \
           scaleOut[PAT] = (fusedFlags & FUSED_SCALERS_LOG) ? logMax : MAXV; \
           if (fusedFlags & FUSED_HAS_CUMULATIVE) cumulativeScaling[PAT] += logMax; }

/* V[0..3] = V / F in place, R = 1 / F, FAST whether the call asks for it (FUSED_RECIPROCAL) and F is in the normal range. The
   CUDA and HIP divisions are correctly rounded but slow, and one quotient plus one correction by its remainder (Markstein)
   is correctly rounded too, in three operations, while nothing overflows or is subnormal: otherwise the four values divide,
   for CUDA in a function the compiler does not inline (inlined, the division is evaluated for every element). A zero takes
   the fast way above 4 states, whose padding states are zero in every partial. OpenCL has the base's division (which need
   not be correctly rounded) */
#if defined(CUDA) || defined(FW_TINYGPU_AMD)
#if (PADDED_STATE_COUNT == 4)
#define FUSED_LEVEL_LOW(A) (A)
#else
#define FUSED_LEVEL_LOW(A) ((A) == 0 ? (REAL) 1 : (A))
#endif
#ifdef DOUBLE_PRECISION
#define FUSED_LEVEL_TINY 1e-280
#define FUSED_LEVEL_HUGE 1e280
#else
#define FUSED_LEVEL_TINY 1e-30f
#define FUSED_LEVEL_HUGE 1e30f
#endif
#ifdef CUDA
#define FUSED_LEVEL_MIN(A, B) fmin(A, B)
#define FUSED_LEVEL_MAX(A, B) fmax(A, B)
KW_DEVICE_FUNC __noinline__ REAL fusedLevelSlowDivide(REAL v, REAL f) { return v / f; }   /* by value: an address would
                                                                                              put v in memory */
#else
#define FUSED_LEVEL_MIN(A, B) ((A) < (B) ? (A) : (B))
#define FUSED_LEVEL_MAX(A, B) ((A) > (B) ? (A) : (B))
#define fusedLevelSlowDivide(V, F) ((V) / (F))
#endif
#define FUSED_LEVEL_FAST(A) ((fusedFlags & FUSED_RECIPROCAL) && fabs(A) >= FUSED_LEVEL_TINY && fabs(A) <= FUSED_LEVEL_HUGE)
#define FUSED_LEVEL_DIVIDE4(V, F, R, FAST) \
    { const REAL lo1 = FUSED_LEVEL_MIN(FUSED_LEVEL_LOW(V[0]), FUSED_LEVEL_LOW(V[1])), \
                 lo2 = FUSED_LEVEL_MIN(FUSED_LEVEL_LOW(V[2]), FUSED_LEVEL_LOW(V[3])), \
                 hi1 = FUSED_LEVEL_MAX(V[0], V[1]), hi2 = FUSED_LEVEL_MAX(V[2], V[3]); \
      const REAL lo = FUSED_LEVEL_MIN(lo1, lo2), hi = FUSED_LEVEL_MAX(hi1, hi2); \
      if ((FAST) && lo >= FUSED_LEVEL_TINY && hi <= FUSED_LEVEL_HUGE) { \
          for (int d = 0; d < 4; d++) { const REAL q = V[d] * (R); V[d] = fma(fma(-q, (F), V[d]), (R), q); } \
      } else { \
          V[0] = fusedLevelSlowDivide(V[0], (F)); V[1] = fusedLevelSlowDivide(V[1], (F)); \
          V[2] = fusedLevelSlowDivide(V[2], (F)); V[3] = fusedLevelSlowDivide(V[3], (F)); } }
#else
#define FUSED_LEVEL_FAST(A) 0
#define FUSED_LEVEL_DIVIDE4(V, F, R, FAST) { for (int d = 0; d < 4; d++) V[d] = V[d] / (F); }
#endif

#ifndef CUDA
#define FUSED_LEVEL_LOAD4(OUT, IN) { for (int e = 0; e < 4; e++) OUT[e] = (IN)[e]; }
#elif defined(DOUBLE_PRECISION)
#define FUSED_LEVEL_LOAD4(OUT, IN) \
    { const double2 a = *(const double2*) (IN), b = *(const double2*) ((IN) + 2); \
      OUT[0] = a.x; OUT[1] = a.y; OUT[2] = b.x; OUT[3] = b.y; }
#else
#define FUSED_LEVEL_LOAD4(OUT, IN) \
    { const float4 a = *(const float4*) (IN); OUT[0] = a.x; OUT[1] = a.y; OUT[2] = a.z; OUT[3] = a.w; }
#endif

/* kernelEdgeDerivativesFused's sums, and a pattern's derivative from its numerator and denominator, summed over the states */
#define FUSED_EDGE_SUM     1
#define FUSED_EDGE_SQUARED 2
#define FUSED_EDGE_RATIO(N, D) ((D) != 0 ? (N) / (D) : (REAL) 0)

#if (PADDED_STATE_COUNT == 4)
/* Block (16, R = 16 / C, C): each group computes all C categories of its 4 * R patterns, so a write operation needs no
   category loop; category KW_LOCAL_ID_2 for the whole launch. Local tiles are double-buffered by operation parity, so a
   no-write operation has one barrier (its matrix fence): operation k + 2 rewrites tile [k & 1] only after every
   work-item has passed operation k + 1's matrix fence, which follows all of operation k's tile reads. fsRed and fsMax
   are rewritten only after the next write operation's matrix fence, which follows the earlier write operation's reads.
   Sizes are arguments (no KW_NUM_GROUPS_* or KW_LOCAL_SIZE_*); partials and scaleFactors are written in-kernel, so
   neither is const or restrict. */
KW_GLOBAL_KERNEL void
#ifdef CUDA
__launch_bounds__(256)
#endif
kernelUpPartialsFused(KW_GLOBAL_VAR REAL* partials,
                      KW_GLOBAL_VAR int* KW_RESTRICT states,
                      KW_GLOBAL_VAR REAL* KW_RESTRICT matrices,
                      KW_GLOBAL_VAR REAL* scaleFactors,
                      const KW_GLOBAL_VAR unsigned int* KW_RESTRICT ptrOffsets,
                      int opCount, int totalPatterns, int matrixCount,
                      int layoutParam, int cumulativeOffset, int fusedFlags, int partialsStride, int statesStride) {
    KW_LOCAL_MEM REAL fsPartials1[2][256], fsPartials2[2][256];     /* [op parity][category tile 16 * R] */
    KW_LOCAL_MEM REAL fsMatrix1[2][16][16], fsMatrix2[2][16][16];   /* [op parity][category][16] */
    KW_LOCAL_MEM REAL fsRed[16][16];                                /* [category * R + patIdx][tx] */
    KW_LOCAL_MEM REAL fsMax[64];                                    /* [4 * patIdx + pat] */
    KW_GLOBAL_VAR REAL* cumulativeScaling = scaleFactors + cumulativeOffset;
    const int rowsPerCat = layoutParam;
    const int catLocal   = KW_LOCAL_ID_2;
    const int startPat   = KW_GROUP_ID_0 * 4 * rowsPerCat;
    const int endPattern = totalPatterns;              /* the padded pattern count: guard and category stride */
    DETERMINE_INDICES_4_MULTI_1_THREAD_GPU(catLocal)   /* tx, state, pat, patIdx, matrix, pattern, deltas, x2, u */
    const int row = catLocal * rowsPerCat + patIdx;
    for (int k = 0; k < opCount; k++) {                /* uniform trip count */
        const int opIndexPtr = k * 8;
        const unsigned int kind = FUSED_KIND(ptrOffsets[opIndexPtr]), mode = FUSED_MODE(ptrOffsets[opIndexPtr]);
        const int b = k & 1;
        KW_LOCAL_VAR REAL* sPartials1 = fsPartials1[b] + 16 * rowsPerCat * catLocal;   /* the names the macros use */
        KW_LOCAL_VAR REAL* sPartials2 = fsPartials2[b] + 16 * rowsPerCat * catLocal;
        KW_LOCAL_VAR REAL* sMatrix1   = fsMatrix1[b][catLocal];
        KW_LOCAL_VAR REAL* sMatrix2   = fsMatrix2[b][catLocal];
        DETERMINE_INDICES_4_MULTI_2_GPU()              /* partials3, matrix1, matrix2 */
        KW_GLOBAL_VAR REAL* partials1 = partials + POOL_SLOT(ptrOffsets[opIndexPtr + 2], partialsStride);          /* PP */
        KW_GLOBAL_VAR REAL* partials2 = partials + POOL_SLOT(ptrOffsets[opIndexPtr + 3], partialsStride);          /* PP, SP */
        KW_GLOBAL_VAR int*  states1   = states   + POOL_SLOT(ptrOffsets[opIndexPtr + 2], statesStride);          /* SP, SS */
        KW_GLOBAL_VAR int*  states2   = states   + POOL_SLOT(ptrOffsets[opIndexPtr + 3], statesStride);          /* SS */
        if (kind == 1)      { LOAD_PARTIALS_PARTIALS_4_MULTI_PART_BODY_GPU() }        /* zero-filled beyond endPattern */
        else if (kind == 2) { LOAD_PARTIALS_SINGLE_4_MULTI_PART_BODY_GPU() }
        LOAD_MATRIX_4_MULTI_ADVANCE_GPU()              /* this work-item's category */
        LOAD_MATRIX_4_MULTI_BODY_GPU()                 /* KW_LOCAL_FENCE: the operation's only barrier without a write */
        REAL v = 0;
        if (pattern < endPattern) {
            if (kind == 1)      { SUM_PARTIALS_PARTIALS_4_GPU(); v = sum1 * sum2; }
            else if (kind == 2) { SUM_STATES_PARTIALS_4_GPU();   v = sum1 * sum2; }
            else                { SUM_STATES_STATES_4_P_GPU(v) }
            if (mode == 1) v = v / scaleFactors[ptrOffsets[opIndexPtr + 7] + pattern];
        }
        if (mode == 2) {                               /* uniform */
            KW_GLOBAL_VAR REAL* scaleOut = scaleFactors + ptrOffsets[opIndexPtr + 7];
            fsRed[row][tx] = v;  KW_LOCAL_FENCE;
            FIND_MAX_PARTIALS_STATE_4_REDUCE_GPU(fsRed[row])            /* states first, then categories (the base's order) */
            if (state == 0 && catLocal == 0) {
                FIND_MAX_PARTIALS_MATRIX_4_P_GPU(fsRed[m * rowsPerCat + patIdx][tx], fsMax[multBy4(patIdx) + pat])
                if (pattern < endPattern) { FUSED_WRITE_SCALE_FACTOR_GPU(fsMax[multBy4(patIdx) + pat], pattern) }
                if (fsMax[multBy4(patIdx) + pat] == 0) fsMax[multBy4(patIdx) + pat] = 1.0;
            }
            KW_GLOBAL_FENCE;                           /* fsMax to the group; the factor to later read operations */
            v = v / fsMax[multBy4(patIdx) + pat];
        }
        if (pattern < endPattern) partials3[u] = v;
    }
}

/* One operation (record r) at pattern k, every category: the work of one work-item of kernelUpPartialsFusedLevels.
   partials and scaleFactors are written here and read by later levels of the same launch, so they are not restrict (no
   non-coherent loads); the base's order of operations, the factors and the writes are those of kernelUpPartialsFused. */
/* OUT[s] = sum_i M(s, i) X[i] in the base's order: from i = the pattern's place in its block of four, a product and then
   three FMAs (SUM_PARTIALS_PARTIALS_4_GPU, SUM_STATES_PARTIALS_4_GPU), so the results are the base's bit for bit. The
   operands are loaded in their natural order, as vectors, and rotated by selects: a dynamic index into a private array
   would put the array in memory. For HIP each row is loaded where it is used, at its rotated address: two matrices and their
   rotated copies in double precision exceed the 256 vector registers, and the kernel would spill */
#define FUSED_LEVEL_PICK(I, A0, A1, A2, A3) ((I) == 0 ? (A0) : (I) == 1 ? (A1) : (I) == 2 ? (A2) : (A3))
#ifdef FW_TINYGPU_AMD
#define FUSED_LEVEL_APPLY(OUT, M, X, PAT) \
    { for (int t = 0; t < 4; t++) { \
          const int i = ((PAT) + t) & 3; \
          const REAL xi = (X)[i]; \
          for (int s = 0; s < 4; s++) { \
              const REAL m = (M)[i * 4 + s]; \
              if (t == 0) OUT[s] = m * xi; \
              else FMA(m, xi, OUT[s]); } } }
#else
#define FUSED_LEVEL_APPLY(OUT, M, X, PAT) \
    { REAL xl[4], ml[16], xr[4], mr[16]; \
      for (int j = 0; j < 4; j++) xl[j] = (X)[j]; \
      for (int j = 0; j < 16; j++) ml[j] = (M)[j]; \
      for (int t = 0; t < 4; t++) { \
          const int i = ((PAT) + t) & 3; \
          xr[t] = FUSED_LEVEL_PICK(i, xl[0], xl[1], xl[2], xl[3]); \
          for (int s = 0; s < 4; s++) mr[t * 4 + s] = FUSED_LEVEL_PICK(i, ml[s], ml[4 + s], ml[8 + s], ml[12 + s]); } \
      for (int s = 0; s < 4; s++) { \
          REAL sum = mr[s] * xr[0]; \
          FMA(mr[4 + s], xr[1], sum); \
          FMA(mr[8 + s], xr[2], sum); \
          FMA(mr[12 + s], xr[3], sum); \
          OUT[s] = sum; } }
#endif
#define FUSED_LEVEL_STATE(OUT, M, S) \
    { for (int i = 0; i < 4; i++) OUT[i] = ((S) < 4) ? (M)[(S) * 4 + i] : (REAL) 1; }

KW_DEVICE_FUNC void fusedLevelStep(KW_GLOBAL_VAR REAL* partials,
                                   const KW_GLOBAL_VAR int* states,
                                   const KW_GLOBAL_VAR REAL* matrices,
                                   KW_GLOBAL_VAR REAL* scaleFactors,
                                   const KW_GLOBAL_VAR unsigned int* r,
                                   int k, int totalPatterns, int partialsStride, int statesStride, int categoryCount, int fusedFlags) {
    const unsigned int kind = FUSED_KIND(r[0]), mode = FUSED_MODE(r[0]);
    const POOL_OFFSET c1 = POOL_SLOT(r[2], (kind == 1) ? partialsStride : statesStride);
    const POOL_OFFSET c2 = POOL_SLOT(r[3], (kind == 3) ? statesStride : partialsStride);
    const int state1 = (kind == 1) ? 0 : states[c1 + k];   /* before the categories: on NVIDIA the kernel keeps within 64 registers */
    const int state2 = (kind == 3) ? states[c2 + k] : 0;
    KW_GLOBAL_VAR REAL* out = partials + POOL_SLOT(r[4], partialsStride) + k * 4;
    REAL v0[4], v1[4];
    REAL max = 0;
    const REAL factor = (mode == 1) ? scaleFactors[r[7] + k] : (REAL) 1;
    const REAL oneOverFactor = (REAL) 1 / factor;
    const int factorFast = FUSED_LEVEL_FAST(factor);
    KW_NO_UNROLL
    for (int l = 0; l < categoryCount; l++) {
        const KW_GLOBAL_VAR REAL* m1 = matrices + r[5] + l * 16;
        const KW_GLOBAL_VAR REAL* m2 = matrices + r[6] + l * 16;
        const KW_GLOBAL_VAR REAL* p1 = partials + c1 + (l * totalPatterns + k) * 4;   /* read for PP only */
        const KW_GLOBAL_VAR REAL* p2 = partials + c2 + (l * totalPatterns + k) * 4;   /* read for PP and SP */
        if (kind == 1) FUSED_LEVEL_APPLY(v0, m1, p1, k & 3)
        else           { FUSED_LEVEL_STATE(v0, m1, state1) }
        if (kind == 3) { FUSED_LEVEL_STATE(v1, m2, state2) }
        else           FUSED_LEVEL_APPLY(v1, m2, p2, k & 3)
        REAL v[4];
        for (int i = 0; i < 4; i++) v[i] = v0[i] * v1[i];
        if (mode == 1) FUSED_LEVEL_DIVIDE4(v, factor, oneOverFactor, factorFast)
        for (int i = 0; i < 4; i++) {
            out[l * totalPatterns * 4 + i] = v[i];
            max = (v[i] > max) ? v[i] : max;
        }
    }
    if (mode == 2) {
        const REAL patMax = (max == 0) ? (REAL) 1 : max;
        scaleFactors[r[7] + k] = (fusedFlags & FUSED_SCALERS_LOG) ? ((max == 0) ? (REAL) 0 : log(max)) : patMax;
        const REAL oneOverMax = (REAL) 1 / patMax;
        const int maxFast = FUSED_LEVEL_FAST(patMax);
        KW_NO_UNROLL
        for (int l = 0; l < categoryCount; l++) {
            REAL v[4];
            for (int i = 0; i < 4; i++) v[i] = out[l * totalPatterns * 4 + i];
            FUSED_LEVEL_DIVIDE4(v, patMax, oneOverMax, maxFast)
            for (int i = 0; i < 4; i++) out[l * totalPatterns * 4 + i] = v[i];
        }
    }
}

/* One launch for a whole call: group g owns patternsPerGroup patterns, every category, and walks the levels (table[p] is
   the first operation of level p, levelCount + 1 entries, then headRecords records' worth of words later the records).
   Within a level the groupSize work-items (the launch's block size, an argument: the kernel reads no block dimension)
   spread over its (operation, pattern) pairs with no barrier between them. Patterns never interact, so no group waits
   for another. The host takes the standard kernel for a call with a cumulative scale buffer. */
KW_GLOBAL_KERNEL void kernelUpPartialsFusedLevels(KW_GLOBAL_VAR REAL* partials,
                                                  KW_GLOBAL_VAR int* KW_RESTRICT states,
                                                  KW_GLOBAL_VAR REAL* KW_RESTRICT matrices,
                                                  KW_GLOBAL_VAR REAL* scaleFactors,
                                                  const KW_GLOBAL_VAR unsigned int* KW_RESTRICT table,
                                                  int headRecords, int levelCount, int totalPatterns, int categoryCount,
                                                  int patternsPerGroup, int groupSize, int fusedFlags, int partialsStride, int statesStride) {
    const int firstPattern = KW_GROUP_ID_0 * patternsPerGroup;
    for (int p = 0; p < levelCount; p++) {             /* uniform trip count */
        const int first = table[p];
        const int items = ((int) table[p + 1] - first) * patternsPerGroup;
        for (int w = KW_LOCAL_ID_0; w < items; w += groupSize) {
            const int op = w / patternsPerGroup;
            const int k = firstPattern + (w - op * patternsPerGroup);
            if (k < totalPatterns)
                fusedLevelStep(partials, states, matrices, scaleFactors, table + (headRecords + first + op) * 8,
                               k, totalPatterns, partialsStride, statesStride, categoryCount, fusedFlags);
        }
        KW_GLOBAL_FENCE;                               /* this level's outputs to the group's next levels */
    }
}
/* OUT[s] = sum_i M(i, s) V[i], the transpose of FUSED_LEVEL_APPLY with a private V: the pre-order kernels' second sum */
#ifdef FW_TINYGPU_AMD
#define FUSED_LEVEL_APPLY_T(OUT, M, V, PAT) \
    { for (int t = 0; t < 4; t++) { \
          const int i = ((PAT) + t) & 3; \
          const REAL vi = FUSED_LEVEL_PICK(i, V[0], V[1], V[2], V[3]); \
          for (int s = 0; s < 4; s++) { \
              const REAL m = (M)[s * 4 + i]; \
              if (t == 0) OUT[s] = m * vi; \
              else FMA(m, vi, OUT[s]); } } }
#else
#define FUSED_LEVEL_APPLY_T(OUT, M, V, PAT) \
    { REAL ml[16], vr[4], mr[16]; \
      for (int j = 0; j < 16; j++) ml[j] = (M)[j]; \
      for (int t = 0; t < 4; t++) { \
          const int i = ((PAT) + t) & 3; \
          vr[t] = FUSED_LEVEL_PICK(i, V[0], V[1], V[2], V[3]); \
          for (int s = 0; s < 4; s++) \
              mr[t * 4 + s] = FUSED_LEVEL_PICK(i, ml[s * 4], ml[s * 4 + 1], ml[s * 4 + 2], ml[s * 4 + 3]); } \
      for (int s = 0; s < 4; s++) { \
          REAL sum = mr[s] * vr[0]; \
          FMA(mr[4 + s], vr[1], sum); \
          FMA(mr[8 + s], vr[2], sum); \
          FMA(mr[12 + s], vr[3], sum); \
          OUT[s] = sum; } }
#endif

KW_DEVICE_FUNC void fusedPreStep(KW_GLOBAL_VAR REAL* partials,
                                 const KW_GLOBAL_VAR int* states,
                                 const KW_GLOBAL_VAR REAL* matrices,
                                 const KW_GLOBAL_VAR REAL* scaleFactors,
                                 const KW_GLOBAL_VAR unsigned int* r,
                                 int k, int totalPatterns, int partialsStride, int statesStride, int categoryCount) {
    const unsigned int kind = FUSED_KIND(r[0]);
    const REAL scale = FUSED_MODE(r[0]) == 1 ? ((REAL)1 / scaleFactors[r[7] + k]) : (REAL)1;
    KW_NO_UNROLL
    for (int l = 0; l < categoryCount; l++) {
        const int category = (l * totalPatterns + k) * 4;
        const KW_GLOBAL_VAR REAL* m1 = matrices + r[5] + l * 16;
        const KW_GLOBAL_VAR REAL* m2 = matrices + r[6] + l * 16;
        const KW_GLOBAL_VAR REAL* parent = partials + POOL_SLOT(r[2], partialsStride) + category;
        REAL sibling[4], product[4], v[4];
        if (kind == 1) { const KW_GLOBAL_VAR REAL* p2 = partials + POOL_SLOT(r[3], partialsStride) + category; FUSED_LEVEL_APPLY(sibling, m2, p2, k & 3) }
        else           { const int s2 = states[POOL_SLOT(r[3], statesStride) + k]; FUSED_LEVEL_STATE(sibling, m2, s2) }
        for (int i = 0; i < 4; i++) product[i] = parent[i] * scale * sibling[i];
        FUSED_LEVEL_APPLY_T(v, m1, product, k & 3)
        for (int i = 0; i < 4; i++) partials[POOL_SLOT(r[4], partialsStride) + category + i] = v[i];
    }
}

KW_GLOBAL_KERNEL void kernelPrePartialsFusedLevels(KW_GLOBAL_VAR REAL* partials,
                                                   KW_GLOBAL_VAR int* KW_RESTRICT states,
                                                   KW_GLOBAL_VAR REAL* KW_RESTRICT matrices,
                                                   KW_GLOBAL_VAR REAL* KW_RESTRICT scaleFactors,
                                                   const KW_GLOBAL_VAR unsigned int* KW_RESTRICT table,
                                                   int headRecords, int levelCount, int totalPatterns, int categoryCount,
                                                   int patternsPerGroup, int groupSize, int partialsStride, int statesStride) {
    const int firstPattern = KW_GROUP_ID_0 * patternsPerGroup;
    for (int p = 0; p < levelCount; p++) {             /* uniform trip count */
        const int first = table[p];
        const int items = ((int) table[p + 1] - first) * patternsPerGroup;
        for (int w = KW_LOCAL_ID_0; w < items; w += groupSize) {
            const int op = w / patternsPerGroup;
            const int k = firstPattern + (w - op * patternsPerGroup);
            if (k < totalPatterns)
                fusedPreStep(partials, states, matrices, scaleFactors, table + (headRecords + first + op) * 8, k,
                             totalPatterns, partialsStride, statesStride, categoryCount);
        }
        KW_GLOBAL_FENCE;                               /* this level's outputs to the group's next levels */
    }
}

#define FUSED_EDGE_REDUCE(VALUE, AT) \
    { fsReduce[KW_LOCAL_ID_0] = VALUE; \
      KW_LOCAL_FENCE; \
      for (int s = MULTI_NODE_SUM_BLOCK_SIZE / 2; s > 0; s >>= 1) { \
          if (KW_LOCAL_ID_0 < s) fsReduce[KW_LOCAL_ID_0] += fsReduce[KW_LOCAL_ID_0 + s]; \
          KW_LOCAL_FENCE; } \
      if (KW_LOCAL_ID_0 == 0) out[AT] = fsReduce[0]; \
      KW_LOCAL_FENCE; }

/* Block (MULTI_NODE_SUM_BLOCK_SIZE), grid (edgeCount): a work-item computes every MULTI_NODE_SUM_BLOCK_SIZE-th pattern */
KW_GLOBAL_KERNEL void kernelEdgeDerivativesFused(KW_GLOBAL_VAR REAL* KW_RESTRICT partials,
                                                 KW_GLOBAL_VAR int* KW_RESTRICT states,
                                                 KW_GLOBAL_VAR REAL* KW_RESTRICT matrices,
                                                 const KW_GLOBAL_VAR unsigned int* KW_RESTRICT table,
                                                 KW_GLOBAL_VAR REAL* KW_RESTRICT weights,
                                                 KW_GLOBAL_VAR REAL* KW_RESTRICT patternWeights,
                                                 KW_GLOBAL_VAR REAL* KW_RESTRICT out,
                                                 int totalPatterns, int categoryCount, int groupSize, int patternsPerEdge,
                                                 int edgeCount, int squaredOffset, int edgeFlags, int partialsStride, int statesStride) {
    KW_LOCAL_MEM REAL fsReduce[MULTI_NODE_SUM_BLOCK_SIZE];
    const KW_GLOBAL_VAR unsigned int* r = table + KW_GROUP_ID_0 * 4;
    const int isStates = (r[0] == 2);
    const POOL_OFFSET belowOffset = POOL_SLOT(r[1], isStates ? statesStride : partialsStride);
    REAL sum = 0, squared = 0;
    for (int k = KW_LOCAL_ID_0; k < totalPatterns; k += MULTI_NODE_SUM_BLOCK_SIZE) {
        const int state = isStates ? states[belowOffset + k] : 0;
        REAL numerator[4], denominator[4], below[4];
        for (int s = 0; s < 4; s++) {
            numerator[s] = denominator[s] = 0;
            below[s] = (state >= 4 || state == s) ? (REAL) 1 : (REAL) 0;
        }
        KW_NO_UNROLL
        for (int l = 0; l < categoryCount; l++) {
            const int category = (l * totalPatterns + k) * 4;
            const KW_GLOBAL_VAR REAL* d = matrices + r[3] + l * 16;
            const REAL weight = weights[l];
            REAL above[4], q[4];
            if (!isStates) FUSED_LEVEL_LOAD4(below, partials + belowOffset + category)
            FUSED_LEVEL_LOAD4(above, partials + POOL_SLOT(r[2], partialsStride) + category)
            FUSED_LEVEL_APPLY_T(q, d, above, k & 3)
            for (int s = 0; s < 4; s++) {
                FMA(below[s], above[s] * weight, denominator[s]);
                FMA(below[s], q[s] * weight, numerator[s]);
            }
        }
        const REAL n = (numerator[0] + numerator[2]) + (numerator[1] + numerator[3]);
        const REAL m = (denominator[0] + denominator[2]) + (denominator[1] + denominator[3]);
        const REAL ratio = FUSED_EDGE_RATIO(n, m);
        FMA(ratio, patternWeights[k], sum);
        FMA(ratio * ratio, patternWeights[k], squared);
    }
    if (edgeFlags & FUSED_EDGE_SUM)     FUSED_EDGE_REDUCE(sum, KW_GROUP_ID_0)
    if (edgeFlags & FUSED_EDGE_SQUARED) FUSED_EDGE_REDUCE(squared, squaredOffset + KW_GROUP_ID_0)
}
#else
/* Block (S, PBS), grid (ceil(P / PBS), categoryStride): a group computes categories KW_GROUP_ID_1,
   KW_GROUP_ID_1 + categoryStride, ... of its PBS patterns. The host passes categoryStride = 1 (grid.y = 1) when some
   operation of the call writes factors, so that the group owns every category of its patterns, and the category count
   otherwise. A work-item reads a child at the element it writes the parent, so earlier operations' outputs need no
   barrier. The last peeling fence follows the last local read, and factors are read from global, so operations need
   no boundary fence. No pattern padding: the last block is partial and every store is guarded. */
KW_GLOBAL_KERNEL void
#ifdef CUDA
__launch_bounds__(PATTERN_BLOCK_SIZE * PADDED_STATE_COUNT)
#endif
kernelUpPartialsFused(KW_GLOBAL_VAR REAL* partials,
                      KW_GLOBAL_VAR int* KW_RESTRICT states,
                      KW_GLOBAL_VAR REAL* KW_RESTRICT matrices,
                      KW_GLOBAL_VAR REAL* scaleFactors,
                      const KW_GLOBAL_VAR unsigned int* KW_RESTRICT ptrOffsets,
                      int opCount, int totalPatterns, int matrixCount,
                      int layoutParam, int cumulativeOffset, int fusedFlags, int partialsStride, int statesStride) {
    SUM_PARTIALS_PARTIALS_X_DECLARE_GPU()              /* sMatrix1/2, sPartials1/2; states-partials reuses them */
    KW_LOCAL_MEM REAL fsRedX[PATTERN_BLOCK_SIZE][PADDED_STATE_COUNT];
    KW_GLOBAL_VAR REAL* cumulativeScaling = scaleFactors + cumulativeOffset;
    const int categoryStride = layoutParam;
    DETERMINE_INDICES_X_PATTERN_GPU()                  /* state, patIdx, pattern */
    for (int k = 0; k < opCount; k++) {                /* uniform trip count */
        const int opIndexPtr = k * 8;
        const unsigned int kind = FUSED_KIND(ptrOffsets[opIndexPtr]), mode = FUSED_MODE(ptrOffsets[opIndexPtr]);
        KW_GLOBAL_VAR REAL* partials3 = partials + POOL_SLOT(ptrOffsets[opIndexPtr + 4], partialsStride);
        KW_GLOBAL_VAR REAL* matrices1 = matrices + ptrOffsets[opIndexPtr + 5];
        KW_GLOBAL_VAR REAL* matrices2 = matrices + ptrOffsets[opIndexPtr + 6];
        REAL tmax = 0;
        for (int c = KW_GROUP_ID_1; c < matrixCount; c += categoryStride) {   /* group-uniform */
            DETERMINE_INDICES_X_CATEGORY_GPU(c)        /* matrix, patternCount, deltas, deltaMatrix, u */
            REAL v = 0;
            if (kind == 1) {
                KW_GLOBAL_VAR REAL* partials1 = partials + POOL_SLOT(ptrOffsets[opIndexPtr + 2], partialsStride);
                KW_GLOBAL_VAR REAL* partials2 = partials + POOL_SLOT(ptrOffsets[opIndexPtr + 3], partialsStride);
                SUM_PARTIALS_PARTIALS_X_PTRS_GPU()
                SUM_PARTIALS_PARTIALS_X_BODY_GPU()
                v = sum1 * sum2;
            } else if (kind == 2) {
                KW_GLOBAL_VAR int*  states1   = states   + POOL_SLOT(ptrOffsets[opIndexPtr + 2], statesStride);
                KW_GLOBAL_VAR REAL* partials2 = partials + POOL_SLOT(ptrOffsets[opIndexPtr + 3], partialsStride);
                SUM_STATES_PARTIALS_X_BODY_GPU()
                v = sum1 * sum2;
            } else if (pattern < totalPatterns) {      /* the macro reads states[pattern] unguarded; no barriers */
                KW_GLOBAL_VAR int* states1 = states + POOL_SLOT(ptrOffsets[opIndexPtr + 2], statesStride);
                KW_GLOBAL_VAR int* states2 = states + POOL_SLOT(ptrOffsets[opIndexPtr + 3], statesStride);
                SUM_STATES_STATES_X_GPU(v)
            }
            if (pattern < totalPatterns) {
                if (mode == 1) v = v / scaleFactors[ptrOffsets[opIndexPtr + 7] + pattern];
                if (mode == 2 && v > tmax) tmax = v;
                partials3[u] = v;
            }
        }
        if (mode == 2) {                               /* uniform; only in calls launched with categoryStride 1 */
            KW_GLOBAL_VAR REAL* scaleOut = scaleFactors + ptrOffsets[opIndexPtr + 7];
            fsRedX[patIdx][state] = tmax;  KW_LOCAL_FENCE;
#ifdef IS_POWER_OF_TWO
            FIND_MAX_PARTIALS_STATE_POWER_OF_TWO_X_ROW_GPU(fsRedX[patIdx])   /* categories first, then states */
#else
            FIND_MAX_PARTIALS_STATE_X_ROW_GPU(fsRedX[patIdx])
#endif
            REAL patMax = fsRedX[patIdx][0];          /* not fmax: an OpenCL builtin and a CUDA math function */
            if (state == 0 && pattern < totalPatterns) { FUSED_WRITE_SCALE_FACTOR_GPU(patMax, pattern) }
            if (patMax == 0) patMax = 1.0;
            KW_GLOBAL_FENCE;                           /* after every fsRedX read; the factor to later read operations */
            for (int c = 0; c < matrixCount; c++) {    /* this work-item's own stores, re-read in program order */
                DETERMINE_INDICES_X_CATEGORY_GPU(c)
                if (pattern < totalPatterns) partials3[u] = partials3[u] / patMax;
            }
        }
    }
}
/* One tile of four states of one operation (record r) at pattern k, every category: the work of one work-item of
   kernelUpPartialsFusedLevels above 4 states. The sums are the base's, in its order (from zero, one FMA per child state),
   and a state child's factor is a matrix element or 1, so the results are the base's bit for bit. A work-item reads whole
   rows' tiles of the matrices, the work-items of a vector next to it the rest of the row, and the child's partials as
   vectors: nothing goes through local memory and an operation has no barrier. Returns the tile's largest value of a write
   operation, which stores its partials unscaled for fusedLevelScale */
#define FUSED_LEVEL_TILES (PADDED_STATE_COUNT / 4)     /* the work-items of an (operation, pattern) pair */
/* child states I ... I + 3 of OUT[0..3] += sum_i M[i][tile] X[i] */
#define FUSED_LEVEL_SUM4(OUT, M, X, I) \
    { REAL xs[4]; \
      FUSED_LEVEL_LOAD4(xs, (X) + (I)) \
      for (int j = 0; j < 4; j++) { \
          REAL row[4]; \
          FUSED_LEVEL_LOAD4(row, (M) + ((I) + j) * PADDED_STATE_COUNT) \
          for (int s = 0; s < 4; s++) FMA(row[s], xs[j], OUT[s]); } }

/* Reads, one after another with nothing waiting in between, an element of every 32-byte sector of this tile's rows of a matrix
   (in single precision two work-items share a sector): the misses overlap, and the sums then find the rows in the cache. For
   levels too narrow to fill the group, whose sums would otherwise wait for every few rows in turn */
#ifdef DOUBLE_PRECISION
#define FUSED_LEVEL_SHARE 1
#else
#define FUSED_LEVEL_SHARE 2
#endif
#if defined(CUDA) || defined(FW_TINYGPU_AMD)
#define FUSED_LEVEL_UNROLL _Pragma("unroll 32")
#else
#define FUSED_LEVEL_UNROLL
#endif
#define FUSED_LEVEL_WORD(P) (*(const KW_GLOBAL_VAR unsigned int*) (P))
#define FUSED_LEVEL_TOUCH(M) \
    FUSED_LEVEL_UNROLL \
    for (int i = 0; i < PADDED_STATE_COUNT / FUSED_LEVEL_SHARE; i++) \
        touched |= FUSED_LEVEL_WORD((M) + (FUSED_LEVEL_SHARE * i + tile % FUSED_LEVEL_SHARE) * PADDED_STATE_COUNT);

KW_DEVICE_FUNC REAL fusedLevelStep(KW_GLOBAL_VAR REAL* partials,
                                   const KW_GLOBAL_VAR int* states,
                                   const KW_GLOBAL_VAR REAL* matrices,
                                   const KW_GLOBAL_VAR REAL* scaleFactors,
                                   const KW_GLOBAL_VAR unsigned int* r,
                                   int k, int tile, int totalPatterns, int partialsStride, int statesStride, int categoryCount, int fusedFlags, int readAhead) {
    const unsigned int kind = FUSED_KIND(r[0]), mode = FUSED_MODE(r[0]);
    const POOL_OFFSET c1 = POOL_SLOT(r[2], (kind == 1) ? partialsStride : statesStride);
    const POOL_OFFSET c2 = POOL_SLOT(r[3], (kind == 3) ? statesStride : partialsStride);
    KW_GLOBAL_VAR REAL* out = partials + POOL_SLOT(r[4], partialsStride) + k * PADDED_STATE_COUNT + tile * 4;
    REAL max = 0;
    const REAL factor = (mode == 1) ? scaleFactors[r[7] + k] : (REAL) 1;
    const REAL oneOverFactor = (REAL) 1 / factor;
    const int factorFast = FUSED_LEVEL_FAST(factor);
    KW_NO_UNROLL
    for (int l = 0; l < categoryCount; l++) {
        const int category = (l * totalPatterns + k) * PADDED_STATE_COUNT;
        const KW_GLOBAL_VAR REAL* m1 = matrices + r[5] + l * PADDED_STATE_COUNT * PADDED_STATE_COUNT + tile * 4;
        const KW_GLOBAL_VAR REAL* m2 = matrices + r[6] + l * PADDED_STATE_COUNT * PADDED_STATE_COUNT + tile * 4;
        const KW_GLOBAL_VAR REAL* p1 = partials + c1 + category;   /* read for PP only */
        const KW_GLOBAL_VAR REAL* p2 = partials + c2 + category;   /* read for PP and SP */
        REAL v0[4], v1[4], v[4];
        for (int s = 0; s < 4; s++) { v0[s] = 0; v1[s] = 0; }
        unsigned int touched = 0;
        if (readAhead) {
            const int x = (tile * 4 * FUSED_LEVEL_SHARE) % PADDED_STATE_COUNT;   /* a sector of the children's partials */
            if (kind == 1) { FUSED_LEVEL_TOUCH(m1) touched |= FUSED_LEVEL_WORD(p1 + x); }
            if (kind != 3) { FUSED_LEVEL_TOUCH(m2) touched |= FUSED_LEVEL_WORD(p2 + x); }
        }
        if (touched == 1 && k < 0) v0[0] = 1;          /* never: it keeps the reads */
        if (kind == 1) {
            for (int i = 0; i < PADDED_STATE_COUNT; i += 4) {
                FUSED_LEVEL_SUM4(v0, m1, p1, i)
                FUSED_LEVEL_SUM4(v1, m2, p2, i)
            }
        } else {
            const int s1 = states[c1 + k];
            if (s1 < PADDED_STATE_COUNT) FUSED_LEVEL_LOAD4(v0, m1 + s1 * PADDED_STATE_COUNT)
            else                         { for (int s = 0; s < 4; s++) v0[s] = 1; }
            if (kind == 2) {
                for (int i = 0; i < PADDED_STATE_COUNT; i += 4) FUSED_LEVEL_SUM4(v1, m2, p2, i)
            } else {
                const int s2 = states[c2 + k];
                if (s2 < PADDED_STATE_COUNT) FUSED_LEVEL_LOAD4(v1, m2 + s2 * PADDED_STATE_COUNT)
                else                         { for (int s = 0; s < 4; s++) v1[s] = 1; }
            }
        }
        for (int s = 0; s < 4; s++) v[s] = v0[s] * v1[s];
        if (mode == 1) FUSED_LEVEL_DIVIDE4(v, factor, oneOverFactor, factorFast)
        for (int s = 0; s < 4; s++) {
            out[l * totalPatterns * PADDED_STATE_COUNT + s] = v[s];
            max = (v[s] > max) ? v[s] : max;
        }
    }
    return max;
}

/* Divides the tile a write operation's fusedLevelStep stored by the pattern's largest value */
KW_DEVICE_FUNC void fusedLevelScale(KW_GLOBAL_VAR REAL* partials,
                                    const KW_GLOBAL_VAR unsigned int* r,
                                    int k, int tile, int totalPatterns, int partialsStride, int categoryCount, int fusedFlags, REAL patMax) {
    KW_GLOBAL_VAR REAL* out = partials + POOL_SLOT(r[4], partialsStride) + k * PADDED_STATE_COUNT + tile * 4;
    const REAL oneOverMax = (REAL) 1 / patMax;
    const int maxFast = FUSED_LEVEL_FAST(patMax);
    KW_NO_UNROLL
    for (int l = 0; l < categoryCount; l++) {
        REAL v[4];
        for (int s = 0; s < 4; s++) v[s] = out[l * totalPatterns * PADDED_STATE_COUNT + s];
        FUSED_LEVEL_DIVIDE4(v, patMax, oneOverMax, maxFast)
        for (int s = 0; s < 4; s++) out[l * totalPatterns * PADDED_STATE_COUNT + s] = v[s];
    }
}

/* As the 4-state kernel, but an (operation, pattern) pair takes FUSED_LEVEL_TILES work-items, a tile each: the group works
   on groupSize / FUSED_LEVEL_TILES pairs at a time (groupSize is a multiple; FUSED_LEVEL_MAX_GROUP at most). When the call
   writes factors (FUSED_HAS_WRITES) each round of pairs finds its patterns' largest values through local memory, with
   three fences; otherwise the only barrier is the level's. */
#define FUSED_LEVEL_MAX_GROUP 512
KW_GLOBAL_KERNEL void kernelUpPartialsFusedLevels(KW_GLOBAL_VAR REAL* partials,
                                                  KW_GLOBAL_VAR int* KW_RESTRICT states,
                                                  KW_GLOBAL_VAR REAL* KW_RESTRICT matrices,
                                                  KW_GLOBAL_VAR REAL* scaleFactors,
                                                  const KW_GLOBAL_VAR unsigned int* KW_RESTRICT table,
                                                  int headRecords, int levelCount, int totalPatterns, int categoryCount,
                                                  int patternsPerGroup, int groupSize, int fusedFlags, int partialsStride, int statesStride) {
    KW_LOCAL_MEM REAL fsTileMax[FUSED_LEVEL_MAX_GROUP];
    const int firstPattern = KW_GROUP_ID_0 * patternsPerGroup;
    const int tile = KW_LOCAL_ID_0 % FUSED_LEVEL_TILES, slot = KW_LOCAL_ID_0 / FUSED_LEVEL_TILES;
    const int slots = groupSize / FUSED_LEVEL_TILES;
    for (int p = 0; p < levelCount; p++) {             /* uniform trip counts */
        const int first = table[p];
        const int items = ((int) table[p + 1] - first) * patternsPerGroup;
        const int readAhead = (items <= slots);
        for (int base = 0; base < items; base += slots) {
            const int w = base + slot;
            const int op = w / patternsPerGroup;
            const int k = firstPattern + (w - op * patternsPerGroup);
            const int active = (w < items && k < totalPatterns);
            const KW_GLOBAL_VAR unsigned int* r = table + (headRecords + first + op) * 8;   /* read when active */
            REAL tileMax = 0;
            if (active)
                tileMax = fusedLevelStep(partials, states, matrices, scaleFactors, r, k, tile, totalPatterns, partialsStride, statesStride,
                                         categoryCount, fusedFlags, readAhead);
            if (fusedFlags & FUSED_HAS_WRITES) {       /* uniform */
                fsTileMax[KW_LOCAL_ID_0] = tileMax;
                KW_LOCAL_FENCE;
                if (tile == 0) {
                    for (int t = 1; t < FUSED_LEVEL_TILES; t++)
                        tileMax = (fsTileMax[KW_LOCAL_ID_0 + t] > tileMax) ? fsTileMax[KW_LOCAL_ID_0 + t] : tileMax;
                    if (active && FUSED_MODE(r[0]) == 2) {
                        KW_GLOBAL_VAR REAL* cumulativeScaling = scaleFactors;   /* not used: the call has none */
                        KW_GLOBAL_VAR REAL* scaleOut = scaleFactors + r[7];
                        FUSED_WRITE_SCALE_FACTOR_GPU(tileMax, k)
                    }
                    fsTileMax[KW_LOCAL_ID_0] = (tileMax == 0) ? (REAL) 1 : tileMax;
                }
                KW_LOCAL_FENCE;
                if (active && FUSED_MODE(r[0]) == 2)
                    fusedLevelScale(partials, r, k, tile, totalPatterns, partialsStride, categoryCount, fusedFlags,
                                    fsTileMax[slot * FUSED_LEVEL_TILES]);
                KW_LOCAL_FENCE;                        /* the next round rewrites fsTileMax */
            }
        }
        KW_GLOBAL_FENCE;                               /* this level's outputs to the group's next levels */
    }
}
/* As fusedPreStep's two halves, a tile of four states each: fusedPreProduct the parent's partials times the sibling's sums,
   which go to the pair's row of local memory, fusedPreSum the sums over that row with self's matrix, which the record has
   transposed (as kernelPartials{Partials,States}Growing have it). The base's sums, in its order (from zero, one FMA per
   state) */
KW_DEVICE_FUNC void fusedPreProduct(KW_GLOBAL_VAR REAL* partials,
                                    const KW_GLOBAL_VAR int* states,
                                    const KW_GLOBAL_VAR REAL* matrices,
                                    const KW_GLOBAL_VAR REAL* scaleFactors,
                                    const KW_GLOBAL_VAR unsigned int* r,
                                    KW_LOCAL_VAR REAL* row,
                                    int k, int l, int tile, int totalPatterns, int partialsStride, int statesStride, int readAhead) {
    const unsigned int kind = FUSED_KIND(r[0]);
    const REAL scale = FUSED_MODE(r[0]) == 1 ? ((REAL)1 / scaleFactors[r[7] + k]) : (REAL)1;
    const int category = (l * totalPatterns + k) * PADDED_STATE_COUNT;
    const KW_GLOBAL_VAR REAL* m1 = matrices + r[5] + l * PADDED_STATE_COUNT * PADDED_STATE_COUNT + tile * 4;
    const KW_GLOBAL_VAR REAL* m2 = matrices + r[6] + l * PADDED_STATE_COUNT * PADDED_STATE_COUNT + tile * 4;
    const KW_GLOBAL_VAR REAL* parent = partials + POOL_SLOT(r[2], partialsStride) + category + tile * 4;
    const KW_GLOBAL_VAR REAL* p2 = partials + POOL_SLOT(r[3], partialsStride) + category;   /* read for partials only */
    REAL sibling[4], above[4];
    unsigned int touched = 0;
    if (readAhead) {
        FUSED_LEVEL_TOUCH(m1)
        if (kind == 1) {
            FUSED_LEVEL_TOUCH(m2)
            touched |= FUSED_LEVEL_WORD(p2 + (tile * 4 * FUSED_LEVEL_SHARE) % PADDED_STATE_COUNT);
        }
    }
    for (int s = 0; s < 4; s++) sibling[s] = 0;
    if (touched == 1 && k < 0) sibling[0] = 1;         /* never: it keeps the reads */
    if (kind == 1) {
        for (int i = 0; i < PADDED_STATE_COUNT; i += 4) FUSED_LEVEL_SUM4(sibling, m2, p2, i)
    } else {
        const int s2 = states[POOL_SLOT(r[3], statesStride) + k];
        if (s2 < PADDED_STATE_COUNT) FUSED_LEVEL_LOAD4(sibling, m2 + s2 * PADDED_STATE_COUNT)
        else                         { for (int s = 0; s < 4; s++) sibling[s] = 1; }
    }
    FUSED_LEVEL_LOAD4(above, parent)
    for (int s = 0; s < 4; s++) row[tile * 4 + s] = above[s] * scale * sibling[s];
}

KW_DEVICE_FUNC void fusedPreSum(KW_GLOBAL_VAR REAL* partials,
                                const KW_GLOBAL_VAR REAL* matrices,
                                const KW_GLOBAL_VAR unsigned int* r,
                                KW_LOCAL_VAR REAL* row,
                                int k, int l, int tile, int totalPatterns, int partialsStride) {
    const KW_GLOBAL_VAR REAL* m1 = matrices + r[5] + l * PADDED_STATE_COUNT * PADDED_STATE_COUNT + tile * 4;
    KW_GLOBAL_VAR REAL* out = partials + POOL_SLOT(r[4], partialsStride) + (l * totalPatterns + k) * PADDED_STATE_COUNT + tile * 4;
    REAL v[4];
    for (int s = 0; s < 4; s++) v[s] = 0;
    for (int i = 0; i < PADDED_STATE_COUNT; i += 4) {
        REAL product[4];
        for (int j = 0; j < 4; j++) product[j] = row[i + j];
        for (int j = 0; j < 4; j++) {
            REAL rowOf[4];
            FUSED_LEVEL_LOAD4(rowOf, m1 + (i + j) * PADDED_STATE_COUNT)
            for (int s = 0; s < 4; s++) FMA(rowOf[s], product[j], v[s]);
        }
    }
    for (int s = 0; s < 4; s++) out[s] = v[s];
}

#define FUSED_PRE_MAX_GROUP 256
/* The levels, rounds and pairs of kernelUpPartialsFusedLevels above 4 states, a fence per category of a round: the rows of
   local memory are double-buffered, so a step rewrites rows only after the fence of the step before it, which follows
   every read of them */
KW_GLOBAL_KERNEL void kernelPrePartialsFusedLevels(KW_GLOBAL_VAR REAL* partials,
                                                   KW_GLOBAL_VAR int* KW_RESTRICT states,
                                                   KW_GLOBAL_VAR REAL* KW_RESTRICT matrices,
                                                   KW_GLOBAL_VAR REAL* KW_RESTRICT scaleFactors,
                                                   const KW_GLOBAL_VAR unsigned int* KW_RESTRICT table,
                                                   int headRecords, int levelCount, int totalPatterns, int categoryCount,
                                                   int patternsPerGroup, int groupSize, int partialsStride, int statesStride) {
    KW_LOCAL_MEM REAL fsProduct[FUSED_PRE_MAX_GROUP * 4];
    const int firstPattern = KW_GROUP_ID_0 * patternsPerGroup;
    const int tile = KW_LOCAL_ID_0 % FUSED_LEVEL_TILES, slot = KW_LOCAL_ID_0 / FUSED_LEVEL_TILES;
    const int slots = groupSize / FUSED_LEVEL_TILES;
    for (int p = 0; p < levelCount; p++) {             /* uniform trip counts */
        const int first = table[p];
        const int items = ((int) table[p + 1] - first) * patternsPerGroup;
        const int readAhead = (items <= slots);
        for (int base = 0; base < items; base += slots) {
            const int w = base + slot;
            const int op = w / patternsPerGroup;
            const int k = firstPattern + (w - op * patternsPerGroup);
            const int active = (w < items && k < totalPatterns);
            const KW_GLOBAL_VAR unsigned int* r = table + (headRecords + first + op) * 8;   /* read when active */
            KW_NO_UNROLL
            for (int l = 0; l < categoryCount; l++) {
                KW_LOCAL_VAR REAL* row = fsProduct + slot * PADDED_STATE_COUNT;
                if (active)
                    fusedPreProduct(partials, states, matrices, scaleFactors, r, row, k, l, tile, totalPatterns, partialsStride, statesStride, readAhead);
                KW_LOCAL_FENCE;
                if (active)
                    fusedPreSum(partials, matrices, r, row, k, l, tile, totalPatterns, partialsStride);
                KW_LOCAL_FENCE;
            }
        }
        KW_GLOBAL_FENCE;                               /* this level's outputs to the group's next levels */
    }
}

/* A tile of four states of a branch's numerators and denominators at pattern k: the sums of the partials above with the
   derivative matrix, in the base's order (from zero, one FMA per state). A known state below needs one state's sum only, and
   the other tiles have nothing to add */
KW_DEVICE_FUNC void fusedEdgeTile(const KW_GLOBAL_VAR REAL* partials,
                                  const KW_GLOBAL_VAR int* states,
                                  const KW_GLOBAL_VAR REAL* matrices,
                                  const KW_GLOBAL_VAR REAL* weights,
                                  const KW_GLOBAL_VAR unsigned int* r,
                                  KW_PRIVATE_VAR REAL* numerator, KW_PRIVATE_VAR REAL* denominator,
                                  int k, int tile, int totalPatterns, int partialsStride, int statesStride, int categoryCount) {
    const int isStates = (r[0] == 2);
    const POOL_OFFSET belowOffset = POOL_SLOT(r[1], isStates ? statesStride : partialsStride);
    int only = -1;                                     /* the known state's place in the tile */
    REAL below[4];
    if (isStates) {
        const int state = states[belowOffset + k];
        if (state < PADDED_STATE_COUNT) {
            if (state / 4 != tile) return;
            only = state - tile * 4;
        }
        for (int s = 0; s < 4; s++) below[s] = (state >= PADDED_STATE_COUNT || state == tile * 4 + s) ? (REAL) 1 : (REAL) 0;
    }
    KW_NO_UNROLL
    for (int l = 0; l < categoryCount; l++) {
        const int category = (l * totalPatterns + k) * PADDED_STATE_COUNT;
        const KW_GLOBAL_VAR REAL* d = matrices + r[3] + l * PADDED_STATE_COUNT * PADDED_STATE_COUNT + tile * 4;
        const KW_GLOBAL_VAR REAL* above = partials + POOL_SLOT(r[2], partialsStride) + category;
        const REAL weight = weights[l];
        REAL own[4], q[4];
        if (!isStates) FUSED_LEVEL_LOAD4(below, partials + belowOffset + category + tile * 4)
        FUSED_LEVEL_LOAD4(own, above + tile * 4)
        for (int s = 0; s < 4; s++) q[s] = 0;
        if (only >= 0) {
            REAL sum = 0;
            for (int i = 0; i < PADDED_STATE_COUNT; i += 4) {
                REAL xs[4];
                FUSED_LEVEL_LOAD4(xs, above + i)
                for (int j = 0; j < 4; j++) FMA(d[(i + j) * PADDED_STATE_COUNT + only], xs[j], sum);
            }
            for (int s = 0; s < 4; s++) if (s == only) q[s] = sum;
        } else {
            for (int i = 0; i < PADDED_STATE_COUNT; i += 4) FUSED_LEVEL_SUM4(q, d, above, i)
        }
        for (int s = 0; s < 4; s++) {
            FMA(below[s], own[s] * weight, denominator[s]);
            FMA(below[s], q[s] * weight, numerator[s]);
        }
    }
}

#define FUSED_EDGE_MAX_GROUP 256
#ifdef IS_POWER_OF_TWO
#define FUSED_EDGE_HALF (PADDED_STATE_COUNT / 2)
#else
#define FUSED_EDGE_HALF (SMALLEST_POWER_OF_TWO / 2)
#endif
/* Block (groupSize), grid (ceil(edgeCount / the group's branches)): a group computes patternsPerEdge patterns at a time of each
   of groupSize / FUSED_LEVEL_TILES / patternsPerEdge branches (one, unless patternsPerEdge is the pattern count), the sums
   over the states and then over the patterns through local memory, in the base's order: a pattern adds to the sum of its
   place in a block of MULTI_NODE_SUM_BLOCK_SIZE patterns */
KW_GLOBAL_KERNEL void kernelEdgeDerivativesFused(KW_GLOBAL_VAR REAL* KW_RESTRICT partials,
                                                 KW_GLOBAL_VAR int* KW_RESTRICT states,
                                                 KW_GLOBAL_VAR REAL* KW_RESTRICT matrices,
                                                 const KW_GLOBAL_VAR unsigned int* KW_RESTRICT table,
                                                 KW_GLOBAL_VAR REAL* KW_RESTRICT weights,
                                                 KW_GLOBAL_VAR REAL* KW_RESTRICT patternWeights,
                                                 KW_GLOBAL_VAR REAL* KW_RESTRICT out,
                                                 int totalPatterns, int categoryCount, int groupSize, int patternsPerEdge,
                                                 int edgeCount, int squaredOffset, int edgeFlags, int partialsStride, int statesStride) {
    KW_LOCAL_MEM REAL fsNumerator[FUSED_EDGE_MAX_GROUP * 4], fsDenominator[FUSED_EDGE_MAX_GROUP * 4];
    KW_LOCAL_MEM REAL fsSum[MULTI_NODE_SUM_BLOCK_SIZE], fsSquared[MULTI_NODE_SUM_BLOCK_SIZE];
    const int tile = KW_LOCAL_ID_0 % FUSED_LEVEL_TILES;
    const int itemsPerEdge = patternsPerEdge * FUSED_LEVEL_TILES;
    const int place = KW_LOCAL_ID_0 / itemsPerEdge;                 /* the branch's place in the group */
    const int item = KW_LOCAL_ID_0 - place * itemsPerEdge;          /* and the work-item's among the branch's */
    const int edge = KW_GROUP_ID_0 * (groupSize / itemsPerEdge) + place;
    const KW_GLOBAL_VAR unsigned int* r = table + edge * 4;         /* read when the branch is one */
    const int width = (totalPatterns < MULTI_NODE_SUM_BLOCK_SIZE) ? totalPatterns : MULTI_NODE_SUM_BLOCK_SIZE;
    KW_LOCAL_VAR REAL* rowN = fsNumerator + KW_LOCAL_ID_0 * 4;
    KW_LOCAL_VAR REAL* rowD = fsDenominator + KW_LOCAL_ID_0 * 4;
    KW_LOCAL_VAR REAL* sums = fsSum + place * width;
    KW_LOCAL_VAR REAL* squares = fsSquared + place * width;
    for (int i = item; i < width; i += itemsPerEdge) sums[i] = squares[i] = 0;
    for (int base = 0; base < totalPatterns; base += patternsPerEdge) {   /* uniform trip count */
        const int k = base + item / FUSED_LEVEL_TILES;
        const int active = (edge < edgeCount && k < totalPatterns);
        REAL numerator[4], denominator[4];
        for (int s = 0; s < 4; s++) numerator[s] = denominator[s] = 0;
        if (active)
            fusedEdgeTile(partials, states, matrices, weights, r, numerator, denominator, k, tile, totalPatterns, partialsStride, statesStride, categoryCount);
        for (int s = 0; s < 4; s++) { rowN[s] = numerator[s]; rowD[s] = denominator[s]; }
        KW_LOCAL_FENCE;
        for (int apart = FUSED_EDGE_HALF; apart >= 4; apart >>= 1) {
            if (tile * 4 < apart && tile * 4 + apart < PADDED_STATE_COUNT)
                for (int s = 0; s < 4; s++) {
                    numerator[s] += rowN[apart + s];    rowN[s] = numerator[s];
                    denominator[s] += rowD[apart + s];  rowD[s] = denominator[s];
                }
            KW_LOCAL_FENCE;
        }
        if (tile == 0 && active) {
            const REAL n = (numerator[0] + numerator[2]) + (numerator[1] + numerator[3]);
            const REAL m = (denominator[0] + denominator[2]) + (denominator[1] + denominator[3]);
            const REAL ratio = FUSED_EDGE_RATIO(n, m);
            const int at = k % MULTI_NODE_SUM_BLOCK_SIZE;
            REAL sum = sums[at], squared = squares[at];
            FMA(ratio, patternWeights[k], sum);
            FMA(ratio * ratio, patternWeights[k], squared);
            sums[at] = sum;
            squares[at] = squared;
        }
        KW_LOCAL_FENCE;                                /* the next round, or the sums, read what this one wrote */
    }
    for (int s = MULTI_NODE_SUM_BLOCK_SIZE / 2; s > 0; s >>= 1)
        if (s < width) {                               /* uniform; beyond width the base adds zeros */
            for (int i = item; i < s && i + s < width; i += itemsPerEdge) { sums[i] += sums[i + s]; squares[i] += squares[i + s]; }
            KW_LOCAL_FENCE;
        }
    if (item == 0 && edge < edgeCount) {
        if (edgeFlags & FUSED_EDGE_SUM)     out[edge] = sums[0];
        if (edgeFlags & FUSED_EDGE_SQUARED) out[squaredOffset + edge] = squares[0];
    }
}
#endif

#endif /* FW_OPENCL_CPU */
