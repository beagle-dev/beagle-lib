/*
 *  kernelsSpectralFused.cu
 *  BEAGLE
 *
 * Copyright 2026 Phylogenetic Likelihood Working Group
 *
 * This file is part of BEAGLE.
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 *
 * TEST: a spectral call's operations in one launch, by level (BeagleGPUSpectralImpl with BEAGLE_FLAG_PARALLELOPS_FUSED; more
 * than 4 states), after kernelsSpectralIfDef.cu in a module. A work-group owns perGroup patterns, with all their categories,
 * and walks the levels, so groups never wait for each other. It computes PATTERN_BLOCK_SIZE (operation, category, pattern)
 * triples at a time, one per row of threads as the level kernels' patterns, and closes each level with a fence, after which
 * the group's later operations read what it wrote. Every operation of the call has the same eigen decomposition, so the rows
 * share the peeled matrix blocks as in those kernels, and each value is computed by the same steps in the same order.
 *
 * The table: the record of each level's first operation and the end (levelCount + 1 words, padded to whole records), then
 * SPECTRAL_FUSED_WORDS words per operation: child 1's and child 2's slots (partials, or states), the destination's,
 * distances 1 and 2, flags, the scale buffer's offset, the states pool's stride. (No more arguments than these: on AMD in
 * double precision the kernels use every scalar register.)
 */

#ifndef KW_GLOBAL_FENCE
#if defined(FW_OPENCL) && !defined(FW_TINYGPU_AMD)
#define KW_GLOBAL_FENCE barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE)
#else
#define KW_GLOBAL_FENCE KW_LOCAL_FENCE        /* __syncthreads(): orders global and shared within the block */
#endif
#endif

#define SPECTRAL_FUSED_WORDS 8

/* the triple of this row: rec, flags, y (its offset in a partials buffer) and valid; a row past the level's triples is idle */
#define SPECTRAL_FUSED_TRIPLE_GPU() \
    const int triple = base + patIdx; \
    const bool valid = triple < triples; \
    const int op     = valid ? triple / (patterns * categoryCount) : 0; \
    const int rest   = valid ? triple - op * patterns * categoryCount : 0; \
    const int matrix = rest / patterns; \
    const int pattern = firstPattern + (rest - matrix * patterns); \
    KW_GLOBAL_VAR const unsigned int* rec = table + (first + op) * SPECTRAL_FUSED_WORDS; \
    const unsigned int flags = rec[5]; \
    const int y = (matrix * totalPatterns + pattern) * PADDED_STATE_COUNT;

/* e^x - 1. For AMD in double precision with the rounding error of e^x: with expm1's constants the kernels spill scalar registers */
#if defined(FW_TINYGPU_AMD) && defined(DOUBLE_PRECISION)
#define SPECTRAL_FUSED_EXPM1(X) (exp(X) - 1)
/* Evaluated here: comgr moves half of the exponentials to their use, past the first sums, and then spills vector registers */
#define SPECTRAL_FUSED_EVALUATE(X) __asm__ volatile("" : "+v"(X));
#else
#define SPECTRAL_FUSED_EXPM1(X) expm1(X)
#define SPECTRAL_FUSED_EVALUATE(X)
#endif

/* e^{Dt} - I of this thread's eigenstate for the two branches (SPECTRAL_EXP_TERMS_GPU), which have one eigen decomposition */
#define SPECTRAL_FUSED_EXP_TERMS_GPU() \
    const int pos  = (int) eigenValues[2 * PADDED_STATE_COUNT + state]; \
    const int from = (pos < 0) ? state - 1 : state; \
    const int nb   = state + pos; \
    REAL ds1, cs1, ds2, cs2; \
    { \
        const REAL t   = distOrigin[rec[3] + matrix]; \
        const REAL em1 = SPECTRAL_FUSED_EXPM1(eigenValues[from] * t); \
        REAL cv, sv; \
        SPECTRAL_SINCOS((REAL) 0.5 * eigenValues[PADDED_STATE_COUNT + from] * t, sv, cv); \
        const REAL es  = (REAL) 2 * sv * (em1 + (REAL) 1); \
        ds1 = em1 - es * sv; cs1 = (REAL) pos * es * cv; \
    } \
    { \
        const REAL t   = distOrigin[rec[4] + matrix]; \
        const REAL em1 = SPECTRAL_FUSED_EXPM1(eigenValues[from] * t); \
        REAL cv, sv; \
        SPECTRAL_SINCOS((REAL) 0.5 * eigenValues[PADDED_STATE_COUNT + from] * t, sv, cv); \
        const REAL es  = (REAL) 2 * sv * (em1 + (REAL) 1); \
        ds2 = em1 - es * sv; cs2 = (REAL) pos * es * cv; \
    }

/* the eigen basis of a tip state (SPECTRAL_TO_EIGEN_STATES_GPU), and this row's element of its partials, which the product adds */
#define SPECTRAL_FUSED_STATES_GPU(MATRIX, OFFSET, Q, X) \
    { \
        const int s = statesOrigin[(OFFSET) + pattern]; \
        if (s < PADDED_STATE_COUNT) { \
            Q = MATRIX[s * PADDED_STATE_COUNT + state]; \
            X = (s == state) ? (REAL)1 : (REAL)0; \
        } else { \
            X = (REAL)1; \
            for (int j = 0; j < PADDED_STATE_COUNT; j++) \
                Q += MATRIX[j * PADDED_STATE_COUNT + state]; \
        } \
    }

/* Post-order and top pre-order operations: the product of two branches' products. Child 2 goes forward (a post-order child, or
 * the sibling); child 1 forward (post-order), or backward (the parent's partials), or as it is (TOP at the root). */
KW_GLOBAL_KERNEL void kernelSpectralProductLevels(
        KW_GLOBAL_VAR REAL* KW_RESTRICT partialsOrigin,
        KW_GLOBAL_VAR int*  KW_RESTRICT statesOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT toEigen1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT fromEigen1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT toEigen2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT fromEigen2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT eigenValues,
        KW_GLOBAL_VAR REAL* KW_RESTRICT distOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT scaleOrigin,
        KW_GLOBAL_VAR unsigned int* KW_RESTRICT table,
        int levelCount,
        int totalPatterns,
        int categoryCount,
        int perGroup,
        int partialsStride) {
    const int state  = KW_LOCAL_ID_0;
    const int patIdx = KW_LOCAL_ID_1;
    const int firstPattern = KW_GROUP_ID_0 * perGroup;
    const int patterns = (totalPatterns - firstPattern < perGroup ? totalPatterns - firstPattern : perGroup);
    KW_LOCAL_MEM REAL sBuf1[BLOCK_PEELING_SIZE][PADDED_STATE_COUNT];
    KW_LOCAL_MEM REAL sBuf2[BLOCK_PEELING_SIZE][PADDED_STATE_COUNT];
    KW_LOCAL_MEM REAL sP1[PATTERN_BLOCK_SIZE][PADDED_STATE_COUNT];
    KW_LOCAL_MEM REAL sQ1[PATTERN_BLOCK_SIZE][PADDED_STATE_COUNT];
    KW_LOCAL_MEM REAL sQ2[PATTERN_BLOCK_SIZE][PADDED_STATE_COUNT];

    KW_NO_UNROLL
    for (int level = 0; level < levelCount; level++) {
        const int first   = (int) table[level];
        const int triples = ((int) table[level + 1] - first) * patterns * categoryCount;
        KW_NO_UNROLL
        for (int base = 0; base < triples; base += PATTERN_BLOCK_SIZE) {
            SPECTRAL_FUSED_TRIPLE_GPU()
            const bool states1 = (flags & SPECTRAL_LEVEL_CHILD1_STATES) != 0u;
            const bool states2 = (flags & SPECTRAL_LEVEL_CHILD2_STATES) != 0u;
            const bool root    = (flags & SPECTRAL_FUSED_ROOT) != 0u;
            SPECTRAL_FUSED_EXP_TERMS_GPU()
            SPECTRAL_FUSED_EVALUATE(ds1) SPECTRAL_FUSED_EVALUATE(cs1) SPECTRAL_FUSED_EVALUATE(ds2) SPECTRAL_FUSED_EVALUATE(cs2)
            REAL x1 = (REAL)0, x2 = (REAL)0;   /* the children's partials for this state, which the products add; x1 a root operation's factor */
            if (valid && !states1) x1 = partialsOrigin[POOL_SLOT(rec[0], partialsStride) + y + state];
            if (valid && !states2) x2 = partialsOrigin[POOL_SLOT(rec[1], partialsStride) + y + state];
            sP1[patIdx][state] = x1;
            sQ2[patIdx][state] = x2;
            REAL q1 = (REAL)0, q2 = (REAL)0;
            KW_NO_UNROLL
            for (int i = 0; i < PADDED_STATE_COUNT; i += BLOCK_PEELING_SIZE) {
                if (patIdx < BLOCK_PEELING_SIZE) {
                    sBuf1[patIdx][state] = toEigen1[(i + patIdx) * PADDED_STATE_COUNT + state];
                    sBuf2[patIdx][state] = toEigen2[(i + patIdx) * PADDED_STATE_COUNT + state];
                }
                KW_LOCAL_FENCE;
                if (valid) {
                    KW_NO_UNROLL
                    for (int j = 0; j < BLOCK_PEELING_SIZE; j++) {
                        SPECTRAL_FMA(sBuf1[j][state], sP1[patIdx][i + j], q1);
                        SPECTRAL_FMA(sBuf2[j][state], sQ2[patIdx][i + j], q2);
                    }
                }
                KW_LOCAL_FENCE;
            }
            if (valid && states1) SPECTRAL_FUSED_STATES_GPU(toEigen1, POOL_SLOT(rec[0], rec[7]), q1, x1)
            if (valid && states2) SPECTRAL_FUSED_STATES_GPU(toEigen2, POOL_SLOT(rec[1], rec[7]), q2, x2)
            sQ1[patIdx][state] = q1;
            sQ2[patIdx][state] = q2;
            KW_LOCAL_FENCE;
            {
                REAL y_loc1;
                if (flags & SPECTRAL_FUSED_BACKWARD)
                    y_loc1 = ds1 * sQ1[patIdx][state] + ((REAL) -1) * cs1 * sQ1[patIdx][nb];
                else
                    y_loc1 = ds1 * sQ1[patIdx][state] + ((REAL) 1) * cs1 * sQ1[patIdx][nb];
                const REAL y_loc2 = ds2 * sQ2[patIdx][state] + ((REAL) 1) * cs2 * sQ2[patIdx][nb];
                KW_LOCAL_FENCE;
                sQ1[patIdx][state] = y_loc1;
                sQ2[patIdx][state] = y_loc2;
            }
            KW_LOCAL_FENCE;
            REAL sum1 = (REAL)0, sum2 = (REAL)0;
            KW_NO_UNROLL
            for (int i = 0; i < PADDED_STATE_COUNT; i += BLOCK_PEELING_SIZE) {
                if (patIdx < BLOCK_PEELING_SIZE) {
                    sBuf1[patIdx][state] = fromEigen1[(i + patIdx) * PADDED_STATE_COUNT + state];
                    sBuf2[patIdx][state] = fromEigen2[(i + patIdx) * PADDED_STATE_COUNT + state];
                }
                KW_LOCAL_FENCE;
                if (valid) {
                    KW_NO_UNROLL
                    for (int j = 0; j < BLOCK_PEELING_SIZE; j++) {
                        SPECTRAL_FMA(sBuf1[j][state], sQ1[patIdx][i + j], sum1);
                        SPECTRAL_FMA(sBuf2[j][state], sQ2[patIdx][i + j], sum2);
                    }
                }
                KW_LOCAL_FENCE;
            }
            if (valid) {
                REAL value;
                if (root)
                    value = (sum2 + x2) * x1;
                else
                    value = (sum1 + x1) * (sum2 + x2);
                if (flags & SPECTRAL_LEVEL_FIXED_SCALE)
                    value *= ((REAL)1 / scaleOrigin[rec[6] + pattern]);
                partialsOrigin[POOL_SLOT(rec[2], partialsStride) + y + state] = value;
            }
        }
        KW_GLOBAL_FENCE;                               /* this level's outputs to the group's next levels */
    }
}

/* Bottom pre-order operations: branch 1's matrix transposed, times (the parent's partials times the sibling's product) */
KW_GLOBAL_KERNEL void kernelSpectralBottomLevels(
        KW_GLOBAL_VAR REAL* KW_RESTRICT partialsOrigin,
        KW_GLOBAL_VAR int*  KW_RESTRICT statesOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evecT,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievcT,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievc,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evec,
        KW_GLOBAL_VAR REAL* KW_RESTRICT eigenValues,
        KW_GLOBAL_VAR REAL* KW_RESTRICT distOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT scaleOrigin,
        KW_GLOBAL_VAR unsigned int* KW_RESTRICT table,
        int levelCount,
        int totalPatterns,
        int categoryCount,
        int perGroup,
        int partialsStride) {
    const int state  = KW_LOCAL_ID_0;
    const int patIdx = KW_LOCAL_ID_1;
    const int firstPattern = KW_GROUP_ID_0 * perGroup;
    const int patterns = (totalPatterns - firstPattern < perGroup ? totalPatterns - firstPattern : perGroup);
    KW_LOCAL_MEM REAL sBuf[BLOCK_PEELING_SIZE][PADDED_STATE_COUNT];
    KW_LOCAL_MEM REAL sQ[PATTERN_BLOCK_SIZE][PADDED_STATE_COUNT];

    KW_NO_UNROLL
    for (int level = 0; level < levelCount; level++) {
        const int first   = (int) table[level];
        const int triples = ((int) table[level + 1] - first) * patterns * categoryCount;
        KW_NO_UNROLL
        for (int base = 0; base < triples; base += PATTERN_BLOCK_SIZE) {
            SPECTRAL_FUSED_TRIPLE_GPU()
            const bool states2 = (flags & SPECTRAL_LEVEL_CHILD2_STATES) != 0u;
            SPECTRAL_FUSED_EXP_TERMS_GPU()
            const REAL p1 = valid ? partialsOrigin[POOL_SLOT(rec[0], partialsStride) + y + state] : (REAL)0;
            REAL x = (REAL)0;                          /* what a product adds: the sibling's partials */
            if (valid && !states2) x = partialsOrigin[POOL_SLOT(rec[1], partialsStride) + y + state];
            sQ[patIdx][state] = x;

            /* four peeled products: the sibling to and from the eigen basis (forward), then branch 1 (backward) */
            KW_NO_UNROLL
            for (int step = 0; step < 4; step++) {
                KW_GLOBAL_VAR REAL* A = (step == 0) ? ievc : (step == 1) ? evec : (step == 2) ? evecT : ievcT;
                REAL q = (REAL)0;
                KW_NO_UNROLL
                for (int i = 0; i < PADDED_STATE_COUNT; i += BLOCK_PEELING_SIZE) {
                    if (patIdx < BLOCK_PEELING_SIZE)
                        sBuf[patIdx][state] = A[(i + patIdx) * PADDED_STATE_COUNT + state];
                    KW_LOCAL_FENCE;
                    if (valid) {
                        KW_NO_UNROLL
                        for (int j = 0; j < BLOCK_PEELING_SIZE; j++)
                            SPECTRAL_FMA(sBuf[j][state], sQ[patIdx][i + j], q);
                    }
                    KW_LOCAL_FENCE;
                }
                if (step == 0 && valid && states2) SPECTRAL_FUSED_STATES_GPU(ievc, POOL_SLOT(rec[1], rec[7]), q, x)
                if (step == 1) {
                    q = (q + x) * p1;                  /* p_par o P_2 x_sib */
                    x = q;                             /* ... and then that product */
                }
                if (step == 3)
                    q += x;
                sQ[patIdx][state] = q;
                KW_LOCAL_FENCE;
                if (step == 0 || step == 2) {          /* e^{Dt}, transposed on branch 1 */
                    REAL y_loc;
                    if (step == 2)
                        y_loc = ds1 * sQ[patIdx][state] + ((REAL) -1) * cs1 * sQ[patIdx][nb];
                    else
                        y_loc = ds2 * sQ[patIdx][state] + ((REAL) 1) * cs2 * sQ[patIdx][nb];
                    KW_LOCAL_FENCE;
                    sQ[patIdx][state] = y_loc;
                    KW_LOCAL_FENCE;
                }
            }
            if (valid) {
                REAL value = sQ[patIdx][state];
                if (flags & SPECTRAL_LEVEL_FIXED_SCALE)
                    value *= ((REAL)1 / scaleOrigin[rec[6] + pattern]);
                partialsOrigin[POOL_SLOT(rec[2], partialsStride) + y + state] = value;
            }
            KW_LOCAL_FENCE;                            /* before the next triples' loads overwrite sQ */
        }
        KW_GLOBAL_FENCE;                               /* this level's outputs to the group's next levels */
    }
}
