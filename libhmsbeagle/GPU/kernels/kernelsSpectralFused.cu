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
 * The table: the first operation of each level and their number (levelCount + 1 words, in headRecords records), then
 * SPECTRAL_FUSED_WORDS words per operation: child 1's and child 2's offsets (partials, or states), the destination's,
 * distances 1 and 2, flags, the scale buffer's offset.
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
    KW_GLOBAL_VAR const unsigned int* rec = table + (headRecords + first + op) * SPECTRAL_FUSED_WORDS; \
    const unsigned int flags = rec[5]; \
    const int y = (matrix * totalPatterns + pattern) * PADDED_STATE_COUNT;

/* e^{Dt} of this thread's eigenstate for child N (SPECTRAL_EXP_TERMS_GPU) */
#define SPECTRAL_FUSED_EXP_TERMS_GPU(N, DISTANCE) \
    REAL ds##N, cs##N; \
    { \
        const int  pos   = (int) eigenValues[2 * PADDED_STATE_COUNT + state]; \
        const int  from  = (pos < 0) ? state - 1 : state; \
        const REAL t     = distOrigin[(DISTANCE) + matrix]; \
        const REAL e     = exp(eigenValues[from] * t); \
        REAL cv, sv; \
        SPECTRAL_SINCOS(eigenValues[PADDED_STATE_COUNT + from] * t, sv, cv); \
        ds##N = e * cv; \
        cs##N = (REAL) pos * e * sv; \
    } \
    const int nb##N = state + (int) eigenValues[2 * PADDED_STATE_COUNT + state];

/* the eigen basis of a tip state (SPECTRAL_TO_EIGEN_STATES_GPU) */
#define SPECTRAL_FUSED_STATES_GPU(MATRIX, OFFSET, Q) \
    { \
        const int s = statesOrigin[(OFFSET) + pattern]; \
        if (s < PADDED_STATE_COUNT) { \
            Q = MATRIX[s * PADDED_STATE_COUNT + state]; \
        } else { \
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
        int headRecords,
        int levelCount,
        int totalPatterns,
        int categoryCount,
        int perGroup) {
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
            SPECTRAL_FUSED_EXP_TERMS_GPU(1, rec[3])
            SPECTRAL_FUSED_EXP_TERMS_GPU(2, rec[4])
            REAL p1 = (REAL)0;   /* the partials of child 1 for this state, kept for a root operation */
            if (valid && !states1) p1 = partialsOrigin[rec[0] + y + state];
            sP1[patIdx][state] = p1;
            sQ2[patIdx][state] = (valid && !states2) ? partialsOrigin[rec[1] + y + state] : (REAL)0;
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
            if (valid && states1) SPECTRAL_FUSED_STATES_GPU(toEigen1, rec[0], q1)
            if (valid && states2) SPECTRAL_FUSED_STATES_GPU(toEigen2, rec[1], q2)
            sQ1[patIdx][state] = q1;
            sQ2[patIdx][state] = q2;
            KW_LOCAL_FENCE;
            {
                REAL y_loc1;
                if (flags & SPECTRAL_FUSED_BACKWARD)
                    y_loc1 = ds1 * sQ1[patIdx][state] + ((REAL) -1) * cs1 * sQ1[patIdx][nb1];
                else
                    y_loc1 = ds1 * sQ1[patIdx][state] + ((REAL) 1) * cs1 * sQ1[patIdx][nb1];
                const REAL y_loc2 = ds2 * sQ2[patIdx][state] + ((REAL) 1) * cs2 * sQ2[patIdx][nb2];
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
                    value = sum2 * p1;
                else
                    value = sum1 * sum2;
                if (flags & SPECTRAL_LEVEL_FIXED_SCALE)
                    value *= ((REAL)1 / scaleOrigin[rec[6] + pattern]);
                partialsOrigin[rec[2] + y + state] = value;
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
        int headRecords,
        int levelCount,
        int totalPatterns,
        int categoryCount,
        int perGroup) {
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
            SPECTRAL_FUSED_EXP_TERMS_GPU(1, rec[3])
            SPECTRAL_FUSED_EXP_TERMS_GPU(2, rec[4])
            const REAL p1 = valid ? partialsOrigin[rec[0] + y + state] : (REAL)0;
            sQ[patIdx][state] = (valid && !states2) ? partialsOrigin[rec[1] + y + state] : (REAL)0;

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
                if (step == 0 && valid && states2) SPECTRAL_FUSED_STATES_GPU(ievc, rec[1], q)
                if (step == 1)
                    q = q * p1;                        /* p_par o P_2 x_sib */
                sQ[patIdx][state] = q;
                KW_LOCAL_FENCE;
                if (step == 0 || step == 2) {          /* e^{Dt}, transposed on branch 1 */
                    REAL y_loc;
                    if (step == 2)
                        y_loc = ds1 * sQ[patIdx][state] + ((REAL) -1) * cs1 * sQ[patIdx][nb1];
                    else
                        y_loc = ds2 * sQ[patIdx][state] + ((REAL) 1) * cs2 * sQ[patIdx][nb2];
                    KW_LOCAL_FENCE;
                    sQ[patIdx][state] = y_loc;
                    KW_LOCAL_FENCE;
                }
            }
            if (valid) {
                REAL value = sQ[patIdx][state];
                if (flags & SPECTRAL_LEVEL_FIXED_SCALE)
                    value *= ((REAL)1 / scaleOrigin[rec[6] + pattern]);
                partialsOrigin[rec[2] + y + state] = value;
            }
            KW_LOCAL_FENCE;                            /* before the next triples' loads overwrite sQ */
        }
        KW_GLOBAL_FENCE;                               /* this level's outputs to the group's next levels */
    }
}
