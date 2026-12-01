KW_GLOBAL_KERNEL void kernelPartialsPartialsGrowing(KW_GLOBAL_VAR REAL* KW_RESTRICT partials1,
                                                    KW_GLOBAL_VAR REAL* KW_RESTRICT partials2,
                                                    KW_GLOBAL_VAR REAL* KW_RESTRICT partials3,
                                                    KW_GLOBAL_VAR REAL* KW_RESTRICT matrices1,
                                                    KW_GLOBAL_VAR REAL* KW_RESTRICT matrices2,
                                                    KW_GLOBAL_VAR REAL* KW_RESTRICT scalingFactors,
//                                                    KW_GLOBAL_VAR REAL* KW_RESTRICT tmpAcc,
                                                    int totalPatterns,
                                                    int fixedScale) {
#ifdef FW_OPENCL_CPU // CPU/MIC implementation
    todo(); // TODO
#else // GPU implementation
//    DETERMINE_INDICES_X_GPU();
    const int NEW_PATTERN_BLOCK_SIZE = 8;
    int state = KW_LOCAL_ID_0;
    int patIdx = KW_LOCAL_ID_1;
    int pattern = __umul24(KW_GROUP_ID_0,PATTERN_BLOCK_SIZE) + patIdx;
    int matrix = KW_GROUP_ID_1;
    int patternCount = totalPatterns;
    int deltaPartialsByState = pattern * PADDED_STATE_COUNT;
    int deltaPartialsByMatrix = matrix * PADDED_STATE_COUNT * patternCount;
    int deltaMatrix = matrix * PADDED_STATE_COUNT * PADDED_STATE_COUNT;
    int u = state + deltaPartialsByState + deltaPartialsByMatrix;
    int patternBlock = __umul24(KW_GROUP_ID_0,PATTERN_BLOCK_SIZE);

    const int PATTERN_SPAN = NEW_PATTERN_BLOCK_SIZE/2;

    TENSOR_CORE_WARP_SETUP();

    int sMatrixRow, partialsCol, sMatrixCol, partialsRow;

//   TODO: Declare right before usage
    double a1, b1, a2,b2, res11 = 0, res12 = 0, res21 = 0, res22 = 0;

    KW_GLOBAL_VAR REAL* KW_RESTRICT matrix1 = matrices1 + deltaMatrix; /* Points to *this* matrix */
    KW_GLOBAL_VAR REAL* KW_RESTRICT matrix2 = matrices2 + deltaMatrix;

    /* Load values into shared memory */
    KW_LOCAL_MEM REAL sMatrix1[4 * PADDED_STATE_COUNT];
    KW_LOCAL_MEM REAL sMatrix2[4 * PADDED_STATE_COUNT];
    KW_LOCAL_MEM REAL sPartials1[PADDED_STATE_COUNT * NEW_PATTERN_BLOCK_SIZE];
    KW_LOCAL_MEM REAL sPartials2[PADDED_STATE_COUNT * NEW_PATTERN_BLOCK_SIZE];

    int y = patternBlock * PADDED_STATE_COUNT + deltaPartialsByMatrix;

    // Load PADDED_STATE_COUNT * PATTERN_BLOCK_SIZE partials
    if(pattern < totalPatterns && patIdx < PATTERN_BLOCK_SIZE) {
        sPartials1[GET_SMEM_OFFSET_PARTIALS(state, patIdx)] = partials1[y + patIdx * PADDED_STATE_COUNT + state] * GROWING_SCALE_GPU(pattern);
        sPartials2[GET_SMEM_OFFSET_PARTIALS(state, patIdx)] = partials2[y + patIdx * PADDED_STATE_COUNT + state];
    } else {
        sPartials1[GET_SMEM_OFFSET_PARTIALS(state, patIdx)] = 0;
        sPartials2[GET_SMEM_OFFSET_PARTIALS(state, patIdx)] = 0;
    }

    int pattern_span = patIdx + 4;
    if(pattern + 4 < totalPatterns && patIdx + 4 < PATTERN_BLOCK_SIZE) {
        sPartials1[GET_SMEM_OFFSET_PARTIALS(state, pattern_span)] = partials1[y + (pattern_span) * PADDED_STATE_COUNT + state] * GROWING_SCALE_GPU(pattern + 4);
        sPartials2[GET_SMEM_OFFSET_PARTIALS(state, pattern_span)] = partials2[y + (pattern_span) * PADDED_STATE_COUNT + state];
    } else {
        sPartials1[GET_SMEM_OFFSET_PARTIALS(state, pattern_span)] = 0;
        sPartials2[GET_SMEM_OFFSET_PARTIALS(state, pattern_span)] = 0;
    }

    for (int i = 0; i < PADDED_STATE_COUNT; i += WMMA_K) {
        sMatrixRow = warpIdx % (PADDED_STATE_COUNT / WMMA_M);
        sMatrixCol = i;
        partialsRow = i;
        partialsCol = warpIdx / (PADDED_STATE_COUNT / WMMA_M);

        sMatrix2[GET_SMEM_OFFSET_SMATRIX(state, patIdx)] = matrix2[sMatrixCol * PADDED_STATE_COUNT + patIdx * PADDED_STATE_COUNT + state];

        KW_LOCAL_FENCE;

        // reg_row* and reg_col* are according to memory layout in ShM
        int reg_row = state % 4;
        int reg_col = (warpIdx * WMMA_M) + (laneid / 4);

        // TODO: More book keeping if PATTERN_BLOCK_SIZE > WMMA_M
        int reg_row_partials = laneid / 4;
        int reg_col_partials = partialsRow + state % 4;

        a2 = sMatrix2[GET_SMEM_OFFSET_SMATRIX(reg_col, reg_row)];
        b2 = sPartials2[GET_SMEM_OFFSET_PARTIALS(reg_col_partials, reg_row_partials)];

        MMA_F64_M8N8K4(a2, b2, res21, res22);

        KW_LOCAL_FENCE;
    }

    int statesPerWarp = (PADDED_STATE_COUNT >= warpSize) ? state : laneid;
    // Map results of MMA operation (8x8) to permuted shared memory for elementwise multiplication of partials
    int partials1Index = WMMA_M * (int) (patIdx * warpsPerPattern) + ((laneid * 2) % 8) * PADDED_STATE_COUNT + (statesPerWarp * 2)/8;
    int partials1State = partials1Index % PADDED_STATE_COUNT;
    int partials1PatIdx = partials1Index / PADDED_STATE_COUNT;
    int partials1PatIdxPlusOne = partials1PatIdx + 1;

    sPartials1[GET_SMEM_OFFSET_PARTIALS(partials1State, partials1PatIdx)] = sPartials1[GET_SMEM_OFFSET_PARTIALS(partials1State, partials1PatIdx)] * res21;
    sPartials1[GET_SMEM_OFFSET_PARTIALS(partials1State, partials1PatIdxPlusOne)] = sPartials1[GET_SMEM_OFFSET_PARTIALS(partials1State, partials1PatIdxPlusOne)] * res22;

    for (int i = 0; i < PADDED_STATE_COUNT; i += WMMA_K) {
        sMatrixRow = warpIdx % (PADDED_STATE_COUNT / WMMA_M);
        sMatrixCol = i;
        partialsRow = i;
        partialsCol = warpIdx / (PADDED_STATE_COUNT / WMMA_M);

        sMatrix1[GET_SMEM_OFFSET_SMATRIX(state, patIdx)] = matrix1[sMatrixCol * PADDED_STATE_COUNT + patIdx * PADDED_STATE_COUNT + state];
        KW_LOCAL_FENCE;

        // reg_row* and reg_col* are according to memory layout in ShM
        int reg_row = state % 4;
        int reg_col = (warpIdx * WMMA_M) + (laneid / 4);

        // TODO: More book keeping if PATTERN_BLOCK_SIZE > WMMA_M
        int reg_row_partials = laneid / 4;
        int reg_col_partials = partialsRow + state % 4;

        a1 = sMatrix1[GET_SMEM_OFFSET_SMATRIX(reg_col, reg_row)];
        b1 = sPartials1[GET_SMEM_OFFSET_PARTIALS(reg_col_partials, reg_row_partials)];

        MMA_F64_M8N8K4(a1, b1, res11, res12);

        KW_LOCAL_FENCE;
    }

    u = patternBlock * PADDED_STATE_COUNT + deltaPartialsByMatrix;

    if (patternBlock + ((laneid * 2) % 8) < totalPatterns && ((laneid * 2) % 8) < PATTERN_BLOCK_SIZE)
        partials3[u + (int) (patIdx * warpsPerPattern) * WMMA_M + ((laneid * 2) % 8) * PADDED_STATE_COUNT + (statesPerWarp * 2)/8] = res11;

    if (patternBlock + ((laneid * 2) % 8) + 1 < totalPatterns && ((laneid * 2) % 8) + 1 < PATTERN_BLOCK_SIZE)
        partials3[u + PADDED_STATE_COUNT + (int) (patIdx * warpsPerPattern) * WMMA_M + ((laneid * 2) % 8) * PADDED_STATE_COUNT + (statesPerWarp * 2)/8] = res12;
#endif
}

KW_GLOBAL_KERNEL void kernelPartialsStatesGrowing(KW_GLOBAL_VAR REAL* KW_RESTRICT partials1,
                                                  KW_GLOBAL_VAR int*  KW_RESTRICT states2,
                                                  KW_GLOBAL_VAR REAL* KW_RESTRICT partials3,
                                                  KW_GLOBAL_VAR REAL* KW_RESTRICT matrices1,
                                                  KW_GLOBAL_VAR REAL* KW_RESTRICT matrices2,
                                                  KW_GLOBAL_VAR REAL* KW_RESTRICT scalingFactors,
                                                  int totalPatterns,
                                                  int fixedScale) {
#ifdef FW_OPENCL_CPU // CPU/MIC implementation
    todo(); // TODO
#else // GPU implementation
//    DETERMINE_INDICES_X_GPU();
    const int NEW_PATTERN_BLOCK_SIZE = 8;
    int state = KW_LOCAL_ID_0;
    int patIdx = KW_LOCAL_ID_1;
    int pattern = __umul24(KW_GROUP_ID_0,PATTERN_BLOCK_SIZE) + patIdx;
    int matrix = KW_GROUP_ID_1;
    int patternCount = totalPatterns;
    int deltaPartialsByState = pattern * PADDED_STATE_COUNT;
    int deltaPartialsByMatrix = matrix * PADDED_STATE_COUNT * patternCount;
    int deltaMatrix = matrix * PADDED_STATE_COUNT * PADDED_STATE_COUNT;
    int u = state + deltaPartialsByState + deltaPartialsByMatrix;
    int patternBlock = __umul24(KW_GROUP_ID_0,PATTERN_BLOCK_SIZE);

    TENSOR_CORE_WARP_SETUP();

    int sMatrixRow, partialsCol, sMatrixCol, partialsRow;

//   TODO: Declare right before usage
    double a1, b1, res11 = 0, res12 = 0;

    KW_GLOBAL_VAR REAL* KW_RESTRICT matrix1 = matrices1 + deltaMatrix; /* Points to *this* matrix */
    KW_GLOBAL_VAR REAL* KW_RESTRICT matrix2 = matrices2 + deltaMatrix;

    /* Load values into shared memory */
    KW_LOCAL_MEM REAL sMatrix1[4 * PADDED_STATE_COUNT];
    KW_LOCAL_MEM REAL sPartials1[PADDED_STATE_COUNT * NEW_PATTERN_BLOCK_SIZE];
    KW_LOCAL_MEM REAL sPartials2[PADDED_STATE_COUNT * NEW_PATTERN_BLOCK_SIZE];

    int y = patternBlock * PADDED_STATE_COUNT + deltaPartialsByMatrix, state2;

    // Load PADDED_STATE_COUNT * PATTERN_BLOCK_SIZE partials
    if(pattern < totalPatterns && patIdx < PATTERN_BLOCK_SIZE) {
        sPartials1[GET_SMEM_OFFSET_PARTIALS(state, patIdx)] = partials1[y + patIdx * PADDED_STATE_COUNT + state] * GROWING_SCALE_GPU(pattern);
        state2 = states2[pattern];
        if(state2 < PADDED_STATE_COUNT) {
            sPartials2[patIdx * PADDED_STATE_COUNT + state] = matrix2[state2 * PADDED_STATE_COUNT + state];
        } else {
            sPartials2[patIdx * PADDED_STATE_COUNT + state] = 1.0;
        }
    } else {
        sPartials1[GET_SMEM_OFFSET_PARTIALS(state, patIdx)] = 0;
        sPartials2[patIdx * PADDED_STATE_COUNT + state] = 0;
    }

    int pattern_span = patIdx + 4;
    if(pattern + 4 < totalPatterns && patIdx + 4 < PATTERN_BLOCK_SIZE) {
        sPartials1[GET_SMEM_OFFSET_PARTIALS(state, pattern_span)] = partials1[y + (pattern_span) * PADDED_STATE_COUNT + state] * GROWING_SCALE_GPU(pattern + 4);
        state2 = states2[pattern + 4];
        if(state2 < PADDED_STATE_COUNT) {
            sPartials2[(patIdx + 4) * PADDED_STATE_COUNT + state] = matrix2[state2 * PADDED_STATE_COUNT + state];
        } else {
            sPartials2[(patIdx + 4) * PADDED_STATE_COUNT + state] = 1.0;
        }
    } else {
        sPartials1[GET_SMEM_OFFSET_PARTIALS(state, pattern_span)] = 0;
        sPartials2[(patIdx + 4) * PADDED_STATE_COUNT + state] = 0;
    }

    int statesPerWarp = (PADDED_STATE_COUNT >= warpSize) ? state : laneid;

    sPartials1[GET_SMEM_OFFSET_PARTIALS(state, patIdx)] = sPartials1[GET_SMEM_OFFSET_PARTIALS(state, patIdx)] * sPartials2[patIdx * PADDED_STATE_COUNT + state];
    sPartials1[GET_SMEM_OFFSET_PARTIALS(state, pattern_span)] = sPartials1[GET_SMEM_OFFSET_PARTIALS(state, pattern_span)] * sPartials2[(patIdx + 4) * PADDED_STATE_COUNT + state];

    for (int i = 0; i < PADDED_STATE_COUNT; i += WMMA_K) {
        sMatrixRow = warpIdx % (PADDED_STATE_COUNT / WMMA_M);
        sMatrixCol = i;
        partialsRow = i;
        partialsCol = warpIdx / (PADDED_STATE_COUNT / WMMA_M);

        sMatrix1[GET_SMEM_OFFSET_SMATRIX(state, patIdx)] = matrix1[sMatrixCol * PADDED_STATE_COUNT + patIdx * PADDED_STATE_COUNT + state];
        KW_LOCAL_FENCE;

        // reg_row* and reg_col* are according to memory layout in ShM
        int reg_row = state % 4;
        int reg_col = (warpIdx * WMMA_M) + (laneid / 4);

        // TODO: More book keeping if PATTERN_BLOCK_SIZE > WMMA_M
        int reg_row_partials = laneid / 4;
        int reg_col_partials = partialsRow + state % 4;

        a1 = sMatrix1[GET_SMEM_OFFSET_SMATRIX(reg_col, reg_row)];
        b1 = sPartials1[GET_SMEM_OFFSET_PARTIALS(reg_col_partials, reg_row_partials)];

        MMA_F64_M8N8K4(a1, b1, res11, res12);

        KW_LOCAL_FENCE;
    }

    u = patternBlock * PADDED_STATE_COUNT + deltaPartialsByMatrix;

    if (patternBlock + ((laneid * 2) % 8) < totalPatterns && ((laneid * 2) % 8) < PATTERN_BLOCK_SIZE)
        partials3[u + (int) (patIdx * warpsPerPattern) * WMMA_M + ((laneid * 2) % 8) * PADDED_STATE_COUNT + (statesPerWarp * 2)/8] = res11;

    if (patternBlock + ((laneid * 2) % 8) + 1 < totalPatterns && ((laneid * 2) % 8) + 1 < PATTERN_BLOCK_SIZE)
        partials3[u + PADDED_STATE_COUNT + (int) (patIdx * warpsPerPattern) * WMMA_M + ((laneid * 2) % 8) * PADDED_STATE_COUNT + (statesPerWarp * 2)/8] = res12;
#endif
}

KW_GLOBAL_KERNEL void kernelPartialsPartialsEdgeFirstDerivatives(KW_GLOBAL_VAR REAL* KW_RESTRICT out,
                                                                 KW_GLOBAL_VAR REAL* KW_RESTRICT partials0,
                                                                 KW_GLOBAL_VAR REAL* KW_RESTRICT matrices0,
                                                                 KW_GLOBAL_VAR unsigned int* KW_RESTRICT instructions,
                                                                 KW_GLOBAL_VAR REAL* KW_RESTRICT weights,
//                                                                 KW_GLOBAL_VAR REAL* KW_RESTRICT tmpAcc,
                                                                 int skip,
                                                                 int totalPatterns, int categoryCount, int partialsStride) {
#ifdef FW_OPENCL_CPU // CPU/MIC implementation
    todo(); // TODO
#else // GPU implementation
    const int NEW_PATTERN_BLOCK_SIZE = 8;
#define NEW_BLOCK_PEELING_SIZE PATTERN_BLOCK_SIZE

    int state = KW_LOCAL_ID_0;
    int patIdx = KW_LOCAL_ID_1;
    int pattern = KW_GROUP_ID_0 * NEW_BLOCK_PEELING_SIZE + patIdx;

    int node = KW_GROUP_ID_1 + skip;
    int instructionOffset = node * 3;

    POOL_OFFSET  partials1Offset = POOL_SLOT(instructions[instructionOffset + 0], partialsStride);
    POOL_OFFSET  partials2Offset = POOL_SLOT(instructions[instructionOffset + 1], partialsStride);
    unsigned int matrices1Offset = instructions[instructionOffset + 2];

//    KW_LOCAL_MEM REAL sMatrix2[NEW_BLOCK_PEELING_SIZE][PADDED_STATE_COUNT];
    KW_LOCAL_MEM REAL sMatrix2Permuted[WMMA_K * PADDED_STATE_COUNT];

    KW_LOCAL_MEM REAL sPartials1[NEW_PATTERN_BLOCK_SIZE * PADDED_STATE_COUNT];
//    KW_LOCAL_MEM REAL sPartials2[PATTERN_BLOCK_SIZE][PADDED_STATE_COUNT];
    KW_LOCAL_MEM REAL sPartials2Permuted[NEW_PATTERN_BLOCK_SIZE * PADDED_STATE_COUNT];
    KW_LOCAL_MEM REAL sum2Matrix[NEW_PATTERN_BLOCK_SIZE * PADDED_STATE_COUNT];

    /* TODO: Currently assumes MATRIX_BLOCK_SIZE >> matrixCount */\
    KW_LOCAL_MEM REAL sWeights[MATRIX_BLOCK_SIZE];

    for (int c = 0; c < categoryCount; c += KW_LOCAL_SIZE_0) {
        int x = c + KW_LOCAL_ID_0;
        if (x < categoryCount) {
            sWeights[x] = weights[x];
        }
    }

    KW_LOCAL_FENCE;

    REAL numerator1 = 0;
    REAL numerator2 = 0;
    REAL denominator1 = 0;
    REAL denominator2 = 0;

    REAL lPartial11;
    REAL lPartial12;
    REAL lPartial21;
    REAL lPartial22;

    for (int c = 0; c < categoryCount; ++c) {

        KW_GLOBAL_VAR REAL* KW_RESTRICT partials1 = partials0 + partials1Offset + totalPatterns * PADDED_STATE_COUNT * c;
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials2 = partials0 + partials2Offset + totalPatterns * PADDED_STATE_COUNT * c;
        KW_GLOBAL_VAR REAL* KW_RESTRICT matrix2 = matrices0 + matrices1Offset + PADDED_STATE_COUNT * PADDED_STATE_COUNT * c;

        /* copy PADDED_STATE_COUNT*PATTERN_BLOCK_SIZE lengthed partials */
        /* These are all coherent global memory reads; checked in Profiler */
        if (pattern<totalPatterns && patIdx < PATTERN_BLOCK_SIZE) {
            sPartials1[patIdx * PADDED_STATE_COUNT + state] = lPartial11 = partials1[pattern * PADDED_STATE_COUNT + state];
            sPartials2Permuted[GET_SMEM_OFFSET_PARTIALS(state, patIdx)] = lPartial21 = partials2[pattern * PADDED_STATE_COUNT + state];
        } else {
            sPartials1[patIdx * PADDED_STATE_COUNT + state] = lPartial11 = 0;
            sPartials2Permuted[GET_SMEM_OFFSET_PARTIALS(state, patIdx)] = lPartial21 = 0;
        }

        int patternSpan = patIdx + 4;
        if (pattern + 4 < totalPatterns && patIdx + 4 < PATTERN_BLOCK_SIZE) {
            sPartials1[patternSpan * PADDED_STATE_COUNT + state] = lPartial12 = partials1[(pattern + 4) * PADDED_STATE_COUNT + state];
            sPartials2Permuted[GET_SMEM_OFFSET_PARTIALS(state, patternSpan)] = lPartial22 = partials2[(pattern + 4) * PADDED_STATE_COUNT + state];
        } else {
            sPartials1[patternSpan * PADDED_STATE_COUNT + state] = lPartial12 = 0;
            sPartials2Permuted[GET_SMEM_OFFSET_PARTIALS(state, patternSpan)] = lPartial22 = 0;
        }

        FMA(lPartial11, lPartial21 * sWeights[c], denominator1);
        FMA(lPartial12, lPartial22 * sWeights[c], denominator2);

        TENSOR_CORE_WARP_SETUP();

        int sMatrixRow, partialsCol, sMatrixCol, partialsRow;
        //   TODO: Declare right before usage
        double a1, b1, res11 = 0, res12 = 0;

        for (int i = 0; i < PADDED_STATE_COUNT; i += WMMA_K) {
            sMatrixRow = warpIdx % (PADDED_STATE_COUNT / WMMA_M);
            sMatrixCol = i;
            partialsRow = i;
            partialsCol = warpIdx / (PADDED_STATE_COUNT / WMMA_M);

            sMatrix2Permuted[GET_SMEM_OFFSET_SMATRIX(state, patIdx)] = matrix2[sMatrixCol * PADDED_STATE_COUNT + patIdx * PADDED_STATE_COUNT + state];
            KW_LOCAL_FENCE;


            // reg_row* and reg_col* are according to memory layout in ShM
            int reg_row = state % 4;
            int reg_col = (warpIdx * WMMA_M) + (laneid / 4);

            // TODO: More book keeping if PATTERN_BLOCK_SIZE > WMMA_M
            int reg_row_partials = laneid / 4;
            int reg_col_partials = partialsRow + state % 4;

            a1 = sMatrix2Permuted[GET_SMEM_OFFSET_SMATRIX(reg_col, reg_row)];
            b1 = sPartials2Permuted[GET_SMEM_OFFSET_PARTIALS(reg_col_partials, reg_row_partials)];

            MMA_F64_M8N8K4(a1, b1, res11, res12);

            KW_LOCAL_FENCE;

        }
        int statesPerWarp = (PADDED_STATE_COUNT >= warpSize) ? state : laneid;
        // Map results of MMA operation (8x8) to permuted shared memory for elementwise multiplication of partials
        int partials2Index = WMMA_M * (int) (patIdx * warpsPerPattern) + ((laneid * 2) % 8) * PADDED_STATE_COUNT + (statesPerWarp * 2)/8;
        int partials2State = partials2Index % PADDED_STATE_COUNT;
        int partials2PatIdx = partials2Index / PADDED_STATE_COUNT;
        int partials2PatIdxPlusOne = partials2PatIdx + 1;

        sum2Matrix[GET_SMEM_OFFSET_PARTIALS(partials2State, partials2PatIdx)] = res11;
        sum2Matrix[GET_SMEM_OFFSET_PARTIALS(partials2State, partials2PatIdxPlusOne)] = res12;

        KW_LOCAL_FENCE;

        FMA(lPartial11, sum2Matrix[GET_SMEM_OFFSET_PARTIALS(state, patIdx)] * sWeights[c], numerator1);
        FMA(lPartial12, sum2Matrix[GET_SMEM_OFFSET_PARTIALS(state, patternSpan)] * sWeights[c], numerator2);

    }

    sPartials1[patIdx * PADDED_STATE_COUNT + state] = numerator1;
    sPartials1[(patIdx + 4) * PADDED_STATE_COUNT + state] = numerator2;

    sPartials2Permuted[patIdx * PADDED_STATE_COUNT + state] = denominator1;
    sPartials2Permuted[(patIdx + 4) * PADDED_STATE_COUNT + state] = denominator2;

    KW_LOCAL_FENCE;

#ifdef IS_POWER_OF_TWO
    // parallelized reduction *** only works for powers-of-2 ****
    for (int i = PADDED_STATE_COUNT / 2; i > 0; i >>= 1) {
        if (state < i) {
#else
    for (int i = SMALLEST_POWER_OF_TWO / 2; i > 0; i >>= 1) {
        if (state < i && state + i < PADDED_STATE_COUNT ) {
#endif // IS_POWER_OF_TWO
            sPartials1[patIdx * PADDED_STATE_COUNT + state] += sPartials1[patIdx * PADDED_STATE_COUNT + state + i];
            sPartials2Permuted[patIdx * PADDED_STATE_COUNT + state] += sPartials2Permuted[patIdx *  PADDED_STATE_COUNT + state + i];
            sPartials1[(patIdx + 4) * PADDED_STATE_COUNT + state] += sPartials1[(patIdx + 4) * PADDED_STATE_COUNT + state + i];
            sPartials2Permuted[(patIdx + 4) * PADDED_STATE_COUNT + state] += sPartials2Permuted[(patIdx + 4) *  PADDED_STATE_COUNT + state + i];
        }
        KW_LOCAL_FENCE;
    }

    // TODO Test this coalesced write code out
    int tx = KW_LOCAL_ID_0;
    if (tx < PATTERN_BLOCK_SIZE && patIdx == 0) { // Use first PATTERN_BLOCK_SIZE threads to write
        int site = KW_GROUP_ID_0 * NEW_BLOCK_PEELING_SIZE + tx;
        if (site < totalPatterns) {
            REAL numerator = sPartials1[tx * PADDED_STATE_COUNT + 0];
            REAL denominator = sPartials2Permuted[tx* PADDED_STATE_COUNT + 0];

            REAL ratio = 0.0;
            if (denominator != 0.0) {
                ratio = numerator / denominator;
            }
            out[totalPatterns * node + site] = ratio;
        }
    }

#endif
}

KW_GLOBAL_KERNEL void kernelPartialsStatesEdgeFirstDerivatives(KW_GLOBAL_VAR REAL* KW_RESTRICT out,
                                                                 KW_GLOBAL_VAR int*  KW_RESTRICT states0,
                                                                 KW_GLOBAL_VAR REAL* KW_RESTRICT partials0,
                                                                 KW_GLOBAL_VAR REAL* KW_RESTRICT matrices0,
                                                                 KW_GLOBAL_VAR unsigned int* KW_RESTRICT instructions,
                                                                 KW_GLOBAL_VAR REAL* KW_RESTRICT weights,
                                                                 int skip,
                                                                 int totalPatterns, int categoryCount, int partialsStride, int statesStride) {
#ifdef FW_OPENCL_CPU // CPU/MIC implementation
    todo(); // TODO
#else // GPU implementation
    const int NEW_PATTERN_BLOCK_SIZE = 8;
#define NEW_BLOCK_PEELING_SIZE PATTERN_BLOCK_SIZE

    int state = KW_LOCAL_ID_0;
    int patIdx = KW_LOCAL_ID_1;
    int pattern = KW_GROUP_ID_0 * NEW_BLOCK_PEELING_SIZE + patIdx;

    int node = KW_GROUP_ID_1 + skip;
    int instructionOffset = node * 3;

    POOL_OFFSET  states1Offset   = POOL_SLOT(instructions[instructionOffset + 0], statesStride);
    POOL_OFFSET  partials2Offset = POOL_SLOT(instructions[instructionOffset + 1], partialsStride);
    unsigned int matrices1Offset = instructions[instructionOffset + 2];

    KW_LOCAL_MEM REAL sMatrix2Permuted[WMMA_K * PADDED_STATE_COUNT];

    KW_LOCAL_MEM REAL sPartials1[NEW_PATTERN_BLOCK_SIZE * PADDED_STATE_COUNT];
    KW_LOCAL_MEM REAL sPartials2Permuted[NEW_PATTERN_BLOCK_SIZE * PADDED_STATE_COUNT];
    KW_LOCAL_MEM REAL sum2Matrix[NEW_PATTERN_BLOCK_SIZE * PADDED_STATE_COUNT];

    /* TODO: Currently assumes MATRIX_BLOCK_SIZE >> matrixCount */\
    KW_LOCAL_MEM REAL sWeights[MATRIX_BLOCK_SIZE];

    for (int c = 0; c < categoryCount; c += KW_LOCAL_SIZE_0) {
        int x = c + KW_LOCAL_ID_0;
        if (x < categoryCount) {
            sWeights[x] = weights[x];
        }
    }

    KW_LOCAL_FENCE;

    REAL numerator1 = 0;
    REAL numerator2 = 0;
    REAL denominator1 = 0;
    REAL denominator2 = 0;

    REAL lPartial11;
    REAL lPartial12;
    REAL lPartial21;
    REAL lPartial22;

    int lState1;

    for (int c = 0; c < categoryCount; ++c) {

        KW_GLOBAL_VAR REAL* KW_RESTRICT partials2 = partials0 + partials2Offset + totalPatterns * PADDED_STATE_COUNT * c;
        KW_GLOBAL_VAR REAL* KW_RESTRICT matrix2 = matrices0 + matrices1Offset + PADDED_STATE_COUNT * PADDED_STATE_COUNT * c;

        /* copy PADDED_STATE_COUNT*PATTERN_BLOCK_SIZE lengthed partials */
        /* These are all coherent global memory reads; checked in Profiler */
        if (pattern<totalPatterns && patIdx < PATTERN_BLOCK_SIZE) {
            lState1 = states0[states1Offset + pattern];
            lPartial11 = (lState1 >= PADDED_STATE_COUNT || state == lState1) ? 1 : 0;
            sPartials2Permuted[GET_SMEM_OFFSET_PARTIALS(state, patIdx)] = lPartial21 = partials2[pattern * PADDED_STATE_COUNT + state];
        } else {
            lPartial11 = 1;
            sPartials2Permuted[GET_SMEM_OFFSET_PARTIALS(state, patIdx)] = lPartial21 = 0;
        }

        int patternSpan = patIdx + 4;
        if (pattern + 4 < totalPatterns && patIdx + 4 < PATTERN_BLOCK_SIZE) {
            lState1 = states0[states1Offset + pattern + 4];
            lPartial12 = (lState1 >= PADDED_STATE_COUNT || state == lState1) ? 1 : 0;
            sPartials2Permuted[GET_SMEM_OFFSET_PARTIALS(state, patternSpan)] = lPartial22 = partials2[(pattern + 4) * PADDED_STATE_COUNT + state];
        } else {
            lPartial12 = 1;
            sPartials2Permuted[GET_SMEM_OFFSET_PARTIALS(state, patternSpan)] = lPartial22 = 0;
        }

        FMA(lPartial11, lPartial21 * sWeights[c], denominator1);
        FMA(lPartial12, lPartial22 * sWeights[c], denominator2);

        TENSOR_CORE_WARP_SETUP();

        int sMatrixRow, partialsCol, sMatrixCol, partialsRow;
        //   TODO: Declare right before usage
        double a1, b1, res11 = 0, res12 = 0;

        for (int i = 0; i < PADDED_STATE_COUNT; i += WMMA_K) {
            sMatrixRow = warpIdx % (PADDED_STATE_COUNT / WMMA_M);
            sMatrixCol = i;
            partialsRow = i;
            partialsCol = warpIdx / (PADDED_STATE_COUNT / WMMA_M);

            sMatrix2Permuted[GET_SMEM_OFFSET_SMATRIX(state, patIdx)] = matrix2[sMatrixCol * PADDED_STATE_COUNT + patIdx * PADDED_STATE_COUNT + state];
            KW_LOCAL_FENCE;


            // reg_row* and reg_col* are according to memory layout in ShM
            int reg_row = state % 4;
            int reg_col = (warpIdx * WMMA_M) + (laneid / 4);

            // TODO: More book keeping if PATTERN_BLOCK_SIZE > WMMA_M
            int reg_row_partials = laneid / 4;
            int reg_col_partials = partialsRow + state % 4;

            a1 = sMatrix2Permuted[GET_SMEM_OFFSET_SMATRIX(reg_col, reg_row)];
            b1 = sPartials2Permuted[GET_SMEM_OFFSET_PARTIALS(reg_col_partials, reg_row_partials)];

            MMA_F64_M8N8K4(a1, b1, res11, res12);

            KW_LOCAL_FENCE;

        }
        int statesPerWarp = (PADDED_STATE_COUNT >= warpSize) ? state : laneid;
        // Map results of MMA operation (8x8) to permuted shared memory for elementwise multiplication of partials
        int partials2Index = WMMA_M * (int) (patIdx * warpsPerPattern) + ((laneid * 2) % 8) * PADDED_STATE_COUNT + (statesPerWarp * 2)/8;
        int partials2State = partials2Index % PADDED_STATE_COUNT;
        int partials2PatIdx = partials2Index / PADDED_STATE_COUNT;
        int partials2PatIdxPlusOne = partials2PatIdx + 1;

        sum2Matrix[GET_SMEM_OFFSET_PARTIALS(partials2State, partials2PatIdx)] = res11;
        sum2Matrix[GET_SMEM_OFFSET_PARTIALS(partials2State, partials2PatIdxPlusOne)] = res12;

        KW_LOCAL_FENCE;

        FMA(lPartial11, sum2Matrix[GET_SMEM_OFFSET_PARTIALS(state, patIdx)] * sWeights[c], numerator1);
        FMA(lPartial12, sum2Matrix[GET_SMEM_OFFSET_PARTIALS(state, patternSpan)] * sWeights[c], numerator2);

    }

    sPartials1[patIdx * PADDED_STATE_COUNT + state] = numerator1;
    sPartials1[(patIdx + 4) * PADDED_STATE_COUNT + state] = numerator2;

    sPartials2Permuted[patIdx * PADDED_STATE_COUNT + state] = denominator1;
    sPartials2Permuted[(patIdx + 4) * PADDED_STATE_COUNT + state] = denominator2;

    KW_LOCAL_FENCE;

#ifdef IS_POWER_OF_TWO
    // parallelized reduction *** only works for powers-of-2 ****
    for (int i = PADDED_STATE_COUNT / 2; i > 0; i >>= 1) {
        if (state < i) {
#else
    for (int i = SMALLEST_POWER_OF_TWO / 2; i > 0; i >>= 1) {
        if (state < i && state + i < PADDED_STATE_COUNT ) {
#endif // IS_POWER_OF_TWO
            sPartials1[patIdx * PADDED_STATE_COUNT + state] += sPartials1[patIdx * PADDED_STATE_COUNT + state + i];
            sPartials2Permuted[patIdx * PADDED_STATE_COUNT + state] += sPartials2Permuted[patIdx *  PADDED_STATE_COUNT + state + i];
            sPartials1[(patIdx + 4) * PADDED_STATE_COUNT + state] += sPartials1[(patIdx + 4) * PADDED_STATE_COUNT + state + i];
            sPartials2Permuted[(patIdx + 4) * PADDED_STATE_COUNT + state] += sPartials2Permuted[(patIdx + 4) *  PADDED_STATE_COUNT + state + i];
        }
        KW_LOCAL_FENCE;
    }

    // TODO Test this coalesced write code out
    int tx = KW_LOCAL_ID_0;
    if (tx < PATTERN_BLOCK_SIZE && patIdx == 0) { // Use first PATTERN_BLOCK_SIZE threads to write
        int site = KW_GROUP_ID_0 * NEW_BLOCK_PEELING_SIZE + tx;
        if (site < totalPatterns) {
            REAL numerator = sPartials1[tx * PADDED_STATE_COUNT + 0];
            REAL denominator = sPartials2Permuted[tx* PADDED_STATE_COUNT + 0];

            REAL ratio = 0.0;
            if (denominator != 0.0) {
                ratio = numerator / denominator;
            }
            out[totalPatterns * node + site] = ratio;
        }
    }

#endif
}