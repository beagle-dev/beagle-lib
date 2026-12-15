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
 * Spectral partial-likelihood GPU kernels — one source for CUDA and OpenCL, as
 * for the regular kernels: framework differences go through the KW_ macros of
 * GPUImplDefs.h, and C-preprocessor #ifdef directives emulate C++ templates.
 * Like kernelsXDerivatives.cu, this file has no preamble of its own. For
 * OpenCL, make_opencl_spectral_kernels.sh appends it to GPUImplDefs.h,
 * kernelsAll.cu and kernelsX.cu; for CUDA, kernelsX.cu includes it (inside its
 * extern "C") when CUDA_SPECTRAL is defined (make_cuda_spectral_kernels.sh).
 * The 4-state kernels are kernelsSpectralIfDef4.cu, with kernels4.cu.
 *
 *   C++ construct                        │ Preprocessor equivalent (this file)
 *   ─────────────────────────────────────┼────────────────────────────────────
 *   template <typename Child1>           │ #define SPECTRAL_CHILD1_STATES
 *       where Child1 = States            │     (omit → Partials)
 *   template <typename Child2>           │ #define SPECTRAL_CHILD2_STATES
 *       where Child2 = States            │     (omit → Partials)
 *   template <bool useScaling = true>    │ #define SPECTRAL_USE_SCALING
 *                                        │     (omit → no scaling)
 *   if constexpr (is_same<C,States>)     │ #ifdef SPECTRAL_CHILD1_STATES
 *   template <typename Direction>        │ DIRECTION macro argument:
 *       Direction = Forward / Backward   │     FORWARD / BACKWARD
 *
 * Two usage models:
 *
 *   MODEL A — generic device function (mirrors the template):
 *     kernelSpectralBody() is a KW_DEVICE_FUNC whose body selects code paths
 *     at compile time via #ifdef.  Compile once per define-combination to
 *     obtain a single specialisation.  Six compilations yield six binaries.
 *
 *   MODEL B — single-compilation named kernels:
 *     The KW_GLOBAL_KERNEL functions at the bottom of this file invoke
 *     the phase macros directly, so all variants coexist in one OpenCL
 *     program object or CUDA module — the model BEAGLE's GPU backends load.
 *
 * Phase-macro building blocks (used in both models):
 *
 *   SPECTRAL_INDICES_GPU()
 *   SPECTRAL_COMMON_SMEM_GPU()
 *   SPECTRAL_LOAD_PARTIALS1_GPU() / SPECTRAL_LOAD_PARTIALS2_GPU()
 *   SPECTRAL_LOAD_SCALE_GPU()
 *   SPECTRAL_EXP_TERMS_GPU(N)                 — e^{Dt} - I of child N: sDsN, sCsN, sNbN
 *   SPECTRAL_TO_EIGEN_GPU(DIR, N, X)          — block-peel: V^{-1} X or V^T X → sQN
 *   SPECTRAL_TO_EIGEN_STATES_GPU(DIR, N, ST)  — a matrix row for a tip state → sQN
 *   SPECTRAL_TO_EIGEN_BOTH_GPU(D1, X1, D2, X2) — both children in one peel loop
 *   SPECTRAL_EXP_GPU(DIR, N)                  — sQN ← (e^{Dt} - I) sQN or (e^{Dt} - I)^T sQN
 *   SPECTRAL_EXP_BOTH_GPU(D1, D2)             — both children
 *   SPECTRAL_FROM_EIGEN_GPU(DIR, N, SUM, X)   — block-peel: V sQN or V^{-T} sQN, plus x
 *   SPECTRAL_FROM_EIGEN_BOTH_GPU(D1, X1, D2, X2) — both children, into sum1 and sum2
 *   SPECTRAL_WRITE_NO_SCALE_GPU()
 *   SPECTRAL_WRITE_FIXED_SCALE_GPU()
 *   SPECTRAL_WRITE_AUTO_SCALE_GPU()
 *   SPECTRAL_NON_NEGATIVE(X)                  — X clamped at zero, NaN passes (the CPU's nonNegative)
 */

/* ── FMA helper ─────────────────────────────────────────────────────────── */
#if (!defined DOUBLE_PRECISION && defined FP_FAST_FMAF) || \
    ( defined DOUBLE_PRECISION && defined FP_FAST_FMA)
    #define SPECTRAL_FMA(x, y, z)  (z = fma(x, y, z))
#else
    #define SPECTRAL_FMA(x, y, z)  (z += (x) * (y))
#endif

/* ── sincos helper: fused sin+cos in one transcendental instruction ──────── */
#if defined(CUDA)
    #ifdef DOUBLE_PRECISION
        #define SPECTRAL_SINCOS(angle, sv, cv)  sincos((angle), &(sv), &(cv))
    #else
        #define SPECTRAL_SINCOS(angle, sv, cv)  sincosf((angle), &(sv), &(cv))
    #endif
#else  /* OpenCL: sincos(x, *cosval) returns sinval */
    #define SPECTRAL_SINCOS(angle, sv, cv)  ((sv) = sincos((angle), &(cv)))
#endif

/* ═══════════════════════════════════════════════════════════════════════════
 * Phase-macro definitions
 *
 * Each macro expands inline inside a kernel (or kernelSpectralBody).
 * Variable names declared inside each macro:
 *   SPECTRAL_INDICES_GPU      → state, patIdx, pattern, matrix,
 *                               deltaPartialsByState, deltaPartialsByMatrix,
 *                               u, y
 *   SPECTRAL_COMMON_SMEM_GPU  → sBuf1, sBuf2, sDs1, sCs1, sNb1, sDs2, sCs2,
 *                               sNb2, sQ1, sQ2
 *   SPECTRAL_LOAD_PARTIALS1   → sP1
 *   SPECTRAL_LOAD_PARTIALS2   → sP2
 *   SPECTRAL_LOAD_SCALE       → sScale
 *   SPECTRAL_FROM_EIGEN_BOTH  → sum1, sum2
 * ═══════════════════════════════════════════════════════════════════════════*/

/* ── Direction of a product ─────────────────────────────────────────────────
 * Every kernel is built from products of a branch's P = V e^{Dt} V^{-1} with
 * a vector, in one of two directions, as on the CPU (forwardEigenBasis /
 * backwardEigenBasis):
 *   FORWARD:  P x   = V e^{Dt} V^{-1} x      (post-order children, pre-order sibling)
 *   BACKWARD: P^T x = V^{-T} e^{Dt}^T V^T x  (pre-order parent)
 * Each product is three steps: SPECTRAL_TO_EIGEN*, SPECTRAL_EXP* and
 * SPECTRAL_FROM_EIGEN*. Their DIRECTION argument selects the child's matrices
 * and the sign of the rotation, so a step cannot pair one direction's
 * matrices with the other's rotation. Child N's matrices are the kernel
 * parameters ievcN, evecN (forward) or evecTN, ievcTN (backward), stored so
 * that the thread for state k reads matrix row j at M[j * S + k]:
 *   forward:  to eigen  ievc  = dIevc,  ievc [j*S+k] = V^{-1}[k,j]
 *             from      evec  = dEvec,  evec [j*S+k] = V[k,j]
 *   backward: to eigen  evecT = dEvecT, evecT[j*S+k] = V[j,k]
 *             from      ievcT = dIevcT, ievcT[j*S+k] = V^{-1}[j,k]
 * e^{Dt} is diagonal except for a 2x2 block for each complex conjugate pair
 * (i, i + 1) with first eigenvalue a + bi, c = e^{at} cos(bt), s = e^{at} sin(bt):
 *   forward:  y_i = c u_i + s u_{i+1},  y_{i+1} = c u_{i+1} - s u_i
 *   backward: the same with s negated (e^{Dt}^T).
 * As on the CPU, pairs are found by position, not by the sign of b: the host
 * stores eigenValues[2S + k] = +1 for the first of a pair, -1 for the second
 * and 0 for a real eigenvalue. */
#define SPECTRAL_TO_EIGEN_MATRIX_FORWARD(N)     ievc##N
#define SPECTRAL_TO_EIGEN_MATRIX_BACKWARD(N)    evecT##N
#define SPECTRAL_FROM_EIGEN_MATRIX_FORWARD(N)   evec##N
#define SPECTRAL_FROM_EIGEN_MATRIX_BACKWARD(N)  ievcT##N
#define SPECTRAL_ROTATION_FORWARD               ((REAL) 1)
#define SPECTRAL_ROTATION_BACKWARD              ((REAL) -1)

/* ── Thread / pattern / category indices ────────────────────────────────── */
#define SPECTRAL_INDICES_GPU() \
    int state   = KW_LOCAL_ID_0; \
    int patIdx  = KW_LOCAL_ID_1; \
    int pattern = __umul24(KW_GROUP_ID_0, PATTERN_BLOCK_SIZE) + patIdx; \
    int matrix  = KW_GROUP_ID_1; \
    int deltaPartialsByState  = pattern * PADDED_STATE_COUNT; \
    int deltaPartialsByMatrix = matrix  * PADDED_STATE_COUNT * totalPatterns; \
    int u = state + deltaPartialsByState + deltaPartialsByMatrix; \
    int y = deltaPartialsByState + deltaPartialsByMatrix;

/* ── Shared memory always present in all variants ───────────────────────── */
/* sBuf1/2: scratch for the matrix blocks of child 1/2 (both peel loops).
 * sDs/sCs/sNb: child 1/2's e^{Dt} per eigenstate, see SPECTRAL_EXP_TERMS_GPU.
 * sQ1/2: child 1/2's vector in the eigen basis. */
#define SPECTRAL_COMMON_SMEM_GPU() \
    KW_LOCAL_MEM REAL sBuf1[BLOCK_PEELING_SIZE][PADDED_STATE_COUNT]; \
    KW_LOCAL_MEM REAL sBuf2[BLOCK_PEELING_SIZE][PADDED_STATE_COUNT]; \
    KW_LOCAL_MEM REAL sDs1[PADDED_STATE_COUNT]; \
    KW_LOCAL_MEM REAL sCs1[PADDED_STATE_COUNT]; \
    KW_LOCAL_MEM int  sNb1[PADDED_STATE_COUNT]; \
    KW_LOCAL_MEM REAL sDs2[PADDED_STATE_COUNT]; \
    KW_LOCAL_MEM REAL sCs2[PADDED_STATE_COUNT]; \
    KW_LOCAL_MEM int  sNb2[PADDED_STATE_COUNT]; \
    KW_LOCAL_MEM REAL sQ1[PATTERN_BLOCK_SIZE][PADDED_STATE_COUNT]; \
    KW_LOCAL_MEM REAL sQ2[PATTERN_BLOCK_SIZE][PADDED_STATE_COUNT];

/* ── Input partial loaders (Partials children only) ─────────────────────── */
#define SPECTRAL_LOAD_PARTIALS1_GPU() \
    KW_LOCAL_MEM REAL sP1[PATTERN_BLOCK_SIZE][PADDED_STATE_COUNT]; \
    if (pattern < totalPatterns) \
        sP1[patIdx][state] = partials1[y + state]; \
    else \
        sP1[patIdx][state] = (REAL)0;

#define SPECTRAL_LOAD_PARTIALS2_GPU() \
    KW_LOCAL_MEM REAL sP2[PATTERN_BLOCK_SIZE][PADDED_STATE_COUNT]; \
    if (pattern < totalPatterns) \
        sP2[patIdx][state] = partials2[y + state]; \
    else \
        sP2[patIdx][state] = (REAL)0;

/* ── Pre-computed scaling denominators (scaling variants only) ───────────── */
#define SPECTRAL_LOAD_SCALE_GPU() \
    KW_LOCAL_MEM REAL sScale[PATTERN_BLOCK_SIZE]; \
    if (patIdx == 0 && state < PATTERN_BLOCK_SIZE) \
        sScale[state] = scalingFactors[KW_GROUP_ID_0 * PATTERN_BLOCK_SIZE + state];

/* ── e^{Dt} of child N for this block's rate category ───────────────────── */
/* patIdx-0 threads, one per eigenstate k. eigenValuesN is [real parts |
 * imaginary parts | pair positions]; distancesN[matrix] = branch length *
 * category rate. The forward rotation of every eigenstate is then
 *   y_k = sDs[k] u_k + sCs[k] u_{sNb[k]}
 * with sDs = c - 1 (as e^{at} - 1 - 2 e^{at} sin(bt/2)^2, for the reason given
 * at SPECTRAL_X_PARTIALS), sCs = s for the first of a pair, -s for the second and 0 for
 * a real eigenvalue, and sNb[k] the other eigenstate of k's pair (k itself if
 * real). Both eigenstates of a pair take a and b from the first, as on the
 * CPU. No fence: the steps that read these start with one. */
#define SPECTRAL_EXP_TERMS_GPU(N) \
    if (patIdx == 0) { \
        const int  pos   = (int) eigenValues##N[2 * PADDED_STATE_COUNT + state]; \
        const int  first = (pos < 0) ? state - 1 : state; \
        const REAL t     = distances##N[matrix]; \
        const REAL em1   = expm1(eigenValues##N[first] * t); \
        REAL cv, sv; /* of bt / 2 */ \
        SPECTRAL_SINCOS((REAL) 0.5 * eigenValues##N[PADDED_STATE_COUNT + first] * t, sv, cv); \
        const REAL es    = (REAL) 2 * sv * (em1 + (REAL) 1); \
        sDs##N[state] = em1 - es * sv; \
        sCs##N[state] = (REAL) pos * es * cv; \
        sNb##N[state] = state + pos; \
    }

/* ── To the eigen basis: sQN = A X, block-peeled ───────────────────────── */
/* A = V^{-1} (FORWARD) or V^T (BACKWARD) of child N, through sBufN.
 * X: sP1, sP2, or another child's sQ holding an intermediate vector.
 * q[k] = Σ_j A[j*S + k] X[j]. Scoped in {} so q_loc does not collide across
 * consecutive invocations. Here and in the other peel loops, a block's rows
 * past the last pattern skip the FMAs (with one pattern, all but the first of
 * the PATTERN_BLOCK_SIZE rows): they still load their part of the matrix
 * blocks and reach every fence, and only their own rows of sQ (zeros) are
 * written; no other row reads them, and they write no global memory. */
#define SPECTRAL_TO_EIGEN_GPU(DIRECTION, N, X) \
    { \
        REAL q_loc = (REAL)0; \
        KW_NO_UNROLL \
        for (int i = 0; i < PADDED_STATE_COUNT; i += BLOCK_PEELING_SIZE) { \
            if (patIdx < BLOCK_PEELING_SIZE) \
                sBuf##N[patIdx][state] = SPECTRAL_TO_EIGEN_MATRIX_##DIRECTION(N)[(i + patIdx) * PADDED_STATE_COUNT + state]; \
            KW_LOCAL_FENCE; \
            if (pattern < totalPatterns) \
                for (int j = 0; j < BLOCK_PEELING_SIZE; j++) \
                    SPECTRAL_FMA(sBuf##N[j][state], X[patIdx][i + j], q_loc); \
            KW_LOCAL_FENCE; \
        } \
        sQ##N[patIdx][state] = q_loc; \
    }

/* ── To the eigen basis for a tip state: sQN = A e_s ────────────────────── */
/* A[s*S + k] = (A e_s)[k]: threads k = 0..S-1 read consecutive addresses.
 * A missing state (s >= PADDED_STATE_COUNT) is the all-ones vector, whose
 * product is the sum of A's rows. */
#define SPECTRAL_TO_EIGEN_STATES_GPU(DIRECTION, N, STATES_ARR) \
    { \
        REAL q_loc = (REAL)0; \
        if (pattern < totalPatterns) { \
            int s = (STATES_ARR)[pattern]; \
            if (s < PADDED_STATE_COUNT) { \
                q_loc = SPECTRAL_TO_EIGEN_MATRIX_##DIRECTION(N)[s * PADDED_STATE_COUNT + state]; \
            } else { \
                for (int j = 0; j < PADDED_STATE_COUNT; j++) \
                    q_loc += SPECTRAL_TO_EIGEN_MATRIX_##DIRECTION(N)[j * PADDED_STATE_COUNT + state]; \
            } \
        } \
        sQ##N[patIdx][state] = q_loc; \
    }

/* ── To the eigen basis for both children, fused ────────────────────────── */
/* Loads both children's blocks behind the same fences, halving the barrier
 * count relative to two SPECTRAL_TO_EIGEN_GPU. */
#define SPECTRAL_TO_EIGEN_BOTH_GPU(DIRECTION1, X1, DIRECTION2, X2) \
    { \
        REAL q_loc1 = (REAL)0, q_loc2 = (REAL)0; \
        KW_NO_UNROLL \
        for (int i = 0; i < PADDED_STATE_COUNT; i += BLOCK_PEELING_SIZE) { \
            if (patIdx < BLOCK_PEELING_SIZE) { \
                sBuf1[patIdx][state] = SPECTRAL_TO_EIGEN_MATRIX_##DIRECTION1(1)[(i + patIdx) * PADDED_STATE_COUNT + state]; \
                sBuf2[patIdx][state] = SPECTRAL_TO_EIGEN_MATRIX_##DIRECTION2(2)[(i + patIdx) * PADDED_STATE_COUNT + state]; \
            } \
            KW_LOCAL_FENCE; \
            if (pattern < totalPatterns) \
                for (int j = 0; j < BLOCK_PEELING_SIZE; j++) { \
                    SPECTRAL_FMA(sBuf1[j][state], X1[patIdx][i + j], q_loc1); \
                    SPECTRAL_FMA(sBuf2[j][state], X2[patIdx][i + j], q_loc2); \
                } \
            KW_LOCAL_FENCE; \
        } \
        sQ1[patIdx][state] = q_loc1; \
        sQ2[patIdx][state] = q_loc2; \
    }

/* ── e^{Dt} (FORWARD) or e^{Dt}^T (BACKWARD), in place on sQN ───────────── */
/* Fenced before (sQN and the e^{Dt} terms are written by other threads),
 * between the reads and the writes (the rotation of k reads its partner,
 * which another thread overwrites) and after. */
#define SPECTRAL_EXP_GPU(DIRECTION, N) \
    KW_LOCAL_FENCE; \
    { \
        const REAL y_loc = sDs##N[state] * sQ##N[patIdx][state] \
                         + SPECTRAL_ROTATION_##DIRECTION * sCs##N[state] * sQ##N[patIdx][sNb##N[state]]; \
        KW_LOCAL_FENCE; \
        sQ##N[patIdx][state] = y_loc; \
    } \
    KW_LOCAL_FENCE;

#define SPECTRAL_EXP_BOTH_GPU(DIRECTION1, DIRECTION2) \
    KW_LOCAL_FENCE; \
    { \
        const REAL y_loc1 = sDs1[state] * sQ1[patIdx][state] \
                          + SPECTRAL_ROTATION_##DIRECTION1 * sCs1[state] * sQ1[patIdx][sNb1[state]]; \
        const REAL y_loc2 = sDs2[state] * sQ2[patIdx][state] \
                          + SPECTRAL_ROTATION_##DIRECTION2 * sCs2[state] * sQ2[patIdx][sNb2[state]]; \
        KW_LOCAL_FENCE; \
        sQ1[patIdx][state] = y_loc1; \
        sQ2[patIdx][state] = y_loc2; \
    } \
    KW_LOCAL_FENCE;

/* ── x itself, which the products add ───────────────────────────────────── */
/* P x = x + V (e^{Dt} - I) V^{-1} x (P^T x likewise): V e^{Dt} V^{-1} x as it
 * stands loses the small entries of a short branch's product to cancellation.
 * x's own element, the X of SPECTRAL_FROM_EIGEN*: from local memory, or a tip
 * state's (all ones when missing). */
#define SPECTRAL_X_PARTIALS(X)  X[patIdx][state]
#define SPECTRAL_X_STATES(STATES_ARR) \
    ((pattern < totalPatterns && ((STATES_ARR)[pattern] == state || (STATES_ARR)[pattern] >= PADDED_STATE_COUNT)) ? (REAL)1 : (REAL)0)

/* ── From the eigen basis: SUM += X + (B sQN)[state], block-peeled ─── */
/* B = V (FORWARD) or V^{-T} (BACKWARD) of child N, through sBufN; SUM is the
 * caller's accumulator. Ends with a fence, so the caller may then overwrite
 * sQN. */
#define SPECTRAL_FROM_EIGEN_GPU(DIRECTION, N, SUM, X) \
    KW_NO_UNROLL \
    for (int i = 0; i < PADDED_STATE_COUNT; i += BLOCK_PEELING_SIZE) { \
        if (patIdx < BLOCK_PEELING_SIZE) \
            sBuf##N[patIdx][state] = SPECTRAL_FROM_EIGEN_MATRIX_##DIRECTION(N)[(i + patIdx) * PADDED_STATE_COUNT + state]; \
        KW_LOCAL_FENCE; \
        if (pattern < totalPatterns) \
            for (int j = 0; j < BLOCK_PEELING_SIZE; j++) \
                SPECTRAL_FMA(sBuf##N[j][state], sQ##N[patIdx][i + j], SUM); \
        KW_LOCAL_FENCE; \
    } \
    SUM += X;

/* Both children in one peel loop. Declares sum1, sum2 at function scope so
 * SPECTRAL_WRITE_*_GPU can use them. */
#define SPECTRAL_FROM_EIGEN_BOTH_GPU(DIRECTION1, X1, DIRECTION2, X2) \
    REAL sum1 = (REAL)0, sum2 = (REAL)0; \
    KW_NO_UNROLL \
    for (int i = 0; i < PADDED_STATE_COUNT; i += BLOCK_PEELING_SIZE) { \
        if (patIdx < BLOCK_PEELING_SIZE) { \
            sBuf1[patIdx][state] = SPECTRAL_FROM_EIGEN_MATRIX_##DIRECTION1(1)[(i + patIdx) * PADDED_STATE_COUNT + state]; \
            sBuf2[patIdx][state] = SPECTRAL_FROM_EIGEN_MATRIX_##DIRECTION2(2)[(i + patIdx) * PADDED_STATE_COUNT + state]; \
        } \
        KW_LOCAL_FENCE; \
        if (pattern < totalPatterns) \
            for (int j = 0; j < BLOCK_PEELING_SIZE; j++) { \
                SPECTRAL_FMA(sBuf1[j][state], sQ1[patIdx][i + j], sum1); \
                SPECTRAL_FMA(sBuf2[j][state], sQ2[patIdx][i + j], sum2); \
            } \
        KW_LOCAL_FENCE; \
    } \
    sum1 += X1; \
    sum2 += X2;

/* ── Output writers ─────────────────────────────────────────────────────── */
/* P x is computed as V (e^{Dt} (V^{-1} x)), so cancellation can leave small negative values; as the CPU's nonNegative
 * (BeagleCPUSpectralImpl.hpp), a degree-2 product is clamped at zero, by a comparison rather than fmax, so a NaN passes
 * through. */
#define SPECTRAL_NON_NEGATIVE(X)  (((X) < (REAL)0) ? (REAL)0 : (X))

#define SPECTRAL_WRITE_NO_SCALE_GPU() \
    if (pattern < totalPatterns) \
        partials3[u] = sum1 * sum2;

/* sScale is loaded before the fences of the products → valid here. */
#define SPECTRAL_WRITE_FIXED_SCALE_GPU() \
    if (pattern < totalPatterns) \
        partials3[u] = sum1 * sum2 * ((REAL)1 / sScale[patIdx]);

/* Auto-scaling: detect overflow/underflow per pattern, rescale if needed, and
 * write the per-pattern exponent to scalingFactors[matrix*totalPatterns+pattern]
 * as AUTO_SCALE_EXPONENT (16 bits in double precision).  Reuses sQ1[patIdx][*] (free after the last product) as
 * scratch for the per-pattern max-exponent reduction.
 * XOR-based tree reduction: at each stride _s, thread k merges with its XOR
 * partner k^_s when the partner has a higher index and is in-bounds.  After
 * ceil(log2(N)) steps, sQ1[patIdx][0] holds the global max.  Correct for all
 * PADDED_STATE_COUNT values (power-of-2 and non-power-of-2 alike). */
#define SPECTRAL_WRITE_AUTO_SCALE_GPU() \
    { \
        REAL tmpPartial = sum1 * sum2; \
        int  expTmp; \
        REAL sigTmp = frexp(tmpPartial, &expTmp); \
        sQ1[patIdx][state] = (REAL)( \
            (pattern < totalPatterns && abs(expTmp) > SCALING_EXPONENT_THRESHOLD) \
            ? expTmp : 0); \
        KW_LOCAL_FENCE; \
        for (int _s = 1; _s < PADDED_STATE_COUNT; _s <<= 1) { \
            int _p = state ^ _s; \
            if (_p > state && _p < PADDED_STATE_COUNT) \
                if (sQ1[patIdx][_p] > sQ1[patIdx][state]) \
                    sQ1[patIdx][state] = sQ1[patIdx][_p]; \
            KW_LOCAL_FENCE; \
        } \
        int maxExp = (int)sQ1[patIdx][0]; \
        if (pattern < totalPatterns) \
            partials3[u] = (maxExp != 0) \
                ? ldexp(sigTmp, expTmp - maxExp) \
                : tmpPartial; \
        if (state == 0 && pattern < totalPatterns) \
            scalingFactors[matrix * totalPatterns + pattern] = (AUTO_SCALE_EXPONENT)maxExp; \
    }

/* ═══════════════════════════════════════════════════════════════════════════
 * MODEL A — Generic device function using #ifdef to emulate templates.
 *
 * CUDA only: OpenCL forbids __local declarations inside non-kernel functions
 * (KW_DEVICE_FUNC expands to nothing in OpenCL, making this a plain C
 * function).  The named KW_GLOBAL_KERNEL functions in Model B cover all six
 * variants for OpenCL.
 *
 * Set defines before compilation to select a specialisation:
 *
 *   Combination                         defines to set
 *   ─────────────────────────────────────────────────────────────────
 *   PartialsPartials / no  scaling      (none)
 *   PartialsPartials / fixed scaling    SPECTRAL_USE_SCALING
 *   StatesPartials   / no  scaling      SPECTRAL_CHILD1_STATES
 *   StatesPartials   / fixed scaling    SPECTRAL_CHILD1_STATES  SPECTRAL_USE_SCALING
 *   StatesStates     / no  scaling      SPECTRAL_CHILD1_STATES  SPECTRAL_CHILD2_STATES
 *   StatesStates     / fixed scaling    SPECTRAL_CHILD1_STATES  SPECTRAL_CHILD2_STATES  SPECTRAL_USE_SCALING
 *
 * Both partials* and states* pointers are always present in the signature;
 * the unused pointer is passed as NULL by the caller and is never dereferenced
 * thanks to the #ifdef guards eliminating its use at compile time.
 * ═══════════════════════════════════════════════════════════════════════════*/
#ifdef CUDA
KW_DEVICE_FUNC void kernelSpectralBody(
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials1,    /* NULL if CHILD1_STATES */
        KW_GLOBAL_VAR int*  KW_RESTRICT states1,      /* NULL if !CHILD1_STATES */
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials2,    /* NULL if CHILD2_STATES */
        KW_GLOBAL_VAR int*  KW_RESTRICT states2,      /* NULL if !CHILD2_STATES */
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials3,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievc1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evec1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT eigenValues1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT distances1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievc2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evec2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT eigenValues2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT distances2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT scalingFactors, /* NULL if !USE_SCALING */
        int totalPatterns) {

    SPECTRAL_INDICES_GPU()
    SPECTRAL_COMMON_SMEM_GPU()

    /* Load input partials — omitted by preprocessor for States children,
     * eliminating both the shared memory and the global-memory read. */
#ifndef SPECTRAL_CHILD1_STATES
    SPECTRAL_LOAD_PARTIALS1_GPU()
#endif
#ifndef SPECTRAL_CHILD2_STATES
    SPECTRAL_LOAD_PARTIALS2_GPU()
#endif
#ifdef SPECTRAL_USE_SCALING
    SPECTRAL_LOAD_SCALE_GPU()
#endif

    SPECTRAL_EXP_TERMS_GPU(1)
    SPECTRAL_EXP_TERMS_GPU(2)

    /* To the eigen basis, forward.
     * PP case fuses both children into one peel loop (half the barriers).
     * SP/SS cases fall through to single-child macros. */
#if !defined(SPECTRAL_CHILD1_STATES) && !defined(SPECTRAL_CHILD2_STATES)
    SPECTRAL_TO_EIGEN_BOTH_GPU(FORWARD, sP1, FORWARD, sP2)
#else
    #ifdef SPECTRAL_CHILD1_STATES
        SPECTRAL_TO_EIGEN_STATES_GPU(FORWARD, 1, states1)
    #else
        SPECTRAL_TO_EIGEN_GPU(FORWARD, 1, sP1)
    #endif
    #ifdef SPECTRAL_CHILD2_STATES
        SPECTRAL_TO_EIGEN_STATES_GPU(FORWARD, 2, states2)
    #else
        SPECTRAL_TO_EIGEN_GPU(FORWARD, 2, sP2)
    #endif
#endif

    SPECTRAL_EXP_BOTH_GPU(FORWARD, FORWARD)
#ifdef SPECTRAL_CHILD1_STATES
    const REAL x1 = SPECTRAL_X_STATES(states1);
#else
    const REAL x1 = SPECTRAL_X_PARTIALS(sP1);
#endif
#ifdef SPECTRAL_CHILD2_STATES
    const REAL x2 = SPECTRAL_X_STATES(states2);
#else
    const REAL x2 = SPECTRAL_X_PARTIALS(sP2);
#endif
    SPECTRAL_FROM_EIGEN_BOTH_GPU(FORWARD, x1, FORWARD, x2)   /* declares sum1, sum2 */

#ifdef SPECTRAL_USE_SCALING
    SPECTRAL_WRITE_FIXED_SCALE_GPU()
#else
    SPECTRAL_WRITE_NO_SCALE_GPU()
#endif
}
#endif /* CUDA */

/* ═══════════════════════════════════════════════════════════════════════════
 * MODEL B — Named KW_GLOBAL_KERNEL functions, single-compilation model.
 *
 * Each kernel invokes the phase macros directly so that all variants
 * coexist in one translation unit / OpenCL program object.  Each kernel has
 * a type-specific parameter list (no superfluous null pointers in the API).
 * ═══════════════════════════════════════════════════════════════════════════*/

/* ── PartialsPartials ──────────────────────────────────────────────────── */
/* Post-order: dest = (P_1 x_1) ⊙ (P_2 x_2), both forward. */

KW_GLOBAL_KERNEL void kernelPartialsPartialsNoScaleSpectral(
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials3,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievc1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evec1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT eigenValues1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT distances1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievc2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evec2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT eigenValues2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT distances2,
        int totalPatterns) {
    SPECTRAL_INDICES_GPU()
    SPECTRAL_COMMON_SMEM_GPU()
    SPECTRAL_LOAD_PARTIALS1_GPU()
    SPECTRAL_LOAD_PARTIALS2_GPU()
    SPECTRAL_EXP_TERMS_GPU(1)
    SPECTRAL_EXP_TERMS_GPU(2)
    SPECTRAL_TO_EIGEN_BOTH_GPU(FORWARD, sP1, FORWARD, sP2)
    SPECTRAL_EXP_BOTH_GPU(FORWARD, FORWARD)
    SPECTRAL_FROM_EIGEN_BOTH_GPU(FORWARD, SPECTRAL_X_PARTIALS(sP1), FORWARD, SPECTRAL_X_PARTIALS(sP2))
    SPECTRAL_WRITE_NO_SCALE_GPU()
}

KW_GLOBAL_KERNEL void kernelPartialsPartialsFixedScaleSpectral(
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials3,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievc1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evec1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT eigenValues1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT distances1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievc2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evec2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT eigenValues2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT distances2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT scalingFactors,
        int totalPatterns) {
    SPECTRAL_INDICES_GPU()
    SPECTRAL_COMMON_SMEM_GPU()
    SPECTRAL_LOAD_PARTIALS1_GPU()
    SPECTRAL_LOAD_PARTIALS2_GPU()
    SPECTRAL_LOAD_SCALE_GPU()
    SPECTRAL_EXP_TERMS_GPU(1)
    SPECTRAL_EXP_TERMS_GPU(2)
    SPECTRAL_TO_EIGEN_BOTH_GPU(FORWARD, sP1, FORWARD, sP2)
    SPECTRAL_EXP_BOTH_GPU(FORWARD, FORWARD)
    SPECTRAL_FROM_EIGEN_BOTH_GPU(FORWARD, SPECTRAL_X_PARTIALS(sP1), FORWARD, SPECTRAL_X_PARTIALS(sP2))
    SPECTRAL_WRITE_FIXED_SCALE_GPU()
}

/* ── StatesPartials ────────────────────────────────────────────────────── */
/* Convention: the States (tip) child is always child 1; caller swaps when
 * the partials child is child 1 in the tree traversal. */

KW_GLOBAL_KERNEL void kernelStatesPartialsNoScaleSpectral(
        KW_GLOBAL_VAR int*  KW_RESTRICT states1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials3,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievc1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evec1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT eigenValues1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT distances1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievc2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evec2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT eigenValues2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT distances2,
        int totalPatterns) {
    SPECTRAL_INDICES_GPU()
    SPECTRAL_COMMON_SMEM_GPU()
    SPECTRAL_LOAD_PARTIALS2_GPU()   /* no sP1: child 1 is States */
    SPECTRAL_EXP_TERMS_GPU(1)
    SPECTRAL_EXP_TERMS_GPU(2)
    SPECTRAL_TO_EIGEN_STATES_GPU(FORWARD, 1, states1)
    SPECTRAL_TO_EIGEN_GPU(FORWARD, 2, sP2)
    SPECTRAL_EXP_BOTH_GPU(FORWARD, FORWARD)
    SPECTRAL_FROM_EIGEN_BOTH_GPU(FORWARD, SPECTRAL_X_STATES(states1), FORWARD, SPECTRAL_X_PARTIALS(sP2))
    SPECTRAL_WRITE_NO_SCALE_GPU()
}

KW_GLOBAL_KERNEL void kernelStatesPartialsFixedScaleSpectral(
        KW_GLOBAL_VAR int*  KW_RESTRICT states1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials3,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievc1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evec1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT eigenValues1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT distances1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievc2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evec2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT eigenValues2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT distances2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT scalingFactors,
        int totalPatterns) {
    SPECTRAL_INDICES_GPU()
    SPECTRAL_COMMON_SMEM_GPU()
    SPECTRAL_LOAD_PARTIALS2_GPU()
    SPECTRAL_LOAD_SCALE_GPU()
    SPECTRAL_EXP_TERMS_GPU(1)
    SPECTRAL_EXP_TERMS_GPU(2)
    SPECTRAL_TO_EIGEN_STATES_GPU(FORWARD, 1, states1)
    SPECTRAL_TO_EIGEN_GPU(FORWARD, 2, sP2)
    SPECTRAL_EXP_BOTH_GPU(FORWARD, FORWARD)
    SPECTRAL_FROM_EIGEN_BOTH_GPU(FORWARD, SPECTRAL_X_STATES(states1), FORWARD, SPECTRAL_X_PARTIALS(sP2))
    SPECTRAL_WRITE_FIXED_SCALE_GPU()
}

/* ── StatesStates ──────────────────────────────────────────────────────── */
/* No sP1 or sP2 needed; sBuf1/sBuf2 are used only from the eigen basis. */

KW_GLOBAL_KERNEL void kernelStatesStatesNoScaleSpectral(
        KW_GLOBAL_VAR int*  KW_RESTRICT states1,
        KW_GLOBAL_VAR int*  KW_RESTRICT states2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials3,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievc1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evec1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT eigenValues1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT distances1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievc2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evec2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT eigenValues2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT distances2,
        int totalPatterns) {
    SPECTRAL_INDICES_GPU()
    SPECTRAL_COMMON_SMEM_GPU()      /* no LOAD_PARTIALS: both children are States */
    SPECTRAL_EXP_TERMS_GPU(1)
    SPECTRAL_EXP_TERMS_GPU(2)
    SPECTRAL_TO_EIGEN_STATES_GPU(FORWARD, 1, states1)
    SPECTRAL_TO_EIGEN_STATES_GPU(FORWARD, 2, states2)
    SPECTRAL_EXP_BOTH_GPU(FORWARD, FORWARD)
    SPECTRAL_FROM_EIGEN_BOTH_GPU(FORWARD, SPECTRAL_X_STATES(states1), FORWARD, SPECTRAL_X_STATES(states2))
    SPECTRAL_WRITE_NO_SCALE_GPU()
}

KW_GLOBAL_KERNEL void kernelStatesStatesFixedScaleSpectral(
        KW_GLOBAL_VAR int*  KW_RESTRICT states1,
        KW_GLOBAL_VAR int*  KW_RESTRICT states2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials3,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievc1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evec1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT eigenValues1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT distances1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievc2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evec2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT eigenValues2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT distances2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT scalingFactors,
        int totalPatterns) {
    SPECTRAL_INDICES_GPU()
    SPECTRAL_COMMON_SMEM_GPU()
    SPECTRAL_LOAD_SCALE_GPU()
    SPECTRAL_EXP_TERMS_GPU(1)
    SPECTRAL_EXP_TERMS_GPU(2)
    SPECTRAL_TO_EIGEN_STATES_GPU(FORWARD, 1, states1)
    SPECTRAL_TO_EIGEN_STATES_GPU(FORWARD, 2, states2)
    SPECTRAL_EXP_BOTH_GPU(FORWARD, FORWARD)
    SPECTRAL_FROM_EIGEN_BOTH_GPU(FORWARD, SPECTRAL_X_STATES(states1), FORWARD, SPECTRAL_X_STATES(states2))
    SPECTRAL_WRITE_FIXED_SCALE_GPU()
}

/* ── PartialsPartials / auto-scaling ───────────────────────────────────── */

KW_GLOBAL_KERNEL void kernelPartialsPartialsAutoScaleSpectral(
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials3,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievc1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evec1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT eigenValues1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT distances1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievc2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evec2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT eigenValues2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT distances2,
        KW_GLOBAL_VAR AUTO_SCALE_EXPONENT* KW_RESTRICT scalingFactors,
        int totalPatterns) {
    SPECTRAL_INDICES_GPU()
    SPECTRAL_COMMON_SMEM_GPU()
    SPECTRAL_LOAD_PARTIALS1_GPU()
    SPECTRAL_LOAD_PARTIALS2_GPU()
    SPECTRAL_EXP_TERMS_GPU(1)
    SPECTRAL_EXP_TERMS_GPU(2)
    SPECTRAL_TO_EIGEN_BOTH_GPU(FORWARD, sP1, FORWARD, sP2)
    SPECTRAL_EXP_BOTH_GPU(FORWARD, FORWARD)
    SPECTRAL_FROM_EIGEN_BOTH_GPU(FORWARD, SPECTRAL_X_PARTIALS(sP1), FORWARD, SPECTRAL_X_PARTIALS(sP2))
    SPECTRAL_WRITE_AUTO_SCALE_GPU()
}

/* ── Growing (pre-order) kernels ─────────────────────────────────────────
 *
 * partials1 = the parent's pre-order partials, which go BACKWARD through
 *             branch 1 (evecT1 = dEvecT, ievcT1 = dIevcT);
 * child 2   = the sibling (partials2 or states2), which goes FORWARD through
 *             branch 2 (ievc2 = dIevc, evec2 = dEvec).
 *
 *   BOTTOM:        dest = P_1^T (p_par ⊙ P_2 x_sib)
 *   TOP, NotRoot:  dest = (P_1^T p_par) ⊙ (P_2 x_sib)
 *   TOP, Root:     dest = p_root ⊙ (P_2 x_sib)   (no branch 1)
 * ────────────────────────────────────────────────────────────────────────── */

KW_GLOBAL_KERNEL void kernelPartialsPartialsGrowingSpectral(
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials3,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evecT1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievcT1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT eigenValues1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT distances1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievc2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evec2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT eigenValues2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT distances2,
        int totalPatterns) {
    SPECTRAL_INDICES_GPU()
    SPECTRAL_COMMON_SMEM_GPU()
    SPECTRAL_LOAD_PARTIALS1_GPU()           /* sP1 = parent pre-order */
    SPECTRAL_LOAD_PARTIALS2_GPU()           /* sP2 = sibling post-order */
    SPECTRAL_EXP_TERMS_GPU(1)
    SPECTRAL_EXP_TERMS_GPU(2)
    SPECTRAL_TO_EIGEN_GPU(FORWARD, 2, sP2)
    SPECTRAL_EXP_GPU(FORWARD, 2)
    {
        REAL sibling = (REAL)0;
        SPECTRAL_FROM_EIGEN_GPU(FORWARD, 2, sibling, SPECTRAL_X_PARTIALS(sP2))
        sQ2[patIdx][state] = sibling * sP1[patIdx][state];   /* p_par ⊙ P_2 x_sib */
    }
    SPECTRAL_TO_EIGEN_GPU(BACKWARD, 1, sQ2)
    SPECTRAL_EXP_GPU(BACKWARD, 1)
    {
        REAL sum = (REAL)0;
        SPECTRAL_FROM_EIGEN_GPU(BACKWARD, 1, sum, SPECTRAL_X_PARTIALS(sQ2))
        if (pattern < totalPatterns)
            partials3[u] = sum;
    }
}

KW_GLOBAL_KERNEL void kernelPartialsStatesGrowingSpectral(
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials1,
        KW_GLOBAL_VAR int*  KW_RESTRICT states2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials3,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evecT1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievcT1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT eigenValues1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT distances1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievc2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evec2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT eigenValues2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT distances2,
        int totalPatterns) {
    SPECTRAL_INDICES_GPU()
    SPECTRAL_COMMON_SMEM_GPU()
    SPECTRAL_LOAD_PARTIALS1_GPU()           /* sP1 = parent pre-order */
    SPECTRAL_EXP_TERMS_GPU(1)
    SPECTRAL_EXP_TERMS_GPU(2)
    SPECTRAL_TO_EIGEN_STATES_GPU(FORWARD, 2, states2)
    SPECTRAL_EXP_GPU(FORWARD, 2)
    {
        REAL sibling = (REAL)0;
        SPECTRAL_FROM_EIGEN_GPU(FORWARD, 2, sibling, SPECTRAL_X_STATES(states2))
        sQ2[patIdx][state] = sibling * sP1[patIdx][state];   /* p_par ⊙ P_2 e_s */
    }
    SPECTRAL_TO_EIGEN_GPU(BACKWARD, 1, sQ2)
    SPECTRAL_EXP_GPU(BACKWARD, 1)
    {
        REAL sum = (REAL)0;
        SPECTRAL_FROM_EIGEN_GPU(BACKWARD, 1, sum, SPECTRAL_X_PARTIALS(sQ2))
        if (pattern < totalPatterns)
            partials3[u] = sum;
    }
}

KW_GLOBAL_KERNEL void kernelPartialsPartialsGrowingTopSpectral(
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials3,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evecT1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievcT1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT eigenValues1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT distances1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievc2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evec2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT eigenValues2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT distances2,
        int totalPatterns) {
    SPECTRAL_INDICES_GPU()
    SPECTRAL_COMMON_SMEM_GPU()
    SPECTRAL_LOAD_PARTIALS1_GPU()           /* sP1 = parent pre-order */
    SPECTRAL_LOAD_PARTIALS2_GPU()           /* sP2 = sibling post-order */
    SPECTRAL_EXP_TERMS_GPU(1)
    SPECTRAL_EXP_TERMS_GPU(2)
    SPECTRAL_TO_EIGEN_BOTH_GPU(BACKWARD, sP1, FORWARD, sP2)
    SPECTRAL_EXP_BOTH_GPU(BACKWARD, FORWARD)
    SPECTRAL_FROM_EIGEN_BOTH_GPU(BACKWARD, SPECTRAL_X_PARTIALS(sP1), FORWARD, SPECTRAL_X_PARTIALS(sP2))
    SPECTRAL_WRITE_NO_SCALE_GPU()           /* (P_1^T p_par) ⊙ (P_2 p_sib) */
}

KW_GLOBAL_KERNEL void kernelPartialsStatesGrowingTopSpectral(
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials1,
        KW_GLOBAL_VAR int*  KW_RESTRICT states2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials3,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evecT1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievcT1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT eigenValues1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT distances1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievc2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evec2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT eigenValues2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT distances2,
        int totalPatterns) {
    SPECTRAL_INDICES_GPU()
    SPECTRAL_COMMON_SMEM_GPU()
    SPECTRAL_LOAD_PARTIALS1_GPU()           /* sP1 = parent pre-order */
    SPECTRAL_EXP_TERMS_GPU(1)
    SPECTRAL_EXP_TERMS_GPU(2)
    SPECTRAL_TO_EIGEN_GPU(BACKWARD, 1, sP1)
    SPECTRAL_TO_EIGEN_STATES_GPU(FORWARD, 2, states2)
    SPECTRAL_EXP_BOTH_GPU(BACKWARD, FORWARD)
    SPECTRAL_FROM_EIGEN_BOTH_GPU(BACKWARD, SPECTRAL_X_PARTIALS(sP1), FORWARD, SPECTRAL_X_STATES(states2))
    SPECTRAL_WRITE_NO_SCALE_GPU()           /* (P_1^T p_par) ⊙ (P_2 e_s) */
}

KW_GLOBAL_KERNEL void kernelPartialsPartialsGrowingTopRootSpectral(
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials3,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievc2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evec2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT eigenValues2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT distances2,
        int totalPatterns) {
    SPECTRAL_INDICES_GPU()
    SPECTRAL_COMMON_SMEM_GPU()
    SPECTRAL_LOAD_PARTIALS1_GPU()           /* sP1 = root pre-order (Hadamard factor) */
    SPECTRAL_LOAD_PARTIALS2_GPU()
    SPECTRAL_EXP_TERMS_GPU(2)
    SPECTRAL_TO_EIGEN_GPU(FORWARD, 2, sP2)
    SPECTRAL_EXP_GPU(FORWARD, 2)
    {
        REAL sibling = (REAL)0;
        SPECTRAL_FROM_EIGEN_GPU(FORWARD, 2, sibling, SPECTRAL_X_PARTIALS(sP2))
        if (pattern < totalPatterns)
            partials3[u] = sibling * sP1[patIdx][state];
    }
}

KW_GLOBAL_KERNEL void kernelPartialsStatesGrowingTopRootSpectral(
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials1,
        KW_GLOBAL_VAR int*  KW_RESTRICT states2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials3,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievc2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evec2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT eigenValues2,
        KW_GLOBAL_VAR REAL* KW_RESTRICT distances2,
        int totalPatterns) {
    SPECTRAL_INDICES_GPU()
    SPECTRAL_COMMON_SMEM_GPU()
    SPECTRAL_LOAD_PARTIALS1_GPU()           /* sP1 = root pre-order (Hadamard factor) */
    SPECTRAL_EXP_TERMS_GPU(2)
    SPECTRAL_TO_EIGEN_STATES_GPU(FORWARD, 2, states2)
    SPECTRAL_EXP_GPU(FORWARD, 2)
    {
        REAL sibling = (REAL)0;
        SPECTRAL_FROM_EIGEN_GPU(FORWARD, 2, sibling, SPECTRAL_X_STATES(states2))
        if (pattern < totalPatterns)
            partials3[u] = sibling * sP1[patIdx][state];
    }
}

/* ── Degree 2 (one child: BEAGLE_OP_NONE as child 2 or as the sibling) ─────
 * As CPU-Spectral's calcDegree2Partials and calcDegree2PrePartials:
 *   post-order:  dest = max(P_1 x_1, 0)      FORWARD; x_1 partials, or a tip state
 *   pre-order:   dest = max(P_1^T p_par, 0)  BACKWARD; BOTTOM and TOP alike
 * FixedScale divides by the pattern's factor. AUTO leaves a degree-2 node unscaled,
 * so there is no AutoScale kernel. With no branch the host copies p_par.
 * ────────────────────────────────────────────────────────────────────────── */

KW_GLOBAL_KERNEL void kernelPartialsDegree2NoScaleSpectral(
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials3,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievc1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evec1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT eigenValues1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT distances1,
        int totalPatterns) {
    SPECTRAL_INDICES_GPU()
    SPECTRAL_COMMON_SMEM_GPU()
    SPECTRAL_LOAD_PARTIALS1_GPU()
    SPECTRAL_EXP_TERMS_GPU(1)
    SPECTRAL_TO_EIGEN_GPU(FORWARD, 1, sP1)
    SPECTRAL_EXP_GPU(FORWARD, 1)
    {
        REAL sum = (REAL)0;
        SPECTRAL_FROM_EIGEN_GPU(FORWARD, 1, sum, SPECTRAL_X_PARTIALS(sP1))
        if (pattern < totalPatterns)
            partials3[u] = SPECTRAL_NON_NEGATIVE(sum);
    }
}

KW_GLOBAL_KERNEL void kernelPartialsDegree2FixedScaleSpectral(
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials3,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievc1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evec1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT eigenValues1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT distances1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT scalingFactors,
        int totalPatterns) {
    SPECTRAL_INDICES_GPU()
    SPECTRAL_COMMON_SMEM_GPU()
    SPECTRAL_LOAD_PARTIALS1_GPU()
    SPECTRAL_LOAD_SCALE_GPU()
    SPECTRAL_EXP_TERMS_GPU(1)
    SPECTRAL_TO_EIGEN_GPU(FORWARD, 1, sP1)
    SPECTRAL_EXP_GPU(FORWARD, 1)
    {
        REAL sum = (REAL)0;
        SPECTRAL_FROM_EIGEN_GPU(FORWARD, 1, sum, SPECTRAL_X_PARTIALS(sP1))
        if (pattern < totalPatterns)
            partials3[u] = SPECTRAL_NON_NEGATIVE(sum) * ((REAL)1 / sScale[patIdx]);
    }
}

KW_GLOBAL_KERNEL void kernelStatesDegree2NoScaleSpectral(
        KW_GLOBAL_VAR int*  KW_RESTRICT states1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials3,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievc1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evec1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT eigenValues1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT distances1,
        int totalPatterns) {
    SPECTRAL_INDICES_GPU()
    SPECTRAL_COMMON_SMEM_GPU()
    SPECTRAL_EXP_TERMS_GPU(1)
    SPECTRAL_TO_EIGEN_STATES_GPU(FORWARD, 1, states1)
    SPECTRAL_EXP_GPU(FORWARD, 1)
    {
        REAL sum = (REAL)0;
        SPECTRAL_FROM_EIGEN_GPU(FORWARD, 1, sum, SPECTRAL_X_STATES(states1))
        if (pattern < totalPatterns)
            partials3[u] = SPECTRAL_NON_NEGATIVE(sum);
    }
}

KW_GLOBAL_KERNEL void kernelStatesDegree2FixedScaleSpectral(
        KW_GLOBAL_VAR int*  KW_RESTRICT states1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials3,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievc1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evec1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT eigenValues1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT distances1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT scalingFactors,
        int totalPatterns) {
    SPECTRAL_INDICES_GPU()
    SPECTRAL_COMMON_SMEM_GPU()
    SPECTRAL_LOAD_SCALE_GPU()
    SPECTRAL_EXP_TERMS_GPU(1)
    SPECTRAL_TO_EIGEN_STATES_GPU(FORWARD, 1, states1)
    SPECTRAL_EXP_GPU(FORWARD, 1)
    {
        REAL sum = (REAL)0;
        SPECTRAL_FROM_EIGEN_GPU(FORWARD, 1, sum, SPECTRAL_X_STATES(states1))
        if (pattern < totalPatterns)
            partials3[u] = SPECTRAL_NON_NEGATIVE(sum) * ((REAL)1 / sScale[patIdx]);
    }
}

KW_GLOBAL_KERNEL void kernelPartialsDegree2GrowingSpectral(
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials3,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evecT1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievcT1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT eigenValues1,
        KW_GLOBAL_VAR REAL* KW_RESTRICT distances1,
        int totalPatterns) {
    SPECTRAL_INDICES_GPU()
    SPECTRAL_COMMON_SMEM_GPU()
    SPECTRAL_LOAD_PARTIALS1_GPU()           /* sP1 = parent pre-order */
    SPECTRAL_EXP_TERMS_GPU(1)
    SPECTRAL_TO_EIGEN_GPU(BACKWARD, 1, sP1)
    SPECTRAL_EXP_GPU(BACKWARD, 1)
    {
        REAL sum = (REAL)0;
        SPECTRAL_FROM_EIGEN_GPU(BACKWARD, 1, sum, SPECTRAL_X_PARTIALS(sP1))
        if (pattern < totalPatterns)
            partials3[u] = SPECTRAL_NON_NEGATIVE(sum);
    }
}

/* A pre-order operation's read scale factors (beagleUpdatePrePartials_v5), after its own launch */
KW_GLOBAL_KERNEL void kernelPartialsDivideSpectral(
        KW_GLOBAL_VAR REAL* KW_RESTRICT partials3,
        KW_GLOBAL_VAR REAL* KW_RESTRICT scalingFactors,
        int totalPatterns) {
    SPECTRAL_INDICES_GPU()
    if (pattern < totalPatterns)
        partials3[u] *= ((REAL)1 / scalingFactors[pattern]);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * Level-batched traversals (BeagleGPUSpectralImpl::updatePartials and
 * updatePrePartials)
 *
 * The host groups a traversal's operations into levels, none of whose
 * operations reads or writes a buffer another of them writes, and launches a
 * level's operations of one kind as one grid, grid.z = its operations: the
 * blocks at KW_GROUP_ID_2 take record queueStart + KW_GROUP_ID_2 of levelQueue
 * (SPECTRAL_LEVEL_QUEUE_STRIDE, GPUImplDefs.h): the buffers' slots and the
 * other pools' offsets. Each kernel takes, block by block, the steps of the per-operation
 * kernels named above it, chosen by the record's flags (the same in a block):
 * so it computes what they compute, in the same order.
 * ═══════════════════════════════════════════════════════════════════════════*/

#define SPECTRAL_LEVEL_RECORD_GPU() \
    KW_GLOBAL_VAR const unsigned int* rec = levelQueue + (queueStart + KW_GROUP_ID_2) * SPECTRAL_LEVEL_QUEUE_STRIDE; \
    const unsigned int flags = rec[9];

/* sPN as SPECTRAL_LOAD_PARTIALSN_GPU, loaded only when LOAD (a child's states leave it unused) */
#define SPECTRAL_LOAD_PARTIALS_IF_GPU(N, LOAD) \
    KW_LOCAL_MEM REAL sP##N[PATTERN_BLOCK_SIZE][PADDED_STATE_COUNT]; \
    if (LOAD) { \
        if (pattern < totalPatterns) \
            sP##N[patIdx][state] = partials##N[y + state]; \
        else \
            sP##N[patIdx][state] = (REAL)0; \
    }

/* Post-order, as kernel{PartialsPartials,StatesPartials,StatesStates}{NoScale,FixedScale}Spectral: either child may be
 * a tip's states (those kernels put it first; the product of the two sums is the same) */
KW_GLOBAL_KERNEL void kernelPruningLevel(
        KW_GLOBAL_VAR REAL* KW_RESTRICT partialsOrigin,
        KW_GLOBAL_VAR int*  KW_RESTRICT statesOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievcOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evecOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evalOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT distOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT scaleOrigin,
        KW_GLOBAL_VAR unsigned int* KW_RESTRICT levelQueue,
        int queueStart,
        int totalPatterns,
        int partialsStride,
        int statesStride) {
    SPECTRAL_LEVEL_RECORD_GPU()
    const bool child1States = (flags & SPECTRAL_LEVEL_CHILD1_STATES) != 0u;
    const bool child2States = (flags & SPECTRAL_LEVEL_CHILD2_STATES) != 0u;
    const bool fixedScale   = (flags & SPECTRAL_LEVEL_FIXED_SCALE) != 0u;
    KW_GLOBAL_VAR REAL* partials1      = partialsOrigin + POOL_SLOT(rec[0], partialsStride);
    KW_GLOBAL_VAR int*  states1        = statesOrigin   + POOL_SLOT(rec[0], statesStride);
    KW_GLOBAL_VAR REAL* partials2      = partialsOrigin + POOL_SLOT(rec[1], partialsStride);
    KW_GLOBAL_VAR int*  states2        = statesOrigin   + POOL_SLOT(rec[1], statesStride);
    KW_GLOBAL_VAR REAL* partials3      = partialsOrigin + POOL_SLOT(rec[2], partialsStride);
    KW_GLOBAL_VAR REAL* ievc1          = ievcOrigin     + rec[3];
    KW_GLOBAL_VAR REAL* evec1          = evecOrigin     + rec[3];
    KW_GLOBAL_VAR REAL* eigenValues1   = evalOrigin     + rec[4];
    KW_GLOBAL_VAR REAL* distances1     = distOrigin     + rec[5];
    KW_GLOBAL_VAR REAL* ievc2          = ievcOrigin     + rec[6];
    KW_GLOBAL_VAR REAL* evec2          = evecOrigin     + rec[6];
    KW_GLOBAL_VAR REAL* eigenValues2   = evalOrigin     + rec[7];
    KW_GLOBAL_VAR REAL* distances2     = distOrigin     + rec[8];
    KW_GLOBAL_VAR REAL* scalingFactors = scaleOrigin    + rec[10];
    SPECTRAL_INDICES_GPU()
    SPECTRAL_COMMON_SMEM_GPU()
    SPECTRAL_LOAD_PARTIALS_IF_GPU(1, !child1States)
    SPECTRAL_LOAD_PARTIALS_IF_GPU(2, !child2States)
    KW_LOCAL_MEM REAL sScale[PATTERN_BLOCK_SIZE];   /* SPECTRAL_LOAD_SCALE_GPU's, for FixedScale */
    if (fixedScale && patIdx == 0 && state < PATTERN_BLOCK_SIZE)
        sScale[state] = scalingFactors[KW_GROUP_ID_0 * PATTERN_BLOCK_SIZE + state];
    SPECTRAL_EXP_TERMS_GPU(1)
    SPECTRAL_EXP_TERMS_GPU(2)
    if (!child1States && !child2States) {
        SPECTRAL_TO_EIGEN_BOTH_GPU(FORWARD, sP1, FORWARD, sP2)
    } else {
        if (child1States) {
            SPECTRAL_TO_EIGEN_STATES_GPU(FORWARD, 1, states1)
        } else {
            SPECTRAL_TO_EIGEN_GPU(FORWARD, 1, sP1)
        }
        if (child2States) {
            SPECTRAL_TO_EIGEN_STATES_GPU(FORWARD, 2, states2)
        } else {
            SPECTRAL_TO_EIGEN_GPU(FORWARD, 2, sP2)
        }
    }
    SPECTRAL_EXP_BOTH_GPU(FORWARD, FORWARD)
    SPECTRAL_FROM_EIGEN_BOTH_GPU(FORWARD, (child1States ? SPECTRAL_X_STATES(states1) : SPECTRAL_X_PARTIALS(sP1)), FORWARD, (child2States ? SPECTRAL_X_STATES(states2) : SPECTRAL_X_PARTIALS(sP2)))
    if (fixedScale) {
        SPECTRAL_WRITE_FIXED_SCALE_GPU()
    } else {
        SPECTRAL_WRITE_NO_SCALE_GPU()
    }
}

/* Pre-order, BOTTOM, as kernelPartials{Partials,States}GrowingSpectral. The three pre-order kernels take the same
 * arguments; branch 1 is the parent's (backward), branch 2 the sibling's (forward). */
KW_GLOBAL_KERNEL void kernelGrowingLevel(
        KW_GLOBAL_VAR REAL* KW_RESTRICT partialsOrigin,
        KW_GLOBAL_VAR int*  KW_RESTRICT statesOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evecTOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievcTOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievcOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evecOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evalOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT distOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT scaleOrigin,
        KW_GLOBAL_VAR unsigned int* KW_RESTRICT levelQueue,
        int queueStart,
        int totalPatterns,
        int partialsStride,
        int statesStride) {
    SPECTRAL_LEVEL_RECORD_GPU()
    const bool siblingStates = (flags & SPECTRAL_LEVEL_CHILD2_STATES) != 0u;
    const bool fixedScale    = (flags & SPECTRAL_LEVEL_FIXED_SCALE) != 0u;
    KW_GLOBAL_VAR REAL* partials1    = partialsOrigin + POOL_SLOT(rec[0], partialsStride);
    KW_GLOBAL_VAR REAL* partials2    = partialsOrigin + POOL_SLOT(rec[1], partialsStride);
    KW_GLOBAL_VAR int*  states2      = statesOrigin   + POOL_SLOT(rec[1], statesStride);
    KW_GLOBAL_VAR REAL* partials3    = partialsOrigin + POOL_SLOT(rec[2], partialsStride);
    KW_GLOBAL_VAR REAL* evecT1       = evecTOrigin    + rec[3];
    KW_GLOBAL_VAR REAL* ievcT1       = ievcTOrigin    + rec[3];
    KW_GLOBAL_VAR REAL* eigenValues1 = evalOrigin     + rec[4];
    KW_GLOBAL_VAR REAL* distances1   = distOrigin     + rec[5];
    KW_GLOBAL_VAR REAL* ievc2        = ievcOrigin     + rec[6];
    KW_GLOBAL_VAR REAL* evec2        = evecOrigin     + rec[6];
    KW_GLOBAL_VAR REAL* eigenValues2 = evalOrigin     + rec[7];
    KW_GLOBAL_VAR REAL* distances2   = distOrigin     + rec[8];
    KW_GLOBAL_VAR REAL* scalingFactors = scaleOrigin  + rec[10];
    SPECTRAL_INDICES_GPU()
    SPECTRAL_COMMON_SMEM_GPU()
    SPECTRAL_LOAD_PARTIALS1_GPU()           /* sP1 = parent pre-order */
    SPECTRAL_LOAD_PARTIALS_IF_GPU(2, !siblingStates)
    KW_LOCAL_MEM REAL sScale[PATTERN_BLOCK_SIZE];   /* as kernelPruningLevel */
    if (fixedScale && patIdx == 0 && state < PATTERN_BLOCK_SIZE)
        sScale[state] = scalingFactors[KW_GROUP_ID_0 * PATTERN_BLOCK_SIZE + state];
    SPECTRAL_EXP_TERMS_GPU(1)
    SPECTRAL_EXP_TERMS_GPU(2)
    if (siblingStates) {
        SPECTRAL_TO_EIGEN_STATES_GPU(FORWARD, 2, states2)
    } else {
        SPECTRAL_TO_EIGEN_GPU(FORWARD, 2, sP2)
    }
    SPECTRAL_EXP_GPU(FORWARD, 2)
    {
        REAL sibling = (REAL)0;
        SPECTRAL_FROM_EIGEN_GPU(FORWARD, 2, sibling, (siblingStates ? SPECTRAL_X_STATES(states2) : SPECTRAL_X_PARTIALS(sP2)))
        sQ2[patIdx][state] = sibling * sP1[patIdx][state];   /* p_par ⊙ P_2 x_sib */
    }
    SPECTRAL_TO_EIGEN_GPU(BACKWARD, 1, sQ2)
    SPECTRAL_EXP_GPU(BACKWARD, 1)
    {
        REAL sum = (REAL)0;
        SPECTRAL_FROM_EIGEN_GPU(BACKWARD, 1, sum, SPECTRAL_X_PARTIALS(sQ2))
        if (pattern < totalPatterns)
            partials3[u] = fixedScale ? sum * ((REAL)1 / sScale[patIdx]) : sum;
    }
}

/* Pre-order, TOP, as kernelPartials{Partials,States}GrowingTopSpectral */
KW_GLOBAL_KERNEL void kernelGrowingTopLevel(
        KW_GLOBAL_VAR REAL* KW_RESTRICT partialsOrigin,
        KW_GLOBAL_VAR int*  KW_RESTRICT statesOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evecTOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievcTOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievcOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evecOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evalOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT distOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT scaleOrigin,
        KW_GLOBAL_VAR unsigned int* KW_RESTRICT levelQueue,
        int queueStart,
        int totalPatterns,
        int partialsStride,
        int statesStride) {
    SPECTRAL_LEVEL_RECORD_GPU()
    const bool siblingStates = (flags & SPECTRAL_LEVEL_CHILD2_STATES) != 0u;
    const bool fixedScale    = (flags & SPECTRAL_LEVEL_FIXED_SCALE) != 0u;
    KW_GLOBAL_VAR REAL* partials1    = partialsOrigin + POOL_SLOT(rec[0], partialsStride);
    KW_GLOBAL_VAR REAL* partials2    = partialsOrigin + POOL_SLOT(rec[1], partialsStride);
    KW_GLOBAL_VAR int*  states2      = statesOrigin   + POOL_SLOT(rec[1], statesStride);
    KW_GLOBAL_VAR REAL* partials3    = partialsOrigin + POOL_SLOT(rec[2], partialsStride);
    KW_GLOBAL_VAR REAL* evecT1       = evecTOrigin    + rec[3];
    KW_GLOBAL_VAR REAL* ievcT1       = ievcTOrigin    + rec[3];
    KW_GLOBAL_VAR REAL* eigenValues1 = evalOrigin     + rec[4];
    KW_GLOBAL_VAR REAL* distances1   = distOrigin     + rec[5];
    KW_GLOBAL_VAR REAL* ievc2        = ievcOrigin     + rec[6];
    KW_GLOBAL_VAR REAL* evec2        = evecOrigin     + rec[6];
    KW_GLOBAL_VAR REAL* eigenValues2 = evalOrigin     + rec[7];
    KW_GLOBAL_VAR REAL* distances2   = distOrigin     + rec[8];
    KW_GLOBAL_VAR REAL* scalingFactors = scaleOrigin  + rec[10];
    SPECTRAL_INDICES_GPU()
    SPECTRAL_COMMON_SMEM_GPU()
    SPECTRAL_LOAD_PARTIALS1_GPU()           /* sP1 = parent pre-order */
    SPECTRAL_LOAD_PARTIALS_IF_GPU(2, !siblingStates)
    KW_LOCAL_MEM REAL sScale[PATTERN_BLOCK_SIZE];   /* as kernelPruningLevel */
    if (fixedScale && patIdx == 0 && state < PATTERN_BLOCK_SIZE)
        sScale[state] = scalingFactors[KW_GROUP_ID_0 * PATTERN_BLOCK_SIZE + state];
    SPECTRAL_EXP_TERMS_GPU(1)
    SPECTRAL_EXP_TERMS_GPU(2)
    if (siblingStates) {
        SPECTRAL_TO_EIGEN_GPU(BACKWARD, 1, sP1)
        SPECTRAL_TO_EIGEN_STATES_GPU(FORWARD, 2, states2)
    } else {
        SPECTRAL_TO_EIGEN_BOTH_GPU(BACKWARD, sP1, FORWARD, sP2)
    }
    SPECTRAL_EXP_BOTH_GPU(BACKWARD, FORWARD)
    SPECTRAL_FROM_EIGEN_BOTH_GPU(BACKWARD, SPECTRAL_X_PARTIALS(sP1), FORWARD, (siblingStates ? SPECTRAL_X_STATES(states2) : SPECTRAL_X_PARTIALS(sP2)))
    if (fixedScale) {                       /* (P_1^T p_par) ⊙ (P_2 x_sib) */
        SPECTRAL_WRITE_FIXED_SCALE_GPU()
    } else {
        SPECTRAL_WRITE_NO_SCALE_GPU()
    }
}

/* Pre-order, TOP at the root (no branch 1), as kernelPartials{Partials,States}GrowingTopRootSpectral */
KW_GLOBAL_KERNEL void kernelGrowingTopRootLevel(
        KW_GLOBAL_VAR REAL* KW_RESTRICT partialsOrigin,
        KW_GLOBAL_VAR int*  KW_RESTRICT statesOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evecTOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievcTOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievcOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evecOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evalOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT distOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT scaleOrigin,
        KW_GLOBAL_VAR unsigned int* KW_RESTRICT levelQueue,
        int queueStart,
        int totalPatterns,
        int partialsStride,
        int statesStride) {
    SPECTRAL_LEVEL_RECORD_GPU()
    const bool siblingStates = (flags & SPECTRAL_LEVEL_CHILD2_STATES) != 0u;
    const bool fixedScale    = (flags & SPECTRAL_LEVEL_FIXED_SCALE) != 0u;
    KW_GLOBAL_VAR REAL* partials1    = partialsOrigin + POOL_SLOT(rec[0], partialsStride);
    KW_GLOBAL_VAR REAL* partials2    = partialsOrigin + POOL_SLOT(rec[1], partialsStride);
    KW_GLOBAL_VAR int*  states2      = statesOrigin   + POOL_SLOT(rec[1], statesStride);
    KW_GLOBAL_VAR REAL* partials3    = partialsOrigin + POOL_SLOT(rec[2], partialsStride);
    KW_GLOBAL_VAR REAL* ievc2        = ievcOrigin     + rec[6];
    KW_GLOBAL_VAR REAL* evec2        = evecOrigin     + rec[6];
    KW_GLOBAL_VAR REAL* eigenValues2 = evalOrigin     + rec[7];
    KW_GLOBAL_VAR REAL* distances2   = distOrigin     + rec[8];
    KW_GLOBAL_VAR REAL* scalingFactors = scaleOrigin  + rec[10];
    SPECTRAL_INDICES_GPU()
    SPECTRAL_COMMON_SMEM_GPU()
    SPECTRAL_LOAD_PARTIALS1_GPU()           /* sP1 = root pre-order (Hadamard factor) */
    SPECTRAL_LOAD_PARTIALS_IF_GPU(2, !siblingStates)
    KW_LOCAL_MEM REAL sScale[PATTERN_BLOCK_SIZE];   /* as kernelPruningLevel */
    if (fixedScale && patIdx == 0 && state < PATTERN_BLOCK_SIZE)
        sScale[state] = scalingFactors[KW_GROUP_ID_0 * PATTERN_BLOCK_SIZE + state];
    SPECTRAL_EXP_TERMS_GPU(2)
    if (siblingStates) {
        SPECTRAL_TO_EIGEN_STATES_GPU(FORWARD, 2, states2)
    } else {
        SPECTRAL_TO_EIGEN_GPU(FORWARD, 2, sP2)
    }
    SPECTRAL_EXP_GPU(FORWARD, 2)
    {
        REAL sibling = (REAL)0;
        SPECTRAL_FROM_EIGEN_GPU(FORWARD, 2, sibling, (siblingStates ? SPECTRAL_X_STATES(states2) : SPECTRAL_X_PARTIALS(sP2)))
        if (pattern < totalPatterns)
            partials3[u] = fixedScale ? sibling * sP1[patIdx][state] * ((REAL)1 / sScale[patIdx])
                                      : sibling * sP1[patIdx][state];
    }
}
