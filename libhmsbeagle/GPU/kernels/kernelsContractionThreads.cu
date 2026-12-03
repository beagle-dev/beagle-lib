/*
 * kernelsContractionThreads.cu
 *
 * Copyright 2026 Phylogenetic Likelihood Working Group
 * This file is part of BEAGLE.
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 *
 * TEST (BEAGLE_FLAG_PARALLELOPS_CONTRACT, prototype): the phase kernels of a contraction schedule
 * (libhmsbeagle/ContractionSchedule.h) with BEAGLE-style thread mappings. kernelContractPhase (kernelsContraction.cu)
 * gives one work-item a whole (step, pattern), every category and state looped; these kernels spread a step over
 * work-items across states (or blocks of states), composite entries and categories, and rescale either in the kernel
 * or in a separate launch (BEAGLE's NoScale + DynamicScaling pattern). 4 states only; the record layout, the step
 * kinds (node, compress, half), the edge kinds (matrix, composite, identity) and the data layouts are those of
 * kernelsContraction.cu, which must be included first (its CONTRACT_ record fields are used here).
 *
 * Re-includable: the includer #defines the variant parameters (defaults below when absent) and, to put several
 * variants into one module, a name suffix CT_SUFFIX (kernel names are e.g. kernelContractSteps<CT_SUFFIX>); every
 * variant parameter is #undef'ed at the end. CT_NOSCALE 1 emits the NoScale kernels (kernelContractStepsNoScale<suffix>
 * ...) instead: include twice with the same suffix for both sets.
 *
 *   CT_TPS      1, 2, 4    work-items per (step, pattern[, category]) of NODE and HALF steps: work-item t computes the
 *                          states [t * 4 / CT_TPS, (t + 1) * 4 / CT_TPS)
 *   CT_TPC      1, 4, 16   work-items per (step, pattern[, category]) of COMPRESS steps: work-item t computes the
 *                          composite entries e = y * 4 + i in [t * 16 / CT_TPC, (t + 1) * 16 / CT_TPC)
 *   CT_CATS     0, 1, 2    0: categories looped in the work-item; 1: category = group id 1 (grid.y = C, BEAGLE's
 *                          mapping); 2: categories across the work-items of one 2-D group of X x C (local id 1 = the
 *                          category; along local id 0, t fastest, then the group's Q = X / T (step, pattern) units)
 *   CT_SCALE_IN 0, 1       scale writes: 1 = in the kernel (a work-item's own maximum, or a local-memory reduction over
 *                          the work-items of a (step, pattern)); 0 = write unscaled, kernelContractRescale finishes.
 *                          CT_SCALE_IN 1 with CT_CATS 1 is invalid (the categories are in different groups)
 *   CT_NOSCALE  0, 1       1: the NoScale kernels, for calls whose every step is SCALE_NONE: no scale mode or factor
 *                          is read
 *   CT_WSHARE   0, 1       COMPRESS steps with CT_TPC 4 or 16: 1 = w = E_0 L_0 computed once per (step, pattern,
 *                          category), work-item t computing w(t % 4) into local memory, shared after a barrier; 0 = every
 *                          work-item computes all of w
 *
 * The work-group size B is the launch's (KW_LOCAL_SIZE_0, at most CT_MAX_BLOCK); it must be a multiple of CT_TPS and
 * CT_TPC. For CT_CATS 2 the group is X x C (KW_LOCAL_SIZE_0 x KW_LOCAL_SIZE_1, local size 1 = C, X * C at most
 * CT_MAX_BLOCK), with X a multiple of CT_TPS and CT_TPC.
 *
 * Kernels (args: partials, tipStates, matrices, composites, scaleFactors, records, then firstStep, compressCount,
 * nodeCount, compressBlocks, patternCount, categoryCount):
 *   kernelContractSteps     one launch per phase over its steps [firstStep, firstStep + compressCount + nodeCount),
 *                           COMPRESS first, then NODE and HALF (a phase's order): groups [0, compressBlocks) take the
 *                           COMPRESS units, the rest the NODE and HALF units, so a group's kind is uniform
 *   kernelContractCompress  the COMPRESS part alone (grid = compressBlocks groups)
 *   kernelContractNodes     the NODE and HALF part alone (its steps start at firstStep + compressCount)
 *   kernelContractRescale   (one per module) the separate rescale of a phase's SCALE_WRITE steps: one work-item per
 *                           (step, pattern) of [firstStep, firstStep + stepCount); maximum over the categories and the
 *                           4 states (node) or 16 entries (compress), 0 -> 1, the raw factor stored, divided in place
 * Grid: x = groups * B work-items (CT_CATS 2: groups * X), y = C for CT_CATS 1 (local 1) and CT_CATS 2 (local C),
 * else 1. A group may straddle steps; no shared memory holds a step's operands (matrices and child partials are read
 * through the cache, as the fused level kernel does).
 *
 * Scaling: SCALE_READ divides by the stored factor; SCALE_WRITE takes, per pattern, the maximum over categories and
 * states (node) or categories and entries (compress), 0 -> 1, stores it raw and divides; HALF is never scaled.
 * Needs REAL, STATE_COUNT (4) and the KW_ macros (GPUImplDefs.h). OpenCL C 1.2 and CUDA/HIP: no templates or
 * overloads, local arrays at kernel scope, barriers in uniform control flow only.
 */

#ifndef CONTRACT_RECORD_SIZE
#error "kernelsContractionThreads.cu uses the record fields of kernelsContraction.cu: include that first"
#endif
#if STATE_COUNT != 4
#error "kernelsContractionThreads.cu: 4 states only"
#endif

/* ---------------------------------------------------------------- shared by every variant (included once) ---- */
#ifndef KERNELS_CONTRACTION_THREADS_SHARED
#define KERNELS_CONTRACTION_THREADS_SHARED

#ifndef CT_MAX_BLOCK
#define CT_MAX_BLOCK 256 // the largest work-group size of a kernel that reduces through local memory
#endif

// the largest launch, so that comgr (which otherwise assumes 1024 work-items and caps the registers at 96) and nvcc
// budget registers for at most CT_MAX_BLOCK work-items
#if defined(FW_TINYGPU_AMD)
#define CT_BOUNDS __attribute__((amdgpu_flat_work_group_size(1, CT_MAX_BLOCK)))
#elif defined(CUDA)
#define CT_BOUNDS __launch_bounds__(CT_MAX_BLOCK)
#else
#define CT_BOUNDS
#endif

// the step helpers are called from two kernels each, where an inliner may keep a call (and a stack frame in scratch)
#if defined(FW_TINYGPU_AMD)
#define CT_INLINE __attribute__((always_inline))
#elif defined(CUDA) || defined(FW_TINYGPU)
#define CT_INLINE __forceinline__
#else
#define CT_INLINE
#endif

#define CT_CAT_(a, b) a##b
#define CT_CAT(a, b)  CT_CAT_(a, b)

// the edge at r[f] (offset), r[f + 1] (1 if composite) for category l and pattern k: entry (i, j) at [j * 4 + i]
#define CT_EDGE(r, f, l, k)\
    ((r)[(f) + 1] == 1 ? composites + (r)[f] + ((l) * patternCount + (k)) * 16\
                       : matrices + (r)[f] + (l) * 16)

// out[x] = (E L)(i0 + x) for x < NS, the child at r[f..f + 3], category l, pattern k: a tip reads column s of E (ones
// for a missing state); identity (kind 2) is the node's own partials as they are (read by the work-item that writes
// them, so in place is safe)
#define CT_APPLY(out, NS, i0, r, f, l, k)\
    {\
        const int ek_ = (r)[(f) + 3];\
        if (ek_ == 2) {\
            const KW_GLOBAL_VAR REAL* L_ = partials + (r)[f] + ((l) * patternCount + (k)) * 4 + (i0);\
            for (int x_ = 0; x_ < (NS); x_++)\
                out[x_] = L_[x_];\
        } else {\
            const KW_GLOBAL_VAR REAL* e_ = CT_EDGE(r, (f) + 2, l, k) + (i0);\
            if ((r)[(f) + 1]) {\
                const int s_ = tipStates[(r)[f] + (k)];\
                for (int x_ = 0; x_ < (NS); x_++)\
                    out[x_] = (s_ < 4) ? e_[s_ * 4 + x_] : (REAL) 1;\
            } else {\
                const KW_GLOBAL_VAR REAL* L_ = partials + (r)[f] + ((l) * patternCount + (k)) * 4;\
                const REAL x0_ = L_[0], x1_ = L_[1], x2_ = L_[2], x3_ = L_[3];\
                for (int x_ = 0; x_ < (NS); x_++)\
                    out[x_] = e_[x_] * x0_ + e_[4 + x_] * x1_ + e_[8 + x_] * x2_ + e_[12 + x_] * x3_;\
            }\
        }\
    }

// the separate rescale of a phase's SCALE_WRITE steps (BEAGLE's kernelPartialsDynamicScaling analogue): one work-item
// per (step, pattern) of [firstStep, firstStep + stepCount); other steps are skipped
KW_GLOBAL_KERNEL void CT_BOUNDS kernelContractRescale(KW_GLOBAL_VAR REAL* KW_RESTRICT partials,
                                            KW_GLOBAL_VAR REAL* KW_RESTRICT composites,
                                            KW_GLOBAL_VAR REAL* KW_RESTRICT scaleFactors,
                                            const KW_GLOBAL_VAR int* KW_RESTRICT records,
                                            int firstStep,
                                            int stepCount,
                                            int patternCount,
                                            int categoryCount) {
    const int g = (int) KW_GROUP_ID_0 * (int) KW_LOCAL_SIZE_0 + (int) KW_LOCAL_ID_0;
    const int s = g / patternCount;
    const int k = g - s * patternCount;
    if (s < stepCount) {
        const KW_GLOBAL_VAR int* r = records + (firstStep + s) * CONTRACT_RECORD_SIZE;
        if (r[CONTRACT_SCALE_MODE] == 1) {
            REAL max = 0;
            if (r[CONTRACT_KIND] == 1) {
                KW_GLOBAL_VAR REAL* out = composites + r[CONTRACT_DEST] + k * 16;
                for (int l = 0; l < categoryCount; l++)
                    for (int x = 0; x < 16; x++) {
                        const REAL v = out[l * patternCount * 16 + x];
                        max = (v > max) ? v : max;
                    }
                if (max == 0)
                    max = 1;
                for (int l = 0; l < categoryCount; l++)
                    for (int x = 0; x < 16; x++)
                        out[l * patternCount * 16 + x] = out[l * patternCount * 16 + x] / max;
            } else {
                KW_GLOBAL_VAR REAL* out = partials + r[CONTRACT_DEST] + k * 4;
                for (int l = 0; l < categoryCount; l++)
                    for (int x = 0; x < 4; x++) {
                        const REAL v = out[l * patternCount * 4 + x];
                        max = (v > max) ? v : max;
                    }
                if (max == 0)
                    max = 1;
                for (int l = 0; l < categoryCount; l++)
                    for (int x = 0; x < 4; x++)
                        out[l * patternCount * 4 + x] = out[l * patternCount * 4 + x] / max;
            }
            scaleFactors[r[CONTRACT_SCALE] + k] = max;
        }
    }
}

#endif // KERNELS_CONTRACTION_THREADS_SHARED

/* ---------------------------------------------------------------------------------------------- one variant ---- */
#ifndef CT_TPS
#define CT_TPS 1
#endif
#ifndef CT_TPC
#define CT_TPC 1
#endif
#ifndef CT_CATS
#define CT_CATS 0
#endif
#ifndef CT_SCALE_IN
#define CT_SCALE_IN 1
#endif
#ifndef CT_NOSCALE
#define CT_NOSCALE 0
#endif
#ifndef CT_WSHARE
#define CT_WSHARE 0
#endif
#ifndef CT_SUFFIX
#define CT_SUFFIX
#endif

#if CT_TPS != 1 && CT_TPS != 2 && CT_TPS != 4
#error "CT_TPS must be 1, 2 or 4"
#endif
#if CT_TPC != 1 && CT_TPC != 4 && CT_TPC != 16
#error "CT_TPC must be 1, 4 or 16"
#endif
#if CT_CATS != 0 && CT_CATS != 1 && CT_CATS != 2
#error "CT_CATS must be 0, 1 or 2"
#endif
#if CT_WSHARE && CT_TPC == 1
#error "CT_WSHARE needs CT_TPC 4 or 16 (one work-item computes the whole w)"
#endif
#if CT_SCALE_IN && CT_CATS == 1 && !CT_NOSCALE
#error "CT_SCALE_IN 1 needs a pattern's categories in one work-group (CT_CATS 0 or 2)"
#endif

#define CT_NS (4 / CT_TPS)  // states per work-item (node, half)
#define CT_NE (16 / CT_TPC) // composite entries per work-item (compress)
#if CT_NOSCALE
#define CT_NAME(x) CT_CAT(CT_CAT(x, NoScale), CT_SUFFIX)
#else
#define CT_NAME(x) CT_CAT(x, CT_SUFFIX)
#endif
// scale writes reduced through local memory (several work-items per (step, pattern))
#define CT_RED_NODE (!CT_NOSCALE && CT_SCALE_IN && (CT_CATS == 2 || CT_TPS > 1))
#define CT_RED_COMP (!CT_NOSCALE && CT_SCALE_IN && (CT_CATS == 2 || CT_TPC > 1))
// scale writes finished in the kernel
#define CT_WRITE_IN (!CT_NOSCALE && CT_SCALE_IN)

// The (step, pattern) unit, the work-item t within it and the category of this work-item, in group b of a kind segment
// with T work-items per unit. CT_CATS 0 and 1: g = b * B + lid, t = g % T, unit = g / T. CT_CATS 2: a 2-D group of
// X x C work-items (X = KW_LOCAL_SIZE_0, a multiple of T), category l = local id 1, t + T * q = local id 0, Q = X / T
// units per group, unit = b * Q + q (only compile-time divisors); lid = t + T * (q + Q * l) indexes the reduction.
#if CT_CATS == 2
#define CT_UNIT(T)\
    const int lid0 = (int) KW_LOCAL_ID_0;\
    const int l = (int) KW_LOCAL_ID_1;\
    const int lid = lid0 + (int) KW_LOCAL_SIZE_0 * l;\
    const int Q = (int) KW_LOCAL_SIZE_0 / (T);\
    const int t = lid0 % (T);\
    const int q = lid0 / (T);\
    const int unit = block * Q + q;\
    const int s = unit / patternCount;\
    const int k = unit - s * patternCount;\
    const int valid = s < stepCount;
#else
#define CT_UNIT(T)\
    const int lid = (int) KW_LOCAL_ID_0;\
    const int g = block * (int) KW_LOCAL_SIZE_0 + lid;\
    const int t = g % (T);\
    const int unit = g / (T);\
    const int s = unit / patternCount;\
    const int k = unit - s * patternCount;\
    const int valid = s < stepCount;
#endif

// NODE and HALF steps [firstStep, firstStep + stepCount), group b of their segment
KW_DEVICE_FUNC CT_INLINE void CT_NAME(ctNodes)(KW_GLOBAL_VAR REAL* partials,
                                     const KW_GLOBAL_VAR int* tipStates,
                                     const KW_GLOBAL_VAR REAL* matrices,
                                     const KW_GLOBAL_VAR REAL* composites,
                                     KW_GLOBAL_VAR REAL* scaleFactors,
                                     const KW_GLOBAL_VAR int* records,
                                     KW_LOCAL_VAR REAL* sMax,
                                     int block,
                                     int firstStep,
                                     int stepCount,
                                     int patternCount,
                                     int categoryCount) {
    CT_UNIT(CT_TPS)
#if CT_CATS == 1
    const int l = (int) KW_GROUP_ID_1;
#endif
    const int i0 = t * CT_NS;
    REAL v[CT_NS];
    int mode = 0;
    REAL max = 0;
    KW_GLOBAL_VAR REAL* out = partials;
    if (valid) {
        const KW_GLOBAL_VAR int* r = records + (firstStep + s) * CONTRACT_RECORD_SIZE;
        const int isHalf = r[CONTRACT_KIND] == 2;
#if !CT_NOSCALE
        mode = r[CONTRACT_SCALE_MODE];
        const REAL f = (mode == 2) ? scaleFactors[r[CONTRACT_SCALE] + k] : (REAL) 1;
#endif
        out = partials + r[CONTRACT_DEST] + k * 4 + i0;
#if CT_CATS == 0
        for (int l = 0; l < categoryCount; l++) {
#endif
            CT_APPLY(v, CT_NS, i0, r, CONTRACT_CHILD0, l, k);
            if (!isHalf) {
                REAL w[CT_NS];
                CT_APPLY(w, CT_NS, i0, r, CONTRACT_CHILD1, l, k);
                for (int x = 0; x < CT_NS; x++)
                    v[x] *= w[x];
            }
#if !CT_NOSCALE
            if (mode == 2)
                for (int x = 0; x < CT_NS; x++)
                    v[x] = v[x] / f;
#endif
#if CT_WRITE_IN
            for (int x = 0; x < CT_NS; x++)
                max = (v[x] > max) ? v[x] : max;
#endif
#if !(CT_WRITE_IN && CT_CATS == 2)   /* CT_CATS 2 scales in registers before it writes */
            for (int x = 0; x < CT_NS; x++)
                out[l * patternCount * 4 + x] = v[x];
#endif
#if CT_CATS == 0
        }
#endif
    }
#if CT_RED_NODE
    sMax[lid] = (valid && mode == 1) ? max : (REAL) 0;
    KW_LOCAL_FENCE;
    if (valid && mode == 1) {
#if CT_CATS == 2
        for (int c = 0; c < categoryCount; c++)
            for (int u = 0; u < CT_TPS; u++) {
                const REAL m = sMax[u + CT_TPS * (q + Q * c)];
                max = (m > max) ? m : max;
            }
#else
        for (int u = 0; u < CT_TPS; u++) {
            const REAL m = sMax[lid - t + u];
            max = (m > max) ? m : max;
        }
#endif
    }
#endif
#if CT_WRITE_IN
    if (valid && mode == 1) {
        if (max == 0)
            max = 1;
#if CT_CATS == 2
        if (t == 0 && l == 0)
            scaleFactors[records[(firstStep + s) * CONTRACT_RECORD_SIZE + CONTRACT_SCALE] + k] = max;
        for (int x = 0; x < CT_NS; x++)
            v[x] = v[x] / max;
#else
        if (t == 0)
            scaleFactors[records[(firstStep + s) * CONTRACT_RECORD_SIZE + CONTRACT_SCALE] + k] = max;
        for (int c = 0; c < categoryCount; c++)
            for (int x = 0; x < CT_NS; x++)
                out[c * patternCount * 4 + x] = out[c * patternCount * 4 + x] / max;
#endif
    }
#if CT_CATS == 2
    if (valid)
        for (int x = 0; x < CT_NS; x++)
            out[l * patternCount * 4 + x] = v[x];
#endif
#endif
}

// COMPRESS steps [firstStep, firstStep + stepCount), group b of their segment: C(i, y) = sum_j top(i, j) w(j)
// below(j, y), w = E_0 L_0 (or h), stored at [y * 4 + i]
KW_DEVICE_FUNC CT_INLINE void CT_NAME(ctCompress)(KW_GLOBAL_VAR REAL* partials,
                                        const KW_GLOBAL_VAR int* tipStates,
                                        const KW_GLOBAL_VAR REAL* matrices,
                                        KW_GLOBAL_VAR REAL* composites,
                                        KW_GLOBAL_VAR REAL* scaleFactors,
                                        const KW_GLOBAL_VAR int* records,
                                        KW_LOCAL_VAR REAL* sMax,
                                        KW_LOCAL_VAR REAL* sW,
                                        int block,
                                        int firstStep,
                                        int stepCount,
                                        int patternCount,
                                        int categoryCount) {
    CT_UNIT(CT_TPC)
#if CT_CATS == 1
    const int l = (int) KW_GROUP_ID_1;
#endif
    const int e0 = t * CT_NE;
    REAL cv[CT_NE];
    int mode = 0;
    REAL max = 0;
    KW_GLOBAL_VAR REAL* out = composites;
#if CT_WSHARE   /* every work-item runs the body (it holds barriers); one past the range reads step firstStep's operands */
    {
        const int sv = valid ? s : 0;
#else
    if (valid) {
        const int sv = s;
#endif
        const KW_GLOBAL_VAR int* r = records + (firstStep + sv) * CONTRACT_RECORD_SIZE;
#if !CT_NOSCALE
        mode = valid ? r[CONTRACT_SCALE_MODE] : 0;
        const REAL f = (mode == 2) ? scaleFactors[r[CONTRACT_SCALE] + k] : (REAL) 1;
#endif
        out = composites + r[CONTRACT_DEST] + k * 16 + e0;
#if CT_CATS == 0
        for (int l = 0; l < categoryCount; l++) {
#endif
            REAL w[4];
#if CT_WSHARE   /* the unit's work-items 0..3 hold w(0..3) (lid - t + j: the same unit and category) */
            CT_APPLY(w, 1, t & 3, r, CONTRACT_CHILD0, l, k);
            sW[lid] = w[0];
            KW_LOCAL_FENCE;
            for (int j = 0; j < 4; j++)
                w[j] = sW[lid - t + j];
#else
            CT_APPLY(w, 4, 0, r, CONTRACT_CHILD0, l, k);
#endif
            const KW_GLOBAL_VAR REAL* tp = CT_EDGE(r, CONTRACT_TOP, l, k);
            const KW_GLOBAL_VAR REAL* bl = CT_EDGE(r, CONTRACT_CHILD1 + 2, l, k);
#if CT_NE == 16
            REAL top[16], below[16];
            for (int x = 0; x < 16; x++) {
                top[x] = tp[x];
                below[x] = bl[x];
            }
            for (int i = 0; i < 4; i++) {
                REAL u[4];
                for (int j = 0; j < 4; j++)
                    u[j] = top[j * 4 + i] * w[j];
                for (int y = 0; y < 4; y++)
                    cv[y * 4 + i] = u[0] * below[y * 4] + u[1] * below[y * 4 + 1] + u[2] * below[y * 4 + 2] +
                                    u[3] * below[y * 4 + 3];
            }
#elif CT_NE == 4
            {   /* column y = t */
                REAL u[4];
                for (int j = 0; j < 4; j++)
                    u[j] = w[j] * bl[t * 4 + j];
                for (int i = 0; i < 4; i++)
                    cv[i] = tp[i] * u[0] + tp[4 + i] * u[1] + tp[8 + i] * u[2] + tp[12 + i] * u[3];
            }
#else
            {   /* entry y = t / 4, i = t % 4 */
                const int y = t >> 2, i = t & 3;
                cv[0] = tp[i] * (w[0] * bl[y * 4]) + tp[4 + i] * (w[1] * bl[y * 4 + 1]) +
                        tp[8 + i] * (w[2] * bl[y * 4 + 2]) + tp[12 + i] * (w[3] * bl[y * 4 + 3]);
            }
#endif
#if !CT_NOSCALE
            if (mode == 2)
                for (int x = 0; x < CT_NE; x++)
                    cv[x] = cv[x] / f;
#endif
#if CT_WRITE_IN
            for (int x = 0; x < CT_NE; x++)
                max = (cv[x] > max) ? cv[x] : max;
#endif
#if !(CT_WRITE_IN && CT_CATS == 2)
            if (valid)
                for (int x = 0; x < CT_NE; x++)
                    out[l * patternCount * 16 + x] = cv[x];
#endif
#if CT_CATS == 0
#if CT_WSHARE
            KW_LOCAL_FENCE;   /* before the next category overwrites sW */
#endif
        }
#endif
    }
#if CT_RED_COMP
    sMax[lid] = (valid && mode == 1) ? max : (REAL) 0;
    KW_LOCAL_FENCE;
    if (valid && mode == 1) {
#if CT_CATS == 2
        for (int c = 0; c < categoryCount; c++)
            for (int u = 0; u < CT_TPC; u++) {
                const REAL m = sMax[u + CT_TPC * (q + Q * c)];
                max = (m > max) ? m : max;
            }
#else
        for (int u = 0; u < CT_TPC; u++) {
            const REAL m = sMax[lid - t + u];
            max = (m > max) ? m : max;
        }
#endif
    }
#endif
#if CT_WRITE_IN
    if (valid && mode == 1) {
        if (max == 0)
            max = 1;
#if CT_CATS == 2
        if (t == 0 && l == 0)
            scaleFactors[records[(firstStep + s) * CONTRACT_RECORD_SIZE + CONTRACT_SCALE] + k] = max;
        for (int x = 0; x < CT_NE; x++)
            cv[x] = cv[x] / max;
#else
        if (t == 0)
            scaleFactors[records[(firstStep + s) * CONTRACT_RECORD_SIZE + CONTRACT_SCALE] + k] = max;
        for (int c = 0; c < categoryCount; c++)
            for (int x = 0; x < CT_NE; x++)
                out[c * patternCount * 16 + x] = out[c * patternCount * 16 + x] / max;
#endif
    }
#if CT_CATS == 2
    if (valid)
        for (int x = 0; x < CT_NE; x++)
            out[l * patternCount * 16 + x] = cv[x];
#endif
#endif
}

#if CT_RED_NODE || CT_RED_COMP
#define CT_LOCAL_DECL KW_LOCAL_MEM REAL sMax[CT_MAX_BLOCK];
#define CT_LOCAL_NODE (CT_RED_NODE ? sMax : (KW_LOCAL_VAR REAL*) 0)
#define CT_LOCAL_COMP (CT_RED_COMP ? sMax : (KW_LOCAL_VAR REAL*) 0)
#else
#define CT_LOCAL_DECL
#define CT_LOCAL_NODE ((KW_LOCAL_VAR REAL*) 0)
#define CT_LOCAL_COMP ((KW_LOCAL_VAR REAL*) 0)
#endif
#if CT_WSHARE
#define CT_LOCAL_W_DECL KW_LOCAL_MEM REAL sW[CT_MAX_BLOCK];
#define CT_LOCAL_W sW
#else
#define CT_LOCAL_W_DECL
#define CT_LOCAL_W ((KW_LOCAL_VAR REAL*) 0)
#endif

// a phase's COMPRESS, NODE and HALF steps in one launch: groups [0, compressBlocks) compress, the rest node and half
KW_GLOBAL_KERNEL void CT_BOUNDS CT_NAME(kernelContractSteps)(KW_GLOBAL_VAR REAL* KW_RESTRICT partials,
                                                   const KW_GLOBAL_VAR int* KW_RESTRICT tipStates,
                                                   const KW_GLOBAL_VAR REAL* KW_RESTRICT matrices,
                                                   KW_GLOBAL_VAR REAL* KW_RESTRICT composites,
                                                   KW_GLOBAL_VAR REAL* KW_RESTRICT scaleFactors,
                                                   const KW_GLOBAL_VAR int* KW_RESTRICT records,
                                                   int firstStep,
                                                   int compressCount,
                                                   int nodeCount,
                                                   int compressBlocks,
                                                   int patternCount,
                                                   int categoryCount) {
    CT_LOCAL_DECL
    CT_LOCAL_W_DECL
    const int b = (int) KW_GROUP_ID_0;
    if (b < compressBlocks)   /* uniform in the group */
        CT_NAME(ctCompress)(partials, tipStates, matrices, composites, scaleFactors, records, CT_LOCAL_COMP, CT_LOCAL_W,
                            b, firstStep, compressCount, patternCount, categoryCount);
    else
        CT_NAME(ctNodes)(partials, tipStates, matrices, composites, scaleFactors, records, CT_LOCAL_NODE,
                         b - compressBlocks, firstStep + compressCount, nodeCount, patternCount, categoryCount);
}

// the COMPRESS steps alone (compressBlocks groups)
KW_GLOBAL_KERNEL void CT_BOUNDS CT_NAME(kernelContractCompress)(KW_GLOBAL_VAR REAL* KW_RESTRICT partials,
                                                      const KW_GLOBAL_VAR int* KW_RESTRICT tipStates,
                                                      const KW_GLOBAL_VAR REAL* KW_RESTRICT matrices,
                                                      KW_GLOBAL_VAR REAL* KW_RESTRICT composites,
                                                      KW_GLOBAL_VAR REAL* KW_RESTRICT scaleFactors,
                                                      const KW_GLOBAL_VAR int* KW_RESTRICT records,
                                                      int firstStep,
                                                      int compressCount,
                                                      int nodeCount,
                                                      int compressBlocks,
                                                      int patternCount,
                                                      int categoryCount) {
#if CT_RED_COMP
    KW_LOCAL_MEM REAL sMax[CT_MAX_BLOCK];
#define CT_LOCAL_ONE sMax
#else
#define CT_LOCAL_ONE ((KW_LOCAL_VAR REAL*) 0)
#endif
    CT_LOCAL_W_DECL
    CT_NAME(ctCompress)(partials, tipStates, matrices, composites, scaleFactors, records, CT_LOCAL_ONE, CT_LOCAL_W,
                        (int) KW_GROUP_ID_0, firstStep, compressCount, patternCount, categoryCount);
#undef CT_LOCAL_ONE
}

// the NODE and HALF steps alone (they start at firstStep + compressCount)
KW_GLOBAL_KERNEL void CT_BOUNDS CT_NAME(kernelContractNodes)(KW_GLOBAL_VAR REAL* KW_RESTRICT partials,
                                                   const KW_GLOBAL_VAR int* KW_RESTRICT tipStates,
                                                   const KW_GLOBAL_VAR REAL* KW_RESTRICT matrices,
                                                   KW_GLOBAL_VAR REAL* KW_RESTRICT composites,
                                                   KW_GLOBAL_VAR REAL* KW_RESTRICT scaleFactors,
                                                   const KW_GLOBAL_VAR int* KW_RESTRICT records,
                                                   int firstStep,
                                                   int compressCount,
                                                   int nodeCount,
                                                   int compressBlocks,
                                                   int patternCount,
                                                   int categoryCount) {
#if CT_RED_NODE
    KW_LOCAL_MEM REAL sMax[CT_MAX_BLOCK];
#define CT_LOCAL_ONE sMax
#else
#define CT_LOCAL_ONE ((KW_LOCAL_VAR REAL*) 0)
#endif
    CT_NAME(ctNodes)(partials, tipStates, matrices, composites, scaleFactors, records, CT_LOCAL_ONE,
                     (int) KW_GROUP_ID_0, firstStep + compressCount, nodeCount, patternCount, categoryCount);
#undef CT_LOCAL_ONE
}

#undef CT_LOCAL_DECL
#undef CT_LOCAL_NODE
#undef CT_LOCAL_COMP
#undef CT_LOCAL_W_DECL
#undef CT_LOCAL_W
#undef CT_UNIT
#undef CT_WRITE_IN
#undef CT_RED_NODE
#undef CT_RED_COMP
#undef CT_NAME
#undef CT_NS
#undef CT_NE
#undef CT_TPS
#undef CT_TPC
#undef CT_WSHARE
#undef CT_CATS
#undef CT_SCALE_IN
#undef CT_NOSCALE
#undef CT_SUFFIX
