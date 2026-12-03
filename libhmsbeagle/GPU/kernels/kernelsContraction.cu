/*
 * kernelsContraction.cu
 *
 * Copyright 2026 Phylogenetic Likelihood Working Group
 * This file is part of BEAGLE.
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 *
 * TEST (BEAGLE_FLAG_PARALLELOPS_CONTRACT): kernelContractPhase makes one launch per phase of a contraction schedule
 * (libhmsbeagle/ContractionSchedule.h); kernelContractFused walks every phase in one launch, as kernelUpPartialsFused
 * walks every operation. A phase's steps are independent, so either kernel takes all of them, of every kind:
 *
 *   node      L = (E_0 L_0) o (E_1 L_1): a rake or an expansion; an edge E is a transition matrix (per category) or
 *             a composite (per category and pattern), a child L tip states or partials
 *   compress  C = top diag(E_0 L_0) E_1, the composite S x S operator that replaces a removed node
 *   half      h = E_0 L_0 (partial rake): a node's first child, folded while its other child is pending; a node step or
 *             compress then reads h back as a child with no edge (identity: L as it is), in place for a node step
 *
 * A work-item computes one step at one pattern, for every category, so a scale factor (the maximum over the
 * categories and states of a pattern) is written without a reduction across work-items. The grid is
 * stepCount * patternCount work-items in blocks of CONTRACT_BLOCK_SIZE (a constant: the kernel reads no block size);
 * records hold element offsets, as the Multi kernels' ptrOffsets do. In TinyGPU's 4-state modules under BUILD_CONTRACT
 * (kernels4.cu, BeagleGPUContractImpl.hpp).
 *
 * Layouts as the GPU implementation's: partials [category][pattern][state]; a transition matrix [category][S x S]
 * with entry (parent i, child j) at j * S + i; a composite [category][pattern][S x S] the same way; tip states
 * [pattern], with STATE_COUNT for a missing state.
 *
 * Needs REAL, STATE_COUNT and the KW_ macros (GPUImplDefs.h).
 */

#define CONTRACT_BLOCK_SIZE    64
#define CONTRACT_RECORD_SIZE   16
#define CONTRACT_KIND           0 // 0 node, 1 compress, 2 half
#define CONTRACT_DEST           1 // partials offset (node, half) or composite offset (compress)
#define CONTRACT_SCALE_MODE     2 // 0 none, 1 write, 2 read
#define CONTRACT_SCALE          3 // scale-buffer offset
#define CONTRACT_CHILD0         4 // 4 fields per child: data offset, 1 if tip states, edge offset, 1 if composite (2: no
                                  // edge, the partials as they are)
#define CONTRACT_CHILD1         8
#define CONTRACT_TOP           12 // compress: the removed node's edge offset, 1 if composite

// the edge at r[f], r[f + 1] (offset, 1 if composite) for category l and pattern k: entry (i, j) at [j * S + i]
#define CONTRACT_EDGE_POINTER(r, f, l, k)\
    ((r)[(f) + 1] ? composites + (r)[f] + ((l) * patternCount + (k)) * (STATE_COUNT * STATE_COUNT)\
                  : matrices + (r)[f] + (l) * (STATE_COUNT * STATE_COUNT))

// out[i] = sum_j E(i, j) L(j) for the child described at r[f..f+3], category l, pattern k (out = L with no edge)
#define CONTRACT_APPLY_EDGE(out, r, f, l, k)\
    {\
        const KW_GLOBAL_VAR REAL* e = CONTRACT_EDGE_POINTER(r, (f) + 2, l, k);\
        if (r[(f) + 3] == 2) {\
            const KW_GLOBAL_VAR REAL* L = partials + r[f] + ((l) * patternCount + (k)) * STATE_COUNT;\
            for (int i = 0; i < STATE_COUNT; i++)\
                out[i] = L[i];\
        } else if (r[(f) + 1]) {\
            const int s = tipStates[r[f] + (k)];\
            for (int i = 0; i < STATE_COUNT; i++)\
                out[i] = (s < STATE_COUNT) ? e[s * STATE_COUNT + i] : (REAL) 1;\
        } else {\
            const KW_GLOBAL_VAR REAL* L = partials + r[f] + ((l) * patternCount + (k)) * STATE_COUNT;\
            REAL x[STATE_COUNT], m[STATE_COUNT * STATE_COUNT];\
            for (int j = 0; j < STATE_COUNT; j++)\
                x[j] = L[j];\
            for (int j = 0; j < STATE_COUNT * STATE_COUNT; j++)\
                m[j] = e[j];\
            for (int i = 0; i < STATE_COUNT; i++) {\
                REAL sum = 0;\
                for (int j = 0; j < STATE_COUNT; j++)\
                    sum += m[j * STATE_COUNT + i] * x[j];\
                out[i] = sum;\
            }\
        }\
    }

// One step (record r) at pattern k, for every category: the work of one work-item of both kernels below. The arrays
// written here (partials, composites, scaleFactors) are not restrict: kernelContractFused reads them again in later
// phases of the same launch, so their loads must not go through a non-coherent read-only cache.
KW_DEVICE_FUNC void contractStepAt(KW_GLOBAL_VAR REAL* partials,
                                   const KW_GLOBAL_VAR int* tipStates,
                                   const KW_GLOBAL_VAR REAL* matrices,
                                   KW_GLOBAL_VAR REAL* composites,
                                   KW_GLOBAL_VAR REAL* scaleFactors,
                                   const KW_GLOBAL_VAR int* r,
                                   int k,
                                   int patternCount,
                                   int categoryCount) {
    const int dest = r[CONTRACT_DEST];
    const int scaleMode = r[CONTRACT_SCALE_MODE];
    const REAL readScale = (scaleMode == 2) ? (REAL) 1 / scaleFactors[r[CONTRACT_SCALE] + k] : (REAL) 1;
    REAL v0[STATE_COUNT], v1[STATE_COUNT];
    REAL max = 0;

    if (r[CONTRACT_KIND] == 2) {   // half: h = E_0 L_0, never scaled
        KW_GLOBAL_VAR REAL* out = partials + dest + k * STATE_COUNT;
        for (int l = 0; l < categoryCount; l++) {
            CONTRACT_APPLY_EDGE(v0, r, CONTRACT_CHILD0, l, k);
            for (int i = 0; i < STATE_COUNT; i++)
                out[l * patternCount * STATE_COUNT + i] = v0[i];
        }
        return;
    }

    if (r[CONTRACT_KIND] == 0) {   /* a child with no edge is this node's own h: read before it is written, per element */
        KW_GLOBAL_VAR REAL* out = partials + dest + k * STATE_COUNT;
        for (int l = 0; l < categoryCount; l++) {
            CONTRACT_APPLY_EDGE(v0, r, CONTRACT_CHILD0, l, k);
            CONTRACT_APPLY_EDGE(v1, r, CONTRACT_CHILD1, l, k);
            for (int i = 0; i < STATE_COUNT; i++) {
                const REAL value = v0[i] * v1[i] * readScale;
                out[l * patternCount * STATE_COUNT + i] = value;
                max = (value > max) ? value : max;
            }
        }
        if (scaleMode == 1) {
            if (max == 0)
                max = 1;
            scaleFactors[r[CONTRACT_SCALE] + k] = max;
            const REAL oneOverMax = (REAL) 1 / max;
            for (int l = 0; l < categoryCount; l++)
                for (int i = 0; i < STATE_COUNT; i++)
                    out[l * patternCount * STATE_COUNT + i] *= oneOverMax;
        }
        return;
    }

    // compress: C(i, y) = sum_j top(i, j) (E_0 L_0)(j) E_1(j, y)
    for (int l = 0; l < categoryCount; l++) {
        CONTRACT_APPLY_EDGE(v0, r, CONTRACT_CHILD0, l, k);
        const KW_GLOBAL_VAR REAL* topE = CONTRACT_EDGE_POINTER(r, CONTRACT_TOP, l, k);
        const KW_GLOBAL_VAR REAL* belowE = CONTRACT_EDGE_POINTER(r, CONTRACT_CHILD1 + 2, l, k);
        REAL top[STATE_COUNT * STATE_COUNT], below[STATE_COUNT * STATE_COUNT];
        for (int x = 0; x < STATE_COUNT * STATE_COUNT; x++) {
            top[x] = topE[x];
            below[x] = belowE[x];
        }
        KW_GLOBAL_VAR REAL* c = composites + dest + (l * patternCount + k) * (STATE_COUNT * STATE_COUNT);
        for (int i = 0; i < STATE_COUNT; i++) {
            for (int j = 0; j < STATE_COUNT; j++)
                v1[j] = top[j * STATE_COUNT + i] * v0[j] * readScale;
            for (int y = 0; y < STATE_COUNT; y++) {
                REAL sum = 0;
                for (int j = 0; j < STATE_COUNT; j++)
                    sum += v1[j] * below[y * STATE_COUNT + j];
                c[y * STATE_COUNT + i] = sum;
                max = (sum > max) ? sum : max;
            }
        }
    }
    if (scaleMode == 1) {
        if (max == 0)
            max = 1;
        scaleFactors[r[CONTRACT_SCALE] + k] = max;
        const REAL oneOverMax = (REAL) 1 / max;
        for (int l = 0; l < categoryCount; l++) {
            KW_GLOBAL_VAR REAL* c = composites + dest + (l * patternCount + k) * (STATE_COUNT * STATE_COUNT);
            for (int x = 0; x < STATE_COUNT * STATE_COUNT; x++)
                c[x] *= oneOverMax;
        }
    }
}

KW_GLOBAL_KERNEL void
#ifdef FW_TINYGPU_AMD
// the launch's block size: comgr otherwise assumes 1024 work-items and caps the registers at 96
__attribute__((amdgpu_flat_work_group_size(1, CONTRACT_BLOCK_SIZE)))
#endif
kernelContractPhase(KW_GLOBAL_VAR REAL* KW_RESTRICT partials,
                                          const KW_GLOBAL_VAR int* KW_RESTRICT tipStates,
                                          const KW_GLOBAL_VAR REAL* KW_RESTRICT matrices,
                                          KW_GLOBAL_VAR REAL* KW_RESTRICT composites,
                                          KW_GLOBAL_VAR REAL* KW_RESTRICT scaleFactors,
                                          const KW_GLOBAL_VAR int* KW_RESTRICT records,
                                          int firstStep,
                                          int stepCount,
                                          int patternCount,
                                          int categoryCount) {
    const int gid = KW_GROUP_ID_0 * CONTRACT_BLOCK_SIZE + KW_LOCAL_ID_0;
    const int step = gid / patternCount;
    const int k = gid - step * patternCount;
    if (step >= stepCount)
        return;
    contractStepAt(partials, tipStates, matrices, composites, scaleFactors,
                   records + (firstStep + step) * CONTRACT_RECORD_SIZE, k, patternCount, categoryCount);
}

#if defined(FW_OPENCL) && !defined(FW_TINYGPU_AMD)   /* TinyGPU's AMD HIP defines FW_OPENCL too, but has no barrier() */
#define CONTRACT_GROUP_FENCE barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE)
#else
#define CONTRACT_GROUP_FENCE KW_LOCAL_FENCE   /* __syncthreads(): orders global and shared memory within the block */
#endif

/* One launch for a whole schedule (BEAGLE_CONTRACT_FUSED): as kernelUpPartialsFused, group g owns a block of
   patternsPerGroup patterns, every category, and walks the whole call; but it walks the schedule's phases, not the
   operations. Within a phase the steps are independent, so the group's groupSize work-items (the launch's block size,
   passed as an argument: the kernel reads no block dimension) spread over its (step, pattern) pairs with no barrier
   between steps; a group fence closes each phase. Patterns never interact, so no group waits for another. phases[p]
   is the first step of phase p (phaseCount + 1 entries). */
KW_GLOBAL_KERNEL void
#ifdef FW_TINYGPU_AMD
// the largest block BEAGLE_CONTRACT_FUSED_BLOCK allows (BeagleGPUContractImpl.hpp): comgr otherwise assumes 1024 work-items
__attribute__((amdgpu_flat_work_group_size(1, 512)))
#endif
kernelContractFused(KW_GLOBAL_VAR REAL* partials,
                                          const KW_GLOBAL_VAR int* KW_RESTRICT tipStates,
                                          const KW_GLOBAL_VAR REAL* KW_RESTRICT matrices,
                                          KW_GLOBAL_VAR REAL* composites,
                                          KW_GLOBAL_VAR REAL* scaleFactors,
                                          const KW_GLOBAL_VAR int* KW_RESTRICT records,
                                          const KW_GLOBAL_VAR int* KW_RESTRICT phases,
                                          int phaseCount,
                                          int patternCount,
                                          int categoryCount,
                                          int patternsPerGroup,
                                          int groupSize) {
    const int firstPattern = KW_GROUP_ID_0 * patternsPerGroup;
    for (int p = 0; p < phaseCount; p++) {              /* uniform trip count */
        const int first = phases[p];
        const int items = (phases[p + 1] - first) * patternsPerGroup;
        for (int w = KW_LOCAL_ID_0; w < items; w += groupSize) {
            const int step = w / patternsPerGroup;
            const int k = firstPattern + (w - step * patternsPerGroup);
            if (k < patternCount)
                contractStepAt(partials, tipStates, matrices, composites, scaleFactors,
                               records + (first + step) * CONTRACT_RECORD_SIZE, k, patternCount, categoryCount);
        }
        CONTRACT_GROUP_FENCE;                           /* this phase's outputs to the group's next phases */
    }
}
