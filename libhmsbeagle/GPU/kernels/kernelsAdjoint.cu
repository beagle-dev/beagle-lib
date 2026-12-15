#ifndef FW_HESSIAN_ONLY // the OpenCL Hessian program (GPUInterface::BuildHessianProgram) has only kernelsAll.cu's Hessian kernels
/*
 *  kernelsAdjoint.cu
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
 * The adjoint kernels (calculateAdjointCrossProducts), more than 4 states: in every GPU module, after kernelsSpectralIfDef.cu in the
 * spectral ones. They read post-order partials or tip states, top pre-order partials, the eigen decompositions and the
 * branch lengths, so dense and spectral instances use them alike.
 */

#if !defined(FW_OPENCL_CPU) || defined(SPECTRAL_FMA)   /* dense modules: GPUs only */

#ifndef SPECTRAL_FMA    /* as kernelsSpectralIfDef.cu's */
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
#endif

/* ═══════════════════════════════════════════════════════════════════════════
 * Adjoint cross-product kernel — generic N-state (OpenCL-compatible)
 *
 * Single launch, all branches at once (see kernelAdjointMergedN below):
 * grid = (S, categoryCount, branchCount), block = ADJOINT_BLOCK_SP_N threads.
 * One block computes one gradient row-group (a single real row, or a
 * complex-conjugate pair) for one branch/category — pattern reduction and
 * the integral-transform + atomicAdd both happen in that one block, no
 * intermediate global scratch buffer. Per-branch buffers are resolved via
 * a device offset-queue against pooled origins (see ADJOINT_QUEUE_STRIDE
 * and kernelAdjointMergedN below) rather than passed individually.
 *
 * This superseded an earlier two-phase (Phase1/Phase2 + global `dOpBuf`
 * scratch) design, and an intermediate one-launch-per-branch / bucketed
 * (up to 4 launches) design — both were implemented, verified, and
 * benchmarked against this merged version before being removed; see
 * STATUS.md/TODO.md for the full history and benchmark numbers.
 * ═══════════════════════════════════════════════════════════════════════════*/

#if defined(FW_OPENCL) && defined(DOUBLE_PRECISION)
#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable
#endif

/* ADJOINT_BLOCK_SP_N (64 on AMD and Apple GPUs, 128 elsewhere) is in GPUImplDefs.h, shared with KernelLauncher */

/* CAS-retry float/double atomic add, in its own KW_DEVICE_FUNC-free OpenCL
 * helper function rather than inlined as a macro at the call site.
 *
 * This split is load-bearing, not stylistic: with the CAS loop inlined
 * directly into kernelAdjointMergedN (compiled at PADDED_STATE_COUNT=32,
 * i.e. any state count that pads above 16 states, e.g. the 17-state case),
 * clEnqueueNDRangeKernel succeeds but clFinish() never returns — reproduced
 * down to a single block (no cross-block contention at all) and shown by
 * bisection to require *both* things at once: the atomic_cmpxchg call AND a
 * retry loop around it (a lone, non-looping atomic_cmpxchg — or the same
 * loop shape swapped for a different atomic like atomic_xchg — completes
 * fine; only "loop whose exit condition reads back an atomic's result"
 * hangs, regardless of do/while vs for(;;) syntax). That is consistent with
 * a known class of ROCm/LLVM AMDGPU backend bugs (this is ROCm 4.0.1, circa
 * 2020) around convergent-instruction handling for loops inlined into large,
 * register-heavy kernels; it is not a BEAGLE logic bug — the 16-state
 * (unpadded, S=16) build of the identical macro works correctly. Moving the
 * loop into its own `__attribute__((noinline))` function keeps it out of
 * the miscompiled inlined context and reliably avoids the hang. */
#ifndef ADJOINT_ATOMIC_ADD_GPU  /* may already be defined if both IfDef files merged */
#ifdef CUDA
#define ADJOINT_ATOMIC_ADD_GPU(ptr, val)  atomicAdd((ptr), (REAL)(val))
#elif defined(FW_TINYGPU_AMD)   /* HIP: GPUImplDefs.h's CAS atomicAdd, kept out of line as the OpenCL helpers below are */
KW_DEVICE_FUNC KW_NOINLINE void adjointAtomicAddTinyGPUAMD(REAL* p, REAL v) { atomicAdd(p, v); }
#define ADJOINT_ATOMIC_ADD_GPU(ptr, val)  adjointAtomicAddTinyGPUAMD((ptr), (REAL)(val))
#elif defined(DOUBLE_PRECISION)
__attribute__((noinline)) void adjointAtomicAddGpuDPHelper(__global long* _anp, double val) {
    long _ano, _ann;
    do { _ano = *_anp; _ann = as_long(as_double(_ano) + val); }
    while (atom_cmpxchg(_anp, _ano, _ann) != _ano);
}
#define ADJOINT_ATOMIC_ADD_GPU(ptr, val) \
    adjointAtomicAddGpuDPHelper((__global long*)(ptr), (double)(val))
#else
__attribute__((noinline)) void adjointAtomicAddGpuSPHelper(__global int* _anp, float val) {
    int _ano, _ann;
    do { _ano = *_anp; _ann = as_int(as_float(_ano) + val); }
    while (atomic_cmpxchg(_anp, _ano, _ann) != _ano);
}
#define ADJOINT_ATOMIC_ADD_GPU(ptr, val) \
    adjointAtomicAddGpuSPHelper((__global int*)(ptr), (float)(val))
#endif
#endif /* ADJOINT_ATOMIC_ADD_GPU */

/* fields 9-12: the branch's row of site log likelihoods and its scale buffers (kernelAdjointScaledSiteLogLk) */
#define ADJOINT_QUEUE_STRIDE 13

/* ── Pattern-parallel raw accumulation + single post-loop ievc rotation ────
 * First cut of this redesign parallelized threads over *output state* `rs`
 * instead of pattern (see git history / prior STATUS.md revision) — that
 * fixed register pressure and coalescing but, benchmarked, was a real
 * regression at moderate-to-large pattern counts (e.g. S=32, nPat=2000:
 * 0.803 -> 1.114 ms/branch, ~40% slower) because it cut per-block pattern
 * parallelism from ADJOINT_BLOCK_SP_N-way down to (ADJOINT_BLOCK_SP_N/S)-way — 4-way at
 * S=32 — and the `lhs` projection (`EVECT_COL . prePartials[k,:]`, O(S))
 * still has to happen once per pattern regardless, so throughput dropped
 * ~32x for the dominant, patterns-scaling term while only removing an S-way
 * redundancy elsewhere. Reverted to the design below, which keeps full
 * ADJOINT_BLOCK_SP_N-way pattern parallelism (matching the original kernel) and removes
 * *only* the redundant `ievc` projection — the part that was genuinely
 * S-fold redundant across the `S` per-row blocks (see STATUS.md's
 * O(S^3)-vs-O(S^2) derivation), without touching pattern-level parallelism
 * at all. Each thread still privately accumulates a RAW (not yet
 * ievc-rotated) REGOP[PADDED_STATE_COUNT] over its strided patterns —
 * register use is therefore unchanged from before at this step (still a
 * real cost at very large S, e.g. S=256; those sizes are untestable on
 * this machine today due to a separate, pre-existing GPU instance-creation
 * bug — see STATUS.md — so fixing it isn't verifiable here and is left as
 * a follow-on, not bundled into this already-large change). What *is* new:
 * no per-pattern `ievc` tile load/projection (removes the O(S) inner loop
 * and the `sIevcBuf`/`BLOCK_PEELING_SIZE` tiling it needed), and the
 * ievc rotation itself happens exactly once per block afterward
 * (ADJOINTN_ROTATE_ROW) instead of once per (block, pattern) — valid by
 * linearity since `ievc` is constant across every pattern in a segment. */
/* Extracted into its own `__attribute__((noinline))` helper (§5.4 of
 * GPU_ADJOINT_PLAN.md) — this is the single densest concentration of
 * `tid`-predicated, barrier-synchronized code in the kernel (a 32x-repeated
 * ADJOINT_BLOCK_SP_N-wide tree reduction), shared by every code path (isAllReal, singleton,
 * pairleader alike) and never previously isolated by the noinline treatment
 * already proven for the SINGLETON/PAIRLEADER bodies above. Giving it its
 * own function/register-allocation scope is a diagnostic for whether it is
 * the specific miscompiled hot spot behind the PADDED_STATE_COUNT=32
 * get_local_id(0) corruption documented in CLUSTER_AGENT_FINDINGS.md §3. */
KW_DEVICE_FUNC KW_NOINLINE void adjointAccumRowRaw(
        int tid, KW_LOCAL_VAR REAL* evectCol, bool isStates,
        KW_PRIVATE_VAR REAL* regOp, KW_LOCAL_VAR REAL* rawRow,
        KW_GLOBAL_VAR REAL* prePartials, KW_GLOBAL_VAR REAL* postPartials,
        KW_GLOBAL_VAR int* tipStates, KW_GLOBAL_VAR REAL* patternWeights, REAL sCatW,
        KW_GLOBAL_VAR REAL* perSiteLikelihoods, KW_LOCAL_VAR REAL* sRedBuf,
        int patternCount, int catOff) {
    for (int _rs_a = 0; _rs_a < PADDED_STATE_COUNT; _rs_a++) regOp[_rs_a] = (REAL)0;
    for (int _k_a = tid; _k_a < patternCount; _k_a += ADJOINT_BLOCK_SP_N) {
        REAL _lhs_a = (REAL)0;
        for (int _j_a = 0; _j_a < PADDED_STATE_COUNT; _j_a++)
            SPECTRAL_FMA(evectCol[_j_a], prePartials[catOff + _k_a*PADDED_STATE_COUNT + _j_a], _lhs_a);
        const REAL _lv_a = _lhs_a * (patternWeights[_k_a] * sCatW / exp(perSiteLikelihoods[_k_a]));
        if (isStates) {
            const int _st_a = tipStates[_k_a];
            if (_st_a >= PADDED_STATE_COUNT) {
                for (int _rs_a = 0; _rs_a < PADDED_STATE_COUNT; _rs_a++) regOp[_rs_a] += _lv_a;
            } else {
                regOp[_st_a] += _lv_a;
            }
        } else {
            for (int _rs_a = 0; _rs_a < PADDED_STATE_COUNT; _rs_a++)
                regOp[_rs_a] += _lv_a * postPartials[catOff + _k_a*PADDED_STATE_COUNT + _rs_a];
        }
    }
    for (int _rs_a = 0; _rs_a < PADDED_STATE_COUNT; _rs_a++) {
        sRedBuf[tid] = regOp[_rs_a];
        KW_LOCAL_FENCE;
        for (int _str_a = ADJOINT_BLOCK_SP_N >> 1; _str_a >= 1; _str_a >>= 1) {
            if (tid < _str_a) sRedBuf[tid] += sRedBuf[tid + _str_a];
            KW_LOCAL_FENCE;
        }
        if (tid == 0) rawRow[_rs_a] = sRedBuf[0];
        KW_LOCAL_FENCE;
    }
}

#define ADJOINTN_ACCUM_ROW_RAW(EVECT_COL, IS_STATES, REGOP, RAWROW) \
    adjointAccumRowRaw(tid, EVECT_COL, IS_STATES, REGOP, RAWROW, \
        prePartials, postPartials, tipStates, patternWeights, sCatW, \
        perSiteLikelihoods, sRedBuf, patternCount, catOff);

/* Rotate a raw (un-projected) row RAWROW[PADDED_STATE_COUNT] through `ievc`
 * once: ROTATED[rs'] = sum_rs RAWROW[rs] * ievc[rs*S + rs']. Valid for every
 * thread with tid (+ m*ADJOINT_BLOCK_SP_N) < PADDED_STATE_COUNT. The `ievc`
 * read for fixed `rs` is coalesced across threads (consecutive tid ==
 * consecutive rs' == consecutive addresses). O(S^2) total, done once per
 * block (not per pattern) — mathematically equivalent to the old
 * per-pattern `ievc` projection by linearity, since `ievc` is constant
 * across every pattern within one segment/branch. */
/* Extracted into its own noinline helper for the same reason and as part of
 * the same §5.4 diagnostic as adjointAccumRowRaw() above — smaller than that
 * one but shares the `tid`-indexed pattern with its own KW_LOCAL_FENCE. */
KW_DEVICE_FUNC KW_NOINLINE void adjointRotateRow(
        int tid, KW_LOCAL_VAR REAL* rawRow, KW_GLOBAL_VAR REAL* ievc, KW_LOCAL_VAR REAL* rotated) {
    const int _rrpt = (PADDED_STATE_COUNT + ADJOINT_BLOCK_SP_N - 1) / ADJOINT_BLOCK_SP_N;
    for (int _m = 0; _m < _rrpt; _m++) {
        const int _rsp = tid + _m * ADJOINT_BLOCK_SP_N;
        if (_rsp < PADDED_STATE_COUNT) {
            REAL _acc = (REAL)0;
            for (int _rs = 0; _rs < PADDED_STATE_COUNT; _rs++)
                SPECTRAL_FMA(rawRow[_rs], ievc[_rs*PADDED_STATE_COUNT + _rsp], _acc);
            rotated[_rsp] = _acc;
        }
    }
    KW_LOCAL_FENCE;
}

#define ADJOINTN_ROTATE_ROW(RAWROW, ROTATED) \
    adjointRotateRow(tid, RAWROW, ievc, ROTATED);

/* Apply the all-real integral transform to a single reduced row DEST[S] and
 * atomicAdd into dGradient row `ROW`. Verbatim math from
 * kernelAdjointPhase2AllRealN, tid==0 only (one block == one row already,
 * unlike Phase2 where one thread per row shared a block). */
#define ADJOINTN_APPLY_ALLREAL_ROW(DEST, ROW) \
    if (tid == 0) { \
        const int _S_p = PADDED_STATE_COUNT; \
        const REAL _la_p = sEvalR[ROW], _ea_p = sExpat[ROW]; \
        for (int _rs_p = 0; _rs_p < _S_p; _rs_p++) { \
            const REAL _co_p = (t * fabs(_la_p - sEvalR[_rs_p]) < (REAL)1e-12) \
                ? t * _ea_p : (_ea_p - sExpat[_rs_p]) / (_la_p - sEvalR[_rs_p]); \
            ADJOINT_ATOMIC_ADD_GPU(&dGradient[(ROW)*_S_p+_rs_p], (DEST)[_rs_p] * _co_p); \
        } \
    }

/* Apply the complex-eigenvalue integral transform. Verbatim math from
 * kernelAdjointPhase2ComplexN's two branches, tid==0 only, reading the
 * shared reduced rows sOpRow0[S] (row `ls`) and, for the pair-leader case,
 * sOpRow1[S] (row `ls+1`) instead of dOpBuf.
 *
 * Each branch's per-iteration body is pulled into its own
 * `__attribute__((noinline))` helper function, the same treatment already
 * applied to the atomic CAS-retry loop above and for the same reason: these
 * bodies carry a lot of REAL temporaries (the complex-pair branch alone has
 * ~30), and inlining them directly into the `for` loop inside
 * kernelAdjointMergedN (compiled at PADDED_STATE_COUNT=32) was observed to
 * produce silently-wrong (NaN) results that turned into a hard GPU page
 * fault the moment unrelated code (e.g. a debug printf) was added nearby —
 * i.e. correctness that depended on incidental register allocation/code
 * layout, the signature of the ROCm 4.0.1 AMDGPU-backend miscompilation
 * class documented above, not a BEAGLE logic bug. Keeping only the cheap
 * loop control (the `for` and the `_ri` branch dispatch) inlined and moving
 * the heavy arithmetic out-of-line avoids it, matching the CAS-loop fix. */
KW_DEVICE_FUNC KW_NOINLINE void adjointSingletonRealStep(
        KW_GLOBAL_VAR REAL* dGradient, int _S_c, int ls, int _rs_c, REAL t,
        REAL _ea_c, REAL _la_c,
        KW_LOCAL_VAR REAL* sEvalR, KW_LOCAL_VAR REAL* sExpat, KW_LOCAL_VAR REAL* sOpRow0) {
    const REAL _co_c = (t * fabs(_la_c - sEvalR[_rs_c]) < (REAL)1e-12)
        ? t * _ea_c : (_ea_c - sExpat[_rs_c]) / (_la_c - sEvalR[_rs_c]);
    ADJOINT_ATOMIC_ADD_GPU(&dGradient[ls*_S_c+_rs_c], sOpRow0[_rs_c] * _co_c);
}

KW_DEVICE_FUNC KW_NOINLINE void adjointSingletonComplexStep(
        KW_GLOBAL_VAR REAL* dGradient, int _S_c, int ls, int _rs_c, REAL t,
        REAL _ea_c, REAL _la_c, REAL _ri_c,
        KW_LOCAL_VAR REAL* sEvalR, KW_LOCAL_VAR REAL* sExpat, KW_LOCAL_VAR REAL* sCosbt,
        KW_LOCAL_VAR REAL* sSinbt, KW_LOCAL_VAR REAL* sOpRow0) {
    const REAL _sr_c = sEvalR[_rs_c] - _la_c;
    const REAL _dn_c = _sr_c*_sr_c + _ri_c*_ri_c;
    REAL _i0_c, _i1_c;
    if (_dn_c < (REAL)1e-12) { _i0_c = t; _i1_c = (REAL)0; }
    else {
        const REAL _ex_c = sExpat[_rs_c] / _ea_c;
        _i0_c = (_ex_c*(_sr_c*sCosbt[_rs_c]+_ri_c*sSinbt[_rs_c])-_sr_c)/_dn_c;
        _i1_c = (_ex_c*(_sr_c*sSinbt[_rs_c]-_ri_c*sCosbt[_rs_c])+_ri_c)/_dn_c;
    }
    const REAL _c0_c = _ea_c*_i0_c, _c1_c = _ea_c*_i1_c;
    const REAL _n0_c = sOpRow0[_rs_c], _n1_c = sOpRow0[_rs_c+1];
    ADJOINT_ATOMIC_ADD_GPU(&dGradient[ls*_S_c+_rs_c],     _c0_c*_n0_c+_c1_c*_n1_c);
    ADJOINT_ATOMIC_ADD_GPU(&dGradient[ls*_S_c+_rs_c+1], -_c1_c*_n0_c+_c0_c*_n1_c);
}

KW_DEVICE_FUNC KW_NOINLINE void adjointSingletonLoop(
        int tid, int ls, REAL t, KW_GLOBAL_VAR REAL* dGradient,
        KW_LOCAL_VAR REAL* sEvalR, KW_LOCAL_VAR REAL* sEvalI, KW_LOCAL_VAR REAL* sExpat,
        KW_LOCAL_VAR REAL* sCosbt, KW_LOCAL_VAR REAL* sSinbt, KW_LOCAL_VAR REAL* sOpRow0) {
    if (tid != 0) return;
    const int _S_c = PADDED_STATE_COUNT;
    const REAL _ea_c = sExpat[ls], _la_c = sEvalR[ls];
    for (int _rs_c = 0; _rs_c < _S_c; ) {
        const REAL _ri_c = sEvalI[_rs_c];
        if (_ri_c == (REAL)0) {
            adjointSingletonRealStep(dGradient, _S_c, ls, _rs_c, t, _ea_c, _la_c,
                                      sEvalR, sExpat, sOpRow0);
            _rs_c++;
        } else {
            adjointSingletonComplexStep(dGradient, _S_c, ls, _rs_c, t, _ea_c, _la_c, _ri_c,
                                         sEvalR, sExpat, sCosbt, sSinbt, sOpRow0);
            _rs_c += 2;
        }
    }
}

#define ADJOINTN_APPLY_COMPLEX_SINGLETON() \
    adjointSingletonLoop(tid, ls, t, dGradient, sEvalR, sEvalI, sExpat, sCosbt, sSinbt, sOpRow0);

KW_DEVICE_FUNC KW_NOINLINE void adjointPairleaderRealStep(
        KW_GLOBAL_VAR REAL* dGradient, int _S_q, int ls, int _rs_q, REAL t,
        REAL _lr_q, REAL _li_q, REAL _ec_q, REAL _es_q, REAL _cI_q, REAL _sI_q, REAL _ea_q,
        KW_LOCAL_VAR REAL* sEvalR, KW_LOCAL_VAR REAL* sExpat,
        KW_LOCAL_VAR REAL* sOpRow0, KW_LOCAL_VAR REAL* sOpRow1) {
    const REAL _sr_q = sEvalR[_rs_q] - _lr_q;
    const REAL _dn_q = _sr_q*_sr_q + _li_q*_li_q;
    REAL _i0_q, _i1_q;
    if (_dn_q < (REAL)1e-12) { _i0_q = t; _i1_q = (REAL)0; }
    else {
        const REAL _ex_q = sExpat[_rs_q] / _ea_q;
        _i0_q = (_ex_q*(_sr_q*_cI_q+_li_q*_sI_q)-_sr_q)/_dn_q;
        _i1_q = (_ex_q*(_sr_q*_sI_q-_li_q*_cI_q)+_li_q)/_dn_q;
    }
    const REAL _p0_q=_ec_q*_i0_q+_es_q*_i1_q, _p1_q=_ec_q*_i1_q-_es_q*_i0_q;
    const REAL _p2_q=_es_q*_i0_q-_ec_q*_i1_q, _p3_q=_es_q*_i1_q+_ec_q*_i0_q;
    const REAL _n0_q=sOpRow0[_rs_q], _n1_q=sOpRow1[_rs_q];
    ADJOINT_ATOMIC_ADD_GPU(&dGradient[ls*_S_q+_rs_q],     _p0_q*_n0_q+_p1_q*_n1_q);
    ADJOINT_ATOMIC_ADD_GPU(&dGradient[(ls+1)*_S_q+_rs_q], _p2_q*_n0_q+_p3_q*_n1_q);
}

KW_DEVICE_FUNC KW_NOINLINE void adjointPairleaderComplexStep(
        KW_GLOBAL_VAR REAL* dGradient, int _S_q, int ls, int _rs_q, REAL t,
        REAL _lr_q, REAL _li_q, REAL _ec_q, REAL _es_q, REAL _cI_q, REAL _sI_q, REAL _ea_q,
        REAL _ri_q,
        KW_LOCAL_VAR REAL* sEvalR, KW_LOCAL_VAR REAL* sExpat, KW_LOCAL_VAR REAL* sCosbt, KW_LOCAL_VAR REAL* sSinbt,
        KW_LOCAL_VAR REAL* sOpRow0, KW_LOCAL_VAR REAL* sOpRow1) {
    const REAL _rr_q=sEvalR[_rs_q], _ri2_q=_ri_q;
    const REAL _sr_q=_rr_q-_lr_q, _si1_q=_li_q+_ri2_q, _si2_q=_ri2_q-_li_q;
    const REAL _sr2_q=_sr_q*_sr_q;
    const REAL _d1_q=_sr2_q+_si1_q*_si1_q, _d2_q=_sr2_q+_si2_q*_si2_q;
    const REAL _ex_q=(_d1_q>=(REAL)1e-12||_d2_q>=(REAL)1e-12) ? sExpat[_rs_q]/_ea_q : (REAL)0;
    const REAL _clcr_q=_cI_q*sCosbt[_rs_q], _slsr_q=_sI_q*sSinbt[_rs_q];
    const REAL _clsr_q=_cI_q*sSinbt[_rs_q], _slcr_q=_sI_q*sCosbt[_rs_q];
    REAL _i1r_q,_i1i_q;
    if (_d1_q<(REAL)1e-12){_i1r_q=t;_i1i_q=(REAL)0;}
    else{
        const REAL _cs1_q=_clcr_q-_slsr_q, _sn1_q=_slcr_q+_clsr_q;
        _i1r_q=(_sr_q*(_ex_q*_cs1_q-(REAL)1)+_si1_q*_ex_q*_sn1_q)/_d1_q;
        _i1i_q=(_sr_q*_ex_q*_sn1_q-_si1_q*(_ex_q*_cs1_q-(REAL)1))/_d1_q;
    }
    REAL _i2r_q,_i2i_q;
    if (_d2_q<(REAL)1e-12){_i2r_q=t;_i2i_q=(REAL)0;}
    else{
        const REAL _cs2_q=_clcr_q+_slsr_q, _sn2_q=_clsr_q-_slcr_q;
        _i2r_q=(_sr_q*(_ex_q*_cs2_q-(REAL)1)+_si2_q*_ex_q*_sn2_q)/_d2_q;
        _i2i_q=(_sr_q*_ex_q*_sn2_q-_si2_q*(_ex_q*_cs2_q-(REAL)1))/_d2_q;
    }
    const REAL _pr_q=_ec_q*_i1r_q+_es_q*_i1i_q, _pi_q=_ec_q*_i1i_q-_es_q*_i1r_q;
    const REAL _mr_q=_ec_q*_i2r_q-_es_q*_i2i_q, _mi_q=_ec_q*_i2i_q+_es_q*_i2r_q;
    const REAL _A_q=(REAL)0.5*(_mr_q+_pr_q), _B_q=(REAL)0.5*(_mi_q+_pi_q);
    const REAL _C_q=(REAL)0.5*(_pi_q-_mi_q), _D_q=(REAL)0.5*(_mr_q-_pr_q);
    const REAL _n00_q=sOpRow0[_rs_q],  _n01_q=sOpRow0[_rs_q+1];
    const REAL _n10_q=sOpRow1[_rs_q], _n11_q=sOpRow1[_rs_q+1];
    ADJOINT_ATOMIC_ADD_GPU(&dGradient[ls*_S_q+_rs_q],          _A_q*_n00_q+_B_q*_n01_q+_C_q*_n10_q+_D_q*_n11_q);
    ADJOINT_ATOMIC_ADD_GPU(&dGradient[ls*_S_q+_rs_q+1],       -_B_q*_n00_q+_A_q*_n01_q-_D_q*_n10_q+_C_q*_n11_q);
    ADJOINT_ATOMIC_ADD_GPU(&dGradient[(ls+1)*_S_q+_rs_q],     -_C_q*_n00_q-_D_q*_n01_q+_A_q*_n10_q+_B_q*_n11_q);
    ADJOINT_ATOMIC_ADD_GPU(&dGradient[(ls+1)*_S_q+_rs_q+1],    _D_q*_n00_q-_C_q*_n01_q-_B_q*_n10_q+_A_q*_n11_q);
}

#define ADJOINTN_APPLY_COMPLEX_PAIRLEADER() \
    if (tid == 0) { \
        const int _S_q = PADDED_STATE_COUNT; \
        const REAL _lr_q = sEvalR[ls], _li_q = sEvalI[ls]; \
        const REAL _ec_q = sExpatC[ls], _es_q = sExpatS[ls]; \
        const REAL _cI_q = sCosbt[ls],  _sI_q = sSinbt[ls]; \
        const REAL _ea_q = sExpat[ls]; \
        for (int _rs_q = 0; _rs_q < _S_q; ) { \
            const REAL _ri_q = sEvalI[_rs_q]; \
            if (_ri_q == (REAL)0) { \
                adjointPairleaderRealStep(dGradient, _S_q, ls, _rs_q, t, \
                                           _lr_q, _li_q, _ec_q, _es_q, _cI_q, _sI_q, _ea_q, \
                                           sEvalR, sExpat, sOpRow0, sOpRow1); \
                _rs_q++; \
            } else { \
                adjointPairleaderComplexStep(dGradient, _S_q, ls, _rs_q, t, \
                                              _lr_q, _li_q, _ec_q, _es_q, _cI_q, _sI_q, _ea_q, _ri_q, \
                                              sEvalR, sExpat, sCosbt, sSinbt, sOpRow0, sOpRow1); \
                _rs_q += 2; \
            } \
        } \
    }

/* ═══════════════════════════════════════════════════════════════════════════
 * Adjoint cross-product kernel — generic N-state, MERGED single launch
 * (Stage 3 of the single-launch redesign — see STATUS.md/TODO.md)
 *
 * One kernel, one launch covering every branch in a call regardless of
 * (isStates,isAllReal) — grid.z spans all `count` branches, not a bucket.
 * `isStates`/`isAllReal` are read per-block from the offset-queue record
 * (fields 2 and 8) and branched on at runtime; since both are uniform
 * across every thread in a block (same record for the whole block), this
 * costs a branch, not warp/wavefront divergence. Reuses the exact same
 * ADJOINTN_* macros as the fused/batched kernels above — no math
 * duplicated, only the dispatch is different.
 * ═══════════════════════════════════════════════════════════════════════════*/

KW_GLOBAL_KERNEL void kernelAdjointMergedN(
        KW_GLOBAL_VAR REAL* KW_RESTRICT partialsOrigin,
        KW_GLOBAL_VAR int*  KW_RESTRICT statesOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evecTOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievcOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evalOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT distOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT patternWeights,
        KW_GLOBAL_VAR REAL* KW_RESTRICT categoryWeights,
        KW_GLOBAL_VAR REAL* KW_RESTRICT siteLogLkOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT gradientOrigin,
        KW_GLOBAL_VAR unsigned int* KW_RESTRICT adjointQueue,
        int totalPatterns,
        int patternCount,
        int partialsStride,
        int statesStride) { /* the padded rows' stride; the patterns summed (the padding has no weights) */

    const int tid    = KW_LOCAL_ID_0;
    const int ls     = KW_GROUP_ID_0;
    const int cat    = KW_GROUP_ID_1;
    const int branch = KW_GROUP_ID_2;
    KW_GLOBAL_VAR const unsigned int* rec = adjointQueue + branch * ADJOINT_QUEUE_STRIDE;

    const bool isStates  = (rec[2] != 0u);
    const bool isAllReal = (rec[8] != 0u);

    KW_GLOBAL_VAR REAL* perSiteLikelihoods = siteLogLkOrigin + rec[9];   // this branch's row (rescaled or not)

    KW_GLOBAL_VAR REAL* prePartials  = partialsOrigin + POOL_SLOT(rec[0], partialsStride);
    KW_GLOBAL_VAR REAL* postPartials = partialsOrigin + POOL_SLOT(rec[1], partialsStride);
    KW_GLOBAL_VAR int*  tipStates    = statesOrigin    + POOL_SLOT(rec[1], statesStride);
    KW_GLOBAL_VAR REAL* evecT        = evecTOrigin     + rec[3];
    KW_GLOBAL_VAR REAL* ievc         = ievcOrigin      + rec[4];
    KW_GLOBAL_VAR REAL* eigenValues  = evalOrigin      + rec[5];
    KW_GLOBAL_VAR REAL* distances    = distOrigin      + rec[6];
    KW_GLOBAL_VAR REAL* dGradient    = gradientOrigin  + rec[7];

    KW_LOCAL_MEM REAL sEvecTCol [PADDED_STATE_COUNT];
    KW_LOCAL_MEM REAL sEvecTCol1[PADDED_STATE_COUNT];
    KW_LOCAL_MEM REAL sCatW;
    KW_LOCAL_MEM REAL sRedBuf   [ADJOINT_BLOCK_SP_N];
    KW_LOCAL_MEM REAL sEvalR    [PADDED_STATE_COUNT];
    KW_LOCAL_MEM REAL sEvalI    [PADDED_STATE_COUNT];
    KW_LOCAL_MEM REAL sExpat    [PADDED_STATE_COUNT];
    KW_LOCAL_MEM REAL sCosbt    [PADDED_STATE_COUNT];
    KW_LOCAL_MEM REAL sSinbt    [PADDED_STATE_COUNT];
    KW_LOCAL_MEM REAL sExpatC   [PADDED_STATE_COUNT];
    KW_LOCAL_MEM REAL sExpatS   [PADDED_STATE_COUNT];
    KW_LOCAL_MEM REAL sRawRow0  [PADDED_STATE_COUNT];
    KW_LOCAL_MEM REAL sRawRow1  [PADDED_STATE_COUNT];
    KW_LOCAL_MEM REAL sOpRow0   [PADDED_STATE_COUNT];
    KW_LOCAL_MEM REAL sOpRow1   [PADDED_STATE_COUNT];

    for (int i = tid; i < PADDED_STATE_COUNT; i += ADJOINT_BLOCK_SP_N) {
        sEvecTCol[i] = evecT[i * PADDED_STATE_COUNT + ls];
        sEvalR[i]    = eigenValues[i];
        sEvalI[i]    = isAllReal ? (REAL)0 : eigenValues[PADDED_STATE_COUNT + i];
    }
    if (tid == 0) sCatW = categoryWeights[cat];
    KW_LOCAL_FENCE;

    const REAL t = distances[cat];
    const int catOff  = cat * totalPatterns * PADDED_STATE_COUNT;
    REAL regOp[PADDED_STATE_COUNT];

    if (isAllReal) {
        for (int i = tid; i < PADDED_STATE_COUNT; i += ADJOINT_BLOCK_SP_N) sExpat[i] = exp(sEvalR[i] * t);
        KW_LOCAL_FENCE;

        ADJOINTN_ACCUM_ROW_RAW(sEvecTCol, isStates, regOp, sRawRow0)
        ADJOINTN_ROTATE_ROW(sRawRow0, sOpRow0)
        ADJOINTN_APPLY_ALLREAL_ROW(sOpRow0, ls)
    } else {
        /* Pairs by position (eigenValues[2S + ls], see SPECTRAL_EXP_TERMS_GPU): the
         * first of a pair leads it, and the second's block has no work. */
        const int pairPosition = (int) eigenValues[2 * PADDED_STATE_COUNT + ls];
        if (pairPosition < 0) return;
        const bool isPairLeader = (pairPosition > 0);
        for (int i = tid; i < PADDED_STATE_COUNT; i += ADJOINT_BLOCK_SP_N) {
            if (isPairLeader)
                sEvecTCol1[i] = evecT[i * PADDED_STATE_COUNT + (ls+1)];
            const REAL e = exp(sEvalR[i] * t);
            sExpat[i] = e;
            REAL sv, cv;
            SPECTRAL_SINCOS(sEvalI[i] * t, sv, cv);
            sCosbt[i] = cv; sSinbt[i] = sv;
            sExpatC[i] = e * cv; sExpatS[i] = e * sv;
        }
        KW_LOCAL_FENCE;

        ADJOINTN_ACCUM_ROW_RAW(sEvecTCol, isStates, regOp, sRawRow0)
        ADJOINTN_ROTATE_ROW(sRawRow0, sOpRow0)

        if (isPairLeader) {
            ADJOINTN_ACCUM_ROW_RAW(sEvecTCol1, isStates, regOp, sRawRow1)
            ADJOINTN_ROTATE_ROW(sRawRow1, sOpRow1)
            ADJOINTN_APPLY_COMPLEX_PAIRLEADER()
        } else {
            ADJOINTN_APPLY_COMPLEX_SINGLETON()
        }
    }
}

/* ═══════════════════════════════════════════════════════════════════════════
 * Adjoint cross-product kernels — generic N-state, few patterns
 *
 * kernelAdjointMergedN's quantity when at most ADJOINT_LOWRANK_MAX_PATTERNS
 * patterns are summed (BeagleGPUSpectralImpl chooses), with no atomics and a
 * fixed order of summation: the gradient's bits do not depend on scheduling.
 *
 * For one (branch, category) "slot", row ls of the rotated cross product,
 *     Op[ls,r] = sum_rs (sum_k A_k[ls] p_k[rs]) ievc[rs*S+r],
 * with A_k[ls] = w_k sum_j evecT[j*S+ls] pre_k[j] and p_k the post-order
 * vector (partials, a tip's state, or all ones for a missing state), is
 *     Op[ls,r] = sum_k A_k[ls] C_k[r],   C_k[r] = sum_rs p_k[rs] ievc[rs*S+r].
 * The four transform helpers above multiply Op by a divided difference of the
 * slot's exponentials. Written as in BeagleCPUAdjointSSE.hpp, each is the
 * slot's numerator (a difference of exponentials, or t e for a degenerate
 * pair) over a denominator that depends on the eigenvalues only, so a cell's
 * sum over the slots is the sum of the numerators over one denominator.
 * Per chunk of one eigen decomposition's slots, in the in-order queue:
 *   kernelAdjointLowRankPrepN: a block per slot writes A_k, C_k, the
 *     exponentials X (e at a real index, e cos and e sin at a pair's two
 *     positions) and t to the slot's record in the scratch;
 *   kernelAdjointLowRankSlabN: a thread per gradient unit (a real or pair row
 *     by a real or pair column: 1, 2 or 4 cells) sums the numerators over a
 *     slab of slots, in slot order, into the slab's plane;
 *   kernelAdjointLowRankReduceN: a thread per unit sums the planes in slab
 *     order, divides once by the unit's denominator and adds into the
 *     gradient.
 * Prep's first block also writes the unit lists to the head of the scratch:
 * the real indices and the pair leaders below the state count, by their
 * positions (eigenValues[2S + i]: 0 real, +1 a pair's first, -1 its second),
 * as {nr, np, R[nr], P[np]} in Reals.
 * ═══════════════════════════════════════════════════════════════════════════*/

#define ADJOINT_LOWRANK_PP 0   /* pair row (l, l+1) by pair column (r, r+1): 4 cells */
#define ADJOINT_LOWRANK_PR 1   /* pair row by real column: (l, r), (l+1, r) */
#define ADJOINT_LOWRANK_RP 2   /* real row by pair column: (l, r), (l, r+1) */
#define ADJOINT_LOWRANK_RR 3   /* real row by real column: (l, r) */

/* A unit's degeneracy, which does not depend on t: the helpers' own tests
 * (adjointSingletonComplexStep's dn, adjointPairleaderRealStep's dn,
 * adjointPairleaderComplexStep's d1 and d2). RR: 1 if the two eigenvalues are
 * equal, so that t |dl| < 1e-12 holds for every t. RP, PR: 1 if dn < 1e-12.
 * PP: bit 0 if d1 < 1e-12, bit 1 if d2 < 1e-12. One out-of-line function for
 * Slab and Reduce, so that the two cannot classify a unit differently. */
KW_DEVICE_FUNC KW_NOINLINE int adjointLowRankUnitClass(
        KW_GLOBAL_VAR REAL* eigenValues, int region, int l, int r) {
    const REAL sr = eigenValues[r] - eigenValues[l];
    if (region == ADJOINT_LOWRANK_RR) return (sr == (REAL)0) ? 1 : 0;
    if (region != ADJOINT_LOWRANK_PP) {
        const REAL b = eigenValues[PADDED_STATE_COUNT + (region == ADJOINT_LOWRANK_RP ? r : l)];
        return (sr*sr + b*b < (REAL)1e-12) ? 1 : 0;
    }
    const REAL li = eigenValues[PADDED_STATE_COUNT + l], ri = eigenValues[PADDED_STATE_COUNT + r];
    const REAL si1 = li + ri, si2 = ri - li, sr2 = sr*sr;
    return ((sr2 + si1*si1 < (REAL)1e-12) ? 1 : 0) | ((sr2 + si2*si2 < (REAL)1e-12) ? 2 : 0);
}

/* Unit u of a region: its row l and column r (a pair's leader), from the unit
 * lists U = {nr, np, R[nr], P[np]}. Rows are the slow index. */
KW_DEVICE_FUNC void adjointLowRankUnitCell(
        KW_GLOBAL_VAR REAL* U, int region, int u, KW_PRIVATE_VAR int* l, KW_PRIVATE_VAR int* r) {
    const int nr = (int)U[0], np = (int)U[1];
    KW_GLOBAL_VAR REAL* R = U + 2;
    KW_GLOBAL_VAR REAL* P = R + nr;
    if (region == ADJOINT_LOWRANK_PP)      { *l = (int)P[u / np]; *r = (int)P[u % np]; }
    else if (region == ADJOINT_LOWRANK_PR) { *l = (int)P[u / nr]; *r = (int)R[u % nr]; }
    else if (region == ADJOINT_LOWRANK_RP) { *l = (int)R[u / np]; *r = (int)P[u % np]; }
    else                                   { *l = (int)R[u / nr]; *r = (int)R[u % nr]; }
}

KW_GLOBAL_KERNEL void kernelAdjointLowRankPrepN(
        KW_GLOBAL_VAR REAL* KW_RESTRICT partialsOrigin,
        KW_GLOBAL_VAR int*  KW_RESTRICT statesOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evecTOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT ievcOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evalOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT distOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT patternWeights,
        KW_GLOBAL_VAR REAL* KW_RESTRICT categoryWeights,
        KW_GLOBAL_VAR REAL* KW_RESTRICT siteLogLkOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT scratch,
        KW_GLOBAL_VAR unsigned int* KW_RESTRICT adjointQueue,
        int totalPatterns,   /* the padded rows' stride */
        int patternCount,    /* K, the patterns summed: at most ADJOINT_LOWRANK_MAX_PATTERNS */
        int categoryCount,
        int stateCount,      /* the unit lists' bound */
        int firstSlot,
        int partialsStride,
        int statesStride) {     /* the chunk's first slot (branch-major); block j writes record j */

    const int tid  = KW_LOCAL_ID_0;
    const int slot = firstSlot + KW_GROUP_ID_0;
    const int q    = slot / categoryCount;   /* the branch's record in the queue */
    const int cat  = slot - q * categoryCount;
    KW_GLOBAL_VAR const unsigned int* rec = adjointQueue + q * ADJOINT_QUEUE_STRIDE;

    const bool isStates  = (rec[2] != 0u);
    const bool isAllReal = (rec[8] != 0u);

    KW_GLOBAL_VAR REAL* perSiteLikelihoods = siteLogLkOrigin + rec[9];

    KW_GLOBAL_VAR REAL* prePartials  = partialsOrigin + POOL_SLOT(rec[0], partialsStride);
    KW_GLOBAL_VAR REAL* postPartials = partialsOrigin + POOL_SLOT(rec[1], partialsStride);
    KW_GLOBAL_VAR int*  tipStates    = statesOrigin    + POOL_SLOT(rec[1], statesStride);
    KW_GLOBAL_VAR REAL* evecT        = evecTOrigin     + rec[3];
    KW_GLOBAL_VAR REAL* ievc         = ievcOrigin      + rec[4];
    KW_GLOBAL_VAR REAL* eigenValues  = evalOrigin      + rec[5];
    KW_GLOBAL_VAR REAL* distances    = distOrigin      + rec[6];

    const int S = PADDED_STATE_COUNT;
    KW_GLOBAL_VAR REAL* out = scratch + ADJOINT_LOWRANK_UNITS_REALS(PADDED_STATE_COUNT)
                                      + KW_GROUP_ID_0 * ADJOINT_LOWRANK_RECORD_REALS(patternCount, PADDED_STATE_COUNT);
    KW_GLOBAL_VAR REAL* X   = out + 2 * patternCount * S;

    KW_LOCAL_MEM int sPos[PADDED_STATE_COUNT];
    if (KW_GROUP_ID_0 == 0) {   /* the chunk's unit lists (one eigen decomposition), from its first block */
        for (int i = tid; i < PADDED_STATE_COUNT; i += ADJOINT_BLOCK_SP_N)
            sPos[i] = isAllReal ? 0 : (int) eigenValues[2 * PADDED_STATE_COUNT + i];
        KW_LOCAL_FENCE;   /* the same branch for the whole block */
        if (tid == 0) {
            int nr = 0, np = 0;
            KW_NO_UNROLL
            for (int i = 0; i < stateCount; i++) if (sPos[i] == 0) scratch[2 + nr++] = (REAL) i;
            KW_NO_UNROLL
            for (int i = 0; i < stateCount; i++) if (sPos[i] > 0)  scratch[2 + nr + np++] = (REAL) i;
            scratch[0] = (REAL) nr; scratch[1] = (REAL) np;
        }
    }

    const REAL t = distances[cat];
    const REAL catW = categoryWeights[cat];
    const int catOff = cat * totalPatterns * PADDED_STATE_COUNT;

    for (int i = tid; i < PADDED_STATE_COUNT; i += ADJOINT_BLOCK_SP_N) {
        /* a pair's leader writes both of its positions: e cos, e sin (its
         * second writes nothing); a real index e */
        const int pairPosition = isAllReal ? 0 : (int) eigenValues[2 * PADDED_STATE_COUNT + i];
        if (pairPosition >= 0) {
            const REAL e = exp(eigenValues[i] * t);
            if (pairPosition == 0) {
                X[i] = e;
            } else {
                REAL sv, cv;
                SPECTRAL_SINCOS(eigenValues[PADDED_STATE_COUNT + i] * t, sv, cv);
                X[i] = e * cv; X[i + 1] = e * sv;
            }
        }
        for (int k = 0; k < patternCount; k++) {
            REAL lhs = (REAL)0;
            KW_NO_UNROLL   /* comgr would unroll and spill these state loops (GPUImplDefs.h) */
            for (int j = 0; j < PADDED_STATE_COUNT; j++)
                SPECTRAL_FMA(evecT[j * PADDED_STATE_COUNT + i], prePartials[catOff + k*PADDED_STATE_COUNT + j], lhs);
            out[k * S + i] = lhs * (patternWeights[k] * catW / exp(perSiteLikelihoods[k]));
            REAL rhs = (REAL)0;
            if (isStates) {
                const int st = tipStates[k];
                if (st >= PADDED_STATE_COUNT) {
                    KW_NO_UNROLL
                    for (int rs = 0; rs < PADDED_STATE_COUNT; rs++) rhs += ievc[rs * PADDED_STATE_COUNT + i];
                } else {
                    rhs = ievc[st * PADDED_STATE_COUNT + i];
                }
            } else {
                KW_NO_UNROLL
                for (int rs = 0; rs < PADDED_STATE_COUNT; rs++)
                    SPECTRAL_FMA(postPartials[catOff + k*PADDED_STATE_COUNT + rs], ievc[rs * PADDED_STATE_COUNT + i], rhs);
            }
            out[(patternCount + k) * S + i] = rhs;
        }
    }
    if (tid == 0) X[S] = t;
}

/* A slab's sums, one function per region, each over the slab's nSlots records
 * (from rec, RS Reals apart) in order. op(i, j) is sum_k A_k[i] C_k[j], one
 * FMA chain in k order as kernelAdjointMergedN's rows. Each writes its unit's
 * cells of the slab's plane: no other thread writes them. */

KW_DEVICE_FUNC KW_NOINLINE void adjointLowRankSlabRR(
        KW_GLOBAL_VAR REAL* rec, int RS, int nSlots, int K, int cls, REAL dl, int l, int r,
        KW_GLOBAL_VAR REAL* plane) {
    const int S = PADDED_STATE_COUNT;
    REAL acc = (REAL)0;
    KW_NO_UNROLL
    for (int s = 0; s < nSlots; s++, rec += RS) {
        REAL op = (REAL)0;
        KW_NO_UNROLL
        for (int k = 0; k < K; k++) SPECTRAL_FMA(rec[k * S + l], rec[(K + k) * S + r], op);
        KW_GLOBAL_VAR REAL* X = rec + 2 * K * S;
        const REAL t = X[S];
        REAL c;   /* adjointSingletonRealStep's co times dl, divided by dl in Reduce */
        if (cls)                                c = t * X[l];          /* equal eigenvalues: no division */
        else if (t * fabs(dl) < (REAL)1e-12)    c = (t * X[l]) * dl;   /* degenerate in this slot */
        else                                    c = X[l] - X[r];
        SPECTRAL_FMA(op, c, acc);
    }
    plane[l * S + r] = acc;
}

KW_DEVICE_FUNC KW_NOINLINE void adjointLowRankSlabRP(
        KW_GLOBAL_VAR REAL* rec, int RS, int nSlots, int K, int cls, int l, int r,
        KW_GLOBAL_VAR REAL* plane) {
    const int S = PADDED_STATE_COUNT;
    REAL aR = (REAL)0, aI = (REAL)0;   /* sum of w (n0 + i n1) */
    KW_NO_UNROLL
    for (int s = 0; s < nSlots; s++, rec += RS) {
        REAL n0 = (REAL)0, n1 = (REAL)0;
        KW_NO_UNROLL
        for (int k = 0; k < K; k++) {
            SPECTRAL_FMA(rec[k * S + l], rec[(K + k) * S + r],     n0);
            SPECTRAL_FMA(rec[k * S + l], rec[(K + k) * S + r + 1], n1);
        }
        KW_GLOBAL_VAR REAL* X = rec + 2 * K * S;
        REAL wr, wi;   /* w = wr - i wi */
        if (cls) { const REAL te = X[S] * X[l]; wr = te; wi = (REAL)0; }   /* t e_l */
        else     { wr = X[r] - X[l]; wi = X[r + 1]; }                      /* conj(E_r) - e_l */
        SPECTRAL_FMA(wr, n0, aR); SPECTRAL_FMA(wi, n1, aR);
        SPECTRAL_FMA(wr, n1, aI); SPECTRAL_FMA(-wi, n0, aI);
    }
    plane[l * S + r] = aR; plane[l * S + r + 1] = aI;
}

KW_DEVICE_FUNC KW_NOINLINE void adjointLowRankSlabPR(
        KW_GLOBAL_VAR REAL* rec, int RS, int nSlots, int K, int cls, int l, int r,
        KW_GLOBAL_VAR REAL* plane) {
    const int S = PADDED_STATE_COUNT;
    REAL aR = (REAL)0, aI = (REAL)0;   /* sum of w (n0 + i n1) */
    KW_NO_UNROLL
    for (int s = 0; s < nSlots; s++, rec += RS) {
        REAL n0 = (REAL)0, n1 = (REAL)0;
        KW_NO_UNROLL
        for (int k = 0; k < K; k++) {
            SPECTRAL_FMA(rec[k * S + l],     rec[(K + k) * S + r], n0);
            SPECTRAL_FMA(rec[k * S + l + 1], rec[(K + k) * S + r], n1);
        }
        KW_GLOBAL_VAR REAL* X = rec + 2 * K * S;
        REAL wr, wi;   /* w = wr - i wi */
        if (cls) { const REAL t = X[S]; wr = t * X[l]; wi = -(t * X[l + 1]); }   /* t E_l */
        else     { wr = X[r] - X[l]; wi = X[l + 1]; }                            /* e_r - E_l */
        SPECTRAL_FMA(wr, n0, aR); SPECTRAL_FMA(wi, n1, aR);
        SPECTRAL_FMA(wr, n1, aI); SPECTRAL_FMA(-wi, n0, aI);
    }
    plane[l * S + r] = aR; plane[(l + 1) * S + r] = aI;
}

KW_DEVICE_FUNC KW_NOINLINE void adjointLowRankSlabPP(
        KW_GLOBAL_VAR REAL* rec, int RS, int nSlots, int K, int cls, int l, int r,
        KW_GLOBAL_VAR REAL* plane) {
    const int S = PADDED_STATE_COUNT;
    REAL s1r = (REAL)0, s1i = (REAL)0, s2r = (REAL)0, s2i = (REAL)0;   /* S1 = sum w1 P, S2 = sum w2 Q */
    KW_NO_UNROLL
    for (int s = 0; s < nSlots; s++, rec += RS) {
        REAL n00 = (REAL)0, n01 = (REAL)0, n10 = (REAL)0, n11 = (REAL)0;
        KW_NO_UNROLL
        for (int k = 0; k < K; k++) {
            const REAL a0 = rec[k * S + l], a1 = rec[k * S + l + 1];
            const REAL c0 = rec[(K + k) * S + r], c1 = rec[(K + k) * S + r + 1];
            SPECTRAL_FMA(a0, c0, n00); SPECTRAL_FMA(a0, c1, n01);
            SPECTRAL_FMA(a1, c0, n10); SPECTRAL_FMA(a1, c1, n11);
        }
        const REAL pr = n00 - n11, pu = n01 + n10;   /* P = pr - i pu */
        const REAL qr = n00 + n11, qu = n01 - n10;   /* Q = qr - i qu */
        KW_GLOBAL_VAR REAL* X = rec + 2 * K * S;
        const REAL t = X[S];
        const REAL dr = X[r] - X[l];
        REAL w1r, w1i, w2r, w2i;   /* w = wr + i wi */
        if (cls & 1) { w1r = t * X[l]; w1i = -(t * X[l + 1]); }   /* t conj(E_l) */
        else         { w1r = dr;       w1i = X[r + 1] + X[l + 1]; }   /* E_r - conj(E_l) */
        if (cls & 2) { w2r = t * X[l]; w2i = t * X[l + 1]; }      /* t E_l */
        else         { w2r = dr;       w2i = X[r + 1] - X[l + 1]; }   /* E_r - E_l */
        SPECTRAL_FMA(w1r, pr, s1r); SPECTRAL_FMA(w1i, pu, s1r);
        SPECTRAL_FMA(w1i, pr, s1i); SPECTRAL_FMA(-w1r, pu, s1i);
        SPECTRAL_FMA(w2r, qr, s2r); SPECTRAL_FMA(w2i, qu, s2r);
        SPECTRAL_FMA(w2i, qr, s2i); SPECTRAL_FMA(-w2r, qu, s2i);
    }
    plane[l * S + r]           = s1r; plane[l * S + r + 1]       = s1i;
    plane[(l + 1) * S + r]     = s2r; plane[(l + 1) * S + r + 1] = s2i;
}

KW_GLOBAL_KERNEL void kernelAdjointLowRankSlabN(
        KW_GLOBAL_VAR REAL* KW_RESTRICT scratch,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evalOrigin,
        int patternCount,
        int slotCount,     /* the chunk's */
        int slabSlots,     /* slab y holds the chunk's slots [y slabSlots, (y+1) slabSlots) */
        int evalOffset,
        int planeOffset) { /* plane y at scratch + planeOffset + y S^2 */
    const int B = ADJOINT_BLOCK_SP_N, tid = KW_LOCAL_ID_0;
    const int nr = (int)scratch[0], np = (int)scratch[1];
    /* the regions in tiles of B units, the most expensive first: PP, PR, RP, RR (the grid may have more) */
    const int tPP = (np*np + B - 1) / B, tPR = (np*nr + B - 1) / B, tRR = (nr*nr + B - 1) / B;
    int x = KW_GROUP_ID_0, region, n;
    if (x < tPP)               { region = ADJOINT_LOWRANK_PP; n = np*np; }
    else if ((x -= tPP) < tPR) { region = ADJOINT_LOWRANK_PR; n = np*nr; }
    else if ((x -= tPR) < tPR) { region = ADJOINT_LOWRANK_RP; n = np*nr; }
    else if ((x -= tPR) < tRR) { region = ADJOINT_LOWRANK_RR; n = nr*nr; }
    else return;   /* no barriers in this kernel: returning early is safe */
    const int u = x * B + tid;
    if (u >= n) return;
    int l, r;
    adjointLowRankUnitCell(scratch, region, u, &l, &r);
    KW_GLOBAL_VAR REAL* eigenValues = evalOrigin + evalOffset;
    const int cls = adjointLowRankUnitClass(eigenValues, region, l, r);
    const int RS = ADJOINT_LOWRANK_RECORD_REALS(patternCount, PADDED_STATE_COUNT);
    const int y = KW_GROUP_ID_1, first = y * slabSlots;
    const int nSlots = (slotCount - first < slabSlots) ? slotCount - first : slabSlots;
    KW_GLOBAL_VAR REAL* rec   = scratch + ADJOINT_LOWRANK_UNITS_REALS(PADDED_STATE_COUNT) + first * RS;
    KW_GLOBAL_VAR REAL* plane = scratch + planeOffset + y * PADDED_STATE_COUNT * PADDED_STATE_COUNT;
    if (region == ADJOINT_LOWRANK_PP)      adjointLowRankSlabPP(rec, RS, nSlots, patternCount, cls, l, r, plane);
    else if (region == ADJOINT_LOWRANK_PR) adjointLowRankSlabPR(rec, RS, nSlots, patternCount, cls, l, r, plane);
    else if (region == ADJOINT_LOWRANK_RP) adjointLowRankSlabRP(rec, RS, nSlots, patternCount, cls, l, r, plane);
    else adjointLowRankSlabRR(rec, RS, nSlots, patternCount, cls, eigenValues[l] - eigenValues[r], l, r, plane);
}

/* A unit's sums over the planes, times its denominator's reciprocal (one
 * division), added into the gradient: the helpers' outputs summed over the
 * slots. RR: acc / dl. RP, PR: acc (sr + i b) / dn, into (l, r) and (l, r+1),
 * or (l, r) and (l+1, r). PP: Z1 = S1 (sr - i si1) / (2 d1), Z2 = S2 (sr -
 * i si2) / (2 d2), into the 2 x 2 block as adjointPairleaderComplexStep's
 * A, B, C, D. A degenerate unit or part has no denominator. */
KW_DEVICE_FUNC KW_NOINLINE void adjointLowRankFinish(
        KW_GLOBAL_VAR REAL* eigenValues, int region, int cls, int l, int r,
        REAL s0, REAL s1, REAL s2, REAL s3, KW_GLOBAL_VAR REAL* dGradient) {
    const int S = PADDED_STATE_COUNT, c0 = l * S + r;
    const REAL sr = eigenValues[r] - eigenValues[l];
    if (region == ADJOINT_LOWRANK_RR) {
        dGradient[c0] += cls ? s0 : s0 / (eigenValues[l] - eigenValues[r]);
        return;
    }
    if (region != ADJOINT_LOWRANK_PP) {
        const int c1 = (region == ADJOINT_LOWRANK_RP) ? c0 + 1 : c0 + S;
        REAL g0 = s0, g1 = s1;
        if (!cls) {
            const REAL b = eigenValues[S + (region == ADJOINT_LOWRANK_RP ? r : l)];
            const REAL dn = sr*sr + b*b;
            g0 = (s0*sr - s1*b) / dn; g1 = (s0*b + s1*sr) / dn;
        }
        dGradient[c0] += g0; dGradient[c1] += g1;
        return;
    }
    const REAL li = eigenValues[S + l], ri = eigenValues[S + r];
    const REAL si1 = li + ri, si2 = ri - li, sr2 = sr*sr;
    REAL z1r = (REAL)0.5 * s0, z1i = (REAL)0.5 * s1, z2r = (REAL)0.5 * s2, z2i = (REAL)0.5 * s3;
    if (!(cls & 1)) {
        const REAL d1 = sr2 + si1*si1;
        z1r = (REAL)0.5 * ((s0*sr + s1*si1) / d1); z1i = (REAL)0.5 * ((s1*sr - s0*si1) / d1);
    }
    if (!(cls & 2)) {
        const REAL d2 = sr2 + si2*si2;
        z2r = (REAL)0.5 * ((s2*sr + s3*si2) / d2); z2i = (REAL)0.5 * ((s3*sr - s2*si2) / d2);
    }
    dGradient[c0]         += z1r + z2r;
    dGradient[c0 + 1]     += -z1i - z2i;
    dGradient[c0 + S]     += z2i - z1i;
    dGradient[c0 + S + 1] += z2r - z1r;
}

KW_GLOBAL_KERNEL void kernelAdjointLowRankReduceN(
        KW_GLOBAL_VAR REAL* KW_RESTRICT scratch,
        KW_GLOBAL_VAR REAL* KW_RESTRICT evalOrigin,
        KW_GLOBAL_VAR REAL* KW_RESTRICT gradientOrigin,
        int slabCount,
        int evalOffset,
        int gradOffset,
        int planeOffset) {
    const int S = PADDED_STATE_COUNT, SS = PADDED_STATE_COUNT * PADDED_STATE_COUNT;
    const int nr = (int)scratch[0], np = (int)scratch[1];
    /* the same four regions, packed (the grid may have more threads) */
    int v = KW_GROUP_ID_0 * ADJOINT_BLOCK_SP_N + KW_LOCAL_ID_0, region;
    if (v < np*np)               region = ADJOINT_LOWRANK_PP;
    else if ((v -= np*np) < np*nr) region = ADJOINT_LOWRANK_PR;
    else if ((v -= np*nr) < np*nr) region = ADJOINT_LOWRANK_RP;
    else if ((v -= np*nr) < nr*nr) region = ADJOINT_LOWRANK_RR;
    else return;
    int l, r;
    adjointLowRankUnitCell(scratch, region, v, &l, &r);
    KW_GLOBAL_VAR REAL* eigenValues = evalOrigin + evalOffset;
    const int cls = adjointLowRankUnitClass(eigenValues, region, l, r);
    const int c0 = l * S + r;
    const int c1 = (region == ADJOINT_LOWRANK_PR) ? c0 + S : c0 + 1;
    KW_GLOBAL_VAR REAL* plane = scratch + planeOffset;
    REAL s0 = (REAL)0, s1 = (REAL)0, s2 = (REAL)0, s3 = (REAL)0;
    KW_NO_UNROLL
    for (int y = 0; y < slabCount; y++, plane += SS) {   /* slab order */
        s0 += plane[c0];
        if (region != ADJOINT_LOWRANK_RR) s1 += plane[c1];
        if (region == ADJOINT_LOWRANK_PP) { s2 += plane[c0 + S]; s3 += plane[c0 + S + 1]; }
    }
    adjointLowRankFinish(eigenValues, region, cls, l, r, s0, s1, s2, s3, gradientOrigin + gradOffset);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * Rescaled site log likelihoods for the adjoint (beagle.h,
 * beagleCalculateAdjointCrossProductDerivative; BeagleCPUImpl::adjointNodeLikelihoods).
 * One block per adjoint-queue branch. A branch with a post- or pre-order scale
 * index has its own row (field 9, its offset in siteLogLk; 0 means row 0, the
 * root's site log likelihoods, and nothing to do):
 *   siteLogLk[row + k] = siteLogLk[k] - (post[k] + pre[k] - root[k]),
 * from the cumulative (log) scale buffers at offsets 10, 11 and 12 of the scale
 * pool (its buffer of zeros for an index that is NONE). Identical in
 * kernelsSpectralIfDef.cu and kernelsSpectralIfDef4.cu.
 * ═══════════════════════════════════════════════════════════════════════════*/

KW_GLOBAL_KERNEL void kernelAdjointScaledSiteLogLk(
        KW_GLOBAL_VAR REAL* KW_RESTRICT siteLogLk,
        KW_GLOBAL_VAR REAL* KW_RESTRICT scaleOrigin,
        KW_GLOBAL_VAR unsigned int* KW_RESTRICT adjointQueue,
        int patternCount) {
    KW_GLOBAL_VAR const unsigned int* rec = adjointQueue + KW_GROUP_ID_0 * ADJOINT_QUEUE_STRIDE;
    const unsigned int row = rec[9];
    if (row == 0u) return;
    for (int k = KW_LOCAL_ID_0; k < patternCount; k += KW_LOCAL_SIZE_0)
        siteLogLk[row + k] = siteLogLk[k] -
            (scaleOrigin[rec[10] + k] + scaleOrigin[rec[11] + k] - scaleOrigin[rec[12] + k]);
}

#endif /* !FW_OPENCL_CPU || SPECTRAL_FMA */
#endif // FW_HESSIAN_ONLY
