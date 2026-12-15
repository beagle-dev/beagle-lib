#ifndef FW_HESSIAN_ONLY // the OpenCL Hessian program (GPUInterface::BuildHessianProgram) has only kernelsAll.cu's Hessian kernels
/*
 *  kernelsAdjoint4.cu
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
 * The adjoint kernels (calculateAdjointCrossProducts), 4 states: in every GPU module, after kernelsSpectralIfDef4.cu in the
 * spectral ones. They read post-order partials or tip states, top pre-order partials, the eigen decompositions and the
 * branch lengths, so dense and spectral instances use them alike.
 */

#if !defined(FW_OPENCL_CPU) || defined(SPECTRAL_FMA)   /* dense modules: GPUs only */

#ifndef SPECTRAL_FMA    /* as kernelsSpectralIfDef4.cu's */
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
 * Adjoint cross-product kernels — 4-state (OpenCL-compatible)
 *
 * Four variants: {Partials, States} × {AllReal, Complex}.
 * Thread layout: KW_LOCAL_ID_0 ∈ [0, ADJOINT_BLOCK_SP4), KW_GROUP_ID_0 = cat.
 * No barriers inside the pattern loop: S=4, so full evecT/ievc (16 elements)
 * fit in shared memory loaded before the loop.
 * Reduction: tree reduction through sRedBuf[128][16].
 * Atomic write: CAS-loop ADJOINT_ATOMIC_ADD_GPU (OpenCL) / native (CUDA).
 * ═══════════════════════════════════════════════════════════════════════════*/

#if defined(FW_OPENCL) && defined(DOUBLE_PRECISION)
#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable
#endif

#define ADJOINT_BLOCK_SP4  128
#define ADJOINT_SS4        (PADDED_STATE_COUNT * PADDED_STATE_COUNT)

#if defined(CUDA) || defined(FW_TINYGPU_AMD)   /* TinyGPU AMD (HIP): GPUImplDefs.h's atomicAdd */
#define ADJOINT_ATOMIC_ADD_GPU(ptr, val)  atomicAdd((ptr), (REAL)(val))
#elif defined(DOUBLE_PRECISION)
#define ADJOINT_ATOMIC_ADD_GPU(ptr, val) \
    do { \
        __global long* _ap = (__global long*)(ptr); \
        long _ao, _an; \
        do { _ao = *_ap; _an = as_long(as_double(_ao) + (double)(val)); } \
        while (atom_cmpxchg(_ap, _ao, _an) != _ao); \
    } while(0)
#else
#define ADJOINT_ATOMIC_ADD_GPU(ptr, val) \
    do { \
        __global int* _ap = (__global int*)(ptr); \
        int _ao, _an; \
        do { _ao = *_ap; _an = as_int(as_float(_ao) + (float)(val)); } \
        while (atomic_cmpxchg(_ap, _ao, _an) != _ao); \
    } while(0)
#endif

/* Shared memory — all-real variant (no sincos arrays) */
#define ADJOINT4_ALLREAL_SMEM() \
    KW_LOCAL_MEM REAL sEvecT[ADJOINT_SS4]; \
    KW_LOCAL_MEM REAL sIevc [ADJOINT_SS4]; \
    KW_LOCAL_MEM REAL sEvalR[PADDED_STATE_COUNT]; \
    KW_LOCAL_MEM REAL sExpat[PADDED_STATE_COUNT]; \
    KW_LOCAL_MEM REAL sTime; \
    KW_LOCAL_MEM REAL sCatW; \
    KW_LOCAL_MEM REAL sRedBuf[ADJOINT_BLOCK_SP4][ADJOINT_SS4];

/* Shared memory — complex variant (adds sincos arrays) */
#define ADJOINT4_COMPLEX_SMEM() \
    KW_LOCAL_MEM REAL sEvecT[ADJOINT_SS4]; \
    KW_LOCAL_MEM REAL sIevc [ADJOINT_SS4]; \
    KW_LOCAL_MEM REAL sEvalR[PADDED_STATE_COUNT]; \
    KW_LOCAL_MEM REAL sEvalI[PADDED_STATE_COUNT]; \
    KW_LOCAL_MEM REAL sExpat[PADDED_STATE_COUNT]; \
    KW_LOCAL_MEM REAL sCosbt[PADDED_STATE_COUNT]; \
    KW_LOCAL_MEM REAL sSinbt[PADDED_STATE_COUNT]; \
    KW_LOCAL_MEM REAL sExpatC[PADDED_STATE_COUNT]; \
    KW_LOCAL_MEM REAL sExpatS[PADDED_STATE_COUNT]; \
    KW_LOCAL_MEM REAL sTime; \
    KW_LOCAL_MEM REAL sCatW; \
    KW_LOCAL_MEM REAL sRedBuf[ADJOINT_BLOCK_SP4][ADJOINT_SS4];

/* Load matrices and compute exponentials — all-real */
#define ADJOINT4_LOAD_ALLREAL(EVECT, IEVC, EVALUES, DIST, CW) \
    if (tid < ADJOINT_SS4) { sEvecT[tid] = (EVECT)[tid]; sIevc[tid] = (IEVC)[tid]; } \
    if (tid < PADDED_STATE_COUNT) sEvalR[tid] = (EVALUES)[tid]; \
    if (tid == 0) { sTime = (DIST)[cat]; sCatW = (CW)[cat]; } \
    KW_LOCAL_FENCE; \
    if (tid < PADDED_STATE_COUNT) sExpat[tid] = exp(sEvalR[tid] * sTime); \
    KW_LOCAL_FENCE;

/* Load matrices and compute exponentials + sincos — complex */
#define ADJOINT4_LOAD_COMPLEX(EVECT, IEVC, EVALUES, DIST, CW) \
    if (tid < ADJOINT_SS4) { sEvecT[tid] = (EVECT)[tid]; sIevc[tid] = (IEVC)[tid]; } \
    if (tid < PADDED_STATE_COUNT) { \
        sEvalR[tid] = (EVALUES)[tid]; \
        sEvalI[tid] = (EVALUES)[PADDED_STATE_COUNT + tid]; \
    } \
    if (tid == 0) { sTime = (DIST)[cat]; sCatW = (CW)[cat]; } \
    KW_LOCAL_FENCE; \
    if (tid < PADDED_STATE_COUNT) { \
        const REAL _e4 = exp(sEvalR[tid] * sTime); \
        sExpat[tid] = _e4; \
        REAL _sv4, _cv4; \
        SPECTRAL_SINCOS(sEvalI[tid] * sTime, _sv4, _cv4); \
        sCosbt[tid] = _cv4; sSinbt[tid] = _sv4; \
        sExpatC[tid] = _e4 * _cv4; sExpatS[tid] = _e4 * _sv4; \
    } \
    KW_LOCAL_FENCE;

/* Pattern accumulation — Partials child */
#define ADJOINT4_ACCUM_PARTIALS(PRE, POST, NP, CATOFF) \
    for (int _k4 = tid; _k4 < (NP); _k4 += ADJOINT_BLOCK_SP4) { \
        REAL _pre4[PADDED_STATE_COUNT], _post4[PADDED_STATE_COUNT]; \
        for (int _s4 = 0; _s4 < PADDED_STATE_COUNT; _s4++) { \
            _pre4 [_s4] = (PRE) [(CATOFF) + _k4 * PADDED_STATE_COUNT + _s4]; \
            _post4[_s4] = (POST)[(CATOFF) + _k4 * PADDED_STATE_COUNT + _s4]; \
        } \
        REAL _lhs4[PADDED_STATE_COUNT]; \
        for (int _ls4 = 0; _ls4 < PADDED_STATE_COUNT; _ls4++) { \
            REAL _q4 = (REAL)0; \
            for (int _j4 = 0; _j4 < PADDED_STATE_COUNT; _j4++) \
                SPECTRAL_FMA(sEvecT[_j4 * PADDED_STATE_COUNT + _ls4], _pre4[_j4], _q4); \
            _lhs4[_ls4] = _q4; \
        } \
        REAL _rhs4[PADDED_STATE_COUNT]; \
        for (int _rs4 = 0; _rs4 < PADDED_STATE_COUNT; _rs4++) { \
            REAL _q4 = (REAL)0; \
            for (int _j4 = 0; _j4 < PADDED_STATE_COUNT; _j4++) \
                SPECTRAL_FMA(sIevc[_j4 * PADDED_STATE_COUNT + _rs4], _post4[_j4], _q4); \
            _rhs4[_rs4] = _q4; \
        } \
        const REAL _sc4 = patternWeights[_k4] * sCatW / exp(perSiteLikelihoods[_k4]); \
        for (int _ls4 = 0; _ls4 < PADDED_STATE_COUNT; _ls4++) { \
            const REAL _lv4 = _lhs4[_ls4] * _sc4; \
            for (int _rs4 = 0; _rs4 < PADDED_STATE_COUNT; _rs4++) \
                regOp[_ls4 * PADDED_STATE_COUNT + _rs4] += _lv4 * _rhs4[_rs4]; \
        } \
    }

/* Pattern accumulation — States child */
#define ADJOINT4_ACCUM_STATES(PRE, STATES, NP, CATOFF) \
    for (int _k4 = tid; _k4 < (NP); _k4 += ADJOINT_BLOCK_SP4) { \
        REAL _pre4[PADDED_STATE_COUNT]; \
        for (int _s4 = 0; _s4 < PADDED_STATE_COUNT; _s4++) \
            _pre4[_s4] = (PRE)[(CATOFF) + _k4 * PADDED_STATE_COUNT + _s4]; \
        REAL _lhs4[PADDED_STATE_COUNT]; \
        for (int _ls4 = 0; _ls4 < PADDED_STATE_COUNT; _ls4++) { \
            REAL _q4 = (REAL)0; \
            for (int _j4 = 0; _j4 < PADDED_STATE_COUNT; _j4++) \
                SPECTRAL_FMA(sEvecT[_j4 * PADDED_STATE_COUNT + _ls4], _pre4[_j4], _q4); \
            _lhs4[_ls4] = _q4; \
        } \
        const int _st4 = (STATES)[_k4]; \
        REAL _rhs4[PADDED_STATE_COUNT]; \
        if (_st4 < PADDED_STATE_COUNT) { \
            for (int _rs4 = 0; _rs4 < PADDED_STATE_COUNT; _rs4++) \
                _rhs4[_rs4] = sIevc[_st4 * PADDED_STATE_COUNT + _rs4]; \
        } else { \
            for (int _rs4 = 0; _rs4 < PADDED_STATE_COUNT; _rs4++) { \
                REAL _sum4 = (REAL)0; \
                for (int _j4 = 0; _j4 < PADDED_STATE_COUNT; _j4++) \
                    _sum4 += sIevc[_j4 * PADDED_STATE_COUNT + _rs4]; \
                _rhs4[_rs4] = _sum4; \
            } \
        } \
        const REAL _sc4 = patternWeights[_k4] * sCatW / exp(perSiteLikelihoods[_k4]); \
        for (int _ls4 = 0; _ls4 < PADDED_STATE_COUNT; _ls4++) { \
            const REAL _lv4 = _lhs4[_ls4] * _sc4; \
            for (int _rs4 = 0; _rs4 < PADDED_STATE_COUNT; _rs4++) \
                regOp[_ls4 * PADDED_STATE_COUNT + _rs4] += _lv4 * _rhs4[_rs4]; \
        } \
    }

/* Tree reduction: regOp[16] per thread → sRedBuf[0][*] = total */
#define ADJOINT4_REDUCE() \
    for (int _i4 = 0; _i4 < ADJOINT_SS4; _i4++) sRedBuf[tid][_i4] = regOp[_i4]; \
    KW_LOCAL_FENCE; \
    for (int _str4 = ADJOINT_BLOCK_SP4 >> 1; _str4 >= 1; _str4 >>= 1) { \
        if (tid < _str4) \
            for (int _i4 = 0; _i4 < ADJOINT_SS4; _i4++) \
                sRedBuf[tid][_i4] += sRedBuf[tid + _str4][_i4]; \
        KW_LOCAL_FENCE; \
    }

/* Integral transform + atomicAdd — all-real eigenvalues */
#define ADJOINT4_APPLY_ALLREAL(GRAD) \
    if (tid == 0) { \
        const REAL _t4 = sTime; \
        const int _S4 = PADDED_STATE_COUNT; \
        for (int _ls4 = 0; _ls4 < _S4; _ls4++) { \
            const REAL _la4 = sEvalR[_ls4], _ea4 = sExpat[_ls4]; \
            for (int _rs4 = 0; _rs4 < _S4; _rs4++) { \
                const REAL _co4 = (_t4 * fabs(_la4 - sEvalR[_rs4]) < (REAL)1e-12) \
                    ? _t4 * _ea4 : (_ea4 - sExpat[_rs4]) / (_la4 - sEvalR[_rs4]); \
                ADJOINT_ATOMIC_ADD_GPU(&(GRAD)[_ls4*_S4+_rs4], \
                    sRedBuf[0][_ls4*_S4+_rs4] * _co4); \
            } \
        } \
    }

/* Integral transform + atomicAdd — complex eigenvalues */
#define ADJOINT4_APPLY_COMPLEX(GRAD) \
    if (tid == 0) { \
        const REAL _t4 = sTime; \
        const int _S4 = PADDED_STATE_COUNT; \
        for (int _ls4 = 0; _ls4 < _S4; ) { \
            const REAL _li4 = sEvalI[_ls4]; \
            if (_li4 == (REAL)0) { \
                for (int _rs4 = 0; _rs4 < _S4; ) { \
                    const REAL _ri4 = sEvalI[_rs4]; \
                    if (_ri4 == (REAL)0) { \
                        const REAL _co4 = (_t4 * fabs(sEvalR[_ls4]-sEvalR[_rs4]) < (REAL)1e-12) \
                            ? _t4*sExpat[_ls4] \
                            : (sExpat[_ls4]-sExpat[_rs4])/(sEvalR[_ls4]-sEvalR[_rs4]); \
                        ADJOINT_ATOMIC_ADD_GPU(&(GRAD)[_ls4*_S4+_rs4], \
                            sRedBuf[0][_ls4*_S4+_rs4]*_co4); \
                        _rs4++; \
                    } else { \
                        const REAL _sr4=sEvalR[_rs4]-sEvalR[_ls4]; \
                        const REAL _dn4=_sr4*_sr4+_ri4*_ri4; \
                        REAL _i04,_i14; \
                        if (_dn4<(REAL)1e-12){_i04=_t4;_i14=(REAL)0;} \
                        else{ \
                            const REAL _ex4=sExpat[_rs4]/sExpat[_ls4]; \
                            _i04=(_ex4*(_sr4*sCosbt[_rs4]+_ri4*sSinbt[_rs4])-_sr4)/_dn4; \
                            _i14=(_ex4*(_sr4*sSinbt[_rs4]-_ri4*sCosbt[_rs4])+_ri4)/_dn4; \
                        } \
                        const REAL _c04=sExpat[_ls4]*_i04, _c14=sExpat[_ls4]*_i14; \
                        const REAL _n04=sRedBuf[0][_ls4*_S4+_rs4]; \
                        const REAL _n14=sRedBuf[0][_ls4*_S4+_rs4+1]; \
                        ADJOINT_ATOMIC_ADD_GPU(&(GRAD)[_ls4*_S4+_rs4],    _c04*_n04+_c14*_n14); \
                        ADJOINT_ATOMIC_ADD_GPU(&(GRAD)[_ls4*_S4+_rs4+1], -_c14*_n04+_c04*_n14); \
                        _rs4 += 2; \
                    } \
                } \
                _ls4++; \
            } else { \
                const REAL _lr4=sEvalR[_ls4], _li24=_li4; \
                const REAL _ec4=sExpatC[_ls4], _es4=sExpatS[_ls4]; \
                const REAL _cI4=sCosbt[_ls4],  _sI4=sSinbt[_ls4]; \
                for (int _rs4 = 0; _rs4 < _S4; ) { \
                    const REAL _ri4 = sEvalI[_rs4]; \
                    if (_ri4 == (REAL)0) { \
                        const REAL _sr4=sEvalR[_rs4]-_lr4; \
                        const REAL _dn4=_sr4*_sr4+_li24*_li24; \
                        REAL _i04,_i14; \
                        if (_dn4<(REAL)1e-12){_i04=_t4;_i14=(REAL)0;} \
                        else{ \
                            const REAL _ex4=sExpat[_rs4]/sExpat[_ls4]; \
                            _i04=(_ex4*(_sr4*_cI4+_li24*_sI4)-_sr4)/_dn4; \
                            _i14=(_ex4*(_sr4*_sI4-_li24*_cI4)+_li24)/_dn4; \
                        } \
                        const REAL _p04=_ec4*_i04+_es4*_i14; \
                        const REAL _p14=_ec4*_i14-_es4*_i04; \
                        const REAL _p24=_es4*_i04-_ec4*_i14; \
                        const REAL _p34=_es4*_i14+_ec4*_i04; \
                        const REAL _n04=sRedBuf[0][_ls4*_S4+_rs4]; \
                        const REAL _n14=sRedBuf[0][(_ls4+1)*_S4+_rs4]; \
                        ADJOINT_ATOMIC_ADD_GPU(&(GRAD)[_ls4*_S4+_rs4],     _p04*_n04+_p14*_n14); \
                        ADJOINT_ATOMIC_ADD_GPU(&(GRAD)[(_ls4+1)*_S4+_rs4], _p24*_n04+_p34*_n14); \
                        _rs4++; \
                    } else { \
                        const REAL _rr4=sEvalR[_rs4], _ri24=_ri4; \
                        const REAL _sr4=_rr4-_lr4; \
                        const REAL _si14=_li24+_ri24, _si24=_ri24-_li24; \
                        const REAL _sr24=_sr4*_sr4; \
                        const REAL _d14=_sr24+_si14*_si14, _d24=_sr24+_si24*_si24; \
                        const REAL _ex4=(_d14>=(REAL)1e-12||_d24>=(REAL)1e-12) \
                            ? sExpat[_rs4]/sExpat[_ls4] : (REAL)0; \
                        const REAL _clcr4=_cI4*sCosbt[_rs4], _slsr4=_sI4*sSinbt[_rs4]; \
                        const REAL _clsr4=_cI4*sSinbt[_rs4], _slcr4=_sI4*sCosbt[_rs4]; \
                        REAL _i1r4,_i1i4; \
                        if (_d14<(REAL)1e-12){_i1r4=_t4;_i1i4=(REAL)0;} \
                        else{ \
                            const REAL _cs14=_clcr4-_slsr4, _sn14=_slcr4+_clsr4; \
                            const REAL _xc14=_ex4*_cs14-(REAL)1, _xs14=_ex4*_sn14; \
                            _i1r4=(_sr4*_xc14+_si14*_xs14)/_d14; \
                            _i1i4=(_sr4*_xs14-_si14*_xc14)/_d14; \
                        } \
                        REAL _i2r4,_i2i4; \
                        if (_d24<(REAL)1e-12){_i2r4=_t4;_i2i4=(REAL)0;} \
                        else{ \
                            const REAL _cs24=_clcr4+_slsr4, _sn24=_clsr4-_slcr4; \
                            const REAL _xc24=_ex4*_cs24-(REAL)1, _xs24=_ex4*_sn24; \
                            _i2r4=(_sr4*_xc24+_si24*_xs24)/_d24; \
                            _i2i4=(_sr4*_xs24-_si24*_xc24)/_d24; \
                        } \
                        const REAL _pr4=_ec4*_i1r4+_es4*_i1i4; \
                        const REAL _pi4=_ec4*_i1i4-_es4*_i1r4; \
                        const REAL _mr4=_ec4*_i2r4-_es4*_i2i4; \
                        const REAL _mi4=_ec4*_i2i4+_es4*_i2r4; \
                        const REAL _A4=(REAL)0.5*(_mr4+_pr4), _B4=(REAL)0.5*(_mi4+_pi4); \
                        const REAL _C4=(REAL)0.5*(_pi4-_mi4), _D4=(REAL)0.5*(_mr4-_pr4); \
                        const REAL _n004=sRedBuf[0][_ls4*_S4+_rs4]; \
                        const REAL _n014=sRedBuf[0][_ls4*_S4+_rs4+1]; \
                        const REAL _n104=sRedBuf[0][(_ls4+1)*_S4+_rs4]; \
                        const REAL _n114=sRedBuf[0][(_ls4+1)*_S4+_rs4+1]; \
                        ADJOINT_ATOMIC_ADD_GPU(&(GRAD)[_ls4*_S4+_rs4],         _A4*_n004+_B4*_n014+_C4*_n104+_D4*_n114); \
                        ADJOINT_ATOMIC_ADD_GPU(&(GRAD)[_ls4*_S4+_rs4+1],      -_B4*_n004+_A4*_n014-_D4*_n104+_C4*_n114); \
                        ADJOINT_ATOMIC_ADD_GPU(&(GRAD)[(_ls4+1)*_S4+_rs4],    -_C4*_n004-_D4*_n014+_A4*_n104+_B4*_n114); \
                        ADJOINT_ATOMIC_ADD_GPU(&(GRAD)[(_ls4+1)*_S4+_rs4+1],   _D4*_n004-_C4*_n014-_B4*_n104+_A4*_n114); \
                        _rs4 += 2; \
                    } \
                } \
                _ls4 += 2; \
            } \
        } \
    }

/* ── Named kernel functions ────────────────────────────────────────────── */

/* ═══════════════════════════════════════════════════════════════════════════
 * Adjoint cross-product kernel — 4-state, MERGED single launch across
 * branches (see STATUS.md/TODO.md — mirrors kernelAdjointMergedN's design
 * for the generic-N path). grid = (categoryCount, branchCount); every
 * branch's buffers are resolved via the same 9-field-per-branch device
 * offset-queue layout used by the N-state merged kernel. `kernelsSpectralIfDef.cu`
 * and `kernelsSpectralIfDef4.cu` are never compiled into the same OpenCL
 * program (one per state count — see `make_opencl_spectral_kernels.sh`), so
 * `ADJOINT_QUEUE_STRIDE` is redefined locally here rather than shared.
 * `isStates`/`isAllReal` are read per-block from the queue and branched on
 * at runtime (block-uniform, no divergence cost) instead of selecting among
 * 4 kernel functions. `ADJOINT4_COMPLEX_SMEM()` is a superset of
 * `ADJOINT4_ALLREAL_SMEM()`, so declaring it unconditionally covers both
 * cases. ═══════════════════════════════════════════════════════════════*/

/* fields 9-12: the branch's row of site log likelihoods and its scale buffers (kernelAdjointScaledSiteLogLk) */
#define ADJOINT_QUEUE_STRIDE 13

KW_GLOBAL_KERNEL void
#ifdef FW_TINYGPU_AMD
// the launch's block size (ADJOINT_BLOCK_SP4): comgr otherwise assumes 1024 threads and caps the registers, where this
// kernel spills in double (TODO.md plan step S7.5, fallback (b))
__attribute__((amdgpu_flat_work_group_size(1, ADJOINT_BLOCK_SP4)))
#endif
kernelAdjointMerged4(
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
    const int cat    = KW_GROUP_ID_0;
    const int branch = KW_GROUP_ID_1;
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

    ADJOINT4_COMPLEX_SMEM()

    REAL regOp[ADJOINT_SS4];
    for (int _i = 0; _i < ADJOINT_SS4; _i++) regOp[_i] = (REAL)0;
    const int catOff = cat * totalPatterns * PADDED_STATE_COUNT;

    if (isAllReal) {
        ADJOINT4_LOAD_ALLREAL(evecT, ievc, eigenValues, distances, categoryWeights)
        if (isStates) { ADJOINT4_ACCUM_STATES(prePartials, tipStates, patternCount, catOff) }
        else          { ADJOINT4_ACCUM_PARTIALS(prePartials, postPartials, patternCount, catOff) }
        ADJOINT4_REDUCE()
        ADJOINT4_APPLY_ALLREAL(dGradient)
    } else {
        ADJOINT4_LOAD_COMPLEX(evecT, ievc, eigenValues, distances, categoryWeights)
        if (isStates) { ADJOINT4_ACCUM_STATES(prePartials, tipStates, patternCount, catOff) }
        else          { ADJOINT4_ACCUM_PARTIALS(prePartials, postPartials, patternCount, catOff) }
        ADJOINT4_REDUCE()
        ADJOINT4_APPLY_COMPLEX(dGradient)
    }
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
