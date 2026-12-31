/*
 *
 * Copyright 2009 Phylogenetic Likelihood Working Group
 *
 * This file is part of BEAGLE.
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 *
 * @author Marc Suchard
 * @author Daniel Ayres
 */

#ifndef __GPUImplDefs__
#define __GPUImplDefs__

#ifndef OPENCL_KERNEL_BUILD
//     #ifdef HAVE_CONFIG_H
//     #include "libhmsbeagle/config.h"
//     #endif
    #include "libhmsbeagle/platform.h"

    #include <cfloat>
#elif !defined(M_LN2)
    #define M_LN2   0.693147180559945309417232121458176568  /* log_e 2 */
#endif // OPENCL_KERNEL_BUILD

//#define FW_OPENCL_BINARY
//#define FW_OPENCL_TESTING
//#define FW_OPENCL_PROFILING

// #define BEAGLE_DEBUG_FLOW
// #define BEAGLE_DEBUG_VALUES
// #define BEAGLE_DEBUG_SYNCH
// #define BEAGLE_DEBUG_OPENCL_CORES

//#define BEAGLE_MEMORY_PINNED
//#define BEAGLE_FILL_4_STATE_SCALAR_SS
//#define BEAGLE_FILL_4_STATE_SCALAR_SP

#define BASTA_OP_COUNT 8

// define platform/device specific implementations
enum BeagleDeviceImplementationCodes {
    BEAGLE_OPENCL_DEVICE_GENERIC         = 0,
    BEAGLE_OPENCL_DEVICE_INTEL_CPU       = 1,
    BEAGLE_OPENCL_DEVICE_INTEL_GPU       = 2,
    BEAGLE_OPENCL_DEVICE_INTEL_MIC       = 3,
    BEAGLE_OPENCL_DEVICE_AMD_CPU         = 4,
    BEAGLE_OPENCL_DEVICE_AMD_GPU         = 5,
    BEAGLE_OPENCL_DEVICE_APPLE_CPU       = 6,
    BEAGLE_OPENCL_DEVICE_APPLE_AMD_GPU   = 7,
    BEAGLE_OPENCL_DEVICE_APPLE_INTEL_GPU = 8,
    BEAGLE_OPENCL_DEVICE_APPLE_APPLE_GPU = 9,
    BEAGLE_OPENCL_DEVICE_NVIDA_GPU       = 10,
    BEAGLE_CUDA_DEVICE_NVIDIA_GPU        = 11,
    BEAGLE_TINYGPU_DEVICE_NVIDIA_GPU     = 12,
    BEAGLE_TINYGPU_DEVICE_AMD_GPU        = 13,
    BEAGLE_METAL_DEVICE_APPLE_GPU        = 14,
};

#define BEAGLE_CACHED_MATRICES_COUNT 3 // max number of matrices that can be cached for a single memcpy to device operation

#ifdef CUDA
#define MTBD_KERNEL_OFFSET_LIMIT ((size_t) 2147483647)
#define BEAGLE_MTBD_STAGE_FIRST 64
#define BEAGLE_MTBD_STAGE_KERNEL_LIMIT ((size_t) 4 << 20)
#define MTBD_MAX_PADDED_STATE_COUNT 80
#define MTBD_PASS_OP_INTS        20
#define MTBD_PASS_OP_REALS       24
#define MTBD_PASS_STEP_INTS      6
#define MTBD_PASS_SHARED         1900
#define MTBD_PASS_TIP            0
#define MTBD_PASS_ANCESTOR       1
#define MTBD_PASS_BIRTH          2
#define MTBD_GRAD_BRANCH_INTS    8
#define MTBD_GRAD_BRANCH_WEIGHTS 12
#define MTBD_GRAD_TREE_INTS      4
#define MTBD_SEGMENT_INTS        5
#define MTBD_SINK_INTS           4
#define MTBD_EPOCH_LENGTH(d)     (5 * (d) + 4 * (d) * (d))
#define MTBD_CELL_WORK_SLOTS     18
#define MTBD_CELL_POWERS(s)      (7 + 2 * (s))
#endif

/* Definition of REAL can be switched between 'double' and 'float' */
#ifdef DOUBLE_PRECISION
    #define REAL    double
    #define REAL_MIN    DBL_MIN
    #define REAL_MAX    DBL_MAX
    #define SCALING_FACTOR_COUNT 2046 // -1022, 1023
    #define SCALING_FACTOR_OFFSET 1022 // the zero point
    #define SCALING_EXPONENT_THRESHOLD 200 // TODO: find optimal value for SCALING_EXPONENT_THRESHOLD
    #define SCALING_THRESHOLD_LOWER 6.22301528e-61 // TODO: find optimal value for SCALING_THRESHOLD
    #define SCALING_THRESHOLD_UPPER 1.60693804e60 // TODO: find optimal value for SCALING_THRESHOLD
    // AUTO scaling's stored exponents (one per pattern and category): a row is rescaled only past
    // SCALING_EXPONENT_THRESHOLD, so its exponent is at least 200 in magnitude and needs 16 bits (as on the CPU)
    #define AUTO_SCALE_EXPONENT short
    #define BASTA_ANCHOR_TRIGGER ((REAL) 700.0)
    #define BASTA_ANCHOR_RELEASE ((REAL) 560.0)
#else
    #define REAL    float
    #define REAL_MIN    FLT_MIN
    #define REAL_MAX    FLT_MAX
    #define SCALING_FACTOR_COUNT 254 // -126, 127
    #define SCALING_FACTOR_OFFSET 126 // the zero point
    #define SCALING_EXPONENT_THRESHOLD 20 // TODO: find optimal value for SCALING_EXPONENT_THRESHOLD
    #define SCALING_THRESHOLD_LOWER 9.53674316e-7 // TODO: find optimal value for SCALING_THRESHOLD
    #define SCALING_THRESHOLD_UPPER 1048576 // TODO: find optimal value for SCALING_THRESHOLD
    #define AUTO_SCALE_EXPONENT signed char // AUTO scaling's stored exponents, within -149..128
    #define BASTA_ANCHOR_TRIGGER ((REAL) 80.0)
    #define BASTA_ANCHOR_RELEASE ((REAL) 64.0)
#endif

#define SIZE_REAL   sizeof(REAL)
#define INT         int
#define SIZE_INT    sizeof(INT)

/* A pool of partials or states can hold 2^32 elements or more. Queues and tables hold the slots of its buffers, 32 bits, which the
 * kernels multiply by the elements from one buffer to the next. */
#if defined(OPENCL_KERNEL_BUILD) && !defined(FW_TINYGPU_AMD)
    #define POOL_OFFSET ulong
#else
    #define POOL_OFFSET unsigned long long
#endif
#define POOL_SLOT(SLOT, STRIDE) ((POOL_OFFSET) (SLOT) * (unsigned int) (STRIDE))

/* Define keywords for parallel frameworks */
#ifdef CUDA
    #define BEAGLE_STREAM_COUNT 1024 // max stream count
    #define BEAGLE_MULTI_GRID_MAX  3126 // use multi-grid for fewer than this many sites
    #define KW_GLOBAL_KERNEL __global__
    #define KW_DEVICE_FUNC   __device__
    #define KW_GLOBAL_VAR
    #define KW_LOCAL_VAR
    #define KW_LOCAL_MEM     __shared__
    #define KW_LOCAL_FENCE   __syncthreads()
    #define KW_LOCAL_ID_0    threadIdx.x
    #define KW_LOCAL_ID_1    threadIdx.y
    #define KW_LOCAL_ID_2    threadIdx.z
    #define KW_LOCAL_SIZE_0  blockDim.x
    #define KW_LOCAL_SIZE_1  blockDim.y
    #define KW_LOCAL_SIZE_2  blockDim.z
    #define KW_GROUP_ID_0    blockIdx.x
    #define KW_GROUP_ID_1    blockIdx.y
    #define KW_GROUP_ID_2    blockIdx.z
    #define KW_NUM_GROUPS_0  gridDim.x
    #define KW_NUM_GROUPS_1  gridDim.y
    #define KW_NUM_GROUPS_2  gridDim.z
    #define KW_RESTRICT      __restrict__
    #define KW_NO_UNROLL
    #define KW_NOINLINE      __noinline__ // nvcc with an MSVC host rejects __attribute__((noinline))
#elif defined(FW_TINYGPU)
    // TinyGPU backend: single-stream, NVIDIA PTX execution model.
    // BEAGLE_STREAM_COUNT and BEAGLE_MULTI_GRID_MAX match CUDA defaults.
    #define BEAGLE_STREAM_COUNT    1
    #define BEAGLE_MULTI_GRID_MAX  3126
    #define KW_GLOBAL_KERNEL __global__
    #define KW_DEVICE_FUNC   __device__
    #define KW_GLOBAL_VAR
    #define KW_LOCAL_VAR
    #define KW_LOCAL_MEM     __shared__
    #define KW_LOCAL_FENCE   __syncthreads()
    #define KW_LOCAL_ID_0    threadIdx.x
    #define KW_LOCAL_ID_1    threadIdx.y
    #define KW_LOCAL_ID_2    threadIdx.z
    #define KW_LOCAL_SIZE_0  blockDim.x
    #define KW_LOCAL_SIZE_1  blockDim.y
    #define KW_LOCAL_SIZE_2  blockDim.z
    #define KW_GROUP_ID_0    blockIdx.x
    #define KW_GROUP_ID_1    blockIdx.y
    #define KW_GROUP_ID_2    blockIdx.z
    #define KW_NUM_GROUPS_0  gridDim.x
    #define KW_NUM_GROUPS_1  gridDim.y
    #define KW_NUM_GROUPS_2  gridDim.z
    #define KW_RESTRICT      __restrict__
    #define KW_NO_UNROLL
    #define KW_NOINLINE      __attribute__((noinline))
#elif defined(FW_TINYGPU_AMD)
    // TinyGPU backend, AMD path: kernels compiled via comgr's HIP
    // language, not OpenCL. OpenCL's get_global_id() has a global_work_offset
    // concept HIP has no equivalent of, so its compiled implementation reads
    // the full HSA dispatch packet (dispatch_ptr/queue_ptr/dispatch_id sgprs,
    // heavy scratch usage) -- which this remote-socket transport doesn't
    // support cleanly (STATUS.md AMD §15-17). HIP's group/local-id builtins
    // read hardware-architected sgprs directly and need none of that --
    // the same, simpler path tinygrad's own (proven-working) dispatch always
    // uses. __ockl_get_* are real functions from comgr's bundled OCKL
    // device-library bitcode, forward-declared here since compilation uses
    // -nogpuinc (no HIP runtime headers, matching tinygrad's own compile_hip).
    #define BEAGLE_STREAM_COUNT    1
    #define BEAGLE_MULTI_GRID_MAX  3126
    extern "C" __attribute__((device)) unsigned long __ockl_get_local_id(unsigned int);
    extern "C" __attribute__((device)) unsigned long __ockl_get_group_id(unsigned int);
    extern "C" __attribute__((device)) unsigned long __ockl_get_local_size(unsigned int);
    extern "C" __attribute__((device)) unsigned long __ockl_get_num_groups(unsigned int);
    #define KW_GLOBAL_KERNEL extern "C" __attribute__((global))
    #define KW_DEVICE_FUNC   __attribute__((device))
    #define KW_GLOBAL_VAR
    #define KW_LOCAL_VAR
    #define KW_LOCAL_MEM     __attribute__((shared))
    #define KW_LOCAL_FENCE   __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); \
                             __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup")
    #define KW_LOCAL_ID_0    ((int)__ockl_get_local_id(0))
    #define KW_LOCAL_ID_1    ((int)__ockl_get_local_id(1))
    #define KW_LOCAL_ID_2    ((int)__ockl_get_local_id(2))
    #define KW_LOCAL_SIZE_0  ((int)__ockl_get_local_size(0))
    #define KW_LOCAL_SIZE_1  ((int)__ockl_get_local_size(1))
    #define KW_LOCAL_SIZE_2  ((int)__ockl_get_local_size(2))
    #define KW_GROUP_ID_0    ((int)__ockl_get_group_id(0))
    #define KW_GROUP_ID_1    ((int)__ockl_get_group_id(1))
    #define KW_GROUP_ID_2    ((int)__ockl_get_group_id(2))
    #define KW_NUM_GROUPS_0  ((int)__ockl_get_num_groups(0))
    #define KW_NUM_GROUPS_1  ((int)__ockl_get_num_groups(1))
    #define KW_NUM_GROUPS_2  ((int)__ockl_get_num_groups(2))
    #define KW_RESTRICT      __restrict__
    // Before a loop over the states peeled through shared memory, BLOCK_PEELING_SIZE states at a time: comgr unrolls
    // such a loop fully and moves its FMAs past the last barrier, so every operand read from shared memory stays live
    // and spills to scratch. Unroll 1 keeps the loop, with its FMAs between the barriers, as nvcc's PTX does.
    #define KW_NO_UNROLL     _Pragma("unroll 1")
    #define KW_NOINLINE      __attribute__((noinline))
    // Defensive OpenCL-builtin compatibility: the only raw (non-KW_*)
    // OpenCL builtin call anywhere in kernels/*.cu is get_global_id(1)
    // inside kernelsX.cu's DETERMINE_INDICES_X_CPU macro, an OpenCL-CPU-
    // driver-only code path never invoked for a GPU resource -- provided
    // anyway since it costs nothing.
    static inline __attribute__((device)) unsigned long get_global_id(unsigned int d) {
        return __ockl_get_group_id(d) * __ockl_get_local_size(d) + __ockl_get_local_id(d);
    }
    static inline __attribute__((device)) unsigned long get_local_id(unsigned int d) { return __ockl_get_local_id(d); }
    static inline __attribute__((device)) unsigned long get_group_id(unsigned int d) { return __ockl_get_group_id(d); }
    static inline __attribute__((device)) unsigned long get_local_size(unsigned int d) { return __ockl_get_local_size(d); }
    static inline __attribute__((device)) unsigned long get_num_groups(unsigned int d) { return __ockl_get_num_groups(d); }
    // Math functions kernels/*.cu calls as plain exp/cos/sin/log/pow/round
    // (the complete set used anywhere in the kernel sources -- checked), and
    // fabs and sincos (kernelsSpectralIfDef*.cu).
    // OpenCL-C and CUDA both provide these as language builtins; HIP under
    // -nogpuinc has neither, so route to comgr's bundled OCML device-library
    // functions directly (the same functions HIPRenderer's own _ocml()
    // helper targets for tinygrad's generated kernels).
    extern "C" __attribute__((device)) float  __ocml_exp_f32(float);
    extern "C" __attribute__((device)) double __ocml_exp_f64(double);
    extern "C" __attribute__((device)) float  __ocml_expm1_f32(float);
    extern "C" __attribute__((device)) double __ocml_expm1_f64(double);
    extern "C" __attribute__((device)) float  __ocml_cos_f32(float);
    extern "C" __attribute__((device)) double __ocml_cos_f64(double);
    extern "C" __attribute__((device)) float  __ocml_sin_f32(float);
    extern "C" __attribute__((device)) double __ocml_sin_f64(double);
    extern "C" __attribute__((device)) float  __ocml_log_f32(float);
    extern "C" __attribute__((device)) double __ocml_log_f64(double);
    extern "C" __attribute__((device)) float  __ocml_pow_f32(float, float);
    extern "C" __attribute__((device)) double __ocml_pow_f64(double, double);
    extern "C" __attribute__((device)) float  __ocml_round_f32(float);
    extern "C" __attribute__((device)) double __ocml_round_f64(double);
    static inline __attribute__((device)) float  exp(float x) { return __ocml_exp_f32(x); }
    static inline __attribute__((device)) double exp(double x) { return __ocml_exp_f64(x); }
    static inline __attribute__((device)) float  expm1(float x) { return __ocml_expm1_f32(x); }
    static inline __attribute__((device)) double expm1(double x) { return __ocml_expm1_f64(x); }
    static inline __attribute__((device)) float  cos(float x) { return __ocml_cos_f32(x); }
    static inline __attribute__((device)) double cos(double x) { return __ocml_cos_f64(x); }
    static inline __attribute__((device)) float  sin(float x) { return __ocml_sin_f32(x); }
    static inline __attribute__((device)) double sin(double x) { return __ocml_sin_f64(x); }
    static inline __attribute__((device)) float  log(float x) { return __ocml_log_f32(x); }
    static inline __attribute__((device)) double log(double x) { return __ocml_log_f64(x); }
    static inline __attribute__((device)) float  pow(float x, float y) { return __ocml_pow_f32(x, y); }
    static inline __attribute__((device)) double pow(double x, double y) { return __ocml_pow_f64(x, y); }
    static inline __attribute__((device)) float  round(float x) { return __ocml_round_f32(x); }
    static inline __attribute__((device)) double round(double x) { return __ocml_round_f64(x); }
    static inline __attribute__((device)) float  fma(float x, float y, float z) { return __builtin_fmaf(x, y, z); }
    static inline __attribute__((device)) double fma(double x, double y, double z) { return __builtin_fma(x, y, z); }
    static inline __attribute__((device)) int    abs(int x) { return x < 0 ? -x : x; }
    static inline __attribute__((device)) float  frexp(float x, int* e) { return __builtin_frexpf(x, e); }
    static inline __attribute__((device)) double frexp(double x, int* e) { return __builtin_frexp(x, e); }
    static inline __attribute__((device)) float  ldexp(float x, int e) { return __builtin_ldexpf(x, e); }
    static inline __attribute__((device)) double ldexp(double x, int e) { return __builtin_ldexp(x, e); }
    static inline __attribute__((device)) float  fabs(float x) { return __builtin_fabsf(x); }
    static inline __attribute__((device)) double fabs(double x) { return __builtin_fabs(x); }
    // the edge Hessian's (kernelsAll.cu): size_t, the classification functions, and int min and max
    typedef __SIZE_TYPE__ size_t;
    static inline __attribute__((device)) int    isnan(double x) { return __builtin_isnan(x); }
    static inline __attribute__((device)) int    isinf(double x) { return __builtin_isinf(x); }
    static inline __attribute__((device)) int    min(int a, int b) { return a < b ? a : b; }
    static inline __attribute__((device)) int    max(int a, int b) { return a > b ? a : b; }
    static inline __attribute__((device)) double fmax(double x, double y) { return __builtin_fmax(x, y); }
    // OpenCL's sincos(x, &cos), which returns the sine: SPECTRAL_SINCOS's non-CUDA form
    static inline __attribute__((device)) float  sincos(float x, float* c) { *c = __ocml_cos_f32(x); return __ocml_sin_f32(x); }
    static inline __attribute__((device)) double sincos(double x, double* c) { *c = __ocml_cos_f64(x); return __ocml_sin_f64(x); }
    // Bit-reinterpretation and atomicAdd: real CUDA/HIP builtins normally
    // declared in device_functions.h/hip_runtime.h, unavailable under
    // -nogpuinc. atomicAdd(REAL*, REAL) (kernels4.cu/kernelsX.cu, and the spectral adjoints) is called
    // unconditionally, not just inside kernelsAll.cu's own CUDA-gated
    // double-precision CAS-loop fallback (that block never fires here,
    // guarded on `defined CUDA`), so both float and double overloads are
    // provided directly via the same CAS-loop technique that fallback
    // itself demonstrates, using __sync_val_compare_and_swap (a portable
    // GCC/clang legacy atomic builtin) instead of atomicCAS.
    static inline __attribute__((device)) long long __double_as_longlong(double x) { long long r; __builtin_memcpy(&r, &x, sizeof(r)); return r; }
    static inline __attribute__((device)) double __longlong_as_double(long long x) { double r; __builtin_memcpy(&r, &x, sizeof(r)); return r; }
    static inline __attribute__((device)) unsigned int __beagle_float_as_uint(float x) { unsigned int r; __builtin_memcpy(&r, &x, sizeof(r)); return r; }
    static inline __attribute__((device)) float __beagle_uint_as_float(unsigned int x) { float r; __builtin_memcpy(&r, &x, sizeof(r)); return r; }
    static inline __attribute__((device)) float atomicAdd(float* address, float val) {
        unsigned int* address_as_uint = (unsigned int*)address;
        unsigned int old = *address_as_uint, assumed;
        do {
            assumed = old;
            old = __sync_val_compare_and_swap(address_as_uint, assumed,
                      __beagle_float_as_uint(val + __beagle_uint_as_float(assumed)));
        } while (assumed != old);
        return __beagle_uint_as_float(old);
    }
    static inline __attribute__((device)) double atomicAdd(double* address, double val) {
        unsigned long long* address_as_ull = (unsigned long long*)address;
        unsigned long long old = *address_as_ull, assumed;
        do {
            assumed = old;
            old = __sync_val_compare_and_swap(address_as_ull, assumed,
                      (unsigned long long)__double_as_longlong(val + __longlong_as_double((long long)assumed)));
        } while (assumed != old);
        return __longlong_as_double((long long)old);
    }
#elif defined(FW_METAL)
    // Metal (hmsbeagle-metal, PLAN-metal.md): the kernels' OpenCL text compiled as MSL. The kernel build also defines
    // FW_OPENCL, so the kernels take their OpenCL branches; this block, ahead of FW_OPENCL's, maps the KW_* keywords
    // and the OpenCL C builtins those branches use. make_metal_kernels.sh gives every kernel the arguments that
    // KW_LOCAL_ID_0 etc. read (_beagle_lid, ...), and its scalar arguments as constant references.
    #define BEAGLE_STREAM_COUNT    1
    #define BEAGLE_MULTI_GRID_MAX  16384 // as OpenCL: same kernels, same devices
#ifdef OPENCL_KERNEL_BUILD
    #include <metal_stdlib>
    using namespace metal;
    #define KW_GLOBAL_KERNEL kernel
    #define KW_DEVICE_FUNC
    #define KW_GLOBAL_VAR    device
    #define KW_LOCAL_VAR     threadgroup
    #define KW_LOCAL_MEM     threadgroup
    #define KW_LOCAL_FENCE   threadgroup_barrier(mem_flags::mem_threadgroup)
    #define KW_LOCAL_ID_0    ((int)_beagle_lid.x)
    #define KW_LOCAL_ID_1    ((int)_beagle_lid.y)
    #define KW_LOCAL_ID_2    ((int)_beagle_lid.z)
    #define KW_LOCAL_SIZE_0  ((int)_beagle_lsz.x)
    #define KW_LOCAL_SIZE_1  ((int)_beagle_lsz.y)
    #define KW_LOCAL_SIZE_2  ((int)_beagle_lsz.z)
    #define KW_GROUP_ID_0    ((int)_beagle_gid.x)
    #define KW_GROUP_ID_1    ((int)_beagle_gid.y)
    #define KW_GROUP_ID_2    ((int)_beagle_gid.z)
    #define KW_NUM_GROUPS_0  ((int)_beagle_ngr.x)
    #define KW_NUM_GROUPS_1  ((int)_beagle_ngr.y)
    #define KW_NUM_GROUPS_2  ((int)_beagle_ngr.z)
    #define KW_RESTRICT      __restrict
    #define KW_NO_UNROLL
    #define KW_NOINLINE      __attribute__((noinline))
    // OpenCL C spellings in the kernels' FW_OPENCL branches
    #define restrict         __restrict
    #define __global         device
    #define __local          threadgroup
    #define barrier(flags)   threadgroup_barrier(flags)   // kernelsFused.cu's KW_GLOBAL_FENCE (BUILD_FUSED)
    #define CLK_LOCAL_MEM_FENCE  mem_flags::mem_threadgroup
    #define CLK_GLOBAL_MEM_FENCE mem_flags::mem_device
    #define as_int(x)        as_type<int>(x)
    #define as_float(x)      as_type<float>(x)
    inline int atomic_cmpxchg(device int* p, int cmp, int val) { // OpenCL's: returns the old value; MSL's CAS is weak only
        int expected = cmp;
        while (!atomic_compare_exchange_weak_explicit((device atomic_int*) p, &expected, val,
                                                      memory_order_relaxed, memory_order_relaxed)) {
            if (expected != cmp) return expected;
        }
        return cmp;
    }
    #define KW_PRIVATE_VAR   thread
    inline float frexp(float x, thread int* e) { return metal::frexp(x, *e); } // OpenCL's takes a pointer
    inline float sincos(float x, thread float* c) { return metal::sincos(x, *c); } // OpenCL's: returns the sine
    // MSL has no expm1. Kahan's form: u = exp(x) rounded, then (u - 1) * x / log(u), whose rounding errors cancel
    inline float expm1(float x) {
        float u = exp(x);
        if (u == 1.0f) return x;
        float um1 = u - 1.0f;
        if (um1 == -1.0f) return -1.0f;
        if (isinf(u)) return u;
        return um1 * x / log(u);
    }
#endif // OPENCL_KERNEL_BUILD
#elif defined(FW_OPENCL)
    #define BEAGLE_STREAM_COUNT 1 // disabled for now, also has to be smaller for OpenCL to not run out of host memory
    #define BEAGLE_MULTI_GRID_MAX  16384 // use multi-grid for fewer than this many sites
    #define KW_GLOBAL_KERNEL __kernel
    #define KW_DEVICE_FUNC
    #define KW_GLOBAL_VAR    __global
    #define KW_LOCAL_VAR     __local
    #define KW_LOCAL_MEM     __local
    #define KW_LOCAL_FENCE   barrier(CLK_LOCAL_MEM_FENCE)
    #define KW_LOCAL_ID_0    get_local_id(0)
    #define KW_LOCAL_ID_1    get_local_id(1)
    #define KW_LOCAL_ID_2    get_local_id(2)
    #define KW_LOCAL_SIZE_0  get_local_size(0)
    #define KW_LOCAL_SIZE_1  get_local_size(1)
    #define KW_LOCAL_SIZE_2  get_local_size(2)
    #define KW_GROUP_ID_0    get_group_id(0)
    #define KW_GROUP_ID_1    get_group_id(1)
    #define KW_GROUP_ID_2    get_group_id(2)
    #define KW_NUM_GROUPS_0  get_num_groups(0)
    #define KW_NUM_GROUPS_1  get_num_groups(1)
    #define KW_NUM_GROUPS_2  get_num_groups(2)
    #define KW_RESTRICT      restrict
#ifdef FW_OPENCL_AMDGPU // AMD GPUs, and Apple GPUs, which build with the same define
    // As under FW_TINYGPU_AMD: ROCm 5.7's OpenCL compiler unrolls the peeled loops over the states fully and spills.
    // On an MI50, kernelPartialsPartialsNoScale at 64 states in double used 256 VGPRs plus 266 spilled, against 45 and
    // none with unroll 1; ROCm 4.0.1's 20-state kernels are faster with it too. Apple GPU times are unchanged.
    #define KW_NO_UNROLL     _Pragma("unroll 1")
#else
    #define KW_NO_UNROLL
#endif
    #define KW_NOINLINE      __attribute__((noinline))
#endif

// A pointer argument of a helper function to the caller's private memory: unqualified in CUDA and OpenCL C, MSL
// needs the address space spelled out (FW_METAL)
#ifndef KW_PRIVATE_VAR
    #define KW_PRIVATE_VAR
#endif

/* Compiler definitions
 *
 * PADDED_STATE_COUNT - # of total states after augmentation
 *                      *should* be a multiple of 16
 *
 * PATTERN_BLOCK_SIZE - # of patterns to pack onto each thread-block in pruning
 *                          ( x 4 for PADDED_STATE_COUNT==4)
 *                      PATTERN_BLOCK_SIZE * PADDED_STATE_COUNT <= 512
 *
 * MATRIX_BLOCK_SIZE  - # of matrices to pack onto each thread-block in integrating
 *                        likelihood and store in dynamic weighting;
 *                      MATRIX_BLOCK_SIZE * PADDED_STATE_COUNT <= 512
 *                    - TODO: Currently matrixCount must be < MATRIX_BLOCK_SIZE, fix!
 *
 * BLOCK_PEELING_SIZE - # of the states to pre-fetch in inner-sum in pruning;
 *                      BLOCK_PEELING_SIZE <= PATTERN_BLOCK_SIZE and
 *                      *must* be a divisor of PADDED_STATE_COUNT
 *
 * IS_POWER_OF_TWO    - 1 if PADDED_STATE_COUNT = 2^{N} for some integer N, otherwise 0
 *
 * SMALLEST_POWER_OF_TWO - Smallest power of 2 greater than or equal to PADDED_STATE_COUNT
 *                         (if not already a power of 2)
 *
 * SLOW_REWEIGHING    - 1 if requires the slow reweighing algorithm, otherwise 0
 *
 */

/* Table of pre-optimized compiler definitions
 */


// SINGLE PRECISION definitions

// PADDED_STATE_COUNT == 4
#define PATTERN_BLOCK_SIZE_SP_4          16
#define PATTERN_BLOCK_SIZE_SP_4_CPU      256
#define PATTERN_BLOCK_SIZE_SP_4_APPLECPU 128
#define MATRIX_BLOCK_SIZE_SP_4           8
#define BLOCK_PEELING_SIZE_SP_4          8
#define IS_POWER_OF_TWO_SP_4             1
#define SMALLEST_POWER_OF_TWO_SP_4       4
#define SLOW_REWEIGHING_SP_4             0
#define BASTA_SUM_INTERVAL_BLOCK_SIZE_SP_4     64
#define BASTA_SUM_ACROSS_BLOCK_SIZE_SP_4       32
#define BLOCK_PEELING_SIZE_SCA_SP_4      4
#define BASTA_SLAB_OPS_PER_BLOCK_SP_4          32
#define BASTA_HAZARD_MAX_INTERVALS_PER_BLOCK_SP_4   32
#define BASTA_PROJECT_OPS_PER_BLOCK_SP_4            8
#define BASTA_HEIG_OPS_PER_BLOCK_SP_4               8
#define BASTA_COAL_EVENTS_PER_BLOCK_SP_4            4
// PADDED_STATE_COUNT == 16
// TODO: find optimal settings
#define PATTERN_BLOCK_SIZE_SP_16         8
#define MATRIX_BLOCK_SIZE_SP_16          8
#define BLOCK_PEELING_SIZE_SP_16         8
#define IS_POWER_OF_TWO_SP_16            1
#define SMALLEST_POWER_OF_TWO_SP_16      16
#define SLOW_REWEIGHING_SP_16            0
#define BASTA_SUM_INTERVAL_BLOCK_SIZE_SP_16    16
#define BASTA_SUM_ACROSS_BLOCK_SIZE_SP_16      8
#define BLOCK_PEELING_SIZE_SCA_SP_16     4
#define BASTA_SLAB_OPS_PER_BLOCK_SP_16         8
#define BASTA_HAZARD_MAX_INTERVALS_PER_BLOCK_SP_16  32
#define BASTA_PROJECT_OPS_PER_BLOCK_SP_16           8
#define BASTA_HEIG_OPS_PER_BLOCK_SP_16              8
#define BASTA_COAL_EVENTS_PER_BLOCK_SP_16           4
// PADDED_STATE_COUNT == 32
// TODO: find optimal settings
#define PATTERN_BLOCK_SIZE_SP_32         8
#define MATRIX_BLOCK_SIZE_SP_32          8
#define BLOCK_PEELING_SIZE_SP_32         8
#define IS_POWER_OF_TWO_SP_32            1
#define SMALLEST_POWER_OF_TWO_SP_32      32
#define SLOW_REWEIGHING_SP_32            0
#define BASTA_SUM_INTERVAL_BLOCK_SIZE_SP_32    8
#define BASTA_SUM_ACROSS_BLOCK_SIZE_SP_32      4
#define BLOCK_PEELING_SIZE_SCA_SP_32     4
#define BASTA_SLAB_OPS_PER_BLOCK_SP_32         4
#define BASTA_HAZARD_MAX_INTERVALS_PER_BLOCK_SP_32  32
#define BASTA_PROJECT_OPS_PER_BLOCK_SP_32           8
#define BASTA_HEIG_OPS_PER_BLOCK_SP_32              8
#define BASTA_COAL_EVENTS_PER_BLOCK_SP_32           4
// PADDED_STATE_COUNT == 48
#define PATTERN_BLOCK_SIZE_SP_48         8
#define PATTERN_BLOCK_SIZE_SP_48_AMDGPU  4
#define MATRIX_BLOCK_SIZE_SP_48          8
#define MATRIX_BLOCK_SIZE_SP_48_AMDGPU   4
#define BLOCK_PEELING_SIZE_SP_48         8
#define BLOCK_PEELING_SIZE_SP_48_AMDGPU  4
#define IS_POWER_OF_TWO_SP_48            0
#define SMALLEST_POWER_OF_TWO_SP_48      64
#define SLOW_REWEIGHING_SP_48            0
#define BASTA_SUM_INTERVAL_BLOCK_SIZE_SP_48    4
#define BASTA_SUM_ACROSS_BLOCK_SIZE_SP_48      2
#define BLOCK_PEELING_SIZE_SCA_SP_48     2
#define BASTA_SLAB_OPS_PER_BLOCK_SP_48         4
#define BASTA_HAZARD_MAX_INTERVALS_PER_BLOCK_SP_48  16
#define BASTA_PROJECT_OPS_PER_BLOCK_SP_48           8
#define BASTA_HEIG_OPS_PER_BLOCK_SP_48              8
#define BASTA_COAL_EVENTS_PER_BLOCK_SP_48           4
// PADDED_STATE_COUNT == 64
#define PATTERN_BLOCK_SIZE_SP_64         8
#define PATTERN_BLOCK_SIZE_SP_64_AMDGPU  4
#define MATRIX_BLOCK_SIZE_SP_64          8
#define MATRIX_BLOCK_SIZE_SP_64_AMDGPU   4
#define BLOCK_PEELING_SIZE_SP_64         8
#define BLOCK_PEELING_SIZE_SP_64_AMDGPU  4
#define IS_POWER_OF_TWO_SP_64            1
#define SMALLEST_POWER_OF_TWO_SP_64      64
#define SLOW_REWEIGHING_SP_64            0
#define BASTA_SUM_INTERVAL_BLOCK_SIZE_SP_64    4
#define BASTA_SUM_ACROSS_BLOCK_SIZE_SP_64      2
#define BLOCK_PEELING_SIZE_SCA_SP_64     2
#define BASTA_SLAB_OPS_PER_BLOCK_SP_64         4
#define BASTA_HAZARD_MAX_INTERVALS_PER_BLOCK_SP_64  16
#define BASTA_PROJECT_OPS_PER_BLOCK_SP_64           8
#define BASTA_HEIG_OPS_PER_BLOCK_SP_64              8
#define BASTA_COAL_EVENTS_PER_BLOCK_SP_64           4
// PADDED_STATE_COUNT == 80
#define PATTERN_BLOCK_SIZE_SP_80         8
#define PATTERN_BLOCK_SIZE_SP_80_AMDGPU  2
#define MATRIX_BLOCK_SIZE_SP_80          8
#define MATRIX_BLOCK_SIZE_SP_80_AMDGPU   2
#define BLOCK_PEELING_SIZE_SP_80         8
#define BLOCK_PEELING_SIZE_SP_80_AMDGPU  2
#define IS_POWER_OF_TWO_SP_80            0
#define SMALLEST_POWER_OF_TWO_SP_80      128
#define SLOW_REWEIGHING_SP_80            1
#define BASTA_SUM_INTERVAL_BLOCK_SIZE_SP_80    2
#define BASTA_SUM_ACROSS_BLOCK_SIZE_SP_80      1
#define BLOCK_PEELING_SIZE_SCA_SP_80     2
#define BASTA_SLAB_OPS_PER_BLOCK_SP_80         4
#define BASTA_HAZARD_MAX_INTERVALS_PER_BLOCK_SP_80  8
#define BASTA_PROJECT_OPS_PER_BLOCK_SP_80           8
#define BASTA_HEIG_OPS_PER_BLOCK_SP_80              8
#define BASTA_COAL_EVENTS_PER_BLOCK_SP_80           4
// PADDED_STATE_COUNT == 128
#define PATTERN_BLOCK_SIZE_SP_128        4
#define PATTERN_BLOCK_SIZE_SP_128_AMDGPU 2
#define MATRIX_BLOCK_SIZE_SP_128         8
#define MATRIX_BLOCK_SIZE_SP_128_AMDGPU  2
#define BLOCK_PEELING_SIZE_SP_128        2
#define BLOCK_PEELING_SIZE_SP_128_AMDGPU 2
#define IS_POWER_OF_TWO_SP_128           1
#define SMALLEST_POWER_OF_TWO_SP_128     128
#define SLOW_REWEIGHING_SP_128           1
#define BASTA_SUM_INTERVAL_BLOCK_SIZE_SP_128   2
#define BASTA_SUM_ACROSS_BLOCK_SIZE_SP_128     1
#define BLOCK_PEELING_SIZE_SCA_SP_128    1
#define BASTA_SLAB_OPS_PER_BLOCK_SP_128        4
#define BASTA_HAZARD_MAX_INTERVALS_PER_BLOCK_SP_128 8
#define BASTA_PROJECT_OPS_PER_BLOCK_SP_128          4
#define BASTA_HEIG_OPS_PER_BLOCK_SP_128             4
#define BASTA_COAL_EVENTS_PER_BLOCK_SP_128          4
// PADDED_STATE_COUNT == 192
#define PATTERN_BLOCK_SIZE_SP_192        2
#define PATTERN_BLOCK_SIZE_SP_192_AMDGPU 1
#define MATRIX_BLOCK_SIZE_SP_192         8
#define MATRIX_BLOCK_SIZE_SP_192_AMDGPU  1
#define BLOCK_PEELING_SIZE_SP_192        2
#define BLOCK_PEELING_SIZE_SP_192_AMDGPU 1
#define IS_POWER_OF_TWO_SP_192           0
#define SMALLEST_POWER_OF_TWO_SP_192     256
#define SLOW_REWEIGHING_SP_192           1
#define BASTA_SUM_INTERVAL_BLOCK_SIZE_SP_192   1
#define BASTA_SUM_ACROSS_BLOCK_SIZE_SP_192     1
#define BLOCK_PEELING_SIZE_SCA_SP_192    1
#define BASTA_SLAB_OPS_PER_BLOCK_SP_192        4
#define BASTA_HAZARD_MAX_INTERVALS_PER_BLOCK_SP_192 4
#define BASTA_PROJECT_OPS_PER_BLOCK_SP_192          4
#define BASTA_HEIG_OPS_PER_BLOCK_SP_192             4
#define BASTA_COAL_EVENTS_PER_BLOCK_SP_192          4
// PADDED_STATE_COUNT == 256
#define PATTERN_BLOCK_SIZE_SP_256        2
#define PATTERN_BLOCK_SIZE_SP_256_AMDGPU 1
#define MATRIX_BLOCK_SIZE_SP_256         8
#define MATRIX_BLOCK_SIZE_SP_256_AMDGPU  1
#define BLOCK_PEELING_SIZE_SP_256        2
#define BLOCK_PEELING_SIZE_SP_256_AMDGPU 1
#define IS_POWER_OF_TWO_SP_256           1
#define SMALLEST_POWER_OF_TWO_SP_256     256
#define SLOW_REWEIGHING_SP_256           1
#define BASTA_SUM_INTERVAL_BLOCK_SIZE_SP_256   1
#define BASTA_SUM_ACROSS_BLOCK_SIZE_SP_256     1
#define BLOCK_PEELING_SIZE_SCA_SP_256    1
#define BASTA_SLAB_OPS_PER_BLOCK_SP_256        4
#define BASTA_HAZARD_MAX_INTERVALS_PER_BLOCK_SP_256 4
#define BASTA_PROJECT_OPS_PER_BLOCK_SP_256          4
#define BASTA_HEIG_OPS_PER_BLOCK_SP_256             4
#define BASTA_COAL_EVENTS_PER_BLOCK_SP_256          4
// DOUBLE PRECISION definitions   TODO None of these have been checked

// PADDED_STATE_COUNT == 4
#define PATTERN_BLOCK_SIZE_DP_4          16
#define PATTERN_BLOCK_SIZE_DP_4_CPU      256
#define PATTERN_BLOCK_SIZE_DP_4_APPLECPU 128
#define MATRIX_BLOCK_SIZE_DP_4           8
#define BLOCK_PEELING_SIZE_DP_4          8
#define IS_POWER_OF_TWO_DP_4             1
#define SMALLEST_POWER_OF_TWO_DP_4       4
#define SLOW_REWEIGHING_DP_4             0
#define TENSOR_CORE_PATTERN_BLOCK_SIZE_DP_4   PATTERN_BLOCK_SIZE_DP_4
#define BASTA_SUM_INTERVAL_BLOCK_SIZE_DP_4     64
#define BASTA_SUM_ACROSS_BLOCK_SIZE_DP_4       32
#define BLOCK_PEELING_SIZE_SCA_DP_4      4
#define BASTA_SLAB_OPS_PER_BLOCK_DP_4          32
#define BASTA_HAZARD_MAX_INTERVALS_PER_BLOCK_DP_4   32
#define BASTA_PROJECT_OPS_PER_BLOCK_DP_4            8
#define BASTA_HEIG_OPS_PER_BLOCK_DP_4               8
#define BASTA_COAL_EVENTS_PER_BLOCK_DP_4            4
// PADDED_STATE_COUNT == 16
#define PATTERN_BLOCK_SIZE_DP_16         8
#define MATRIX_BLOCK_SIZE_DP_16          8
#define BLOCK_PEELING_SIZE_DP_16         8
#define IS_POWER_OF_TWO_DP_16            1
#define SMALLEST_POWER_OF_TWO_DP_16      16
#define SLOW_REWEIGHING_DP_16            0
#define TENSOR_CORE_PATTERN_BLOCK_SIZE_DP_16   8
#define BASTA_SUM_INTERVAL_BLOCK_SIZE_DP_16    16
#define BASTA_SUM_ACROSS_BLOCK_SIZE_DP_16      8
#define BLOCK_PEELING_SIZE_SCA_DP_16     4
#define BASTA_SLAB_OPS_PER_BLOCK_DP_16         16
#define BASTA_HAZARD_MAX_INTERVALS_PER_BLOCK_DP_16  32
#define BASTA_PROJECT_OPS_PER_BLOCK_DP_16           8
#define BASTA_HEIG_OPS_PER_BLOCK_DP_16              8
#define BASTA_COAL_EVENTS_PER_BLOCK_DP_16           4
// PADDED_STATE_COUNT == 32
#define PATTERN_BLOCK_SIZE_DP_32         8
#define MATRIX_BLOCK_SIZE_DP_32          8
#define BLOCK_PEELING_SIZE_DP_32         8
#define IS_POWER_OF_TWO_DP_32            1
#define SMALLEST_POWER_OF_TWO_DP_32      32
#define SLOW_REWEIGHING_DP_32            0
#define TENSOR_CORE_PATTERN_BLOCK_SIZE_DP_32   8
#define BASTA_SUM_INTERVAL_BLOCK_SIZE_DP_32    8
#define BASTA_SUM_ACROSS_BLOCK_SIZE_DP_32      4
#define BLOCK_PEELING_SIZE_SCA_DP_32     4
#define BASTA_SLAB_OPS_PER_BLOCK_DP_32         16
#define BASTA_HAZARD_MAX_INTERVALS_PER_BLOCK_DP_32  32
#define BASTA_PROJECT_OPS_PER_BLOCK_DP_32           8
#define BASTA_HEIG_OPS_PER_BLOCK_DP_32              8
#define BASTA_COAL_EVENTS_PER_BLOCK_DP_32           4
// PADDED_STATE_COUNT == 48
#define PATTERN_BLOCK_SIZE_DP_48         8
#define PATTERN_BLOCK_SIZE_DP_48_AMDGPU  4
#define MATRIX_BLOCK_SIZE_DP_48          8
#define MATRIX_BLOCK_SIZE_DP_48_AMDGPU   4
#define BLOCK_PEELING_SIZE_DP_48         8
#define BLOCK_PEELING_SIZE_DP_48_AMDGPU  4
#define IS_POWER_OF_TWO_DP_48            0
#define SMALLEST_POWER_OF_TWO_DP_48      64
#define SLOW_REWEIGHING_DP_48            0
#define TENSOR_CORE_PATTERN_BLOCK_SIZE_DP_48   8
#define BASTA_SUM_INTERVAL_BLOCK_SIZE_DP_48    4
#define BASTA_SUM_ACROSS_BLOCK_SIZE_DP_48      2
#define BLOCK_PEELING_SIZE_SCA_DP_48     2
#define BASTA_SLAB_OPS_PER_BLOCK_DP_48         4
#define BASTA_HAZARD_MAX_INTERVALS_PER_BLOCK_DP_48  16
#define BASTA_PROJECT_OPS_PER_BLOCK_DP_48           8
#define BASTA_HEIG_OPS_PER_BLOCK_DP_48              8
#define BASTA_COAL_EVENTS_PER_BLOCK_DP_48           4
// PADDED_STATE_COUNT == 64
#define PATTERN_BLOCK_SIZE_DP_64         8
#define PATTERN_BLOCK_SIZE_DP_64_AMDGPU  4
#define MATRIX_BLOCK_SIZE_DP_64          8
#define MATRIX_BLOCK_SIZE_DP_64_AMDGPU   4
#define BLOCK_PEELING_SIZE_DP_64         4 // Can use 8 on GTX480
#define BLOCK_PEELING_SIZE_DP_64_AMDGPU  4
#define IS_POWER_OF_TWO_DP_64            1
#define SMALLEST_POWER_OF_TWO_DP_64      64
#define SLOW_REWEIGHING_DP_64            0
#define TENSOR_CORE_PATTERN_BLOCK_SIZE_DP_64   8
#define BASTA_SUM_INTERVAL_BLOCK_SIZE_DP_64    4
#define BASTA_SUM_ACROSS_BLOCK_SIZE_DP_64      2
#define BLOCK_PEELING_SIZE_SCA_DP_64     2
#define BASTA_SLAB_OPS_PER_BLOCK_DP_64         4
#define BASTA_HAZARD_MAX_INTERVALS_PER_BLOCK_DP_64  16
#define BASTA_PROJECT_OPS_PER_BLOCK_DP_64           8
#define BASTA_HEIG_OPS_PER_BLOCK_DP_64              8
#define BASTA_COAL_EVENTS_PER_BLOCK_DP_64           4
// PADDED_STATE_COUNT == 80
#define PATTERN_BLOCK_SIZE_DP_80         8
#define PATTERN_BLOCK_SIZE_DP_80_AMDGPU  2
#define MATRIX_BLOCK_SIZE_DP_80          8
#define MATRIX_BLOCK_SIZE_DP_80_AMDGPU   2
#define BLOCK_PEELING_SIZE_DP_80         4 // Can use 8 on GTX480
#define BLOCK_PEELING_SIZE_DP_80_AMDGPU  2
#define IS_POWER_OF_TWO_DP_80            0
#define SMALLEST_POWER_OF_TWO_DP_80      128
#define SLOW_REWEIGHING_DP_80            1
#define TENSOR_CORE_PATTERN_BLOCK_SIZE_DP_80   8
#define BASTA_SUM_INTERVAL_BLOCK_SIZE_DP_80    2
#define BASTA_SUM_ACROSS_BLOCK_SIZE_DP_80      1
#define BLOCK_PEELING_SIZE_SCA_DP_80     2
#define BASTA_SLAB_OPS_PER_BLOCK_DP_80         4
#define BASTA_HAZARD_MAX_INTERVALS_PER_BLOCK_DP_80  8
#define BASTA_PROJECT_OPS_PER_BLOCK_DP_80           8
#define BASTA_HEIG_OPS_PER_BLOCK_DP_80              8
#define BASTA_COAL_EVENTS_PER_BLOCK_DP_80           4
// PADDED_STATE_COUNT == 128
#define PATTERN_BLOCK_SIZE_DP_128        4
#define PATTERN_BLOCK_SIZE_DP_128_AMDGPU 2
#define MATRIX_BLOCK_SIZE_DP_128         8
#define MATRIX_BLOCK_SIZE_DP_128_AMDGPU  2
#define BLOCK_PEELING_SIZE_DP_128        2
#define BLOCK_PEELING_SIZE_DP_128_AMDGPU 2
#define IS_POWER_OF_TWO_DP_128           1
#define SMALLEST_POWER_OF_TWO_DP_128     128
#define SLOW_REWEIGHING_DP_128           1
#define TENSOR_CORE_PATTERN_BLOCK_SIZE_DP_128   8
#define BASTA_SUM_INTERVAL_BLOCK_SIZE_DP_128   2
#define BASTA_SUM_ACROSS_BLOCK_SIZE_DP_128     1
#define BLOCK_PEELING_SIZE_SCA_DP_128    1
#define BASTA_SLAB_OPS_PER_BLOCK_DP_128        4
#define BASTA_HAZARD_MAX_INTERVALS_PER_BLOCK_DP_128 8
#define BASTA_PROJECT_OPS_PER_BLOCK_DP_128          4
#define BASTA_HEIG_OPS_PER_BLOCK_DP_128             4
#define BASTA_COAL_EVENTS_PER_BLOCK_DP_128          4
// PADDED_STATE_COUNT == 192
#define PATTERN_BLOCK_SIZE_DP_192        2
#define PATTERN_BLOCK_SIZE_DP_192_AMDGPU 1
#define MATRIX_BLOCK_SIZE_DP_192         8
#define MATRIX_BLOCK_SIZE_DP_192_AMDGPU  1
#define BLOCK_PEELING_SIZE_DP_192        2
#define BLOCK_PEELING_SIZE_DP_192_AMDGPU 1
#define IS_POWER_OF_TWO_DP_192           0
#define SMALLEST_POWER_OF_TWO_DP_192     256
#define SLOW_REWEIGHING_DP_192           1
#define TENSOR_CORE_PATTERN_BLOCK_SIZE_DP_192   8
#define BASTA_SUM_INTERVAL_BLOCK_SIZE_DP_192   1
#define BASTA_SUM_ACROSS_BLOCK_SIZE_DP_192     1
#define BLOCK_PEELING_SIZE_SCA_DP_192    1
#define BASTA_SLAB_OPS_PER_BLOCK_DP_192        4
#define BASTA_HAZARD_MAX_INTERVALS_PER_BLOCK_DP_192 4
#define BASTA_PROJECT_OPS_PER_BLOCK_DP_192          4
#define BASTA_HEIG_OPS_PER_BLOCK_DP_192             4
#define BASTA_COAL_EVENTS_PER_BLOCK_DP_192          4
// PADDED_STATE_COUNT == 256
#define PATTERN_BLOCK_SIZE_DP_256        2
#define PATTERN_BLOCK_SIZE_DP_256_AMDGPU 1
#define MATRIX_BLOCK_SIZE_DP_256         8
#define MATRIX_BLOCK_SIZE_DP_256_AMDGPU  1
#define BLOCK_PEELING_SIZE_DP_256        2
#define BLOCK_PEELING_SIZE_DP_256_AMDGPU 1
#define IS_POWER_OF_TWO_DP_256           1
#define SMALLEST_POWER_OF_TWO_DP_256     256
#define SLOW_REWEIGHING_DP_256           1
#define TENSOR_CORE_PATTERN_BLOCK_SIZE_DP_256  2
#define BASTA_SUM_INTERVAL_BLOCK_SIZE_DP_256   1
#define BASTA_SUM_ACROSS_BLOCK_SIZE_DP_256     1
#define BLOCK_PEELING_SIZE_SCA_DP_256    1
#define BASTA_SLAB_OPS_PER_BLOCK_DP_256        4
#define BASTA_HAZARD_MAX_INTERVALS_PER_BLOCK_DP_256 4
#define BASTA_PROJECT_OPS_PER_BLOCK_DP_256          4
#define BASTA_HEIG_OPS_PER_BLOCK_DP_256             4
#define BASTA_COAL_EVENTS_PER_BLOCK_DP_256          4
#ifdef STATE_COUNT
#if (STATE_COUNT == 4 || STATE_COUNT == 16 || STATE_COUNT == 32 || STATE_COUNT == 48 || STATE_COUNT == 64 || STATE_COUNT == 80 || STATE_COUNT == 128 || STATE_COUNT == 192 || STATE_COUNT == 256 || STATE_COUNT == 384)
	#define PADDED_STATE_COUNT	STATE_COUNT
#else
	#error *** Precompiler directive state count not defined ***
#endif
#endif

// Need nested macros: first for replacement, second for evaluation
#define GET2_NO_CALL(x, y)	       x##_##y
#define	GET2_VALUE(x, y)		   GET2_NO_CALL(x, y)
#define GET3_NO_CALL(x, y, z)	   x##_##y##_##z
#define	GET3_VALUE(x, y, z)		   GET3_NO_CALL(x, y, z)
#define GET4_NO_CALL(x, y, z, w)   x##_##y##_##z##_##w
#define GET4_VALUE(x, y, z, w)     GET4_NO_CALL(x, y, z, w)

#ifdef DOUBLE_PRECISION
	#define PREC	DP
#else
	#define	PREC	SP
#endif

#if defined(FW_OPENCL_APPLECPU) && (STATE_COUNT == 4)
    #define PATTERN_BLOCK_SIZE     GET4_VALUE(PATTERN_BLOCK_SIZE, PREC, PADDED_STATE_COUNT, APPLECPU)
#elif defined(FW_OPENCL_CPU) && (STATE_COUNT == 4)
    #define PATTERN_BLOCK_SIZE     GET4_VALUE(PATTERN_BLOCK_SIZE, PREC, PADDED_STATE_COUNT, CPU)
// Not Metal at 192 and 256 states: Metal was validated and timed with the default table there (the AMD table's
// BLOCK_PEELING_SIZE 1 gave kernelPartialsPartialsEdgeLikelihoodsSecondDeriv zero-length arrays, which MSL rejects,
// until kernelsX.cu's DERIV_PEELING_SIZE)
#elif (defined(FW_OPENCL_AMDGPU) || defined(FW_OPENCL_INTELGPU)) && (STATE_COUNT > 32) && !(defined(FW_METAL) && STATE_COUNT >= 192)
    #define PATTERN_BLOCK_SIZE     GET4_VALUE(PATTERN_BLOCK_SIZE, PREC, PADDED_STATE_COUNT, AMDGPU)
#else

    #ifdef CUDA_TENSOR_CORES
        #define PATTERN_BLOCK_SIZE     GET3_VALUE(TENSOR_CORE_PATTERN_BLOCK_SIZE, PREC, PADDED_STATE_COUNT)
    #else
        #define PATTERN_BLOCK_SIZE     GET3_VALUE(PATTERN_BLOCK_SIZE, PREC, PADDED_STATE_COUNT)
    #endif
#endif

#if (defined(FW_OPENCL_AMDGPU) || defined(FW_OPENCL_INTELGPU)) && (STATE_COUNT > 32) && !(defined(FW_METAL) && STATE_COUNT >= 192)
    #define MATRIX_BLOCK_SIZE       GET4_VALUE(MATRIX_BLOCK_SIZE, PREC, PADDED_STATE_COUNT, AMDGPU)
    #define BLOCK_PEELING_SIZE      GET4_VALUE(BLOCK_PEELING_SIZE, PREC, PADDED_STATE_COUNT, AMDGPU)
#else
    #define MATRIX_BLOCK_SIZE       GET3_VALUE(MATRIX_BLOCK_SIZE, PREC, PADDED_STATE_COUNT)
    #define BLOCK_PEELING_SIZE      GET3_VALUE(BLOCK_PEELING_SIZE, PREC, PADDED_STATE_COUNT)
#endif

#define CHECK_IS_POWER_OF_TWO	GET3_VALUE(IS_POWER_OF_TWO, PREC, PADDED_STATE_COUNT)
#if (CHECK_IS_POWER_OF_TWO == 1)
	#define IS_POWER_OF_TWO
#endif
#define SMALLEST_POWER_OF_TWO	GET3_VALUE(SMALLEST_POWER_OF_TWO, PREC, PADDED_STATE_COUNT)
#define CHECK_SLOW_REWEIGHING	GET3_VALUE(SLOW_REWEIGHING, PREC, PADDED_STATE_COUNT)
#define BASTA_SUM_INTERVAL_BLOCK_SIZE GET3_VALUE(BASTA_SUM_INTERVAL_BLOCK_SIZE, PREC, PADDED_STATE_COUNT)
#define BASTA_SUM_ACROSS_BLOCK_SIZE GET3_VALUE(BASTA_SUM_ACROSS_BLOCK_SIZE, PREC, PADDED_STATE_COUNT)
#define BLOCK_PEELING_SIZE_SCA GET3_VALUE(BLOCK_PEELING_SIZE_SCA, PREC, PADDED_STATE_COUNT)
#define BASTA_SLAB_OPS_PER_BLOCK GET3_VALUE(BASTA_SLAB_OPS_PER_BLOCK, PREC, PADDED_STATE_COUNT)
#define BASTA_HAZARD_MAX_INTERVALS_PER_BLOCK GET3_VALUE(BASTA_HAZARD_MAX_INTERVALS_PER_BLOCK, PREC, PADDED_STATE_COUNT)
#define BASTA_PROJECT_OPS_PER_BLOCK GET3_VALUE(BASTA_PROJECT_OPS_PER_BLOCK, PREC, PADDED_STATE_COUNT)
#define BASTA_HEIG_OPS_PER_BLOCK GET3_VALUE(BASTA_HEIG_OPS_PER_BLOCK, PREC, PADDED_STATE_COUNT)
#define BASTA_COAL_EVENTS_PER_BLOCK GET3_VALUE(BASTA_COAL_EVENTS_PER_BLOCK, PREC, PADDED_STATE_COUNT)

#if (CHECK_SLOW_REWEIGHING == 1)
	#define SLOW_REWEIGHING
#endif

// State count independent
#define SUM_SITES_BLOCK_SIZE_DP	128
#define SUM_SITES_BLOCK_SIZE_SP	128
#define MULTI_NODE_SUM_BLOCK_SIZE_DP    128
#define MULTI_NODE_SUM_BLOCK_SIZE_SP    128
#define MULTIPLY_BLOCK_SIZE_DP           16
#define MULTIPLY_BLOCK_SIZE_SP           16
#define MULTIPLY_BLOCK_SIZE_DP_APPLECPU  1
#define MULTIPLY_BLOCK_SIZE_SP_APPLECPU  1
#define REORDER_BLOCK_SIZE           32
#define REORDER_BLOCK_SIZE_CPU      256
#define REORDER_BLOCK_SIZE_APPLECPU 128
// kernelPartials{Partials,States}Growing: an operation's read scale factor for pattern K, on the parent's partials
#define GROWING_SCALE_GPU(K) (fixedScale ? ((REAL)1 / scalingFactors[K]) : (REAL)1)

// kernelAdjointMergedN's block: 64 threads where FW_OPENCL_AMDGPU is defined (AMD and Apple GPUs; faster
// there on an AMD gfx906 and an Apple M1 Max), 128 elsewhere (NVIDIA, CUDA: not measured at 64). Host code
// never has FW_OPENCL_AMDGPU; KernelLauncher picks the same width from the device's implementation code.
#define ADJOINT_BLOCK_SP_N_DEFAULT  128
#define ADJOINT_BLOCK_SP_N_AMDGPU    64
// The most patterns the low-rank adjoint (kernelAdjointLowRank{Prep,Slab,Reduce}N) sums: each gradient cell costs it
// 1-4 FMAs per pattern per (branch, category) slot. BeagleGPUSpectralImpl sends more to kernelAdjointMergedN
#define ADJOINT_LOWRANK_MAX_PATTERNS  4
// Its scratch: the unit lists {nr, np, R[nr], P[np]}, then a record per slot, in Reals: A_0..A_{K-1}, C_0..C_{K-1} and
// the exponentials (S each), then t and padding
#define ADJOINT_LOWRANK_UNITS_REALS(S)      ((S) + 16)
#define ADJOINT_LOWRANK_RECORD_REALS(K, S)  ((2 * (K) + 1) * (S) + 16)
// Host only: slots per slab (one S x S plane of sums each) and the scratch per chunk of slots. Fixed, so the gradient's
// bits do not depend on the device (test-only overrides: BEAGLE_GPU_ADJOINT_LOWRANK_SLAB, ..._BUDGET in bytes)
#define ADJOINT_LOWRANK_SLAB_SLOTS    128
#define ADJOINT_LOWRANK_BUDGET_BYTES  (64u << 20)
// One record per operation of a level-batched spectral traversal (BeagleGPUSpectralImpl, the *Level kernels of
// kernelsSpectralIfDef.cu), in elements from the pools' origins: 0 child 1 (post-order) or the parent's pre-order
// partials, 1 child 2 or the sibling, 2 the destination, 3-5 branch 1's eigenvectors, eigenvalues and distances, 6-8
// branch 2's, 9 the flags below, 10 the scale buffer read
#define SPECTRAL_LEVEL_QUEUE_STRIDE     11
#define SPECTRAL_LEVEL_CHILD1_STATES    1u   // post-order: child 1 is a tip's states
#define SPECTRAL_LEVEL_CHILD2_STATES    2u   // child 2, or the pre-order sibling, is a tip's states
#define SPECTRAL_LEVEL_FIXED_SCALE      4u   // post-order: divide by the scale buffer (field 10)
#define SPECTRAL_FUSED_ROOT             8u   // kernelsSpectralFused.cu, TOP: the parent is the root (no branch 1)
#define SPECTRAL_FUSED_BACKWARD         16u  // ... TOP: branch 1 goes backward
// TinyGPU's deferred scale-factor operations (BeagleGPUImpl::flushScaleOps, kernelLevelScaleFactors): one record per
// operation, {kind, destination, source, factor buffer} as offsets into the scale pool. The kind is a copy or a reset of
// the destination, a one-index remove (SUB) of the factor buffer from it, or a copy or reset then that remove.
#define SCALE_OP_QUEUE_STRIDE  4
#define SCALE_OP_COPY          1u
#define SCALE_OP_RESET         2u
#define SCALE_OP_SUB           4u

#define SUM_SITES_BLOCK_SIZE    GET2_VALUE(SUM_SITES_BLOCK_SIZE, PREC)
#define MULTI_NODE_SUM_BLOCK_SIZE    GET2_VALUE(MULTI_NODE_SUM_BLOCK_SIZE, PREC)
#if defined(FW_OPENCL_APPLECPU)
    #define MULTIPLY_BLOCK_SIZE     GET3_VALUE(MULTIPLY_BLOCK_SIZE, PREC, APPLECPU)
#else
    #define MULTIPLY_BLOCK_SIZE     GET2_VALUE(MULTIPLY_BLOCK_SIZE, PREC)
#endif
#if defined(FW_OPENCL_AMDGPU)
    #define ADJOINT_BLOCK_SP_N      ADJOINT_BLOCK_SP_N_AMDGPU
#else
    #define ADJOINT_BLOCK_SP_N      ADJOINT_BLOCK_SP_N_DEFAULT
#endif

#define MEMCNV(to, from, length, toType)    { \
                                                int m; \
                                                for(m = 0; m < length; m++) { \
                                                    to[m] = (toType) from[m]; \
                                                } \
                                            }

// The edge Hessian's records (BeagleGPUImpl::calcEdgeHessianDevice writes them, kernelsAll.cu reads them): uint fields
#define HESSIAN_BLOCK 128          // threads of the row and reduction kernels
#define HESSIAN_TILE  16           // the tile edge of Gemm and Outer
#define HESSIAN_ROOT  0xFFFFFFFFu  // a node record's slot at the root
#define HESSIAN_BREC  5   // per slot: post pool slot (states slot if compact), compact, pre slot, P offset, Q offset
#define HESSIAN_NREC  6   // per node: k slot (HESSIAN_ROOT at the root), c1, c2, q slot, post slot of k, AUTO scale
                          // buffer of k (HESSIAN_NONE: none)
#define HESSIAN_NONE  0xFFFFFFFFu
#define HESSIAN_HREC  10  // per half-step (k, c): first walker (a running count), lo = begin(c), c, child1 of c,
                          // node of c, node of k, side of c in k (0 or 1), other child, k slot (HESSIAN_ROOT at the
                          // root), P_c offset
#define HESSIAN_GREC  5   // per Gemm tile: i0, ni, j0, nj, node k
#define HESSIAN_NV    7   // vectors per node: f1, f2, w, eta1, eta2, xi1, xi2 (kernelsAll.cu)
#define HESSIAN_CHAIN_WALKERS 8  // walkers per block of the chained walk (kernelHessianChain4, kernelHessianChainX)
#define HESSIAN_CHAINX_WIDE_BLOCK 64 // threads of kernelHessianChainX at 48 padded states (HESSIAN_BLOCK below)
#define HESSIAN_SREC  10  // per step of a chain segment: c, node of c, child1 of c, P_c offset, node of k = parent(c),
                          // side of c in k, other child of k, k slot (HESSIAN_ROOT at the root), then the first light
                          // walker and the light walker count (0: none; the heavy step of a light-wide k only)
#define HESSIAN_TSTART 6  // the chain tile record's field of its first walker's first step
#define HESSIAN_TREC  (HESSIAN_TSTART + HESSIAN_CHAIN_WALKERS) // per chain tile: first step record, deepest start,
                          // first walker, walker count, its first row of the launch's split table, its index in the
                          // launch's light table (HESSIAN_NONE: no light sides), then each walker's first step (index
                          // into the segment, counted from its top)
#define HESSIAN_LIGHT 8   // light sides: a wide node whose smaller child has at most this many walkers
#define HESSIAN_CHAIN_TABLE_BYTES ((size_t) 256 << 20) // the chained walk's split tables, at most

typedef struct Dim3Int Dim3Int;

struct Dim3Int
{
    unsigned int x, y, z;
#if defined(__cplusplus)
    Dim3Int(unsigned int xArg = 1,
            unsigned int yArg = 1,
            unsigned int zArg = 1) : x(xArg), y(yArg), z(zArg) {}
#endif /* __cplusplus */
};

#endif // __GPUImplDefs__
