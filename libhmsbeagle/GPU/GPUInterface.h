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
 * @author Dat Huynh
 * @author Daniel Ayres
 */

#ifndef __GPUInterface__
#define __GPUInterface__

#include <cstdio>

#ifdef HAVE_CONFIG_H
#include "libhmsbeagle/config.h"
#endif

#include <map>
#include <string>
#include <vector>

#include "libhmsbeagle/GPU/GPUImplHelper.h"
#include "libhmsbeagle/GPU/GPUImplDefs.h"
#include "libhmsbeagle/GPU/KernelResource.h"

#ifdef CUDA
    #include <cuda.h>
#   ifdef BEAGLE_XCODE
        #include "libhmsbeagle/GPU/kernels/BeagleCUDA_kernels_xcode.h"
#   elif defined(BEAGLE_SPECTRAL_KERNELS)
        #include "libhmsbeagle/GPU/kernels/BeagleCUDASpectral_kernels.h"
#   elif defined(BEAGLE_HIERARCHICAL_KERNELS)
        #include "libhmsbeagle/GPU/HierarchicalGPUDefs.h"
        #include "libhmsbeagle/GPU/kernels/BeagleCUDAHierarchical_kernels.h"
#   else
#ifdef CUDA_TENSOR_CORES
    #include "libhmsbeagle/GPU/kernels/BeagleTensorCore_kernels.h"
#else
    #include "libhmsbeagle/GPU/kernels/BeagleCUDA_kernels.h"
#endif
#   endif
    typedef CUdeviceptr GPUPtr;
    typedef CUfunction GPUFunction;

    namespace cuda_device {
#elif defined(FW_OPENCL)
    #define CL_USE_DEPRECATED_OPENCL_1_1_APIS // to disable deprecation warnings
    #define CL_USE_DEPRECATED_OPENCL_1_2_APIS // to disable deprecation warnings
    #define CL_USE_DEPRECATED_OPENCL_2_0_APIS // to disable deprecation warnings
#   ifdef DLS_MACOS
        #include <OpenCL/opencl.h>
#   else
        #include <CL/opencl.h>
#   endif
#   ifdef BEAGLE_XCODE
        #include "libhmsbeagle/GPU/kernels/BeagleOpenCL_kernels_xcode.h"
#   elif defined(BEAGLE_SPECTRAL_KERNELS)
        #include "libhmsbeagle/GPU/kernels/BeagleOpenCLSpectral_kernels.h"
#   elif defined(BEAGLE_FUSED_KERNELS)
        #include "libhmsbeagle/GPU/kernels/BeagleOpenCLFused_kernels.h"
#   else
        #include "libhmsbeagle/GPU/kernels/BeagleOpenCL_kernels.h"
#   endif
    typedef cl_mem GPUPtr;
    typedef cl_kernel GPUFunction;

    namespace opencl_device {
#elif defined(FW_TINYGPU)
    // Only the stamp of the TinyGPU-specific PTX (kernels/BeagleTinyGPU_kernels.h, compiled with -DCUDA -DFW_TINYGPU by
    // kernels/make_tinygpu_kernels.sh): the NV path runs the cubins compiled from it at build time, the AMD path its
    // OpenCL source (TODO.md plan step C13, decision 15).
#   ifdef BEAGLE_XCODE
        #include "libhmsbeagle/GPU/kernels/BeagleCUDA_kernels_xcode.h"
#   else
        #include "libhmsbeagle/GPU/kernels/BeagleTinyGPU_kernels_stamp.h"
#   endif
    // GPUPtr: byte offset into VRAM (BAR2 offset used in MMIO_READ/WRITE).
    typedef uint64_t GPUPtr;
    // GPUFunction: opaque pointer to an NVKernelEntry (resolved at launch).
    typedef void*    GPUFunction;

    namespace tinygpu_device {
#elif defined(FW_METAL)
    // Metal (GPUInterfaceMetal.mm, PLAN-metal.md decision D4): a buffer's slot in the high bits, a byte offset in the low
    // METAL_PTR_OFFSET_BITS, so a sub-pointer is an addition, as on CUDA and TinyGPU; 0 is no buffer. The kernels'
    // text (kernels/BeagleMetal_kernels.h, arrays rather than macros) is included by GPUInterfaceMetal.mm only
    typedef uint64_t GPUPtr;
    typedef void*    GPUFunction;   // a MetalKernel (GPUInterfaceMetal.mm)
    #define METAL_PTR_OFFSET_BITS 40

    namespace metal_device {
#endif

#ifdef FW_OPENCL
struct OpenCLDiscoveryApi {
    typedef cl_int (*GetPlatformIds)(cl_uint, cl_platform_id*, cl_uint*);
    typedef cl_int (*GetDeviceIds)(cl_platform_id, cl_device_type, cl_uint,
                                   cl_device_id*, cl_uint*);

    GetPlatformIds getPlatformIds;
    GetDeviceIds getDeviceIds;
};
#endif

class GPUInterface {
private:
    int numStreams;
#ifdef CUDA
    CUdevice cudaDevice;
    CUcontext cudaContext;
    CUmodule cudaModule;
    CUstream* cudaStreams;
    CUevent cudaEvent;
    // CUDA Graphs support
    CUstream cudaCaptureStream;
    CUstream savedDefaultStream;
    bool isCapturing;
    const char* GetCUDAErrorDescription(int errorCode);
#elif defined(FW_OPENCL)
    cl_device_id openClDeviceId;             // compute device id
    cl_context openClContext;                // compute context
    cl_command_queue* openClCommandQueues;   // compute command queue
    cl_event* openClEvents;                  // compute events
    cl_program openClProgram;                // compute program
    cl_program openClHessianProgram;         // the edge Hessian's program (BuildHessianProgram), or NULL
    int openClHessianBuild;                  // 0 not tried, 1 built, -1 failed
    std::string openClBuildDefs;             // SetDevice's build options, which BuildHessianProgram shares
    std::map<int, cl_device_id> openClDeviceMap;
    bool openClGenericVendor;                // every sub-buffer is a new cl_mem and offsets are aligned (SetDevice)
    size_t openClBaseAlign;                  // CL_DEVICE_MEM_BASE_ADDR_ALIGN in bytes, when openClGenericVendor
    // MemcpyHostToDevice stages small copies here and enqueues them without waiting: a blocking write waits for
    // every command queued before it. The staging space is reused once the queue has drained.
    char* openClStage;
    size_t openClStageSize;
    size_t openClStageUsed;
    std::vector<cl_event> openClStageEvents; // the staged writes not yet known to have completed
    void ReleaseStage();                     // after the queue has drained
    int openClUnflushed;                     // commands enqueued since CountCommand last flushed
    void CountCommand();                     // after each enqueue: a clFlush every few dozen commands
    const char* GetCLErrorDescription(int errorCode);
    bool openClSoftErrors;                   // SetSoftErrors: record errors instead of exiting
    int openClSoftError;                     // 0, or the first recorded error: 1 general, 2 out of memory
    // CL_SUCCESS: true. Otherwise exits as SAFE_CL does, or under SetSoftErrors records the error and returns false
    bool CheckCL(int error, const char* file, int line);
#elif defined(FW_TINYGPU)
    // AMD dispatch (GPUInterfaceTinyGPUAMD.cpp) lives in free functions,
    // not GPUInterface methods -- GPUInterface::SetDevice/LaunchKernelImpl/etc.
    // (defined once, in GPUInterfaceTinyGPU.cpp) branch on isNVIDIA and
    // call out to them. They need private/protected member access the same
    // way GPUInterfaceTinyGPU.cpp's own method bodies already do.
    friend void AmdSetDevice(GPUInterface*, int, int, int, int, int, long long);
    // Their per-instance state is amdInstance (TODO.md plan step A5)
    friend int AmdAttachShared(GPUInterface*);
    friend GPUFunction AmdGetFunction(GPUInterface*, const char*);
    friend GPUFunction AmdTryGetFunction(GPUInterface*, const char*);
    friend void AmdLaunchKernelImpl(GPUInterface*, GPUFunction, Dim3Int, Dim3Int, int, int, GPUPtr*, unsigned int*);
    friend void AmdSynchronizeHost(GPUInterface*);
    friend void AmdMemcpyHostToDevice(GPUInterface*, GPUPtr, const void*, size_t);
    friend void AmdMemcpyDeviceToHost(GPUInterface*, void*, const GPUPtr, size_t);
    friend void AmdMemcpyDeviceToDevice(GPUInterface*, GPUPtr, GPUPtr, size_t);
    friend void AmdFini(GPUInterface*);
    friend GPUPtr AmdAllocateMemory(GPUInterface*, size_t);
    friend GPUPtr AmdTryAllocateMemory(GPUInterface*, size_t);
    friend void AmdFreeMemory(GPUInterface*, GPUPtr);
    friend bool AmdDeviceLost(GPUInterface*);
    friend bool AmdOutOfMemory(GPUInterface*);
    // Same for the NV path (GPUInterfaceTinyGPUNV.cpp: the daemon by
    // default, C++ dispatch or the C++ runtime by environment variable), whose
    // per-instance state is nvGspState (TODO.md plan step P5).
    friend void NvSetDevice(GPUInterface*, int, int, int, int, int, long long);
    friend int NvAttachShared(GPUInterface*);
    friend GPUFunction NvGetFunction(GPUInterface*, const char*);
    friend GPUFunction NvTryGetFunction(GPUInterface*, const char*);
    friend void NvLaunchKernelImpl(GPUInterface*, GPUFunction, Dim3Int, Dim3Int, int, int, GPUPtr*, unsigned int*);
    friend void NvSynchronizeHost(GPUInterface*);
    friend void NvMemcpyHostToDevice(GPUInterface*, GPUPtr, const void*, size_t);
    friend void NvMemcpyDeviceToHost(GPUInterface*, void*, const GPUPtr, size_t);
    friend void NvMemcpyDeviceToDevice(GPUInterface*, GPUPtr, GPUPtr, size_t);
    friend void NvFini(GPUInterface*);
    friend GPUPtr NvAllocateMemory(GPUInterface*, size_t);
    friend GPUPtr NvTryAllocateMemory(GPUInterface*, size_t);
    friend void NvFreeMemory(GPUInterface*, GPUPtr);
    friend bool NvDeviceLost(GPUInterface*);
    friend bool NvOutOfMemory(GPUInterface*);

    // ── TinyGPU socket ──────────────────────────────────────────────────────
    int      tgpuSock;
    uint32_t tgpuDevId;
    bool     isNVIDIA;    // true = NV (CUDA driver path), false = AMD (PM4 path)

    // The NV path's per-instance state: its NVInstance (GPUInterfaceTinyGPUNV.cpp; TODO.md plan step P5)
    void*    nvGspState = nullptr;
    // The AMD path's: its AMDInstance (GPUInterfaceTinyGPUAMD.cpp; TODO.md plan step A5)
    void*    amdInstance = nullptr;

    void LaunchKernelImpl(GPUFunction fn, Dim3Int block, Dim3Int grid,
                          int nPtr, int nTotal, GPUPtr* ptrs, unsigned int* ints);

    // SetPreOperationHook's: called first by each of this instance's calls that sends the GPU work (a launch or a copy),
    // frees GPU memory or waits for the GPU, but not from within itself
    void (*preOperationHook)(void*) = nullptr;
    void* preOperationOwner = nullptr;
    bool inPreOperationHook = false;
    void RunPreOperationHook();
#elif defined(FW_METAL)
    void* metalState;   // a MetalState (GPUInterfaceMetal.mm): the Objective-C objects stay out of this header
#endif
#ifdef BEAGLE_DEBUG_MEMORY
    std::map<GPUPtr, size_t> debugBuffers;   // live allocations and their sizes
    std::map<GPUPtr, int> debugSubBuffers;   // live sub-buffers that are objects of their own (OpenCL)
    size_t debugBytes;
    size_t debugPeakBytes;
    int debugErrors;                         // releases of handles that are not live
    void DebugAddBuffer(GPUPtr dPtr, size_t memSize);
    void DebugRemoveBuffer(GPUPtr dPtr);
#endif

public:
    GPUInterface();

    ~GPUInterface();

    int Initialize();

#ifdef FW_OPENCL
    int Initialize(const OpenCLDiscoveryApi& discoveryApi);
#endif

    int GetDeviceCount();

    void SetDevice(int deviceNumber,
                   int paddedStateCount,
                   int categoryCount,
                   int patternCount,
                   int unpaddedPatternCount,
                   int tipCount,
                   long long flags);

    void ResizeStreamCount(int newStreamCount);

    void SynchronizeHost();
    void SynchronizeDevice();
    void SynchronizeDeviceWithIndex(int streamRecordIndex,
                                    int streamWaitIndex);

    GPUFunction GetFunction(const char* functionName);

    // GetFunction for a kernel that may be absent from the module: 0 when it is, without exiting or failing the
    // instance (the edge Hessian's kernels exist only in some modules)
    GPUFunction TryGetFunction(const char* functionName);

    // The edge Hessian's kernels: on OpenCL they live in a program of their own, built from the module's
    // double-precision text with FW_HESSIAN defined at the first Hessian call, so that a failed build cannot stop
    // instance creation. false if that build fails (without exiting; TryGetFunction then finds nothing). A no-op
    // that returns true on the other backends, whose modules already hold the kernels
    bool BuildHessianProgram();

    // false if the device cannot run deviceFunction with blockThreads threads per block (OpenCL's
    // CL_KERNEL_WORK_GROUP_SIZE); true on the other backends
    bool KernelFitsBlock(GPUFunction deviceFunction, size_t blockThreads);

    void LaunchKernel(GPUFunction deviceFunction,
                               Dim3Int block,
                               Dim3Int grid,
                               int parameterCountV,
                               int totalParameterCount,
                               ...); // parameters

    void LaunchKernelConcurrent(GPUFunction deviceFunction,
                               Dim3Int block,
                               Dim3Int grid,
                               int streamIndex,
                               int waitIndex,
                               int parameterCountV,
                               int totalParameterCount,
                               ...); // parameters


    bool SupportsGraphCapture();


    bool BeginGraphCapture();

    void* EndGraphCapture();

    bool LaunchGraph(void* graphExec);

    void SynchronizeGraph();

    void DestroyGraph(void* graphExec);

    void* MallocHost(size_t memSize);

    void* CallocHost(size_t size, size_t length);

    void* AllocatePinnedHostMemory(size_t memSize,
                                   bool writeCombined,
                                   bool mapped);

#ifdef FW_TINYGPU
    // BeagleGPUImpl's deferred scale-factor operations: hook(owner) runs before anything else this instance sends the GPU,
    // so that the operations it issues come first; NULL removes it
    void SetPreOperationHook(void (*hook)(void*), void* owner) { preOperationHook = hook; preOperationOwner = owner; }
    // TODO.md plan step C12: true once this instance's GPU work cannot be trusted (its setup or an allocation failed, or the
    // GPU hung or its connection broke): its calls then do nothing, instead of exiting the host, and BeagleGPUImpl returns
    // errors from createInstance and from the calls that copy results back
    bool GetDeviceLost();
    // TODO.md plan step M1: ... and the reason was memory (an allocation, a program load or the VRAM pool did not fit), so
    // BeagleGPUImpl returns BEAGLE_ERROR_OUT_OF_MEMORY rather than BEAGLE_ERROR_GENERAL
    bool GetOutOfMemory();
    // For growPool: the diagnostic AllocateMemory prints when an allocation does not fit, for a TryAllocateMemory that
    // returned 0; it neither fails the instance nor sets GetOutOfMemory
    void ReportOutOfMemory(size_t memSize);
    // The build embeds this vendor's spectral modules (SPEC_), which a BeagleGPUSpectralImpl loads
    bool GetSupportsSpectral(int deviceNumber);
    // The build's modules (NV: the standard ones; AMD: the FUSED_ variants) hold kernelUpPartialsFused, which a
    // BeagleGPUFusedImpl launches (BUILD_FUSED, TEST)
    bool GetSupportsFused(int deviceNumber);
#endif

#ifdef FW_OPENCL
    void* MapMemory(GPUPtr dPtr,
                    size_t memSize);

    void UnmapMemory(GPUPtr dPtr,
                       void* hPtr);

    // A non-blocking copy with no event (BeagleGPUFusedImpl's op table). The caller keeps src unchanged until a later
    // blocking call on queue 0 (SynchronizeHost, a blocking copy, MemsetZero or MapMemory) has returned. The in-order
    // queue runs it after earlier commands, before later ones.
    void MemcpyHostToDeviceNoWait(GPUPtr dest,
                                  const void* src,
                                  size_t memSize);

    // The edge Hessian's calls (GPU_HESSIAN_PROPOSAL section 5): while on, an error from a launch, copy, fill or
    // allocation is recorded instead of exiting the process, and later launches, copies and fills do nothing.
    // GetDeviceLost and GetOutOfMemory report it, so BeagleGPUImpl returns BEAGLE_ERROR_OUT_OF_MEMORY (for
    // CL_MEM_OBJECT_ALLOCATION_FAILURE, CL_OUT_OF_RESOURCES and CL_OUT_OF_HOST_MEMORY) or BEAGLE_ERROR_GENERAL.
    // Turning it on or off clears the record.
    void SetSoftErrors(bool on) { openClSoftErrors = on; openClSoftError = 0; }
    bool GetDeviceLost() { return openClSoftError != 0; }
    bool GetOutOfMemory() { return openClSoftError == 2; }
#endif

    GPUPtr AllocateMemory(size_t memSize);

    // Returns 0, leaving the device usable, when the device is out of memory; otherwise as AllocateMemory (memSize > 0).
    // On TinyGPU also 0 for an instance that has already failed or lost its GPU (GetDeviceLost)
    GPUPtr TryAllocateMemory(size_t memSize);

    GPUPtr AllocateRealMemory(size_t length);

    GPUPtr AllocateIntMemory(size_t length);

    GPUPtr CreateSubPointer(GPUPtr dPtr, size_t offset, size_t size);

    // Releases a handle made by CreateSubPointer(dPtr, ...) before dPtr itself is freed. A no-op when the handle is
    // not an object of its own: always on CUDA, and on OpenCL when CreateSubPointer returned dPtr.
    void ReleaseSubPointer(GPUPtr subPtr, GPUPtr dPtr);

    size_t AlignMemOffset(size_t offset);

    // With BEAGLE_DEBUG_MEMORY, prints the live buffer, sub-buffer and byte counts of this interface to stderr
    void ReportMemory(const char* event);

    void MemsetShort(GPUPtr dest,
                     unsigned short val,
                     size_t count);

    void MemsetZero(GPUPtr dest,
                    size_t memSize);

    void MemsetZeroAsync(GPUPtr dest,
                         size_t byteCount);

    void MemcpyHostToDevice(GPUPtr dest,
                            const void* src,
                            size_t memSize);

    void MemcpyDeviceToHost(void* dest,
                            const GPUPtr src,
                            size_t memSize);

    void MemcpyDeviceToDevice(GPUPtr dest,
                              GPUPtr src,
                              size_t memSize);

    void FreeHostMemory(void* hPtr);

    void FreePinnedHostMemory(void* hPtr);

    void FreeMemory(GPUPtr dPtr);

    GPUPtr GetDeviceHostPointer(void* hPtr);

    size_t GetAvailableMemory();

    void GetDeviceName(int deviceNumber,
                       char* deviceName,
                       int nameLength);

    void GetDeviceDescription(int deviceNumber,
                              char* deviceDescription);

    long long GetDeviceTypeFlag(int deviceNumber);

    BeagleDeviceImplementationCodes GetDeviceImplementationCode(int deviceNumber);

    bool GetSupportsDoublePrecision(int deviceNumber);

    template<typename Real>
    void PrintfDeviceVector(GPUPtr dPtr, int length, Real r) {
    	PrintfDeviceVector(dPtr,length,-1, 0, r);
    }

    template<typename Real>
    void PrintfDeviceVector(GPUPtr dPtr,
                            int length, double checkValue, Real r);

    template<typename Real>
    void PrintfDeviceVector(GPUPtr dPtr,
                            int length,
                            double checkValue,
                            int *signal,
                            Real r) {
    	Real* hPtr = (Real*) malloc(sizeof(Real) * length);

        MemcpyDeviceToHost(hPtr, dPtr, sizeof(Real) * length);
    	printfVector(hPtr, length);

        if (checkValue != -1) {
        	double sum = 0;
        	for(int i=0; i<length; i++) {
        		sum += hPtr[i];
        		if( (hPtr[i] > checkValue) && (hPtr[i]-checkValue > 1.0E-4)) {
        			fprintf(stderr,"Check value exception!  (%d) %2.5e > %2.5e (diff = %2.5e)\n",
        					i,hPtr[i],checkValue, (hPtr[i]-checkValue));
        			if( signal != 0 )
        				*signal = 1;
        		}
        		if (hPtr[i] != hPtr[i]) {
        			fprintf(stderr,"NaN found!\n");
        			if( signal != 0 )
        				*signal = 1;
        		}
        	}
        	if (sum == 0) {
        		fprintf(stderr,"Zero-sum vector!\n");
        		if( signal != 0 )
        			*signal = 1;
        	}
        }
        free(hPtr);
    }

    void PrintfDeviceInt(GPUPtr dPtr,
                   int length);

    KernelResource* kernelResource;

#ifdef BEAGLE_DEBUG_OPENCL_CORES
    void CreateDevice(int deviceNumber);

    void ReleaseDevice(int deviceNumber);
#endif

protected:
	void InitializeKernelResource(int paddedStateCount,
                                  bool doublePrecision);

    std::map<int, int>* resourceMap;

    bool supportDoublePrecision;
};

}; // namespace

#endif // __GPUInterface__
