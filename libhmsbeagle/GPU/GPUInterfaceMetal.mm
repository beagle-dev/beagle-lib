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
 * GPUInterface for Metal (hmsbeagle-metal; PLAN-metal.md). The kernels are the OpenCL plugin's, compiled as MSL
 * (kernels/make_metal_kernels.sh, GPUImplDefs.h's FW_METAL block). Compiled with ARC.
 *
 * - GPUPtr: a buffer's slot << METAL_PTR_OFFSET_BITS | a byte offset; a sub-pointer is an addition (decision D4).
 * - Buffers are shared (unified memory). Launches go into one open command buffer, which is committed every
 *   BEAGLE_METAL_COMMIT_EVERY launches (0: only when the host waits) and waited for when the host reads results.
 *   A host-to-device copy is a memcpy while the GPU has nothing pending, else a staged blit in the same stream, so it
 *   stays in order without waiting (decision D5).
 * - Libraries and pipelines are shared by the instances of a process: one compile per state count.
 *
 * Environment: BEAGLE_METAL_COMMIT_EVERY (default 16), BEAGLE_METAL_SYNC=1 (wait after every launch, for debugging),
 * BEAGLE_METAL_VERBOSE=1 (compile times, pipeline limits).
 */

#ifdef HAVE_CONFIG_H
#include "libhmsbeagle/config.h"
#endif

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cassert>
#include <cstdarg>
#include <map>
#include <mutex>
#include <string>
#include <vector>
#include <chrono>

#include "libhmsbeagle/beagle.h"
#include "libhmsbeagle/GPU/GPUImplDefs.h"
#include "libhmsbeagle/GPU/GPUImplHelper.h"
#include "libhmsbeagle/GPU/GPUInterface.h"
#include "libhmsbeagle/GPU/KernelResource.h"
#ifdef BEAGLE_SPECTRAL_KERNELS
#include "libhmsbeagle/GPU/kernels/BeagleMetalSpectral_kernels.h"   // hmsbeagle-metal-spectral: with the spectral kernels
#elif defined(BEAGLE_FUSED_KERNELS)
#include "libhmsbeagle/GPU/kernels/BeagleMetalFused_kernels.h"   // BUILD_FUSED (TEST): with kernelsFused.cu
#else
#include "libhmsbeagle/GPU/kernels/BeagleMetal_kernels.h"
#endif

#define LOAD_KERNEL_INTO_RESOURCE(state, prec, id, impl, impl2, impl3) \
        kernelResource = new KernelResource( \
            state, \
            (char*) KERNELS_STRING_##prec##_##state, \
            PATTERN_BLOCK_SIZE_##prec##_##state##impl, \
            MATRIX_BLOCK_SIZE_##prec##_##state##impl2, \
            BLOCK_PEELING_SIZE_##prec##_##state##impl2, \
            SLOW_REWEIGHING_##prec##_##state, \
            MULTIPLY_BLOCK_SIZE_##prec##impl3, \
            BASTA_SUM_INTERVAL_BLOCK_SIZE_##prec##_##state, \
            BASTA_SUM_ACROSS_BLOCK_SIZE_##prec##_##state, \
            BLOCK_PEELING_SIZE_SCA_##prec##_##state, \
            BASTA_SLAB_OPS_PER_BLOCK_##prec##_##state, \
            BASTA_HAZARD_MAX_INTERVALS_PER_BLOCK_##prec##_##state, \
            BASTA_PROJECT_OPS_PER_BLOCK_##prec##_##state, \
            BASTA_HEIG_OPS_PER_BLOCK_##prec##_##state, \
            BASTA_COAL_EVENTS_PER_BLOCK_##prec##_##state, \
            0,0,0,0);

static void metalFail(const char* what, NSError* error) {
    fprintf(stderr, "\nMetal error: %s%s%s\n", what, error ? ": " : "",
            error ? [[error localizedDescription] UTF8String] : "");
    exit(-1);
}

namespace metal_device {

static const uint64_t kOffsetMask = (1ULL << METAL_PTR_OFFSET_BITS) - 1;
static const int kMaxBindings = 31;

// One state count's library on one device, with its pipelines, shared by the instances of the process
struct MetalLibrary {
    id<MTLLibrary> library;
    std::map<std::string, id<MTLComputePipelineState>> pipelines;
};
static std::mutex gLibraryMutex;
static std::map<std::pair<uint64_t, int>, MetalLibrary*> gLibraries;   // (registryID, padded states)

struct MetalKernel {
    std::string name;
    id<MTLFunction> function;
    id<MTLComputePipelineState> pipeline;   // at the first launch
    MetalLibrary* owner;
};

struct MetalState {
    std::vector<id<MTLDevice>> devices;
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    MetalLibrary* library;
    std::vector<MetalKernel*> kernels;

    std::vector<id<MTLBuffer>> buffers;   // by slot; slot 0 is no buffer
    std::vector<uint32_t> freeSlots;
    id<MTLBuffer> dummy;                  // bound for a 0 GPUPtr argument

    id<MTLCommandBuffer> cmd;             // open, not committed
    id<MTLComputeCommandEncoder> compute; // open on cmd
    std::vector<id<MTLCommandBuffer>> committed;   // not yet waited for
    int dispatches;                       // in cmd
    int commitEvery;
    bool syncEveryLaunch;
    bool verbose;

    // what the open compute encoder has bound, to skip repeated bindings
    __unsafe_unretained id<MTLComputePipelineState> boundPipeline;
    __unsafe_unretained id<MTLBuffer> boundBuffer[kMaxBindings];
    NSUInteger boundOffset[kMaxBindings];

    // host-to-device copies made while work is pending: staged here, then blitted in order
    id<MTLBuffer> ring;
    size_t ringUsed;

    // counters (BEAGLE_METAL_VERBOSE)
    unsigned long long nLaunches, nCommits, nWaits, nStaged;
};

#define ST ((MetalState*) metalState)

static inline id<MTLBuffer> resolve(MetalState* st, GPUPtr ptr, NSUInteger* offset) {
    if (ptr == 0) {
        *offset = 0;
        return st->dummy;
    }
    uint64_t slot = ptr >> METAL_PTR_OFFSET_BITS;
    *offset = (NSUInteger) (ptr & kOffsetMask);
    if (slot >= st->buffers.size() || st->buffers[slot] == nil) {
        fprintf(stderr, "\nMetal error: GPUPtr 0x%llx names no buffer\n", (unsigned long long) ptr);
        exit(-1);
    }
    return st->buffers[slot];
}

static void endCompute(MetalState* st) {
    if (st->compute != nil) {
        [st->compute endEncoding];
        st->compute = nil;
        st->boundPipeline = nil;
    }
}

static id<MTLCommandBuffer> openCommandBuffer(MetalState* st) {
    if (st->cmd == nil) {
        st->cmd = [st->queue commandBuffer];
        st->dispatches = 0;
    }
    return st->cmd;
}

static id<MTLComputeCommandEncoder> openCompute(MetalState* st) {
    if (st->compute == nil) {
        st->compute = [openCommandBuffer(st) computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
        st->boundPipeline = nil;
        for (int i = 0; i < kMaxBindings; i++) {
            st->boundBuffer[i] = nil;
            st->boundOffset[i] = 0;
        }
    }
    return st->compute;
}

static void commit(MetalState* st) {
    if (st->cmd != nil) {
        endCompute(st);
        [st->cmd commit];
        st->committed.push_back(st->cmd);
        st->cmd = nil;
        st->dispatches = 0;
        st->nCommits++;
    }
}

// Commits what is open and waits for everything committed; the ring is free again afterwards
static void finish(MetalState* st) {
    commit(st);
    for (size_t i = 0; i < st->committed.size(); i++) {
        id<MTLCommandBuffer> cb = st->committed[i];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError)
            metalFail("command buffer failed", cb.error);
    }
    if (!st->committed.empty())
        st->nWaits++;
    st->committed.clear();
    st->ringUsed = 0;
}

// True while the GPU has work encoded or running; forgets finished command buffers
static bool busy(MetalState* st) {
    if (st->cmd != nil)
        return true;
    while (!st->committed.empty()) {
        id<MTLCommandBuffer> cb = st->committed.front();
        if (cb.status < MTLCommandBufferStatusCompleted)
            return true;
        if (cb.status == MTLCommandBufferStatusError)
            metalFail("command buffer failed", cb.error);
        st->committed.erase(st->committed.begin());
    }
    st->ringUsed = 0;
    return false;
}

static id<MTLBlitCommandEncoder> openBlit(MetalState* st) {
    endCompute(st);
    return [openCommandBuffer(st) blitCommandEncoder];
}

GPUInterface::GPUInterface() {
    kernelResource = NULL;
    supportDoublePrecision = false;
    MetalState* st = new MetalState();
    st->device = nil;
    st->queue = nil;
    st->library = NULL;
    st->cmd = nil;
    st->compute = nil;
    st->dispatches = 0;
    st->boundPipeline = nil;
    st->ringUsed = 0;
    st->nLaunches = st->nCommits = st->nWaits = st->nStaged = 0;
    const char* every = getenv("BEAGLE_METAL_COMMIT_EVERY");
    st->commitEvery = every ? atoi(every) : 16;
    st->syncEveryLaunch = getenv("BEAGLE_METAL_SYNC") != NULL;
    st->verbose = getenv("BEAGLE_METAL_VERBOSE") != NULL;
    st->buffers.push_back(nil);   // slot 0
    metalState = st;
}

GPUInterface::~GPUInterface() {
    MetalState* st = ST;
    @autoreleasepool {
        if (st->queue != nil)
            finish(st);
        if (st->verbose && st->nLaunches > 0)
            fprintf(stderr, "Metal: %llu launches, %llu commits, %llu waits, %llu staged copies\n",
                    st->nLaunches, st->nCommits, st->nWaits, st->nStaged);
        for (size_t i = 0; i < st->kernels.size(); i++)
            delete st->kernels[i];
        delete st;
    }
    metalState = NULL;
    if (kernelResource != NULL)
        delete kernelResource;
}

int GPUInterface::Initialize() {
    @autoreleasepool {
        NSArray<id<MTLDevice>>* all = MTLCopyAllDevices();
        for (id<MTLDevice> d in all)
            ST->devices.push_back(d);
    }
    return ST->devices.empty() ? 0 : 1;
}

int GPUInterface::GetDeviceCount() {
    return (int) ST->devices.size();
}

// The AMD GPU table, as Apple OpenCL uses on Apple GPUs above 32 states (GPUInterfaceOpenCL.cpp), except at 192 and 256
// states, where Metal keeps the default table (GPUImplDefs.h); single precision only
void GPUInterface::InitializeKernelResource(int paddedStateCount,
                                            bool doublePrecision) {
    if (doublePrecision)
        return;
    switch (paddedStateCount) {
        case   4: LOAD_KERNEL_INTO_RESOURCE(  4, SP,   4,,,); break;
        case  16: LOAD_KERNEL_INTO_RESOURCE( 16, SP,  16,,,); break;
        case  32: LOAD_KERNEL_INTO_RESOURCE( 32, SP,  32,,,); break;
        case  48: LOAD_KERNEL_INTO_RESOURCE( 48, SP,  48,_AMDGPU,_AMDGPU,); break;
        case  64: LOAD_KERNEL_INTO_RESOURCE( 64, SP,  64,_AMDGPU,_AMDGPU,); break;
        case  80: LOAD_KERNEL_INTO_RESOURCE( 80, SP,  80,_AMDGPU,_AMDGPU,); break;
        case 128: LOAD_KERNEL_INTO_RESOURCE(128, SP, 128,_AMDGPU,_AMDGPU,); break;
        case 192: LOAD_KERNEL_INTO_RESOURCE(192, SP, 192,,,); break;
        case 256: LOAD_KERNEL_INTO_RESOURCE(256, SP, 256,,,); break;
    }
}

static MetalLibrary* getLibrary(id<MTLDevice> device, int paddedStateCount, const char* source, bool verbose) {
    std::lock_guard<std::mutex> lock(gLibraryMutex);
    std::pair<uint64_t, int> key(device.registryID, paddedStateCount);
    std::map<std::pair<uint64_t, int>, MetalLibrary*>::iterator it = gLibraries.find(key);
    if (it != gLibraries.end())
        return it->second;

    MTLCompileOptions* options = [MTLCompileOptions new];
    options.preprocessorMacros = @{
        @"FW_METAL": @1,
        @"FW_OPENCL": @1,             // the kernels' OpenCL branches (PLAN-metal.md decision D1)
        @"OPENCL_KERNEL_BUILD": @1,
        @"FW_OPENCL_AMDGPU": @1,      // as Apple OpenCL builds them for Apple GPUs
        @"DLS_MACOS": @1,
    };
    options.fastMathEnabled = NO;     // as OpenCL's default build (decision D7)

    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    NSError* error = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:[NSString stringWithUTF8String:source]
                                                  options:options
                                                    error:&error];
    if (library == nil)
        metalFail("failed to compile the kernels", error);
    if (verbose)
        fprintf(stderr, "Metal: compiled the %d-state kernels in %.2f s\n", paddedStateCount,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

    MetalLibrary* entry = new MetalLibrary();   // kept for the life of the process
    entry->library = library;
    gLibraries[key] = entry;
    return entry;
}

void GPUInterface::SetDevice(int deviceNumber,
                             int paddedStateCount,
                             int categoryCount,
                             int paddedPatternCount,
                             int unpaddedPatternCount,
                             int tipCount,
                             long long flags) {
    MetalState* st = ST;
    @autoreleasepool {
        st->device = st->devices[deviceNumber];
        st->queue = [st->device newCommandQueue];
        if (st->queue == nil)
            metalFail("failed to create a command queue", nil);

        InitializeKernelResource(paddedStateCount, flags & BEAGLE_FLAG_PRECISION_DOUBLE);
        if (!kernelResource) {
            fprintf(stderr, "Critical error: unable to find Metal kernel code for %d states%s.\n", paddedStateCount,
                    (flags & BEAGLE_FLAG_PRECISION_DOUBLE) ? " in double precision" : "");
            exit(-1);
        }
        kernelResource->categoryCount = categoryCount;
        kernelResource->patternCount = paddedPatternCount;
        kernelResource->unpaddedPatternCount = unpaddedPatternCount;
        kernelResource->flags = flags;
#ifdef BEAGLE_SPECTRAL_KERNELS
        kernelResource->flags |= BEAGLE_FLAG_SPECTRAL_REPRESENTATION;   // as GPUInterfaceOpenCL.cpp
#endif

        st->library = getLibrary(st->device, paddedStateCount, kernelResource->kernelCode, st->verbose);

        st->dummy = [st->device newBufferWithLength:16 options:MTLResourceStorageModeShared];
        st->ring = [st->device newBufferWithLength:(1 << 20) options:MTLResourceStorageModeShared];
        if (st->dummy == nil || st->ring == nil)
            metalFail("failed to allocate the interface's buffers", nil);
    }
}

void GPUInterface::ResizeStreamCount(int newStreamCount) {
}

void GPUInterface::SynchronizeHost() {
    @autoreleasepool {
        finish(ST);
    }
}

// One serial command stream: launches and copies already run in order
void GPUInterface::SynchronizeDevice() {
}

void GPUInterface::SynchronizeDeviceWithIndex(int streamRecordIndex, int streamWaitIndex) {
}

GPUFunction GPUInterface::GetFunction(const char* functionName) {
    MetalState* st = ST;
    MetalKernel* kernel = new MetalKernel();
    @autoreleasepool {
        kernel->name = functionName;
        kernel->owner = st->library;
        kernel->function = [st->library->library newFunctionWithName:[NSString stringWithUTF8String:functionName]];
        kernel->pipeline = nil;
        if (kernel->function == nil) {
            fprintf(stderr, "Metal error: Failed to create compute kernel %s\n", functionName);
            exit(-1);
        }
    }
    st->kernels.push_back(kernel);
    return (GPUFunction) kernel;
}

static id<MTLComputePipelineState> pipelineOf(MetalState* st, MetalKernel* kernel) {
    if (kernel->pipeline != nil)
        return kernel->pipeline;
    std::lock_guard<std::mutex> lock(gLibraryMutex);
    std::map<std::string, id<MTLComputePipelineState>>::iterator it = kernel->owner->pipelines.find(kernel->name);
    if (it != kernel->owner->pipelines.end()) {
        kernel->pipeline = it->second;
        return kernel->pipeline;
    }
    NSError* error = nil;
    id<MTLComputePipelineState> pipeline = [st->device newComputePipelineStateWithFunction:kernel->function
                                                                                     error:&error];
    if (pipeline == nil) {
        fprintf(stderr, "Metal error: no pipeline for %s\n", kernel->name.c_str());
        metalFail("pipeline creation failed", error);
    }
    if (st->verbose)
        fprintf(stderr, "Metal: pipeline %s: at most %lu threads per group, %lu bytes of threadgroup memory\n",
                kernel->name.c_str(), (unsigned long) pipeline.maxTotalThreadsPerThreadgroup,
                (unsigned long) pipeline.staticThreadgroupMemoryLength);
    kernel->owner->pipelines[kernel->name] = pipeline;
    kernel->pipeline = pipeline;
    return pipeline;
}

static void encodeLaunch(MetalState* st, GPUFunction deviceFunction, Dim3Int block, Dim3Int grid,
                         int parameterCountV, int totalParameterCount, va_list parameters) {
    MetalKernel* kernel = (MetalKernel*) deviceFunction;
    id<MTLComputePipelineState> pipeline = pipelineOf(st, kernel);

    if (grid.x == 0 || grid.y == 0 || grid.z == 0) // nothing to run; read the arguments only
        return;
    NSUInteger threads = (NSUInteger) block.x * block.y * block.z;
    if (threads > pipeline.maxTotalThreadsPerThreadgroup) {
        fprintf(stderr, "\nMetal error: %s launched with %lu threads per group, its pipeline allows %lu\n",
                kernel->name.c_str(), (unsigned long) threads, (unsigned long) pipeline.maxTotalThreadsPerThreadgroup);
        exit(-1);
    }

    id<MTLComputeCommandEncoder> encoder = openCompute(st);
    if (st->boundPipeline != pipeline) {
        [encoder setComputePipelineState:pipeline];
        st->boundPipeline = pipeline;
    }
    for (int i = 0; i < parameterCountV; i++) {
        GPUPtr ptr = va_arg(parameters, GPUPtr);
        NSUInteger offset;
        id<MTLBuffer> buffer = resolve(st, ptr, &offset);
        if (st->boundBuffer[i] == buffer) {
            if (st->boundOffset[i] != offset)
                [encoder setBufferOffset:offset atIndex:i];
        } else {
            [encoder setBuffer:buffer offset:offset atIndex:i];
            st->boundBuffer[i] = buffer;
        }
        st->boundOffset[i] = offset;
    }
    for (int i = parameterCountV; i < totalParameterCount; i++) {
        unsigned int value = va_arg(parameters, unsigned int);
        [encoder setBytes:&value length:sizeof(value) atIndex:i];
        st->boundBuffer[i] = nil;
    }
    [encoder dispatchThreadgroups:MTLSizeMake(grid.x, grid.y, grid.z)
            threadsPerThreadgroup:MTLSizeMake(block.x, block.y, block.z)];
    st->nLaunches++;

    if (st->syncEveryLaunch)
        finish(st);
    else if (st->commitEvery > 0 && ++st->dispatches >= st->commitEvery)
        commit(st);
}

void GPUInterface::LaunchKernel(GPUFunction deviceFunction,
                                Dim3Int block,
                                Dim3Int grid,
                                int parameterCountV,
                                int totalParameterCount,
                                ...) {
    @autoreleasepool {
        va_list parameters;
        va_start(parameters, totalParameterCount);
        encodeLaunch(ST, deviceFunction, block, grid, parameterCountV, totalParameterCount, parameters);
        va_end(parameters);
    }
}

// One command stream: the stream indices are not used
void GPUInterface::LaunchKernelConcurrent(GPUFunction deviceFunction,
                                          Dim3Int block,
                                          Dim3Int grid,
                                          int streamIndex,
                                          int waitIndex,
                                          int parameterCountV,
                                          int totalParameterCount,
                                          ...) {
    @autoreleasepool {
        va_list parameters;
        va_start(parameters, totalParameterCount);
        encodeLaunch(ST, deviceFunction, block, grid, parameterCountV, totalParameterCount, parameters);
        va_end(parameters);
    }
}

bool GPUInterface::SupportsGraphCapture() { return false; }

// The edge Hessian has no Metal kernels: KernelLauncher::supportsHessian() is false and beagleCalculateEdgeHessian
// returns BEAGLE_ERROR_NO_IMPLEMENTATION
bool GPUInterface::BuildHessianProgram() { return false; }

bool GPUInterface::KernelFitsBlock(GPUFunction, size_t) { return false; }

GPUFunction GPUInterface::TryGetFunction(const char*) { return NULL; }
bool GPUInterface::BeginGraphCapture()    { return false; }
void* GPUInterface::EndGraphCapture()     { return NULL;  }
bool GPUInterface::LaunchGraph(void*)     { return false; }
void GPUInterface::SynchronizeGraph()     { }
void GPUInterface::DestroyGraph(void*)    { }

void* GPUInterface::MallocHost(size_t memSize) {
    return malloc(memSize);
}

void* GPUInterface::CallocHost(size_t size, size_t length) {
    return calloc(size, length);
}

// Host memory (the GPU sees all of it on unified memory)
void* GPUInterface::AllocatePinnedHostMemory(size_t memSize, bool writeCombined, bool mapped) {
    return malloc(memSize);
}

GPUPtr GPUInterface::TryAllocateMemory(size_t memSize) {
    MetalState* st = ST;
    id<MTLBuffer> buffer;
    @autoreleasepool {
        buffer = [st->device newBufferWithLength:(memSize > 0 ? memSize : 16) options:MTLResourceStorageModeShared];
    }
    if (buffer == nil || memSize > kOffsetMask)
        return (GPUPtr) 0;
    uint32_t slot;
    if (!st->freeSlots.empty()) {
        slot = st->freeSlots.back();
        st->freeSlots.pop_back();
        st->buffers[slot] = buffer;
    } else {
        slot = (uint32_t) st->buffers.size();
        st->buffers.push_back(buffer);
    }
    return ((GPUPtr) slot) << METAL_PTR_OFFSET_BITS;
}

GPUPtr GPUInterface::AllocateMemory(size_t memSize) {
    GPUPtr ptr = TryAllocateMemory(memSize);
    if (ptr == 0) {
        fprintf(stderr, "\nMetal error: failed to allocate %lu bytes\n", (unsigned long) memSize);
        exit(-1);
    }
    return ptr;
}

GPUPtr GPUInterface::AllocateRealMemory(size_t length) {
    return AllocateMemory(SIZE_REAL * length);
}

GPUPtr GPUInterface::AllocateIntMemory(size_t length) {
    return AllocateMemory(SIZE_INT * length);
}

GPUPtr GPUInterface::CreateSubPointer(GPUPtr dPtr, size_t offset, size_t size) {
    return dPtr + (GPUPtr) offset;
}

void GPUInterface::ReleaseSubPointer(GPUPtr subPtr, GPUPtr dPtr) {
}

size_t GPUInterface::AlignMemOffset(size_t offset) {
    return offset;
}

void GPUInterface::ReportMemory(const char* event) {
}

void GPUInterface::MemsetShort(GPUPtr dest, unsigned short val, size_t count) {
    @autoreleasepool {
        finish(ST);
        NSUInteger offset;
        id<MTLBuffer> buffer = resolve(ST, dest, &offset);
        unsigned short* p = (unsigned short*) ((char*) buffer.contents + offset);
        for (size_t i = 0; i < count; i++)
            p[i] = val;
    }
}

void GPUInterface::MemsetZero(GPUPtr dest, size_t memSize) {
    MetalState* st = ST;
    if (memSize == 0)
        return;
    @autoreleasepool {
        NSUInteger offset;
        id<MTLBuffer> buffer = resolve(st, dest, &offset);
        if (!busy(st)) {
            memset((char*) buffer.contents + offset, 0, memSize);
        } else {
            id<MTLBlitCommandEncoder> blit = openBlit(st);
            [blit fillBuffer:buffer range:NSMakeRange(offset, memSize) value:0];
            [blit endEncoding];
        }
    }
}

void GPUInterface::MemsetZeroAsync(GPUPtr dest, size_t byteCount) {
    MemsetZero(dest, byteCount);
}

void GPUInterface::MemcpyHostToDevice(GPUPtr dest, const void* src, size_t memSize) {
    MetalState* st = ST;
    if (memSize == 0)
        return;
    @autoreleasepool {
        NSUInteger offset;
        id<MTLBuffer> buffer = resolve(st, dest, &offset);
        if (!busy(st)) {
            memcpy((char*) buffer.contents + offset, src, memSize);
            return;
        }
        if ((memSize & 3) != 0 || (offset & 3) != 0) { // a blit needs multiples of 4 bytes: wait instead
            finish(st);
            memcpy((char*) buffer.contents + offset, src, memSize);
            return;
        }
        size_t at = (st->ringUsed + 15) & ~(size_t) 15;
        if (at + memSize > st->ring.length) { // a new ring; command buffers still reading the old one keep it alive
            size_t length = st->ring.length;
            while (length < 2 * memSize)
                length *= 2;
            st->ring = [st->device newBufferWithLength:length options:MTLResourceStorageModeShared];
            if (st->ring == nil)
                metalFail("failed to allocate a staging buffer", nil);
            at = 0;
        }
        memcpy((char*) st->ring.contents + at, src, memSize);
        st->ringUsed = at + memSize;
        id<MTLBlitCommandEncoder> blit = openBlit(st);
        [blit copyFromBuffer:st->ring sourceOffset:at toBuffer:buffer destinationOffset:offset size:memSize];
        [blit endEncoding];
        st->nStaged++;
    }
}

void GPUInterface::MemcpyDeviceToHost(void* dest, const GPUPtr src, size_t memSize) {
    MetalState* st = ST;
    @autoreleasepool {
        finish(st);
        NSUInteger offset;
        id<MTLBuffer> buffer = resolve(st, src, &offset);
        memcpy(dest, (const char*) buffer.contents + offset, memSize);
    }
}

void GPUInterface::MemcpyDeviceToDevice(GPUPtr dest, GPUPtr src, size_t memSize) {
    MetalState* st = ST;
    if (memSize == 0)
        return;
    @autoreleasepool {
        NSUInteger destOffset, srcOffset;
        id<MTLBuffer> destBuffer = resolve(st, dest, &destOffset);
        id<MTLBuffer> srcBuffer = resolve(st, src, &srcOffset);
        if (!busy(st) || ((memSize | destOffset | srcOffset) & 3) != 0) {
            finish(st);
            memmove((char*) destBuffer.contents + destOffset, (const char*) srcBuffer.contents + srcOffset, memSize);
        } else {
            id<MTLBlitCommandEncoder> blit = openBlit(st);
            [blit copyFromBuffer:srcBuffer sourceOffset:srcOffset toBuffer:destBuffer destinationOffset:destOffset
                            size:memSize];
            [blit endEncoding];
        }
    }
}

void GPUInterface::FreeHostMemory(void* hPtr) {
    free(hPtr);
}

void GPUInterface::FreePinnedHostMemory(void* hPtr) {
    free(hPtr);
}

// Command buffers still using the buffer keep it alive until they complete
void GPUInterface::FreeMemory(GPUPtr dPtr) {
    MetalState* st = ST;
    if (dPtr == 0)
        return;
    uint64_t slot = dPtr >> METAL_PTR_OFFSET_BITS;
    if (slot < st->buffers.size() && st->buffers[slot] != nil) {
        st->buffers[slot] = nil;
        st->freeSlots.push_back((uint32_t) slot);
    }
}

GPUPtr GPUInterface::GetDeviceHostPointer(void* hPtr) {
    assert(0);
    return 0;
}

size_t GPUInterface::GetAvailableMemory() {
    MetalState* st = ST;
    uint64_t total = st->device.recommendedMaxWorkingSetSize;
    uint64_t used = st->device.currentAllocatedSize;
    return (size_t) (total > used ? total - used : 0);
}

void GPUInterface::GetDeviceName(int deviceNumber, char* deviceName, int nameLength) {
    @autoreleasepool {
        snprintf(deviceName, nameLength, "%s (Metal)", [ST->devices[deviceNumber].name UTF8String]);
    }
}

void GPUInterface::GetDeviceDescription(int deviceNumber, char* deviceDescription) {
    id<MTLDevice> d = ST->devices[deviceNumber];
    snprintf(deviceDescription, 128, "Global memory (MB): %d | Unified memory: %s | Max threads per group: %d",
             (int) (d.recommendedMaxWorkingSetSize / 1024 / 1024), d.hasUnifiedMemory ? "yes" : "no",
             (int) d.maxThreadsPerThreadgroup.width);
}

long long GPUInterface::GetDeviceTypeFlag(int deviceNumber) {
    return BEAGLE_FLAG_PROCESSOR_GPU;
}

BeagleDeviceImplementationCodes GPUInterface::GetDeviceImplementationCode(int deviceNumber) {
    return BEAGLE_METAL_DEVICE_APPLE_GPU;
}

bool GPUInterface::GetSupportsDoublePrecision(int deviceNumber) {
    return false;
}

void GPUInterface::PrintfDeviceInt(GPUPtr dPtr, int length) {
    int* hPtr = (int*) malloc(SIZE_INT * length);
    MemcpyDeviceToHost(hPtr, dPtr, SIZE_INT * length);
    printfInt(hPtr, length);
    free(hPtr);
}

} // namespace metal_device
