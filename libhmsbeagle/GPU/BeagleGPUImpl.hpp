/*
 *  BeagleGPUImpl.cpp
 *  BEAGLE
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
 * @author Andrew Rambaut
 * @author Daniel Ayres
 * @author Aaron Darling
 */
#ifdef HAVE_CONFIG_H
#include "libhmsbeagle/config.h"
#endif

#include <cstdio>
#include <cstdlib>
#include <cassert>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <cstring>
#include <new>
#include <vector>
#include <algorithm>
#include <utility>

#include "libhmsbeagle/beagle.h"
#include "libhmsbeagle/BufferCountRule.h"
#include "libhmsbeagle/BastaPopulationSizes.h"
#include "libhmsbeagle/GPU/GPUImplDefs.h"
#include "libhmsbeagle/GPU/GPUImplHelper.h"
#include "libhmsbeagle/GPU/KernelLauncher.h"
#include "libhmsbeagle/GPU/GPUInterface.h"
#include "libhmsbeagle/GPU/Precision.h"
#include "BeagleGPUImpl.h"

// TinyGPU (TODO.md plan step C12): an instance whose GPU is lost, or whose setup failed, copies back NaN instead of results, so
// createInstance and each call that copies results back return an error then (GPUInterface::GetDeviceLost):
// BEAGLE_ERROR_OUT_OF_MEMORY when the GPU's memory did not suffice (plan step M1: GetOutOfMemory), else BEAGLE_ERROR_GENERAL
#ifdef FW_TINYGPU
// this->gpu: from BeagleGPUSpectralImpl<Real> the dependent base's member is not found unqualified
#define BEAGLE_GPU_RETURN_IF_LOST() do { if (this->gpu->GetDeviceLost()) return this->gpu->GetOutOfMemory() ? BEAGLE_ERROR_OUT_OF_MEMORY : BEAGLE_ERROR_GENERAL; } while (0)
#else
#define BEAGLE_GPU_RETURN_IF_LOST() do {} while (0)
#endif


namespace beagle {
namespace gpu {

#ifdef CUDA
    namespace cuda {
#elif defined(FW_TINYGPU)
    namespace tinygpu {
#else
    namespace opencl {
#endif
        BEAGLE_GPU_TEMPLATE
        BeagleGPUImpl<BEAGLE_GPU_GENERIC>::BeagleGPUImpl() {

    kInitialized = 0;

    gpu = NULL;
    kernels = NULL;

    dIntegrationTmp = (GPUPtr)NULL;
    dOutFirstDeriv = (GPUPtr)NULL;
    dOutSecondDeriv = (GPUPtr)NULL;
    dPartialsTmp = (GPUPtr)NULL;
    dFirstDerivTmp = (GPUPtr)NULL;
    dSecondDerivTmp = (GPUPtr)NULL;

    dSumLogLikelihood = (GPUPtr)NULL;
    dSumFirstDeriv = (GPUPtr)NULL;
    dSumSecondDeriv = (GPUPtr)NULL;

    dMultipleDerivatives = (GPUPtr)NULL;
    dMultipleDerivativeSum = (GPUPtr)NULL;

    dPatternWeights = (GPUPtr)NULL;

    dDistanceQueue = (GPUPtr)NULL;
    kDistanceQueueLength = 0;

    dPtrQueue = (GPUPtr)NULL;
    kPtrQueueLength = 0;
#ifdef FW_TINYGPU
    dZeroWord = (GPUPtr)NULL;
    kScaleOpCapacity = 0;
    dScaleOpQueue = (GPUPtr)NULL;
    hScaleOpQueue = NULL;
#endif

    dDerivativeQueue = (GPUPtr)NULL;

    dMaxScalingFactors = (GPUPtr)NULL;
    dIndexMaxScalingFactors = (GPUPtr)NULL;


    dBastaMemory = (GPUPtr)NULL;
    dBastaLogL = (GPUPtr)NULL;
    dBastaDistance = (GPUPtr)NULL;
    dBastaOperationQueue = (GPUPtr)NULL;
    dCoalescentBuffers = (GPUPtr)NULL;
    dEigenValues = NULL;
    dEvec = NULL;
    dIevc = NULL;

    dWeights = NULL;
    dFrequencies = NULL;

    dScalingFactors = NULL;

    dStates = NULL;

    dPartials = NULL;
    dMatrices = NULL;

    dMatricesOrigin = (GPUPtr)NULL;
    kMatrixPoolCapacity = 0;
    dScalingFactorsOrigin = (GPUPtr)NULL;
    kScalePoolCapacity = 0;
    kScaleBufferStride = 0;
    dEigenValuesOrigin = (GPUPtr)NULL;
    dEvecOrigin = (GPUPtr)NULL;
    dIevcOrigin = (GPUPtr)NULL;
    dWeightsOrigin = (GPUPtr)NULL;
    dFrequenciesOrigin = (GPUPtr)NULL;
    dPartialsOrigin = (GPUPtr)NULL;
    kPartialsPoolCapacity = 0;
    kPartialsHandleCount = 0;
    dStatesOrigin = (GPUPtr)NULL;
    dStatesSortOrigin = (GPUPtr)NULL;

    dCompactBuffers = NULL;
    dTipPartialsBuffers = NULL;

    hPtrQueue = NULL;

    hCategoryRates = NULL;

    hPatternWeightsCache = NULL;

    hDistanceQueue = NULL;

    hWeightsCache = NULL;
    hFrequenciesCache = NULL;
    hLogLikelihoodsCache = NULL;
    dAdjointSiteLogLk = (GPUPtr)NULL;
    kAdjointSiteLogLkRows = 0;
    kAdjointSiteLogLkStride = 0;
    dAdjointQueue = (GPUPtr)NULL;
    hAdjointQueue = NULL;
    kAdjointQueueCapacity = 0;
    dAdjointLowRankScratch = (GPUPtr)NULL;
    kAdjointLowRankScratchReals = 0;
    kAdjointDistancesDirty = false;
    kAdjointDistanceStride = 0;
    kAdjointEvalStride = 0;
    kAdjointDistanceCapacity = 0;
    dAdjointEvecT = dAdjointIevc = dAdjointEval = dAdjointDistances = dAdjointGradient = (GPUPtr)NULL;

    hPartialsCache = NULL;
    hStatesCache = NULL;
    hMatrixCache = NULL;

    hRescalingTrigger = NULL;
    dRescalingTrigger = (GPUPtr)NULL;
    dScalingFactorsMaster = NULL;

    hBastaOperationQueue = NULL;
    hBastaLogL = NULL;
    hBastaDistance = NULL;
    hBastazeroes = NULL;

    dEdgeLengthsGrad = (GPUPtr)NULL;
    hEdgeLengthsGrad = NULL;
    hGradZeros = NULL;
    kGradZerosSize = 0;
    kGradBuffersAllocated = false;
    kBastaBuffersAllocated = false;
    kBastaOpsUploaded = false;
    kBastaOpsCount = 0;
    kCurrentPopulationSizeBuffer = 0;
    dBastaSizeRows_v5 = (GPUPtr)NULL;
    dBastaIntegralRows_v5 = (GPUPtr)NULL;
    kBastaRowsLength_v5 = 0;
    dAdjointPopSizeGrad = (GPUPtr)NULL;
    dHazardAdjoints = (GPUPtr)NULL;
    dTransformedAdjoints = (GPUPtr)NULL;
    dRawEvec = NULL;
    dRawIevc = NULL;
    dRawEvecOrigin = (GPUPtr)NULL;
    dRawIevcOrigin = (GPUPtr)NULL;
    dAdjointIntervalNumbers = (GPUPtr)NULL;
    dAdjointIntervalStarts = (GPUPtr)NULL;
    dAdjointMatTransIndices = (GPUPtr)NULL;
    dAdjointCoalOps = (GPUPtr)NULL;
    hAdjointIntervalNumbers = NULL;
    hAdjointCoalOps = NULL;
    hAdjointMatTransIndices = NULL;
    hAdjointIntervalStarts = NULL;
    kAdjointIntervalNumbersSize = 0;
    hTransformedAdjointsHost = NULL;
    hPopSizeGradHost = NULL;
    dLoewnerEigenValues = (GPUPtr)NULL;
    dLoewnerBranchLengths = (GPUPtr)NULL;
    dLoewnerBlockStarts = (GPUPtr)NULL;
    dLoewnerBlockDims = (GPUPtr)NULL;
    dLoewnerOutRateGrad = (GPUPtr)NULL;
    hLoewnerEigenValues = NULL;
    hLoewnerBranchLengths = NULL;
    hLoewnerBlockStarts = NULL;
    hLoewnerBlockDims = NULL;
    kLoewnerNumBlocks = 0;
    kLoewnerEvalSize = 0;
    kLoewnerMaxM = 0;
    kAdjointGradBuffersAllocated = false;

    dScratchYBar = (GPUPtr)NULL;
    dScratchX = (GPUPtr)NULL;
    dCoalRightYBar = (GPUPtr)NULL;
    dCoalRightX = (GPUPtr)NULL;
    kScratchOpCapacity = 0;
    kScratchXOpCapacity = 0;
    kCoalRightCapacity = 0;
    kAdjointGradMode = false;
    kActiveEigenIndexFwd = 0;

    kAdjointMaxOpsPerInterval = 0;


    kAdjointMetaFingerprint = 0;
    kAdjointMetaCached = false;
    kAdjointMetaIntervalCount = 0;
    kLoewnerMetaFingerprint = 0;
    kLoewnerMetaCached = false;
    kLoewnerMetaEvalSize = 0;

    kAdjointGraphExec = NULL;
    kAdjointGraphValid = false;
    kAdjointGraphFingerprint = 0;
    kAdjointGraphIntervalCount = 0;
    kAdjointGraphAnchor = -1;
    kSlabAnchorActive = false;
    kAdjointGraphNumEvBlocks = -1;
    kAdjointGraphReplayCount = 0;
    kAdjointGraphRebuildCount = 0;
    kAdjointGraphFallbackCount = 0;

    kForwardGraphExec = NULL;
    kForwardGraphValid = false;
    kForwardGraphFingerprint = 0;
    kForwardGraphIntervalCount = 0;
    kForwardGraphOperationCount = 0;
    kForwardGraphReplayCount = 0;
    kForwardGraphRebuildCount = 0;
    kForwardGraphFallbackCount = 0;

    kCfgUseForwardSlab = true;
    kCfgUseAdjointSlab = true;
    kForwardSlabPipelineEnabled = false;
    kForwardSlabGraphExec = NULL;
    kForwardSlabGraphValid = false;
    kForwardSlabGraphFingerprint = 0;
    kForwardSlabGraphIntervalCount = 0;
    kForwardSlabGraphNumEvBlocks = -1;
    kForwardSlabGraphReplayCount = 0;
    kForwardSlabGraphRebuildCount = 0;
    kForwardSlabGraphFallbackCount = 0;

    // ----- Depth-slab eigenbasis pipeline -----
    kAdjointSlabPipelineEnabled = false;
    kLoewnerInfoBootstrapped = false;
    kMaxSlabDepth = 0;

    // Eigenbasis projections (forward) and gradient accumulator.
    dPartialsTilde = (GPUPtr)NULL;  kPartialsTildeBytes = 0;
    dGEigen = (GPUPtr)NULL;
    dEvecT = NULL;
    dInverseEvecT = NULL;
    dEvecTOrigin = (GPUPtr)NULL;
    dInverseEvecTOrigin = (GPUPtr)NULL;
    dHazardEigenPerOp = (GPUPtr)NULL; kHazardEigenPerOpBytes = 0;

    // Per-branch / per-coal / per-op metadata read by the slab kernels.
    dBranchKb = (GPUPtr)NULL;
    dBranchKTop = (GPUPtr)NULL;
    dBranchTopBuf = (GPUPtr)NULL;
    dBranchBotBuf = (GPUPtr)NULL;
    dBranchOpFirst = (GPUPtr)NULL;
    dBranchTimeStart = (GPUPtr)NULL;
    dBranchT = (GPUPtr)NULL;
    dCoalDestBufs = (GPUPtr)NULL;
    dCoalLeftAccBufs = (GPUPtr)NULL;
    dCoalRightAccBufs = (GPUPtr)NULL;
    dCoalIntervals = (GPUPtr)NULL;
    dOpInBufOff = (GPUPtr)NULL;
    dOpKIn = (GPUPtr)NULL;
    dOpKAcc = (GPUPtr)NULL;
    dOpHasAcc = (GPUPtr)NULL;
    dOpReduceTable = (GPUPtr)NULL;
    kBastaOpReduceCount = 0;
    dIntervalOpStartCSR = (GPUPtr)NULL;
    dIntervalOpListCSR = (GPUPtr)NULL;

    // Segmented-scan slab kernel block / carry buffers.
    dSlabBlockBranchIdx = (GPUPtr)NULL;
    dSlabBlockChunkStart = (GPUPtr)NULL;
    dSlabBlockChunkLen = (GPUPtr)NULL;
    dSlabBlockChunkIdx = (GPUPtr)NULL;
    dBranchFirstBlock = (GPUPtr)NULL;
    dBranchSlabList = (GPUPtr)NULL;
    dSlabCarryOut = (GPUPtr)NULL;
    dSlabCarryPrefix = (GPUPtr)NULL;
    dSlabAlpha = (GPUPtr)NULL;
    dSlabAStash = (GPUPtr)NULL;
    dSlabYBottomEigen = (GPUPtr)NULL;
    kSlabBlockCap = 0;
    kSlabCarryBytes = 0;
    kSlabAStashBytes = 0;
    kSlabYBottomBytes = 0;

    // Per-interval branch-length cache
    dIntervalBranchLengths = (GPUPtr)NULL;
    kIntervalBLBytes = 0;
    kIntervalOpStartBytes = 0;

    dLoewnerExp = (GPUPtr)NULL;
    kLoewnerExpBytes = 0;

    // Forward-buffer projection list.
    dForwardBufList = (GPUPtr)NULL;
    kForwardBufCount = 0;

    // Capacity trackers for the grow-only allocations above.
    kSlabBranchCount = 0;
    kSlabCoalCount = 0;
    kSlabBranchListCap = 0;
    kSlabBranchTimeCap = 0;
    kSlabSlabCap = 0;
    kSlabOpCap = 0;
    kSlabOpReduceCap = 0;
    kSlabForwardBufCap = 0;

    // Active-build scalars filled by uploadBastaSlabMetadata.
    kSlabBranchCountActive = 0;
    kSlabCoalCountActive = 0;
    kSlabBranchOpTotalActive = 0;
    kSlabNumEvBlocks = 0;

    kBastaSlabMetadataUploaded = false;
    kBastaPipelineAnnounced = false;

    hStashedEval = NULL;
    kStashedEvalSize = NULL;
    kStashedEvalHasComplex = NULL;
    hIntervalBranchLengths = NULL;
    hBranchSlabStart = NULL;
    hCoalSlabStart = NULL;
    hBranchSlabList = NULL;
    hSlabBlockBranchIdx = NULL;
    hSlabBlockChunkStart = NULL;
    hSlabBlockChunkLen = NULL;
    hSlabBlockChunkIdx = NULL;
    hSlabBlockStart = NULL;
    hBranchFirstBlock = NULL;
    hBranchKb = NULL;
    hBranchKTop = NULL;
    hBranchTopBuf = NULL;
    hBranchBotBuf = NULL;
    hBranchOpFirst = NULL;
    hBranchTimeStart = NULL;
    hBranchT = NULL;
    hCoalDestBufs = NULL;
    hCoalLeftAccBufs = NULL;
    hCoalRightAccBufs = NULL;
    hCoalIntervals = NULL;
    hOpInBufOff = NULL;
    hOpKIn = NULL;
    hOpKAcc = NULL;
    hOpHasAcc = NULL;
    hOpReduceTable = NULL;
    hIntervalOpStartCSR = NULL;
    hIntervalOpListCSR = NULL;
    hForwardBufList = NULL;

    kPoolLost = false;
#ifdef BEAGLE_DEBUG_MEMORY
    kDebugAllocationCount = 0;
#endif

}

static inline uint64_t basta_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline uint64_t basta_hash_int_array(const int* data, size_t count, uint64_t seed) {
    uint64_t h = seed ^ 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < count; i++) {
        h = basta_splitmix64(h ^ (uint64_t)(uint32_t)data[i]);
    }
    return h;
}

static inline uint64_t basta_hash_double_array(const double* data, size_t count, uint64_t seed) {
    uint64_t h = seed ^ 0xcbf29ce484222325ULL;
    const uint64_t* p = reinterpret_cast<const uint64_t*>(data);
    for (size_t i = 0; i < count; i++) {
        h = basta_splitmix64(h ^ p[i]);
    }
    return h;
}

BEAGLE_GPU_TEMPLATE
GPUPtr BeagleGPUImpl<BEAGLE_GPU_GENERIC>::createSubPointer(GPUPtr parent,
                                                          size_t offset,
                                                          size_t size) {
    GPUPtr subPointer = gpu->CreateSubPointer(parent, offset, size);
    hSubPointers[parent].push_back(subPointer);
    return subPointer;
}

BEAGLE_GPU_TEMPLATE
void BeagleGPUImpl<BEAGLE_GPU_GENERIC>::freeWithSubPointers(GPUPtr parent) {
    std::map<GPUPtr, std::vector<GPUPtr> >::iterator it = hSubPointers.find(parent);
    if (it != hSubPointers.end()) {
        for (size_t i = 0; i < it->second.size(); i++) {
            gpu->ReleaseSubPointer(it->second[i], parent);
        }
        hSubPointers.erase(it);
    }
    gpu->FreeMemory(parent);
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::growPool(GPUPtr& origin,
                                                int& capacity,
                                                size_t strideBytes,
                                                int newCapacity,
                                                int usedSlots) {
    if (newCapacity <= capacity)
        return BEAGLE_SUCCESS;
    BEAGLE_GPU_RETURN_IF_LOST(); // a lost or failed TinyGPU instance allocates nothing, and is not out of memory
    if (kPoolLost)
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    if (strideBytes > (size_t)-1 / newCapacity || newCapacity * strideBytes / sizeof(Real) > INT_MAX)
        return BEAGLE_ERROR_OUT_OF_RANGE; // kernels offset the pool by int element counts
    const size_t newBytes = newCapacity * strideBytes;
    const size_t oldBytes = capacity * strideBytes;
    const size_t usedBytes = usedSlots * strideBytes;
    if (newBytes == 0) // never allocate 0 bytes
        return BEAGLE_SUCCESS;

    const GPUPtr oldOrigin = origin;
    if (oldOrigin == (GPUPtr)NULL) { // no pool yet: nothing to copy or free
        if (usedSlots > 0)
            return BEAGLE_ERROR_OUT_OF_MEMORY; // the pool was lost by a failed restore: its contents cannot be provided
        GPUPtr newOrigin = tryAllocate(newBytes);
        if (newOrigin == (GPUPtr)NULL) {
            BEAGLE_GPU_RETURN_IF_LOST();
#ifdef FW_TINYGPU
            gpu->ReportOutOfMemory(newBytes);
#endif
            return BEAGLE_ERROR_OUT_OF_MEMORY;
        }
        origin = newOrigin;
        capacity = newCapacity;
        return BEAGLE_SUCCESS;
    }

    // Old and new block together, then a device-to-device copy
    gpu->SynchronizeHost(); // queued work on the old block has finished
    GPUPtr newOrigin = tryAllocate(newBytes);
    if (newOrigin != (GPUPtr)NULL) {
        if (usedBytes > 0)
            gpu->MemcpyDeviceToDevice(newOrigin, oldOrigin, usedBytes);
        gpu->SynchronizeHost(); // the copy has finished before the old block and its sub-buffers go
        freeWithSubPointers(oldOrigin);
        origin = newOrigin;
        capacity = newCapacity;
        BEAGLE_GPU_RETURN_IF_LOST();
        return BEAGLE_SUCCESS;
    }
    BEAGLE_GPU_RETURN_IF_LOST(); // a lost instance stages, frees and reports nothing: it keeps the old block

    // Fallback, staged through the host: the old block is freed before the new one is allocated
    gpu->SynchronizeHost();
    void* staging = NULL;
    if (usedBytes > 0) {
        staging = malloc(usedBytes);
        if (staging == NULL)
            return BEAGLE_ERROR_OUT_OF_MEMORY; // the pool is unchanged
        gpu->MemcpyDeviceToHost(staging, oldOrigin, usedBytes);
        gpu->SynchronizeHost();
#ifdef FW_TINYGPU
        if (gpu->GetDeviceLost()) { // a lost instance copies back 0xff, not the pool: keep the old block
            free(staging);
            BEAGLE_GPU_RETURN_IF_LOST();
        }
#endif
    }
    // CUDA and TinyGPU may give the new block the old address, so the old registry key goes first
    freeWithSubPointers(oldOrigin);
    origin = (GPUPtr)NULL;
    int returnCode = BEAGLE_SUCCESS;
    int keptCapacity = newCapacity;
    newOrigin = tryAllocate(newBytes);
    if (newOrigin == (GPUPtr)NULL) { // best effort: the old pool again
#ifdef FW_TINYGPU
        if (!gpu->GetDeviceLost())
            gpu->ReportOutOfMemory(newBytes);
#endif
        returnCode = BEAGLE_ERROR_OUT_OF_MEMORY;
        keptCapacity = capacity;
        newOrigin = tryAllocate(oldBytes);
    }
    if (newOrigin != (GPUPtr)NULL) {
        if (usedBytes > 0)
            gpu->MemcpyHostToDevice(newOrigin, staging, usedBytes);
        origin = newOrigin;
        capacity = keptCapacity;
    } else {
        capacity = 0;
        kPoolLost = true;
    }
    gpu->SynchronizeHost(); // the copy has read the staging buffer
    free(staging);
    BEAGLE_GPU_RETURN_IF_LOST();
    return returnCode;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::ensureDenseMatrixPool() {
    if (dMatricesOrigin != (GPUPtr)NULL)
        return BEAGLE_SUCCESS;
    const size_t ptrIncrement = kIndexOffsetMat * sizeof(Real); // AlignMemOffset(kMatrixSize * kCategoryCount * sizeof(Real))
    int returnCode = growPool(dMatricesOrigin, kMatrixPoolCapacity, ptrIncrement, kMatrixCount, 0);
    if (returnCode != BEAGLE_SUCCESS)
        return returnCode;
    for (int i = 0; i < kMatrixCount; i++) {
        dMatrices[i] = createSubPointer(dMatricesOrigin, ptrIncrement*i, ptrIncrement);
    }
    if (denseMatricesOnDemand())
        gpu->ReportMemory("dense matrices"); // BEAGLE_DEBUG_MEMORY only
    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
bool BeagleGPUImpl<BEAGLE_GPU_GENERIC>::isDenseMatrix(int matrixIndex) const {
    return matrixIndex >= 0 && matrixIndex < kMatrixCount &&
           (!denseMatricesOnDemand() || hDenseWritten[matrixIndex]);
}

BEAGLE_GPU_TEMPLATE
BeagleGPUImpl<BEAGLE_GPU_GENERIC>::~BeagleGPUImpl() {

#ifdef FW_TINYGPU
    // pending scale-factor operations are dropped: nothing can read their results any more
    if (gpu)
        gpu->SetPreOperationHook(NULL, NULL);
    hScaleOps.clear();
#endif

    if (kInitialized) {
        for (int i=0; i < kEigenDecompCount; i++) {
            if (hCategoryRates[i] != NULL) {
                gpu->FreeHostMemory(hCategoryRates[i]);
            }
        }

        // the pools, each after its sub-buffers (dX[0] may be the pool itself or a sub-buffer of it)
        if (dMatricesOrigin != (GPUPtr)NULL) // deferred until a dense write when denseMatricesOnDemand()
            freeWithSubPointers(dMatricesOrigin);
        freeWithSubPointers(dEigenValuesOrigin);
        freeWithSubPointers(dEvecOrigin);
        freeWithSubPointers(dIevcOrigin);
        freeWithSubPointers(dWeightsOrigin);
        freeWithSubPointers(dFrequenciesOrigin);

        if (dRawEvecOrigin != (GPUPtr)NULL) freeWithSubPointers(dRawEvecOrigin);
        if (dRawIevcOrigin != (GPUPtr)NULL) freeWithSubPointers(dRawIevcOrigin);
        if (dEvecTOrigin != (GPUPtr)NULL) freeWithSubPointers(dEvecTOrigin);
        if (dInverseEvecTOrigin != (GPUPtr)NULL) freeWithSubPointers(dInverseEvecTOrigin);
        if (dRawEvec != NULL) { free(dRawEvec); dRawEvec = NULL; }
        if (dRawIevc != NULL) { free(dRawIevc); dRawIevc = NULL; }
        if (dEvecT != NULL) { free(dEvecT); dEvecT = NULL; }
        if (dInverseEvecT != NULL) { free(dInverseEvecT); dInverseEvecT = NULL; }
        if (hStashedEval != NULL) {
            for (int i = 0; i < kEigenDecompCount; i++) {
                if (hStashedEval[i] != NULL) gpu->FreeHostMemory(hStashedEval[i]);
            }
            free(hStashedEval);
            hStashedEval = NULL;
        }
        if (kStashedEvalSize != NULL) { free(kStashedEvalSize); kStashedEvalSize = NULL;}
        if (kStashedEvalHasComplex != NULL) { free(kStashedEvalHasComplex); kStashedEvalHasComplex = NULL;}


        if (kFlags & BEAGLE_FLAG_SCALING_DYNAMIC) {
            if (hRescalingTrigger != NULL) // allocated only on CUDA with scale buffers
                gpu->FreePinnedHostMemory(hRescalingTrigger);
            for (int i = 0; i < kScaleBufferCount; i++) {
                if (dScalingFactorsMaster[i] != 0)
                    gpu->FreeMemory(dScalingFactorsMaster[i]);
            }
            free(dScalingFactorsMaster);
        } else {
            if (dScalingFactorsOrigin != (GPUPtr)NULL) // also made by a growth from 0 scale buffers that then failed
                freeWithSubPointers(dScalingFactorsOrigin);
        }

        if (kPartitionsInitialised) {
            free(hPatternPartitions);
            free(hPatternPartitionsStartPatterns);
            free(hIntegratePartitionsStartBlocks);
            free(hPatternPartitionsStartBlocks);
            free(hIntegratePartitionOffsets);
            if (kPatternsReordered) {
                free(hPatternsNewOrder);
                gpu->FreeMemory(dPatternsNewOrder);
                free(hTipOffsets);
                gpu->FreeMemory(dTipOffsets);
                gpu->FreeMemory(dTipTypes);
                gpu->FreeMemory(dPatternWeightsSort);
                free(dStatesSort);
                if (kCompactBufferCount > 0) {
                    freeWithSubPointers(dStatesSortOrigin);
                }

            }
        }

        if (kUsingMultiGrid || kPartitionsInitialised) {
        #ifdef FW_OPENCL
            gpu->UnmapMemory(dPartialsPtrs, hPartialsPtrs);
        #else
            gpu->FreeHostMemory(hPartialsPtrs);
            // gpu->FreePinnedHostMemory(hPartialsPtrs);
        #endif
            gpu->FreeMemory(dPartialsPtrs);
            // gpu->FreeMemory(dPartitionOffsets);
            free(hPartitionOffsets);
            free(hGridOpIndices);
        }

        if (dPartialsOrigin != (GPUPtr)NULL) // 0 after a growth lost it
            freeWithSubPointers(dPartialsOrigin);

        if (kCompactBufferCount > 0)
            freeWithSubPointers(dStatesOrigin);

        gpu->FreeMemory(dIntegrationTmp);
        gpu->FreeMemory(dPartialsTmp);
        gpu->FreeMemory(dSumLogLikelihood);

        if (dOutFirstDeriv != (GPUPtr)NULL) // also allocated by calculateEdgeDerivative(s)
            gpu->FreeMemory(dOutFirstDeriv);

        if (kDerivBuffersInitialised) {
            gpu->FreeMemory(dSumFirstDeriv);
            gpu->FreeMemory(dFirstDerivTmp);
            gpu->FreeMemory(dSumSecondDeriv);
            gpu->FreeMemory(dSecondDerivTmp);
            gpu->FreeMemory(dOutSecondDeriv);
        }

        if (kMultipleDerivativesLength > 0) {
            gpu->FreeMemory(dMultipleDerivatives);
            gpu->FreeMemory(dMultipleDerivativeSum);
        }

        for (GPUPtr buffer : {dAdjointSiteLogLk, dAdjointQueue, dAdjointLowRankScratch, dAdjointEvecT, dAdjointIevc,
                              dAdjointEval, dAdjointDistances, dAdjointGradient})
            if (buffer) gpu->FreeMemory(buffer);
        if (hAdjointQueue) gpu->FreeHostMemory(hAdjointQueue);
        gpu->FreeMemory(dPatternWeights);

        gpu->FreeMemory(dDistanceQueue);

        gpu->FreeMemory(dPtrQueue);
#ifdef FW_TINYGPU
        gpu->FreeMemory(dZeroWord);
        if (dScaleOpQueue)
            gpu->FreeMemory(dScaleOpQueue);
        if (hScaleOpQueue)
            gpu->FreeHostMemory(hScaleOpQueue);
#endif

        gpu->FreeMemory(dDerivativeQueue);

        gpu->FreeMemory(dMaxScalingFactors);
        gpu->FreeMemory(dIndexMaxScalingFactors);

        if (kFlags & BEAGLE_FLAG_SCALING_AUTO) {
            gpu->FreeMemory(dAccumulatedScalingFactors);
        }

        free(dEigenValues);
        free(dEvec);
        free(dIevc);

        free(hCategoryRates);

        free(dWeights);
        free(dFrequencies);

        free(dScalingFactors);

        free(dStates);

        free(dPartials);
        free(dMatrices);

        free(dCompactBuffers);
        free(dTipPartialsBuffers);

        free(hStreamIndices);

        free(hPartialsOffsets);
        free(hStatesOffsets);

        if (dBastaMemory != (GPUPtr)NULL) // the BASTA buffers exist only after allocateBastaBuffers
            gpu->FreeMemory(dBastaMemory);
        if (dBastaLogL != (GPUPtr)NULL)
            gpu->FreeMemory(dBastaLogL);
        if (dBastaDistance != (GPUPtr)NULL)
            gpu->FreeMemory(dBastaDistance);
        if (dBastaOperationQueue != (GPUPtr)NULL)
            gpu->FreeMemory(dBastaOperationQueue);
        if (dCoalescentBuffers != (GPUPtr)NULL)
            gpu->FreeMemory(dCoalescentBuffers);
        if (dBastaSizeRows_v5 != (GPUPtr)NULL) // the _v5 rows exist only after a _v5 call
            gpu->FreeMemory(dBastaSizeRows_v5);
        if (dBastaIntegralRows_v5 != (GPUPtr)NULL)
            gpu->FreeMemory(dBastaIntegralRows_v5);

        // the gradient's buffers, from allocateBastaGradBuffers and the gradient calls
        if (dEdgeLengthsGrad != (GPUPtr)NULL) gpu->FreeMemory(dEdgeLengthsGrad);
        if (dAdjointPopSizeGrad != (GPUPtr)NULL) gpu->FreeMemory(dAdjointPopSizeGrad);
        if (dHazardAdjoints != (GPUPtr)NULL) gpu->FreeMemory(dHazardAdjoints);
        if (dTransformedAdjoints != (GPUPtr)NULL) gpu->FreeMemory(dTransformedAdjoints);
        if (dAdjointIntervalNumbers != (GPUPtr)NULL) gpu->FreeMemory(dAdjointIntervalNumbers);
        if (dAdjointIntervalStarts != (GPUPtr)NULL) gpu->FreeMemory(dAdjointIntervalStarts);
        if (dAdjointMatTransIndices != (GPUPtr)NULL) gpu->FreeMemory(dAdjointMatTransIndices);
        if (dAdjointCoalOps != (GPUPtr)NULL) gpu->FreeMemory(dAdjointCoalOps);
        if (dLoewnerEigenValues != (GPUPtr)NULL) gpu->FreeMemory(dLoewnerEigenValues);
        if (dLoewnerBranchLengths != (GPUPtr)NULL) gpu->FreeMemory(dLoewnerBranchLengths);
        if (dLoewnerBlockStarts != (GPUPtr)NULL) gpu->FreeMemory(dLoewnerBlockStarts);
        if (dLoewnerBlockDims != (GPUPtr)NULL) gpu->FreeMemory(dLoewnerBlockDims);
        if (dLoewnerOutRateGrad != (GPUPtr)NULL) gpu->FreeMemory(dLoewnerOutRateGrad);
        if (hEdgeLengthsGrad != NULL) gpu->FreeHostMemory(hEdgeLengthsGrad);
        if (hGradZeros != NULL) gpu->FreeHostMemory(hGradZeros);
        if (hTransformedAdjointsHost != NULL) gpu->FreeHostMemory(hTransformedAdjointsHost);
        if (hAdjointIntervalNumbers != NULL) gpu->FreeHostMemory(hAdjointIntervalNumbers);
        if (hAdjointIntervalStarts != NULL) gpu->FreeHostMemory(hAdjointIntervalStarts);
        if (hAdjointMatTransIndices != NULL) gpu->FreeHostMemory(hAdjointMatTransIndices);
        if (hAdjointCoalOps != NULL) gpu->FreeHostMemory(hAdjointCoalOps);
        if (hLoewnerEigenValues != NULL) gpu->FreeHostMemory(hLoewnerEigenValues);
        if (hLoewnerBranchLengths != NULL) gpu->FreeHostMemory(hLoewnerBranchLengths);
        if (hLoewnerBlockStarts != NULL) gpu->FreeHostMemory(hLoewnerBlockStarts);
        if (hLoewnerBlockDims != NULL) gpu->FreeHostMemory(hLoewnerBlockDims);

        if (dScratchYBar != (GPUPtr)NULL) gpu->FreeMemory(dScratchYBar);
        if (dScratchX != (GPUPtr)NULL) gpu->FreeMemory(dScratchX);
        if (dCoalRightYBar != (GPUPtr)NULL) gpu->FreeMemory(dCoalRightYBar);
        if (dCoalRightX != (GPUPtr)NULL) gpu->FreeMemory(dCoalRightX);

        if (dPartialsTilde != (GPUPtr)NULL) gpu->FreeMemory(dPartialsTilde);
        if (dGEigen != (GPUPtr)NULL) gpu->FreeMemory(dGEigen);
        if (dBranchKb != (GPUPtr)NULL) gpu->FreeMemory(dBranchKb);
        if (dBranchKTop != (GPUPtr)NULL) gpu->FreeMemory(dBranchKTop);
        if (dBranchTopBuf != (GPUPtr)NULL) gpu->FreeMemory(dBranchTopBuf);
        if (dBranchBotBuf != (GPUPtr)NULL) gpu->FreeMemory(dBranchBotBuf);
        if (dBranchOpFirst != (GPUPtr)NULL) gpu->FreeMemory(dBranchOpFirst);
        if (dBranchTimeStart != (GPUPtr)NULL) gpu->FreeMemory(dBranchTimeStart);
        if (dBranchT != (GPUPtr)NULL) gpu->FreeMemory(dBranchT);
        if (dCoalDestBufs != (GPUPtr)NULL) gpu->FreeMemory(dCoalDestBufs);
        if (dCoalLeftAccBufs != (GPUPtr)NULL) gpu->FreeMemory(dCoalLeftAccBufs);
        if (dCoalRightAccBufs != (GPUPtr)NULL) gpu->FreeMemory(dCoalRightAccBufs);
        if (dCoalIntervals != (GPUPtr)NULL) gpu->FreeMemory(dCoalIntervals);
        if (dOpInBufOff != (GPUPtr)NULL) gpu->FreeMemory(dOpInBufOff);
        if (dOpKIn != (GPUPtr)NULL) gpu->FreeMemory(dOpKIn);
        if (dOpKAcc != (GPUPtr)NULL) gpu->FreeMemory(dOpKAcc);
        if (dOpHasAcc != (GPUPtr)NULL) gpu->FreeMemory(dOpHasAcc);
        if (dOpReduceTable != (GPUPtr)NULL) gpu->FreeMemory(dOpReduceTable);
        if (dIntervalOpStartCSR != (GPUPtr)NULL) gpu->FreeMemory(dIntervalOpStartCSR);
        if (dIntervalOpListCSR != (GPUPtr)NULL) gpu->FreeMemory(dIntervalOpListCSR);
        if (dHazardEigenPerOp != (GPUPtr)NULL) gpu->FreeMemory(dHazardEigenPerOp);
        if (dSlabBlockBranchIdx != (GPUPtr)NULL) gpu->FreeMemory(dSlabBlockBranchIdx);
        if (dSlabBlockChunkStart != (GPUPtr)NULL) gpu->FreeMemory(dSlabBlockChunkStart);
        if (dSlabBlockChunkLen != (GPUPtr)NULL) gpu->FreeMemory(dSlabBlockChunkLen);
        if (dSlabBlockChunkIdx != (GPUPtr)NULL) gpu->FreeMemory(dSlabBlockChunkIdx);
        if (dBranchFirstBlock != (GPUPtr)NULL) gpu->FreeMemory(dBranchFirstBlock);
        if (dBranchSlabList != (GPUPtr)NULL) gpu->FreeMemory(dBranchSlabList);
        if (dSlabCarryOut != (GPUPtr)NULL) gpu->FreeMemory(dSlabCarryOut);
        if (dSlabCarryPrefix != (GPUPtr)NULL) gpu->FreeMemory(dSlabCarryPrefix);
        if (dSlabAlpha != (GPUPtr)NULL) gpu->FreeMemory(dSlabAlpha);
        if (dSlabAStash != (GPUPtr)NULL) gpu->FreeMemory(dSlabAStash);
        if (dSlabYBottomEigen != (GPUPtr)NULL) gpu->FreeMemory(dSlabYBottomEigen);
        if (dIntervalBranchLengths != (GPUPtr)NULL) gpu->FreeMemory(dIntervalBranchLengths);
        if (dLoewnerExp != (GPUPtr)NULL) gpu->FreeMemory(dLoewnerExp);
        if (dForwardBufList != (GPUPtr)NULL) gpu->FreeMemory(dForwardBufList);
        if (hBranchKb != NULL) gpu->FreeHostMemory(hBranchKb);
        if (hBranchKTop != NULL) gpu->FreeHostMemory(hBranchKTop);
        if (hBranchTopBuf != NULL) gpu->FreeHostMemory(hBranchTopBuf);
        if (hBranchBotBuf != NULL) gpu->FreeHostMemory(hBranchBotBuf);
        if (hBranchOpFirst != NULL) gpu->FreeHostMemory(hBranchOpFirst);
        if (hBranchTimeStart != NULL) gpu->FreeHostMemory(hBranchTimeStart);
        if (hBranchT != NULL) gpu->FreeHostMemory(hBranchT);
        if (hCoalDestBufs != NULL) gpu->FreeHostMemory(hCoalDestBufs);
        if (hCoalLeftAccBufs != NULL) gpu->FreeHostMemory(hCoalLeftAccBufs);
        if (hCoalRightAccBufs != NULL) gpu->FreeHostMemory(hCoalRightAccBufs);
        if (hCoalIntervals != NULL) gpu->FreeHostMemory(hCoalIntervals);
        if (hBranchSlabList != NULL) gpu->FreeHostMemory(hBranchSlabList);
        if (hBranchSlabStart != NULL) gpu->FreeHostMemory(hBranchSlabStart);
        if (hCoalSlabStart != NULL) gpu->FreeHostMemory(hCoalSlabStart);
        if (hOpInBufOff != NULL) gpu->FreeHostMemory(hOpInBufOff);
        if (hIntervalBranchLengths != NULL) gpu->FreeHostMemory(hIntervalBranchLengths);
        if (hOpKIn != NULL) gpu->FreeHostMemory(hOpKIn);
        if (hOpKAcc != NULL) gpu->FreeHostMemory(hOpKAcc);
        if (hOpHasAcc != NULL) gpu->FreeHostMemory(hOpHasAcc);
        if (hOpReduceTable != NULL) gpu->FreeHostMemory(hOpReduceTable);
        if (hIntervalOpStartCSR != NULL) gpu->FreeHostMemory(hIntervalOpStartCSR);
        if (hIntervalOpListCSR != NULL) gpu->FreeHostMemory(hIntervalOpListCSR);
        if (hSlabBlockBranchIdx != NULL) gpu->FreeHostMemory(hSlabBlockBranchIdx);
        if (hSlabBlockChunkStart != NULL) gpu->FreeHostMemory(hSlabBlockChunkStart);
        if (hSlabBlockChunkLen != NULL) gpu->FreeHostMemory(hSlabBlockChunkLen);
        if (hSlabBlockChunkIdx != NULL) gpu->FreeHostMemory(hSlabBlockChunkIdx);
        if (hSlabBlockStart != NULL) gpu->FreeHostMemory(hSlabBlockStart);
        if (hBranchFirstBlock != NULL) gpu->FreeHostMemory(hBranchFirstBlock);
        if (hForwardBufList != NULL) gpu->FreeHostMemory(hForwardBufList);

        gpu->FreeHostMemory(hPtrQueue);

        gpu->FreeHostMemory(hDerivativeQueue);

        gpu->FreeHostMemory(hPatternWeightsCache);

        gpu->FreeHostMemory(hDistanceQueue);

        gpu->FreeHostMemory(hWeightsCache);
        gpu->FreeHostMemory(hFrequenciesCache);
        gpu->FreeHostMemory(hPartialsCache);
        gpu->FreeHostMemory(hStatesCache);

        gpu->FreeHostMemory(hLogLikelihoodsCache);
        gpu->FreeHostMemory(hMatrixCache);

        gpu->FreeHostMemory(hBastaOperationQueue);
        gpu->FreeHostMemory(hBastaLogL);

#ifdef FW_OPENCL // OpenCL's AllocatePinnedHostMemory returns a cl_mem, not host memory: these come from MallocHost there
        if (hBastaDistance != NULL) gpu->FreeHostMemory(hBastaDistance);
        if (hBastazeroes != NULL) gpu->FreeHostMemory(hBastazeroes);
#else
        if (hBastaDistance != NULL) gpu->FreePinnedHostMemory(hBastaDistance);
        if (hBastazeroes != NULL) gpu->FreePinnedHostMemory(hBastazeroes);
#endif

        if (hPopSizeGradHost != NULL) gpu->FreeHostMemory(hPopSizeGradHost);
    }

    if (gpu != NULL) {
        if (kAdjointGraphExec != NULL) {
            gpu->DestroyGraph(kAdjointGraphExec);
            kAdjointGraphExec = NULL;
            kAdjointGraphValid = false;
        }
        if (kForwardGraphExec != NULL) {
            gpu->DestroyGraph(kForwardGraphExec);
            kForwardGraphExec = NULL;
            kForwardGraphValid = false;
        }
        if (kForwardSlabGraphExec != NULL) {
            gpu->DestroyGraph(kForwardSlabGraphExec);
            kForwardSlabGraphExec = NULL;
            kForwardSlabGraphValid = false;
        }
    }

    if (kernels)
        delete kernels;
    if (gpu)
        delete gpu;

}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::createInstance(int tipCount,
                                  int partialsBufferCount,
                                  int compactBufferCount,
                                  int stateCount,
                                  int patternCount,
                                  int eigenDecompositionCount,
                                  int matrixCount,
                                  int categoryCount,
                                  int scaleBufferCount,
                                  int globalResourceNumber,
                                  int pluginResourceNumber,
                                  long long preferenceFlags,
                                  long long requirementFlags) {

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::createInstance\n");
#endif

    kInitialized = 0;

    kTipCount = tipCount;
    kPartialsBufferCount = partialsBufferCount;
    kCompactBufferCount = compactBufferCount;
    kStateCount = stateCount;
    kPatternCount = patternCount;
    kEigenDecompCount = eigenDecompositionCount;
    hWeightsSet.assign(kEigenDecompCount, 0);
    kMatrixCount = matrixCount;
    kCategoryCount = categoryCount;
    kScaleBufferCount = scaleBufferCount;

    kExtraMatrixCount = 0;

    kPartitionCount = 1;
    kMaxPartitionCount = kPartitionCount;
    kPartitionsInitialised = false;
    kPatternsReordered = false;

    resourceNumber = globalResourceNumber;

    kTipPartialsBufferCount = kTipCount - kCompactBufferCount;
    kBufferCount = kPartialsBufferCount + kCompactBufferCount;

    kInternalPartialsBufferCount = kBufferCount - kTipCount;

    if (kStateCount <= 4) {
        kPaddedStateCount = 4;
    } else if (kStateCount <= 16) {
        kPaddedStateCount = 16;
    } else if (kStateCount <= 32) {
        kPaddedStateCount = 32;
    } else if (kStateCount <= 48) {
        kPaddedStateCount = 48;
    } else if (kStateCount <= 64) {
        kPaddedStateCount = 64;
    } else if (kStateCount <= 80) {
        kPaddedStateCount = 80;
    } else if (kStateCount <= 128) {
        kPaddedStateCount = 128;
    } else if (kStateCount <= 192) {
        kPaddedStateCount = 192;
    } else if (kStateCount <= 256) {
        kPaddedStateCount = 256;
    } else {
        kPaddedStateCount = kStateCount + kStateCount % 16;
    }

    gpu = new GPUInterface();

    gpu->Initialize();

    int numDevices = 0;
    numDevices = gpu->GetDeviceCount();
    if (numDevices == 0) {
        fprintf(stderr, "Error: No GPU devices\n");
        return BEAGLE_ERROR_NO_RESOURCE;
    }
    if (pluginResourceNumber > numDevices) {
        fprintf(stderr,"Error: Trying to initialize device # %d (which does not exist)\n",resourceNumber);
        return BEAGLE_ERROR_NO_RESOURCE;
    }

    int paddedPatterns = 0;
    // Make sure that kPaddedPatternCount + paddedPatterns is multiple of 4 for DNA model
    if (kPaddedStateCount == 4 && kPatternCount % 4 != 0)
        paddedPatterns = 4 - kPatternCount % 4;
    // TODO Should do something similar for 4 < kStateCount <= 8 as well

    bool CPUImpl = false;

#ifdef BEAGLE_DEBUG_OPENCL_CORES
    gpu->CreateDevice(pluginResourceNumber);
#endif

    kDeviceType = gpu->GetDeviceTypeFlag(pluginResourceNumber);
    kDeviceCode = gpu->GetDeviceImplementationCode(pluginResourceNumber);

#ifdef FW_OPENCL

    // TODO: Apple OpenCL on CPU for state count > 128
    if (kDeviceCode == BEAGLE_OPENCL_DEVICE_APPLE_CPU && kPaddedStateCount > 128) {
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    }

    // TODO: AMD GPU implementation for high state and category counts
    if ((kDeviceCode == BEAGLE_OPENCL_DEVICE_APPLE_AMD_GPU ||
        kDeviceCode == BEAGLE_OPENCL_DEVICE_AMD_GPU) &&
        ((kPaddedStateCount > 64 && kCategoryCount > 2) ||
          (kPaddedStateCount == 192 && kCategoryCount > 1))) {
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    }

    if (kDeviceCode == BEAGLE_OPENCL_DEVICE_INTEL_CPU ||
        kDeviceCode == BEAGLE_OPENCL_DEVICE_INTEL_MIC ||
        kDeviceCode == BEAGLE_OPENCL_DEVICE_AMD_CPU ||
        kDeviceCode == BEAGLE_OPENCL_DEVICE_APPLE_CPU) {

        CPUImpl = true;

        int patternBlockSize = 0;
        int id = (kFlags & BEAGLE_FLAG_PRECISION_DOUBLE ?
                  kPaddedStateCount : (-1 * kPaddedStateCount));

        switch(id) {
            case   -4: patternBlockSize = PATTERN_BLOCK_SIZE_DP_4_CPU; break;
            case  -16: patternBlockSize = PATTERN_BLOCK_SIZE_DP_16;    break;
            case  -32: patternBlockSize = PATTERN_BLOCK_SIZE_DP_32;    break;
            case  -48: patternBlockSize = PATTERN_BLOCK_SIZE_DP_48;    break;
            case  -64: patternBlockSize = PATTERN_BLOCK_SIZE_DP_64;    break;
            case  -80: patternBlockSize = PATTERN_BLOCK_SIZE_DP_80;    break;
            case -128: patternBlockSize = PATTERN_BLOCK_SIZE_DP_128;   break;
            case -192: patternBlockSize = PATTERN_BLOCK_SIZE_DP_192;   break;
            case    4: patternBlockSize = PATTERN_BLOCK_SIZE_SP_4_CPU; break;
            case   16: patternBlockSize = PATTERN_BLOCK_SIZE_SP_16;    break;
            case   32: patternBlockSize = PATTERN_BLOCK_SIZE_SP_32;    break;
            case   48: patternBlockSize = PATTERN_BLOCK_SIZE_SP_48;    break;
            case   64: patternBlockSize = PATTERN_BLOCK_SIZE_SP_64;    break;
            case   80: patternBlockSize = PATTERN_BLOCK_SIZE_SP_80;    break;
            case  128: patternBlockSize = PATTERN_BLOCK_SIZE_SP_128;   break;
            case  192: patternBlockSize = PATTERN_BLOCK_SIZE_SP_192;   break;
        }

        // pad patterns for CPU/MIC implementation
        if (patternBlockSize != 0 && kPatternCount % patternBlockSize) {
            paddedPatterns = patternBlockSize - (kPatternCount % patternBlockSize);
        }
    }
#endif

    kPaddedPatternCount = kPatternCount + paddedPatterns;

    kResultPaddedPatterns = 0;

    if (!CPUImpl) {
        int patternBlockSizeFour = (kFlags & BEAGLE_FLAG_PRECISION_DOUBLE ? PATTERN_BLOCK_SIZE_DP_4 : PATTERN_BLOCK_SIZE_SP_4);
        if (kPaddedStateCount == 4 && kPaddedPatternCount % patternBlockSizeFour != 0)
            kResultPaddedPatterns = patternBlockSizeFour - kPaddedPatternCount % patternBlockSizeFour;
    }

#ifdef BEAGLE_DEBUG_VALUES
    printf("kPatternCount %d, paddedPatterns %d, kResultPaddedPatterns %d, kPaddedPatternCount %d\n", kPatternCount, paddedPatterns, kResultPaddedPatterns, kPaddedPatternCount);
#endif

    kScaleBufferSize = kPaddedPatternCount;

    kFlags = 0;

    if (preferenceFlags & BEAGLE_FLAG_SCALING_AUTO || requirementFlags & BEAGLE_FLAG_SCALING_AUTO) {
        kFlags |= BEAGLE_FLAG_SCALING_AUTO;
        kFlags |= BEAGLE_FLAG_SCALERS_LOG;
        kScaleBufferCount = kInternalPartialsBufferCount;
        kScaleBufferSize *= kCategoryCount;
    } else if (preferenceFlags & BEAGLE_FLAG_SCALING_ALWAYS || requirementFlags & BEAGLE_FLAG_SCALING_ALWAYS) {
        kFlags |= BEAGLE_FLAG_SCALING_ALWAYS;
        kFlags |= BEAGLE_FLAG_SCALERS_LOG;
        kScaleBufferCount = kInternalPartialsBufferCount + 1; // +1 for temp buffer used by edgelikelihood
    } else if (preferenceFlags & BEAGLE_FLAG_SCALING_DYNAMIC || requirementFlags & BEAGLE_FLAG_SCALING_DYNAMIC) {
        kFlags |= BEAGLE_FLAG_SCALING_DYNAMIC;
        kFlags |= BEAGLE_FLAG_SCALERS_RAW;
    } else if (preferenceFlags & BEAGLE_FLAG_SCALERS_LOG || requirementFlags & BEAGLE_FLAG_SCALERS_LOG) {
        kFlags |= BEAGLE_FLAG_SCALING_MANUAL;
        kFlags |= BEAGLE_FLAG_SCALERS_LOG;
    } else {
        kFlags |= BEAGLE_FLAG_SCALING_MANUAL;
        kFlags |= BEAGLE_FLAG_SCALERS_RAW;
        kFlags |= BEAGLE_FLAG_PREORDER_SCALE_READ;
    }

    if (preferenceFlags & BEAGLE_FLAG_EIGEN_COMPLEX || requirementFlags & BEAGLE_FLAG_EIGEN_COMPLEX) {
        kFlags |= BEAGLE_FLAG_EIGEN_COMPLEX;
    } else {
        kFlags |= BEAGLE_FLAG_EIGEN_REAL;
    }

    // kFlags is rebuilt from scratch above (kFlags = 0) and only specific bits are copied
    // over from preferenceFlags/requirementFlags; BEAGLE_FLAG_SPECTRAL_REPRESENTATION must be
    // copied too, since BeagleGPUSpectralImpl and the checks just below key off this bit in
    // kFlags (not off the caller-supplied flags directly).
    if (preferenceFlags & BEAGLE_FLAG_SPECTRAL_REPRESENTATION || requirementFlags & BEAGLE_FLAG_SPECTRAL_REPRESENTATION) {
        kFlags |= BEAGLE_FLAG_SPECTRAL_REPRESENTATION;
    }

    if (requirementFlags & BEAGLE_FLAG_INVEVEC_TRANSPOSED || preferenceFlags & BEAGLE_FLAG_INVEVEC_TRANSPOSED)
        kFlags |= BEAGLE_FLAG_INVEVEC_TRANSPOSED;
    else
        kFlags |= BEAGLE_FLAG_INVEVEC_STANDARD;

    if (kDeviceCode == BEAGLE_OPENCL_DEVICE_APPLE_CPU)
        kFlags |= BEAGLE_FLAG_PARALLELOPS_STREAMS;
    else if (requirementFlags & BEAGLE_FLAG_PARALLELOPS_STREAMS || preferenceFlags & BEAGLE_FLAG_PARALLELOPS_STREAMS)
        kFlags |= BEAGLE_FLAG_PARALLELOPS_STREAMS;
    else if (requirementFlags & BEAGLE_FLAG_PARALLELOPS_GRID || preferenceFlags & BEAGLE_FLAG_PARALLELOPS_GRID)
        kFlags |= BEAGLE_FLAG_PARALLELOPS_GRID;

    if (preferenceFlags & BEAGLE_FLAG_COMPUTATION_ASYNCH || requirementFlags & BEAGLE_FLAG_COMPUTATION_ASYNCH) {
        kFlags |= BEAGLE_FLAG_COMPUTATION_ASYNCH;
    } else {
        kFlags |= BEAGLE_FLAG_COMPUTATION_SYNCH;
    }

    if (preferenceFlags & BEAGLE_FLAG_PREORDER_TRANSPOSE_AUTO || requirementFlags & BEAGLE_FLAG_PREORDER_TRANSPOSE_AUTO) {
        kFlags |= BEAGLE_FLAG_PREORDER_TRANSPOSE_AUTO;
    } else {
        kFlags |= BEAGLE_FLAG_PREORDER_TRANSPOSE_MANUAL;
    }

    Real r = 0;
    modifyFlagsForPrecision(&kFlags, r);

    kSumSitesBlockSize = (kFlags & BEAGLE_FLAG_PRECISION_DOUBLE ? SUM_SITES_BLOCK_SIZE_DP : SUM_SITES_BLOCK_SIZE_SP);
    kSumSitesBlockCount = kPatternCount / kSumSitesBlockSize;
    if (kPatternCount % kSumSitesBlockSize != 0)
        kSumSitesBlockCount += 1;

    kPartialsSize = kPaddedPatternCount * kPaddedStateCount * kCategoryCount;
    kMatrixSize = kPaddedStateCount * kPaddedStateCount;

    // Spectral kernels (kernelsSpectralIfDef*.cu, for CUDA and OpenCL) always read, per
    // eigenstate, the real part, the imaginary part and the position in a conjugate pair
    // (eigenValues[2 * PADDED_STATE_COUNT + state], see BeagleGPUSpectralImpl::setEigenDecomposition)
    // regardless of BEAGLE_FLAG_EIGEN_COMPLEX, so the device buffer must be sized for all three
    // whenever spectral representation is in use.
    if (kFlags & BEAGLE_FLAG_SPECTRAL_REPRESENTATION)
        kEigenValuesSize = 3 * kPaddedStateCount;
    else if (kFlags & BEAGLE_FLAG_EIGEN_COMPLEX)
        kEigenValuesSize = 2 * kPaddedStateCount;
    else
        kEigenValuesSize = kPaddedStateCount;

    kLastCompactBufferIndex = -1;
    kLastTipPartialsBufferIndex = -1;

#ifdef FW_OPENCL
    // before anything is allocated: a failed creation is deleted without the destructor freeing anything
    if (kScaleBufferCount > 0 && (kFlags & BEAGLE_FLAG_SCALING_DYNAMIC)) {
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    }
#endif

    // TODO: recompiling kernels for every instance, probably not ideal
    gpu->SetDevice(pluginResourceNumber, kPaddedStateCount, kCategoryCount,
                   kPaddedPatternCount, kPatternCount, kTipCount, kFlags | kDeviceFlags);

#ifdef FW_OPENCL
    kFlags |= gpu->GetDeviceTypeFlag(pluginResourceNumber);
#endif

    int ptrQueueLength = kMatrixCount * kCategoryCount * 3 * 3; // first '3' for derivatives, last '3' is for 3 ops for uTMWMM
    if (kInternalPartialsBufferCount > ptrQueueLength)
        ptrQueueLength = kInternalPartialsBufferCount;

    unsigned int neededMemory = sizeof(Real) * (kMatrixSize * kEigenDecompCount + // dEvec
                                             kMatrixSize * kEigenDecompCount + // dIevc
                                             kEigenValuesSize * kEigenDecompCount + // dEigenValues
                                             kCategoryCount * kPartialsBufferCount + // dWeights
                                             kPaddedStateCount * kPartialsBufferCount + // dFrequencies
                                             kPaddedPatternCount + // dIntegrationTmp
                                             kPaddedPatternCount + // dOutFirstDeriv
                                             kPaddedPatternCount + // dOutSecondDeriv
                                             kPartialsSize + // dPartialsTmp
                                             kPartialsSize + // dFirstDerivTmp
                                             kPartialsSize + // dSecondDerivTmp
                                             kScaleBufferCount * kPaddedPatternCount + // dScalingFactors
                                             kPartialsBufferCount * kPartialsSize + // dTipPartialsBuffers + dPartials
                                             kMatrixCount * kMatrixSize * kCategoryCount + // dMatrices
                                             kMatrixCount * kCategoryCount * 2) + // dDistanceQueue
    sizeof(int) * kCompactBufferCount * kPaddedPatternCount + // dCompactBuffers
    sizeof(GPUPtr) * ptrQueueLength;  // dPtrQueue

    #ifdef CUDA
        size_t availableMem = gpu->GetAvailableMemory();
    #ifdef BEAGLE_DEBUG_VALUES
        fprintf(stderr, "     needed memory: %f MB\n", neededMemory/1000.0/1000);
        fprintf(stderr, "  available memory: %f MB\n", availableMem/1000.0/1000);
    #endif
        // TODO: fix memory check on CUDA and implement for OpenCL
        // if (availableMem < neededMemory)
        //     return BEAGLE_ERROR_OUT_OF_MEMORY;
    #endif

    kernels = new KernelLauncher(gpu);

    // the matrix pool before the host caches: a failed creation frees only dMatrices (the destructor frees kernels and gpu)
    dMatrices = (GPUPtr*) calloc(sizeof(GPUPtr), kMatrixCount);

    size_t ptrIncrement = gpu->AlignMemOffset(kMatrixSize * kCategoryCount * sizeof(Real));
    kIndexOffsetMat = ptrIncrement/sizeof(Real);
    if (denseMatricesOnDemand()) {
        hDenseWritten.assign(kMatrixCount, false); // no pool until the first dense write
    } else {
        int poolCode = ensureDenseMatrixPool();
        if (poolCode != BEAGLE_SUCCESS) {
            free(dMatrices);
            dMatrices = NULL;
            return poolCode;
        }
    }

    // TODO: only allocate if necessary on the fly
    hWeightsCache = (Real*) gpu->CallocHost(kCategoryCount, sizeof(Real));
    hFrequenciesCache = (Real*) gpu->CallocHost(kPaddedStateCount, sizeof(Real));
    hPartialsCache = (Real*) gpu->CallocHost(kPartialsSize, sizeof(Real));
    hStatesCache = (int*) gpu->CallocHost(kPaddedPatternCount, sizeof(int));

    int hMatrixCacheSize = kMatrixSize * kCategoryCount * BEAGLE_CACHED_MATRICES_COUNT;
    if ((2 * kMatrixSize + kEigenValuesSize) > hMatrixCacheSize)
        hMatrixCacheSize = 2 * kMatrixSize + kEigenValuesSize;

    hLogLikelihoodsCache = (Real*) gpu->MallocHost(kPatternCount * sizeof(Real));
    hMatrixCache = (Real*) gpu->CallocHost(hMatrixCacheSize, sizeof(Real));

    dEvec = (GPUPtr*) calloc(sizeof(GPUPtr),kEigenDecompCount);
    dIevc = (GPUPtr*) calloc(sizeof(GPUPtr),kEigenDecompCount);
    dEigenValues = (GPUPtr*) calloc(sizeof(GPUPtr),kEigenDecompCount);
    dWeights = (GPUPtr*) calloc(sizeof(GPUPtr),kEigenDecompCount);
    dFrequencies = (GPUPtr*) calloc(sizeof(GPUPtr),kEigenDecompCount);

    if (kScaleBufferCount > 0) {
        if (kFlags & BEAGLE_FLAG_SCALING_AUTO) {
            dScalingFactors = (GPUPtr*) malloc(sizeof(GPUPtr) * kScaleBufferCount);
            ptrIncrement = gpu->AlignMemOffset(kScaleBufferSize * sizeof(signed char)); // TODO: char won't work for double-precision
            kScaleBufferStride = ptrIncrement / sizeof(signed char);
            dScalingFactorsOrigin =  gpu->AllocateMemory(ptrIncrement * kScaleBufferCount);
            kScalePoolCapacity = kScaleBufferCount;
            for (int i=0; i < kScaleBufferCount; i++)
                dScalingFactors[i] = createSubPointer(dScalingFactorsOrigin, ptrIncrement*i, ptrIncrement);
            hActiveScalingFactors.assign(kScaleBufferCount, false); // no operation has written factors yet
        } else if (kFlags & BEAGLE_FLAG_SCALING_DYNAMIC) {
#ifdef CUDA
            dScalingFactors = (GPUPtr*) calloc(sizeof(GPUPtr), kScaleBufferCount);
            dScalingFactorsMaster = (GPUPtr*) calloc(sizeof(GPUPtr), kScaleBufferCount);
            hRescalingTrigger = (int*) gpu->AllocatePinnedHostMemory(sizeof(int), false, true);
            dRescalingTrigger = gpu->GetDeviceHostPointer((void*) hRescalingTrigger);
#else
            return BEAGLE_ERROR_NO_IMPLEMENTATION;
#endif
        } else {
            // allocating extra buffer for zeroes to use with partitioned problems and mixed scaling on/off
            dScalingFactors = (GPUPtr*) malloc(sizeof(GPUPtr) * (kScaleBufferCount + 1));
            ptrIncrement = gpu->AlignMemOffset(kScaleBufferSize * sizeof(Real));
            kScaleBufferSize = ptrIncrement / sizeof(Real);
            kScaleBufferStride = kScaleBufferSize;
            dScalingFactorsOrigin = gpu->AllocateMemory(ptrIncrement * (kScaleBufferCount + 1));
            kScalePoolCapacity = kScaleBufferCount + 1;
            for (int i=0; i < (kScaleBufferCount + 1); i++) {
                dScalingFactors[i] = createSubPointer(dScalingFactorsOrigin, ptrIncrement*i, ptrIncrement);
            }
            Real* zeroes = (Real*) gpu->CallocHost(sizeof(Real), kPaddedPatternCount);
            // Fill with zeroes
            gpu->MemcpyHostToDevice(dScalingFactors[kScaleBufferCount], zeroes,
                                    sizeof(Real) * kPaddedPatternCount);
            gpu->FreeHostMemory(zeroes);
        }
    }

    ptrIncrement = gpu->AlignMemOffset(kMatrixSize * sizeof(Real));
    kEvecOffset  = ptrIncrement/sizeof(Real);
    dEvecOrigin = gpu->AllocateMemory(kEigenDecompCount * ptrIncrement);
    dIevcOrigin = gpu->AllocateMemory(kEigenDecompCount * ptrIncrement);
    for(int i=0; i<kEigenDecompCount; i++) {
        dEvec[i] = createSubPointer(dEvecOrigin, ptrIncrement*i, ptrIncrement);
        dIevc[i] = createSubPointer(dIevcOrigin, ptrIncrement*i, ptrIncrement);
    }
    // BASTA's dRawEvec, dRawIevc, dEvecT and dInverseEvecT come later, from ensureBastaEigenBuffers

    hStashedEval = (double**) calloc(sizeof(double*), kEigenDecompCount);
    kStashedEvalSize = (int*) calloc(sizeof(int), kEigenDecompCount);
    kStashedEvalHasComplex = (bool*) calloc(sizeof(bool), kEigenDecompCount);

    ptrIncrement = gpu->AlignMemOffset(kEigenValuesSize * sizeof(Real));
    kEvalOffset  = ptrIncrement/sizeof(Real);
    dEigenValuesOrigin = gpu->AllocateMemory(kEigenDecompCount * ptrIncrement);
    for(int i=0; i<kEigenDecompCount; i++) {
        dEigenValues[i] = createSubPointer(dEigenValuesOrigin, ptrIncrement*i, ptrIncrement);
    }

    ptrIncrement = gpu->AlignMemOffset(kCategoryCount * sizeof(Real));
    kWeightsOffset = ptrIncrement/sizeof(Real);
    dWeightsOrigin = gpu->AllocateMemory(kEigenDecompCount * ptrIncrement);
    for(int i=0; i<kEigenDecompCount; i++) {
        dWeights[i] = createSubPointer(dWeightsOrigin, ptrIncrement*i, ptrIncrement);
    }

    ptrIncrement = gpu->AlignMemOffset(kPaddedStateCount * sizeof(Real));
    kFrequenciesOffset = ptrIncrement/sizeof(Real);
    dFrequenciesOrigin = gpu->AllocateMemory(kEigenDecompCount * ptrIncrement);
    for(int i=0; i<kEigenDecompCount; i++) {
        dFrequencies[i] = createSubPointer(dFrequenciesOrigin, ptrIncrement*i, ptrIncrement);
    }


    dIntegrationTmp = gpu->AllocateMemory((kPaddedPatternCount + kResultPaddedPatterns) * sizeof(Real));

    dPatternWeights = allocatePatternWeights();

    dSumLogLikelihood = gpu->AllocateMemory(kSumSitesBlockCount * sizeof(Real));

    dPartialsTmp = gpu->AllocateMemory(kPartialsSize * sizeof(Real));

    kDerivBuffersInitialised = false;

    kMultipleDerivativesLength = 0;

    int bufferCountTotal = kBufferCount;
    int partialsBufferCountTotal = kPartialsBufferCount;

    // for potential partitioning reorder, TODO: allocate only when needed
    if (partialsBufferCountTotal < 2*kTipPartialsBufferCount) {
        partialsBufferCountTotal = 2*kTipPartialsBufferCount;
        if (bufferCountTotal < 2*kTipPartialsBufferCount) {
            bufferCountTotal = 2*kTipPartialsBufferCount;
        }
    }


    // Fill with 0s so 'free' does not choke if unallocated
    dPartials = (GPUPtr*) calloc(sizeof(GPUPtr), bufferCountTotal);

    ptrIncrement = gpu->AlignMemOffset(kPartialsSize * sizeof(Real));
    dPartialsOrigin = gpu->AllocateMemory(partialsBufferCountTotal * ptrIncrement); // the pool, which kernels offset
    kPartialsPoolCapacity = partialsBufferCountTotal;
    hPartialsOffsets = (unsigned int*) calloc(sizeof(unsigned int), bufferCountTotal);
    kPartialsHandleCount = bufferCountTotal;
    kIndexOffsetPat = gpu->AlignMemOffset(kPartialsSize * sizeof(Real)) / sizeof(Real);

    size_t ptrIncrementStates = gpu->AlignMemOffset(kPaddedPatternCount * sizeof(int));
    if (kCompactBufferCount > 0) {
        dStatesOrigin = gpu->AllocateMemory(kCompactBufferCount * ptrIncrementStates); // the pool, which kernels offset
    } else {
        dStatesOrigin = (GPUPtr) NULL;
    }
    // Internal nodes have 0s so partials are used
    dStates = (GPUPtr*) calloc(sizeof(GPUPtr), kBufferCount);
    hStatesOffsets = (unsigned int*) calloc(sizeof(unsigned int), kTipCount);
    kIndexOffsetStates = gpu->AlignMemOffset(kPaddedPatternCount * sizeof(int)) / sizeof(int);

    dCompactBuffers = (GPUPtr*) malloc(sizeof(GPUPtr) * kCompactBufferCount);
    dTipPartialsBuffers = (GPUPtr*) malloc(sizeof(GPUPtr) * kTipPartialsBufferCount);

    hStreamIndices = (int*) malloc(sizeof(int) * kBufferCount);

    for (int i = 0; i < bufferCountTotal; i++) {
        if (i < kTipCount) { // For the tips
            if (i < kCompactBufferCount) {
                dCompactBuffers[i] = createSubPointer(dStatesOrigin, ptrIncrementStates*i, ptrIncrementStates);
            }
            if (i < kTipPartialsBufferCount) {
                dTipPartialsBuffers[i] = createSubPointer(dPartialsOrigin, ptrIncrement*i, ptrIncrement);
            }
        } else {
            int partialsSubIndex = i - (kTipCount - kTipPartialsBufferCount);
            dPartials[i] = createSubPointer(dPartialsOrigin, ptrIncrement*partialsSubIndex, ptrIncrement);
            hPartialsOffsets[i] = kIndexOffsetPat*partialsSubIndex;
        }
    }

    kLastCompactBufferIndex = kCompactBufferCount - 1;
    kLastTipPartialsBufferIndex = kTipPartialsBufferCount - 1;

    const int distanceQueueLength = std::max(
        kMatrixCount * kCategoryCount * 2, // for transition matrices
        kMatrixCount + kCategoryCount); // for cross-products

    dDistanceQueue = gpu->AllocateMemory(distanceQueueLength * sizeof(Real));
    hDistanceQueue = (Real*) gpu->MallocHost(distanceQueueLength *  sizeof(Real));
    checkHostMemory(hDistanceQueue);
    kDistanceQueueLength = distanceQueueLength;

    dPtrQueue = gpu->AllocateMemory(sizeof(unsigned int) * ptrQueueLength);
    hPtrQueue = (unsigned int*) gpu->MallocHost(sizeof(unsigned int) * ptrQueueLength);
    checkHostMemory(hPtrQueue);
    kPtrQueueLength = ptrQueueLength;
#ifdef FW_TINYGPU
    dZeroWord = gpu->AllocateMemory(sizeof(unsigned int));
    const unsigned int zeroWord = 0;
    gpu->MemcpyHostToDevice(dZeroWord, &zeroWord, sizeof(unsigned int));

    // Deferred scale-factor operations, under MANUAL scaling only: AUTO's buffers are byte-strided, ALWAYS resets and
    // accumulates within other calls, and DYNAMIC has no pool. Their own buffers, so that a flush, which runs inside
    // another call, overwrites none of that call's and allocates nothing; without them nothing is deferred.
    if (kScalePoolCapacity > 0 && (kFlags & BEAGLE_FLAG_SCALING_MANUAL) &&
        !(kFlags & (BEAGLE_FLAG_SCALING_AUTO | BEAGLE_FLAG_SCALING_ALWAYS | BEAGLE_FLAG_SCALING_DYNAMIC))) {
        const int capacity = std::max(kScalePoolCapacity, 64);
        dScaleOpQueue = gpu->TryAllocateMemory(sizeof(unsigned int) * SCALE_OP_QUEUE_STRIDE * capacity);
        if (dScaleOpQueue) {
            hScaleOpQueue = (unsigned int*) gpu->CallocHost(sizeof(unsigned int), (size_t) SCALE_OP_QUEUE_STRIDE * capacity);
            checkHostMemory(hScaleOpQueue);
            kScaleOpCapacity = capacity;
            hScaleOps.reserve(capacity);
            hScaleOpReads.reserve(3 * (size_t) capacity);
            for (std::vector<int>* v : {&hScaleOpWrites, &hScaleOpLevelOf, &hScaleOpOrder, &hScaleOpLastWrite, &hScaleOpLastRead})
                v->reserve(capacity);
            hScaleOpLevelStart.reserve(capacity + 1);
            gpu->SetPreOperationHook(&BeagleGPUImpl<BEAGLE_GPU_GENERIC>::flushScaleOpsHook, this);
        }
    }
#endif

    dDerivativeQueue = gpu->AllocateMemory(sizeof(unsigned int) * kBufferCount * 3);
    hDerivativeQueue = (unsigned int*) gpu->MallocHost(sizeof(unsigned int) * kBufferCount * 3);
    checkHostMemory(hDerivativeQueue);

    if (kPaddedStateCount == 4)
        kSitesPerIntegrateBlock = gpu->kernelResource->patternBlockSize;
    else
        kSitesPerIntegrateBlock = 1;
    kSitesPerBlock = gpu->kernelResource->patternBlockSize;
    if (kDeviceType == BEAGLE_FLAG_PROCESSOR_GPU && kPaddedStateCount == 4)
        kSitesPerBlock *= 4;
    kNumPatternBlocks = (kPaddedPatternCount + kSitesPerBlock - 1) / kSitesPerBlock;
    kPaddedPartitionBlocks = kNumPatternBlocks;
    kMaxPaddedPartitionBlocks = kPaddedPartitionBlocks;
    kPaddedPartitionIntegrateBlocks = (kPaddedPatternCount + kSitesPerIntegrateBlock - 1) / kSitesPerIntegrateBlock;
    kMaxPaddedPartitionIntegrateBlocks = kPaddedPartitionIntegrateBlocks;
    kUsingMultiGrid = false;


    if (kPaddedStateCount == 4 &&
           (kDeviceType == BEAGLE_FLAG_PROCESSOR_CPU ||
#ifdef FW_OPENCL
               kDeviceCode == BEAGLE_OPENCL_DEVICE_AMD_GPU ||
#endif
               kPaddedPatternCount < BEAGLE_MULTI_GRID_MAX ||
               kFlags & BEAGLE_FLAG_PARALLELOPS_GRID) &&
           !(kFlags & BEAGLE_FLAG_PARALLELOPS_STREAMS) &&
           !(requirementFlags & BEAGLE_FLAG_SPECTRAL_REPRESENTATION) &&
           !(preferenceFlags & BEAGLE_FLAG_SPECTRAL_REPRESENTATION)) {
        kUsingMultiGrid = true;
        allocateMultiGridBuffers();

        int i;
        for (i=0; i < (kNumPatternBlocks-1); i++) {
            hPartitionOffsets[i*2    ] = i*kSitesPerBlock;
            hPartitionOffsets[i*2 + 1] = (i+1)*kSitesPerBlock;
        }
        hPartitionOffsets[i*2    ] = i*kSitesPerBlock;
        // the padding patterns too: the pre-order and derivative kernels read their partials
        hPartitionOffsets[i*2 + 1] = kPaddedPatternCount;

        // size_t transferSize = sizeof(unsigned int) * kNumPatternBlocks * 2;
        // gpu->MemcpyHostToDevice(dPartitionOffsets, hPartitionOffsets, transferSize);
    } else {
        gpu->ResizeStreamCount(kTipCount/2 + 1);
        // gpu->ResizeStreamCount(1);
    }

    hCategoryRates = (double**) calloc(sizeof(double*),kEigenDecompCount); // Keep in double-precision
    hCategoryRates[0] = (double*) gpu->MallocHost(sizeof(double) * kCategoryCount);
    checkHostMemory(hCategoryRates[0]);

    hPatternWeightsCache = (Real*) gpu->MallocHost(sizeof(Real) * kPatternCount);
    checkHostMemory(hPatternWeightsCache);

    dMaxScalingFactors = gpu->AllocateMemory((kPaddedPatternCount + kResultPaddedPatterns) * sizeof(Real));
    dIndexMaxScalingFactors = gpu->AllocateMemory((kPaddedPatternCount + kResultPaddedPatterns) * sizeof(unsigned int));

    if (kFlags & BEAGLE_FLAG_SCALING_AUTO) {
        dAccumulatedScalingFactors = gpu->AllocateMemory(sizeof(int) * kScaleBufferSize);
        // no scaling until the first accumulateScaleFactors: new device memory need not be zero (CUDA, TinyGPU)
        int* zeroes = (int*) gpu->CallocHost(sizeof(int), kScaleBufferSize);
        checkHostMemory(zeroes);
        gpu->MemcpyHostToDevice(dAccumulatedScalingFactors, zeroes, sizeof(int) * kScaleBufferSize);
        gpu->FreeHostMemory(zeroes);
    }

    kUsingAutoTranspose = (kPaddedStateCount > 4 &&
            kFlags & BEAGLE_FLAG_PREORDER_TRANSPOSE_AUTO);

    kSumIntervalBlockSize = gpu->kernelResource->sumIntervalBlockSize;
    kSlabOpsPerBlock = gpu->kernelResource->slabOpsPerBlock;
    kSumAcrossBlockSize = gpu->kernelResource->sumAcrossBlockSize;

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving BeagleGPUImpl::createInstance\n");
#endif

    kInitialized = 1;

#ifdef CUDA
#ifdef BEAGLE_DEBUG_VALUES
    gpu->SynchronizeHost();
    size_t usedMemory = availableMem - gpu->GetAvailableMemory();
    fprintf(stderr, "actual used memory: %f MB\n", usedMemory/1000.0/1000);
    fprintf(stderr, "        difference: %f MB\n\n", (usedMemory-neededMemory)/1000.0/1000);
#endif
#endif

    gpu->ReportMemory("create"); // BEAGLE_DEBUG_MEMORY only

    BEAGLE_GPU_RETURN_IF_LOST();
    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
void BeagleGPUImpl<BEAGLE_GPU_GENERIC>::allocateMultiGridBuffers() {
    int ptrsPerOp = 8;
    kOpOffsetsSize = sizeof(unsigned int) * kInternalPartialsBufferCount * kPaddedPartitionBlocks * ptrsPerOp;
    // printf("kOpOffsetsSize size = %.2f KB\n\n", (kOpOffsetsSize)/1024.0);
    #ifdef FW_OPENCL
    dPartialsPtrs = (GPUPtr) gpu->AllocatePinnedHostMemory(kOpOffsetsSize, false, false);
    hPartialsPtrs = (unsigned int*)gpu->MapMemory(dPartialsPtrs, kOpOffsetsSize);
    #else
    dPartialsPtrs = gpu->AllocateMemory(kOpOffsetsSize);
    hPartialsPtrs = (unsigned int*) gpu->MallocHost(kOpOffsetsSize);
    // hPartialsPtrs = (unsigned int*) gpu->AllocatePinnedHostMemory(kOpOffsetsSize, true, false);
    #endif
    checkHostMemory(hPartialsPtrs);

    size_t allocationSize = sizeof(unsigned int) * kPaddedPartitionBlocks * 2;
    // dPartitionOffsets = gpu->AllocateMemory(allocationSize);
    hPartitionOffsets = (unsigned int*) malloc(allocationSize);
    checkHostMemory(hPartitionOffsets);

    hGridOpIndices = (int*) malloc(sizeof(int) * kInternalPartialsBufferCount * (ptrsPerOp-2));
}

// Grows a host array to newLength entries, keeping its first oldLength and zeroing the rest; false, with the array
// unchanged, if that fails
template <typename T>
bool growHostArray(T*& array, size_t oldLength, size_t newLength) {
    T* grown = (T*) realloc(array, sizeof(T) * newLength);
    if (grown == NULL)
        return false;
    memset(grown + oldLength, 0, sizeof(T) * (newLength - oldLength));
    array = grown;
    return true;
}

#ifdef BEAGLE_DEBUG_MEMORY
BEAGLE_GPU_TEMPLATE
GPUPtr BeagleGPUImpl<BEAGLE_GPU_GENERIC>::tryAllocate(size_t bytes) {
    if (!hDebugFailAllocations.empty()) {
        kDebugAllocationCount++;
        if (std::find(hDebugFailAllocations.begin(), hDebugFailAllocations.end(), kDebugAllocationCount) !=
            hDebugFailAllocations.end()) {
            fprintf(stderr, "BEAGLE_DEBUG_MEMORY_FAIL: allocation #%d (%lu bytes) forced to fail\n",
                    kDebugAllocationCount, (unsigned long) bytes);
            return (GPUPtr)NULL;
        }
    }
    const GPUPtr ptr = gpu->TryAllocateMemory(bytes);
    if (ptr != (GPUPtr)NULL && getenv("BEAGLE_DEBUG_MEMORY_SCRIBBLE") != NULL) {
        // garbage, as CUDA and a pool that reuses freed memory (TinyGPU) may give, where OpenCL may give zeroes
        std::vector<unsigned char> garbage(bytes, 0x3f);
        gpu->MemcpyHostToDevice(ptr, garbage.data(), bytes);
    }
    return ptr;
}
#endif

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::ensureBufferCounts(int partialsBufferCount,
                                                          int matrixBufferCount,
                                                          int scaleBufferCount) {
    // BASTA's arrays sized by these counts (hEdgeLengthsGrad, dEdgeLengthsGrad, dTransformedAdjoints,
    // hTransformedAdjointsHost, the BASTA operation queue) and its captured CUDA graphs do not grow with them: once
    // allocateBastaBuffers or allocateBastaGradBuffers has run, a growth is refused and changes nothing
    if (kBastaBuffersAllocated) {
        BufferCounts counts;
        int ruleCode;
        if (ensureBufferCountsRule(partialsBufferCount, matrixBufferCount, scaleBufferCount, kTipCount,
                                   kCompactBufferCount, kBufferCount, kMatrixCount, kScaleBufferCount, kFlags,
                                   &counts, &ruleCode)) {
            gpu->SynchronizeHost(); // as on every path (beagle.h)
            BEAGLE_GPU_RETURN_IF_LOST(); // a lost instance reports its loss first, as growBufferCounts does
            if (kPoolLost)
                return BEAGLE_ERROR_OUT_OF_MEMORY;
            return BEAGLE_ERROR_NO_IMPLEMENTATION;
        }
    }
#ifdef BEAGLE_DEBUG_MEMORY
    // BEAGLE_DEBUG_MEMORY_FAIL=<k1,k2,...>: the k-th device allocation of this call fails, counting from 1
    hDebugFailAllocations.clear();
    kDebugAllocationCount = 0;
    const char* failList = getenv("BEAGLE_DEBUG_MEMORY_FAIL");
    while (failList != NULL && *failList != '\0') {
        char* end;
        const long k = strtol(failList, &end, 10);
        if (end == failList)
            break;
        hDebugFailAllocations.push_back((int) k);
        failList = (*end == ',') ? end + 1 : end;
    }
    int returnCode;
    try {
        returnCode = growBufferCounts(partialsBufferCount, matrixBufferCount, scaleBufferCount);
    } catch (...) { // std::bad_alloc, which beagleEnsureBufferCounts returns as BEAGLE_ERROR_OUT_OF_MEMORY
        hDebugFailAllocations.clear();
        throw;
    }
    hDebugFailAllocations.clear();
    return returnCode;
#else
    return growBufferCounts(partialsBufferCount, matrixBufferCount, scaleBufferCount);
#endif
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::growBufferCounts(int partialsBufferCount,
                                                        int matrixBufferCount,
                                                        int scaleBufferCount) {
    gpu->SynchronizeHost(); // on every path, as beagle.h says (a lost TinyGPU instance does nothing)
    BEAGLE_GPU_RETURN_IF_LOST();
    if (kPoolLost)
        return BEAGLE_ERROR_OUT_OF_MEMORY; // an earlier growth lost a pool: the instance must be finalized

    BufferCounts counts;
    int returnCode = BEAGLE_SUCCESS;
    if (!ensureBufferCountsRule(partialsBufferCount, matrixBufferCount, scaleBufferCount, kTipCount,
                                kCompactBufferCount, kBufferCount, kMatrixCount, kScaleBufferCount, kFlags,
                                &counts, &returnCode))
        return returnCode;
    const int newBuffer = counts.bufferCount;
    const int newInternal = counts.internalCount;
    const int newMatrix = counts.matrixCount;
    const int newScale = counts.scaleCount;
    const bool growPartials = counts.growPartials;
    const bool growMatrices = counts.growMatrices;
    const bool growScale = counts.growScale;

    const bool autoScaling = (kFlags & BEAGLE_FLAG_SCALING_AUTO) != 0;
    const bool dynamicScaling = (kFlags & BEAGLE_FLAG_SCALING_DYNAMIC) != 0;
#ifndef CUDA
    if (growScale && dynamicScaling)
        return BEAGLE_ERROR_NO_IMPLEMENTATION; // as at creation, which refuses dynamic scale buffers off CUDA
#endif

    // The pools: slots, the strides (growing from 0 scale buffers, those createInstance would have set) and the
    // lengths of their handle arrays. The matrix pool keeps room for the scratch matrices of the on-the-fly transposes.
    const size_t partialsStride = kIndexOffsetPat * sizeof(Real);
    const int newPartialsCapacity = std::max(kPartialsPoolCapacity, newBuffer - kCompactBufferCount);
    const int newPartialsLength = std::max(kPartialsHandleCount, newBuffer);
    const bool matrixPool = !denseMatricesOnDemand() || dMatricesOrigin != (GPUPtr)NULL;
    const size_t matrixStride = kIndexOffsetMat * sizeof(Real);
    const long long matrixSlots = (long long) newMatrix + kExtraMatrixCount; // 64 bits until checked below
    const int oldMatrixLength = std::max(kMatrixCount + kExtraMatrixCount, kMatrixPoolCapacity);
    const size_t scaleElementSize = autoScaling ? sizeof(signed char) : sizeof(Real); // as at creation
    const size_t scaleStride = (kScaleBufferStride != 0 ? kScaleBufferStride * scaleElementSize :
                                gpu->AlignMemOffset(kScaleBufferSize * scaleElementSize));
    const long long scaleSlots = autoScaling ? (long long) newScale :
                                 (long long) newScale + 1; // + 1 for the buffer of zeroes of raw scalers; 64 bits too
    const bool growGrid = growPartials && (kUsingMultiGrid || kPartitionsInitialised); // as in the destructor

    // sizes that overflow: the pools, which kernels offset by int element counts, and later int arithmetic
    if ((growPartials && ((long long) newPartialsCapacity * kIndexOffsetPat > INT_MAX ||
                          (long long) kPaddedPatternCount * newBuffer * 2 > INT_MAX || // dOutFirstDeriv, initDerivatives
                          (long long) newBuffer * kMaxPartitionCount > INT_MAX)) ||   // hStreamIndices
        (growGrid && (long long) newInternal * kMaxPaddedPartitionBlocks * 8 > INT_MAX) || // multi-grid operations
        (growMatrices && (matrixSlots * kIndexOffsetMat > INT_MAX ||
                          (long long) newMatrix * kCategoryCount * 3 * 3 > INT_MAX)) ||  // dPtrQueue
        (growScale && !dynamicScaling && scaleSlots * (scaleStride / scaleElementSize) > INT_MAX))
        return BEAGLE_ERROR_OUT_OF_RANGE;
    const int newMatrixCapacity = (int) matrixSlots;
    const int newMatrixLength = std::max(newMatrixCapacity, kMatrixPoolCapacity);
    const int newScaleSlots = dynamicScaling ? 0 : (int) scaleSlots; // DYNAMIC has no pool
    const int newScaleLength = std::max(newScaleSlots, kScalePoolCapacity);

    // Every phase leaves the instance valid at the old counts, which index only the prefixes of the larger arrays and
    // pools; a pool that moved keeps its larger capacity.

    // Phase 1: larger host arrays, each swapped in once it is complete
    if (growPartials) {
        int* streamIndices = (int*) malloc(sizeof(int) * (size_t) newBuffer * kMaxPartitionCount); // set per use
        if (streamIndices == NULL ||
            !growHostArray(dPartials, kPartialsHandleCount, newPartialsLength) ||
            !growHostArray(hPartialsOffsets, kPartialsHandleCount, newPartialsLength) ||
            !growHostArray(dStates, kBufferCount, newBuffer)) {
            free(streamIndices);
            return BEAGLE_ERROR_OUT_OF_MEMORY;
        }
        free(hStreamIndices);
        hStreamIndices = streamIndices;
    }
    if (growMatrices) {
        if (!growHostArray(dMatrices, oldMatrixLength, newMatrixLength)) // zero handles while there is no pool
            return BEAGLE_ERROR_OUT_OF_MEMORY;
        if (denseMatricesOnDemand()) {
            try {
                std::vector<bool> denseWritten(hDenseWritten);
                denseWritten.resize(newMatrix, false);
                hDenseWritten.swap(denseWritten);
            } catch (const std::bad_alloc&) {
                return BEAGLE_ERROR_OUT_OF_MEMORY;
            }
        }
        returnCode = growDerivedHostArrays(newMatrix);
        if (returnCode != BEAGLE_SUCCESS)
            return returnCode;
    }
    if (growScale) {
        if (dynamicScaling) {
#ifdef CUDA
            // one buffer per index, allocated on first use; copyScaleFactors' aliases are copied
            if (!growHostArray(dScalingFactors, kScaleBufferCount, newScale) ||
                !growHostArray(dScalingFactorsMaster, kScaleBufferCount, newScale))
                return BEAGLE_ERROR_OUT_OF_MEMORY;
            if (hRescalingTrigger == NULL) { // created without scale buffers; exits on failure, as at creation
                hRescalingTrigger = (int*) gpu->AllocatePinnedHostMemory(sizeof(int), false, true);
                dRescalingTrigger = gpu->GetDeviceHostPointer((void*) hRescalingTrigger);
            }
#endif
        } else if (!growHostArray(dScalingFactors, kScalePoolCapacity, newScaleLength)) {
            return BEAGLE_ERROR_OUT_OF_MEMORY;
        }
        if (autoScaling && (int) hActiveScalingFactors.size() < newScale) {
            try { // new buffers hold no factors yet
                std::vector<bool> activeScalingFactors(hActiveScalingFactors);
                activeScalingFactors.resize(newScale, false);
                hActiveScalingFactors.swap(activeScalingFactors);
            } catch (const std::bad_alloc&) {
                return BEAGLE_ERROR_OUT_OF_MEMORY;
            }
        }
    }

    // Phase 2: the device pools. A pool that moved (!hasSubPointers(origin), also when it was lost) gets its handles
    // made again at once, since the old block is gone; if that runs out of host memory, handles into the freed block
    // remain, and the instance must be finalized.
    if (growPartials) {
        const int oldCapacity = kPartialsPoolCapacity;
        const int oldLength = kPartialsHandleCount;
        returnCode = growPool(dPartialsOrigin, kPartialsPoolCapacity, partialsStride, newPartialsCapacity,
                              oldCapacity); // every slot: pattern reordering permutes them
        if (!hasSubPointers(dPartialsOrigin)) {
            const bool lost = (dPartialsOrigin == (GPUPtr)NULL);
            try {
                for (int k = 0; k < kTipPartialsBufferCount; k++)
                    dTipPartialsBuffers[k] = lost ? (GPUPtr)NULL :
                                             createSubPointer(dPartialsOrigin, partialsStride * k, partialsStride);
                for (int i = 0; i < oldLength; i++) {
                    if (dPartials[i] != (GPUPtr)NULL) { // a tip without partials stays unbound
                        const int slot = hPartialsOffsets[i] / kIndexOffsetPat;
                        dPartials[i] = (slot < kTipPartialsBufferCount ? dTipPartialsBuffers[slot] :
                                        lost ? (GPUPtr)NULL :
                                        createSubPointer(dPartialsOrigin, partialsStride * slot, partialsStride));
                    }
                }
            } catch (const std::bad_alloc&) {
                kPoolLost = true;
                return BEAGLE_ERROR_OUT_OF_MEMORY;
            }
        }
        if (returnCode != BEAGLE_SUCCESS)
            return returnCode;
        for (int i = oldLength; i < newBuffer; i++) { // new internal buffers, in the slots createInstance gives them
            const int slot = i - kCompactBufferCount;
            dPartials[i] = createSubPointer(dPartialsOrigin, partialsStride * slot, partialsStride);
            hPartialsOffsets[i] = kIndexOffsetPat * slot;
        }
        kPartialsHandleCount = newPartialsLength; // bindings past the old counts stay, unused, if a later phase fails
    }
    if (growMatrices && matrixPool) {
        returnCode = growPool(dMatricesOrigin, kMatrixPoolCapacity, matrixStride, newMatrixCapacity,
                              dMatricesOrigin != (GPUPtr)NULL ? kMatrixCount : 0); // the scratch is rewritten per use
        if (!hasSubPointers(dMatricesOrigin)) {
            try {
                for (int i = 0; i < newMatrixLength; i++)
                    dMatrices[i] = (i < kMatrixPoolCapacity ?
                                    createSubPointer(dMatricesOrigin, matrixStride * i, matrixStride) : (GPUPtr)NULL);
            } catch (const std::bad_alloc&) {
                kPoolLost = true;
                return BEAGLE_ERROR_OUT_OF_MEMORY;
            }
        }
        if (returnCode != BEAGLE_SUCCESS)
            return returnCode;
    }
    if (growScale && !dynamicScaling) {
        if (kScaleBufferStride == 0) { // the first pool: the strides createInstance sets with one
            kScaleBufferStride = scaleStride / scaleElementSize;
            if (!autoScaling)
                kScaleBufferSize = kScaleBufferStride;
        }
        const int usedSlots = (dScalingFactorsOrigin == (GPUPtr)NULL ? 0 :
                               autoScaling ? kScaleBufferCount : kScaleBufferCount + 1); // with the old zeroes
        returnCode = growPool(dScalingFactorsOrigin, kScalePoolCapacity, scaleStride, newScaleSlots, usedSlots);
        if (!hasSubPointers(dScalingFactorsOrigin)) {
            try {
                for (int i = 0; i < newScaleLength; i++)
                    dScalingFactors[i] = (i < kScalePoolCapacity ?
                                          createSubPointer(dScalingFactorsOrigin, scaleStride * i, scaleStride) :
                                          (GPUPtr)NULL);
            } catch (const std::bad_alloc&) {
                kPoolLost = true;
                return BEAGLE_ERROR_OUT_OF_MEMORY;
            }
        }
        if (returnCode != BEAGLE_SUCCESS)
            return returnCode;
        if (!autoScaling) { // the buffer of zeroes for the new count; the old one stays until the commit
            Real* zeroes = (Real*) gpu->CallocHost(sizeof(Real), kPaddedPatternCount);
            if (zeroes == NULL)
                return BEAGLE_ERROR_OUT_OF_MEMORY;
            gpu->MemcpyHostToDevice(dScalingFactors[newScale], zeroes, sizeof(Real) * kPaddedPatternCount);
            gpu->FreeHostMemory(zeroes);
        }
    }
    if (growMatrices) {
        try {
            returnCode = growDerivedPools(newMatrix);
        } catch (const std::bad_alloc&) { // handles into a freed block remain
            kPoolLost = true;
            return BEAGLE_ERROR_OUT_OF_MEMORY;
        }
        if (returnCode != BEAGLE_SUCCESS)
            return returnCode;
    }

    // Phase 3: the queues and multi-grid operation buffers that grow, into locals
    const int newPtrQueueLength = std::max(newMatrix * kCategoryCount * 3 * 3, newInternal); // as at creation
    const int newDistanceQueueLength = std::max(newMatrix * kCategoryCount * 2, newMatrix + kCategoryCount);
    const size_t newOpOffsetsSize = sizeof(unsigned int) * newInternal * kMaxPaddedPartitionBlocks * 8;
    GPUPtr newDerivativeQueue = (GPUPtr)NULL;
    unsigned int* newHDerivativeQueue = NULL;
    GPUPtr newPtrQueue = (GPUPtr)NULL;
    unsigned int* newHPtrQueue = NULL;
    GPUPtr newDistanceQueue = (GPUPtr)NULL;
    Real* newHDistanceQueue = NULL;
    GPUPtr newPartialsPtrs = (GPUPtr)NULL;
    unsigned int* newHPartialsPtrs = NULL;
    int* newGridOpIndices = NULL;
    size_t failedBytes = 0; // a device request that failed, for TinyGPU's diagnostic
    auto tryDevice = [&](size_t size) {
        const GPUPtr ptr = tryAllocate(size);
        if (ptr == (GPUPtr)NULL)
            failedBytes = size;
        return ptr;
    };
    bool ok = true;
    if (growPartials) {
        const size_t size = sizeof(unsigned int) * newBuffer * 3;
        ok = (newDerivativeQueue = tryDevice(size)) != (GPUPtr)NULL &&
             (newHDerivativeQueue = (unsigned int*) gpu->MallocHost(size)) != NULL;
    }
    if (ok && newPtrQueueLength > kPtrQueueLength) {
        const size_t size = sizeof(unsigned int) * newPtrQueueLength;
        ok = (newPtrQueue = tryDevice(size)) != (GPUPtr)NULL &&
             (newHPtrQueue = (unsigned int*) gpu->MallocHost(size)) != NULL;
    }
    if (ok && newDistanceQueueLength > kDistanceQueueLength) {
        const size_t size = sizeof(Real) * newDistanceQueueLength;
        ok = (newDistanceQueue = tryDevice(size)) != (GPUPtr)NULL &&
             (newHDistanceQueue = (Real*) gpu->MallocHost(size)) != NULL;
    }
    if (ok && growGrid) { // never allocateMultiGridBuffers, which would replace hPartitionOffsets too
        ok = (newGridOpIndices = (int*) malloc(sizeof(int) * newInternal * 6)) != NULL;
#ifdef FW_OPENCL
        if (ok) { // last, since it exits on failure; mapped between calls, as allocateMultiGridBuffers leaves it
            newPartialsPtrs = (GPUPtr) gpu->AllocatePinnedHostMemory(newOpOffsetsSize, false, false);
            newHPartialsPtrs = (unsigned int*) gpu->MapMemory(newPartialsPtrs, newOpOffsetsSize);
        }
#else
        ok = ok && (newPartialsPtrs = tryDevice(newOpOffsetsSize)) != (GPUPtr)NULL &&
             (newHPartialsPtrs = (unsigned int*) gpu->MallocHost(newOpOffsetsSize)) != NULL;
#endif
    }
    if (!ok) {
        if (newDerivativeQueue != (GPUPtr)NULL)
            gpu->FreeMemory(newDerivativeQueue);
        gpu->FreeHostMemory(newHDerivativeQueue);
        if (newPtrQueue != (GPUPtr)NULL)
            gpu->FreeMemory(newPtrQueue);
        gpu->FreeHostMemory(newHPtrQueue);
        if (newDistanceQueue != (GPUPtr)NULL)
            gpu->FreeMemory(newDistanceQueue);
        gpu->FreeHostMemory(newHDistanceQueue);
#ifndef FW_OPENCL
        if (newPartialsPtrs != (GPUPtr)NULL)
            gpu->FreeMemory(newPartialsPtrs);
        gpu->FreeHostMemory(newHPartialsPtrs);
#endif
        free(newGridOpIndices);
        BEAGLE_GPU_RETURN_IF_LOST();
#ifdef FW_TINYGPU
        if (failedBytes > 0)
            gpu->ReportOutOfMemory(failedBytes); // as growPool does
#endif
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }

    // Phase 4: commit
    gpu->SynchronizeHost(); // queued work that reads the replaced buffers has finished
    if (newDerivativeQueue != (GPUPtr)NULL) {
        gpu->FreeMemory(dDerivativeQueue);
        gpu->FreeHostMemory(hDerivativeQueue);
        dDerivativeQueue = newDerivativeQueue;
        hDerivativeQueue = newHDerivativeQueue;
    }
    if (newPtrQueue != (GPUPtr)NULL) {
        gpu->FreeMemory(dPtrQueue);
        gpu->FreeHostMemory(hPtrQueue);
        dPtrQueue = newPtrQueue;
        hPtrQueue = newHPtrQueue;
        kPtrQueueLength = newPtrQueueLength;
    }
    if (newDistanceQueue != (GPUPtr)NULL) {
        gpu->FreeMemory(dDistanceQueue);
        gpu->FreeHostMemory(hDistanceQueue);
        dDistanceQueue = newDistanceQueue;
        hDistanceQueue = newHDistanceQueue;
        kDistanceQueueLength = newDistanceQueueLength;
    }
    if (growGrid) {
#ifdef FW_OPENCL
        gpu->UnmapMemory(dPartialsPtrs, hPartialsPtrs);
#else
        gpu->FreeHostMemory(hPartialsPtrs);
#endif
        gpu->FreeMemory(dPartialsPtrs);
        free(hGridOpIndices);
        dPartialsPtrs = newPartialsPtrs;
        hPartialsPtrs = newHPartialsPtrs;
        hGridOpIndices = newGridOpIndices;
        kOpOffsetsSize = newOpOffsetsSize;
    }
    if (growPartials && kMultipleDerivativesLength > 0) { // sized by the buffer count; initDerivatives makes them again
        gpu->FreeMemory(dMultipleDerivatives);
        gpu->FreeMemory(dMultipleDerivativeSum);
        dMultipleDerivatives = (GPUPtr)NULL;
        dMultipleDerivativeSum = (GPUPtr)NULL;
        kMultipleDerivativesLength = 0;
    }

    kBufferCount = newBuffer;
    kPartialsBufferCount = newBuffer - kCompactBufferCount;
    kInternalPartialsBufferCount = newInternal;
    kMatrixCount = newMatrix;
    kScaleBufferCount = newScale;

    gpu->ReportMemory("grow"); // BEAGLE_DEBUG_MEMORY only

    BEAGLE_GPU_RETURN_IF_LOST();
    return BEAGLE_SUCCESS;
}

#ifdef CUDA

#ifdef CUDA_TENSOR_CORES
template<>
char* BeagleGPUImpl<double>::getInstanceName() {
    return (char*) "CUDA-Double-Tensor-Core";
}
#else
template<>
char* BeagleGPUImpl<double>::getInstanceName() {
    return (char*) "CUDA-Double";
}

template<>
char* BeagleGPUImpl<float>::getInstanceName() {
    return (char*) "CUDA-Single";
}

#endif
#elif defined(FW_OPENCL)
template<>
char* BeagleGPUImpl<double>::getInstanceName() {
    return (char*) "OpenCL-Double";
}

template<>
char* BeagleGPUImpl<float>::getInstanceName() {
    return (char*) "OpenCL-Single";
}
#elif defined(FW_TINYGPU)
template<>
char* BeagleGPUImpl<double>::getInstanceName() {
    return (char*) "TinyGPU-Double";
}

template<>
char* BeagleGPUImpl<float>::getInstanceName() {
    return (char*) "TinyGPU-Single";
}
#endif

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::getInstanceDetails(BeagleInstanceDetails* returnInfo) {
    if (returnInfo != NULL) {
        returnInfo->resourceNumber = resourceNumber;
        returnInfo->flags = BEAGLE_FLAG_THREADING_NONE |
                            BEAGLE_FLAG_VECTOR_NONE;
        Real r = 0;
        modifyFlagsForPrecision(&(returnInfo->flags), r);

#ifdef CUDA
        kFlags |= BEAGLE_FLAG_FRAMEWORK_CUDA;
        kFlags |= BEAGLE_FLAG_PROCESSOR_GPU;
#ifdef CUDA_TENSOR_CORES
        kFlags |= BEAGLE_FLAG_VECTOR_TENSOR;
#endif
#elif defined(FW_OPENCL)
        kFlags |= BEAGLE_FLAG_FRAMEWORK_OPENCL;
#elif defined(FW_TINYGPU)
        kFlags |= BEAGLE_FLAG_FRAMEWORK_TINYGPU;
        kFlags |= BEAGLE_FLAG_PROCESSOR_GPU;
#endif

        returnInfo->flags |= kFlags;

        returnInfo->implName = getInstanceName();
    }
    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::setCPUThreadCount(int threadCount) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::setCPUThreadCount\n");
#endif

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::setCPUThreadCount\n");
#endif

    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::setTipStates(int tipIndex,
                                const int* inStates) {

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::setTipStates\n");
#endif

    if (tipIndex < 0 || tipIndex >= kTipCount)
        return BEAGLE_ERROR_OUT_OF_RANGE;

    for(int i = 0; i < kPatternCount; i++)
        hStatesCache[i] = (inStates[i] < kStateCount ? inStates[i] : kPaddedStateCount);

    // Padded extra patterns
    for(int i = kPatternCount; i < kPaddedPatternCount; i++)
        hStatesCache[i] = kPaddedStateCount;

    if (dStates[tipIndex] == 0) {
        assert(kLastCompactBufferIndex >= 0 && kLastCompactBufferIndex < kCompactBufferCount);
        dStates[tipIndex] = dCompactBuffers[kLastCompactBufferIndex];
        hStatesOffsets[tipIndex] = kIndexOffsetStates * kLastCompactBufferIndex;
        kLastCompactBufferIndex--;
    }
    // Copy to GPU device
    gpu->MemcpyHostToDevice(dStates[tipIndex], hStatesCache, sizeof(int) * kPaddedPatternCount);

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::setTipStates\n");
#endif

    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::setTipPartials(int tipIndex,
                                  const double* inPartials) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::setTipPartials\n");
#endif

    if (tipIndex < 0 || tipIndex >= kTipCount)
        return BEAGLE_ERROR_OUT_OF_RANGE;

    const double* inPartialsOffset = inPartials;
    Real* tmpRealPartialsOffset = hPartialsCache;
    for (int i = 0; i < kPatternCount; i++) {
//#ifdef DOUBLE_PRECISION
//        memcpy(tmpRealPartialsOffset, inPartialsOffset, sizeof(Real) * kStateCount);
//#else
//        MEMCNV(tmpRealPartialsOffset, inPartialsOffset, kStateCount, Real);
//#endif
        beagleMemCpy(tmpRealPartialsOffset, inPartialsOffset, kStateCount);
        tmpRealPartialsOffset += kPaddedStateCount;
        inPartialsOffset += kStateCount;
    }

    int partialsLength = kPaddedPatternCount * kPaddedStateCount;
    for (int i = 1; i < kCategoryCount; i++) {
        memcpy(hPartialsCache + i * partialsLength, hPartialsCache, partialsLength * sizeof(Real));
    }

    if (tipIndex < kTipCount) {
        if (dPartials[tipIndex] == 0) {
            assert(kLastTipPartialsBufferIndex >= 0 && kLastTipPartialsBufferIndex <
                                                       kTipPartialsBufferCount);
            dPartials[tipIndex] = dTipPartialsBuffers[kLastTipPartialsBufferIndex];
            hPartialsOffsets[tipIndex] = kIndexOffsetPat*kLastTipPartialsBufferIndex;
            kLastTipPartialsBufferIndex--;
        }
    }
    // Copy to GPU device
    gpu->MemcpyHostToDevice(dPartials[tipIndex], hPartialsCache, sizeof(Real) * kPartialsSize);

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::setTipPartials\n");
#endif

    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::setRootPrePartials(const int* bufferIndices,
                       const int* stateFrequenciesIndices,
                       int count){
    return BEAGLE_ERROR_NO_IMPLEMENTATION;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::setPartials(int bufferIndex,
                               const double* inPartials) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::setPartials\n");
#endif

    if (bufferIndex < 0 || bufferIndex >= kPartialsBufferCount)
        return BEAGLE_ERROR_OUT_OF_RANGE;

    const double* inPartialsOffset = inPartials;
    Real* tmpRealPartialsOffset = hPartialsCache;
    for (int l = 0; l < kCategoryCount; l++) {
        for (int i = 0; i < kPatternCount; i++) {
//#ifdef DOUBLE_PRECISION
//            memcpy(tmpRealPartialsOffset, inPartialsOffset, sizeof(Real) * kStateCount);
//#else
//            MEMCNV(tmpRealPartialsOffset, inPartialsOffset, kStateCount, Real);
//#endif
            beagleMemCpy(tmpRealPartialsOffset, inPartialsOffset, kStateCount);
            tmpRealPartialsOffset += kPaddedStateCount;
            inPartialsOffset += kStateCount;
        }
        tmpRealPartialsOffset += kPaddedStateCount * (kPaddedPatternCount - kPatternCount);
    }

    if (bufferIndex < kTipCount) {
        if (dPartials[bufferIndex] == 0) {
            assert(kLastTipPartialsBufferIndex >= 0 && kLastTipPartialsBufferIndex <
                                                       kTipPartialsBufferCount);
            dPartials[bufferIndex] = dTipPartialsBuffers[kLastTipPartialsBufferIndex];
            hPartialsOffsets[bufferIndex] = kIndexOffsetPat*kLastTipPartialsBufferIndex;
            kLastTipPartialsBufferIndex--;
        }
    }
    // Copy to GPU device
    gpu->MemcpyHostToDevice(dPartials[bufferIndex], hPartialsCache, sizeof(Real) * kPartialsSize);

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::setPartials\n");
#endif

    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::getPartials(int bufferIndex,
                               int scaleIndex,
                               double* outPartials) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::getPartials\n");
#endif

    gpu->MemcpyDeviceToHost(hPartialsCache, dPartials[bufferIndex], sizeof(Real) * kPartialsSize);

    double *outPartialsOffset = outPartials;
    Real *tmpRealPartialsOffset = hPartialsCache;

    for (int c = 0; c < kCategoryCount; c++) {
        for (int i = 0; i < kPatternCount; i++) {
            beagleMemCpy(outPartialsOffset, tmpRealPartialsOffset, kStateCount);
            tmpRealPartialsOffset += kPaddedStateCount;
            outPartialsOffset += kStateCount;
        }
        tmpRealPartialsOffset += kPaddedStateCount * (kPaddedPatternCount - kPatternCount);
    }

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::getPartials\n");
#endif

    BEAGLE_GPU_RETURN_IF_LOST();
    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::getPartialsBatch(const int* bufferIndices,
                                        const int* scaleIndices,
                                        int count,
                                        double* outPartials) {
    return BEAGLE_ERROR_GENERAL;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::setEigenDecomposition(int eigenIndex,
                                         const double* inEigenVectors,
                                         const double* inInverseEigenVectors,
                                         const double* inEigenValues) {

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr,"\tEntering BeagleGPUImpl::setEigenDecomposition\n");
#endif

    if (kernels->supportsAdjoint()) {
        if ((int) hAdjointEigen.size() < kEigenDecompCount)
            hAdjointEigen.resize(kEigenDecompCount);
        AdjointEigen& eigen = hAdjointEigen[eigenIndex];
        const int values = (kFlags & BEAGLE_FLAG_EIGEN_COMPLEX ? 2 : 1) * kStateCount;
        eigen.evec.assign(inEigenVectors, inEigenVectors + kStateCount * kStateCount);
        eigen.ievc.assign(inInverseEigenVectors, inInverseEigenVectors + kStateCount * kStateCount);
        eigen.eval.assign(inEigenValues, inEigenValues + values);
        eigen.set = eigen.dirty = true;
    }

    // Native memory packing order (length): Ievc (state^2), Evec (state^2),
    //  Eval (state), EvalImag (state)

    Real* Ievc, * tmpIevc, * Evec, * tmpEvec, * Eval;

    tmpIevc = Ievc = (Real*) hMatrixCache;
    tmpEvec = Evec = Ievc + kMatrixSize;
    Eval = Evec + kMatrixSize;

    for (int i = 0; i < kStateCount; i++) {
//#ifdef DOUBLE_PRECISION
//        memcpy(tmpIevc, inInverseEigenVectors + i * kStateCount, sizeof(Real) * kStateCount);
//        memcpy(tmpEvec, inEigenVectors + i * kStateCount, sizeof(Real) * kStateCount);
//#else
//        MEMCNV(tmpIevc, (inInverseEigenVectors + i * kStateCount), kStateCount, Real);
//        MEMCNV(tmpEvec, (inEigenVectors + i * kStateCount), kStateCount, Real);
//#endif
        beagleMemCpy(tmpIevc, inInverseEigenVectors + i * kStateCount, kStateCount);
        beagleMemCpy(tmpEvec, inEigenVectors + i * kStateCount, kStateCount);
        tmpIevc += kPaddedStateCount;
        tmpEvec += kPaddedStateCount;
    }

    if (dRawEvecOrigin != (GPUPtr)NULL) // once a BASTA call has read them (ensureBastaEigenBuffers)
        uploadBastaEigenBuffers(eigenIndex, Evec, Ievc);

    {
        bool hasComplex = (kFlags & BEAGLE_FLAG_EIGEN_COMPLEX) != 0;
        int evalSize = hasComplex ? 2 * kStateCount : kStateCount;
        if (kStashedEvalSize[eigenIndex] < evalSize) {
            if (hStashedEval[eigenIndex] != NULL) gpu->FreeHostMemory(hStashedEval[eigenIndex]);
            hStashedEval[eigenIndex] = (double*) gpu->CallocHost(sizeof(double), evalSize);
            kStashedEvalSize[eigenIndex] = evalSize;
        }
        memcpy(hStashedEval[eigenIndex], inEigenValues, sizeof(double) * evalSize);
        kStashedEvalHasComplex[eigenIndex] = hasComplex;
        kLoewnerInfoBootstrapped = false;       // force re-upload on next slab call
    }

    kActiveEigenIndexFwd = eigenIndex;


    // TODO: Only need to tranpose sub-matrix of trueStateCount
    if (kFlags & BEAGLE_FLAG_INVEVEC_STANDARD)
        transposeSquareMatrix(Ievc, kPaddedStateCount);
    transposeSquareMatrix(Evec, kPaddedStateCount);

//#ifdef DOUBLE_PRECISION
//    memcpy(Eval, inEigenValues, sizeof(Real) * kStateCount);
//    if (kFlags & BEAGLE_FLAG_EIGEN_COMPLEX)
//      memcpy(Eval+kPaddedStateCount,inEigenValues+kStateCount,sizeof(Real)*kStateCount);
//#else
//    MEMCNV(Eval, inEigenValues, kStateCount, Real);
//    if (kFlags & BEAGLE_FLAG_EIGEN_COMPLEX)
//      MEMCNV((Eval+kPaddedStateCount),(inEigenValues+kStateCount),kStateCount,Real);
//#endif
    beagleMemCpy(Eval, inEigenValues, kStateCount);
    if (kFlags & BEAGLE_FLAG_EIGEN_COMPLEX) {
        beagleMemCpy(Eval + kPaddedStateCount, inEigenValues + kStateCount, kStateCount);
    }

#ifdef BEAGLE_DEBUG_VALUES
//#ifdef DOUBLE_PRECISION
//    fprintf(stderr, "Eval:\n");
//    printfVectorD(Eval, kEigenValuesSize);
//    fprintf(stderr, "Evec:\n");
//    printfVectorD(Evec, kMatrixSize);
//    fprintf(stderr, "Ievc:\n");
//    printfVectorD(Ievc, kPaddedStateCount * kPaddedStateCount);
//#else
    fprintf(stderr, "Eval =\n");
    printfVector(Eval, kEigenValuesSize);
    fprintf(stderr, "Evec =\n");
    printfVector(Evec, kMatrixSize);
    fprintf(stderr, "Ievc =\n");
    printfVector(Ievc, kPaddedStateCount * kPaddedStateCount);
//#endif
#endif

    // Copy to GPU device
    gpu->MemcpyHostToDevice(dIevc[eigenIndex], Ievc, sizeof(Real) * kMatrixSize);
    gpu->MemcpyHostToDevice(dEvec[eigenIndex], Evec, sizeof(Real) * kMatrixSize);
    gpu->MemcpyHostToDevice(dEigenValues[eigenIndex], Eval, sizeof(Real) * kEigenValuesSize);

#ifdef BEAGLE_DEBUG_VALUES
    Real r = 0;
    fprintf(stderr, "dEigenValues =\n");
    gpu->PrintfDeviceVector(dEigenValues[eigenIndex], kEigenValuesSize, r);
    fprintf(stderr, "dEvec =\n");
    gpu->PrintfDeviceVector(dEvec[eigenIndex], kMatrixSize, r);
    fprintf(stderr, "dIevc =\n");
    gpu->PrintfDeviceVector(dIevc[eigenIndex], kPaddedStateCount * kPaddedStateCount, r);
#endif

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::setEigenDecomposition\n");
#endif

    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
void BeagleGPUImpl<BEAGLE_GPU_GENERIC>::uploadBastaEigenBuffers(int eigenIndex,
                                                                const Real* Evec,
                                                                const Real* Ievc) {
    gpu->MemcpyHostToDevice(dRawEvec[eigenIndex], Evec, sizeof(Real) * kMatrixSize);
    gpu->MemcpyHostToDevice(dRawIevc[eigenIndex], Ievc, sizeof(Real) * kMatrixSize);
    {
        const int Sx = kPaddedStateCount;
        std::vector<Real> evecTbuf((size_t)Sx * Sx, (Real) 0.0);
        std::vector<Real> ievcTbuf((size_t)Sx * Sx, (Real) 0.0);
        for (int ii = 0; ii < Sx; ++ii) {
            for (int jj = 0; jj < Sx; ++jj) {
                evecTbuf[(size_t)jj * Sx + ii] = Evec[(size_t)ii * Sx + jj];
                ievcTbuf[(size_t)jj * Sx + ii] = Ievc[(size_t)ii * Sx + jj];
            }
        }
        gpu->MemcpyHostToDevice(dEvecT[eigenIndex],        evecTbuf.data(), sizeof(Real) * Sx * Sx);
        gpu->MemcpyHostToDevice(dInverseEvecT[eigenIndex], ievcTbuf.data(), sizeof(Real) * Sx * Sx);
    }
}

BEAGLE_GPU_TEMPLATE
void BeagleGPUImpl<BEAGLE_GPU_GENERIC>::ensureBastaEigenBuffers() {
    if (dRawEvecOrigin != (GPUPtr)NULL)
        return;

    const size_t ptrIncrement = kEvecOffset * sizeof(Real); // the stride of dEvec and dIevc
    dRawEvec = (GPUPtr*) calloc(sizeof(GPUPtr), kEigenDecompCount);
    dRawIevc = (GPUPtr*) calloc(sizeof(GPUPtr), kEigenDecompCount);
    dEvecT = (GPUPtr*) calloc(sizeof(GPUPtr), kEigenDecompCount);
    dInverseEvecT = (GPUPtr*) calloc(sizeof(GPUPtr), kEigenDecompCount);
    dRawEvecOrigin = gpu->AllocateMemory(kEigenDecompCount * ptrIncrement);
    dRawIevcOrigin = gpu->AllocateMemory(kEigenDecompCount * ptrIncrement);
    dEvecTOrigin = gpu->AllocateMemory(kEigenDecompCount * ptrIncrement);
    dInverseEvecTOrigin = gpu->AllocateMemory(kEigenDecompCount * ptrIncrement);
    for (int i = 0; i < kEigenDecompCount; i++) {
        dRawEvec[i] = createSubPointer(dRawEvecOrigin, ptrIncrement * i, ptrIncrement);
        dRawIevc[i] = createSubPointer(dRawIevcOrigin, ptrIncrement * i, ptrIncrement);
        dEvecT[i] = createSubPointer(dEvecTOrigin, ptrIncrement * i, ptrIncrement);
        dInverseEvecT[i] = createSubPointer(dInverseEvecTOrigin, ptrIncrement * i, ptrIncrement);
    }

    // the decompositions set so far (hStashedEval), recovered from what setEigenDecomposition uploaded: dEvec holds
    // Evec transposed, and dIevc holds Ievc, transposed under BEAGLE_FLAG_INVEVEC_STANDARD (MemcpyDeviceToHost returns
    // with the copy done on every framework)
    std::vector<Real> Evec(kMatrixSize), Ievc(kMatrixSize);
    for (int i = 0; i < kEigenDecompCount; i++) {
        if (hStashedEval[i] == NULL)
            continue;
        gpu->MemcpyDeviceToHost(Evec.data(), dEvec[i], sizeof(Real) * kMatrixSize);
        gpu->MemcpyDeviceToHost(Ievc.data(), dIevc[i], sizeof(Real) * kMatrixSize);
        transposeSquareMatrix(Evec.data(), kPaddedStateCount);
        if (kFlags & BEAGLE_FLAG_INVEVEC_STANDARD)
            transposeSquareMatrix(Ievc.data(), kPaddedStateCount);
        uploadBastaEigenBuffers(i, Evec.data(), Ievc.data());
    }
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::setStateFrequencies(int stateFrequenciesIndex,
                                       const double* inStateFrequencies) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::setStateFrequencies\n");
#endif

    if (stateFrequenciesIndex < 0 || stateFrequenciesIndex >= kEigenDecompCount)
        return BEAGLE_ERROR_OUT_OF_RANGE;

//#ifdef DOUBLE_PRECISION
//    memcpy(hFrequenciesCache, inStateFrequencies, kStateCount * sizeof(Real));
//#else
//    MEMCNV(hFrequenciesCache, inStateFrequencies, kStateCount, Real);
//#endif
    beagleMemCpy(hFrequenciesCache, inStateFrequencies, kStateCount);

    gpu->MemcpyHostToDevice(dFrequencies[stateFrequenciesIndex], hFrequenciesCache,
                            sizeof(Real) * kPaddedStateCount);

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::setStateFrequencies\n");
#endif

    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::setCategoryWeights(int categoryWeightsIndex,
                                      const double* inCategoryWeights) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::setCategoryWeights\n");
#endif

    if (categoryWeightsIndex < 0 || categoryWeightsIndex >= kEigenDecompCount)
        return BEAGLE_ERROR_OUT_OF_RANGE;

//#ifdef DOUBLE_PRECISION
//  const double* tmpWeights = inCategoryWeights;
//#else
//  Real* tmpWeights = hWeightsCache;
//  MEMCNV(hWeightsCache, inCategoryWeights, kCategoryCount, Real);
//#endif
    const Real* tmpWeights = beagleCastIfNecessary(inCategoryWeights, hWeightsCache,
            kCategoryCount);

    gpu->MemcpyHostToDevice(dWeights[categoryWeightsIndex], tmpWeights,
                            sizeof(Real) * kCategoryCount);
    hWeightsSet[categoryWeightsIndex] = 1;

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::setCategoryWeights\n");
#endif

    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::setCategoryRates(const double* inCategoryRates) {

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::updateCategoryRates\n");
#endif

    const double* categoryRates = inCategoryRates;
    // Can keep these in double-precision until after multiplication by (double) branch-length

    memcpy(hCategoryRates[0], categoryRates, sizeof(double) * kCategoryCount);

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::updateCategoryRates\n");
#endif

    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::setCategoryRatesWithIndex(int categoryRatesIndex,
                                                                 const double* inCategoryRates) {

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::setCategoryRatesWithIndex\n");
#endif
    int returnCode = BEAGLE_SUCCESS;

    if (categoryRatesIndex < kEigenDecompCount) {
        if (hCategoryRates[categoryRatesIndex] == NULL) {
            hCategoryRates[categoryRatesIndex] = (double*) gpu->MallocHost(sizeof(double) * kCategoryCount);
            checkHostMemory(hCategoryRates[categoryRatesIndex]);
        }

        const double* categoryRates = inCategoryRates;
        // Can keep these in double-precision until after multiplication by (double) branch-length

        memcpy(hCategoryRates[categoryRatesIndex], categoryRates, sizeof(double) * kCategoryCount);
    } else {
        returnCode = BEAGLE_ERROR_OUT_OF_RANGE;
    }

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::setCategoryRatesWithIndex\n");
#endif

    return returnCode;
}

BEAGLE_GPU_TEMPLATE
GPUPtr BeagleGPUImpl<BEAGLE_GPU_GENERIC>::allocatePatternWeights() {
    GPUPtr weights = gpu->AllocateMemory(kPaddedPatternCount * sizeof(Real));
    if (kPaddedPatternCount > kPatternCount) {
        Real* zeroes = (Real*) gpu->CallocHost(kPaddedPatternCount, sizeof(Real));
        checkHostMemory(zeroes);
        gpu->MemcpyHostToDevice(weights, zeroes, sizeof(Real) * kPaddedPatternCount);
        gpu->FreeHostMemory(zeroes);
    }
    return weights;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::setPatternWeights(const double* inPatternWeights) {

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::setPatternWeights\n");
#endif

//#ifdef DOUBLE_PRECISION
//  const double* tmpWeights = inPatternWeights;
//#else
//  Real* tmpWeights = hPatternWeightsCache;
//  MEMCNV(hPatternWeightsCache, inPatternWeights, kPatternCount, Real);
//#endif
    const Real* tmpWeights = beagleCastIfNecessary(inPatternWeights, hPatternWeightsCache, kPatternCount);

    gpu->MemcpyHostToDevice(dPatternWeights, tmpWeights,
                            sizeof(Real) * kPatternCount);

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::setPatternWeights\n");
#endif

    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::setPatternPartitions(int partitionCount,
                                                            const int* inPatternPartitions) {

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::setPatternPartitions\n");
#endif

    if (kPaddedStateCount != 4) {
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    }

    int returnCode = BEAGLE_SUCCESS;

    assert(partitionCount > 0);
    assert(inPatternPartitions != 0L);

    kPartitionCount = partitionCount;

    if (!kPartitionsInitialised) {
        hPatternPartitions = (int*) malloc(sizeof(int) * kPatternCount);
        checkHostMemory(hPatternPartitions);
    }
    if (!kPartitionsInitialised || kPartitionCount > kMaxPartitionCount) {
        if (kPartitionsInitialised) {
            free(hPatternPartitionsStartPatterns);
        }
        hPatternPartitionsStartPatterns = (int*) malloc(sizeof(int) * (kPartitionCount+1));
        checkHostMemory(hPatternPartitionsStartPatterns);
        free(hStreamIndices);
        hStreamIndices = (int*) malloc(sizeof(int) * kBufferCount * kPartitionCount);
        checkHostMemory(hStreamIndices);

        if ((kPaddedPatternCount >= BEAGLE_MULTI_GRID_MAX || kFlags & BEAGLE_FLAG_PARALLELOPS_STREAMS) && !(kFlags & BEAGLE_FLAG_PARALLELOPS_GRID)) {
            gpu->ResizeStreamCount((kTipCount/2 + 1) * kPartitionCount);
         }
    }

    memcpy(hPatternPartitions, inPatternPartitions, sizeof(int) * kPatternCount);

    bool reorderPatterns = false;
    int contiguousPartitions = 0;
    for (int i=0; i<kPatternCount; i++) {
        if (i > 0 && (hPatternPartitions[i] != hPatternPartitions[i-1])) {
            contiguousPartitions++;
        }
        if (contiguousPartitions != hPatternPartitions[i]) {
            reorderPatterns = true;
            break;
        }
    }

    if (reorderPatterns) {
        returnCode = reorderPatternsByPartition();
    } else {
        int currentPartition = hPatternPartitions[0];
        hPatternPartitionsStartPatterns[currentPartition] = 0;
        for (int i=0; i<kPatternCount; i++) {
            if (hPatternPartitions[i] != currentPartition) {
                currentPartition = hPatternPartitions[i];
                hPatternPartitionsStartPatterns[currentPartition] = i;
            }
        }
        hPatternPartitionsStartPatterns[currentPartition+1] = kPatternCount;
    }

    bool useMultiGrid = true;
    if (!kUsingMultiGrid && ((kPaddedPatternCount/kPartitionCount >= BEAGLE_MULTI_GRID_MAX && kDeviceCode == BEAGLE_CUDA_DEVICE_NVIDIA_GPU) || kFlags & BEAGLE_FLAG_PARALLELOPS_STREAMS) && !(kFlags & BEAGLE_FLAG_PARALLELOPS_GRID)) {
        useMultiGrid = false; // use streams for larger partitions on CUDA
    }

    int totalBlocks = 0;
    for (int i=0; i < kPartitionCount; i++) {
        int partitionStart = hPatternPartitionsStartPatterns[i];
        int partitionEnd = hPatternPartitionsStartPatterns[i+1];
        totalBlocks += (partitionEnd - partitionStart + kSitesPerBlock - 1) / kSitesPerBlock;
    }
    kPaddedPartitionBlocks = totalBlocks;

    if (useMultiGrid) {
        // kernels->SetupPartitioningKernelGrid(kPaddedPartitionBlocks);

        if (kUsingMultiGrid && kPaddedPartitionBlocks > kMaxPaddedPartitionBlocks) {
            #ifdef FW_OPENCL
            gpu->UnmapMemory(dPartialsPtrs, hPartialsPtrs);
            #else
            gpu->FreeHostMemory(hPartialsPtrs);
            #endif
            gpu->FreeMemory(dPartialsPtrs);
            // gpu->FreeMemory(dPartitionOffsets);
            free(hPartitionOffsets);

            allocateMultiGridBuffers();
        } else if (!kUsingMultiGrid) {
            allocateMultiGridBuffers();
            kUsingMultiGrid = true;
        }
    }

    // make sure we always allocate multi-grid buffers because of integration step
    if (!kUsingMultiGrid && !kPartitionsInitialised)
        allocateMultiGridBuffers();

    if (!kPartitionsInitialised || kPartitionCount > kMaxPartitionCount) {
        if (kPartitionsInitialised) {
            free(hPatternPartitionsStartBlocks);
        }
        hPatternPartitionsStartBlocks = (int*) malloc(sizeof(int) * (kPartitionCount+1));
        checkHostMemory(hPatternPartitionsStartBlocks);

    }

    int blockIndex = 0;
    for (int i=0; i < kPartitionCount; i++) {
        hPatternPartitionsStartBlocks[i] = blockIndex;
        int partitionStart = hPatternPartitionsStartPatterns[i];
        int partitionEnd = hPatternPartitionsStartPatterns[i+1];
        int partitionBlocks = (partitionEnd - partitionStart) / kSitesPerBlock;
        for (int j=0; j < partitionBlocks; j++) {
            int blockStart = partitionStart + j*kSitesPerBlock;
            hPartitionOffsets[blockIndex*2    ] = blockStart;
            hPartitionOffsets[blockIndex*2 + 1] = blockStart + kSitesPerBlock;
            blockIndex++;
        }
        int partitionRemainder = (partitionEnd - partitionStart) % kSitesPerBlock;
        if (partitionRemainder != 0) {
            int blockStart = partitionStart + partitionBlocks*kSitesPerBlock;
            hPartitionOffsets[blockIndex*2    ] = blockStart;
            hPartitionOffsets[blockIndex*2 + 1] = blockStart + partitionRemainder;
            blockIndex++;
        }
    }
    hPatternPartitionsStartBlocks[kPartitionCount] = blockIndex;

    // always using 'multi-grid' approach to root integration
    int totalIntegrateBlocks = 0;
    for (int i=0; i < kPartitionCount; i++) {
        int partitionStart = hPatternPartitionsStartPatterns[i];
        int partitionEnd = hPatternPartitionsStartPatterns[i+1];
        totalIntegrateBlocks += (partitionEnd - partitionStart + kSitesPerIntegrateBlock - 1) / kSitesPerIntegrateBlock;
    }
    kPaddedPartitionIntegrateBlocks = totalIntegrateBlocks;
    if (!kPartitionsInitialised || kPaddedPartitionIntegrateBlocks > kMaxPaddedPartitionIntegrateBlocks) {
        if (kPartitionsInitialised) {
            free(hIntegratePartitionOffsets);
        }
        hIntegratePartitionOffsets = (unsigned int*) malloc(sizeof(unsigned int) * kPaddedPartitionIntegrateBlocks * 2);
        checkHostMemory(hIntegratePartitionOffsets);
    }
    if (!kPartitionsInitialised || kPartitionCount > kMaxPartitionCount) {
        if (kPartitionsInitialised) {
            free(hIntegratePartitionsStartBlocks);
        }
        hIntegratePartitionsStartBlocks = (int*) malloc(sizeof(int) * (kPartitionCount+1));
        checkHostMemory(hIntegratePartitionsStartBlocks);
    }
    blockIndex = 0;
    for (int i=0; i < kPartitionCount; i++) {
        hIntegratePartitionsStartBlocks[i] = blockIndex;
        int partitionStart = hPatternPartitionsStartPatterns[i];
        int partitionEnd = hPatternPartitionsStartPatterns[i+1];
        int partitionBlocks = (partitionEnd - partitionStart) / kSitesPerIntegrateBlock;
        for (int j=0; j < partitionBlocks; j++) {
            int blockStart = partitionStart + j*kSitesPerIntegrateBlock;
            hIntegratePartitionOffsets[blockIndex*2    ] = blockStart;
            hIntegratePartitionOffsets[blockIndex*2 + 1] = blockStart + kSitesPerIntegrateBlock;
            blockIndex++;
        }
        int partitionRemainder = (partitionEnd - partitionStart) % kSitesPerIntegrateBlock;
        if (partitionRemainder != 0) {
            int blockStart = partitionStart + partitionBlocks*kSitesPerIntegrateBlock;
            hIntegratePartitionOffsets[blockIndex*2    ] = blockStart;
            hIntegratePartitionOffsets[blockIndex*2 + 1] = blockStart + partitionRemainder;
            blockIndex++;
        }
    }
    hIntegratePartitionsStartBlocks[kPartitionCount] = blockIndex;

    if (kPartitionCount > kMaxPartitionCount) {
        kMaxPartitionCount = kPartitionCount;
    }
    if (kPaddedPartitionBlocks > kMaxPaddedPartitionBlocks) {
        kMaxPaddedPartitionBlocks = kPaddedPartitionBlocks;
    }
    if (kPaddedPartitionIntegrateBlocks > kMaxPaddedPartitionIntegrateBlocks) {
        kMaxPaddedPartitionIntegrateBlocks = kPaddedPartitionIntegrateBlocks;
    }
    kPartitionsInitialised = true;

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::setPatternPartitions\n");
#endif

    return returnCode;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::reorderPatternsByPartition() {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::reorderPatternsByPartition\n");
#endif
    size_t newOrderSize = kPatternCount * sizeof(int);
    size_t tipOffsetsSize = (kTipCount * 2) * sizeof(int);

    if (!kPatternsReordered) {
        hPatternsNewOrder = (int*) malloc(newOrderSize);
        dPatternsNewOrder = gpu->AllocateMemory(newOrderSize);

        int* hTipTypes = (int*) calloc(sizeof(int), kTipCount);
        dTipTypes = gpu->AllocateMemory(kTipCount * sizeof(int));

        dStatesSort = (GPUPtr*) calloc(sizeof(GPUPtr), kTipCount);

        size_t ptrIncrementStates = gpu->AlignMemOffset(kPaddedPatternCount * sizeof(int));
        int lastCompactBufferIndex = kCompactBufferCount - 1;
        if (kCompactBufferCount > 0) {
            dStatesSortOrigin = gpu->AllocateMemory(kCompactBufferCount * ptrIncrementStates);
        } else {
            dStatesSortOrigin = (GPUPtr) NULL;
        }

        int internalBufferIndex = kTipCount;

        hTipOffsets = (int*) calloc(sizeof(int), kTipCount*2);
        for (int i=0; i < kTipCount; i++) {
            if (dStates[i]) {
                hTipTypes[i] = 1;

                hTipOffsets[i] = hStatesOffsets[i];
                dStatesSort[i] = createSubPointer(dStatesSortOrigin,
                                                  ptrIncrementStates * lastCompactBufferIndex,
                                                  ptrIncrementStates);
                hTipOffsets[i+kTipCount] = kIndexOffsetStates * lastCompactBufferIndex;
                lastCompactBufferIndex--;
            } else {
                hTipOffsets[i] = hPartialsOffsets[i];
                hTipOffsets[i+kTipCount] = hPartialsOffsets[internalBufferIndex];
                internalBufferIndex++;
            }
        }

        dTipOffsets  = gpu->AllocateMemory(tipOffsetsSize);
        gpu->MemcpyHostToDevice(dTipOffsets, hTipOffsets, tipOffsetsSize);

        dPatternWeightsSort = allocatePatternWeights();

        gpu->MemcpyHostToDevice(dTipTypes, hTipTypes, kTipCount * sizeof(int));
        free(hTipTypes);
    } else {
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    }

    int* partitionSizes = (int*) malloc(kPartitionCount * sizeof(int));

    for (int i=0; i < kPartitionCount; i++) {
        hPatternPartitionsStartPatterns[i] = 0;
        partitionSizes[i] = 0;
    }

    for (int i=0; i < kPatternCount; i++) {
         hPatternsNewOrder[i] = partitionSizes[hPatternPartitions[i]]++;
    }

    for (int i=0; i < kPartitionCount; i++) {
        for (int j=0; j < i; j++) {
            hPatternPartitionsStartPatterns[i] += partitionSizes[j];
        }
    }
    hPatternPartitionsStartPatterns[kPartitionCount] = kPatternCount;

    for (int i=0; i < kPatternCount; i++) {
        hPatternsNewOrder[i] += hPatternPartitionsStartPatterns[hPatternPartitions[i]];
    }


    int currentPattern = 0;
    for (int i=0; i < kPartitionCount; i++) {
        for (int j=0; j < partitionSizes[i]; j++) {
            hPatternPartitions[currentPattern++] = i;
        }
    }

    gpu->MemcpyHostToDevice(dPatternsNewOrder, hPatternsNewOrder, newOrderSize);

    kernels->ReorderPatterns(dPartialsOrigin, dStatesOrigin, dStatesSortOrigin,
                             dTipOffsets, dTipTypes, dPatternsNewOrder,
                             dPatternWeights, dPatternWeightsSort,
                             kPatternCount, kPaddedPatternCount, kTipCount);

    int ibIndex = kTipCount;
    for (int i=0; i < kTipCount; i++) {
        if (dStates[i]) {
            GPUPtr tmpState      = dStates[i];

            dStates[i]           = dStatesSort[i];
            hStatesOffsets[i]    = hTipOffsets[i+kTipCount];

            dStatesSort[i]         = tmpState;
        } else {
            GPUPtr tmpPartial    = dPartials[i];

            dPartials[i]         = dPartials[ibIndex];
            hPartialsOffsets[i]  = hTipOffsets[i+kTipCount];

            dPartials[ibIndex]   = tmpPartial;
            hPartialsOffsets[ibIndex] = hTipOffsets[i];
            ibIndex++;
        }
        int tmpOffset            = hTipOffsets[i];
        hTipOffsets[i]           = hTipOffsets[i+kTipCount];
        hTipOffsets[i+kTipCount] = tmpOffset;
    }
    gpu->MemcpyHostToDevice(dTipOffsets, hTipOffsets, tipOffsetsSize);

    GPUPtr tmpPtr = dStatesOrigin;
    dStatesOrigin = dStatesSortOrigin;
    dStatesSortOrigin = tmpPtr;

    tmpPtr = dPatternWeights;
    dPatternWeights = dPatternWeightsSort;
    dPatternWeightsSort = tmpPtr;

    free(partitionSizes);

    kPatternsReordered = true;

#ifdef BEAGLE_DEBUG_SYNCH
    gpu->SynchronizeHost();
#endif

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving BeagleGPUImpl::reorderPatternsByPartition\n");
#endif

    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::getTransitionMatrix(int matrixIndex,
                                       double* outMatrix) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::getTransitionMatrix\n");
#endif

    if (!isDenseMatrix(matrixIndex)) // out of range, or (spectral) never written densely
        return BEAGLE_ERROR_OUT_OF_RANGE;

    gpu->MemcpyDeviceToHost(hMatrixCache, dMatrices[matrixIndex], sizeof(Real) * kMatrixSize * kCategoryCount);

    double* outMatrixOffset = outMatrix;
    Real* tmpRealMatrixOffset = hMatrixCache;

    for (int l = 0; l < kCategoryCount; l++) {

        transposeSquareMatrix(tmpRealMatrixOffset, kPaddedStateCount);

        for (int i = 0; i < kStateCount; i++) {
//#ifdef DOUBLE_PRECISION
//            memcpy(outMatrixOffset, tmpRealMatrixOffset, sizeof(Real) * kStateCount);
//#else
//            MEMCNV(outMatrixOffset, tmpRealMatrixOffset, kStateCount, double);
//#endif
            beagleMemCpy(outMatrixOffset, tmpRealMatrixOffset, kStateCount);
            tmpRealMatrixOffset += kPaddedStateCount;
            outMatrixOffset += kStateCount;
        }
        tmpRealMatrixOffset += (kPaddedStateCount - kStateCount) * kPaddedStateCount;
    }

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::getTransitionMatrix\n");
#endif

    BEAGLE_GPU_RETURN_IF_LOST();
    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::setTransitionMatrix(int matrixIndex,
                                       const double* inMatrix,
                                       double paddedValue) {

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::setTransitionMatrix\n");
#endif

    int returnCode = setMatrixBufferImpl(matrixIndex, inMatrix, paddedValue, true);

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::setTransitionMatrix\n");
#endif

    return returnCode;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::setDifferentialMatrix(int matrixIndex,
                                       const double* inMatrix) {

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::setDifferentialMatrix\n");
#endif

    int returnCode = setMatrixBufferImpl(matrixIndex, inMatrix, 0.0, !kUsingAutoTranspose);

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::setDifferentialMatrix\n");
#endif

    return returnCode;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::setMatrixBufferImpl(int matrixIndex,
                                       const double* inMatrix,
                                       double paddedValue,
                                       bool transpose) {

    if (matrixIndex < 0 || matrixIndex >= kMatrixCount)
        return BEAGLE_ERROR_OUT_OF_RANGE;
    if (denseMatricesOnDemand()) {
        int poolCode = ensureDenseMatrixPool();
        if (poolCode != BEAGLE_SUCCESS)
            return poolCode;
        hDenseWritten[matrixIndex] = true;
    }

    const double* inMatrixOffset = inMatrix;
    Real* tmpRealMatrixOffset = hMatrixCache;

    for (int l = 0; l < kCategoryCount; l++) {
        Real* transposeOffset = tmpRealMatrixOffset;

        for (int i = 0; i < kStateCount; i++) {
            beagleMemCpy(tmpRealMatrixOffset, inMatrixOffset, kStateCount);
            tmpRealMatrixOffset += kPaddedStateCount;
            inMatrixOffset += kStateCount;
        }

        if (transpose) {
            transposeSquareMatrix(transposeOffset, kPaddedStateCount);
        }
        tmpRealMatrixOffset += (kPaddedStateCount - kStateCount) * kPaddedStateCount;
    }

    // Copy to GPU device
    gpu->MemcpyHostToDevice(dMatrices[matrixIndex], hMatrixCache,
                            sizeof(Real) * kMatrixSize * kCategoryCount);

    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::setTransitionMatrices(const int* matrixIndices,
                                         const double* inMatrices,
                                         const double* paddedValues,
                                         int count) {

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::setTransitionMatrices\n");
#endif

    for (int k = 0; k < count; k++) { // all or nothing
        if (matrixIndices[k] < 0 || matrixIndices[k] >= kMatrixCount)
            return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    if (denseMatricesOnDemand() && count > 0) { // an empty batch writes nothing, so allocates nothing
        int poolCode = ensureDenseMatrixPool();
        if (poolCode != BEAGLE_SUCCESS)
            return poolCode;
        for (int k = 0; k < count; k++)
            hDenseWritten[matrixIndices[k]] = true;
    }

#ifdef FW_OPENCL
    // one write per matrix: dMatrices[i] spans one matrix, and the stride between matrices may be padded
    const int maxLumpedMatricesCount = 1;
#else
    const int maxLumpedMatricesCount = BEAGLE_CACHED_MATRICES_COUNT;
#endif

    int k = 0;
    while (k < count) {
        const double* inMatrixOffset = inMatrices + k*kStateCount*kStateCount*kCategoryCount;
        Real* tmpRealMatrixOffset = hMatrixCache;
        int lumpedMatricesCount = 0;
        int matrixIndex = matrixIndices[k];

        do {
            for (int l = 0; l < kCategoryCount; l++) {
                Real* transposeOffset = tmpRealMatrixOffset;

                for (int i = 0; i < kStateCount; i++) {
//        #ifdef DOUBLE_PRECISION
//                    memcpy(tmpRealMatrixOffset, inMatrixOffset, sizeof(Real) * kStateCount);
//        #else
//                    MEMCNV(tmpRealMatrixOffset, inMatrixOffset, kStateCount, Real);
//        #endif
                    beagleMemCpy(tmpRealMatrixOffset, inMatrixOffset, kStateCount);
                    tmpRealMatrixOffset += kPaddedStateCount;
                    inMatrixOffset += kStateCount;
                }

                transposeSquareMatrix(transposeOffset, kPaddedStateCount);
                tmpRealMatrixOffset += (kPaddedStateCount - kStateCount) * kPaddedStateCount;
            }

            lumpedMatricesCount++;
            k++;
        } while ((k < count) && (matrixIndices[k] == matrixIndices[k-1] + 1) && (lumpedMatricesCount < maxLumpedMatricesCount));

        // Copy to GPU device
        gpu->MemcpyHostToDevice(dMatrices[matrixIndex], hMatrixCache,
                                sizeof(Real) * kMatrixSize * kCategoryCount * lumpedMatricesCount);

    }

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::setTransitionMatrices\n");
#endif

    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::convolveTransitionMatrices(const int* firstIndices,
        const int* secondIndices,
        const int* resultIndices,
        int matrixCount) {

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t Entering BeagleGPUImpl::convolveTransitionMatrices \n");
#endif

    int returnCode = BEAGLE_SUCCESS;

    if (matrixCount > 0) {

        for(int u = 0; u < matrixCount; u++) {
            if(firstIndices[u] == resultIndices[u] || secondIndices[u] == resultIndices[u]) {

#ifdef BEAGLE_DEBUG_FLOW
                fprintf(stderr, "In-place convolution is not allowed \n");
#endif

                returnCode = BEAGLE_ERROR_GENERAL;
                break;

            }//END: overwrite check
        }//END: u loop

        int totalMatrixCount = matrixCount * kCategoryCount;

        int ptrIndex = 0;
        int indexOffset = kIndexOffsetMat; // the (possibly padded) stride of the matrix pool
        int categoryOffset = kMatrixSize;

        for (int i = 0; i < matrixCount; i++) {
            for (int j = 0; j < kCategoryCount; j++) {

                hPtrQueue[ptrIndex] = firstIndices[i] * indexOffset + j * categoryOffset;
                hPtrQueue[ptrIndex + totalMatrixCount] = secondIndices[i] * indexOffset + j * categoryOffset;
                hPtrQueue[ptrIndex + totalMatrixCount*2] = resultIndices[i] * indexOffset + j * categoryOffset;

                ptrIndex++;

            }//END: kCategoryCount loop
        }//END: matrices count loop

        gpu->MemcpyHostToDevice(dPtrQueue, hPtrQueue, sizeof(unsigned int) * totalMatrixCount * 3);

        kernels->ConvolveTransitionMatrices(dMatricesOrigin, dPtrQueue, totalMatrixCount);

    }//END: count check

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t Leaving BeagleGPUImpl::convolveTransitionMatrices \n");
#endif

    return returnCode;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::addTransitionMatrices(const int* firstIndices,
                                                             const int* secondIndices,
                                                             const int* resultIndices,
                                                             int matrixCount) {
    return BEAGLE_ERROR_NO_IMPLEMENTATION;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::transposeTransitionMatrices(
        const int* inputIndices,
        const int* resultIndices,
        int matrixCount) {

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t Entering BeagleGPUImpl::transposeTransitionMatrices \n");
#endif

//    if (kPaddedStateCount == 4) {
//#ifdef BEAGLE_DEBUG_FLOW
//        fprintf(stderr, "Transposition not necessary for 4-state-count models.\n");
//#endif
//        return BEAGLE_ERROR_NO_IMPLEMENTATION;
//    }

    if (matrixCount > 0) {

        for (int u = 0; u < matrixCount; u++) {
            if (inputIndices[u] == resultIndices[u]) {

#ifdef BEAGLE_DEBUG_FLOW
                fprintf(stderr, "In-place transposition is not allowed.\n");
#endif

                return BEAGLE_ERROR_GENERAL;
            }
        }

        int totalMatrixCount = matrixCount * kCategoryCount;

        int ptrIndex = 0;
        int indexOffset = kIndexOffsetMat; // the (possibly padded) stride of the matrix pool
        int categoryOffset = kMatrixSize;

        for (int i = 0; i < matrixCount; i++) {
            for (int j = 0; j < kCategoryCount; j++) {

                hPtrQueue[ptrIndex] = inputIndices[i] * indexOffset + j * categoryOffset;
                hPtrQueue[ptrIndex + totalMatrixCount] = resultIndices[i] * indexOffset + j * categoryOffset;

                ptrIndex++;
            }
        }

        gpu->MemcpyHostToDevice(dPtrQueue, hPtrQueue, sizeof(unsigned int) * totalMatrixCount * 2);

        kernels->TransposeTransitionMatrices(dMatricesOrigin, dPtrQueue, totalMatrixCount);
    }

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t Leaving BeagleGPUImpl::transposeTransitionMatrices \n");
#endif

    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::updateTransitionMatricesGrad(const int* probabilityIndices,
                                     const double* edgeLengths,
                                     int count) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::updateTransitionMatricesGrad\n");
#endif
    if (!kGradBuffersAllocated) {
        return BEAGLE_ERROR_GENERAL;
    }

    for (int u = 0; u < count; u++) {
        hEdgeLengthsGrad[probabilityIndices[u]] = (Real) edgeLengths[u];
    }

    gpu->MemcpyHostToDevice(dEdgeLengthsGrad, hEdgeLengthsGrad, sizeof(Real) * kMatrixCount);

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::updateTransitionMatricesGrad\n");
#endif
    return BEAGLE_SUCCESS;
}


BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::updateTransitionMatrices(int eigenIndex,
                                            const int* probabilityIndices,
                                            const int* firstDerivativeIndices,
                                            const int* secondDerivativeIndices,
                                            const double* edgeLengths,
                                            int count) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr,"\tEntering BeagleGPUImpl::updateTransitionMatrices\n");
#endif

    recordAdjointBranches(NULL, eigenIndex, NULL, probabilityIndices, edgeLengths, count);

    if (hEdgeLengthsGrad != NULL) {
        for (int u = 0; u < count; u++) {
            hEdgeLengthsGrad[probabilityIndices[u]] = (Real) edgeLengths[u];
        }
        if (kGradBuffersAllocated) {
            gpu->MemcpyHostToDevice(dEdgeLengthsGrad, hEdgeLengthsGrad, sizeof(Real) * kMatrixCount);
        }
    }

    if (kAdjointGradMode && kAdjointGradBuffersAllocated
            && kForwardSlabPipelineEnabled
            && firstDerivativeIndices == NULL
            && secondDerivativeIndices == NULL) {
#ifdef BEAGLE_DEBUG_FLOW
        fprintf(stderr,
            "\tLeaving  BeagleGPUImpl::updateTransitionMatrices "
            "(slab+adjoint skip, count=%d)\n", count);
#endif
        return BEAGLE_SUCCESS;
    }

    if (count > 0) {
        // TODO: improve performance of calculation of derivatives
        int totalCount = 0;

        int categoryOffset = kMatrixSize;

        const double* categoryRates = hCategoryRates[0];

        if (firstDerivativeIndices == NULL && secondDerivativeIndices == NULL) {
            for (int i = 0; i < count; i++) {
                for (int j = 0; j < kCategoryCount; j++) {
                    hPtrQueue[totalCount] = probabilityIndices[i] * kIndexOffsetMat + j * categoryOffset;
                    hDistanceQueue[totalCount] = (Real) (edgeLengths[i] * categoryRates[j]);
                    totalCount++;
                }
            }

            gpu->MemcpyHostToDevice(dPtrQueue, hPtrQueue, sizeof(unsigned int) * totalCount);
            gpu->MemcpyHostToDevice(dDistanceQueue, hDistanceQueue, sizeof(Real) * totalCount);

            // Set-up and call GPU kernel
            kernels->GetTransitionProbabilitiesSquare(dMatricesOrigin, dPtrQueue, dEvec[eigenIndex], dIevc[eigenIndex],
                                                      dEigenValues[eigenIndex], dDistanceQueue, totalCount);
        } else if (secondDerivativeIndices == NULL) {

            totalCount = count * kCategoryCount;
            int ptrIndex = 0;
            for (int i = 0; i < count; i++) {
                for (int j = 0; j < kCategoryCount; j++) {
                    hPtrQueue[ptrIndex] = probabilityIndices[i] * kIndexOffsetMat + j * categoryOffset;
                    hPtrQueue[ptrIndex + totalCount] = firstDerivativeIndices[i] * kIndexOffsetMat + j * categoryOffset;
                    hDistanceQueue[ptrIndex] = (Real) (edgeLengths[i]);
                    hDistanceQueue[ptrIndex + totalCount] = (Real) (categoryRates[j]);
                    ptrIndex++;
                }
            }

            gpu->MemcpyHostToDevice(dPtrQueue, hPtrQueue, sizeof(unsigned int) * totalCount * 2);
            gpu->MemcpyHostToDevice(dDistanceQueue, hDistanceQueue, sizeof(Real) * totalCount * 2);

            kernels->GetTransitionProbabilitiesSquareFirstDeriv(dMatricesOrigin, dPtrQueue, dEvec[eigenIndex], dIevc[eigenIndex],
                                                                 dEigenValues[eigenIndex], dDistanceQueue, totalCount);

        } else {
            totalCount = count * kCategoryCount;
            int ptrIndex = 0;
            for (int i = 0; i < count; i++) {
                for (int j = 0; j < kCategoryCount; j++) {
                    hPtrQueue[ptrIndex] = probabilityIndices[i] * kIndexOffsetMat + j * categoryOffset;
                    hPtrQueue[ptrIndex + totalCount] = firstDerivativeIndices[i] * kIndexOffsetMat + j * categoryOffset;
                    hPtrQueue[ptrIndex + totalCount*2] = secondDerivativeIndices[i] * kIndexOffsetMat + j * categoryOffset;
                                    hDistanceQueue[ptrIndex] = (Real) (edgeLengths[i]);
                    hDistanceQueue[ptrIndex + totalCount] = (Real) (categoryRates[j]);
                    ptrIndex++;
                }
            }

            gpu->MemcpyHostToDevice(dPtrQueue, hPtrQueue, sizeof(unsigned int) * totalCount * 3);
            gpu->MemcpyHostToDevice(dDistanceQueue, hDistanceQueue, sizeof(Real) * totalCount * 2);

            kernels->GetTransitionProbabilitiesSquareSecondDeriv(dMatricesOrigin, dPtrQueue, dEvec[eigenIndex], dIevc[eigenIndex],
                                                      dEigenValues[eigenIndex], dDistanceQueue, totalCount);
        }

#ifdef FW_OPENCL
            // todo: unclear why this is necessary to fix numerical instability, investigate further
            if (kDeviceCode == BEAGLE_OPENCL_DEVICE_AMD_GPU && kStateCount != 4) {
                gpu->SynchronizeHost();
            }
#endif

    #ifdef BEAGLE_DEBUG_VALUES
        Real r = 0;
        for (int i = 0; i < count; i++) {
            fprintf(stderr, "dMatrices[probabilityIndices[%d]]  (hDQ = %1.5e, eL = %1.5e) =\n", i,hDistanceQueue[i], edgeLengths[i]);
            gpu->PrintfDeviceVector(dMatrices[probabilityIndices[i]], kMatrixSize * kCategoryCount, r);
            for(int j=0; j<kCategoryCount; j++)
                fprintf(stderr, " %1.5f",categoryRates[j]);
            fprintf(stderr,"\n");
        }
    #endif

    #ifdef BEAGLE_DEBUG_SYNCH
        gpu->SynchronizeHost();
    #endif
    }

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::updateTransitionMatrices\n");
#endif

    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::updateTransitionMatricesWithModelCategories(int* eigenIndices,
                                            const int* probabilityIndices,
                                            const int* firstDerivativeIndices,
                                            const int* secondDerivativeIndices,
                                            const double* edgeLengths,
                                            int count) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr,"\tEntering BeagleGPUImpl::updateTransitionMatrices\n");
#endif

    const std::vector<int> none(count > 0 ? count : 0, -1);   // an eigen decomposition per category: no adjoint
    recordAdjointBranches(none.data(), -1, NULL, probabilityIndices, edgeLengths, count);

    if (count > 0) {
        // TODO: improve performance of calculation of derivatives and of model cats

        int categoryOffset = kMatrixSize;

        if (firstDerivativeIndices == NULL && secondDerivativeIndices == NULL) {
            for (int i = 0; i < count; i++) {
                hDistanceQueue[i] = (Real) (edgeLengths[i]);
            }
            gpu->MemcpyHostToDevice(dDistanceQueue, hDistanceQueue, sizeof(Real) * count);

            for (int j = 0; j < kCategoryCount; j++) {
                for (int i = 0; i < count; i++) {
                    hPtrQueue[i] = probabilityIndices[i] * kIndexOffsetMat + j * categoryOffset;
                }
                gpu->MemcpyHostToDevice(dPtrQueue, hPtrQueue, sizeof(unsigned int) * count);

                int eigenIndex = eigenIndices[j];
                // Set-up and call GPU kernel
                kernels->GetTransitionProbabilitiesSquare(dMatricesOrigin, dPtrQueue, dEvec[eigenIndex], dIevc[eigenIndex],
                                                          dEigenValues[eigenIndex], dDistanceQueue, count);
            }

        } else if (secondDerivativeIndices == NULL) {

            for (int i = 0; i < count; i++) {
                hDistanceQueue[i] = (Real) (edgeLengths[i]);
                hDistanceQueue[i + count] = (Real) 1.0;
            }
            gpu->MemcpyHostToDevice(dDistanceQueue, hDistanceQueue, sizeof(Real) * count * 2);

            for (int j = 0; j < kCategoryCount; j++) {
                for (int i = 0; i < count; i++) {
                    hPtrQueue[i] = probabilityIndices[i] * kIndexOffsetMat + j * categoryOffset;
                    hPtrQueue[i + count] = firstDerivativeIndices[i] * kIndexOffsetMat + j * categoryOffset;
                }
                gpu->MemcpyHostToDevice(dPtrQueue, hPtrQueue, sizeof(unsigned int) * count * 2);

                int eigenIndex = eigenIndices[j];
                // Set-up and call GPU kernel
                kernels->GetTransitionProbabilitiesSquareFirstDeriv(dMatricesOrigin, dPtrQueue, dEvec[eigenIndex], dIevc[eigenIndex],
                                                          dEigenValues[eigenIndex], dDistanceQueue, count);
            }

        } else {

            for (int i = 0; i < count; i++) {
                hDistanceQueue[i] = (Real) (edgeLengths[i]);
                hDistanceQueue[i + count] = (Real) 1.0;
            }
            gpu->MemcpyHostToDevice(dDistanceQueue, hDistanceQueue, sizeof(Real) * count * 2);

            for (int j = 0; j < kCategoryCount; j++) {
                for (int i = 0; i < count; i++) {
                    hPtrQueue[i] = probabilityIndices[i] * kIndexOffsetMat + j * categoryOffset;
                    hPtrQueue[i + count] = firstDerivativeIndices[i] * kIndexOffsetMat + j * categoryOffset;
                    hPtrQueue[i + count*2] = secondDerivativeIndices[i] * kIndexOffsetMat + j * categoryOffset;
                }
                gpu->MemcpyHostToDevice(dPtrQueue, hPtrQueue, sizeof(unsigned int) * count * 3);

                int eigenIndex = eigenIndices[j];
                // Set-up and call GPU kernel
                kernels->GetTransitionProbabilitiesSquareSecondDeriv(dMatricesOrigin, dPtrQueue, dEvec[eigenIndex], dIevc[eigenIndex],
                                                          dEigenValues[eigenIndex], dDistanceQueue, count);
            }
        }

#ifdef FW_OPENCL
            // todo: unclear why this is necessary to fix numerical instability, investigate further
            if (kDeviceCode == BEAGLE_OPENCL_DEVICE_AMD_GPU && kStateCount != 4) {
                gpu->SynchronizeHost();
            }
#endif

    #ifdef BEAGLE_DEBUG_VALUES
        Real r = 0;
        for (int i = 0; i < count; i++) {
            fprintf(stderr, "dMatrices[probabilityIndices[%d]]  (hDQ = %1.5e, eL = %1.5e) =\n", i,hDistanceQueue[i], edgeLengths[i]);
            gpu->PrintfDeviceVector(dMatrices[probabilityIndices[i]], kMatrixSize * kCategoryCount, r);
            for(int j=0; j<kCategoryCount; j++)
                fprintf(stderr, " %1.5f",categoryRates[j]);
            fprintf(stderr,"\n");
        }
    #endif

    #ifdef BEAGLE_DEBUG_SYNCH
        gpu->SynchronizeHost();
    #endif
    }

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::updateTransitionMatrices\n");
#endif

    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::updateTransitionMatricesWithMultipleModels(const int* eigenIndices,
                                                                                  const int* categoryRateIndices,
                                                                                  const int* probabilityIndices,
                                                                                  const int* firstDerivativeIndices,
                                                                                  const int* secondDerivativeIndices,
                                                                                  const double* edgeLengths,
                                                                                  int count) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::updateTransitionMatricesWithMultipleModels\n");
#endif

    recordAdjointBranches(eigenIndices, 0, categoryRateIndices, probabilityIndices, edgeLengths, count);

    int returnCode = BEAGLE_SUCCESS;

    if (count > 0) {
        int totalCount = 0;

        int categoryOffset = kMatrixSize;

        if (firstDerivativeIndices == NULL && secondDerivativeIndices == NULL) {
            for (int i = 0; i < count; i++) {
                const double* categoryRates = hCategoryRates[categoryRateIndices[i]];
                for (int j = 0; j < kCategoryCount; j++) {
                    hPtrQueue[totalCount*3] = probabilityIndices[i] * kIndexOffsetMat + j * categoryOffset;
                    hPtrQueue[totalCount*3 + 1] = eigenIndices[i] * kEvecOffset;
                    hPtrQueue[totalCount*3 + 2] = eigenIndices[i] * kEvalOffset;
                    hDistanceQueue[totalCount] = (Real) (edgeLengths[i] * categoryRates[j]);
                    totalCount++;
                }
            }

            gpu->MemcpyHostToDevice(dPtrQueue, hPtrQueue, sizeof(unsigned int) * totalCount * 3);
            gpu->MemcpyHostToDevice(dDistanceQueue, hDistanceQueue, sizeof(Real) * totalCount);

            // Set-up and call GPU kernel
            kernels->GetTransitionProbabilitiesSquareMulti(dMatricesOrigin, dPtrQueue,
                                                           dEvecOrigin, dIevcOrigin,
                                                           dEigenValuesOrigin,
                                                           dDistanceQueue, totalCount);

        } else {
            returnCode = BEAGLE_ERROR_NO_IMPLEMENTATION;
        }

    #ifdef BEAGLE_DEBUG_SYNCH
        gpu->SynchronizeHost();
    #endif
    }

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::updateTransitionMatricesWithMultipleModels\n");
#endif

    return returnCode;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::updatePartials(const int* operations,
                                                      int operationCount,
                                                      int cumulativeScalingIndex,
                                                      BeaglePartialsType partialsType) {

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::updatePartials\n");
#endif

    bool byPartition = false;
    int returnCode = upPartials(byPartition,
                                operations,
                                operationCount,
                                cumulativeScalingIndex,
                                partialsType);

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::updatePartials\n");
#endif

    return returnCode;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::updatePrePartials(const int *operations,
                                                         int count,
                                                         int cumulativeScaleIndex,
                                                         BeaglePartialsType partialsType) {

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::updatePrePartials\n");
#endif

    int returnCode = BEAGLE_ERROR_GENERAL;

    bool byPartition = false;
    returnCode = upPrePartials(byPartition, operations, count, cumulativeScaleIndex, partialsType);

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::updatePrePartials\n");
#endif

    return returnCode;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::allocateBastaBuffers(int bufferCount,
                                     int bufferLength, int partialsCount, int initial, int numThreads) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::allocateBastaBuffers\n");
#endif

    // a regrow (initial == 0) or a repeated initial allocation replaces buffers that the captured CUDA graphs and
    // the uploaded operation queue refer to, and frees the old ones first
    const bool replacing = (initial == 0 || kBastaBuffersAllocated);
    if (replacing) {
        if (kForwardGraphExec != NULL) {
            gpu->DestroyGraph(kForwardGraphExec);
            kForwardGraphExec = NULL;
        }
        kForwardGraphValid = false;
        kForwardGraphFingerprint = 0;
        kForwardGraphIntervalCount = 0;
        kForwardGraphOperationCount = 0;
        if (kForwardSlabGraphExec != NULL) {
            gpu->DestroyGraph(kForwardSlabGraphExec);
            kForwardSlabGraphExec = NULL;
        }
        kForwardSlabGraphValid = false;
        kForwardSlabGraphFingerprint = 0;
        kForwardSlabGraphIntervalCount = 0;
        kForwardSlabGraphNumEvBlocks = -1;
        if (kAdjointGraphExec != NULL) {
            gpu->DestroyGraph(kAdjointGraphExec);
            kAdjointGraphExec = NULL;
        }
        kAdjointGraphValid = false;
        kAdjointGraphFingerprint = 0;
        kAdjointGraphIntervalCount = 0;
        kAdjointGraphNumEvBlocks = -1;
        kBastaOpsUploaded = false;
        kBastaOpsCount = 0;
    }
    kBastaBuffersAllocated = true;

     if (partialsCount > kBufferCount || initial == 1) {
            if (initial == 0) {

            // the partials pool, its handles and the arrays sized by the buffer count grow as in
            // beagleEnsureBufferCounts, with the pool's bookkeeping (registered sub-buffers, capacity); through
            // growBufferCounts, since ensureBufferCounts refuses an instance that has BASTA buffers
            int returnCode = growBufferCounts(partialsCount - kCompactBufferCount, 0, 0);
            if (returnCode != BEAGLE_SUCCESS)
                return returnCode;
            }
            if (replacing) {

                if (dBastaOperationQueue != (GPUPtr)NULL) {
                    gpu->FreeMemory(dBastaOperationQueue);
                    dBastaOperationQueue = (GPUPtr)NULL;
                }


                if (hBastaOperationQueue != NULL) {
                    gpu->FreeHostMemory(hBastaOperationQueue);
                    hBastaOperationQueue = NULL;
                }
            }

            hBastaOperationQueue = (int*) gpu->CallocHost(sizeof(int), kBufferCount * 8);

            dBastaOperationQueue = gpu->AllocateMemory(kBufferCount * 8 * sizeof(int));
        }

        if (bufferLength > kCoalescentBufferLength || initial == 1) {
            kCoalescentBufferLength = bufferLength;
            kBastaIntervalBlockCount = kCoalescentBufferLength / kSumAcrossBlockSize + 1;
            if (replacing) {
                if (dCoalescentBuffers != (GPUPtr)NULL) {
                    gpu->FreeMemory(dCoalescentBuffers);
                    dCoalescentBuffers = (GPUPtr)NULL;
                }
                if (dBastaDistance != (GPUPtr)NULL) {
                    gpu->FreeMemory(dBastaDistance);
                    dBastaDistance = (GPUPtr)NULL;
                }
                if (dBastaMemory != (GPUPtr)NULL) {
                    gpu->FreeMemory(dBastaMemory);
                    dBastaMemory = (GPUPtr)NULL;
                }

                if (dBastaLogL != (GPUPtr)NULL) {
                    gpu->FreeMemory(dBastaLogL);
                    dBastaLogL = (GPUPtr)NULL;
                }

                if (hBastaLogL != NULL) {
                    gpu->FreeHostMemory(hBastaLogL);
                    hBastaLogL =NULL;
                }
#ifdef FW_OPENCL
                if (hBastaDistance != NULL) {
                    gpu->FreeHostMemory(hBastaDistance);
                    hBastaDistance = NULL;
                }

                if (hBastazeroes != NULL) {
                    gpu->FreeHostMemory(hBastazeroes);
                    hBastazeroes = NULL;
                }
#else
                if (hBastaDistance != NULL) {
                    gpu->FreePinnedHostMemory(hBastaDistance);
                    hBastaDistance = NULL;
                }

                if (hBastazeroes != NULL) {
                    gpu->FreePinnedHostMemory(hBastazeroes);
                    hBastazeroes = NULL;
                }
#endif

                dCoalescentBuffers = (GPUPtr)NULL;
                dBastaMemory = (GPUPtr)NULL;
                dBastaLogL = (GPUPtr)NULL;
                dBastaDistance = (GPUPtr)NULL;


                hBastaLogL = NULL;
                hBastaDistance = NULL;
                hBastazeroes = NULL;
            }


            size_t zeroBytes = sizeof(Real) * 4 * kPaddedStateCount * kCoalescentBufferLength;
#ifdef FW_OPENCL // OpenCL's AllocatePinnedHostMemory returns a cl_mem, not host memory
            hBastazeroes = (Real*) gpu->MallocHost(zeroBytes);
#else
            hBastazeroes = (Real*) gpu->AllocatePinnedHostMemory(zeroBytes, false, false);
#endif
            memset(hBastazeroes, 0, zeroBytes);

            hBastaLogL = (Real*) gpu->CallocHost(sizeof(Real), kBastaIntervalBlockCount);

            size_t distBytes = sizeof(Real) * kCoalescentBufferLength;
#ifdef FW_OPENCL
            hBastaDistance = (Real*) gpu->MallocHost(distBytes);
#else
            hBastaDistance = (Real*) gpu->AllocatePinnedHostMemory(distBytes, false, false);
#endif
            memset(hBastaDistance, 0, distBytes);


            dCoalescentBuffers = gpu->AllocateMemory(kCoalescentBufferLength * sizeof(Real));
            dBastaDistance = gpu->AllocateMemory(kCoalescentBufferLength * sizeof(Real));
            dBastaMemory = gpu->AllocateMemory(4 * kPaddedStateCount * kCoalescentBufferLength * sizeof(Real));
            dBastaLogL = gpu->AllocateMemory(kBastaIntervalBlockCount * sizeof(Real));
        }


    if (hEdgeLengthsGrad == NULL) {
        hEdgeLengthsGrad = (Real*) gpu->CallocHost(sizeof(Real), kMatrixCount);
    }

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::allocateBastaBuffers\n");
#endif

    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::allocateBastaGradBuffers(int partialsCount) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::allocateBastaGradBuffers\n");
#endif

    kBastaBuffersAllocated = true;

    const int S = kPaddedStateCount;
    const int S2 = S * S;
    const int L = kCoalescentBufferLength;

    bool adjointMode = (partialsCount < 0);
    int bufCount = adjointMode
                 ? ((-partialsCount > kBufferCount) ? -partialsCount : kBufferCount)
                 : ((partialsCount > kBufferCount) ? partialsCount  : kBufferCount);


    if (dEdgeLengthsGrad != (GPUPtr)NULL) gpu->FreeMemory(dEdgeLengthsGrad);
    dEdgeLengthsGrad = gpu->AllocateMemory(kMatrixCount * sizeof(Real));
    if (hEdgeLengthsGrad == NULL) {
        hEdgeLengthsGrad = (Real*) gpu->CallocHost(sizeof(Real), kMatrixCount);
    }

    if (adjointMode) {
        kAdjointGradMode = true;

        if (dAdjointPopSizeGrad != (GPUPtr)NULL) gpu->FreeMemory(dAdjointPopSizeGrad);
        dAdjointPopSizeGrad = gpu->AllocateMemory((size_t)S * sizeof(Real));

        if (dHazardAdjoints != (GPUPtr)NULL) gpu->FreeMemory(dHazardAdjoints);
        dHazardAdjoints = gpu->AllocateMemory((size_t)4 * L * S * sizeof(Real));

        if (dTransformedAdjoints != (GPUPtr)NULL) gpu->FreeMemory(dTransformedAdjoints);
        dTransformedAdjoints = gpu->AllocateMemory((size_t)kMatrixCount * S2 * sizeof(Real));


        size_t adjPartSize = (size_t)bufCount * kIndexOffsetPat * sizeof(Real);
        size_t adjMatSize = (size_t)kMatrixCount * S2 * sizeof(Real);
        size_t hazardSize = (size_t)4 * L * S * sizeof(Real);
        size_t maxBytes = adjPartSize;
        if (adjMatSize > maxBytes) maxBytes = adjMatSize;
        if (hazardSize > maxBytes) maxBytes = hazardSize;
        if (hGradZeros != NULL) gpu->FreeHostMemory(hGradZeros);
        hGradZeros = (Real*) gpu->CallocHost(sizeof(Real), maxBytes / sizeof(Real));
        kGradZerosSize = maxBytes;

        if (hTransformedAdjointsHost != NULL) gpu->FreeHostMemory(hTransformedAdjointsHost);
        hTransformedAdjointsHost = (Real*) gpu->CallocHost(sizeof(Real), (size_t)kMatrixCount * S2);

        if (hPopSizeGradHost != NULL) gpu->FreeHostMemory(hPopSizeGradHost);
        hPopSizeGradHost = (Real*) gpu->CallocHost(sizeof(Real), (size_t)S);

        kAdjointGradBuffersAllocated = true;

    } else {
        fprintf(stderr,
                "BeagleGPUImpl::the non-adjoint "
                "BASTA gradient path has been removed ");
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    }

    kGradBuffersAllocated = true;

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::allocateBastaGradBuffers\n");
#endif
    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::getBastaBuffer(int bufferIndex,
                                                      double* out) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::getBastaBuffer\n");
#endif

    fprintf(stderr, "BeagleGPUImpl::getBastaBuffer\n");

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::getBastaBuffer\n");
#endif

    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::setBastaPopulationSizes(const double* combinedSizesIntegrals,
                                                               int requiredStorageSize) {
    return setBastaPopulationSizesBuffer(combinedSizesIntegrals, requiredStorageSize, kCurrentPopulationSizeBuffer);
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::setBastaPopulationSizesBuffer(const double* combinedSizesIntegrals,
                                                                     int requiredStorageSize,
                                                                     int bufferIndex) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::setBastaPopulationSizesBuffer (buffer %d)\n", bufferIndex);
#endif

    if (combinedSizesIntegrals == NULL)
        return BEAGLE_ERROR_GENERAL;
    if (bufferIndex < 0 || bufferIndex > 1 || requiredStorageSize <= 0)
        return BEAGLE_ERROR_OUT_OF_RANGE;

    // a host copy, converted to Real; the calls that read it upload what they need
    const size_t combinedSize = 2 * (size_t) requiredStorageSize;
    hBastaPopulationSizes[bufferIndex].resize(combinedSize);
    beagleMemCpy(hBastaPopulationSizes[bufferIndex].data(), combinedSizesIntegrals, (unsigned int) combinedSize);
    kCurrentPopulationSizeBuffer = bufferIndex;

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::setBastaPopulationSizesBuffer\n");
#endif

    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::setCurrentPopulationSizeBuffer(int bufferIndex) {
    if (bufferIndex < 0 || bufferIndex > 1)
        return BEAGLE_ERROR_OUT_OF_RANGE;

    kCurrentPopulationSizeBuffer = bufferIndex;

    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::prepareBasta_v5(const int* operations,
                                                       int operationCount,
                                                       const int* intervalStarts,
                                                       int intervalStartsCount) {
    if (dCoalescentBuffers == (GPUPtr)NULL || dBastaOperationQueue == (GPUPtr)NULL) // allocateBastaBuffers has not run
        return BEAGLE_ERROR_GENERAL;
    if (kAdjointGradBuffersAllocated || kBastaSlabMetadataUploaded) // the adjoint and slab paths read dFrequencies
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    const std::vector<Real>& current = hBastaPopulationSizes[kCurrentPopulationSizeBuffer];
    if (current.empty()) // never set
        return BEAGLE_ERROR_GENERAL;
    const int returnCode = bastaCheckOperations_v5(operations, operationCount, intervalStarts, intervalStartsCount,
                                                   kStateCount, (int) (current.size() / 2), kCoalescentBufferLength,
                                                   hBastaOffsets_v5);
    if (returnCode != BEAGLE_SUCCESS)
        return returnCode;

    if (kBastaRowsLength_v5 != kCoalescentBufferLength) {
        if (dBastaSizeRows_v5 != (GPUPtr)NULL)
            gpu->FreeMemory(dBastaSizeRows_v5);
        if (dBastaIntegralRows_v5 != (GPUPtr)NULL)
            gpu->FreeMemory(dBastaIntegralRows_v5);
        const size_t rowsSize = (size_t) kCoalescentBufferLength * kPaddedStateCount;
        dBastaSizeRows_v5 = gpu->AllocateMemory(rowsSize * sizeof(Real));
        dBastaIntegralRows_v5 = gpu->AllocateMemory(rowsSize * sizeof(Real));
        hBastaRows_v5.resize(rowsSize);
        kBastaRowsLength_v5 = kCoalescentBufferLength;
    }

    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
void BeagleGPUImpl<BEAGLE_GPU_GENERIC>::uploadBastaRows_v5(GPUPtr rows, int half) {
    const std::vector<Real>& current = hBastaPopulationSizes[kCurrentPopulationSizeBuffer];
    const size_t R = current.size() / 2;
    const Real* source = current.data() + half * R;

    std::fill(hBastaRows_v5.begin(), hBastaRows_v5.end(), (Real) 0);
    for (int n = 0; n < kCoalescentBufferLength; n++) {
        const int p = hBastaOffsets_v5[n];
        if (p < 0)
            continue;
        for (int k = 0; k < kStateCount; k++)
            hBastaRows_v5[(size_t) n * kPaddedStateCount + k] = source[p + k];
    }
    gpu->MemcpyHostToDevice(rows, hBastaRows_v5.data(), sizeof(Real) * hBastaRows_v5.size());
}

// the forward pass of updateInnerBastaPartials' uncaptured branch, with the sizes of each operation's intervalNumber;
// the 8-integer graphs, fingerprints and slab state are not read or written
BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::updateBastaPartials_v5(const int* operations,
                                                              int operationCount,
                                                              const int* intervals,
                                                              int intervalCount,
                                                              int populationSizesIndex,
                                                              int coalescentIndex) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::updateBastaPartials_v5\n");
#endif

    const int returnCode = prepareBasta_v5(operations, operationCount, intervals, intervalCount);
    if (returnCode != BEAGLE_SUCCESS)
        return returnCode;

    uploadBastaRows_v5(dBastaSizeRows_v5, 0);
    uploadBastaOperationQueue(operations, operationCount, BEAGLE_BASTA_OP_COUNT_V5);

    GPUPtr coalescent = dCoalescentBuffers;
    gpu->MemcpyHostToDevice(coalescent, hBastazeroes, sizeof(Real) * kCoalescentBufferLength);

    for (int interval = 0; interval < intervalCount - 1; ++interval) {
        const int start = intervals[interval];
        const int e = intervals[interval + 1];
        const int opCounts = e - start;
        kernels->InnerBastaPartialsCoalescent(dPartialsOrigin, dMatricesOrigin,
                                              dBastaOperationQueue,
                                              dBastaSizeRows_v5, coalescent,
                                              start, BEAGLE_BASTA_OP_COUNT, opCounts, kPaddedStateCount);
    }
    gpu->SynchronizeDevice();

    // the queue holds these operations now: the 8-integer gradient functions upload their own again
    kBastaOpsUploaded = false;

#ifdef BEAGLE_DEBUG_SYNCH
    gpu->SynchronizeHost();
#endif

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::updateBastaPartials_v5\n");
#endif

    return BEAGLE_SUCCESS;
}

// no _v5 gradient on the GPU
BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::updateBastaPartialsGrad_v5(const int* operations,
                                                                  int operationCount,
                                                                  const int* intervals,
                                                                  int intervalCount,
                                                                  int populationSizesIndex,
                                                                  int coalescentIndex) {
    return BEAGLE_ERROR_NO_IMPLEMENTATION;
}

// accumulateBastaPartials with the integrals of each intervalNumber in place of its length / sizes; it uploads its own
// operations, so it does not depend on the queue of the update before it
BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::accumulateBastaPartials_v5(const int* operations,
                                                                  int operationCount,
                                                                  const int* intervalStarts,
                                                                  int intervalStartsCount,
                                                                  const double* intervalLengths,
                                                                  const int populationSizesIndex,
                                                                  int coalescentIndex,
                                                                  double* out) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::accumulateBastaPartials_v5\n");
#endif

    const int returnCode = prepareBasta_v5(operations, operationCount, intervalStarts, intervalStartsCount);
    if (returnCode != BEAGLE_SUCCESS)
        return returnCode;

    uploadBastaRows_v5(dBastaIntegralRows_v5, 1);
    uploadBastaOperationQueue(operations, operationCount, BEAGLE_BASTA_OP_COUNT_V5);
    kBastaOpsUploaded = false;

    const int blockSize = kSumIntervalBlockSize * 8;
    int numBlocks = 2 * (operationCount + blockSize - 1) / blockSize; // as accumulateBastaPartials

    gpu->MemcpyHostToDevice(dBastaMemory, hBastazeroes, sizeof(Real) * 4 * kPaddedStateCount * kCoalescentBufferLength);

    kernels->reduceWithinIntervalMerged(dBastaOperationQueue, dPartialsOrigin, dBastaMemory, BEAGLE_BASTA_OP_COUNT,
                                        0, operationCount, numBlocks, kCoalescentBufferLength);

    kernels->reduceAcrossIntervals_v5(dBastaMemory, dBastaIntegralRows_v5, dBastaLogL, dCoalescentBuffers,
                                      intervalStartsCount, kCoalescentBufferLength);

    // the blocks the launch wrote (KernelLauncher::reduceAcrossIntervals_v5's grid): the others hold what earlier
    // calls with more intervals left there
    int blocks = intervalStartsCount / kSumAcrossBlockSize + 1;
    if (blocks > kBastaIntervalBlockCount)
        blocks = kBastaIntervalBlockCount;
    gpu->MemcpyDeviceToHost(hBastaLogL, dBastaLogL, sizeof(Real) * kBastaIntervalBlockCount);
    Real logLSum = (Real) 0.0;
    for (int i = 0; i < blocks; i++) {
        logLSum += hBastaLogL[i];
    }
    out[0] = (double) logLSum;

#ifdef BEAGLE_DEBUG_SYNCH
    gpu->SynchronizeHost();
#endif

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::accumulateBastaPartials_v5\n");
#endif

    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::accumulateBastaPartialsGrad_v5(const int* operations,
                                                                      int operationCount,
                                                                      const int* intervalStarts,
                                                                      int intervalStartsCount,
                                                                      const double* intervalLengths,
                                                                      const int populationSizesIndex,
                                                                      int coalescentIndex,
                                                                      int eigenIndex,
                                                                      int partialAdjointBufferBase,
                                                                      int matrixAdjointBufferBase,
                                                                      double* popSizeGradOut,
                                                                      double* out) {
    return BEAGLE_ERROR_NO_IMPLEMENTATION;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::accumulateEigenBasisGradient(
        int eigenIndex, int matrixAdjointBufferBase,
        const double* branchLengths,
        int matrixCount, int hasComplexEigenvalues, double* outRateGradient) {
    if (!kAdjointGradBuffersAllocated) return BEAGLE_ERROR_GENERAL;

    if (eigenIndex < 0 || eigenIndex >= kEigenDecompCount) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    if (matrixAdjointBufferBase < 0 || matrixAdjointBufferBase >= kMatrixCount) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    if (hStashedEval == NULL || hStashedEval[eigenIndex] == NULL) {
        return BEAGLE_ERROR_GENERAL;
    }
    if (kIndexOffsetMat != kMatrixSize) {
        return BEAGLE_ERROR_GENERAL;
    }
    const double* eigenValues = hStashedEval[eigenIndex];

    ensureBastaEigenBuffers();
    const GPUPtr dRawEvec_e = dRawEvec[eigenIndex];
    const GPUPtr dRawIevc_e = dRawIevc[eigenIndex];

    const int S = kPaddedStateCount;
    const int Su = kStateCount;
    const int S2 = S * S;
    int M = (matrixCount < kMatrixCount) ? matrixCount : kMatrixCount;
    if (M > kMatrixCount - matrixAdjointBufferBase) {
        M = kMatrixCount - matrixAdjointBufferBase;
    }
    if (M <= 0) {
        std::fill(outRateGradient, outRateGradient + (size_t)Su * Su, 0.0);
        return BEAGLE_SUCCESS;
    }

    const size_t adjMatSize = (size_t)(kMatrixCount - matrixAdjointBufferBase)
                              * (size_t)kIndexOffsetMat * sizeof(Real);
    // a view for this call only (on OpenCL a sub-buffer, a cl_mem): released before every return below
    GPUPtr dMatrixAdjoint = gpu->CreateSubPointer(
        dMatricesOrigin,
        (size_t)matrixAdjointBufferBase * (size_t)kIndexOffsetMat * sizeof(Real),
        adjMatSize);

    int evalSize = hasComplexEigenvalues ? 2 * Su : Su;


    const int maxEvalSize = 2 * Su;
    if (dLoewnerEigenValues == (GPUPtr)NULL) {
        dLoewnerEigenValues = gpu->AllocateMemory(maxEvalSize * sizeof(Real));
        if (hLoewnerEigenValues != NULL) gpu->FreeHostMemory(hLoewnerEigenValues);
        hLoewnerEigenValues = (Real*) gpu->CallocHost(sizeof(Real), maxEvalSize);
        kLoewnerEvalSize = maxEvalSize;
    } else if (maxEvalSize > kLoewnerEvalSize) {
        gpu->FreeMemory(dLoewnerEigenValues);
        dLoewnerEigenValues = gpu->AllocateMemory(maxEvalSize * sizeof(Real));
        if (hLoewnerEigenValues != NULL) gpu->FreeHostMemory(hLoewnerEigenValues);
        hLoewnerEigenValues = (Real*) gpu->CallocHost(sizeof(Real), maxEvalSize);
        kLoewnerEvalSize = maxEvalSize;
    }

    if (M > kLoewnerMaxM) {
        if (dLoewnerBranchLengths != (GPUPtr)NULL) gpu->FreeMemory(dLoewnerBranchLengths);
        dLoewnerBranchLengths = gpu->AllocateMemory(M * sizeof(Real));
        if (hLoewnerBranchLengths != NULL) gpu->FreeHostMemory(hLoewnerBranchLengths);
        hLoewnerBranchLengths = (Real*) gpu->CallocHost(sizeof(Real), M);
        kLoewnerMaxM = M;
    }

    if (!kAdjointSlabPipelineEnabled) {
        kernels->TiledBatchGemmABt(dMatrixAdjoint, dRawIevc_e, dTransformedAdjoints, M);
        kernels->TiledBatchGemmAtB(dRawEvec_e, dTransformedAdjoints, dMatrixAdjoint, M);
    }


    uint64_t loewnerFingerprint = basta_hash_double_array(eigenValues, (size_t)evalSize,
                                                         (uint64_t)((evalSize << 1) | (hasComplexEigenvalues ? 1 : 0)));
    loewnerFingerprint = basta_hash_int_array(&eigenIndex, 1, loewnerFingerprint);
    bool loewnerCacheHit = kLoewnerMetaCached
                          && loewnerFingerprint == kLoewnerMetaFingerprint
                          && kLoewnerMetaEvalSize == evalSize;

    int numBlocks;

    if (loewnerCacheHit) {
        numBlocks = kLoewnerNumBlocks;
    } else {
        std::vector<int> blockStartsVec(Su), blockDimsVec(Su);
        int* blockStartsBuf = blockStartsVec.data();
        int* blockDimsBuf = blockDimsVec.data();
        numBlocks = 0;
        if (hasComplexEigenvalues) {
            for (int i = 0; i < Su; i++) {
                blockStartsBuf[numBlocks] = i;
                if (std::abs(eigenValues[Su + i]) > 1e-12) {
                    blockDimsBuf[numBlocks] = 2; i++;
                } else {
                    blockDimsBuf[numBlocks] = 1;
                }
                numBlocks++;
            }
        } else {
            for (int i = 0; i < Su; i++) {
                blockStartsBuf[i] = i; blockDimsBuf[i] = 1;
            }
            numBlocks = Su;
        }


        const int paddedBlocks = kPaddedStateCount;
        if (dLoewnerBlockStarts == (GPUPtr)NULL) {
            dLoewnerBlockStarts = gpu->AllocateMemory(paddedBlocks * sizeof(int));
            dLoewnerBlockDims = gpu->AllocateMemory(paddedBlocks * sizeof(int));
        }
        if (hLoewnerBlockStarts == NULL) {
            hLoewnerBlockStarts = (int*) gpu->CallocHost(sizeof(int), paddedBlocks);
            hLoewnerBlockDims = (int*) gpu->CallocHost(sizeof(int), paddedBlocks);
        }
        kLoewnerNumBlocks = numBlocks;

        for (int i = 0; i < numBlocks; i++) {
            hLoewnerBlockStarts[i] = blockStartsBuf[i];
            hLoewnerBlockDims[i] = blockDimsBuf[i];
        }

        for (int i = numBlocks; i < paddedBlocks; i++) {
            hLoewnerBlockStarts[i] = kPaddedStateCount;
            hLoewnerBlockDims[i]   = 0;
        }

        gpu->MemcpyHostToDevice(dLoewnerBlockStarts, hLoewnerBlockStarts,
                                paddedBlocks * sizeof(int));
        gpu->MemcpyHostToDevice(dLoewnerBlockDims,   hLoewnerBlockDims,
                                paddedBlocks * sizeof(int));

        kLoewnerMetaCached = true;
        kLoewnerMetaFingerprint = loewnerFingerprint;
        kLoewnerMetaEvalSize = evalSize;
    }


    for (int i = 0; i < evalSize; i++) hLoewnerEigenValues[i] = (Real)eigenValues[i];
    if (!kAdjointSlabPipelineEnabled) {
        for (int i = 0; i < M; i++) hLoewnerBranchLengths[i] = (Real)branchLengths[i];
    }

    if (!kAdjointSlabPipelineEnabled) {
        gpu->MemcpyHostToDevice(dLoewnerEigenValues, hLoewnerEigenValues, evalSize * sizeof(Real));
        gpu->MemcpyHostToDevice(dLoewnerBranchLengths, hLoewnerBranchLengths, M * sizeof(Real));
    }

    if (kAdjointSlabPipelineEnabled) {
        gpu->ReleaseSubPointer(dMatrixAdjoint, dMatricesOrigin);
        if (dLoewnerOutRateGrad == (GPUPtr)NULL) {
            std::fill(outRateGradient, outRateGradient + Su * Su, 0.0);
            return BEAGLE_SUCCESS;
        }
        gpu->MemcpyDeviceToHost(hTransformedAdjointsHost, dLoewnerOutRateGrad, sizeof(Real) * S2);
        gpu->SynchronizeHost();
        for (int i = 0; i < Su; i++)
            for (int j = 0; j < Su; j++)
                outRateGradient[i * Su + j] = (double)hTransformedAdjointsHost[j * S + i];
        return BEAGLE_SUCCESS;
    }


    kernels->ApplyComplexLoewnerInPlace(dMatrixAdjoint, dLoewnerEigenValues,
                                         dLoewnerBranchLengths, dLoewnerBlockStarts,
                                         dLoewnerBlockDims, M, Su, numBlocks);

    if (dLoewnerOutRateGrad == (GPUPtr)NULL)
        dLoewnerOutRateGrad = gpu->AllocateMemory(S2 * sizeof(Real));


    kernels->ReduceMatrices(dMatrixAdjoint, dLoewnerOutRateGrad, M);


    kernels->TiledSingleGemmAtB(dRawIevc_e, dLoewnerOutRateGrad, dTransformedAdjoints);
    kernels->TiledSingleGemmABt(dTransformedAdjoints, dRawEvec_e, dLoewnerOutRateGrad);

    gpu->MemcpyDeviceToHost(hTransformedAdjointsHost, dLoewnerOutRateGrad, sizeof(Real) * S2);
    gpu->SynchronizeHost();
    gpu->ReleaseSubPointer(dMatrixAdjoint, dMatricesOrigin);
    for (int i = 0; i < Su; i++)
        for (int j = 0; j < Su; j++)
            outRateGradient[i * Su + j] = (double)hTransformedAdjointsHost[j * S + i];

    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::updateBastaPartials(const int* operations,
  														   const int count,
  														   const int* intervals,
  														   const int intervalCount,
                                                           const int populationSizesIndex,
                                                           const int coalescentIndex) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::updateBastaPartials\n");
#endif

    GPUPtr coalescent = dCoalescentBuffers;
    // std::fill(coalescent, coalescent + kCoalescentBufferLength, 0);

    const GPUPtr sizes = dFrequencies[populationSizesIndex];
    int returnCode = updateInnerBastaPartials(operations, intervals, intervalCount, 0, count, sizes, coalescent);

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::updateBastaPartials\n");
#endif  		
  														   
	return returnCode;  														   
}

BEAGLE_GPU_TEMPLATE
void BeagleGPUImpl<BEAGLE_GPU_GENERIC>::uploadBastaOperationQueue(const int* operations, int count, int inStride) {
    const int numOps = BEAGLE_BASTA_OP_COUNT;
    const int S = kPaddedStateCount;

    for (int i = 0; i < count; ++i) {
        hBastaOperationQueue[i * numOps] = hPartialsOffsets[operations[i * inStride]];
        hBastaOperationQueue[i * numOps + 1] = hPartialsOffsets[operations[i * inStride + 1]];
        hBastaOperationQueue[i * numOps + 2] = operations[i * inStride + 2] * S * S;
        if (operations[i * inStride + 3] >= 0) {
            hBastaOperationQueue[i * numOps + 3] = hPartialsOffsets[operations[i * inStride + 3]];
            hBastaOperationQueue[i * numOps + 4] = operations[i * inStride + 4] * S * S;
        } else {
            hBastaOperationQueue[i * numOps + 3] = operations[i * inStride + 3];
            hBastaOperationQueue[i * numOps + 4] = operations[i * inStride + 4];
        }
        hBastaOperationQueue[i * numOps + 5] = hPartialsOffsets[operations[i * inStride + 5]];
        if (operations[i * inStride + 6] >= 0) {
            hBastaOperationQueue[i * numOps + 6] = hPartialsOffsets[operations[i * inStride + 6]];
        } else {
            hBastaOperationQueue[i * numOps + 6] = operations[i * inStride + 6];
        }
        hBastaOperationQueue[i * numOps + 7] = operations[i * inStride + 7];
    }

    gpu->MemcpyHostToDevice(dBastaOperationQueue, hBastaOperationQueue, sizeof(int) * count * numOps);
    kBastaOpsUploaded = true;
    kBastaOpsCount = count;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::updateInnerBastaPartials(const int* operations,
                                                                 const int* intervals,
                                                                 const int intervalCount,
                                                                 const int begin,
                                                                 const int end,
                                                                 const GPUPtr sizes,
                                                                 GPUPtr coalescent) {

            const int numOps = BEAGLE_BASTA_OP_COUNT;
            const int operationCount = end - begin;

            const bool skipOpQueueUpload =
                kForwardSlabPipelineEnabled && kBastaSlabMetadataUploaded;
            if (!skipOpQueueUpload) {
                uploadBastaOperationQueue(operations, operationCount);
            }

            if (kForwardSlabPipelineEnabled) {
                const int S  = kPaddedStateCount;
                const int S2 = S * S;


                const int eigenIndexFwd = kActiveEigenIndexFwd;
                ensureBastaEigenBuffers();
                const GPUPtr dEvecTFwd = dEvecT[eigenIndexFwd];
                const GPUPtr dInverseEvecTFwd = dInverseEvecT[eigenIndexFwd];

                {
                    int rc = ensureLoewnerInfoUploaded(eigenIndexFwd);
                    if (rc != BEAGLE_SUCCESS) {
                        fprintf(stderr,
                            "BeagleGPUImpl: ensureLoewnerInfoUploaded failed (rc=%d); "
                            "slab+adjoint cannot fall back to legacy here because "
                            "dMatrices is intentionally not computed in this mode. ", rc);
                        kForwardSlabPipelineEnabled = false;
                        return rc;
                    }
                }

                if (!kBastaSlabMetadataUploaded) {
                    fprintf(stderr,
                        "BeagleGPUImpl: forward slab pipeline invoked before "
                        "slab metadata was uploaded. Caller must invoke "
                        "uploadBastaSlabMetadata() prior to "
                        "updateBastaPartials().\n");
                    kForwardSlabPipelineEnabled = false;
                    return BEAGLE_ERROR_GENERAL;
                }

                kSlabNumEvBlocks = kLoewnerNumBlocks;


                {
                    const bool useEdgeBL = (hEdgeLengthsGrad != NULL);
                    if (hIntervalBranchLengths != NULL) {
                        for (int k = 0; k < intervalCount; ++k) {
                            Real bl = (Real) 0.0;
                            bool gotFromEdge = false;
                            if (useEdgeBL) {
                                int lastOpIdx = intervals[k + 1] - 1;
                                if (lastOpIdx >= 0 && lastOpIdx < operationCount) {
                                    int matIdx = operations[lastOpIdx * numOps + 2];
                                    if (matIdx >= 0 && matIdx < kMatrixCount) {
                                        bl = hEdgeLengthsGrad[matIdx];
                                        if (bl != (Real) 0.0) gotFromEdge = true;
                                    }
                                }
                            }
                            if (!gotFromEdge && hBastaDistance != NULL) {
                                bl = hBastaDistance[k];
                            }
                            hIntervalBranchLengths[k] = bl;
                        }
                    }
                }


                {
                    int branchTimeTotal = 0;
                    for (int bi = 0; bi < kSlabBranchCountActive; ++bi) {
                        int kTop = hBranchKTop[bi];
                        int K_b = hBranchKb[bi];
                        int timeStart = hBranchTimeStart[bi];
                        Real cumT = (Real) 0.0;
                        for (int n = 1; n <= K_b; ++n) {
                            int absInterval = kTop - (n - 1);
                            if (absInterval >= 0 && absInterval < intervalCount &&
                                hIntervalBranchLengths != NULL) {
                                cumT += hIntervalBranchLengths[absInterval];
                            }
                            if (hBranchT != NULL)
                                hBranchT[timeStart + n - 1] = cumT;
                        }
                        branchTimeTotal = std::max(branchTimeTotal, timeStart + K_b);
                    }
                    if (branchTimeTotal > 0 && hBranchT != NULL) {
                        gpu->MemcpyHostToDevice(dBranchT, hBranchT,
                            sizeof(Real) * (size_t)branchTimeTotal);
                    }
                }

                uint64_t slabFwdFingerprint = basta_hash_int_array(intervals,
                                                 (size_t)intervalCount,
                                                 (uint64_t)intervalCount);
                slabFwdFingerprint = basta_hash_int_array(&kActiveEigenIndexFwd, 1, slabFwdFingerprint);
                {
                    uint64_t sizesPtr = (uint64_t)(size_t) sizes;
                    uint64_t coalPtr  = (uint64_t)(size_t) coalescent;
                    slabFwdFingerprint = basta_hash_int_array(
                        reinterpret_cast<const int*>(&sizesPtr),
                        sizeof(sizesPtr) / sizeof(int), slabFwdFingerprint);
                    slabFwdFingerprint = basta_hash_int_array(
                        reinterpret_cast<const int*>(&coalPtr),
                        sizeof(coalPtr) / sizeof(int), slabFwdFingerprint);
                }

                bool graphSupported = gpu->SupportsGraphCapture();
                bool slabFwdGraphReady = graphSupported
                    && kForwardSlabGraphValid
                    && kForwardSlabGraphExec != NULL
                    && kForwardSlabGraphFingerprint == slabFwdFingerprint
                    && kForwardSlabGraphIntervalCount == intervalCount;

                if (graphSupported && !slabFwdGraphReady) {
                    if (kForwardSlabGraphExec != NULL) {
                        gpu->DestroyGraph(kForwardSlabGraphExec);
                        kForwardSlabGraphExec = NULL;
                        kForwardSlabGraphValid = false;
                    }

                    if (gpu->BeginGraphCapture()) {

                        gpu->MemcpyHostToDevice(coalescent, hBastazeroes,
                            sizeof(Real) * kCoalescentBufferLength);


                        kernels->ProjectPartialsToEigenbasis(
                            dPartialsOrigin, dInverseEvecTFwd,
                            dPartialsTilde, dForwardBufList,
                            kForwardBufCount, kStateCount, kIndexOffsetPat);

                        for (int d = kMaxSlabDepth; d >= 0; --d) {
                            int brLo = hBranchSlabStart[d];
                            int brHi = hBranchSlabStart[d + 1];
                            if (brHi > brLo) {
								int blockBase = hSlabBlockStart[d];
                                int numBlks = hSlabBlockStart[d + 1] - blockBase;
                                kernels->ForwardBranchSlab(dPartialsOrigin, dPartialsTilde, dEvecTFwd,
                                    dLoewnerEigenValues, dLoewnerBlockStarts, dLoewnerBlockDims,
                                    dSlabBlockBranchIdx, dSlabBlockChunkStart, dSlabBlockChunkLen,
                                    dSlabBlockChunkIdx, dBranchKb, dBranchTopBuf, dBranchBotBuf,
									dBranchOpFirst, dBranchTimeStart, dBranchT, dOpInBufOff,
                                    (unsigned int)blockBase,
                                    (unsigned int)numBlks,
                                    (unsigned int)kSlabNumEvBlocks,
                                    (unsigned int)kStateCount,
                                    (unsigned int)kIndexOffsetPat);
                            }

                            int coalLo = hCoalSlabStart[d];
                            int coalHi = hCoalSlabStart[d + 1];
                            if (coalHi > coalLo) {
                                kernels->ForwardCoalescentSlab(dPartialsOrigin, dPartialsTilde,
                                    dInverseEvecTFwd, sizes, coalescent, dCoalDestBufs,
                                    dCoalLeftAccBufs, dCoalRightAccBufs, dCoalIntervals,
                                    (unsigned int)coalLo,
                                    (unsigned int)(coalHi - coalLo),
                                    (unsigned int)kStateCount,
                                    (unsigned int)kIndexOffsetPat);
                            }
                        }

                        kForwardSlabGraphExec = gpu->EndGraphCapture();
                        if (kForwardSlabGraphExec != NULL) {
                            kForwardSlabGraphValid = true;
                            kForwardSlabGraphFingerprint = slabFwdFingerprint;
                            kForwardSlabGraphIntervalCount = intervalCount;
                            kForwardSlabGraphNumEvBlocks = kSlabNumEvBlocks;
                            kForwardSlabGraphRebuildCount++;
                            slabFwdGraphReady = true;
                        } else {
                            kForwardSlabGraphFallbackCount++;
                        }
                    } else {
                        kForwardSlabGraphFallbackCount++;
                    }
                }

                if (slabFwdGraphReady) {
                    gpu->LaunchGraph(kForwardSlabGraphExec);
                    kForwardSlabGraphReplayCount++;
                    gpu->SynchronizeGraph();
                } else {
                    gpu->MemcpyHostToDevice(coalescent, hBastazeroes,
                        sizeof(Real) * kCoalescentBufferLength);

                    kernels->ProjectPartialsToEigenbasis(
                        dPartialsOrigin, dInverseEvecTFwd,
                        dPartialsTilde, dForwardBufList,
                        kForwardBufCount, kStateCount, kIndexOffsetPat);

                    for (int d = kMaxSlabDepth; d >= 0; --d) {
                        int brLo = hBranchSlabStart[d];
                        int brHi = hBranchSlabStart[d + 1];
                        if (brHi > brLo) {
                            int blockBase = hSlabBlockStart[d];
                            int numBlks   = hSlabBlockStart[d + 1] - blockBase;
                            kernels->ForwardBranchSlab(
                                dPartialsOrigin, dPartialsTilde,
                                dEvecTFwd,
                                dLoewnerEigenValues,
                                dLoewnerBlockStarts, dLoewnerBlockDims,
                                dSlabBlockBranchIdx,
                                dSlabBlockChunkStart,
                                dSlabBlockChunkLen,
                                dSlabBlockChunkIdx,
                                dBranchKb,
                                dBranchTopBuf,
                                dBranchBotBuf,
                                dBranchOpFirst,
                                dBranchTimeStart,
                                dBranchT,
                                dOpInBufOff,
                                (unsigned int)blockBase,
                                (unsigned int)numBlks,
                                (unsigned int)kSlabNumEvBlocks,
                                (unsigned int)kStateCount,
                                (unsigned int)kIndexOffsetPat);
                        }

                        int coalLo = hCoalSlabStart[d];
                        int coalHi = hCoalSlabStart[d + 1];
                        if (coalHi > coalLo) {
                            kernels->ForwardCoalescentSlab(
                                dPartialsOrigin, dPartialsTilde,
                                dInverseEvecTFwd,
                                sizes, coalescent,
                                dCoalDestBufs,
                                dCoalLeftAccBufs,
                                dCoalRightAccBufs,
                                dCoalIntervals,
                                (unsigned int)coalLo,
                                (unsigned int)(coalHi - coalLo),
                                (unsigned int)kStateCount,
                                (unsigned int)kIndexOffsetPat);
                        }
                    }
                    gpu->SynchronizeDevice();
                }

#ifdef BEAGLE_DEBUG_SYNCH
                gpu->SynchronizeHost();
#endif

                return BEAGLE_SUCCESS;
            }

            uint64_t fwdFingerprint = basta_hash_int_array(intervals,
                                                           (size_t)intervalCount,
                                                           (uint64_t)intervalCount);

            {
                uint64_t sizesPtr = (uint64_t)(size_t) sizes;
                uint64_t coalPtr  = (uint64_t)(size_t) coalescent;
                fwdFingerprint = basta_hash_int_array(
                    reinterpret_cast<const int*>(&sizesPtr),
                    sizeof(sizesPtr) / sizeof(int),
                    fwdFingerprint);
                fwdFingerprint = basta_hash_int_array(
                    reinterpret_cast<const int*>(&coalPtr),
                    sizeof(coalPtr) / sizeof(int),
                    fwdFingerprint);
            }


            bool fwdGraphSupported = gpu->SupportsGraphCapture();
            bool fwdGraphReady = fwdGraphSupported
                                 && kForwardGraphValid
                                 && kForwardGraphExec != NULL
                                 && kForwardGraphFingerprint == fwdFingerprint
                                 && kForwardGraphIntervalCount == intervalCount;

            if (fwdGraphSupported && !fwdGraphReady) {
                if (kForwardGraphExec != NULL) {
                    gpu->DestroyGraph(kForwardGraphExec);
                    kForwardGraphExec = NULL;
                    kForwardGraphValid = false;
                }

                if (gpu->BeginGraphCapture()) {
                    gpu->MemcpyHostToDevice(coalescent, hBastazeroes,
                                            sizeof(Real) * kCoalescentBufferLength);

                    for (int interval = 0; interval < intervalCount - 1; ++interval) {
                        const int start = intervals[interval];
                        const int e = intervals[interval + 1];
                        const int opCounts = e - start;
                        kernels->InnerBastaPartialsCoalescent(dPartialsOrigin, dMatricesOrigin,
                                                              dBastaOperationQueue,
                                                              sizes, coalescent,
                                                              start, numOps, opCounts);
                    }

                    kForwardGraphExec = gpu->EndGraphCapture();
                    if (kForwardGraphExec != NULL) {
                        kForwardGraphValid = true;
                        kForwardGraphFingerprint = fwdFingerprint;
                        kForwardGraphIntervalCount = intervalCount;
                        kForwardGraphOperationCount = operationCount;
                        kForwardGraphRebuildCount++;
                        fwdGraphReady = true;
                    } else {
                        kForwardGraphFallbackCount++;
                    }
                } else {
                    kForwardGraphFallbackCount++;
                }
            }

            if (fwdGraphReady) {
                gpu->LaunchGraph(kForwardGraphExec);
                kForwardGraphReplayCount++;
                gpu->SynchronizeGraph();
            } else {
                gpu->MemcpyHostToDevice(coalescent, hBastazeroes,
                                        sizeof(Real) * kCoalescentBufferLength);

                for (int interval = 0; interval < intervalCount - 1; ++interval) {
                    const int start = intervals[interval];
                    const int e = intervals[interval + 1];
                    const int opCounts = e - start;
                    kernels->InnerBastaPartialsCoalescent(dPartialsOrigin, dMatricesOrigin,
                                                          dBastaOperationQueue,
                                                          sizes, coalescent,
                                                          start, numOps, opCounts);
                }
                gpu->SynchronizeDevice();
            }


            // Real r = 1;
            // fprintf(stderr, "matice1:\n");
            // gpu->PrintfDeviceVector(matrices1, kMatrixSize, r);
            // kernels->InnerBastaPartialsCoalescent(partials1, partials2, partials3,
            //                                matrices1, matrices2, accumulation1, accumulation2, sizes, coalescent, intervalNumber, 1, child2Index);
            //Real r = 0;
            // fprintf(stderr, "The child1index is: %d\n", child1Index);
            // fprintf(stderr, "The parindex is: %d\n", parIndex);
            // fprintf(stderr, "partials3:\n");
             //gpu->PrintfDeviceVector(dPartialsOrigin, kBufferCount * kPaddedStateCount, r);


            // // gpu->PrintfDeviceVector(dMatricesOrigin, kPaddedStateCount * kPaddedStateCount * 3, r);
            // // gpu->PrintfDeviceVector(sizes, 4, r);
            // gpu->PrintfDeviceVector(coalescent, 4 * kCoalescentBufferLength, r);
        //}

#ifdef BEAGLE_DEBUG_SYNCH
            gpu->SynchronizeHost();
#endif

#ifdef BEAGLE_DEBUG_SYNCH
    gpu->SynchronizeHost();
#endif
    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::updateBastaPartialsGrad(const int* operations,
  														   const int count,
  														   const int* intervals,
  														   const int intervalCount,
                                                           const int populationSizesIndex,
                                                           const int coalescentIndex) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::updateBastaPartialsGrad\n");
#endif


    if (!kGradBuffersAllocated) {
        return BEAGLE_ERROR_GENERAL;
    }

    const bool skipOpQueueUpload =
        kAdjointSlabPipelineEnabled && kBastaSlabMetadataUploaded;
    if (!skipOpQueueUpload) {
        if (!kBastaOpsUploaded || kBastaOpsCount != count) {
            uploadBastaOperationQueue(operations, count);
        }
    }

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::updateBastaPartialsGrad\n");
#endif

    return BEAGLE_SUCCESS;
}


BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::ensureLoewnerInfoUploaded(int eigenIndex) {
    if (eigenIndex < 0 || eigenIndex >= kEigenDecompCount) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    if (hStashedEval == NULL || hStashedEval[eigenIndex] == NULL) {
        return BEAGLE_ERROR_GENERAL;
    }

    const double* eigenValues = hStashedEval[eigenIndex];
    const int Su = kStateCount;
    const int S2 = kPaddedStateCount * kPaddedStateCount;
    const int evalSize = kStashedEvalSize[eigenIndex];
    const bool hasComplex = kStashedEvalHasComplex[eigenIndex];

    const int maxEvalSize = 2 * Su;
    if (dLoewnerEigenValues == (GPUPtr)NULL) {
        dLoewnerEigenValues = gpu->AllocateMemory(maxEvalSize * sizeof(Real));
        if (hLoewnerEigenValues != NULL) {
            gpu->FreeHostMemory(hLoewnerEigenValues);
        }
        hLoewnerEigenValues = (Real*) gpu->CallocHost(sizeof(Real), maxEvalSize);
        kLoewnerEvalSize = maxEvalSize;
    } else if (maxEvalSize > kLoewnerEvalSize) {

        gpu->FreeMemory(dLoewnerEigenValues);
        dLoewnerEigenValues = gpu->AllocateMemory(maxEvalSize * sizeof(Real));
        if (hLoewnerEigenValues != NULL) {
            gpu->FreeHostMemory(hLoewnerEigenValues);
        }
        hLoewnerEigenValues = (Real*) gpu->CallocHost(sizeof(Real), maxEvalSize);
        kLoewnerEvalSize = maxEvalSize;
    }

    std::vector<int> blockStartsVec(Su, 0);
    std::vector<int> blockDimsVec(Su, 1);
    int numBlocks = 0;
    if (hasComplex) {
        int idx = 0;
        while (idx < Su) {
            blockStartsVec[numBlocks] = idx;
            int dim = 1;
            double imag_i = eigenValues[Su + idx];
            double abs_imag = (imag_i < 0.0) ? -imag_i : imag_i;
            if (abs_imag > 1e-12) {
                dim = 2;
                idx = idx + 2;
            } else {
                idx = idx + 1;
            }
            blockDimsVec[numBlocks] = dim;
            numBlocks = numBlocks + 1;
        }
    } else {
        for (int i = 0; i < Su; i++) {
            blockStartsVec[i] = i;
            blockDimsVec[i] = 1;
        }
        numBlocks = Su;
    }

    const int paddedBlocks = kPaddedStateCount;
    if (dLoewnerBlockStarts == (GPUPtr)NULL) {
        dLoewnerBlockStarts = gpu->AllocateMemory(paddedBlocks * sizeof(int));
        dLoewnerBlockDims = gpu->AllocateMemory(paddedBlocks * sizeof(int));
    }
    if (hLoewnerBlockStarts == NULL) {
        hLoewnerBlockStarts = (int*) gpu->CallocHost(sizeof(int), paddedBlocks);
        hLoewnerBlockDims = (int*) gpu->CallocHost(sizeof(int), paddedBlocks);
    }
    kLoewnerNumBlocks = numBlocks;

    for (int i = 0; i < numBlocks; i++) {
        hLoewnerBlockStarts[i] = blockStartsVec[i];
        hLoewnerBlockDims[i] = blockDimsVec[i];
    }

    for (int i = numBlocks; i < paddedBlocks; i++) {
        hLoewnerBlockStarts[i] = kPaddedStateCount;
        hLoewnerBlockDims[i]   = 0;
    }

    for (int i = 0; i < evalSize; ++i) {
        hLoewnerEigenValues[i] = (Real) eigenValues[i];
    }

    gpu->MemcpyHostToDevice(dLoewnerEigenValues,
                            hLoewnerEigenValues,
                            sizeof(Real) * evalSize);
    gpu->MemcpyHostToDevice(dLoewnerBlockStarts,
                            hLoewnerBlockStarts,
                            sizeof(int) * paddedBlocks);
    gpu->MemcpyHostToDevice(dLoewnerBlockDims,
                            hLoewnerBlockDims,
                            sizeof(int) * paddedBlocks);

    if (dLoewnerOutRateGrad == (GPUPtr)NULL) {
        dLoewnerOutRateGrad = gpu->AllocateMemory(S2 * sizeof(Real));
    }
    if (hTransformedAdjointsHost == NULL) {
        hTransformedAdjointsHost = (Real*) gpu->CallocHost(sizeof(Real), S2);
    }

    kLoewnerInfoBootstrapped = true;
    return BEAGLE_SUCCESS;
}



BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::uploadBastaSlabMetadata(const int* packed,
                                                                int packedLen) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::uploadBastaSlabMetadata\n");
#endif


    if (packed == NULL || packedLen < 11) {
        fprintf(stderr,
                "BeagleGPUImpl::uploadBastaSlabMetadata: packed payload "
                "missing or too short (packedLen=%d, minimum=11)\n",
                packedLen);
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }

    const int kPackedVersionExpected = 2;
    const int version        = packed[0];
    if (version != kPackedVersionExpected) {
        fprintf(stderr, "BeagleGPUImpl::uploadBastaSlabMetadata: unsupported "
                        "packed version %d (expected %d)\n",
                        version, kPackedVersionExpected);
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }

    const int branchCount = packed[1];
    const int coalCount = packed[2];
    const int branchOpTotal = packed[3];
    const int builderMaxDepth = packed[4];
    const int forwardBufCount = packed[5];
    const int totalSlabBlocks = packed[6];
    const int intervalCount = packed[7];
    const int slabOpsPerBlock = packed[8];
    const int slabDepthCap = packed[9];
    const int operationCount = packed[10];


    if (slabOpsPerBlock != kSlabOpsPerBlock) {
        fprintf(stderr,
            "BeagleGPUImpl::uploadBastaSlabMetadata: OPS_PER_BLOCK mismatch "
            "(packed=%d, expected=%d, paddedStateCount=%d)\n",
            slabOpsPerBlock, kSlabOpsPerBlock, kPaddedStateCount);
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }

    if (branchCount     < 0 || coalCount      < 0 || branchOpTotal < 0 ||
        builderMaxDepth < 0 || forwardBufCount < 0 || totalSlabBlocks < 0 ||
        intervalCount   < 0 || slabDepthCap   < 0 || operationCount  < 0) {
        fprintf(stderr,
                "BeagleGPUImpl::uploadBastaSlabMetadata: malformed header "
                "(one or more counts < 0)\n");
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }

    const long long flatTapeLen = (long long)branchOpTotal + branchCount;
    const long long expectedLen =
          11LL
        + (long long)branchCount
        + (long long)branchCount
        + (long long)branchCount
        + (long long)branchCount
        + (long long)branchCount
        + (long long)branchCount
        + (long long)branchCount + 1
        + (long long)branchCount
        + (long long)branchCount + 1
        + flatTapeLen
        + (long long)coalCount * 4
        + (long long)branchOpTotal * 4
        + (long long)slabDepthCap * 3
        + (long long)branchCount
        + (long long)intervalCount + 1
        + (long long)branchOpTotal
        + (long long)forwardBufCount
        + (long long)totalSlabBlocks * 4
        + (long long)operationCount * 5;

    if ((long long)packedLen != expectedLen) {
        fprintf(stderr, "BeagleGPUImpl::uploadBastaSlabMetadata: packed length "
                        "mismatch: got %d, expected %lld (branchCount=%d, "
                        "coalCount=%d, branchOpTotal=%d, totalSlabBlocks=%d, "
                        "intervalCount=%d, slabDepthCap=%d, forwardBufCount=%d)\n",
                        packedLen, expectedLen, branchCount, coalCount,
                        branchOpTotal, totalSlabBlocks, intervalCount,
                        slabDepthCap, forwardBufCount);
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }


    bool metadataPointersChanged = false;
    auto growHostInt = [&](int*& hostPtr, int oldCap, int newCap) {
        if (newCap > oldCap) {
            if (hostPtr != NULL) gpu->FreeHostMemory(hostPtr);
            hostPtr = (int*) gpu->CallocHost(sizeof(int), newCap);
        }
    };
    auto growHostReal = [&](Real*& hostPtr, int oldCap, int newCap) {
        if (newCap > oldCap) {
            if (hostPtr != NULL) gpu->FreeHostMemory(hostPtr);
            hostPtr = (Real*) gpu->CallocHost(sizeof(Real), newCap);
        }
    };
    auto growDevice = [&](GPUPtr& devPtr, int oldCap, int newCap, size_t elemSize) {
        if (newCap > oldCap) {
            if (devPtr != (GPUPtr)NULL) gpu->FreeMemory(devPtr);
            devPtr = gpu->AllocateMemory((size_t)newCap * elemSize);
            metadataPointersChanged = true;
        }
    };

    const int S = kPaddedStateCount;
    const int stride = kIndexOffsetPat;

    growHostInt(hBranchKb, kSlabBranchCount, branchCount);
    growHostInt(hBranchKTop, kSlabBranchCount, branchCount);
    growHostInt(hBranchTopBuf, kSlabBranchCount, branchCount);
    growHostInt(hBranchBotBuf, kSlabBranchCount, branchCount);
    growHostInt(hBranchOpFirst, kSlabBranchCount, branchCount);
    growHostInt(hBranchTimeStart, kSlabBranchCount, branchCount + 1);
    growHostInt(hBranchFirstBlock, kSlabBranchCount, branchCount);
    growDevice(dBranchKb, kSlabBranchCount, branchCount, sizeof(int));
    growDevice(dBranchKTop, kSlabBranchCount, branchCount, sizeof(int));
    growDevice(dBranchTopBuf, kSlabBranchCount, branchCount, sizeof(int));
    growDevice(dBranchBotBuf, kSlabBranchCount, branchCount, sizeof(int));
    growDevice(dBranchOpFirst, kSlabBranchCount, branchCount, sizeof(int));
    growDevice(dBranchTimeStart, kSlabBranchCount, branchCount + 1, sizeof(int));
    growDevice(dBranchFirstBlock, kSlabBranchCount, branchCount, sizeof(int));
    if (branchCount > kSlabBranchCount) kSlabBranchCount = branchCount;

    growHostReal(hBranchT, kSlabBranchTimeCap, branchOpTotal);
    growDevice(dBranchT, kSlabBranchTimeCap, branchOpTotal, sizeof(Real));
    if (branchOpTotal > kSlabBranchTimeCap) kSlabBranchTimeCap = branchOpTotal;

    growHostInt(hCoalDestBufs, kSlabCoalCount, coalCount);
    growHostInt(hCoalLeftAccBufs, kSlabCoalCount, coalCount);
    growHostInt(hCoalRightAccBufs, kSlabCoalCount, coalCount);
    growHostInt(hCoalIntervals, kSlabCoalCount, coalCount);
    growDevice(dCoalDestBufs, kSlabCoalCount, coalCount, sizeof(int));
    growDevice(dCoalLeftAccBufs, kSlabCoalCount, coalCount, sizeof(int));
    growDevice(dCoalRightAccBufs, kSlabCoalCount, coalCount, sizeof(int));
    growDevice(dCoalIntervals, kSlabCoalCount, coalCount, sizeof(int));
    if (coalCount > kSlabCoalCount) kSlabCoalCount = coalCount;

    growHostInt(hBranchSlabList, kSlabBranchListCap, branchCount);
    growDevice(dBranchSlabList, kSlabBranchListCap, branchCount, sizeof(int));
    if (branchCount > kSlabBranchListCap) kSlabBranchListCap = branchCount;

    growHostInt(hBranchSlabStart, kSlabSlabCap, slabDepthCap);
    growHostInt(hCoalSlabStart, kSlabSlabCap, slabDepthCap);
    growHostInt(hSlabBlockStart, kSlabSlabCap, slabDepthCap);
    if (slabDepthCap > kSlabSlabCap) kSlabSlabCap = slabDepthCap;

    growHostInt(hOpInBufOff, kSlabOpCap, branchOpTotal);
    growHostInt(hOpKIn, kSlabOpCap, branchOpTotal);
    growHostInt(hOpKAcc, kSlabOpCap, branchOpTotal);
    growHostInt(hOpHasAcc, kSlabOpCap, branchOpTotal);
    growHostInt(hIntervalOpListCSR, kSlabOpCap, branchOpTotal);
    growDevice(dOpInBufOff, kSlabOpCap, branchOpTotal, sizeof(int));
    growDevice(dOpKIn, kSlabOpCap, branchOpTotal, sizeof(int));
    growDevice(dOpKAcc, kSlabOpCap, branchOpTotal, sizeof(int));
    growDevice(dOpHasAcc, kSlabOpCap, branchOpTotal, sizeof(int));
    growDevice(dIntervalOpListCSR,  kSlabOpCap, branchOpTotal, sizeof(int));
    if (branchOpTotal > kSlabOpCap) kSlabOpCap = branchOpTotal;


    {
        const int newReduceCap = operationCount;
        const int newReduceLen = 5 * operationCount;
        if (newReduceCap > kSlabOpReduceCap) {
            if (hOpReduceTable != NULL) gpu->FreeHostMemory(hOpReduceTable);
            const int hostInts = newReduceLen + (newReduceLen >> 2) + 5;
            hOpReduceTable = (int*) gpu->CallocHost(sizeof(int), hostInts);
            if (dOpReduceTable != (GPUPtr)NULL) gpu->FreeMemory(dOpReduceTable);
            dOpReduceTable = gpu->AllocateMemory((size_t)hostInts * sizeof(int));
            kSlabOpReduceCap = newReduceCap;
            metadataPointersChanged = true;
        }
    }

    {
        size_t need = (size_t)branchOpTotal * S * sizeof(Real);
        if (dHazardEigenPerOp == (GPUPtr)NULL || need > kHazardEigenPerOpBytes) {
            if (dHazardEigenPerOp != (GPUPtr)NULL) gpu->FreeMemory(dHazardEigenPerOp);
            size_t alloc = need + need / 4 + (size_t)S * sizeof(Real);
            dHazardEigenPerOp = gpu->AllocateMemory(alloc);
            kHazardEigenPerOpBytes = alloc;
            metadataPointersChanged = true;
        }
    }

    {   size_t needTilde = (size_t)kBufferCount * stride * sizeof(Real);
        if (dPartialsTilde == (GPUPtr)NULL || needTilde > kPartialsTildeBytes) {
            if (dPartialsTilde != (GPUPtr)NULL) gpu->FreeMemory(dPartialsTilde);
            kPartialsTildeBytes = needTilde;
            dPartialsTilde = gpu->AllocateMemory(kPartialsTildeBytes);
            metadataPointersChanged = true;
        }
    }

    if (dGEigen == (GPUPtr)NULL) {
        dGEigen = gpu->AllocateMemory((size_t)S * S * sizeof(Real));
        metadataPointersChanged = true;
    }

    if (intervalCount > 0) {
        size_t needBL = (size_t)intervalCount * sizeof(Real);
        if (needBL > kIntervalBLBytes) {
            if (dIntervalBranchLengths != (GPUPtr)NULL) gpu->FreeMemory(dIntervalBranchLengths);
            size_t alloc = needBL + needBL / 4 + sizeof(Real);
            dIntervalBranchLengths = gpu->AllocateMemory(alloc);
            kIntervalBLBytes = alloc;
            if (hIntervalBranchLengths != NULL) gpu->FreeHostMemory(hIntervalBranchLengths);
            hIntervalBranchLengths = (Real*) gpu->CallocHost(sizeof(Real),
                (size_t)intervalCount + (size_t)intervalCount / 4 + 1);
            metadataPointersChanged = true;
        }
    }


    if (totalSlabBlocks > 0) {
        size_t needCarry = (size_t)totalSlabBlocks * S * sizeof(Real);
        if (needCarry > kSlabCarryBytes) {
            if (dSlabCarryOut != (GPUPtr)NULL) gpu->FreeMemory(dSlabCarryOut);
            if (dSlabCarryPrefix != (GPUPtr)NULL) gpu->FreeMemory(dSlabCarryPrefix);
            if (dSlabAlpha != (GPUPtr)NULL) gpu->FreeMemory(dSlabAlpha);
            size_t alloc = needCarry + needCarry / 4 + (size_t)S * sizeof(Real);
            dSlabCarryOut = gpu->AllocateMemory(alloc);
            dSlabCarryPrefix = gpu->AllocateMemory(alloc);
            dSlabAlpha = gpu->AllocateMemory(alloc * 2);
            kSlabCarryBytes = alloc;
            metadataPointersChanged = true;
        }
    }

    if (branchOpTotal > 0) {
        size_t needA = (size_t)branchOpTotal * S * 2 * sizeof(Real);
        if (needA > kSlabAStashBytes) {
            if (dSlabAStash != (GPUPtr)NULL) gpu->FreeMemory(dSlabAStash);
            size_t alloc = needA + needA / 4 + (size_t)S * 2 * sizeof(Real);
            dSlabAStash = gpu->AllocateMemory(alloc);
            kSlabAStashBytes = alloc;
            metadataPointersChanged = true;
        }
    }

    if (branchCount > 0) {
        size_t needY = (size_t)branchCount * S * sizeof(Real);
        if (needY > kSlabYBottomBytes) {
            if (dSlabYBottomEigen != (GPUPtr)NULL) gpu->FreeMemory(dSlabYBottomEigen);
            size_t alloc = needY + needY / 4 + (size_t)S * sizeof(Real);
            dSlabYBottomEigen = gpu->AllocateMemory(alloc);
            kSlabYBottomBytes = alloc;
            metadataPointersChanged = true;
        }
    }

    growHostInt(hForwardBufList, kSlabForwardBufCap, forwardBufCount);
    growDevice(dForwardBufList,  kSlabForwardBufCap, forwardBufCount, sizeof(int));
    if (forwardBufCount > kSlabForwardBufCap) kSlabForwardBufCap = forwardBufCount;

    if (intervalCount > 0) {
        size_t needCS = (size_t)(intervalCount + 1) * sizeof(int);
        if (needCS > kIntervalOpStartBytes) {
            if (dIntervalOpStartCSR != (GPUPtr)NULL) gpu->FreeMemory(dIntervalOpStartCSR);
            size_t alloc = needCS + needCS / 4 + sizeof(int);
            dIntervalOpStartCSR = gpu->AllocateMemory(alloc);
            kIntervalOpStartBytes = alloc;
            if (hIntervalOpStartCSR != NULL) gpu->FreeHostMemory(hIntervalOpStartCSR);
            hIntervalOpStartCSR = (int*) gpu->CallocHost(sizeof(int),
                (size_t)intervalCount + (size_t)intervalCount / 4 + 2);
            metadataPointersChanged = true;
        }
    }

    if (totalSlabBlocks > 0) {
        growHostInt(hSlabBlockBranchIdx, kSlabBlockCap, totalSlabBlocks);
        growHostInt(hSlabBlockChunkStart, kSlabBlockCap, totalSlabBlocks);
        growHostInt(hSlabBlockChunkLen, kSlabBlockCap, totalSlabBlocks);
        growHostInt(hSlabBlockChunkIdx, kSlabBlockCap, totalSlabBlocks);
        growDevice(dSlabBlockBranchIdx, kSlabBlockCap, totalSlabBlocks, sizeof(int));
        growDevice(dSlabBlockChunkStart, kSlabBlockCap, totalSlabBlocks, sizeof(int));
        growDevice(dSlabBlockChunkLen, kSlabBlockCap, totalSlabBlocks, sizeof(int));
        growDevice(dSlabBlockChunkIdx, kSlabBlockCap, totalSlabBlocks, sizeof(int));
        if (totalSlabBlocks > kSlabBlockCap) kSlabBlockCap = totalSlabBlocks;
    }


    auto copyTo = [&](int* dst, int& cursor, int n) {
        if (n > 0 && dst != NULL) {
            std::memcpy(dst, packed + cursor, sizeof(int) * (size_t)n);
        }
        cursor += n;
    };
    auto skip = [&](int& cursor, int n) {
        cursor += n;
    };

    int p = 11;
    copyTo(hBranchKb, p, branchCount);
    copyTo(hBranchKTop, p, branchCount);
    copyTo(hBranchTopBuf, p, branchCount);
    copyTo(hBranchBotBuf, p, branchCount);
    skip(p, branchCount);
    copyTo(hBranchOpFirst, p, branchCount);
    copyTo(hBranchTimeStart, p, branchCount + 1);
    copyTo(hBranchFirstBlock, p, branchCount);
    skip(p, branchCount + 1);
    skip(p, (int)flatTapeLen);
    copyTo(hCoalDestBufs, p, coalCount);
    copyTo(hCoalLeftAccBufs, p, coalCount);
    copyTo(hCoalRightAccBufs, p, coalCount);
    copyTo(hCoalIntervals, p, coalCount);
    copyTo(hOpInBufOff, p, branchOpTotal);
    copyTo(hOpKIn, p, branchOpTotal);
    copyTo(hOpKAcc, p, branchOpTotal);
    copyTo(hOpHasAcc, p, branchOpTotal);
    copyTo(hBranchSlabStart, p, slabDepthCap);
    copyTo(hCoalSlabStart, p, slabDepthCap);
    copyTo(hSlabBlockStart, p, slabDepthCap);
    copyTo(hBranchSlabList, p, branchCount);
    if (intervalCount > 0) {
        copyTo(hIntervalOpStartCSR, p, intervalCount + 1);
    } else {
        skip(p, intervalCount + 1);
    }
    copyTo(hIntervalOpListCSR, p, branchOpTotal);
    copyTo(hForwardBufList, p, forwardBufCount);
    copyTo(hSlabBlockBranchIdx, p, totalSlabBlocks);
    copyTo(hSlabBlockChunkStart, p, totalSlabBlocks);
    copyTo(hSlabBlockChunkLen, p, totalSlabBlocks);
    copyTo(hSlabBlockChunkIdx, p, totalSlabBlocks);
    copyTo(hOpReduceTable, p, operationCount * 5);
    (void)p;

    gpu->MemcpyHostToDevice(dBranchKb, hBranchKb, sizeof(int) * branchCount);
    gpu->MemcpyHostToDevice(dBranchKTop, hBranchKTop, sizeof(int) * branchCount);
    gpu->MemcpyHostToDevice(dBranchTopBuf, hBranchTopBuf, sizeof(int) * branchCount);
    gpu->MemcpyHostToDevice(dBranchBotBuf, hBranchBotBuf, sizeof(int) * branchCount);
    gpu->MemcpyHostToDevice(dBranchOpFirst, hBranchOpFirst, sizeof(int) * branchCount);
    gpu->MemcpyHostToDevice(dBranchTimeStart, hBranchTimeStart, sizeof(int) * (branchCount + 1));
    gpu->MemcpyHostToDevice(dCoalDestBufs, hCoalDestBufs, sizeof(int) * coalCount);
    gpu->MemcpyHostToDevice(dCoalLeftAccBufs, hCoalLeftAccBufs, sizeof(int) * coalCount);
    gpu->MemcpyHostToDevice(dCoalRightAccBufs, hCoalRightAccBufs, sizeof(int) * coalCount);
    gpu->MemcpyHostToDevice(dCoalIntervals, hCoalIntervals, sizeof(int) * coalCount);
    gpu->MemcpyHostToDevice(dBranchSlabList, hBranchSlabList, sizeof(int) * branchCount);
    if (branchOpTotal > 0) {
        gpu->MemcpyHostToDevice(dOpInBufOff, hOpInBufOff, sizeof(int) * branchOpTotal);
        gpu->MemcpyHostToDevice(dOpKIn, hOpKIn, sizeof(int) * branchOpTotal);
        gpu->MemcpyHostToDevice(dOpKAcc, hOpKAcc,  sizeof(int) * branchOpTotal);
        gpu->MemcpyHostToDevice(dOpHasAcc, hOpHasAcc, sizeof(int) * branchOpTotal);
    }
    if (operationCount > 0) {
        gpu->MemcpyHostToDevice(dOpReduceTable, hOpReduceTable,
                                sizeof(int) * (size_t)operationCount * 5);
    }
    if (intervalCount > 0 && branchOpTotal > 0) {
        gpu->MemcpyHostToDevice(dIntervalOpStartCSR, hIntervalOpStartCSR,
                                sizeof(int) * (intervalCount + 1));
        gpu->MemcpyHostToDevice(dIntervalOpListCSR,  hIntervalOpListCSR,
                                sizeof(int) * branchOpTotal);
    }
    if (forwardBufCount > 0) {
        gpu->MemcpyHostToDevice(dForwardBufList, hForwardBufList,
                                sizeof(int) * forwardBufCount);
    }
    if (totalSlabBlocks > 0) {
        gpu->MemcpyHostToDevice(dSlabBlockBranchIdx,  hSlabBlockBranchIdx,
                                sizeof(int) * totalSlabBlocks);
        gpu->MemcpyHostToDevice(dSlabBlockChunkStart, hSlabBlockChunkStart,
                                sizeof(int) * totalSlabBlocks);
        gpu->MemcpyHostToDevice(dSlabBlockChunkLen, hSlabBlockChunkLen,
                                sizeof(int) * totalSlabBlocks);
        gpu->MemcpyHostToDevice(dSlabBlockChunkIdx, hSlabBlockChunkIdx,
                                sizeof(int) * totalSlabBlocks);
    }
    gpu->MemcpyHostToDevice(dBranchFirstBlock, hBranchFirstBlock, sizeof(int) * branchCount);

    kSlabBranchCountActive = branchCount;
    kSlabCoalCountActive = coalCount;
    kSlabBranchOpTotalActive = branchOpTotal;
    kSlabNumEvBlocks = kLoewnerNumBlocks;
    kMaxSlabDepth = builderMaxDepth;
    kForwardBufCount = forwardBufCount;
    kBastaOpReduceCount = operationCount;
    kBastaSlabMetadataUploaded = true;

    {
        kForwardSlabPipelineEnabled = kCfgUseForwardSlab;
        kAdjointSlabPipelineEnabled = kCfgUseAdjointSlab;
        if (!kBastaPipelineAnnounced) {
            const char* cfgTag;
            if (kForwardSlabPipelineEnabled && kAdjointSlabPipelineEnabled) {
                cfgTag = "FULL-SLAB   (fwd=slab,   adj=slab)";
            } else if (!kForwardSlabPipelineEnabled && kAdjointSlabPipelineEnabled) {
                cfgTag = "FWD-LEGACY  (fwd=legacy, adj=slab)";
            } else if (kForwardSlabPipelineEnabled && !kAdjointSlabPipelineEnabled) {
                cfgTag = "ADJ-LEGACY  (fwd=slab,   adj=legacy)";
            } else {
                cfgTag = "FULL-LEGACY (fwd=legacy, adj=legacy)";
            }
            fprintf(stderr,
                "BeagleGPUImpl: BASTA pipeline version = %s\n",
                cfgTag);
            kBastaPipelineAnnounced = true;
        }
    }

    if (metadataPointersChanged) {
        if (kForwardSlabGraphExec != NULL) {
            gpu->DestroyGraph(kForwardSlabGraphExec);
            kForwardSlabGraphExec = NULL;
        }
        kForwardSlabGraphValid = false;
        kForwardSlabGraphFingerprint = 0;
        kForwardSlabGraphIntervalCount = 0;
        kForwardSlabGraphNumEvBlocks = -1;
        if (kAdjointGraphExec != NULL) {
            gpu->DestroyGraph(kAdjointGraphExec);
            kAdjointGraphExec = NULL;
        }
        kAdjointGraphValid = false;
        kAdjointGraphFingerprint = 0;
        kAdjointGraphIntervalCount = 0;
        kAdjointGraphNumEvBlocks = -1;
    }

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::uploadBastaSlabMetadata\n");
#endif
    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::getBastaSlabConstants(int* opsPerBlock,
                                                              int* indexOffsetPat) {
    if (opsPerBlock == NULL || indexOffsetPat == NULL) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    *opsPerBlock    = kSlabOpsPerBlock;
    *indexOffsetPat = (int) kIndexOffsetPat;
    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::accumulateBastaPartials(const int* operations,
	     				  									   int operationCount,
							  	     				  		   const int* intervalStarts,
	     				  									   int intervalStartsCount,
                                                               const double* intervalLengths,
                                                               const int populationSizesIndex,
                                                               int coalescentIndex,
                                                               double* out) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::accumulateBastaPartials\n");
#endif
    GPUPtr coalescent = dCoalescentBuffers;
    const GPUPtr sizes = dFrequencies[populationSizesIndex];
    const int numOps = BEAGLE_BASTA_OP_COUNT;
    const int blockSize = kSumIntervalBlockSize * 8;
    const int start = 0;
    const int end = operationCount;

    int numBlocks = 2 * (operationCount + blockSize - 1) / blockSize; // Total number of blocks

    gpu->MemcpyHostToDevice(dBastaMemory, hBastazeroes, sizeof(Real) * 4 * kPaddedStateCount * kCoalescentBufferLength);

    if (kBastaSlabMetadataUploaded
            && dOpReduceTable != (GPUPtr)NULL
            && kBastaOpReduceCount == operationCount) {
        kernels->reduceWithinIntervalMergedSlab(dOpReduceTable, dPartialsOrigin, dBastaMemory,
                     start, end, numBlocks, kCoalescentBufferLength);
    } else {
        kernels->reduceWithinIntervalMerged(dBastaOperationQueue, dPartialsOrigin, dBastaMemory, numOps,
                     start, end, numBlocks, kCoalescentBufferLength);
    }


    for (int i = 0; i < intervalStartsCount; ++i) {
        hBastaDistance[i] = (Real) intervalLengths[i];
    }

    gpu->MemcpyHostToDevice(dBastaDistance, hBastaDistance, sizeof(Real) * kCoalescentBufferLength);

    kernels->reduceAcrossIntervals(dBastaMemory, dBastaDistance, dBastaLogL, sizes, coalescent,
                                  intervalStartsCount, kCoalescentBufferLength);

    gpu->MemcpyDeviceToHost(hBastaLogL, dBastaLogL, sizeof(Real) * kBastaIntervalBlockCount);
    Real logLSum = (Real) 0.0;
    for (int i = 0; i < kBastaIntervalBlockCount; i++) {
        logLSum += hBastaLogL[i];
    }
    out[0] = (double) logLSum;

#ifdef BEAGLE_DEBUG_SYNCH
            gpu->SynchronizeHost();
#endif

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::accumulateBastaPartials\n");
#endif  		
  				  				  														   
	return BEAGLE_SUCCESS;
}


BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::accumulateBastaPartialsGrad(const int *operations,
                                                                    const int operationCount,
                                                                    const int *intervalStarts,
                                                                    const int intervalStartsCount,
                                                                    const double *intervalLengths,
                                                                    const int populationSizesIndex,
                                                                    const int coalescentIndex,
                                                                    int eigenIndex,
                                                                    int partialAdjointBufferBase,
                                                                    int matrixAdjointBufferBase,
                                                                    double *popSizeGradOut,
                                                                    double *out) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::accumulateBastaPartialsGrad\n");
#endif

    if (!kGradBuffersAllocated) {
        fprintf(stderr, "BeagleGPUImpl::accumulateBastaPartialsGrad - gradient buffers not allocated\n");
        return BEAGLE_ERROR_GENERAL;
    }
    if (eigenIndex < 0 || eigenIndex >= kEigenDecompCount) {
        fprintf(stderr, "BeagleGPUImpl::accumulateBastaPartialsGrad - eigenIndex %d out of range [0,%d)\n",
                eigenIndex, kEigenDecompCount);
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    if (hStashedEval == NULL || hStashedEval[eigenIndex] == NULL) {
        fprintf(stderr, "BeagleGPUImpl::accumulateBastaPartialsGrad - eigen decomposition %d not set\n",
                eigenIndex);
        return BEAGLE_ERROR_GENERAL;
    }

    ensureBastaEigenBuffers();
    const GPUPtr dRawEvec_e = dRawEvec[eigenIndex];
    const GPUPtr dRawIevc_e = dRawIevc[eigenIndex];
    const GPUPtr dEvecT_e = dEvecT[eigenIndex];
    const GPUPtr dInverseEvecT_e = dInverseEvecT[eigenIndex];

    const int S = kPaddedStateCount;
    const int S2 = S * S;
    const int numOps = BEAGLE_BASTA_OP_COUNT;
    const int L = kCoalescentBufferLength;
    const int intervalCount = intervalStartsCount - 1;

    GPUPtr coalescent = dCoalescentBuffers;
    const GPUPtr sizes = dFrequencies[populationSizesIndex];

    if (kAdjointGradMode && kAdjointGradBuffersAllocated) {
        if (popSizeGradOut != NULL) {
            std::fill(popSizeGradOut, popSizeGradOut + kStateCount, 0.0);
        }

        if (partialAdjointBufferBase < 0 || partialAdjointBufferBase >= kBufferCount) {
            fprintf(stderr,
                    "BeagleGPUImpl::accumulateBastaPartialsGrad - partialAdjointBufferBase=%d "
                    "out of range [0,%d)\n", partialAdjointBufferBase, kBufferCount);
            return BEAGLE_ERROR_OUT_OF_RANGE;
        }
        if (matrixAdjointBufferBase < 0 || matrixAdjointBufferBase >= kMatrixCount) {
            fprintf(stderr,
                    "BeagleGPUImpl::accumulateBastaPartialsGrad - matrixAdjointBufferBase=%d "
                    "out of range [0,%d)\n", matrixAdjointBufferBase, kMatrixCount);
            return BEAGLE_ERROR_OUT_OF_RANGE;
        }

        if (kIndexOffsetMat != kMatrixSize) {
            fprintf(stderr,
                    "BeagleGPUImpl::accumulateBastaPartialsGrad - GPU adjoint requires "
                    "dMatricesOrigin slot stride == kPaddedStateCount^2 (got %d vs %d). ",
                    kIndexOffsetMat, kMatrixSize);
            return BEAGLE_ERROR_GENERAL;
        }


        const size_t adjPartialCount = (size_t)(kBufferCount - partialAdjointBufferBase);
        const size_t adjMatrixCount = (size_t)(kMatrixCount - matrixAdjointBufferBase);
        const size_t adjPartSize  = adjPartialCount * (size_t)kIndexOffsetPat * sizeof(Real);
        const size_t adjMatSize = adjMatrixCount  * (size_t)kIndexOffsetMat * sizeof(Real);
        // views for this call only (on OpenCL sub-buffers, cl_mem objects): released before every return below
        GPUPtr dPartialAdjoint = gpu->CreateSubPointer(
            dPartialsOrigin,
            (size_t)partialAdjointBufferBase * (size_t)kIndexOffsetPat * sizeof(Real),
            adjPartSize);
        GPUPtr dMatrixAdjoint = gpu->CreateSubPointer(
            dMatricesOrigin,
            (size_t)matrixAdjointBufferBase * (size_t)kIndexOffsetMat * sizeof(Real),
            adjMatSize);
        auto releaseAdjointViews = [&]() {
            gpu->ReleaseSubPointer(dPartialAdjoint, dPartialsOrigin);
            gpu->ReleaseSubPointer(dMatrixAdjoint, dMatricesOrigin);
        };

        const bool skipOpQueueUpload =
            kAdjointSlabPipelineEnabled && kBastaSlabMetadataUploaded;
        bool opsChanged = (!kBastaOpsUploaded || kBastaOpsCount != operationCount);
        if (opsChanged && !skipOpQueueUpload) {
            uploadBastaOperationQueue(operations, operationCount);
        }


        auto writeBackPopSizeGrad = [&]() {
            if (popSizeGradOut == NULL) return;
            if (hPopSizeGradHost == NULL) return;
            gpu->MemcpyDeviceToHost(hPopSizeGradHost,
                                    dAdjointPopSizeGrad,
                                    sizeof(Real) * kPaddedStateCount);
            gpu->SynchronizeHost();
            beagleMemCpy(popSizeGradOut, hPopSizeGradHost, kStateCount);
        };


        size_t adjPopSize  = (size_t)S * sizeof(Real);
        size_t hazardSize  = (size_t)4 * L * S * sizeof(Real);
        gpu->MemsetZeroAsync(dPartialAdjoint, adjPartSize);
        gpu->MemsetZeroAsync(dAdjointPopSizeGrad, adjPopSize);
        gpu->MemsetZeroAsync(dHazardAdjoints, hazardSize);
        if (!kAdjointSlabPipelineEnabled) {
            gpu->MemsetZeroAsync(dMatrixAdjoint, adjMatSize);
        } else {
            (void) adjMatSize;
        }


        for (int i = 0; i < intervalCount; ++i) {
            hBastaDistance[i] = (Real) intervalLengths[i];
        }

        uint64_t metaFingerprint = basta_hash_int_array(operations,
                                                        (size_t)operationCount * numOps,
                                                        (uint64_t)operationCount);
        metaFingerprint = basta_hash_int_array(intervalStarts,
                                               (size_t)intervalStartsCount,
                                               metaFingerprint);

        metaFingerprint = basta_hash_int_array(&eigenIndex, 1, metaFingerprint);

        bool metaCacheHit = kAdjointMetaCached
                           && !opsChanged
                           && metaFingerprint == kAdjointMetaFingerprint
                           && kAdjointMetaIntervalCount == intervalCount;

        if (!metaCacheHit) {
            int allocSize = intervalCount + 1;
            if (allocSize > kAdjointIntervalNumbersSize) {
                if (dAdjointIntervalNumbers != (GPUPtr)NULL) gpu->FreeMemory(dAdjointIntervalNumbers);
                if (dAdjointIntervalStarts != (GPUPtr)NULL) gpu->FreeMemory(dAdjointIntervalStarts);
                if (dAdjointMatTransIndices != (GPUPtr)NULL) gpu->FreeMemory(dAdjointMatTransIndices);
                if (dAdjointCoalOps != (GPUPtr)NULL) gpu->FreeMemory(dAdjointCoalOps);
                dAdjointIntervalNumbers = gpu->AllocateMemory(allocSize * sizeof(int));
                dAdjointIntervalStarts = gpu->AllocateMemory(allocSize * sizeof(int));
                dAdjointMatTransIndices = gpu->AllocateMemory(allocSize * sizeof(int));
                dAdjointCoalOps = gpu->AllocateMemory(allocSize * sizeof(int));
                if (hAdjointIntervalNumbers != NULL) gpu->FreeHostMemory(hAdjointIntervalNumbers);
                hAdjointIntervalNumbers = (int*) gpu->CallocHost(sizeof(int), allocSize);
                if (hAdjointIntervalStarts != NULL) gpu->FreeHostMemory(hAdjointIntervalStarts);
                hAdjointIntervalStarts = (int*) gpu->CallocHost(sizeof(int), allocSize);
                if (hAdjointCoalOps != NULL) gpu->FreeHostMemory(hAdjointCoalOps);
                hAdjointCoalOps = (int*) gpu->CallocHost(sizeof(int), allocSize);
                if (hAdjointMatTransIndices != NULL) gpu->FreeHostMemory(hAdjointMatTransIndices);
                hAdjointMatTransIndices = (int*) gpu->CallocHost(sizeof(int), allocSize);
                kAdjointIntervalNumbersSize = allocSize;
            }


            const int matStride = kPaddedStateCount * kPaddedStateCount;
            int maxOpsPerInterval = 0;
            for (int i = 0; i < intervalCount; i++) {
                int start = intervalStarts[i];
                int end = intervalStarts[i + 1];
                hAdjointIntervalNumbers[i] = operations[start * numOps + 7];
                hAdjointIntervalStarts[i] = start;
                hAdjointMatTransIndices[i] = operations[(end - 1) * numOps + 2] * matStride;

                int opsInInterval = end - start;
                if (opsInInterval > maxOpsPerInterval) maxOpsPerInterval = opsInInterval;

                int coalOp = -1;
                for (int idx = start; idx < end; idx++) {
                    if (operations[idx * numOps + 3] >= 0) {
                        coalOp = idx;
                        break;
                    }
                }
                hAdjointCoalOps[i] = coalOp;
            }
            hAdjointIntervalStarts[intervalCount] = intervalStarts[intervalCount];
            kAdjointMaxOpsPerInterval = maxOpsPerInterval;


            gpu->MemcpyHostToDevice(dAdjointIntervalNumbers, hAdjointIntervalNumbers, intervalCount * sizeof(int));
            gpu->MemcpyHostToDevice(dAdjointIntervalStarts,  hAdjointIntervalStarts, (intervalCount + 1) * sizeof(int));
            gpu->MemcpyHostToDevice(dAdjointMatTransIndices, hAdjointMatTransIndices, intervalCount * sizeof(int));
            gpu->MemcpyHostToDevice(dAdjointCoalOps, hAdjointCoalOps, intervalCount * sizeof(int));

            int requiredOpCap = operationCount;
            if (requiredOpCap > kScratchOpCapacity) {
                size_t scratchBytes = (size_t)requiredOpCap * S * sizeof(Real);
                if (dScratchYBar != (GPUPtr)NULL) gpu->FreeMemory(dScratchYBar);
                dScratchYBar = gpu->AllocateMemory(scratchBytes);
                kScratchOpCapacity = requiredOpCap;
            }
            if (requiredOpCap > kScratchXOpCapacity) {
                size_t scratchBytes = (size_t)requiredOpCap * S * sizeof(Real);
                if (dScratchX != (GPUPtr)NULL) gpu->FreeMemory(dScratchX);
                dScratchX = gpu->AllocateMemory(scratchBytes);
                kScratchXOpCapacity = requiredOpCap;
            }
            int requiredCoalCap = intervalCount;
            if (requiredCoalCap > kCoalRightCapacity) {
                size_t coalBytes = (size_t)requiredCoalCap * S * sizeof(Real);
                if (dCoalRightYBar != (GPUPtr)NULL) gpu->FreeMemory(dCoalRightYBar);
                if (dCoalRightX != (GPUPtr)NULL) gpu->FreeMemory(dCoalRightX);
                dCoalRightYBar = gpu->AllocateMemory(coalBytes);
                dCoalRightX = gpu->AllocateMemory(coalBytes);
                kCoalRightCapacity = requiredCoalCap;
            }
            if (kAdjointSlabPipelineEnabled) {
                if (!kLoewnerInfoBootstrapped) {
                    int rc = ensureLoewnerInfoUploaded(eigenIndex);
                    if (rc != BEAGLE_SUCCESS) { releaseAdjointViews(); return rc; }
                }

                if (!kBastaSlabMetadataUploaded) {
                    fprintf(stderr,
                        "BeagleGPUImpl: adjoint slab pipeline invoked before "
                        "slab metadata was uploaded. Caller must invoke "
                        "uploadBastaSlabMetadata() prior to "
                        "accumulateBastaPartialsGrad().\n");
                    kAdjointSlabPipelineEnabled = false;
                } else {
                    int slabOpCap = kSlabBranchOpTotalActive;
                    if (slabOpCap > kScratchOpCapacity) {
                        size_t scratchBytes = (size_t)slabOpCap * S * sizeof(Real);
                        if (dScratchYBar != (GPUPtr)NULL) gpu->FreeMemory(dScratchYBar);
                        dScratchYBar = gpu->AllocateMemory(scratchBytes);
                        kScratchOpCapacity = slabOpCap;
                    }
                }
            }

            kAdjointMetaCached = true;
            kAdjointMetaFingerprint = metaFingerprint;
            kAdjointMetaIntervalCount = intervalCount;
        }

        if (kAdjointSlabPipelineEnabled) {

            int eigenRc = ensureLoewnerInfoUploaded(eigenIndex);
            if (eigenRc != BEAGLE_SUCCESS) { releaseAdjointViews(); return eigenRc; }

            kSlabNumEvBlocks = kLoewnerNumBlocks;

            const int kMatStride = S2;
            const bool useEdgeBL =
                (hEdgeLengthsGrad != NULL) &&
                (hAdjointMatTransIndices != NULL);

            auto branchLenForAbsInt = [&] (int absInterval) -> Real {
                if (useEdgeBL && absInterval >= 0 && absInterval < intervalCount) {
                    int matOff = hAdjointMatTransIndices[absInterval];
                    int matIdx = (kMatStride > 0) ? (matOff / kMatStride) : matOff;
                    if (matIdx >= 0 && matIdx < kMatrixCount) {
                        Real bl = hEdgeLengthsGrad[matIdx];
                        if (bl != (Real) 0.0) return bl;
                    }
                }
                if (absInterval >= 0 && absInterval < intervalCount) {
                    return (Real) intervalLengths[absInterval];
                }
                return (Real) 0.0;
            };


            if (hIntervalBranchLengths != NULL) {
                for (int k = 0; k < intervalCount; ++k) {
                    hIntervalBranchLengths[k] = branchLenForAbsInt(k);
                }
                gpu->MemcpyHostToDevice(dIntervalBranchLengths,
                                        hIntervalBranchLengths,
                                        sizeof(Real) * (size_t)intervalCount);
            }


            auto cachedBL = [&](int absInterval) -> Real {
                if (absInterval >= 0 && absInterval < intervalCount &&
                    hIntervalBranchLengths != NULL) {
                    return hIntervalBranchLengths[absInterval];
                }
                return (Real) 0.0;
            };

            int branchTimeTotal = 0;
            Real maxBranchT = (Real) 0.0;
            for (int bi = 0; bi < kSlabBranchCountActive; ++bi) {
                int kTop = hBranchKTop[bi];
                int K_b = hBranchKb[bi];
                int timeStart = hBranchTimeStart[bi];

                Real cumT = (Real) 0.0;
                for (int n = 1; n <= K_b; ++n) {
                    int absInterval = kTop - (n - 1);
                    cumT += cachedBL(absInterval);
                    hBranchT[timeStart + n - 1] = cumT;
                }
                if (cumT > maxBranchT) maxBranchT = cumT;
                branchTimeTotal = std::max(branchTimeTotal, timeStart + K_b);
            }

            if (branchTimeTotal > 0) {
                gpu->MemcpyHostToDevice(dBranchT, hBranchT,
                    sizeof(Real) * (size_t)branchTimeTotal);
            }

            Real maxAbsReEig = (Real) 0.0;
            if (hLoewnerEigenValues != NULL) {
                for (int i = 0; i < kStateCount; ++i) {
                    Real v = hLoewnerEigenValues[i];
                    Real av = (v < (Real) 0.0) ? -v : v;
                    if (av > maxAbsReEig) maxAbsReEig = av;
                }
            }
            const double anchorTrigger = (sizeof(Real) >= sizeof(double)) ? 700.0 : 80.0;
            const double anchorRelease = (sizeof(Real) >= sizeof(double)) ? 560.0 : 64.0;
            double anchorMetric = (double) maxBranchT * (double) maxAbsReEig;
            int useAnchor;
            if (anchorMetric <= 0.0) {
                useAnchor = kSlabAnchorActive ? 1 : 0;
            } else {
                useAnchor = kSlabAnchorActive
                            ? (anchorMetric > anchorRelease ? 1 : 0)
                            : (anchorMetric > anchorTrigger ? 1 : 0);
            }
            if (useAnchor && !kSlabAnchorActive) {
                fprintf(stderr,
                    "BeagleGPUImpl: BASTA slab anchor path ENGAGED "
                    "(maxT*max|Re(lambda)| = %g > %g)\n",
                    anchorMetric, anchorTrigger);
            } else if (!useAnchor && kSlabAnchorActive) {
                fprintf(stderr,
                    "BeagleGPUImpl: BASTA slab anchor path released "
                    "(maxT*max|Re(lambda)| = %g <= %g)\n",
                    anchorMetric, anchorRelease);
            }
            kSlabAnchorActive = (useAnchor != 0);

            {
                size_t loewnerExpNeed =
                    (size_t) 3 * (size_t) S * (size_t) intervalCount * sizeof(Real);
                if (loewnerExpNeed > 0 &&
                    (dLoewnerExp == (GPUPtr)NULL || loewnerExpNeed > kLoewnerExpBytes)) {
                    if (dLoewnerExp != (GPUPtr)NULL) gpu->FreeMemory(dLoewnerExp);
                    size_t alloc = loewnerExpNeed + loewnerExpNeed / 4 + sizeof(Real);
                    dLoewnerExp = gpu->AllocateMemory(alloc);
                    kLoewnerExpBytes = alloc;
                }
            }

            bool graphSupported = gpu->SupportsGraphCapture();
            bool graphReady = graphSupported
                              && kAdjointGraphValid
                              && kAdjointGraphExec != NULL
                              && kAdjointGraphFingerprint == metaFingerprint
                              && kAdjointGraphAnchor == useAnchor
                              && kAdjointGraphIntervalCount == intervalCount;

            if (graphSupported && !graphReady) {
                if (kAdjointGraphExec != NULL) {
                    gpu->DestroyGraph(kAdjointGraphExec);
                    kAdjointGraphExec = NULL;
                    kAdjointGraphValid = false;
                }

                if (gpu->BeginGraphCapture()) {
                    kernels->ProjectPartialsToEigenbasis(
                        dPartialsOrigin, dInverseEvecT_e,
                        dPartialsTilde, dForwardBufList,
                        kForwardBufCount, kStateCount, kIndexOffsetPat);

                    gpu->MemcpyHostToDevice(dBastaDistance, hBastaDistance, sizeof(Real) * L);
                    kernels->ComputeHazardAdjoints(dBastaMemory, dBastaDistance,
                                                   dAdjointIntervalNumbers,
                                                   sizes, dHazardAdjoints, dAdjointPopSizeGrad,
                                                   intervalCount, L);

                    kernels->ProjectHazardsToEigen(dPartialsOrigin, dHazardAdjoints, dRawEvec_e, dOpInBufOff,
						dOpKIn, dOpKAcc, dOpHasAcc, dHazardEigenPerOp, kSlabBranchOpTotalActive, kStateCount);

                    for (int d = 0; d <= kMaxSlabDepth; ++d) {
                        int coalLo = hCoalSlabStart[d];
                        int coalHi = hCoalSlabStart[d + 1];
                        int coalsInSlab = coalHi - coalLo;
                        if (coalsInSlab > 0) {
                            kernels->CoalescentSlab(
                                dPartialsOrigin, dPartialAdjoint,
                                sizes, coalescent, dAdjointPopSizeGrad,
                                dCoalDestBufs, dCoalLeftAccBufs, dCoalRightAccBufs,
                                dCoalIntervals,
                                coalLo, coalsInSlab, kStateCount, kIndexOffsetPat);
                        }

                        int brLo = hBranchSlabStart[d];
                        int brHi = hBranchSlabStart[d + 1];
                        int branchesInSlab = brHi - brLo;
                        if (branchesInSlab > 0) {
                        int blockBase = hSlabBlockStart[d];
                        int numBlocks = hSlabBlockStart[d + 1] - blockBase;

                        kernels->AdjointBranchSlabLocal(
                            dPartialsOrigin, dPartialAdjoint, dScratchYBar,
                            dEvecT_e,
                            dLoewnerEigenValues, dLoewnerBlockStarts, dLoewnerBlockDims,
                            dHazardAdjoints, dHazardEigenPerOp,
                            dSlabBlockBranchIdx, dSlabBlockChunkStart,
                            dSlabBlockChunkLen,  dSlabBlockChunkIdx,
                            dBranchKb, dBranchKTop,
                            dBranchTopBuf, dBranchOpFirst,
                            dBranchTimeStart, dBranchT,
                            dSlabCarryOut, dSlabAStash, dSlabYBottomEigen,
                            dSlabAlpha,
                            useAnchor,
                            blockBase, numBlocks,
                            kSlabNumEvBlocks,
                            kStateCount, kIndexOffsetPat);

                        if (numBlocks != branchesInSlab) {
                            kernels->AdjointBranchSlabSpinePerBranch(
                                dSlabCarryOut, dSlabCarryPrefix,
                                dSlabAlpha, dLoewnerBlockStarts, dLoewnerBlockDims,
                                dBranchSlabList, dBranchKb, dBranchFirstBlock,
                                useAnchor,
                                (unsigned int)brLo, (unsigned int)branchesInSlab,
                                kSlabOpsPerBlock, kStateCount);
                        }

                        kernels->AdjointBranchSlabApply(
                            dPartialAdjoint, dScratchYBar,
                            dInverseEvecT_e,
                            dSlabAStash, dSlabCarryPrefix, dSlabYBottomEigen,
                            dSlabBlockBranchIdx, dSlabBlockChunkStart,
                            dSlabBlockChunkLen,  dSlabBlockChunkIdx,
                            dBranchKb, dBranchBotBuf, dBranchOpFirst,
                            dLoewnerBlockStarts, dLoewnerBlockDims,
                            blockBase, numBlocks,
                            kSlabNumEvBlocks, kSlabOpsPerBlock,
                            kStateCount, kIndexOffsetPat);
                        }
                    }


                    kernels->AccumulateMatrixAdjointsSlabEigen(
                        dScratchYBar, dPartialsTilde,
                        dOpInBufOff,
                        dIntervalOpStartCSR, dIntervalOpListCSR,
                        dMatrixAdjoint,
                        (unsigned int) intervalCount);
                    kernels->LoewnerExpPrecompute(
                        dLoewnerEigenValues, dIntervalBranchLengths,
                        dLoewnerBlockStarts, dLoewnerBlockDims, dLoewnerExp,
                        (unsigned int) intervalCount,
                        (unsigned int) kStateCount,
                        (unsigned int) kSlabNumEvBlocks);
                    kernels->ApplyComplexLoewnerInPlacePrecomp(
                        dMatrixAdjoint, dLoewnerEigenValues,
                        dIntervalBranchLengths,
                        dLoewnerBlockStarts, dLoewnerBlockDims, dLoewnerExp,
                        (unsigned int) intervalCount,
                        (unsigned int) kStateCount,
                        (unsigned int) kSlabNumEvBlocks);
                    kernels->ReduceMatrices(
                        dMatrixAdjoint, dGEigen,
                        (unsigned int) intervalCount);

                    // V^{-T} * G_eigen * V^T reuses the same tiled single
                    // GEMM pair that the legacy pipeline already uses.
                    kernels->TiledSingleGemmAtB(dRawIevc_e, dGEigen,
                                                dTransformedAdjoints);
                    kernels->TiledSingleGemmABt(dTransformedAdjoints, dRawEvec_e,
                                                dLoewnerOutRateGrad);

                    kAdjointGraphExec = gpu->EndGraphCapture();
                    if (kAdjointGraphExec != NULL) {
                        kAdjointGraphValid = true;
                        kAdjointGraphFingerprint = metaFingerprint;
                        kAdjointGraphIntervalCount = intervalCount;
                        kAdjointGraphAnchor = useAnchor;
                        kAdjointGraphNumEvBlocks = kSlabNumEvBlocks;
                        kAdjointGraphRebuildCount++;
                        graphReady = true;
                    } else {
                        kAdjointGraphFallbackCount++;
                    }
                } else {
                    kAdjointGraphFallbackCount++;
                }
            }

            if (graphReady) {
                gpu->LaunchGraph(kAdjointGraphExec);
                kAdjointGraphReplayCount++;
                gpu->SynchronizeGraph();
            } else {
                // fallback


                kernels->ProjectPartialsToEigenbasis(
                    dPartialsOrigin, dInverseEvecT_e,
                    dPartialsTilde, dForwardBufList,
                    kForwardBufCount, kStateCount, kIndexOffsetPat);

                gpu->MemcpyHostToDevice(dBastaDistance, hBastaDistance, sizeof(Real) * L);
                kernels->ComputeHazardAdjoints(dBastaMemory, dBastaDistance,
                                               dAdjointIntervalNumbers,
                                               sizes, dHazardAdjoints, dAdjointPopSizeGrad,
                                               intervalCount, L);


                kernels->ProjectHazardsToEigen(
                    dPartialsOrigin, dHazardAdjoints, dRawEvec_e,
                    dOpInBufOff, dOpKIn, dOpKAcc, dOpHasAcc,
                    dHazardEigenPerOp,
                    kSlabBranchOpTotalActive, kStateCount);

                for (int d = 0; d <= kMaxSlabDepth; ++d) {
                    int coalLo = hCoalSlabStart[d];
                    int coalHi = hCoalSlabStart[d + 1];
                    int coalsInSlab = coalHi - coalLo;
                    if (coalsInSlab > 0) {
                        kernels->CoalescentSlab(
                            dPartialsOrigin, dPartialAdjoint,
                            sizes, coalescent, dAdjointPopSizeGrad,
                            dCoalDestBufs, dCoalLeftAccBufs, dCoalRightAccBufs,
                            dCoalIntervals,
                            coalLo, coalsInSlab, kStateCount, kIndexOffsetPat);
                    }

                    int brLo = hBranchSlabStart[d];
                    int brHi = hBranchSlabStart[d + 1];
                    int branchesInSlab = brHi - brLo;
                    if (branchesInSlab > 0) {
                        int blockBase = hSlabBlockStart[d];
                        int numBlocks = hSlabBlockStart[d + 1] - blockBase;

                        kernels->AdjointBranchSlabLocal(
                            dPartialsOrigin, dPartialAdjoint, dScratchYBar,
                            dEvecT_e,
                            dLoewnerEigenValues, dLoewnerBlockStarts, dLoewnerBlockDims,
                            dHazardAdjoints, dHazardEigenPerOp,
                            dSlabBlockBranchIdx, dSlabBlockChunkStart,
                            dSlabBlockChunkLen,  dSlabBlockChunkIdx,
                            dBranchKb, dBranchKTop,
                            dBranchTopBuf, dBranchOpFirst,
                            dBranchTimeStart, dBranchT,
                            dSlabCarryOut, dSlabAStash, dSlabYBottomEigen,
                            dSlabAlpha,
                            useAnchor,
                            blockBase, numBlocks,
                            kSlabNumEvBlocks,
                            kStateCount, kIndexOffsetPat);

                        if (numBlocks != branchesInSlab) {
                            kernels->AdjointBranchSlabSpinePerBranch(
                                dSlabCarryOut, dSlabCarryPrefix,
                                dSlabAlpha, dLoewnerBlockStarts, dLoewnerBlockDims,
                                dBranchSlabList, dBranchKb, dBranchFirstBlock,
                                useAnchor,
                                (unsigned int)brLo, (unsigned int)branchesInSlab,
                                kSlabOpsPerBlock, kStateCount);
                        }

                        kernels->AdjointBranchSlabApply(
                            dPartialAdjoint, dScratchYBar,
                            dInverseEvecT_e,
                            dSlabAStash, dSlabCarryPrefix, dSlabYBottomEigen,
                            dSlabBlockBranchIdx, dSlabBlockChunkStart,
                            dSlabBlockChunkLen,  dSlabBlockChunkIdx,
                            dBranchKb, dBranchBotBuf, dBranchOpFirst,
                            dLoewnerBlockStarts, dLoewnerBlockDims,
                            blockBase, numBlocks,
                            kSlabNumEvBlocks, kSlabOpsPerBlock,
                            kStateCount, kIndexOffsetPat);
                    }
                }

                kernels->AccumulateMatrixAdjointsSlabEigen(
                    dScratchYBar, dPartialsTilde,
                    dOpInBufOff,
                    dIntervalOpStartCSR, dIntervalOpListCSR,
                    dMatrixAdjoint,
                    (unsigned int) intervalCount);
                kernels->LoewnerExpPrecompute(
                    dLoewnerEigenValues, dIntervalBranchLengths,
                    dLoewnerBlockStarts, dLoewnerBlockDims, dLoewnerExp,
                    (unsigned int) intervalCount,
                    (unsigned int) kStateCount,
                    (unsigned int) kSlabNumEvBlocks);
                kernels->ApplyComplexLoewnerInPlacePrecomp(
                    dMatrixAdjoint, dLoewnerEigenValues,
                    dIntervalBranchLengths,
                    dLoewnerBlockStarts, dLoewnerBlockDims, dLoewnerExp,
                    (unsigned int) intervalCount,
                    (unsigned int) kStateCount,
                    (unsigned int) kSlabNumEvBlocks);
                kernels->ReduceMatrices(
                    dMatrixAdjoint, dGEigen,
                    (unsigned int) intervalCount);

                kernels->TiledSingleGemmAtB(dRawIevc_e, dGEigen,
                                            dTransformedAdjoints);
                kernels->TiledSingleGemmABt(dTransformedAdjoints, dRawEvec_e,
                                            dLoewnerOutRateGrad);

                gpu->SynchronizeDevice();
                // the host waits, as after the graph: the next call rewrites the copied hBastaDistance (pinned on CUDA)
                gpu->SynchronizeGraph();
            }

            writeBackPopSizeGrad();
            releaseAdjointViews();

#ifdef BEAGLE_DEBUG_FLOW
            fprintf(stderr, "\tLeaving  BeagleGPUImpl::accumulateBastaPartialsGrad (slab)\n");
#endif
            return BEAGLE_SUCCESS;
        }

        bool graphSupported = gpu->SupportsGraphCapture();
        bool graphReady = graphSupported
                          && kAdjointGraphValid
                          && kAdjointGraphExec != NULL
                          && kAdjointGraphFingerprint == metaFingerprint
                          && kAdjointGraphIntervalCount == intervalCount;

        if (graphSupported && !graphReady) {
            if (kAdjointGraphExec != NULL) {
                gpu->DestroyGraph(kAdjointGraphExec);
                kAdjointGraphExec = NULL;
                kAdjointGraphValid = false;
            }

            if (gpu->BeginGraphCapture()) {
                gpu->MemcpyHostToDevice(dBastaDistance, hBastaDistance, sizeof(Real) * L);

                kernels->ComputeHazardAdjoints(dBastaMemory, dBastaDistance,
                                               dAdjointIntervalNumbers,
                                               sizes, dHazardAdjoints, dAdjointPopSizeGrad,
                                               intervalCount, L);

                for (int interval = intervalCount - 1; interval >= 0; --interval) {
                    int start = hAdjointIntervalStarts[interval];
                    int opsInInterval = hAdjointIntervalStarts[interval + 1] - start;
                    kernels->AdjointBastaPartials(
                        dPartialsOrigin, dPartialAdjoint,
                        dMatricesOrigin,
                        dScratchYBar, dScratchX,
                        dCoalRightYBar, dCoalRightX,
                        dBastaOperationQueue, sizes, coalescent,
                        dHazardAdjoints, dAdjointPopSizeGrad,
                        interval, start, opsInInterval,
                        hAdjointMatTransIndices[interval],
                        kStateCount, hAdjointCoalOps[interval]);
                }

                kernels->AccumulateMatrixAdjoints(dScratchYBar, dScratchX,
                                                  dCoalRightYBar, dCoalRightX,
                                                  dAdjointIntervalStarts,
                                                  dAdjointMatTransIndices,
                                                  dAdjointCoalOps,
                                                  dMatrixAdjoint,
                                                  intervalCount);

                kAdjointGraphExec = gpu->EndGraphCapture();
                if (kAdjointGraphExec != NULL) {
                    kAdjointGraphValid = true;
                    kAdjointGraphFingerprint = metaFingerprint;
                    kAdjointGraphIntervalCount = intervalCount;
                    kAdjointGraphRebuildCount++;
                    graphReady = true;
                } else {
                    kAdjointGraphFallbackCount++;
                }
            } else {
                kAdjointGraphFallbackCount++;
            }
        }

        if (graphReady) {
            gpu->LaunchGraph(kAdjointGraphExec);
            kAdjointGraphReplayCount++;
            gpu->SynchronizeGraph();
        } else {
            gpu->MemcpyHostToDevice(dBastaDistance, hBastaDistance, sizeof(Real) * L);

            kernels->ComputeHazardAdjoints(dBastaMemory, dBastaDistance,
                                           dAdjointIntervalNumbers,
                                           sizes, dHazardAdjoints, dAdjointPopSizeGrad,
                                           intervalCount, L);

            for (int interval = intervalCount - 1; interval >= 0; --interval) {
                int start = hAdjointIntervalStarts[interval];
                int opsInInterval = hAdjointIntervalStarts[interval + 1] - start;
                kernels->AdjointBastaPartials(
                    dPartialsOrigin, dPartialAdjoint,
                    dMatricesOrigin,
                    dScratchYBar, dScratchX,
                    dCoalRightYBar, dCoalRightX,
                    dBastaOperationQueue, sizes, coalescent,
                    dHazardAdjoints, dAdjointPopSizeGrad,
                    interval, start, opsInInterval,
                    hAdjointMatTransIndices[interval],
                    kStateCount, hAdjointCoalOps[interval]);
            }

            kernels->AccumulateMatrixAdjoints(dScratchYBar, dScratchX,
                                              dCoalRightYBar, dCoalRightX,
                                              dAdjointIntervalStarts,
                                              dAdjointMatTransIndices,
                                              dAdjointCoalOps,
                                              dMatrixAdjoint,
                                              intervalCount);

            gpu->SynchronizeDevice();
            // the host waits, as after the graph: the next call rewrites the copied hBastaDistance (pinned on CUDA)
            gpu->SynchronizeGraph();
        }

        writeBackPopSizeGrad();
        releaseAdjointViews();

#ifdef BEAGLE_DEBUG_FLOW
        fprintf(stderr, "\tLeaving  BeagleGPUImpl::accumulateBastaPartialsGrad (adjoint)\n");
#endif
        return BEAGLE_SUCCESS;
    }

    fprintf(stderr,
            "BeagleGPUImpl:: the non-adjoint "
            "BASTA gradient path has been removed; enable adjoint gradient mode.\n");
    return BEAGLE_ERROR_NO_IMPLEMENTATION;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::calculateEdgeDerivative(const int *postBufferIndices,
                                                               const int *preBufferIndices,
                                                               const int rootBufferIndex,
                                                               const int *firstDerivativeIndices,
                                                               const int *secondDerivativeIndices,
                                                               const int categoryWeightsIndex,
                                                               const int categoryRatesIndex,
                                                               const int stateFrequenciesIndex,
                                                               const int *cumulativeScaleIndices,
                                                               int count,
                                                               double *outFirstDerivative,
                                                               double *outDiagonalSecondDerivative) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::calculateEdgeDerivative\n");
#endif

    if (dOutFirstDeriv == (GPUPtr)NULL) {
        dOutFirstDeriv = gpu->AllocateMemory(kPaddedPatternCount * kBufferCount * 2 * sizeof(Real));
    }

    int returnCode = BEAGLE_ERROR_GENERAL;

    returnCode = calcEdgeFirstDerivatives(postBufferIndices, preBufferIndices,
                                          firstDerivativeIndices, &categoryWeightsIndex,
                                          cumulativeScaleIndices, count,
                                          outFirstDerivative, NULL, NULL);
    if (outDiagonalSecondDerivative != NULL && returnCode == BEAGLE_SUCCESS) {
        returnCode = calcEdgeFirstDerivatives(postBufferIndices, preBufferIndices,
                        secondDerivativeIndices, &categoryWeightsIndex,
                        cumulativeScaleIndices, count,
                        outDiagonalSecondDerivative, NULL, NULL);
    }

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::calculateEdgeDerivative\n");
#endif

    return returnCode;
}


BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::calculateEdgeHessian(const int* postBufferIndices,
                                                             const int* preBufferIndices,
                                                             const int* derivativeMatrixIndices,
                                                             const int* categoryWeightsIndices,
                                                             int count,
                                                             const BeagleOperation* preOrderOperations,
                                                             int operationCount,
                                                             double* outSumDerivatives,
                                                             double* outHessian) {
    BEAGLE_GPU_RETURN_IF_LOST(); // a lost instance's code comes first

    // instance-level refusals, before any argument check (as the CPU's spectral check)
    const char* enabled = getenv("BEAGLE_HESSIAN_GPU"); // read on every call; unset or "0" refuses
    // supportsHessian last: it loads the kernels at the first call (on OpenCL, by building their program)
    if (enabled == NULL || enabled[0] == '\0' || strcmp(enabled, "0") == 0 || denseMatricesOnDemand() ||
        sizeof(Real) != sizeof(double) || ((kFlags & BEAGLE_FLAG_SCALING_AUTO) && kCategoryCount > 1) ||
        !kernels->supportsHessian())
        return BEAGLE_ERROR_NO_IMPLEMENTATION;

    if (postBufferIndices == NULL || preBufferIndices == NULL || derivativeMatrixIndices == NULL ||
        categoryWeightsIndices == NULL || preOrderOperations == NULL || outHessian == NULL)
        return BEAGLE_ERROR_GENERAL;
    if (count < 1 || operationCount != count)
        return BEAGLE_ERROR_OUT_OF_RANGE;
    const int weightsIndex = categoryWeightsIndices[0];
    if (weightsIndex < 0 || weightsIndex >= kEigenDecompCount || !hWeightsSet[weightsIndex])
        return BEAGLE_ERROR_OUT_OF_RANGE;

    HessianTopology t;
    const HessianInstanceView policy(this);
    const int rc = buildHessianTopology(policy, postBufferIndices, preBufferIndices, derivativeMatrixIndices, count,
                                        preOrderOperations, t);
    if (rc != BEAGLE_SUCCESS)
        return rc;

    // degree-2 nodes (the root included), which GPU post- and pre-order refuse too
    if (t.rootChildren.size() != 2)
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    for (int x = 0; x < t.m; x++) {
        if (t.child1[x] != -1 && t.child2[x] == -1)
            return BEAGLE_ERROR_NO_IMPLEMENTATION;
    }

    if (t.m > kHessianMaxBranches)
        return BEAGLE_ERROR_OUT_OF_MEMORY;

#ifdef BEAGLE_DEBUG_MEMORY
    // BEAGLE_DEBUG_MEMORY_FAIL=<k1,k2,...>: the k-th device allocation of this call fails, counting from 1
    hDebugFailAllocations.clear();
    kDebugAllocationCount = 0;
    for (const char* f = getenv("BEAGLE_DEBUG_MEMORY_FAIL"); f != NULL && *f != '\0'; ) {
        char* end;
        const long k = strtol(f, &end, 10);
        if (end == f)
            break;
        hDebugFailAllocations.push_back((int) k);
        f = (*end == ',') ? end + 1 : end;
    }
    int returnCode;
    try {
        returnCode = calcEdgeHessianDevice(t, weightsIndex, outSumDerivatives, outHessian);
    } catch (...) {
        hDebugFailAllocations.clear();
        throw;
    }
    hDebugFailAllocations.clear();
    return returnCode;
#else
    return calcEdgeHessianDevice(t, weightsIndex, outSumDerivatives, outHessian);
#endif
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::calcEdgeHessianDevice(const HessianTopology& t, int weightsIndex,
                                                              double* outSumDerivatives, double* outHessian) {
    const int m = t.m, K = kCategoryCount, S = kStateCount, SP = kPaddedStateCount, C = kPatternCount;
    typedef unsigned int uint;

    // nodes: the internal slots, then the root; heights (slots are in post-order, children first)
    std::vector<int> nodeOf(m, -1), ht(m, 0);
    std::vector<int> nodeSlot;
    for (int x = 0; x < m; x++) {
        if (t.child1[x] == -1) continue;
        nodeOf[x] = (int) nodeSlot.size();
        nodeSlot.push_back(x);
        ht[x] = 1 + std::max(ht[t.child1[x]], ht[t.child2[x]]);
    }
    const int rootNode = (int) nodeSlot.size(), nNodes = rootNode + 1;
    const int rc1 = t.rootChildren[0], rc2 = t.rootChildren[1];
    const int rootHt = 1 + std::max(ht[rc1], ht[rc2]);

    // records: slots, nodes, and per height of k its half-steps (k, c) with walkers and its Gemm tiles
    std::vector<uint> recB((size_t) m * HESSIAN_BREC), recN((size_t) nNodes * HESSIAN_NREC, 0);
    for (int x = 0; x < m; x++) {
        uint* r = &recB[(size_t) x * HESSIAN_BREC];
        r[0] = t.compact[x] ? hStatesOffsets[t.post[x]] : hPartialsOffsets[t.post[x]];
        r[1] = t.compact[x] ? 1 : 0;
        r[2] = hPartialsOffsets[t.pre[x]];
        r[3] = (uint) t.P[x] * kIndexOffsetMat;
        r[4] = (uint) t.Q[x] * kIndexOffsetMat;
    }
    for (int n = 0; n < nNodes; n++) {
        uint* r = &recN[(size_t) n * HESSIAN_NREC];
        const bool root = n == rootNode;
        const int k = root ? -1 : nodeSlot[n];
        r[0] = root ? HESSIAN_ROOT : (uint) k;
        r[1] = root ? rc1 : t.child1[k];
        r[2] = root ? rc2 : t.child2[k];
        r[3] = hPartialsOffsets[root ? t.rootPre : t.pre[k]];
        r[4] = root ? 0 : hPartialsOffsets[t.post[k]];
    }
    std::vector<std::vector<uint> > levelHs(rootHt + 1), levelTiles(rootHt + 1);
    auto addNode = [&](int kNode, int kSlot, int c1, int c2, int level) {
        const int cs[2] = {c1, c2};
        for (int side = 0; side < 2; side++) {
            const int c = cs[side];
            if (t.child1[c] == -1) continue; // a tip: no walkers
            const uint f[HESSIAN_HREC] = {0, (uint) t.begin[c], (uint) c, (uint) t.child1[c], (uint) nodeOf[c],
                                          (uint) kNode, (uint) side, (uint) cs[1 - side],
                                          kSlot < 0 ? HESSIAN_ROOT : (uint) kSlot,
                                          (uint) t.P[c] * kIndexOffsetMat};
            levelHs[level].insert(levelHs[level].end(), f, f + HESSIAN_HREC);
        }
        if (t.child1[c1] != -1 && t.child1[c2] != -1) { // wide: descendant x descendant tiles
            for (int i0 = t.begin[c1]; i0 < c1; i0 += HESSIAN_TILE)
                for (int j0 = t.begin[c2]; j0 < c2; j0 += HESSIAN_TILE) {
                    const uint f[HESSIAN_GREC] = {(uint) i0, (uint) std::min(HESSIAN_TILE, c1 - i0), (uint) j0,
                                                  (uint) std::min(HESSIAN_TILE, c2 - j0), (uint) kNode};
                    levelTiles[level].insert(levelTiles[level].end(), f, f + HESSIAN_GREC);
                }
        }
    };
    for (int n = 0; n < rootNode; n++) {
        const int k = nodeSlot[n];
        addNode(n, k, t.child1[k], t.child2[k], ht[k]);
    }
    addNode(rootNode, -1, rc1, rc2, rootHt);
    // concatenated in level order; each half-step's first walker is a running count
    std::vector<uint> recH, recG;
    std::vector<uint> hsStart(rootHt + 2, 0), walkerStart(rootHt + 2, 0), tileStart(rootHt + 2, 0);
    uint walkers = 0;
    for (int L = 0; L <= rootHt; L++) {
        hsStart[L] = (uint) (recH.size() / HESSIAN_HREC);
        walkerStart[L] = walkers;
        tileStart[L] = (uint) (recG.size() / HESSIAN_GREC);
        for (size_t h = 0; h < levelHs[L].size(); h += HESSIAN_HREC) {
            uint* f = &levelHs[L][h];
            f[0] = walkers;
            walkers += f[2] - f[1]; // c - begin(c)
            recH.insert(recH.end(), f, f + HESSIAN_HREC);
        }
        recG.insert(recG.end(), levelTiles[L].begin(), levelTiles[L].end());
    }
    hsStart[rootHt + 1] = (uint) (recH.size() / HESSIAN_HREC);
    walkerStart[rootHt + 1] = walkers;
    tileStart[rootHt + 1] = (uint) (recG.size() / HESSIAN_GREC);

    // the chained walk (4-state module; BEAGLE_HESSIAN_GPU_REFERENCE=1 keeps the level-by-level walk): every half-step
    // lies on one segment, a path c_0 .. c_d below a node k_end with two internal children (or the root), each c_j
    // (j < d) having exactly one internal child c_{j+1}. Its walkers are the slots below c_0, each starting at the
    // deepest j whose subtree holds it, and it runs in the launch of height ht(k_end), before that height's Gemm
    const char* reference = getenv("BEAGLE_HESSIAN_GPU_REFERENCE");
    const bool useChain = kernels->hasHessianChain4() && !(reference != NULL && reference[0] != '\0' &&
                                                         strcmp(reference, "0") != 0);
    std::vector<uint> recS, recT;
    std::vector<uint> chainStart(rootHt + 2, 0);
    std::vector<uint> levelRows; // per launch height: the rows of its split table at Z = 1 (sum of the tiles' steps)
    if (useChain) {
        auto internal = [&](int x) { return t.child1[x] != -1; };
        auto wide = [&](int k) { return internal(t.child1[k]) && internal(t.child2[k]); };
        std::vector<std::vector<uint> > levelT(rootHt + 1);
        std::vector<int> path, startOf;
        levelRows.assign(rootHt + 1, 0);
        auto segments = [&](int kNode, int kSlot, int c1, int c2, int level) {
            const int cs[2] = {c1, c2};
            for (int side = 0; side < 2; side++) {
                const int c0 = cs[side];
                if (!internal(c0)) continue;
                path.assign(1, c0);
                for (int c = c0; internal(c) && !wide(c) && (internal(t.child1[c]) || internal(t.child2[c])); ) {
                    c = internal(t.child1[c]) ? t.child1[c] : t.child2[c];
                    path.push_back(c);
                }
                const int d = (int) path.size() - 1;
                const uint base = (uint) (recS.size() / HESSIAN_SREC);
                for (int j = 0; j <= d; j++) {
                    const int c = path[j], k = (j == 0) ? -1 : path[j - 1];
                    const int kc1 = (j == 0) ? c1 : t.child1[k], kc2 = (j == 0) ? c2 : t.child2[k];
                    const uint f[HESSIAN_SREC] = {(uint) c, (uint) nodeOf[c], (uint) t.child1[c],
                                                  (uint) t.P[c] * kIndexOffsetMat,
                                                  (uint) ((j == 0) ? kNode : nodeOf[k]), (uint) ((c == kc1) ? 0 : 1),
                                                  (uint) ((c == kc1) ? kc2 : kc1),
                                                  (j == 0) ? (kSlot < 0 ? HESSIAN_ROOT : (uint) kSlot) : (uint) k};
                    recS.insert(recS.end(), f, f + HESSIAN_SREC);
                }
                // each walker's first step: the walkers below c_j and not below c_{j+1} start at j
                const int lo = t.begin[c0];
                startOf.assign(c0 - lo, 0);
                for (int j = 0; j <= d; j++) {
                    const int b = t.begin[path[j]], e = path[j];
                    const int b2 = (j < d) ? t.begin[path[j + 1]] : e, e2 = (j < d) ? path[j + 1] : e;
                    for (int i = b; i < b2; i++) startOf[i - lo] = j;
                    for (int i = e2; i < e; i++) startOf[i - lo] = j;
                }
                for (int i0 = lo; i0 < c0; i0 += HESSIAN_CHAIN_WALKERS) {
                    const int n = std::min(HESSIAN_CHAIN_WALKERS, c0 - i0);
                    uint f[HESSIAN_TREC] = {base, 0, (uint) i0, (uint) n, 0};
                    for (int w = 0; w < n; w++) {
                        f[5 + w] = (uint) startOf[i0 + w - lo];
                        f[1] = std::max(f[1], f[5 + w]);
                    }
                    f[4] = levelRows[level]; // the tile's first row of its launch's split table
                    levelRows[level] += f[1] + 1;
                    levelT[level].insert(levelT[level].end(), f, f + HESSIAN_TREC);
                }
            }
        };
        for (int n = 0; n < rootNode; n++) {
            const int k = nodeSlot[n];
            if (wide(k)) segments(n, k, t.child1[k], t.child2[k], ht[k]);
        }
        segments(rootNode, -1, rc1, rc2, rootHt);
        for (int L = 0; L <= rootHt; L++) {
            chainStart[L] = (uint) (recT.size() / HESSIAN_TREC);
            recT.insert(recT.end(), levelT[L].begin(), levelT[L].end());
        }
        chainStart[rootHt + 1] = (uint) (recT.size() / HESSIAN_TREC);
    }

    if (getenv("BEAGLE_DEBUG_HESSIAN") != NULL) {
        double pairs = 0.0;
        for (size_t g = 0; g < recG.size(); g += HESSIAN_GREC) pairs += (double) recG[g + 1] * recG[g + 3];
        fprintf(stderr, "Hessian: m=%d nodes=%d height=%d walker-steps=%u desc-pairs=%.0f gemm-tiles=%zu "
                "chain-tiles=%zu chain-steps=%zu\n", m, nNodes, rootHt, walkers, pairs, recG.size() / HESSIAN_GREC,
                recT.size() / HESSIAN_TREC, recS.size() / HESSIAN_SREC);
    }

    // the pass size: depends only on the problem; BEAGLE_HESSIAN_GPU_PASS_BYTES overrides the budget
    const size_t vecBytes = sizeof(double) * (size_t) K * SP;
    const size_t bytesPerPattern = vecBytes * (3 * (size_t) m + HESSIAN_NV * (size_t) nNodes) +
                                   sizeof(double) * (3 * (size_t) m * K + 3 * (size_t) m);
    size_t budget = std::max((size_t) 1 << 30, 16 * bytesPerPattern);
    if (const char* env = getenv("BEAGLE_HESSIAN_GPU_PASS_BYTES")) {
        const unsigned long long v = strtoull(env, NULL, 10);
        if (v > 0) budget = (size_t) v;
    }
    size_t Cb = std::min({(size_t) C, budget / bytesPerPattern,
                          (size_t) INT_MAX / ((size_t) HESSIAN_NV * nNodes * K * SP),
                          (size_t) INT_MAX / ((size_t) m * K * SP)});
    if (Cb >= 64 && Cb < (size_t) C)
        Cb -= Cb % 16;
    if (Cb < 1)
        return BEAGLE_ERROR_OUT_OF_MEMORY;

    // scratch, all allocated before the first launch and freed on every return
    struct Scratch {
        GPUInterface* gpu;
        std::vector<GPUPtr> ptrs;
        ~Scratch() { for (GPUPtr p : ptrs) gpu->FreeMemory(p); }
    } scratch{gpu, {}};
    bool allocated = true;
    auto alloc = [&](size_t bytes) -> GPUPtr {
        if (!allocated) return (GPUPtr) 0;
        const GPUPtr p = tryAllocate(std::max<size_t>(bytes, sizeof(double)));
        if (p == (GPUPtr) 0) allocated = false;
        else scratch.ptrs.push_back(p);
        return p;
    };
    const size_t vec = (size_t) K * Cb * SP * sizeof(double); // one per-row vector of a pass
    const GPUPtr dA = alloc(sizeof(double) * (size_t) m * m);
    const GPUPtr dDg = alloc(sizeof(double) * 2 * (size_t) m);
    const GPUPtr dFlags = alloc(sizeof(uint) * 2);
    const GPUPtr dG = alloc(vec * m), dZ = alloc(vec * m), dS = alloc(vec * m);
    const GPUPtr dRowSc = alloc(sizeof(double) * 3 * (size_t) m * K * Cb);
    const GPUPtr dgS = alloc(sizeof(double) * (size_t) m * Cb), dgW = alloc(sizeof(double) * (size_t) m * Cb);
    const GPUPtr dhS = alloc(sizeof(double) * (size_t) m * Cb);
    const GPUPtr dNV = alloc(vec * HESSIAN_NV * nNodes);
    const GPUPtr dRecB = alloc(sizeof(uint) * recB.size()), dRecN = alloc(sizeof(uint) * recN.size());
    const GPUPtr dRecH = alloc(sizeof(uint) * recH.size()), dRecG = alloc(sizeof(uint) * recG.size());
    const GPUPtr dRecS = alloc(sizeof(uint) * recS.size()), dRecT = alloc(sizeof(uint) * recT.size());
    // the chained walk's split tables: rows of 2 HESSIAN_CHAIN_WALKERS values, at most HESSIAN_CHAIN_TABLE_BYTES, enough
    // for every launch's Z (chosen per pass below) but no more than it can use
    size_t tableRows = 0;
    if (useChain) {
        const size_t rowBytes = sizeof(double) * 2 * HESSIAN_CHAIN_WALKERS;
        const size_t nChunksMax = ((size_t) K * Cb + HESSIAN_BLOCK - 1) / HESSIAN_BLOCK;
        for (uint rows : levelRows) tableRows = std::max(tableRows, (size_t) rows * nChunksMax);
        size_t tableBytes = HESSIAN_CHAIN_TABLE_BYTES; // BEAGLE_HESSIAN_GPU_TABLE_BYTES overrides (read every call)
        if (const char* env = getenv("BEAGLE_HESSIAN_GPU_TABLE_BYTES")) {
            const unsigned long long v = strtoull(env, NULL, 10);
            if (v > 0) tableBytes = (size_t) v;
        }
        tableRows = std::min(tableRows, tableBytes / rowBytes);
    }
    const GPUPtr dTable = alloc(sizeof(double) * 2 * HESSIAN_CHAIN_WALKERS * std::max<size_t>(tableRows, 1));
    if (!allocated) {
        BEAGLE_GPU_RETURN_IF_LOST();
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    gpu->MemcpyHostToDevice(dRecB, recB.data(), sizeof(uint) * recB.size());
    gpu->MemcpyHostToDevice(dRecN, recN.data(), sizeof(uint) * recN.size());
    if (!recH.empty()) gpu->MemcpyHostToDevice(dRecH, recH.data(), sizeof(uint) * recH.size());
    if (!recG.empty()) gpu->MemcpyHostToDevice(dRecG, recG.data(), sizeof(uint) * recG.size());
    if (!recS.empty()) gpu->MemcpyHostToDevice(dRecS, recS.data(), sizeof(uint) * recS.size());
    if (!recT.empty()) gpu->MemcpyHostToDevice(dRecT, recT.data(), sizeof(uint) * recT.size());
    const uint zeroFlags[2] = {0, 0};
    gpu->MemcpyHostToDevice(dFlags, zeroFlags, sizeof(zeroFlags));
    kernels->HessianZero(dA, (uint) ((size_t) m * m));
    kernels->HessianZero(dDg, (uint) (2 * m));

    const GPUPtr catW = dWeights[weightsIndex];
    const uint qLikeP = (kPaddedStateCount == 4) ? 1 : 0;
    uint flags[2] = {0, 0};
    for (int p0 = 0; p0 < C; p0 += (int) Cb) {
        const uint Cp = (uint) std::min<size_t>(Cb, (size_t) (C - p0)), R = (uint) K * Cp;
        kernels->HessianBranch(dG, dZ, dS, dRowSc, dPartialsOrigin, dStatesOrigin, dMatricesOrigin, dRecB, m, R, Cp,
                               p0, kPaddedPatternCount, S, qLikeP);
        kernels->HessianBranchSites(dRowSc, dgS, dgW, dhS, catW, dPatternWeights, dFlags, m, R, Cp, p0, K);
        kernels->HessianSlotSums(dDg, dgW, dhS, m, Cp, m);
        kernels->HessianNode(dG, dZ, dS, dNV, dPartialsOrigin, catW, dPatternWeights, dFlags, dRecN, nNodes, R, Cp, p0,
                             kPaddedPatternCount, S, K);
        if (p0 == 0) { // stale post-order partials stop the call before the sweep
            gpu->MemcpyDeviceToHost(flags, dFlags, sizeof(flags));
            BEAGLE_GPU_RETURN_IF_LOST();
            if (flags[1])
                return BEAGLE_ERROR_GENERAL;
        }
        kernels->HessianChildDots(dG, dNV, dA, dRecN, nNodes, R, m);
        for (int L = 0; L <= rootHt; L++) {
            const uint nw = walkerStart[L + 1] - walkerStart[L], nt = tileStart[L + 1] - tileStart[L];
            const uint nc = chainStart[L + 1] - chainStart[L];
            if (useChain) {
                if (nc > 0) {
                    // Z row splits: as many as the chunks and the table allow (1: no table, straight into A)
                    const uint nChunks = (R + HESSIAN_BLOCK - 1) / HESSIAN_BLOCK;
                    const uint Z = (uint) std::max<size_t>(1, std::min<size_t>(nChunks, levelRows[L] ? tableRows / levelRows[L] : 1));
                    kernels->HessianChain4(dG, dNV, dA, dMatricesOrigin, dRecT, dRecS, dTable, chainStart[L], nc, Z, R,
                                           Cp, m);
                    if (Z > 1)
                        kernels->HessianChainReduce(dA, dRecT, dRecS, dTable, chainStart[L], nc, Z, m);
                }
            } else if (nw > 0) {
                kernels->HessianWalk(dG, dNV, dA, dMatricesOrigin, dRecH, hsStart[L], hsStart[L + 1],
                                     walkerStart[L], nw, R, Cp, S, m);
            }
            if (nt > 0)
                kernels->HessianGemm(dG, dNV, dA, dRecG, tileStart[L], nt, R, m);
        }
        kernels->HessianOuter(dgW, dgS, dA, Cp, m);
    }

    gpu->MemcpyDeviceToHost(flags, dFlags, sizeof(flags));
    BEAGLE_GPU_RETURN_IF_LOST();
    if (flags[1])
        return BEAGLE_ERROR_GENERAL;
    std::vector<double> hA((size_t) m * m), hDg(2 * (size_t) m);
    gpu->MemcpyDeviceToHost(hA.data(), dA, sizeof(double) * hA.size());
    gpu->MemcpyDeviceToHost(hDg.data(), dDg, sizeof(double) * hDg.size());
    BEAGLE_GPU_RETURN_IF_LOST();

    // H in branch order: H[x][y] = A[min][max] - A[max][min] off the diagonal, D[x] - A[x][x] on it
    bool floatingPoint = flags[0] != 0;
    for (int x = 0; x < m; x++) {
        double* out = outHessian + (size_t) t.branch[x] * m;
        for (int y = 0; y < m; y++) {
            const int a = std::min(x, y), b = std::max(x, y);
            const double v = (x == y) ? hDg[x] - hA[(size_t) x * m + x]
                                      : hA[(size_t) a * m + b] - hA[(size_t) b * m + a];
            out[t.branch[y]] = v;
            if (!std::isfinite(v)) floatingPoint = true;
        }
    }
    if (outSumDerivatives != NULL)
        for (int x = 0; x < m; x++) {
            outSumDerivatives[t.branch[x]] = hDg[m + x];
            if (!std::isfinite(hDg[m + x])) floatingPoint = true;
        }
    return floatingPoint ? BEAGLE_ERROR_FLOATING_POINT : BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::calculateEdgeDerivatives(const int *postBufferIndices,
                                                                const int *preBufferIndices,
                                                                const int *derivativeMatrixIndices,
                                                                const int *categoryWeightsIndices,
                                                                const int *categoryRatesIndices,
                                                                const int *cumulativeScaleIndices,
                                                                int count,
                                                                double *outDerivatives,
                                                                double *outSumDerivatives,
                                                                double *outSumSquaredDerivatives) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::calculateEdgeDerivatives\n");
#endif

    if (dOutFirstDeriv == (GPUPtr)NULL) {
        dOutFirstDeriv = gpu->AllocateMemory(kPaddedPatternCount * kBufferCount * 2 * sizeof(Real));
    }

    int returnCode = BEAGLE_ERROR_GENERAL;

    returnCode = calcEdgeFirstDerivatives(postBufferIndices, preBufferIndices,
                                          derivativeMatrixIndices, categoryWeightsIndices,
                                          cumulativeScaleIndices, count,
                                          outDerivatives, outSumDerivatives, outSumSquaredDerivatives);
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::calculateEdgeDerivatives\n");
#endif

    return returnCode;
}

BEAGLE_GPU_TEMPLATE
void BeagleGPUImpl<BEAGLE_GPU_GENERIC>::recordAdjointBranches(const int* eigenIndices,
                                                              int eigenIndex,
                                                              const int* categoryRateIndices,
                                                              const int* matrixIndices,
                                                              const double* edgeLengths,
                                                              int count) {
    if (!kernels->supportsAdjoint() || denseMatricesOnDemand())
        return;
    if (kAdjointDistanceStride == 0)
        kAdjointDistanceStride = (unsigned int)(gpu->AlignMemOffset(kCategoryCount * sizeof(Real)) / sizeof(Real));
    if ((int) hAdjointEigenIndex.size() < kMatrixCount) {
        hAdjointEigenIndex.resize(kMatrixCount, -1);
        hAdjointDistances.resize((size_t) kMatrixCount * kAdjointDistanceStride, (Real) 0);
    }
    for (int i = 0; i < count; i++) {
        const int m = matrixIndices[i];
        hAdjointEigenIndex[m] = (eigenIndices ? eigenIndices[i] : eigenIndex);
        const double* rates = hCategoryRates[categoryRateIndices ? categoryRateIndices[i] : 0];
        Real* distances = &hAdjointDistances[(size_t) m * kAdjointDistanceStride];
        for (int l = 0; l < kCategoryCount; l++)
            distances[l] = (Real) (edgeLengths[i] * rates[l]);
    }
    kAdjointDistancesDirty = true;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::adjointBuffers(AdjointBuffers& buffers) {
    if (!kernels->supportsAdjoint())
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    if ((int) hAdjointEigenIndex.size() < kMatrixCount) {
        hAdjointEigenIndex.resize(kMatrixCount, -1);
        hAdjointDistances.resize((size_t) kMatrixCount * kAdjointDistanceStride, (Real) 0);
        kAdjointDistancesDirty = true;
    }
    const int S = kPaddedStateCount, SC = kStateCount;
    if (!dAdjointEvecT) {
        dAdjointEvecT    = gpu->AllocateMemory((size_t) kEigenDecompCount * kEvecOffset * sizeof(Real));
        dAdjointIevc     = gpu->AllocateMemory((size_t) kEigenDecompCount * kEvecOffset * sizeof(Real));
        dAdjointGradient = gpu->AllocateMemory((size_t) kEigenDecompCount * kEvecOffset * sizeof(Real));
        kAdjointEvalStride = (unsigned int) (gpu->AlignMemOffset(3 * S * sizeof(Real)) / sizeof(Real));
        dAdjointEval     = gpu->AllocateMemory((size_t) kEigenDecompCount * kAdjointEvalStride * sizeof(Real));
        hAdjointAllReal.assign(kEigenDecompCount, 1);
    }
    bool dirty = false;
    for (const AdjointEigen& eigen : hAdjointEigen) dirty |= eigen.dirty;
    if (dirty) {   // whole pools at once; as BeagleGPUSpectralImpl::setEigenDecomposition lays them out
        std::vector<Real> evecT((size_t) kEigenDecompCount * kEvecOffset, (Real) 0), ievc(evecT);
        std::vector<Real> eval((size_t) kEigenDecompCount * kAdjointEvalStride, (Real) 0);
        for (int e = 0; e < (int) hAdjointEigen.size(); e++) {
            AdjointEigen& eigen = hAdjointEigen[e];
            eigen.dirty = false;
            if (!eigen.set)
                continue;
            Real* U = &evecT[(size_t) e * kEvecOffset];
            Real* I = &ievc[(size_t) e * kEvecOffset];
            Real* D = &eval[(size_t) e * kAdjointEvalStride];
            for (int i = 0; i < SC; i++)
                for (int j = 0; j < SC; j++) {
                    U[i * S + j] = (Real) eigen.evec[i * SC + j];
                    I[i * S + j] = (Real) (kFlags & BEAGLE_FLAG_INVEVEC_STANDARD ? eigen.ievc[j * SC + i] : eigen.ievc[i * SC + j]);
                }
            bool allReal = true;
            for (int i = 0; i < SC; i++)
                D[i] = (Real) eigen.eval[i];
            if (kFlags & BEAGLE_FLAG_EIGEN_COMPLEX) {   // pairs by position, as there
                for (int i = 0; i < SC; i++)
                    D[S + i] = (Real) eigen.eval[SC + i];
                for (int i = 0; i + 1 < SC; i++)
                    if (eigen.eval[SC + i] != 0.0) {
                        D[2 * S + i]     = (Real)  1;
                        D[2 * S + i + 1] = (Real) -1;
                        allReal = false;
                        i++;
                    }
            }
            hAdjointAllReal[e] = allReal;
        }
        gpu->MemcpyHostToDevice(dAdjointEvecT, evecT.data(), sizeof(Real) * evecT.size());
        gpu->MemcpyHostToDevice(dAdjointIevc, ievc.data(), sizeof(Real) * ievc.size());
        gpu->MemcpyHostToDevice(dAdjointEval, eval.data(), sizeof(Real) * eval.size());
    }
    if (kAdjointDistanceCapacity < kMatrixCount) {
        if (dAdjointDistances) {
            gpu->SynchronizeHost();
            gpu->FreeMemory(dAdjointDistances);
        }
        dAdjointDistances = gpu->AllocateMemory((size_t) kMatrixCount * kAdjointDistanceStride * sizeof(Real));
        kAdjointDistanceCapacity = kMatrixCount;
        kAdjointDistancesDirty = true;
    }
    if (kAdjointDistancesDirty) {
        gpu->MemcpyHostToDevice(dAdjointDistances, hAdjointDistances.data(),
                                sizeof(Real) * (size_t) kMatrixCount * kAdjointDistanceStride);
        kAdjointDistancesDirty = false;
    }
    buffers.evecT = dAdjointEvecT;
    buffers.ievc = dAdjointIevc;
    buffers.eval = dAdjointEval;
    buffers.distances = dAdjointDistances;
    buffers.gradient = dAdjointGradient;
    buffers.eigenIndexForMatrix = hAdjointEigenIndex.data();
    buffers.allReal = hAdjointAllReal.data();
    buffers.evalStride = kAdjointEvalStride;
    buffers.distanceStride = kAdjointDistanceStride;
    buffers.eigenCount = kEigenDecompCount;
    BEAGLE_GPU_RETURN_IF_LOST();
    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::calculateAdjointCrossProducts(
        const int* postBufferIndices,
        const int* preBufferIndices,
        const int* eigenIndices,
        const int* categoryRatesIndices,
        const int* categoryWeightsIndices,
        const int  rootPostOrderIndex,
        const int  stateFrequenciesIndex,
        int        count,
        double*    outSumDerivatives,
        double*    outSumSquaredDerivatives,
        const int* postScaleIndices,
        const int* preScaleIndices,
        const int  cumulativeScaleIndex) {

    /* Rescaled partials (beagle.h): as BeagleCPUImpl::adjointNodeLikelihoods, a branch with a post- or pre-order
     * scale index divides by its own site likelihoods, the root's times exp(-(post + pre - root)) from those
     * cumulative (log) buffers; a branch with neither uses the root's, whatever cumulativeScaleIndex is. */
    int scaledCount = 0;
    for (int i = 0; i < count; i++) {
        const int post = postScaleIndices ? postScaleIndices[i] : BEAGLE_OP_NONE;
        const int pre  = preScaleIndices  ? preScaleIndices[i]  : BEAGLE_OP_NONE;
        if (post == BEAGLE_OP_NONE && pre == BEAGLE_OP_NONE)
            continue;
        if (this->kFlags & BEAGLE_FLAG_SCALING_AUTO) // its scale buffers hold char exponents, not log factors
            return BEAGLE_ERROR_NO_IMPLEMENTATION;
        for (const int s : {post, pre, cumulativeScaleIndex})
            if (s != BEAGLE_OP_NONE && (s < 0 || s >= this->getScaleBufferCount()))
                return BEAGLE_ERROR_OUT_OF_RANGE;
        scaledCount++;
    }

    AdjointBuffers buffers;
    const int rc = adjointBuffers(buffers);
    if (rc != BEAGLE_SUCCESS)
        return rc;
    for (int i = 0; i < count; i++)
        if (eigenIndices[i] < 0 || eigenIndices[i] >= kMatrixCount || buffers.eigenIndexForMatrix[eigenIndices[i]] < 0)
            return BEAGLE_ERROR_OUT_OF_RANGE;   // no such matrix, or one that no eigen decomposition made
    const int* hEigenIndexForMatrix = buffers.eigenIndexForMatrix;
    const bool* hEigenDecompIsAllReal = (const bool*) buffers.allReal;

    GPUInterface* gpuIf = this->gpu;
    const int S  = this->kPaddedStateCount;
    const int SS = S * S;
    const int cwIdx = categoryWeightsIndices[0];

    if (kAdjointSiteLogLkStride == 0)
        kAdjointSiteLogLkStride = (unsigned int)(gpuIf->AlignMemOffset(
            (kPaddedPatternCount + kResultPaddedPatterns) * sizeof(Real)) / sizeof(Real));
    if (1 + scaledCount > kAdjointSiteLogLkRows) { // row 0 is written below, so nothing is copied over
        if (dAdjointSiteLogLk) gpuIf->FreeMemory(dAdjointSiteLogLk);
        kAdjointSiteLogLkRows = 1 + scaledCount;
        dAdjointSiteLogLk = gpuIf->AllocateMemory((size_t)kAdjointSiteLogLkRows * kAdjointSiteLogLkStride * sizeof(Real));
    }

    /* Compute per-site marginal likelihoods into dAdjointSiteLogLk (not
     * dIntegrationTmp, which holds what getSiteLogLikelihoods returns). */
    this->kernels->IntegrateLikelihoods(
        dAdjointSiteLogLk,
        this->dPartials[rootPostOrderIndex],
        this->dWeights[cwIdx],
        this->dFrequencies[stateFrequenciesIndex],
        this->kPaddedPatternCount,
        this->kCategoryCount);

    /* Zero the gradient accumulator on-device, in one fill over the whole
     * pooled origin buffer (covers every eigen decomposition, not just
     * those used this call). Previously this looped per-branch, zeroing
     * the same distinct eigen index's buffer redundantly whenever several
     * branches shared it (the common case) — replaced by a single call.
     * Deliberately fills through the gradient's origin, the same buffer object
     * the merged kernel addresses via `gradientOrigin + offset`, rather
     * than the per-`ei` sub-pointer a: filling via the
     * sub-buffer view was observed to race against the kernel's access
     * through the parent view (intermittent large garbage gradients,
     * OpenCL, Apple M1 Max) even on the in-order command queue — filling
     * through the same view the kernel uses avoids that hazard. */
    const unsigned int matStrideElements = this->getEvecStrideElements(); // AlignMemOffset(S * S * sizeof(Real)) in Reals
    gpuIf->MemsetZero(buffers.gradient, (size_t)buffers.eigenCount * matStrideElements * sizeof(Real));

    GPUPtr catW = this->dWeights[cwIdx];

    if (count > 0) {
        /* Merged single-launch path (both S=4 and generic-N): build one
         * offset-queue record per branch (single buffer, integer offsets
         * into pooled origins — never per-branch device pointers), then one
         * launch covers every branch at once; isStates/isAllReal are read
         * per-block from the queue at runtime, so branch order doesn't
         * matter here. This design won an A/B benchmark (generic-N) against
         * a bucketed (up to 4 launches, grouped by isStates/isAllReal)
         * alternative — see STATUS.md for the numbers; the S=4 path reuses
         * the same queue format and dispatch style without repeating that
         * A/B (same shape of result expected). */
        if (count > kAdjointQueueCapacity) {
            if (dAdjointQueue) gpuIf->FreeMemory(dAdjointQueue);
            if (hAdjointQueue) gpuIf->FreeHostMemory(hAdjointQueue);
            kAdjointQueueCapacity = count;
            dAdjointQueue = gpuIf->AllocateMemory(
                sizeof(unsigned int) * kAdjointQueueCapacity * kAdjointQueueFieldsPerBranch);
            hAdjointQueue = (unsigned int*) gpuIf->CallocHost(
                sizeof(unsigned int), kAdjointQueueCapacity * kAdjointQueueFieldsPerBranch);
        }

        // a rescaled branch's scale buffer that is NONE reads the pool's buffer of zeros (index getScaleBufferCount())
        const unsigned int scaleStride = this->getScaleBufferSizeElements();
        auto scaleOffset = [&](int s) {
            return (unsigned int)(s == BEAGLE_OP_NONE ? this->getScaleBufferCount() : s) * scaleStride;
        };
        int scaledRow = 0;

        // The low-rank adjoint (more than 4 states, few patterns) takes each eigen decomposition's branches as one run
        // of records: a stable sort by eigen decomposition, its runs from eiStart[ei]
        const bool lowRank = (S != 4 && this->getPatternCount() <= ADJOINT_LOWRANK_MAX_PATTERNS);
        std::vector<int> eiStart;
        if (lowRank) {
            eiStart.assign(buffers.eigenCount + 1, 0);
            for (int i = 0; i < count; i++) eiStart[hEigenIndexForMatrix[eigenIndices[i]] + 1]++;
            for (int e = 0; e < buffers.eigenCount; e++) eiStart[e + 1] += eiStart[e];
            std::vector<int> next(eiStart.begin(), eiStart.end() - 1);
            hAdjointQueuePos.resize(count);
            for (int i = 0; i < count; i++) hAdjointQueuePos[i] = next[hEigenIndexForMatrix[eigenIndices[i]]]++;
        }

        for (int i = 0; i < count; i++) {
            const int postIdx = postBufferIndices[i];
            const int preIdx  = preBufferIndices[i];
            const int matIdx  = eigenIndices[i];
            const int ei      = hEigenIndexForMatrix[matIdx];
            const bool isStates  = (this->dStates[postIdx] != 0);
            const bool isAllReal = hEigenDecompIsAllReal[ei];
            unsigned int* rec = hAdjointQueue + (size_t)(lowRank ? hAdjointQueuePos[i] : i) * kAdjointQueueFieldsPerBranch;

            rec[0] = this->getPartialsOffsetElements(preIdx);
            rec[1] = isStates ? this->getStatesOffsetElements(postIdx)
                               : this->getPartialsOffsetElements(postIdx);
            rec[2] = isStates ? 1u : 0u;
            rec[3] = (unsigned int)ei * matStrideElements;
            rec[4] = (unsigned int)ei * this->getEvecStrideElements();
            rec[5] = (unsigned int)ei * buffers.evalStride;
            rec[6] = (unsigned int)matIdx * buffers.distanceStride;
            rec[7] = (unsigned int)ei * matStrideElements;
            rec[8] = isAllReal ? 1u : 0u;

            const int postScale = postScaleIndices ? postScaleIndices[i] : BEAGLE_OP_NONE;
            const int preScale  = preScaleIndices  ? preScaleIndices[i]  : BEAGLE_OP_NONE;
            if (postScale == BEAGLE_OP_NONE && preScale == BEAGLE_OP_NONE) {
                rec[9] = rec[10] = rec[11] = rec[12] = 0u;   // row 0, the root's
            } else {
                rec[9]  = (unsigned int)(++scaledRow) * kAdjointSiteLogLkStride;
                rec[10] = scaleOffset(postScale);
                rec[11] = scaleOffset(preScale);
                rec[12] = scaleOffset(cumulativeScaleIndex);
            }
        }

        gpuIf->MemcpyHostToDevice(dAdjointQueue, hAdjointQueue,
            sizeof(unsigned int) * count * kAdjointQueueFieldsPerBranch);

        if (scaledCount > 0)
            this->kernels->AdjointScaledSiteLogLkSpectral(dAdjointSiteLogLk, this->getScalingFactorsOriginRaw(),
                                                          dAdjointQueue, count);

        if (S == 4) {
            this->kernels->AdjointCrossProductMergedSpectral4(
                this->getPartialsOrigin(), this->getStatesOrigin(), buffers.evecT,
                buffers.ievc, buffers.eval,
                buffers.distances, this->dPatternWeights, catW,
                dAdjointSiteLogLk, buffers.gradient, dAdjointQueue,
                this->kPaddedPatternCount, this->kCategoryCount, count);
        } else if (lowRank) {
            /* Per eigen decomposition, its (branch, category) slots, branch-major, in chunks whose scratch (the unit
             * lists, a record per slot, a plane per slab of slabSlots slots) fits the budget. Fixed sizes, so the
             * order of summation, and the gradient's bits, depend on the call only. */
            static const int slabSlots = getenv("BEAGLE_GPU_ADJOINT_LOWRANK_SLAB")   // test only, as the budget
                ? std::max(1, atoi(getenv("BEAGLE_GPU_ADJOINT_LOWRANK_SLAB"))) : ADJOINT_LOWRANK_SLAB_SLOTS;
            static const size_t budget = getenv("BEAGLE_GPU_ADJOINT_LOWRANK_BUDGET")
                ? std::min((size_t)1 << 30, (size_t)std::max(1LL, atoll(getenv("BEAGLE_GPU_ADJOINT_LOWRANK_BUDGET"))))
                : (size_t)ADJOINT_LOWRANK_BUDGET_BYTES;
            const int C = this->kCategoryCount;
            const size_t RS = ADJOINT_LOWRANK_RECORD_REALS(this->getPatternCount(), S);
            const size_t chunkSlots = slabSlots * std::max((size_t)1, std::min((size_t)65535,
                budget / ((slabSlots * RS + (size_t)SS) * sizeof(Real))));
            size_t maxSlots = 0;
            for (int e = 0; e < buffers.eigenCount; e++)
                maxSlots = std::max(maxSlots, std::min(chunkSlots, (size_t)(eiStart[e + 1] - eiStart[e]) * C));
            const size_t planeOffset = ADJOINT_LOWRANK_UNITS_REALS(S) + maxSlots * RS;
            const size_t need = planeOffset + (maxSlots + slabSlots - 1) / slabSlots * SS;
            if (need > kAdjointLowRankScratchReals) {
                if (dAdjointLowRankScratch) gpuIf->FreeMemory(dAdjointLowRankScratch);
                kAdjointLowRankScratchReals = need;
                dAdjointLowRankScratch = gpuIf->AllocateMemory(need * sizeof(Real));
            }
            for (int e = 0; e < buffers.eigenCount; e++) {
                const size_t slots = (size_t)(eiStart[e + 1] - eiStart[e]) * C;
                for (size_t first = 0; first < slots; first += chunkSlots)
                    this->kernels->AdjointCrossProductLowRankSpectralN(
                        this->getPartialsOrigin(), this->getStatesOrigin(), buffers.evecT,
                        buffers.ievc, buffers.eval,
                        buffers.distances, this->dPatternWeights, catW,
                        dAdjointSiteLogLk, buffers.gradient, dAdjointQueue, dAdjointLowRankScratch,
                        this->kPaddedPatternCount, C,
                        (int)((size_t)eiStart[e] * C + first), (int)std::min(chunkSlots, slots - first), slabSlots,
                        (unsigned int)e * buffers.evalStride, (unsigned int)e * matStrideElements,
                        (unsigned int)planeOffset, this->kStateCount);
            }
        } else {
            this->kernels->AdjointCrossProductMergedSpectralN(
                this->getPartialsOrigin(), this->getStatesOrigin(), buffers.evecT,
                buffers.ievc, buffers.eval,
                buffers.distances, this->dPatternWeights, catW,
                dAdjointSiteLogLk, buffers.gradient, dAdjointQueue,
                this->kPaddedPatternCount, this->kCategoryCount, count);
        }
    }

    /* Download gradient to host.  The first eigen decomp's gradient is the
     * primary output.  Convert Real→double.
     *
     * The device buffer is laid out S×S with S=kPaddedStateCount (padding
     * rows/cols beyond kStateCount hold unused/garbage values from the
     * padding eigenstates), but callers (matching BeagleCPUImpl's
     * convention) allocate outSumDerivatives sized kStateCount*kStateCount.
     * Copying the full padded SS run would overflow that buffer whenever
     * kPaddedStateCount > kStateCount — only copy the top-left
     * kStateCount×kStateCount submatrix, row by row with the correct
     * strides on each side. */
    if (count > 0 && outSumDerivatives != NULL) {
        const int ei0 = hEigenIndexForMatrix[eigenIndices[0]];
        const int SC = this->kStateCount;
        // read through buffers.gradient, the view the kernel wrote (see the MemsetZero comment above)
        const size_t gradOffset = (size_t)ei0 * matStrideElements;
        Real* hGrad = (Real*) gpuIf->CallocHost(sizeof(Real), gradOffset + SS);
        gpuIf->MemcpyDeviceToHost(hGrad, buffers.gradient, (gradOffset + SS) * sizeof(Real));
        for (int i = 0; i < SC; i++)
            for (int j = 0; j < SC; j++)
                outSumDerivatives[i * SC + j] = (double)hGrad[gradOffset + i * S + j];
        gpuIf->FreeHostMemory(hGrad);
    }

    BEAGLE_GPU_RETURN_IF_LOST();   // TinyGPU: the gradient read back is not the GPU's
    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::calculateAdjointDerivative(
        const BeagleBranchOperation *operations,
        const int categoryRatesIndex,
        const int categoryWeightsIndex,
        const int rootPostOrderIndex,
        const int stateFrequenciesIndex,
        const int operationCount,
        double *outSumDerivatives,
        double *outSumSquaredDerivatives) {
    std::vector<int> post(operationCount), pre(operationCount), eigen(operationCount);
    for (int i = 0; i < operationCount; ++i) {
        post[i]  = operations[i].postOrderPartials;
        pre[i]   = operations[i].preOrderPartials;
        eigen[i] = operations[i].branchTransitionMatrix;
    }
    return calculateAdjointCrossProducts(
            post.data(), pre.data(), eigen.data(),
            &categoryRatesIndex, &categoryWeightsIndex,
            rootPostOrderIndex, stateFrequenciesIndex,
            operationCount, outSumDerivatives, outSumSquaredDerivatives);
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::updatePartialsByPartition(const int* operations,
                                                                 int operationCount) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::updatePartialsByPartition\n");
#endif

    bool byPartition = true;
    int returnCode = upPartials(byPartition,
                                operations,
                                operationCount,
                                BEAGLE_OP_NONE,
                                BEAGLE_PARTIALS_BOTTOM);

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::updatePartialsByPartition\n");
#endif

    return returnCode;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::updatePrePartialsByPartition(const int* operations,
                                                                    int operationCount,
                                                                    BeaglePartialsType partialsType) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::updatePrePartialsByPartition\n");
#endif

    bool byPartition = true;
    int returnCode = upPrePartials(byPartition,
                                   operations,
                                   operationCount,
                                   BEAGLE_OP_NONE,
                                   partialsType);

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::updatePrePartialsByPartition\n");
#endif

    return returnCode;
}


BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::upPartials(bool byPartition,
                                                  const int* operations,
                                                  int operationCount,
                                                  int cumulativeScalingIndex,
                                                  BeaglePartialsType partialsType) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::upPartials\n");
#endif

    GPUPtr cumulativeScalingBuffer = 0;
    if (cumulativeScalingIndex != BEAGLE_OP_NONE)
        cumulativeScalingBuffer = dScalingFactors[cumulativeScalingIndex];

    int numOps = BEAGLE_OP_COUNT;
    if (byPartition) {
        numOps = BEAGLE_PARTITION_OP_COUNT;
    }

    int singleChildCode = checkSingleChild(operations, operationCount, numOps);
    if (singleChildCode != BEAGLE_SUCCESS)
        return singleChildCode;

    int gridLaunches = 0;
    int* gridStartOp;
    int* gridOpType;
    int* gridOpBlocks;
    int parentMinIndex = 0;
    int lastStreamIndex = 0;
    int gridOpIndex = 0;

    if (kUsingMultiGrid) {
        gridStartOp  = (int*) malloc(sizeof(int) * (operationCount + 1));
        gridOpType   = (int*) malloc(sizeof(int) * (operationCount + 1));
        gridOpBlocks = (int*) malloc(sizeof(int) * (operationCount + 1));
    }


    int anyRescale = BEAGLE_OP_NONE;
    if (kUsingMultiGrid && (kFlags & BEAGLE_FLAG_SCALING_MANUAL)) {
        for (int op = 0; op < operationCount; op++) {
            const int writeScalingIndex = operations[op * numOps + 1];
            const int readScalingIndex  = operations[op * numOps + 2];
            if (writeScalingIndex >= 0) {
                anyRescale = 1;
                break;
            } else if (readScalingIndex >= 0) {
                anyRescale = 0;
            }
        }
    } else if (kUsingMultiGrid && (kFlags & (BEAGLE_FLAG_SCALING_AUTO | BEAGLE_FLAG_SCALING_ALWAYS))) {
        anyRescale = 1; // the multi-grid kernels only read scale factors; AUTO and ALWAYS write them, operation by operation
    }

    int streamIndex = -1;
    int waitIndex = -1;
    if (!kUsingMultiGrid || (anyRescale == 1 && kPartitionsInitialised)) {
#ifndef FW_TINYGPU // the streams' syncs: TinyGPU has one in-order queue (LaunchKernelConcurrent drops the stream indices)
        gpu->SynchronizeDevice();
#endif
        for (int i = 0; i < kBufferCount * kPartitionCount; i++) {
            hStreamIndices[i] = -1;
        }
    }

    for (int op = 0; op < operationCount; op++) {
        const int parIndex = operations[op * numOps];
        const int writeScalingIndex = operations[op * numOps + 1];
        const int readScalingIndex = operations[op * numOps + 2];
        const int child1Index = operations[op * numOps + 3];
        const int child1TransMatIndex = operations[op * numOps + 4];
        const int child2Index = operations[op * numOps + 5];
        const int child2TransMatIndex = operations[op * numOps + 6];
        const bool singleChild = (child2Index == BEAGLE_OP_NONE);   // degree 2: op[6] is ignored (beagle.h)
        int currentPartition = 0;
        if (byPartition) {
            currentPartition = operations[op * numOps + 7];
            cumulativeScalingIndex = operations[op * numOps + 8];
            if (cumulativeScalingIndex != BEAGLE_OP_NONE)
                cumulativeScalingBuffer = dScalingFactors[cumulativeScalingIndex];
            else
                cumulativeScalingBuffer = 0;
        }

        if (!kUsingMultiGrid || (anyRescale == 1 && kPartitionsInitialised)) {
            int pOffset = currentPartition * kBufferCount;
            waitIndex = singleChild ? -1 : hStreamIndices[child2Index + pOffset];
            if (hStreamIndices[child1Index + pOffset] != -1) {
                hStreamIndices[parIndex + pOffset] = hStreamIndices[child1Index + pOffset];
            } else if (!singleChild && hStreamIndices[child2Index + pOffset] != -1) {
                hStreamIndices[parIndex + pOffset] = hStreamIndices[child2Index + pOffset];
                waitIndex = hStreamIndices[child1Index + pOffset];
            } else {
                hStreamIndices[parIndex + pOffset] = lastStreamIndex++;
            }
            streamIndex = hStreamIndices[parIndex + pOffset];
        }

        GPUPtr matrices1 = dMatrices[child1TransMatIndex];
        GPUPtr matrices2 = singleChild ? (GPUPtr)NULL : dMatrices[child2TransMatIndex];

        GPUPtr partials1 = dPartials[child1Index];
        GPUPtr partials2 = singleChild ? (GPUPtr)NULL : dPartials[child2Index];

        GPUPtr partials3 = dPartials[parIndex];

        GPUPtr tipStates1 = dStates[child1Index];
        GPUPtr tipStates2 = singleChild ? (GPUPtr)NULL : dStates[child2Index];

        int rescale = BEAGLE_OP_NONE;
        GPUPtr scalingFactors = (GPUPtr)NULL;

        if (kFlags & BEAGLE_FLAG_SCALING_AUTO) {
            int sIndex = parIndex - kTipCount;

            if (tipStates1 == 0 && tipStates2 == 0 && !singleChild) {   // AUTO leaves a single child unscaled, as the CPU
                rescale = 2;
                scalingFactors = dScalingFactors[sIndex];
            }
            // as the CPU's gActiveScalingFactors: a node with a tip-states child writes no factors, so accumulate skips it
            hActiveScalingFactors[sIndex] = (rescale == 2);
        } else if (kFlags & BEAGLE_FLAG_SCALING_ALWAYS) {
            rescale = 1;
            scalingFactors = dScalingFactors[parIndex - kTipCount];
        } else if ((kFlags & BEAGLE_FLAG_SCALING_MANUAL) && writeScalingIndex >= 0) {
            rescale = 1;
            scalingFactors = dScalingFactors[writeScalingIndex];
        } else if ((kFlags & BEAGLE_FLAG_SCALING_MANUAL) && readScalingIndex >= 0) {
            rescale = 0;
            scalingFactors = dScalingFactors[readScalingIndex];
        }
// printf("op[%d]: c1 %d (%d), c2 %d (%d), c1m %d, c2m %d, par %d, rescale %d, wsi %d, rsi %d, cp %d\n", op, child1Index, tipStates1, child2Index, tipStates2, child1TransMatIndex, child2TransMatIndex, parIndex, rescale, writeScalingIndex, readScalingIndex, currentPartition);
// printf("op[%03d]: c1 %03d (%d), c2 %03d (%d), par %03d, c1m %03d, c2m %03d, rescale %d, streamIndex %03d, waitIndex %03d\n", op, child1Index, (tipStates1?1:0), child2Index, (tipStates2?1:0), parIndex, child1TransMatIndex, child2TransMatIndex, rescale, streamIndex, waitIndex);

// printf("%03d %03d %03d %03d %03d\n", parIndex, child1Index, child2Index, streamIndex, waitIndex);


#ifdef BEAGLE_DEBUG_VALUES
        fprintf(stderr, "kPaddedPatternCount = %d\n", kPaddedPatternCount);
        fprintf(stderr, "kPatternCount = %d\n", kPatternCount);
        fprintf(stderr, "categoryCount  = %d\n", kCategoryCount);
        fprintf(stderr, "partialSize = %d\n", kPartialsSize);
        fprintf(stderr, "writeIndex = %d,  readIndex = %d, rescale = %d\n",writeScalingIndex,readScalingIndex,rescale);
        fprintf(stderr, "child1 = \n");
        Real r = 0;
        if (tipStates1)
            gpu->PrintfDeviceInt(tipStates1, kPaddedPatternCount);
        else
            gpu->PrintfDeviceVector(partials1, kPartialsSize, r);
        fprintf(stderr, "child2 = \n");
        if (tipStates2)
            gpu->PrintfDeviceInt(tipStates2, kPaddedPatternCount);
        else if (!singleChild)
            gpu->PrintfDeviceVector(partials2, kPartialsSize, r);
        fprintf(stderr, "node index = %d\n", parIndex);
#endif

        int startPattern = 0;
        int endPattern = 0;

        if (kUsingMultiGrid && (anyRescale != 1)) {
            int startBlock = 0;
            int endBlock = kPaddedPartitionBlocks; // every block of hPartitionOffsets, also once partitions are set
            if (byPartition) {
                startBlock = hPatternPartitionsStartBlocks[currentPartition];
                endBlock = hPatternPartitionsStartBlocks[currentPartition+1];
            }
            int opBlockCount = endBlock - startBlock;

            int opType = 1;
            if (tipStates1 != 0 && tipStates2 != 0) {
                opType = 3;
            } else if (tipStates1 != 0 || tipStates2 != 0) {
                opType = 2;
            }
            if (rescale == 0) {
                opType *= -1;
            }

            bool newLaunch = false;

            if (op == 0) {
                newLaunch = true;
            } else if (opType != gridOpType[gridLaunches-1]) {
                newLaunch = true;
            } else if (child1Index >= parentMinIndex || child2Index >= parentMinIndex) {
                for (int i=gridStartOp[gridLaunches-1]; i < op; i++) {
                    int previousParentIndex = operations[i * numOps];
                    if (child1Index == previousParentIndex || child2Index == previousParentIndex) {
                        newLaunch = true;
                        break;
                    }
                }
            }

            if (newLaunch) {
                gridStartOp[gridLaunches] = op;
                gridOpBlocks[gridLaunches] = opBlockCount;
                gridOpType[gridLaunches] = opType;
                parentMinIndex = parIndex;

                if (!byPartition) {
                    hGridOpIndices[gridLaunches*6+0] = child1Index;
                    hGridOpIndices[gridLaunches*6+1] = child2Index;
                    hGridOpIndices[gridLaunches*6+2] = parIndex;
                    hGridOpIndices[gridLaunches*6+3] = child1TransMatIndex;
                    hGridOpIndices[gridLaunches*6+4] = child2TransMatIndex;
                    hGridOpIndices[gridLaunches*6+5] = readScalingIndex;
                }

                gridLaunches++;
            } else {
                gridOpBlocks[gridLaunches-1] += opBlockCount;
            }

            if (parIndex < parentMinIndex)
                parentMinIndex = parIndex;

            unsigned int c1Off, c2Off;
            unsigned int c1MOff   = child1TransMatIndex * kIndexOffsetMat;
            unsigned int c2MOff   = child2TransMatIndex * kIndexOffsetMat;
            unsigned int paOff    = hPartialsOffsets[parIndex];
            unsigned int scaleOff = 0;
            if (rescale == 0) {
                scaleOff = readScalingIndex * kScaleBufferSize;
            }


            if (abs(opType) == 1) {
                c1Off  = hPartialsOffsets[child1Index];
                c2Off  = hPartialsOffsets[child2Index];
            } else if (abs(opType) == 2) {
                if (tipStates1 != 0) {
                    c1Off  = hStatesOffsets[child1Index];
                    c2Off  = hPartialsOffsets[child2Index];
                } else {
                    c1Off  = hStatesOffsets[child2Index];
                    c2Off  = hPartialsOffsets[child1Index];
                    unsigned int tmpOff = c1MOff; c1MOff = c2MOff; c2MOff = tmpOff;
                }
            } else {
                c1Off  = hStatesOffsets[child1Index];
                c2Off  = hStatesOffsets[child2Index];
            }


            for (int i=startBlock; i < endBlock; i++) {
                hPartialsPtrs[gridOpIndex++] = hPartitionOffsets[i*2];
                hPartialsPtrs[gridOpIndex++] = hPartitionOffsets[i*2+1];
                hPartialsPtrs[gridOpIndex++] = c1Off;
                hPartialsPtrs[gridOpIndex++] = c2Off;
                hPartialsPtrs[gridOpIndex++] = paOff;
                hPartialsPtrs[gridOpIndex++] = c1MOff;
                hPartialsPtrs[gridOpIndex++] = c2MOff;
                hPartialsPtrs[gridOpIndex++] = scaleOff;

// printf("block %d, hPP = %d %d %d %d %d %d %d %d\n", i,
//        hPartialsPtrs[gridOpIndex-8],
//        hPartialsPtrs[gridOpIndex-7],
//        hPartialsPtrs[gridOpIndex-6],
//        hPartialsPtrs[gridOpIndex-5],
//        hPartialsPtrs[gridOpIndex-4],
//        hPartialsPtrs[gridOpIndex-3],
//        hPartialsPtrs[gridOpIndex-2],
//        hPartialsPtrs[gridOpIndex-1]);

            }
        } else {
            if (byPartition) {
                startPattern = hPatternPartitionsStartPatterns[currentPartition];
                endPattern = hPatternPartitionsStartPatterns[currentPartition+1];
            }


            if (singleChild) {
                dispatchPruneDegree2(tipStates1 != 0 ? tipStates1 : partials1, tipStates1 != 0, partials3,
                                     child1TransMatIndex, scalingFactors, cumulativeScalingBuffer,
                                     startPattern, endPattern, rescale, streamIndex, waitIndex);
            } else if (tipStates1 != 0) {
                if (tipStates2 != 0 ) {
                    dispatchPruneSS(tipStates1, tipStates2, partials3,
                                    child1TransMatIndex, child2TransMatIndex,
                                    scalingFactors, cumulativeScalingBuffer,
                                    startPattern, endPattern,
                                    rescale, streamIndex, waitIndex);
                } else {
                    dispatchPruneSP(tipStates1, partials2, partials3,
                                    child1TransMatIndex, child2TransMatIndex,
                                    scalingFactors, cumulativeScalingBuffer,
                                    startPattern, endPattern,
                                    rescale, streamIndex, waitIndex);
                }
            } else {
                if (tipStates2 != 0) {
                    dispatchPruneSP(tipStates2, partials1, partials3,
                                    child2TransMatIndex, child1TransMatIndex,
                                    scalingFactors, cumulativeScalingBuffer,
                                    startPattern, endPattern,
                                    rescale, streamIndex, waitIndex);
                } else {
                    if (kFlags & BEAGLE_FLAG_SCALING_DYNAMIC) {
                        kernels->PartialsPartialsPruningDynamicCheckScaling(partials1, partials2, partials3,
                                                                       matrices1, matrices2, writeScalingIndex, readScalingIndex,
                                                                       cumulativeScalingIndex, dScalingFactors, dScalingFactorsMaster,
                                                                       kPaddedPatternCount, kCategoryCount,
                                                                       rescale, hRescalingTrigger, dRescalingTrigger, sizeof(Real));
                    } else {
                        dispatchPrunePP(partials1, partials2, partials3,
                                        child1TransMatIndex, child2TransMatIndex,
                                        scalingFactors, cumulativeScalingBuffer,
                                        startPattern, endPattern,
                                        rescale, streamIndex, waitIndex);
                    }
                }
            }
        }


        if (kFlags & BEAGLE_FLAG_SCALING_ALWAYS) {
            int parScalingIndex = parIndex - kTipCount;
            int child1ScalingIndex = child1Index - kTipCount;
            int child2ScalingIndex = child2Index - kTipCount;
            if (child1ScalingIndex >= 0 && child2ScalingIndex >= 0) {
                int scalingIndices[2] = {child1ScalingIndex, child2ScalingIndex};
                accumulateScaleFactors(scalingIndices, 2, parScalingIndex);
            } else if (child1ScalingIndex >= 0) {
                int scalingIndices[1] = {child1ScalingIndex};
                accumulateScaleFactors(scalingIndices, 1, parScalingIndex);
            } else if (child2ScalingIndex >= 0) {
                int scalingIndices[1] = {child2ScalingIndex};
                accumulateScaleFactors(scalingIndices, 1, parScalingIndex);
            }
        }

#ifdef BEAGLE_DEBUG_VALUES
        if (rescale > -1) {
            fprintf(stderr,"scalars = ");
            gpu->PrintfDeviceVector(scalingFactors,kPaddedPatternCount, r);
        }
        fprintf(stderr, "parent = \n");
        int signal = 0;
        if (writeScalingIndex == -1)
            gpu->PrintfDeviceVector(partials3, kPartialsSize, r);
        else
            gpu->PrintfDeviceVector(partials3, kPartialsSize, 1.0, &signal, r);
#endif
    } //end for loop over operationCount


    if (kUsingMultiGrid && (anyRescale != 1)) {
        size_t transferSize = sizeof(unsigned int) * gridOpIndex;
        #ifdef FW_OPENCL
        gpu->UnmapMemory(dPartialsPtrs, hPartialsPtrs);
        #else
        gpu->MemcpyHostToDevice(dPartialsPtrs, hPartialsPtrs, transferSize);
        #endif
        gridStartOp[gridLaunches] = operationCount;
        int gridStart = 0;
        for (int i=0; i < gridLaunches; i++) {
            int gridSize = gridOpBlocks[i];
            int rescaleMulti = BEAGLE_OP_NONE;
            GPUPtr scalingFactorsMulti = (GPUPtr)NULL;
            if (gridOpType[i] < 0) {
                scalingFactorsMulti = scalingFactorsOrigin();
                rescaleMulti = 0;
                gridOpType[i] *= -1;
            }

            if (((gridStartOp[i+1] - gridStartOp[i]) == 1) && !byPartition && (kDeviceCode != BEAGLE_OPENCL_DEVICE_AMD_GPU)) {
                int child1Index         = hGridOpIndices[i*6+0];
                int child2Index         = hGridOpIndices[i*6+1];
                int parIndex            = hGridOpIndices[i*6+2];
                int child1TransMatIndex = hGridOpIndices[i*6+3];
                int child2TransMatIndex = hGridOpIndices[i*6+4];
                if (rescaleMulti == 0) {
                    scalingFactorsMulti = dScalingFactors[hGridOpIndices[i*6+5]];
                }
                cumulativeScalingBuffer = 0;

                GPUPtr tipStates1 = dStates[child1Index];
                GPUPtr tipStates2 = dStates[child2Index];
                GPUPtr partials1 = dPartials[child1Index];
                GPUPtr partials2 = dPartials[child2Index];
                GPUPtr partials3 = dPartials[parIndex];
                GPUPtr matrices1 = dMatrices[child1TransMatIndex];
                GPUPtr matrices2 = dMatrices[child2TransMatIndex];

                if (gridOpType[i] == 1) {
                    dispatchPrunePP(partials1, partials2, partials3,
                                    child1TransMatIndex, child2TransMatIndex,
                                    scalingFactorsMulti, cumulativeScalingBuffer,
                                    0, 0, rescaleMulti, -1, -1);
                } else if (gridOpType[i] == 2) {
                    if (tipStates1 != 0) {
                        dispatchPruneSP(tipStates1, partials2, partials3,
                                        child1TransMatIndex, child2TransMatIndex,
                                        scalingFactorsMulti, cumulativeScalingBuffer,
                                        0, 0, rescaleMulti, -1, -1);
                    } else {
                        dispatchPruneSP(tipStates2, partials1, partials3,
                                        child2TransMatIndex, child1TransMatIndex,
                                        scalingFactorsMulti, cumulativeScalingBuffer,
                                        0, 0, rescaleMulti, -1, -1);
                    }
                } else {
                    dispatchPruneSS(tipStates1, tipStates2, partials3,
                                    child1TransMatIndex, child2TransMatIndex,
                                    scalingFactorsMulti, cumulativeScalingBuffer,
                                    0, 0, rescaleMulti, -1, -1);
                }
            } else {
                if (gridOpType[i] == 1) {
                    kernels->PartialsPartialsPruningMulti(dPartialsOrigin, dMatricesOrigin,
                                                          scalingFactorsMulti,
                                                          dPartialsPtrs,
                                                          kPaddedPatternCount,
                                                          gridStart, gridSize,
                                                          rescaleMulti);
                } else if (gridOpType[i] == 2) {
                    kernels->StatesPartialsPruningMulti(dStatesOrigin, dPartialsOrigin, dMatricesOrigin,
                                                        scalingFactorsMulti,
                                                        dPartialsPtrs,
                                                        kPaddedPatternCount,
                                                        gridStart, gridSize,
                                                        rescaleMulti);
                } else {
                    kernels->StatesStatesPruningMulti(dStatesOrigin, dPartialsOrigin, dMatricesOrigin,
                                                      scalingFactorsMulti,
                                                      dPartialsPtrs,
                                                      kPaddedPatternCount,
                                                      gridStart, gridSize,
                                                      rescaleMulti);
                }
            }
            gridStart += gridSize;
        }

        #ifdef FW_OPENCL
        hPartialsPtrs = (unsigned int*)gpu->MapMemory(dPartialsPtrs, kOpOffsetsSize);
        #endif

    }

#ifndef FW_TINYGPU
    if (!kUsingMultiGrid || (anyRescale == 1 && kPartitionsInitialised)) {
        gpu->SynchronizeDevice();
    }
#endif

    if (kUsingMultiGrid) {
        free(gridStartOp);
        free(gridOpType);
        free(gridOpBlocks);
    }

#ifdef BEAGLE_DEBUG_SYNCH
    gpu->SynchronizeHost();
#endif

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::upPartials\n");
#endif

    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::waitForPartials(const int* /*destinationPartials*/,
                                   int /*destinationPartialsCount*/) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::waitForPartials\n");
#endif

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::waitForPartials\n");
#endif

    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::ensureScratchMatrices(int count) {

    const int newCapacity = kMatrixCount + count;
    if (kMatrixPoolCapacity < newCapacity) {

        const size_t ptrIncrement = kIndexOffsetMat * sizeof(Real); // AlignMemOffset(kMatrixSize * kCategoryCount * sizeof(Real))

        // the entries of dMatrices, which a failed ensureBufferCounts may leave bound up to the pool's capacity
        int matrixLength = std::max(kMatrixCount + kExtraMatrixCount, kMatrixPoolCapacity);
        if (matrixLength < newCapacity) {
            GPUPtr* newMatrices = (GPUPtr*) realloc(dMatrices, sizeof(GPUPtr) * newCapacity);
            if (newMatrices == NULL)
                return BEAGLE_ERROR_OUT_OF_MEMORY; // dMatrices is unchanged
            memset(newMatrices + matrixLength, 0, sizeof(GPUPtr) * (newCapacity - matrixLength));
            dMatrices = newMatrices;
            matrixLength = newCapacity;
        }

        // the scratch matrices above kMatrixCount are rewritten below, so they are not copied
        int returnCode = growPool(dMatricesOrigin, kMatrixPoolCapacity, ptrIncrement, newCapacity, kMatrixCount);

        // After an OOM that lost the pool (origin 0), every handle is 0 and later growths return OOM: finalize the instance
        if (!hasSubPointers(dMatricesOrigin)) { // the pool moved: the old handles are released
            try {
                for (int i = 0; i < matrixLength; ++i) {
                    dMatrices[i] = (i < kMatrixPoolCapacity ?
                                    createSubPointer(dMatricesOrigin, ptrIncrement * i, ptrIncrement) : (GPUPtr)NULL);
                }
            } catch (const std::bad_alloc&) { // handles into the freed block remain: finalize the instance
                kPoolLost = true;
                return BEAGLE_ERROR_OUT_OF_MEMORY;
            }
        }
        if (returnCode != BEAGLE_SUCCESS)
            return returnCode;

        kExtraMatrixCount = std::max(kExtraMatrixCount, count);
    }

    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::transposeTransitionMatricesOnTheFly(const int *operations,
                                                                          int operationCount,
                                                                          std::vector<int>& newOperation) {

    int returnCode = ensureScratchMatrices(operationCount);
    if (returnCode != BEAGLE_SUCCESS)
        return returnCode;

    newOperation.assign(operations, operations + (7 * operationCount)); // make copy
    std::vector<int> oldMatrices(operationCount);
    std::vector<int> newMatrices(operationCount);

    int currentMatrix = kMatrixCount;
    for (int op = 0; op < operationCount; ++op) {
        oldMatrices[op] = newOperation[op * 7 + 4];
        newMatrices[op] = currentMatrix;
        newOperation[op * 7 + 4] = currentMatrix;
        ++currentMatrix;
    }

    transposeTransitionMatrices(oldMatrices.data(), newMatrices.data(), operationCount);

    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::upPrePartials(bool byPartition,
                                                     const int* inOperations,
                                                     int operationCount,
                                                     int cumulativeScaleIndex,
                                                     BeaglePartialsType partialsType) {
    int singleChildCode = checkSingleChild(inOperations, operationCount,
                                           byPartition ? BEAGLE_PARTITION_OP_COUNT : BEAGLE_OP_COUNT);
    if (singleChildCode != BEAGLE_SUCCESS)
        return singleChildCode;

    if (partialsType == BEAGLE_PARTIALS_TOP) {
        return upPrePartialsTop(byPartition, inOperations, operationCount, cumulativeScaleIndex);
    } else {
        return upPrePartialsBottom(byPartition, inOperations, operationCount, cumulativeScaleIndex);
    }
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::checkSingleChild(const int* operations,
                                                       int operationCount,
                                                       int numOps) {
    for (int op = 0; op < operationCount; op++) {
        if (operations[op * numOps + 5] == BEAGLE_OP_NONE)
            return BEAGLE_ERROR_NO_IMPLEMENTATION;
    }
    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::upPrePartialsBottom(bool byPartition,
                                                           const int* inOperations,
                                                           int operationCount,
                                                           int cumulativeScaleIndex) {

    const int* operations = inOperations;
    std::vector<int> newOperations;

    if (kUsingAutoTranspose) {
        int returnCode = transposeTransitionMatricesOnTheFly(operations, operationCount, newOperations);
        if (returnCode != BEAGLE_SUCCESS)
            return returnCode;
        operations = newOperations.data();
    }

    // Below is the old serial version of upPartials (as a far starting point)
    for (int op = 0; op < operationCount; op++) {
        const int parIndex = operations[op * 7];                // Self
        const int writeScalingIndex = operations[op * 7 + 1];
        const int readScalingIndex = operations[op * 7 + 2];
        const int child1Index = operations[op * 7 + 3];         // Parent
        const int child1TransMatIndex = operations[op * 7 + 4];
        const int child2Index = operations[op * 7 + 5];         // Sibling
        const int child2TransMatIndex = operations[op * 7 + 6];

        GPUPtr matrices1 = dMatrices[child1TransMatIndex];
        GPUPtr matrices2 = dMatrices[child2TransMatIndex];

        GPUPtr partials1 = dPartials[child1Index];
        GPUPtr partials2 = dPartials[child2Index];
        GPUPtr partials3 = dPartials[parIndex];

        GPUPtr tipStates1 = dStates[child1Index];
        GPUPtr tipStates2 = dStates[child2Index];

        const bool fixedScale = (kFlags & BEAGLE_FLAG_PREORDER_SCALE_READ) && readScalingIndex >= 0;
        GPUPtr scalingFactors = fixedScale ? dScalingFactors[readScalingIndex] : partials1;   // never read without

        if (tipStates2 != 0) {
            kernels->PartialsStatesGrowing(partials1, tipStates2, partials3,
                                           matrices1, matrices2,
                                           scalingFactors, fixedScale,
                                           kPaddedPatternCount, kCategoryCount,
                                           sizeof(Real));
        } else {
            kernels->PartialsPartialsGrowing(partials1, partials2, partials3,
                                             matrices1, matrices2,
                                             scalingFactors, fixedScale,
                                             kPaddedPatternCount, kCategoryCount,
                                             sizeof(Real));
        }
    }

//    GPUPtr cumulativeScalingBuffer = 0;
//    if (cumulativeScalingIndex != BEAGLE_OP_NONE)
//        cumulativeScalingBuffer = dScalingFactors[cumulativeScalingIndex];
//
//    // Serial version
//    for (int op = 0; op < operationCount; op++) {
//        const int parIndex = operations[op * 7];
//        const int writeScalingIndex = operations[op * 7 + 1];
//        const int readScalingIndex = operations[op * 7 + 2];
//        const int child1Index = operations[op * 7 + 3];
//        const int child1TransMatIndex = operations[op * 7 + 4];
//        const int child2Index = operations[op * 7 + 5];
//        const int child2TransMatIndex = operations[op * 7 + 6];
//
//        GPUPtr matrices1 = dMatrices[child1TransMatIndex];
//        GPUPtr matrices2 = dMatrices[child2TransMatIndex];
//
//        GPUPtr partials1 = dPartials[child1Index];
//        GPUPtr partials2 = dPartials[child2Index];
//
//        GPUPtr partials3 = dPartials[parIndex];
//
//        GPUPtr tipStates1 = dStates[child1Index];
//        GPUPtr tipStates2 = dStates[child2Index];
//
//        int rescale = BEAGLE_OP_NONE;
//        GPUPtr scalingFactors = (GPUPtr)NULL;
//
//        if (kFlags & BEAGLE_FLAG_SCALING_AUTO) {
//            int sIndex = parIndex - kTipCount;
//
//            if (tipStates1 == 0 && tipStates2 == 0) {
//                rescale = 2;
//                scalingFactors = dScalingFactors[sIndex];
//            }
//        } else if (kFlags & BEAGLE_FLAG_SCALING_ALWAYS) {
//            rescale = 1;
//            scalingFactors = dScalingFactors[parIndex - kTipCount];
//        } else if ((kFlags & BEAGLE_FLAG_SCALING_MANUAL) && writeScalingIndex >= 0) {
//            rescale = 1;
//            scalingFactors = dScalingFactors[writeScalingIndex];
//        } else if ((kFlags & BEAGLE_FLAG_SCALING_MANUAL) && readScalingIndex >= 0) {
//            rescale = 0;
//            scalingFactors = dScalingFactors[readScalingIndex];
//        }
//
//#ifdef BEAGLE_DEBUG_VALUES
//        fprintf(stderr, "kPaddedPatternCount = %d\n", kPaddedPatternCount);
//        fprintf(stderr, "kPatternCount = %d\n", kPatternCount);
//        fprintf(stderr, "categoryCount  = %d\n", kCategoryCount);
//        fprintf(stderr, "partialSize = %d\n", kPartialsSize);
//        fprintf(stderr, "writeIndex = %d,  readIndex = %d, rescale = %d\n",writeScalingIndex,readScalingIndex,rescale);
//        fprintf(stderr, "child1 = \n");
//        Real r = 0;
//        if (tipStates1)
//            gpu->PrintfDeviceInt(tipStates1, kPaddedPatternCount);
//        else
//            gpu->PrintfDeviceVector(partials1, kPartialsSize, r);
//        fprintf(stderr, "child2 = \n");
//        if (tipStates2)
//            gpu->PrintfDeviceInt(tipStates2, kPaddedPatternCount);
//        else
//            gpu->PrintfDeviceVector(partials2, kPartialsSize, r);
//        fprintf(stderr, "node index = %d\n", parIndex);
//#endif
//
//        if (tipStates1 != 0) {
//            if (tipStates2 != 0 ) {
//                kernels->StatesStatesPruningDynamicScaling(tipStates1, tipStates2, partials3,
//                                                           matrices1, matrices2, scalingFactors,
//                                                           cumulativeScalingBuffer,
//                                                           kPaddedPatternCount, kCategoryCount,
//                                                           rescale);
//            } else {
//                kernels->StatesPartialsPruningDynamicScaling(tipStates1, partials2, partials3,
//                                                             matrices1, matrices2, scalingFactors,
//                                                             cumulativeScalingBuffer,
//                                                             kPaddedPatternCount, kCategoryCount,
//                                                             rescale);
//            }
//        } else {
//            if (tipStates2 != 0) {
//                kernels->StatesPartialsPruningDynamicScaling(tipStates2, partials1, partials3,
//                                                             matrices2, matrices1, scalingFactors,
//                                                             cumulativeScalingBuffer,
//                                                             kPaddedPatternCount, kCategoryCount,
//                                                             rescale);
//            } else {
//                if (kFlags & BEAGLE_FLAG_SCALING_DYNAMIC) {
//                    kernels->PartialsPartialsPruningDynamicCheckScaling(partials1, partials2, partials3,
//                                                                        matrices1, matrices2, writeScalingIndex, readScalingIndex,
//                                                                        cumulativeScalingIndex, dScalingFactors, dScalingFactorsMaster,
//                                                                        kPaddedPatternCount, kCategoryCount,
//                                                                        rescale, hRescalingTrigger, dRescalingTrigger, sizeof(Real));
//                } else {
//                    kernels->PartialsPartialsPruningDynamicScaling(partials1, partials2, partials3,
//                                                                   matrices1, matrices2, scalingFactors,
//                                                                   cumulativeScalingBuffer,
//                                                                   kPaddedPatternCount, kCategoryCount,
//                                                                   rescale);
//                }
//            }
//        }
//
//        if (kFlags & BEAGLE_FLAG_SCALING_ALWAYS) {
//            int parScalingIndex = parIndex - kTipCount;
//            int child1ScalingIndex = child1Index - kTipCount;
//            int child2ScalingIndex = child2Index - kTipCount;
//            if (child1ScalingIndex >= 0 && child2ScalingIndex >= 0) {
//                int scalingIndices[2] = {child1ScalingIndex, child2ScalingIndex};
//                accumulateScaleFactors(scalingIndices, 2, parScalingIndex);
//            } else if (child1ScalingIndex >= 0) {
//                int scalingIndices[1] = {child1ScalingIndex};
//                accumulateScaleFactors(scalingIndices, 1, parScalingIndex);
//            } else if (child2ScalingIndex >= 0) {
//                int scalingIndices[1] = {child2ScalingIndex};
//                accumulateScaleFactors(scalingIndices, 1, parScalingIndex);
//            }
//        }
//    }
//

#ifdef BEAGLE_DEBUG_SYNCH
    gpu->SynchronizeHost();
#endif
    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::upPrePartialsTop(bool byPartition,
                                                        const int* inOperations,
                                                        int operationCount,
                                                        int cumulativeScaleIndex) {
    if (byPartition)
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    std::vector<int> pruning;
    int returnCode = topAsPruningOperations(inOperations, operationCount, pruning);
    if (returnCode != BEAGLE_SUCCESS)
        return returnCode;
    return upPartials(false, pruning.data(), operationCount, BEAGLE_OP_NONE, BEAGLE_PARTIALS_BOTTOM);
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::topAsPruningOperations(const int* operations,
                                                              int operationCount,
                                                              std::vector<int>& pruning) {
    if (kFlags & (BEAGLE_FLAG_SCALING_AUTO | BEAGLE_FLAG_SCALING_ALWAYS | BEAGLE_FLAG_SCALING_DYNAMIC))
        return BEAGLE_ERROR_NO_IMPLEMENTATION;

    // the parents' own matrices, each transposed once, then the identity
    std::vector<int> scratchOf(kMatrixCount, -1), inputs, outputs;
    bool root = false;
    for (int op = 0; op < operationCount; op++) {
        const int matrix = operations[op * BEAGLE_OP_COUNT + 4];
        if (matrix >= kMatrixCount || operations[op * BEAGLE_OP_COUNT + 6] < 0 ||
            operations[op * BEAGLE_OP_COUNT + 6] >= kMatrixCount)
            return BEAGLE_ERROR_OUT_OF_RANGE;
        if (matrix < 0) {
            root = true;
        } else if (scratchOf[matrix] < 0) {
            scratchOf[matrix] = kMatrixCount + (int) inputs.size();
            inputs.push_back(matrix);
            outputs.push_back(scratchOf[matrix]);
        }
    }
    const int identity = kMatrixCount + (int) inputs.size();
    int returnCode = ensureScratchMatrices((int) inputs.size() + (root ? 1 : 0));
    if (returnCode != BEAGLE_SUCCESS)
        return returnCode;
    if (!inputs.empty()) {
        returnCode = transposeTransitionMatrices(inputs.data(), outputs.data(), (int) inputs.size());
        if (returnCode != BEAGLE_SUCCESS)
            return returnCode;
    }
    if (root) {
        Real* matrices = (Real*) gpu->CallocHost(sizeof(Real), (size_t) kMatrixSize * kCategoryCount);
        checkHostMemory(matrices);
        for (int l = 0; l < kCategoryCount; l++)
            for (int i = 0; i < kPaddedStateCount; i++)
                matrices[l * kMatrixSize + i * kPaddedStateCount + i] = (Real) 1;
        gpu->MemcpyHostToDevice(dMatrices[identity], matrices, sizeof(Real) * kMatrixSize * kCategoryCount);
        gpu->FreeHostMemory(matrices);
    }

    pruning.resize((size_t) operationCount * BEAGLE_OP_COUNT);
    for (int op = 0; op < operationCount; op++) {
        const int* o = operations + op * BEAGLE_OP_COUNT;
        int* p = &pruning[(size_t) op * BEAGLE_OP_COUNT];
        p[0] = o[0];
        p[1] = BEAGLE_OP_NONE;
        p[2] = (kFlags & BEAGLE_FLAG_PREORDER_SCALE_READ) ? o[2] : BEAGLE_OP_NONE;
        p[3] = o[5];
        p[4] = o[6];
        p[5] = o[3];
        p[6] = (o[4] < 0 ? identity : scratchOf[o[4]]);
    }
    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::accumulateScaleFactors(const int* scalingIndices,
                                          int count,
                                          int cumulativeScalingIndex) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::accumulateScaleFactors\n");
#endif

    if (kFlags & BEAGLE_FLAG_SCALING_DYNAMIC) {
        if (dScalingFactors[cumulativeScalingIndex] != dScalingFactorsMaster[cumulativeScalingIndex]) {
            gpu->MemcpyDeviceToDevice(dScalingFactorsMaster[cumulativeScalingIndex], dScalingFactors[cumulativeScalingIndex], sizeof(Real)*kScaleBufferSize);
            gpu->SynchronizeDevice();
            dScalingFactors[cumulativeScalingIndex] = dScalingFactorsMaster[cumulativeScalingIndex];
        }
    }

    if (kFlags & BEAGLE_FLAG_SCALING_AUTO) {

        int activeCount = 0; // the nodes whose last operation wrote factors, as on the CPU; none gives no scaling
        for(int n = 0; n < count; n++) {
            int sIndex = scalingIndices[n] - kTipCount;
            if (hActiveScalingFactors[sIndex])
                hPtrQueue[activeCount++] = sIndex;
        }

        if (activeCount > 0)
            gpu->MemcpyHostToDevice(dPtrQueue, hPtrQueue, sizeof(unsigned int) * activeCount);

        kernels->AccumulateFactorsAutoScaling(scalingFactorsOrigin(), dPtrQueue, dAccumulatedScalingFactors, activeCount, kPaddedPatternCount, kScaleBufferStride);

#ifdef FW_TINYGPU
    } else if (count == 1) { // as removeScaleFactors: the buffer as the origin, no upload
        kernels->AccumulateFactorsDynamicScaling(dScalingFactors[scalingIndices[0]], dZeroWord, dScalingFactors[cumulativeScalingIndex], 1, kPaddedPatternCount);
#endif
    } else {
        for(int n = 0; n < count; n++) {
            hPtrQueue[n] = scalingIndices[n] * kScaleBufferSize;
        }

        gpu->MemcpyHostToDevice(dPtrQueue, hPtrQueue, sizeof(unsigned int) * count);

        // Compute scaling factors at the root
        kernels->AccumulateFactorsDynamicScaling(scalingFactorsOrigin(), dPtrQueue, dScalingFactors[cumulativeScalingIndex], count, kPaddedPatternCount);
    }

#ifdef BEAGLE_DEBUG_SYNCH
    gpu->SynchronizeHost();
#endif

#ifdef BEAGLE_DEBUG_VALUES
    Real r = 0;
    fprintf(stderr, "scaling factors = ");
    gpu->PrintfDeviceVector(dScalingFactors[cumulativeScalingIndex], kPaddedPatternCount, r);
#endif

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::accumulateScaleFactors\n");
#endif

    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::accumulateScaleFactorsByPartition(const int* scalingIndices,
                                                                         int count,
                                                                         int cumulativeScalingIndex,
                                                                         int partitionIndex) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::accumulateScaleFactorsByPartition\n");
#endif

    if (kFlags & BEAGLE_FLAG_SCALING_DYNAMIC) {
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    } else if (kFlags & BEAGLE_FLAG_SCALING_AUTO) {
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    }

    int startPattern = hPatternPartitionsStartPatterns[partitionIndex];
    int endPattern = hPatternPartitionsStartPatterns[partitionIndex + 1];

    for(int n = 0; n < count; n++)
        hPtrQueue[n] = scalingIndices[n] * kScaleBufferSize;
    gpu->MemcpyHostToDevice(dPtrQueue, hPtrQueue, sizeof(unsigned int) * count);


    // Compute scaling factors at the root
    kernels->AccumulateFactorsDynamicScalingByPartition(scalingFactorsOrigin(),
                                                        dPtrQueue,
                                                        dScalingFactors[cumulativeScalingIndex],
                                                        count,
                                                        startPattern,
                                                        endPattern);


#ifdef BEAGLE_DEBUG_SYNCH
    gpu->SynchronizeHost();
#endif

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::accumulateScaleFactorsByPartition\n");
#endif

    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::removeScaleFactors(const int* scalingIndices,
                                        int count,
                                        int cumulativeScalingIndex) {

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::removeScaleFactors\n");
#endif

    if (kFlags & BEAGLE_FLAG_SCALING_DYNAMIC) {
        if (dScalingFactors[cumulativeScalingIndex] != dScalingFactorsMaster[cumulativeScalingIndex]) {
            gpu->MemcpyDeviceToDevice(dScalingFactorsMaster[cumulativeScalingIndex], dScalingFactors[cumulativeScalingIndex], sizeof(Real)*kScaleBufferSize);
            gpu->SynchronizeDevice();
            dScalingFactors[cumulativeScalingIndex] = dScalingFactorsMaster[cumulativeScalingIndex];
        }
    }

#ifdef FW_TINYGPU
    if (count == 1 && deferScaleOp(SCALE_OP_SUB, cumulativeScalingIndex, BEAGLE_OP_NONE, scalingIndices[0]))
        return BEAGLE_SUCCESS;
    if (count == 1 && !(kFlags & BEAGLE_FLAG_SCALING_AUTO)) {
        // the buffer itself as the origin with the index 0, the same address as its index into the pool: no upload,
        // which on TinyGPU is a copy-engine frame between the launches (BEAST removes one buffer per node)
        kernels->RemoveFactorsDynamicScaling(dScalingFactors[scalingIndices[0]], dZeroWord,
                                             dScalingFactors[cumulativeScalingIndex], 1, kPaddedPatternCount);
    } else
#endif
    {
        for(int n = 0; n < count; n++)
            hPtrQueue[n] = scalingIndices[n] * kScaleBufferSize;
        gpu->MemcpyHostToDevice(dPtrQueue, hPtrQueue, sizeof(unsigned int) * count);

        // Compute scaling factors at the root
        kernels->RemoveFactorsDynamicScaling(scalingFactorsOrigin(), dPtrQueue, dScalingFactors[cumulativeScalingIndex],
                                             count, kPaddedPatternCount);
    }

#ifdef BEAGLE_DEBUG_SYNCH
    gpu->SynchronizeHost();
#endif

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::removeScaleFactors\n");
#endif

    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::removeScaleFactorsByPartition(const int* scalingIndices,
                                                                     int count,
                                                                     int cumulativeScalingIndex,
                                                                     int partitionIndex) {

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::removeScaleFactorsByPartition\n");
#endif

    if (kFlags & BEAGLE_FLAG_SCALING_DYNAMIC) {
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    }

    int startPattern = hPatternPartitionsStartPatterns[partitionIndex];
    int endPattern = hPatternPartitionsStartPatterns[partitionIndex + 1];

    for(int n = 0; n < count; n++)
        hPtrQueue[n] = scalingIndices[n] * kScaleBufferSize;
    gpu->MemcpyHostToDevice(dPtrQueue, hPtrQueue, sizeof(unsigned int) * count);

    // Compute scaling factors at the root
    kernels->RemoveFactorsDynamicScalingByPartition(scalingFactorsOrigin(),
                                                    dPtrQueue,
                                                    dScalingFactors[cumulativeScalingIndex],
                                                    count,
                                                    startPattern,
                                                    endPattern);

#ifdef BEAGLE_DEBUG_SYNCH
    gpu->SynchronizeHost();
#endif

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::removeScaleFactorsByPartition\n");
#endif

    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::resetScaleFactors(int cumulativeScalingIndex) {

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::resetScaleFactors\n");
#endif

    if (kFlags & BEAGLE_FLAG_SCALING_DYNAMIC) {
        if (dScalingFactors[cumulativeScalingIndex] != dScalingFactorsMaster[cumulativeScalingIndex])
            dScalingFactors[cumulativeScalingIndex] = dScalingFactorsMaster[cumulativeScalingIndex];

        if (dScalingFactors[cumulativeScalingIndex] == 0) {
            dScalingFactors[cumulativeScalingIndex] = gpu->AllocateMemory(kScaleBufferSize * sizeof(Real));
            dScalingFactorsMaster[cumulativeScalingIndex] = dScalingFactors[cumulativeScalingIndex];
        }
    }

#ifdef FW_TINYGPU
    if (deferScaleOp(SCALE_OP_RESET, cumulativeScalingIndex, BEAGLE_OP_NONE, BEAGLE_OP_NONE))
        return BEAGLE_SUCCESS;
    // a launch, not an upload of zeroes, which would be a copy-engine frame between the launches (BEAST resets per node);
    // not with AUTO's byte-strided buffers, where the kernel's Real stores could be misaligned
    if (!(kFlags & BEAGLE_FLAG_SCALING_AUTO)) {
        kernels->ResetFactorsDynamicScalingByPartition(dScalingFactors[cumulativeScalingIndex], 0, kPaddedPatternCount);
    } else
#endif
    {
        Real* zeroes = (Real*) gpu->CallocHost(sizeof(Real), kPaddedPatternCount);

        // Fill with zeroes
        gpu->MemcpyHostToDevice(dScalingFactors[cumulativeScalingIndex], zeroes,
                                sizeof(Real) * kPaddedPatternCount);

        gpu->FreeHostMemory(zeroes);
    }

#ifdef BEAGLE_DEBUG_SYNCH
    gpu->SynchronizeHost();
#endif

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::resetScaleFactors\n");
#endif

    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::resetScaleFactorsByPartition(int cumulativeScalingIndex,
                                                                    int partitionIndex) {

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::resetScaleFactorsByPartition\n");
#endif

    if (kFlags & BEAGLE_FLAG_SCALING_DYNAMIC) {
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    }

// printf("TEST THIS FUNCTION ON CUDA & OPENCL\n");
// exit(-1);

if (0) {
    int startPattern = hPatternPartitionsStartPatterns[partitionIndex];
    int endPattern = hPatternPartitionsStartPatterns[partitionIndex + 1];
    int partitionPatternCount = endPattern - startPattern;
    printf("partitionPatternCount %d\n", partitionPatternCount );

    size_t ptrIncrement = sizeof(Real);

    Real* zeroes = (Real*) gpu->CallocHost(ptrIncrement, partitionPatternCount);

    GPUPtr dScalingFactorPartition = gpu->CreateSubPointer(dScalingFactors[cumulativeScalingIndex],
                                                           gpu->AlignMemOffset(ptrIncrement * startPattern),
                                                           ptrIncrement * partitionPatternCount);
    printf("created subpointer for %d\n", partitionPatternCount);
    // Fill with zeroes
    gpu->MemcpyHostToDevice(dScalingFactorPartition,
                            zeroes,
                            ptrIncrement * partitionPatternCount);

    gpu->FreeHostMemory(zeroes);
} else if (0) {
    Real* zeroes = (Real*) gpu->CallocHost(sizeof(Real), kPaddedPatternCount);

    GPUPtr dScalingFactorPartition = dScalingFactors[cumulativeScalingIndex];

    // Fill with zeroes
    gpu->MemcpyHostToDevice(dScalingFactorPartition,
                            zeroes,
                            sizeof(Real) * kPaddedPatternCount);

    gpu->FreeHostMemory(zeroes);


} else {
    int startPattern = hPatternPartitionsStartPatterns[partitionIndex];
    int endPattern = hPatternPartitionsStartPatterns[partitionIndex + 1];

    kernels->ResetFactorsDynamicScalingByPartition(dScalingFactors[cumulativeScalingIndex],
                                                   startPattern,
                                                   endPattern);
}
#ifdef BEAGLE_DEBUG_SYNCH
    gpu->SynchronizeHost();
#endif

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::resetScaleFactorsByPartition\n");
#endif

    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::scheduleLevels(int count, int readsPerOperation, const int* reads,
                                                      const int* writes, int bufferCount,
                                                      std::vector<int>& levelOf, std::vector<int>& levelStart,
                                                      std::vector<int>& order,
                                                      std::vector<int>& lastWrite, std::vector<int>& lastRead) {
    lastWrite.assign(bufferCount, -1);   // the level of the last operation that wrote the buffer
    lastRead.assign(bufferCount, -1);    // the highest level of the operations that read it
    levelOf.resize(count);
    int levelCount = 0;
    for (int op = 0; op < count; op++) {
        const int* r = reads + (size_t) op * readsPerOperation;
        const int write = writes[op];
        int level = std::max(lastWrite[write], lastRead[write]) + 1;
        for (int i = 0; i < readsPerOperation; i++)
            if (r[i] != BEAGLE_OP_NONE)
                level = std::max(level, lastWrite[r[i]] + 1);
        for (int i = 0; i < readsPerOperation; i++)
            if (r[i] != BEAGLE_OP_NONE)
                lastRead[r[i]] = std::max(lastRead[r[i]], level);
        lastWrite[write] = level;
        levelOf[op] = level;
        levelCount = std::max(levelCount, level + 1);
    }
    // a counting sort by level, each level's operations in call order; lastRead is free now, as each level's cursor
    levelStart.assign(levelCount + 1, 0);
    for (int op = 0; op < count; op++)
        levelStart[levelOf[op] + 1]++;
    for (int level = 0; level < levelCount; level++)
        levelStart[level + 1] += levelStart[level];
    lastRead.assign(levelStart.begin(), levelStart.end() - 1);
    order.resize(count);
    for (int op = 0; op < count; op++)
        order[lastRead[levelOf[op]]++] = op;
    return levelCount;
}

#ifdef FW_TINYGPU
BEAGLE_GPU_TEMPLATE
bool BeagleGPUImpl<BEAGLE_GPU_GENERIC>::deferScaleOp(unsigned int kind, int dest, int source, int factor) {
    if (kScaleOpCapacity == 0)
        return false;
    // as the immediate path would address them: pool slots with a buffer (the zero buffer, index kScaleBufferCount, too)
    auto slot = [&](int index) { return index >= 0 && index < kScalePoolCapacity && dScalingFactors[index] != (GPUPtr)NULL; };
    if (!slot(dest) || ((kind & SCALE_OP_COPY) && !slot(source)) || ((kind & SCALE_OP_SUB) && !slot(factor)))
        return false;
    if (kind == SCALE_OP_SUB && !hScaleOps.empty()) {   // after the copy or reset of its destination: one record
        ScaleOp& last = hScaleOps.back();
        if (last.dest == dest && !(last.kind & SCALE_OP_SUB) && factor != dest) {
            last.kind |= SCALE_OP_SUB;
            last.factor = factor;
            return true;
        }
    }
    if ((int) hScaleOps.size() == kScaleOpCapacity)
        flushScaleOps();
    hScaleOps.push_back({kind, dest, source, factor});
    return true;
}

BEAGLE_GPU_TEMPLATE
void BeagleGPUImpl<BEAGLE_GPU_GENERIC>::flushScaleOps() {
    const int count = (int) hScaleOps.size();
    if (count == 0)
        return;
    // a record reads its source (a copy), its factor buffer (a remove) and, with neither copy nor reset, its destination
    hScaleOpReads.resize(3 * (size_t) count);
    hScaleOpWrites.resize(count);
    for (int i = 0; i < count; i++) {
        const ScaleOp& op = hScaleOps[i];
        hScaleOpReads[3 * i]     = (op.kind & SCALE_OP_COPY) ? op.source : BEAGLE_OP_NONE;
        hScaleOpReads[3 * i + 1] = (op.kind & SCALE_OP_SUB)  ? op.factor : BEAGLE_OP_NONE;
        hScaleOpReads[3 * i + 2] = (op.kind & (SCALE_OP_COPY | SCALE_OP_RESET)) ? BEAGLE_OP_NONE : op.dest;
        hScaleOpWrites[i]        = op.dest;
    }
    const int levelCount = scheduleLevels(count, 3, hScaleOpReads.data(), hScaleOpWrites.data(), kScalePoolCapacity,
                                          hScaleOpLevelOf, hScaleOpLevelStart, hScaleOpOrder,
                                          hScaleOpLastWrite, hScaleOpLastRead);
    const unsigned int size = (unsigned int) kScaleBufferSize;   // a slot's offset, as removeScaleFactors' queue
    for (int k = 0; k < count; k++) {
        const ScaleOp& op = hScaleOps[hScaleOpOrder[k]];
        unsigned int* rec = hScaleOpQueue + (size_t) k * SCALE_OP_QUEUE_STRIDE;
        rec[0] = op.kind;
        rec[1] = (unsigned int) op.dest * size;
        rec[2] = (op.kind & SCALE_OP_COPY) ? (unsigned int) op.source * size : 0u;
        rec[3] = (op.kind & SCALE_OP_SUB)  ? (unsigned int) op.factor * size : 0u;
    }
    hScaleOps.clear();   // before the calls below, whose hook finds nothing pending
    gpu->MemcpyHostToDevice(dScaleOpQueue, hScaleOpQueue, sizeof(unsigned int) * SCALE_OP_QUEUE_STRIDE * (size_t) count);
    for (int level = 0; level < levelCount; level++)
        kernels->LevelScaleFactors(dScalingFactorsOrigin, dScaleOpQueue, hScaleOpLevelStart[level],
                                   hScaleOpLevelStart[level + 1] - hScaleOpLevelStart[level],
                                   (unsigned int) kScaleBufferSize, (unsigned int) kPaddedPatternCount);
}
#endif

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::copyScaleFactors(int destScalingIndex,
                                    int srcScalingIndex) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::copyScaleFactors\n");
#endif

    if (kFlags & BEAGLE_FLAG_SCALING_DYNAMIC) {
        dScalingFactors[destScalingIndex] = dScalingFactors[srcScalingIndex];
    } else {
#ifdef FW_TINYGPU   // a launch, not a copy-engine frame between the launches (BEAST copies one buffer per node); not with AUTO,
        if (deferScaleOp(SCALE_OP_COPY, destScalingIndex, srcScalingIndex, BEAGLE_OP_NONE)) {
        }
        else if (!(kFlags & BEAGLE_FLAG_SCALING_AUTO))   // as resetScaleFactors
            kernels->CopyFactors(dScalingFactors[destScalingIndex], dScalingFactors[srcScalingIndex], kScaleBufferSize);
        else
#endif
            gpu->MemcpyDeviceToDevice(dScalingFactors[destScalingIndex], dScalingFactors[srcScalingIndex], sizeof(Real)*kScaleBufferSize);
    }
#ifdef BEAGLE_DEBUG_SYNCH
    gpu->SynchronizeHost();
#endif

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::copyScaleFactors\n");
#endif

    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::getScaleFactors(int srcScalingIndex,
                                                       double* scaleFactors) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::getScaleFactors\n");
#endif

    // TBD
    return BEAGLE_ERROR_NO_IMPLEMENTATION;

#ifdef BEAGLE_DEBUG_SYNCH
    gpu->SynchronizeHost();
#endif

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::getScaleFactors\n");
#endif

    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::calculateRootLogLikelihoods(const int* bufferIndices,
                                               const int* categoryWeightsIndices,
                                               const int* stateFrequenciesIndices,
                                               const int* cumulativeScaleIndices,
                                               int count,
                                               double* outSumLogLikelihood) {

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::calculateRootLogLikelihoods\n");
#endif

    int returnCode = BEAGLE_SUCCESS;

    if (count == 1) {
        const int rootNodeIndex = bufferIndices[0];
        const int categoryWeightsIndex = categoryWeightsIndices[0];
        const int stateFrequenciesIndex = stateFrequenciesIndices[0];


        GPUPtr dCumulativeScalingFactor;
        bool scale = 1;
        if (kFlags & BEAGLE_FLAG_SCALING_AUTO)
            dCumulativeScalingFactor = dAccumulatedScalingFactors;
        else if (kFlags & BEAGLE_FLAG_SCALING_ALWAYS)
            dCumulativeScalingFactor = dScalingFactors[bufferIndices[0] - kTipCount];
        else if (cumulativeScaleIndices[0] != BEAGLE_OP_NONE)
            dCumulativeScalingFactor = dScalingFactors[cumulativeScaleIndices[0]];
        else
            scale = 0;

#ifdef BEAGLE_DEBUG_VALUES
        Real r = 0;
        fprintf(stderr,"root partials = \n");
        gpu->PrintfDeviceVector(dPartials[rootNodeIndex], kPaddedPatternCount, r);
#endif

        if (scale) {
            kernels->IntegrateLikelihoodsDynamicScaling(dIntegrationTmp, dPartials[rootNodeIndex],
                                                        dWeights[categoryWeightsIndex],
                                                        dFrequencies[stateFrequenciesIndex],
                                                        dCumulativeScalingFactor,
                                                        kPaddedPatternCount,
                                                        kCategoryCount);
        } else {
            kernels->IntegrateLikelihoods(dIntegrationTmp, dPartials[rootNodeIndex],
                                          dWeights[categoryWeightsIndex],
                                          dFrequencies[stateFrequenciesIndex],
                                          kPaddedPatternCount, kCategoryCount);
        }

#ifdef BEAGLE_DEBUG_VALUES
        fprintf(stderr,"before SumSites1 = \n");
        gpu->PrintfDeviceVector(dIntegrationTmp, kPaddedPatternCount, r);
#endif

        kernels->SumSites1(dIntegrationTmp, dSumLogLikelihood, dPatternWeights,
                                    kPatternCount);

        if (kFlags & BEAGLE_FLAG_COMPUTATION_SYNCH) {
            gpu->MemcpyDeviceToHost(hLogLikelihoodsCache, dSumLogLikelihood, sizeof(Real) * kSumSitesBlockCount);

            *outSumLogLikelihood = 0.0;
            for (int i = 0; i < kSumSitesBlockCount; i++) {
                if (hLogLikelihoodsCache[i] != hLogLikelihoodsCache[i])
                    returnCode = BEAGLE_ERROR_FLOATING_POINT;

                *outSumLogLikelihood += hLogLikelihoodsCache[i];
            }
        }

    } else {
        // TODO: evaluate performance, maybe break up kernels below for each subsetIndex case

        if (kFlags & BEAGLE_FLAG_SCALING_ALWAYS) {
            for(int n = 0; n < count; n++) {
                int cumulativeScalingFactor = bufferIndices[n] - kTipCount;
                hPtrQueue[n] = cumulativeScalingFactor * kScaleBufferSize;
            }
            gpu->MemcpyHostToDevice(dPtrQueue, hPtrQueue, sizeof(unsigned int) * count);
        } else if (cumulativeScaleIndices[0] != BEAGLE_OP_NONE) {
            for(int n = 0; n < count; n++)
                hPtrQueue[n] = cumulativeScaleIndices[n] * kScaleBufferSize;
            gpu->MemcpyHostToDevice(dPtrQueue, hPtrQueue, sizeof(unsigned int) * count);
        }

        for (int subsetIndex = 0 ; subsetIndex < count; ++subsetIndex ) {

            const GPUPtr tmpDWeights = dWeights[categoryWeightsIndices[subsetIndex]];
            const GPUPtr tmpDFrequencies = dFrequencies[stateFrequenciesIndices[subsetIndex]];
            const int rootNodeIndex = bufferIndices[subsetIndex];

            if (cumulativeScaleIndices[0] != BEAGLE_OP_NONE || (kFlags & BEAGLE_FLAG_SCALING_ALWAYS)) {
                kernels->IntegrateLikelihoodsFixedScaleMulti(dIntegrationTmp, dPartials[rootNodeIndex], tmpDWeights,
                                                             tmpDFrequencies, scalingFactorsOrigin(), dPtrQueue, dMaxScalingFactors,
                                                             dIndexMaxScalingFactors,
                                                             kPaddedPatternCount,
                                                             kCategoryCount, count, subsetIndex);
            } else {
                if (subsetIndex == 0) {
                    kernels->IntegrateLikelihoodsMulti(dIntegrationTmp, dPartials[rootNodeIndex], tmpDWeights,
                                                       tmpDFrequencies,
                                                       kPaddedPatternCount, kCategoryCount, 0);
                } else if (subsetIndex == count - 1) {
                    kernels->IntegrateLikelihoodsMulti(dIntegrationTmp, dPartials[rootNodeIndex], tmpDWeights,
                                                       tmpDFrequencies,
                                                       kPaddedPatternCount, kCategoryCount, 1);
                } else {
                    kernels->IntegrateLikelihoodsMulti(dIntegrationTmp, dPartials[rootNodeIndex], tmpDWeights,
                                                       tmpDFrequencies,
                                                       kPaddedPatternCount, kCategoryCount, 2);
                }
            }


            kernels->SumSites1(dIntegrationTmp, dSumLogLikelihood, dPatternWeights,
                                        kPatternCount);

            if (kFlags & BEAGLE_FLAG_COMPUTATION_SYNCH) {
                gpu->MemcpyDeviceToHost(hLogLikelihoodsCache, dSumLogLikelihood, sizeof(Real) * kSumSitesBlockCount);

                *outSumLogLikelihood = 0.0;
                for (int i = 0; i < kSumSitesBlockCount; i++) {
                    if (hLogLikelihoodsCache[i] != hLogLikelihoodsCache[i])
                        returnCode = BEAGLE_ERROR_FLOATING_POINT;

                    *outSumLogLikelihood += hLogLikelihoodsCache[i];
                }
            }
        }
    }

#ifdef BEAGLE_DEBUG_VALUES
    Real r = 0;
    fprintf(stderr, "parent = \n");
    gpu->PrintfDeviceVector(dIntegrationTmp, kPatternCount, r);
#endif


#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::calculateRootLogLikelihoods\n");
#endif

    BEAGLE_GPU_RETURN_IF_LOST();
    return returnCode;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::calculateRootLogLikelihoodsByPartition(
                                                                const int* bufferIndices,
                                                                const int* categoryWeightsIndices,
                                                                const int* stateFrequenciesIndices,
                                                                const int* cumulativeScaleIndices,
                                                                const int* partitionIndices,
                                                                int partitionCount,
                                                                int count,
                                                                double* outSumLogLikelihoodByPartition,
                                                                double* outSumLogLikelihood) {

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::calculateRootLogLikelihoodsByPartition\n");
#endif

    if (count != 1 || kFlags & BEAGLE_FLAG_SCALING_AUTO || kFlags & BEAGLE_FLAG_SCALING_ALWAYS) {
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    }

    int returnCode = BEAGLE_SUCCESS;

    int gridOpIndex = 0;
    int gridSize = 0;

    bool scale = false;

    for (int p = 0; p < partitionCount; p++) {
        if (cumulativeScaleIndices[p] != BEAGLE_OP_NONE) {
            scale = true;
        }
    }

    for (int p = 0; p < partitionCount; p++) {
        int pIndex = partitionIndices[p];

        int startBlock = hIntegratePartitionsStartBlocks[pIndex];
        int endBlock = hIntegratePartitionsStartBlocks[pIndex+1];

        gridSize += endBlock - startBlock;

        const int rootNodeIndex = bufferIndices[p];
        const int categoryWeightsIndex = categoryWeightsIndices[p];
        const int stateFrequenciesIndex = stateFrequenciesIndices[p];
              int cumulativeScalingIndex = kScaleBufferCount; // default to buffer with zeroes

        if ((scale == true) && (cumulativeScaleIndices[p] != BEAGLE_OP_NONE)) {
            cumulativeScalingIndex = cumulativeScaleIndices[p];
        }

        unsigned int rNOff      = hPartialsOffsets[rootNodeIndex];
        unsigned int cWOff      = categoryWeightsIndex  * kWeightsOffset;
        unsigned int sFOff      = stateFrequenciesIndex * kFrequenciesOffset;
        unsigned int scaleOff   = cumulativeScalingIndex * kScaleBufferSize;

        for (int i=startBlock; i < endBlock; i++) {
            hPartialsPtrs[gridOpIndex++] = hIntegratePartitionOffsets[i*2];
            hPartialsPtrs[gridOpIndex++] = hIntegratePartitionOffsets[i*2+1];
            hPartialsPtrs[gridOpIndex++] = rNOff;
            hPartialsPtrs[gridOpIndex++] = cWOff;
            hPartialsPtrs[gridOpIndex++] = sFOff;
            hPartialsPtrs[gridOpIndex++] = scaleOff;

// printf("block %d, hPP = %d %d %d %d %d %d\n", i,
//        hPartialsPtrs[gridOpIndex-6],
//        hPartialsPtrs[gridOpIndex-5],
//        hPartialsPtrs[gridOpIndex-4],
//        hPartialsPtrs[gridOpIndex-3],
//        hPartialsPtrs[gridOpIndex-2],
//        hPartialsPtrs[gridOpIndex-1]);
        }

        // Real r = 0;
        // fprintf(stderr,"root partials = \n");
        // gpu->PrintfDeviceVector(dPartials[rootNodeIndex], kPaddedPatternCount, r);

    }

    size_t transferSize = sizeof(unsigned int) * gridOpIndex;
    #ifdef FW_OPENCL
    gpu->UnmapMemory(dPartialsPtrs, hPartialsPtrs);
    #else
    gpu->MemcpyHostToDevice(dPartialsPtrs, hPartialsPtrs, transferSize);
    #endif

    if (scale == true) {
        kernels->IntegrateLikelihoodsDynamicScalingPartition(dIntegrationTmp,
                                                             dPartialsOrigin,
                                                             dWeightsOrigin,
                                                             dFrequenciesOrigin,
                                                             scalingFactorsOrigin(),
                                                             dPartialsPtrs,
                                                             kPaddedPatternCount,
                                                             kCategoryCount,
                                                             gridSize);
    } else {
        kernels->IntegrateLikelihoodsPartition(dIntegrationTmp,
                                               dPartialsOrigin,
                                               dWeightsOrigin,
                                               dFrequenciesOrigin,
                                               dPartialsPtrs,
                                               kPaddedPatternCount,
                                               kCategoryCount,
                                               gridSize);

            // kernels->IntegrateLikelihoods(dIntegrationTmp, dPartials[bufferIndices[0]],
            //                               dWeights[0],
            //                               dFrequencies[0],
            //                               kPaddedPatternCount, kCategoryCount);
    }

// Real r = 0;
// fprintf(stderr,"before SumSites1 = \n");
// gpu->PrintfDeviceVector(dIntegrationTmp, kPaddedPatternCount, r);


    #ifdef FW_OPENCL
    hPartialsPtrs = (unsigned int*)gpu->MapMemory(dPartialsPtrs, kOpOffsetsSize);
    #endif

    *outSumLogLikelihood = 0.0;

    for (int p = 0; p < partitionCount; p++) {
        int pIndex = partitionIndices[p];
        int startPattern = hPatternPartitionsStartPatterns[pIndex];
        int endPattern = hPatternPartitionsStartPatterns[pIndex + 1];
        int partitionPatternCount = endPattern - startPattern;
        int partitionSumSitesBlockCount = partitionPatternCount / kSumSitesBlockSize;
        if (partitionPatternCount % kSumSitesBlockSize != 0)
            partitionSumSitesBlockCount += 1;

        kernels->SumSites1Partition(dIntegrationTmp,
                                    dSumLogLikelihood,
                                    dPatternWeights,
                                    startPattern,
                                    endPattern,
                                    partitionSumSitesBlockCount);

        gpu->MemcpyDeviceToHost(hLogLikelihoodsCache,
                                dSumLogLikelihood,
                                sizeof(Real) * partitionSumSitesBlockCount);

        outSumLogLikelihoodByPartition[p] = 0.0;
        for (int i = 0; i < partitionSumSitesBlockCount; i++) {
            if (hLogLikelihoodsCache[i] != hLogLikelihoodsCache[i])
                returnCode = BEAGLE_ERROR_FLOATING_POINT;
            outSumLogLikelihoodByPartition[p] += hLogLikelihoodsCache[i];
        }
        *outSumLogLikelihood += outSumLogLikelihoodByPartition[p];
    }

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::calculateRootLogLikelihoodsByPartition\n");
#endif

    BEAGLE_GPU_RETURN_IF_LOST();
    return returnCode;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::calculateCrossProducts(const int *postBufferIndices,
                                                              const int *preBufferIndices,
                                                              const int *categoryRatesIndices,
                                                              const int *categoryWeightsIndices,
                                                              const double *edgeLengths,
                                                              int count,
                                                              double *outSumDerivatives,
                                                              double *outSumSquaredDerivatives) {

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::calculateCrossProducts\n");
#endif

    int returnCode = calcCrossProducts(
            postBufferIndices, preBufferIndices,
            categoryRatesIndices, categoryWeightsIndices, edgeLengths, count, outSumDerivatives);

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::calculateCrossProducts\n");
#endif

    return returnCode;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::calculateEdgeLogLikelihoods(const int* parentBufferIndices,
                                               const int* childBufferIndices,
                                               const int* probabilityIndices,
                                               const int* firstDerivativeIndices,
                                               const int* secondDerivativeIndices,
                                               const int* categoryWeightsIndices,
                                               const int* stateFrequenciesIndices,
                                               const int* cumulativeScaleIndices,
                                               int count,
                                               double* outSumLogLikelihood,
                                               double* outSumFirstDerivative,
                                               double* outSumSecondDerivative) {

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::calculateEdgeLogLikelihoods\n");
#endif

    int returnCode = BEAGLE_SUCCESS;

    if (firstDerivativeIndices != NULL && !kDerivBuffersInitialised) {
        dSumFirstDeriv = gpu->AllocateMemory(kSumSitesBlockCount * sizeof(Real));
        dSumSecondDeriv = gpu->AllocateMemory(kSumSitesBlockCount * sizeof(Real));

        dFirstDerivTmp = gpu->AllocateMemory(kPartialsSize * sizeof(Real));
        dSecondDerivTmp = gpu->AllocateMemory(kPartialsSize * sizeof(Real));

        if (dOutFirstDeriv != (GPUPtr)NULL) // allocated by calculateEdgeDerivative(s)
            gpu->FreeMemory(dOutFirstDeriv);
        dOutFirstDeriv = gpu->AllocateMemory((kPaddedPatternCount + kResultPaddedPatterns) * sizeof(Real));
        dOutSecondDeriv = gpu->AllocateMemory((kPaddedPatternCount + kResultPaddedPatterns) * sizeof(Real));

        kDerivBuffersInitialised = true;
    }

    if (count == 1) {


        const int parIndex = parentBufferIndices[0];
        const int childIndex = childBufferIndices[0];
        const int probIndex = probabilityIndices[0];

        const int categoryWeightsIndex = categoryWeightsIndices[0];
        const int stateFrequenciesIndex = stateFrequenciesIndices[0];


        GPUPtr partialsParent = dPartials[parIndex];
        GPUPtr partialsChild = dPartials[childIndex];
        GPUPtr statesChild = dStates[childIndex];
        GPUPtr transMatrix = dMatrices[probIndex];


        GPUPtr dCumulativeScalingFactor;
        bool scale = 1;
        if (kFlags & BEAGLE_FLAG_SCALING_AUTO) {
            dCumulativeScalingFactor = dAccumulatedScalingFactors;
        } else if (kFlags & BEAGLE_FLAG_SCALING_ALWAYS) {
            int cumulativeScalingFactor = kInternalPartialsBufferCount;
            int child1ScalingIndex = parIndex - kTipCount;
            int child2ScalingIndex = childIndex - kTipCount;
            resetScaleFactors(cumulativeScalingFactor);
            if (child1ScalingIndex >= 0 && child2ScalingIndex >= 0) {
                int scalingIndices[2] = {child1ScalingIndex, child2ScalingIndex};
                accumulateScaleFactors(scalingIndices, 2, cumulativeScalingFactor);
            } else if (child1ScalingIndex >= 0) {
                int scalingIndices[1] = {child1ScalingIndex};
                accumulateScaleFactors(scalingIndices, 1, cumulativeScalingFactor);
            } else if (child2ScalingIndex >= 0) {
                int scalingIndices[1] = {child2ScalingIndex};
                accumulateScaleFactors(scalingIndices, 1, cumulativeScalingFactor);
            }
            dCumulativeScalingFactor = dScalingFactors[cumulativeScalingFactor];
        } else if (cumulativeScaleIndices[0] != BEAGLE_OP_NONE) {
            dCumulativeScalingFactor = dScalingFactors[cumulativeScaleIndices[0]];
        } else {
            scale = 0;
        }

        if (firstDerivativeIndices == NULL && secondDerivativeIndices == NULL) {
            if (statesChild != 0) {
                kernels->StatesPartialsEdgeLikelihoods(dPartialsTmp, partialsParent, statesChild,
                                                       transMatrix, kPaddedPatternCount,
                                                       kCategoryCount);
            } else {
                kernels->PartialsPartialsEdgeLikelihoods(dPartialsTmp, partialsParent, partialsChild,
                                                         transMatrix, kPaddedPatternCount,
                                                         kCategoryCount);
            }


            if (scale) {
                kernels->IntegrateLikelihoodsDynamicScaling(dIntegrationTmp, dPartialsTmp, dWeights[categoryWeightsIndex],
                                                            dFrequencies[stateFrequenciesIndex],
                                                            dCumulativeScalingFactor,
                                                            kPaddedPatternCount, kCategoryCount);
            } else {
                kernels->IntegrateLikelihoods(dIntegrationTmp, dPartialsTmp, dWeights[categoryWeightsIndex],
                                              dFrequencies[stateFrequenciesIndex],
                                              kPaddedPatternCount, kCategoryCount);
            }

            if (kFlags & BEAGLE_FLAG_COMPUTATION_SYNCH) {
                kernels->SumSites1(dIntegrationTmp, dSumLogLikelihood, dPatternWeights,
                                            kPatternCount);

                gpu->MemcpyDeviceToHost(hLogLikelihoodsCache, dSumLogLikelihood, sizeof(Real) * kSumSitesBlockCount);

                *outSumLogLikelihood = 0.0;
                for (int i = 0; i < kSumSitesBlockCount; i++) {
                    if (hLogLikelihoodsCache[i] != hLogLikelihoodsCache[i])
                        returnCode = BEAGLE_ERROR_FLOATING_POINT;

                    *outSumLogLikelihood += hLogLikelihoodsCache[i];
                }
            }
        } else if (secondDerivativeIndices == NULL) {
            // TODO: remove this "hack" for a proper version that only calculates firstDeriv

            const int firstDerivIndex = firstDerivativeIndices[0];
            GPUPtr firstDerivMatrix = dMatrices[firstDerivIndex];
            GPUPtr secondDerivMatrix = dMatrices[firstDerivIndex];

            if (statesChild != 0) {
                // TODO: test GPU derivative matrices for statesPartials (including extra ambiguity column)
                kernels->StatesPartialsEdgeLikelihoodsSecondDeriv(dPartialsTmp, dFirstDerivTmp, dSecondDerivTmp,
                                                                  partialsParent, statesChild,
                                                                  transMatrix, firstDerivMatrix, secondDerivMatrix,
                                                                  kPaddedPatternCount, kCategoryCount);
            } else {
                kernels->PartialsPartialsEdgeLikelihoodsSecondDeriv(dPartialsTmp, dFirstDerivTmp, dSecondDerivTmp,
                                                                    partialsParent, partialsChild,
                                                                    transMatrix, firstDerivMatrix, secondDerivMatrix,
                                                                    kPaddedPatternCount, kCategoryCount);

            }

            if (scale) {
                kernels->IntegrateLikelihoodsDynamicScalingSecondDeriv(dIntegrationTmp, dOutFirstDeriv, dOutSecondDeriv,
                                                                       dPartialsTmp, dFirstDerivTmp, dSecondDerivTmp,
                                                                       dWeights[categoryWeightsIndex],
                                                                       dFrequencies[stateFrequenciesIndex],
                                                                       dCumulativeScalingFactor,
                                                                       kPaddedPatternCount, kCategoryCount);
            } else {
                kernels->IntegrateLikelihoodsSecondDeriv(dIntegrationTmp, dOutFirstDeriv, dOutSecondDeriv,
                                                         dPartialsTmp, dFirstDerivTmp, dSecondDerivTmp,
                                                         dWeights[categoryWeightsIndex],
                                                         dFrequencies[stateFrequenciesIndex],
                                                         kPaddedPatternCount, kCategoryCount);
            }


            kernels->SumSites2(dIntegrationTmp, dSumLogLikelihood, dOutFirstDeriv, dSumFirstDeriv, dPatternWeights,
                                        kPatternCount);
            if (kFlags & BEAGLE_FLAG_COMPUTATION_SYNCH) {
                gpu->MemcpyDeviceToHost(hLogLikelihoodsCache, dSumLogLikelihood, sizeof(Real) * kSumSitesBlockCount);

                *outSumLogLikelihood = 0.0;
                for (int i = 0; i < kSumSitesBlockCount; i++) {
                    if (hLogLikelihoodsCache[i] != hLogLikelihoodsCache[i])
                        returnCode = BEAGLE_ERROR_FLOATING_POINT;

                    *outSumLogLikelihood += hLogLikelihoodsCache[i];
                }

                gpu->MemcpyDeviceToHost(hLogLikelihoodsCache, dSumFirstDeriv, sizeof(Real) * kSumSitesBlockCount);

                *outSumFirstDerivative = 0.0;
                for (int i = 0; i < kSumSitesBlockCount; i++) {
                    *outSumFirstDerivative += hLogLikelihoodsCache[i];
                }
            }
        } else {
            // TODO: improve performance of GPU implementation of derivatives for calculateEdgeLnL

            const int firstDerivIndex = firstDerivativeIndices[0];
            const int secondDerivIndex = secondDerivativeIndices[0];
            GPUPtr firstDerivMatrix = dMatrices[firstDerivIndex];
            GPUPtr secondDerivMatrix = dMatrices[secondDerivIndex];

            if (statesChild != 0) {
                // TODO: test GPU derivative matrices for statesPartials (including extra ambiguity column)
                kernels->StatesPartialsEdgeLikelihoodsSecondDeriv(dPartialsTmp, dFirstDerivTmp, dSecondDerivTmp,
                                                                  partialsParent, statesChild,
                                                                  transMatrix, firstDerivMatrix, secondDerivMatrix,
                                                                  kPaddedPatternCount, kCategoryCount);
            } else {
                kernels->PartialsPartialsEdgeLikelihoodsSecondDeriv(dPartialsTmp, dFirstDerivTmp, dSecondDerivTmp,
                                                                    partialsParent, partialsChild,
                                                                    transMatrix, firstDerivMatrix, secondDerivMatrix,
                                                                    kPaddedPatternCount, kCategoryCount);

            }

            if (scale) {
                kernels->IntegrateLikelihoodsDynamicScalingSecondDeriv(dIntegrationTmp, dOutFirstDeriv, dOutSecondDeriv,
                                                                       dPartialsTmp, dFirstDerivTmp, dSecondDerivTmp,
                                                                       dWeights[categoryWeightsIndex],
                                                                       dFrequencies[stateFrequenciesIndex],
                                                                       dCumulativeScalingFactor,
                                                                       kPaddedPatternCount, kCategoryCount);
            } else {
                kernels->IntegrateLikelihoodsSecondDeriv(dIntegrationTmp, dOutFirstDeriv, dOutSecondDeriv,
                                                         dPartialsTmp, dFirstDerivTmp, dSecondDerivTmp,
                                                         dWeights[categoryWeightsIndex],
                                                         dFrequencies[stateFrequenciesIndex],
                                                         kPaddedPatternCount, kCategoryCount);
            }

            kernels->SumSites3(dIntegrationTmp, dSumLogLikelihood, dOutFirstDeriv, dSumFirstDeriv, dOutSecondDeriv, dSumSecondDeriv, dPatternWeights,
                              kPatternCount);

            if (kFlags & BEAGLE_FLAG_COMPUTATION_SYNCH) {
                gpu->MemcpyDeviceToHost(hLogLikelihoodsCache, dSumLogLikelihood, sizeof(Real) * kSumSitesBlockCount);

                *outSumLogLikelihood = 0.0;
                for (int i = 0; i < kSumSitesBlockCount; i++) {
                    if (hLogLikelihoodsCache[i] != hLogLikelihoodsCache[i])
                        returnCode = BEAGLE_ERROR_FLOATING_POINT;

                    *outSumLogLikelihood += hLogLikelihoodsCache[i];
                }

                gpu->MemcpyDeviceToHost(hLogLikelihoodsCache, dSumFirstDeriv, sizeof(Real) * kSumSitesBlockCount);

                *outSumFirstDerivative = 0.0;
                for (int i = 0; i < kSumSitesBlockCount; i++) {
                    *outSumFirstDerivative += hLogLikelihoodsCache[i];
                }

                gpu->MemcpyDeviceToHost(hLogLikelihoodsCache, dSumSecondDeriv, sizeof(Real) * kSumSitesBlockCount);

                *outSumSecondDerivative = 0.0;
                for (int i = 0; i < kSumSitesBlockCount; i++) {
                    *outSumSecondDerivative += hLogLikelihoodsCache[i];
                }
            }
        }


    } else { //count > 1
        if (firstDerivativeIndices == NULL && secondDerivativeIndices == NULL) {

            if (kFlags & BEAGLE_FLAG_SCALING_ALWAYS) {
                fprintf(stderr,"BeagleGPUImpl::calculateEdgeLogLikelihoods not yet implemented for count > 1 and SCALING_ALWAYS\n");
            } else if (cumulativeScaleIndices[0] != BEAGLE_OP_NONE) {
                for(int n = 0; n < count; n++)
                    hPtrQueue[n] = cumulativeScaleIndices[n] * kScaleBufferSize;
                gpu->MemcpyHostToDevice(dPtrQueue, hPtrQueue, sizeof(unsigned int) * count);
            }

            for (int subsetIndex = 0 ; subsetIndex < count; ++subsetIndex ) {

                const int parIndex = parentBufferIndices[subsetIndex];
                const int childIndex = childBufferIndices[subsetIndex];
                const int probIndex = probabilityIndices[subsetIndex];

                GPUPtr partialsParent = dPartials[parIndex];
                GPUPtr partialsChild = dPartials[childIndex];
                GPUPtr statesChild = dStates[childIndex];
                GPUPtr transMatrix = dMatrices[probIndex];

                const GPUPtr tmpDWeights = dWeights[categoryWeightsIndices[subsetIndex]];
                const GPUPtr tmpDFrequencies = dFrequencies[stateFrequenciesIndices[subsetIndex]];

                if (statesChild != 0) {
                    kernels->StatesPartialsEdgeLikelihoods(dPartialsTmp, partialsParent, statesChild,
                                                           transMatrix, kPaddedPatternCount,
                                                           kCategoryCount);
                } else {
                    kernels->PartialsPartialsEdgeLikelihoods(dPartialsTmp, partialsParent, partialsChild,
                                                             transMatrix, kPaddedPatternCount,
                                                             kCategoryCount);
                }

                if (cumulativeScaleIndices[0] != BEAGLE_OP_NONE) {
                    kernels->IntegrateLikelihoodsFixedScaleMulti(dIntegrationTmp, dPartialsTmp, tmpDWeights,
                                                                 tmpDFrequencies, scalingFactorsOrigin(), dPtrQueue, dMaxScalingFactors,
                                                                 dIndexMaxScalingFactors,
                                                                 kPaddedPatternCount,
                                                                 kCategoryCount, count, subsetIndex);
                } else {
                    if (subsetIndex == 0) {
                        kernels->IntegrateLikelihoodsMulti(dIntegrationTmp, dPartialsTmp, tmpDWeights,
                                                           tmpDFrequencies,
                                                           kPaddedPatternCount, kCategoryCount, 0);
                    } else if (subsetIndex == count - 1) {
                        kernels->IntegrateLikelihoodsMulti(dIntegrationTmp, dPartialsTmp, tmpDWeights,
                                                           tmpDFrequencies,
                                                           kPaddedPatternCount, kCategoryCount, 1);
                    } else {
                        kernels->IntegrateLikelihoodsMulti(dIntegrationTmp, dPartialsTmp, tmpDWeights,
                                                           tmpDFrequencies,
                                                           kPaddedPatternCount, kCategoryCount, 2);
                    }
                }

                kernels->SumSites1(dIntegrationTmp, dSumLogLikelihood, dPatternWeights,
                                   kPatternCount);

                if (kFlags & BEAGLE_FLAG_COMPUTATION_SYNCH) {
                    gpu->MemcpyDeviceToHost(hLogLikelihoodsCache, dSumLogLikelihood, sizeof(Real) * kSumSitesBlockCount);

                    *outSumLogLikelihood = 0.0;
                    for (int i = 0; i < kSumSitesBlockCount; i++) {
                        if (hLogLikelihoodsCache[i] != hLogLikelihoodsCache[i])
                            returnCode = BEAGLE_ERROR_FLOATING_POINT;

                        *outSumLogLikelihood += hLogLikelihoodsCache[i];
                    }
                }
            }

        } else {
            fprintf(stderr,"BeagleGPUImpl::calculateEdgeLogLikelihoods not yet implemented for count > 1 and derivatives\n");
            returnCode = BEAGLE_ERROR_GENERAL;
        }
    }


#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::calculateEdgeLogLikelihoods\n");
#endif

    BEAGLE_GPU_RETURN_IF_LOST();
    return returnCode;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::calculateEdgeLogLikelihoodsByPartition(
                                                    const int* parentBufferIndices,
                                                    const int* childBufferIndices,
                                                    const int* probabilityIndices,
                                                    const int* firstDerivativeIndices,
                                                    const int* secondDerivativeIndices,
                                                    const int* categoryWeightsIndices,
                                                    const int* stateFrequenciesIndices,
                                                    const int* cumulativeScaleIndices,
                                                    const int* partitionIndices,
                                                    int partitionCount,
                                                    int count,
                                                    double* outSumLogLikelihoodByPartition,
                                                    double* outSumLogLikelihood,
                                                    double* outSumFirstDerivativeByPartition,
                                                    double* outSumFirstDerivative,
                                                    double* outSumSecondDerivativeByPartition,
                                                    double* outSumSecondDerivative) {

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::calculateEdgeLogLikelihoodsByPartition\n");
#endif

    if (firstDerivativeIndices != NULL && !kDerivBuffersInitialised) {
        dSumFirstDeriv = gpu->AllocateMemory(kSumSitesBlockCount * sizeof(Real));
        dSumSecondDeriv = gpu->AllocateMemory(kSumSitesBlockCount * sizeof(Real));

        dFirstDerivTmp = gpu->AllocateMemory(kPartialsSize * sizeof(Real));
        dSecondDerivTmp = gpu->AllocateMemory(kPartialsSize * sizeof(Real));

        if (dOutFirstDeriv != (GPUPtr)NULL) // allocated by calculateEdgeDerivative(s)
            gpu->FreeMemory(dOutFirstDeriv);
        dOutFirstDeriv = gpu->AllocateMemory((kPaddedPatternCount + kResultPaddedPatterns) * sizeof(Real));
        dOutSecondDeriv = gpu->AllocateMemory((kPaddedPatternCount + kResultPaddedPatterns) * sizeof(Real));

        kDerivBuffersInitialised = true;
    }

    if (count != 1 ||  firstDerivativeIndices != NULL ||  secondDerivativeIndices != NULL ||
        kFlags & BEAGLE_FLAG_SCALING_AUTO || kFlags & BEAGLE_FLAG_SCALING_ALWAYS) {
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    }

    int returnCode = BEAGLE_SUCCESS;

    int gridOpIndex = 0;
    int gridSize = 0;
    int statesChild = -1;

    for (int p = 0; p < partitionCount; p++) {
        int pIndex = partitionIndices[p];

        int startBlock = hPatternPartitionsStartBlocks[pIndex];
        int endBlock = hPatternPartitionsStartBlocks[pIndex+1];

        gridSize += endBlock - startBlock;

        const int parIndex              = parentBufferIndices[p];
        const int childIndex            = childBufferIndices[p];
        const int probIndex             = probabilityIndices[p];

        if (dStates[childIndex] != 0){
            if (statesChild == 0) {
                return BEAGLE_ERROR_NO_IMPLEMENTATION;
            }
            statesChild = 1;
        } else {
            if (statesChild == 1) {
                return BEAGLE_ERROR_NO_IMPLEMENTATION;
            }
            statesChild = 0;
        }

        unsigned int pBOff      = hPartialsOffsets[parIndex];
        unsigned int childOff;
        if (statesChild != 0)
            childOff            = hStatesOffsets  [childIndex];
        else
            childOff            = hPartialsOffsets[childIndex];
        unsigned int probOff    = probIndex              * kIndexOffsetMat;

        for (int i=startBlock; i < endBlock; i++) {
            hPartialsPtrs[gridOpIndex++] = hPartitionOffsets[i*2];
            hPartialsPtrs[gridOpIndex++] = hPartitionOffsets[i*2+1];
            hPartialsPtrs[gridOpIndex++] = pBOff;
            hPartialsPtrs[gridOpIndex++] = childOff;
            hPartialsPtrs[gridOpIndex++] = probOff;
        }
    }

    size_t transferSize = sizeof(unsigned int) * gridOpIndex;
    #ifdef FW_OPENCL
    gpu->UnmapMemory(dPartialsPtrs, hPartialsPtrs);
    #else
    gpu->MemcpyHostToDevice(dPartialsPtrs, hPartialsPtrs, transferSize);
    #endif

    if (statesChild != 0) {
        kernels->StatesPartialsEdgeLikelihoodsByPartition(dPartialsTmp,
                                                          dPartialsOrigin,
                                                          dStatesOrigin,
                                                          dMatricesOrigin,
                                                          dPartialsPtrs,
                                                          kPaddedPatternCount,
                                                          gridSize);
    } else {
        kernels->PartialsPartialsEdgeLikelihoodsByPartition(dPartialsTmp,
                                                            dPartialsOrigin,
                                                            dMatricesOrigin,
                                                            dPartialsPtrs,
                                                            kPaddedPatternCount,
                                                            gridSize);
    }

    #ifdef FW_OPENCL
    hPartialsPtrs = (unsigned int*)gpu->MapMemory(dPartialsPtrs, kOpOffsetsSize);
    #endif

    gridOpIndex = 0;
    gridSize = 0;

    bool scale = false;

    for (int p = 0; p < partitionCount; p++) {
        if (cumulativeScaleIndices[p] != BEAGLE_OP_NONE) {
            scale = true;
        }
    }

    for (int p = 0; p < partitionCount; p++) {
        int pIndex = partitionIndices[p];

        int startBlock = hIntegratePartitionsStartBlocks[pIndex];
        int endBlock = hIntegratePartitionsStartBlocks[pIndex+1];

        gridSize += endBlock - startBlock;

        const int categoryWeightsIndex  = categoryWeightsIndices[p];
        const int stateFrequenciesIndex = stateFrequenciesIndices[p];

        int cumulativeScalingIndex = kScaleBufferCount; // default to buffer with zeroes

        if ((scale == true) && (cumulativeScaleIndices[p] != BEAGLE_OP_NONE)) {
            cumulativeScalingIndex = cumulativeScaleIndices[p];
        }

        unsigned int cWOff      = categoryWeightsIndex   * kWeightsOffset;
        unsigned int sFOff      = stateFrequenciesIndex  * kFrequenciesOffset;
        unsigned int scaleOff   = cumulativeScalingIndex * kScaleBufferSize;

        for (int i=startBlock; i < endBlock; i++) {
            hPartialsPtrs[gridOpIndex++] = hIntegratePartitionOffsets[i*2];
            hPartialsPtrs[gridOpIndex++] = hIntegratePartitionOffsets[i*2+1];
            hPartialsPtrs[gridOpIndex++] = 0;
            hPartialsPtrs[gridOpIndex++] = cWOff;
            hPartialsPtrs[gridOpIndex++] = sFOff;
            hPartialsPtrs[gridOpIndex++] = scaleOff;
        }
    }

    transferSize = sizeof(unsigned int) * gridOpIndex;
    #ifdef FW_OPENCL
    gpu->UnmapMemory(dPartialsPtrs, hPartialsPtrs);
    #else
    gpu->MemcpyHostToDevice(dPartialsPtrs, hPartialsPtrs, transferSize);
    #endif

    if (scale == true) {
        kernels->IntegrateLikelihoodsDynamicScalingPartition(dIntegrationTmp,
                                                             dPartialsTmp,
                                                             dWeightsOrigin,
                                                             dFrequenciesOrigin,
                                                             scalingFactorsOrigin(),
                                                             dPartialsPtrs,
                                                             kPaddedPatternCount,
                                                             kCategoryCount,
                                                             gridSize);
    } else {
        kernels->IntegrateLikelihoodsPartition(dIntegrationTmp,
                                               dPartialsTmp,
                                               dWeightsOrigin,
                                               dFrequenciesOrigin,
                                               dPartialsPtrs,
                                               kPaddedPatternCount,
                                               kCategoryCount,
                                               gridSize);
    }

    #ifdef FW_OPENCL
    hPartialsPtrs = (unsigned int*)gpu->MapMemory(dPartialsPtrs, kOpOffsetsSize);
    #endif

    *outSumLogLikelihood = 0.0;

    for (int p = 0; p < partitionCount; p++) {
        int pIndex = partitionIndices[p];
        int startPattern = hPatternPartitionsStartPatterns[pIndex];
        int endPattern = hPatternPartitionsStartPatterns[pIndex + 1];
        int partitionPatternCount = endPattern - startPattern;
        int partitionSumSitesBlockCount = partitionPatternCount / kSumSitesBlockSize;
        if (partitionPatternCount % kSumSitesBlockSize != 0)
            partitionSumSitesBlockCount += 1;

        kernels->SumSites1Partition(dIntegrationTmp,
                                    dSumLogLikelihood,
                                    dPatternWeights,
                                    startPattern,
                                    endPattern,
                                    partitionSumSitesBlockCount);

        gpu->MemcpyDeviceToHost(hLogLikelihoodsCache,
                                dSumLogLikelihood,
                                sizeof(Real) * partitionSumSitesBlockCount);

        outSumLogLikelihoodByPartition[p] = 0.0;
        for (int i = 0; i < partitionSumSitesBlockCount; i++) {
            if (hLogLikelihoodsCache[i] != hLogLikelihoodsCache[i])
                returnCode = BEAGLE_ERROR_FLOATING_POINT;
            outSumLogLikelihoodByPartition[p] += hLogLikelihoodsCache[i];
        }
        *outSumLogLikelihood += outSumLogLikelihoodByPartition[p];
    }

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::calculateEdgeLogLikelihoodsByPartition\n");
#endif

    BEAGLE_GPU_RETURN_IF_LOST();
    return returnCode;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::getLogLikelihood(double* outSumLogLikelihood) {

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::getLogLikelihood\n");
#endif

    int returnCode = BEAGLE_SUCCESS;

    gpu->MemcpyDeviceToHost(hLogLikelihoodsCache, dSumLogLikelihood, sizeof(Real) * kSumSitesBlockCount);

    *outSumLogLikelihood = 0.0;
    for (int i = 0; i < kSumSitesBlockCount; i++) {
        if (hLogLikelihoodsCache[i] != hLogLikelihoodsCache[i])
            returnCode = BEAGLE_ERROR_FLOATING_POINT;

        *outSumLogLikelihood += hLogLikelihoodsCache[i];
    }

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::getLogLikelihood\n");
#endif

    BEAGLE_GPU_RETURN_IF_LOST();
    return returnCode;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::getDerivatives(double* outSumFirstDerivative,
                                                      double* outSumSecondDerivative) {

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::getDerivatives\n");
#endif

    gpu->MemcpyDeviceToHost(hLogLikelihoodsCache, dSumFirstDeriv, sizeof(Real) * kSumSitesBlockCount);

    *outSumFirstDerivative = 0.0;
    for (int i = 0; i < kSumSitesBlockCount; i++) {
        *outSumFirstDerivative += hLogLikelihoodsCache[i];
    }

    if (outSumSecondDerivative != NULL) {
        gpu->MemcpyDeviceToHost(hLogLikelihoodsCache, dSumSecondDeriv, sizeof(Real) * kSumSitesBlockCount);

        *outSumSecondDerivative = 0.0;
        for (int i = 0; i < kSumSitesBlockCount; i++) {
            *outSumSecondDerivative += hLogLikelihoodsCache[i];
        }
    }

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::getDerivatives\n");
#endif

    BEAGLE_GPU_RETURN_IF_LOST();
    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::getSiteLogLikelihoods(double* outLogLikelihoods) {

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::getSiteLogLikelihoods\n");
#endif

// TODO: copy directly to outLogLikelihoods when GPU is running in double precision
    gpu->MemcpyDeviceToHost(hLogLikelihoodsCache, dIntegrationTmp, sizeof(Real) * kPatternCount);

    if (kPatternsReordered) {
        Real* outLogLikelihoodsOriginalOrder = (Real*) malloc(sizeof(Real) * kPatternCount);

        for (int i=0; i < kPatternCount; i++) {
            outLogLikelihoodsOriginalOrder[i] = hLogLikelihoodsCache[hPatternsNewOrder[i]];
        }
        beagleMemCpy(outLogLikelihoods, outLogLikelihoodsOriginalOrder, kPatternCount);
        free(outLogLikelihoodsOriginalOrder);
    } else {
        beagleMemCpy(outLogLikelihoods, hLogLikelihoodsCache, kPatternCount);
    }

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::getSiteLogLikelihoods\n");
#endif

    BEAGLE_GPU_RETURN_IF_LOST();
    return BEAGLE_SUCCESS;
}


BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::getSiteDerivatives(double* outFirstDerivatives,
                                      double* outSecondDerivatives) {

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tEntering BeagleGPUImpl::getSiteDerivatives\n");
#endif

    gpu->MemcpyDeviceToHost(hLogLikelihoodsCache, dOutFirstDeriv, sizeof(Real) * kPatternCount);
    beagleMemCpy(outFirstDerivatives, hLogLikelihoodsCache, kPatternCount);

    if (outSecondDerivatives != NULL) {
        gpu->MemcpyDeviceToHost(hLogLikelihoodsCache, dOutSecondDeriv, sizeof(Real) * kPatternCount);
        beagleMemCpy(outSecondDerivatives, hLogLikelihoodsCache, kPatternCount);
    }

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\tLeaving  BeagleGPUImpl::getSiteDerivatives\n");
#endif

    BEAGLE_GPU_RETURN_IF_LOST();
    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::calcEdgeFirstDerivatives(const int *postBufferIndices,
                                                                const int *preBufferIndices,
                                                                const int *firstDerivativeIndices,
                                                                const int *categoryWeightsIndices,
                                                                const int *scaleIndices,
                                                                int totalCount,
                                                                double *outFirstDerivatives,
                                                                double *outSumFirstDerivatives,
                                                                double *outSumSquaredFirstDerivatives) {

    for (int i = 0; i < totalCount; ++i) { // the derivative matrices are read densely
        if (!isDenseMatrix(firstDerivativeIndices[i]))
            return BEAGLE_ERROR_OUT_OF_RANGE;
    }

    int instructionOffset = 0;
    int statesTipsCount = 0;
    std::vector<int> position(totalCount); // each edge's place in the queue, where the state tips come first

    if (kCompactBufferCount > 0) {
        for (int i = 0; i < totalCount; ++i) {

            if (postBufferIndices[i] < kCompactBufferCount) {
                position[i] = instructionOffset / 3;
                hDerivativeQueue[instructionOffset++] = hStatesOffsets[postBufferIndices[i]];
                hDerivativeQueue[instructionOffset++] = hPartialsOffsets[preBufferIndices[i]];
                hDerivativeQueue[instructionOffset++] = firstDerivativeIndices[i] * kIndexOffsetMat;
                ++statesTipsCount;
            }
        }
    }

    for (int i = 0; i < totalCount; i++) {
        if (postBufferIndices[i] >= kCompactBufferCount) {
            position[i] = instructionOffset / 3;
            hDerivativeQueue[instructionOffset++] = hPartialsOffsets[postBufferIndices[i]];
            hDerivativeQueue[instructionOffset++] = hPartialsOffsets[preBufferIndices[i]];
            hDerivativeQueue[instructionOffset++] = firstDerivativeIndices[i] * kIndexOffsetMat;
        }
    }

    gpu->MemcpyHostToDevice(dDerivativeQueue, hDerivativeQueue, sizeof(unsigned int) * 3 * totalCount);

    initDerivatives(1);

    if (statesTipsCount > 0) {
        kernels->PartialsStatesEdgeFirstDerivatives(
                dMultipleDerivatives,
                dStatesOrigin,
                dPartialsOrigin,
                dMatricesOrigin,
                dDerivativeQueue,
                dWeightsOrigin, // TODO Use categoryWeightsIndices
                0, statesTipsCount, kPaddedPatternCount, kCategoryCount, statesTipsCount == totalCount);
    }

    if (statesTipsCount < totalCount) {
        kernels->PartialsPartialsEdgeFirstDerivatives(
                dMultipleDerivatives,
                dPartialsOrigin,
                dMatricesOrigin,
                dDerivativeQueue,
                dWeightsOrigin, // TODO Use categoryWeightsIndices
                statesTipsCount, (totalCount - statesTipsCount), kPaddedPatternCount, kCategoryCount, true);
    }

    std::vector<Real> hTmp(totalCount * std::max(kPaddedPatternCount, 2)); // the sites, or both sums. TODO Use existing buffer

    if (outFirstDerivatives != NULL) {

        gpu->MemcpyDeviceToHost(hTmp.data(), dMultipleDerivatives, sizeof(Real) * kPaddedPatternCount * totalCount);

        for (int i = 0; i < totalCount; ++i) {
            beagleMemCpy(outFirstDerivatives + i * kPatternCount,
                         hTmp.data() + position[i] * kPaddedPatternCount,
                         kPatternCount);
        }
    }

    if (outSumFirstDerivatives != NULL || outSumSquaredFirstDerivatives != NULL) {

        int length = 0;
        if (outSumFirstDerivatives != NULL) {
            kernels->MultipleNodeSiteReduction(dMultipleDerivativeSum,
                                               dMultipleDerivatives,
                                               dPatternWeights,
                                               length,
                                               kPaddedPatternCount,
                                               totalCount);
            length += totalCount;
        }

        if (outSumSquaredFirstDerivatives != NULL) {
            kernels->MultipleNodeSiteSquaredReduction(dMultipleDerivativeSum,
                                                      dMultipleDerivatives,
                                                      dPatternWeights,
                                                      length,
                                                      kPaddedPatternCount,
                                                      totalCount);
            length += totalCount;
        }

        gpu->MemcpyDeviceToHost(hTmp.data(), dMultipleDerivativeSum, sizeof(Real) * length);

        length = 0;
        if (outSumFirstDerivatives != NULL) {
            for (int i = 0; i < totalCount; ++i)
                outSumFirstDerivatives[i] = (double) hTmp[position[i]];
            length += totalCount;
        }

        if (outSumSquaredFirstDerivatives != NULL) {
            for (int i = 0; i < totalCount; ++i)
                outSumSquaredFirstDerivatives[i] = (double) hTmp[length + position[i]];
        }
    }

    BEAGLE_GPU_RETURN_IF_LOST();
    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
void BeagleGPUImpl<BEAGLE_GPU_GENERIC>::initDerivatives(int replicates) {

    // Edge derivatives write kPaddedPatternCount values per edge (at most kBufferCount edges);
    // cross products write one kPaddedStateCount^2 block per replicate.
    int minSize = std::max(kPaddedStateCount * kPaddedStateCount * replicates,
                           kPaddedPatternCount * kBufferCount);

    if (kMultipleDerivativesLength < minSize) {

        if (dMultipleDerivatives != (GPUPtr)NULL) {
            gpu->FreeMemory(dMultipleDerivatives);
        }

        dMultipleDerivatives = gpu->AllocateMemory(minSize * sizeof(Real));

        if (dMultipleDerivativeSum == (GPUPtr)NULL) {
            dMultipleDerivativeSum = gpu->AllocateMemory(kBufferCount * sizeof(Real));
        }

        kMultipleDerivativesLength = minSize;
    }
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUImpl<BEAGLE_GPU_GENERIC>::calcCrossProducts(const int *postBufferIndices,
                                                         const int *preBufferIndices,
                                                         const int *categoryRateIndices,
                                                         const int *categoryWeightIndices,
                                                         const double* edgeLengths,
                                                         int totalCount,
                                                         double *outCrossProducts) {

    int instructionOffset = 0;
    int statesTipsCount = 0;
    int lengthCount = 0;

    if (kCompactBufferCount > 0) {
        for (int i = 0; i < totalCount; ++i) {
            if (postBufferIndices[i] < kCompactBufferCount) {
                hDistanceQueue[lengthCount++] = (Real) edgeLengths[i]; // in the queue's order, the state tips first
                hDerivativeQueue[instructionOffset++] = hStatesOffsets[postBufferIndices[i]];
                hDerivativeQueue[instructionOffset++] = hPartialsOffsets[preBufferIndices[i]];
                ++statesTipsCount;
            }
        }
    }

    for (int i = 0; i < totalCount; i++) {
        if (postBufferIndices[i] >= kCompactBufferCount) {
            hDistanceQueue[lengthCount++] = (Real) edgeLengths[i];
            hDerivativeQueue[instructionOffset++] = hPartialsOffsets[postBufferIndices[i]];
            hDerivativeQueue[instructionOffset++] = hPartialsOffsets[preBufferIndices[i]];
        }
    }

    gpu->MemcpyHostToDevice(dDerivativeQueue, hDerivativeQueue, sizeof(unsigned int) * 2 * totalCount);

    const double* categoryRates = hCategoryRates[0]; // TODO parameterize index
    const GPUPtr categoryWeights = dWeightsOrigin;

    for (int i = 0; i < kCategoryCount; i++) {
        hDistanceQueue[lengthCount++] = (Real) categoryRates[i];
    }

    unsigned int nodeBlocks = 16; // TODO Determine relatively good values
    unsigned int patternBlocks = 32; // TODO Determine relatively good value

    gpu->MemcpyHostToDevice(dDistanceQueue, hDistanceQueue, sizeof(Real) * lengthCount);

    const int replicates = nodeBlocks * patternBlocks;
    initDerivatives(replicates);

    bool accumulate = false;
    if (statesTipsCount > 0) {
       kernels->PartialsStatesCrossProducts(
               dMultipleDerivatives,
               dStatesOrigin,
               dPartialsOrigin,
               dDistanceQueue,
               dDerivativeQueue,
               categoryWeights, dPatternWeights,
               0, statesTipsCount, totalCount,
               kPaddedPatternCount, kCategoryCount, accumulate,
               nodeBlocks, patternBlocks, kStateCount);

        accumulate = true;
    }

    kernels->PartialsPartialsCrossProducts(
        dMultipleDerivatives,
        dPartialsOrigin,
        dDistanceQueue,
        dDerivativeQueue,
        categoryWeights, dPatternWeights,
        statesTipsCount, (totalCount - statesTipsCount), totalCount,
        kPaddedPatternCount, kCategoryCount, accumulate,
        nodeBlocks, patternBlocks
    );

    std::vector<Real> hTmp(kPaddedStateCount * kPaddedStateCount * replicates); // TODO Use existing buffer
    gpu->MemcpyDeviceToHost(hTmp.data(), dMultipleDerivatives, sizeof(Real) * kPaddedStateCount * kPaddedStateCount * replicates);

    for (int r = 1; r < replicates; r++) {
        for (int i = 0; i < kPaddedStateCount * kPaddedStateCount; i++) {
            hTmp[i] += hTmp[r * kPaddedStateCount * kPaddedStateCount + i];
        }
    }

    for (int i = 0; i < kStateCount; ++i) {
        beagleMemCpy(outCrossProducts + i * kStateCount,
                     hTmp.data() + i * kPaddedStateCount,
                     kStateCount);
    }

    BEAGLE_GPU_RETURN_IF_LOST();
    return BEAGLE_SUCCESS;
}

///////////////////////////////////////////////////////////////////////////////
// BeagleGPUImplFactory public methods

BEAGLE_GPU_TEMPLATE
BeagleImpl*  BeagleGPUImplFactory<BEAGLE_GPU_GENERIC>::createImpl(int tipCount,
                                              int partialsBufferCount,
                                              int compactBufferCount,
                                              int stateCount,
                                              int patternCount,
                                              int eigenBufferCount,
                                              int matrixBufferCount,
                                              int categoryCount,
                                              int scaleBufferCount,
                                              int resourceNumber,
                                              int pluginResourceNumber,
                                              long long preferenceFlags,
                                              long long requirementFlags,
                                              int* errorCode) {
    BeagleImpl* impl = new BeagleGPUImpl<BEAGLE_GPU_GENERIC>();
    try {
        *errorCode =
            impl->createInstance(tipCount, partialsBufferCount, compactBufferCount, stateCount,
                                 patternCount, eigenBufferCount, matrixBufferCount,
                                 categoryCount,scaleBufferCount, resourceNumber, pluginResourceNumber, preferenceFlags, requirementFlags);
        if (*errorCode == BEAGLE_SUCCESS) {
            return impl;
        }
        delete impl;
        return NULL;
    }
    catch(...)
    {
        delete impl;
        *errorCode = BEAGLE_ERROR_GENERAL;
        throw;
    }
    delete impl;
    *errorCode = BEAGLE_ERROR_GENERAL;
    return NULL;
}

#ifdef CUDA

#ifdef CUDA_TENSOR_CORES
template<>
const char* BeagleGPUImplFactory<double>::getName() {
    return "GPU-DP-TENSOR-CORES";
}

template<>
const char* BeagleGPUImplFactory<float>::getName() {
    return "GPU-SP-TENSOR-CORES";
}

#else
            template<>
            const char* BeagleGPUImplFactory<double>::getName() {
                return "GPU-DP-CUDA";
            }

            template<>
            const char* BeagleGPUImplFactory<float>::getName() {
                return "GPU-SP-CUDA";
            }

#endif
#elif defined(FW_OPENCL)
template<>
const char* BeagleGPUImplFactory<double>::getName() {
    return "DP-OpenCL";

}
template<>
const char* BeagleGPUImplFactory<float>::getName() {
    return "SP-OpenCL";
}
#elif defined(FW_TINYGPU)
template<>
const char* BeagleGPUImplFactory<double>::getName() {
    return "GPU-DP-TinyGPU";
}
template<>
const char* BeagleGPUImplFactory<float>::getName() {
    return "GPU-SP-TinyGPU";
}
#endif

template<>
void modifyFlagsForPrecision(long long *flags, double r) {
    *flags |= BEAGLE_FLAG_PRECISION_DOUBLE;
}

template<>
void modifyFlagsForPrecision(long long *flags, float r) {
    *flags |= BEAGLE_FLAG_PRECISION_SINGLE;
}

BEAGLE_GPU_TEMPLATE
const long long BeagleGPUImplFactory<BEAGLE_GPU_GENERIC>::getFlags() {
    long long flags = BEAGLE_FLAG_COMPUTATION_SYNCH | BEAGLE_FLAG_COMPUTATION_ASYNCH |
          BEAGLE_FLAG_SCALING_MANUAL | BEAGLE_FLAG_SCALING_ALWAYS | BEAGLE_FLAG_SCALING_AUTO | BEAGLE_FLAG_SCALING_DYNAMIC |
          BEAGLE_FLAG_THREADING_NONE |
          BEAGLE_FLAG_VECTOR_NONE |
          BEAGLE_FLAG_SCALERS_LOG | BEAGLE_FLAG_SCALERS_RAW |
          BEAGLE_FLAG_EIGEN_COMPLEX | BEAGLE_FLAG_EIGEN_REAL |
          BEAGLE_FLAG_INVEVEC_STANDARD | BEAGLE_FLAG_INVEVEC_TRANSPOSED |
          BEAGLE_FLAG_PREORDER_TRANSPOSE_MANUAL | BEAGLE_FLAG_PREORDER_TRANSPOSE_AUTO |
          BEAGLE_FLAG_PARALLELOPS_GRID | BEAGLE_FLAG_PARALLELOPS_STREAMS;

#ifdef CUDA
    flags |= BEAGLE_FLAG_FRAMEWORK_CUDA |
             BEAGLE_FLAG_PROCESSOR_GPU;
#ifdef CUDA_TENSOR_CORES
    flags |= BEAGLE_FLAG_VECTOR_TENSOR;
#endif
#elif defined(FW_OPENCL)
    flags |= BEAGLE_FLAG_FRAMEWORK_OPENCL |
             BEAGLE_FLAG_PROCESSOR_CPU | BEAGLE_FLAG_PROCESSOR_GPU | BEAGLE_FLAG_PROCESSOR_OTHER;
#elif defined(FW_TINYGPU)
    flags |= BEAGLE_FLAG_FRAMEWORK_TINYGPU |
             BEAGLE_FLAG_PROCESSOR_GPU;
#endif

    Real r = 0;
    modifyFlagsForPrecision(&flags, r);
    return flags;
}

BEAGLE_GPU_TEMPLATE
void BeagleGPUImpl<BEAGLE_GPU_GENERIC>::dispatchPrunePP(GPUPtr p1, GPUPtr p2, GPUPtr p3,
                                                         int c1MatIdx, int c2MatIdx,
                                                         GPUPtr scalingFactors, GPUPtr cumulativeScaling,
                                                         unsigned int startPattern, unsigned int endPattern,
                                                         int rescale, int streamIndex, int waitIndex) {
    kernels->PartialsPartialsPruningDynamicScaling(p1, p2, p3,
        dMatrices[c1MatIdx], dMatrices[c2MatIdx],
        scalingFactors, cumulativeScaling,
        startPattern, endPattern, kPaddedPatternCount, kCategoryCount,
        rescale, streamIndex, waitIndex);
}

BEAGLE_GPU_TEMPLATE
void BeagleGPUImpl<BEAGLE_GPU_GENERIC>::dispatchPruneSP(GPUPtr s1, GPUPtr p2, GPUPtr p3,
                                                         int c1MatIdx, int c2MatIdx,
                                                         GPUPtr scalingFactors, GPUPtr cumulativeScaling,
                                                         unsigned int startPattern, unsigned int endPattern,
                                                         int rescale, int streamIndex, int waitIndex) {
    kernels->StatesPartialsPruningDynamicScaling(s1, p2, p3,
        dMatrices[c1MatIdx], dMatrices[c2MatIdx],
        scalingFactors, cumulativeScaling,
        startPattern, endPattern, kPaddedPatternCount, kCategoryCount,
        rescale, streamIndex, waitIndex);
}

BEAGLE_GPU_TEMPLATE
void BeagleGPUImpl<BEAGLE_GPU_GENERIC>::dispatchPruneSS(GPUPtr s1, GPUPtr s2, GPUPtr p3,
                                                         int c1MatIdx, int c2MatIdx,
                                                         GPUPtr scalingFactors, GPUPtr cumulativeScaling,
                                                         unsigned int startPattern, unsigned int endPattern,
                                                         int rescale, int streamIndex, int waitIndex) {
    kernels->StatesStatesPruningDynamicScaling(s1, s2, p3,
        dMatrices[c1MatIdx], dMatrices[c2MatIdx],
        scalingFactors, cumulativeScaling,
        startPattern, endPattern, kPaddedPatternCount, kCategoryCount,
        rescale, streamIndex, waitIndex);
}

} // end of device namespace
} // end of gpu namespace
} // end of beagle namespace
