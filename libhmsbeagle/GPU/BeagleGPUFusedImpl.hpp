/*
 * @file BeagleGPUFusedImpl.hpp
 *
 * Copyright 2026 Phylogenetic Likelihood Working Group
 *
 * This file is part of BEAGLE.
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 *
 * @brief TEST GPU fused implementation template definitions
 *
 * @author Marc Suchard
 */

#ifndef __BeagleGPUFusedImpl_hpp__
#define __BeagleGPUFusedImpl_hpp__

#include "libhmsbeagle/beagle.h"

namespace beagle {
namespace gpu {

#ifdef CUDA
    namespace cuda {
#elif defined(FW_TINYGPU)
    namespace tinygpu {
#elif defined(FW_METAL)
    namespace metal {
#else
    namespace opencl {
#endif

///////////////////////////////////////////////////////////////////////////////
// BeagleGPUFusedImpl

BEAGLE_GPU_TEMPLATE
BeagleGPUFusedImpl<BEAGLE_GPU_GENERIC>::BeagleGPUFusedImpl()
    : fFused(0), fFusedLevels(0), fPreLevels(0), fEdges(0), kEdgeGroupSize(128), kEdgePatterns(128), kEdgesPerGroup(1),
      dEdgeSums(0), kEdgeSumCapacity(0), kLevelsMode(-1), kPatternsPerGroup(0), kLevelGroupSize(128), kPreGroupSize(128),
      kPreWideGroupSize(128), kReciprocal(true), dFusedOps(0), kOpCapacity(0), hFusedOps(NULL), kFusedOpsBytes(0),
      kFusedOpsPos(0) {
    this->kDeviceFlags = BEAGLE_FLAG_PARALLELOPS_FUSED;   // TinyGPU AMD: the FUSED_ variant
}

BEAGLE_GPU_TEMPLATE
BeagleGPUFusedImpl<BEAGLE_GPU_GENERIC>::~BeagleGPUFusedImpl() {
    if (dFusedOps) {
        this->gpu->SynchronizeHost();   // the last uploads from hFusedOps have completed
        this->gpu->FreeMemory(dFusedOps);
    }
    if (hFusedOps) this->gpu->FreeHostMemory(hFusedOps);
    if (dEdgeSums) this->gpu->FreeMemory(dEdgeSums);
}

BEAGLE_GPU_TEMPLATE
void BeagleGPUFusedImpl<BEAGLE_GPU_GENERIC>::allocateOpTable(int capacity) {
    const size_t tableBytes = (size_t) capacity * kOpTableWords * sizeof(unsigned int);
    kOpCapacity = capacity;
    dFusedOps = this->gpu->AllocateMemory(tableBytes);
#ifdef FW_OPENCL
    kFusedOpsBytes = 64 * tableBytes;   // at most one wrap sync per 64 full-capacity calls
    if (kFusedOpsBytes < ((size_t) 16 << 20))
        kFusedOpsBytes = (size_t) 16 << 20;
#else
    kFusedOpsBytes = tableBytes;        // TinyGPU's and Metal's MemcpyHostToDevice have copied the table when they return
#endif
    hFusedOps = (unsigned char*) this->gpu->MallocHost(kFusedOpsBytes);
    kFusedOpsPos = 0;
}

BEAGLE_GPU_TEMPLATE
unsigned int* BeagleGPUFusedImpl<BEAGLE_GPU_GENERIC>::reserveOpTable(int records) {
    GPUInterface* gpuIf = this->gpu;
    if (records > kOpCapacity) {
        gpuIf->SynchronizeHost();   // the uploads from hFusedOps and the launches reading dFusedOps have completed
        gpuIf->FreeMemory(dFusedOps);
        gpuIf->FreeHostMemory(hFusedOps);
        allocateOpTable(records > 2 * kOpCapacity ? records : 2 * kOpCapacity);
    }
#ifdef FW_OPENCL
    if (kFusedOpsPos + (size_t) records * kOpTableWords * sizeof(unsigned int) > kFusedOpsBytes) {
        gpuIf->SynchronizeHost();   // every earlier upload from hFusedOps has completed
        kFusedOpsPos = 0;
    }
#endif
    return (unsigned int*) (hFusedOps + kFusedOpsPos);
}

BEAGLE_GPU_TEMPLATE
void BeagleGPUFusedImpl<BEAGLE_GPU_GENERIC>::uploadOpTable(const unsigned int* table, int records) {
    const size_t tableBytes = (size_t) records * kOpTableWords * sizeof(unsigned int);
#ifdef FW_OPENCL
    this->gpu->MemcpyHostToDeviceNoWait(dFusedOps, table, tableBytes);
    kFusedOpsPos += tableBytes;
#else
    // TinyGPU and Metal: copied into the staging ring at once, so the one host buffer is reused at the next call; the copy
    // runs after the previous launch and before this one (GPUInterfaceTinyGPUNV.cpp's NvMemcpyHostToDevice, Metal's blit)
    this->gpu->MemcpyHostToDevice(dFusedOps, table, tableBytes);
#endif
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUFusedImpl<BEAGLE_GPU_GENERIC>::patternsPerGroup() const {
    if (kPatternsPerGroup > 0)
        return kPatternsPerGroup;
    if (this->kPaddedStateCount == 4)
        return std::min(32, std::max(2, this->kPaddedPatternCount / 64));
    return std::min(8, std::max(1, this->kPaddedPatternCount / 24));   // the patterns of a group share its matrix reads
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUFusedImpl<BEAGLE_GPU_GENERIC>::createInstance(
        int tipCount,
        int partialsBufferCount,
        int compactBufferCount,
        int stateCount,
        int patternCount,
        int eigenDecompositionCount,
        int matrixCount,
        int categoryCount,
        int scaleBufferCount,
        int resourceNumber,
        int pluginResourceNumber,
        long long preferenceFlags,
        long long requirementFlags) {
    // no scaling and manual scaling only; the base takes AUTO, ALWAYS or DYNAMIC even when only preferred
    const long long unsupported = BEAGLE_FLAG_SCALING_AUTO | BEAGLE_FLAG_SCALING_ALWAYS | BEAGLE_FLAG_SCALING_DYNAMIC |
                             BEAGLE_FLAG_SPECTRAL_REPRESENTATION;
    if (requirementFlags & unsupported) return BEAGLE_ERROR_NO_IMPLEMENTATION;
    preferenceFlags &= ~unsupported;

    int rc = BeagleGPUImpl<Real>::createInstance(tipCount, partialsBufferCount, compactBufferCount,
                                                  stateCount, patternCount, eigenDecompositionCount,
                                                  matrixCount, categoryCount, scaleBufferCount,
                                                  resourceNumber, pluginResourceNumber,
                                                  preferenceFlags, requirementFlags);
    if (rc != BEAGLE_SUCCESS) return rc;

#ifdef FW_OPENCL
    // kernelsFused.cu is compiled out for OpenCL CPU devices (FW_OPENCL_CPU)
    if (!(this->kFlags & BEAGLE_FLAG_PROCESSOR_GPU)) return BEAGLE_ERROR_NO_IMPLEMENTATION;
#endif

    fFused = this->gpu->GetFunction("kernelUpPartialsFused");
    const char* levels = getenv("BEAGLE_FUSED_LEVELS");
    // unset: 1, but -1 on Apple GPUs, where BEAST on an M1 Max (Metal and OpenCL) took up to 25% less time with it, on 4-state
    // data with rate categories; on short paths the 4-state level kernel leaves the GPU few work-items
    const BeagleDeviceImplementationCodes device = this->gpu->GetDeviceImplementationCode(pluginResourceNumber);
    const bool appleGPU = (device == BEAGLE_METAL_DEVICE_APPLE_GPU || device == BEAGLE_OPENCL_DEVICE_APPLE_APPLE_GPU);
    kLevelsMode = (levels != NULL ? atoi(levels) : appleGPU ? -1 : 1);
    if (kLevelsMode != 0) {
        const char* reciprocal = getenv("BEAGLE_FUSED_RECIPROCAL");
        kReciprocal = (reciprocal == NULL || atoi(reciprocal) != 0);
        fFusedLevels = this->gpu->GetFunction("kernelUpPartialsFusedLevels");
        fPreLevels = this->gpu->GetFunction("kernelPrePartialsFusedLevels");
        const char* patterns = getenv("BEAGLE_FUSED_LEVELS_PATTERNS");
        kPatternsPerGroup = (patterns != NULL ? atoi(patterns) : 0);
#if defined(FW_OPENCL) || defined(FW_METAL)
        const int defaultGroup = (this->kPaddedStateCount == 4 ? 128 : 256);
#else   // above 4 states and with fewer groups than an RTX 4060 has cores for, larger groups
        const int defaultGroup = (this->kPaddedStateCount == 4 ? 128 : this->kPaddedPatternCount < 24 ? 512 : 256);
#endif
        const char* block = getenv("BEAGLE_FUSED_LEVELS_BLOCK");
        kLevelGroupSize = (block != NULL ? atoi(block) : defaultGroup);
        kLevelGroupSize = std::min(512, std::max(32, kLevelGroupSize / 32 * 32));
        // above 4 states, whole (operation, pattern) pairs of a quarter work-item per state, the pre-order kernel's at most
        // FUSED_PRE_MAX_GROUP (kernelsFused.cu) in all
        if (this->kPaddedStateCount != 4) {
            const int tiles = this->kPaddedStateCount / 4;
            kLevelGroupSize = std::max(1, kLevelGroupSize / tiles) * tiles;
            kPreGroupSize = std::min(kLevelGroupSize, 256 / tiles * tiles);
        } else {
            kPreGroupSize = kLevelGroupSize;
        }
        // at 4 states with many patterns a wide pre-order list fills larger groups (measured on the RTX 4060)
        kPreWideGroupSize = (block == NULL && this->kPaddedStateCount == 4 && this->kPaddedPatternCount >= 1000 ? 256 : kPreGroupSize);
    }

    const char* edges = getenv("BEAGLE_FUSED_EDGES");
    if (edges == NULL || atoi(edges) != 0) {
        fEdges = this->gpu->GetFunction("kernelEdgeDerivativesFused");
        if (this->kPaddedStateCount != 4) {   // a work-item per four states and pattern, at most FUSED_EDGE_MAX_GROUP (kernelsFused.cu)
            const int tiles = this->kPaddedStateCount / 4, pairs = 256 / tiles;
            kEdgePatterns  = std::min(pairs, this->kPaddedPatternCount);
            kEdgesPerGroup = pairs / kEdgePatterns;
            if (kEdgePatterns < this->kPaddedPatternCount) kEdgesPerGroup = 1;   // (the pattern sums' local memory)
            kEdgeGroupSize = kEdgesPerGroup * kEdgePatterns * tiles;
        }
    }

    int capacity = partialsBufferCount + compactBufferCount;
    if (capacity < 64) capacity = 64;
    allocateOpTable(capacity);

    BEAGLE_GPU_RETURN_IF_LOST();
    return BEAGLE_SUCCESS;
}

/* Which calls the level schedule wins: a wide list (operations per level) at any pattern count, and any list when the
 * patterns are many (from 48 states, any pattern count), measured on the RTX 4060 with recorded BEAST lists. */
BEAGLE_GPU_TEMPLATE
bool BeagleGPUFusedImpl<BEAGLE_GPU_GENERIC>::takesLevels(int operationCount, int levelCount) const {
    const double wide = (this->kPaddedStateCount == 4 ? 3.0 : 2.0);
    const int many = (this->kPaddedStateCount <= 16 ? 4000 : this->kPaddedStateCount <= 32 ? 500 : 0);
    return (double) operationCount / levelCount >= wide || this->kPaddedPatternCount >= many;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUFusedImpl<BEAGLE_GPU_GENERIC>::updatePartials(const int* operations,
                                                            int operationCount,
                                                            int cumulativeScalingIndex,
                                                            BeaglePartialsType partialsType) {
    int rc = this->checkSingleChild(operations, operationCount, BEAGLE_OP_COUNT);
    if (rc != BEAGLE_SUCCESS) return rc;
    if (operationCount == 0) return BEAGLE_SUCCESS;

    // the operations by level of their forest, when the call allows it and gains from it
    const bool levels = fFusedLevels && cumulativeScalingIndex == BEAGLE_OP_NONE && levelsOrderScaling(operations, operationCount) &&
        (takesLevels(operationCount, scheduleCall(operations, operationCount)) || kLevelsMode == 1);
    return launchFused(operations, operationCount, cumulativeScalingIndex, levels ? &hLevelStart : NULL, hLevelOrder);
}

/* One launch of a call's operations: in list order, or (levelStart, the first position in order of each level and their number
 * at the end) by level. */
BEAGLE_GPU_TEMPLATE
int BeagleGPUFusedImpl<BEAGLE_GPU_GENERIC>::launchFused(const int* operations,
                                                         int operationCount,
                                                         int cumulativeScalingIndex,
                                                         const std::vector<int>* levelStart,
                                                         const std::vector<int>& order) {
    GPUInterface* gpuIf = this->gpu;
    const bool levels = (levelStart != NULL);
    const int levelCount = levels ? (int) levelStart->size() - 1 : 0;
    // the level table's head: the first operation of each level, padded to whole records
    const int headRecords = levels ? (levelCount + 1 + kOpTableWords - 1) / kOpTableWords : 0;

    unsigned int* table = reserveOpTable(headRecords + operationCount);
    if (levels)
        for (size_t p = 0; p < (size_t) headRecords * kOpTableWords; p++)
            table[p] = p < levelStart->size() ? (unsigned int) (*levelStart)[p] : 0;

    // the offsets are read on every call: ensureBufferCounts and pattern resorting move the pools
    const unsigned int matrixStride = this->getMatrixStrideElements();
    const unsigned int scaleSize    = this->getScaleBufferSizeElements();
    bool anyWrite = false;
    auto encode = [&](const int* o, unsigned int* r) {
        const int parIndex            = o[0];
        const int writeScalingIndex   = o[1];
        const int readScalingIndex    = o[2];
        const int child1Index         = o[3];
        const int child1TransMatIndex = o[4];
        const int child2Index         = o[5];
        const int child2TransMatIndex = o[6];

        const bool states1 = (this->dStates[child1Index] != 0);
        const bool states2 = (this->dStates[child2Index] != 0);
        unsigned int kind, c1Slot, c2Slot;
        unsigned int c1MOff = child1TransMatIndex * matrixStride;
        unsigned int c2MOff = child2TransMatIndex * matrixStride;
        if (states1 && states2) {
            kind  = 3;
            c1Slot = this->getStatesSlot(child1Index);
            c2Slot = this->getStatesSlot(child2Index);
        } else if (states1) {
            kind  = 2;
            c1Slot = this->getStatesSlot(child1Index);
            c2Slot = this->getPartialsSlot(child2Index);
        } else if (states2) {   // the states child goes first, with its matrix (as upPartials)
            kind  = 2;
            c1Slot = this->getStatesSlot(child2Index);
            c2Slot = this->getPartialsSlot(child1Index);
            unsigned int tmpOff = c1MOff; c1MOff = c2MOff; c2MOff = tmpOff;
        } else {
            kind  = 1;
            c1Slot = this->getPartialsSlot(child1Index);
            c2Slot = this->getPartialsSlot(child2Index);
        }

        unsigned int mode = 0, scaleOff = 0;   // write wins over read (as upPartials)
        if (writeScalingIndex >= 0) {
            mode     = 2;
            scaleOff = writeScalingIndex * scaleSize;
            anyWrite = true;
        } else if (readScalingIndex >= 0) {
            mode     = 1;
            scaleOff = readScalingIndex * scaleSize;
        }

        r[0] = kind | (mode << 2);
        r[1] = 0;
        r[2] = c1Slot;
        r[3] = c2Slot;
        r[4] = this->getPartialsSlot(parIndex);
        r[5] = c1MOff;
        r[6] = c2MOff;
        r[7] = scaleOff;
    };
    for (int op = 0; op < operationCount; op++) {
        const int source = levels ? order[op] : op;
        encode(operations + source * BEAGLE_OP_COUNT, table + (headRecords + op) * kOpTableWords);
    }

    uploadOpTable(table, headRecords + operationCount);

    int cumulativeOffset = 0;
    int fusedFlags = 0;   // FUSED_HAS_CUMULATIVE 1, FUSED_SCALERS_LOG 2 (kernelsFused.cu)
    if (cumulativeScalingIndex != BEAGLE_OP_NONE) {
        cumulativeOffset = cumulativeScalingIndex * scaleSize;
        fusedFlags |= 1;
    }
    if (this->kFlags & BEAGLE_FLAG_SCALERS_LOG)
        fusedFlags |= 2;

    // 4 states: each work-group computes all categories of 4 * R patterns. Otherwise block (S, PBS) and one category
    // per grid row, unless some operation writes factors: then grid.y = 1 and each work-group loops over all
    // categories of its patterns
    Dim3Int block, grid;
    int layoutParam;
    if (this->kPaddedStateCount == 4) {
        const int rowsPerCategory = 16 / this->kCategoryCount;
        block = Dim3Int(16, rowsPerCategory, this->kCategoryCount);
        grid  = Dim3Int((this->kPaddedPatternCount + 4 * rowsPerCategory - 1) / (4 * rowsPerCategory), 1);
        layoutParam = rowsPerCategory;
    } else {
        const int patternBlockSize = gpuIf->kernelResource->patternBlockSize;
        const int gy = anyWrite ? 1 : this->kCategoryCount;
        block = Dim3Int(this->kPaddedStateCount, patternBlockSize);
        grid  = Dim3Int((this->kPaddedPatternCount + patternBlockSize - 1) / patternBlockSize, gy);
        layoutParam = gy;
    }
    // never dereferenced, the partials origin stands in for a missing states or scale pool
    GPUPtr partialsOrigin = this->getPartialsOrigin();
    GPUPtr statesOrigin   = this->getStatesOrigin();
    GPUPtr scaleOrigin    = this->getScalingFactorsOriginRaw();
    if (levels) {
        const int perGroup = patternsPerGroup();
        if (anyWrite)
            fusedFlags |= 4;   // FUSED_HAS_WRITES
        if (kReciprocal)
            fusedFlags |= 8;   // FUSED_RECIPROCAL
        gpuIf->LaunchKernel(fFusedLevels, Dim3Int(kLevelGroupSize),
                            Dim3Int((this->kPaddedPatternCount + perGroup - 1) / perGroup), 5, 14,
                            partialsOrigin,
                            statesOrigin ? statesOrigin : partialsOrigin,
                            this->getMatricesOrigin(),
                            scaleOrigin ? scaleOrigin : partialsOrigin,
                            dFusedOps,
                            headRecords, levelCount, this->kPaddedPatternCount, this->kCategoryCount,
                            perGroup, kLevelGroupSize, fusedFlags,
                            this->getPartialsStrideElements(), this->getStatesStrideElements());
    } else {
        gpuIf->LaunchKernel(fFused, block, grid, 5, 13,
                            partialsOrigin,
                            statesOrigin ? statesOrigin : partialsOrigin,
                            this->getMatricesOrigin(),
                            scaleOrigin ? scaleOrigin : partialsOrigin,
                            dFusedOps,
                            operationCount, this->kPaddedPatternCount, this->kCategoryCount,
                            layoutParam, cumulativeOffset, fusedFlags,
                            this->getPartialsStrideElements(), this->getStatesStrideElements());
    }

#ifdef BEAGLE_DEBUG_SYNCH
    gpuIf->SynchronizeHost();
#endif

    return BEAGLE_SUCCESS;
}

/* A call's operations by level, in hLevelOrder and hLevelStart; returns the number of levels. An operation reads its two children,
 * or (pre-order) its parent's pre-order partials and its sibling. */
BEAGLE_GPU_TEMPLATE
int BeagleGPUFusedImpl<BEAGLE_GPU_GENERIC>::scheduleCall(const int* operations, int operationCount) {
    hLevelReads.resize(2 * (size_t) operationCount);
    hLevelWrites.resize(operationCount);
    for (int op = 0; op < operationCount; op++) {
        const int* o = operations + (size_t) op * BEAGLE_OP_COUNT;
        hLevelWrites[op]        = o[0];
        hLevelReads[2 * op]     = o[3];
        hLevelReads[2 * op + 1] = o[5];
    }
    return this->scheduleLevels(operationCount, 2, hLevelReads.data(), hLevelWrites.data(), this->getBufferCount(),
                                hLevelOf, hLevelStart, hLevelOrder, hLevelLastWrite, hLevelLastRead);
}

/* scheduleCall orders partials only: whether a post-order call's scale buffers need no order, each either written by one
 * operation and read by none, or only read. */
BEAGLE_GPU_TEMPLATE
bool BeagleGPUFusedImpl<BEAGLE_GPU_GENERIC>::levelsOrderScaling(const int* operations, int operationCount) {
    hScaleUse.assign(this->getScaleBufferCount(), 0);   // 1 written, 2 read
    for (int op = 0; op < operationCount; op++) {
        const int* o = operations + (size_t) op * BEAGLE_OP_COUNT;
        const bool writes = (o[1] >= 0);   // write wins over read (as upPartials)
        const int scale = writes ? o[1] : o[2];
        if (scale < 0)
            continue;
        if (scale >= (int) hScaleUse.size() || hScaleUse[scale] == 1 || (writes && hScaleUse[scale] != 0))
            return false;
        hScaleUse[scale] = writes ? 1 : 2;
    }
    return true;
}

/* The pre-order operations by level from the root in one launch; the standard path makes one launch per operation. Above 4
 * states the kernel reads transposed matrices, the caller's or (PREORDER_TRANSPOSE_AUTO) made here first, as the standard
 * path's kernels do. */
BEAGLE_GPU_TEMPLATE
int BeagleGPUFusedImpl<BEAGLE_GPU_GENERIC>::updatePrePartials(const int* operations,
                                                               int operationCount,
                                                               int cumulativeScaleIndex,
                                                               BeaglePartialsType partialsType) {
    if (!fPreLevels || operationCount == 0)
        return BeagleGPUImpl<Real>::updatePrePartials(operations, operationCount, cumulativeScaleIndex, partialsType);
    int rc = this->checkSingleChild(operations, operationCount, BEAGLE_OP_COUNT);
    if (rc != BEAGLE_SUCCESS) return rc;

    if (partialsType == BEAGLE_PARTIALS_TOP) {   // the pruning operations, by level or in list order, with the post-order kernels
        std::vector<int> pruning;
        rc = this->topAsPruningOperations(operations, operationCount, pruning);
        if (rc != BEAGLE_SUCCESS) return rc;
        const int levelCount = scheduleCall(operations, operationCount);
        const bool levels = fFusedLevels && (kLevelsMode == 1 || takesLevels(operationCount, levelCount));
        return launchFused(pruning.data(), operationCount, BEAGLE_OP_NONE, levels ? &hLevelStart : NULL, hLevelOrder);
    }

    std::vector<int> transposedOperations;
    if (this->usesAutoTranspose()) {   // more than 4 states
        rc = this->transposeTransitionMatricesOnTheFly(operations, operationCount, transposedOperations);
        if (rc != BEAGLE_SUCCESS) return rc;
        operations = transposedOperations.data();
    }

    const int levelCount = scheduleCall(operations, operationCount);
    const int headRecords = (levelCount + 1 + kOpTableWords - 1) / kOpTableWords;
    unsigned int* table = reserveOpTable(headRecords + operationCount);
    for (size_t p = 0; p < (size_t) headRecords * kOpTableWords; p++)
        table[p] = p < hLevelStart.size() ? (unsigned int) hLevelStart[p] : 0;

    const unsigned int matrixStride = this->getMatrixStrideElements();
    for (int i = 0; i < operationCount; i++) {
        const int* o = operations + (size_t) hLevelOrder[i] * BEAGLE_OP_COUNT;
        unsigned int* r = table + (size_t) (headRecords + i) * kOpTableWords;
        const bool siblingStates = (this->dStates[o[5]] != 0);
        const bool fixedScale = (this->kFlags & BEAGLE_FLAG_PREORDER_SCALE_READ) && o[2] >= 0;
        r[0] = (siblingStates ? 2 : 1) | (fixedScale ? 1 << 2 : 0);
        r[1] = 0;
        r[2] = this->getPartialsSlot(o[3]);
        r[3] = siblingStates ? this->getStatesSlot(o[5]) : this->getPartialsSlot(o[5]);
        r[4] = this->getPartialsSlot(o[0]);
        r[5] = o[4] * matrixStride;
        r[6] = o[6] * matrixStride;
        r[7] = fixedScale ? o[2] * this->getScaleBufferSizeElements() : 0;
    }
    uploadOpTable(table, headRecords + operationCount);

    const int perGroup = patternsPerGroup();
    const int groupSize = (operationCount >= 12 * levelCount ? kPreWideGroupSize : kPreGroupSize);
    GPUPtr partialsOrigin = this->getPartialsOrigin();
    GPUPtr statesOrigin   = this->getStatesOrigin();
    GPUPtr scaleOrigin    = this->getScalingFactorsOriginRaw();
    this->gpu->LaunchKernel(fPreLevels, Dim3Int(groupSize),
                            Dim3Int((this->kPaddedPatternCount + perGroup - 1) / perGroup), 5, 13,
                            partialsOrigin,
                            statesOrigin ? statesOrigin : partialsOrigin,   // never read without state tips
                            this->getMatricesOrigin(),
                            scaleOrigin ? scaleOrigin : partialsOrigin,     // nor without scale factors
                            dFusedOps,
                            headRecords, levelCount, this->kPaddedPatternCount, this->kCategoryCount,
                            perGroup, groupSize,
                            this->getPartialsStrideElements(), this->getStatesStrideElements());

#ifdef BEAGLE_DEBUG_SYNCH
    this->gpu->SynchronizeHost();
#endif

    return BEAGLE_SUCCESS;
}

/* The sums over the patterns in one launch, a group per branch; the standard path, which the patterns' own derivatives take,
 * makes a launch for the state tips, one for the other branches and one or two reductions over all the site derivatives. */
BEAGLE_GPU_TEMPLATE
int BeagleGPUFusedImpl<BEAGLE_GPU_GENERIC>::calculateEdgeDerivatives(const int* postBufferIndices,
                                                                     const int* preBufferIndices,
                                                                     const int* derivativeMatrixIndices,
                                                                     const int* categoryWeightsIndices,
                                                                     const int* categoryRatesIndices,
                                                                     const int* cumulativeScaleIndices,
                                                                     int count,
                                                                     double* outDerivatives,
                                                                     double* outSumDerivatives,
                                                                     double* outSumSquaredDerivatives) {
    if (!fEdges || count == 0 || outDerivatives != NULL)
        return BeagleGPUImpl<Real>::calculateEdgeDerivatives(postBufferIndices, preBufferIndices, derivativeMatrixIndices,
                                                             categoryWeightsIndices, categoryRatesIndices, cumulativeScaleIndices,
                                                             count, outDerivatives, outSumDerivatives, outSumSquaredDerivatives);
    if (outSumDerivatives == NULL && outSumSquaredDerivatives == NULL)
        return BEAGLE_SUCCESS;

    GPUInterface* gpuIf = this->gpu;
    if (kEdgeSumCapacity < count) {
        if (dEdgeSums) gpuIf->FreeMemory(dEdgeSums);
        kEdgeSumCapacity = std::max(count, this->getBufferCount());
        dEdgeSums = gpuIf->AllocateMemory(2 * sizeof(Real) * (size_t) kEdgeSumCapacity);
    }

    const int edgeWords = 4;
    const int records = (count * edgeWords + kOpTableWords - 1) / kOpTableWords;
    unsigned int* table = reserveOpTable(records);
    const unsigned int matrixStride = this->getMatrixStrideElements();
    for (int i = 0; i < count; i++) {
        unsigned int* r = table + i * edgeWords;
        const int post = postBufferIndices[i];
        const bool states = (this->dStates[post] != 0);
        r[0] = states ? 2 : 1;
        r[1] = states ? this->getStatesSlot(post) : this->getPartialsSlot(post);
        r[2] = this->getPartialsSlot(preBufferIndices[i]);
        r[3] = derivativeMatrixIndices[i] * matrixStride;
    }
    uploadOpTable(table, records);

    const int squaredOffset = (outSumDerivatives != NULL ? count : 0);
    const int flags = (outSumDerivatives != NULL ? 1 : 0) | (outSumSquaredDerivatives != NULL ? 2 : 0);   // FUSED_EDGE_SUM, _SQUARED
    GPUPtr partialsOrigin = this->getPartialsOrigin();
    GPUPtr statesOrigin   = this->getStatesOrigin();
    gpuIf->LaunchKernel(fEdges, Dim3Int(kEdgeGroupSize), Dim3Int((count + kEdgesPerGroup - 1) / kEdgesPerGroup), 7, 16,
                        partialsOrigin,
                        statesOrigin ? statesOrigin : partialsOrigin,   // never read without state tips
                        this->getMatricesOrigin(), dFusedOps,
                        this->dWeightsOrigin,   // the first category weights, as the standard path
                        this->dPatternWeights, dEdgeSums,
                        this->kPaddedPatternCount, this->kCategoryCount, kEdgeGroupSize, kEdgePatterns, count, squaredOffset, flags,
                        this->getPartialsStrideElements(), this->getStatesStrideElements());

    std::vector<Real> sums(2 * (size_t) count);
    gpuIf->MemcpyDeviceToHost(sums.data(), dEdgeSums, sizeof(Real) * (squaredOffset + (outSumSquaredDerivatives != NULL ? count : 0)));
    for (int i = 0; i < count; i++) {
        if (outSumDerivatives != NULL)        outSumDerivatives[i] = (double) sums[i];
        if (outSumSquaredDerivatives != NULL) outSumSquaredDerivatives[i] = (double) sums[squaredOffset + i];
    }
    BEAGLE_GPU_RETURN_IF_LOST();
    return BEAGLE_SUCCESS;
}

#ifdef FW_OPENCL
template<>
char* BeagleGPUFusedImpl<double>::getInstanceName() {
    return (char*) "OpenCL-Double-Fused";
}

template<>
char* BeagleGPUFusedImpl<float>::getInstanceName() {
    return (char*) "OpenCL-Single-Fused";
}
#elif defined(FW_TINYGPU)
template<>
char* BeagleGPUFusedImpl<double>::getInstanceName() {
    return (char*) "TinyGPU-Double-Fused";
}

template<>
char* BeagleGPUFusedImpl<float>::getInstanceName() {
    return (char*) "TinyGPU-Single-Fused";
}
#elif defined(FW_METAL)
template<>
char* BeagleGPUFusedImpl<double>::getInstanceName() {
    return (char*) "Metal-Double-Fused"; // not offered: Apple GPUs have no FP64
}

template<>
char* BeagleGPUFusedImpl<float>::getInstanceName() {
    return (char*) "Metal-Single-Fused";
}
#endif

BEAGLE_GPU_TEMPLATE
int BeagleGPUFusedImpl<BEAGLE_GPU_GENERIC>::getInstanceDetails(BeagleInstanceDetails* returnInfo) {
    int rc = BeagleGPUImpl<Real>::getInstanceDetails(returnInfo);
    if (rc == BEAGLE_SUCCESS && returnInfo != NULL) {
        returnInfo->flags |= BEAGLE_FLAG_PARALLELOPS_FUSED;
        returnInfo->implName = getInstanceName();
    }
    return rc;
}

///////////////////////////////////////////////////////////////////////////////
// BeagleGPUFusedImplFactory

BEAGLE_GPU_TEMPLATE
BeagleImpl* BeagleGPUFusedImplFactory<BEAGLE_GPU_GENERIC>::createImpl(
        int tipCount,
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
    // only on request, or by default on Apple GPUs, where it was the faster implementation on every BEAST workload above
    // 4 states and as fast or faster at 4 (M1 Max, Metal and OpenCL), and by default on AMD GPUs up to 32 states, where
    // whole evaluations took 0.50-0.86 of the standard time at 4 and 20 states and 1.4-1.7 times it at 61 (fusedbench,
    // OpenCL on an MI50): otherwise this factory would outrank the standard one, and *errorCode stays as it is. A scaling
    // mode only the standard factory offers still goes to it, and BEAGLE_FUSED_DEFAULT=0 leaves these GPUs the standard
    // implementation unless the fused one is asked for.
    const long long asked = preferenceFlags | requirementFlags;
    const char* fusedDefault = getenv("BEAGLE_FUSED_DEFAULT");
    auto listed = [pluginResourceNumber](const std::vector<int>& v) {
        return std::find(v.begin(), v.end(), pluginResourceNumber) != v.end();
    };
    const bool byDefault = !(fusedDefault != NULL && atoi(fusedDefault) == 0) &&
                           (listed(kFusedByDefault) || (stateCount <= 32 && listed(kFusedByDefaultTo32States))) &&
                           !(asked & (BEAGLE_FLAG_SCALING_ALWAYS | BEAGLE_FLAG_SCALING_AUTO | BEAGLE_FLAG_SCALING_DYNAMIC));
    if (!(asked & BEAGLE_FLAG_PARALLELOPS_FUSED) && !byDefault) return NULL;

    BeagleImpl* impl = new BeagleGPUFusedImpl<BEAGLE_GPU_GENERIC>();
    try {
        *errorCode = impl->createInstance(tipCount, partialsBufferCount, compactBufferCount,
                                          stateCount, patternCount, eigenBufferCount,
                                          matrixBufferCount, categoryCount, scaleBufferCount,
                                          resourceNumber, pluginResourceNumber,
                                          preferenceFlags, requirementFlags);
        if (*errorCode == BEAGLE_SUCCESS) {
            return impl;
        }
        delete impl;
        return NULL;
    }
    catch (...) {
        delete impl;
        *errorCode = BEAGLE_ERROR_GENERAL;
        throw;
    }
    delete impl;
    *errorCode = BEAGLE_ERROR_GENERAL;
    return NULL;
}

#ifdef FW_OPENCL
template<>
const char* BeagleGPUFusedImplFactory<double>::getName() {
    return "GPU-DP-OpenCL-Fused";
}

template<>
const char* BeagleGPUFusedImplFactory<float>::getName() {
    return "GPU-SP-OpenCL-Fused";
}
#elif defined(FW_TINYGPU)
template<>
const char* BeagleGPUFusedImplFactory<double>::getName() {
    return "GPU-DP-TinyGPU-Fused";
}

template<>
const char* BeagleGPUFusedImplFactory<float>::getName() {
    return "GPU-SP-TinyGPU-Fused";
}
#elif defined(FW_METAL)
template<>
const char* BeagleGPUFusedImplFactory<double>::getName() {
    return "DP-Metal-Fused";
}

template<>
const char* BeagleGPUFusedImplFactory<float>::getName() {
    return "SP-Metal-Fused";
}
#endif

BEAGLE_GPU_TEMPLATE
const long long BeagleGPUFusedImplFactory<BEAGLE_GPU_GENERIC>::getFlags() {
    long long flags = BEAGLE_FLAG_COMPUTATION_SYNCH | BEAGLE_FLAG_COMPUTATION_ASYNCH |
          BEAGLE_FLAG_SCALING_MANUAL |
          BEAGLE_FLAG_THREADING_NONE |
          BEAGLE_FLAG_VECTOR_NONE |
          BEAGLE_FLAG_SCALERS_LOG | BEAGLE_FLAG_SCALERS_RAW |
          BEAGLE_FLAG_EIGEN_COMPLEX | BEAGLE_FLAG_EIGEN_REAL |
          BEAGLE_FLAG_INVEVEC_STANDARD | BEAGLE_FLAG_INVEVEC_TRANSPOSED |
          BEAGLE_FLAG_PREORDER_TRANSPOSE_MANUAL | BEAGLE_FLAG_PREORDER_TRANSPOSE_AUTO |
          BEAGLE_FLAG_PARALLELOPS_GRID | BEAGLE_FLAG_PARALLELOPS_STREAMS |
          BEAGLE_FLAG_PARALLELOPS_FUSED;

#ifdef CUDA
    flags |= BEAGLE_FLAG_FRAMEWORK_CUDA |
             BEAGLE_FLAG_PROCESSOR_GPU;
#elif defined(FW_OPENCL)
    flags |= BEAGLE_FLAG_FRAMEWORK_OPENCL |
             BEAGLE_FLAG_PROCESSOR_CPU | BEAGLE_FLAG_PROCESSOR_GPU | BEAGLE_FLAG_PROCESSOR_OTHER;
#elif defined(FW_TINYGPU)
    flags |= BEAGLE_FLAG_FRAMEWORK_TINYGPU |
             BEAGLE_FLAG_PROCESSOR_GPU;
#elif defined(FW_METAL)
    flags |= BEAGLE_FLAG_FRAMEWORK_METAL |
             BEAGLE_FLAG_PROCESSOR_GPU;
#endif

    Real r = 0;
    modifyFlagsForPrecision(&flags, r);
    return flags;
}

} // namespace cuda/tinygpu/opencl
} // namespace gpu
} // namespace beagle

#endif // __BeagleGPUFusedImpl_hpp__
