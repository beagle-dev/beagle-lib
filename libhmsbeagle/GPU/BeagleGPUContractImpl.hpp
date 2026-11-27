/*
 * @file BeagleGPUContractImpl.hpp
 *
 * Copyright 2026 Phylogenetic Likelihood Working Group
 *
 * This file is part of BEAGLE.
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 *
 * @brief TEST GPU tree-contraction implementation template definitions
 *
 * @author Marc Suchard
 */

#ifndef __BeagleGPUContractImpl_hpp__
#define __BeagleGPUContractImpl_hpp__

#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "libhmsbeagle/beagle.h"

namespace beagle {
namespace gpu {

#ifdef CUDA
    namespace cuda {
#elif defined(FW_TINYGPU)
    namespace tinygpu {
#else
    namespace opencl {
#endif

///////////////////////////////////////////////////////////////////////////////
// BeagleGPUContractImpl

BEAGLE_GPU_TEMPLATE
BeagleGPUContractImpl<BEAGLE_GPU_GENERIC>::BeagleGPUContractImpl()
    : fContract(0), kMinChain(8), kScheduleValid(false), dRecords(0), kRecordCapacity(0), dComposites(0),
      kCompositeSlotCapacity(0), kFusedPhases(false), kPatternsPerGroup(0), kGroupSize(128), fContractFused(0), dPhases(0),
      kPhaseCapacity(0) {
}

BEAGLE_GPU_TEMPLATE
BeagleGPUContractImpl<BEAGLE_GPU_GENERIC>::~BeagleGPUContractImpl() {
    if (dRecords || dComposites || dPhases)
        this->gpu->SynchronizeHost();   // the launches reading them have completed
    if (dRecords) this->gpu->FreeMemory(dRecords);
    if (dComposites) this->gpu->FreeMemory(dComposites);
    if (dPhases) this->gpu->FreeMemory(dPhases);
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUContractImpl<BEAGLE_GPU_GENERIC>::createInstance(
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
    // no scaling and manual scaling with raw scalers only (the kernel stores and divides by raw factors)
    const long long unsupported = BEAGLE_FLAG_SCALING_AUTO | BEAGLE_FLAG_SCALING_ALWAYS | BEAGLE_FLAG_SCALING_DYNAMIC |
                                  BEAGLE_FLAG_SCALERS_LOG | BEAGLE_FLAG_SPECTRAL_REPRESENTATION;
    if (requirementFlags & unsupported) return BEAGLE_ERROR_NO_IMPLEMENTATION;
    preferenceFlags &= ~unsupported;
    if (stateCount > 4) return BEAGLE_ERROR_NO_IMPLEMENTATION;   // kernelContractPhase is in the 4-state modules only

    int rc = BeagleGPUImpl<Real>::createInstance(tipCount, partialsBufferCount, compactBufferCount,
                                                  stateCount, patternCount, eigenDecompositionCount,
                                                  matrixCount, categoryCount, scaleBufferCount,
                                                  resourceNumber, pluginResourceNumber,
                                                  preferenceFlags, requirementFlags);
    if (rc != BEAGLE_SUCCESS) return rc;
    if (this->kPaddedStateCount != 4 || (this->kFlags & BEAGLE_FLAG_SCALERS_LOG)) return BEAGLE_ERROR_NO_IMPLEMENTATION;

    const char* minChain = getenv("BEAGLE_CONTRACT_MIN_CHAIN");
    kMinChain = (minChain != NULL ? atoi(minChain) : 8);
    fContract = this->gpu->GetFunction("kernelContractPhase");
    const char* fused = getenv("BEAGLE_CONTRACT_FUSED");
    kFusedPhases = (fused != NULL && atoi(fused) != 0);
    if (kFusedPhases) {
        fContractFused = this->gpu->GetFunction("kernelContractFused");
        const char* perGroup = getenv("BEAGLE_CONTRACT_FUSED_PATTERNS");
        kPatternsPerGroup = (perGroup != NULL ? atoi(perGroup) : 0);
        const char* block = getenv("BEAGLE_CONTRACT_FUSED_BLOCK");
        kGroupSize = (block != NULL ? atoi(block) : 128);   // the eGPU's best of 128, 256 and 512
        kGroupSize = std::min(512, std::max(32, kGroupSize / 32 * 32));
    }

    BEAGLE_GPU_RETURN_IF_LOST();
    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUContractImpl<BEAGLE_GPU_GENERIC>::updatePartials(const int* operations,
                                                               int operationCount,
                                                               int cumulativeScalingIndex,
                                                               BeaglePartialsType partialsType) {
    using namespace beagle::contraction;
    if (operationCount == 0) return BEAGLE_SUCCESS;

    const size_t keyLength = (size_t) operationCount * BEAGLE_OP_COUNT;
    if (hKey.size() != keyLength || !std::equal(hKey.begin(), hKey.end(), operations)) {
        hKey.assign(operations, operations + keyLength);
        kScheduleValid = buildSchedule(operations, operationCount, BEAGLE_OP_COUNT, kMinChain, hSchedule);
    }
    if (!kScheduleValid || (partialsType & BEAGLE_PARTIALS_TOP))   // run as given
        return BeagleGPUImpl<Real>::updatePartials(operations, operationCount, cumulativeScalingIndex, partialsType);

    GPUInterface* gpuIf = this->gpu;
    const int patterns = this->kPaddedPatternCount;
    const int categories = this->kCategoryCount;
    const size_t slotElements = (size_t) categories * patterns * 16;

    // the composite pool, grown on demand
    if (hSchedule.compositeSlots > kCompositeSlotCapacity) {
        if (dComposites) {
            gpuIf->SynchronizeHost();
            gpuIf->FreeMemory(dComposites);
        }
        kCompositeSlotCapacity = hSchedule.compositeSlots;
        dComposites = gpuIf->AllocateMemory(slotElements * kCompositeSlotCapacity * sizeof(Real));
    }

    // the records, element offsets read on every call (ensureBufferCounts and pattern resorting move the pools)
    const unsigned int matrixStride = this->getMatrixStrideElements();
    const unsigned int scaleSize    = this->getScaleBufferSizeElements();
    const size_t stepCount = hSchedule.steps.size();
    hRecords.assign(stepCount * kRecordWords, 0);
    auto encodeEdge = [&](const Edge& e, int* r) {
        const bool composite = (e.kind == EDGE_COMPOSITE);
        r[0] = (int) (composite ? slotElements * e.index : (size_t) matrixStride * e.index);
        r[1] = composite ? 1 : 0;
    };
    auto encodeInput = [&](const Input& in, int* r) {
        const bool states = (this->dStates[in.buffer] != 0);
        r[0] = (int) (states ? this->getStatesOffsetElements(in.buffer) : this->getPartialsOffsetElements(in.buffer));
        r[1] = states ? 1 : 0;
        encodeEdge(in.edge, r + 2);
    };
    for (size_t i = 0; i < stepCount; i++) {
        const Step& st = hSchedule.steps[i];
        int* r = &hRecords[i * kRecordWords];
        r[0] = st.kind;
        r[1] = (int) (st.kind == STEP_NODE ? this->getPartialsOffsetElements(st.dest) : slotElements * st.dest);
        r[2] = st.scaleMode;
        r[3] = (st.scaleMode != SCALE_NONE ? st.scaleIndex * (int) scaleSize : 0);
        encodeInput(st.child[0], r + 4);
        encodeInput(st.child[1], r + 8);
        if (st.kind == STEP_COMPRESS)
            encodeEdge(st.top, r + 12);
    }
    if (stepCount > kRecordCapacity) {
        if (dRecords) {
            gpuIf->SynchronizeHost();
            gpuIf->FreeMemory(dRecords);
        }
        kRecordCapacity = std::max(stepCount, 2 * kRecordCapacity);
        dRecords = gpuIf->AllocateMemory(kRecordCapacity * kRecordWords * sizeof(int));
        hUploaded.clear();
    }
    if (hRecords != hUploaded) {
        // TinyGPU copies into its staging ring at the call, after the previous launch (NvMemcpyHostToDevice)
        gpuIf->MemcpyHostToDevice(dRecords, hRecords.data(), hRecords.size() * sizeof(int));
        hUploaded = hRecords;
    }

    // never dereferenced, the partials origin stands in for a missing states or scale pool
    GPUPtr partialsOrigin = this->getPartialsOrigin();
    GPUPtr statesOrigin   = this->getStatesOrigin();
    GPUPtr scaleOrigin    = this->getScalingFactorsOriginRaw();
    if (kFusedPhases) {
        // the phase table, then one launch: each group of patternsPerGroup patterns walks every phase
        const std::vector<int>& phases = hSchedule.phaseStart;
        if (phases.size() > kPhaseCapacity) {
            if (dPhases) {
                gpuIf->SynchronizeHost();
                gpuIf->FreeMemory(dPhases);
            }
            kPhaseCapacity = std::max(phases.size(), 2 * kPhaseCapacity);
            dPhases = gpuIf->AllocateMemory(kPhaseCapacity * sizeof(int));
            hPhasesUploaded.clear();
        }
        if (phases != hPhasesUploaded) {
            gpuIf->MemcpyHostToDevice(dPhases, phases.data(), phases.size() * sizeof(int));
            hPhasesUploaded = phases;
        }
        int perGroup = kPatternsPerGroup;
        if (perGroup <= 0)
            perGroup = std::min(32, std::max(2, patterns / 64));
        const int groups = (patterns + perGroup - 1) / perGroup;
        gpuIf->LaunchKernel(fContractFused, Dim3Int(kGroupSize), Dim3Int(groups), 7, 12,
                            partialsOrigin,
                            statesOrigin ? statesOrigin : partialsOrigin,
                            this->getMatricesOrigin(),
                            dComposites ? dComposites : partialsOrigin,
                            scaleOrigin ? scaleOrigin : partialsOrigin,
                            dRecords,
                            dPhases,
                            hSchedule.phaseCount(), patterns, categories, perGroup, kGroupSize);
    }
    const int blockSize = 64;   // CONTRACT_BLOCK_SIZE
    for (int p = 0; !kFusedPhases && p < hSchedule.phaseCount(); p++) {
        const int first = hSchedule.phaseStart[p];
        const int count = hSchedule.phaseStart[p + 1] - first;
        const size_t items = (size_t) count * patterns;
        gpuIf->LaunchKernel(fContract, Dim3Int(blockSize), Dim3Int((int) ((items + blockSize - 1) / blockSize)), 6, 10,
                            partialsOrigin,
                            statesOrigin ? statesOrigin : partialsOrigin,
                            this->getMatricesOrigin(),
                            dComposites ? dComposites : partialsOrigin,
                            scaleOrigin ? scaleOrigin : partialsOrigin,
                            dRecords,
                            first, count, patterns, categories);
    }

    // the cumulative scale buffer, from the factors the operations wrote, in their order
    if (cumulativeScalingIndex != BEAGLE_OP_NONE) {
        std::vector<int> written;
        for (int op = 0; op < operationCount; op++)
            if (operations[op * BEAGLE_OP_COUNT + 1] >= 0)
                written.push_back(operations[op * BEAGLE_OP_COUNT + 1]);
        if (!written.empty())
            this->accumulateScaleFactors(written.data(), (int) written.size(), cumulativeScalingIndex);
    }

#ifdef BEAGLE_DEBUG_SYNCH
    gpuIf->SynchronizeHost();
#endif

    return BEAGLE_SUCCESS;
}

#ifdef FW_OPENCL
template<>
char* BeagleGPUContractImpl<double>::getInstanceName() {
    return (char*) "OpenCL-Double-Contract";
}

template<>
char* BeagleGPUContractImpl<float>::getInstanceName() {
    return (char*) "OpenCL-Single-Contract";
}
#elif defined(FW_TINYGPU)
template<>
char* BeagleGPUContractImpl<double>::getInstanceName() {
    return (char*) "TinyGPU-Double-Contract";
}

template<>
char* BeagleGPUContractImpl<float>::getInstanceName() {
    return (char*) "TinyGPU-Single-Contract";
}
#endif

BEAGLE_GPU_TEMPLATE
int BeagleGPUContractImpl<BEAGLE_GPU_GENERIC>::getInstanceDetails(BeagleInstanceDetails* returnInfo) {
    int rc = BeagleGPUImpl<Real>::getInstanceDetails(returnInfo);
    if (rc == BEAGLE_SUCCESS && returnInfo != NULL) {
        returnInfo->flags |= BEAGLE_FLAG_PARALLELOPS_CONTRACT;
        returnInfo->implName = getInstanceName();
    }
    return rc;
}

///////////////////////////////////////////////////////////////////////////////
// BeagleGPUContractImplFactory

BEAGLE_GPU_TEMPLATE
BeagleImpl* BeagleGPUContractImplFactory<BEAGLE_GPU_GENERIC>::createImpl(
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
    // only on request: otherwise this factory would outrank the standard one, and *errorCode stays as it is
    if (!((preferenceFlags | requirementFlags) & BEAGLE_FLAG_PARALLELOPS_CONTRACT)) return NULL;

    BeagleImpl* impl = new BeagleGPUContractImpl<BEAGLE_GPU_GENERIC>();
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
}

#ifdef FW_OPENCL
template<>
const char* BeagleGPUContractImplFactory<double>::getName() {
    return "GPU-DP-OpenCL-Contract";
}

template<>
const char* BeagleGPUContractImplFactory<float>::getName() {
    return "GPU-SP-OpenCL-Contract";
}
#elif defined(FW_TINYGPU)
template<>
const char* BeagleGPUContractImplFactory<double>::getName() {
    return "GPU-DP-TinyGPU-Contract";
}

template<>
const char* BeagleGPUContractImplFactory<float>::getName() {
    return "GPU-SP-TinyGPU-Contract";
}
#endif

BEAGLE_GPU_TEMPLATE
const long long BeagleGPUContractImplFactory<BEAGLE_GPU_GENERIC>::getFlags() {
    long long flags = BEAGLE_FLAG_COMPUTATION_SYNCH | BEAGLE_FLAG_COMPUTATION_ASYNCH |
          BEAGLE_FLAG_SCALING_MANUAL |
          BEAGLE_FLAG_THREADING_NONE |
          BEAGLE_FLAG_VECTOR_NONE |
          BEAGLE_FLAG_SCALERS_RAW |
          BEAGLE_FLAG_EIGEN_COMPLEX | BEAGLE_FLAG_EIGEN_REAL |
          BEAGLE_FLAG_INVEVEC_STANDARD | BEAGLE_FLAG_INVEVEC_TRANSPOSED |
          BEAGLE_FLAG_PREORDER_TRANSPOSE_MANUAL | BEAGLE_FLAG_PREORDER_TRANSPOSE_AUTO |
          BEAGLE_FLAG_PARALLELOPS_GRID | BEAGLE_FLAG_PARALLELOPS_STREAMS |
          BEAGLE_FLAG_PARALLELOPS_CONTRACT;

#ifdef CUDA
    flags |= BEAGLE_FLAG_FRAMEWORK_CUDA |
             BEAGLE_FLAG_PROCESSOR_GPU;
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

} // namespace cuda/tinygpu/opencl
} // namespace gpu
} // namespace beagle

#endif // __BeagleGPUContractImpl_hpp__
