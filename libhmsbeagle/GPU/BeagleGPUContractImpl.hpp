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
#include <cstdio>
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
    : fContract(0), kMinChain(8), kExpand(false), kPartial(false), dRecords(0), kTableCapacity(0), dComposites(0), kCompositeSlotCapacity(0),
      kFusedPhases(false), kPatternsPerGroup(0), kGroupSize(128), fContractFused(0),
      kTps(1), kTpc(1), kCats(0), kScaleIn(1), kSplit(false), kBlock(128), kNoScaleCalls(true), fRescale(0) {
    for (int x = 0; x < 2; x++)
        fSteps[x] = fCompress[x] = fNodes[x] = 0;
    this->kDeviceFlags = BEAGLE_FLAG_PARALLELOPS_CONTRACT;   // TinyGPU AMD: the CONTRACT_ variant (NV ignores it)
}

BEAGLE_GPU_TEMPLATE
BeagleGPUContractImpl<BEAGLE_GPU_GENERIC>::~BeagleGPUContractImpl() {
    if (dRecords || dComposites)
        this->gpu->SynchronizeHost();   // the launches reading them have completed
    if (dRecords) this->gpu->FreeMemory(dRecords);
    if (dComposites) this->gpu->FreeMemory(dComposites);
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

    // BEAGLE_CONTRACT_KERNEL: a kernelsContractionThreads.cu variant instead of kernelContractPhase; a setting that names no
    // valid variant or launch fails the instance (a run never measures another kernel than the one it asked for)
    const char* kernel = getenv("BEAGLE_CONTRACT_KERNEL");
    if (kernel != NULL && kernel[0] != '\0' && strcmp(kernel, "old") != 0) {
        auto refuse = [&](const char* why) {
            fprintf(stderr, "BeagleGPUContractImpl: BEAGLE_CONTRACT_KERNEL=%s: %s; this instance fails\n", kernel, why);
            return BEAGLE_ERROR_GENERAL;
        };
        char canonical[64] = "";
        if (sscanf(kernel, "s%dc%dk%di%d", &kTps, &kTpc, &kCats, &kScaleIn) == 4)
            snprintf(canonical, sizeof(canonical), "s%dc%dk%di%d", kTps, kTpc, kCats, kScaleIn);
        const size_t length = strlen(canonical);
        if (length == 0 || strncmp(kernel, canonical, length) != 0 || (kernel[length] != '\0' && strcmp(kernel + length, "w") != 0))
            return refuse("not old or a variant suffix s<tps>c<tpc>k<cats>i<scaleIn>[w]");
        if ((kTps != 1 && kTps != 2 && kTps != 4) || (kTpc != 1 && kTpc != 4 && kTpc != 16) || kCats < 0 || kCats > 2 ||
            kScaleIn < 0 || kScaleIn > 1 || (kScaleIn == 1 && kCats == 1))
            return refuse("no such variant (tps 1, 2, 4; tpc 1, 4, 16; cats 0, 1, 2; scaleIn 0, 1, and not 1 with cats 1)");
        kVariant = kernel;
        const char* launch = getenv("BEAGLE_CONTRACT_LAUNCH");
        if (launch != NULL && strcmp(launch, "one") != 0 && strcmp(launch, "split") != 0)
            return refuse("BEAGLE_CONTRACT_LAUNCH is neither one nor split");
        kSplit = (launch != NULL && strcmp(launch, "split") == 0);
        const char* block = getenv("BEAGLE_CONTRACT_BLOCK");
        kBlock = (block != NULL ? atoi(block) : 128);
        if (kBlock != 64 && kBlock != 128 && kBlock != 256)   // CT_MAX_BLOCK is 256
            return refuse("BEAGLE_CONTRACT_BLOCK is not 64, 128 or 256");
        if (kCats == 2 && (kBlock < kTps * categoryCount || kBlock < kTpc * categoryCount))
            return refuse("CT_CATS 2 needs a block of at least max(tps, tpc) x the category count");
        const char* noscale = getenv("BEAGLE_CONTRACT_NOSCALE");
        if (noscale != NULL && strcmp(noscale, "0") != 0 && strcmp(noscale, "1") != 0)
            return refuse("BEAGLE_CONTRACT_NOSCALE is neither 0 nor 1");
        kNoScaleCalls = (noscale == NULL || strcmp(noscale, "1") == 0);
        const char* fusedPhases = getenv("BEAGLE_CONTRACT_FUSED");
        if (fusedPhases != NULL && atoi(fusedPhases) != 0)
            return refuse("BEAGLE_CONTRACT_FUSED=1 runs kernelContractFused only");
    }

    int rc = BeagleGPUImpl<Real>::createInstance(tipCount, partialsBufferCount, compactBufferCount,
                                                  stateCount, patternCount, eigenDecompositionCount,
                                                  matrixCount, categoryCount, scaleBufferCount,
                                                  resourceNumber, pluginResourceNumber,
                                                  preferenceFlags, requirementFlags);
    if (rc != BEAGLE_SUCCESS) return rc;
    if (this->kPaddedStateCount != 4 || (this->kFlags & BEAGLE_FLAG_SCALERS_LOG)) return BEAGLE_ERROR_NO_IMPLEMENTATION;

    const char* minChain = getenv("BEAGLE_CONTRACT_MIN_CHAIN");
    kMinChain = (minChain != NULL ? atoi(minChain) : 8);
    kExpand = ((requirementFlags | preferenceFlags) & BEAGLE_FLAG_CONTRACT_EXPAND) != 0;
    const char* partial = getenv("BEAGLE_CONTRACT_PARTIAL");
    kPartial = (partial != NULL && atoi(partial) != 0);
    if (kVariant.empty())
        fContract = this->gpu->GetFunction("kernelContractPhase");
    else {
        // only the kernels this instance launches: a name the build's kernels lack fails the instance (GetFunction)
        auto lookUp = [&](const char* name, bool noscale) {
            const std::string full = std::string(name) + (noscale ? "NoScale_" : "_") + kVariant;
            GPUFunction f = this->gpu->GetFunction(full.c_str());
            if (f == 0)
                fprintf(stderr, "BeagleGPUContractImpl: BEAGLE_CONTRACT_KERNEL=%s: %s is not in this build's kernels (TinyGPU "
                        "AMD's CONTRACT_ HSACOs hold the variants of kernels/contract_threads_variants.txt; NV only "
                        "kernelContractPhase); this instance fails\n", kVariant.c_str(), full.c_str());
            return f;
        };
        for (int x = 0; x < (kNoScaleCalls ? 2 : 1); x++) {
            fCompress[x] = lookUp("kernelContractCompress", x == 1);
            fNodes[x] = lookUp("kernelContractNodes", x == 1);
            if (fCompress[x] == 0 || fNodes[x] == 0)
                return BEAGLE_ERROR_GENERAL;
            if (!kSplit && (fSteps[x] = lookUp("kernelContractSteps", x == 1)) == 0)
                return BEAGLE_ERROR_GENERAL;
        }
        if (kScaleIn == 0 || kCats == 1)
            fRescale = this->gpu->GetFunction("kernelContractRescale");
    }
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

    if ((partialsType & BEAGLE_PARTIALS_TOP) ||
        !hScheduler.update(operations, operationCount, BEAGLE_OP_COUNT, kMinChain, hSchedule, kExpand, kPartial))   // run as given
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
    const std::vector<int>& phases = hSchedule.phaseStart;
    const size_t headWords = kFusedPhases ? (phases.size() + kRecordWords - 1) / kRecordWords * kRecordWords : 0;
    hTable.assign(headWords + stepCount * kRecordWords, 0);
    if (kFusedPhases)
        std::copy(phases.begin(), phases.end(), hTable.begin());
    auto encodeEdge = [&](const Edge& e, int* r) {
        const bool composite = (e.kind == EDGE_COMPOSITE);
        r[0] = (int) (composite ? slotElements * e.index : (e.kind == EDGE_IDENTITY ? 0 : (size_t) matrixStride * e.index));
        r[1] = composite ? 1 : (e.kind == EDGE_IDENTITY ? 2 : 0);
    };
    auto encodeInput = [&](const Input& in, int* r) {
        const bool states = (this->dStates[in.buffer] != 0);
        r[0] = (int) (states ? this->getStatesOffsetElements(in.buffer) : this->getPartialsOffsetElements(in.buffer));
        r[1] = states ? 1 : 0;
        encodeEdge(in.edge, r + 2);
    };
    for (size_t i = 0; i < stepCount; i++) {
        const Step& st = hSchedule.steps[i];
        int* r = &hTable[headWords + i * kRecordWords];
        r[0] = st.kind;
        r[1] = (int) (st.kind != STEP_COMPRESS ? this->getPartialsOffsetElements(st.dest) : slotElements * st.dest);
        r[2] = st.scaleMode;
        r[3] = (st.scaleMode != SCALE_NONE ? st.scaleIndex * (int) scaleSize : 0);
        encodeInput(st.child[0], r + 4);
        encodeInput(st.child[1], r + 8);
        if (st.kind == STEP_COMPRESS)
            encodeEdge(st.top, r + 12);
    }
    if (hTable.size() > kTableCapacity) {
        if (dRecords) {
            gpuIf->SynchronizeHost();
            gpuIf->FreeMemory(dRecords);
        }
        kTableCapacity = std::max(hTable.size(), 2 * kTableCapacity);
        dRecords = gpuIf->AllocateMemory(kTableCapacity * sizeof(int));
    }
    // one copy per call, as the fused path's: TinyGPU copies into its staging ring at the call, after the previous launch
    // (NvMemcpyHostToDevice)
    gpuIf->MemcpyHostToDevice(dRecords, hTable.data(), hTable.size() * sizeof(int));

    // never dereferenced, the partials origin stands in for a missing states or scale pool
    GPUPtr partialsOrigin = this->getPartialsOrigin();
    GPUPtr statesOrigin   = this->getStatesOrigin();
    GPUPtr scaleOrigin    = this->getScalingFactorsOriginRaw();
    if (kFusedPhases) {
        // one launch: each group of patternsPerGroup patterns walks every phase (the table's head)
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
                            dRecords + headWords * sizeof(int),
                            dRecords,
                            hSchedule.phaseCount(), patterns, categories, perGroup, kGroupSize);
    }
    const int blockSize = 64;   // CONTRACT_BLOCK_SIZE
    for (int p = 0; !kFusedPhases && kVariant.empty() && p < hSchedule.phaseCount(); p++) {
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
    if (!kVariant.empty()) {
        // each phase's kind segments [COMPRESS][NODE][HALF] (the schedule's order), and whether a COMPRESS or NODE step writes
        // its scale factors; the NoScale kernels when every step of the call is unscaled (BEAGLE_CONTRACT_NOSCALE)
        struct Segments { int first, nc, nn, nh; bool write; };
        std::vector<Segments> segments(hSchedule.phaseCount());
        bool unscaled = true;
        for (int p = 0; p < hSchedule.phaseCount(); p++) {
            Segments& g = segments[p];
            g = {phases[p], 0, 0, 0, false};
            int x = g.first;
            for (; x < phases[p + 1] && hSchedule.steps[x].kind == STEP_COMPRESS; x++) g.nc++;
            for (; x < phases[p + 1] && hSchedule.steps[x].kind == STEP_NODE; x++) g.nn++;
            for (; x < phases[p + 1] && hSchedule.steps[x].kind == STEP_HALF; x++) g.nh++;
            if (x != phases[p + 1]) {
                fprintf(stderr, "BeagleGPUContractImpl: phase %d's steps are not ordered [COMPRESS][NODE][HALF]\n", p);
                return BEAGLE_ERROR_GENERAL;
            }
            for (x = g.first; x < g.first + g.nc + g.nn; x++) {
                g.write = g.write || hSchedule.steps[x].scaleMode == SCALE_WRITE;
                unscaled = unscaled && hSchedule.steps[x].scaleMode == SCALE_NONE;
            }
        }
        const int ns = (kNoScaleCalls && unscaled) ? 1 : 0;
        const bool rescale = (ns == 0 && (kScaleIn == 0 || kCats == 1));
        const size_t B = kBlock;
        // CT_CATS 2: groups of X x C, X = B / C rounded down to a multiple of max(TPS, TPC) (createInstance refused a
        // smaller block); CT_CATS 1: groups of B on a grid of C rows (category = group id 1); CT_CATS 0: groups of B
        const size_t T = std::max(kTps, kTpc);
        const size_t X = (kCats == 2 ? B / categories / T * T : B);
        const Dim3Int group((unsigned int) X, kCats == 2 ? (unsigned int) categories : 1);
        const unsigned int gridY = (kCats == 1 ? categories : 1);
        const GPUPtr states = statesOrigin ? statesOrigin : partialsOrigin;
        const GPUPtr composites = dComposites ? dComposites : partialsOrigin;
        const GPUPtr scale = scaleOrigin ? scaleOrigin : partialsOrigin;
        for (const Segments& g : segments) {
            const int nodes = g.nn + g.nh;
            size_t compressBlocks, nodeBlocks;
            if (kCats == 2) {   // X / T (step, pattern) units per group, each over the C categories
                compressBlocks = ((size_t) g.nc * patterns + X / kTpc - 1) / (X / kTpc);
                nodeBlocks = ((size_t) nodes * patterns + X / kTps - 1) / (X / kTps);
            } else {            // T work-items per (step, pattern)
                compressBlocks = ((size_t) g.nc * patterns * kTpc + B - 1) / B;
                nodeBlocks = ((size_t) nodes * patterns * kTps + B - 1) / B;
            }
            auto launch = [&](GPUFunction f, size_t blocks) {
                gpuIf->LaunchKernel(f, group, Dim3Int((unsigned int) blocks, gridY), 6, 12,
                                    partialsOrigin, states, this->getMatricesOrigin(), composites, scale, dRecords,
                                    g.first, g.nc, nodes, (int) compressBlocks, patterns, categories);
            };
            if (!kSplit)   // the segmented kernel only for a phase with both kinds, else the one kind's kernel
                launch(!compressBlocks ? fNodes[ns] : !nodeBlocks ? fCompress[ns] : fSteps[ns],
                       compressBlocks + nodeBlocks);
            else {
                if (compressBlocks)
                    launch(fCompress[ns], compressBlocks);
                if (nodeBlocks)
                    launch(fNodes[ns], nodeBlocks);
            }
            if (rescale && g.write) {
                const size_t items = (size_t) (g.nc + g.nn) * patterns;
                gpuIf->LaunchKernel(fRescale, Dim3Int(kBlock), Dim3Int((unsigned int) ((items + B - 1) / B)), 4, 8,
                                    partialsOrigin, composites, scale, dRecords, g.first, g.nc + g.nn, patterns, categories);
            }
        }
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
        returnInfo->flags |= BEAGLE_FLAG_PARALLELOPS_CONTRACT | (kExpand ? BEAGLE_FLAG_CONTRACT_EXPAND : 0);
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
          BEAGLE_FLAG_PARALLELOPS_CONTRACT | BEAGLE_FLAG_CONTRACT_EXPAND;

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
