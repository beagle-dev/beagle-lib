/*
 * @file BeagleGPUContractImpl.h
 *
 * Copyright 2026 Phylogenetic Likelihood Working Group
 *
 * This file is part of BEAGLE.
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 *
 * @brief TEST GPU implementation whose updatePartials runs a tree-contraction schedule, one kernel launch per phase
 *        (BEAGLE_FLAG_PARALLELOPS_CONTRACT; PLAN-tree-contraction.md)
 *
 * @author Marc Suchard
 */

#ifndef __BeagleGPUContractImpl__
#define __BeagleGPUContractImpl__

#ifdef HAVE_CONFIG_H
#include "libhmsbeagle/config.h"
#endif

#include <string>
#include <vector>

#include "libhmsbeagle/GPU/BeagleGPUImpl.h"
#include "libhmsbeagle/ContractionSchedule.h"

namespace beagle {
namespace gpu {

#ifdef CUDA
    namespace cuda {
#elif defined(FW_TINYGPU)
    namespace tinygpu {
#else
    namespace opencl {
#endif

/* updatePartials builds the contraction schedule of its operation list (ContractionSchedule.h, which keeps it while the
 * shape of the list's forest repeats), encodes each step as a 16-int record of element offsets (kernels/kernelsContraction.cu) and makes one
 * launch of kernelContractPhase per phase. Composite edges live in a pool grown on demand. 4 states, no scaling or
 * manual scaling with raw scalers; any list the schedule does not take runs through the standard implementation.
 * BEAGLE_CONTRACT_MIN_CHAIN (read at creation, default 8; 0 = levels by height only). BEAGLE_CONTRACT_FUSED=1 runs the
 * whole schedule in one launch of kernelContractFused instead of one launch per phase. BEAGLE_CONTRACT_KERNEL (read at
 * creation; unset or "old": kernelContractPhase) runs a variant of kernels/kernelsContractionThreads.cu instead, named by its
 * suffix s<tps>c<tpc>k<cats>i<scaleIn>[w] (TinyGPU AMD's CONTRACT_ HSACOs: kernels/contract_threads_variants.txt), with
 * BEAGLE_CONTRACT_LAUNCH one|split, BEAGLE_CONTRACT_BLOCK 64|128|256 and BEAGLE_CONTRACT_NOSCALE 1|0 (below). */
BEAGLE_GPU_TEMPLATE
class BeagleGPUContractImpl : public BeagleGPUImpl<Real> {
private:
    static const int kRecordWords = 16;   // CONTRACT_RECORD_SIZE

    GPUFunction fContract;
    int         kMinChain;
    bool        kExpand;           // BEAGLE_FLAG_CONTRACT_EXPAND: fill in the nodes compression removed
    bool        kPartial;          // BEAGLE_CONTRACT_PARTIAL=1: partial rake (ContractionSchedule.h); default 0, the rake of whole nodes

    beagle::contraction::Scheduler    hScheduler;     // keeps the schedule while the dirty forest keeps its shape
    beagle::contraction::Schedule     hSchedule;

    GPUPtr      dRecords;          // the steps, after the phase table (BEAGLE_CONTRACT_FUSED=1)
    size_t      kTableCapacity;    // ints dRecords holds
    std::vector<int> hTable;       // this call's phase table, padded to a whole record, then its records

    GPUPtr      dComposites;
    int         kCompositeSlotCapacity;

    // BEAGLE_CONTRACT_FUSED=1: the whole schedule in one launch of kernelContractFused (groups of patterns walk the
    // phases); BEAGLE_CONTRACT_FUSED_PATTERNS sets the patterns per group (default P / 64, clamped to 2..32)
    bool        kFusedPhases;
    int         kPatternsPerGroup;
    int         kGroupSize;       // BEAGLE_CONTRACT_FUSED_BLOCK: work-items per group (default 128, 32..512)
    GPUFunction fContractFused;

    // BEAGLE_CONTRACT_KERNEL=<suffix>: per phase the variant's compute launch over its [COMPRESS][NODE][HALF] steps
    // (BEAGLE_CONTRACT_LAUNCH=one, the default: kernelContractSteps, or the one kind's kernel for a phase of one kind; split:
    // kernelContractCompress, then kernelContractNodes) in groups of BEAGLE_CONTRACT_BLOCK work-items (default 128; CT_CATS 2:
    // X x C, X = the block / C down to a multiple of max(tps, tpc)), on a grid of C rows for CT_CATS 1; then, if the phase writes
    // scale factors and the variant leaves them to it (CT_SCALE_IN 0, or CT_CATS 1), kernelContractRescale.
    // BEAGLE_CONTRACT_NOSCALE (default 1): a call whose every step is SCALE_NONE runs the variant's NoScale kernels.
    std::string kVariant;          // the suffix; empty: kernelContractPhase
    int         kTps, kTpc, kCats, kScaleIn;
    bool        kSplit;
    int         kBlock;
    bool        kNoScaleCalls;
    GPUFunction fSteps[2], fCompress[2], fNodes[2];   // [1]: the NoScale kernels
    GPUFunction fRescale;

public:
    BeagleGPUContractImpl();
    ~BeagleGPUContractImpl() override;

    int createInstance(int tipCount,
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
                       long long requirementFlags) override;

    int updatePartials(const int* operations,
                       int operationCount,
                       int cumulativeScalingIndex,
                       BeaglePartialsType partialsType) override;

    char* getInstanceName() override;
    int getInstanceDetails(BeagleInstanceDetails* returnInfo) override;
};

BEAGLE_GPU_TEMPLATE
class BeagleGPUContractImplFactory : public BeagleImplFactory {
public:
    virtual BeagleImpl* createImpl(int tipCount,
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
                                   int* errorCode);

    virtual const char* getName();
    virtual const long long getFlags();
};

} // namespace cuda/tinygpu/opencl
} // namespace gpu
} // namespace beagle

#include "libhmsbeagle/GPU/BeagleGPUContractImpl.hpp"

#endif // __BeagleGPUContractImpl__
