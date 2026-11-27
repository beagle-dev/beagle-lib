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

/* updatePartials builds the contraction schedule of its operation list (ContractionSchedule.h; cached while the list
 * repeats), encodes each step as a 16-int record of element offsets (kernels/kernelsContraction.cu) and makes one
 * launch of kernelContractPhase per phase. Composite edges live in a pool grown on demand. 4 states, no scaling or
 * manual scaling with raw scalers; any list the schedule does not take runs through the standard implementation.
 * BEAGLE_CONTRACT_MIN_CHAIN (read at creation, default 8; 0 = levels by height only). BEAGLE_CONTRACT_FUSED=1 runs the
 * whole schedule in one launch of kernelContractFused instead of one launch per phase. */
BEAGLE_GPU_TEMPLATE
class BeagleGPUContractImpl : public BeagleGPUImpl<Real> {
private:
    static const int kRecordWords = 16;   // CONTRACT_RECORD_SIZE

    GPUFunction fContract;
    int         kMinChain;

    std::vector<int>                  hKey;           // the operation list hSchedule was built for
    beagle::contraction::Schedule     hSchedule;
    bool                              kScheduleValid;

    GPUPtr      dRecords;
    size_t      kRecordCapacity;   // steps dRecords holds
    std::vector<int> hRecords;     // this call's records
    std::vector<int> hUploaded;    // the records dRecords holds (an identical table is not uploaded again)

    GPUPtr      dComposites;
    int         kCompositeSlotCapacity;

    // BEAGLE_CONTRACT_FUSED=1: the whole schedule in one launch of kernelContractFused (groups of patterns walk the
    // phases); BEAGLE_CONTRACT_FUSED_PATTERNS sets the patterns per group (default P / 64, clamped to 2..32)
    bool        kFusedPhases;
    int         kPatternsPerGroup;
    int         kGroupSize;       // BEAGLE_CONTRACT_FUSED_BLOCK: work-items per group (default 128, 32..512)
    GPUFunction fContractFused;
    GPUPtr      dPhases;
    size_t      kPhaseCapacity;
    std::vector<int> hPhasesUploaded;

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
