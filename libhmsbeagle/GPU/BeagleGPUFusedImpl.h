/*
 * @file BeagleGPUFusedImpl.h
 *
 * Copyright 2026 Phylogenetic Likelihood Working Group
 *
 * This file is part of BEAGLE.
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 *
 * @brief TEST GPU implementation whose updatePartials makes one kernel launch per call (BEAGLE_FLAG_PARALLELOPS_FUSED)
 *
 * @author Marc Suchard
 */

#ifndef __BeagleGPUFusedImpl__
#define __BeagleGPUFusedImpl__

#ifdef HAVE_CONFIG_H
#include "libhmsbeagle/config.h"
#endif

#include <algorithm>
#include <vector>

#include "libhmsbeagle/GPU/BeagleGPUImpl.h"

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

/* updatePartials encodes the operations into an op table (8 unsigned ints per operation: kind | mode << 2, 0, child 1,
 * child 2 and parent slots, child-1 matrix, child-2 matrix and scale offsets) and makes one launch of kernelUpPartialsFused
 * (kernels/kernelsFused.cu), which loops over the operations. No scaling and BEAGLE_FLAG_SCALING_MANUAL only. */
BEAGLE_GPU_TEMPLATE
class BeagleGPUFusedImpl : public BeagleGPUImpl<Real> {
private:
    static const int kOpTableWords = 8;   // unsigned ints per operation

    GPUFunction    fFused;
    /* kernelUpPartialsFusedLevels, which runs the operations of a call by level of their forest in one launch; a call takes
     * it whenever it can, and otherwise the fused kernel above.
     * BEAGLE_FUSED_LEVELS = 0 never, -1 when the list is wide or the patterns many (takesLevels), otherwise 1; unset: 1, but -1 on
     * Apple GPUs (Metal, Apple OpenCL). */
    GPUFunction    fFusedLevels;
    GPUFunction    fPreLevels;          // kernelPrePartialsFusedLevels: updatePrePartials, one launch (BEAGLE_FUSED_LEVELS = 0: off)
    /* kernelEdgeDerivativesFused: calculateEdgeDerivatives' sums over the patterns, one launch for all branches
     * (BEAGLE_FUSED_EDGES = 0: off). Above 4 states a group computes kEdgePatterns patterns at a time of kEdgesPerGroup branches. */
    GPUFunction    fEdges;
    int            kEdgeGroupSize, kEdgePatterns, kEdgesPerGroup;
    GPUPtr         dEdgeSums;           // the sums and the squared sums, kEdgeSumCapacity branches
    int            kEdgeSumCapacity;
    int            kLevelsMode;
    int            kPatternsPerGroup;   // BEAGLE_FUSED_LEVELS_PATTERNS, 0: by the pattern count
    int            kLevelGroupSize;     // BEAGLE_FUSED_LEVELS_BLOCK
    int            kPreGroupSize;       // of the pre-order kernel (the same variable), and for a wide list
    int            kPreWideGroupSize;
    bool           kReciprocal;         // scale by a corrected reciprocal, where the kernel can (BEAGLE_FUSED_RECIPROCAL = 0: divide)
    std::vector<int> hLevelReads, hLevelWrites, hLevelOf, hLevelStart, hLevelOrder, hLevelLastWrite, hLevelLastRead;   // scheduleCall's
    std::vector<char> hScaleUse;
    GPUPtr         dFusedOps;    // the op table of the current call
    int            kOpCapacity;  // records dFusedOps holds
    /* The host bytes the op tables are uploaded from. On OpenCL an event-free arena: each call encodes its table into
     * bytes no earlier call used and uploads them without waiting, so bytes are reused only after a blocking call on
     * the (single, in-order) queue has returned: at a wrap, a capacity growth and in the destructor. */
    unsigned char* hFusedOps;
    size_t         kFusedOpsBytes;
    size_t         kFusedOpsPos;

    void allocateOpTable(int capacity);
    unsigned int* reserveOpTable(int records);                 // host bytes for the call's table, in an arena (above)
    void uploadOpTable(const unsigned int* table, int records);
    int patternsPerGroup() const;                              // of the level kernels
    bool takesLevels(int operationCount, int levelCount) const;
    int scheduleCall(const int* operations, int operationCount);
    bool levelsOrderScaling(const int* operations, int operationCount);
    int launchFused(const int* operations, int operationCount, int cumulativeScalingIndex,
                    const std::vector<int>* levelStart, const std::vector<int>& order);

public:
    BeagleGPUFusedImpl();
    ~BeagleGPUFusedImpl() override;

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

    int updatePrePartials(const int* operations,
                          int operationCount,
                          int cumulativeScaleIndex,
                          BeaglePartialsType partialsType) override;

    int calculateEdgeDerivatives(const int* postBufferIndices,
                                 const int* preBufferIndices,
                                 const int* derivativeMatrixIndices,
                                 const int* categoryWeightsIndices,
                                 const int* categoryRatesIndices,
                                 const int* cumulativeScaleIndices,
                                 int count,
                                 double* outDerivatives,
                                 double* outSumDerivatives,
                                 double* outSumSquaredDerivatives) override;

    char* getInstanceName() override;
    int getInstanceDetails(BeagleInstanceDetails* returnInfo) override;
};

BEAGLE_GPU_TEMPLATE
class BeagleGPUFusedImplFactory : public BeagleImplFactory {
public:
    // fusedByDefault: the plugin's resource numbers (Apple GPUs) that get this implementation without asking for it;
    // fusedByDefaultTo32States: those (AMD GPUs) that get it so only up to 32 states
    BeagleGPUFusedImplFactory(const std::vector<int>& fusedByDefault = std::vector<int>(),
                              const std::vector<int>& fusedByDefaultTo32States = std::vector<int>()) :
        kFusedByDefault(fusedByDefault), kFusedByDefaultTo32States(fusedByDefaultTo32States) {}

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

private:
    std::vector<int> kFusedByDefault;
    std::vector<int> kFusedByDefaultTo32States;
};

} // namespace cuda/tinygpu/opencl
} // namespace gpu
} // namespace beagle

#include "libhmsbeagle/GPU/BeagleGPUFusedImpl.hpp"

#endif // __BeagleGPUFusedImpl__
