#ifndef __BeagleGPUHierarchicalImpl_hpp__
#define __BeagleGPUHierarchicalImpl_hpp__

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>

namespace beagle {
namespace gpu {
namespace cuda {

BEAGLE_GPU_TEMPLATE
BeagleGPUHierarchicalImpl<BEAGLE_GPU_GENERIC>::BeagleGPUHierarchicalImpl() :
        kModelCount(0), kScalarPatternCount(0), kLeafCount(0), kTreeLength(0), kSlotLength(0), kSlotCapacity(0),
        kTreeCapacity(0), kOperationCapacity(0), kBranchCapacity(0), kBranchValueCapacity(0),
        kRootCapacity(0), kScratchBlocks(0),
        kDeviceBranches(false), kUploadPending(false), dSlots((GPUPtr) 0), dTrees((GPUPtr) 0), dModelFrequencies((GPUPtr) 0), dOperations((GPUPtr) 0), dBranchValues((GPUPtr) 0),
        dBranchSlots((GPUPtr) 0), dScratch((GPUPtr) 0), dRoots((GPUPtr) 0), dRootSums((GPUPtr) 0), fPartials(0),
        fPartialsMixedTrees(0), fRescale(0), fBranches(0), fRoot(0) {}

BEAGLE_GPU_TEMPLATE
BeagleGPUHierarchicalImpl<BEAGLE_GPU_GENERIC>::~BeagleGPUHierarchicalImpl() {
    for (GPUPtr buffer : { dSlots, dTrees, dModelFrequencies, dOperations, dBranchValues, dBranchSlots,
                           dScratch, dRoots, dRootSums })
        if (buffer)
            this->gpu->FreeMemory(buffer);
}

static size_t freeDeviceMemory(int pluginResourceNumber) {
    int deviceCount = 0;
    if (cuInit(0) != CUDA_SUCCESS || cuDeviceGetCount(&deviceCount) != CUDA_SUCCESS)
        return 0;
    CUdevice device;
    int usable = -1;
    for (int i = 0; i < deviceCount && usable < pluginResourceNumber; i++) {
        int major = 0, minor = 0;
        if (cuDeviceGet(&device, i) != CUDA_SUCCESS ||
            cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device) != CUDA_SUCCESS ||
            cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device) != CUDA_SUCCESS)
            return 0;
        if (major >= 3 && minor != 9999)
            usable++;
    }
    CUcontext context, previous;
    size_t available = 0, total = 0;
    if (usable != pluginResourceNumber || cuDevicePrimaryCtxRetain(&context, device) != CUDA_SUCCESS)
        return 0;
    if (cuCtxPushCurrent(context) == CUDA_SUCCESS) {
        if (cuMemGetInfo(&available, &total) != CUDA_SUCCESS)
            available = 0;
        cuCtxPopCurrent(&previous);
    }
    cuDevicePrimaryCtxRelease(device);
    return available;
}

static bool branchesOnDevice() {
    const char* env = getenv("BEAGLE_HRATE_DEVICE_BRANCHES");
    return !env || atoi(env) != 0;
}

static bool mergingDemanded(long long requirementFlags) {
    if (const char* env = getenv("BEAGLE_HRATE_AGGREGATE")) {
        if (std::strcmp(env, "0") == 0)
            return false;
        if (std::strcmp(env, "1") == 0)
            return true;
    }
    return (requirementFlags & BEAGLE_FLAG_HIERARCHICAL_AGGREGATE_ON) != 0;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUHierarchicalImpl<BEAGLE_GPU_GENERIC>::createInstance(
        int tipCount, int partialsBufferCount, int compactBufferCount, int stateCount, int patternCount,
        int eigenDecompositionCount, int matrixCount, int categoryCount, int scaleBufferCount, int resourceNumber,
        int pluginResourceNumber, long long preferenceFlags, long long requirementFlags) {
    const long long flags = preferenceFlags | requirementFlags;
    if ((flags & BEAGLE_FLAG_HIERARCHICAL_AGGREGATE_ON) && (flags & BEAGLE_FLAG_HIERARCHICAL_AGGREGATE_OFF))
        return BEAGLE_ERROR_OUT_OF_RANGE;
    if ((flags & (BEAGLE_FLAG_SCALING_AUTO | BEAGLE_FLAG_SCALING_DYNAMIC | BEAGLE_FLAG_SCALING_ALWAYS)) ||
        mergingDemanded(requirementFlags))
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    if (sizeof(Real) == sizeof(float) && !(flags & BEAGLE_FLAG_PRECISION_SINGLE))
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    if (matrixCount < 1)
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    if (stateCount < 2)
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    if (stateCount <= 4)
        preferenceFlags = (preferenceFlags & ~BEAGLE_FLAG_PARALLELOPS_GRID) | BEAGLE_FLAG_PARALLELOPS_STREAMS;

    const int buckets[] = { 4, 16, 32, 48, 64, 80, 128, 192, 256, 384 };
    const size_t padded = stateCount > HIERARCHICAL_LARGEST_SHARED ? ((size_t) stateCount + 15) / 16 * 16 :
                          *std::lower_bound(buckets, buckets + 10, stateCount);
    const bool shared = padded <= HIERARCHICAL_LARGEST_SHARED;
    const int tipPartials = tipCount - compactBufferCount;
    const size_t partials = std::max(partialsBufferCount, 2 * tipPartials) + 1;
    const size_t lanes = (size_t) (patternCount + 3) * categoryCount;
    const size_t slotValues = (size_t) categoryCount * (2 * stateCount - 1);
    int rounds = 0;
    size_t leaves = 1;
    while (leaves < (size_t) stateCount) {
        leaves *= 2;
        rounds++;
    }
    const size_t largestInt = std::numeric_limits<int>::max();
    if (lanes * padded > largestInt || 4 * leaves > largestInt || (size_t) (4 + rounds) * stateCount > largestInt ||
        slotValues > largestInt) {
        fprintf(stderr, "BEAGLE: %d states, %d patterns and %d categories are too large for one buffer on the card\n",
                stateCount, patternCount, categoryCount);
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    kLeafCount = (int) leaves;
    kTreeLength = (4 + rounds) * stateCount;
    const size_t scratchValues = 4 * (leaves + stateCount);
    const size_t allBlocks = (size_t) patternCount * categoryCount * (partialsBufferCount + 1);
    const size_t blocksInBudget = HIERARCHICAL_SCRATCH_BYTES / (sizeof(double) * scratchValues);
    kScratchBlocks = shared ? 0 : (int) std::max((size_t) categoryCount, std::min(allBlocks, blocksInBudget));
    const size_t denseLength = padded <= HIERARCHICAL_LARGEST_PROGRAM ? padded * padded : padded;
    kSlotLength = (int) slotValues;
    const size_t bytes = sizeof(Real) * (partials * lanes * padded + 2 * denseLength * eigenDecompositionCount +
                                         (size_t) (scaleBufferCount + 9) * (patternCount + 128)) +
                         sizeof(double) * (slotValues * matrixCount + scratchValues * kScratchBlocks) +
                         sizeof(int) * ((size_t) compactBufferCount * (patternCount + 3) +
                                        (size_t) kTreeLength * eigenDecompositionCount +
                                        (size_t) 9 * matrixCount * categoryCount) + (64 << 20);
    const size_t available = freeDeviceMemory(pluginResourceNumber);
    if (bytes > available) {
        fprintf(stderr, "BEAGLE: the hierarchical CUDA plugin needs %.3f GB, and the card has %.3f GB free\n",
                bytes / 1e9, available / 1e9);
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }

    int rc = Base::createInstance(tipCount, partialsBufferCount, compactBufferCount,
                                  padded > HIERARCHICAL_LARGEST_PROGRAM ? (int) padded : stateCount, patternCount,
                                  eigenDecompositionCount, matrixCount, categoryCount, scaleBufferCount,
                                  resourceNumber, pluginResourceNumber, preferenceFlags, requirementFlags);
    if (rc != BEAGLE_SUCCESS)
        return rc;
    this->kStateCount = stateCount;

    this->kFlags &= ~(BEAGLE_FLAG_EIGEN_REAL | BEAGLE_FLAG_EIGEN_COMPLEX | BEAGLE_FLAG_INVEVEC_STANDARD |
                      BEAGLE_FLAG_INVEVEC_TRANSPOSED);
    this->kFlags |= BEAGLE_FLAG_HIERARCHICAL_REPRESENTATION | (flags & BEAGLE_FLAG_HIERARCHICAL_AGGREGATE_OFF);
    kModelCount = eigenDecompositionCount;
    kScalarPatternCount = patternCount;
    hModels.assign(kModelCount, beagle::cpu::HierarchicalModel());
    hFrequencies.assign(kModelCount, std::vector<double>());
    hRatesSet.assign(kModelCount, 0);
    hSlots.assign(matrixCount, beagle::cpu::HierarchicalSlot<double>());
    hBranches.assign(matrixCount, Branch());
    kUploadPending = false;
    hInputs.clear();
    hInputUses.clear();
    hTrees.assign(kModelCount, std::vector<unsigned int>());
    hRounds.assign(kModelCount, 0);
    hPiNode.assign(2 * stateCount - 1, 0.0);
    hPrZ0.assign(2 * stateCount - 1, 0.0);
    hRatesAbove.assign(2 * stateCount - 1, 0.0);
    kDeviceBranches = branchesOnDevice();

    const std::string kind = padded <= HIERARCHICAL_LARGEST_PROGRAM ? "" : shared ? "Shared" : "Wide";
    fPartials = this->gpu->GetFunction(("kernelHierarchicalPartials" + kind).c_str());
    fPartialsMixedTrees = this->gpu->GetFunction(("kernelHierarchicalPartialsMixedTrees" + kind).c_str());
    fRescale = this->gpu->GetFunction(("kernelHierarchicalRescale" + kind).c_str());
    if (padded > HIERARCHICAL_LARGEST_PROGRAM)
        fRoot = this->gpu->GetFunction("kernelHierarchicalRoot");
    fBranches = this->gpu->GetFunction("kernelHierarchicalBranches");
    this->gpu->ResizeStreamCount(1);

    kSlotCapacity = matrixCount;
    kTreeCapacity = kModelCount;
    dSlots = this->gpu->TryAllocateMemory(sizeof(double) * slotValues * matrixCount);
    dTrees = this->gpu->TryAllocateMemory(sizeof(unsigned int) * kTreeLength * kTreeCapacity);
    dModelFrequencies = this->gpu->TryAllocateMemory(sizeof(double) * stateCount);
    if (fRoot) {
        hRootSums.resize((patternCount + SUM_SITES_BLOCK_SIZE_DP - 1) / SUM_SITES_BLOCK_SIZE_DP);
        dRootSums = this->gpu->TryAllocateMemory(sizeof(Real) * hRootSums.size());
        if (!dRootSums)
            return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    if (kScratchBlocks > 0) {
        dScratch = this->gpu->TryAllocateMemory(sizeof(double) * scratchValues * kScratchBlocks);
        if (!dScratch)
            return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    if (!dSlots || !dTrees || !dModelFrequencies ||
        !reserve(dOperations, kOperationCapacity, this->getBufferCount(), sizeof(Operation)))
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    zeroPartials(0, std::max(partialsBufferCount, 2 * tipPartials));
    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
void BeagleGPUHierarchicalImpl<BEAGLE_GPU_GENERIC>::zeroPartials(int firstSlot, int lastSlot) {
    const size_t stride = sizeof(Real) * this->getPartialsStrideElements();
    if (lastSlot > firstSlot)
        this->gpu->MemsetZero(this->getPartialsOrigin() + firstSlot * stride, (lastSlot - firstSlot) * stride);
}

BEAGLE_GPU_TEMPLATE
bool BeagleGPUHierarchicalImpl<BEAGLE_GPU_GENERIC>::reserve(GPUPtr& buffer, int& capacity, int needed,
                                                            size_t elementSize) {
    if (buffer && needed <= capacity)
        return true;
    const int newCapacity = std::max(needed, 2 * capacity);
    const GPUPtr newBuffer = this->gpu->TryAllocateMemory(elementSize * newCapacity);
    if (!newBuffer)
        return false;
    if (buffer) {
        this->gpu->SynchronizeHost();
        this->gpu->FreeMemory(buffer);
    }
    buffer = newBuffer;
    capacity = newCapacity;
    return true;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUHierarchicalImpl<BEAGLE_GPU_GENERIC>::setTree(int treeIndex, const beagle::cpu::HierarchicalOps& ops) {
    const int S = this->kStateCount;
    const int none = S - 1;
    std::vector<unsigned int> tree(kTreeLength);
    std::vector<int> size(2 * S - 1, 1), start(2 * S - 1, 0), depth(2 * S - 1, 0);
    for (int t = 0; t < S - 1; t++)
        size[ops.postOps[3 * t]] = size[ops.postOps[3 * t + 1]] + size[ops.postOps[3 * t + 2]];
    int levels = 0;
    for (int t = 0; t < S - 1; t++) {
        const int p = ops.preOps[3 * t], left = ops.preOps[3 * t + 1], right = ops.preOps[3 * t + 2];
        start[left] = start[p];
        start[right] = start[p] + size[left];
        depth[left] = depth[right] = depth[p] + 1;
        levels = std::max(levels, depth[p] + 1);
        tree[p - S] = start[p];
        tree[S + p - S] = start[p] + size[p];
    }
    for (int s = 0; s < S; s++) {
        tree[2 * S + s] = start[s];
        tree[3 * S + s] = ops.parentOf[s] - S;
    }
    tree[none] = tree[S + none] = 0;
    for (int m = S; m < 2 * S - 1; m++)
        tree[4 * S + m - S] = ops.parentOf[m] < 0 ? none : ops.parentOf[m] - S;
    tree[4 * S + none] = none;
    const int rows = kTreeLength / S - 4;
    for (int r = 1; r < rows; r++)
        for (int g = 0; g < S; g++)
            tree[(4 + r) * S + g] = tree[(3 + r) * S + tree[(3 + r) * S + g]];
    int rounds = 0;
    while ((1 << rounds) < levels)
        rounds++;

    if (treeIndex >= (int) hTrees.size()) {
        hTrees.resize(treeIndex + 1);
        hRounds.resize(treeIndex + 1, 0);
    }
    if (hTrees[treeIndex] == tree && treeIndex < kTreeCapacity)
        return BEAGLE_SUCCESS;
    hTrees[treeIndex].swap(tree);
    hRounds[treeIndex] = rounds;
    const size_t treeSize = sizeof(unsigned int) * kTreeLength;
    if (treeIndex < kTreeCapacity) {
        this->gpu->MemcpyHostToDevice(dTrees + treeIndex * treeSize, hTrees[treeIndex].data(), treeSize);
        return BEAGLE_SUCCESS;
    }
    if (!reserve(dTrees, kTreeCapacity, treeIndex + 1, treeSize)) {
        hTrees[treeIndex].clear();
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    for (size_t i = 0; i < hTrees.size(); i++)
        if (!hTrees[i].empty())
            this->gpu->MemcpyHostToDevice(dTrees + i * treeSize, hTrees[i].data(), treeSize);
    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUHierarchicalImpl<BEAGLE_GPU_GENERIC>::setEigenDecomposition(int eigenIndex,
                                                                         const double* inEigenVectors,
                                                                         const double*,
                                                                         const double* inEigenValues) {
    if (eigenIndex < 0 || eigenIndex >= kModelCount)
        return BEAGLE_ERROR_OUT_OF_RANGE;
    int rc = beagle::cpu::decodeHierarchicalModel(inEigenVectors, inEigenValues, this->kStateCount,
                                                  hModels[eigenIndex]);
    if (rc != BEAGLE_SUCCESS)
        return rc;
    return setTree(eigenIndex, hModels[eigenIndex].ops);
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUHierarchicalImpl<BEAGLE_GPU_GENERIC>::setStateFrequencies(int stateFrequenciesIndex,
                                                                       const double* inStateFrequencies) {
    int rc = Base::setStateFrequencies(stateFrequenciesIndex, inStateFrequencies);
    if (rc != BEAGLE_SUCCESS)
        return rc;
    hFrequencies[stateFrequenciesIndex].assign(inStateFrequencies, inStateFrequencies + this->kStateCount);
    if (stateFrequenciesIndex == 0)
        this->gpu->MemcpyHostToDevice(dModelFrequencies, hFrequencies[0].data(), sizeof(double) * this->kStateCount);
    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUHierarchicalImpl<BEAGLE_GPU_GENERIC>::setCategoryRates(const double* inCategoryRates) {
    hRatesSet[0] = 1;
    return Base::setCategoryRates(inCategoryRates);
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUHierarchicalImpl<BEAGLE_GPU_GENERIC>::setCategoryRatesWithIndex(int categoryRatesIndex,
                                                                             const double* inCategoryRates) {
    if (categoryRatesIndex < 0 || categoryRatesIndex >= kModelCount)
        return BEAGLE_ERROR_OUT_OF_RANGE;
    hRatesSet[categoryRatesIndex] = 1;
    return Base::setCategoryRatesWithIndex(categoryRatesIndex, inCategoryRates);
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUHierarchicalImpl<BEAGLE_GPU_GENERIC>::getPartials(int bufferIndex, int scaleIndex, double* outPartials) {
    if (bufferIndex < 0 || bufferIndex >= this->getBufferCount() || !this->dPartials[bufferIndex] ||
        scaleIndex >= this->getScaleBufferCount())
        return BEAGLE_ERROR_OUT_OF_RANGE;
    int rc = Base::getPartials(bufferIndex, scaleIndex, outPartials);
    if (rc != BEAGLE_SUCCESS || scaleIndex < 0)
        return rc;
    std::vector<Real> logFactors(kScalarPatternCount);
    this->gpu->MemcpyDeviceToHost(logFactors.data(), this->getScalingFactorsOriginRaw() +
                                  sizeof(Real) * this->getScaleBufferSizeElements() * (size_t) scaleIndex,
                                  sizeof(Real) * kScalarPatternCount);
    for (int l = 0; l < this->kCategoryCount; l++)
        for (int k = 0; k < kScalarPatternCount; k++) {
            const double factor = std::exp((double) logFactors[k]);
            for (int s = 0; s < this->kStateCount; s++)
                *outPartials++ *= factor;
        }
    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUHierarchicalImpl<BEAGLE_GPU_GENERIC>::getPartialsBatch(const int* bufferIndices, const int* scaleIndices,
                                                                    int count, double* outPartials) {
    const size_t length = (size_t) this->kStateCount * kScalarPatternCount * this->kCategoryCount;
    for (int i = 0; i < count; i++) {
        int rc = this->getPartials(bufferIndices[i], scaleIndices[i], outPartials + i * length);
        if (rc != BEAGLE_SUCCESS)
            return rc;
    }
    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUHierarchicalImpl<BEAGLE_GPU_GENERIC>::setTransitionMatrix(int matrixIndex,
                                                                       const double* inMatrix,
                                                                       double) {
    if (matrixIndex < 0 || matrixIndex >= this->kMatrixCount)
        return BEAGLE_ERROR_OUT_OF_RANGE;
    int rc = beagle::cpu::unpackHierarchicalBundle(inMatrix, this->kStateCount, this->kCategoryCount,
                                                   hSlots[matrixIndex]);
    if (rc != BEAGLE_SUCCESS)
        return rc;
    setHostBranch(matrixIndex, kModelCount + matrixIndex);
    rc = setTree(kModelCount + matrixIndex, *hSlots[matrixIndex].ops);
    hBranches[matrixIndex].set = rc == BEAGLE_SUCCESS;
    return rc;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUHierarchicalImpl<BEAGLE_GPU_GENERIC>::setTransitionMatrices(const int* matrixIndices,
                                                                         const double* inMatrices,
                                                                         const double*,
                                                                         int count) {
    const int length = beagle::cpu::hierarchicalBundleLength(this->kStateCount, this->kCategoryCount);
    for (int k = 0; k < count; k++) {
        int rc = setTransitionMatrix(matrixIndices[k], inMatrices + (size_t) k * length, 0.0);
        if (rc != BEAGLE_SUCCESS)
            return rc;
    }
    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUHierarchicalImpl<BEAGLE_GPU_GENERIC>::getTransitionMatrix(int matrixIndex, double* outMatrix) {
    if (matrixIndex < 0 || matrixIndex >= this->kMatrixCount || !hBranches[matrixIndex].set || hFrequencies[0].empty())
        return BEAGLE_ERROR_OUT_OF_RANGE;
    computeHostValues(matrixIndex);
    beagle::cpu::hierarchicalTransitionMatrices(hSlots[matrixIndex], hFrequencies[0].data(), this->kStateCount,
                                                this->kCategoryCount, outMatrix);
    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUHierarchicalImpl<BEAGLE_GPU_GENERIC>::buildSlots(int modelIndex,
                                                              int categoryRatesIndex,
                                                              const int* probabilityIndices,
                                                              const double* edgeLengths,
                                                              int count) {
    if (modelIndex < 0 || modelIndex >= kModelCount || !hModels[modelIndex].set || categoryRatesIndex < 0 ||
        categoryRatesIndex >= kModelCount || !hRatesSet[categoryRatesIndex] ||
        hFrequencies[0].empty())
        return BEAGLE_ERROR_OUT_OF_RANGE;
    const beagle::cpu::HierarchicalModel& model = hModels[modelIndex];
    const int S = this->kStateCount;
    beagle::cpu::hierarchicalNodeFrequencies(model, hFrequencies[0].data(), S, hPiNode.data());
    for (int m = S; m < 2 * S - 1; m++)
        if (!std::isfinite(hPiNode[m]) || hPiNode[m] <= 0.0)
            return BEAGLE_ERROR_OUT_OF_RANGE;
    int valid = 0;
    while (valid < count && probabilityIndices[valid] >= 0 && probabilityIndices[valid] < this->kMatrixCount &&
           std::isfinite(edgeLengths[valid]) && edgeLengths[valid] >= 0.0)
        valid++;
    const int rc = valid < count ? BEAGLE_ERROR_OUT_OF_RANGE : BEAGLE_SUCCESS;
    count = valid;
    const double* categoryRates = this->hCategoryRates[categoryRatesIndex];
    if (kDeviceBranches) {
        const int launched = launchBranches(modelIndex, categoryRates, probabilityIndices, edgeLengths, count);
        return launched != BEAGLE_SUCCESS ? launched : rc;
    }
    for (int i = 0; i < count; i++) {
        const int index = probabilityIndices[i];
        beagle::cpu::hierarchicalBuildBundle(model, hPiNode.data(), categoryRates, this->kCategoryCount,
                                             edgeLengths[i], hPrZ0.data(), false, hSlots[index]);
        setHostBranch(index, modelIndex);
    }
    return rc;
}

BEAGLE_GPU_TEMPLATE
void BeagleGPUHierarchicalImpl<BEAGLE_GPU_GENERIC>::releaseInputs(Branch& branch) {
    if (branch.inputs >= 0 && --hInputUses[branch.inputs] == 0)
        hInputs[branch.inputs] = BuildInputs();
    branch.inputs = -1;
}

BEAGLE_GPU_TEMPLATE
void BeagleGPUHierarchicalImpl<BEAGLE_GPU_GENERIC>::setHostBranch(int matrixIndex, int tree) {
    Branch& branch = hBranches[matrixIndex];
    releaseInputs(branch);
    branch.tree = tree;
    branch.set = true;
    branch.upload = true;
    kUploadPending = true;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUHierarchicalImpl<BEAGLE_GPU_GENERIC>::launchBranches(int modelIndex,
                                                                  const double* categoryRates,
                                                                  const int* probabilityIndices,
                                                                  const double* edgeLengths,
                                                                  int count) {
    if (count == 0)
        return BEAGLE_SUCCESS;
    const beagle::cpu::HierarchicalModel& model = hModels[modelIndex];
    const int S = this->kStateCount, C = this->kCategoryCount, nodes = 2 * S - 1;

    const int* pre = model.ops.preOps.data();
    hRatesAbove[pre[0]] = 0.0;
    for (int t = 0; t < S - 1; t++)
        hRatesAbove[pre[3 * t + 1]] = hRatesAbove[pre[3 * t + 2]] =
                hRatesAbove[pre[3 * t]] + model.lambda[pre[3 * t] - S];

    const int header = C + 2 * nodes + S - 1;
    hStaging.resize(header + count);
    double* values = hStaging.data();
    std::copy(categoryRates, categoryRates + C, values);
    std::copy(hRatesAbove.begin(), hRatesAbove.end(), values + C);
    std::copy(model.lambda.begin(), model.lambda.end(), values + C + nodes);
    std::copy(hPiNode.begin(), hPiNode.end(), values + C + nodes + S - 1);

    int inputs = 0;
    while (inputs < (int) hInputs.size() && hInputUses[inputs] > 0)
        inputs++;
    if (inputs == (int) hInputs.size()) {
        hInputs.push_back(BuildInputs());
        hInputUses.push_back(0);
    }
    hInputs[inputs].lambda = model.lambda;
    hInputs[inputs].piNode = hPiNode;
    hInputs[inputs].rates.assign(categoryRates, categoryRates + C);

    hBranchSlots.resize(count);
    int launched = 0;
    for (int i = count - 1; i >= 0; i--) {
        const int index = probabilityIndices[i];
        Branch& branch = hBranches[index];
        if (branch.inputs == inputs)
            continue;
        releaseInputs(branch);
        branch.inputs = inputs;
        branch.tree = modelIndex;
        branch.edgeLength = edgeLengths[i];
        branch.set = true;
        branch.upload = false;
        values[header + launched] = edgeLengths[i];
        hBranchSlots[launched++] = index;
    }
    hInputUses[inputs] = launched;

    if (!reserve(dBranchSlots, kBranchCapacity, launched, sizeof(int)) ||
        !reserve(dBranchValues, kBranchValueCapacity, header + launched, sizeof(double))) {
        for (int i = 0; i < launched; i++)
            hBranches[hBranchSlots[i]].set = false;
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    this->gpu->MemcpyHostToDevice(dBranchSlots, hBranchSlots.data(), sizeof(int) * launched);
    this->gpu->MemcpyHostToDevice(dBranchValues, values, sizeof(double) * (header + launched));
    const int width = HIERARCHICAL_BRANCH_BLOCK_SIZE;
    for (int first = 0; first < launched; first += 65535)
        this->gpu->LaunchKernel(fBranches, Dim3Int(width),
                                Dim3Int((nodes + width - 1) / width, C, std::min(65535, launched - first)), 7, 10,
                                dBranchSlots,
                                dBranchValues + sizeof(double) * header,
                                dBranchValues,
                                dBranchValues + sizeof(double) * C,
                                dBranchValues + sizeof(double) * (C + nodes),
                                dBranchValues + sizeof(double) * (C + nodes + S - 1),
                                dSlots,
                                first, S, C);
    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
void BeagleGPUHierarchicalImpl<BEAGLE_GPU_GENERIC>::computeHostValues(int matrixIndex) {
    Branch& branch = hBranches[matrixIndex];
    if (branch.inputs < 0)
        return;
    const BuildInputs& inputs = hInputs[branch.inputs];
    beagle::cpu::hierarchicalBuildBundle(hModels[branch.tree].ops, inputs.lambda.data(), this->kStateCount,
                                         inputs.piNode.data(), inputs.rates.data(), this->kCategoryCount,
                                         branch.edgeLength, hPrZ0.data(), false, hSlots[matrixIndex]);
    releaseInputs(branch);
}

BEAGLE_GPU_TEMPLATE
void BeagleGPUHierarchicalImpl<BEAGLE_GPU_GENERIC>::uploadSlots() {
    if (!kUploadPending)
        return;
    kUploadPending = false;
    for (int first = 0; first < this->kMatrixCount; first++) {
        if (!hBranches[first].upload)
            continue;
        int last = first;
        hStaging.clear();
        for (; last < this->kMatrixCount && hBranches[last].upload; last++) {
            hStaging.insert(hStaging.end(), hSlots[last].values.begin(), hSlots[last].values.end());
            hBranches[last].upload = false;
        }
        this->gpu->MemcpyHostToDevice(dSlots + sizeof(double) * kSlotLength * (size_t) first, hStaging.data(),
                                      sizeof(double) * hStaging.size());
        first = last - 1;
    }
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUHierarchicalImpl<BEAGLE_GPU_GENERIC>::updateTransitionMatrices(int eigenIndex,
                                                                            const int* probabilityIndices,
                                                                            const int* firstDerivativeIndices,
                                                                            const int* secondDerivativeIndices,
                                                                            const double* edgeLengths,
                                                                            int count) {
    if (firstDerivativeIndices != NULL || secondDerivativeIndices != NULL)
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    return buildSlots(eigenIndex, 0, probabilityIndices, edgeLengths, count);
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUHierarchicalImpl<BEAGLE_GPU_GENERIC>::updateTransitionMatricesWithMultipleModels(
        const int* eigenIndices, const int* categoryRateIndices, const int* probabilityIndices,
        const int* firstDerivativeIndices, const int* secondDerivativeIndices, const double* edgeLengths, int count) {
    if (firstDerivativeIndices != NULL || secondDerivativeIndices != NULL)
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    for (int i = 0, next; i < count; i = next) {
        next = i + 1;
        while (next < count && eigenIndices[next] == eigenIndices[i] &&
               categoryRateIndices[next] == categoryRateIndices[i])
            next++;
        int rc = buildSlots(eigenIndices[i], categoryRateIndices[i], probabilityIndices + i, edgeLengths + i, next - i);
        if (rc != BEAGLE_SUCCESS)
            return rc;
    }
    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUHierarchicalImpl<BEAGLE_GPU_GENERIC>::updatePartials(const int* operations,
                                                                  int operationCount,
                                                                  int cumulativeScalingIndex,
                                                                  BeaglePartialsType partialsType) {
    if (partialsType & BEAGLE_PARTIALS_TOP)
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    if (operationCount == 0)
        return BEAGLE_SUCCESS;
    const int bufferCount = this->getBufferCount(), scaleCount = this->getScaleBufferCount();
    if (hFrequencies[0].empty() || cumulativeScalingIndex >= scaleCount || cumulativeScalingIndex < BEAGLE_OP_NONE)
        return BEAGLE_ERROR_OUT_OF_RANGE;
    hBuffers.assign(bufferCount, Buffer());
    hScaleUse.assign(scaleCount, 0);
    hUnsorted.resize(operationCount);
    hLevelOf.resize(operationCount);
    hLevelStart.assign(1, 0);
    std::vector<int> written;
    const int treeRows = kTreeLength / this->kStateCount;
    bool inLevels = true, mixedTrees = false;
    int rounds = 0;
    for (int op = 0; op < operationCount; op++) {
        const int* o = operations + (size_t) op * BEAGLE_OP_COUNT;
        const bool two = o[5] != BEAGLE_OP_NONE;
        if (o[0] < 0 || o[0] >= bufferCount || o[1] >= scaleCount || o[2] >= scaleCount || !this->dPartials[o[0]])
            return BEAGLE_ERROR_OUT_OF_RANGE;
        Operation& operation = hUnsorted[op];
        operation.dest = this->getPartialsSlot(o[0]);
        operation.compact = 0;
        operation.child2 = -1;
        int level = std::max(hBuffers[o[0]].write, hBuffers[o[0]].read) + 1;
        for (int c = 0; c < (two ? 2 : 1); c++) {
            const int child = o[3 + 2 * c], matrix = o[4 + 2 * c];
            if (child < 0 || child >= bufferCount || matrix < 0 || matrix >= this->kMatrixCount ||
                !hBranches[matrix].set || (!this->dPartials[child] && !this->dStates[child]))
                return BEAGLE_ERROR_OUT_OF_RANGE;
            const bool compact = this->dStates[child] != 0;
            (c ? operation.child2 : operation.child1) = compact ? this->getStatesSlot(child) :
                                                                  this->getPartialsSlot(child);
            operation.compact |= compact ? 1 << c : 0;
            level = std::max(level, hBuffers[child].write + 1);
        }
        hBuffers[o[3]].read = std::max(hBuffers[o[3]].read, level);
        if (two)
            hBuffers[o[5]].read = std::max(hBuffers[o[5]].read, level);
        hBuffers[o[0]].write = level;
        hLevelOf[op] = level;
        if (level + 1 >= (int) hLevelStart.size())
            hLevelStart.resize(level + 2, 0);
        hLevelStart[level + 1]++;

        const int tree1 = hBranches[o[4]].tree, tree2 = two ? hBranches[o[6]].tree : tree1;
        operation.slot1 = o[4];
        operation.slot2 = two ? o[6] : o[4];
        operation.tree1 = tree1 * treeRows;
        operation.tree2 = tree2 * treeRows;
        mixedTrees = mixedTrees || tree1 != tree2;
        rounds = std::max(rounds, std::max(hRounds[tree1], hRounds[tree2]));
        operation.write = o[1] >= 0 ? o[1] : -1;
        operation.read = o[1] < 0 && o[2] >= 0 ? o[2] : -1;
        if (operation.write >= 0) {
            inLevels = inLevels && hScaleUse[operation.write] == 0;
            hScaleUse[operation.write] = 1;
            written.push_back(operation.write);
        } else if (operation.read >= 0) {
            inLevels = inLevels && hScaleUse[operation.read] != 1;
            hScaleUse[operation.read] = std::max(hScaleUse[operation.read], (char) 2);
        }
    }
    int levelCount = (int) hLevelStart.size() - 1;
    if (inLevels) {
        for (int level = 0; level < levelCount; level++)
            hLevelStart[level + 1] += hLevelStart[level];
        hOperations.resize(operationCount);
        hLevelNext.assign(hLevelStart.begin(), hLevelStart.end() - 1);
        for (int op = 0; op < operationCount; op++)
            hOperations[hLevelNext[hLevelOf[op]]++] = hUnsorted[op];
    } else {
        levelCount = operationCount;
        hLevelStart.resize(operationCount + 1);
        for (int op = 0; op <= operationCount; op++)
            hLevelStart[op] = op;
        hOperations.swap(hUnsorted);
    }

    uploadSlots();
    if (!reserve(dOperations, kOperationCapacity, operationCount, sizeof(Operation)))
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    this->gpu->MemcpyHostToDevice(dOperations, hOperations.data(), sizeof(Operation) * operationCount);

    for (int level = 0; level < levelCount; level++) {
        for (int first = hLevelStart[level]; first < hLevelStart[level + 1]; first += 65535) {
            const int count = std::min(65535, hLevelStart[level + 1] - first);
            launchPartials(first, count, mixedTrees, rounds);
            bool rescale = false;
            for (int i = first; i < first + count; i++)
                rescale = rescale || hOperations[i].write >= 0;
            if (rescale)
                launchRescale(first, count);
        }
        if (!inLevels && cumulativeScalingIndex != BEAGLE_OP_NONE && hOperations[level].write >= 0) {
            const int rc = this->accumulateScaleFactors(&hOperations[level].write, 1, cumulativeScalingIndex);
            if (rc != BEAGLE_SUCCESS)
                return rc;
        }
    }
    if (inLevels && cumulativeScalingIndex != BEAGLE_OP_NONE && !written.empty())
        return this->accumulateScaleFactors(written.data(), (int) written.size(), cumulativeScalingIndex);
    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUHierarchicalImpl<BEAGLE_GPU_GENERIC>::denseMatrixLength() const {
    return this->kPaddedStateCount <= HIERARCHICAL_LARGEST_PROGRAM ? Base::denseMatrixLength() :
                                                                     this->kPaddedStateCount;
}

BEAGLE_GPU_TEMPLATE
void BeagleGPUHierarchicalImpl<BEAGLE_GPU_GENERIC>::launchPartials(int first, int count, bool mixedTrees, int rounds) {
    const int S = this->kStateCount, K = kScalarPatternCount, C = this->kCategoryCount;
    const int logScalers = (this->kFlags & BEAGLE_FLAG_SCALERS_LOG) ? 1 : 0;
    const GPUFunction function = mixedTrees ? fPartialsMixedTrees : fPartials;
    const GPUPtr partials = this->getPartialsOrigin();
    const GPUPtr states = this->getStatesOrigin() ? this->getStatesOrigin() : partials;
    const GPUPtr scale = this->getScalingFactorsOriginRaw() ? this->getScalingFactorsOriginRaw() : partials;
    if (kScratchBlocks == 0) {
        const int perBlock = HIERARCHICAL_PATTERNS_PER_BLOCK(this->kPaddedStateCount);
        this->gpu->LaunchKernel(function, Dim3Int(this->kPaddedStateCount, std::min(perBlock, K)),
                                Dim3Int((K + perBlock - 1) / perBlock, C, count), 7, 18,
                                dOperations, dTrees, dModelFrequencies, dSlots, partials, states, scale,
                                first, S, C, K, this->kPaddedPatternCount,
                                this->getPartialsStrideElements(),
                                this->getStatesStrideElements(), this->getScaleBufferSizeElements(), logScalers,
                                kLeafCount, rounds);
        return;
    }
    const int patterns = std::min(K, kScratchBlocks / C);
    const int together = std::max(1, kScratchBlocks / C / patterns);
    for (int i = 0; i < count; i += together)
        for (int k = 0; k < K; k += patterns)
            this->gpu->LaunchKernel(function, Dim3Int(HIERARCHICAL_WIDE_BLOCK_SIZE),
                                    Dim3Int(std::min(patterns, K - k), C, std::min(together, count - i)), 8, 21,
                                    dScratch, dOperations, dTrees, dModelFrequencies, dSlots, partials, states, scale,
                                    first + i, S, C, K, this->kPaddedPatternCount,
                                    this->getPartialsStrideElements(),
                                    this->getStatesStrideElements(), this->getScaleBufferSizeElements(), logScalers,
                                    kLeafCount, rounds, this->kPaddedStateCount, k);
}

BEAGLE_GPU_TEMPLATE
void BeagleGPUHierarchicalImpl<BEAGLE_GPU_GENERIC>::launchRescale(int first, int count) {
    const int S = this->kStateCount, K = kScalarPatternCount, C = this->kCategoryCount;
    const bool wide = kScratchBlocks > 0;
    const int perBlock = wide ? 1 : HIERARCHICAL_PATTERNS_PER_BLOCK(this->kPaddedStateCount);
    this->gpu->LaunchKernel(fRescale,
                            Dim3Int(wide ? HIERARCHICAL_WIDE_BLOCK_SIZE : this->kPaddedStateCount,
                                    std::min(perBlock, K)),
                            Dim3Int((K + perBlock - 1) / perBlock, 1, count), 3, wide ? 12 : 11,
                            dOperations, this->getPartialsOrigin(), this->getScalingFactorsOriginRaw(),
                            first, S, C, K, this->kPaddedPatternCount,
                            this->getPartialsStrideElements(), this->getScaleBufferSizeElements(),
                            (this->kFlags & BEAGLE_FLAG_SCALERS_LOG) ? 1 : 0, this->kPaddedStateCount);
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUHierarchicalImpl<BEAGLE_GPU_GENERIC>::calculateRootLogLikelihoods(const int* bufferIndices,
                                                                               const int* categoryWeightsIndices,
                                                                               const int* stateFrequenciesIndices,
                                                                               const int* cumulativeScaleIndices,
                                                                               int count,
                                                                               double* outSumLogLikelihood) {
    if (!fRoot)
        return Base::calculateRootLogLikelihoods(bufferIndices, categoryWeightsIndices, stateFrequenciesIndices,
                                                 cumulativeScaleIndices, count, outSumLogLikelihood);
    if (count < 1)
        return BEAGLE_ERROR_OUT_OF_RANGE;
    hRoots.resize((size_t) 4 * count);
    for (int n = 0; n < count; n++) {
        const int buffer = bufferIndices[n], weights = categoryWeightsIndices[n];
        const int frequencies = stateFrequenciesIndices[n];
        const int scale = cumulativeScaleIndices ? cumulativeScaleIndices[n] : BEAGLE_OP_NONE;
        if (buffer < 0 || buffer >= this->getBufferCount() || !this->dPartials[buffer] || weights < 0 ||
            weights >= kModelCount || frequencies < 0 || frequencies >= kModelCount ||
            scale >= this->getScaleBufferCount())
            return BEAGLE_ERROR_OUT_OF_RANGE;
        hRoots[4 * n] = this->getPartialsSlot(buffer);
        hRoots[4 * n + 1] = (int) ((this->dWeights[weights] - this->dWeightsOrigin) / sizeof(Real));
        hRoots[4 * n + 2] = (int) ((this->dFrequencies[frequencies] - this->dFrequenciesOrigin) / sizeof(Real));
        hRoots[4 * n + 3] = scale < 0 ? -1 : scale;
    }
    if (!reserve(dRoots, kRootCapacity, count, 4 * sizeof(int)))
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    this->gpu->MemcpyHostToDevice(dRoots, hRoots.data(), sizeof(int) * hRoots.size());
    const GPUPtr partials = this->getPartialsOrigin();
    const GPUPtr scale = this->getScalingFactorsOriginRaw() ? this->getScalingFactorsOriginRaw() : partials;
    this->gpu->LaunchKernel(fRoot, Dim3Int(HIERARCHICAL_ROOT_BLOCK_SIZE), Dim3Int(kScalarPatternCount), 6, 13,
                            this->dIntegrationTmp, partials, this->dWeightsOrigin, this->dFrequenciesOrigin, scale,
                            dRoots, count, this->kStateCount, this->kCategoryCount, this->kPaddedPatternCount,
                            this->kPaddedStateCount, this->getPartialsStrideElements(),
                            this->getScaleBufferSizeElements());
    this->kernels->SumSites1(this->dIntegrationTmp, dRootSums, this->dPatternWeights, kScalarPatternCount);
    this->gpu->MemcpyDeviceToHost(hRootSums.data(), dRootSums, sizeof(Real) * hRootSums.size());
    double sum = 0.0;
    for (Real part : hRootSums)
        sum += part;
    *outSumLogLikelihood = sum;
    return sum != sum ? BEAGLE_ERROR_FLOATING_POINT : BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUHierarchicalImpl<BEAGLE_GPU_GENERIC>::setRootPrePartials(const int* bufferIndices,
                                                                      const int* stateFrequenciesIndices,
                                                                      int count) {
    const int S = this->kStateCount;
    std::vector<double> partials((size_t) kScalarPatternCount * S * this->kCategoryCount);
    for (int i = 0; i < count; i++) {
        const int f = stateFrequenciesIndices[i];
        if (f < 0 || f >= kModelCount || hFrequencies[f].empty())
            return BEAGLE_ERROR_OUT_OF_RANGE;
        for (size_t k = 0; k < partials.size(); k++)
            partials[k] = hFrequencies[f][k % S];
        int rc = Base::setPartials(bufferIndices[i], partials.data());
        if (rc != BEAGLE_SUCCESS)
            return rc;
    }
    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUHierarchicalImpl<BEAGLE_GPU_GENERIC>::growDerivedHostArrays(int newMatrixCount) {
    hSlots.resize(newMatrixCount);
    hBranches.resize(newMatrixCount, Branch());
    return BEAGLE_SUCCESS;
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUHierarchicalImpl<BEAGLE_GPU_GENERIC>::growDerivedPools(int newMatrixCount) {
    return this->growPool(dSlots, kSlotCapacity, sizeof(double) * kSlotLength, newMatrixCount, this->kMatrixCount);
}

BEAGLE_GPU_TEMPLATE
int BeagleGPUHierarchicalImpl<BEAGLE_GPU_GENERIC>::ensureBufferCounts(int partialsBufferCount,
                                                                      int matrixBufferCount,
                                                                      int scaleBufferCount) {
    const int oldCount = this->getBufferCount();
    int rc = Base::ensureBufferCounts(partialsBufferCount, matrixBufferCount, scaleBufferCount);
    if (rc == BEAGLE_SUCCESS && this->getBufferCount() > oldCount)
        zeroPartials(this->getPartialsSlot(oldCount), this->getPartialsSlot(this->getBufferCount() - 1) + 1);
    return rc;
}

template <>
char* BeagleGPUHierarchicalImpl<double>::getInstanceName() {
    return (char*) "CUDA-Double-Hierarchical";
}

template <>
char* BeagleGPUHierarchicalImpl<float>::getInstanceName() {
    return (char*) "CUDA-Single-Hierarchical";
}

BEAGLE_GPU_TEMPLATE
BeagleImpl* BeagleGPUHierarchicalImplFactory<BEAGLE_GPU_GENERIC>::createImpl(
        int tipCount, int partialsBufferCount, int compactBufferCount, int stateCount, int patternCount,
        int eigenBufferCount, int matrixBufferCount, int categoryCount, int scaleBufferCount, int resourceNumber,
        int pluginResourceNumber, long long preferenceFlags, long long requirementFlags, int* errorCode) {
    if (!((preferenceFlags | requirementFlags) & (BEAGLE_FLAG_PROCESSOR_GPU | BEAGLE_FLAG_FRAMEWORK_CUDA))) {
        *errorCode = BEAGLE_ERROR_NO_RESOURCE;
        return NULL;
    }
    BeagleImpl* impl = new BeagleGPUHierarchicalImpl<BEAGLE_GPU_GENERIC>();
    try {
        *errorCode = impl->createInstance(tipCount, partialsBufferCount, compactBufferCount, stateCount, patternCount,
                                          eigenBufferCount, matrixBufferCount, categoryCount, scaleBufferCount,
                                          resourceNumber, pluginResourceNumber, preferenceFlags, requirementFlags);
        if (*errorCode == BEAGLE_SUCCESS)
            return impl;
        delete impl;
        return NULL;
    } catch (...) {
        delete impl;
        *errorCode = BEAGLE_ERROR_GENERAL;
        throw;
    }
}

template <>
const char* BeagleGPUHierarchicalImplFactory<double>::getName() {
    return "GPU-DP-CUDA-Hierarchical";
}

template <>
const char* BeagleGPUHierarchicalImplFactory<float>::getName() {
    return "GPU-SP-CUDA-Hierarchical";
}

BEAGLE_GPU_TEMPLATE
const long long BeagleGPUHierarchicalImplFactory<BEAGLE_GPU_GENERIC>::getFlags() {
    long long flags = BEAGLE_FLAG_COMPUTATION_SYNCH | BEAGLE_FLAG_SCALING_MANUAL | BEAGLE_FLAG_SCALERS_LOG |
                      BEAGLE_FLAG_SCALERS_RAW | BEAGLE_FLAG_THREADING_NONE | BEAGLE_FLAG_VECTOR_NONE |
                      BEAGLE_FLAG_HIERARCHICAL_REPRESENTATION | BEAGLE_FLAG_HIERARCHICAL_AGGREGATE_OFF |
                      BEAGLE_FLAG_FRAMEWORK_CUDA | BEAGLE_FLAG_PROCESSOR_GPU;
    Real r = 0;
    modifyFlagsForPrecision(&flags, r);
    return flags;
}

}
}
}

#endif
