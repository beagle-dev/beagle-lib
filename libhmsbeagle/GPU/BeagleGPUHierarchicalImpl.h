#ifndef __BeagleGPUHierarchicalImpl__
#define __BeagleGPUHierarchicalImpl__

#ifdef HAVE_CONFIG_H
#include "libhmsbeagle/config.h"
#endif

#include <vector>

#include "libhmsbeagle/GPU/BeagleGPUImpl.h"
#include "libhmsbeagle/CPU/HierarchicalMethods.h"

namespace beagle {
namespace gpu {
namespace cuda {

BEAGLE_GPU_TEMPLATE
class BeagleGPUHierarchicalImpl : public BeagleGPUImpl<Real> {
private:
    typedef BeagleGPUImpl<Real> Base;
    typedef beagle::cpu::HierarchicalBuildInputs BuildInputs;

    struct Operation {
        int dest, child1, slot1, child2, slot2, write, read, compact, tree1, tree2;
    };

    struct Branch {
        double edgeLength;
        int tree, inputs;
        bool set, upload;

        Branch() : edgeLength(0.0), tree(0), inputs(-1), set(false), upload(false) {}
    };

    struct Buffer {
        int write, read;

        Buffer() : write(-1), read(-1) {}
    };

    int kModelCount;
    int kScalarPatternCount;
    int kLeafCount;
    int kTreeLength;
    int kSlotLength;
    int kSlotCapacity;
    int kTreeCapacity;
    int kOperationCapacity;
    int kBranchCapacity;
    int kBranchValueCapacity;
    int kRootCapacity;
    int kScratchBlocks;
    bool kDeviceBranches;
    bool kUploadPending;

    std::vector<beagle::cpu::HierarchicalModel> hModels;
    std::vector<beagle::cpu::HierarchicalSlot<double> > hSlots;
    std::vector<Branch> hBranches;
    std::vector<BuildInputs> hInputs;
    std::vector<int> hInputUses;
    std::vector<char> hRatesSet, hScaleUse;
    std::vector<std::vector<double> > hFrequencies;
    std::vector<std::vector<unsigned int> > hTrees;
    std::vector<int> hRounds;
    std::vector<double> hPiNode, hPrZ0, hRatesAbove, hStaging;
    std::vector<int> hBranchSlots;
    std::vector<Operation> hOperations, hUnsorted;
    std::vector<Buffer> hBuffers;
    std::vector<int> hLevelOf, hLevelStart, hLevelNext;
    std::vector<int> hRoots;
    std::vector<Real> hRootSums;

    GPUPtr dSlots, dTrees, dModelFrequencies, dOperations, dBranchValues, dBranchSlots, dScratch, dRoots, dRootSums;
    GPUFunction fPartials, fPartialsMixedTrees, fRescale, fBranches, fRoot;

    bool reserve(GPUPtr& buffer, int& capacity, int needed, size_t elementSize);
    int setTree(int treeIndex, const beagle::cpu::HierarchicalOps& ops);
    int buildSlots(int modelIndex, int categoryRatesIndex, const int* probabilityIndices, const double* edgeLengths,
                   int count);
    void releaseInputs(Branch& branch);
    void setHostBranch(int matrixIndex, int tree);
    int launchBranches(int modelIndex, const double* categoryRates,
                       const int* probabilityIndices, const double* edgeLengths, int count);
    void computeHostValues(int matrixIndex);
    void uploadSlots();
    void launchPartials(int first, int count, bool mixedTrees, int rounds);
    void launchRescale(int first, int count);
    void zeroPartials(int firstBuffer, int lastBuffer);

public:
    BeagleGPUHierarchicalImpl();
    ~BeagleGPUHierarchicalImpl() override;

    int createInstance(int tipCount, int partialsBufferCount, int compactBufferCount, int stateCount,
                       int patternCount, int eigenDecompositionCount, int matrixCount, int categoryCount,
                       int scaleBufferCount, int resourceNumber, int pluginResourceNumber,
                       long long preferenceFlags, long long requirementFlags) override;
    int setEigenDecomposition(int eigenIndex, const double* inEigenVectors, const double* inInverseEigenVectors,
                              const double* inEigenValues) override;
    int setStateFrequencies(int stateFrequenciesIndex, const double* inStateFrequencies) override;
    int setCategoryRates(const double* inCategoryRates) override;
    int setCategoryRatesWithIndex(int categoryRatesIndex, const double* inCategoryRates) override;
    int getPartials(int bufferIndex, int scaleIndex, double* outPartials) override;
    int getPartialsBatch(const int* bufferIndices, const int* scaleIndices, int count, double* outPartials) override;
    int setTransitionMatrix(int matrixIndex, const double* inMatrix, double paddedValue) override;
    int setTransitionMatrices(const int* matrixIndices, const double* inMatrices, const double* paddedValues,
                              int count) override;
    int getTransitionMatrix(int matrixIndex, double* outMatrix) override;
    int updateTransitionMatrices(int eigenIndex, const int* probabilityIndices, const int* firstDerivativeIndices,
                                 const int* secondDerivativeIndices, const double* edgeLengths, int count) override;
    int updateTransitionMatricesWithMultipleModels(const int* eigenIndices, const int* categoryRateIndices,
                                                   const int* probabilityIndices, const int* firstDerivativeIndices,
                                                   const int* secondDerivativeIndices, const double* edgeLengths,
                                                   int count) override;
    int setRootPrePartials(const int* bufferIndices, const int* stateFrequenciesIndices, int count) override;
    int updatePartials(const int* operations, int operationCount, int cumulativeScalingIndex,
                       BeaglePartialsType partialsType) override;

    int calculateRootLogLikelihoods(const int* bufferIndices, const int* categoryWeightsIndices,
                                    const int* stateFrequenciesIndices, const int* cumulativeScaleIndices, int count,
                                    double* outSumLogLikelihood) override;

    int setPatternPartitions(int, const int*) override { return BEAGLE_ERROR_NO_IMPLEMENTATION; }
    int accumulateScaleFactorsByPartition(const int*, int, int, int) override {
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    }
    int removeScaleFactorsByPartition(const int*, int, int, int) override { return BEAGLE_ERROR_NO_IMPLEMENTATION; }
    int resetScaleFactorsByPartition(int, int) override { return BEAGLE_ERROR_NO_IMPLEMENTATION; }
    int calculateRootLogLikelihoodsByPartition(const int*, const int*, const int*, const int*, const int*, int, int,
                                               double*, double*) override {
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    }
    int getDerivatives(double*, double*) override { return BEAGLE_ERROR_NO_IMPLEMENTATION; }
    int getSiteDerivatives(double*, double*) override { return BEAGLE_ERROR_NO_IMPLEMENTATION; }
    int updatePartialsByPartition(const int*, int) override { return BEAGLE_ERROR_NO_IMPLEMENTATION; }
    int setDifferentialMatrix(int, const double*) override { return BEAGLE_ERROR_NO_IMPLEMENTATION; }
    int convolveTransitionMatrices(const int*, const int*, const int*, int) override {
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    }
    int addTransitionMatrices(const int*, const int*, const int*, int) override {
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    }
    int transposeTransitionMatrices(const int*, const int*, int) override { return BEAGLE_ERROR_NO_IMPLEMENTATION; }
    int updateTransitionMatricesGrad(const int*, const double*, int) override {
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    }
    int updateTransitionMatricesWithModelCategories(int*, const int*, const int*, const int*, const double*,
                                                    int) override {
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    }
    int updatePrePartials(const int*, int, int, BeaglePartialsType) override {
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    }
    int updatePrePartialsByPartition(const int*, int, BeaglePartialsType) override {
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    }
    int calculateEdgeLogLikelihoods(const int*, const int*, const int*, const int*, const int*, const int*,
                                    const int*, const int*, int, double*, double*, double*) override {
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    }
    int calculateEdgeLogLikelihoodsByPartition(const int*, const int*, const int*, const int*, const int*,
                                               const int*, const int*, const int*, const int*, int, int, double*,
                                               double*, double*, double*, double*, double*) override {
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    }
    int calculateEdgeDerivatives(const int*, const int*, const int*, const int*, const int*, const int*, int,
                                 double*, double*, double*) override {
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    }
    int calculateEdgeHessian(const int*, const int*, const int*, const int*, int, const BeagleOperation*, int,
                             double*, double*) override {
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    }
    int calculateCrossProducts(const int*, const int*, const int*, const int*, const double*, int, double*,
                               double*) override {
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    }
    int calculateAdjointCrossProducts(const int*, const int*, const int*, const int*, const int*, const int,
                                      const int, int, double*, double*, const int*, const int*,
                                      const int) override {
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    }
    int calculateAdjointDerivative(const BeagleBranchOperation*, const int, const int, const int, const int,
                                   const int, double*, double*) override {
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    }

    int ensureBufferCounts(int partialsBufferCount, int matrixBufferCount, int scaleBufferCount) override;

    char* getInstanceName() override;

protected:
    bool denseMatricesOnDemand() const override { return true; }
    int denseMatrixLength() const override;
    int growDerivedPools(int newMatrixCount) override;
    int growDerivedHostArrays(int newMatrixCount) override;
    int checkSingleChild(const int*, int, int) override { return BEAGLE_SUCCESS; }
};

BEAGLE_GPU_TEMPLATE
class BeagleGPUHierarchicalImplFactory : public BeagleImplFactory {
public:
    virtual BeagleImpl* createImpl(int tipCount, int partialsBufferCount, int compactBufferCount, int stateCount,
                                   int patternCount, int eigenBufferCount, int matrixBufferCount, int categoryCount,
                                   int scaleBufferCount, int resourceNumber, int pluginResourceNumber,
                                   long long preferenceFlags, long long requirementFlags, int* errorCode);
    virtual const char* getName();
    virtual const long long getFlags();
};

}
}
}

#include "libhmsbeagle/GPU/BeagleGPUHierarchicalImpl.hpp"

#endif
