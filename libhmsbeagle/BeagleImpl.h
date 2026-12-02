/*
 *  BeagleImpl.h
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
 * @author Andrew Rambaut
 * @author Marc Suchard
 * @author Daniel Ayres
 */

#ifndef __beagle_impl__
#define __beagle_impl__

#include "libhmsbeagle/beagle.h"

#ifdef DOUBLE_PRECISION
#define REAL    double
#else
#define REAL    float
#endif

namespace beagle {

class BeagleImpl
{
public:
    virtual ~BeagleImpl(){}

    virtual int createInstance(int tipCount,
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
                               long long requirementFlags) = 0;

    virtual int getInstanceDetails(BeagleInstanceDetails* returnInfo) = 0;

    virtual int setCPUThreadCount(int threadCount) = 0;

    virtual int setTipStates(int tipIndex,
                             const int* inStates) = 0;

    virtual int setTipPartials(int tipIndex,
                               const double* inPartials) = 0;

    virtual int setPartials(int bufferIndex,
                            const double* inPartials) = 0;

	virtual int setRootPrePartials(const int* bufferIndices,
                                   const int* stateFrequenciesIndices,
                                   int count) = 0;

    virtual int getPartials(int bufferIndex,
							int scaleIndex,
                            double* outPartials) = 0;

    virtual int getPartialsBatch(const int* bufferIndices,
                                 const int* scaleIndices,
                                 int count,
                                 double* outPartials) = 0;

    virtual int setEigenDecomposition(int eigenIndex,
                                      const double* inEigenVectors,
                                      const double* inInverseEigenVectors,
                                      const double* inEigenValues) = 0;

    virtual int setStateFrequencies(int stateFrequenciesIndex,
                                  const double* inStateFrequencies) = 0;

    virtual int setCategoryWeights(int categoryWeightsIndex,
                                 const double* inCategoryWeights) = 0;

    virtual int setPatternWeights(const double* inPatternWeights) = 0;

    virtual int setPatternPartitions(int partitionCount,
                                     const int* inPatternPartitions) = 0;

    virtual int setCategoryRates(const double* inCategoryRates) = 0;

    virtual int setCategoryRatesWithIndex(int categoryRatesIndex,
                                          const double* inCategoryRates) = 0;

    virtual int setTransitionMatrix(int matrixIndex,
                                    const double* inMatrix,
                                    double paddedValue) = 0;

    virtual int setDifferentialMatrix(int matrixIndex,
                                    const double* inMatrix) = 0;

    virtual int setTransitionMatrices(const int* matrixIndices,
                                      const double* inMatrices,
                                      const double* paddedValues,
                                      int count) = 0;

    virtual int getTransitionMatrix(int matrixIndex,
                                    double* outMatrix) = 0;

	virtual int convolveTransitionMatrices(const int* firstIndices,
										   const int* secondIndices,
										   const int* resultIndices,
										   int matrixCount) = 0;

	virtual int addTransitionMatrices(const int* firstIndices,
									  const int* secondIndices,
									  const int* resultIndices,
									  int matrixCount) = 0;

	virtual int transposeTransitionMatrices(const int* inputIndices,
											const int* resultIndices,
											int matrixCount) = 0;

    virtual int updateTransitionMatrices(int eigenIndex,
                                         const int* probabilityIndices,
                                         const int* firstDerivativeIndices,
                                         const int* secondDerivativeIndices,
                                         const double* edgeLengths,
                                         int count) = 0;
    
    virtual int updateTransitionMatricesGrad(const int* probabilityIndices,
                                             const double* edgeLengths,
                                             int count) = 0;

    virtual int updateTransitionMatricesWithModelCategories(int* eigenIndices,
                                         const int* probabilityIndices,
                                         const int* firstDerivativeIndices,
                                         const int* secondDerivativeIndices,
                                         const double* edgeLengths,
                                         int count) = 0;

    virtual int updateTransitionMatricesWithMultipleModels(const int* eigenIndices,
                                                           const int* categoryRateIndices,
                                                           const int* probabilityIndices,
                                                           const int* firstDerivativeIndices,
                                                           const int* secondDerivativeIndices,
                                                           const double* edgeLengths,
                                                           int count) = 0;

    virtual int updatePartials(const int* operations,
                               int operationCount,
                               int cumulativeScalingIndex,
                               BeaglePartialsType partialsType) = 0;

	virtual int updatePrePartials(const int *operations,
                                  int count,
                                  int cumulativeScaleIndex,
                                  BeaglePartialsType partialsType) = 0;

    virtual int updatePartialsByPartition(const int* operations,
                                          int operationCount) = 0;

    virtual int updatePrePartialsByPartition(const int* operations,
                                             int operationCount,
                                             BeaglePartialsType partialsType) = 0;

    virtual int waitForPartials(const int* destinationPartials,
                                int destinationPartialsCount) = 0;

    virtual int accumulateScaleFactors(const int* scalingIndices,
									   int count,
									   int cumulativeScalingIndex) = 0;

    virtual int accumulateScaleFactorsByPartition(const int* scaleIndices,
                                                  int count,
                                                  int cumulativeScaleIndex,
                                                  int partitionIndex) = 0;

    virtual int removeScaleFactors(const int* scalingIndices,
                                     int count,
                                     int cumulativeScalingIndex) = 0;

    virtual int removeScaleFactorsByPartition(const int* scaleIndices,
                                                  int count,
                                                  int cumulativeScaleIndex,
                                                  int partitionIndex) = 0;

    virtual int resetScaleFactors(int cumulativeScalingIndex) = 0;

    virtual int resetScaleFactorsByPartition(int cumulativeScaleIndex,
                                             int partitionIndex) = 0;

    virtual int copyScaleFactors(int destScalingIndex,
                                 int srcScalingIndex) = 0;

    virtual int getScaleFactors(int srcScalingIndex,
                                 double* scaleFactors) = 0;

    virtual int calculateRootLogLikelihoods(const int* bufferIndices,
                                            const int* categoryWeightsIndices,
                                            const int* stateFrequenciesIndices,
                                            const int* scalingFactorsIndices,
                                            int count,
                                            double* outSumLogLikelihood) = 0;

    virtual int calculateRootLogLikelihoodsByPartition(const int* bufferIndices,
                                                       const int* categoryWeightsIndices,
                                                       const int* stateFrequenciesIndices,
                                                       const int* cumulativeScaleIndices,
                                                       const int* partitionIndices,
                                                       int partitionCount,
                                                       int count,
                                                       double* outSumLogLikelihoodByPartition,
                                                       double* outSumLogLikelihood) = 0;

    virtual int calculateEdgeDerivatives(const int *postBufferIndices,
                                         const int *preBufferIndices,
                                         const int *derivativeMatrixIndices,
                                         const int *categoryWeightsIndices,
                                         const int *categoryRatesIndices,
                                         const int *cumulativeScaleIndices,
                                         int count,
                                         double *outDerivatives,
                                         double *outSumDerivatives,
                                         double *outSumSquaredDerivatives) = 0;

	virtual int calculateCrossProducts(const int *postBufferIndices,
			                           const int *preBufferIndices,
			                           const int *categoryRatesIndices,
			                           const int *categoryWeightsIndices,
			                           const double *edgeLengths,
			                           int count,
			                           double *outSumDerivatives,
			                           double *outSumSquaredDerivatives) = 0;

	virtual int calculateAdjointCrossProducts(const int *postBufferIndices,
			                                  const int *preBufferIndices,
			                                  const int *eigenIndices,
			                                  const int *categoryRatesIndices,
			                                  const int *categoryWeightsIndices,
			                                  const int rootPostOrderIndex,
			                                  const int stateFrequenciesIndex,
			                                  int count,
			                                  double *outSumDerivatives,
			                                  double *outSumSquaredDerivatives,
			                                  const int *postScaleIndices = nullptr,
			                                  const int *preScaleIndices = nullptr,
			                                  const int cumulativeScaleIndex = BEAGLE_OP_NONE) = 0;

    virtual int calculateAdjointDerivative(const BeagleBranchOperation *operations,
                                           const int categoryRatesIndex,
                                           const int categoryWeightsIndex,
                                           const int rootPostOrderIndex,
                                           const int stateFrequenciesIndex,
                                           const int operationCount,
                                           double *outSumDerivatives,
                                           double *outSumSquaredDerivatives) = 0;

    virtual int calculateEdgeLogLikelihoods(const int* parentBufferIndices,
                                            const int* childBufferIndices,
                                            const int* probabilityIndices,
                                            const int* firstDerivativeIndices,
                                            const int* secondDerivativeIndices,
                                            const int* categoryWeightsIndices,
                                            const int* stateFrequenciesIndices,
                                            const int* scalingFactorsIndices,
                                            int count,
                                            double* outSumLogLikelihood,
                                            double* outSumFirstDerivative,
                                            double* outSumSecondDerivative) = 0;

    virtual int calculateEdgeLogLikelihoodsByPartition(const int* parentBufferIndices,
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
                                                       double* outSumSecondDerivative) = 0;

    virtual int getLogLikelihood(double* outSumLogLikelihood) = 0;

    virtual int getDerivatives(double* outSumFirstDerivative,
                               double* outSumSecondDerivative) = 0;

    virtual int getSiteLogLikelihoods(double* outLogLikelihoods) = 0;

    virtual int getSiteDerivatives(double* outFirstDerivatives,
                                   double* outSecondDerivatives) = 0;

    // see beagleEnsureBufferCounts; implementations that cannot grow keep this default
    virtual int ensureBufferCounts(int partialsBufferCount, int matrixBufferCount, int scaleBufferCount) {
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    }

	virtual int updateBastaPartials(const int* operations,
	     							int operationCount,
	     							const int* intervals,
	     							int intervalCount,
                                    int populationSizesIndex,
                                    int coalescentIndex) = 0;
    
    virtual int updateBastaPartialsGrad(const int* operations,
	     							int operationCount,
	     							const int* intervals,
	     							int intervalCount,
                                    int populationSizesIndex,
                                    int coalescentIndex) = 0;
                                   
	virtual int accumulateBastaPartials(const int* operations,
	     				  			    int operationCount,
	     				  			    const int* segments,
	     				  			    int segmentCount,
                                        const double* intervalLengths,
                                        const int populationSizesIndex,
                                        int coalescentIndex,
                                        double* out) = 0;
    virtual int accumulateBastaPartialsGrad(const int* operations,
	     				  			    int operationCount,
	     				  			    const int* segments,
	     				  			    int segmentCount,
                                        const double* intervalLengths,
                                        const int populationSizesIndex,
                                        int coalescentIndex,
                                        int eigenIndex,
                                        int partialAdjointBufferBase,
                                        int matrixAdjointBufferBase,
                                        double* popSizeGradOut,
                                        double* out) = 0;

    virtual int uploadBastaSlabMetadata(const int* packed,
                                        int packedLen) = 0;

    virtual int getBastaSlabConstants(int* opsPerBlock,
                                      int* indexOffsetPat) = 0;

    virtual int allocateBastaBuffers(int bufferCount,
                                     int bufferLength,
                                     int partialsCount,
                                     int initial,
                                     int numThreads) = 0;

    virtual int allocateBastaGradBuffers(int partialsCount) = 0;

    virtual int getBastaBuffer(int bufferIndex,
                               double* out) = 0;

    virtual int accumulateEigenBasisGradient(int eigenIndex,
                                             int matrixAdjointBufferBase,
                                             const double* branchLengths,
                                             int matrixCount,
                                             int hasComplexEigenvalues,
                                             double* outRateGradient) = 0;
                                   
    // BASTA population-size buffers (beagleSetBastaPopulationSizes and the two below); appended, so that the
    // existing slots keep their places
    virtual int setBastaPopulationSizes(const double* combinedSizesIntegrals,
                                        int requiredStorageSize) = 0;

    virtual int setBastaPopulationSizesBuffer(const double* combinedSizesIntegrals,
                                              int requiredStorageSize,
                                              int bufferIndex) = 0;

    virtual int setCurrentPopulationSizeBuffer(int bufferIndex) = 0;

    // the BASTA functions with 9-integer operations (BEAGLE_BASTA_OP_COUNT_V5), whose population sizes come from the
    // current population-size buffer
    virtual int updateBastaPartials_v5(const int* operations,
                                       int operationCount,
                                       const int* intervals,
                                       int intervalCount,
                                       int populationSizesIndex,
                                       int coalescentIndex) = 0;

    virtual int updateBastaPartialsGrad_v5(const int* operations,
                                           int operationCount,
                                           const int* intervals,
                                           int intervalCount,
                                           int populationSizesIndex,
                                           int coalescentIndex) = 0;

    virtual int accumulateBastaPartials_v5(const int* operations,
                                           int operationCount,
                                           const int* segments,
                                           int segmentCount,
                                           const double* intervalLengths,
                                           const int populationSizesIndex,
                                           int coalescentIndex,
                                           double* out) = 0;

    virtual int accumulateBastaPartialsGrad_v5(const int* operations,
                                               int operationCount,
                                               const int* segments,
                                               int segmentCount,
                                               const double* intervalLengths,
                                               const int populationSizesIndex,
                                               int coalescentIndex,
                                               int eigenIndex,
                                               int partialAdjointBufferBase,
                                               int matrixAdjointBufferBase,
                                               double* popSizeGradOut,
                                               double* out) = 0;

    // Hessian of log L with respect to every branch (beagleCalculateEdgeHessian). Implementations that do not
    // override it refuse without writing anything.
    virtual int calculateEdgeHessian(const int* postBufferIndices,
                                     const int* preBufferIndices,
                                     const int* derivativeMatrixIndices,
                                     const int* categoryWeightsIndices,
                                     int count,
                                     const BeagleOperation* preOrderOperations,
                                     int operationCount,
                                     double* outSumDerivatives,
                                     double* outHessian) {
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    }

    virtual int allocateMtbdBuffers(int extinctionPointCapacity,
                                    int tableNodeCapacity,
                                    int operationCapacity,
                                    double cellRateTime,
                                    double blockRateTime,
                                    int tableReadOrder,
                                    int magnusOrder,
                                    const MtbdTableIndexPlan* plan) = 0;

    virtual int updateMtbdTable(const MtbdExtinctionGrid* grid,
                                const double* pieceAges,
                                const int* pieceSteps,
                                const int* pieceEpochs,
                                const double* changeTimes,
                                const MtbdRateBuffers* rates) = 0;

    virtual int updateMtbdPartials(const int* operations,
                                   int operationCount,
                                   const double* opAges,
                                   const MtbdRateBuffers* rates) = 0;

    virtual int updateMtbdPartialsIncremental(const int* operations,
                                              int operationCount,
                                              const double* opAges,
                                              const int* trees,
                                              int treeCount,
                                              const double* treeAges,
                                              const int* nodeRows,
                                              const MtbdRateBuffers* rates,
                                              double* outTreeLogLikelihoods) = 0;

    virtual int accumulateMtbdPartials(const int* operations,
                                       int operationCount,
                                       const int* trees,
                                       int treeCount,
                                       const double* treeAges,
                                       const MtbdRateBuffers* rates,
                                       double* outTreeLogLikelihoods) = 0;

    virtual int accumulateMtbdPartialsGrad(const int* operations,
                                           int operationCount,
                                           const int* trees,
                                           int treeCount,
                                           const double* treeAges,
                                           const MtbdRateBuffers* rates,
                                           int partialAdjointBufferBase,
                                           int matrixAdjointBufferBase,
                                           double* treeRateGradients) = 0;

    virtual int updateMtbdFlowCellsGrad(const MtbdRateBuffers* rates,
                                        int matrixAdjointBufferBase,
                                        double* rateGradient) = 0;

    virtual int updateMtbdExtinctionGrad(const MtbdRateBuffers* rates,
                                         double* rateGradient) = 0;

    virtual int getMtbdBuffer(int bufferIndex,
                              double* out) = 0;

    virtual int setMtbdBuffer(int bufferIndex,
                              const double* in) = 0;

//protected:
    int resourceNumber;
};

class BeagleImplFactory {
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
                                   int* errorCode) = 0; // pure virtual

    virtual const char* getName() = 0; // pure virtual

    virtual const long long getFlags() = 0; // pure virtual
};

} // end namespace beagle

#endif // __beagle_impl__
