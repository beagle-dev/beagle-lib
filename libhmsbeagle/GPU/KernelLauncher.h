/*
 *
 * Copyright 2009 Phylogenetic Likelihood Working Group
 *
 * This file is part of BEAGLE.
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 *
 * @brief GPU kernel launcher
 *
 * @author Marc Suchard
 * @author Daniel Ayres
 */

#ifndef __KernelLauncher__
#define __KernelLauncher__

#ifdef HAVE_CONFIG_H
#include "libhmsbeagle/config.h"
#endif

#include "libhmsbeagle/GPU/GPUImplDefs.h"
#include "libhmsbeagle/GPU/GPUInterface.h"

#ifdef CUDA
	namespace cuda_device {
#elif defined(FW_TINYGPU)
	namespace tinygpu_device {
#elif defined(FW_METAL)
	namespace metal_device {
#else
	namespace opencl_device {
#endif

class KernelLauncher {

private:
    GPUInterface* gpu;

    GPUFunction fMatrixConvolution;
    GPUFunction fMatrixTranspose;
    GPUFunction fMatrixMulADBMulti;
    GPUFunction fMatrixMulADB;
    GPUFunction fMatrixMulADBFirstDeriv;
    GPUFunction fMatrixMulADBSecondDeriv;

    GPUFunction fPartialsPartialsByPatternBlockCoherentMulti;
    GPUFunction fPartialsPartialsByPatternBlockCoherentPartition;
    GPUFunction fPartialsPartialsByPatternBlockCoherent;
//    GPUFunction fPartialsPartialsByPatternBlockCoherentTensorCores;
    GPUFunction fPartialsPartialsByPatternBlockFixedScalingMulti;
    GPUFunction fPartialsPartialsByPatternBlockFixedScalingPartition;
    GPUFunction fPartialsPartialsByPatternBlockFixedScaling;
    GPUFunction fPartialsPartialsByPatternBlockAutoScaling;
    GPUFunction fPartialsPartialsByPatternBlockCheckScaling;
    GPUFunction fPartialsPartialsByPatternBlockFixedCheckScaling;
	GPUFunction fPartialsPartialsEdgeFirstDerivatives;
	GPUFunction fPartialsStatesEdgeFirstDerivatives;
	GPUFunction fPartialsPartialsCrossProducts;
	GPUFunction fPartialsStatesCrossProducts;
	GPUFunction fMultipleNodeSiteReduction;
	GPUFunction fMultipleNodeSiteSquaredReduction;
	GPUFunction fPartialsPartialsGrowing;
//    GPUFunction fPartialsPartialsGrowingTensorCores;
	GPUFunction fPartialsStatesGrowing;
    GPUFunction fPartialsPartialsGrowingSpectral;
    GPUFunction fPartialsStatesGrowingSpectral;
    GPUFunction fPartialsPartialsGrowingTopSpectral;
    GPUFunction fPartialsStatesGrowingTopSpectral;
    GPUFunction fPartialsPartialsGrowingTopRootSpectral;
    GPUFunction fPartialsStatesGrowingTopRootSpectral;
    /* degree 2 (one child), spectral: post-order, NoScale and FixedScale, and pre-order (BOTTOM and TOP) */
    GPUFunction fPartialsDegree2NoScaleSpectral;
    GPUFunction fPartialsDegree2FixedScaleSpectral;
    GPUFunction fStatesDegree2NoScaleSpectral;
    GPUFunction fStatesDegree2FixedScaleSpectral;
    GPUFunction fPartialsDegree2GrowingSpectral;
    GPUFunction fPartialsDivideSpectral;
    /* level-batched traversals, more than 4 states: post-order, and pre-order BOTTOM, TOP and TOP at the root */
    GPUFunction fPruningLevel;
    GPUFunction fGrowingLevel;
    GPUFunction fGrowingTopLevel;
    GPUFunction fGrowingTopRootLevel;

    /* Adjoint cross-product kernel — generic N-state, merged single launch
     * (see STATUS.md/TODO.md — supersedes earlier two-phase, fused, and
     * bucketed designs, all verified and benchmarked before removal) */
    GPUFunction fAdjointMergedN;
    GPUFunction fAdjointLowRankPrepN;
    GPUFunction fAdjointLowRankSlabN;
    GPUFunction fAdjointLowRankReduceN;
    /* Adjoint cross-product kernel — 4-state, merged single launch */
    GPUFunction fAdjointMerged4;
    // the edge Hessian (kernelsAll.cu; double-precision CUDA modules), 0 where the module lacks them
    GPUFunction fHessianZero, fHessianBranch, fHessianBranchSites, fHessianSlotSums, fHessianNode,
                fHessianChildDots, fHessianWalk, fHessianGemm, fHessianOuter, fHessianBeta, fHessianAssemble;
    GPUFunction fHessianChain, fHessianChainReduce; // modules of 4, 16, 32 and 48 padded states only; 0 elsewhere
    bool kHessianChainX;                            // fHessianChain is kernelHessianChainX
    /* the rescaled branches' site log likelihoods for either merged adjoint kernel */
    GPUFunction fAdjointScaledSiteLogLk;
    GPUFunction fStatesPartialsByPatternBlockCoherentMulti;
    GPUFunction fStatesPartialsByPatternBlockCoherentPartition;
    GPUFunction fStatesPartialsByPatternBlockCoherent;
    GPUFunction fStatesPartialsByPatternBlockFixedScalingMulti;
    GPUFunction fStatesPartialsByPatternBlockFixedScalingPartition;
    GPUFunction fStatesPartialsByPatternBlockFixedScaling;
    GPUFunction fStatesStatesByPatternBlockCoherentMulti;
    GPUFunction fStatesStatesByPatternBlockCoherentPartition;
    GPUFunction fStatesStatesByPatternBlockCoherent;
    GPUFunction fStatesStatesByPatternBlockFixedScalingMulti;
    GPUFunction fStatesStatesByPatternBlockFixedScalingPartition;
    GPUFunction fStatesStatesByPatternBlockFixedScaling;
    GPUFunction fPartialsPartialsEdgeLikelihoods;
    GPUFunction fPartialsPartialsEdgeLikelihoodsByPartition;
    GPUFunction fPartialsPartialsEdgeLikelihoodsSecondDeriv;
    GPUFunction fStatesPartialsEdgeLikelihoods;
    GPUFunction fStatesPartialsEdgeLikelihoodsByPartition;
    GPUFunction fStatesPartialsEdgeLikelihoodsSecondDeriv;

    GPUFunction fIntegrateLikelihoodsDynamicScaling;
    GPUFunction fIntegrateLikelihoodsDynamicScalingPartition;
    GPUFunction fIntegrateLikelihoodsDynamicScalingSecondDeriv;
    GPUFunction fAccumulateFactorsDynamicScaling;
    GPUFunction fAccumulateFactorsDynamicScalingByPartition;
    GPUFunction fAccumulateFactorsAutoScaling;
    GPUFunction fRemoveFactorsDynamicScaling;
    GPUFunction fRemoveFactorsDynamicScalingByPartition;
    GPUFunction fResetFactorsDynamicScalingByPartition;
#ifdef FW_TINYGPU
    GPUFunction fCopyFactors;
    GPUFunction fLevelScaleFactors;   // RAW or LOG scalers, as fRemoveFactorsDynamicScaling
#endif
    GPUFunction fPartialsDynamicScaling;
    GPUFunction fPartialsDynamicScalingByPartition;
    GPUFunction fPartialsDynamicScalingAccumulate;
    GPUFunction fPartialsDynamicScalingAccumulateByPartition;
    GPUFunction fPartialsDynamicScalingAccumulateDifference;
    GPUFunction fPartialsDynamicScalingAccumulateReciprocal;
    GPUFunction fPartialsDynamicScalingSlow;
    GPUFunction fIntegrateLikelihoods;
    GPUFunction fIntegrateLikelihoodsPartition;
    GPUFunction fIntegrateLikelihoodsSecondDeriv;
	  GPUFunction fIntegrateLikelihoodsMulti;
	  GPUFunction fIntegrateLikelihoodsFixedScaleMulti;
    GPUFunction fIntegrateLikelihoodsAutoScaling;

    GPUFunction fSumSites1;
    GPUFunction fSumSites1Partition;
    GPUFunction fSumSites2;
    GPUFunction fSumSites3;

	GPUFunction fInnerBastaPartialsCoalescent;
	GPUFunction fReduceWithinIntervalMerged;
	GPUFunction fReduceWithinIntervalMergedSlab;
	GPUFunction fReduceAcrossInterval;
	GPUFunction fReduceAcrossInterval_v5;
    GPUFunction fReorderPatterns;

	GPUFunction fComputeHazardAdjoints;
	GPUFunction fAdjointBastaPartials;
	GPUFunction fTiledBatchGemmABt;
	GPUFunction fTiledBatchGemmAtB;
	GPUFunction fReduceMatrices;
	GPUFunction fApplyComplexLoewnerInPlace;
	GPUFunction fLoewnerExpPrecompute;
	GPUFunction fApplyComplexLoewnerInPlacePrecomp;
	GPUFunction fTiledSingleGemmAtB;
	GPUFunction fTiledSingleGemmABt;
	GPUFunction fAccumulateMatrixAdjoints;
	GPUFunction fAccumulateMatrixAdjointsSlabEigen;
#ifdef CUDA
	GPUFunction fMtbdPartialsGradSeeds;
	GPUFunction fMtbdForwardTips;
	GPUFunction fMtbdReverseTips;
	GPUFunction fMtbdAdjointRows;
	GPUFunction fMtbdCopy;
	GPUFunction fMtbdCopyList;
	GPUFunction fMtbdRatesRead;
	GPUFunction fMtbdRatesSame;
	GPUFunction fMtbdForwardSteps;
	GPUFunction fMtbdLogNorms;
	GPUFunction fMtbdStems;
	GPUFunction fMtbdReverseSteps;
	GPUFunction fMtbdTreeGradients;
	GPUFunction fMtbdTableUpload;
	GPUFunction fMtbdTableReads;
	GPUFunction fMtbdCellExponents;
	GPUFunction fMtbdCellExponentials;
	GPUFunction fMtbdTableChains;
	GPUFunction fMtbdTableLevels;
	GPUFunction fMtbdGatheredLevels;
	GPUFunction fMtbdTableNodesGrad;
	GPUFunction fMtbdTableChainGrad;
	GPUFunction fMtbdTableCellsGrad;
	GPUFunction fMtbdCellExponentialsGrad;
	GPUFunction fMtbdMagnusGrad;
	GPUFunction fMtbdSinkCalls;
	GPUFunction fMtbdSinkDeposit;
	GPUFunction fMtbdSinkSums;
	GPUFunction fMtbdSinkTotals;
	GPUFunction fMtbdStepStages;
	GPUFunction fMtbdCostateFlush;
	GPUFunction fMtbdCostateSegments;
	GPUFunction fMtbdCostateMerge;
	GPUFunction fMtbdCostateScan;
	GPUFunction fMtbdCostateStages;
	GPUFunction fMtbdCostateRates;
	GPUFunction fMtbdCostateTotals;
#endif


	GPUFunction fProjectPartialsToEigenbasis;
	GPUFunction fProjectHazardsToEigen;
	GPUFunction fCoalescentSlab;

	GPUFunction fAdjointBranchSlabLocal;
	GPUFunction fAdjointBranchSlabSpinePerBranch;
	GPUFunction fAdjointBranchSlabApply;

	GPUFunction fForwardBranchSlab;
	GPUFunction fForwardCoalescentSlab;

    Dim3Int bgTransitionProbabilitiesBlock;
    Dim3Int bgTransitionProbabilitiesGrid;
    Dim3Int bgPeelingBlock;
    Dim3Int bgPeelingGrid;
    Dim3Int bgSpectralPeelingBlock;
    Dim3Int bgSpectralPeelingGrid;
	Dim3Int bgDerivativeBlock;
	Dim3Int bgDerivativeGrid;
    Dim3Int bgLikelihoodBlock;
    Dim3Int bgLikelihoodGrid;
    Dim3Int bgAccumulateBlock;
    Dim3Int bgAccumulateGrid;
    Dim3Int bgScaleBlock;
    Dim3Int bgScaleGrid;
    Dim3Int bgSumSitesBlock;
    Dim3Int bgSumSitesGrid;
    Dim3Int bgReorderPatternsBlock;
    Dim3Int bgReorderPatternsGrid;
	Dim3Int bgMultiNodeSumBlock;
	Dim3Int bgMultiNodeSumGrid;
	Dim3Int bgCrossProductBlock;
	Dim3Int bgCrossProductGrid;
	Dim3Int bgBastaPeelingBlock;
	Dim3Int bgBastaPeelingGrid;
	Dim3Int bgBastaReductionBlock;
	Dim3Int bgBastaReductionGrid;
	Dim3Int bgBastaPreBlock;
	Dim3Int bgBastaPreGrid;
	Dim3Int bgBastaSumBlock;
	Dim3Int bgBastaSumGrid;
	Dim3Int bgAdjointBastaPeelingBlock;
	Dim3Int bgAdjointBastaPeelingGrid;
	Dim3Int bgHazardAdjointBlock;
	Dim3Int bgEigenTileBlock;
	Dim3Int bgReduceBlock;
	Dim3Int bgCoalescentSlabBlock;
	Dim3Int bgPartialProjectBlock;
	Dim3Int bgHazardEigenBlock;
	Dim3Int bgSlabSegLocalBlock;
	Dim3Int bgSlabSegApplyBlock;
#ifdef CUDA
	Dim3Int bgMtbdTileBlock;
	Dim3Int bgMtbdNodesGradBlock;
	unsigned int kMtbdTileEdge;
	unsigned int kMtbdNodesGradTileEdge;
#endif


    unsigned int kPaddedStateCount;
    unsigned int kCategoryCount;
    unsigned int kPatternCount;
    unsigned int kUnpaddedPatternCount;
    unsigned int kPartialsStride;   // elements from one buffer of the partials pool to the next, and of the states pool
    unsigned int kStatesStride;
    unsigned int kPatternBlockSize;
    unsigned int kMatrixBlockSize;
    unsigned int kSlowReweighing;
    unsigned int kMultiplyBlockSize;
	unsigned int kSumIntervalBlockSize;
	unsigned int kSlabOpsPerBlock;
	unsigned int kSumAcrossBlockSize;
    unsigned int kSumSitesBlockSize;
    unsigned int kAdjointBlockSizeN;
    long long kFlags;
    bool kCPUImplementation;
    bool kAdjoint;   // the adjoint kernels are in the module
    bool kHessian;        // the edge Hessian's kernels are loaded and fit the device (supportsHessian)
    bool kHessianLoaded;  // supportsHessian has looked for them
    bool kAppleCPUImplementation;


public:
    bool supportsAdjoint() const { return kAdjoint; }
    // the edge Hessian's kernels are present and fit the device; loads them at the first call
    bool supportsHessian();

    KernelLauncher(GPUInterface* inGpu);

    // for the kernels whose queues hold the pools' slots
    void SetPoolStrides(unsigned int partials, unsigned int states) { kPartialsStride = partials; kStatesStride = states; }

    ~KernelLauncher();

    // void SetupPartitioningKernelGrid(unsigned int partitionBlockCount);

// Kernel links

    void ReorderPatterns(GPUPtr dPartials,
                         GPUPtr dStates,
                         GPUPtr dStatesSort,
                         GPUPtr dTipSlots,
                         GPUPtr dTipTypes,
                         GPUPtr dPatternsNewOrder,
                         GPUPtr dPatternWeights,
                         GPUPtr dPatternWeightsSort,
                         int    patternCount,
                         int    paddedPatternCount,
                         int    tipCount);

    void ConvolveTransitionMatrices(GPUPtr dMatrices,
                          GPUPtr dPtrQueue,
                          unsigned int totalMatrixCount);

    void TransposeTransitionMatrices(GPUPtr dMatrices,
    								 GPUPtr dPtrQueue,
    								 unsigned int totalMatrixCount);

    void GetTransitionProbabilitiesSquareMulti(GPUPtr dMatrices,
                                               GPUPtr dPtrQueue,
                                               GPUPtr dEvec,
                                               GPUPtr dIevc,
                                               GPUPtr dEigenValues,
                                               GPUPtr distanceQueue,
                                               unsigned int totalMatrix);

    void GetTransitionProbabilitiesSquare(GPUPtr dMatrices,
                                          GPUPtr dPtrQueue,
                                          GPUPtr dEvec,
                                          GPUPtr dIevc,
                                          GPUPtr dEigenValues,
                                          GPUPtr distanceQueue,
                                          unsigned int totalMatrix);

    void GetTransitionProbabilitiesSquareFirstDeriv(GPUPtr dMatrices,
                                                    GPUPtr dPtrQueue,
                                                     GPUPtr dEvec,
                                                     GPUPtr dIevc,
                                                     GPUPtr dEigenValues,
                                                     GPUPtr distanceQueue,
                                                     unsigned int totalMatrix);

    void GetTransitionProbabilitiesSquareSecondDeriv(GPUPtr dMatrices,
                                                     GPUPtr dPtrQueue,
                                          GPUPtr dEvec,
                                          GPUPtr dIevc,
                                          GPUPtr dEigenValues,
                                          GPUPtr distanceQueue,
                                          unsigned int totalMatrix);

    void PartialsPartialsPruningDynamicCheckScaling(GPUPtr partials1,
                                                    GPUPtr partials2,
                                                    GPUPtr partials3,
                                                    GPUPtr matrices1,
                                                    GPUPtr matrices2,
                                                    int writeScalingIndex,
                                                    int readScalingIndex,
                                                    int cumulativeScalingIndex,
                                                    GPUPtr* dScalingFactors,
                                                    GPUPtr* dScalingFactorsMaster,
                                                    unsigned int patternCount,
                                                    unsigned int categoryCount,
                                                    int doRescaling,
                                                    int* hRescalingTrigger,
                                                    GPUPtr dRescalingTrigger,
                                                    int sizeReal);

    void PartialsPartialsPruningMulti(GPUPtr partials,
                                      GPUPtr matrices,
                                      GPUPtr scalingFactors,
                                      GPUPtr ptrOffsets,
                                      unsigned int patternCount,
                                      int gridStartOp,
                                      int gridSize,
                                      int doRescaling);

    void PartialsPartialsPruningDynamicScaling(GPUPtr partials1,
                                               GPUPtr partials2,
                                               GPUPtr partials3,
                                               GPUPtr matrices1,
                                               GPUPtr matrices2,
                                               GPUPtr scalingFactors,
                                               GPUPtr cumulativeScaling,
                                               unsigned int startPattern,
                                               unsigned int endPattern,
                                               unsigned int patternCount,
                                               unsigned int categoryCount,
                                               int doRescaling,
                                               int streamIndex,
                                               int waitIndex);

    void StatesPartialsPruningMulti(GPUPtr states,
                                    GPUPtr partials,
                                    GPUPtr matrices,
                                    GPUPtr scalingFactors,
                                    GPUPtr ptrOffsets,
                                    unsigned int patternCount,
                                    int gridStartOp,
                                    int gridSize,
                                    int doRescaling);

    void StatesPartialsPruningDynamicScaling(GPUPtr states1,
                                             GPUPtr partials2,
                                             GPUPtr partials3,
                                             GPUPtr matrices1,
                                             GPUPtr matrices2,
                                             GPUPtr scalingFactors,
                                             GPUPtr cumulativeScaling,
                                             unsigned int startPattern,
                                             unsigned int endPattern,
                                             unsigned int patternCount,
                                             unsigned int categoryCount,
                                             int doRescaling,
                                             int streamIndex,
                                             int waitIndex);

    void StatesStatesPruningMulti(GPUPtr states,
                                  GPUPtr partials,
                                  GPUPtr matrices,
                                  GPUPtr scalingFactors,
                                  GPUPtr ptrOffsets,
                                  unsigned int patternCount,
                                  int gridStartOp,
                                  int gridSize,
                                  int doRescaling);

    void StatesStatesPruningDynamicScaling(GPUPtr states1,
                                           GPUPtr states2,
                                           GPUPtr partials3,
                                           GPUPtr matrices1,
                                           GPUPtr matrices2,
                                           GPUPtr scalingFactors,
                                           GPUPtr cumulativeScaling,
                                           unsigned int startPattern,
                                           unsigned int endPattern,
                                           unsigned int patternCount,
                                           unsigned int categoryCount,
                                           int doRescaling,
                                           int streamIndex,
                                           int waitIndex);

    void PartialsPartialsPruningSpectral(GPUPtr partials1,
                                          GPUPtr partials2,
                                          GPUPtr partials3,
                                          GPUPtr ievc1, GPUPtr evec1,
                                          GPUPtr eigenValues1, GPUPtr distances1,
                                          GPUPtr ievc2, GPUPtr evec2,
                                          GPUPtr eigenValues2, GPUPtr distances2,
                                          GPUPtr scalingFactors,
                                          GPUPtr cumulativeScaling,
                                          unsigned int patternCount,
                                          unsigned int categoryCount,
                                          int doRescaling,
                                          int streamIndex,
                                          int waitIndex);

    void StatesPartialsPruningSpectral(GPUPtr states1,
                                        GPUPtr partials2,
                                        GPUPtr partials3,
                                        GPUPtr ievc1, GPUPtr evec1,
                                        GPUPtr eigenValues1, GPUPtr distances1,
                                        GPUPtr ievc2, GPUPtr evec2,
                                        GPUPtr eigenValues2, GPUPtr distances2,
                                        GPUPtr scalingFactors,
                                        GPUPtr cumulativeScaling,
                                        unsigned int patternCount,
                                        unsigned int categoryCount,
                                        int doRescaling,
                                        int streamIndex,
                                        int waitIndex);

    void StatesStatesPruningSpectral(GPUPtr states1,
                                      GPUPtr states2,
                                      GPUPtr partials3,
                                      GPUPtr ievc1, GPUPtr evec1,
                                      GPUPtr eigenValues1, GPUPtr distances1,
                                      GPUPtr ievc2, GPUPtr evec2,
                                      GPUPtr eigenValues2, GPUPtr distances2,
                                      GPUPtr scalingFactors,
                                      GPUPtr cumulativeScaling,
                                      unsigned int patternCount,
                                      unsigned int categoryCount,
                                      int doRescaling,
                                      int streamIndex,
                                      int waitIndex);

    /* Degree 2 (child 2 BEAGLE_OP_NONE): partials3 = P_1 x_1, clamped at zero. A single child never gets AUTO's
     * doRescaling 2: AUTO leaves it unscaled, as the CPU does */
    void PartialsDegree2PruningSpectral(GPUPtr partials1,
                                        GPUPtr partials3,
                                        GPUPtr ievc1, GPUPtr evec1,
                                        GPUPtr eigenValues1, GPUPtr distances1,
                                        GPUPtr scalingFactors,
                                        GPUPtr cumulativeScaling,
                                        unsigned int patternCount,
                                        unsigned int categoryCount,
                                        int doRescaling,
                                        int streamIndex,
                                        int waitIndex);

    void StatesDegree2PruningSpectral(GPUPtr states1,
                                      GPUPtr partials3,
                                      GPUPtr ievc1, GPUPtr evec1,
                                      GPUPtr eigenValues1, GPUPtr distances1,
                                      GPUPtr scalingFactors,
                                      GPUPtr cumulativeScaling,
                                      unsigned int patternCount,
                                      unsigned int categoryCount,
                                      int doRescaling,
                                      int streamIndex,
                                      int waitIndex);

	void PartialsStatesGrowing(GPUPtr partials1,
                               GPUPtr partials2,
                               GPUPtr partials3,
                               GPUPtr matrices1,
                               GPUPtr matrices2,
                               GPUPtr scalingFactors,
                               int fixedScale,
                               unsigned int patternCount,
                               unsigned int categoryCount,
                               int sizeReal);

    void PartialsPartialsGrowing(GPUPtr partials1,
                                 GPUPtr partials2,
                                 GPUPtr partials3,
                                 GPUPtr matrices1,
                                 GPUPtr matrices2,
                                 GPUPtr scalingFactors,
                                 int fixedScale,
                                 unsigned int patternCount,
                                 unsigned int categoryCount,
                                 int sizeReal);

    /* Spectral Growing (pre-order) launchers. The parent's partials (partials1) go
     * backward through branch 1 (evecT1 = dEvecT, ievcT1 = dIevcT), the sibling
     * forward through branch 2 (ievc2 = dIevc, evec2 = dEvec).
     * Bottom:         dest = P_1^T (p_par ⊙ P_2 c_sib)   — chained.
     * Top NotRoot:    dest = (P_1^T p_par) ⊙ (P_2 c_sib) — two products + Hadamard.
     * Top Root PP/PS: dest = p_root ⊙ (P_2 c_sib)        — sibling only. */
    void PartialsPartialsGrowingSpectral(GPUPtr partials1,
                                         GPUPtr partials2,
                                         GPUPtr partials3,
                                         GPUPtr evecT1, GPUPtr ievcT1,
                                         GPUPtr eigenValues1, GPUPtr distances1,
                                         GPUPtr ievc2, GPUPtr evec2,
                                         GPUPtr eigenValues2, GPUPtr distances2,
                                         unsigned int patternCount,
                                         unsigned int categoryCount);

    void PartialsStatesGrowingSpectral(GPUPtr partials1,
                                       GPUPtr states2,
                                       GPUPtr partials3,
                                       GPUPtr evecT1, GPUPtr ievcT1,
                                       GPUPtr eigenValues1, GPUPtr distances1,
                                       GPUPtr ievc2, GPUPtr evec2,
                                       GPUPtr eigenValues2, GPUPtr distances2,
                                       unsigned int patternCount,
                                       unsigned int categoryCount);

    void PartialsPartialsGrowingSpectralTop(GPUPtr partials1,
                                            GPUPtr partials2,
                                            GPUPtr partials3,
                                            GPUPtr evecT1, GPUPtr ievcT1,
                                            GPUPtr eigenValues1, GPUPtr distances1,
                                            GPUPtr ievc2, GPUPtr evec2,
                                            GPUPtr eigenValues2, GPUPtr distances2,
                                            unsigned int patternCount,
                                            unsigned int categoryCount);

    void PartialsStatesGrowingSpectralTop(GPUPtr partials1,
                                          GPUPtr states2,
                                          GPUPtr partials3,
                                          GPUPtr evecT1, GPUPtr ievcT1,
                                          GPUPtr eigenValues1, GPUPtr distances1,
                                          GPUPtr ievc2, GPUPtr evec2,
                                          GPUPtr eigenValues2, GPUPtr distances2,
                                          unsigned int patternCount,
                                          unsigned int categoryCount);

    void PartialsPartialsGrowingSpectralTopRoot(GPUPtr partials1,
                                                GPUPtr partials2,
                                                GPUPtr partials3,
                                                GPUPtr ievc2, GPUPtr evec2,
                                                GPUPtr eigenValues2, GPUPtr distances2,
                                                unsigned int patternCount,
                                                unsigned int categoryCount);

    void PartialsStatesGrowingSpectralTopRoot(GPUPtr partials1,
                                              GPUPtr states2,
                                              GPUPtr partials3,
                                              GPUPtr ievc2, GPUPtr evec2,
                                              GPUPtr eigenValues2, GPUPtr distances2,
                                              unsigned int patternCount,
                                              unsigned int categoryCount);

    /* Degree 2 (no sibling), BOTTOM and TOP alike: dest = P_1^T p_par, clamped at zero */
    void PartialsDegree2GrowingSpectral(GPUPtr partials1,
                                        GPUPtr partials3,
                                        GPUPtr evecT1, GPUPtr ievcT1,
                                        GPUPtr eigenValues1, GPUPtr distances1,
                                        unsigned int patternCount,
                                        unsigned int categoryCount);

    /* partials3 divided by the patterns' scale factors (a pre-order operation's, after its own launch) */
    void PartialsDivideSpectral(GPUPtr partials3,
                                GPUPtr scalingFactors,
                                unsigned int patternCount);

    /* Level-batched traversals (more than 4 states): records queueStart to queueStart + opCount - 1 of levelQueue
     * (SPECTRAL_LEVEL_QUEUE_STRIDE, GPUImplDefs.h), one operation each, as one grid. NoScale or
     * FixedScale by record; post-order, or pre-order BOTTOM, TOP, or TOP at the root (isRoot). A missing states or scale pool may be
     * any buffer: the records that would read it do not exist. More than kLevelMaxGridZ operations (CUDA's largest
     * grid.z) go as several launches. */
    static const int kLevelMaxGridZ = 65535;
    void PruningLevelSpectral(GPUPtr partialsOrigin,
                              GPUPtr statesOrigin,
                              GPUPtr ievcOrigin, GPUPtr evecOrigin,
                              GPUPtr evalOrigin, GPUPtr distOrigin,
                              GPUPtr scaleOrigin,
                              GPUPtr levelQueue,
                              int queueStart,
                              int opCount,
                              unsigned int patternCount);

    void GrowingLevelSpectral(bool isTop, bool isRoot,
                              GPUPtr partialsOrigin,
                              GPUPtr statesOrigin,
                              GPUPtr evecTOrigin, GPUPtr ievcTOrigin,
                              GPUPtr ievcOrigin, GPUPtr evecOrigin,
                              GPUPtr evalOrigin, GPUPtr distOrigin,
                              GPUPtr scaleOrigin,
                              GPUPtr levelQueue,
                              int queueStart,
                              int opCount,
                              unsigned int patternCount);

    /* Adjoint cross-product launchers — merged single launch covers every
     * branch in a call at once (grid spans branchCount), isStates/isAllReal
     * read per-block from a device offset-queue rather than selecting among
     * kernel functions. See STATUS.md/TODO.md for the earlier per-branch/
     * two-phase/fused/bucketed designs these superseded. */
    void AdjointCrossProductMergedSpectral4(GPUPtr partialsOrigin,
                                            GPUPtr statesOrigin,
                                            GPUPtr evecTOrigin,
                                            GPUPtr ievcOrigin,
                                            GPUPtr evalOrigin,
                                            GPUPtr distOrigin,
                                            GPUPtr patternWeights,
                                            GPUPtr categoryWeights,
                                            GPUPtr perSiteLikelihoods,
                                            GPUPtr gradientOrigin,
                                            GPUPtr adjointQueue,
                                            unsigned int patternCount,
                                            unsigned int categoryCount,
                                            int branchCount);

    void AdjointCrossProductMergedSpectralN(GPUPtr partialsOrigin,
                                            GPUPtr statesOrigin,
                                            GPUPtr evecTOrigin,
                                            GPUPtr ievcOrigin,
                                            GPUPtr evalOrigin,
                                            GPUPtr distOrigin,
                                            GPUPtr patternWeights,
                                            GPUPtr categoryWeights,
                                            GPUPtr perSiteLikelihoods,
                                            GPUPtr gradientOrigin,
                                            GPUPtr adjointQueue,
                                            unsigned int patternCount,
                                            unsigned int categoryCount,
                                            int branchCount);

    /* The low-rank adjoint (more than 4 states, at most ADJOINT_LOWRANK_MAX_PATTERNS patterns) of one chunk of one
     * eigen decomposition's slots (branch-major (branch, category) pairs of the queue's records, sorted by eigen
     * decomposition): kernelAdjointLowRankPrepN writes the unit lists and the chunk's records to the scratch,
     * kernelAdjointLowRankSlabN sums each slab of slabSlots slots into a plane after them (at planeOffset), and
     * kernelAdjointLowRankReduceN adds the planes into the gradient at gradOffset. */
    void AdjointCrossProductLowRankSpectralN(GPUPtr partialsOrigin,
                                             GPUPtr statesOrigin,
                                             GPUPtr evecTOrigin,
                                             GPUPtr ievcOrigin,
                                             GPUPtr evalOrigin,
                                             GPUPtr distOrigin,
                                             GPUPtr patternWeights,
                                             GPUPtr categoryWeights,
                                             GPUPtr perSiteLikelihoods,
                                             GPUPtr gradientOrigin,
                                             GPUPtr adjointQueue,
                                             GPUPtr scratch,
                                             unsigned int patternCount,
                                             unsigned int categoryCount,
                                             int firstSlot,
                                             int slotCount,
                                             int slabSlots,
                                             unsigned int evalOffset,
                                             unsigned int gradOffset,
                                             unsigned int planeOffset,
                                             int stateCount);

    /* Before either merged launch: each queued branch with a row (field 9) gets its site log likelihoods there,
     * row 0's less its scale buffers' (fields 10-12) post + pre - root. */
    void AdjointScaledSiteLogLkSpectral(GPUPtr siteLogLkOrigin,
                                        GPUPtr scaleOrigin,
                                        GPUPtr adjointQueue,
                                        int branchCount);

	void PartialsStatesEdgeFirstDerivatives(GPUPtr out,
											  GPUPtr states0,
											  GPUPtr partials0,
											  GPUPtr matrices0,
											  GPUPtr weights,
											  GPUPtr instructions,
											  unsigned int instructionOffset,
											  unsigned int nodeCount,
											  unsigned int patternCount,
											  unsigned int categoryCount,
											  bool synchronize);

	void PartialsPartialsEdgeFirstDerivatives(GPUPtr out,
											  GPUPtr partials0,
											  GPUPtr matrices0,
											  GPUPtr weights,
											  GPUPtr instructions,
											  unsigned int instructionOffset,
											  unsigned int nodeCount,
											  unsigned int patternCount,
											  unsigned int categoryCount,
											  bool synchronize);

	void PartialsStatesCrossProducts(GPUPtr out,
									 GPUPtr states0,
                                                   GPUPtr partials,
                                                   GPUPtr lengths,
                                                   GPUPtr instructions,
                                                   GPUPtr categoryWeights,
                                                   GPUPtr patternWeights,
                                                   unsigned int instructionOffset,
                                                   unsigned int nodeCount,
                                                   unsigned int rateOffset,
                                                   unsigned int patternCount,
                                                   unsigned int categoryCount,
                                                   bool synchronize,
                                                   unsigned int nodeBlocks,
                                                   unsigned int patterBlocks,
                                                   unsigned int missingState);

	void PartialsPartialsCrossProducts(GPUPtr out,
                                                   GPUPtr partials,
                                                   GPUPtr lengths,
                                                   GPUPtr instructions,
                                                   GPUPtr categoryWeights,
                                                   GPUPtr patternWeights,
                                                   unsigned int instructionOffset,
                                                   unsigned int nodeCount,
                                                   unsigned int rateOffset,
                                                   unsigned int patternCount,
                                                   unsigned int categoryCount,
                                                   bool synchronize,
                                                   unsigned int nodeBlocks,
                                                   unsigned int patterBlocks);

    // the edge Hessian's launches (BeagleGPUImpl::calcEdgeHessianDevice; kernelsAll.cu documents the arguments).
    // Every launch goes to the instance's one stream, in order, without a sync
    void HessianZero(GPUPtr x, unsigned int n);
    void HessianBranch(GPUPtr G, GPUPtr Zv, GPUPtr Sv, GPUPtr rowSc, GPUPtr partials, GPUPtr states,
                       GPUPtr matrices, GPUPtr rec, unsigned int slots, unsigned int R, unsigned int Cp,
                       unsigned int p0, unsigned int PP, unsigned int S, unsigned int qLikeP);
    void HessianBeta(GPUPtr beta, GPUPtr scales, GPUPtr rec, unsigned int nodes, unsigned int R, unsigned int Cp,
                     unsigned int p0, unsigned int PP, unsigned int scaleStride);
    void HessianBranchSites(GPUPtr rowSc, GPUPtr gS, GPUPtr gW, GPUPtr hS, GPUPtr catW, GPUPtr patW, GPUPtr flags,
                            GPUPtr beta, unsigned int slots, unsigned int R, unsigned int Cp, unsigned int p0,
                            unsigned int K, unsigned int useBeta);
    void HessianSlotSums(GPUPtr Dg, GPUPtr gW, GPUPtr hS, unsigned int slots, unsigned int Cp, unsigned int m);
    void HessianNode(GPUPtr G, GPUPtr Zv, GPUPtr Sv, GPUPtr NV, GPUPtr partials, GPUPtr catW, GPUPtr patW, GPUPtr flags,
                     GPUPtr rec, GPUPtr beta, GPUPtr scales, unsigned int nodes, unsigned int R, unsigned int Cp,
                     unsigned int p0, unsigned int PP, unsigned int S, unsigned int K, unsigned int useBeta,
                     unsigned int scaleStride);
    void HessianChildDots(GPUPtr G, GPUPtr NV, GPUPtr A, GPUPtr rec, unsigned int nodes, unsigned int R,
                          unsigned int m);
    void HessianWalk(GPUPtr G, GPUPtr NV, GPUPtr A, GPUPtr matrices, GPUPtr rec, unsigned int hs0, unsigned int hs1,
                     unsigned int first, unsigned int walkers, unsigned int R, unsigned int Cp, unsigned int S,
                     unsigned int m);
    // the chained walk (kernelHessianChain4, or kernelHessianChainX at 16 to 48 padded states); only when
    // hasHessianChain(). hessianChainChunks: the row chunks of a pass of Cp patterns, which bound its split count Z
    bool hasHessianChain() const { return fHessianChain != 0 && fHessianChainReduce != 0; }
    unsigned int hessianChainChunks(unsigned int K, unsigned int Cp) const;
    unsigned int hessianChainBlock() const;
    void HessianChain(GPUPtr G, GPUPtr NV, GPUPtr A, GPUPtr matrices, GPUPtr tiles, GPUPtr steps, GPUPtr table,
                      GPUPtr lightTable, unsigned int first, unsigned int count, unsigned int Z, unsigned int R,
                      unsigned int Cp, unsigned int S, unsigned int m);
    void HessianChainReduce(GPUPtr A, GPUPtr tiles, GPUPtr steps, GPUPtr table, GPUPtr lightTable,
                            unsigned int first, unsigned int count, unsigned int Z, unsigned int m);
    void HessianGemm(GPUPtr G, GPUPtr NV, GPUPtr A, GPUPtr rec, unsigned int first, unsigned int tiles,
                     unsigned int R, unsigned int m);
    void HessianOuter(GPUPtr gW, GPUPtr gS, GPUPtr A, unsigned int Cp, unsigned int m);
    void HessianAssemble(GPUPtr H, GPUPtr A, GPUPtr Dg, GPUPtr slotOf, GPUPtr flags, unsigned int m, int packed);

	void MultipleNodeSiteReduction(GPUPtr outSiteValues,
								   GPUPtr inSiteValues,
								   GPUPtr weights,
								   unsigned int outOffset,
								   unsigned int stride,
								   unsigned int count);

	void MultipleNodeSiteSquaredReduction(GPUPtr outSiteValues,
								          GPUPtr inSiteValues,
								          GPUPtr weights,
								          unsigned int outOffset,
								          unsigned int stride,
								          unsigned int count);

    void IntegrateLikelihoodsDynamicScaling(GPUPtr dResult,
                                            GPUPtr dRootPartials,
                                            GPUPtr dWeights,
                                            GPUPtr dFrequencies,
                                            GPUPtr dRootScalingFactors,
                                            unsigned int patternCount,
                                            unsigned int categoryCount);

    void IntegrateLikelihoodsDynamicScalingPartition(GPUPtr dResult,
                                                     GPUPtr dRootPartials,
                                                     GPUPtr dWeights,
                                                     GPUPtr dFrequencies,
                                                     GPUPtr dRootScalingFactors,
                                                     GPUPtr dPtrOffsets,
                                                     unsigned int patternCount,
                                                     unsigned int categoryCount,
                                                     int gridSize);

    void IntegrateLikelihoodsAutoScaling(GPUPtr dResult,
                                            GPUPtr dRootPartials,
                                            GPUPtr dWeights,
                                            GPUPtr dFrequencies,
                                            GPUPtr dRootScalingFactors,
                                            unsigned int patternCount,
                                            unsigned int categoryCount);

    void IntegrateLikelihoodsDynamicScalingSecondDeriv(GPUPtr dResult,
                                                       GPUPtr dFirstDerivResult,
                                                       GPUPtr dSecondDerivResult,
                                                       GPUPtr dRootPartials,
                                                       GPUPtr dRootFirstDeriv,
                                                       GPUPtr dRootSecondDeriv,
                                                       GPUPtr dWeights,
                                                       GPUPtr dFrequencies,
                                                       GPUPtr dRootScalingFactors,
                                                       unsigned int patternCount,
                                                       unsigned int categoryCount);

    void PartialsPartialsEdgeLikelihoods(GPUPtr dPartialsTmp,
                                         GPUPtr dParentPartials,
                                         GPUPtr dChildParials,
                                         GPUPtr dTransMatrix,
                                         unsigned int patternCount,
                                         unsigned int categoryCount);

    void PartialsPartialsEdgeLikelihoodsByPartition(GPUPtr dPartialsTmp,
                                                    GPUPtr dPartialsOrigin,
                                                    GPUPtr dMatricesOrigin,
                                                    GPUPtr dPtrOffsets,
                                                    unsigned int patternCount,
                                                    int gridSize);

    void PartialsPartialsEdgeLikelihoodsSecondDeriv(GPUPtr dPartialsTmp,
                                                    GPUPtr dFirstDerivTmp,
                                                    GPUPtr dSecondDerivTmp,
                                                    GPUPtr dParentPartials,
                                                    GPUPtr dChildParials,
                                                    GPUPtr dTransMatrix,
                                                    GPUPtr dFirstDerivMatrix,
                                                    GPUPtr dSecondDerivMatrix,
                                                    unsigned int patternCount,
                                                    unsigned int categoryCount);


    void StatesPartialsEdgeLikelihoods(GPUPtr dPartialsTmp,
                                       GPUPtr dParentPartials,
                                       GPUPtr dChildStates,
                                       GPUPtr dTransMatrix,
                                       unsigned int patternCount,
                                       unsigned int categoryCount);

    void StatesPartialsEdgeLikelihoodsByPartition(GPUPtr dPartialsTmp,
                                                  GPUPtr dPartialsOrigin,
                                                  GPUPtr dStatesOrigin,
                                                  GPUPtr dMatricesOrigin,
                                                  GPUPtr dPtrOffsets,
                                                  unsigned int patternCount,
                                                  int gridSize);

    void StatesPartialsEdgeLikelihoodsSecondDeriv(GPUPtr dPartialsTmp,
                                                  GPUPtr dFirstDerivTmp,
                                                  GPUPtr dSecondDerivTmp,
                                                  GPUPtr dParentPartials,
                                                  GPUPtr dChildStates,
                                                  GPUPtr dTransMatrix,
                                                  GPUPtr dFirstDerivMatrix,
                                                  GPUPtr dSecondDerivMatrix,
                                                  unsigned int patternCount,
                                                  unsigned int categoryCount);

    void AccumulateFactorsDynamicScaling(GPUPtr dScalingFactors,
                                         GPUPtr dNodePtrQueue,
                                         GPUPtr dRootScalingFactors,
                                         unsigned int nodeCount,
                                         unsigned int patternCount);

    void AccumulateFactorsDynamicScalingByPartition(GPUPtr dScalingFactors,
                                                    GPUPtr dNodePtrQueue,
                                                    GPUPtr dRootScalingFactors,
                                                    unsigned int nodeCount,
                                                    int startPattern,
                                                    int endPattern);

    void AccumulateFactorsAutoScaling(GPUPtr dScalingFactors,
                                      GPUPtr dNodePtrQueue,
                                      GPUPtr dRootScalingFactors,
                                      unsigned int nodeCount,
                                      unsigned int patternCount,
                                      unsigned int scaleBufferSize);

    void RemoveFactorsDynamicScaling(GPUPtr dScalingFactors,
                                     GPUPtr dNodePtrQueue,
                                     GPUPtr dRootScalingFactors,
                                     unsigned int nodeCount,
                                     unsigned int patternCount);

    void RemoveFactorsDynamicScalingByPartition(GPUPtr dScalingFactors,
                                                GPUPtr dNodePtrQueue,
                                                GPUPtr dRootScalingFactors,
                                                unsigned int nodeCount,
                                                int startPattern,
                                                int endPattern);

    void ResetFactorsDynamicScalingByPartition(GPUPtr dScalingFactors,
                                               int startPattern,
                                               int endPattern);

#ifdef FW_TINYGPU
    void CopyFactors(GPUPtr dScalingFactorsDest,
                     GPUPtr dScalingFactorsSource,
                     unsigned int count);

    // BeagleGPUImpl's deferred scale-factor operations: records queueStart to queueStart + opCount - 1 of scaleOpQueue
    // (SCALE_OP_QUEUE_STRIDE, GPUImplDefs.h), offsets from scaleOrigin, a block each
    void LevelScaleFactors(GPUPtr scaleOrigin,
                           GPUPtr scaleOpQueue,
                           int queueStart,
                           int opCount,
                           unsigned int copyCount,
                           unsigned int patternCount);
#endif

    void RescalePartials(GPUPtr partials3,
                         GPUPtr scalingFactors,
                         GPUPtr cumulativeScaling,
                         unsigned int patternCount,
                         unsigned int categoryCount,
                         unsigned int fillWithOnes,
                         int streamIndex,
                         int waitIndex);

    void RescalePartialsByPartition(GPUPtr partials3,
                                    GPUPtr scalingFactors,
                                    GPUPtr cumulativeScaling,
                                    unsigned int patternCount,
                                    unsigned int categoryCount,
                                    unsigned int fillWithOnes,
                                    int streamIndex,
                                    int waitIndex,
                                    int startPattern,
                                    int endPattern);

    void IntegrateLikelihoods(GPUPtr dResult,
                              GPUPtr dRootPartials,
                              GPUPtr dWeights,
                              GPUPtr dFrequencies,
                              unsigned int patternCount,
                              unsigned int categoryCount);

    void IntegrateLikelihoodsPartition(GPUPtr dResult,
                                       GPUPtr dRootPartials,
                                       GPUPtr dWeights,
                                       GPUPtr dFrequencies,
                                       GPUPtr dPtrOffsets,
                                       unsigned int patternCount,
                                       unsigned int categoryCount,
                                       int gridSize);

    void IntegrateLikelihoodsSecondDeriv(GPUPtr dResult,
                                         GPUPtr dFirstDerivResult,
                                         GPUPtr dSecondDerivResult,
                                         GPUPtr dRootPartials,
                                         GPUPtr dRootFirstDeriv,
                                         GPUPtr dRootSecondDeriv,
                                         GPUPtr dWeights,
                                         GPUPtr dFrequencies,
                                         unsigned int patternCount,
                                         unsigned int categoryCount);

	void IntegrateLikelihoodsMulti(GPUPtr dResult,
								   GPUPtr dRootPartials,
								   GPUPtr dWeights,
								   GPUPtr dFrequencies,
								   unsigned int patternCount,
								   unsigned int categoryCount,
								   unsigned int takeLog);

	void IntegrateLikelihoodsFixedScaleMulti(GPUPtr dResult,
											 GPUPtr dRootPartials,
											 GPUPtr dWeights,
											 GPUPtr dFrequencies,
                                             GPUPtr dScalingFactors,
											 GPUPtr dPtrQueue,
											 GPUPtr dMaxScalingFactors,
											 GPUPtr dIndexMaxScalingFactors,
											 unsigned int patternCount,
											 unsigned int categoryCount,
											 unsigned int subsetCount,
											 unsigned int subsetIndex);

    void SumSites1(GPUPtr dArray1,
                  GPUPtr dSum1,
                  GPUPtr dPatternWeights,
                  unsigned int patternCount);

    void SumSites1Partition(GPUPtr dArray1,
                            GPUPtr dSum1,
                            GPUPtr dPatternWeights,
                            int startPattern,
                            int endPattern,
                            int blockCount);

    void SumSites2(GPUPtr dArray1,
                  GPUPtr dSum1,
                  GPUPtr dArray2,
                  GPUPtr dSum2,
                  GPUPtr dPatternWeights,
                  unsigned int patternCount);

    void SumSites3(GPUPtr dArray1,
                  GPUPtr dSum1,
                  GPUPtr dArray2,
                  GPUPtr dSum2,
                  GPUPtr dArray3,
                  GPUPtr dSum3,
                  GPUPtr dPatternWeights,
                  unsigned int patternCount);

	// sizesStride 0: sizes is one row for every operation (8-integer operations); _v5: a row per intervalNumber, sizesStride
	// apart
	void InnerBastaPartialsCoalescent(GPUPtr partials, GPUPtr matrices,
	GPUPtr operations, GPUPtr sizes, GPUPtr coalescent, unsigned int start, unsigned int numOps, unsigned int patternCount,
	unsigned int sizesStride = 0);

    void reduceAcrossIntervals(GPUPtr dBastaMemory, GPUPtr distance, GPUPtr dLogL, GPUPtr sizes, GPUPtr coalescent, unsigned int intervalNUmber, unsigned int kCoalescentBufferLength);

    // _v5: integrals is a row per intervalNumber (the integral of 1/N over the interval, length included) in place of
    // distance and sizes
    void reduceAcrossIntervals_v5(GPUPtr dBastaMemory, GPUPtr integrals, GPUPtr dLogL, GPUPtr coalescent,
                                  unsigned int intervalStartsCount, unsigned int kCoalescentBufferLength);

    void SetupKernelBlocksAndGrids();
    void reduceWithinIntervalMerged(GPUPtr operations, GPUPtr partials, GPUPtr dBastaMemory, unsigned int numOps, unsigned int start, unsigned int end, unsigned int numBlocks, unsigned int kCoalescentBufferLength);


    void reduceWithinIntervalMergedSlab(GPUPtr reduceOps, GPUPtr partials,
                                        GPUPtr dBastaMemory,
                                        unsigned int start, unsigned int end,
                                        unsigned int numBlocks,
                                        unsigned int kCoalescentBufferLength);

    void ComputeHazardAdjoints(GPUPtr dBastaMemory, GPUPtr intervalLengths,
        GPUPtr intervalNumbers, GPUPtr sizes,
        GPUPtr dHazardAdjoints, GPUPtr dPopSizeGrad,
        unsigned int numIntervals, unsigned int kCoalescentBufferLength);


    void AdjointBastaPartials(GPUPtr partials, GPUPtr partialAdj,
        GPUPtr matrices,
        GPUPtr scratchYBar, GPUPtr scratchX,
        GPUPtr coalRightYBar, GPUPtr coalRightX,
        GPUPtr operations, GPUPtr sizes, GPUPtr coalescent,
        GPUPtr dHazardAdjoints, GPUPtr dPopSizeGrad,
        unsigned int interval, unsigned int start,
        unsigned int totalPatterns, unsigned int matTransIndex,
        unsigned int stateCount, int coalOp);

    void AccumulateMatrixAdjoints(GPUPtr scratchYBar, GPUPtr scratchX,
        GPUPtr coalRightYBar, GPUPtr coalRightX,
        GPUPtr intervalStarts, GPUPtr matTransIndices, GPUPtr coalOps,
        GPUPtr matrixAdj, unsigned int intervalCount);

    void AccumulateMatrixAdjointsSlabEigen(
        GPUPtr scratchYBar, GPUPtr partialsTilde,
        GPUPtr opInBufOff,
        GPUPtr intervalOpStart, GPUPtr intervalOpList,
        GPUPtr matrixAdj, unsigned int intervalCount);
#ifdef CUDA
    void SetupMtbdBlocks(int stateCount);

    void MtbdPartialsGradSeeds(GPUPtr density, GPUPtr adjoint, GPUPtr forward, GPUPtr inverse,
                               GPUPtr trees, GPUPtr priors, GPUPtr priorOffsets, GPUPtr branches, GPUPtr weights, GPUPtr entries,
                               GPUPtr blockLast, GPUPtr scratchYBar, GPUPtr scratchX,
                               unsigned int start, unsigned int count, unsigned int stateCount,
                               unsigned int derivatives, unsigned int levelStride);

    void MtbdAdjointRows(GPUPtr adjoint, GPUPtr partials, GPUPtr rows, unsigned int rowCount,
                         unsigned int stateCount);

    void MtbdCopy(GPUPtr dst, GPUPtr src, unsigned int count);

    void MtbdCopyList(GPUPtr dst, GPUPtr src, GPUPtr srcOffsets, unsigned int rowCount, unsigned int rowLength);

    void MtbdRatesRead(GPUPtr frequencies, GPUPtr migration, GPUPtr crossBirth, GPUPtr saved, GPUPtr mapped,
                       unsigned int frequencyCount, unsigned int matrixCount, unsigned int crossCount);

    void MtbdRatesSame(GPUPtr frequencies, GPUPtr migration, GPUPtr crossBirth, GPUPtr saved, GPUPtr flag,
                       unsigned int frequencyCount, unsigned int matrixCount, unsigned int crossCount, unsigned int d,
                       unsigned int matrixStride);

    void MtbdForwardSteps(GPUPtr partials, GPUPtr density, GPUPtr top, GPUPtr scale, GPUPtr branchX, GPUPtr tableF,
                          GPUPtr tableG, GPUPtr opInts, GPUPtr opReals, GPUPtr opCoef, GPUPtr epoch, GPUPtr blockLast,
                          GPUPtr levelOps, GPUPtr chunks, GPUPtr steps, unsigned int firstChunk, unsigned int d,
                          unsigned int levelStride, unsigned int derivatives, unsigned int cladogenetic,
                          unsigned int storeX, unsigned int chunkCount, unsigned int width);

    void MtbdLogNorms(GPUPtr scale, GPUPtr logNorm, GPUPtr scaleBuffers, GPUPtr opInts, GPUPtr levelOps,
                      unsigned int count);

    void MtbdStems(GPUPtr density, GPUPtr tableF, GPUPtr tableG, GPUPtr branches, GPUPtr weights, GPUPtr blockLast,
                   GPUPtr top, GPUPtr partials, GPUPtr stemOffsets, unsigned int stemCount, unsigned int d,
                   unsigned int derivatives, unsigned int levelStride);

    void MtbdReverseSteps(GPUPtr density, GPUPtr scales, GPUPtr tops, GPUPtr adjoint, GPUPtr branchX, GPUPtr tableF,
                          GPUPtr tableG, GPUPtr opInts, GPUPtr opReals, GPUPtr opValues, GPUPtr epoch,
                          GPUPtr blockLast, GPUPtr levelOps, GPUPtr chunks, GPUPtr steps, GPUPtr opEntries,
                          GPUPtr entries, GPUPtr terms, GPUPtr sources, GPUPtr scratchYBar, GPUPtr scratchX,
                          unsigned int firstChunk, unsigned int d, unsigned int levelStride, unsigned int derivatives,
                          unsigned int cladogenetic, unsigned int chunkCount, unsigned int width);

    void MtbdTreeGradients(GPUPtr segments, GPUPtr segmentOps, GPUPtr terms, GPUPtr gradients,
                           unsigned int segmentCount, unsigned int d, unsigned int cladogenetic);

    void MtbdForwardTips(GPUPtr partials, GPUPtr density, GPUPtr scale, GPUPtr opInts, GPUPtr opCoef, GPUPtr levelOps,
                         unsigned int count, unsigned int d);

    void MtbdReverseTips(GPUPtr density, GPUPtr scales, GPUPtr adjoint, GPUPtr opInts, GPUPtr opValues, GPUPtr epoch,
                         GPUPtr levelOps, GPUPtr terms, GPUPtr sources, unsigned int count, unsigned int d,
                         unsigned int cladogenetic);

    void MtbdTableUpload(GPUPtr src, GPUPtr rates, GPUPtr eGrid, GPUPtr pieces, GPUPtr ages, GPUPtr blockH,
                         GPUPtr nodeInfo, GPUPtr blocks, GPUPtr cellBlock, GPUPtr blockLast, const unsigned int* ends);

    void MtbdTableReads(GPUPtr eGrid, GPUPtr pieces, GPUPtr ages, GPUPtr readRows, GPUPtr readWeights, GPUPtr nodeE,
                        GPUPtr gaussE, unsigned int nodeCount, unsigned int gaussCount, unsigned int gridSize,
                        unsigned int pieceCount, unsigned int d);

    void MtbdCellExponents(GPUPtr epoch, GPUPtr nodeInfo, GPUPtr cellBlock, GPUPtr blockH, GPUPtr nodeE,
                           GPUPtr nodeSlope, GPUPtr gaussE, GPUPtr nodeA, GPUPtr nodeASlope, GPUPtr gaussA,
                           GPUPtr omega, GPUPtr work, unsigned int nodeCount, unsigned int cellCount, unsigned int d,
                           unsigned int points, unsigned int derivatives, unsigned int cladogenetic);

    void MtbdCellExponentials(GPUPtr omega, GPUPtr powers, GPUPtr m, GPUPtr mInverse, GPUPtr work, GPUPtr cellBlock,
                              unsigned int cellCount, unsigned int d, unsigned int squarings);

    void MtbdTableChains(GPUPtr m, GPUPtr mInverse, GPUPtr f, GPUPtr g, GPUPtr blocks, unsigned int blockCount,
                         unsigned int d);

    void MtbdTableLevels(GPUPtr nodeA, GPUPtr nodeASlope, GPUPtr f, GPUPtr g, GPUPtr work, GPUPtr nodeInfo,
                         GPUPtr blockH, unsigned int nodeCount, unsigned int d, unsigned int levelStride,
                         unsigned int derivatives, unsigned int slopeDiagonal);

    void MtbdGatheredLevels(GPUPtr gathered, GPUPtr slotList, GPUPtr forwardBar, GPUPtr inverseBar,
                            unsigned int nodeCount, unsigned int levels, unsigned int d, unsigned int levelStride,
                            unsigned int slotCount);

    void MtbdTableNodesGrad(GPUPtr nodeA, GPUPtr nodeASlope, GPUPtr f, GPUPtr g, GPUPtr fBar, GPUPtr gBar,
                            GPUPtr aBar, GPUPtr aSlopeBar, GPUPtr nodeInfo, GPUPtr blockH, GPUPtr work,
                            unsigned int nodeCount, unsigned int d, unsigned int derivatives,
                            unsigned int slopeDiagonal, unsigned int levelStride);

    void MtbdTableChainGrad(GPUPtr m, GPUPtr mInverse, GPUPtr work, GPUPtr blocks, unsigned int d,
                            unsigned int blockCount);

    void MtbdTableCellsGrad(GPUPtr f, GPUPtr g, GPUPtr work, GPUPtr cellBlock, GPUPtr mBar, GPUPtr mInverseBar,
                            unsigned int cellCount, unsigned int d);

    void MtbdCellExponentialsGrad(GPUPtr omega, GPUPtr powers, GPUPtr mBar, GPUPtr mInverseBar, GPUPtr omegaBar,
                                  GPUPtr work, GPUPtr cellBlock, unsigned int cellCount, unsigned int d,
                                  unsigned int squarings);

    void MtbdMagnusGrad(GPUPtr gaussA, GPUPtr omegaBar, GPUPtr gaussBar, GPUPtr blockH, GPUPtr cellBlock, GPUPtr work,
                        unsigned int cellCount, unsigned int d, unsigned int points);

    void MtbdSinkCalls(GPUPtr epoch, GPUPtr sinkInfo, GPUPtr aBar, GPUPtr aSlopeBar, GPUPtr gaussBar, GPUPtr nodeE,
                       GPUPtr nodeSlope, GPUPtr gaussE, GPUPtr terms, GPUPtr cotangent, GPUPtr source,
                       GPUPtr pointSources, GPUPtr slopeSources, unsigned int clear, unsigned int nodeCount,
                       unsigned int d, unsigned int derivatives, unsigned int cladogenetic, unsigned int groupCount);

    void MtbdSinkDeposit(GPUPtr source, GPUPtr readRows, GPUPtr readWeights, GPUPtr sinkChunks, GPUPtr pointSources,
                         GPUPtr slopeSources, unsigned int color, unsigned int chunkCount, unsigned int nodeCount,
                         unsigned int d, unsigned int slots);

    void MtbdSinkSums(GPUPtr aBar, GPUPtr aSlopeBar, GPUPtr gaussBar, GPUPtr nodeE, GPUPtr nodeSlope, GPUPtr gaussE,
                      GPUPtr terms, GPUPtr cotangent, GPUPtr sinkChunks, GPUPtr sums, unsigned int chunkCount,
                      unsigned int threads, unsigned int entries, unsigned int nodeCount, unsigned int d,
                      unsigned int derivatives, unsigned int cladogenetic);

    void MtbdSinkTotals(GPUPtr sums, GPUPtr epochSums, GPUPtr epochChunks, unsigned int entries, unsigned int epochs);

    void MtbdStepStages(GPUPtr eGrid, GPUPtr epoch, GPUPtr stepInfo, GPUPtr stepH, GPUPtr stepE, GPUPtr stepShift,
                        unsigned int stepCount, unsigned int d, unsigned int cladogenetic);

    void MtbdCostateFlush(GPUPtr stepInfo, GPUPtr epoch, GPUPtr eGrid, GPUPtr pointSources, GPUPtr slopeSources,
                          unsigned int nodeCount, unsigned int pointActive, unsigned int d, unsigned int cladogenetic);

    void MtbdCostateSegments(GPUPtr stepE, GPUPtr stepShift, GPUPtr stepH, GPUPtr epoch, GPUPtr pointSources,
                             GPUPtr segments, GPUPtr q, unsigned int segmentCount, unsigned int d,
                             unsigned int cladogenetic);

    void MtbdCostateMerge(GPUPtr q, GPUPtr prefix, unsigned int groupSize, unsigned int groupCount,
                          unsigned int segmentCount, unsigned int d);

    void MtbdCostateScan(GPUPtr prefix, GPUPtr y, unsigned int groupSize, unsigned int groupCount, unsigned int d);

    void MtbdCostateStages(GPUPtr stepE, GPUPtr stepShift, GPUPtr stepH, GPUPtr epoch, GPUPtr pointSources,
                           GPUPtr slopeSources, GPUPtr segments, GPUPtr prefix, GPUPtr y, GPUPtr stepY, unsigned int groupSize,
                           unsigned int slopeActive, unsigned int segmentCount, unsigned int d,
                           unsigned int cladogenetic);

    void MtbdCostateRates(GPUPtr stepE, GPUPtr stepY, GPUPtr segments, GPUPtr sums, unsigned int segmentCount,
                          unsigned int entries, unsigned int d);

    void MtbdCostateTotals(GPUPtr sums, GPUPtr segments, GPUPtr totals, unsigned int segmentCount,
                           unsigned int entries, unsigned int epochs);
#endif

    void TiledBatchGemmABt(GPUPtr A, GPUPtr B, GPUPtr C, unsigned int matrixCount);

    void TiledBatchGemmAtB(GPUPtr A, GPUPtr B, GPUPtr C, unsigned int matrixCount);

    void ReduceMatrices(GPUPtr src, GPUPtr dst, unsigned int matrixCount);

    void ApplyComplexLoewnerInPlace(GPUPtr transformed, GPUPtr eigenValues,
        GPUPtr branchLengths, GPUPtr blockStarts, GPUPtr blockDims,
        unsigned int matrixCount, unsigned int stateCount, unsigned int numBlocks);

    void LoewnerExpPrecompute(GPUPtr eigenValues, GPUPtr branchLengths,
        GPUPtr blockStarts, GPUPtr blockDims, GPUPtr loewnerExp,
        unsigned int matrixCount, unsigned int stateCount, unsigned int numBlocks);

    void ApplyComplexLoewnerInPlacePrecomp(GPUPtr transformed, GPUPtr eigenValues,
        GPUPtr branchLengths, GPUPtr blockStarts, GPUPtr blockDims, GPUPtr loewnerExp,
        unsigned int matrixCount, unsigned int stateCount, unsigned int numBlocks);

    void TiledSingleGemmAtB(GPUPtr A, GPUPtr B, GPUPtr C);

    void TiledSingleGemmABt(GPUPtr A, GPUPtr B, GPUPtr C);


    void ProjectPartialsToEigenbasis(GPUPtr partials, GPUPtr inverseEvec,
        GPUPtr partialsTilde, GPUPtr bufferIndices,
        unsigned int bufferCount, unsigned int stateCount, unsigned int stride);


    void ProjectHazardsToEigen(GPUPtr partials,
                                GPUPtr hazardAdjoints,
                                GPUPtr evecT,
                                GPUPtr opUOff, GPUPtr opKIn,
                                GPUPtr opKAcc, GPUPtr opHasAcc,
                                GPUPtr hazardEigenPerOp,
                                unsigned int opCount,
                                unsigned int stateCount);

    void CoalescentSlab(GPUPtr partials, GPUPtr partialAdj,
        GPUPtr sizes, GPUPtr coalescent, GPUPtr popSizeGrad,
        GPUPtr coalDestBufs, GPUPtr coalLeftAccBufs, GPUPtr coalRightAccBufs,
        GPUPtr coalIntervals,
        unsigned int coalSlabOffset,
        unsigned int coalCount, unsigned int stateCount, unsigned int stride);

    void AdjointBranchSlabLocal(
        GPUPtr partials, GPUPtr partialAdj, GPUPtr scratchYBar,
        GPUPtr evecT,
        GPUPtr eigenValues, GPUPtr blockStarts, GPUPtr blockDims,
        GPUPtr hazardAdjoints, GPUPtr hazardEigenPerOp,
        GPUPtr slabBlockBranchIdx, GPUPtr slabBlockChunkStart,
        GPUPtr slabBlockChunkLen,  GPUPtr slabBlockChunkIdx,
        GPUPtr branchKb, GPUPtr branchKTop,
        GPUPtr branchTopBuf, GPUPtr branchOpFirst,
        GPUPtr branchTimeStart, GPUPtr branchT,
        GPUPtr slabCarryOut, GPUPtr slabAStash, GPUPtr slabYBottomEigen,
        GPUPtr slabAlpha,
        int useAnchor,
        unsigned int blockBase, unsigned int numBlocks,
        unsigned int numEvBlocks,
        unsigned int stateCount, unsigned int stride);

    void AdjointBranchSlabSpinePerBranch(
        GPUPtr slabCarryOut, GPUPtr slabCarryPrefix,
        GPUPtr slabAlpha, GPUPtr blockStarts, GPUPtr blockDims,
        GPUPtr branchSlabList, GPUPtr branchKb, GPUPtr branchFirstBlock,
        int useAnchor,
        unsigned int branchSlabOffset, unsigned int numBranches,
        unsigned int opsPerBlock, unsigned int stateCount);

    void AdjointBranchSlabApply(
        GPUPtr partialAdj, GPUPtr scratchYBar,
        GPUPtr inverseEvecT,
        GPUPtr slabAStash, GPUPtr slabCarryPrefix, GPUPtr slabYBottomEigen,
        GPUPtr slabBlockBranchIdx, GPUPtr slabBlockChunkStart,
        GPUPtr slabBlockChunkLen,  GPUPtr slabBlockChunkIdx,
        GPUPtr branchKb, GPUPtr branchBotBuf, GPUPtr branchOpFirst,
        GPUPtr blockStarts, GPUPtr blockDims,
        unsigned int blockBase, unsigned int numBlocks,
        unsigned int numEvBlocks, unsigned int opsPerBlock,
        unsigned int stateCount, unsigned int stride);


    void ForwardBranchSlab(
        GPUPtr partials, GPUPtr partialsTilde,
        GPUPtr evecT,
        GPUPtr eigenValues, GPUPtr blockStarts, GPUPtr blockDims,
        GPUPtr slabBlockBranchIdx, GPUPtr slabBlockChunkStart,
        GPUPtr slabBlockChunkLen,  GPUPtr slabBlockChunkIdx,
        GPUPtr branchKb, GPUPtr branchTopBuf, GPUPtr branchBotBuf,
        GPUPtr branchOpFirst, GPUPtr branchTimeStart, GPUPtr branchT,
        GPUPtr opInBufOff,
        unsigned int blockBase, unsigned int numBlocks,
        unsigned int numEvBlocks,
        unsigned int stateCount, unsigned int stride);

    void ForwardCoalescentSlab(
        GPUPtr partials, GPUPtr partialsTilde,
        GPUPtr inverseEvecT,
        GPUPtr sizes, GPUPtr coalescent,
        GPUPtr coalDestBufs, GPUPtr coalLeftAccBufs, GPUPtr coalRightAccBufs,
        GPUPtr coalIntervals,
        unsigned int coalSlabOffset, unsigned int coalCount,
        unsigned int stateCount, unsigned int stride);

protected:
    void LoadKernels();

};

}; // namespace

#endif // __KernelLauncher__
