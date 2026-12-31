/*
 * @file BeagleGPUImpl.h
 *
 * Copyright 2009 Phylogenetic Likelihood Working Group
 *
 * This file is part of BEAGLE.
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 *
 * @brief GPU implementation header
 *
 * @author Marc Suchard
 * @author Andrew Rambaut
 * @author Daniel Ayres
 */

#ifndef __BeagleGPUImpl__
#define __BeagleGPUImpl__

#ifdef HAVE_CONFIG_H
#include "libhmsbeagle/config.h"
#endif

#include <map>
#include <vector>
#include <cstdint>

#include "libhmsbeagle/BeagleImpl.h"
#include "libhmsbeagle/HessianTopology.h"
#include "libhmsbeagle/GPU/GPUImplDefs.h"
#include "libhmsbeagle/GPU/GPUInterface.h"
#include "libhmsbeagle/GPU/KernelLauncher.h"
#ifdef CUDA
#include "libhmsbeagle/MtbdDefinitions.h"
#endif

#define BEAGLE_GPU_GENERIC	Real
#define BEAGLE_GPU_TEMPLATE template <typename Real>

#ifdef CUDA
	using namespace cuda_device;
#elif defined(FW_TINYGPU)
	using namespace tinygpu_device;
#elif defined(FW_METAL)
	using namespace metal_device;
#else
	using namespace opencl_device;
#endif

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

#ifdef CUDA
struct MtbdKernelRates {
    int d;
    int ld;
    int epochs;
    bool cladogenetic;
    const double *death, *total, *birth;
    const double *mT, *cT;
    const double *a0, *r, *v;
};
#endif

BEAGLE_GPU_TEMPLATE
class BeagleGPUImpl : public BeagleImpl {


protected:
    long long kFlags;
    long long kDeviceFlags = 0;   // flags SetDevice gets besides kFlags (BeagleGPUFusedImpl's, for the AMD kernels it loads)

    int kStateCount;
    int kPaddedStateCount;     //   * kPaddedStateCount is a multiple of 16

    GPUPtr* dStates;
    GPUPtr* dPartials;

    GPUPtr  dIntegrationTmp;
    int     kResultPaddedPatterns; // dIntegrationTmp holds kPaddedPatternCount + kResultPaddedPatterns
    GPUPtr  dPatternWeights;
    GPUPtr* dWeights;
    GPUPtr* dFrequencies;

private:
    int kInitialized;

    int kTipCount;
    int kPartialsBufferCount;
    int kCompactBufferCount;
    int kPatternCount;
    int kEigenDecompCount;

    int kTipPartialsBufferCount;
    int kInternalPartialsBufferCount;
    int kBufferCount;
    int kScaleBufferCount;

    int kSumSitesBlockCount;

    int kPartialsSize;
    int kMatrixSize;
    int kEigenValuesSize;
    int kScaleBufferSize;

    int kLastCompactBufferIndex;
    int kLastTipPartialsBufferIndex;

	int kSumIntervalBlockSize;
	int kSlabOpsPerBlock;
	int kSumAcrossBlockSize;
    GPUPtr dOutFirstDeriv;
    GPUPtr dOutSecondDeriv;
    GPUPtr dPartialsTmp;
    GPUPtr dFirstDerivTmp;
    GPUPtr dSecondDerivTmp;

    GPUPtr dSumLogLikelihood;
    GPUPtr dSumFirstDeriv;
    GPUPtr dSumSecondDeriv;

	GPUPtr dMultipleDerivatives;
	GPUPtr dMultipleDerivativeSum;

    GPUPtr dDistanceQueue;
    int kDistanceQueueLength; // Reals in dDistanceQueue and hDistanceQueue

    GPUPtr dPtrQueue;
#ifdef FW_TINYGPU
    GPUPtr dZeroWord; // one unsigned int 0: a one-index queue for a scale buffer passed as the kernel's origin
#ifdef FW_TINYGPU
    // Deferred scale-factor operations (TinyGPU, MANUAL scaling; BEAST builds its pre-order scale buffers with a
    // copyScaleFactors or resetScaleFactors and a one-index removeScaleFactors per node, ~6.5 us each as launches):
    // those calls append records to hScaleOps (a remove fused into the copy or reset of its destination just before it,
    // unless it removes that destination itself), and flushScaleOps runs them, one launch per dependency level, before
    // anything else this instance sends the GPU (GPUInterface::SetPreOperationHook), or when kScaleOpCapacity are pending
    struct ScaleOp { unsigned int kind; int dest, source, factor; };   // SCALE_OP_* (GPUImplDefs.h); scale buffer indices
    std::vector<ScaleOp> hScaleOps;
    int kScaleOpCapacity;                // records dScaleOpQueue holds; 0: nothing is deferred
    GPUPtr dScaleOpQueue;
    unsigned int* hScaleOpQueue;
    std::vector<int> hScaleOpReads, hScaleOpWrites, hScaleOpLevelOf, hScaleOpLevelStart, hScaleOpOrder,
                     hScaleOpLastWrite, hScaleOpLastRead;   // scheduleLevels' arrays
#endif
#endif
    int kPtrQueueLength;      // entries in dPtrQueue and hPtrQueue

	GPUPtr dDerivativeQueue;

    GPUPtr dMaxScalingFactors;
    GPUPtr dIndexMaxScalingFactors;

    GPUPtr dAccumulatedScalingFactors;

    GPUPtr* dScalingFactors;
    GPUPtr dScalingFactorsOrigin; // the pool behind dScalingFactors; 0 with CUDA dynamic scaling (one buffer each)
    int kScalePoolCapacity;          // slots in that pool, with the zero buffer of raw scalers; 0 while there is none
    unsigned int kScaleBufferStride; // elements between consecutive scale buffers in that pool
    // AUTO scaling's stored exponents: AUTO_SCALE_EXPONENT of the kernels (GPUImplDefs.h), 16 bits in double precision
    static size_t autoScaleExponentSize() { return sizeof(Real) == sizeof(double) ? sizeof(short) : sizeof(signed char); }
    GPUPtr scalingFactorsOrigin() const { // what kernels offset by scale index
        return dScalingFactorsOrigin != (GPUPtr)NULL ? dScalingFactorsOrigin : dScalingFactors[0];
    }

    GPUPtr* dMatrices;
    GPUPtr dMatricesOrigin;           // 0 until the first dense write when denseMatricesOnDemand()
    int kMatrixPoolCapacity;          // matrix slots in dMatricesOrigin; 0 while there is no pool
    std::vector<bool> hDenseWritten;  // per matrix index, when denseMatricesOnDemand()
    std::vector<bool> hActiveScalingFactors; // SCALING_AUTO, per internal buffer: its last operation wrote its factors

    // Every sub-buffer made by createSubPointer, by parent; per-index arrays (dPartials, dStates, ...) alias each
    // other and are swapped by reorderPatternsByPartition, so they cannot tell what to release
    std::map<GPUPtr, std::vector<GPUPtr> > hSubPointers;
    
    GPUPtr* dCompactBuffers;
    GPUPtr* dTipPartialsBuffers;

    bool kUsingMultiGrid;
    bool kDerivBuffersInitialised;
	int kMultipleDerivativesLength; // TODO Change to length (max node count used)
	bool kUsingAutoTranspose;

    int kNumPatternBlocks;
    int kSitesPerBlock;
    int kSitesPerIntegrateBlock;
    int kSumSitesBlockSize;
    size_t kOpOffsetsSize;
    unsigned int kIndexOffsetPat;
    unsigned int kIndexOffsetStates;
    unsigned int kIndexOffsetMat;
    unsigned int kEvecOffset;
    unsigned int kEvalOffset;
    unsigned int kWeightsOffset;
    unsigned int kFrequenciesOffset;
    GPUPtr  dPartialsPtrs;
    // GPUPtr  dPartitionOffsets;
    GPUPtr  dPatternsNewOrder;
    GPUPtr  dTipSlots;
    GPUPtr  dTipTypes;
    GPUPtr  dPartialsOrigin;
    int kPartialsPoolCapacity;  // slots in dPartialsOrigin, which may exceed kPartialsBufferCount (pattern reorder)
    int kPartialsHandleCount;   // entries in dPartials and hPartialsSlots, which may exceed kBufferCount
    GPUPtr  dStatesOrigin;
    GPUPtr  dStatesSortOrigin;
    GPUPtr  dPatternWeightsSort;
    GPUPtr* dStatesSort;
    unsigned int* hPartialsPtrs;
    unsigned int* hPartitionOffsets;
    unsigned int* hIntegratePartitionOffsets;
    unsigned int* hPartialsSlots;   // the buffers' places in the pools
    unsigned int* hStatesSlots;
    int* hTipSlots;
    BeagleDeviceImplementationCodes kDeviceCode;
    long long kDeviceType;
    int kPartitionCount;
    int kMaxPartitionCount;
    int kPaddedPartitionBlocks;
    int kMaxPaddedPartitionBlocks;
    int kPaddedPartitionIntegrateBlocks;
    int kMaxPaddedPartitionIntegrateBlocks;
    bool kPartitionsInitialised;
    bool kPatternsReordered;
    int* hPatternPartitions;
    int* hPatternPartitionsStartPatterns;
    int* hPatternPartitionsStartBlocks;
    int* hIntegratePartitionsStartBlocks;
    int* hPatternsNewOrder;
    int* hGridOpIndices;

    int kExtraMatrixCount;

    unsigned int* hPtrQueue;

	unsigned int* hDerivativeQueue;

    Real* hPatternWeightsCache;

    Real* hDistanceQueue;

    Real* hWeightsCache;
    Real* hFrequenciesCache;
    Real* hLogLikelihoodsCache;
    Real* hPartialsCache;
    int* hStatesCache;
    Real* hMatrixCache;

    int* hRescalingTrigger;
    GPUPtr dRescalingTrigger;

    GPUPtr* dScalingFactorsMaster;

    int* hStreamIndices;

	GPUPtr dBastaMemory;
	GPUPtr dBastaLogL;
	GPUPtr dBastaDistance;
	GPUPtr dBastaOperationQueue;
	GPUPtr dCoalescentBuffers;
	int kCoalescentBufferLength;
	int kCoalescentBufferCount;
	int kBastaIntervalBlockCount;

	int* hBastaOperationQueue;
	Real* hBastaLogL;
	Real* hBastaDistance;
	Real* hBastazeroes;

	GPUPtr dEdgeLengthsGrad;

	Real* hEdgeLengthsGrad;
	Real* hGradZeros;
	size_t kGradZerosSize;

	bool kGradBuffersAllocated;
	bool kBastaBuffersAllocated; // allocateBastaBuffers or allocateBastaGradBuffers has run: ensureBufferCounts refuses to grow
	bool kBastaOpsUploaded;
	int  kBastaOpsCount;

	// the two population-size buffers, each [sizes[0..R-1] | integrals[0..R-1]] (empty until set), and the current
	// one; kept on the host, in the instance's precision
	std::vector<Real> hBastaPopulationSizes[2];
	int kCurrentPopulationSizeBuffer;

	// _v5: the current buffer's sizes and integrals as a row of kPaddedStateCount per intervalNumber (padding 0), the
	// rows of the kernels' sizes and integrals arguments; allocated by the first _v5 call, and again when
	// kCoalescentBufferLength changes (kBastaRowsLength_v5: the length they have); hBastaRows_v5 stages either table,
	// hBastaOffsets_v5 is each intervalNumber's offset (-1: no operation uses it)
	GPUPtr dBastaSizeRows_v5;
	GPUPtr dBastaIntegralRows_v5;
	int kBastaRowsLength_v5;
	std::vector<Real> hBastaRows_v5;
	std::vector<int> hBastaOffsets_v5;

	GPUPtr dAdjointPopSizeGrad;
	GPUPtr dHazardAdjoints;
	GPUPtr dTransformedAdjoints;

	// dRawEvec, dRawIevc, dEvecT and dInverseEvecT: NULL until ensureBastaEigenBuffers
	GPUPtr* dRawEvec;
	GPUPtr* dRawIevc;
	GPUPtr  dRawEvecOrigin;
	GPUPtr  dRawIevcOrigin;
	GPUPtr dAdjointIntervalNumbers;        // [intervalCount]    intervalNumber per interval (used by ComputeHazardAdjoints)
	GPUPtr dAdjointIntervalStarts;         // [intervalCount + 1] op range per interval (used by gather kernel)
	GPUPtr dAdjointMatTransIndices;        // [intervalCount]    destination matrix offset per interval
	GPUPtr dAdjointCoalOps;                // [intervalCount]    coalescent op index per interval, -1 if none
	int* hAdjointIntervalNumbers;
	int* hAdjointCoalOps;
	int* hAdjointMatTransIndices;
	int* hAdjointIntervalStarts;
	int kAdjointIntervalNumbersSize;
	Real* hTransformedAdjointsHost;

	Real* hPopSizeGradHost;
	GPUPtr dLoewnerEigenValues;
	GPUPtr dLoewnerBranchLengths;
	GPUPtr dLoewnerBlockStarts;
	GPUPtr dLoewnerBlockDims;
	GPUPtr dLoewnerOutRateGrad;
	Real* hLoewnerEigenValues;
	Real* hLoewnerBranchLengths;
	int* hLoewnerBlockStarts;
	int* hLoewnerBlockDims;
	int kLoewnerNumBlocks;
	int kLoewnerEvalSize;
	int kLoewnerMaxM;
	bool kAdjointGradBuffersAllocated;

	bool kAdjointGradMode;
	int kActiveEigenIndexFwd;

	GPUPtr dScratchYBar;            // [operationCount * PADDED_STATE_COUNT]
	GPUPtr dScratchX;               // same shape, used by legacy pipeline only
	GPUPtr dCoalRightYBar;          // [intervalCount * PADDED_STATE_COUNT], legacy pipeline only
	GPUPtr dCoalRightX;             // same shape, legacy pipeline only
	int kScratchOpCapacity;      // allocated op slots for dScratchYBar
	int kScratchXOpCapacity;     // allocated op slots for dScratchX (legacy only)
	int kCoalRightCapacity;      // current capacity of coalRight buffers, in interval slots
	int kAdjointMaxOpsPerInterval;

	uint64_t kAdjointMetaFingerprint;     // hash over (hBastaOperationQueue, intervalStarts)
	bool kAdjointMetaCached;
	int kAdjointMetaIntervalCount;

	uint64_t kLoewnerMetaFingerprint;     // hash over eigenvalues
	bool kLoewnerMetaCached;
	int kLoewnerMetaEvalSize;

	void* kAdjointGraphExec;
	bool kAdjointGraphValid;
	uint64_t kAdjointGraphFingerprint;
	int kAdjointGraphIntervalCount;
	int kAdjointGraphAnchor;
	bool kSlabAnchorActive;
	int kAdjointGraphNumEvBlocks;    // kSlabNumEvBlocks at capture time
	long kAdjointGraphReplayCount;    // diagnostics
	long kAdjointGraphRebuildCount;
	long kAdjointGraphFallbackCount;

	bool kCfgUseForwardSlab;
	bool kCfgUseAdjointSlab;
	bool kForwardSlabPipelineEnabled;
	void* kForwardSlabGraphExec;
	bool kForwardSlabGraphValid;
	uint64_t kForwardSlabGraphFingerprint;
	int kForwardSlabGraphIntervalCount;
	int kForwardSlabGraphNumEvBlocks;
	long kForwardSlabGraphReplayCount;
	long kForwardSlabGraphRebuildCount;
	long kForwardSlabGraphFallbackCount;


	bool kAdjointSlabPipelineEnabled;
	GPUPtr dPartialsTilde;
	size_t kPartialsTildeBytes;

	GPUPtr dGEigen;

	GPUPtr* dEvecT;
	GPUPtr* dInverseEvecT;
	GPUPtr  dEvecTOrigin;
	GPUPtr  dInverseEvecTOrigin;

	GPUPtr dBranchKb;
	GPUPtr dBranchKTop;
	GPUPtr dBranchTopBuf;
	GPUPtr dBranchBotBuf;
	GPUPtr dBranchOpFirst;
	GPUPtr dBranchTimeStart;
	GPUPtr dBranchT;

	GPUPtr dCoalDestBufs;
	GPUPtr dCoalLeftAccBufs;
	GPUPtr dCoalRightAccBufs;
	GPUPtr dCoalIntervals;

	int kMaxSlabDepth;
	int* hBranchSlabStart;
	int* hCoalSlabStart;


	GPUPtr dOpInBufOff;


	GPUPtr dOpKIn;
	GPUPtr dOpKAcc;
	GPUPtr dOpHasAcc;
	GPUPtr dOpReduceTable;
	int kBastaOpReduceCount;

	GPUPtr dIntervalOpStartCSR;
	GPUPtr dIntervalOpListCSR;


	GPUPtr dHazardEigenPerOp;
	size_t kHazardEigenPerOpBytes;

	GPUPtr dSlabBlockBranchIdx;
	GPUPtr dSlabBlockChunkStart;
	GPUPtr dSlabBlockChunkLen;
	GPUPtr dSlabBlockChunkIdx;


	GPUPtr dBranchFirstBlock;
	GPUPtr dBranchSlabList;
	GPUPtr dSlabCarryOut;
	GPUPtr dSlabCarryPrefix;
	GPUPtr dSlabAlpha;
	GPUPtr dSlabCtaCarry;
	GPUPtr dSlabCtaCarryBranch;
	GPUPtr dSlabAStash;

	GPUPtr dSlabYBottomEigen;
	size_t kSlabYBottomBytes;


	GPUPtr dIntervalBranchLengths;
	size_t kIntervalBLBytes;
	size_t kIntervalOpStartBytes;
	Real*  hIntervalBranchLengths;

	GPUPtr dLoewnerExp;
	size_t kLoewnerExpBytes;


	int kSlabBlockCap;
	size_t kSlabCarryBytes;
	size_t kSlabAStashBytes;


	int* hSlabBlockBranchIdx;
	int* hSlabBlockChunkStart;
	int* hSlabBlockChunkLen;
	int* hSlabBlockChunkIdx;
	int* hSlabBlockStart;
	int* hBranchFirstBlock;

	GPUPtr dForwardBufList;
	int kForwardBufCount;

	// Capacity tracking
	int kSlabBranchCount;
	int kSlabCoalCount;
	int kSlabBranchListCap;
	int kSlabBranchTimeCap;
	int kSlabSlabCap;
	int kSlabCtaCarryCap;
	int kSlabOpCap;
	int kSlabOpReduceCap;
	int kSlabForwardBufCap;


	int* hBranchKb;
	int* hBranchKTop;
	int* hBranchTopBuf;
	int* hBranchBotBuf;
	int* hBranchOpFirst;
	int* hBranchTimeStart;
	Real* hBranchT;
	int* hCoalDestBufs;
	int* hCoalLeftAccBufs;
	int* hCoalRightAccBufs;
	int* hCoalIntervals;
	int* hBranchSlabList;
	int* hOpInBufOff;
	int* hOpKIn;
	int* hOpKAcc;
	int* hOpHasAcc;
	int* hOpReduceTable;
	int* hIntervalOpStartCSR;
	int* hIntervalOpListCSR;
	int* hForwardBufList;


	double** hStashedEval;
	int*  kStashedEvalSize;
	bool* kStashedEvalHasComplex;
	bool kLoewnerInfoBootstrapped;


	int kSlabBranchCountActive;
	int kSlabCoalCountActive;
	int kSlabBranchOpTotalActive;
	int kSlabNumEvBlocks;


	bool kBastaSlabMetadataUploaded;
	bool kBastaPipelineAnnounced;


	void* kForwardGraphExec;
	bool kForwardGraphValid;
	uint64_t kForwardGraphFingerprint;
	int kForwardGraphIntervalCount;
	int kForwardGraphOperationCount;
	long kForwardGraphReplayCount;
	long kForwardGraphRebuildCount;
	long kForwardGraphFallbackCount;

#ifdef CUDA
    struct MtbdOperationRecord {
        int kind = BEAGLE_MTBD_NODE_TIP;
        int node = -1;
        int child[2] = {-1, -1};
        int type = -1;
        const double* allowed = NULL;
        int epoch = 0;
        double age = 0.0;
        double childAge[2] = {0.0, 0.0};
        int number = -1;
    };

    struct MtbdTreeRecord {
        int rootNode = -1;
        int nodeBase = 0;
        int nodeCount = 0;
        int leafCount = 0;
        int sampledAncestorCount = 0;
        int firstOperation = 0;
        int operationCount = 0;
        double rootAge = 0.0;
        double originAge = 0.0;
        const double* rootPrior = NULL;
        int rowSpan = 0;
        int survivalConditioned = 1;
    };

    struct MtbdTableLayout {
        int typeCount = 0;
        int derivatives = 0;
        int magnusOrder = 0;
        bool slopeDiagonal = false;
        double maxAge = 0.0;
        double sigmaMax = 0.0;
        double cellLength = 0.0;
        double blockLength = 0.0;
        double nodeBound = 0.0;

        int blockCount = 0;
        std::vector<double> blockStart;
        std::vector<double> blockEnd;
        std::vector<double> hMtbdBlockH;
        std::vector<int> blockCells;
        std::vector<int> blockFirstNode;
        std::vector<int> blockEpoch;

        int nodeCount = 0;
        std::vector<double> nodeAge;

        int cellCount = 0;
        std::vector<int> cellNode;
        std::vector<int> cellBlock;
    };

    struct MtbdRateRead {
        int typeCount = 0;
        int epochCount = 0;
        bool cladogenetic = false;
        std::vector<double> birth, death, sampling, removal;
        std::vector<double> rho;
        std::vector<double> migration, crossBirth;
        std::vector<double> changeTimes;
    };

    struct MtbdExtinctionRead {
        bool interior = false;
        int node = 0;
        double step = 0.0;
        double theta = 0.0;
        double weights[4] = {0.0, 0.0, 0.0, 0.0};
        int slopeLow = 0;
        int slopeHigh = 0;
    };

    bool kMtbdAllocated;
    int kMtbdPointCapacity;
    int kMtbdNodeCapacity;
    int kMtbdOperationCapacity;
    double kMtbdCellRateTime;
    double kMtbdBlockRateTime;
    int kMtbdReadOrder;
    int kMtbdMagnusOrder;
    int kMtbdDerivatives;
    int kMtbdGaussPoints;
    double kMtbdGaussNodes[3];
    MtbdTableIndexPlan kMtbdPlan;
    int kMtbdArithmetic;
    int kMtbdParallelMinOperations;

    bool kMtbdExtinctionValid;
    int kMtbdEpochCount;
    bool kMtbdCladogenetic;
    int kMtbdRatesPerEpoch;
    int kMtbdPaddedLength;
    std::vector<double> hMtbdBirth, hMtbdDeath, hMtbdSampling, hMtbdRemoval, hMtbdRho, hMtbdMigration, hMtbdCrossBirth;
    std::vector<double> hMtbdChangeTimes, hMtbdTotalRate, hMtbdA0, hMtbdV, hMtbdR;
    std::vector<double> hMtbdPaddedDeath, hMtbdPaddedTotal, hMtbdPaddedBirth, hMtbdPaddedMT, hMtbdPaddedCT;
    std::vector<double> hMtbdPaddedA0, hMtbdPaddedR, hMtbdPaddedV;
    MtbdKernelRates hMtbdKernelRates;
    unsigned long long kMtbdGeneration;
    int kMtbdGridSize;
    int kMtbdPieceCount;
    double kMtbdMaxAge;
    int kMtbdSlopeRowCount;
    std::vector<double> hMtbdPieceStart, hMtbdPieceStep, hMtbdNodeAge, hMtbdEGrid, hMtbdEGridSlopes;
    std::vector<double> hMtbdK1, hMtbdK2, hMtbdK3, hMtbdK4, hMtbdKTmp;
    std::vector<int> hMtbdPieceCells, hMtbdPieceFirstNode, hMtbdPieceEpoch;
    unsigned long long kMtbdSourcesGeneration;
    int kMtbdSourcePointRows;
    int kMtbdSourceSlopeRows;
    bool kMtbdPointSourcesValid;
    bool kMtbdSlopeSourcesValid;
    std::vector<double> hMtbdPointSources;
    std::vector<double> hMtbdSlopeSources;
    std::vector<double> hMtbdAdjointWork;

    MtbdTableLayout hMtbdLayout;
    bool kMtbdLayoutValid;
    bool kMtbdLowerMonotone;
    bool kMtbdUpperMonotone;
    bool kMtbdTableValid;
    bool kMtbdProductsValid;
    int kMtbdNeededNodes;
    int kMtbdNeededBlocks;

    int kMtbdRowCount;
    std::vector<MtbdOperationRecord> hMtbdOperations, hMtbdIncrementalOperations;
    std::vector<double> hMtbdAllowed, hMtbdIncrementalAllowed;
    std::vector<MtbdTreeRecord> hMtbdTrees, hMtbdIncrementalTrees;
    std::vector<double> hMtbdRootPriors, hMtbdIncrementalPriors;
    std::vector<int> hMtbdLastRows;
    std::vector<double> hMtbdTreeLogL, hMtbdRootLogL;
    bool kMtbdForwardValid;
    bool kMtbdLogLikelihoodValid;
    bool kMtbdReverseValid;
    std::vector<int> hMtbdOpLevel, hMtbdMaker, hMtbdLevelOps, hMtbdMarked;
    std::vector<unsigned char> hMtbdUsed, hMtbdRowValid, hMtbdRowKind;
    std::vector<double> hMtbdRowAge, hMtbdRowChildAge;
    std::vector<double> hMtbdDensity, hMtbdLogNorm, hMtbdLeaves, hMtbdSumWork, hMtbdE, hMtbdStemTop;

    bool kMtbdRateSumsValid;
    std::vector<double> hMtbdRateSumsOuter, hMtbdRateSumsCombined;

    GPUPtr dMtbdDensity;
    GPUPtr dMtbdTop;
    GPUPtr dMtbdAdjoint;
    GPUPtr dMtbdLogNorm;
    GPUPtr dMtbdScale;
    GPUPtr dMtbdTableF;
    GPUPtr dMtbdTableG;
    GPUPtr dMtbdTableFBar;
    GPUPtr dMtbdTableGBar;
    GPUPtr dMtbdBlockLast;
    int kMtbdBlockCapacity;
    std::vector<int> hMtbdOpInts;
    std::vector<double> hMtbdOpReals, hMtbdOpCoef;

    GPUPtr dMtbdReverseOps, dMtbdReverseWeights, dMtbdReverseValues, dMtbdReverseTerms, dMtbdReverseSources;
    GPUPtr dMtbdReverseGradients, dMtbdReverseYBar, dMtbdReverseX, dMtbdReverseGathered, dMtbdReverseSlots;
    GPUPtr dMtbdReverseStems, dMtbdReversePlanInts, dMtbdReversePlanReals;
    size_t kMtbdReverseOpsBytes, kMtbdReverseWeightsBytes, kMtbdReverseValuesBytes, kMtbdReverseTermsBytes;
    size_t kMtbdReverseSourcesBytes, kMtbdReverseGradientsBytes, kMtbdReverseYBarBytes, kMtbdReverseXBytes;
    size_t kMtbdReverseGatheredBytes, kMtbdReverseSlotsBytes, kMtbdReverseStemsBytes, kMtbdReversePlanIntsBytes;
    size_t kMtbdReversePlanRealsBytes;
    std::vector<int> hMtbdRevReplay, hMtbdRevReplayTree, hMtbdRevBranches, hMtbdRevSlots, hMtbdRevEntries;
    std::vector<int> hMtbdRevTrees, hMtbdRevFill, hMtbdRevCopy, hMtbdGatherStarts;
    std::vector<unsigned char> hMtbdRevRowMark, hMtbdRevCarried, hMtbdRevHasAdjoint;
    std::vector<double> hMtbdRevWeights, hMtbdRevValues, hMtbdRevCarry, hMtbdRevE, hMtbdRevOut;

    void* hMtbdStage;
    GPUPtr dMtbdStage;
    size_t kMtbdStageBytes, kMtbdStageUsed;
    bool kMtbdStageHeld;
    std::vector<std::vector<char> > hMtbdStageSpill;

    const Real* hMtbdPriorStaged;
    double* hMtbdPriorOut;
    std::vector<int> hMtbdPriorList;
    const double* hMtbdMirrorStaged;
    const double* hMtbdRootStaged;
    int kMtbdMirrorFrom;
    size_t kMtbdMirrorSpan;
    std::vector<int> hMtbdMirrorRows, hMtbdRootOffsets;

    GPUPtr dMtbdEpoch;
    GPUPtr dMtbdRatesSaved;
    size_t kMtbdEpochBytes, kMtbdRatesSavedBytes;
    std::vector<Real> hMtbdRatesFresh, hMtbdRatesBlob;
    std::vector<double> hMtbdEpochBlob;
    GPUPtr dMtbdCellWork;

    GPUPtr dMtbdBranchX;
    size_t kMtbdBranchXBytes;
    std::vector<int> hMtbdPassChunks, hMtbdPassSteps, hMtbdPassLaunches, hMtbdRevPassLaunches, hMtbdRevLaunches;
    std::vector<int> hMtbdPassList, hMtbdPassSize, hMtbdPassParent, hMtbdPassGroup, hMtbdPassRun, hMtbdPassLevelCount;
    std::vector<int> hMtbdPassByLevel, hMtbdPassGroupStart, hMtbdPassFill;
    std::vector<long long> hMtbdPassKeys;
    std::vector<int> hMtbdRevOpEntries, hMtbdRevSegments, hMtbdRevSegmentOps, hMtbdRevPriorOffsets, hMtbdRevInts;
    std::vector<int> hMtbdRevBuckets, hMtbdStemPlan, hMtbdStemOf, hMtbdStemRows, hMtbdTreeStatus;
    std::vector<unsigned char> hMtbdRevInTree;
    std::vector<double> hMtbdRevReals;
    const double* hMtbdStemStaged;
    size_t kMtbdBranchXRows, kMtbdPlanOrderAt, kMtbdPlanChunksAt, kMtbdPlanStepsAt;
    int kMtbdPassLevels, kMtbdPassTips, kMtbdRevTips;
    bool kMtbdPassScheduled, kMtbdRevOwnSchedule;

    GPUPtr dMtbdEGrid;
    GPUPtr dMtbdEPieces;
    GPUPtr dMtbdAges;
    GPUPtr dMtbdNodeInfo;
    GPUPtr dMtbdBlocks;
    GPUPtr dMtbdBlockH;
    GPUPtr dMtbdCellBlock;
    GPUPtr dMtbdNodeE;
    GPUPtr dMtbdNodeSlope;
    GPUPtr dMtbdGaussE;
    GPUPtr dMtbdReadRows;
    GPUPtr dMtbdReadWeights;
    GPUPtr dMtbdNodeA;
    GPUPtr dMtbdNodeASlope;
    GPUPtr dMtbdGaussA;
    GPUPtr dMtbdOmega;
    GPUPtr dMtbdCellPowers;
    GPUPtr dMtbdCellM;
    GPUPtr dMtbdCellMInv;
    size_t kMtbdCellPowersBytes;
    int kMtbdSquarings;
    std::vector<double> hMtbdEPieces, hMtbdAges;
    std::vector<int> hMtbdNodeInfo, hMtbdBlocks, hMtbdBlockLast;

    GPUPtr dMtbdABar;
    GPUPtr dMtbdASlopeBar;
    GPUPtr dMtbdCellMBar;
    GPUPtr dMtbdCellMInvBar;
    std::vector<int> hMtbdGatherPlan, hMtbdGatherSent;
    bool kMtbdGatherFirst;
    GPUPtr dMtbdOmegaBar;
    GPUPtr dMtbdGaussBar;

    GPUPtr dMtbdSinkInfo;
    GPUPtr dMtbdSinkTerms;
    GPUPtr dMtbdSinkSource;
    GPUPtr dMtbdSinkChunks;
    GPUPtr dMtbdSinkSums;
    GPUPtr dMtbdPointSources;
    GPUPtr dMtbdSlopeSources;
    size_t kMtbdSinkInfoBytes, kMtbdSinkTermsBytes, kMtbdSinkSourceBytes, kMtbdSinkChunksBytes, kMtbdSinkSumsBytes;
    std::vector<int> hMtbdSinkInfo, hMtbdSinkChunks, hMtbdSinkEpochChunks;
    std::vector<double> hMtbdSinkGaussAges;
    unsigned long long kMtbdSinkPlanGrid, kMtbdSinkRowsGrid;
    bool kMtbdSinkRowsLive;
    bool kMtbdBarsValid;
    int kMtbdSinkReadGroups, kMtbdSinkChunkCount, kMtbdSinkEpochsAt, kMtbdSinkOwnersAt, kMtbdSinkOwnerCount;
    int kMtbdSinkEntries, kMtbdSinkThreads, kMtbdSinkSlots;
    size_t kMtbdSinkTermsAt, kMtbdSinkTotalsAt;

    GPUPtr dMtbdStepInfo;
    GPUPtr dMtbdStepH;
    GPUPtr dMtbdStepE;
    GPUPtr dMtbdStepShift;
    GPUPtr dMtbdStepY;
    GPUPtr dMtbdCostateQ;
    GPUPtr dMtbdCostateY;
    GPUPtr dMtbdCostateSums;
    GPUPtr dMtbdCostatePrefix;
    GPUPtr dMtbdCostateSegments;
    size_t kMtbdCostateSumsBytes, kMtbdCostatePrefixBytes, kMtbdCostateSegmentsBytes;
    std::vector<double> hMtbdStepH, hMtbdCostateKeyAges;
    std::vector<int> hMtbdStepInfo, hMtbdCostatePlan, hMtbdCostateKeyInts;
    int kMtbdCostateSegmentCount, kMtbdCostateGroupSize;
    bool kMtbdCostateHostPath;
    unsigned long long kMtbdCostateStagesGeneration;
#endif

    bool kPoolLost; // a pool was lost by a failed restore in growPool: every growth returns BEAGLE_ERROR_OUT_OF_MEMORY

    std::vector<char> hWeightsSet; // per category-weights index: written by setCategoryWeights (calculateEdgeHessian)
    // the edge Hessian's limit: every offset into its m x m accumulator fits in 32 bits (m^2 < 2^31)
    static const int kHessianMaxBranches = 46340;
    // the edge Hessian on the device once calculateEdgeHessian's checks pass (kernelsAll.cu): every pattern pass, then
    // H and the gradient in branch order. BEAGLE_SUCCESS, FLOATING_POINT (outputs written), GENERAL (stale
    // post-order partials) or OUT_OF_MEMORY (outputs untouched)
    int calcEdgeHessianDevice(const HessianTopology& t, int weightsIndex, double* outSumDerivatives,
                              double* outHessian);
    // the shared topology builder's view of this instance (buildHessianTopology, HessianTopology.h). Internal buffers and
    // matrices always count as set on the GPU; compact tips are tested first, as updatePartials does. Under MANUAL
    // transpose at padded S > 4, pre-order operations name transposed copies of P, so P comes from the sibling's
    // operation
    struct HessianInstanceView : public HessianTopologyPolicy {
        const BeagleGPUImpl* impl;
        explicit HessianInstanceView(const BeagleGPUImpl* i) : impl(i) {}
        int bufferCount() const override { return impl->kBufferCount; }
        int matrixCount() const override { return impl->kMatrixCount; }
        bool isCompact(int b) const override { return impl->dStates[b] != 0; }
        bool hasPartials(int b) const override { return impl->dPartials[b] != 0; }
        bool matrixSet(int) const override { return true; }
        bool pFromSibling() const override { return impl->kPaddedStateCount > 4 && !impl->kUsingAutoTranspose; }
    };

#ifdef BEAGLE_DEBUG_MEMORY
    std::vector<int> hDebugFailAllocations; // BEAGLE_DEBUG_MEMORY_FAIL during one ensureBufferCounts call, else empty
    int kDebugAllocationCount;              // tryAllocate calls so far in that call
#endif

protected:
    GPUInterface*  gpu;
    KernelLauncher* kernels;

    int kMatrixCount;
    int kCategoryCount;
    int kPaddedPatternCount;

    GPUPtr* dEigenValues;
    GPUPtr* dEvec;
    GPUPtr* dIevc;

    // The pools behind dEigenValues, dEvec, dIevc, dWeights and dFrequencies; kernels that add an offset to the
    // start of a pool get these, not the first per-index handle (on OpenCL that may be a one-stride sub-buffer)
    GPUPtr dEigenValuesOrigin;
    GPUPtr dEvecOrigin;
    GPUPtr dIevcOrigin;
    GPUPtr dWeightsOrigin;
    GPUPtr dFrequenciesOrigin;

    double** hCategoryRates;

    // What the adjoint kernels read besides the partials, filled for the call: eigenvectors row by row (evecT), inverse
    // eigenvectors column by column (ievc) and eigenvalues (real, imaginary, pair positions) by eigen decomposition, distances
    // by matrix index, and the gradient's accumulators by eigen decomposition.
    struct AdjointBuffers {
        GPUPtr evecT, ievc, eval, distances, gradient;
        const int*   eigenIndexForMatrix;
        const void*  allReal;   // bool by eigen decomposition
        unsigned int evalStride, distanceStride;   // Reals
        int          eigenCount;
    };
    virtual int adjointBuffers(AdjointBuffers& buffers);

    // Top pre-order operations as post-order ones (7 ints each) that the pruning kernels compute: child 1 the sibling, child 2 the
    // parent's top partials through its own branch's matrix transposed, or through the identity where it has none (the root).
    // Writes the transposed matrices into scratch matrices. BEAGLE_ERROR_NO_IMPLEMENTATION where operations rescale by themselves
    // (auto, always and dynamic scaling).
    int topAsPruningOperations(const int* operations, int operationCount, std::vector<int>& pruning);

    // True when the matrix pool exists only once a matrix is written densely (spectral: matrices hold eigen-systems).
    // Then a dense read of an index that was never written densely returns BEAGLE_ERROR_OUT_OF_RANGE.
    virtual bool denseMatricesOnDemand() const { return false; }
    virtual int denseMatrixLength() const { return kPaddedStateCount * kPaddedStateCount; }

    // ensureBufferCounts' steps for the structures of a derived class sized by the matrix count, called while the
    // counts are still the old ones when the matrix count grows to newMatrixCount. Each returns BEAGLE_SUCCESS, or an
    // error with the instance valid at the old counts. growDerivedHostArrays: larger host arrays, after the base
    // ones. growDerivedPools: device pools through growPool, after the base ones; a std::bad_alloc thrown while it
    // makes the handles of a pool that moved marks the pool lost.
    virtual int growDerivedHostArrays(int newMatrixCount) { return BEAGLE_SUCCESS; }
    virtual int growDerivedPools(int newMatrixCount) { return BEAGLE_SUCCESS; }

    // A sub-buffer of parent that is released by freeWithSubPointers(parent)
    GPUPtr createSubPointer(GPUPtr parent, size_t offset, size_t size);
    // Releases the sub-buffers made from parent by createSubPointer, then frees parent
    void freeWithSubPointers(GPUPtr parent);
    // Whether createSubPointer has made sub-buffers of parent that are not yet released
    bool hasSubPointers(GPUPtr parent) const { return hSubPointers.find(parent) != hSubPointers.end(); }
    // Moves the pool at origin (capacity slots of strideBytes) to a block of newCapacity slots that starts with its first
    // usedSlots slots; nothing changes when newCapacity <= capacity. BEAGLE_ERROR_OUT_OF_RANGE before any change when the
    // block would exceed INT_MAX elements. BEAGLE_ERROR_OUT_OF_MEMORY leaves the old pool, possibly restored at a new
    // address by the host-staged fallback (best effort: origin 0 and capacity 0 if that fails too). After such a failed
    // restore the pool stays lost (kPoolLost): every later growth returns BEAGLE_ERROR_OUT_OF_MEMORY, and the instance
    // must be finalized. On TinyGPU, a lost or failed instance returns BEAGLE_ERROR_GENERAL (BEAGLE_ERROR_OUT_OF_MEMORY
    // when GetOutOfMemory) and stages, frees and reports nothing.
    // Whenever the old block is freed, its sub-buffers are released and !hasSubPointers(origin): the caller then rebuilds
    // its handles with createSubPointer(origin, ...).
    int growPool(GPUPtr& origin, int& capacity, size_t strideBytes, int newCapacity, int usedSlots);

    /* Accessors for the pooled partials/states origins, their buffers'
     * slots and strides, and the per-eigen-decomposition matrix/eigenvalue
     * strides — needed by BeagleGPUSpectralImpl to build a single batched
     * offset-queue kernel argument (mirrors this class's own dPtrQueue
     * idiom) instead of resolving one GPUPtr per branch on the host. The
     * slot accessors (not a naive index*stride recompute) are required
     * for correctness across tip/pattern resorting, which swaps which
     * physical buffer a logical index maps to. */
    GPUPtr getPartialsOrigin() const { return dPartialsOrigin; }
    GPUPtr getStatesOrigin() const { return dStatesOrigin; }
    unsigned int getPartialsSlot(int index) const { return hPartialsSlots[index]; }
    unsigned int getStatesSlot(int index) const { return hStatesSlots[index]; }
    unsigned int getPartialsStrideElements() const { return kIndexOffsetPat; }
    unsigned int getStatesStrideElements() const { return kIndexOffsetStates; }
    // BASTA's and MTBD's queues hold element offsets
    size_t partialsOffset(int index) const { return (size_t) hPartialsSlots[index] * kIndexOffsetPat; }
    unsigned int getEvecStrideElements() const { return kEvecOffset; }
    unsigned int getEvalStrideElements() const { return kEvalOffset; }
    // For BeagleGPUFusedImpl's op table: the matrix pool and its per-index stride, and the scale pool (0 without scale
    // buffers; scalingFactorsOrigin() would dereference dScalingFactors[0]) and its per-index offset (as upPartials)
    GPUPtr getMatricesOrigin() const { return dMatricesOrigin; }
    unsigned int getMatrixStrideElements() const { return kIndexOffsetMat; }
    GPUPtr getScalingFactorsOriginRaw() const { return dScalingFactorsOrigin; }
    unsigned int getScaleBufferSizeElements() const { return (unsigned int) kScaleBufferSize; }
    // the valid scale indices; the pool's buffer of zeros (raw scalers) follows them
    int getScaleBufferCount() const { return kScaleBufferCount; }
    // BeagleGPUSpectralImpl's level-batched traversals: the valid buffer indices, and a scale buffer's handle
    int getBufferCount() const { return kBufferCount; }
    GPUPtr getScalingFactors(int index) const { return dScalingFactors[index]; }
    // the patterns summed (unpadded)
    int getPatternCount() const { return kPatternCount; }

    // Room for count matrices after the instance's own (from index kMatrixCount), whose contents do not outlive a call
    int ensureScratchMatrices(int count);

    // PREORDER_TRANSPOSE_AUTO: transposes each operation's own matrix into scratch matrices, which newOperation names
    int transposeTransitionMatricesOnTheFly(const int *operations,
                                            int operationCount,
                                            std::vector<int>& newOperation);

    // BeagleGPUFusedImpl's pre-order: the matrices are transposed on the fly (PREORDER_TRANSPOSE_AUTO, more than 4 states)
    bool usesAutoTranspose() const { return kUsingAutoTranspose; }

    // Gives each of count operations a level from 0: one past every earlier operation that writes a buffer it reads or
    // writes, or reads the buffer it writes, so that a level's operations may run together after the levels before it.
    // An operation reads readsPerOperation buffers (reads, BEAGLE_OP_NONE for none) and writes one (writes), all in
    // [0, bufferCount). Fills levelOf, levelStart (a level's first position in order, levels + 1 entries) and order (the
    // operations by level, each level in call order), with lastWrite and lastRead as scratch; returns the number of levels.
    static int scheduleLevels(int count, int readsPerOperation, const int* reads, const int* writes, int bufferCount,
                              std::vector<int>& levelOf, std::vector<int>& levelStart, std::vector<int>& order,
                              std::vector<int>& lastWrite, std::vector<int>& lastRead);

    virtual void dispatchPrunePP(GPUPtr p1, GPUPtr p2, GPUPtr p3,
                                  int c1MatIdx, int c2MatIdx,
                                  GPUPtr scalingFactors, GPUPtr cumulativeScaling,
                                  unsigned int startPattern, unsigned int endPattern,
                                  int rescale, int streamIndex, int waitIndex);
    virtual void dispatchPruneSP(GPUPtr s1, GPUPtr p2, GPUPtr p3,
                                  int c1MatIdx, int c2MatIdx,
                                  GPUPtr scalingFactors, GPUPtr cumulativeScaling,
                                  unsigned int startPattern, unsigned int endPattern,
                                  int rescale, int streamIndex, int waitIndex);
    virtual void dispatchPruneSS(GPUPtr s1, GPUPtr s2, GPUPtr p3,
                                  int c1MatIdx, int c2MatIdx,
                                  GPUPtr scalingFactors, GPUPtr cumulativeScaling,
                                  unsigned int startPattern, unsigned int endPattern,
                                  int rescale, int streamIndex, int waitIndex);
    // A degree-2 (single-child) post-order operation, child 2 BEAGLE_OP_NONE: p3 = P(c1MatIdx) c1. Reached only from a
    // subclass whose checkSingleChild accepts degree 2 (BeagleGPUSpectralImpl)
    virtual void dispatchPruneDegree2(GPUPtr c1, bool c1IsStates, GPUPtr p3,
                                      int c1MatIdx,
                                      GPUPtr scalingFactors, GPUPtr cumulativeScaling,
                                      unsigned int startPattern, unsigned int endPattern,
                                      int rescale, int streamIndex, int waitIndex) {}

    // Degree-2 (single-child) nodes, a second child or sibling of BEAGLE_OP_NONE: BEAGLE_ERROR_NO_IMPLEMENTATION if an
    // operation has one, BEAGLE_SUCCESS otherwise. BeagleGPUSpectralImpl computes them and accepts every operation
    virtual int checkSingleChild(const int* operations,
                                 int operationCount,
                                 int numOps);

public:
    BeagleGPUImpl();

    virtual ~BeagleGPUImpl();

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
                       long long requirementFlags);

    int getInstanceDetails(BeagleInstanceDetails* retunInfo);

    int setCPUThreadCount(int threadCount);

    int setTipStates(int tipIndex,
                     const int* inStates);

    int setTipPartials(int tipIndex,
                       const double* inPartials);

    int setRootPrePartials(const int* bufferIndices,
                           const int* stateFrequenciesIndices,
                           int count);

    int setPartials(int bufferIndex,
                    const double* inPartials);

    int getPartials(int bufferIndex,
				    int scaleIndex,
                    double* outPartials);

    int getPartialsBatch(const int* bufferIndices,
                         const int* scaleIndices,
                         int count,
                         double* outPartials);

    int setEigenDecomposition(int eigenIndex,
                              const double* inEigenVectors,
                              const double* inInverseEigenVectors,
                              const double* inEigenValues);

    int setStateFrequencies(int stateFrequenciesIndex,
                            const double* inStateFrequencies);

    int setCategoryWeights(int categoryWeightsIndex,
                           const double* inCategoryWeights);

    int setPatternWeights(const double* inPatternWeights);

    int setPatternPartitions(int partitionCount,
                             const int* inPatternPartitions);

    int setCategoryRates(const double* inCategoryRates);

    int setCategoryRatesWithIndex(int categoryRatesIndex,
                                  const double* inCategoryRates);

    int setTransitionMatrix(int matrixIndex,
                            const double* inMatrix,
                            double paddedValue);

    int setDifferentialMatrix(int matrixIndex,
                              const double* inMatrix);

    int setTransitionMatrices(const int* matrixIndices,
                              const double* inMatrices,
                              const double* paddedValues,
                              int count);

    int getTransitionMatrix(int matrixIndex,
                            double* outMatrix);

  	int convolveTransitionMatrices(const int* firstIndices,
                                   const int* secondIndices,
                                   const int* resultIndices,
                                   int matrixCount);

	int addTransitionMatrices(const int* firstIndices,
							  const int* secondIndices,
							  const int* resultIndices,
							  int matrixCount);

    int transposeTransitionMatrices(const int* inputIndices,
                                    const int* resultIndices,
                                    int matrixCount);

    int updateTransitionMatrices(int eigenIndex,
                                 const int* probabilityIndices,
                                 const int* firstDerivativeIndices,
                                 const int* secondDerivativeIndices,
                                 const double* edgeLengths,
                                 int count);
    
     int updateTransitionMatricesGrad(const int* probabilityIndices,
                                      const double* edgeLengths,
                                      int count);

    int updateTransitionMatricesWithModelCategories(int* eigenIndices,
                                 const int* probabilityIndices,
                                 const int* firstDerivativeIndices,
                                 const int* secondDerivativeIndices,
                                 const double* edgeLengths,
                                 int count);

    int updateTransitionMatricesWithMultipleModels(const int* eigenIndices,
                                                   const int* categoryRateIndices,
                                                   const int* probabilityIndices,
                                                   const int* firstDerivativeIndices,
                                                   const int* secondDerivativeIndices,
                                                   const double* edgeLengths,
                                                   int count);

    int updatePartials(const int* operations,
                       int operationCount,
                       int cumulativeScalingIndex,
                       BeaglePartialsType partialsType);

    int updatePrePartials(const int *operations,
                          int count,
                          int cumulativeScaleIndex,
                          BeaglePartialsType preorderType);

	int calculateEdgeDerivative(const int *postBufferIndices,
								const int *preBufferIndices,
								const int rootBufferIndex,
								const int *firstDerivativeIndices,
								const int *secondDerivativeIndices,
								const int categoryWeightsIndex,
								const int categoryRatesIndex,
								const int stateFrequenciesIndex,
								const int *cumulativeScaleIndices,
								int count,
								double *outFirstDerivative,
								double *outDiagonalSecondDerivative);

    // beagleCalculateEdgeHessian: double-precision GPU instances only. Checks, in order: the loss check; instance-level
    // NO_IMPLEMENTATION (dense matrices on demand, single precision, no Hessian support on the device); NULL
    // arguments (GENERAL); counts and the weights index
    // (OUT_OF_RANGE); the shared topology checks (OUT_OF_RANGE); degree-2 nodes (NO_IMPLEMENTATION); more than
    // kHessianMaxBranches branches (OUT_OF_MEMORY); then calcEdgeHessianDevice.
    int calculateEdgeHessian(const int* postBufferIndices,
                             const int* preBufferIndices,
                             const int* derivativeMatrixIndices,
                             const int* categoryWeightsIndices,
                             int count,
                             const BeagleOperation* preOrderOperations,
                             int operationCount,
                             double* outSumDerivatives,
                             double* outHessian);

    int calculateEdgeDerivatives(const int *postBufferIndices,
                                 const int *preBufferIndices,
                                 const int *derivativeMatrixIndices,
                                 const int *categoryWeightsIndices,
                                 const int *categoryRatesIndices,
                                 const int *cumulativeScaleIndices,
                                 int count,
                                 double *outDerivatives,
                                 double *outSumDerivatives,
                                 double *outSumSquaredDerivatives);

    int calculateAdjointCrossProducts(const int *postBufferIndices,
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
                                      const int cumulativeScaleIndex = BEAGLE_OP_NONE);

    int calculateAdjointDerivative(const BeagleBranchOperation *operations,
                                   const int categoryRatesIndex,
                                   const int categoryWeightsIndex,
                                   const int rootPostOrderIndex,
                                   const int stateFrequenciesIndex,
                                   const int operationCount,
                                   double *outSumDerivatives,
                                   double *outSumSquaredDerivatives);

    int updatePartialsByPartition(const int* operations,
                                  int operationCount);

    int updatePrePartialsByPartition(const int* operations,
                                     int operationCount,
                                     BeaglePartialsType preorderType);

    int waitForPartials(const int* destinationPartials,
                        int destinationPartialsCount);

    int accumulateScaleFactors(const int* scalingIndices,
                               int count,
                               int cumulativeScalingIndex);

    int accumulateScaleFactorsByPartition(const int* scalingIndices,
                                          int count,
                                          int cumulativeScalingIndex,
                                          int partitionIndex);

    int removeScaleFactors(const int* scalingIndices,
                           int count,
                           int cumulativeScalingIndex);

    int removeScaleFactorsByPartition(const int* scalingIndices,
                                      int count,
                                      int cumulativeScalingIndex,
                                      int partitionIndex);

    int resetScaleFactors(int cumulativeScalingIndex);

    int resetScaleFactorsByPartition(int cumulativeScalingIndex, int partitionIndex);

    int copyScaleFactors(int destScalingIndex,
                         int srcScalingIndex);

    int getScaleFactors(int srcScalingIndex,
                        double* scaleFactors);

    int calculateRootLogLikelihoods(const int* bufferIndices,
                                    const int* categoryWeightsIndices,
                                    const int* stateFrequenciesIndices,
                                    const int* cumulativeScaleIndices,
                                    int count,
                                    double* outSumLogLikelihood);

    int calculateRootLogLikelihoodsByPartition(const int* bufferIndices,
                                               const int* categoryWeightsIndices,
                                               const int* stateFrequenciesIndices,
                                               const int* cumulativeScaleIndices,
                                               const int* partitionIndices,
                                               int partitionCount,
                                               int count,
                                               double* outSumLogLikelihoodByPartition,
                                               double* outSumLogLikelihood);

    int calculateEdgeLogLikelihoods(const int* parentBufferIndices,
                                    const int* childBufferIndices,
                                    const int* probabilityIndices,
                                    const int* firstDerivativeIndices,
                                    const int* secondDerivativeIndices,
                                    const int* categoryWeightsIndices,
                                    const int* stateFrequenciesIndices,
                                    const int* cumulativeScaleIndices,
                                    int count,
                                    double* outSumLogLikelihood,
                                    double* outSumFirstDerivative,
                                    double* outSumSecondDerivative);

    int calculateEdgeLogLikelihoodsByPartition(const int* parentBufferIndices,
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
                                               double* outSumSecondDerivative);

	int calculateCrossProducts(const int *postBufferIndices,
							   const int *preBufferIndices,
							   const int *categoryRatesIndices,
							   const int *categoryWeightsIndices,
							   const double *edgeLengths,
							   int count,
							   double *outSumDerivatives,
							   double *outSumSquaredDerivatives);

    int getLogLikelihood(double* outSumLogLikelihood);

    int getDerivatives(double* outSumFirstDerivative,
                       double* outSumSecondDerivative);

    int getSiteLogLikelihoods(double* outLogLikelihoods);

    int getSiteDerivatives(double* outFirstDerivatives,
                           double* outSecondDerivatives);

    int ensureBufferCounts(int partialsBufferCount,
                           int matrixBufferCount,
                           int scaleBufferCount);

    int updateInnerBastaPartials(const int * operations, const int * intervals, int i, int begin, int end, GPUPtr sizes, GPUPtr coalescent);

    // inStride: the integers per operation of operations (BEAGLE_BASTA_OP_COUNT_V5 for _v5); the queue keeps 8
    void uploadBastaOperationQueue(const int* operations, int count, int inStride = BEAGLE_BASTA_OP_COUNT);

    int uploadBastaSlabMetadata(const int* packed, int packedLen);

    int getBastaSlabConstants(int* opsPerBlock, int* indexOffsetPat);

    int ensureLoewnerInfoUploaded(int eigenIndex);

    // BASTA's per-eigen raw and transposed eigenvectors (dRawEvec, dRawIevc, dEvecT, dInverseEvecT), which only the
    // BASTA calls read: allocated by the first call that reads them, and filled there for the decompositions already
    // set; from then on setEigenDecomposition uploads them too. Evec and Ievc are setEigenDecomposition's padded,
    // untransposed matrices.
    void ensureBastaEigenBuffers();
    void uploadBastaEigenBuffers(int eigenIndex, const Real* Evec, const Real* Ievc);

	int updateBastaPartials(const int* operations,
                            int operationCount,
                            const int* intervals,
                            int intervalCount,
                            int populationSizesIndex,
                            int coalescentIndex);

     int updateBastaPartialsGrad(const int* operations,
  		 					int operationCount,
  		 					const int* intervals,
  		 					int intervalCount,
                             int populationSizesIndex,
                             int coalescentIndex);

	int accumulateBastaPartials(const int* operations,
	     				  		int operationCount,
	     				  		const int* segments,
	     				  		int segmentCount,
                                const double* intervalLengths,
                                const int populationSizesIndex,
                                int coalescentIndex,
                                double* out);
    
     int accumulateBastaPartialsGrad(const int *operations,
                                     const int operationCount,
                                     const int *intervalStarts,
                                     const int intervalStartsCount,
                                     const double *intervalLengths,
                                     const int populationSizesIndex,
                                     const int coalescentIndex,
                                     int eigenIndex,
                                     int partialAdjointBufferBase,
                                     int matrixAdjointBufferBase,
                                     double *popSizeGradOut,
                                     double *out);

    int allocateBastaBuffers(int bufferCount,
                             int bufferLength,
                             int partialsCount,
                             int initial,
                             int numThreads);

    int allocateBastaGradBuffers(int partialsCount);

    int getBastaBuffer(int bufferIndex,
                       double* out);

    int accumulateEigenBasisGradient(int eigenIndex,
                                     int matrixAdjointBufferBase,
                                     const double* branchLengths,
                                     int matrixCount,
                                     int hasComplexEigenvalues,
                                     double* outRateGradient);

    int setBastaPopulationSizes(const double* combinedSizesIntegrals,
                                int requiredStorageSize);

    int setBastaPopulationSizesBuffer(const double* combinedSizesIntegrals,
                                      int requiredStorageSize,
                                      int bufferIndex);

    int setCurrentPopulationSizeBuffer(int bufferIndex);

    int updateBastaPartials_v5(const int* operations,
                               int operationCount,
                               const int* intervals,
                               int intervalCount,
                               int populationSizesIndex,
                               int coalescentIndex);

    int updateBastaPartialsGrad_v5(const int* operations,
                                   int operationCount,
                                   const int* intervals,
                                   int intervalCount,
                                   int populationSizesIndex,
                                   int coalescentIndex);

    int accumulateBastaPartials_v5(const int* operations,
                                   int operationCount,
                                   const int* intervalStarts,
                                   int intervalStartsCount,
                                   const double* intervalLengths,
                                   const int populationSizesIndex,
                                   int coalescentIndex,
                                   double* out);

    int accumulateBastaPartialsGrad_v5(const int* operations,
                                       int operationCount,
                                       const int* intervalStarts,
                                       int intervalStartsCount,
                                       const double* intervalLengths,
                                       const int populationSizesIndex,
                                       int coalescentIndex,
                                       int eigenIndex,
                                       int partialAdjointBufferBase,
                                       int matrixAdjointBufferBase,
                                       double* popSizeGradOut,
                                       double* out);

    int allocateMtbdBuffers(int extinctionPointCapacity,
                            int tableNodeCapacity,
                            int operationCapacity,
                            double cellRateTime,
                            double blockRateTime,
                            int tableReadOrder,
                            int magnusOrder,
                            const MtbdTableIndexPlan* plan);

    int updateMtbdTable(const MtbdExtinctionGrid* grid,
                        const double* pieceAges,
                        const int* pieceSteps,
                        const int* pieceEpochs,
                        const double* changeTimes,
                        const MtbdRateBuffers* rates);

    int updateMtbdPartials(const int* operations,
                           int operationCount,
                           const double* opAges,
                           const MtbdRateBuffers* rates);

    int updateMtbdPartialsIncremental(const int* operations,
                                      int operationCount,
                                      const double* opAges,
                                      const int* trees,
                                      int treeCount,
                                      const double* treeAges,
                                      const int* nodeRows,
                                      const MtbdRateBuffers* rates,
                                      double* outTreeLogLikelihoods);

    int accumulateMtbdPartials(const int* operations,
                               int operationCount,
                               const int* trees,
                               int treeCount,
                               const double* treeAges,
                               const MtbdRateBuffers* rates,
                               double* outTreeLogLikelihoods);

    int accumulateMtbdPartialsGrad(const int* operations,
                                   int operationCount,
                                   const int* trees,
                                   int treeCount,
                                   const double* treeAges,
                                   const MtbdRateBuffers* rates,
                                   int partialAdjointBufferBase,
                                   int matrixAdjointBufferBase,
                                   double* treeRateGradients);

    int updateMtbdFlowCellsGrad(const MtbdRateBuffers* rates,
                                int matrixAdjointBufferBase,
                                double* rateGradient);

    int updateMtbdExtinctionGrad(const MtbdRateBuffers* rates,
                                 double* rateGradient);

    int getMtbdBuffer(int bufferIndex,
                      double* out);

    int setMtbdBuffer(int bufferIndex,
                      const double* in);

private:

#ifdef FW_TINYGPU
    // appends a record (or fuses a remove into the last one) when deferral is on and the indices are valid pool slots;
    // false otherwise, and the caller launches as before
    bool deferScaleOp(unsigned int kind, int dest, int source, int factor);
    void flushScaleOps();
    static void flushScaleOpsHook(void* impl) { static_cast<BeagleGPUImpl*>(impl)->flushScaleOps(); }
#endif

    // the _v5 functions' checks and, once they pass, the row buffers; then the sizes (half 0) or integrals (half 1) of
    // the current population-size buffer, a row per intervalNumber, into rows
    int prepareBasta_v5(const int* operations,
                        int operationCount,
                        const int* intervalStarts,
                        int intervalStartsCount);

    void uploadBastaRows_v5(GPUPtr rows, int half);

    virtual char* getInstanceName();

    // Every device allocation growPool and ensureBufferCounts make
#ifdef BEAGLE_DEBUG_MEMORY
    // fails the allocations BEAGLE_DEBUG_MEMORY_FAIL lists; with BEAGLE_DEBUG_MEMORY_SCRIBBLE set, fills new memory with
    // 0x3f bytes
    GPUPtr tryAllocate(size_t bytes);
#else
    GPUPtr tryAllocate(size_t bytes) { return gpu->TryAllocateMemory(bytes); }
#endif

    int growBufferCounts(int partialsBufferCount, int matrixBufferCount, int scaleBufferCount); // ensureBufferCounts

    void  allocateMultiGridBuffers();

    // The adjoint (calculateAdjointCrossProducts)
    /* The adjoint's per-site log likelihoods (unscaled), sized like
     * dIntegrationTmp but apart from it: getSiteLogLikelihoods reads
     * dIntegrationTmp, the last likelihood calculation's (scaled) values.
     * Row 0 is the root's; rows 1.. (kAdjointSiteLogLkRows in all, each
     * kAdjointSiteLogLkStride Reals) hold the rescaled branches' own
     * (kernelAdjointScaledSiteLogLk), grown with the most branches rescaled
     * in one call. */
    GPUPtr  dAdjointSiteLogLk;
    int          kAdjointSiteLogLkRows;
    unsigned int kAdjointSiteLogLkStride;

    /* Offset-queue for the batched adjoint kernel: one 13-unsigned-int record
     * per branch (see STATUS.md for fields 0-8; 9-12 are the branch's row in
     * dAdjointSiteLogLk, 0 if not rescaled, and its post, pre and root scale
     * buffers' offsets in the scale pool), addressed via
     * slots of the pooled partials and states and integer offsets into the
     * evec/ievc/eigenvalue/distance/gradient origins — never per-branch device pointers. Grown
     * lazily since branch count varies per calculateAdjointCrossProducts
     * call and isn't known at createInstance time. */
    static const int kAdjointQueueFieldsPerBranch = 13;
    GPUPtr        dAdjointQueue;
    unsigned int* hAdjointQueue;
    int           kAdjointQueueCapacity;

    /* The low-rank adjoint (more than 4 states, at most ADJOINT_LOWRANK_MAX_PATTERNS patterns:
     * kernelAdjointLowRank{Prep,Slab,Reduce}N), all set up in calculateAdjointCrossProducts. hAdjointQueuePos: a call's
     * branches' records, stably sorted by eigen decomposition. dAdjointLowRankScratch: a chunk's slot records, then one
     * S x S plane per slab; grown only. */
    std::vector<int> hAdjointQueuePos;
    GPUPtr           dAdjointLowRankScratch;
    size_t           kAdjointLowRankScratchReals;

    /* A dense instance's adjoint: what its kernels read besides the partials. The host keeps each eigen decomposition as
     * given, and each matrix's eigen decomposition (-1: none) and distances (edge length times category rate); the device
     * buffers are made and filled on the first adjoint call (adjointBuffers), so other instances have none. The spectral
     * implementation has buffers of its own. */
    struct AdjointEigen { std::vector<double> evec, ievc, eval; bool set = false, dirty = false; };
    std::vector<AdjointEigen> hAdjointEigen;
    std::vector<int>  hAdjointEigenIndex;
    std::vector<Real> hAdjointDistances;
    std::vector<char> hAdjointAllReal;
    bool              kAdjointDistancesDirty;
    unsigned int      kAdjointDistanceStride, kAdjointEvalStride;
    int               kAdjointDistanceCapacity;   // matrices in dAdjointDistances
    GPUPtr dAdjointEvecT, dAdjointIevc, dAdjointEval, dAdjointDistances, dAdjointGradient;

    // updateTransitionMatrices*: the branches' eigen decompositions (eigenIndices, or eigenIndex for all) and lengths
    void recordAdjointBranches(const int* eigenIndices, int eigenIndex, const int* categoryRateIndices,
                               const int* matrixIndices, const double* edgeLengths, int count);

    int  reorderPatternsByPartition();

    // a buffer of pattern weights, those of the padding patterns 0: setPatternWeights and the reordering write the first
    // kPatternCount, and calcEdgeFirstDerivatives and calcCrossProducts read kPaddedPatternCount
    GPUPtr allocatePatternWeights();

    int setMatrixBufferImpl(int matrixIndex,
                            const double* inMatrix,
                            double paddedValue,
                            bool transpose);
    int ensureDenseMatrixPool();
    bool isDenseMatrix(int matrixIndex) const; // a valid index with dense contents

    int upPartials(bool byPartition,
                   const int* operations,
                   int operationCount,
                   int cumulativeScalingIndex,
                   BeaglePartialsType partialsType);

	int upPrePartials(bool byPartition,
					  const int* operations,
					  int count,
					  int cumulativeScaleIndex,
					  BeaglePartialsType preorderType);

	int upPrePartialsBottom(bool byPartition,
					        const int* operations,
					        int count,
					        int cumulativeScaleIndex);

	int upPrePartialsTop(bool byPartition,
					     const int* operations,
					     int count,
					     int cumulativeScaleIndex);

	void initDerivatives(int replicates);

	int calcEdgeFirstDerivatives(const int *postBufferIndices, const int *preBufferIndices, const int *firstDerivativeIndices,
								 const int *categoryWeightsIndices, const int *scaleIndices, int count,
								 double *outFirstDerivatives,
								 double *outSumFirstDerivatives,
								 double *outSumSquaredFirstDerivatives);

	int calcCrossProducts(const int *postBufferIndices,
						  const int *preBufferIndices,
						  const int *categoryRateIndices,
						  const int *categoryWeightIndices,
						  const double* edgeLengths,
						  int totalCount,
						  double *outCrossProducts);

#ifdef CUDA
    int updateMtbdExtinction(const MtbdExtinctionGrid* grid,
                             const double* pieceAges,
                             const int* pieceSteps,
                             const int* pieceEpochs,
                             const double* changeTimes,
                             const MtbdRateBuffers* rates);

    int updateMtbdFlowCells();

    int updateMtbdFlowTable();

    int reverseMtbdPartials(const int* operations,
                            int operationCount,
                            const int* trees,
                            int treeCount,
                            const double* treeAges,
                            const MtbdRateBuffers* rates,
                            int partialAdjointBufferBase,
                            double* treeRateGradients);

    int gatherMtbdDeposits(int matrixAdjointBufferBase);

    int updateMtbdFlowTableGrad(int matrixAdjointBufferBase);
#endif

    void freeBastaGradBuffers();

    void freeMtbdBuffers();

#ifdef CUDA
    void dropMtbdPasses();

    void dropMtbdTable();

    void dropMtbdGrid();

    int prepareMtbdExtinction(const MtbdExtinctionGrid* grid,
                              const double* pieceAges,
                              const int* pieceSteps,
                              const int* pieceEpochs,
                              const double* changeTimes,
                              const MtbdRateRead& read);

    void setMtbdExtinctionGeometry(const int* pieceSteps, int pieceCount, double maxAge, int readOrder);

    void integrateMtbdExtinction();

    void integrateMtbdExtinctionStep(double* state, double from, double to);

    void setMtbdExtinctionRow(int node, const double* state);

    bool integrateMtbdExtinctionFast();

    void updateMtbdExtinctionSlopes();

    void getMtbdExtinction(double age, double* out) const;

    bool locateMtbdExtinction(double age, MtbdExtinctionRead& out) const;

    int findMtbdExtinctionPiece(double age) const;

    int findMtbdNodePiece(int n) const;

    int getMtbdSlopeNode(int row) const;

    int getMtbdSlopeEpoch(int row) const;

    int growMtbdBuffer(GPUPtr& buffer, size_t& held, size_t bytes);

    bool ensureMtbdStage(size_t bytes);

    void prepareMtbdStageDownload();

    void uploadMtbdStaged(GPUPtr dst, const void* src, size_t bytes);

    void* downloadMtbdStaged(GPUPtr src, size_t bytes);

    void* downloadMtbdStagedRows(GPUPtr src, const int* offsets, int rowCount, int rowLength);

    void synchronizeMtbdStage();

    int checkMtbdRateBuffers(const MtbdRateBuffers* rates);

    int readMtbdRates(const MtbdRateBuffers* rates, MtbdRateRead* out);

    void setMtbdRates(const MtbdRateRead& read);

    const MtbdKernelRates& getMtbdKernelRates() const;

    void calcMtbdExtinctionDerivative(const double* e, int epoch, double* out) const;

    void calcMtbdGeneratorShift(int epoch, const double* e, double* shift) const;

    void multiplyMtbdGeneratorTransposed(int epoch, const double* e, const double* shift, const double* u,
                                         double* out) const;

    void accumulateMtbdRateDerivatives(int epoch, const double* e, const double* adjointE, double weight,
                                       double* gradient) const;

    int checkMtbdRates(const MtbdRateBuffers* rates, bool onDevice);

    int readMtbdRateFlag();

    void uploadMtbdEpochs();

    void downloadMtbdFrequencies(const std::vector<int>& indices, double* out);

    void getMtbdFrequencies();

    void copyMtbdPartials(const std::vector<int>& rows, double* values);

    int prepareMtbdOperations(const int* operations,
                              int count,
                              const double* opAges,
                              std::vector<MtbdOperationRecord>& passOps,
                              std::vector<double>& allowedRows);

    int prepareMtbdTrees(const int* operations,
                         int opCount,
                         const int* trees,
                         int treeCount,
                         const double* treeAges);

    static bool scheduleMtbdLevels(const MtbdOperationRecord* operations,
                                   int count,
                                   int rows,
                                   std::vector<int>& maker,
                                   std::vector<unsigned char>& used,
                                   int* level,
                                   int* levelCount);

    static int getMtbdTreeSpan(const MtbdTreeRecord& tree);

    int calcMtbdTableLayout(MtbdTableLayout& out) const;

    int findMtbdLowerBlock(double age) const;

    int findMtbdUpperBlock(double age) const;

    int locateMtbdCell(int block, double age, double weights[2][3]) const;

    bool hasMtbdFiniteTableInputs(const MtbdTableLayout& layout);

    void prepareMtbdTableInputs(const MtbdTableLayout& layout);

    void uploadMtbdTableInputs(const MtbdTableLayout& layout);

    int prepareMtbdOperationPlan(const int* operations,
                                 const std::vector<MtbdOperationRecord>& passOps,
                                 int* failedOperation);

    int dispatchMtbdForward(const std::vector<MtbdOperationRecord>& passOps, bool storeX);

    void addMtbdPassStep(const int* operations, int count);

    void scheduleMtbdPassLevel(int* operations, int count);

    void addMtbdPassLevel(int* operations, int count, int width);

    int getMtbdPassWidth();

    void scheduleMtbdPasses(const int* list, int count, bool scheduled, std::vector<int>& launches, int* tipCount);

    int checkMtbdTree(const MtbdTreeRecord& tree,
                      const MtbdOperationRecord* operations,
                      const int* nodeRows);

    int dispatchMtbdStems(const int* treeOperations,
                          const std::vector<MtbdTreeRecord>& trees,
                          const MtbdOperationRecord* operations,
                          const int* nodeRows);

    void updateMtbdRowFlags(const std::vector<MtbdOperationRecord>& passOps);

    void downloadMtbdRows(const std::vector<MtbdTreeRecord>& trees);

    void updateMtbdRowMirrors(int treeCount);

    double calcMtbdTreeLogLikelihood(const MtbdTreeRecord& tree,
                                     const MtbdOperationRecord* operations,
                                     const int* nodeRows,
                                     int index);

    int checkMtbdOperations(const int* operations, int operationCount) const;

    int countMtbdSinkCells(int node, int& block) const;

    void addMtbdSinkChunk(int from, int to, int& block, int& below, int points);

    int findMtbdSinkAbove(const double* ages, int from, int count, int row) const;

    int prepareMtbdSink();

    bool isMtbdSinkRowsLive() const;

    int uploadMtbdSourceRows();

    void downloadMtbdSourceRows();

    int accumulateMtbdSinkCalls(double* rateGradient);

    void flushMtbdRateSums(double* gradient);

    bool isMtbdSourcesBound() const;

    int bindMtbdExtinctionSources();

    int addMtbdExtinctionSource(double age, int type, double value);

    void addMtbdPointSource(int node, int type, double value);

    void ensureMtbdPointSources();

    void ensureMtbdSlopeSources();

    int flushMtbdDerivativeSources(double* gradient);

    int accumulateMtbdExtinctionAdjoint(double* gradient);

    void reverseMtbdExtinctionStep(double upper, double h, double* gradient);

    void calcMtbdAdjointDerivatives(const double* y, const double* e, int epoch, double* out);

    int uploadMtbdReverse(GPUPtr& buffer, size_t& held, const void* values, size_t bytes);

    static size_t calcMtbdAlignedBytes(size_t bytes);

    static int getMtbdCostateSegments(int d);

    int addMtbdReverseBranch(int row, double lower, double upper, bool deposits);

    int prepareMtbdReversePlan(int operationCount, int treeCount);

    int addMtbdSeedTerms(const MtbdTreeRecord& tree, double* gradient);

    int prepareMtbdCostate();

    int sweepMtbdCostate(double* rateGradient);
#endif
};

BEAGLE_GPU_TEMPLATE
class BeagleGPUImplFactory : public BeagleImplFactory {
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

template <typename Real>
void modifyFlagsForPrecision(long long* flags, Real r);

} // namspace device
}	// namespace gpu
}	// namespace beagle

#include "libhmsbeagle/GPU/BeagleGPUImpl.hpp"

#endif // __BeagleGPUImpl__
