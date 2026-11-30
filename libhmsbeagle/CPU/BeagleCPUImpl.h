/*
 *  BeagleCPUImpl.h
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

#ifndef __BeagleCPUImpl__
#define __BeagleCPUImpl__

#ifdef HAVE_CONFIG_H
#include "libhmsbeagle/config.h"
#endif

#include "libhmsbeagle/BeagleImpl.h"
#include "libhmsbeagle/CPU/Precision.h"
#include "libhmsbeagle/CPU/EigenDecomposition.h"
#include "libhmsbeagle/CPU/AdjointMethods.h"

#include <algorithm>
#include <memory>
#include <vector>
#include <thread>
#include <future>
#include <queue>
#include <condition_variable>
#include <mutex>
#include <functional>

//#define BEAGLE_CACHE_FRIENDLY

#define BEAGLE_CPU_GENERIC	REALTYPE, T_PAD, P_PAD
#define BEAGLE_CPU_TEMPLATE	template <typename REALTYPE, int T_PAD, int P_PAD>

#define BEAGLE_CPU_FACTORY_GENERIC	REALTYPE
#define BEAGLE_CPU_FACTORY_TEMPLATE	template <typename REALTYPE>

#define T_PAD_DEFAULT   1   // Pad transition matrix rows with an extra 1.0 for ambiguous characters
#define P_PAD_DEFAULT   0   // No partials padding necessary for non-SSE implementations

//  TODO: assess following cut-offs dynamically
#define BEAGLE_CPU_ASYNC_HW_THREAD_COUNT_THRESHOLD     16  // CPU category threshold
#define BEAGLE_CPU_ASYNC_MIN_PATTERN_COUNT_LOW         256 // do not use CPU auto-threading for problems with fewer patterns on CPUs with many cores
#define BEAGLE_CPU_ASYNC_MIN_PATTERN_COUNT_HIGH        768 // do not use CPU auto-threading for problems with fewer patterns on CPUs with few cores
#define BEAGLE_CPU_ASYNC_LIMIT_PATTERN_COUNT       262144  // do not use all CPU cores for problems with fewer patterns

namespace beagle {
namespace cpu {

template <typename T>
struct always_false : std::false_type {};

struct States {};
struct Partials {};
struct None {};

struct WithRotation {};

// The tree of one beagleCalculateEdgeHessian call (BeagleCPUImpl.hpp). Slots are the branches in DFS post-order,
// children taken in the order of their pre-order operations, so the subtree of slot x is the slot range [begin[x], x]
// and the subtree of a first child precedes that of its sibling.
struct HessianTopology {
    int m = 0;                          // branches = slots
    int rootPre = -1;                   // root prior buffer (the child1Partials that is never a destination)
    std::vector<int> rootChildren;      // slots of the root's children (one at a degree-2 root)
    std::vector<int> branch, post, pre, P, Q, begin, child1, child2;  // per slot; child = -1 if none
    std::vector<char> compact;          // per slot: the post buffer holds compact tip states
};

// One pass over n consecutive slots of one rate category (calcHessianSlots), in place: each slot is rows x S doubles
// (S = states, row stride S) and the slots are back to back from Z. Per slot s, in this order:
//   - s < lifted: the lift z <- P z, with P = P_c of this category as doubles (row stride ldP);
//   - case 2: xAcc[4 s + r] += <X_r, z> for r < nX (at most 4), with X_r at X + r rows S;
//   - f set: pdot z <- z o f, then case 1: c1Acc[s] += <z, sv>.
// f, sv and every X_r are rows x S, the same for every slot. scratch has room for max(n, 4) slots (a lift temporary)
struct HessianSlotPass {
    int states = 0, rows = 0, n = 0, lifted = 0, ldP = 0, nX = 0;
    double* Z = nullptr;
    const double* P = nullptr;
    const double* X = nullptr;
    const double* f = nullptr;
    const double* sv = nullptr;
    double* xAcc = nullptr;
    double* c1Acc = nullptr;
    double* scratch = nullptr;
};

// One job of a beagleCalculateEdgeHessian call: a contiguous range of the patterns, with its own
// accumulators and scratch (all allocated before any job starts) and its outcome
struct HessianWorker {                  // one slot worker's scratch: the X tile, the lift temporary, P_c as doubles,
    std::vector<double> X, Lt, Pd, acc; // and the per-slot sums of a pass (4 case-2 sums, then case 1, T each)
};

struct HessianJob {
    int first = 0, count = 0;           // the patterns [first, first + count)
    int B = 1, TX = 1, T = 1;           // pattern block size; X tile and cache pass, in slots
    std::unique_ptr<double[]> A;        // m x m (cases above the diagonal, sum omega g g^T on and below), zeroed
                                        // by the job itself (calcEdgeHessianRange), so the jobs zero in parallel
    std::vector<double> D, grad;        // m, m
    std::vector<double> G, z1, z2, u, pz, sv, w, f1, f2, Pd, Qd, pb, qb, g, gs, lPrime, lk, rho, omega;  // scratch
    std::vector<HessianWorker> workers; // slot workers: [0] runs on the job's thread, [w] on pool thread helperBase + w - 1
    int helperBase = 0;
    size_t slotFlops = 0;               // the least work per worker that a split of a node's slots must give
    int returnCode = 0;
    bool floatingPoint = false;
};

BEAGLE_CPU_TEMPLATE
class BeagleCPUImpl : public BeagleImpl {

protected:
    int kBufferCount; /// after initialize this will be partials.size()
    ///   (we don't really need this field)
    int kTipCount; /// after initialize this will be tipStates.size()
    ///   (we don't really need this field, but it is handy)
    int kPatternCount; /// the number of data patterns in each partial and tipStates element
    int kPaddedPatternCount; /// the number of data patterns padded to be a multiple of 2 or 4
    int kExtraPatterns; /// kPaddedPatternCount - kPatternCount
    int kMatrixCount; /// the number of transition matrices to alloc and store
    int kStateCount; /// the number of states
    int kTransPaddedStateCount;
    int kPartialsPaddedStateCount;
    int kEigenDecompCount; /// the number of eigen solutions to alloc and store
    int kCategoryCount;
    int kScaleBufferCount;

    int kPartialsSize;  /// stored for convenience. kPartialsSize = kStateCount*kPatternCount
    int kMatrixSize; /// stored for convenience. kMatrixSize = kStateCount*(kStateCount + 1)

    int kInternalPartialsBufferCount;
    int kCompactBufferCount; /// as given to createInstance; kBufferCount = partials + compact

    int kPartitionCount;
    int kMaxPartitionCount;
    bool kPartitionsInitialised;
    bool kPatternsReordered;
    int kMinPatternCount;
	int kBastaNumThreads;

    long long kFlags;

    REALTYPE realtypeMin;
    int scalingExponentThreshold;

    EigenDecomposition<BEAGLE_CPU_EIGEN_GENERIC>* gEigenDecomposition;

    double** gCategoryRates; // Kept in double-precision until multiplication by edgelength
    double* gPatternWeights;

    int* gPatternPartitions;
    int* gPatternPartitionsStartPatterns;
    int* gPatternsNewOrder;

    REALTYPE** gCategoryWeights;
    REALTYPE** gStateFrequencies;

    //@ the size of these pointers are known at alloc-time, so the partials and
    //      tipStates field should be switched to vectors of vectors (to make
    //      memory management less error prone
    REALTYPE** gPartials;
    REALTYPE* gPartialsGrad;      // Flat layout: [node][ab][state] = (node * S² + a*S + b) * S_pad + i
    int kPartialsGradCount;       // the buffers gPartialsGrad holds
    REALTYPE* coalescentGrad;     // Flat layout: [ab][interval] = (a*S + b) * L + interval
    int** gTipStates;
    REALTYPE** gScaleBuffers;

#ifdef BEAGLE_CACHE_FRIENDLY
    REALTYPE* gPartialsCache;
#endif

    signed short** gAutoScaleBuffers;

    int* gActiveScalingFactors;

    // There will be kMatrixCount transitionMatrices.
    // Each kStateCount x (kStateCount+1) matrix that is flattened
    //  into a single array
    REALTYPE** gTransitionMatrices;

    REALTYPE* integrationTmp;
    REALTYPE* firstDerivTmp;
    REALTYPE* secondDerivTmp;

//    REALTYPE* cLikelihoodTmp;
    REALTYPE* grandDenominatorDerivTmp;
    REALTYPE* grandNumeratorDerivTmp;
    REALTYPE* crossProductNumeratorTmp;
//    REALTYPE* grandNumeratorLowerBoundDerivTmp;
//    REALTYPE* grandNumeratorUpperBoundDerivTmp;

    REALTYPE* outLogLikelihoodsTmp;

    std::vector<REALTYPE> gPatternScaleTmp;
    std::vector<REALTYPE> gAdjointPartitionBuffers;
    std::vector<REALTYPE> gOuterProductTmp;
    // Per-thread/per-partition scratch holding gPatternScaleTmp[k] with the
    // requesting branch's rescaling (post-order + pre-order cumulative, minus
    // the root's cumulative scale) divided back out; see calcAdjointCrossProductsRange.
    std::vector<REALTYPE> gAdjointScaleCorrectedLk;
    // USE_BRANCH_LIKELIHOOD only: [node][pattern] (absolute node/pattern indices,
    // sized count * kPatternCount), holding each branch's own category-marginal
    // (weighted-summed) site likelihood, recomputed directly from that branch's
    // (possibly independently rescaled) partials -- see
    // calcAdjointBranchMarginalLikelihoods and calcAdjointCrossProductsRange.
    std::vector<REALTYPE> gAdjointBranchLikelihoodTmp;

    // The site likelihoods that a node's adjoint term divides by: perSiteLikelihoods, or, when the node's post- or
    // pre-order partials were rescaled, Lk * exp(-(postCum + preCum - rootCum)) from the (LOG) cumulative scale
    // buffers, written to this partition's gAdjointScaleCorrectedLk
    const REALTYPE* adjointNodeLikelihoods(int node,
                                           const REALTYPE* perSiteLikelihoods,
                                           const int* postScaleIndices,
                                           const int* preScaleIndices,
                                           int cumulativeScaleIndex,
                                           int startPattern,
                                           int endPattern,
                                           int currentPartition);

    // PROTOTYPE (BEAGLE_FLAG_ADJOINT_BATCHED): the adjoint over all branches, patterns and categories at once, as
    // GEMMs plus a Sylvester solve (BeagleCPUAdjointBatched.hpp), for double precision. Returns false, leaving
    // buffer untouched, when it does not apply (single precision, several eigen decompositions, or a degenerate
    // block it does not handle); the caller then uses its per-branch kernel.
    bool kUseBatchedAdjoint = false;
    // true on a thread while the batched adjoint's check runs the per-branch kernel (not a member: partition
    // threads check concurrently)
    static bool& batchedAdjointCheckActive() {
        static thread_local bool active = false;
        return active;
    }
    bool useBatchedAdjoint() const { return kUseBatchedAdjoint && !batchedAdjointCheckActive(); }
    bool kBatchedAdjointVerbose = false;
    bool kBatchedAdjointCheck = false; // also run the per-branch kernel and report the difference
    double kBatchedAdjointDelta = 1e-4;
    // used only for patterns * ratio <= states: the per-branch kernel's cost per branch is what the batches remove,
    // and it dominates only with few patterns per state (M1 Max with Accelerate: faster up to about S / 6 patterns)
    double kBatchedAdjointRatio = 6.0;
    std::vector<std::vector<double>> gBatchedPanels; // per partition

    bool calcAdjointCrossProductsBatched(const int* postBufferIndices,
                                         const int* preBufferIndices,
                                         const int* branchEigenIndices,
                                         const double* categoryRates,
                                         const REALTYPE* categoryWeights,
                                         const REALTYPE* perSiteLikelihoods,
                                         REALTYPE* buffer,
                                         int startNode,
                                         int endNode,
                                         int startPattern,
                                         int endPattern,
                                         int currentPartition,
                                         const int* postScaleIndices,
                                         const int* preScaleIndices,
                                         const int cumulativeScaleIndex);

    struct BranchEigenInfo {
        REALTYPE branchLength;

        int eigenIndex;
        int categoryRatesIndex;

        bool allReal;

        REALTYPE* time;

        REALTYPE* expat;
        REALTYPE* cosbt;
        REALTYPE* sinbt;
        REALTYPE* expatcosbt;
        REALTYPE* expatsinbt;
        REALTYPE* expm1cosbt; // expatcosbt - 1 (expat - 1 for a real eigenvalue), without its cancellation for a short branch

        const REALTYPE* eval;
    };
    std::vector<BranchEigenInfo> gBranchEigenInfo;

    // The per-matrix eigen info that BranchEigenInfo points into (time, expat, cosbt, sinbt, expatcosbt,
    // expatsinbt, expm1cosbt), in chunks of 32 matrices. A chunk is one block holding the seven sub-arrays, at the offsets
    // kEigenInfoChunkOffset; it is allocated zero-filled when one of its matrices is first updated and never
    // moves, so the stored pointers stay valid. 32 matrices keep a chunk below 32 KiB for S <= 20 with one rate
    // category, or S = 4 with four (macOS rounds larger blocks up to a multiple of 32 KiB).
    static const int kEigenInfoChunkShift = 5;
    std::vector<REALTYPE*> gEigenInfoChunks;
    size_t kEigenInfoChunkOffset[7];
    size_t kEigenInfoChunkSize;

    std::vector<REALTYPE> gPartialTmp1;
    std::vector<REALTYPE> gPartialTmp2;

    REALTYPE* outFirstDerivativesTmp;
    REALTYPE* outSecondDerivativesTmp;

    REALTYPE* ones;
    REALTYPE* zeros;

    std::vector<REALTYPE> gBastaBuffers;
    std::vector<REALTYPE> gBastaGradBuffers;
    std::vector<REALTYPE> gCoalescentBuffers;
    std::vector<REALTYPE> gEdgeLengthsGrad;
    bool kBastaBuffersAllocated; // allocateBastaBuffers or allocateBastaGradBuffers has run: ensureBufferCounts refuses to grow
    int kCoalescentBufferLength;
    int kCoalescentBufferCount;
    int kCoalescentGradLength;

    // the two population-size buffers, each [sizes[0..R-1] | integrals[0..R-1]] (empty until set), and the current one
    std::vector<REALTYPE> gBastaPopulationSizes[2];
    int kCurrentPopulationSizeBuffer;

    struct CoalescentDetail {
        int outputBuffer;
        int inputBuffer1;
        int inputBuffer2;
        int inputMatrix1;
        int inputMatrix2;
        int accBuffer1;
        int accBuffer2;
        int intervalNumber;
        REALTYPE j;
    };


    std::vector<CoalescentDetail> gCoalescentDetails;
    std::vector<double> gExpmKernels;
    bool kAdjointBuffersAllocated;
    bool kUseAdjointGradient;
    bool kAdjointReversePassDone;
    bool kUnclampedForwardDone;
    std::vector<double> gCachedIntervalLengths;

    std::vector<REALTYPE> gAdjointWorkE, gAdjointWorkF, gAdjointWorkG, gAdjointWorkH;
    std::vector<REALTYPE> gAdjointWorkW;
    std::vector<REALTYPE> gAdjointWorkIexp;
    std::vector<REALTYPE> gAdjointWorkTemp;
    std::vector<REALTYPE> gAdjointYBar;

    struct threadData
    {
        std::thread t; // The thread object
        std::queue<std::packaged_task<void()>> jobs; // The job queue
        std::condition_variable cv; // The condition variable to wait for threads
        std::mutex m; // Mutex used for avoiding data races
        bool stop = false; // When set, this flag tells the thread that it should exit
    };

    int kNumThreads;
    bool kThreadingEnabled;
    bool kAutoPartitioningEnabled;
    bool kAutoRootPartitioningEnabled;

    threadData* gThreads;
    int** gThreadOperations;
    int* gThreadOpCounts;
    int* gAutoPartitionOperations;
    int* gAutoPartitionIndices;
    double* gAutoPartitionOutSumLogLikelihoods;
    std::shared_future<void>* gFutures;

    // beagleCalculateEdgeHessian's own pool: the threads asked for by setCPUThreadCount (THREADING_CPP), whatever the
    // pattern count, since the Hessian's work grows with the square of the branch count. Started by the first
    // threaded Hessian call, stopped with the instance or when the thread count changes
    int kRequestedThreadCount = 1;
    threadData* gHessianThreads = nullptr;
    int kHessianThreadCount = 0;

public:
    virtual ~BeagleCPUImpl();

    // creation of instance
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

    // initialization of instance,  returnInfo can be null
    int getInstanceDetails(BeagleInstanceDetails* returnInfo);

    int setCPUThreadCount(int threadCount);

    // see beagleEnsureBufferCounts; every CPU implementation grows its buffers here
    int ensureBufferCounts(int partialsBufferCount, int matrixBufferCount, int scaleBufferCount);

    // set the states for a given tip
    //
    // tipIndex the index of the tip
    // inStates the array of states: 0 to stateCount - 1, missing = stateCount
    int setTipStates(int tipIndex,
                     const int* inStates);

    // set the partials for a given tip
    //
    // tipIndex the index of the tip
    // inPartials the array of partials, stateCount x patternCount
    int setTipPartials(int tipIndex,
                       const double* inPartials);

    // set the pre-order partials for root node
    //
    // bufferIndices the indices of root nodes (may contain multiple)
    // stateFrequenciesIndices the indices of state frequencies at root
    // count number of root nodes
    int setRootPrePartials(const int* bufferIndices,
                           const int* stateFrequenciesIndices,
                           int count);

    int setPartials(int bufferIndex,
                    const double* inPartials);

    int getPartials(int bufferIndex,
					int scaleBuffer,
                    double* outPartials);

    int getPartialsBatch(const int* bufferIndices,
                         const int* scaleIndices,
                         int count,
                         double* outPartials);

    // sets the Eigen decomposition for a given matrix
    //
    // matrixIndex the matrix index to update
    // eigenVectors an array containing the Eigen Vectors
    // inverseEigenVectors an array containing the inverse Eigen Vectors
    // eigenValues an array containing the Eigen Values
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

    // set the vector of category rates
    //
    // categoryRates an array containing categoryCount rate scalers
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
                                   int count);

	int addTransitionMatrices(const int* firstIndices,
	                          const int* secondIndices,
	                          const int* resultIndices,
	                          int matrixCount);

    int transposeTransitionMatrices(const int* inputIndices,
                                    const int* resultIndices,
                                    int matrixCount);

    // calculate a transition probability matrices for a given list of node. This will
    // calculate for all categories (and all matrices if more than one is being used).
    //
    // nodeIndices an array of node indices that require transition probability matrices
    // edgeLengths an array of expected lengths in substitutions per site
    // count the number of elements in the above arrays
    int updateTransitionMatrices(int eigenIndex,
                                 const int* probabilityIndices,
                                 const int* firstDerivativeIndices,
                                 const int* secondDerivativeIndices,
                                 const double* edgeLengths,
                                 int count);

    int updateBranchEigenInfo(int eigenIndex,
                              const int* probabilityIndices,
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

    // calculate or queue for calculation partials using an array of operations
    //
    // operations an array of triplets of indices: the two source partials and the destination
    // dependencies an array of indices specify which operations are dependent on which (optional)
    // count the number of operations
    // rescale indicate if partials should be rescaled during peeling
    int updatePartials(const int* operations,
                       int operationCount,
                       int cumulativeScalingIndex,
                       BeaglePartialsType partialsType);

    int updatePrePartials(const int *operations,
                          int operationCount,
                          int cumulativeScalingIndex,
                          BeaglePartialsType partialsType);

    int updatePartialsByPartition(const int* operations,
                                  int operationCount);

    int updatePrePartialsByPartition(const int* operations,
                                     int operationCount,
                                     BeaglePartialsType partialsType);

    // Block until all calculations that write to the specified partials have completed.
    //
    // This function is optional and only has to be called by clients that "recycle" partials.
    //
    // If used, this function must be called after an updatePartials call and must refer to
    //  indices of "destinationPartials" that were used in a previous updatePartials
    // call.  The library will block until those partials have been calculated.
    //
    // destinationPartials - List of the indices of destinationPartials that must be calculated
    //                         before the function returns
    // destinationPartialsCount - Number of destinationPartials (input)
    //
    // return error code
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

    // calculate the site log likelihoods at a particular node
    //
    // rootNodeIndex the index of the root
    // outLogLikelihoods an array into which the site log likelihoods will be put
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

    // possible nulls: firstDerivativeIndices, secondDerivativeIndices,
    //                 outFirstDerivatives, outSecondDerivatives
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

    int calculateEdgeHessian(const int* postBufferIndices,
                             const int* preBufferIndices,
                             const int* derivativeMatrixIndices,
                             const int* categoryWeightsIndices,
                             int count,
                             const BeagleOperation* preOrderOperations,
                             int operationCount,
                             double* outSumDerivatives,
                             double* outHessian);

    int calculateCrossProducts(const int *postBufferIndices,
                               const int *preBufferIndices,
                               const int *categoryRatesIndices,
                               const int *categoryWeightsIndices,
                               const double *edgeLengths,
                               int count,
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

    int getLogLikelihood(double* outSumLogLikelihood);

    int getDerivatives(double* outSumFirstDerivative,
                       double* outSumSecondDerivative);

    int getSiteLogLikelihoods(double* outLogLikelihoods);

    int getSiteDerivatives(double* outFirstDerivatives,
                           double* outSecondDerivatives);
                           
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

    int uploadBastaSlabMetadata(const int* packed, int packedLen);

    int getBastaSlabConstants(int* opsPerBlock, int* indexOffsetPat);

    int allocateBastaBuffers(int bufferCount, int bufferLength, int partialsCount, int initial, int numThreads);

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

    void reduceWithinInterval(REALTYPE* e, REALTYPE* f, // TODO move to protected
                              REALTYPE* g, REALTYPE* h,
                              int startBuffer1, int startBuffer2,
                              int endBuffer1, int endBuffer2,
                              int interval);

    void reduceWithinIntervalGrad(REALTYPE* eGrad, REALTYPE* fGrad,
                                  REALTYPE* gGrad, REALTYPE* hGrad,
                                  int startBuffer1, int startBuffer2,
                                  int endBuffer1, int endBuffer2,
                                  int interval);

    REALTYPE reduceAcrossIntervals(REALTYPE* e, REALTYPE* f, // TODO move to protected
                                   REALTYPE* g, REALTYPE* h,
                                   int interval, REALTYPE length,
                                   const REALTYPE* sizes,
                                   const REALTYPE* coalescent);
    
    void reduceAcrossIntervalsGrad(REALTYPE *e, REALTYPE *f, 
                                   REALTYPE *g, REALTYPE *h, 
                                   REALTYPE *eGrad, REALTYPE *fGrad, 
                                   REALTYPE *gGrad, REALTYPE *hGrad, 
                                   REALTYPE *resultGrad, 
                                   int interval, REALTYPE length, 
                                   const REALTYPE *sizes, 
                                   const REALTYPE *coalescent);

    // the _v5 reductions: integrals[k] (the interval's block of the population-size buffer, length included) in place
    // of length / sizes[k]
    REALTYPE reduceAcrossIntervals_v5(REALTYPE* e, REALTYPE* f,
                                      REALTYPE* g, REALTYPE* h,
                                      int interval,
                                      const REALTYPE* integrals,
                                      const REALTYPE* coalescent);

    void reduceAcrossIntervalsGrad_v5(REALTYPE* e, REALTYPE* f,
                                      REALTYPE* g, REALTYPE* h,
                                      REALTYPE* eGrad, REALTYPE* fGrad,
                                      REALTYPE* gGrad, REALTYPE* hGrad,
                                      REALTYPE* resultGrad,
                                      int interval,
                                      const REALTYPE* integrals,
                                      const REALTYPE* coalescent);

    int block(void);

	virtual const char* getName();

	virtual const long long getFlags();

protected:

    virtual EigenDecomposition<BEAGLE_CPU_EIGEN_GENERIC>* createEigenDecomposition(
        int decompositionCount,
        int stateCount,
        int categoryCount,
        long long flags);

    virtual int upPartials(bool byPartition,
                           const int* operations,
                           int operationCount,
                           int cumulativeScalingIndex,
                           BeaglePartialsType partialsType);

    virtual int upPrePartials(bool byPartition,
                              const int* operations,
                              int count,
                              int cumulativeScaleIndex,
                              BeaglePartialsType preorderType);

    virtual int upPrePartialsBottom(bool byPartition,
                                    const int* operations,
                                    int count,
                                    int cumulativeScaleIndex);

    virtual int upPrePartialsTop(bool byPartition,
                                 const int* operations,
                                 int count,
                                 int cumulativeScaleIndex);


    virtual int calcEdgeLogDerivativesByAutoPartitionAsync(const int *operations,
                                                           int count,
                                                           double *siteLogLikelihoods,
                                                           double *outLogFirstDerivatives,
                                                           double *outLogDiagonalSecondDerivatives);

    virtual int calcEdgeLogDerivatives(const int *postBufferIndices,
                                       const int *preBufferIndices,
                                       const int *firstDerivativeIndices,
                                       const int *secondDerivativeIndices,
                                       const int *categoryWeightsIndices,
                                       const int *categoryRatesIndices,
                                       const int *cumulativeScaleIndices,
                                       int count,
                                       double *siteLogLikelihoods,
                                       double *outLogFirstDerivatives,
                                       double *outLogDiagonalSecondDerivatives);

    virtual void calcEdgeLogDerivativesStates(const int *tipStates, const REALTYPE *preOrderPartial,
                                              const int firstDerivativeIndex,
                                              const int secondDerivativeIndex,
                                              const double *categoryRates,
                                              const REALTYPE *categoryWeights,
                                              double *siteLogLikelihoods,
                                              double *outLogFirstDerivatives,
                                              double *outLogDiagonalSecondDerivatives,
                                              int cacheOffset);

    virtual void calcEdgeLogDerivativesPartials(const REALTYPE *postOrderPartial,
                                                const REALTYPE *preOrderPartial,
                                                const int firstDerivativeIndex,
                                                const int secondDerivativeIndex,
                                                const double *categoryRates,
                                                const REALTYPE *categoryWeights,
                                                const int scalingFactorsIndex,
                                                double *siteLogLikelihoods,
                                                double *outLogFirstDerivatives,
                                                double *outLogDiagonalSecondDerivatives,
                                                int cacheOffset);

    virtual int calcCrossProducts(const int *postBufferIndices,
                                  const int *preBufferIndices,
                                  const int *categoryRatesIndices,
                                  const int *categoryWeightsIndices,
                                  const double *edgeLengths,
                                  int count,
                                  double *outSumDerivatives,
                                  double *outSumSquaredDerivatives);

    // Before an adjoint gradient over these branches starts any thread: lets the eigen decomposition (and a
    // subclass) build what the gradient reads on first use
    virtual void prepareAdjoint(const int *branchEigenIndices, int count);

    virtual int calcAdjointCrossProducts(const int *postBufferIndices,
                                         const int *preBufferIndices,
                                         const int *eigenIndices,
                                         const int *categoryRatesIndices,
                                         const int *categoryWeightsIndices,
                                         const int rootPostOrderIndex,
                                         const int stateFrequenciesIndex,
                                         int count,
                                         double *outSumDerivatives,
                                         double *outSumSquaredDerivatives,
                                         const int *postScaleIndices,
                                         const int *preScaleIndices,
                                         const int cumulativeScaleIndex);

    virtual void calcAdjointCrossProductsRange(const int *postBufferIndices,
                                               const int *preBufferIndices,
                                               const int *branchEigenIndices,
                                               const double *categoryRates,
                                               const REALTYPE *categoryWeights,
                                               const REALTYPE *perSiteLikelihoods,
                                               REALTYPE *buffer,
                                               int startNode,
                                               int endNode,
                                               int startPattern,
                                               int endPattern,
                                               int currentPartition,
                                               const int *postScaleIndices,
                                               const int *preScaleIndices,
                                               const int cumulativeScaleIndex,
                                               REALTYPE *branchMarginalLk);

    // USE_BRANCH_LIKELIHOOD only: fills branchMarginalLk[nodeNum * kPatternCount + k]
    // (absolute node/pattern indices) with each branch's own category-marginal site
    // likelihood, recomputed directly from that branch's own (possibly independently
    // rescaled) pre-/post-order partials -- see calcAdjointCrossProductsRange for why.
    void calcAdjointBranchMarginalLikelihoods(const int *postBufferIndices,
                                              const int *preBufferIndices,
                                              const int *branchEigenIndices,
                                              const double *categoryRates,
                                              const REALTYPE *categoryWeights,
                                              REALTYPE *branchMarginalLk,
                                              int startNode,
                                              int endNode,
                                              int startPattern,
                                              int endPattern,
                                              int currentPartition);

    template <typename T, typename V, typename COLLECTOR>
    void calcAdjointCrossProducts(const REALTYPE* partialsPost,
                                  const int* tipsPost,
                                  const REALTYPE* partialsPre,
                                  const int branchIndex,
                                  const REALTYPE* perSiteLikelihoods,
                                  const int category,
                                  const REALTYPE categoryWeight,
                                  COLLECTOR& collector,
                                  int startPattern,
                                  int endPattern,
                                  int currentPartition);

    template <typename First, typename Second, typename Body>
    inline void matVecDual(
            const REALTYPE* mat1, const REALTYPE* vec1, const int state1,
            const REALTYPE* mat2, const REALTYPE* vec2, const int state2,
            const int matrixIncr,
            Body body);

    int calcAdjointCrossProductsByPartitionAsync(const int *postBufferIndices,
                                                 const int *preBufferIndices,
                                                 const int *branchEigenIndices,
                                                 const double *categoryRates,
                                                 const REALTYPE *categoryWeights,
                                                 const REALTYPE *perSiteLikelihoods,
                                                 REALTYPE *buffer,
                                                 int count,
                                                 const int *postScaleIndices,
                                                 const int *preScaleIndices,
                                                 const int cumulativeScaleIndex,
                                                 REALTYPE *branchMarginalLk);

    int calcAdjointCrossProductsByNodeAsync(const int *postBufferIndices,
                                            const int *preBufferIndices,
                                            const int *branchEigenIndices,
                                            const double *categoryRates,
                                            const REALTYPE *categoryWeights,
                                            const REALTYPE *perSiteLikelihoods,
                                            REALTYPE *buffer,
                                            int count,
                                            const int *postScaleIndices,
                                            const int *preScaleIndices,
                                            const int cumulativeScaleIndex,
                                            REALTYPE *branchMarginalLk);

    virtual void calcCrossProductsStates(const int *tipStates,
                                         const REALTYPE *preOrderPartial,
                                         const double *categoryRates,
                                         const REALTYPE *categoryWeights,
                                         const double edgeLength,
                                         double *outCrossProducts,
                                         double *outSumSquaredDerivatives);

    virtual void calcCrossProductsPartials(const REALTYPE *postOrderPartial,
                                           const REALTYPE *preOrderPartial,
                                           const double *categoryRates,
                                           const REALTYPE *categoryWeights,
                                           const double edgeLength,
                                           double *outCrossProducts,
                                           double *outSumSquaredDerivatives);

    virtual void resetDerivativeTemporaries(int offset);

    virtual void accumulateDerivatives(double *outDerivatives, double *outSumDerivatives,
                                       double *outSumSquaredDerivatives, int offset);

    virtual void autoPartitionPartialsOperations(const int* operations,
                                                 int* partitionOperations,
                                                 int count,
                                                 int cumulativeScaleIndex);

    virtual int upPartialsByPartitionAsync(const int* operations,
                                           int operationCount);

    virtual int upPrePartialsByPartitionAsync(const int* operations,
                                              int operationCount,
                                              BeaglePartialsType partialsType);

    virtual int reorderPatternsByPartition();

    virtual void calcStatesStates(REALTYPE* destP,
                                  const int* states1,
                                  const REALTYPE* matrices1,
                                  const int* states2,
                                  const REALTYPE* matrices2,
                                  int startPattern,
                                  int endPattern);


    virtual void calcStatesPartials(REALTYPE* destP,
                                    const int* states1,
                                    const REALTYPE* matrices1,
                                    const REALTYPE* partials2,
                                    const REALTYPE* matrices2,
                                    int startPattern,
                                    int endPatternd);

    virtual void calcPartialsPartials(REALTYPE* destP,
                                      const REALTYPE* partials1,
                                      const REALTYPE* matrices1,
                                      const REALTYPE* partials2,
                                      const REALTYPE* matrices2,
                                      int startPattern,
                                      int endPattern);

    virtual void calcPrePartialsPartials(REALTYPE* destP,
                                         const REALTYPE* partials1,
                                         const REALTYPE* matrices1,
                                         const REALTYPE* partials2,
                                         const REALTYPE* matrices2,
                                         int startPattern,
                                         int endPattern);

    virtual void calcPrePartialsStates(REALTYPE* destP,
                                         const REALTYPE* partials1,
                                         const REALTYPE* matrices1,
                                         const int* states2,
                                         const REALTYPE* matrices2,
                                         int startPattern,
                                         int endPattern);

    virtual void calcPrePartialsStatesTop(REALTYPE* destP,
                                         const REALTYPE* partials1,
                                         const REALTYPE* matrices1,
                                         const int* states2,
                                         const REALTYPE* matrices2,
                                         int startPattern,
                                         int endPattern);

    virtual void calcPrePartialsStatesTopRoot(REALTYPE* destP,
                                         const REALTYPE* partials1,
                                         const REALTYPE* matrices1,
                                         const int* states2,
                                         const REALTYPE* matrices2,
                                         int startPattern,
                                         int endPattern);

    virtual void calcPrePartialsPartialsTop(REALTYPE* destP,
                                         const REALTYPE* partials1,
                                         const REALTYPE* matrices1,
                                         const REALTYPE* partials2,
                                         const REALTYPE* matrices2,
                                         int startPattern,
                                         int endPattern);

    virtual void calcPrePartialsPartialsTopRoot(REALTYPE* destP,
                                         const REALTYPE* partials1,
                                         const REALTYPE* matrices1,
                                         const REALTYPE* partials2,
                                         const REALTYPE* matrices2,
                                         int startPattern,
                                         int endPattern);

    // Degree-2 (single-child) nodes, signalled by a second child (post-order) or sibling (pre-order) of
    // BEAGLE_OP_NONE. A non-NULL scaleFactors divides the result (fixed scaling).
    virtual void calcStatesDegree2(REALTYPE* destP,
                                   const int* states1,
                                   const REALTYPE* matrices1,
                                   const REALTYPE* scaleFactors,
                                   int startPattern,
                                   int endPattern);

    virtual void calcPartialsDegree2(REALTYPE* destP,
                                     const REALTYPE* partials1,
                                     const REALTYPE* matrices1,
                                     const REALTYPE* scaleFactors,
                                     int startPattern,
                                     int endPattern);

    // Pre-order partials through a single branch: destP = matrices1^T partials1; a copy of partials1 when
    // matrices1 is NULL (top partials below the root).
    virtual void calcDegree2PrePartials(REALTYPE* destP,
                                        const REALTYPE* partials1,
                                        const REALTYPE* matrices1,
                                        int startPattern,
                                        int endPattern);

    // Any state count: First is States or Partials; with FixedScaling the result is divided by scaleFactors.
    template <typename First, bool FixedScaling>
    void calcDegree2Partials(REALTYPE* destP,
                             const int* states1,
                             const REALTYPE* partials1,
                             const REALTYPE* matrices1,
                             const REALTYPE* scaleFactors,
                             int startPattern,
                             int endPattern);

    virtual int calcRootLogLikelihoods(const int bufferIndex,
                                        const int categoryWeightsIndex,
                                        const int stateFrequenciesIndex,
                                        const int scaleBufferIndex,
                                        double* outSumLogLikelihood);

    virtual int calcRootLogLikelihoodsPerCategory(const int bufferIndex,
                                                  const int stateFrequenciesIndex,
                                                  const int scaleBufferIndex,
                                                  double* outSumLogLikelihood);

    virtual void calcRootLogLikelihoodsByPartitionAsync(const int* bufferIndices,
                                                       const int* categoryWeightsIndices,
                                                       const int* stateFrequenciesIndices,
                                                       const int* cumulativeScaleIndices,
                                                       const int* partitionIndices,
                                                       int partitionCount,
                                                       double* outSumLogLikelihoodByPartition);

    virtual void calcRootLogLikelihoodsByAutoPartitionAsync(const int* bufferIndices,
                                                            const int* categoryWeightsIndices,
                                                            const int* stateFrequenciesIndices,
                                                            const int* cumulativeScaleIndices,
                                                            const int* partitionIndices,
                                                            double* outSumLogLikelihoodByPartition);

    virtual void calcRootLogLikelihoodsByPartition(const int* bufferIndices,
                                                  const int* categoryWeightsIndices,
                                                  const int* stateFrequenciesIndices,
                                                  const int* cumulativeScaleIndices,
                                                  const int* partitionIndices,
                                                  int partitionCount,
                                                  double* outSumLogLikelihoodByPartition);

    virtual int calcRootLogLikelihoodsMulti(const int* bufferIndices,
                                             const int* categoryWeightsIndices,
                                             const int* stateFrequenciesIndices,
                                             const int* scaleBufferIndices,
                                             int count,
                                             double* outSumLogLikelihood);

    virtual int calcEdgeLogLikelihoods(const int parentBufferIndex,
                                        const int childBufferIndex,
                                        const int probabilityIndex,
                                        const int categoryWeightsIndex,
                                        const int stateFrequenciesIndex,
                                        const int scalingFactorsIndex,
                                        double* outSumLogLikelihood);

    virtual void calcEdgeLogLikelihoodsByPartitionAsync(const int* parentBufferIndices,
                                                        const int* childBufferIndices,
                                                        const int* probabilityIndices,
                                                        const int* categoryWeightsIndices,
                                                        const int* stateFrequenciesIndices,
                                                        const int* cumulativeScaleIndices,
                                                        const int* partitionIndices,
                                                        int partitionCount,
                                                        double* outSumLogLikelihoodByPartition);

    virtual void calcEdgeLogLikelihoodsByAutoPartitionAsync(
                                                        const int* parentBufferIndices,
                                                        const int* childBufferIndices,
                                                        const int* probabilityIndices,
                                                        const int* categoryWeightsIndices,
                                                        const int* stateFrequenciesIndices,
                                                        const int* cumulativeScaleIndices,
                                                        const int* partitionIndices,
                                                        double* outSumLogLikelihoodByPartition);

    virtual void calcEdgeLogLikelihoodsByPartition(const int* parentBufferIndices,
                                                  const int* childBufferIndices,
                                                  const int* probabilityIndices,
                                                  const int* categoryWeightsIndices,
                                                  const int* stateFrequenciesIndices,
                                                  const int* cumulativeScaleIndices,
                                                  const int* partitionIndices,
                                                  int partitionCount,
                                                  double* outSumLogLikelihoodByPartition);

    virtual void calcEdgeLogLikelihoodsSecondDerivByPartition(const int* parentBufferIndices,
                                                  const int* childBufferIndices,
                                                  const int* probabilityIndices,
                                                  const int* firstDerivativeIndices,
                                                  const int* secondDerivativeIndices,
                                                  const int* categoryWeightsIndices,
                                                  const int* stateFrequenciesIndices,
                                                  const int* cumulativeScaleIndices,
                                                  const int* partitionIndices,
                                                  int partitionCount,
                                                  double* outSumLogLikelihoodByPartition,
                                                  double* outSumFirstDerivativeByPartition,
                                                  double* outSumSecondDerivativeByPartition);

    virtual int calcEdgeLogLikelihoodsMulti(const int* parentBufferIndices,
                                            const int* childBufferIndices,
                                            const int* probabilityIndices,
                                            const int* categoryWeightsIndices,
                                            const int* stateFrequenciesIndices,
                                            const int* scalingFactorsIndices,
                                            int count,
                                            double* outSumLogLikelihood);

    virtual int calcEdgeLogLikelihoodsFirstDeriv(const int parentBufferIndex,
                                                  const int childBufferIndex,
                                                  const int probabilityIndex,
                                                  const int firstDerivativeIndex,
                                                  const int categoryWeightsIndex,
                                                  const int stateFrequenciesIndex,
                                                  const int scalingFactorsIndex,
                                                  double* outSumLogLikelihood,
                                                  double* outSumFirstDerivative);

    virtual int calcEdgeLogLikelihoodsSecondDeriv(const int parentBufferIndex,
                                                   const int childBufferIndex,
                                                   const int probabilityIndex,
                                                   const int firstDerivativeIndex,
                                                   const int secondDerivativeIndex,
                                                   const int categoryWeightsIndex,
                                                   const int stateFrequenciesIndex,
                                                   const int scalingFactorsIndex,
                                                   double* outSumLogLikelihood,
                                                   double* outSumFirstDerivative,
                                                   double* outSumSecondDerivative);

    virtual void calcStatesStatesFixedScaling(REALTYPE *destP,
                                              const int *child0States,
                                              const REALTYPE *child0TransMat,
                                              const int *child1States,
                                              const REALTYPE *child1TransMat,
                                              const REALTYPE *scaleFactors,
                                              int startPattern,
                                              int endPattern);

    virtual void calcStatesPartialsFixedScaling(REALTYPE *destP,
                                                const int *child0States,
                                                const REALTYPE *child0TransMat,
                                                const REALTYPE *child1Partials,
                                                const REALTYPE *child1TransMat,
                                                const REALTYPE *scaleFactors,
                                                int startPattern,
                                                int endPattern);

    virtual void calcPreStatesPartialsFixedScaling(REALTYPE* destP,
                                                   const int* states1,
                                                   const REALTYPE* matrices1,
                                                   const REALTYPE* partials2,
                                                   const REALTYPE* matrices2,
                                                   const REALTYPE* scaleFactors,
                                                   int startPattern,
                                                   int endPattern);

    virtual void calcPartialsPartialsFixedScaling(REALTYPE *destP,
                                            const REALTYPE *child0States,
                                            const REALTYPE *child0TransMat,
                                            const REALTYPE *child1Partials,
                                            const REALTYPE *child1TransMat,
                                            const REALTYPE *scaleFactors,
                                            int startPattern,
                                            int endPattern);

    virtual void calcPartialsPartialsAutoScaling(REALTYPE* destP,
                                                  const REALTYPE* partials1,
                                                  const REALTYPE* matrices1,
                                                  const REALTYPE* partials2,
                                                  const REALTYPE* matrices2,
                                                  int* activateScaling);

    // divides by the factors (a pre-order operation's destinationScaleRead)
    void divideByScaleFactors(REALTYPE* destP, const REALTYPE* scaleFactors, int startPattern, int endPattern);

    virtual void rescalePartials(REALTYPE *destP,
    		                     REALTYPE *scaleFactors,
                                 REALTYPE *cumulativeScaleFactors,
                                 const int  fillWithOnes);

    virtual void rescalePartialsByPartition(REALTYPE *destP,
                                            REALTYPE *scaleFactors,
                                            REALTYPE *cumulativeScaleFactors,
                                            const int fillWithOnes,
                                            const int partitionIndex);

    virtual void autoRescalePartials(REALTYPE *destP,
    		                     signed short *scaleFactors);

    virtual int getPaddedPatternsModulus();

    void* mallocAligned(size_t size);

    REALTYPE* allocateEigenInfoChunk(int chunkIndex);

    // true when gTransitionMatrices[i] is allocated only once index i is first written densely (spectral)
    virtual bool denseMatricesOnDemand() const { return false; }

    // the dense matrix of index i, allocated if needed; NULL if out of memory
    REALTYPE* writableMatrix(int matrixIndex);

    // with dense matrices on demand, whether any of the given indices has no dense contents yet
    bool missingDenseMatrix(const int* matrixIndices, int count);

#ifdef BEAGLE_INDEX_CHECKS
    // BEAGLE_INDEX_CHECKS: whether a call would read or write a partials, matrix, scale or partition index out of
    // range; the entry points then return BEAGLE_ERROR_OUT_OF_RANGE. Only indices the call dereferences are checked.
    bool badPartials(int index) const { return index < 0 || index >= kBufferCount; }
    bool badMatrix(int index) const { return index < 0 || index >= kMatrixCount; }
    bool badScale(int index) const; // gScaleBuffers has one entry under SCALING_AUTO
    bool badPartition(int index) const { return !kPartitionsInitialised || index < 0 || index >= kPartitionCount; }
    bool badMatrices(const int* indices, int count) const;
    bool badPartialsIndices(const int* indices, int count) const;
    // whether the root kernels read every scale index other than BEAGLE_OP_NONE (the 4-state ones) or skip every
    // negative one (the generic ones)
    virtual bool rootReadsNegativeScale() const { return false; }
    bool badRootScale(int index, bool readsNegative) const {
        return index >= 0 ? badScale(index) : (readsNegative && index != BEAGLE_OP_NONE);
    }
    bool badRootIndices(const int* bufferIndices, const int* categoryWeightsIndices,
                        const int* cumulativeScaleIndices, int count) const;
    bool badEdgeIndices(const int* parentBufferIndices, const int* childBufferIndices, const int* probabilityIndices,
                        const int* firstDerivativeIndices, const int* secondDerivativeIndices,
                        const int* cumulativeScaleIndices, int count);
    bool badOperations(const int* operations, int count, bool byPartition, int cumulativeScaleIndex,
                       bool preOrder, bool top);
    bool badDerivativeMatrices(const int* firstDerivativeIndices, const int* secondDerivativeIndices, int count) const;
#endif

    void threadWaiting(threadData* tData);

    // stops and joins the threads of the pool, if there is one, and frees their operation buffers
    void stopThreads();

    // the Hessian pool with `threads` threads (started if needed); stopHessianThreads stops and joins it
    threadData* hessianThreads(int threads);
    void stopHessianThreads();

    // OPS: the integers per operation (BEAGLE_BASTA_OP_COUNT, or 9 for the _v5 functions)
    template <int OPS = BEAGLE_BASTA_OP_COUNT>
    void updateInnerBastaPartials(const int* operations, // TODO make protected
                                  const int begin,
                                  const int end,
                                  const REALTYPE* sizes,
                                  REALTYPE* coalescent);

    template <int OPS = BEAGLE_BASTA_OP_COUNT>
    void updateInnerBastaPartials2(const int* operations, // TODO make protected
                                  const int op,
                                  const REALTYPE* sizes,
                                  REALTYPE* coalescent);

    template <int OPS = BEAGLE_BASTA_OP_COUNT>
    void updateInnerBastaPartialsGrad(const int* operations,
                                    const int begin,
                                    const int end,
                                    const REALTYPE* sizes,
                                    const REALTYPE* coalescent);

    void matrixMultiply(const REALTYPE* matrices1,
                        const REALTYPE* matrices2,
                        REALTYPE* output,
                        int n);

    int allocateBastaGradBuffers(int partialsCount);

    // ensureBufferCounts' growth, without its refusal once BASTA buffers exist (for allocateBastaBuffers' regrow)
    int growBufferCounts(int partialsBufferCount, int matrixBufferCount, int scaleBufferCount);

    void adjointPushReductionAdjoints(const REALTYPE* partials, REALTYPE* partialAdj,
                                      const REALTYPE* adjSum, const REALTYPE* adjSq);

    void adjointAddMatTVecAndOuterInPlace(REALTYPE* transposeVecTarget, REALTYPE* outerTarget,
                                          const REALTYPE* matrix, const REALTYPE* left, const REALTYPE* right,
                                          int matrixIncr);

    void adjointAddMatTVecInPlace(REALTYPE* transposeVecTarget, const REALTYPE* matrix,
                                  const REALTYPE* left, int matrixIncr);

    void adjointAddOuterInPlace(REALTYPE* outerTarget, const REALTYPE* left, const REALTYPE* right,
                                int matrixIncr);

    void adjointReversePass(const int* operations, int count,
                            const int* intervals, int intervalCount,
                            const double* intervalLengths,
                            const REALTYPE* sizes, const REALTYPE* coalescent,
                            int eigenIndex,
                            int partialAdjointBufferBase,
                            int matrixAdjointBufferBase,
                            REALTYPE* popSizeGradOut);

    // beagleCalculateEdgeHessian (BeagleCPUImpl.hpp): the tree from the pre-order operations, with every index and
    // buffer checked (BEAGLE_SUCCESS or BEAGLE_ERROR_OUT_OF_RANGE; writes only t), then the Hessian itself
    int buildHessianTopology(const int* postBufferIndices, const int* preBufferIndices,
                             const int* derivativeMatrixIndices, int count,
                             const BeagleOperation* operations, HessianTopology& t) const;
    int calcEdgeHessian(const HessianTopology& t, const double* categoryWeights,
                        double* outSumDerivatives, double* outHessian);
    int calcEdgeHessianRange(const HessianTopology& t, const double* categoryWeights, HessianJob& job);
    // the per-slot work of the Hessian's passes (HessianSlotPass); the 4-state and SSE classes override it
    virtual void calcHessianSlots(const HessianSlotPass& p);
    // the BLAS threads of work that one thread of this instance does alone (blasThreadsBegin,
    // BeagleCPUAdjointBatched.hpp): the instance's threads (setCPUThreadCount's, or its pool's), or 1
    int blasThreadsOfInstance() const {
        return std::max(std::max(1, kRequestedThreadCount), kThreadingEnabled ? kNumThreads : 1);
    }

private:

    template <bool DoDerivatives>
    void
    accumulateDerivativesDispatch1(double *outDerivatives, double *outSumDerivatives, double *outSumSquaredDerivatives,
                                   int offset);

    template <bool DoDerivatives, bool DoSum>
    void accumulateDerivativesDispatch2(double *outDerivatives, double *outSumDerivatives,
                                        double *outSumSquaredDerivatives, int offset);

    template <bool DoDerivatives, bool DoSum, bool DoSumSquared>
    void accumulateDerivativesImpl(double *outDerivatives, double *outSumDerivatives,
                                   double *outSumSquaredDerivatives, int offset);

    // the bodies of updateBastaPartials, updateBastaPartialsGrad (legacy gradient), accumulateBastaPartials and
    // accumulateBastaPartialsGrad (legacy gradient) for OPS integers per operation, with the population sizes given
    template <int OPS>
    int updateBastaPartialsCore(const int* operations,
                                const int count,
                                const int* intervals,
                                const int intervalCount,
                                const REALTYPE* sizes,
                                const int coalescentIndex);

    template <int OPS>
    void updateBastaPartialsGradLegacy(const int* operations,
                                       const int* intervals,
                                       const int intervalCount,
                                       const REALTYPE* sizes,
                                       const REALTYPE* coalescent);

    template <int OPS>
    int accumulateBastaPartialsCore(const int* operations,
                                    const int operationCount,
                                    const int* intervalStarts,
                                    const int intervalStartsCount,
                                    const double* intervalLengths,
                                    const REALTYPE* sizes,
                                    const REALTYPE* integrals,
                                    const int coalescentIndex,
                                    double* out);

    template <int OPS>
    void accumulateBastaPartialsGradLegacy(const int* operations,
                                           const int* intervalStarts,
                                           const int intervalStartsCount,
                                           const double* intervalLengths,
                                           const REALTYPE* sizes,
                                           const REALTYPE* integrals,
                                           const int coalescentIndex,
                                           double* out);

    // the checks of every _v5 call before it changes anything (BastaPopulationSizes.h); BEAGLE_SUCCESS or the error
    int checkBastaCall_v5(const int* operations,
                          int count,
                          const int* intervalStarts,
                          int intervalStartsCount,
                          int coalescentIndex);
};

BEAGLE_CPU_FACTORY_TEMPLATE
class BeagleCPUImplFactory : public BeagleImplFactory {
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

//typedef BeagleCPUImplGeneral<double> BeagleCPUImpl;

}	// namespace cpu
}	// namespace beagle

// now that the interface is defined, include the implementation of template functions
#include "libhmsbeagle/CPU/BeagleCPUImpl.hpp"

#endif // __BeagleCPUImpl__
