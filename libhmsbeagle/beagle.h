/**
 * @file beagle.h
 *
 * Copyright 2009-2024 Phylogenetic Likelihood Working Group
 *
 * This file is part of BEAGLE.
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 *
 * @brief This file documents the API as well as header for the
 * Broad-platform Evolutionary Analysis General Likelihood Evaluator
 *
 * KEY CONCEPTS
 *
 * The key to BEAGLE performance lies in delivering fine-scale
 * parallelization while minimizing data transfer and memory copy overhead.
 * To accomplish this, the library lacks the concept of data structure for
 * a tree, in spite of the intended use for phylogenetic analysis. Instead,
 * BEAGLE acts directly on flexibly indexed data storage (called buffers)
 * for observed character states and partial likelihoods. The client
 * program can set the input buffers to reflect the data and can calculate
 * the likelihood of a particular phylogeny by invoking likelihood
 * calculations on the appropriate input and output buffers in the correct
 * order. Because of this design simplicity, the library can support many
 * different tree inference algorithms and likelihood calculation on a
 * variety of models. Arbitrary numbers of states can be used, as can
 * nonreversible substitution matrices via complex eigen decompositions,
 * and mixture models with multiple rate categories and/or multiple eigen
 * decompositions. Finally, BEAGLE application programming interface (API)
 * calls can be asynchronous, allowing the calling program to implement
 * other coarse-scale parallelization schemes such as evaluating
 * independent genes or running concurrent Markov chains.
 *
 * USAGE
 *
 * To use the library, a client program first creates an instance of BEAGLE
 * by calling beagleCreateInstance; multiple instances per client are
 * possible and encouraged. All additional functions are called with a
 * reference to this instance. The client program can optionally request
 * that an instance run on certain hardware (e.g., a GPU) or have
 * particular features (e.g., double-precision math). Next, the client
 * program must specify the data dimensions and specify key aspects of the
 * phylogenetic model. Character state data are then loaded and can be in
 * the form of discrete observed states or partial likelihoods for
 * ambiguous characters. The observed data are usually unchanging and
 * loaded only once at the start to minimize memory copy overhead. The
 * character data can be compressed into unique “site patterns” and
 * associated weights for each. The parameters of the substitution process
 * can then be specified, including the equilibrium state frequencies, the
 * rates for one or more substitution rate categories and their weights,
 * and finally, the eigen decomposition for the substitution process.
 *
 * In order to calculate the likelihood of a particular tree, the client
 * program then specifies a series of integration operations that
 * correspond to steps in Felsenstein’s algorithm. Finite-time transition
 * probabilities for each edge are loaded directly if considering a
 * nondiagonalizable model or calculated in parallel from the eigen
 * decomposition and edge lengths specified. This is performed within
 * BEAGLE’s memory space to minimize data transfers. A single function call
 * will then request one or more integration operations to calculate
 * partial likelihoods over some or all nodes. The operations are performed
 * in the order they are provided, typically dictated by a postorder
 * traversal of the tree topology. The client needs only specify nodes for
 * which the partial likelihoods need updating, but it is up to the calling
 * software to keep track of these dependencies. The final step in
 * evaluating the phylogenetic model is done using an API call that yields
 * a single log likelihood for the model given the data.
 *
 * Aspects of the BEAGLE API design support both maximum likelihood (ML)
 * and Bayesian phylogenetic tree inference. For ML inference, API calls
 * can calculate first and second derivatives of the likelihood with
 * respect to the lengths of edges (branches). In both cases, BEAGLE
 * provides the ability to cache and reuse previously computed partial
 * likelihood results, which can yield a tremendous speedup over
 * recomputing the entire likelihood every time a new phylogenetic model is
 * evaluated.
 *
 * @author Likelihood API Working Group
 *
 * @author Daniel Ayres
 * @author Peter Beerli
 * @author Michael Cummings
 * @author Aaron Darling
 * @author Mark Holder
 * @author John Huelsenbeck
 * @author Paul Lewis
 * @author Michael Ott
 * @author Andrew Rambaut
 * @author Fredrik Ronquist
 * @author Marc Suchard
 * @author David Swofford
 * @author Derrick Zwickl
 *
 */

#ifndef __beagle__
#define __beagle__

#include "libhmsbeagle/platform.h"

/**
 * @anchor BEAGLE_RETURN_CODES
 *
 * @brief Error return codes
 *
 * This enumerates all possible BEAGLE return codes.  Error codes are always negative.
 */
enum BeagleReturnCodes {
    BEAGLE_SUCCESS                      =  0,  /**< Success */
    BEAGLE_ERROR_GENERAL                = -1,  /**< Unspecified error */
    BEAGLE_ERROR_OUT_OF_MEMORY          = -2,  /**< Not enough memory could be allocated */
    BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION = -3,  /**< Unspecified exception */
    BEAGLE_ERROR_UNINITIALIZED_INSTANCE = -4,  /**< The instance index is out of range,
                                                *   or the instance has not been created */
    BEAGLE_ERROR_OUT_OF_RANGE           = -5,  /**< One of the indices specified exceeded the range of the
                                                *   array */
    BEAGLE_ERROR_NO_RESOURCE            = -6,  /**< No resource matches requirements */
    BEAGLE_ERROR_NO_IMPLEMENTATION      = -7,  /**< No implementation matches requirements */
    BEAGLE_ERROR_FLOATING_POINT         = -8   /**< Floating-point error (e.g., NaN) */
};

/**
 * @anchor BEAGLE_FLAGS
 *
 * @brief Hardware and implementation capability flags
 *
 * This enumerates all possible hardware and implementation capability flags.
 * Each capability is a bit in a 'long long'. The flags at bit 31 and above are not in this enum: they are
 * the 64-bit constants defined right after it.
 */
enum BeagleFlags {
    BEAGLE_FLAG_PRECISION_SINGLE    = 1 << 0,    /**< Single precision computation */
    BEAGLE_FLAG_PRECISION_DOUBLE    = 1 << 1,    /**< Double precision computation */

    BEAGLE_FLAG_COMPUTATION_SYNCH   = 1 << 2,    /**< Synchronous computation (blocking) */
    BEAGLE_FLAG_COMPUTATION_ASYNCH  = 1 << 3,    /**< Asynchronous computation (non-blocking) */

    BEAGLE_FLAG_EIGEN_REAL          = 1 << 4,    /**< Real eigenvalue computation */
    BEAGLE_FLAG_EIGEN_COMPLEX       = 1 << 5,    /**< Complex eigenvalue computation */

    BEAGLE_FLAG_SCALING_MANUAL      = 1 << 6,    /**< Manual scaling */
    BEAGLE_FLAG_SCALING_AUTO        = 1 << 7,    /**< Auto-scaling on (deprecated, may not work correctly) */
    BEAGLE_FLAG_SCALING_ALWAYS      = 1 << 8,    /**< Scale at every updatePartials (deprecated, may not work correctly) */
    BEAGLE_FLAG_SCALING_DYNAMIC     = 1 << 25,   /**< Manual scaling with dynamic checking (deprecated, may not work correctly) */

    BEAGLE_FLAG_SCALERS_RAW         = 1 << 9,    /**< Save raw scalers */
    BEAGLE_FLAG_SCALERS_LOG         = 1 << 10,   /**< Save log scalers */

    BEAGLE_FLAG_INVEVEC_STANDARD    = 1 << 20,   /**< Inverse eigen vectors passed to BEAGLE have not been transposed */
    BEAGLE_FLAG_INVEVEC_TRANSPOSED  = 1 << 21,   /**< Inverse eigen vectors passed to BEAGLE have been transposed */

    BEAGLE_FLAG_VECTOR_SSE          = 1 << 11,   /**< SSE computation */
    BEAGLE_FLAG_VECTOR_AVX          = 1 << 24,   /**< AVX computation */
    /*  BEAGLE_FLAG_VECTOR_TENSOR           (1LL << 33), defined after this enum */
    BEAGLE_FLAG_VECTOR_NONE         = 1 << 12,   /**< No vector computation */

    BEAGLE_FLAG_THREADING_CPP       = 1 << 30,   /**< C++11 threading */
    BEAGLE_FLAG_THREADING_OPENMP    = 1 << 13,   /**< OpenMP threading */
    BEAGLE_FLAG_THREADING_NONE      = 1 << 14,   /**< No threading (default) */

    BEAGLE_FLAG_PROCESSOR_CPU       = 1 << 15,   /**< Use CPU as main processor */
    BEAGLE_FLAG_PROCESSOR_GPU       = 1 << 16,   /**< Use GPU as main processor */
    BEAGLE_FLAG_PROCESSOR_FPGA      = 1 << 17,   /**< Use FPGA as main processor */
    BEAGLE_FLAG_PROCESSOR_CELL      = 1 << 18,   /**< Use Cell as main processor */
    BEAGLE_FLAG_PROCESSOR_PHI       = 1 << 19,   /**< Use Intel Phi as main processor */
    BEAGLE_FLAG_PROCESSOR_OTHER     = 1 << 26,   /**< Use other type of processor */

    BEAGLE_FLAG_FRAMEWORK_CUDA      = 1 << 22,   /**< Use CUDA implementation with GPU resources */
    BEAGLE_FLAG_FRAMEWORK_OPENCL    = 1 << 23,   /**< Use OpenCL implementation with GPU resources */
    BEAGLE_FLAG_FRAMEWORK_CPU       = 1 << 27,   /**< Use CPU implementation */
    /*  BEAGLE_FLAG_FRAMEWORK_METAL         (1LL << 44), defined after this enum */
    /*  BEAGLE_FLAG_FRAMEWORK_TINYGPU       (1LL << 45), defined after this enum */

    BEAGLE_FLAG_PARALLELOPS_STREAMS = 1 << 28,   /**< Operations in updatePartials may be assigned to separate device streams */
    BEAGLE_FLAG_PARALLELOPS_GRID    = 1 << 29    /**< Operations in updatePartials may be folded into single kernel launch (necessary for partitions; typically performs better for problems with fewer pattern sites) */
    /*  BEAGLE_FLAG_PARALLELOPS_FUSED       (1LL << 46), defined after this enum */

    /*  BEAGLE_FLAG_PREORDER_TRANSPOSE_MANUAL (1LL << 34), defined after this enum */
    /*  BEAGLE_FLAG_PREORDER_TRANSPOSE_AUTO   (1LL << 31), defined after this enum */
    /*  BEAGLE_FLAG_PREORDER_SCALE_READ       (1LL << 48), defined after this enum */

    /*  BEAGLE_FLAG_SPECTRAL_REPRESENTATION   (1LL << 40), defined after this enum */
    /*  BEAGLE_FLAG_SPECTRAL_CACHE            (1LL << 43), defined after this enum */
    /*  BEAGLE_FLAG_ADJOINT_BATCHED           (1LL << 42), defined after this enum */
    /*  BEAGLE_FLAG_HIERARCHICAL_REPRESENTATION (1LL << 56), defined after this enum */
    /*  BEAGLE_FLAG_HIERARCHICAL_AGGREGATE_ON (1LL << 57), defined after this enum */
    /*  BEAGLE_FLAG_HIERARCHICAL_AGGREGATE_OFF (1LL << 58), defined after this enum */
};

/*
 * The flags at bit 31 and above. MSVC gives an enum the underlying type int, in C and in C++, so a
 * value at bit 31 or above cannot be an enumerator there; and long is 32 bits on Windows, so these
 * are long long constants.
 */
#define BEAGLE_FLAG_PREORDER_TRANSPOSE_AUTO   (1LL << 31) /**< Automatically transpose pre-order transition matrices */
#define BEAGLE_FLAG_VECTOR_TENSOR             (1LL << 33) /**< Tensor cores */
#define BEAGLE_FLAG_PREORDER_TRANSPOSE_MANUAL (1LL << 34) /**< Pre-order transition matrices passed to BEAGLE have been transposed */

/**
 * An instance's flag (BeagleInstanceDetails.flags), neither a preference nor a requirement: its pre-order operations divide
 * by the scale factors they name in destinationScaleRead (see beagleUpdatePrePartials_v5). Set with
 * BEAGLE_FLAG_SCALING_MANUAL and BEAGLE_FLAG_SCALERS_RAW.
 */
#define BEAGLE_FLAG_PREORDER_SCALE_READ       (1LL << 48)

/**
 * Use spectral representation for transition probability calculation.
 *
 * A matrix buffer then holds a branch's eigen-system and time, set by beagleUpdateTransitionMatrices. Dense
 * stateCount x stateCount storage for an index exists only once the index is written densely: by
 * beagleSetTransitionMatrix, beagleSetTransitionMatrices or beagleSetDifferentialMatrix, or, on CPU, as the
 * destination of beagleConvolveTransitionMatrices or beagleTransposeTransitionMatrices. A dense read of an index
 * without dense contents returns BEAGLE_ERROR_OUT_OF_RANGE; the dense reads are beagleCalculateEdgeDerivatives,
 * the beagleCalculateEdgeLogLikelihoods family, and the inputs of convolve and transpose.
 * beagleGetTransitionMatrix returns the dense contents if present; otherwise the matrix of the eigen-system on
 * CPU (BEAGLE_ERROR_OUT_OF_RANGE on GPU), and BEAGLE_ERROR_OUT_OF_RANGE for an index with neither. Writing one
 * index both ways is unsupported.
 *
 * On GPU, beagleCalculateEdgeDerivatives is the only dense read: the beagleCalculateEdgeLogLikelihoods family,
 * convolve, transpose, beagleUpdateTransitionMatricesWithModelCategories and ...WithMultipleModels, and pattern
 * partitions (beagleSetPatternPartitions and the ...ByPartition updates) return BEAGLE_ERROR_NO_IMPLEMENTATION,
 * and BEAGLE_FLAG_SCALING_DYNAMIC is not available.
 */
#define BEAGLE_FLAG_SPECTRAL_REPRESENTATION   (1LL << 40)

/**
 * With BEAGLE_FLAG_SPECTRAL_REPRESENTATION on CPU: cache the post-order message P x of each child and the TOP
 * pre-order push-down P^T top of each parent where they are computed, and reuse them in the pre-order traversal
 * instead of recomputing them (about 7N to 2N matrix-vector products for N tips). Results are bitwise identical;
 * the cost is up to two extra partials buffers per node. Ignored by other implementations.
 */
#define BEAGLE_FLAG_SPECTRAL_CACHE            (1LL << 43)

/**
 * On CPU, double precision: compute beagleCalculateAdjointDerivative and beagleCalculateAdjointCrossProductDerivative
 * for all branches, patterns and categories at once, as matrix products and a Sylvester solve in the eigen basis,
 * instead of branch by branch. It is used only with few patterns per state (patterns * 6 <= states), where it is
 * faster, and with one eigen decomposition; otherwise the per-branch kernel runs. Results agree up to rounding.
 * Ignored by other implementations.
 */
#define BEAGLE_FLAG_ADJOINT_BATCHED           (1LL << 42)

/**
 * Use hierarchical state-tree representation for transition probability calculation.
 *
 * A matrix buffer holds one branch's bundle, set in one of two ways. Bundle path: the application evaluates the
 * hierarchical rate model and, for each branch, passes a self-contained bundle to beagleSetTransitionMatrix (or one
 * bundle per index to beagleSetTransitionMatrices) in place of a dense matrix; paddedValue is ignored. Model path:
 * the application stores the model once with beagleSetEigenDecomposition and BEAGLE builds the bundles from branch
 * lengths with beagleUpdateTransitionMatrices (described below). The stationary frequencies pi are not in
 * the bundle: they are state frequencies buffer 0, set with beagleSetStateFrequencies, and must be the pi from which
 * the application computed H. The bundle is an array of doubles; S is the state count, C the category count and N = S - 1 the number of internal state-tree
 * nodes. Nodes 0 .. S-1 are the tips in state order and nodes S .. 2S-2 are the internal nodes; the state tree is
 * binary. A multifurcating state tree is passed as a binary resolution of it whose added nodes have lambda = 0 on
 * the model path and H = 0 on the bundle path: such a node does not change the generator, so every resolution
 * gives the same transition probabilities. Send one resolution per multifurcating tree (the CPU implementation
 * keys per-tree caches on the triples), preferably balanced (the small-state kernels are faster on it). Node
 * indices are stored as exactly representable doubles.
 *
 *   offset 0                 length 1      version * 65536 + N (version 1)
 *   offset 1                 length 3N     post-order triples (parent, left child, right child), children
 *                                          before parents; the last triple is the root's
 *   offset 1 + 3N            length 3N     pre-order triples, the same set, parents before children; the
 *                                          first triple is the root's
 *   offset 1 + 6N            C blocks of N + S, one per rate category l:
 *                                          H for the internal nodes S .. 2S-2 at time edgeLength * rate[l],
 *                                          then Pr(Z = 0) for the tips in state order
 *
 * The header is the same for every branch and is resent in every bundle. A bundle with an unknown version,
 * N != S - 1, an out-of-range node, a node appearing twice as a parent or twice as a child, a post-order list
 * with a parent before its child, a pre-order list with a child before its parent, two lists that are not the
 * same set of triples, a negative or non-finite H, or a Pr(Z = 0) outside [0, 1] is rejected with
 * BEAGLE_ERROR_OUT_OF_RANGE and leaves the index unchanged. beagleGetTransitionMatrix returns the dense matrix
 * P[x][y] = pi[y] * C(MRCA(x, y)) for x != y and P[x][x] = Pr(Z_x = 0) + pi[x] * C(parent(x)), where C(m) is the
 * sum of H along the path from the root to m, built from the stored bundle and state frequencies buffer 0; it
 * returns BEAGLE_ERROR_OUT_OF_RANGE for an index without a bundle or before the frequencies are set.
 *
 * Model path: beagleSetEigenDecomposition(eigenIndex, eigenVectors, inverseEigenVectors, eigenValues) stores a
 * hierarchical model in eigen buffer eigenIndex instead of an eigen-decomposition:
 *
 *   eigenValues[0]               version * 65536 + N (version 1)
 *   eigenValues[1 .. S-1]        lambda for the internal nodes S .. 2S-2, finite and non-negative; 0 marks a
 *                                node that only resolves a multifurcation
 *   eigenVectors[0 .. 3N)        post-order triples, as in the bundle; the pre-order is the reverse list. Nothing
 *                                after them is read, so the array need not hold S * S values
 *   inverseEigenVectors          ignored
 *
 * A genuine eigen-decomposition fails on the version word; an invalid model is rejected with
 * BEAGLE_ERROR_OUT_OF_RANGE and leaves the buffer unchanged. beagleUpdateTransitionMatrices(eigenIndex, ...) then
 * builds one bundle per probability index from that model, state frequencies buffer 0 and category rates buffer
 * 0, at time edgeLength * rate[l] for category l; beagleUpdateTransitionMatricesWithMultipleModels takes the
 * model and the category rates buffer per index. The bundles are bit-identical to the bundle path's from the same
 * model on the CPU; values the CUDA implementation computes on the card agree with them to a relative difference of
 * about 1e-12. The model, the frequencies and the rates must be set before the call; a matrix buffer built from a model
 * refers to it, so re-uploading that eigen buffer changes it (double-buffer the model, as with eigen-decompositions).
 * An unset model or rates buffer, frequencies not yet set, or a negative or non-finite edge length returns
 * BEAGLE_ERROR_OUT_OF_RANGE; a batch stops at the first bad index after updating the indices before it. Derivative
 * indices and beagleUpdateTransitionMatricesWithModelCategories return BEAGLE_ERROR_NO_IMPLEMENTATION.
 *
 * Category rates are not applied to a bundle uploaded with beagleSetTransitionMatrix, which is already per
 * category; beagleSetCategoryWeights is required for the root likelihood on both paths.
 *
 * Aggregation of unobserved states: for each site pattern the CPU implementation may merge the states that no tip
 * observes into clade blocks of the state tree, which is exact for the hierarchical model (the likelihood changes
 * only by rounding). BEAGLE_FLAG_HIERARCHICAL_AGGREGATE_ON makes the instance aggregate whenever it can and
 * BEAGLE_FLAG_HIERARCHICAL_AGGREGATE_OFF makes it never aggregate; with neither the instance decides (never for
 * S <= 8 or where the fused kernel applies, otherwise when the summed reduced state count over the patterns is
 * below a category-dependent fraction of K * S). At S = 2 to 6 and S = 8 an instance asked to aggregate runs the
 * same kernels as with BEAGLE_FLAG_HIERARCHICAL_AGGREGATE_OFF, with bit-identical results. Asking for both fails.
 * The environment variable BEAGLE_HRATE_AGGREGATE overrides the flags for comparison runs: 0 is off, 1 is on, and
 * any other value or unset leaves the flags in charge. The instance flags report the setting in effect after the
 * override (ON, OFF, or neither for automatic). BEAGLE_HRATE_VERBOSE=1 prints the decision to stderr.
 *
 * On GPU there is a CUDA implementation (plugin hmsbeagle-cuda-hierarchical, build option BUILD_CUDA_HIERARCHICAL)
 * for 2 or more states, as many as the memory of the card holds; with up to 64 states it takes at most 8 categories.
 * More than 384 states take slower kernels. It is used only if
 * BEAGLE_FLAG_PROCESSOR_GPU or BEAGLE_FLAG_FRAMEWORK_CUDA is asked for, runs in double precision unless BEAGLE_FLAG_PRECISION_SINGLE is asked for, takes manual or no
 * scaling, and never aggregates unobserved states. Pre-order partials, pattern partitions and derivatives return
 * BEAGLE_ERROR_NO_IMPLEMENTATION. Branch values are computed on the card; the environment variable
 * BEAGLE_HRATE_DEVICE_BRANCHES=0 computes them on the host, for comparison runs.
 */
#define BEAGLE_FLAG_HIERARCHICAL_REPRESENTATION (1LL << 56)

/**
 * With BEAGLE_FLAG_HIERARCHICAL_REPRESENTATION, always aggregate unobserved states (see that flag).
 */
#define BEAGLE_FLAG_HIERARCHICAL_AGGREGATE_ON (1LL << 57)

/**
 * With BEAGLE_FLAG_HIERARCHICAL_REPRESENTATION, never aggregate unobserved states (see that flag).
 */
#define BEAGLE_FLAG_HIERARCHICAL_AGGREGATE_OFF (1LL << 58)

#define BEAGLE_FLAG_FRAMEWORK_TINYGPU         (1LL << 45) /**< Use TinyGPU USB4/Thunderbolt eGPU implementation */
#define BEAGLE_FLAG_FRAMEWORK_METAL           (1LL << 44) /**< Use Metal implementation with Apple GPU resources */
#define BEAGLE_FLAG_PARALLELOPS_FUSED         (1LL << 46) /**< TEST: updatePartials makes one kernel launch, with the operation loop inside the kernel (BUILD_FUSED plugins only) */


/**
 * @anchor BEAGLE_BENCHFLAGS
 *
 * @brief Benchmarking mode flags for resource performance evaluation with beagleGetOrderedResourceList.
 *
 * This enumerates all possible benchmarking mode flags.
 * Each mode is a bit in a 'long long'
 */
enum BeagleBenchmarkFlags {
    BEAGLE_BENCHFLAG_SCALING_NONE        = 1 << 0,    /**< No scaling */
    BEAGLE_BENCHFLAG_SCALING_ALWAYS      = 1 << 1,    /**< Scale at every iteration */
    BEAGLE_BENCHFLAG_SCALING_DYNAMIC     = 1 << 2,    /**< Scale every fixed number of iterations or when a numerical error occurs, and re-use scale factors for subsequent iterations */
};

/**
 * @anchor BEAGLE_OP_CODES
 *
 * @brief Operation codes
 *
 * This enumerates all possible BEAGLE operation codes.
 */
enum BeagleOpCodes {
    BEAGLE_OP_COUNT              = 7, /**< Total number of integers per beagleUpdatePartials operation */
    BEAGLE_PARTITION_OP_COUNT    = 9, /**< Total number of integers per beagleUpdatePartialsByPartition operation */
    BEAGLE_BASTA_OP_COUNT        = 8,
    BEAGLE_BASTA_OP_COUNT_V5     = 9, /**< Total number of integers per BASTA _v5 operation (BastaOperation_v5) */
    BEAGLE_MTBD_OP_COUNT         = 11,
    BEAGLE_MTBD_TREE_OP_COUNT    = 9,
    BEAGLE_OP_NONE               = -1 /**< Specify no use for indexed buffer */
};

/**
 * @anchor BEAGLE_PARTIALS_TYPE
 *
 * @brief Type of per-order partials to compute
 *
 * This enumerates all posslbe pre-order partial types.
 */
enum BeaglePartialsFlags {
	BEAGLE_PARTIALS_BOTTOM      = 1 << 0, /**< Partials include transition probability along current branch */
	BEAGLE_PARTIALS_TOP         = 1 << 1, /**< Partials do not include transition probability along current branch */
    BEAGLE_PARTIALS_USE_MATRIX  = 1 << 2, /**< Calculated using finite-time transition matrices */
    BEAGLE_PARTIALS_USE_SPECTRA = 1 << 3  /**< Calculated using eigenvalue decomposition */
};
typedef long BeaglePartialsType;

/**
 * @brief Information about a specific instance
 */
typedef struct {
    int resourceNumber; /**< Resource upon which instance is running */
    char* resourceName; /**< Name of resource on which this instance is running as a NULL-terminated
                         *   character string */
    char* implName;     /**< Name of implementation on which this instance is running as a
                         *   NULL-terminated character string */
    char* implDescription; /**< Description of implementation with details such as how auto-scaling is performed */
    long long flags;    /**< Bit-flags that characterize the activate
                         *   capabilities of the resource and implementation for this instance */
} BeagleInstanceDetails;

/**
 * @brief Description of a hardware resource
 */
typedef struct {
    char* name;         /**< Name of resource as a NULL-terminated character string */
    char* description;  /**< Description of resource as a NULL-terminated character string */
    long long supportFlags;  /**< Bit-flags of supported capabilities on resource */
    long long requiredFlags; /**< Bit-flags that identify resource type */
} BeagleResource;

/**
 * @brief List of hardware resources
 */
typedef struct {
    BeagleResource* list; /**< Pointer list of resources */
    int length;     /**< Length of list */
} BeagleResourceList;

/**
 * @brief Description of a benchmarked hardware resource
 */
typedef struct {
    int number;         /**< Resource number  */
    char* name;         /**< Name of resource as a NULL-terminated character string */
    char* description;  /**< Description of resource as a NULL-terminated character string */
    long long supportFlags;  /**< Bit-flags of supported capabilities on resource */
    long long requiredFlags; /**< Bit-flags that identify resource type */
    int   returnCode;   /**< Return code of for benchmark attempt (see BeagleReturnCodes) */
    char* implName;     /**< Name of implementation used to benchmark resource */
    long long benchedFlags;  /**< Bit-flags that characterize the activate
                         *   capabilities of the resource and implementation for this benchmark */
    double benchmarkResult; /**< Benchmark result in milliseconds */
    double performanceRatio; /**< Performance ratio relative to default CPU resource */

} BeagleBenchmarkedResource;

/**
 * @brief Ordered list of benchmarked hardware resources, from fastest to slowest
 */
typedef struct {
    BeagleBenchmarkedResource* list; /**< Pointer to ordered list of benchmarked resources */
    int length;     /**< Length of list */
} BeagleBenchmarkedResourceList;


/* using C calling conventions so that C programs can successfully link the beagle library
 * (brace is closed at the end of this file)
 */
#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Get version
 *
 * This function returns a pointer to a string with the library version number.
 *
 * @return A string with the version number
 */
BEAGLE_DLLEXPORT const char* beagleGetVersion(void);

/**
 * @brief Get citation
 *
 * This function returns a pointer to a string describing the version of the
 * library and how to cite it.
 *
 * @return A string describing the version of the library and how to cite it
 */
BEAGLE_DLLEXPORT const char* beagleGetCitation(void);

/**
 * @brief Get list of hardware resources
 *
 * This function returns a pointer to a BeagleResourceList struct, which includes
 * a BeagleResource array describing the available hardware resources.
 *
 * @return A list of hardware resources available to the library as a BeagleResourceList
 */
BEAGLE_DLLEXPORT BeagleResourceList* beagleGetResourceList(void);

/**
 * @brief Get a benchmarked list of hardware resources for the given
 * analysis parameters
 *
 * This function returns a pointer to a BeagleBenchmarkedResourceList struct, which includes
 * a BeagleBenchmarkedResource array describing the available hardware resources with
 * benchmark times and CPU performance ratios for each resource. Resources are benchmarked
 * with the given analysis parameters and the array is ordered from fastest to slowest.
 * If there is an error the function returns NULL.
 *
 * @param tipCount              Number of tip data elements (input)
 * @param compactBufferCount    Number of compact state representation tips (input)
 * @param stateCount            Number of states in the continuous-time Markov chain (input)
 * @param patternCount          Number of site patterns (input)
 * @param categoryCount         Number of rate categories (input)
 * @param resourceList          List of resources to be benchmarked, NULL implies no restriction
 *                               (input)
 * @param resourceCount         Length of resourceList list (input)
 * @param preferenceFlags       Bit-flags indicating preferred implementation characteristics,
 *                               see BeagleFlags (input)
 * @param requirementFlags      Bit-flags indicating required implementation characteristics,
 *                               see BeagleFlags (input)
 * @param eigenModelCount       Number of full-alignment rate matrix eigen-decomposition models (input)
 * @param partitionCount        Number of partitions (input)
 * @param calculateDerivatives  Indicates if calculation of derivatives are required (input)
 * @param benchmarkFlags        Bit-flags indicating benchmarking preferences (input)
 *
 * @return An ordered (fastest to slowest) list of hardware resources available to the library as a
 * BeagleBenchmarkedResourceList for the specified analysis parameters
 *
 */
BEAGLE_DLLEXPORT BeagleBenchmarkedResourceList* beagleGetBenchmarkedResourceList(int tipCount,
                                                    int compactBufferCount,
                                                    int stateCount,
                                                    int patternCount,
                                                    int categoryCount,
                                                    int* resourceList,
                                                    int resourceCount,
                                                    long long preferenceFlags,
                                                    long long requirementFlags,
                                                    int eigenModelCount,
                                                    int partitionCount,
                                                    int calculateDerivatives,
                                                    long long benchmarkFlags);

/**
 * @brief Create a single instance
 *
 * This function creates a single instance of the BEAGLE library and can be called
 * multiple times to create multiple data partition instances each returning a unique
 * identifier.
 *
 * @param tipCount              Number of tip data elements (input)
 * @param partialsBufferCount   Number of partials buffers to create (input)
 * @param compactBufferCount    Number of compact state representation buffers to create (input)
 * @param stateCount            Number of states in the continuous-time Markov chain (input)
 * @param patternCount          Number of site patterns to be handled by the instance (input)
 * @param eigenBufferCount      Number of rate matrix eigen-decomposition, category weight,
 *                               category rates, and state frequency buffers to allocate (input)
 * @param matrixBufferCount     Number of transition probability matrix buffers (input)
 * @param categoryCount         Number of rate categories (input)
 * @param scaleBufferCount      Number of scale buffers to create, ignored for auto scale or always scale (input)
 * @param resourceList          List of potential resources on which this instance is allowed
 *                               (input, NULL implies no restriction)
 * @param resourceCount         Length of resourceList list (input)
 * @param preferenceFlags       Bit-flags indicating preferred implementation characteristics,
 *                               see BeagleFlags (input)
 * @param requirementFlags      Bit-flags indicating required implementation characteristics,
 *                               see BeagleFlags (input)
 * @param returnInfo            Pointer to return implementation and resource details
 *
 * @return the unique instance identifier (<0 if failed, see @ref BEAGLE_RETURN_CODES
 * "BeagleReturnCodes")
 */
// TODO: if setting your own matrices, might not need eigen buffers allocated, but still need
//        category weight and state frequency buffers
BEAGLE_DLLEXPORT int beagleCreateInstance(int tipCount,
                         int partialsBufferCount,
                         int compactBufferCount,
                         int stateCount,
                         int patternCount,
                         int eigenBufferCount,
                         int matrixBufferCount,
                         int categoryCount,
                         int scaleBufferCount,
                         int* resourceList,
                         int resourceCount,
                         long long preferenceFlags,
                         long long requirementFlags,
                         BeagleInstanceDetails* returnInfo);

/**
 * @brief Finalize this instance
 *
 * This function finalizes the instance by releasing allocated memory
 *
 * @param instance  Instance number
 *
 * @return error code
 */
BEAGLE_DLLEXPORT int beagleFinalizeInstance(int instance);

/**
 * @brief Finalize the library
 *
 * This function finalizes the library and releases all allocated memory.
 * This function is automatically called under GNU C via __attribute__ ((destructor)).
 *
 * @return error code
 */
BEAGLE_DLLEXPORT int beagleFinalize(void);

/**
 * @brief Set number of threads for native CPU implementation
 *
 * This function sets the max number of worker threads to be used with a native CPU
 * implementation. It should only be called after beagleCreateInstance and requires the
 * BEAGLE_FLAG_THREADING_CPP flag to be set. It has no effect on GPU-based
 * implementations. It has no effect with the default BEAGLE_FLAG_THREADING_NONE setting.
 * If BEAGLE_FLAG_THREADING_CPP is set and this function is not called BEAGLE will use
 * a heuristic to set an appropriate number of threads.
 *
 * @param instance             Instance number (input)
 * @param threadCount          Number of threads (input)
 *
 * @return error code
 */
BEAGLE_DLLEXPORT int beagleSetCPUThreadCount(int instance,
                                             int threadCount);

/**
 * @brief Ensure that an instance has at least the given numbers of partials, transition-matrix and scale buffers
 *
 * Grow-only resize (like std::vector::resize, never shrinking). Counts are absolute and mean what they mean in
 * beagleCreateInstance: after BEAGLE_SUCCESS, partials indices [0, partialsBufferCount + compactBufferCount),
 * matrix indices [0, matrixBufferCount) and scale indices [0, scaleBufferCount) are valid, where
 * compactBufferCount is the value given to beagleCreateInstance. A count not larger than the current count leaves
 * that kind unchanged, so beagleEnsureBufferCounts(instance, 0, 0, 0) changes nothing and returns BEAGLE_SUCCESS
 * exactly when the implementation supports this function.
 *
 * Every index valid before the call keeps its buffer and contents (partials, tip data, transition matrices or
 * spectral branch state, scale factors). New buffers are uninitialized, as after beagleCreateInstance (under
 * BEAGLE_FLAG_SCALING_DYNAMIC new scale buffers are set as at creation). Under BEAGLE_FLAG_SCALING_AUTO or
 * BEAGLE_FLAG_SCALING_ALWAYS the scale count follows the partials count and scaleBufferCount is ignored.
 * Tip, compact, eigen, state, pattern and category counts, pattern partitions, pattern weights and the thread
 * count do not change. An implementation may reserve more memory than requested; only the requested indices are
 * valid. Must not run concurrently with any other call on the same instance. Synchronous: on a GPU it waits for
 * queued work.
 *
 * @param instance             Instance number (input)
 * @param partialsBufferCount  Number of partials buffers, excluding compact tip buffers (input)
 * @param matrixBufferCount    Number of transition matrix buffers (input)
 * @param scaleBufferCount     Number of scale buffers (input)
 *
 * @return BEAGLE_SUCCESS;
 *         BEAGLE_ERROR_OUT_OF_RANGE for a negative count or a count whose sizes overflow (instance unchanged);
 *         BEAGLE_ERROR_OUT_OF_MEMORY if an allocation fails (instance unchanged and usable; on a GPU, a buffer
 *         pool that cannot grow is put back through host memory on a best-effort basis, and if that fails too,
 *         beagleEnsureBufferCounts(instance, 0, 0, 0) also returns BEAGLE_ERROR_OUT_OF_MEMORY and the instance
 *         must be finalized; on OpenCL a lazily committed allocation can still fail later and exit);
 *         BEAGLE_ERROR_NO_IMPLEMENTATION if the implementation cannot grow buffers, for more scale buffers
 *         under BEAGLE_FLAG_SCALING_DYNAMIC on a GPU other than CUDA, or for a growth once the instance has
 *         BASTA buffers (beagleAllocateBastaBuffers, beagleAllocateBastaGradBuffers) (instance unchanged);
 *         BEAGLE_ERROR_UNINITIALIZED_INSTANCE for an invalid instance.
 */
BEAGLE_DLLEXPORT int beagleEnsureBufferCounts(int instance,
                                              int partialsBufferCount,
                                              int matrixBufferCount,
                                              int scaleBufferCount);

/**
 * @brief Set the compact state representation for tip node
 *
 * This function copies a compact state representation into an instance buffer.
 * Compact state representation is an array of states: 0 to stateCount - 1 (missing = stateCount).
 * The inStates array should be patternCount in length (replication across categoryCount is not
 * required).
 *
 * @param instance  Instance number (input)
 * @param tipIndex  Index of destination compactBuffer (input)
 * @param inStates  Pointer to compact states (input)
 *
 * @return error code
 */
BEAGLE_DLLEXPORT int beagleSetTipStates(int instance,
                       int tipIndex,
                       const int* inStates);

/**
 * @brief Set an instance partials buffer for tip node
 *
 * This function copies an array of partials into an instance buffer. The inPartials array should
 * be stateCount * patternCount in length. For most applications this will be used
 * to set the partial likelihoods for the observed states. Internally, the partials will be copied
 * categoryCount times.
 *
 * @param instance      Instance number in which to set a partialsBuffer (input)
 * @param tipIndex      Index of destination partialsBuffer (input)
 * @param inPartials    Pointer to partials values to set (input)
 *
 * @return error code
 */
BEAGLE_DLLEXPORT int beagleSetTipPartials(int instance,
                         int tipIndex,
                         const double* inPartials);
/**
 * @brief Set an instance pre-order partials buffer for root node
 *
 * This function copies an array of stateFrequencies into an instance buffer as the pre-order partials for the
 * root node.
 *
 * @param instance                  Instance number (input)
 * @param bufferIndices            List of partialsBuffer indices to set (input)
 * @param stateFrequenciesIndices  List of state frequencies for each partialsBuffer (input). There
 *                                  should be one set for each of parentBufferIndices
 * @param count                    Number of partialsBuffer to integrate (input)
 **
 * @return error code
 */
BEAGLE_DLLEXPORT int beagleSetRootPrePartials(const int instance,
                                              const int *bufferIndices,
                                              const int *stateFrequenciesIndices,
                                              int count);

/**
 * @brief Set an instance partials buffer
 *
 * This function copies an array of partials into an instance buffer. The inPartials array should
 * be stateCount * patternCount * categoryCount in length.
 *
 * @param instance      Instance number in which to set a partialsBuffer (input)
 * @param bufferIndex   Index of destination partialsBuffer (input)
 * @param inPartials    Pointer to partials values to set (input)
 *
 * @return error code
 */
BEAGLE_DLLEXPORT int beagleSetPartials(int instance,
                      int bufferIndex,
                      const double* inPartials);

/**
 * @brief Get partials from an instance buffer
 *
 * This function copies an instance buffer into the array outPartials. The outPartials array should
 * be stateCount * patternCount * categoryCount in length.
 *
 * @param instance      Instance number from which to get partialsBuffer (input)
 * @param bufferIndex   Index of source partialsBuffer (input)
 * @param scaleIndex    Index of scaleBuffer to apply to partialsBuffer (input)
 * @param outPartials   Pointer to which to receive partialsBuffer (output)
 *
 * @return error code
 */
BEAGLE_DLLEXPORT int beagleGetPartials(int instance,
                      int bufferIndex,
                      int scaleIndex,
                      double* outPartials);

/**
 * @brief Get partials for multiple buffers from an instance simultaneously
 *
 * This function copies multiple instance buffers into the array outPartials. The outPartials array
 * should be count * stateCount * patternCount * categoryCount in length.
 *
 * @param instance       Instance number from which to get partialsBuffers (input)
 * @param bufferIndices  Indices of source partialsBuffers (input)
 * @param scaleIndices   Indices of scaleBuffers to apply to each partialsBuffer (input)
 * @param count          Number of partialsBuffers to retrieve (input)
 * @param outPartials    Pointer to which to receive partialsBuffers (output)
 *
 * @return error code
 */
BEAGLE_DLLEXPORT int beagleGetPartialsBatch(int instance,
                      const int* bufferIndices,
                      const int* scaleIndices,
                      int count,
                      double* outPartials);

/**
 * @brief Set an eigen-decomposition buffer
 *
 * This function copies an eigen-decomposition into an instance buffer.
 *
 * @param instance              Instance number (input)
 * @param eigenIndex            Index of eigen-decomposition buffer (input)
 * @param inEigenVectors        Flattened matrix (stateCount x stateCount) of eigen-vectors (input)
 * @param inInverseEigenVectors Flattened matrix (stateCount x stateCount) of inverse-eigen- vectors
 *                               (input)
 * @param inEigenValues         Vector of eigenvalues
 *
 * @return error code
 */
BEAGLE_DLLEXPORT int beagleSetEigenDecomposition(int instance,
                                int eigenIndex,
                                const double* inEigenVectors,
                                const double* inInverseEigenVectors,
                                const double* inEigenValues);

/**
 * @brief Set a state frequency buffer
 *
 * This function copies a state frequency array into an instance buffer.
 *
 * @param instance              Instance number (input)
 * @param stateFrequenciesIndex Index of state frequencies buffer (input)
 * @param inStateFrequencies    State frequencies array (stateCount) (input)
 *
 * @return error code
 */
BEAGLE_DLLEXPORT int beagleSetStateFrequencies(int instance,
                                         int stateFrequenciesIndex,
                                         const double* inStateFrequencies);

/**
 * @brief Set a category weights buffer
 *
 * This function copies a category weights array into an instance buffer.
 *
 * @param instance              Instance number (input)
 * @param categoryWeightsIndex  Index of category weights buffer (input)
 * @param inCategoryWeights     Category weights array (categoryCount) (input)
 *
 * @return error code
 */
BEAGLE_DLLEXPORT int beagleSetCategoryWeights(int instance,
                                        int categoryWeightsIndex,
                                        const double* inCategoryWeights);

/**
 * @brief Set the default category rates buffer
 *
 * This function sets the default vector of category rates for an instance.
 *
 * @param instance              Instance number (input)
 * @param inCategoryRates       Array containing categoryCount rate scalers (input)
 *
 * @return error code
 */
BEAGLE_DLLEXPORT int beagleSetCategoryRates(int instance,
                                            const double* inCategoryRates);

/**
 * @brief Set a category rates buffer
 *
 * This function sets the vector of category rates for a given buffer in an instance.
 *
 * @param instance              Instance number (input)
 * @param categoryRatesIndex    Index of category rates buffer (input)
 * @param inCategoryRates       Array containing categoryCount rate scalers (input)
 *
 * @return error code
 */
BEAGLE_DLLEXPORT int beagleSetCategoryRatesWithIndex(int instance,
                                                     int categoryRatesIndex,
                                                     const double* inCategoryRates);

/**
 * @brief Set pattern weights
 *
 * This function sets the vector of pattern weights for an instance.
 *
 * @param instance              Instance number (input)
 * @param inPatternWeights      Array containing patternCount weights (input)
 *
 * @return error code
 */
BEAGLE_DLLEXPORT int beagleSetPatternWeights(int instance,
                                       const double* inPatternWeights);

/**
 * @brief Set pattern partition assignments
 *
 * This function sets the vector of pattern partition indices for an instance. It should
 * only be called after beagleSetTipPartials and beagleSetPatternWeights.
 *
 * @param instance             Instance number (input)
 * @param partitionCount       Number of partitions (input)
 * @param inPatternPartitions  Array containing partitionCount partition indices (input)
 *
 * @return error code
 */
BEAGLE_DLLEXPORT int beagleSetPatternPartitions(int instance,
                                                int partitionCount,
                                                const int* inPatternPartitions);

/**
 * @brief Set partitions by pattern weight
 *
 * This function defines partitions by setting their vectors of pattern-weights for an instance. It should
 * be called after beagleSetTipPartials or beagleSetTipStates.
 *
 * @param instance                   Instance number (input)
 * @param inPartitionPatternWeights  partitionCount arrays, each containing patternCount pattern weights (input)
 * @param partitionCount             Number of partitions (input)
 *
 * @return error code
 */
// BEAGLE_DLLEXPORT int beagleSetPartitionsByPatternWeights(int instance,
//                                                          const int** inPartitionPatternWeights,
//                                                          int partitionCount);

///////////////////////////
//---TODO: Epoch model---//
///////////////////////////

/**
 * @brief Convolve lists of transition probability matrices
 *
 * This function convolves two lists of transition probability matrices.
 *
 * @param instance                  Instance number (input)
 * @param firstIndices              List of indices of the first transition probability matrices
 *                                   to convolve (input)
 * @param secondIndices             List of indices of the second transition probability matrices
 *                                   to convolve (input)
 * @param resultIndices             List of indices of resulting transition probability matrices
 *                                   (input)
 * @param matrixCount               Length of lists
 */
BEAGLE_DLLEXPORT int beagleConvolveTransitionMatrices(int instance,
                                    const int* firstIndices,
                                    const int* secondIndices,
                                    const int* resultIndices,
                                    int matrixCount);

/**
 * @brief Adds lists of transition probability matrices
 *
 * This function adds two lists of transition probability matrices.
 *
 * @param instance                  Instance number (input)
 * @param firstIndices              List of indices of the first transition probability matrices
 *                                   to add (input)
 * @param secondIndices             List of indices of the second transition probability matrices
 *                                   to add (input)
 * @param resultIndices             List of indices of resulting transition probability matrices
 *                                   (input)
 * @param matrixCount               Length of lists
 */
BEAGLE_DLLEXPORT int beagleAddTransitionMatrices(int instance,
                                                 const int* firstIndices,
                                                 const int* secondIndices,
                                                 const int* resultIndices,
                                                 int matrixCount);

/**
 * @brief Transpose lists of transition probability matrices
 *
 * This function transposes lists of transition probability matrices.
 *
 * @param instance                  Instance number (input)
 * @param inputIndices             List of indices of transition probability matrices
 *                                   to transpose (input)
 * @param resultIndices             List of indices of resulting transition probability matrices
 *                                   (input)
 * @param matrixCount               Length of lists
 */
BEAGLE_DLLEXPORT int beagleTransposeTransitionMatrices(int instance,
                                                       const int* inputIndices,
                                                       const int* resultIndices,
                                                       int matrixCount);

/**
 * @brief Calculate a list of transition probability matrices
 *
 * This function calculates a list of transition probabilities matrices and their first and
 * second derivatives (if requested).
 *
 * @param instance                  Instance number (input)
 * @param eigenIndex                Index of eigen-decomposition buffer (input)
 * @param probabilityIndices        List of indices of transition probability matrices to update
 *                                   (input)
 * @param firstDerivativeIndices    List of indices of first derivative matrices to update
 *                                   (input, NULL implies no calculation)
 * @param secondDerivativeIndices    List of indices of second derivative matrices to update
 *                                   (input, NULL implies no calculation)
 * @param edgeLengths               List of edge lengths with which to perform calculations (input)
 * @param count                     Length of lists
 *
 * @return error code
 */

BEAGLE_DLLEXPORT int beagleUpdateTransitionMatricesGrad(int instance,
                                   const int* probabilityIndices,
                                   const double* edgeLengths,
                                   int count);

BEAGLE_DLLEXPORT int beagleUpdateTransitionMatrices(int instance,
                                   int eigenIndex,
                                   const int* probabilityIndices,
                                   const int* firstDerivativeIndices,
                                   const int* secondDerivativeIndices,
                                   const double* edgeLengths,
                                   int count);

/**
 * @brief Calculate a list of transition probability matrices with
 *         each category using a different eigen decompsition
 *
 * This function calculates a list of transition probabilities matrices and their first and
 * second derivatives (if requested). Each matrix is calculated for categoryCount categories,
 * with each category using a different eigen decomposition based on eigenIndices.
 *
 * @param instance                  Instance number (input)
 * @param eigenIndices              List of indices of eigen-decomposition buffers,
 *                                   with categoryCount length (input)
 * @param probabilityIndices        List of indices of transition probability matrices to update
 *                                   (input)
 * @param firstDerivativeIndices    List of indices of first derivative matrices to update
 *                                   (input, NULL implies no calculation)
 * @param secondDerivativeIndices    List of indices of second derivative matrices to update
 *                                   (input, NULL implies no calculation)
 * @param edgeLengths               List of edge lengths with which to perform calculations (input)
 * @param count                     Length of lists (except for eigenIndices list)
 *
 * @return error code
 */
BEAGLE_DLLEXPORT int beagleUpdateTransitionMatricesWithModelCategories(int instance,
                                   int* eigenIndices,
                                   const int* probabilityIndices,
                                   const int* firstDerivativeIndices,
                                   const int* secondDerivativeIndices,
                                   const double* edgeLengths,
                                   int count);


/**
 * @brief Calculate a list of transition probability matrices with multiple models
 *
 * This function calculates a list of transition probabilities matrices and their first and
 * second derivatives (if requested).
 *
 * @param instance                  Instance number (input)
 * @param eigenIndices              List of indices of eigen-decomposition buffers to use for updates (input)
 * @param categoryRateIndices       List of indices of category-rate buffers to use for updates (input)
 * @param probabilityIndices        List of indices of transition probability matrices to update
 *                                   (input)
 * @param firstDerivativeIndices    List of indices of first derivative matrices to update
 *                                   (input, NULL implies no calculation)
 * @param secondDerivativeIndices    List of indices of second derivative matrices to update
 *                                   (input, NULL implies no calculation)
 * @param edgeLengths               List of edge lengths with which to perform calculations (input)
 * @param count                     Length of lists
 *
 * @return error code
 */
BEAGLE_DLLEXPORT int beagleUpdateTransitionMatricesWithMultipleModels(int instance,
                                                                      const int* eigenIndices,
                                                                      const int* categoryRateIndices,
                                                                      const int* probabilityIndices,
                                                                      const int* firstDerivativeIndices,
                                                                      const int* secondDerivativeIndices,
                                                                      const double* edgeLengths,
                                                                      int count);

/**
 * @brief Set a finite-time transition probability matrix
 *
 * This function copies a finite-time transition probability matrix into a matrix buffer. This function
 * is used when the application wishes to explicitly set the transition probability matrix rather than
 * using the beagleSetEigenDecomposition and beagleUpdateTransitionMatrices functions. The inMatrix array should be
 * of size stateCount * stateCount * categoryCount and will contain one matrix for each rate category.
 * With BEAGLE_FLAG_SPECTRAL_REPRESENTATION this gives the index dense storage (see that flag).
 * With BEAGLE_FLAG_HIERARCHICAL_REPRESENTATION inMatrix is a hierarchical bundle (see that flag for its layout).
 *
 * @param instance      Instance number (input)
 * @param matrixIndex   Index of matrix buffer (input)
 * @param inMatrix      Pointer to source transition probability matrix (input)
 * @param paddedValue  Value to be used for padding for ambiguous states (e.g. 1 for probability matrices, 0 for derivative matrices) (input)
 *
 * @return error code
 */
BEAGLE_DLLEXPORT int beagleSetTransitionMatrix(int instance,
                              int matrixIndex,
                              const double* inMatrix,
                              double paddedValue);

/**
 * @brief Set a differential transition probability matrix
 *
 * This function copies a differential transition probability matrix into a matrix buffer. The inMatrix array should be
 * of size stateCount * stateCount * categoryCount and will contain one matrix for each rate category.
 * With BEAGLE_FLAG_SPECTRAL_REPRESENTATION this gives the index dense storage (see that flag).
 *
 * @param instance      Instance number (input)
 * @param matrixIndex   Index of matrix buffer (input)
 * @param inMatrix      Pointer to source transition probability matrix (input)
  *
 * @return error code
 */
BEAGLE_DLLEXPORT int beagleSetDifferentialMatrix(int instance,
                                                 int matrixIndex,
                                                 const double* inMatrix);

/**
 * @brief Get a finite-time transition probability matrix
 *
 * This function copies a finite-time transition matrix buffer into the array outMatrix. The
 * outMatrix array should be of size stateCount * stateCount * categoryCount and will be filled
 * with one matrix for each rate category. With BEAGLE_FLAG_SPECTRAL_REPRESENTATION, see that flag for which
 * contents are returned. With BEAGLE_FLAG_HIERARCHICAL_REPRESENTATION the matrix is built from the stored bundle
 * (see that flag).
 *
 * @param instance     Instance number (input)
 * @param matrixIndex  Index of matrix buffer (input)
 * @param outMatrix    Pointer to destination transition probability matrix (output)
 *
 * @return error code
 */
BEAGLE_DLLEXPORT int beagleGetTransitionMatrix(int instance,
                                int matrixIndex,
                                double* outMatrix);

/**
 * @brief Set multiple transition matrices
 *
 * This function copies multiple transition matrices into matrix buffers. This function
 * is used when the application wishes to explicitly set the transition matrices rather than
 * using the beagleSetEigenDecomposition and beagleUpdateTransitionMatrices functions. The inMatrices array should be
 * of size stateCount * stateCount * categoryCount * count. With BEAGLE_FLAG_SPECTRAL_REPRESENTATION this gives the
 * indices dense storage (see that flag). With BEAGLE_FLAG_HIERARCHICAL_REPRESENTATION inMatrices holds count
 * hierarchical bundles back to back (see that flag for the layout of each).
 *
 * @param instance      Instance number (input)
 * @param matrixIndices Indices of matrix buffers (input)
 * @param inMatrices    Pointer to source transition matrices (input)
 * @param paddedValues  Values to be used for padding for ambiguous states (e.g. 1 for probability matrices, 0 for derivative matrices) (input)
 * @param count         Number of transition matrices (input)
 *
 * @return error code
 */
BEAGLE_DLLEXPORT int beagleSetTransitionMatrices(int instance,
                                                 const int* matrixIndices,
                                                 const double* inMatrices,
                                                 const double* paddedValues,
                                                 int count);


/**
 * @brief A list of integer indices which specify a partial likelihoods operation.
 *
 * For beagleUpdatePartials_v5() (post-order), the two child slots are simply
 * this node's two children: (child1Partials, child1TransitionMatrix) and
 * (child2Partials, child2TransitionMatrix) each name a child buffer and the
 * transition matrix along *that child's own branch*.
 *
 * For beagleUpdatePrePartials_v5() (pre-order), the same six fields are
 * reused with different roles: child1Partials is this node's *parent*
 * pre-order buffer (or the root prior buffer when the parent is the root),
 * and child2Partials / child2TransitionMatrix are this node's *sibling*
 * post-order buffer and the transition matrix along the *sibling's own
 * branch* (child2Partials = BEAGLE_OP_NONE when there is no sibling).
 * child1TransitionMatrix depends on partialsType:
 *
 * - BEAGLE_PARTIALS_BOTTOM (also beagleUpdatePrePartials() and
 *   beagleUpdatePrePartialsByPartition(), which take no partialsType): the
 *   pre-order partial sits at the bottom of this node's branch, so
 *   child1TransitionMatrix is the transition matrix along *this node's own
 *   branch*. It is never BEAGLE_OP_NONE, also when the parent is the root.
 * - BEAGLE_PARTIALS_TOP: the pre-order partial sits at the top of this
 *   node's branch, so child1TransitionMatrix is the transition matrix along
 *   the *parent's own branch*. Pass BEAGLE_OP_NONE ONLY when child1Partials
 *   is the root prior buffer (the parent is the root and has no branch).
 *   For any deeper parent, BEAGLE_OP_NONE is a silent correctness bug: the
 *   parent's partial is not propagated through the parent's branch, giving a
 *   plausible-looking but wrong partial (no crash, no NaN) that corrupts any
 *   gradient computed from it.
 *
 * Example: for a rooted tree ((A,B):C, D) with root R, the pre-order
 * operations include, with BEAGLE_PARTIALS_BOTTOM:
 *   { C, ..., R, matrix(C), D, matrix(D) }   // this node's own branch, also below the root
 *   { A, ..., C, matrix(A), B, matrix(B) }
 *   { B, ..., C, matrix(B), A, matrix(A) }
 * and with BEAGLE_PARTIALS_TOP:
 *   { C, ..., R, BEAGLE_OP_NONE, D, matrix(D) }   // C's parent R IS the root
 *   { A, ..., C, matrix(C),      B, matrix(B) }   // A's parent C is NOT the root
 *   { B, ..., C, matrix(C),      A, matrix(A) }
 * (destinationPartials/destinationScaleWrite/destinationScaleRead omitted
 * above for brevity; "R" is the root prior buffer and C, A, B in the first
 * two slots are pre-order buffers, D, B, A in the fifth slot post-order
 * buffers.) See beagleUpdatePrePartials_v5() and, for a worked multi-level
 * example, `examples/hmctest/adjointtest4.cpp`.
 *
 * Degree-2 (single-child) nodes, e.g. at epoch transition times along a
 * branch: set child2Partials to BEAGLE_OP_NONE (child2TransitionMatrix is
 * then ignored). Post-order, the destination is the first child propagated
 * along its own branch alone. Pre-order, the node has no sibling: the
 * destination is the parent's pre-order partial propagated along
 * child1TransitionMatrix (BOTTOM: this node's own branch; TOP: the parent's
 * own branch, or copied unchanged when child1TransitionMatrix is
 * BEAGLE_OP_NONE because the parent is the root). Supported by the CPU
 * implementations (including the spectral representation) and by the GPU
 * spectral representation, with scaling as on the CPU: AUTO leaves a degree-2
 * node unscaled. As on the CPU, their products are clamped at zero. The
 * standard (not spectral) GPU implementations return
 * BEAGLE_ERROR_NO_IMPLEMENTATION without computing anything.
 */
typedef struct {
    int destinationPartials;    /**< index of destination, or parent, partials buffer  */
    int destinationScaleWrite;  /**< index of scaling buffer to write to (if set to BEAGLE_OP_NONE then calculation of new scalers is disabled)  */
    int destinationScaleRead;   /**< index of scaling buffer to read from (if set to BEAGLE_OP_NONE then use of existing scale factors is disabled)  */
    int child1Partials;         /**< index of first child partials buffer (post-order) or parent partials buffer (pre-order) */
    int child1TransitionMatrix; /**< index of transition matrix of first partials child buffer (post-order); pre-order: this node's own branch with BEAGLE_PARTIALS_BOTTOM (never BEAGLE_OP_NONE), the PARENT's own branch with BEAGLE_PARTIALS_TOP (BEAGLE_OP_NONE only if child1Partials is the root prior) — see struct-level doc */
    int child2Partials;         /**< index of second child partials buffer (post-order) or sibling partials buffer (pre-order) */
    int child2TransitionMatrix; /**< index of transition matrix of second partials child buffer (post-order) or of the sibling's own branch (pre-order) */
} BeagleOperation;

/**
 * @brief Calculate or queue for calculation partials using a list of operations
 *
 * This function either calculates or queues for calculation a list partials. Implementations
 * supporting ASYNCH may queue these calculations while other implementations perform these
 * operations immediately and in order.
 *
 * @param instance                  Instance number (input)
 * @param operations                BeagleOperation list specifying operations (input)
 * @param operationCount            Number of operations (input)
 * @param cumulativeScaleIndex      Index number of scaleBuffer to store accumulated factors (input)
 * @param partialsType              Type of partials calculation (input)
 *
 * @return error code
 */
BEAGLE_DLLEXPORT int beagleUpdatePartials_v5(const int instance,
                                             const BeagleOperation* operations,
                                             int operationCount,
                                             int cumulativeScaleIndex,
                                             BeaglePartialsType partialsType);

BEAGLE_DLLEXPORT int beagleUpdatePartials(const int instance,
                                          const BeagleOperation* operations,
                                          int operationCount,
                                          int cumulativeScaleIndex);
/**
 * @brief Calculate or queue for calculation pre-order partials using a list of operations
 *
 * This function either calculates or queues for calculation a list pre-order partials. Implementations
 * supporting ASYNCH may queue these calculations while other implementations perform these
 * operations immediately and in order.
 * ///TODO: consider > 3 degree nodes?
 *
 * IMPORTANT — see the BeagleOperation doc for the full field-reuse contract.
 * Each operation's child1TransitionMatrix depends on partialsType. With
 * BEAGLE_PARTIALS_BOTTOM (and with beagleUpdatePrePartials(), which takes no
 * partialsType) it is this node's own transition-matrix index, never
 * BEAGLE_OP_NONE. With BEAGLE_PARTIALS_TOP it is the parent node's own
 * transition-matrix index, and BEAGLE_OP_NONE ONLY when child1Partials is
 * the root prior buffer. Passing BEAGLE_OP_NONE for a non-root parent under
 * TOP silently skips propagating the parent's partial through its own branch
 * and produces an incorrect (but not obviously invalid) result with no error
 * return — this is not caught by the implementation.
 *
 * Scaling (instances with BEAGLE_FLAG_PREORDER_SCALE_READ): an operation divides its destination by the scale factors in
 * destinationScaleRead, unless that is BEAGLE_OP_NONE or (BEAGLE_PARTIALS_BOTTOM on the CPU) destinationScaleWrite is given;
 * otherwise destinationScaleWrite is ignored. Rescaled post-order partials need this, or the pre-order partials underflow far
 * from the root (first in single precision, where beagleCalculateEdgeDerivatives then returns 0): give each operation the
 * factors of its node's PARENT, written or read by the post-order operation whose destination is the parent (BEAGLE_OP_NONE
 * if that one had none). Then a branch's post-order and pre-order partials together carry the root's post-order scaling, and
 * beagleCalculateAdjointCrossProductDerivative takes no scale indices.
 *
 * @param instance                  Instance number (input)
 * @param operations                BeagleOperation list specifying operations (input)
 * @param operationCount            Number of operations (input)
 * @param cumulativeScaleIndex      Index number of scaleBuffer to store accumulated factors (input)
 * @param partialsType              Type of partials calculation (input)
 *
 * @return error code
 */
BEAGLE_DLLEXPORT int beagleUpdatePrePartials_v5(const int instance,
                                                const BeagleOperation* operations,
                                                int operationCount,
                                                int cumulativeScaleIndex,
                                                BeaglePartialsType partialsType);

BEAGLE_DLLEXPORT int beagleUpdatePrePartials(const int instance,
                                             const BeagleOperation* operations,
                                             int operationCount,
                                             int cumulativeScaleIndex);

/**
 * @brief A list of integer indices which specify a partial likelihoods operation for a partitioned analysis.
 */
typedef struct {
    int destinationPartials;    /**< index of destination, or parent, partials buffer  */
    int destinationScaleWrite;  /**< index of scaling buffer to write to (if set to BEAGLE_OP_NONE then calculation of new scalers is disabled)  */
    int destinationScaleRead;   /**< index of scaling buffer to read from (if set to BEAGLE_OP_NONE then use of existing scale factors is disabled)  */
    int child1Partials;         /**< index of first child partials buffer */
    int child1TransitionMatrix; /**< index of transition matrix of first partials child buffer  */
    int child2Partials;         /**< index of second child partials buffer */
    int child2TransitionMatrix; /**< index of transition matrix of second partials child buffer */
    int partition;              /**< index of partition */
    int cumulativeScaleIndex;   /**< index number of scaleBuffer to store accumulated factors */
} BeagleOperationByPartition;

/**
 * @brief Calculate or queue for calculation partials using a list of partition operations
 *
 * This function either calculates or queues for calculation a list partitioned partials. Implementations
 * supporting ASYNCH may queue these calculations while other implementations perform these
 * operations immediately and in order.
 *
 * @param instance                  Instance number (input)
 * @param operations                BeagleOperation list specifying operations (input)
 * @param operationCount            Number of operations (input)
 *
 * @return error code
 */
BEAGLE_DLLEXPORT int beagleUpdatePartialsByPartition(const int instance,
                                                     const BeagleOperationByPartition* operations,
                                                     int operationCount);

/**
 * @brief Calculate or queue for calculation pre-order partials using a list of partition operations
 *
 * This function either calculates or queues for calculation a list partitioned pre-order partials. Implementations
 * supporting ASYNCH may queue these calculations while other implementations perform these
 * operations immediately and in order.
 *
 * beagleUpdatePrePartialsByPartition(), without partialsType, computes BEAGLE_PARTIALS_BOTTOM.
 *
 * @param instance                 Instance number (input)
 * @param operations                BeagleOperation list specifying operations (input)
 * @param operationCount            Number of operations (input)
 * @param partialsType              Type of pre-order partial calculation (input)
 *
 * @return error code
 */
BEAGLE_DLLEXPORT int beagleUpdatePrePartialsByPartition_v5(const int instance,
                                                           const BeagleOperationByPartition* operations,
                                                           int operationCount,
                                                           BeaglePartialsType partialsType);

BEAGLE_DLLEXPORT int beagleUpdatePrePartialsByPartition(const int instance,
                                                        const BeagleOperationByPartition* operations,
                                                        int operationCount);

/**
 * @brief Block until all calculations that write to the specified partials have completed.
 *
 * This function is optional and only has to be called by clients that "recycle" partials.
 *
 * If used, this function must be called after a beagleUpdatePartials call and must refer to
 * indices of "destinationPartials" that were used in a previous beagleUpdatePartials
 * call.  The library will block until those partials have been calculated.
 *
 * @param instance                  Instance number (input)
 * @param destinationPartials       List of the indices of destinationPartials that must be
 *                                   calculated before the function returns
 * @param destinationPartialsCount  Number of destinationPartials (input)
 *
 * @return error code
 */
BEAGLE_DLLEXPORT int beagleWaitForPartials(const int instance,
                          const int* destinationPartials,
                          int destinationPartialsCount);

/**
 * @brief Accumulate scale factors
 *
 * This function adds (log) scale factors from a list of scaleBuffers to a cumulative scale
 * buffer. It is used to calculate the marginal scaling at a specific node for each site.
 *
 * @param instance                  Instance number (input)
 * @param scaleIndices              List of scaleBuffers to add (input)
 * @param count                     Number of scaleBuffers in list (input)
 * @param cumulativeScaleIndex      Index number of scaleBuffer to accumulate factors into (input)
 */
BEAGLE_DLLEXPORT int beagleAccumulateScaleFactors(int instance,
                                 const int* scaleIndices,
                                 int count,
                                 int cumulativeScaleIndex);

/**
 * @brief Accumulate scale factors by partition
 *
 * This function adds (log) scale factors from a list of scaleBuffers to a cumulative scale
 * buffer. It is used to calculate the marginal scaling at a specific node for each site.
 *
 * @param instance                  Instance number (input)
 * @param scaleIndices              List of scaleBuffers to add (input)
 * @param count                     Number of scaleBuffers in list (input)
 * @param cumulativeScaleIndex      Index number of scaleBuffer to accumulate factors into (input)
 * @param partitionIndex            Index of partition to accumulate into (input)
 */
BEAGLE_DLLEXPORT int beagleAccumulateScaleFactorsByPartition(int instance,
                                                             const int* scaleIndices,
                                                             int count,
                                                             int cumulativeScaleIndex,
                                                             int partitionIndex);

/**
 * @brief Remove scale factors
 *
 * This function removes (log) scale factors from a cumulative scale buffer. The
 * scale factors to be removed are indicated in a list of scaleBuffers.
 *
 * @param instance                  Instance number (input)
 * @param scaleIndices              List of scaleBuffers to remove (input)
 * @param count                     Number of scaleBuffers in list (input)
 * @param cumulativeScaleIndex      Index number of scaleBuffer containing accumulated factors (input)
 */
BEAGLE_DLLEXPORT int beagleRemoveScaleFactors(int instance,
                             const int* scaleIndices,
                             int count,
                             int cumulativeScaleIndex);


/**
 * @brief Remove scale factors by partition
 *
 * This function removes (log) scale factors from a cumulative scale buffer. The
 * scale factors to be removed are indicated in a list of scaleBuffers.
 *
 * @param instance                  Instance number (input)
 * @param scaleIndices              List of scaleBuffers to remove (input)
 * @param count                     Number of scaleBuffers in list (input)
 * @param cumulativeScaleIndex      Index number of scaleBuffer containing accumulated factors (input)
 * @param partitionIndex            Index of partition to remove from (input)
 *
 */
BEAGLE_DLLEXPORT int beagleRemoveScaleFactorsByPartition(int instance,
                                                         const int* scaleIndices,
                                                         int count,
                                                         int cumulativeScaleIndex,
                                                         int partitionIndex);


/**
 * @brief Reset scalefactors
 *
 * This function resets a cumulative scale buffer.
 *
 * @param instance                  Instance number (input)
 * @param cumulativeScaleIndex      Index number of cumulative scaleBuffer (input)
 */
BEAGLE_DLLEXPORT int beagleResetScaleFactors(int instance,
                            int cumulativeScaleIndex);

/**
 * @brief Reset scalefactors by partition
 *
 * This function resets a cumulative scale buffer.
 *
 * @param instance                  Instance number (input)
 * @param cumulativeScaleIndex      Index number of cumulative scaleBuffer (input)
 * @param partitionIndex            Index of partition to reset (input)
 *
 */
BEAGLE_DLLEXPORT int beagleResetScaleFactorsByPartition(int instance,
                                                        int cumulativeScaleIndex,
                                                        int partitionIndex);


/**
 * @brief Copy scale factors
 *
 * This function copies scale factors from one buffer to another.
 *
 * @param instance                  Instance number (input)
 * @param destScalingIndex          Destination scaleBuffer (input)
 * @param srcScalingIndex           Source scaleBuffer (input)
 */
BEAGLE_DLLEXPORT int beagleCopyScaleFactors(int instance,
                                            int destScalingIndex,
                                            int srcScalingIndex);

/**
 * @brief Get scale factors
 *
 * This function retrieves a buffer of scale factors.
 *
 * @param instance                  Instance number (input)
 * @param srcScalingIndex           Source scaleBuffer (input)
 * @param outScaleFactors           Pointer to which to receive scaleFactors (output)
 */
BEAGLE_DLLEXPORT int beagleGetScaleFactors(int instance,
                                           int srcScalingIndex,
                                           double* outScaleFactors);

/**
 * @brief Calculate site log likelihoods at a root node
 *
 * This function integrates a list of partials at a node with respect to a set of partials-weights
 * and state frequencies to return the log likelihood sum
 *
 * @param instance                 Instance number (input)
 * @param bufferIndices            List of partialsBuffer indices to integrate (input)
 * @param categoryWeightsIndices   List of weights to apply to each partialsBuffer (input). There
 *                                  should be one categoryCount sized set for each of
 *                                  parentBufferIndices
 * @param stateFrequenciesIndices  List of state frequencies for each partialsBuffer (input). There
 *                                  should be one set for each of parentBufferIndices
 * @param cumulativeScaleIndices   List of scaleBuffers containing accumulated factors to apply to
 *                                  each partialsBuffer (input). There should be one index for each
 *                                  of parentBufferIndices
 * @param count                    Number of partialsBuffer to integrate (input)
 * @param outSumLogLikelihood      Pointer to destination for resulting log likelihood (output)
 *
 * @return error code
 */
// TODO: only need one state frequency index
BEAGLE_DLLEXPORT int beagleCalculateRootLogLikelihoods(int instance,
                                      const int* bufferIndices,
                                      const int* categoryWeightsIndices,
                                      const int* stateFrequenciesIndices,
                                      const int* cumulativeScaleIndices,
                                      int count,
                                      double* outSumLogLikelihood);

/**
 * @brief Calculate site log likelihoods at a root node with per partition buffers
 *
 * This function integrates lists of partials at a node with respect to a set of partials-weights
 * and state frequencies to return the log likelihood sums
 *
 * @param instance                 Instance number (input)
 * @param bufferIndices            List of partialsBuffer indices to integrate (input)
 * @param categoryWeightsIndices   List of weights to apply to each partialsBuffer (input). There
 *                                  should be one categoryCount sized set for each of
 *                                  bufferIndices
 * @param stateFrequenciesIndices  List of state frequencies for each partialsBuffer (input). There
 *                                  should be one set for each of bufferIndices
 * @param cumulativeScaleIndices   List of scaleBuffers containing accumulated factors to apply to
 *                                  each partialsBuffer (input). There should be one index for each
 *                                  of bufferIndices
 * @param partitionIndices         List of partition indices indicating which sites in each
 *                                  partialsBuffer should be used (input). There should be one
 *                                  index for each of bufferIndices
 * @param partitionCount           Number of distinct partitionIndices (input)
 * @param count                    Number of sets of partitions to integrate across (input)
 * @param outSumLogLikelihoodByPartition      Pointer to destination for resulting log likelihoods for each partition (output)
 * @param outSumLogLikelihood      Pointer to destination for resulting log likelihood (output)
 *
 * @return error code
 */
BEAGLE_DLLEXPORT int beagleCalculateRootLogLikelihoodsByPartition(int instance,
                                                                  const int* bufferIndices,
                                                                  const int* categoryWeightsIndices,
                                                                  const int* stateFrequenciesIndices,
                                                                  const int* cumulativeScaleIndices,
                                                                  const int* partitionIndices,
                                                                  int partitionCount,
                                                                  int count,
                                                                  double* outSumLogLikelihoodByPartition,
                                                                  double* outSumLogLikelihood);

/**
 * @brief Calculate site log likelihoods and derivatives along all edges
 *
 * This function integrates a list of partials at a parent and child node with respect
 * to a set of partials-weights and state frequencies to return the log likelihood
 * and first and second derivative sums
 *
 * @param instance                  Instance number (input)
 * @param postBufferIndices               List of indices of post-order partialsBuffers (input)
 * @param preBufferIndices                List of indices of pre-order partialsBuffers (input)
 * @param rootBufferIndices               List of indices of root post-order partialsBuffers (input)
 * @param insMatrixIndices                List indices of instantaneous transition matrices (input)
 * @param firstDerivativeIndices          List indices of first derivative matrices (input)
 * @param secondDerivativeIndices         List indices of second derivative matrices (input, turned off by NULL input)
 * @param categoryWeightsIndices          List of weights to apply to each partialsBuffer (input)
 * @param stateFrequenciesIndices         List of state frequencies for each partialsBuffer (input). There
 *                                         should be one set for each of parentBufferIndices
 * @param cumulativeScaleIndices          List of scaleBuffers containing accumulated factors to apply to
 *                                         each partialsBuffer (input). There should be one index for each
 *                                         of parentBufferIndices
 * @param count                           Number of partialsBuffers (input)
 * @param outFirstDerivative              Pointer to destination for resulting first derivative (output)
 * @param outDiagonalSecondDerivative     Pointer to destination for resulting first derivative (output)
 *
 * @return error code
 */
BEAGLE_DLLEXPORT int beagleCalculateEdgeDerivative(int instance,
                                                   const int *postBufferIndices,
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

BEAGLE_DLLEXPORT int beagleCalculateEdgeDerivatives(int instance,
                                                    const int *postBufferIndices,
                                                    const int *preBufferIndices,
                                                    const int *derivativeMatrixIndices,
                                                    const int *categoryWeightsIndices,
                                                    int count,
                                                    double *outDerivatives,
                                                    double *outSumDerivatives,
                                                    double *outSumSquaredDerivatives);

BEAGLE_DLLEXPORT int beagleCalculateCrossProductDerivative(int instance,
                                                  const int *postBufferIndices,
                                                  const int *preBufferIndices,
                                                  const int *categoryRateIndices,
                                                  const int *categoryWeightsIndices,
                                                  const double *edgeLengths,
                                                  int count,
                                                  double *outSumDerivatives,
                                                  double *outSumSquaredDerivatives);

typedef struct {
    int postOrderPartials;
    int preOrderPartials;
    int branchTransitionMatrix;
    int resultSegment;
} BeagleBranchOperation;

/**
 * @brief Calculate the adjoint cross-product derivative, correcting for rescaling
 *
 * postScaleIndices/preScaleIndices/cumulativeScaleIndex let a caller that
 * rescaled post-order and/or pre-order partials (destinationScaleWrite on
 * beagleUpdatePartials_v5/beagleUpdatePrePartials_v5) get a correct gradient
 * back instead of one silently corrupted by each branch's own rescaling.
 * Omitting them (BEAGLE_OP_NONE / NULL) is only valid when NONE of the
 * partials referenced by postBufferIndices/preBufferIndices were themselves
 * independently rescaled, or when every pre-order operation read its
 * parent's scale factors (destinationScaleRead, see
 * beagleUpdatePrePartials_v5; BEAGLE_FLAG_PREORDER_SCALE_READ).
 *
 * postScaleIndices/preScaleIndices/cumulativeScaleIndex are ALL cumulative
 * (always-LOG) scale buffers — the same kind built by
 * beagleAccumulateScaleFactors, NOT a plain individual destinationScaleWrite
 * buffer (whose RAW/LOG format instead follows BEAGLE_FLAG_SCALERS_LOG/RAW).
 * A node's own post-order buffer generally carries more scaling than just
 * its own scale-write: it inherits every rescaled descendant's scale factor
 * too (e.g. a node whose child was itself rescaled), so postScaleIndices[i]
 * must be built the same way as preScaleIndices[i] — one
 * beagleAccumulateScaleFactors call over every rescaled node at-or-below the
 * relevant point in the tree — never passed as a single individual buffer
 * index, and never built by chaining accumulate calls where one call's
 * output buffer is fed back in as a later call's input (accumulate always
 * re-applies log() to its inputs, so an already-cumulative input would be
 * silently corrupted; use beagleCopyScaleFactors to reuse an existing
 * cumulative buffer's value instead, never as an accumulate input).
 *
 * For branch i (0-indexed into the count-length arrays):
 *   postScaleIndices[i]: cumulative scale buffer for THIS BRANCH'S OWN
 *     post-order node — the sum of its own scale-write (if rescaled) and
 *     every rescaled descendant's, or BEAGLE_OP_NONE if nothing under it
 *     (including itself) was ever independently rescaled (e.g. a tip whose
 *     whole subtree, i.e. itself, is unscaled).
 *   preScaleIndices[i]: cumulative scale buffer for the rescaling already
 *     baked into this branch's pre-order partial by the post-order scale
 *     factors of every sibling subtree incorporated while constructing it —
 *     pre-order partials are not independently rescaled themselves, but
 *     inherit scaling from the (rescaled) post-order partials they are built
 *     from. BEAGLE_OP_NONE if the pre-order partial carries no such scaling
 *     (e.g. the root's own two children).
 * cumulativeScaleIndex: the single cumulative scale buffer already used to
 *   correct beagleCalculateRootLogLikelihoods for rootPostOrderIndex.
 *   BEAGLE_OP_NONE if rootPostOrderIndex was never rescaled.
 *
 * See TODO.md ("Adjoint cross-product gradient ignores rescaling") for the
 * derivation and a worked example.
 */
BEAGLE_DLLEXPORT int beagleCalculateAdjointCrossProductDerivative(int instance,
                                                  const int *postBufferIndices,
                                                  const int *preBufferIndices,
                                                  const int *eigenIndices,
                                                  const int *categoryRateIndices,
                                                  const int *categoryWeightsIndices,
                                                  const int rootPostOrderIndex,
                                                  const int stateFrequenciesIndex,
                                                  int count,
                                                  double *outSumDerivatives,
                                                  double *outSumSquaredDerivatives,
#ifdef __cplusplus
                                                  const int *postScaleIndices = 0,
                                                  const int *preScaleIndices = 0,
                                                  const int cumulativeScaleIndex = BEAGLE_OP_NONE);
#else
                                                  const int *postScaleIndices,
                                                  const int *preScaleIndices,
                                                  const int cumulativeScaleIndex);
#endif

BEAGLE_DLLEXPORT int beagleCalculateAdjointDerivative(
        const int instance,
        const BeagleBranchOperation *operations,
        const int categoryRateIndex,
        const int categoryWeightsIndex,
        const int rootPostOrderIndex,
        const int stateFrequenciesIndex,
        const int operationCount,
        double *outSumDerivatives,
        double *outSumSquaredDerivatives);

/**
 * @brief Calculate the Hessian (and gradient) of the log likelihood with respect to every branch
 *
 * Computes H[i][j] = d^2 log L / (d tau_i d tau_j) for all branches of one rooted tree, and optionally the gradient,
 * where for every rate category c P_b^(c) = exp(tau_b A_b^(c)) and derivativeMatrixIndices[b] holds A_b^(c) (for
 * branch lengths r_c Q; category rates are not applied separately), as written by beagleSetDifferentialMatrix.
 *
 * Requires: current post-order partials of every node (any scaling mode); BEAGLE_PARTIALS_BOTTOM pre-order partials
 * of every non-root node computed with preOrderOperations (pre-order rescaling allowed, and needed on deep trees);
 * the root prior in the parent buffer of the root's children; category weights at categoryWeightsIndices[0];
 * pattern weights set. preOrderOperations must be the complete BOTTOM list: one operation per non-root node, in any
 * order, naming the transition matrices that produced both the post-order and the pre-order partials. Scale buffers
 * and the operations' scale fields are not read: each node's rescaling is recovered from the stored partials. TOP
 * operation lists are rejected. Degree-2 nodes (child2Partials = BEAGLE_OP_NONE) are allowed. If a degree-2 node's
 * two segments share A, or the model is reversible with stationary root frequencies, H is singular. Synchronous;
 * must not run concurrently with another call on the same instance. Dense CPU implementations compute it. With CPU
 * threads (BEAGLE_FLAG_THREADING_CPP and beagleSetCPUThreadCount, at any pattern count) the patterns, and the
 * descendant branches of each node when there are threads left, are split over that many threads.
 *
 * GPU: dense double-precision instances on CUDA, OpenCL and TinyGPU GPUs compute it, with the same codes as the CPU
 * and results bitwise reproducible on a given device; on OpenCL the first call builds the Hessian's kernels. They
 * refuse first, before any argument check, with BEAGLE_ERROR_NO_IMPLEMENTATION in single precision, on OpenCL CPU
 * devices, on spectral instances, and when the device cannot build or run the kernels; degree-2 nodes (the root
 * included) give BEAGLE_ERROR_NO_IMPLEMENTATION after the topology checks, and more than 46,340 branches, or scratch
 * the device cannot allocate, give BEAGLE_ERROR_OUT_OF_MEMORY. A device error during the call returns
 * BEAGLE_ERROR_OUT_OF_MEMORY or BEAGLE_ERROR_GENERAL on OpenCL and TinyGPU; on CUDA it exits, as in other calls. The GPU rescales pre-order partials only through
 * destinationScaleRead (BEAGLE_FLAG_PREORDER_SCALE_READ, above); without it a deep tree's pre-order partials
 * underflow and the call returns BEAGLE_ERROR_FLOATING_POINT. Differences from the CPU: internal buffers and matrices
 * always count as set; categoryWeightsIndices[0] must have been written by beagleSetCategoryWeights. Under
 * BEAGLE_FLAG_PREORDER_TRANSPOSE_MANUAL (the GPU default) with more than 4 padded states, each pre-order operation
 * names the transposed copy of its own branch's matrix (as for beagleUpdatePrePartials), so the branch's
 * untransposed P is taken from its sibling's child2TransitionMatrix and only the sibling's post buffer is checked.
 *
 * @param instance                 Instance number (input)
 * @param postBufferIndices        Post-order partials or compact tip-state buffer of each branch's child node (input)
 * @param preBufferIndices         BOTTOM pre-order partials buffer of each branch's child node (input)
 * @param derivativeMatrixIndices  Differential matrix A_b of each branch (input)
 * @param categoryWeightsIndices   Category weights (input; only [0] is used)
 * @param count                    Number of branches = number of non-root nodes (input)
 * @param preOrderOperations       The BOTTOM pre-order operations (input, operationCount)
 * @param operationCount           Number of valid operations; must equal count (input)
 * @param outSumDerivatives        Gradient d log L / d tau_b, count values in branch order (output, may be NULL)
 * @param outHessian               count*count values, row-major, symmetric, in branch (input-array) order (output)
 *
 * @return BEAGLE_SUCCESS
 *         BEAGLE_ERROR_GENERAL               NULL argument, or inconsistent inputs (post-order partials not built
 *                                            from the named matrices)
 *         BEAGLE_ERROR_OUT_OF_RANGE          count, operationCount, an index, a buffer that is not set, or operations
 *                                            that do not form one rooted tree
 *         BEAGLE_ERROR_NO_IMPLEMENTATION     spectral instances; GPU instances (see above)
 *         BEAGLE_ERROR_OUT_OF_MEMORY
 *         BEAGLE_ERROR_FLOATING_POINT        a local likelihood underflowed or an output is not finite (outputs written)
 *         Outputs are written only on BEAGLE_SUCCESS or BEAGLE_ERROR_FLOATING_POINT. Exception: an OpenCL or TinyGPU
 *         device error while H is copied out may leave outHessian partly written (the call then returns
 *         BEAGLE_ERROR_OUT_OF_MEMORY or BEAGLE_ERROR_GENERAL).
 */
BEAGLE_DLLEXPORT int beagleCalculateEdgeHessian(int instance,
                                                const int* postBufferIndices,
                                                const int* preBufferIndices,
                                                const int* derivativeMatrixIndices,
                                                const int* categoryWeightsIndices,
                                                int count,
                                                const BeagleOperation* preOrderOperations,
                                                int operationCount,
                                                double* outSumDerivatives,
                                                double* outHessian);

/**
 * @brief Calculate site log likelihoods and derivatives along an edge
 *
 * This function integrates a list of partials at a parent and child node with respect
 * to a set of partials-weights and state frequencies to return the log likelihood
 * and first and second derivative sums
 *
 * @param instance                  Instance number (input)
 * @param parentBufferIndices       List of indices of parent partialsBuffers (input)
 * @param childBufferIndices        List of indices of child partialsBuffers (input)
 * @param probabilityIndices        List indices of transition probability matrices for this edge
 *                                   (input)
 * @param firstDerivativeIndices    List indices of first derivative matrices (input)
 * @param secondDerivativeIndices   List indices of second derivative matrices (input)
 * @param categoryWeightsIndices    List of weights to apply to each partialsBuffer (input)
 * @param stateFrequenciesIndices   List of state frequencies for each partialsBuffer (input). There
 *                                   should be one set for each of parentBufferIndices
 * @param cumulativeScaleIndices    List of scaleBuffers containing accumulated factors to apply to
 *                                   each partialsBuffer (input). There should be one index for each
 *                                   of parentBufferIndices
 * @param count                     Number of partialsBuffers (input)
 * @param outSumLogLikelihood       Pointer to destination for resulting log likelihood (output)
 * @param outSumFirstDerivative     Pointer to destination for resulting first derivative (output)
 * @param outSumSecondDerivative    Pointer to destination for resulting second derivative (output)
 *
 * @return error code
 */
BEAGLE_DLLEXPORT int beagleCalculateEdgeLogLikelihoods(int instance,
                                      const int* parentBufferIndices,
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

/**
 * @brief Calculate multiple site log likelihoods and derivatives along an edge with
 *         per partition buffers
 *
 * This function integrates lists of partials at a parent and child node with respect
 * to a set of partials-weights and state frequencies to return the log likelihood
 * and first and second derivative sums
 *
 * @param instance                  Instance number (input)
 * @param parentBufferIndices       List of indices of parent partialsBuffers (input)
 * @param childBufferIndices        List of indices of child partialsBuffers (input)
 * @param probabilityIndices        List indices of transition probability matrices for this edge
 *                                   (input)
 * @param firstDerivativeIndices    List indices of first derivative matrices (input)
 * @param secondDerivativeIndices   List indices of second derivative matrices (input)
 * @param categoryWeightsIndices    List of weights to apply to each partialsBuffer (input)
 * @param stateFrequenciesIndices   List of state frequencies for each partialsBuffer (input). There
 *                                   should be one set for each of parentBufferIndices
 * @param cumulativeScaleIndices    List of scaleBuffers containing accumulated factors to apply to
 *                                   each partialsBuffer (input). There should be one index for each
 *                                   of parentBufferIndices
 * @param partitionIndices          List of partition indices indicating which sites in each
 *                                   partialsBuffer should be used (input). There should be one
 *                                   index for each of parentBufferIndices
 * @param partitionCount            Number of distinct partitionIndices (input)
 * @param count                     Number of sets of partitions to integrate across (input)
 * @param outSumLogLikelihoodByPartition      Pointer to destination for resulting log likelihoods for each partition (output)
 * @param outSumLogLikelihood       Pointer to destination for resulting log likelihood (output)
 * @param outSumFirstDerivativeByPartition     Pointer to destination for resulting first derivative for each partition (output)
 * @param outSumFirstDerivative     Pointer to destination for resulting first derivative (output)
 * @param outSumSecondDerivativeByPartition    Pointer to destination for resulting second derivative for each partition (output)
 * @param outSumSecondDerivative    Pointer to destination for resulting second derivative (output)
 *
 * @return error code
 */
BEAGLE_DLLEXPORT int beagleCalculateEdgeLogLikelihoodsByPartition(
                                                    int instance,
                                                    const int* parentBufferIndices,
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


/**
 * @brief Returns log likelihood sum and subsequent to an asynchronous integration call.
 *
 * This function is optional and only has to be called by clients that use the non-blocking
 * asynchronous computation mode (BEAGLE_FLAG_COMPUTATION_ASYNCH).
 *
 * If used, this function must be called after a beagleCalculateRootLogLikelihoods or
 * beagleCalculateEdgeLogLikelihoods call. The library will block until the likelihood
 * has been calculated.
 *
 * @param instance                  Instance number (input)
 * @param outSumLogLikelihood       Pointer to destination for resulting log likelihood (output)
 *
 * @return error code
 */
BEAGLE_DLLEXPORT int beagleGetLogLikelihood(int instance,
                                             double* outSumLogLikelihood);

/**
 * @brief Returns derivative sums subsequent to an asynchronous integration call.
 *
 * This function is optional and only has to be called by clients that use the non-blocking
 * asynchronous computation mode (BEAGLE_FLAG_COMPUTATION_ASYNCH).
 *
 * If used, this function must be called after a beagleCalculateEdgeLogLikelihoods call.
 * The library will block until the derivatiives have been calculated.
 *
 * @param instance                  Instance number (input)
 * @param outSumFirstDerivative     Pointer to destination for resulting first derivative (output)
 * @param outSumSecondDerivative    Pointer to destination for resulting second derivative (output)
 *
 * @return error code
 */
BEAGLE_DLLEXPORT int beagleGetDerivatives(int instance,
                                          double* outSumFirstDerivative,
                                          double* outSumSecondDerivative);

/**
 * @brief Get site log likelihoods for last beagleCalculateRootLogLikelihoods or
 *         beagleCalculateEdgeLogLikelihoods call
 *
 * This function returns the log likelihoods for each site
 *
 * @param instance               Instance number (input)
 * @param outLogLikelihoods      Pointer to destination for resulting log likelihoods (output)
 *
 * @return error code
 */
BEAGLE_DLLEXPORT int beagleGetSiteLogLikelihoods(int instance,
                                       double* outLogLikelihoods);

/**
 * @brief Get site derivatives for last beagleCalculateEdgeLogLikelihoods call
 *
 * This function returns the derivatives for each site
 *
 * @param instance               Instance number (input)
 * @param outFirstDerivatives    Pointer to destination for resulting first derivatives (output)
 * @param outSecondDerivatives   Pointer to destination for resulting second derivatives (output)
 *
 * @return error code
 */
BEAGLE_DLLEXPORT int beagleGetSiteDerivatives(int instance,
                                    double* outFirstDerivatives,
                                    double* outSecondDerivatives);
                                    
// START OF BASTA                                    
                                    
typedef struct {
    int destinationPartials;    /**< index of destination, or parent, partials buffer  */
    int child1Partials;         /**< index of first child partials buffer */
    int child1TransitionMatrix; /**< index of transition matrix of first partials child buffer  */
    int child2Partials;         /**< index of second child partials buffer */
    int child2TransitionMatrix; /**< index of transition matrix of second partials child buffer */
    int accumulation1Partials;
    int accumulation2Partials2;
    int intervalNumber;
} BastaOperation;                                    

/**
 * @brief A BASTA operation for the _v5 functions: BastaOperation plus a population-size offset
 *
 * populationSizeOffset (p) is an element offset into the current population-size buffer (see
 * beagleSetBastaPopulationSizes): sizes[p + k] is deme k's population size at the operation's coalescent event, and
 * integrals[p + k] is the integral of 1 / N_k(t) over the interval, with the interval length included. Every
 * operation with the same intervalNumber must carry the same offset, with 0 <= p and p + stateCount <=
 * requiredStorageSize.
 */
typedef struct {
    int destinationPartials;    /**< index of destination, or parent, partials buffer  */
    int child1Partials;         /**< index of first child partials buffer */
    int child1TransitionMatrix; /**< index of transition matrix of first partials child buffer  */
    int child2Partials;         /**< index of second child partials buffer */
    int child2TransitionMatrix; /**< index of transition matrix of second partials child buffer */
    int accumulation1Partials;
    int accumulation2Partials2;
    int intervalNumber;
    int populationSizeOffset;   /**< offset of the operation's sizes and integrals in the population-size buffer */
} BastaOperation_v5;
                                                                
BEAGLE_DLLEXPORT int beagleUpdateBastaPartials(const int instance,
                                               const BastaOperation* operations,
                                               int operationCount,
                                               const int* intervalStarts,
                                               int intervalCount,
                                               int populationSizeIndex,
                                               int coalescentIndex);

BEAGLE_DLLEXPORT int beagleUpdateBastaPartialsGrad(const int instance,
                                               const BastaOperation* operations,
                                               int operationCount,
                                               const int* intervalStarts,
                                               int intervalCount,
                                               int populationSizeIndex,
                                               int coalescentIndex);

BEAGLE_DLLEXPORT int beagleAccumulateBastaPartials(const int instance,
                                                   const BastaOperation* operations,
                                                   int operationCount,
                                                   const int* intervalStarts,
                                                   int intervalCount,
                                                   const double* intervalLengths,
                                                   const int populationSizesIndex,
                                                   int coalescentIndex,
                                                   double* out);

BEAGLE_DLLEXPORT int beagleAccumulateBastaPartialsGrad(const int instance,
                                                   const BastaOperation* operations,
                                                   int operationCount,
                                                   const int* intervalStarts,
                                                   int intervalCount,
                                                   const double* intervalLengths,
                                                   const int populationSizesIndex,
                                                   int coalescentIndex,
                                                   int eigenIndex,
                                                   int partialAdjointBufferBase,
                                                   int matrixAdjointBufferBase,
                                                   double* popSizeGradOut,
                                                   double* out);

BEAGLE_DLLEXPORT int beagleUploadBastaSlabMetadata(const int instance,
                                                   const int* packed,
                                                   int packedLen);

BEAGLE_DLLEXPORT int beagleGetBastaSlabConstants(const int instance,
                                                 int* opsPerBlock,
                                                 int* indexOffsetPat);

BEAGLE_DLLEXPORT int beagleAllocateBastaGradBuffers(const int instance,
                                                    const int partialsCount);

BEAGLE_DLLEXPORT int beagleAllocateBastaBuffers(const int instance,
                                                const int bufferCount,
                                                const int bufferLength,
                                                const int partialsCount,
                                                const int initial,
                                                const int numThreads);

BEAGLE_DLLEXPORT int beagleGetBastaBuffer(const int instance,
                                          const int bufferIndex,
                                          double* out);


BEAGLE_DLLEXPORT int beagleAccumulateEigenBasisGradient(const int instance,
                                                         int eigenIndex,
                                                         int matrixAdjointBufferBase,
                                                         const double* branchLengths,
                                                         const int matrixCount,
                                                         const int hasComplexEigenvalues,
                                                         double* outRateGradient);

/*
 * BASTA population-size buffers (from basta_development)
 *
 * Each instance has two population-size buffers, 0 and 1, and a current buffer, which is 0 when the instance is
 * created. A buffer holds 2 * requiredStorageSize values (R = requiredStorageSize): the sizes, sizes[0..R-1],
 * followed by the integrals, integrals[0..R-1]. The values are converted to the instance's precision when they are
 * set. The 8-integer BASTA functions above never read these buffers: they take population sizes from
 * beagleSetStateFrequencies(populationSizesIndex), as before.
 */

/**
 * @brief Copy population sizes and integrals into the current population-size buffer
 *
 * Copies 2 * requiredStorageSize values into the current buffer, which stays current.
 *
 * @param instance                  Instance number (input)
 * @param combinedSizesIntegrals    sizes[0..R-1] followed by integrals[0..R-1] (input)
 * @param requiredStorageSize       R, greater than 0 (input)
 *
 * @return BEAGLE_SUCCESS, BEAGLE_ERROR_GENERAL if combinedSizesIntegrals is NULL, or BEAGLE_ERROR_OUT_OF_RANGE if
 * requiredStorageSize is not positive
 */
BEAGLE_DLLEXPORT int beagleSetBastaPopulationSizes(const int instance,
                                                    const double* combinedSizesIntegrals,
                                                    const int requiredStorageSize);

/**
 * @brief Copy population sizes and integrals into a population-size buffer and make it current
 *
 * Copies 2 * requiredStorageSize values into buffer bufferIndex (0 or 1) and makes that buffer current: the
 * proposal step of an MCMC store and restore.
 *
 * @param instance                  Instance number (input)
 * @param combinedSizesIntegrals    sizes[0..R-1] followed by integrals[0..R-1] (input)
 * @param requiredStorageSize       R, greater than 0 (input)
 * @param bufferIndex               0 or 1 (input)
 *
 * @return BEAGLE_SUCCESS, BEAGLE_ERROR_GENERAL if combinedSizesIntegrals is NULL, or BEAGLE_ERROR_OUT_OF_RANGE if
 * bufferIndex is not 0 or 1 or requiredStorageSize is not positive
 */
BEAGLE_DLLEXPORT int beagleSetBastaPopulationSizesBuffer(const int instance,
                                                          const double* combinedSizesIntegrals,
                                                          const int requiredStorageSize,
                                                          const int bufferIndex);

/**
 * @brief Make a population-size buffer current without copying anything
 *
 * The restore step of an MCMC store and restore. Calls that read population-size buffers use the buffer that is
 * current when they are called.
 *
 * @param instance      Instance number (input)
 * @param bufferIndex   0 or 1 (input)
 *
 * @return BEAGLE_SUCCESS, or BEAGLE_ERROR_OUT_OF_RANGE if bufferIndex is not 0 or 1
 */
BEAGLE_DLLEXPORT int beagleSetCurrentPopulationSizeBuffer(const int instance,
                                                           const int bufferIndex);

/*
 * BASTA _v5 functions: 9-integer operations (BastaOperation_v5, BEAGLE_BASTA_OP_COUNT_V5) whose population sizes come
 * from the current population-size buffer
 *
 * They do what the functions of the same name without _v5 do, with these differences:
 * - At a coalescent event the partials are divided by sizes[p + k], where p is the operation's populationSizeOffset.
 * - Interval j adds -sum_k (e^2 - f + g^2 - h)_k * integrals[p_j + k] / 4 + log(prob_j) to the log likelihood,
 *   with p_j taken from the interval's first operation: the integrals already include the interval length.
 * - populationSizesIndex is ignored, and so are intervalLengths, which may be NULL; accumulateBastaPartialsGrad_v5
 *   also ignores eigenIndex, partialAdjointBufferBase and matrixAdjointBufferBase.
 * - Every call is checked before anything changes. BEAGLE_ERROR_OUT_OF_RANGE: an operation with intervalNumber
 *   outside [0, bufferLength of beagleAllocateBastaBuffers), a negative offset, an offset with p + stateCount >
 *   requiredStorageSize of the current buffer, two operations with the same intervalNumber and different offsets,
 *   intervalStarts that do not index the operations, or, on the CPU, a coalescentIndex outside [0, bufferCount of
 *   beagleAllocateBastaBuffers). BEAGLE_ERROR_GENERAL: BASTA buffers not allocated, or no population sizes set in
 *   the current buffer. BEAGLE_ERROR_NO_IMPLEMENTATION: an instance in adjoint mode (beagleAllocateBastaGradBuffers
 *   with a negative count), on a GPU an instance after beagleUploadBastaSlabMetadata, and the cases below. A rejected
 *   call changes nothing.
 * - Supported: on the CPU, the forward pass, the log likelihood and the legacy (forward-mode) gradient with respect
 *   to the rate matrix; on a GPU, the forward pass and the log likelihood, which rely on the operations of each
 *   interval carrying distinct intervalNumbers below intervalCount, as the 8-integer GPU functions do. Gradients on
 *   a GPU, the adjoint gradient and a population-size gradient (popSizeGradOut != NULL) return
 *   BEAGLE_ERROR_NO_IMPLEMENTATION.
 */

/**
 * @brief beagleUpdateBastaPartials with 9-integer operations
 *
 * Each coalescent operation divides by sizes[populationSizeOffset + k] of the current population-size buffer.
 * populationSizeIndex is ignored; coalescentIndex selects the coalescent buffer on the CPU and is ignored on a GPU,
 * as in beagleUpdateBastaPartials.
 *
 * @return BEAGLE_SUCCESS or an error code (see above)
 */
BEAGLE_DLLEXPORT int beagleUpdateBastaPartials_v5(const int instance,
                                                  const BastaOperation_v5* operations,
                                                  int operationCount,
                                                  const int* intervalStarts,
                                                  int intervalCount,
                                                  int populationSizeIndex,
                                                  int coalescentIndex);

/**
 * @brief beagleUpdateBastaPartialsGrad (legacy gradient) with 9-integer operations
 *
 * CPU only: it needs beagleAllocateBastaGradBuffers with a positive count (else BEAGLE_ERROR_GENERAL), and returns
 * BEAGLE_ERROR_NO_IMPLEMENTATION on a GPU and in adjoint mode. populationSizeIndex is ignored.
 *
 * @return BEAGLE_SUCCESS or an error code (see above)
 */
BEAGLE_DLLEXPORT int beagleUpdateBastaPartialsGrad_v5(const int instance,
                                                      const BastaOperation_v5* operations,
                                                      int operationCount,
                                                      const int* intervalStarts,
                                                      int intervalCount,
                                                      int populationSizeIndex,
                                                      int coalescentIndex);

/**
 * @brief beagleAccumulateBastaPartials with 9-integer operations
 *
 * out[0] = sum_j [ -sum_k (e^2 - f + g^2 - h)_k * integrals[p_j + k] / 4 + log(prob_j) ], with p_j the offset of
 * interval j's first operation. intervalLengths (which may be NULL) and populationSizesIndex are ignored.
 *
 * @return BEAGLE_SUCCESS or an error code (see above)
 */
BEAGLE_DLLEXPORT int beagleAccumulateBastaPartials_v5(const int instance,
                                                      const BastaOperation_v5* operations,
                                                      int operationCount,
                                                      const int* intervalStarts,
                                                      int intervalCount,
                                                      const double* intervalLengths,
                                                      const int populationSizesIndex,
                                                      int coalescentIndex,
                                                      double* out);

/**
 * @brief beagleAccumulateBastaPartialsGrad with 9-integer operations
 *
 * The parameters of beagleAccumulateBastaPartialsGrad. Only its legacy path is implemented: on the CPU, after
 * beagleUpdateBastaPartialsGrad_v5 and beagleAccumulateBastaPartials_v5 on the same operations, out receives the
 * stateCount x stateCount gradient with respect to the rate matrix (out[a * stateCount + b]), with the integrals of
 * the current population-size buffer. eigenIndex, partialAdjointBufferBase, matrixAdjointBufferBase, intervalLengths
 * and populationSizesIndex are ignored. popSizeGradOut must be NULL (else BEAGLE_ERROR_NO_IMPLEMENTATION); it needs
 * beagleAllocateBastaGradBuffers with a positive count (else BEAGLE_ERROR_GENERAL); BEAGLE_ERROR_NO_IMPLEMENTATION on
 * a GPU and in adjoint mode.
 *
 * @return BEAGLE_SUCCESS or an error code (see above)
 */
BEAGLE_DLLEXPORT int beagleAccumulateBastaPartialsGrad_v5(const int instance,
                                                          const BastaOperation_v5* operations,
                                                          int operationCount,
                                                          const int* intervalStarts,
                                                          int intervalCount,
                                                          const double* intervalLengths,
                                                          const int populationSizesIndex,
                                                          int coalescentIndex,
                                                          int eigenIndex,
                                                          int partialAdjointBufferBase,
                                                          int matrixAdjointBufferBase,
                                                          double* popSizeGradOut,
                                                          double* out);

// END OF BASTA

enum BeagleMtbdOpCodes {
    BEAGLE_MTBD_OP_AGE_COUNT          = 3,
    BEAGLE_MTBD_TREE_AGE_COUNT        = 2,
    BEAGLE_MTBD_TABLE_PLAN_COUNT      = 7,
    BEAGLE_MTBD_RATE_BUFFERS_COUNT    = 5,
    BEAGLE_MTBD_EXTINCTION_GRID_COUNT = 5
};

enum BeagleMtbdNodeKind {
    BEAGLE_MTBD_NODE_TIP              = 0,
    BEAGLE_MTBD_NODE_SAMPLED_ANCESTOR = 1,
    BEAGLE_MTBD_NODE_BIRTH            = 2,
    BEAGLE_MTBD_NODE_TIP_PRESENT      = 3
};

enum BeagleMtbdTopTerm {
    BEAGLE_MTBD_TOP_AUTO          = 0,
    BEAGLE_MTBD_TOP_UNCONDITIONED = 3
};

enum BeagleMtbdBufferIndex {
    BEAGLE_MTBD_BUFFER_EXTINCTION_POINT_SOURCES     = 2,
    BEAGLE_MTBD_BUFFER_EXTINCTION_SLOPE_SOURCES     = 3,
    BEAGLE_MTBD_BUFFER_TABLE_COUNTS                 = 5,
    BEAGLE_MTBD_BUFFER_ARITHMETIC                   = 12,
    BEAGLE_MTBD_BUFFER_PASS_PARALLEL_MIN_OPERATIONS = 13
};

enum BeagleMtbdArithmetic {
    BEAGLE_MTBD_ARITHMETIC_REFERENCE = 0,
    BEAGLE_MTBD_ARITHMETIC_FAST      = 1
};

typedef struct {
    int destinationPartials;
    int child1Partials;
    int child2Partials;
    int accumulation1Partials;
    int accumulation2Partials;
    int nodeKind;
    int tipType;
    int tipRowPartials;
    int destinationScaleWrite;
    int epoch;
    int nodeNumber;
} MtbdOperation;

typedef struct {
    int rootPartials;
    int stemAccumulationPartials;
    int topTerm;
    int rootFrequenciesIndex;
    int leafCount;
    int sampledAncestorCount;
    int firstOperation;
    int operationCount;
    int nodeCount;
} MtbdTreeOperation;

typedef struct {
    int levelCount;
    int diagonalSlope;
    int eigenIndexBase;
    int propagatorMatrixBase;
    int forwardProductMatrixBase;
    int inverseProductMatrixBase;
    int generatorMatrixBase;
} MtbdTableIndexPlan;

typedef struct {
    int epochCount;
    int cladogenetic;
    int rateFrequencyBase;
    int migrationMatrixBase;
    int crossBirthMatrixBase;
} MtbdRateBuffers;

typedef struct {
    int pointCount;
    int pieceCount;
    int rowCount;
    int slopeRowCount;
    int readOrder;
} MtbdExtinctionGrid;

BEAGLE_DLLEXPORT int beagleAllocateMtbdBuffers(const int instance,
                                               const int extinctionPointCapacity,
                                               const int tableNodeCapacity,
                                               const int operationCapacity,
                                               const double cellRateTime,
                                               const double blockRateTime,
                                               const int tableReadOrder,
                                               const int magnusOrder,
                                               const MtbdTableIndexPlan* plan);

BEAGLE_DLLEXPORT int beagleUpdateMtbdTable(const int instance,
                                           const MtbdExtinctionGrid* grid,
                                           const double* pieceAges,
                                           const int* pieceSteps,
                                           const int* pieceEpochs,
                                           const double* changeTimes,
                                           const MtbdRateBuffers* rates);

BEAGLE_DLLEXPORT int beagleUpdateMtbdPartials(const int instance,
                                              const MtbdOperation* operations,
                                              int operationCount,
                                              const double* opAges,
                                              const MtbdRateBuffers* rates);

BEAGLE_DLLEXPORT int beagleUpdateMtbdPartialsIncremental(const int instance,
                                                         const MtbdOperation* operations,
                                                         int operationCount,
                                                         const double* opAges,
                                                         const MtbdTreeOperation* trees,
                                                         int treeCount,
                                                         const double* treeAges,
                                                         const int* nodeRows,
                                                         const MtbdRateBuffers* rates,
                                                         double* outTreeLogLikelihoods);

BEAGLE_DLLEXPORT int beagleAccumulateMtbdPartials(const int instance,
                                                  const MtbdOperation* operations,
                                                  int operationCount,
                                                  const MtbdTreeOperation* trees,
                                                  int treeCount,
                                                  const double* treeAges,
                                                  const MtbdRateBuffers* rates,
                                                  double* outTreeLogLikelihoods);

BEAGLE_DLLEXPORT int beagleAccumulateMtbdPartialsGrad(const int instance,
                                                      const MtbdOperation* operations,
                                                      int operationCount,
                                                      const MtbdTreeOperation* trees,
                                                      int treeCount,
                                                      const double* treeAges,
                                                      const MtbdRateBuffers* rates,
                                                      int partialAdjointBufferBase,
                                                      int matrixAdjointBufferBase,
                                                      double* treeRateGradients);

BEAGLE_DLLEXPORT int beagleUpdateMtbdFlowCellsGrad(const int instance,
                                                   const MtbdRateBuffers* rates,
                                                   int matrixAdjointBufferBase,
                                                   double* rateGradient);

BEAGLE_DLLEXPORT int beagleUpdateMtbdExtinctionGrad(const int instance,
                                                    const MtbdRateBuffers* rates,
                                                    double* rateGradient);

BEAGLE_DLLEXPORT int beagleGetMtbdBuffer(const int instance,
                                         const int bufferIndex,
                                         double* out);

BEAGLE_DLLEXPORT int beagleSetMtbdBuffer(const int instance,
                                         const int bufferIndex,
                                         const double* in);


/* using C calling conventions so that C programs can successfully link the beagle library
 * (closing brace)
 */
#ifdef __cplusplus
}
#endif

#endif // __beagle__
