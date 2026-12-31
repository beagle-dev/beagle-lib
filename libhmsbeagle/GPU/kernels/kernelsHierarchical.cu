#include "libhmsbeagle/GPU/HierarchicalGPUDefs.h"
#if STATE_COUNT == 4
    #include "libhmsbeagle/GPU/kernels/kernels4.cu"
#else
    #include "libhmsbeagle/GPU/kernels/kernelsX.cu"
#endif

#define HIERARCHICAL_PATTERNS HIERARCHICAL_PATTERNS_PER_BLOCK(PADDED_STATE_COUNT)

#ifdef CUDA
extern "C" {
#endif

struct HierarchicalOperation {
    int dest, child1, slot1, child2, slot2, write, read, compact, tree1, tree2;
};

__device__ __forceinline__ double hierarchicalLoad(int child, bool compact, const REAL* partials,
                                                   unsigned int partialsStride, const int* states,
                                                   unsigned int statesStride, size_t lane, int pattern, int stateCount,
                                                   int s) {
    if (child < 0)
        return 0.0;
    if (compact) {
        const int state = states[(size_t) child * statesStride + pattern];
        return state == s || state >= stateCount ? 1.0 : 0.0;
    }
    return partials[(size_t) child * partialsStride + lane + s];
}

__device__ __forceinline__ void hierarchicalRange(const double* sums1, const double* sums2, int from, int to,
                                                  double& w1, double& w2) {
    w1 = w2 = 0.0;
    for (; from < to; from >>= 1, to >>= 1) {
        if (from & 1) {
            w1 += sums1[from];
            w2 += sums2[from++];
        }
        if (to & 1) {
            w1 += sums1[--to];
            w2 += sums2[to];
        }
    }
}

#define HIERARCHICAL_PARTIALS_PARAMETERS \
    const HierarchicalOperation* operations, \
    const unsigned int* trees, \
    const double* frequencies, \
    const double* slots, \
    REAL* partials, \
    const int* states, \
    const REAL* scalingFactors, \
    int first, \
    int stateCount, \
    int categoryCount, \
    int patternCount, \
    int paddedPatternCount, \
    unsigned int partialsStride, \
    unsigned int statesStride, \
    unsigned int scaleStride, \
    int logScalers, \
    int leafCount, \
    int rounds

#ifdef CUDA
}
#endif

template <bool commonTree>
__device__ __forceinline__ void hierarchicalPartials(HIERARCHICAL_PARTIALS_PARAMETERS) {
    __shared__ double sums[HIERARCHICAL_PATTERNS][2][2 * SMALLEST_POWER_OF_TWO];
    __shared__ double above[HIERARCHICAL_PATTERNS][2][2][PADDED_STATE_COUNT];
    const int S = stateCount, s = threadIdx.x, j = threadIdx.y, l = blockIdx.y;
    const int k = blockIdx.x * HIERARCHICAL_PATTERNS + j;
    const HierarchicalOperation op = operations[first + blockIdx.z];
    const bool on = k < patternCount, leaf = on && s < S, group = on && s < S - 1, two = op.child2 >= 0, same = commonTree;
    const size_t lane = ((size_t) l * paddedPatternCount + k) * PADDED_STATE_COUNT;
    const unsigned int* tree1 = trees + op.tree1;
    const unsigned int* tree2 = commonTree ? tree1 : trees + op.tree2;
    const double* h1 = slots + ((size_t) op.slot1 * categoryCount + l) * (2 * S - 1);
    const double* h2 = slots + ((size_t) op.slot2 * categoryCount + l) * (2 * S - 1);
    double (*sum)[2 * SMALLEST_POWER_OF_TWO] = sums[j];
    double (*up)[2][PADDED_STATE_COUNT] = above[j];

    double x1 = 0.0, x2 = 0.0;
    if (leaf) {
        x1 = hierarchicalLoad(op.child1, op.compact & 1, partials, partialsStride, states, statesStride, lane, k, S, s);
        x2 = hierarchicalLoad(op.child2, op.compact & 2, partials, partialsStride, states, statesStride, lane, k, S, s);
        const int place = leafCount + tree1[2 * S + s];
        const double pi = frequencies[s];
        sum[0][place] = pi * x1;
        sum[1][same ? place : leafCount + tree2[2 * S + s]] = pi * x2;
    }
    if (on && S + s < leafCount)
        sum[0][leafCount + S + s] = sum[1][leafCount + S + s] = 0.0;
    __syncthreads();

    for (int n = leafCount / 2; n > 0; n /= 2) {
        if (on && s < n) {
            sum[0][n + s] = sum[0][2 * (n + s)] + sum[0][2 * (n + s) + 1];
            sum[1][n + s] = sum[1][2 * (n + s)] + sum[1][2 * (n + s) + 1];
        }
        __syncthreads();
    }

    if (group) {
        double w1, w2, other;
        hierarchicalRange(sum[0], sum[1], leafCount + tree1[s], leafCount + tree1[S + s], w1, w2);
        if (!same)
            hierarchicalRange(sum[0], sum[1], leafCount + tree2[s], leafCount + tree2[S + s], other, w2);
        up[0][0][s] = h1[s] * w1;
        up[0][1][s] = h2[s] * w2;
    } else if (on && s == S - 1) {
        up[0][0][s] = up[0][1][s] = up[1][0][s] = up[1][1][s] = 0.0;
    }
    __syncthreads();

    int current = 0;
    for (int r = 0; r < rounds; r++) {
        if (group) {
            const unsigned int next = tree1[(4 + r) * S + s];
            up[1 - current][0][s] = up[current][0][s] + up[current][0][next];
            up[1 - current][1][s] = up[current][1][s] + up[current][1][same ? next : tree2[(4 + r) * S + s]];
        }
        current = 1 - current;
        __syncthreads();
    }

    if (leaf) {
        const unsigned int parent = tree1[3 * S + s];
        double y = h1[S - 1 + s] * x1 + up[current][0][parent];
        if (two)
            y *= h2[S - 1 + s] * x2 + up[current][1][same ? parent : tree2[3 * S + s]];
        if (op.read >= 0) {
            const double factor = scalingFactors[(size_t) op.read * scaleStride + k];
            y /= logScalers ? exp(factor) : factor;
        }
        partials[(size_t) op.dest * partialsStride + lane + s] = (REAL) y;
    }
}

#ifdef CUDA
extern "C" {
#endif

KW_GLOBAL_KERNEL void kernelHierarchicalPartials(HIERARCHICAL_PARTIALS_PARAMETERS) {
    hierarchicalPartials<true>(
        operations, trees, frequencies, slots, partials, states, scalingFactors, first, stateCount,
        categoryCount, patternCount, paddedPatternCount, partialsStride, statesStride, scaleStride,
        logScalers, leafCount, rounds);
}

KW_GLOBAL_KERNEL void kernelHierarchicalPartialsMixedTrees(HIERARCHICAL_PARTIALS_PARAMETERS) {
    hierarchicalPartials<false>(
        operations, trees, frequencies, slots, partials, states, scalingFactors, first, stateCount,
        categoryCount, patternCount, paddedPatternCount, partialsStride, statesStride, scaleStride,
        logScalers, leafCount, rounds);
}

KW_GLOBAL_KERNEL void kernelHierarchicalRescale(const HierarchicalOperation* operations,
                                                     REAL* partials,
                                                     REAL* scalingFactors,
                                                     int first,
                                                     int stateCount,
                                                     int categoryCount,
                                                     int patternCount,
                                                     int paddedPatternCount,
                                                     unsigned int partialsStride,
                                                     unsigned int scaleStride,
                                                     int logScalers) {
    __shared__ double largest[HIERARCHICAL_PATTERNS][PADDED_STATE_COUNT];
    const int s = threadIdx.x, j = threadIdx.y, k = blockIdx.x * HIERARCHICAL_PATTERNS + j;
    const HierarchicalOperation op = operations[first + blockIdx.z];
    const bool on = k < patternCount && op.write >= 0, leaf = on && s < stateCount;
    REAL* node = partials + (size_t) op.dest * partialsStride + (size_t) k * PADDED_STATE_COUNT + s;
    const size_t categoryStride = (size_t) paddedPatternCount * PADDED_STATE_COUNT;
    double* mine = largest[j];

    double m = 0.0;
    if (leaf)
        for (int l = 0; l < categoryCount; l++)
            m = fmax(m, (double) node[l * categoryStride]);
    mine[s] = m;
    __syncthreads();
    for (int n = PADDED_STATE_COUNT; n > 1; n = (n + 1) / 2) {
        const int half = (n + 1) / 2;
        if (s + half < n)
            mine[s] = fmax(mine[s], mine[s + half]);
        __syncthreads();
    }
    m = mine[0] == 0.0 ? 1.0 : mine[0];

    const REAL factor = (REAL) (logScalers ? log(m) : m);
    if (leaf)
        for (int l = 0; l < categoryCount; l++)
            node[l * categoryStride] = (REAL) (node[l * categoryStride] / m);
    if (on && s == 0)
        scalingFactors[(size_t) op.write * scaleStride + k] = factor;
}

KW_GLOBAL_KERNEL void kernelHierarchicalBranches(const int* slotOf,
                                                      const double* lengths,
                                                      const double* rates,
                                                      const double* ratesAbove,
                                                      const double* lambda,
                                                      const double* nodeFrequencies,
                                                      double* slots,
                                                      int first,
                                                      int stateCount,
                                                      int categoryCount) {
    const int S = stateCount, n = blockIdx.x * HIERARCHICAL_BRANCH_BLOCK_SIZE + threadIdx.x, l = blockIdx.y;
    const int i = first + blockIdx.z;
    if (n >= 2 * S - 1)
        return;
    const double t = lengths[i] * rates[l];
    const int node = n < S - 1 ? S + n : n - (S - 1);
    double v = exp(-ratesAbove[node] * t);
    if (n < S - 1)
        v *= -expm1(-lambda[n] * t) / nodeFrequencies[node];
    slots[((size_t) slotOf[i] * categoryCount + l) * (2 * S - 1) + n] = v;
}

#ifdef CUDA
}
#endif
