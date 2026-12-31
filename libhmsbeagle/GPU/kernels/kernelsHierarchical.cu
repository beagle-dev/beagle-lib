#include "libhmsbeagle/GPU/HierarchicalGPUDefs.h"
#if STATE_COUNT == 4
    #include "libhmsbeagle/GPU/kernels/kernels4.cu"
#else
    #include "libhmsbeagle/GPU/kernels/kernelsX.cu"
#endif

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

__device__ __forceinline__ double hierarchicalFactor(const int* root, const REAL* scalingFactors,
                                                     unsigned int scaleStride, int pattern) {
    return root[3] >= 0 ? (double) scalingFactors[(size_t) root[3] * scaleStride + pattern] : 0.0;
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

template <int N, int LEAVES, bool commonTree>
__device__ __forceinline__ void hierarchicalPartials(HIERARCHICAL_PARTIALS_PARAMETERS) {
    __shared__ double sums[HIERARCHICAL_PATTERNS_PER_BLOCK(N)][2][2 * LEAVES];
    __shared__ double above[HIERARCHICAL_PATTERNS_PER_BLOCK(N)][2][2][N];
    const int S = stateCount, s = threadIdx.x, j = threadIdx.y, l = blockIdx.y;
    const int k = blockIdx.x * HIERARCHICAL_PATTERNS_PER_BLOCK(N) + j;
    const HierarchicalOperation op = operations[first + blockIdx.z];
    const bool on = k < patternCount, leaf = on && s < S, group = on && s < S - 1, two = op.child2 >= 0, same = commonTree;
    const size_t lane = ((size_t) l * paddedPatternCount + k) * N;
    const unsigned int* tree1 = trees + (size_t) op.tree1 * S;
    const unsigned int* tree2 = commonTree ? tree1 : trees + (size_t) op.tree2 * S;
    const double* h1 = slots + ((size_t) op.slot1 * categoryCount + l) * (2 * S - 1);
    const double* h2 = slots + ((size_t) op.slot2 * categoryCount + l) * (2 * S - 1);
    double (*sum)[2 * LEAVES] = sums[j];
    double (*up)[2][N] = above[j];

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

struct HierarchicalScratch {
    double* sum[2];
    double* up[2][2];
};

__device__ __forceinline__ HierarchicalScratch hierarchicalScratch(double* scratch, int stateCount, int leafCount) {
    const size_t block = blockIdx.x + (size_t) gridDim.x * (blockIdx.y + (size_t) gridDim.y * blockIdx.z);
    double* at = scratch + block * 4 * ((size_t) leafCount + stateCount);
    HierarchicalScratch h;
    h.sum[0] = at;
    h.sum[1] = at + 2 * (size_t) leafCount;
    at += 4 * (size_t) leafCount;
    for (int i = 0; i < 4; i++)
        h.up[i / 2][i % 2] = at + i * (size_t) stateCount;
    return h;
}

template <bool commonTree>
__device__ __forceinline__ void hierarchicalPartialsWide(double* scratch, HIERARCHICAL_PARTIALS_PARAMETERS,
                                                         int paddedStateCount, int firstPattern) {
    const int S = stateCount, T = HIERARCHICAL_WIDE_BLOCK_SIZE, first_s = threadIdx.x, l = blockIdx.y;
    const int k = firstPattern + blockIdx.x;
    const HierarchicalOperation op = operations[first + blockIdx.z];
    const bool two = op.child2 >= 0, same = commonTree;
    const size_t lane = ((size_t) l * paddedPatternCount + k) * paddedStateCount;
    const unsigned int* tree1 = trees + (size_t) op.tree1 * S;
    const unsigned int* tree2 = commonTree ? tree1 : trees + (size_t) op.tree2 * S;
    const double* h1 = slots + ((size_t) op.slot1 * categoryCount + l) * (2 * S - 1);
    const double* h2 = slots + ((size_t) op.slot2 * categoryCount + l) * (2 * S - 1);
    const HierarchicalScratch h = hierarchicalScratch(scratch, S, leafCount);

    for (int s = first_s; s < S; s += T) {
        const int place = leafCount + tree1[2 * S + s];
        const double pi = frequencies[s];
        h.sum[0][place] = pi * hierarchicalLoad(op.child1, op.compact & 1, partials, partialsStride, states,
                                                statesStride, lane, k, S, s);
        h.sum[1][same ? place : leafCount + tree2[2 * S + s]] =
                pi * hierarchicalLoad(op.child2, op.compact & 2, partials, partialsStride, states, statesStride, lane,
                                      k, S, s);
    }
    for (int s = S + first_s; s < leafCount; s += T)
        h.sum[0][leafCount + s] = h.sum[1][leafCount + s] = 0.0;
    __syncthreads();

    for (int n = leafCount / 2; n > 0; n /= 2) {
        for (int s = first_s; s < n; s += T) {
            h.sum[0][n + s] = h.sum[0][2 * (n + s)] + h.sum[0][2 * (n + s) + 1];
            h.sum[1][n + s] = h.sum[1][2 * (n + s)] + h.sum[1][2 * (n + s) + 1];
        }
        __syncthreads();
    }

    for (int s = first_s; s < S - 1; s += T) {
        double w1, w2, other;
        hierarchicalRange(h.sum[0], h.sum[1], leafCount + tree1[s], leafCount + tree1[S + s], w1, w2);
        if (!same)
            hierarchicalRange(h.sum[0], h.sum[1], leafCount + tree2[s], leafCount + tree2[S + s], other, w2);
        h.up[0][0][s] = h1[s] * w1;
        h.up[0][1][s] = h2[s] * w2;
    }
    if (first_s == 0)
        h.up[0][0][S - 1] = h.up[0][1][S - 1] = h.up[1][0][S - 1] = h.up[1][1][S - 1] = 0.0;
    __syncthreads();

    int current = 0;
    for (int r = 0; r < rounds; r++) {
        for (int s = first_s; s < S - 1; s += T) {
            const unsigned int next = tree1[(4 + r) * S + s];
            h.up[1 - current][0][s] = h.up[current][0][s] + h.up[current][0][next];
            h.up[1 - current][1][s] = h.up[current][1][s] +
                                      h.up[current][1][same ? next : tree2[(4 + r) * S + s]];
        }
        current = 1 - current;
        __syncthreads();
    }

    double divisor = 1.0;
    if (op.read >= 0) {
        divisor = scalingFactors[(size_t) op.read * scaleStride + k];
        if (logScalers)
            divisor = exp(divisor);
    }
    for (int s = first_s; s < S; s += T) {
        const unsigned int parent = tree1[3 * S + s];
        const double x1 = hierarchicalLoad(op.child1, op.compact & 1, partials, partialsStride, states, statesStride,
                                           lane, k, S, s);
        const double x2 = hierarchicalLoad(op.child2, op.compact & 2, partials, partialsStride, states, statesStride,
                                           lane, k, S, s);
        double y = h1[S - 1 + s] * x1 + h.up[current][0][parent];
        if (two)
            y *= h2[S - 1 + s] * x2 + h.up[current][1][same ? parent : tree2[3 * S + s]];
        if (op.read >= 0)
            y /= divisor;
        partials[(size_t) op.dest * partialsStride + lane + s] = (REAL) y;
    }
}

template <int T>
__device__ __forceinline__ double hierarchicalLargest(double* mine) {
    const int s = threadIdx.x;
    __syncthreads();
    for (int n = T; n > 1; n = (n + 1) / 2) {
        const int half = (n + 1) / 2;
        if (s + half < n)
            mine[s] = fmax(mine[s], mine[s + half]);
        __syncthreads();
    }
    return mine[0] == 0.0 ? 1.0 : mine[0];
}

#define HIERARCHICAL_RESCALE_PARAMETERS \
    const HierarchicalOperation* operations, \
    REAL* partials, \
    REAL* scalingFactors, \
    int first, \
    int stateCount, \
    int categoryCount, \
    int patternCount, \
    int paddedPatternCount, \
    unsigned int partialsStride, \
    unsigned int scaleStride, \
    int logScalers

template <int T, int PATTERNS>
__device__ __forceinline__ void hierarchicalRescale(HIERARCHICAL_RESCALE_PARAMETERS, int paddedStateCount) {
    __shared__ double largest[PATTERNS][T];
    const int j = threadIdx.y, k = blockIdx.x * PATTERNS + j;
    const HierarchicalOperation op = operations[first + blockIdx.z];
    const bool on = k < patternCount && op.write >= 0;
    REAL* node = partials + (size_t) op.dest * partialsStride + (size_t) k * paddedStateCount;
    const size_t categoryStride = (size_t) paddedPatternCount * paddedStateCount;

    double m = 0.0;
    if (on)
        for (int l = 0; l < categoryCount; l++)
            for (int s = threadIdx.x; s < stateCount; s += T)
                m = fmax(m, (double) node[l * categoryStride + s]);
    largest[j][threadIdx.x] = m;
    m = hierarchicalLargest<T>(largest[j]);

    const REAL factor = (REAL) (logScalers ? log(m) : m);
    if (on)
        for (int l = 0; l < categoryCount; l++)
            for (int s = threadIdx.x; s < stateCount; s += T)
                node[l * categoryStride + s] = (REAL) (node[l * categoryStride + s] / m);
    if (on && threadIdx.x == 0)
        scalingFactors[(size_t) op.write * scaleStride + k] = factor;
}

#ifdef CUDA
extern "C" {
#endif

KW_GLOBAL_KERNEL void kernelHierarchicalPartials(HIERARCHICAL_PARTIALS_PARAMETERS) {
    hierarchicalPartials<PADDED_STATE_COUNT, SMALLEST_POWER_OF_TWO, true>(
        operations, trees, frequencies, slots, partials, states, scalingFactors, first, stateCount,
        categoryCount, patternCount, paddedPatternCount, partialsStride, statesStride, scaleStride,
        logScalers, leafCount, rounds);
}

KW_GLOBAL_KERNEL void kernelHierarchicalPartialsMixedTrees(HIERARCHICAL_PARTIALS_PARAMETERS) {
    hierarchicalPartials<PADDED_STATE_COUNT, SMALLEST_POWER_OF_TWO, false>(
        operations, trees, frequencies, slots, partials, states, scalingFactors, first, stateCount,
        categoryCount, patternCount, paddedPatternCount, partialsStride, statesStride, scaleStride,
        logScalers, leafCount, rounds);
}

KW_GLOBAL_KERNEL void kernelHierarchicalRescale(HIERARCHICAL_RESCALE_PARAMETERS) {
    hierarchicalRescale<PADDED_STATE_COUNT, HIERARCHICAL_PATTERNS_PER_BLOCK(PADDED_STATE_COUNT)>(
        operations, partials, scalingFactors, first, stateCount,
        categoryCount, patternCount, paddedPatternCount, partialsStride, scaleStride, logScalers,
        PADDED_STATE_COUNT);
}

#if PADDED_STATE_COUNT == HIERARCHICAL_LARGEST_PROGRAM
KW_GLOBAL_KERNEL void kernelHierarchicalPartialsShared(HIERARCHICAL_PARTIALS_PARAMETERS) {
    hierarchicalPartials<HIERARCHICAL_LARGEST_SHARED, 512, true>(
        operations, trees, frequencies, slots, partials, states, scalingFactors, first, stateCount,
        categoryCount, patternCount, paddedPatternCount, partialsStride, statesStride, scaleStride,
        logScalers, leafCount, rounds);
}

KW_GLOBAL_KERNEL void kernelHierarchicalPartialsMixedTreesShared(HIERARCHICAL_PARTIALS_PARAMETERS) {
    hierarchicalPartials<HIERARCHICAL_LARGEST_SHARED, 512, false>(
        operations, trees, frequencies, slots, partials, states, scalingFactors, first, stateCount,
        categoryCount, patternCount, paddedPatternCount, partialsStride, statesStride, scaleStride,
        logScalers, leafCount, rounds);
}

KW_GLOBAL_KERNEL void kernelHierarchicalRescaleShared(HIERARCHICAL_RESCALE_PARAMETERS) {
    hierarchicalRescale<HIERARCHICAL_LARGEST_SHARED, HIERARCHICAL_PATTERNS_PER_BLOCK(HIERARCHICAL_LARGEST_SHARED)>(
        operations, partials, scalingFactors, first, stateCount,
        categoryCount, patternCount, paddedPatternCount, partialsStride, scaleStride, logScalers,
        HIERARCHICAL_LARGEST_SHARED);
}

KW_GLOBAL_KERNEL void kernelHierarchicalPartialsWide(double* scratch, HIERARCHICAL_PARTIALS_PARAMETERS,
        int paddedStateCount, int firstPattern) {
    hierarchicalPartialsWide<true>(
        scratch, operations, trees, frequencies, slots, partials, states, scalingFactors, first, stateCount,
        categoryCount, patternCount, paddedPatternCount, partialsStride, statesStride, scaleStride,
        logScalers, leafCount, rounds, paddedStateCount, firstPattern);
}

KW_GLOBAL_KERNEL void kernelHierarchicalPartialsMixedTreesWide(double* scratch, HIERARCHICAL_PARTIALS_PARAMETERS,
        int paddedStateCount, int firstPattern) {
    hierarchicalPartialsWide<false>(
        scratch, operations, trees, frequencies, slots, partials, states, scalingFactors, first, stateCount,
        categoryCount, patternCount, paddedPatternCount, partialsStride, statesStride, scaleStride,
        logScalers, leafCount, rounds, paddedStateCount, firstPattern);
}

KW_GLOBAL_KERNEL void kernelHierarchicalRescaleWide(HIERARCHICAL_RESCALE_PARAMETERS, int paddedStateCount) {
    hierarchicalRescale<HIERARCHICAL_WIDE_BLOCK_SIZE, 1>(
        operations, partials, scalingFactors, first, stateCount,
        categoryCount, patternCount, paddedPatternCount, partialsStride, scaleStride, logScalers,
        paddedStateCount);
}

KW_GLOBAL_KERNEL void kernelHierarchicalRoot(REAL* result,
                                             const REAL* partials,
                                             const REAL* weights,
                                             const REAL* frequencies,
                                             const REAL* scalingFactors,
                                             const int* roots,
                                             int count,
                                             int stateCount,
                                             int categoryCount,
                                             int paddedPatternCount,
                                             int paddedStateCount,
                                             unsigned int partialsStride,
                                             unsigned int scaleStride) {
    __shared__ double parts[HIERARCHICAL_ROOT_BLOCK_SIZE];
    const int t = threadIdx.x, k = blockIdx.x;
    double largest = hierarchicalFactor(roots, scalingFactors, scaleStride, k);
    for (int n = 1; n < count; n++)
        largest = fmax(largest, hierarchicalFactor(roots + 4 * n, scalingFactors, scaleStride, k));
    double sum = 0.0;
    for (int n = 0; n < count; n++) {
        const int* root = roots + 4 * n;
        const REAL* node = partials + (size_t) root[0] * partialsStride + (size_t) k * paddedStateCount;
        double part = 0.0;
        for (int l = 0; l < categoryCount; l++) {
            double lane = 0.0;
            for (int s = t; s < stateCount; s += HIERARCHICAL_ROOT_BLOCK_SIZE)
                lane += (double) frequencies[root[2] + s] * node[(size_t) l * paddedPatternCount * paddedStateCount + s];
            part += weights[root[1] + l] * lane;
        }
        sum += part * exp(hierarchicalFactor(root, scalingFactors, scaleStride, k) - largest);
    }
    parts[t] = sum;
    __syncthreads();
    for (int n = HIERARCHICAL_ROOT_BLOCK_SIZE / 2; n > 0; n /= 2) {
        if (t < n)
            parts[t] += parts[t + n];
        __syncthreads();
    }
    if (t == 0)
        result[k] = (REAL) (log(parts[0]) + largest);
}
#endif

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
