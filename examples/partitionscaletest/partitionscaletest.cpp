/*
 * Copyright 2026 Phylogenetic Likelihood Working Group
 * This file is part of BEAGLE.
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 *
 * partitionscaletest: BEAGLE_FLAG_SCALING_ALWAYS with pattern partitions. Under ALWAYS every operation adds its
 * children's scale factors to its node's. An operation of beagleUpdatePartialsByPartition must add only its own
 * partition's patterns, since each partition has its own operation on the node (they used to add every pattern, and
 * the root log likelihood was off by a factor of about 30). Root log likelihoods against an unscaled CPU double
 * instance (relative 1e-9 in double precision, 1e-5 in single), in four modes: no partitions; 4 contiguous partitions
 * set, then a whole post-order; by partition, node-major (each node's operation for every partition in turn); by
 * partition, partition-major (each partition's whole post-order in turn).
 *
 * Cases: CPU, CPU-SSE, CPU-Spectral and CPU-Spectral-SSE (the 4-state classes at 4 states, except CPU-Spectral, which
 * has none), double precision, 4 and 20 states, without and with C++ threads (which update the partitions in
 * parallel). Each case checks the implementation name. CPU-Spectral also checks the per-partition scratch vectors its
 * kernels index by partition: they used to keep the size of the partition count at creation, so by partition it wrote
 * past them (BEAGLE_ERROR_FLOATING_POINT node-major, wrong values with threads, a crash at 20 states), even unscaled.
 * GPU axis: partitionscaletest --gpu <resource> runs the GPU cases instead, on that resource only: 4 states (GPU
 * instances set pattern partitions for 4 states only), single and double precision (double only if the resource has
 * it). It exits 77 (skipped) if the resource is not a GPU.
 * 16 taxa, 1,000 patterns with some missing states, 4 rate categories, Jukes-Cantor through an eigen decomposition.
 * Exit 0 pass, 1 fail, 77 skip.
 */

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "libhmsbeagle/beagle.h"

static const int TIPS = 16, INTERNAL = 15, NODES = 31, ROOT = 30, PATTERNS = 1000, CATEGORIES = 4, PARTITIONS = 4;
// post-order: six cherries, four tips with an internal node, five pairs of internal nodes
static const int OPS[INTERNAL][3] = {{16, 0, 1}, {17, 2, 3}, {18, 4, 5}, {19, 6, 7}, {20, 8, 9}, {21, 10, 11},
                                     {22, 16, 12}, {23, 17, 13}, {24, 18, 14}, {25, 19, 15},
                                     {26, 22, 23}, {27, 24, 25}, {28, 20, 21}, {29, 26, 27}, {30, 28, 29}};
static const char* MODES[] = {"no partitions", "partitions, whole post-order", "by partition, node-major",
                              "by partition, partition-major"};

static int failures = 0;

struct Data {
    int states;
    std::vector<std::vector<int>> tips;
    std::vector<double> lengths, evec, ivec, eval;
};

static Data makeData(int states) {
    Data d;
    d.states = states;
    std::mt19937 rng(states);
    std::uniform_int_distribution<int> state(0, states - 1);
    std::uniform_real_distribution<double> length(0.05, 0.5);
    d.tips.assign(TIPS, std::vector<int>(PATTERNS));
    for (int t = 0; t < TIPS; t++)
        for (int k = 0; k < PATTERNS; k++)
            d.tips[t][k] = ((k + t) % 13 == 0) ? states : state(rng); // state count: missing
    for (int n = 0; n < NODES - 1; n++)
        d.lengths.push_back(length(rng));
    // Q = 11'/S - I: eigenvalue 0 for the constant vector, -1 for the Helmert vectors orthogonal to it
    const int S = states;
    d.evec.assign(S * S, 0.0);
    for (int i = 0; i < S; i++)
        d.evec[i * S] = 1.0 / sqrt((double) S);
    for (int j = 1; j < S; j++) {
        const double norm = sqrt((double) j * (j + 1));
        for (int i = 0; i < j; i++)
            d.evec[i * S + j] = 1.0 / norm;
        d.evec[j * S + j] = -j / norm;
    }
    d.ivec.assign(S * S, 0.0);
    for (int i = 0; i < S; i++)
        for (int j = 0; j < S; j++)
            d.ivec[i * S + j] = d.evec[j * S + i];
    d.eval.assign(S, -1.0);
    d.eval[0] = 0.0;
    return d;
}

static int create(int states, int resource, long long preferences, long long requirements,
                  BeagleInstanceDetails* details) {
    return beagleCreateInstance(TIPS, INTERNAL, TIPS, states, PATTERNS, 1, NODES - 1, CATEGORIES, INTERNAL + 1,
                                &resource, 1, preferences, requirements, details);
}

// the root log likelihood after one mode's post-order (mode < 0: the reference, unpartitioned), or NaN and *rc set
static double rootLogL(int instance, const Data& d, int mode, int* rc) {
    const int S = d.states;
    const std::vector<double> rates = {0.25, 0.75, 1.25, 1.75}, weights(CATEGORIES, 1.0 / CATEGORIES),
                              frequencies(S, 1.0 / S), patternWeights(PATTERNS, 1.0);
    std::vector<int> nodes(NODES - 1), partition(PATTERNS);
    for (int n = 0; n < NODES - 1; n++)
        nodes[n] = n;
    for (int k = 0; k < PATTERNS; k++)
        partition[k] = k * PARTITIONS / PATTERNS;
    std::vector<BeagleOperation> ops;
    std::vector<BeagleOperationByPartition> byPartition;
    for (const auto& o : OPS)
        ops.push_back({o[0], BEAGLE_OP_NONE, BEAGLE_OP_NONE, o[1], o[1], o[2], o[2]});
    for (int i = 0; i < INTERNAL * PARTITIONS; i++) {
        const int node = mode == 3 ? i % INTERNAL : i / PARTITIONS;
        const int p = mode == 3 ? i / INTERNAL : i % PARTITIONS;
        const int* o = OPS[node];
        byPartition.push_back({o[0], BEAGLE_OP_NONE, BEAGLE_OP_NONE, o[1], o[1], o[2], o[2], p, BEAGLE_OP_NONE});
    }

    *rc = BEAGLE_SUCCESS;
    auto call = [rc](int r) { if (*rc == BEAGLE_SUCCESS) *rc = r; };
    for (int t = 0; t < TIPS; t++)
        call(beagleSetTipStates(instance, t, d.tips[t].data()));
    call(beagleSetCategoryRates(instance, rates.data()));
    call(beagleSetCategoryWeights(instance, 0, weights.data()));
    call(beagleSetStateFrequencies(instance, 0, frequencies.data()));
    call(beagleSetPatternWeights(instance, patternWeights.data()));
    call(beagleSetEigenDecomposition(instance, 0, d.evec.data(), d.ivec.data(), d.eval.data()));
    call(beagleUpdateTransitionMatrices(instance, 0, nodes.data(), NULL, NULL, d.lengths.data(), NODES - 1));
    if (mode > 0)
        call(beagleSetPatternPartitions(instance, PARTITIONS, partition.data()));
    if (mode < 2)
        call(beagleUpdatePartials(instance, ops.data(), (int) ops.size(), BEAGLE_OP_NONE));
    else
        call(beagleUpdatePartialsByPartition(instance, byPartition.data(), (int) byPartition.size()));
    const int root = ROOT, zero = 0, none = BEAGLE_OP_NONE; // under ALWAYS the root's own scale buffer applies
    double logL = NAN;
    call(beagleCalculateRootLogLikelihoods(instance, &root, &zero, &zero, &none, 1, &logL));
    return *rc == BEAGLE_SUCCESS ? logL : NAN;
}

static void runCase(const Data& d, int resource, long long requirements, const std::string& expectedName,
                    const char* label, double tolerance, double reference) {
    for (int mode = 0; mode < 4; mode++) {
        BeagleInstanceDetails details;
        const int instance = create(d.states, resource, 0, requirements, &details);
        const std::string name = instance >= 0 ? details.implName : "no instance";
        int rc = instance;
        const double logL = instance >= 0 ? rootLogL(instance, d, mode, &rc) : NAN;
        const double error = std::fabs(logL - reference) / std::fabs(reference);
        const bool ok = rc == BEAGLE_SUCCESS && (expectedName.empty() || name == expectedName) && error <= tolerance;
        printf("%s %-30s %2d states%-8s %-30s relative error %.1e%s\n", ok ? "ok  " : "FAIL", name.c_str(), d.states,
               label, MODES[mode], error, rc != BEAGLE_SUCCESS ? (", rc " + std::to_string(rc)).c_str() : "");
        failures += !ok;
        if (instance >= 0)
            beagleFinalizeInstance(instance);
    }
}

int main(int argc, char** argv) {
    int gpu = -1;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--gpu") && i + 1 < argc) {
            gpu = atoi(argv[++i]);
        } else {
            fprintf(stderr, "usage: partitionscaletest [--gpu <resource>]\n");
            return 1;
        }
    }
    BeagleResourceList* list = beagleGetResourceList();
    if (gpu >= 0 && (gpu >= list->length || !(list->list[gpu].supportFlags & BEAGLE_FLAG_PROCESSOR_GPU))) {
        printf("skip: resource %d is not a GPU\n", gpu);
        return 77;
    }

    for (int states : {4, 20}) {
        if (gpu >= 0 && states != 4)
            continue;
        const Data d = makeData(states);
        BeagleInstanceDetails details;
        const int cpu = create(states, 0, BEAGLE_FLAG_SCALING_MANUAL,
                               BEAGLE_FLAG_PROCESSOR_CPU | BEAGLE_FLAG_PRECISION_DOUBLE, &details);
        int rc = cpu;
        const double reference = cpu >= 0 ? rootLogL(cpu, d, -1, &rc) : NAN;
        if (cpu >= 0)
            beagleFinalizeInstance(cpu);
        if (rc != BEAGLE_SUCCESS || !std::isfinite(reference)) {
            printf("FAIL no unscaled CPU reference at %d states (rc %d)\n", states, rc);
            return 1;
        }
        printf("%d states: reference logL %.10f (%s, unscaled)\n", states, reference, details.implName);

        if (gpu < 0) {
            for (bool spectral : {false, true}) {
                for (bool sse : {false, true}) {
                    for (bool threads : {false, true}) {
                        const long long requirements = BEAGLE_FLAG_PROCESSOR_CPU | BEAGLE_FLAG_PRECISION_DOUBLE |
                                                       BEAGLE_FLAG_SCALING_ALWAYS |
                                                       (sse ? BEAGLE_FLAG_VECTOR_SSE : BEAGLE_FLAG_VECTOR_NONE) |
                                                       (spectral ? BEAGLE_FLAG_SPECTRAL_REPRESENTATION : 0) |
                                                       (threads ? BEAGLE_FLAG_THREADING_CPP : 0);
                        const bool fourState = states == 4 && !(spectral && !sse);
                        const std::string name = std::string("CPU-") + (fourState ? "4State-" : "") +
                                                 (spectral ? "Spectral-" : "") + (sse ? "SSE-" : "") + "Double";
                        runCase(d, 0, requirements, name, threads ? " threads" : "", 1e-9, reference);
                    }
                }
            }
        } else {
            for (bool dbl : {false, true}) {
                if (dbl && !(list->list[gpu].supportFlags & BEAGLE_FLAG_PRECISION_DOUBLE)) {
                    printf("skip double precision: resource %d has none\n", gpu);
                    continue;
                }
                const long long requirements = BEAGLE_FLAG_PROCESSOR_GPU | BEAGLE_FLAG_SCALING_ALWAYS |
                                               (dbl ? BEAGLE_FLAG_PRECISION_DOUBLE : BEAGLE_FLAG_PRECISION_SINGLE);
                runCase(d, gpu, requirements, "", "", dbl ? 1e-9 : 1e-5, reference);
            }
        }
    }
    printf("%s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
