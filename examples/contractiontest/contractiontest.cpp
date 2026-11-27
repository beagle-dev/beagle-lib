/*
 * contractiontest.cpp
 *
 * Copyright 2026 Phylogenetic Likelihood Working Group
 * This file is part of BEAGLE.
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 *
 * TEST (BEAGLE_FLAG_PARALLELOPS_CONTRACT): updatePartials by parallel tree contraction against the operations as
 * given, on the CPU.
 *
 *   --check   (default) for each tree shape (balanced, pectinate, random joining, serially sampled coalescent),
 *             state count, scaling mode (none, write, write then read) and implementation (no vector, SSE):
 *             a full post-order traversal and then path updates of random branches. It compares the root log
 *             likelihood and every internal partials buffer, normalized per pattern (scale factors differ between
 *             the two orders, so stored partials differ by a per-pattern constant). Exits non-zero on a failure.
 *   --stats   for trees of n tips: the forest height (sequential steps of a level schedule), the contraction's
 *             phases, compress steps, composite slots, and the work relative to the operations as given.
 *   --bench   timing per updatePartials call: as given (1 thread, and BEAGLE's pattern threading), rake-only
 *             levels and contraction, each with 1..T threads (BEAGLE_CONTRACT_THREADS).
 *   --tinygpu on the TinyGPU resource (a BUILD_CONTRACT build), single precision, scale writes at every node: the
 *             standard implementation (TinyGPU-Single), and TinyGPU-Single-Contract with minimum chain 0 (one launch per
 *             level) and --min-chain (one launch per contraction phase), each checked against a CPU double reference
 *             (root log likelihood; every internal partials buffer normalized per pattern) and timed as fusedbench's
 *             T_up (K back-to-back calls and one root log likelihood, minus t_sync, per call). --n and --patterns
 *             repeat; default sweep n 100, 1000, 10000 by P 100, 1000; --shape (repeats) limits the tree shapes.
 *             --cpu adds BEAGLE's CPU (double, SSE) on one thread and on --threads threads (BEAGLE_FLAG_THREADING_CPP),
 *             --cpu-only runs only those (no TinyGPU resource needed); --fused adds TinyGPU-Single-Fused (one
 *             launch per call; a BUILD_FUSED build); --phased adds the levels and contraction schedules each in one
 *             launch of kernelContractFused (BEAGLE_CONTRACT_FUSED=1); --scaling read times calls that read the
 *             factors a full traversal wrote (BEAST between rescalings), --order level passes the operations in BEAST's
 *             GPU order (reverse level order, so BEAGLE's multigrid batches them). The trees and data depend only on
 *             --seed and the loop, so a --cpu-only run reproduces a TinyGPU run's (and contractiongpu's) exactly.
 *             Exits 77 without a TinyGPU resource.
 *
 * Options: --n N, --patterns P, --categories C, --states S, --threads T, --reps R, --min-chain K (bench, tinygpu),
 * --seed X.
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "libhmsbeagle/beagle.h"
#include "libhmsbeagle/ContractionSchedule.h"
#include "trees.h"

namespace {

struct Options {
    std::string mode = "check";
    int n = 0;
    int patterns = 0;
    std::vector<int> nList, patternList;   // --n and --patterns, each time they are given (--tinygpu)
    std::vector<std::string> shapes;       // --shape, each time it is given (--tinygpu; default all four)
    std::string scaling = "write";         // --scaling write|read (--tinygpu)
    std::string order = "postorder";       // --order postorder|level (--tinygpu: level = BEAST's GPU order)
    bool cpu = false, cpuOnly = false;     // --cpu, --cpu-only (--tinygpu)
    bool fused = false;                    // --fused (--tinygpu: TinyGPU-Single-Fused, a BUILD_FUSED build)
    bool phased = false;                   // --phased (--tinygpu: levels and contraction in one launch each)
    int categories = 4;
    int states = 4;
    int threads = 4;
    int reps = 20;
    std::string minChain = "8";
    unsigned seed = 1234;
} gOpt;

struct Instance {
    int id = -1;
    std::string impl;
    long long flags = 0;
};

Instance create(const Tree& t, int patterns, const Model& m, long long pref, long long req,
                const char* contractThreads = nullptr, const char* minChain = nullptr, int resource = -1) {
    if (contractThreads)
        setenv("BEAGLE_CONTRACT_THREADS", contractThreads, 1);
    else
        unsetenv("BEAGLE_CONTRACT_THREADS");
    if (minChain)
        setenv("BEAGLE_CONTRACT_MIN_CHAIN", minChain, 1);
    else
        unsetenv("BEAGLE_CONTRACT_MIN_CHAIN");
    BeagleInstanceDetails details;
    Instance in;
    in.id = beagleCreateInstance(t.n, t.n - 1, t.n, m.states, patterns, 1, 2 * t.n - 1, m.categories, t.n,
                                 resource >= 0 ? &resource : NULL, resource >= 0 ? 1 : 0, pref,
                                 resource >= 0 ? req : req | BEAGLE_FLAG_FRAMEWORK_CPU, &details);
    if (in.id < 0)
        return in;
    in.impl = details.implName;
    in.flags = details.flags;
    beagleSetCategoryRates(in.id, m.rates.data());
    beagleSetCategoryWeights(in.id, 0, m.weights.data());
    beagleSetStateFrequencies(in.id, 0, m.freqs.data());
    std::vector<double> ones(patterns, 1.0);
    beagleSetPatternWeights(in.id, ones.data());
    return in;
}

void setData(const Instance& in, const std::vector<std::vector<int> >& tipStates) {
    for (int i = 0; i < (int) tipStates.size(); i++)
        beagleSetTipStates(in.id, i, tipStates[i].data());
}

void setMatrices(const Instance& in, const Tree& t, const Model& m, const std::vector<int>& nodes) {
    std::vector<double> p;
    for (int v : nodes) {
        if (v == t.root)
            continue;
        m.matrices(t.length[v], p);
        beagleSetTransitionMatrix(in.id, v, p.data(), 1.0);
    }
}

// the root log likelihood with the cumulative scale buffer n - 1 rebuilt from every internal node's factors
double logL(const Instance& in, const Tree& t, int scaling) {
    const int cumulative = t.n - 1;
    int cumulativeIndex = BEAGLE_OP_NONE;
    if (scaling != 0) {
        std::vector<int> scales(t.n - 1);
        for (int i = 0; i < t.n - 1; i++)
            scales[i] = i;
        beagleResetScaleFactors(in.id, cumulative);
        beagleAccumulateScaleFactors(in.id, scales.data(), t.n - 1, cumulative);
        cumulativeIndex = cumulative;
    }
    const int zero = 0;
    double out = 0;
    beagleCalculateRootLogLikelihoods(in.id, &t.root, &zero, &zero, &cumulativeIndex, 1, &out);
    return out;
}

// the largest relative difference between the per-pattern normalized partials of the two instances
double partialsDifference(const Instance& a, const Instance& b, const Tree& t, int patterns, int states,
                          int categories) {
    const size_t size = (size_t) patterns * states * categories;
    std::vector<double> pa(size), pb(size);
    double worst = 0;
    for (int v = t.n; v < 2 * t.n - 1; v++) {
        beagleGetPartials(a.id, v, BEAGLE_OP_NONE, pa.data());
        beagleGetPartials(b.id, v, BEAGLE_OP_NONE, pb.data());
        for (int k = 0; k < patterns; k++) {
            double ma = 0, mb = 0;
            for (int c = 0; c < categories; c++)
                for (int s = 0; s < states; s++) {
                    const size_t x = ((size_t) c * patterns + k) * states + s;
                    ma = std::max(ma, pa[x]);
                    mb = std::max(mb, pb[x]);
                }
            for (int c = 0; c < categories; c++)
                for (int s = 0; s < states; s++) {
                    const size_t x = ((size_t) c * patterns + k) * states + s;
                    const double na = ma > 0 ? pa[x] / ma : pa[x];
                    const double nb = mb > 0 ? pb[x] / mb : pb[x];
                    worst = std::max(worst, std::fabs(na - nb));
                }
        }
    }
    return worst;
}

int gFailures = 0;

void report(bool ok, const std::string& what) {
    if (!ok) {
        gFailures++;
        printf("FAIL %s\n", what.c_str());
    }
}

// one tree shape, state count, scaling mode and implementation: full traversal, then path updates
void checkOne(const std::string& shape, int n, int states, int patterns, int scaling, long long vector,
              const char* minChain = "1") {
    const int categories = 3;
    Tree t = makeTree(shape, n);
    Model m(states, categories);
    std::vector<std::vector<int> > tipStates(n, std::vector<int>(patterns));
    for (auto& tip : tipStates)
        for (int& s : tip)
            s = uniform() < 0.05 ? states : uniformInt(states); // some missing data
    const long long pref = BEAGLE_FLAG_PRECISION_DOUBLE | BEAGLE_FLAG_SCALING_MANUAL | BEAGLE_FLAG_SCALERS_RAW |
                           vector;
    Instance a = create(t, patterns, m, pref, 0);
    Instance b = create(t, patterns, m, pref | BEAGLE_FLAG_PARALLELOPS_CONTRACT, 0, "3", minChain);
    if (a.id < 0 || b.id < 0) {
        report(false, "instance creation " + shape);
        return;
    }
    const bool contracted = (b.flags & BEAGLE_FLAG_PARALLELOPS_CONTRACT) != 0;
    report(contracted, "B did not take BEAGLE_FLAG_PARALLELOPS_CONTRACT (" + b.impl + ")");
    for (const Instance* in : {&a, &b})
        setData(*in, tipStates);

    std::vector<int> all;
    t.postOrder(t.root, all);
    std::vector<int> allNodes(2 * n - 1);
    for (int v = 0; v < 2 * n - 1; v++)
        allNodes[v] = v;
    for (const Instance* in : {&a, &b})
        setMatrices(*in, t, m, allNodes);

    char label[256];
    auto compare = [&](const char* what) {
        const double la = logL(a, t, scaling), lb = logL(b, t, scaling);
        const double dp = partialsDifference(a, b, t, patterns, states, categories);
        const double tol = 1e-9 * std::max(1.0, std::fabs(la));
        snprintf(label, sizeof(label), "%-9s n %4d S %2d scaling %d chain %s %-22s %-5s logL %.10f vs %.10f, "
                 "partials %.2e", shape.c_str(), n, states, scaling, minChain, b.impl.c_str(), what, la, lb, dp);
        const bool ok = std::fabs(la - lb) <= tol && dp <= 1e-9 && std::isfinite(la);
        report(ok, label);
        return ok;
    };

    // write mode writes the factors first; read mode then reads them (each instance its own)
    const int firstScaling = scaling == 2 ? 1 : scaling;
    std::vector<int> ops = operationsFor(t, all, firstScaling);
    for (const Instance* in : {&a, &b})
        beagleUpdatePartials(in->id, (const BeagleOperation*) ops.data(), (int) all.size(), BEAGLE_OP_NONE);
    bool ok = compare("full");

    for (int update = 0; update < 6; update++) {
        const int v = uniformInt(2 * n - 1);
        if (v == t.root)
            continue;
        t.length[v] *= 0.5 + uniform();
        for (const Instance* in : {&a, &b})
            setMatrices(*in, t, m, {v});
        std::vector<int> path = pathToRoot(t, v);
        ops = operationsFor(t, path, scaling);
        for (const Instance* in : {&a, &b})
            beagleUpdatePartials(in->id, (const BeagleOperation*) ops.data(), (int) path.size(), BEAGLE_OP_NONE);
        ok = compare("path") && ok;
    }
    // the cumulative scale buffer passed to updatePartials itself
    if (scaling == 1) {
        ops = operationsFor(t, all, 1);
        const int cumulative = t.n - 1;
        double outA = 0, outB = 0;
        const int zero = 0;
        for (const Instance* in : {&a, &b}) {
            beagleResetScaleFactors(in->id, cumulative);
            beagleUpdatePartials(in->id, (const BeagleOperation*) ops.data(), (int) all.size(), cumulative);
        }
        beagleCalculateRootLogLikelihoods(a.id, &t.root, &zero, &zero, &cumulative, 1, &outA);
        beagleCalculateRootLogLikelihoods(b.id, &t.root, &zero, &zero, &cumulative, 1, &outB);
        snprintf(label, sizeof(label), "%-9s n %4d S %2d chain %s %-22s cumulative in updatePartials: %.10f vs %.10f",
                 shape.c_str(), n, states, minChain, b.impl.c_str(), outA, outB);
        const bool cumOk = std::fabs(outA - outB) <= 1e-9 * std::max(1.0, std::fabs(outA));
        report(cumOk, label);
        ok = ok && cumOk;
    }
    printf("%s %s\n", ok ? "ok  " : "FAIL", label);
    beagleFinalizeInstance(a.id);
    beagleFinalizeInstance(b.id);
}

int check() {
    const char* shapes[] = {"balanced", "pectinate", "random", "serial"};
    for (long long vector : {(long long) BEAGLE_FLAG_VECTOR_NONE, (long long) BEAGLE_FLAG_VECTOR_SSE}) {
        for (int states : {4, 20}) {
            for (const char* shape : shapes) {
                for (int n : {2, 3, 5, 17, 64}) {
                    for (int scaling : {0, 1, 2}) {
                        for (const char* minChain : {"1", "0", "3"})
                            checkOne(shape, n, states, states == 4 ? 37 : 11, scaling, vector, minChain);
                    }
                }
            }
        }
    }
    // underflow without scaling factors would make these fail: a deep tree with many sites
    checkOne("pectinate", 1500, 4, 64, 1, BEAGLE_FLAG_VECTOR_NONE);
    checkOne("pectinate", 1500, 4, 64, 2, BEAGLE_FLAG_VECTOR_SSE);
    checkOne("serial", 1000, 4, 64, 1, BEAGLE_FLAG_VECTOR_SSE);
    printf("%s (%d failures)\n", gFailures ? "FAILED" : "PASSED", gFailures);
    return gFailures ? 1 : 0;
}

// work per pattern and category, in multiply-adds: a node step 2 S^2 (+ S), a compress S^3 + 2 S^2
double workOf(const beagle::contraction::Schedule& s, int count, int S) {
    double w = 0;
    for (const auto& st : s.steps)
        w += st.kind == beagle::contraction::STEP_COMPRESS ? (double) S * S * S + 2.0 * S * S : 2.0 * S * S + S;
    return w / (count * (2.0 * S * S + S));
}

// launches of a GPU implementation with one kernel per phase and step kind (node with transition matrices only,
// node with a composite edge, compress)
int launchesOf(const beagle::contraction::Schedule& s) {
    int launches = 0;
    for (int p = 0; p < s.phaseCount(); p++) {
        bool kinds[3] = {false, false, false};
        for (int i = s.phaseStart[p]; i < s.phaseStart[p + 1]; i++) {
            const auto& st = s.steps[i];
            const int kind = st.kind == beagle::contraction::STEP_COMPRESS ? 2 :
                             (st.child[0].edge.kind == beagle::contraction::EDGE_COMPOSITE ||
                              st.child[1].edge.kind == beagle::contraction::EDGE_COMPOSITE) ? 1 : 0;
            kinds[kind] = true;
        }
        launches += kinds[0] + kinds[1] + kinds[2];
    }
    return launches;
}

void stats() {
    const int S = gOpt.states;
    const char* shapes[] = {"balanced", "random", "serial", "pectinate"};
    std::vector<int> sizes = gOpt.n > 0 ? std::vector<int>{gOpt.n} : std::vector<int>{100, 1000, 10000, 30000};
    const int chains[] = {1, 8};
    printf("S = %d. levels: sequential phases of the level (rake-only) schedule = the forest height. For contraction "
           "with minimum chain 1 and 8: phases (barriers), GPU launches (one per phase and step kind), work relative "
           "to the operations as given (S^3 per compress), peak composite slots per tip (S^2 per pattern and "
           "category each). Path updates: mean over 200 random branches.\n\n", S);
    printf("%-9s %6s | %6s | %-29s | %-29s | %6s %6s | %-19s | %-19s\n", "", "", "full", "full, chain 1", "full, chain 8",
           "path", "path", "path, chain 1", "path, chain 8");
    printf("%-9s %6s | %6s | %6s %6s %6s %7s | %6s %6s %6s %7s | %6s %6s | %6s %5s %6s | %6s %5s %6s\n", "shape", "n",
           "levels", "phases", "launch", "work", "slots/n", "phases", "launch", "work", "slots/n", "len", "levels",
           "phases", "launch", "work", "phases", "launch", "work");
    for (const char* shape : shapes) {
        for (int n : sizes) {
            Tree t = makeTree(shape, n);
            std::vector<int> all;
            t.postOrder(t.root, all);
            std::vector<int> ops = operationsFor(t, all, 0);
            const int count = (int) all.size();
            beagle::contraction::Schedule rake;
            beagle::contraction::buildSchedule(ops.data(), count, BEAGLE_OP_COUNT, 0, rake);
            printf("%-9s %6d | %6d |", shape, n, rake.phaseCount());
            for (int chain : chains) {
                beagle::contraction::Schedule c;
                beagle::contraction::buildSchedule(ops.data(), count, BEAGLE_OP_COUNT, chain, c);
                printf(" %6d %6d %5.2fx %7.3f |", c.phaseCount(), launchesOf(c), workOf(c, count, S),
                       (double) c.compositeSlots / n);
            }
            double len = 0, levels = 0, phases[2] = {0, 0}, launches[2] = {0, 0}, work[2] = {0, 0};
            const int samples = 200;
            for (int r = 0; r < samples; r++) {
                int v;
                do {
                    v = uniformInt(2 * n - 1);
                } while (v == t.root);
                std::vector<int> path = pathToRoot(t, v);
                std::vector<int> pops = operationsFor(t, path, 0);
                len += path.size();
                beagle::contraction::Schedule ps;
                beagle::contraction::buildSchedule(pops.data(), (int) path.size(), BEAGLE_OP_COUNT, 0, ps);
                levels += ps.phaseCount();
                for (int c = 0; c < 2; c++) {
                    beagle::contraction::buildSchedule(pops.data(), (int) path.size(), BEAGLE_OP_COUNT, chains[c], ps);
                    phases[c] += ps.phaseCount();
                    launches[c] += launchesOf(ps);
                    work[c] += workOf(ps, (int) path.size(), S);
                }
            }
            printf(" %6.1f %6.1f |", len / samples, levels / samples);
            for (int c = 0; c < 2; c++)
                printf(" %6.1f %5.1f %5.2fx |", phases[c] / samples, launches[c] / samples, work[c] / samples);
            printf("\n");
        }
    }
}

double timeCalls(const Instance& in, const std::vector<int>& ops, int count, int reps) {
    beagleUpdatePartials(in.id, (const BeagleOperation*) ops.data(), count, BEAGLE_OP_NONE); // schedule, buffers
    double best = 1e300;
    for (int r = 0; r < reps; r++) {
        const auto start = std::chrono::steady_clock::now();
        beagleUpdatePartials(in.id, (const BeagleOperation*) ops.data(), count, BEAGLE_OP_NONE);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        best = std::min(best, us);
    }
    return best;
}

void bench() {
    const int n = gOpt.n > 0 ? gOpt.n : 1000;
    const int patterns = gOpt.patterns > 0 ? gOpt.patterns : 100;
    const int S = gOpt.states, C = gOpt.categories;
    const char* shapes[] = {"balanced", "random", "serial", "pectinate"};
    printf("CPU, double, S %d, C %d, P %d, n %d; minimum over %d calls, microseconds per updatePartials (scale "
           "writes). Threads: BEAGLE_CONTRACT_THREADS (rake, contract) or beagleSetCPUThreadCount (given-T). "
           "Contraction with minimum chain %s.\n\n", S, C, patterns, n, gOpt.reps, gOpt.minChain.c_str());
    std::vector<int> threadCounts = {1};
    for (int th = 2; th <= gOpt.threads; th *= 2)
        threadCounts.push_back(th);
    printf("%-10s %-5s %7s %10s %10s", "shape", "what", "ops", "given", "given-T");
    for (int th : threadCounts)
        printf("  rake-%-3d contr-%-3d", th, th);
    printf("\n");
    for (const char* shape : shapes) {
        Tree t = makeTree(shape, n);
        Model m(S, C);
        std::vector<std::vector<int> > tipStates(n, std::vector<int>(patterns));
        for (auto& tip : tipStates)
            for (int& s : tip)
                s = uniformInt(S);
        std::vector<int> all;
        t.postOrder(t.root, all);
        std::vector<int> nodes(2 * n - 1);
        for (int v = 0; v < 2 * n - 1; v++)
            nodes[v] = v;
        // a path from a deepest tip
        int deepest = 0, depth = -1;
        for (int v = 0; v < n; v++) {
            const int d = (int) pathToRoot(t, v).size();
            if (d > depth) {
                depth = d;
                deepest = v;
            }
        }
        const std::vector<int> path = pathToRoot(t, deepest);
        const long long pref = BEAGLE_FLAG_PRECISION_DOUBLE | BEAGLE_FLAG_SCALING_MANUAL | BEAGLE_FLAG_SCALERS_RAW |
                               BEAGLE_FLAG_VECTOR_SSE;
        for (int which = 0; which < 2; which++) {
            const std::vector<int>& list = which == 0 ? all : path;
            const std::vector<int> ops = operationsFor(t, list, 1);
            auto run = [&](long long extra, const char* th, const char* mode, int cpuThreads) {
                Instance in = create(t, patterns, m, pref | extra, 0, th, mode);
                if (cpuThreads > 1)
                    beagleSetCPUThreadCount(in.id, cpuThreads);
                setData(in, tipStates);
                setMatrices(in, t, m, nodes);
                beagleUpdatePartials(in.id, (const BeagleOperation*) operationsFor(t, all, 1).data(),
                                     (int) all.size(), BEAGLE_OP_NONE);
                const double us = timeCalls(in, ops, (int) list.size(), gOpt.reps);
                beagleFinalizeInstance(in.id);
                return us;
            };
            printf("%-10s %-5s %7zu %10.1f %10.1f", shape, which == 0 ? "full" : "path", list.size(),
                   run(0, nullptr, nullptr, 1),
                   run(BEAGLE_FLAG_THREADING_CPP, nullptr, nullptr, gOpt.threads));
            for (int th : threadCounts) {
                const std::string ts = std::to_string(th);
                printf("  %8.1f %9.1f", run(BEAGLE_FLAG_PARALLELOPS_CONTRACT, ts.c_str(), "0", 1),
                       run(BEAGLE_FLAG_PARALLELOPS_CONTRACT, ts.c_str(), gOpt.minChain.c_str(), 1));
            }
            printf("\n");
            fflush(stdout);
        }
    }
}


// --tinygpu: the standard TinyGPU implementation against the contraction implementation's levels and phases
int findTinyGPUResource() {
    BeagleResourceList* list = beagleGetResourceList();
    for (int i = 0; list != NULL && i < list->length; i++)
        if (list->list[i].requiredFlags & BEAGLE_FLAG_FRAMEWORK_TINYGPU)
            return i;
    return -1;
}

double rootLogL(const Instance& in, const Tree& t) {
    return logL(in, t, 1);
}

double elapsedUs(const std::chrono::steady_clock::time_point& start) {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
}

// BEAST's GPU order (REVERSE_LEVEL_ORDER): the operations by depth from the root, deepest first, post-order within a depth
std::vector<int> reverseLevelOrder(const Tree& t, const std::vector<int>& nodes) {
    std::vector<int> depth(2 * t.n - 1, 0), order;
    t.postOrder(t.root, order);
    for (auto it = order.rbegin(); it != order.rend(); ++it)   // parents before children
        if (*it != t.root)
            depth[*it] = depth[t.parent[*it]] + 1;
    std::vector<int> out = nodes;
    std::stable_sort(out.begin(), out.end(), [&](int a, int b) { return depth[a] > depth[b]; });
    return out;
}

int tinygpu() {
    const bool cpuOnly = gOpt.cpuOnly;
    const bool withCpu = gOpt.cpu || cpuOnly;
    const int resource = cpuOnly ? -1 : findTinyGPUResource();
    if (!cpuOnly && resource < 0) {
        printf("no TinyGPU resource\n");
        return 77;
    }
    const std::vector<int> nList = gOpt.nList.empty() ? std::vector<int>{100, 1000, 10000} : gOpt.nList;
    const std::vector<int> pList = gOpt.patternList.empty() ? std::vector<int>{100, 1000} : gOpt.patternList;
    const int C = gOpt.categories, S = 4;
    const std::string chain = gOpt.minChain;
    const bool read = (gOpt.scaling == "read");
    const bool levelOrder = (gOpt.order == "level");
    const long long pref = BEAGLE_FLAG_PRECISION_SINGLE | BEAGLE_FLAG_SCALING_MANUAL | BEAGLE_FLAG_SCALERS_RAW;
    const long long req = BEAGLE_FLAG_FRAMEWORK_TINYGPU;
    const long long cpuPref = BEAGLE_FLAG_PRECISION_DOUBLE | BEAGLE_FLAG_SCALING_MANUAL | BEAGLE_FLAG_SCALERS_RAW |
                              BEAGLE_FLAG_VECTOR_SSE;
    printf("%s; S %d, C %d; scale factors: %s; operations in %s. T_up (us): K calls and one root log likelihood, minus "
           "t_sync, per call; minimum over %d blocks. GPU, single precision: standard = TinyGPU-Single; levels = "
           "TinyGPU-Single-Contract, minimum chain 0; contract = minimum chain %s; fused = TinyGPU-Single-Fused. CPU, "
           "double precision, SSE: cpu1 = one thread; cpuT = BEAGLE_FLAG_THREADING_CPP with "
           "beagleSetCPUThreadCount(%d). cpu = the faster of the two. Checked against a CPU double reference.\n\n",
           cpuOnly ? "CPU only" : (std::string("TinyGPU resource ") + std::to_string(resource) + " (" +
                                   beagleGetResourceList()->list[resource].name + ")").c_str(),
           S, C, read ? "written by a full traversal, then read (as between BEAST's rescalings)" :
                        "written at every node", levelOrder ? "BEAST's GPU order (reverse level order)" : "post-order",
           gOpt.reps, chain.c_str(), gOpt.threads);
    if (gOpt.phased)
        printf("%-9s %6s %6s %-4s %6s | %9s %9s | %9s %9s | %6s %9s %9s | %6s %6s %9s %9s | %7s %7s %7s | %7s %s\n",
               "shape", "n", "P", "what", "ops", "cpu1", "cpuT", "standard", "fused", "levels", "T_up", "1-launch",
               "phases", "compr", "T_up", "1-launch", "1L/ph", "1L/fus", "best/cpu", "t_sync", "check");
    else
    printf("%-9s %6s %6s %-4s %6s | %9s %9s | %9s %9s | %6s %9s | %6s %6s %9s | %7s %7s %7s %7s | %7s %7s | %7s %s\n",
           "shape", "n", "P", "what", "ops", "cpu1", "cpuT", "standard", "fused", "levels", "T_up", "phases", "compr",
           "T_up", "c/std", "c/fus", "c/lvl", "c/cpu", "std/cpu", "fus/cpu", "t_sync", "check");
    fflush(stdout);
    int failures = 0;
    for (int P : pList) {
        for (int n : nList) {
            const std::vector<std::string> shapes = gOpt.shapes.empty() ?
                std::vector<std::string>{"balanced", "random", "serial", "pectinate"} : gOpt.shapes;
            for (const std::string& shapeName : shapes) {
                const char* shape = shapeName.c_str();
                Tree t = makeTree(shapeName, n);
                Model m(S, C);
                std::vector<std::vector<int> > tipStates(n, std::vector<int>(P));
                for (auto& tip : tipStates)
                    for (int& s : tip)
                        s = uniform() < 0.02 ? S : uniformInt(S);
                std::vector<int> all;
                t.postOrder(t.root, all);
                if (levelOrder)
                    all = reverseLevelOrder(t, all);
                std::vector<int> nodes(2 * n - 1);
                for (int v = 0; v < 2 * n - 1; v++)
                    nodes[v] = v;
                int deepest = 0, depth = -1;
                for (int v = 0; v < n; v++) {
                    const int d = (int) pathToRoot(t, v).size();
                    if (d > depth) {
                        depth = d;
                        deepest = v;
                    }
                }
                const std::vector<int> path = pathToRoot(t, deepest);
                const std::vector<int> allOps = operationsFor(t, all, 1);
                const std::vector<int> pathWriteOps = operationsFor(t, path, 1);

                Instance ref = create(t, P, m, cpuPref, 0);
                setData(ref, tipStates);
                setMatrices(ref, t, m, nodes);
                beagleUpdatePartials(ref.id, (const BeagleOperation*) allOps.data(), (int) all.size(), BEAGLE_OP_NONE);
                const double refLogL = rootLogL(ref, t);

                for (int which = 0; which < 2; which++) {
                    const std::vector<int>& list = which == 0 ? all : path;
                    const std::vector<int> ops = operationsFor(t, list, read ? 2 : 1);
                    const int count = (int) list.size();
                    beagle::contraction::Schedule levels, contract;
                    beagle::contraction::buildSchedule(ops.data(), count, BEAGLE_OP_COUNT, 0, levels);
                    beagle::contraction::buildSchedule(ops.data(), count, BEAGLE_OP_COUNT, atoi(chain.c_str()),
                                                       contract);
                    const int K = std::max(1, std::min(20, 2000 / count));
                    // 0 standard, 1 levels, 2 contract, 3 cpu1, 4 cpuT, 5 fused, 6 levels in one launch,
                    // 7 contract in one launch
                    double tUp[8] = {NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN}, tSyncAll = 0;
                    std::string verdict = "ok";
                    for (int v = 0; v < 8; v++) {
                        const bool gpu = (v < 3 || v >= 5);
                        if ((gpu && cpuOnly) || (v == 3 || v == 4 ? !withCpu : false) || (v == 5 && !gOpt.fused) ||
                            (v >= 6 && !gOpt.phased))
                            continue;
                        Instance in;
                        if (gpu) {
                            const bool contraction = (v == 1 || v == 2 || v >= 6);
                            const char* minChain = (v == 1 || v == 6) ? "0" : chain.c_str();
                            const long long extra = v == 5 ? BEAGLE_FLAG_PARALLELOPS_FUSED :
                                                    (contraction ? BEAGLE_FLAG_PARALLELOPS_CONTRACT : 0);
                            if (v >= 6)
                                setenv("BEAGLE_CONTRACT_FUSED", "1", 1);
                            else
                                unsetenv("BEAGLE_CONTRACT_FUSED");
                            in = create(t, P, m, pref, req | extra, nullptr, contraction ? minChain : nullptr,
                                        resource);
                            unsetenv("BEAGLE_CONTRACT_FUSED");
                            const char* expected = v == 0 ? "TinyGPU-Single" :
                                                   (v == 5 ? "TinyGPU-Single-Fused" : "TinyGPU-Single-Contract");
                            if (in.id < 0 || in.impl != expected) {
                                verdict = "unavailable(" + std::to_string(v) + ":" + std::to_string(in.id) + ")";
                                if (in.id >= 0)
                                    beagleFinalizeInstance(in.id);
                                failures++;
                                continue;
                            }
                        } else {
                            in = create(t, P, m, cpuPref | (v == 4 ? BEAGLE_FLAG_THREADING_CPP : 0), 0);
                            if (in.id >= 0 && v == 4)
                                beagleSetCPUThreadCount(in.id, gOpt.threads);
                        }
                        setData(in, tipStates);
                        setMatrices(in, t, m, nodes);
                        // the factors written, then (path) the path recomputed; in read mode the timed calls read them
                        beagleUpdatePartials(in.id, (const BeagleOperation*) allOps.data(), (int) all.size(),
                                             BEAGLE_OP_NONE);
                        if (which == 1)
                            beagleUpdatePartials(in.id, (const BeagleOperation*) pathWriteOps.data(), count,
                                                 BEAGLE_OP_NONE);
                        if (read)
                            beagleUpdatePartials(in.id, (const BeagleOperation*) ops.data(), count, BEAGLE_OP_NONE);
                        const double l = rootLogL(in, t);
                        const double dp = partialsDifference(ref, in, t, P, S, C);
                        if (!(std::fabs(l - refLogL) <= 2e-5 * std::fabs(refLogL) + 1e-2 && dp < 1e-3)) {
                            char why[160];
                            snprintf(why, sizeof(why), "FAIL(%d: logL %.4f vs %.4f, partials %.2e)", v, l, refLogL, dp);
                            verdict = why;
                            failures++;
                        }
                        double tSync = 1e300, best = 1e300;
                        for (int r = 0; r < gOpt.reps; r++) {
                            auto s0 = std::chrono::steady_clock::now();
                            rootLogL(in, t);
                            tSync = std::min(tSync, elapsedUs(s0));
                        }
                        for (int r = 0; r < gOpt.reps; r++) {
                            auto s0 = std::chrono::steady_clock::now();
                            for (int k = 0; k < K; k++)
                                beagleUpdatePartials(in.id, (const BeagleOperation*) ops.data(), count, BEAGLE_OP_NONE);
                            rootLogL(in, t);
                            best = std::min(best, elapsedUs(s0));
                        }
                        tUp[v] = (best - tSync) / K;
                        if (gpu)
                            tSyncAll = std::max(tSyncAll, tSync);
                        beagleFinalizeInstance(in.id);
                    }
                    const double bestCpu = std::fmin(tUp[3], tUp[4]);
                    if (gOpt.phased) {
                        const double perPhase = std::fmin(tUp[1], tUp[2]), oneLaunch = std::fmin(tUp[6], tUp[7]);
                        double best = NAN;
                        for (int v : {0, 1, 2, 5, 6, 7})
                            best = std::fmin(best, tUp[v]);
                        printf("%-9s %6d %6d %-4s %6d | %9.1f %9.1f | %9.1f %9.1f | %6d %9.1f %9.1f | %6d %6d %9.1f "
                               "%9.1f | %6.2fx %6.2fx %6.2fx | %7.1f %s\n",
                               shape, n, P, which == 0 ? "full" : "path", count, tUp[3], tUp[4], tUp[0], tUp[5],
                               levels.phaseCount(), tUp[1], tUp[6], contract.phaseCount(), contract.compressCount,
                               tUp[2], tUp[7], perPhase / oneLaunch, tUp[5] / oneLaunch, bestCpu / best, tSyncAll,
                               verdict.c_str());
                        fflush(stdout);
                        continue;
                    }
                    printf("%-9s %6d %6d %-4s %6d | %9.1f %9.1f | %9.1f %9.1f | %6d %9.1f | %6d %6d %9.1f | %6.2fx "
                           "%6.2fx %6.2fx %6.2fx | %6.2fx %6.2fx | %7.1f %s\n",
                           shape, n, P, which == 0 ? "full" : "path", count, tUp[3], tUp[4], tUp[0], tUp[5],
                           levels.phaseCount(), tUp[1], contract.phaseCount(), contract.compressCount, tUp[2],
                           tUp[0] / tUp[2], tUp[5] / tUp[2], tUp[1] / tUp[2], bestCpu / tUp[2], bestCpu / tUp[0],
                           bestCpu / tUp[5], tSyncAll, verdict.c_str());
                    fflush(stdout);
                }
                beagleFinalizeInstance(ref.id);
            }
        }
    }
    printf("%s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
} // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() { return i + 1 < argc ? argv[++i] : (char*) "0"; };
        if (a == "--check" || a == "--stats" || a == "--bench" || a == "--tinygpu")
            gOpt.mode = a.substr(2);
        else if (a == "--n")
            gOpt.nList.push_back(gOpt.n = atoi(next()));
        else if (a == "--patterns")
            gOpt.patternList.push_back(gOpt.patterns = atoi(next()));
        else if (a == "--categories")
            gOpt.categories = atoi(next());
        else if (a == "--states")
            gOpt.states = atoi(next());
        else if (a == "--threads")
            gOpt.threads = atoi(next());
        else if (a == "--reps")
            gOpt.reps = atoi(next());
        else if (a == "--shape")
            gOpt.shapes.push_back(next());
        else if (a == "--scaling")
            gOpt.scaling = next();
        else if (a == "--order")
            gOpt.order = next();
        else if (a == "--cpu")
            gOpt.cpu = true;
        else if (a == "--cpu-only")
            gOpt.cpuOnly = true;
        else if (a == "--fused")
            gOpt.fused = true;
        else if (a == "--phased")
            gOpt.phased = true;
        else if (a == "--min-chain")
            gOpt.minChain = next();
        else if (a == "--seed")
            gOpt.seed = (unsigned) atoi(next());
        else {
            fprintf(stderr, "unknown option %s\n", a.c_str());
            return 2;
        }
    }
    gRng.seed(gOpt.seed);
    if (gOpt.mode == "stats") {
        stats();
        return 0;
    }
    if (gOpt.mode == "tinygpu")
        return tinygpu();
    if (gOpt.mode == "bench") {
        bench();
        return 0;
    }
    return check();
}
