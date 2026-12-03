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
 *             (root log likelihood; every internal partials buffer normalized per pattern) and timed per call as below.
 *             --n and --patterns repeat; default sweep n 100, 1000, 10000 by P 100, 1000; --shape (repeats) limits the tree shapes.
 *             --cpu adds BEAGLE's CPU (double, SSE) on one thread and on --threads threads (BEAGLE_FLAG_THREADING_CPP),
 *             --cpu-only runs only those (no TinyGPU resource needed); --fused adds TinyGPU-Single-Fused (one
 *             launch per call; a BUILD_FUSED build); --phased adds the levels and contraction schedules each in one
 *             launch of kernelContractFused (BEAGLE_CONTRACT_FUSED=1); --scaling read times calls that read the
 *             factors a full traversal wrote (BEAST between rescalings), --order level passes the operations in BEAST's
 *             GPU order (reverse level order, so BEAGLE's multigrid batches them). The trees and data depend only on
 *             --seed and the loop, so a --cpu-only run reproduces a TinyGPU run's (and contractiongpu's) exactly.
 *             Exits 77 without a TinyGPU resource.
 *
 * The timed calls of --bench and --tinygpu follow BEAST: every call writes each node it recomputes into the node's other
 * buffer (as BEAST's BufferIndexHelper flips), so successive lists differ; the path updates are of random branches, so
 * their shape differs as well. --lists repeat restores one unchanging list per row (the schedule and its uploaded table
 * are then kept from call to call, so host work is not timed). --tinygpu prints two rows: "latency" is one call and one
 * root log likelihood, minus t_sync, per call; "pipelined" queues a whole cycle of calls before one log likelihood.
 *
 *   --tinygpu --replay FILE (repeats): instead of synthetic trees, the operation lists a BEAST run issued (recorded by a
 *             scratch BEAGLE, contraction-results/real-beast/beagle-oplog.patch), in their recorded order, from a full
 *             traversal (a rescaling one if the lists use scale factors) on; --calls K calls (default 1000), --categories C.
 *             The data are random and mostly missing (98%), every matrix is the same; the lists are BEAST's. Per call: the call and one root
 *             log likelihood, minus t_sync, the minimum over --reps passes; totals and means for full traversals and paths.
 *             Every buffer the lists write is checked against a CPU double reference at the end of the last pass.
 *
 *   --tinygpu --gradient --replay FILE (repeats): the gradient evaluations of a recorded HMC run. Each is a full post-order
 *             list and the pre-order list that followed it; per evaluation, the post-order call, the upload of the root's
 *             pre-order partials, the pre-order call and the edge derivatives (the sums only), timed one by one (each call with one
 *             root log likelihood, minus t_sync) and together, the three as BEAST issues them. Scale factors are not used. Every
 *             pre-order partials buffer (of every evaluation, within 256 MB) is checked against a CPU double reference, and the fused implementation against the standard one
 *             bit for bit, with the derivative sums. --framework opencl runs it on the first OpenCL GPU, --double in double
 *             precision. --poison first fills the GPU memory each instance will get with NaN, through a larger instance that is
 *             then finalized, so that a value read before it is written shows. Without --replay: synthetic trees of --n
 *             tips (default 40), every shape, a third of the tips as partials.
 *
 *   --tinygpu --ct-variants LIST: after each row pair, one "ct" row per kernelsContractionThreads.cu variant (TinyGPU AMD's
 *             CONTRACT_ HSACOs; BeagleGPUContractImpl's BEAGLE_CONTRACT_KERNEL), on the same calls and data, checked and
 *             timed as the other kinds: LIST is variant suffixes (s<tps>c<tpc>k<cats>i<scaleIn>[w], comma-separated) or all
 *             (the 45 of kernels/contract_threads_variants.txt without shared w). --ct-launch one,split (default one), --ct-block 64,128,256
 *             (default 128), --ct-noscale 1,0 (--scaling none only; default 1: the NoScale kernels), --ct-sched
 *             levels,contract (default both: minimum chain 0 and --min-chain) each take a list, and a run covers their
 *             product. --ct-poison 0 skips filling each ct instance's partials with a sentinel and zeroing its scale factors
 *             before its first call (default 1, so a kernel that writes nothing fails instead of passing on what an earlier
 *             instance left in the same GPU memory). --skip LIST leaves kinds out (nan in their columns): standard, levels,
 *             contract, cpu1, cpuT, fused, levels1L, contr1L, ctlevels, ctcontract, each optionally kind@N (only at n >= N).
 *             --scaling none: no scale factors (every call SCALE_NONE; the priming traversal too); single precision
 *             underflows from about 35 tips on (serial: 20), so a (buffer, pattern) whose largest partial is below 1e-30 in a
 *             CPU double reference without factors is not compared, and the log likelihood only when none was (ct rows:
 *             ok(uf=K), K the pairs not compared; at P 1000 none is below it up to n 28, serial 16); a partial that is not
 *             finite fails, compared or not.
 *             ct row: ct scal shape n P what ops sched kernel launch block noscale phases lat pipe t_sync old_lat old/lat check
 *             (old_lat: the old kernel's lat on the same schedule in this row's group; check without spaces).
 *
 * Options: --n N, --patterns P, --categories C, --states S, --threads T, --reps R, --min-chain K (bench, tinygpu),
 * --seed X. --expand (tinygpu, replay): contraction instances fill in the nodes compression removed
 * (BEAGLE_FLAG_CONTRACT_EXPAND); without it their buffers are not checked where they are not filled in (path updates,
 * and the removed nodes of full traversals). BEAGLE_CONTRACT_PARTIAL=1 in the environment: partial rake instead of
 * the rake of whole nodes (the default). --check covers both rakes, with and without expansion.
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <functional>
#include <map>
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
    std::string scaling = "write";         // --scaling write|read|none (--tinygpu)
    std::string order = "postorder";       // --order postorder|level (--tinygpu: level = BEAST's GPU order)
    bool cpu = false, cpuOnly = false;     // --cpu, --cpu-only (--tinygpu)
    bool fused = false;                    // --fused (--tinygpu: TinyGPU-Single-Fused, a BUILD_FUSED build)
    bool phased = false;                   // --phased (--tinygpu: levels and contraction in one launch each)
    bool repeat = false;                   // --lists repeat: one unchanging list per row (see above)
    int categories = 4;
    int states = 4;
    int threads = 4;
    int reps = 20;
    std::string minChain = "8";
    unsigned seed = 1234;
    std::vector<int> kinds;                // --kinds LIST: the replay variants to run (default all)
    std::string dump;                      // --dump FILE: per-call times of the fused kernel and of its level path (--replay)
    std::vector<std::string> replayFiles;  // --replay
    int calls = 1000;                      // --calls
    bool gradient = false;                 // --gradient (with --replay)
    std::string framework = "tinygpu";     // --framework tinygpu|opencl (--gradient)
    bool dbl = false;                      // --double (--gradient)
    bool poison = false;                   // --poison (--gradient)
    bool expand = false;                   // --expand (tinygpu, replay): BEAGLE_FLAG_CONTRACT_EXPAND
    std::vector<std::string> ctVariants;   // --ct-variants (tinygpu): BEAGLE_CONTRACT_KERNEL values
    std::vector<std::string> ctLaunch{"one"}, ctBlock{"128"}, ctNoScale{"1"}, ctSched{"levels", "contract"};
    bool ctPoison = true;                  // --ct-poison 0|1
    std::map<std::string, int> skip;       // --skip: kind -> the smallest n it is skipped at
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
    in.id = beagleCreateInstance(t.n, 2 * (t.n - 1), t.n, m.states, patterns, 1, 2 * t.n - 1, m.categories, t.n,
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

// the root log likelihood with the cumulative scale buffer n - 1 rebuilt from every internal node's factors (rebuild)
double logL(const Instance& in, const Tree& t, int scaling, int root = -1, bool rebuild = true) {
    const int cumulative = t.n - 1;
    int cumulativeIndex = BEAGLE_OP_NONE;
    if (scaling != 0 && !rebuild)
        cumulativeIndex = cumulative;
    else if (scaling != 0) {
        std::vector<int> scales(t.n - 1);
        for (int i = 0; i < t.n - 1; i++)
            scales[i] = i;
        beagleResetScaleFactors(in.id, cumulative);
        beagleAccumulateScaleFactors(in.id, scales.data(), t.n - 1, cumulative);
        cumulativeIndex = cumulative;
    }
    const int zero = 0;
    const int rootBuffer = root < 0 ? t.root : root;
    double out = 0;
    beagleCalculateRootLogLikelihoods(in.id, &rootBuffer, &zero, &zero, &cumulativeIndex, 1, &out);
    return out;
}

// the largest relative difference between the per-pattern normalized partials of the two instances; buffersA and
// buffersB: the buffer of each node in a and in b (empty: node v's is v). Infinite if any partial of either is not
// finite (std::max below would drop a NaN).
double partialsDifference(const Instance& a, const Instance& b, const Tree& t, int patterns, int states,
                          int categories, const std::vector<int>& buffersA = std::vector<int>(),
                          const std::vector<int>& buffersB = std::vector<int>(),
                          const std::vector<char>* skipB = nullptr,   // skipB: b's buffers not to compare
                          const Instance* unscaled = nullptr, double floor = 0,   // the (buffer, pattern)s whose largest
                          long* underflowed = nullptr) {   // partial in unscaled (on a's buffers) is below floor: not
                                                           // compared, counted
    const size_t size = (size_t) patterns * states * categories;
    std::vector<double> pa(size), pb(size), pu(unscaled != nullptr ? size : 0);
    double worst = 0;
    for (int v = t.n; v < 2 * t.n - 1; v++) {
        const int bufferB = buffersB.empty() ? v : buffersB[v];
        if (skipB != nullptr && bufferB < (int) skipB->size() && (*skipB)[bufferB])
            continue;
        beagleGetPartials(a.id, buffersA.empty() ? v : buffersA[v], BEAGLE_OP_NONE, pa.data());
        beagleGetPartials(b.id, bufferB, BEAGLE_OP_NONE, pb.data());
        if (unscaled != nullptr)
            beagleGetPartials(unscaled->id, buffersA.empty() ? v : buffersA[v], BEAGLE_OP_NONE, pu.data());
        for (int k = 0; k < patterns; k++) {
            double ma = 0, mb = 0, mu = 0;
            for (int c = 0; c < categories; c++)
                for (int s = 0; s < states; s++) {
                    const size_t x = ((size_t) c * patterns + k) * states + s;
                    if (!std::isfinite(pa[x]) || !std::isfinite(pb[x]))
                        return INFINITY;
                    ma = std::max(ma, pa[x]);
                    mb = std::max(mb, pb[x]);
                    if (unscaled != nullptr)
                        mu = std::max(mu, pu[x]);
                }
            if (unscaled != nullptr && mu < floor) {
                if (underflowed != nullptr)
                    (*underflowed)++;
                continue;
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

// The buffers of a run of calls as BEAST flips them: an internal node v is in buffer v or v + n - 1, and a call that
// recomputes it writes the other one. Tips are in buffer v.
struct Flips {
    const Tree& t;
    std::vector<char> flipped;
    explicit Flips(const Tree& tree) : t(tree), flipped(2 * tree.n - 1, 0) {}
    int buffer(int v) const { return v < t.n || !flipped[v] ? v : v + t.n - 1; }
    std::vector<int> buffers() const {
        std::vector<int> out(2 * t.n - 1);
        for (int v = 0; v < 2 * t.n - 1; v++)
            out[v] = buffer(v);
        return out;
    }
    // the operations that recompute nodes (children first), into each node's other buffer; scaling as operationsFor's
    std::vector<int> call(const std::vector<int>& nodes, int scaling) {
        for (int v : nodes)
            flipped[v] ^= 1;
        std::vector<int> ops;
        for (int v : nodes) {
            const int scale = v - t.n;
            ops.insert(ops.end(), {buffer(v), scaling == 1 ? scale : BEAGLE_OP_NONE, scaling == 2 ? scale : BEAGLE_OP_NONE,
                                   buffer(t.left[v]), t.left[v], buffer(t.right[v]), t.right[v]});
        }
        return ops;
    }
};

// The cycle of calls a run repeats, which starts and ends with every node in its own buffer (v): full traversals of
// nodes, or path updates of random branches, each forward and back. --lists repeat: the one list without flips.
struct Calls {
    std::vector<std::vector<int> > ops;
    std::vector<int> roots;        // the root's buffer after each call
    std::vector<int> midBuffers;   // the buffer of each node after the first half of the calls
    int half = 0;                  // the calls of the first half
    double meanOps = 0;
};

Calls makeCalls(const Tree& t, const std::vector<int>& nodes, bool path, int scaling, int branches) {
    Calls c;
    Flips flips(t);
    std::vector<std::vector<int> > nodeLists;
    if (path && !gOpt.repeat) {
        std::vector<int> picked;
        while ((int) picked.size() < std::min(branches, 2 * t.n - 2)) {
            const int v = uniformInt(2 * t.n - 1);
            if (v != t.root && std::find(picked.begin(), picked.end(), v) == picked.end())
                picked.push_back(v);
        }
        for (int v : picked)
            nodeLists.push_back(pathToRoot(t, v));
        c.half = (int) nodeLists.size();
        for (int i = c.half - 1; i >= 0; i--)
            nodeLists.push_back(nodeLists[i]);
    } else {
        nodeLists = gOpt.repeat ? std::vector<std::vector<int> >{nodes} : std::vector<std::vector<int> >{nodes, nodes};
        c.half = 1;
    }
    size_t ops = 0;
    for (size_t i = 0; i < nodeLists.size(); i++) {
        c.ops.push_back(gOpt.repeat ? operationsFor(t, nodeLists[i], scaling) : flips.call(nodeLists[i], scaling));
        c.roots.push_back(gOpt.repeat ? t.root : flips.buffer(t.root));
        ops += nodeLists[i].size();
        if ((int) i + 1 == c.half)
            c.midBuffers = gOpt.repeat ? std::vector<int>() : flips.buffers();
    }
    c.meanOps = (double) ops / nodeLists.size();
    return c;
}

int callOps(const std::vector<int>& ops) { return (int) ops.size() / BEAGLE_OP_COUNT; }

// the buffers of a call that hold no partials after it without expansion: those of the nodes compression removed
std::vector<char> removedBuffers(const std::vector<int>& ops, int minChain, bool partial) {
    std::vector<char> skip;
    beagle::contraction::Schedule s;
    if (minChain > 0 && beagle::contraction::buildSchedule(ops.data(), callOps(ops), BEAGLE_OP_COUNT, minChain, s,
                                                           false, partial))
        for (int u : s.removed) {
            const int buffer = ops[(size_t) u * BEAGLE_OP_COUNT];
            if (buffer >= (int) skip.size())
                skip.resize(buffer + 1, 0);
            skip[buffer] = 1;
        }
    return skip;
}

bool partialRake() {
    const char* partial = getenv("BEAGLE_CONTRACT_PARTIAL");
    return partial != NULL && atoi(partial) != 0;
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
              const char* minChain = "1", bool partial = true, bool expand = true) {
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
    setenv("BEAGLE_CONTRACT_PARTIAL", partial ? "1" : "0", 1);
    Instance b = create(t, patterns, m, pref | BEAGLE_FLAG_PARALLELOPS_CONTRACT | (expand ? BEAGLE_FLAG_CONTRACT_EXPAND : 0),
                        0, "3", minChain);
    unsetenv("BEAGLE_CONTRACT_PARTIAL");
    // without expansion the removed nodes' buffers hold no partials: full traversals only, without those buffers
    const bool removes = !expand && atoi(minChain) > 0;
    std::vector<char> skip;
    char variant[32];
    snprintf(variant, sizeof(variant), "%s%s", partial ? "partial" : "whole", expand ? "+expand" : "");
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
        const double dp = partialsDifference(a, b, t, patterns, states, categories, std::vector<int>(),
                                             std::vector<int>(), &skip);
        const double tol = 1e-9 * std::max(1.0, std::fabs(la));
        snprintf(label, sizeof(label), "%-9s n %4d S %2d scaling %d chain %s %-14s %-22s %-5s logL %.10f vs %.10f, "
                 "partials %.2e", shape.c_str(), n, states, scaling, minChain, variant, b.impl.c_str(), what, la, lb, dp);
        const bool ok = std::fabs(la - lb) <= tol && dp <= 1e-9 && std::isfinite(la);
        report(ok, label);
        return ok;
    };

    // write mode writes the factors first; read mode then reads them (each instance its own)
    const int firstScaling = scaling == 2 ? 1 : scaling;
    std::vector<int> ops = operationsFor(t, all, firstScaling);
    for (const Instance* in : {&a, &b})
        beagleUpdatePartials(in->id, (const BeagleOperation*) ops.data(), (int) all.size(), BEAGLE_OP_NONE);
    if (removes)
        skip = removedBuffers(ops, atoi(minChain), partial);
    bool ok = compare("full");
    if (removes && scaling == 2) {   // the factors the full traversal wrote, read by another
        ops = operationsFor(t, all, 2);
        for (const Instance* in : {&a, &b})
            beagleUpdatePartials(in->id, (const BeagleOperation*) ops.data(), (int) all.size(), BEAGLE_OP_NONE);
        ok = compare("read") && ok;
    }

    for (int update = 0; update < (removes ? 0 : 6); update++) {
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
    // calls as BEAST makes them: every call writes the recomputed nodes' other buffers, path updates of random branches
    // (the shape of the list changes) and full traversals (it does not)
    if (!removes) {
        Flips flips(t);
        for (int call = 0; call < 6; call++) {
            std::vector<int> nodes;
            if (call % 3 == 2) {
                nodes = all;
            } else {
                int v;
                do {
                    v = uniformInt(2 * n - 1);
                } while (v == t.root);
                t.length[v] *= 0.5 + uniform();
                for (const Instance* in : {&a, &b})
                    setMatrices(*in, t, m, {v});
                nodes = pathToRoot(t, v);
            }
            ops = flips.call(nodes, scaling);
            for (const Instance* in : {&a, &b})
                beagleUpdatePartials(in->id, (const BeagleOperation*) ops.data(), callOps(ops), BEAGLE_OP_NONE);
            const int root = flips.buffer(t.root);
            const double la = logL(a, t, scaling, root), lb = logL(b, t, scaling, root);
            const std::vector<int> buffers = flips.buffers();
            const double dp = partialsDifference(a, b, t, patterns, states, categories, buffers, buffers);
            snprintf(label, sizeof(label), "%-9s n %4d S %2d scaling %d chain %s %-14s %-22s flip call %d logL %.10f vs "
                     "%.10f, partials %.2e", shape.c_str(), n, states, scaling, minChain, variant, b.impl.c_str(), call,
                     la, lb, dp);
            const bool good = std::fabs(la - lb) <= 1e-9 * std::max(1.0, std::fabs(la)) && dp <= 1e-9 &&
                              std::isfinite(la);
            report(good, label);
            ok = ok && good;
        }
    }
    // the cumulative scale buffer passed to updatePartials itself
    if (scaling == 1) {
        ops = operationsFor(t, all, 1);
        for (const Instance* in : {&a, &b})
            beagleUpdatePartials(in->id, (const BeagleOperation*) ops.data(), (int) all.size(), BEAGLE_OP_NONE);
        const int cumulative = t.n - 1;
        double outA = 0, outB = 0;
        const int zero = 0;
        for (const Instance* in : {&a, &b}) {
            beagleResetScaleFactors(in->id, cumulative);
            beagleUpdatePartials(in->id, (const BeagleOperation*) ops.data(), (int) all.size(), cumulative);
        }
        beagleCalculateRootLogLikelihoods(a.id, &t.root, &zero, &zero, &cumulative, 1, &outA);
        beagleCalculateRootLogLikelihoods(b.id, &t.root, &zero, &zero, &cumulative, 1, &outB);
        snprintf(label, sizeof(label), "%-9s n %4d S %2d chain %s %-14s %-22s cumulative in updatePartials: %.10f vs %.10f",
                 shape.c_str(), n, states, minChain, variant, b.impl.c_str(), outA, outB);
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
    // the rake of whole nodes with expansion (as before partial rake), partial rake with and without expansion
    const bool variants[3][2] = {{false, true}, {true, true}, {true, false}};
    for (const auto& variant : variants) {
        const bool partial = variant[0], expand = variant[1];
        for (long long vector : {(long long) BEAGLE_FLAG_VECTOR_NONE, (long long) BEAGLE_FLAG_VECTOR_SSE}) {
            for (int states : {4, 20}) {
                for (const char* shape : shapes) {
                    for (int n : {2, 3, 5, 17, 64}) {
                        for (int scaling : {0, 1, 2}) {
                            for (const char* minChain : {"1", "0", "3"})
                                checkOne(shape, n, states, states == 4 ? 37 : 11, scaling, vector, minChain, partial,
                                         expand);
                        }
                    }
                }
            }
        }
        // underflow without scaling factors would make these fail: a deep tree with many sites
        checkOne("pectinate", 1500, 4, 64, 1, BEAGLE_FLAG_VECTOR_NONE, "1", partial, expand);
        checkOne("pectinate", 1500, 4, 64, 2, BEAGLE_FLAG_VECTOR_SSE, "1", partial, expand);
        checkOne("serial", 1000, 4, 64, 1, BEAGLE_FLAG_VECTOR_SSE, "1", partial, expand);
    }
    printf("%s (%d failures)\n", gFailures ? "FAILED" : "PASSED", gFailures);
    return gFailures ? 1 : 0;
}

// work per pattern and category, in multiply-adds: a node step 2 S^2 (+ S), a compress S^3 + 2 S^2
double workOf(const beagle::contraction::Schedule& s, int count, int S) {
    using namespace beagle::contraction;
    double w = 0;
    for (const auto& st : s.steps) {
        const double first = st.child[0].edge.kind == EDGE_IDENTITY ? 0.0 : (double) S * S;   // E_0 L_0 (identity: h)
        if (st.kind == STEP_COMPRESS)
            w += (double) S * S * S + S * S + first;
        else if (st.kind == STEP_HALF)
            w += first;
        else
            w += first + (double) S * S + S;
    }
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

// the mean over a cycle of calls (the CPU is synchronous), the best cycle of reps
double timeCalls(const Instance& in, const Calls& calls, int reps) {
    auto cycle = [&]() {
        for (const std::vector<int>& ops : calls.ops)
            beagleUpdatePartials(in.id, (const BeagleOperation*) ops.data(), callOps(ops), BEAGLE_OP_NONE);
    };
    cycle(); // buffers
    double best = 1e300;
    for (int r = 0; r < reps; r++) {
        const auto start = std::chrono::steady_clock::now();
        cycle();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        best = std::min(best, us / calls.ops.size());
    }
    return best;
}

void bench() {
    const int n = gOpt.n > 0 ? gOpt.n : 1000;
    const int patterns = gOpt.patterns > 0 ? gOpt.patterns : 100;
    const int S = gOpt.states, C = gOpt.categories;
    const char* shapes[] = {"balanced", "random", "serial", "pectinate"};
    printf("CPU, double, S %d, C %d, P %d, n %d; minimum over %d calls, microseconds per updatePartials (scale "
           "writes; mean over a cycle of calls whose buffers flip and, for path updates, whose branches change). Threads: "
           "BEAGLE_CONTRACT_THREADS (rake, contract) or beagleSetCPUThreadCount (given-T). "
           "Contraction with minimum chain %s, %s rake, %s.\n\n", S, C, patterns, n, gOpt.reps, gOpt.minChain.c_str(),
           partialRake() ? "partial" : "whole-node", gOpt.expand ? "with expansion" : "without expansion");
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
            const Calls calls = makeCalls(t, list, which == 1, 1, 8);
            auto run = [&](long long extra, const char* th, const char* mode, int cpuThreads) {
                Instance in = create(t, patterns, m, pref | extra, 0, th, mode);
                if (cpuThreads > 1)
                    beagleSetCPUThreadCount(in.id, cpuThreads);
                setData(in, tipStates);
                setMatrices(in, t, m, nodes);
                beagleUpdatePartials(in.id, (const BeagleOperation*) operationsFor(t, all, 1).data(),
                                     (int) all.size(), BEAGLE_OP_NONE);
                const double us = timeCalls(in, calls, gOpt.reps);
                beagleFinalizeInstance(in.id);
                return us;
            };
            printf("%-10s %-5s %7.1f %10.1f %10.1f", shape, which == 0 ? "full" : "path", calls.meanOps,
                   run(0, nullptr, nullptr, 1),
                   run(BEAGLE_FLAG_THREADING_CPP, nullptr, nullptr, gOpt.threads));
            for (int th : threadCounts) {
                const std::string ts = std::to_string(th);
                const long long contract = BEAGLE_FLAG_PARALLELOPS_CONTRACT | (gOpt.expand ? BEAGLE_FLAG_CONTRACT_EXPAND : 0);
                printf("  %8.1f %9.1f", run(contract, ts.c_str(), "0", 1),
                       run(contract, ts.c_str(), gOpt.minChain.c_str(), 1));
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

// --skip: whether kind is left out at n tips
bool skipped(const std::string& kind, int n) {
    auto it = gOpt.skip.find(kind);
    return it != gOpt.skip.end() && n >= it->second;
}

// --ct-variants all: the kernelsContractionThreads.cu variants of kernels/contract_threads_variants.txt without shared w
// ('w'), in its order
std::vector<std::string> allThreadVariants() {
    std::vector<std::string> list;
    for (int tps : {1, 2, 4})
        for (int tpc : {1, 4, 16})
            for (int cats : {0, 1, 2})
                for (int scaleIn : {0, 1})
                    if (!(scaleIn && cats == 1))
                        list.push_back("s" + std::to_string(tps) + "c" + std::to_string(tpc) + "k" + std::to_string(cats) +
                                       "i" + std::to_string(scaleIn));
    return list;
}

// runs f with the environment variables set (a null value unsets one), then restores what the environment had
void withEnv(const std::vector<std::pair<const char*, const char*> >& vars, const std::function<void()>& f) {
    std::vector<std::pair<bool, std::string> > saved;
    for (const auto& v : vars) {
        const char* old = getenv(v.first);
        saved.push_back({old != NULL, old != NULL ? old : ""});
        if (v.second != NULL)
            setenv(v.first, v.second, 1);
        else
            unsetenv(v.first);
    }
    f();
    for (size_t i = 0; i < vars.size(); i++) {
        if (saved[i].first)
            setenv(vars[i].first, saved[i].second.c_str(), 1);
        else
            unsetenv(vars[i].first);
    }
}

// --ct-poison: before an instance's first call, every internal partials buffer (both of each node's) holds a sentinel and
// every scale buffer zeros, so that a kernel that writes nothing, or writes elsewhere, fails the checks instead of passing
// on the values an earlier instance left in the same GPU memory (composites are the implementation's own, not reached)
void poison(const Instance& in, const Tree& t, int patterns, int states, int categories) {
    const std::vector<double> sentinel((size_t) patterns * states * categories, 0.125);
    for (int b = t.n; b < 3 * t.n - 2; b++)
        beagleSetPartials(in.id, b, sentinel.data());
    for (int x = 0; x < t.n; x++)
        beagleResetScaleFactors(in.id, x);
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

// a recorded run of operation lists: tips, patterns, and consecutive lists of BEAGLE_OP_COUNT ints per operation
struct Replay {
    std::string name;
    int tips = 0, patterns = 0, matrices = 0, scales = 0;
    std::vector<std::vector<int> > lists;
    std::vector<int> roots;        // the buffer of the root after each list
    int full = 0;                  // lists of a full traversal
};

// reads <file> (records [1, instance, tips, partials, compact, states, patterns, matrices, categories, scales],
// [2, instance, call, count, cumulative, operations] for post-order lists, and 3 for pre-order lists, which are skipped),
// takes the instance with the most operations times patterns (a partition of a partitioned analysis), and keeps --calls
// consecutive calls from the first full traversal of the second half of the recorded calls (one that writes every node's
// scale factor, if the lists use factors)
bool readReplay(const std::string& file, Replay& r) {
    FILE* f = fopen(file.c_str(), "rb");
    if (!f)
        return false;
    r.name = file.substr(file.find_last_of('/') + 1);
    std::vector<int> v;
    std::map<int, std::vector<int> > info;
    std::map<int, std::vector<std::vector<int> > > lists;
    std::map<int, std::vector<int> > numbers;
    std::map<int, double> weight;
    int h;
    auto read = [&](int n) { v.resize(n); return fread(v.data(), sizeof(int), n, f) == (size_t) n; };
    while (fread(&h, sizeof(int), 1, f) == 1) {
        if (h == 1) {
            if (!read(9))
                break;
            info[v[0]] = v;
        } else {
            if (!read(4))
                break;
            const int instance = v[0], call = v[1], count = v[2];
            if (!read(count * BEAGLE_OP_COUNT))
                break;
            if (h == 3)
                continue;
            numbers[instance].push_back(call);
            lists[instance].push_back(v);
            weight[instance] += (double) count * info[instance][5];
        }
    }
    fclose(f);
    int pick = -1;
    for (const auto& w : weight)
        if (pick < 0 || w.second > weight[pick])
            pick = w.first;
    if (pick < 0)
        return false;
    r.tips = info[pick][1];
    r.patterns = info[pick][5];
    r.matrices = info[pick][6];
    r.scales = info[pick][8];
    const std::vector<std::vector<int> >& all = lists[pick];
    const std::vector<int>& calls = numbers[pick];
    auto isFull = [&](const std::vector<int>& ops, bool needWrites) {
        if (callOps(ops) < 0.9 * (r.tips - 1))
            return false;
        for (int u = 0; u < callOps(ops); u++)
            if (needWrites && ops[u * BEAGLE_OP_COUNT + 1] < 0)
                return false;
        return true;
    };
    bool scaled = false;
    for (const auto& ops : all)
        for (int u = 0; u < callOps(ops); u++)
            scaled = scaled || ops[u * BEAGLE_OP_COUNT + 1] >= 0 || ops[u * BEAGLE_OP_COUNT + 2] >= 0;
    // a full traversal in the second half that writes the factors, else one that does not (the priming passes have), else
    // one in the first half
    size_t start = all.size();
    for (int attempt = 0; attempt < 4 && start == all.size(); attempt++)
        for (size_t i = attempt < 2 ? all.size() / 2 : 0; i < all.size(); i++)
            if (isFull(all[i], scaled && attempt % 2 == 0)) {
                start = i;
                break;
            }
    if (start == all.size())
        return false;
    for (size_t i = start; i < all.size() && (int) r.lists.size() < gOpt.calls; i++) {
        if (i > start && calls[i] != calls[i - 1] + 1)   // the recording has a gap: the buffers would not be the recorded ones
            break;
        // the root: the one parent buffer no operation of the list reads
        std::vector<int> parents, children;
        for (int u = 0; u < callOps(all[i]); u++) {
            const int* op = all[i].data() + u * BEAGLE_OP_COUNT;
            parents.push_back(op[0]);
            children.push_back(op[3]);
            children.push_back(op[5]);
        }
        std::sort(children.begin(), children.end());
        int root = -1, roots = 0;
        for (int p : parents)
            if (!std::binary_search(children.begin(), children.end(), p)) {
                root = p;
                roots++;
            }
        if (roots != 1)
            return false;
        if (i == start || isFull(all[i], false))
            r.full++;
        r.lists.push_back(all[i]);
        r.roots.push_back(root);
    }
    r.full = 0;
    for (const auto& ops : r.lists)
        r.full += isFull(ops, false);
    return r.lists.size() > 1;
}

// --tinygpu --replay: the operation lists of a recorded BEAST run on every implementation
int replay(int resource, long long pref, long long req, long long cpuPref) {
    int failures = 0;
    const int S = gOpt.states, C = gOpt.categories;   // --states and --patterns: other data on the recorded lists
    for (const std::string& file : gOpt.replayFiles) {
        Replay r;
        if (!readReplay(file, r)) {
            printf("FAIL cannot replay %s\n", file.c_str());
            failures++;
            continue;
        }
        const int n = r.tips, P = gOpt.patternList.empty() ? r.patterns : gOpt.patterns, K = (int) r.lists.size();
        Model m(S, C);
        std::vector<std::vector<int> > tipStates(n, std::vector<int>(P));
        for (auto& tip : tipStates)
            for (int& s : tip)
                s = uniform() < 0.98 ? S : uniformInt(S);   // mostly missing: no underflow without factors, and no drift
                                                           // of the values against factors written for an earlier tree
        double meanOps = 0, opsFull = 0;
        for (const auto& ops : r.lists)
            meanOps += callOps(ops);
        meanOps /= K;
        // two traversals that fill both buffers of every node and every scale factor before the replay: a list reads the
        // buffers that BEAST's rejected proposals left current, which are from before the first list kept
        std::vector<int> scalesUsed;
        for (const auto& ops : r.lists)
            for (int u = 0; u < callOps(ops); u++)
                for (int w : {1, 2})
                    if (ops[u * BEAGLE_OP_COUNT + w] >= 0)
                        scalesUsed.push_back(ops[u * BEAGLE_OP_COUNT + w]);
        std::sort(scalesUsed.begin(), scalesUsed.end());
        scalesUsed.erase(std::unique(scalesUsed.begin(), scalesUsed.end()), scalesUsed.end());
        const std::vector<int>& first = r.lists[0];
        std::vector<int> prime[2];
        bool primed = (callOps(first) == n - 1);
        if (primed) {
            auto node = [&](int b) { return b < n + n - 1 ? b : b - (n - 1); };
            for (int f = 0; f < 2; f++)
                for (int u = 0; u < n - 1; u++) {
                    const int* op = first.data() + u * BEAGLE_OP_COUNT;
                    const int shift = f ? n - 1 : 0;
                    auto buffer = [&](int b) { const int v = node(b); return v < n ? v : v + shift; };
                    const int scale = scalesUsed.empty() ? BEAGLE_OP_NONE : scalesUsed[(u + f * (n - 1)) % scalesUsed.size()];
                    prime[f].insert(prime[f].end(), {buffer(op[0]), scale, BEAGLE_OP_NONE, buffer(op[3]), op[4],
                                                     buffer(op[5]), op[6]});
                }
        } else {
            printf("FAIL the first full traversal of %s has %d operations, not n - 1\n", r.name.c_str(), callOps(first));
            failures++;
            continue;
        }
        std::vector<char> isFullList(K);
        int writes = 0, reads = 0;
        for (int i = 0; i < K; i++) {
            const auto& ops = r.lists[i];
            isFullList[i] = callOps(ops) >= 0.9 * (n - 1);
            if (isFullList[i])
                opsFull += callOps(ops);
            bool w = false, rd = false;
            for (int u = 0; u < callOps(ops); u++) {
                w = w || ops[u * BEAGLE_OP_COUNT + 1] >= 0;
                rd = rd || ops[u * BEAGLE_OP_COUNT + 2] >= 0;
            }
            writes += w;
            reads += rd;
        }
        double levelPhases = 0, contractPhases = 0, fullLevels = 0, fullContract = 0;
        for (const auto& ops : r.lists) {
            beagle::contraction::Schedule levels, contract;
            beagle::contraction::buildSchedule(ops.data(), callOps(ops), BEAGLE_OP_COUNT, 0, levels);
            beagle::contraction::buildSchedule(ops.data(), callOps(ops), BEAGLE_OP_COUNT, atoi(gOpt.minChain.c_str()), contract);
            levelPhases += (double) levels.phaseCount() / K;
            contractPhases += (double) contract.phaseCount() / K;
            if (callOps(ops) >= 0.9 * (n - 1)) {
                fullLevels += levels.phaseCount();
                fullContract += contract.phaseCount();
            }
        }
        printf("replay %s n %d P %d C %d calls %d full %d (%.1f%% of ops) lists with writes %d reads %d mean ops %.1f | levels per "
               "call %.1f, contraction %.1f; per full traversal %.1f, %.1f | S %d\n", r.name.c_str(), n, P, C, K, r.full,
               100 * opsFull / std::max(1.0, meanOps * K), writes, reads, meanOps, levelPhases, contractPhases,
               r.full ? fullLevels / r.full : 0, r.full ? fullContract / r.full : 0, S);
        printf("%-4s %-9s | %10s %10s %10s | %10s %10s | %s\n", "", "variant", "mean us", "full us", "path us", "vs CPU", "vs fused",
               "check");
        const char* names[] = {"standard", "levels", "contract", "cpu1", "cpuT", "fused", "levels1L", "contr1L",
                               "cpuLevels", "cpuContr", "fusedLv", "fusedAuto"};
        // the instances in this order: CPU reference first (double, one thread)
        double cpuMean = NAN, fusedMean = NAN;
        Instance ref;
        auto setUp = [&](Instance& in) {
            for (int i = 0; i < n; i++)
                beagleSetTipStates(in.id, i, tipStates[i].data());
            // one matrix for every buffer: BEAST's flips put a branch's old and new matrix in two buffers, which differ little
            std::vector<double> p;
            m.matrices(0.1, p);
            for (int x = 0; x < r.matrices; x++)
                beagleSetTransitionMatrix(in.id, x, p.data(), 1.0);
        };
        std::vector<int> buffers;   // every buffer the lists write
        for (const auto& ops : r.lists)
            for (int u = 0; u < callOps(ops); u++)
                buffers.push_back(ops[u * BEAGLE_OP_COUNT]);
        std::sort(buffers.begin(), buffers.end());
        buffers.erase(std::unique(buffers.begin(), buffers.end()), buffers.end());
        // the reference copies at most 256 MB of partials: the first and evenly spaced others of the written buffers
        const size_t bytes = (size_t) P * S * C * sizeof(double);
        const size_t keep = std::max<size_t>(1, std::min(buffers.size(), (size_t) (256e6 / bytes)));
        std::vector<int> checked;
        for (size_t k = 0; k < keep; k++)
            checked.push_back(buffers[k * buffers.size() / keep]);
        std::vector<double> refPartials;
        // cpu1 (the reference), cpuT, the CPU's level schedule and contraction on --threads, fused, the other eGPU ones
        // --kinds gives the order (the CPU reference, 3, first): the GPU timings depend on it a little
        const std::vector<int> order = !gOpt.kinds.empty() ? gOpt.kinds : std::vector<int>{3, 4, 8, 9, 5, 10, 11, 0, 1, 2, 6, 7};
        std::vector<double> fusedTimes, levelTimes;   // --dump: the fused kernel's and its level path's per-call times
        for (int kind : order) {
            if (!gOpt.kinds.empty() && std::find(gOpt.kinds.begin(), gOpt.kinds.end(), kind) == gOpt.kinds.end())
                continue;
            const bool gpu = (kind < 3 || (kind >= 5 && kind < 8) || kind >= 10);
            const bool cpuContract = (kind == 8 || kind == 9), fusedKind = (kind == 5 || kind == 10 || kind == 11);
            if ((gpu && resource < 0) || ((kind == 4 || cpuContract) && !gOpt.cpu) || (fusedKind && !gOpt.fused) ||
                ((kind == 6 || kind == 7) && !gOpt.phased))
                continue;
            const std::string threadText = std::to_string(gOpt.threads);
            Instance in;
            BeagleInstanceDetails details;
            const char* minChain = (kind == 1 || kind == 6 || kind == 8) ? "0" : gOpt.minChain.c_str();
            if (fusedKind)   // the fused kernel alone, its level path forced, the choice it makes itself
                setenv("BEAGLE_FUSED_LEVELS", kind == 5 ? "0" : (kind == 10 ? "1" : "-1"), 1);
            else
                unsetenv("BEAGLE_FUSED_LEVELS");
            if (kind == 1 || kind == 2 || kind == 6 || kind == 7 || cpuContract)
                setenv("BEAGLE_CONTRACT_MIN_CHAIN", minChain, 1);
            else
                unsetenv("BEAGLE_CONTRACT_MIN_CHAIN");
            if (cpuContract)
                setenv("BEAGLE_CONTRACT_THREADS", threadText.c_str(), 1);
            else
                unsetenv("BEAGLE_CONTRACT_THREADS");
            if (kind == 6 || kind == 7)
                setenv("BEAGLE_CONTRACT_FUSED", "1", 1);
            else
                unsetenv("BEAGLE_CONTRACT_FUSED");
            const long long expandFlag = gOpt.expand ? BEAGLE_FLAG_CONTRACT_EXPAND : 0;
            const long long extra = fusedKind ? BEAGLE_FLAG_PARALLELOPS_FUSED :
                                    ((kind == 1 || kind == 2 || kind == 6 || kind == 7) ?
                                     BEAGLE_FLAG_PARALLELOPS_CONTRACT | expandFlag : 0);
            const long long cpuExtra = kind == 4 ? BEAGLE_FLAG_THREADING_CPP :
                                       (cpuContract ? BEAGLE_FLAG_PARALLELOPS_CONTRACT | expandFlag : 0);
            // without expansion a contraction instance's removed nodes hold no partials (and the paths read them)
            const bool unchecked = (kind == 2 || kind == 7 || kind == 9) && !gOpt.expand && atoi(minChain) > 0;
            in.id = beagleCreateInstance(n, 2 * (n - 1), n, S, P, 1, r.matrices, C, r.scales + 2, gpu ? &resource : NULL,
                                         gpu ? 1 : 0, gpu ? pref : cpuPref | cpuExtra,
                                         gpu ? req | extra : BEAGLE_FLAG_FRAMEWORK_CPU, &details);
            unsetenv("BEAGLE_CONTRACT_FUSED");
            unsetenv("BEAGLE_CONTRACT_MIN_CHAIN");
            unsetenv("BEAGLE_CONTRACT_THREADS");
            unsetenv("BEAGLE_FUSED_LEVELS");
            const std::string expected = kind == 0 ? "TinyGPU-Single" : (fusedKind ? "TinyGPU-Single-Fused" : "TinyGPU-Single-Contract");
            if (in.id < 0 || (gpu && std::string(details.implName) != expected)) {
                printf("FAIL %s unavailable (%d)\n", names[kind], in.id);
                failures++;
                continue;
            }
            if (kind == 4)
                beagleSetCPUThreadCount(in.id, gOpt.threads);
            std::vector<double> ones(P, 1.0);
            beagleSetCategoryRates(in.id, m.rates.data());
            beagleSetCategoryWeights(in.id, 0, m.weights.data());
            beagleSetStateFrequencies(in.id, 0, m.freqs.data());
            beagleSetPatternWeights(in.id, ones.data());
            setUp(in);
            std::vector<double> best(K, 1e300);
            const int zero = 0;
            auto call = [&](int i) {
                beagleUpdatePartials(in.id, (const BeagleOperation*) r.lists[i].data(), callOps(r.lists[i]), BEAGLE_OP_NONE);
            };
            auto logL = [&](int i) {
                double out = 0;
                const int none = BEAGLE_OP_NONE;
                beagleCalculateRootLogLikelihoods(in.id, &r.roots[i], &zero, &zero, &none, 1, &out);
                return out;
            };
            // both buffers of every node, then one pass to warm up, then the reference check
            for (int f = 0; f < 2; f++)
                beagleUpdatePartials(in.id, (const BeagleOperation*) prime[f].data(), n - 1, BEAGLE_OP_NONE);
            for (int i = 0; i < K; i++)
                call(i);
            logL(K - 1);
            double dp = 0;
            {
                std::vector<double> pa((size_t) P * S * C);
                for (size_t b = 0; b < checked.size(); b++) {
                    beagleGetPartials(in.id, checked[b], BEAGLE_OP_NONE, pa.data());
                    if (kind == 3) {
                        refPartials.insert(refPartials.end(), pa.begin(), pa.end());
                    } else {
                        const double* pr = refPartials.data() + b * pa.size();
                        for (int k = 0; k < P; k++) {
                            double ma = 0, mb = 0;
                            for (int c = 0; c < C; c++)
                                for (int s = 0; s < S; s++) {
                                    ma = std::max(ma, pr[((size_t) c * P + k) * S + s]);
                                    mb = std::max(mb, pa[((size_t) c * P + k) * S + s]);
                                }
                            for (int c = 0; c < C; c++)
                                for (int s = 0; s < S; s++) {
                                    const size_t x = ((size_t) c * P + k) * S + s;
                                    dp = std::max(dp, std::fabs((ma > 0 ? pr[x] / ma : pr[x]) - (mb > 0 ? pa[x] / mb : pa[x])));
                                }
                        }
                    }
                }
            }
            std::string verdict = kind == 3 ? "reference" : (unchecked ? "unchecked (no expansion)" : "ok");
            if (kind != 3 && !unchecked && !(dp < 2e-3)) {
                char why[64];
                snprintf(why, sizeof(why), "FAIL partials %.2e", dp);
                verdict = why;
                failures++;
            }
            double tSync = 1e300;
            for (int rep = 0; rep < gOpt.reps * 3; rep++) {
                auto s0 = std::chrono::steady_clock::now();
                logL(K - 1);
                tSync = std::min(tSync, elapsedUs(s0));
            }
            for (int rep = 0; rep < gOpt.reps; rep++) {
                for (int i = 0; i < K; i++) {
                    auto s0 = std::chrono::steady_clock::now();
                    call(i);
                    if (gpu)
                        logL(i);
                    best[i] = std::min(best[i], elapsedUs(s0));
                }
            }
            double sum = 0, sumFull = 0, sumPath = 0;
            int nFull = 0, nPath = 0;
            for (int i = 0; i < K; i++) {
                const double us = best[i] - (gpu ? tSync : 0);
                sum += us;
                if (isFullList[i]) {
                    sumFull += us;
                    nFull++;
                } else {
                    sumPath += us;
                    nPath++;
                }
            }
            const double mean = sum / K;
            if (kind == 3 || kind == 4)
                cpuMean = std::isnan(cpuMean) ? mean : std::min(cpuMean, mean);
            if (kind == 5) {
                fusedMean = mean;
                fusedTimes = best;
                for (double& x : fusedTimes)
                    x -= tSync;
            }
            if (kind == 10) {
                levelTimes = best;
                for (double& x : levelTimes)
                    x -= tSync;
            }
            printf("%-4s %-9s | %10.1f %10.1f %10.1f | %9.2fx %9.2fx | %s\n", "", names[kind], mean, nFull ? sumFull / nFull : 0,
                   nPath ? sumPath / nPath : 0, cpuMean / mean, fusedMean / mean, verdict.c_str());
            fflush(stdout);
            beagleFinalizeInstance(in.id);
        }
        if (!gOpt.dump.empty() && !fusedTimes.empty() && !levelTimes.empty()) {
            FILE* f = fopen(gOpt.dump.c_str(), "a");
            for (int i = 0; i < K; i++) {
                beagle::contraction::Schedule levels;
                beagle::contraction::buildSchedule(r.lists[i].data(), callOps(r.lists[i]), BEAGLE_OP_COUNT, 0, levels);
                fprintf(f, "%s,%d,%d,%d,%d,%d,%d,%.2f,%.2f\n", r.name.c_str(), n, P, C, callOps(r.lists[i]),
                        levels.phaseCount(), (int) isFullList[i], fusedTimes[i], levelTimes[i]);
            }
            fclose(f);
        }
    }
    printf("%s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}

// a recorded run's gradient evaluations: a full post-order list and the pre-order list that follows it
struct Gradients {
    std::string name;
    int tips = 0, partials = 0, patterns = 0, matrices = 0;
    std::vector<std::vector<int> > post, pre;
};

bool readGradients(const std::string& file, Gradients& g) {
    FILE* f = fopen(file.c_str(), "rb");
    if (!f)
        return false;
    g.name = file.substr(file.find_last_of('/') + 1);
    std::map<int, std::vector<int> > info, last;
    std::map<int, std::vector<std::pair<std::vector<int>, std::vector<int> > > > pairs;
    std::vector<int> v;
    int h;
    auto read = [&](int n) { v.resize(n); return fread(v.data(), sizeof(int), n, f) == (size_t) n; };
    while (fread(&h, sizeof(int), 1, f) == 1) {
        if (h == 1) {
            if (!read(9))
                break;
            info[v[0]] = v;
            continue;
        }
        if (!read(4))
            break;
        const int instance = v[0], count = v[2];
        if (!read(count * BEAGLE_OP_COUNT))
            break;
        if (h == 2) {
            last[instance] = v;
        } else {
            const std::vector<int>& post = last[instance];
            std::vector<int> written;   // the buffers the post-order list writes, which the pre-order list reads
            for (size_t u = 0; u < post.size(); u += BEAGLE_OP_COUNT)
                written.push_back(post[u]);
            std::sort(written.begin(), written.end());
            bool complete = callOps(post) == info[instance][1] - 1;
            for (int u = 0; complete && u < count; u++) {
                const int sibling = v[u * BEAGLE_OP_COUNT + 5];
                complete = sibling < info[instance][1] || std::binary_search(written.begin(), written.end(), sibling);
            }
            if (complete)
                pairs[instance].push_back({post, v});
        }
    }
    fclose(f);
    int pick = -1;
    double best = 0;
    for (const auto& x : pairs) {
        const double w = (double) x.second.size() * info[x.first][5];
        if (w > best) {
            best = w;
            pick = x.first;
        }
    }
    if (pick < 0)
        return false;
    g.tips = info[pick][1];
    g.partials = info[pick][2];
    g.patterns = info[pick][5];
    g.matrices = info[pick][6];
    const auto& all = pairs[pick];
    for (size_t i = all.size() / 2; i < all.size() && (int) g.pre.size() < gOpt.calls; i++) {
        g.post.push_back(all[i].first);
        g.pre.push_back(all[i].second);
        for (size_t u = 0; u < g.post.back().size(); u += BEAGLE_OP_COUNT)
            g.post.back()[u + 1] = g.post.back()[u + 2] = BEAGLE_OP_NONE;
    }
    return !g.pre.empty();
}

// one evaluation of a synthetic tree: tips 0..n-1, the post-order buffer of node v is v and its pre-order one 2n - 1 + v,
// its matrix v; the pre-order operations in a random order with parents before children
Gradients syntheticGradients(const std::string& shape, int n) {
    Gradients g;
    g.name = shape;
    g.tips = n;
    g.partials = 2 * (2 * n - 1);
    g.patterns = 100;
    g.matrices = 2 * n - 1;
    const Tree t = makeTree(shape, n);
    std::vector<int> post, pre, open;
    t.postOrder(t.root, post);
    g.post.push_back(operationsFor(t, post, 0));
    auto expand = [&](int v) {
        if (v >= n) {
            open.push_back(t.left[v]);
            open.push_back(t.right[v]);
        }
    };
    expand(t.root);
    while (!open.empty()) {
        std::swap(open[uniformInt((int) open.size())], open.back());
        const int v = open.back();
        open.pop_back();
        const int up = t.parent[v], sibling = t.left[up] == v ? t.right[up] : t.left[up];
        pre.insert(pre.end(), {2 * n - 1 + v, BEAGLE_OP_NONE, BEAGLE_OP_NONE, 2 * n - 1 + up, v, sibling, sibling});
        expand(v);
    }
    g.pre.push_back(pre);
    return g;
}

// the buffer a list reads but does not write, among the operations' first (post-order: the root's, read by none) buffers
int rootOf(const std::vector<int>& ops) {
    std::vector<int> children;
    for (size_t u = 0; u < ops.size(); u += BEAGLE_OP_COUNT) {
        children.push_back(ops[u + 3]);
        children.push_back(ops[u + 5]);
    }
    std::sort(children.begin(), children.end());
    for (size_t u = 0; u < ops.size(); u += BEAGLE_OP_COUNT)
        if (!std::binary_search(children.begin(), children.end(), ops[u]))
            return ops[u];
    return -1;
}

// --tinygpu --gradient --replay
int gradients() {
    const bool openCL = (gOpt.framework == "opencl");
    int resource = -1;
    if (openCL) {
        const BeagleResourceList* rl = beagleGetResourceList();
        for (int i = 0; i < rl->length && resource < 0; i++)
            if ((rl->list[i].supportFlags & BEAGLE_FLAG_FRAMEWORK_OPENCL) && (rl->list[i].supportFlags & BEAGLE_FLAG_PROCESSOR_GPU))
                resource = i;
    } else {
        resource = findTinyGPUResource();
    }
    if (resource < 0) {
        printf("no %s resource\n", gOpt.framework.c_str());
        return 77;
    }
    int failures = 0;
    const int S = gOpt.states, C = gOpt.categories;
    const long long transpose = BEAGLE_FLAG_PREORDER_TRANSPOSE_AUTO;
    const bool synthetic = gOpt.replayFiles.empty();
    const std::vector<std::string> sources = !synthetic ? gOpt.replayFiles : !gOpt.shapes.empty() ? gOpt.shapes :
        std::vector<std::string>{"balanced", "random", "serial", "pectinate"};
    for (const std::string& file : sources) {
        Gradients g;
        if (synthetic) {
            g = syntheticGradients(file, gOpt.n > 0 ? gOpt.n : 40);
        } else if (!readGradients(file, g)) {
            printf("FAIL no gradient evaluations in %s\n", file.c_str());
            failures++;
            continue;
        }
        const int n = g.tips, P = gOpt.patternList.empty() ? g.patterns : gOpt.patterns, K = (int) g.pre.size();
        const int compact = synthetic ? n - n / 3 : n;   // the tips after them have partials
        Model m(S, C);
        std::vector<std::vector<int> > tipStates(n, std::vector<int>(P));
        for (auto& tip : tipStates)
            for (int& x : tip)
                x = uniform() < (synthetic ? 0.9 : 0.98) ? S : uniformInt(S);   // mostly missing: no underflow without factors
        double preOps = 0, preLevels = 0;
        for (const auto& ops : g.pre) {
            preOps += (double) callOps(ops) / K;
            std::map<int, int> depth;
            int deepest = 0;
            for (size_t u = 0; u < ops.size(); u += BEAGLE_OP_COUNT)
                deepest = std::max(deepest, depth[ops[u]] = depth.count(ops[u + 3]) ? depth[ops[u + 3]] + 1 : 1);
            preLevels += (double) deepest / K;
        }
        printf("gradient %s n %d S %d P %d C %d evaluations %d pre-order ops %.1f levels %.1f\n", g.name.c_str(), n, S, P, C, K, preOps, preLevels);
        printf("     %-9s | %10s %10s %10s %10s %10s | %s\n", "variant", "post us", "root us", "pre us", "edges us", "gradient us", "check");
        const char* names[] = {"standard", "", "", "cpu1", "cpuT", "fused", "", "", "", "", "", "", "fusedPre"};
        const std::vector<int> order = !gOpt.kinds.empty() ? gOpt.kinds : std::vector<int>{3, 4, 0, 5, 12};
        std::vector<double> refPre, refSums, stdPre, stdSums;
        std::vector<double> rootPre((size_t) P * C * S);
        for (size_t x = 0; x < rootPre.size(); x++)
            rootPre[x] = m.freqs[x % S];
        for (int kind : order) {
            const bool gpu = (kind != 3 && kind != 4);
            if (kind == 4 && !gOpt.cpu)
                continue;
            setenv("BEAGLE_FUSED_LEVELS", kind == 5 ? "0" : "-1", 1);   // 5: fused, pre-order as the standard one; 12: level kernels
            const long long framework = gpu ? (openCL ? BEAGLE_FLAG_FRAMEWORK_OPENCL : BEAGLE_FLAG_FRAMEWORK_TINYGPU) : BEAGLE_FLAG_FRAMEWORK_CPU;
            const long long precision = gOpt.dbl ? BEAGLE_FLAG_PRECISION_DOUBLE : BEAGLE_FLAG_PRECISION_SINGLE;
            const long long pref = gpu ? (precision | BEAGLE_FLAG_SCALING_MANUAL | BEAGLE_FLAG_SCALERS_RAW) :
                (BEAGLE_FLAG_PRECISION_DOUBLE | BEAGLE_FLAG_VECTOR_SSE | (kind == 4 ? BEAGLE_FLAG_THREADING_CPP : 0));
            BeagleInstanceDetails details;
            if (gOpt.poison && gpu) {   // twice the patterns, every partials buffer NaN: over the memory the instance below gets
                const int big = beagleCreateInstance(n, g.partials, compact, S, 2 * P, 1, g.matrices + 1, C, 1, &resource, 1, pref,
                                                     framework | precision, &details);
                const std::vector<double> nan((size_t) 2 * P * C * S, NAN);
                for (int b = n; b < g.partials && big >= 0; b++)
                    beagleSetPartials(big, b, nan.data());
                if (big >= 0)
                    beagleFinalizeInstance(big);
            }
            const int id = beagleCreateInstance(n, g.partials, compact, S, P, 1, g.matrices + 1, C, 1, gpu ? &resource : NULL, gpu ? 1 : 0,
                                                pref | transpose, framework | (gpu ? precision : 0) | (kind == 5 || kind == 12 ? BEAGLE_FLAG_PARALLELOPS_FUSED : 0),
                                                &details);
            unsetenv("BEAGLE_FUSED_LEVELS");
            if (id < 0) {
                printf("FAIL %s unavailable (%d)\n", names[kind], id);
                failures++;
                continue;
            }
            if (kind == 4)
                beagleSetCPUThreadCount(id, gOpt.threads);
            std::vector<double> ones(P, 1.0), p;
            beagleSetCategoryRates(id, m.rates.data());
            beagleSetCategoryWeights(id, 0, m.weights.data());
            beagleSetStateFrequencies(id, 0, m.freqs.data());
            beagleSetPatternWeights(id, ones.data());
            for (int i = 0; i < n; i++) {
                std::vector<double> tip;
                for (int k = 0; k < P && i >= compact; k++)
                    for (int x = 0; x < S; x++)
                        tip.push_back(tipStates[i][k] == S || tipStates[i][k] == x ? 1.0 : 0.0);
                if (i < compact)
                    beagleSetTipStates(id, i, tipStates[i].data());
                else
                    beagleSetTipPartials(id, i, tip.data());
            }
            for (int x = 0; x < g.matrices; x++) {
                m.matrices(0.02 + 0.16 * ((x * 37) % 101) / 101.0, p);
                beagleSetTransitionMatrix(id, x, p.data(), 1.0);
            }
            std::vector<double> q((size_t) S * S);   // the generator of m.matrices, the edges' derivative matrix
            for (int i = 0; i < S; i++)
                for (int j = 0; j < S; j++)
                    q[(size_t) i * S + j] = m.beta * (m.freqs[j] - (i == j ? 1.0 : 0.0));
            std::vector<double> qc;
            for (int c = 0; c < C; c++)
                for (double x : q)
                    qc.push_back(x * m.rates[c]);
            beagleSetDifferentialMatrix(id, g.matrices, qc.data());
            const int zero = 0, none = BEAGLE_OP_NONE;
            std::vector<int> postBuffers, preBuffers, derivatives;
            auto edges = [&](int i) {   // self's post-order buffer: what its sibling's operation reads, with self's matrix
                std::map<int, int> postOf;
                const std::vector<int>& ops = g.pre[i];
                for (size_t u = 0; u < ops.size(); u += BEAGLE_OP_COUNT)
                    postOf[ops[u + 6]] = ops[u + 5];
                postBuffers.clear();
                preBuffers.clear();
                for (int tips = 1; tips >= 0; tips--)   // the state tips first, as BEAST's: the GPU returns the sums in that order
                    for (size_t u = 0; u < ops.size(); u += BEAGLE_OP_COUNT)
                        if ((postOf.at(ops[u + 4]) < compact) == (tips == 1)) {
                            postBuffers.push_back(postOf.at(ops[u + 4]));
                            preBuffers.push_back(ops[u]);
                        }
                derivatives.assign(preBuffers.size(), g.matrices);
            };
            auto logL = [&](int i) {
                double out = 0;
                const int root = rootOf(g.post[i]);
                beagleCalculateRootLogLikelihoods(id, &root, &zero, &zero, &none, 1, &out);
                return out;
            };
            auto preRoot = [&](int i) {   // the pre-order buffer the list reads and does not write
                std::vector<int> dests;
                for (size_t u = 0; u < g.pre[i].size(); u += BEAGLE_OP_COUNT)
                    dests.push_back(g.pre[i][u]);
                std::sort(dests.begin(), dests.end());
                for (size_t u = 0; u < g.pre[i].size(); u += BEAGLE_OP_COUNT)
                    if (!std::binary_search(dests.begin(), dests.end(), g.pre[i][u + 3]))
                        return g.pre[i][u + 3];
                return -1;
            };
            auto post = [&](int i) { return beagleUpdatePartials(id, (const BeagleOperation*) g.post[i].data(), callOps(g.post[i]), BEAGLE_OP_NONE); };
            auto setRoot = [&](int i) { return beagleSetPartials(id, preRoot(i), rootPre.data()); };
            auto pre = [&](int i) { return beagleUpdatePrePartials(id, (const BeagleOperation*) g.pre[i].data(), callOps(g.pre[i]), BEAGLE_OP_NONE); };
            std::vector<double> sums;
            auto edge = [&]() {
                sums.assign(preBuffers.size(), 0.0);
                return beagleCalculateEdgeDerivatives(id, postBuffers.data(), preBuffers.data(), derivatives.data(), &zero, (int) preBuffers.size(),
                                                      NULL, sums.data(), NULL);
            };
            double tSync = 1e300;
            post(0);
            for (int rep = 0; rep < gOpt.reps * 5; rep++) {
                auto s0 = std::chrono::steady_clock::now();
                logL(0);
                tSync = std::min(tSync, elapsedUs(s0));
            }
            std::vector<double> all, allSums, one((size_t) P * S * C);
            size_t keep = 0;
            double t[5] = {0, 0, 0, 0, 0};
            std::string verdict = "ok";
            int rc = 0;
            for (int i = 0; i < K; i++) {
                edges(i);
                double best[5] = {1e300, 1e300, 1e300, 1e300, 1e300};
                for (int rep = 0; rep < gOpt.reps; rep++) {
                    auto timed = [&](int slot, const std::function<int()>& call, bool sync) {
                        auto s0 = std::chrono::steady_clock::now();
                        rc |= call();
                        if (sync && gpu)
                            logL(i);
                        best[slot] = std::min(best[slot], elapsedUs(s0) - (sync && gpu ? tSync : 0));
                    };
                    timed(0, [&] { return post(i); }, true);
                    timed(1, [&] { return setRoot(i); }, true);
                    timed(2, [&] { return pre(i); }, true);
                    timed(3, [&] { return edge(); }, false);
                    timed(4, [&] { return setRoot(i) | pre(i) | edge(); }, false);
                }
                for (int x = 0; x < 5; x++)
                    t[x] += best[x] / K;
                // this evaluation's pre-order partials (evenly spaced ones, at most 256 MB over the evaluations) and sums
                const size_t bytes = one.size() * sizeof(double);
                keep = std::max<size_t>(1, std::min(preBuffers.size(), (size_t) (256e6 / (bytes * K))));
                for (size_t k = 0; k < keep; k++) {
                    beagleGetPartials(id, preBuffers[k * preBuffers.size() / keep], BEAGLE_OP_NONE, one.data());
                    all.insert(all.end(), one.begin(), one.end());
                }
                allSums.insert(allSums.end(), sums.begin(), sums.end());
            }
            if (rc != 0) {
                verdict = "FAIL rc " + std::to_string(rc);
            } else if (kind == 3) {
                refPre = all;
                refSums = allSums;
                verdict = "reference";
            } else {
                double dp = 0, ds = 0, scale = 0;
                size_t nans = 0;   // a comparison with NaN is false, so max would skip it
                for (double x : all)
                    nans += std::isnan(x);
                for (double x : allSums)
                    nans += std::isnan(x);
                for (size_t b = 0; b < all.size() / one.size(); b++)
                    for (int k = 0; k < P; k++) {
                        double mx = 0;
                        for (int c = 0; c < C; c++)
                            for (int x = 0; x < S; x++)
                                mx = std::max(mx, refPre[((b * C + c) * P + k) * S + x]);
                        for (int c = 0; c < C; c++)
                            for (int x = 0; x < S; x++) {
                                const size_t y = ((b * C + c) * P + k) * S + x;
                                dp = std::max(dp, std::fabs(refPre[y] - all[y]) / mx);
                            }
                    }
                for (size_t e = 0; e < refSums.size(); e++) {
                    ds = std::max(ds, std::fabs(refSums[e] - allSums[e]));
                    scale = std::max(scale, std::fabs(refSums[e]));
                }
                char text[160];
                const double tolerance = gpu && !gOpt.dbl ? 2e-3 : 1e-9;
                const bool close = nans == 0 && dp < tolerance && ds <= tolerance * scale + (gpu && !gOpt.dbl ? 1e-5 * P : 1e-9);
                snprintf(text, sizeof(text), "%s (partials %.1e, sums %.1e of %.1e)", close ? "ok" : "FAIL", dp, ds, scale);
                verdict = text;
                if (nans > 0)
                    verdict += " " + std::to_string(nans) + " NaN";
                if (kind == 0 && stdPre.empty()) {   // a second standard instance (--kinds 3,0,0,...) is compared with the first
                    stdPre = all;
                    stdSums = allSums;
                } else if (gpu && !stdPre.empty()) {
                    size_t partialsDiffer = 0, sumsDiffer = 0, firstPartial = 0;
                    for (size_t x = 0; x < all.size(); x++)
                        if (memcmp(&stdPre[x], &all[x], sizeof(double)) != 0 && partialsDiffer++ == 0)
                            firstPartial = x;
                    double worst = 0;
                    for (size_t x = 0; x < allSums.size(); x++)
                        if (memcmp(&stdSums[x], &allSums[x], sizeof(double)) != 0) {
                            sumsDiffer++;
                            worst = std::max(worst, std::fabs(stdSums[x] - allSums[x]));
                        }
                    char text[200];
                    snprintf(text, sizeof(text), ", FAIL differs from standard (%zu of %zu partials, the first at %zu: %.9g, %.9g; %zu of %zu sums, worst %.3g)",
                             partialsDiffer, all.size(), firstPartial, stdPre[firstPartial], all[firstPartial], sumsDiffer, allSums.size(), worst);
                    verdict += partialsDiffer + sumsDiffer == 0 ? ", equal to standard" : text;
                }
            }
            if (verdict.find("FAIL") != std::string::npos)
                failures++;
            printf("     %-9s | %10.1f %10.1f %10.1f %10.1f %10.1f | %s %s\n", names[kind], t[0], t[1], t[2], t[3], t[4], verdict.c_str(), details.implName);
            fflush(stdout);
            beagleFinalizeInstance(id);
        }
    }
    printf("%s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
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
    const int scaling = gOpt.scaling == "none" ? 0 : read ? 2 : 1;   // as operationsFor's
    const bool levelOrder = (gOpt.order == "level");
    const long long pref = BEAGLE_FLAG_PRECISION_SINGLE | BEAGLE_FLAG_SCALING_MANUAL | BEAGLE_FLAG_SCALERS_RAW;
    const long long req = BEAGLE_FLAG_FRAMEWORK_TINYGPU;
    const long long cpuPref = BEAGLE_FLAG_PRECISION_DOUBLE | BEAGLE_FLAG_SCALING_MANUAL | BEAGLE_FLAG_SCALERS_RAW |
                              BEAGLE_FLAG_VECTOR_SSE;
    if (!gOpt.replayFiles.empty())
        return replay(resource, pref, req, cpuPref);
    printf("%s; S %d, C %d; scale factors: %s; operations in %s; %s. us per updatePartials call: lat = the call and one root log "
           "likelihood, minus t_sync (one MCMC step); pipe = a cycle of calls queued before one log likelihood, minus "
           "t_sync, per call; the CPU (synchronous) is timed without a log likelihood; minimum over %d blocks. GPU, single precision: standard = TinyGPU-Single; levels = "
           "TinyGPU-Single-Contract, minimum chain 0; contract = minimum chain %s; fused = TinyGPU-Single-Fused. CPU, "
           "double precision, SSE: cpu1 = one thread; cpuT = BEAGLE_FLAG_THREADING_CPP with "
           "beagleSetCPUThreadCount(%d). cpu = the faster of the two. Checked against a CPU double reference.\n\n",
           cpuOnly ? "CPU only" : (std::string("TinyGPU resource ") + std::to_string(resource) + " (" +
                                   beagleGetResourceList()->list[resource].name + ")").c_str(),
           S, C, read ? "written by a full traversal, then read (as between BEAST's rescalings)" :
                 scaling == 0 ? "none (a (buffer, pattern) below 1e-30 in an unscaled double reference is not compared, nor then log L)" :
                        "written at every node", levelOrder ? "BEAST's GPU order (reverse level order)" : "post-order",
           gOpt.repeat ? "one unchanging list per row" : "every call writes the other buffer of each node it recomputes",
           gOpt.reps, chain.c_str(), gOpt.threads);
    if (gOpt.phased)
        printf("%-4s %-9s %6s %6s %-4s %7s | %9s %9s | %9s %9s | %6s %9s %9s | %6s %6s %9s %9s | %7s %7s %7s | %7s %s\n",
               "", "shape", "n", "P", "what", "ops", "cpu1", "cpuT", "standard", "fused", "levels", "us", "1-launch",
               "phases", "compr", "us", "1-launch", "1L/ph", "1L/fus", "best/cpu", "t_sync", "check");
    else
    printf("%-4s %-9s %6s %6s %-4s %7s | %9s %9s | %9s %9s | %6s %9s | %6s %6s %9s | %7s %7s %7s %7s | %7s %7s | %7s %s\n",
           "", "shape", "n", "P", "what", "ops", "cpu1", "cpuT", "standard", "fused", "levels", "us", "phases", "compr",
           "us", "c/std", "c/fus", "c/lvl", "c/cpu", "std/cpu", "fus/cpu", "t_sync", "check");
    // --ct-variants: the kernelsContractionThreads.cu runs after each row pair, one row each
    struct CtRun { std::string sched, variant, launch, block, noscale; };
    std::vector<CtRun> ctRuns;
    for (const std::string& sched : gOpt.ctSched)
        for (const std::string& variant : gOpt.ctVariants)
            for (const std::string& launch : gOpt.ctLaunch)
                for (const std::string& block : gOpt.ctBlock)
                    for (const std::string& noscale : scaling == 0 ? gOpt.ctNoScale : std::vector<std::string>{"-"})
                        ctRuns.push_back({sched, variant, launch, block, noscale});
    if (!ctRuns.empty() && !cpuOnly)
        printf("#ct %-5s %-9s %6s %6s %-4s %7s %-8s %-11s %-6s %5s %7s %6s %9s %9s %7s %9s %7s %s\n", "scal", "shape", "n",
               "P", "what", "ops", "sched", "kernel", "launch", "block", "noscale", "phases", "lat", "pipe", "t_sync",
               "old_lat", "old/lat", "check");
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
                const std::vector<int> primeOps = scaling == 0 ? operationsFor(t, all, 0) : allOps;

                Instance ref = create(t, P, m, cpuPref, 0);
                setData(ref, tipStates);
                setMatrices(ref, t, m, nodes);
                beagleUpdatePartials(ref.id, (const BeagleOperation*) allOps.data(), (int) all.size(), BEAGLE_OP_NONE);
                const double refLogL = rootLogL(ref, t);
                // scaling none: the reference without factors (double), whose own partials decide what underflows,
                // checked against ref (its log likelihood where nothing is below the floor)
                Instance refU;
                if (scaling == 0) {
                    refU = create(t, P, m, cpuPref, 0);
                    setData(refU, tipStates);
                    setMatrices(refU, t, m, nodes);
                    beagleUpdatePartials(refU.id, (const BeagleOperation*) primeOps.data(), (int) all.size(),
                                         BEAGLE_OP_NONE);
                    long uf = 0;
                    const double dp = partialsDifference(ref, refU, t, P, S, C, std::vector<int>(), std::vector<int>(),
                                                         nullptr, &refU, 1e-30, &uf);
                    const double l = logL(refU, t, 0);
                    if (!(dp <= 1e-9) || (uf == 0 && !(std::fabs(l - refLogL) <= 1e-9 * std::fabs(refLogL)))) {
                        printf("FAIL the unscaled reference of %s n %d P %d: logL %.6f vs %.6f, partials %.2e (uf=%ld)\n",
                               shape, n, P, l, refLogL, dp, uf);
                        failures++;
                    }
                }

                for (int which = 0; which < 2; which++) {
                    const std::vector<int>& list = which == 0 ? all : path;
                    const Calls calls = makeCalls(t, list, which == 1, scaling, 8);
                    const int nCalls = (int) calls.ops.size();
                    // the schedules' sizes, the mean over the calls of the first half
                    double levelPhases = 0, contractPhases = 0, compressSteps = 0;
                    for (int i = 0; i < calls.half; i++) {
                        beagle::contraction::Schedule levels, contract;
                        const int count = callOps(calls.ops[i]);
                        beagle::contraction::buildSchedule(calls.ops[i].data(), count, BEAGLE_OP_COUNT, 0, levels);
                        beagle::contraction::buildSchedule(calls.ops[i].data(), count, BEAGLE_OP_COUNT,
                                                           atoi(chain.c_str()), contract);
                        levelPhases += (double) levels.phaseCount() / calls.half;
                        contractPhases += (double) contract.phaseCount() / calls.half;
                        compressSteps += (double) contract.compressCount / calls.half;
                    }
                    // one instance on this row's calls: primed (setData, matrices, a full traversal), the first half of
                    // the cycle and then the whole of it checked against the reference (onFail(end, logL, partials) for
                    // each failed check), then timed; uf: (buffer, pattern)s the last check did not compare (scaling none)
                    struct Measured { double lat, pipe, tSync; long uf; };
                    auto measure = [&](const Instance& in, bool gpu, bool removes,
                                       const std::function<void(bool, double, double)>& onFail) {
                        setData(in, tipStates);
                        setMatrices(in, t, m, nodes);
                        // the factors written, then (read) read by the timed calls from here on
                        beagleUpdatePartials(in.id, (const BeagleOperation*) primeOps.data(), (int) all.size(),
                                             BEAGLE_OP_NONE);
                        if (read)
                            logL(in, t, 1); // builds the cumulative buffer, which the read calls never change
                        auto call = [&](int i) {
                            beagleUpdatePartials(in.id, (const BeagleOperation*) calls.ops[i].data(),
                                                 callOps(calls.ops[i]), BEAGLE_OP_NONE);
                        };
                        auto logLOf = [&](int i) { return logL(in, t, scaling == 0 ? 0 : 1, calls.roots[i], scaling == 1); };
                        Measured out{NAN, NAN, 0, 0};
                        // the first half of the cycle, then the whole of it, against the reference
                        for (int i = 0; i < nCalls; i++) {
                            call(i);
                            if (i + 1 != calls.half && i + 1 != nCalls)
                                continue;
                            if (removes && which == 1)
                                continue;
                            const bool end = (i + 1 == nCalls);
                            const double l = logLOf(i);
                            double dp = 0;
                            long uf = 0;
                            const std::vector<char> skip = removes ? removedBuffers(calls.ops[i], atoi(chain.c_str()),
                                                                                    partialRake()) : std::vector<char>();
                            const bool compared = end || (long) n * P <= 2000000;
                            if (compared)
                                dp = partialsDifference(ref, in, t, P, S, C, std::vector<int>(),
                                                        end ? std::vector<int>() : calls.midBuffers, &skip,
                                                        scaling == 0 ? &refU : nullptr, 1e-30, &uf);
                            if (end)
                                out.uf = uf;
                            // unscaled, log L is compared only where no reference partial is below the floor (the root's
                            // would be first)
                            const bool logLCompared = scaling != 0 || (compared && uf == 0);
                            if (!((!logLCompared || std::fabs(l - refLogL) <= 2e-5 * std::fabs(refLogL) + 1e-2) &&
                                  dp < 1e-3))
                                onFail(end, l, dp);
                        }
                        double tSync = 1e300, bestLatency = 1e300, bestPipelined = 1e300;
                        for (int r = 0; r < gOpt.reps; r++) {
                            auto s0 = std::chrono::steady_clock::now();
                            for (int i = 0; i < nCalls; i++)
                                logLOf(i);
                            tSync = std::min(tSync, elapsedUs(s0) / nCalls);
                        }
                        for (int r = 0; r < gOpt.reps; r++) {
                            auto s0 = std::chrono::steady_clock::now();
                            for (int i = 0; i < nCalls; i++) {
                                call(i);
                                logLOf(i);
                            }
                            bestLatency = std::min(bestLatency, elapsedUs(s0));
                        }
                        for (int r = 0; r < gOpt.reps; r++) {
                            auto s0 = std::chrono::steady_clock::now();
                            for (int i = 0; i < nCalls; i++)
                                call(i);
                            if (gpu)
                                logLOf(nCalls - 1);
                            bestPipelined = std::min(bestPipelined, elapsedUs(s0));
                        }
                        // the CPU returns when it is done: its calls are timed without a log likelihood to subtract
                        out.lat = gpu ? bestLatency / nCalls - tSync : bestPipelined / nCalls;
                        out.pipe = gpu ? (bestPipelined - tSync) / nCalls : bestPipelined / nCalls;
                        out.tSync = tSync;
                        return out;
                    };
                    // 0 standard, 1 levels, 2 contract, 3 cpu1, 4 cpuT, 5 fused, 6 levels in one launch,
                    // 7 contract in one launch
                    static const char* kindNames[8] = {"standard", "levels", "contract", "cpu1", "cpuT", "fused",
                                                       "levels1L", "contr1L"};
                    double latency[8] = {NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN};
                    double pipelined[8] = {NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN};
                    double tSyncAll = 0;
                    std::string verdict = "ok";
                    for (int v = 0; v < 8; v++) {
                        const bool gpu = (v < 3 || v >= 5);
                        if ((gpu && cpuOnly) || (v == 3 || v == 4 ? !withCpu : false) || (v == 5 && !gOpt.fused) ||
                            (v >= 6 && !gOpt.phased) || skipped(kindNames[v], n))
                            continue;
                        Instance in;
                        if (gpu) {
                            const bool contraction = (v == 1 || v == 2 || v >= 6);
                            const char* minChain = (v == 1 || v == 6) ? "0" : chain.c_str();
                            const long long extra = v == 5 ? BEAGLE_FLAG_PARALLELOPS_FUSED :
                                                    (contraction ? BEAGLE_FLAG_PARALLELOPS_CONTRACT |
                                                     (gOpt.expand ? BEAGLE_FLAG_CONTRACT_EXPAND : 0) : 0);
                            // the old kernel, whatever the caller's environment selects (--ct-variants sets these)
                            withEnv({{"BEAGLE_CONTRACT_KERNEL", nullptr}, {"BEAGLE_CONTRACT_LAUNCH", nullptr},
                                     {"BEAGLE_CONTRACT_BLOCK", nullptr}, {"BEAGLE_CONTRACT_NOSCALE", nullptr},
                                     {"BEAGLE_CONTRACT_FUSED", v >= 6 ? "1" : nullptr}}, [&]() {
                                in = create(t, P, m, pref, req | extra, nullptr, contraction ? minChain : nullptr,
                                            resource);
                            });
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
                        // without expansion the removed nodes hold no partials: path updates read them, so they are not
                        // checked, and full traversals are checked without them
                        const bool removes = (v == 2 || v == 7) && !gOpt.expand && atoi(chain.c_str()) > 0;
                        if (removes && which == 1 && verdict == "ok")
                            verdict = "unchecked (no expansion)";
                        const Measured r = measure(in, gpu, removes, [&](bool end, double l, double dp) {
                            char why[160];
                            snprintf(why, sizeof(why), "FAIL(%d%s: logL %.4f vs %.4f, partials %.2e)", v,
                                     end ? "" : " mid", l, refLogL, dp);
                            verdict = why;
                            failures++;
                        });
                        latency[v] = r.lat;
                        pipelined[v] = r.pipe;
                        if (gpu)
                            tSyncAll = std::max(tSyncAll, r.tSync);
                        beagleFinalizeInstance(in.id);
                    }
                    auto printRow = [&](const char* metric, const double* us) {
                        const double bestCpu = std::fmin(us[3], us[4]);
                        const char* what = which == 0 ? "full" : "path";
                        if (gOpt.phased) {
                            const double perPhase = std::fmin(us[1], us[2]), oneLaunch = std::fmin(us[6], us[7]);
                            double best = NAN;
                            for (int v : {0, 1, 2, 5, 6, 7})
                                best = std::fmin(best, us[v]);
                            printf("%-4s %-9s %6d %6d %-4s %7.1f | %9.1f %9.1f | %9.1f %9.1f | %6.1f %9.1f %9.1f | %6.1f "
                                   "%6.0f %9.1f %9.1f | %6.2fx %6.2fx %6.2fx | %7.1f %s\n",
                                   metric, shape, n, P, what, calls.meanOps, us[3], us[4], us[0], us[5], levelPhases,
                                   us[1], us[6], contractPhases, compressSteps, us[2], us[7], perPhase / oneLaunch,
                                   us[5] / oneLaunch, bestCpu / best, tSyncAll, verdict.c_str());
                            return;
                        }
                        printf("%-4s %-9s %6d %6d %-4s %7.1f | %9.1f %9.1f | %9.1f %9.1f | %6.1f %9.1f | %6.1f %6.0f "
                               "%9.1f | %6.2fx %6.2fx %6.2fx %6.2fx | %6.2fx %6.2fx | %7.1f %s\n",
                               metric, shape, n, P, what, calls.meanOps, us[3], us[4], us[0], us[5], levelPhases, us[1],
                               contractPhases, compressSteps, us[2], us[0] / us[2], us[5] / us[2], us[1] / us[2],
                               bestCpu / us[2], bestCpu / us[0], bestCpu / us[5], tSyncAll, verdict.c_str());
                    };
                    printRow("lat", latency);
                    printRow("pipe", pipelined);
                    fflush(stdout);
                    // --ct-variants: each kernelsContractionThreads.cu variant on the levels and contraction schedules
                    for (const CtRun& run : cpuOnly ? std::vector<CtRun>() : ctRuns) {
                        const bool levels = (run.sched == "levels");
                        if (skipped(levels ? "ctlevels" : "ctcontract", n))
                            continue;
                        int tps = 0, tpc = 0, cats = -1, scaleIn = -1;   // CT_CATS 2's block rule, as the implementation's
                        const int block = atoi(run.block.c_str());
                        if (sscanf(run.variant.c_str(), "s%dc%dk%di%d", &tps, &tpc, &cats, &scaleIn) == 4 && cats == 2 &&
                            (block < tps * C || block < tpc * C)) {
                            printf("#ct skip %s block %d: CT_CATS 2 needs a block of at least %d with C %d\n",
                                   run.variant.c_str(), block, std::max(tps, tpc) * C, C);
                            continue;
                        }
                        const std::string minChain = levels ? "0" : chain;
                        Instance in;
                        withEnv({{"BEAGLE_CONTRACT_KERNEL", run.variant.c_str()},
                                 {"BEAGLE_CONTRACT_LAUNCH", run.launch.c_str()},
                                 {"BEAGLE_CONTRACT_BLOCK", run.block.c_str()},
                                 {"BEAGLE_CONTRACT_NOSCALE", run.noscale == "-" ? nullptr : run.noscale.c_str()},
                                 {"BEAGLE_CONTRACT_FUSED", nullptr}}, [&]() {
                            in = create(t, P, m, pref, req | BEAGLE_FLAG_PARALLELOPS_CONTRACT |
                                        (gOpt.expand ? BEAGLE_FLAG_CONTRACT_EXPAND : 0), nullptr, minChain.c_str(), resource);
                        });
                        const double oldLat = levels ? latency[1] : latency[2];
                        std::string check = "ok";
                        Measured r{NAN, NAN, NAN, 0};
                        if (in.id < 0 || in.impl != "TinyGPU-Single-Contract") {
                            check = "unavailable(" + std::to_string(in.id) + ")";
                            if (in.id >= 0)
                                beagleFinalizeInstance(in.id);
                            failures++;
                        } else {
                            if (gOpt.ctPoison)
                                poison(in, t, P, S, C);
                            const bool removes = !levels && !gOpt.expand && atoi(chain.c_str()) > 0;
                            if (removes && which == 1)
                                check = "unchecked(no-expansion)";
                            r = measure(in, true, removes, [&](bool end, double l, double dp) {
                                char why[160];
                                snprintf(why, sizeof(why), "FAIL(%slogL=%.4f/%.4f,partials=%.2e)", end ? "" : "mid:", l,
                                         refLogL, dp);
                                check = why;
                                failures++;
                            });
                            if (check == "ok" && r.uf > 0)
                                check = "ok(uf=" + std::to_string(r.uf) + ")";
                            beagleFinalizeInstance(in.id);
                        }
                        printf("ct  %-5s %-9s %6d %6d %-4s %7.1f %-8s %-11s %-6s %5s %7s %6.1f %9.1f %9.1f %7.1f %9.1f %6.2fx %s\n",
                               gOpt.scaling.c_str(), shape, n, P, which == 0 ? "full" : "path", calls.meanOps,
                               run.sched.c_str(), run.variant.c_str(), run.launch.c_str(), run.block.c_str(),
                               run.noscale.c_str(), levels ? levelPhases : contractPhases, r.lat, r.pipe, r.tSync, oldLat,
                               oldLat / r.lat, check.c_str());
                        fflush(stdout);
                    }
                }
                beagleFinalizeInstance(ref.id);
                if (refU.id >= 0)
                    beagleFinalizeInstance(refU.id);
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
        else if (a == "--replay")
            gOpt.replayFiles.push_back(next());
        else if (a == "--calls")
            gOpt.calls = atoi(next());
        else if (a == "--gradient")
            gOpt.gradient = true;
        else if (a == "--framework")
            gOpt.framework = next();
        else if (a == "--double")
            gOpt.dbl = true;
        else if (a == "--poison")
            gOpt.poison = true;
        else if (a == "--dump")
            gOpt.dump = next();
        else if (a == "--kinds") {
            const std::string list = next();
            for (size_t x = 0; x < list.size();) {
                gOpt.kinds.push_back(atoi(list.c_str() + x));
                x = list.find(',', x);
                x = x == std::string::npos ? list.size() : x + 1;
            }
        }
        else if (a == "--lists")
            gOpt.repeat = (std::string(next()) == "repeat");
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
        else if (a == "--expand")
            gOpt.expand = true;
        else if (a == "--ct-variants" || a == "--ct-launch" || a == "--ct-block" || a == "--ct-noscale" ||
                 a == "--ct-sched" || a == "--skip") {
            std::vector<std::string> items;
            const std::string list = next();
            for (size_t x = 0; x <= list.size();) {
                const size_t comma = std::min(list.find(',', x), list.size());
                if (comma > x)
                    items.push_back(list.substr(x, comma - x));
                x = comma + 1;
            }
            if (items.empty()) {
                fprintf(stderr, "%s needs a list\n", a.c_str());
                return 2;
            }
            std::vector<std::string> allowed;
            if (a == "--ct-launch")
                allowed = {"one", "split"};
            else if (a == "--ct-block")
                allowed = {"64", "128", "256"};
            else if (a == "--ct-noscale")
                allowed = {"1", "0"};
            else if (a == "--ct-sched")
                allowed = {"levels", "contract"};
            else if (a == "--skip")
                allowed = {"standard", "levels", "contract", "cpu1", "cpuT", "fused", "levels1L", "contr1L", "ctlevels",
                           "ctcontract"};
            for (const std::string& item : items)
                if (!allowed.empty() &&
                    std::find(allowed.begin(), allowed.end(), a == "--skip" ? item.substr(0, item.find('@')) : item) ==
                        allowed.end()) {
                    fprintf(stderr, "%s: unknown value %s\n", a.c_str(), item.c_str());
                    return 2;
                }
            if (a == "--ct-variants")
                gOpt.ctVariants = items == std::vector<std::string>{"all"} ? allThreadVariants() : items;
            else if (a == "--ct-launch")
                gOpt.ctLaunch = items;
            else if (a == "--ct-block")
                gOpt.ctBlock = items;
            else if (a == "--ct-noscale")
                gOpt.ctNoScale = items;
            else if (a == "--ct-sched")
                gOpt.ctSched = items;
            else
                for (const std::string& item : items) {   // kind or kind@N
                    const size_t at = item.find('@');
                    gOpt.skip[item.substr(0, at)] = at == std::string::npos ? 0 : atoi(item.c_str() + at + 1);
                }
        }
        else if (a == "--ct-poison")
            gOpt.ctPoison = atoi(next()) != 0;
        else if (a == "--seed")
            gOpt.seed = (unsigned) atoi(next());
        else {
            fprintf(stderr, "unknown option %s\n", a.c_str());
            return 2;
        }
    }
    if (gOpt.scaling != "write" && gOpt.scaling != "read" && gOpt.scaling != "none") {
        fprintf(stderr, "--scaling write|read|none\n");
        return 2;
    }
    gRng.seed(gOpt.seed);
    if (gOpt.mode == "stats") {
        stats();
        return 0;
    }
    if (gOpt.mode == "tinygpu")
        return gOpt.gradient ? gradients() : tinygpu();
    if (gOpt.mode == "bench") {
        bench();
        return 0;
    }
    return check();
}
