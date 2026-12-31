#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "libhmsbeagle/beagle.h"
#include "libhmsbeagle/CPU/BeagleCPUHierarchicalImpl.h"
#include "hratereference.h"

using beagle::cpu::BeagleCPUHierarchicalImpl;
using beagle::cpu::HierarchicalOps;
using beagle::cpu::HierarchicalSlot;
using beagle::cpu::HierarchicalClass;
using beagle::cpu::HierarchicalReduced;

static int checks = 0;
static int failures = 0;

static void report(const std::string& name, bool pass, const std::string& detail) {
    ++checks;
    if (!pass)
        ++failures;
    if (!pass || getenv("HRATE_VERBOSE"))
        printf("%-70s %s  %s\n", name.c_str(), pass ? "PASS" : "FAIL", detail.c_str());
}

static std::string relDetail(double rel) {
    char buf[64];
    snprintf(buf, sizeof(buf), "max rel %.3g", rel);
    return buf;
}

template <typename Hier, typename Real>
struct Probe : public Hier {
    const HierarchicalSlot<Real>& slot(int i) const { return this->gSlots[i]; }
    const HierarchicalOps& modelOps(int i) const { return this->gModels[i].ops; }
    bool mayAggregate() const { return this->kMayAggregate; }
    unsigned long frequencyStamp() const { return this->gFrequencyStamp; }
    bool ready(int i) { return this->prZ0Ready(this->gSlots[i]); }
    void prepare(const int* operations, int count) { this->preparePrZ0(operations, count, BEAGLE_OP_COUNT); }
    const double* piNode(int f, const HierarchicalOps& ops) { return this->nodeFrequencies(f, ops); }
    void classes(const int* operations, int count) { this->prepareClasses(operations, count, BEAGLE_OP_COUNT); }
    bool aggregated() const { return this->gAggregated; }
    bool blocks() const { return this->kBlocks; }
    bool classesValid() const { return this->gClassesValid; }
    const std::vector<HierarchicalClass<Real>>& classList() const { return this->gClasses; }
    const std::vector<int>& classOf() const { return this->gClassOfPattern; }
    const std::vector<int>& capacity() const { return this->gPatternCapacity; }
    const std::vector<size_t>& offset() const { return this->gPatternOffset; }
    const std::vector<int>& stride() const { return this->gPatternStride; }
    size_t raggedSize() const { return this->gRaggedSize; }
    int tipState(int t, int k) const { return this->gTipStates[t][k]; }
    Real tipValue(int t, int l, int k, int i) const { return this->gPartials[t][this->pIdx(l, k, i)]; }
    double weight(int k) const { return this->gPatternWeights[k]; }
    int newOrder(int k) const { return this->gPatternsNewOrder[k]; }
    int categories() const { return this->kCategoryCount; }
    int accumulate(const int* scales, int count, int cumulative) {
        return this->accumulateScaleFactors(scales, count, cumulative);
    }
    bool raggedLive(int b) const { return this->raggedReady(b); }
    const Real* ragged(int b) const { return b < this->kTipCount ? this->gTipRagged[0][b] : this->gRagged[b]; }
    unsigned long raggedGeneration(int b) const { return this->gRaggedGeneration[b]; }
    unsigned long classGeneration() const { return this->gClassGeneration; }
    int liveSlot(int id) const { return this->liveSlotOf(id); }
    int liveId(int s) const { return this->gLiveId[s]; }
    size_t supportNodes(int s) const { return this->gSupport[s].ops.size() / 3; }
    const HierarchicalOps& classOps() const { return this->gLiveOps[this->gCurrentLive]; }
    Real denseValue(int b, int l, int k, int i) const { return this->gPartials[b][this->pIdx(l, k, i)]; }
};

static std::vector<double> tipFrequencies(const StateTree& tree) {
    return std::vector<double>(tree.pi.begin(), tree.pi.begin() + tree.S);
}

static StateTree withFrequencies(const StateTree& tree, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> weight(0.2, 1.0);
    std::vector<double> pi(tree.S);
    double total = 0.0;
    for (int x = 0; x < tree.S; ++x)
        total += (pi[x] = weight(rng));
    for (int x = 0; x < tree.S; ++x)
        pi[x] /= total;
    StateTree out = tree;
    finishTree(out, pi);
    return out;
}

template <typename Real>
static double internalError(const HierarchicalSlot<Real>& slot, const StateTree& tree,
                            const std::vector<double>& rates, double t) {
    const int S = tree.S, n = S - 1, C = (int) rates.size();
    if (slot.prZ0Internal.size() != (size_t) C * n)
        return INFINITY;
    double worst = 0.0;
    std::vector<double> prZ0, H;
    for (int l = 0; l < C; ++l) {
        nodeScalars(tree, t * rates[l], prZ0, H);
        for (int m = 0; m < n; ++m) {
            const double ref = prZ0[S + m];
            const double got = (double) slot.prZ0Internal[(size_t) l * n + m];
            worst = std::max(worst, std::fabs(got - ref) / ref);
        }
    }
    return worst;
}

template <typename Real>
static size_t recurrenceMismatches(const HierarchicalSlot<Real>& slot, const StateTree& tree, int C) {
    const int S = tree.S, n = S - 1, block = 2 * S - 1;
    std::vector<int> post;
    postOrder(tree, tree.root(), post);
    size_t bad = 0;
    std::vector<double> z(2 * S - 1);
    for (int l = 0; l < C; ++l) {
        const Real* H = slot.values.data() + (size_t) l * block;
        for (int x = 0; x < S; ++x)
            z[x] = (double) H[n + x];
        for (int p : post) {
            z[p] = tree.pi[p] * (double) H[p - S] + z[tree.left[p]];
            if (slot.prZ0Internal[(size_t) l * n + p - S] != (Real) z[p])
                ++bad;
        }
    }
    return bad;
}

template <typename Real, typename Hier>
static void instanceCase(const char* label, int S, const char* env, std::mt19937_64& rng) {
    char tag[128];
    snprintf(tag, sizeof(tag), "%s S=%d AGGREGATE=%s", label, S, env ? env : "unset");
    const std::string name(tag);
    if (env)
        setenv("BEAGLE_HRATE_AGGREGATE", env, 1);
    else
        unsetenv("BEAGLE_HRATE_AGGREGATE");

    const int C = 3;
    const std::vector<double> rates = { 0.3, 1.0, 2.7 };
    const double t = 0.41;
    const double tolerance = sizeof(Real) == 8 ? 1e-12 : 1e-6;

    Probe<Hier, Real> h;
    int rc = h.createInstance(3, 5, 0, S, 8, 2, 6, C, 0, 0, 0, 0, 0);
    unsetenv("BEAGLE_HRATE_AGGREGATE");
    if (rc != 0) {
        report(name + " create", false, "code " + std::to_string(rc));
        return;
    }
    const char* kernel = getenv("BEAGLE_HRATE_KERNEL");
    const bool fused = kernel != NULL && std::string(kernel) == "fused";
    const bool sweep = kernel != NULL && (std::string(kernel) == "tiled" || std::string(kernel) == "dense");
    const bool may = (env && std::string(env) == "1") || (!env && S >= 9 && !fused && (S > 128 || sweep));
    report(name + " may aggregate", h.mayAggregate() == may, may ? "expected true" : "expected false");
    if (h.mayAggregate() != may)
        return;

    StateTree tree = makeRandomTree(S, rng, 0.7);
    ModelArrays model = modelArrays(tree);
    std::vector<double> pi = tipFrequencies(tree);
    rc = h.setStateFrequencies(0, pi.data()) | h.setCategoryRates(rates.data()) |
         h.setEigenDecomposition(0, model.vectors.data(), model.inverse.data(), model.values.data());
    const int matrix0 = 0;
    rc |= h.updateTransitionMatrices(0, &matrix0, NULL, NULL, &t, 1);
    std::vector<double> bundle;
    referenceBundle(tree, rates.data(), C, t, bundle);
    rc |= h.setTransitionMatrix(1, bundle.data(), 0.0);
    if (rc != 0) {
        report(name + " setup", false, "code " + std::to_string(rc));
        return;
    }

    const int ops[7] = { 3, BEAGLE_OP_NONE, BEAGLE_OP_NONE, 0, 0, 1, 1 };
    if (!may) {
        h.prepare(ops, 1);
        const bool untouched = h.slot(0).prZ0Internal.empty() && h.slot(1).prZ0Internal.empty() &&
                               h.modelOps(0).topologyId == -1 && h.slot(0).topologyId == -1 &&
                               h.slot(1).topologyId == -1;
        report(name + " nothing written", untouched, "prZ0Internal empty and topology ids -1");
        return;
    }

    report(name + " model path internal Pr(Z=0)", internalError(h.slot(0), tree, rates, t) <= tolerance,
           relDetail(internalError(h.slot(0), tree, rates, t)));
    report(name + " model path ready without prepare", h.ready(0), "");
    report(name + " bundle path stale before prepare", !h.ready(1), "");
    h.prepare(ops, 1);
    report(name + " bundle path recovered", h.ready(1) && internalError(h.slot(1), tree, rates, t) <= tolerance,
           relDetail(internalError(h.slot(1), tree, rates, t)));

    const std::vector<Real> recovered = h.slot(1).prZ0Internal;
    h.prepare(ops, 1);
    report(name + " prepare is idempotent", h.slot(1).prZ0Internal == recovered, "");

    StateTree other = withFrequencies(tree, rng);
    std::vector<double> otherPi = tipFrequencies(other);
    const unsigned long before = h.frequencyStamp();
    h.setStateFrequencies(0, otherPi.data());
    report(name + " frequency change marks bundle slot stale",
           h.frequencyStamp() != before && !h.ready(1) && h.ready(0), "");
    h.prepare(ops, 1);
    report(name + " recovery follows the new frequencies",
           h.ready(1) && recurrenceMismatches(h.slot(1), other, C) == 0,
           std::to_string(recurrenceMismatches(h.slot(1), other, C)) + " values differ");
    const double* piNode = h.piNode(0, h.modelOps(0));
    size_t piBad = 0;
    for (int m = 0; m < 2 * S - 1; ++m)
        if (piNode[m] != other.pi[m])
            ++piBad;
    report(name + " piNode follows frequency buffer 0", piBad == 0, std::to_string(piBad) + " nodes differ");
    h.setStateFrequencies(1, pi.data());
    const double* piNode1 = h.piNode(1, h.modelOps(0));
    piBad = 0;
    for (int m = 0; m < 2 * S - 1; ++m)
        if (piNode1[m] != tree.pi[m])
            ++piBad;
    report(name + " piNode per frequency buffer", piBad == 0 && h.piNode(0, h.modelOps(0))[2 * S - 2] == other.pi[2 * S - 2],
           std::to_string(piBad) + " nodes differ");
    h.setStateFrequencies(0, pi.data());

    const int id = h.modelOps(0).topologyId;
    bool idsOk = id >= 0 && h.slot(0).topologyId == id && h.slot(1).topologyId == id;
    std::vector<int> order = randomPostOrder(tree, rng);
    referenceBundle(tree, rates.data(), C, t, bundle, &order, true);
    h.setTransitionMatrix(2, bundle.data(), 0.0);
    idsOk = idsOk && h.slot(2).topologyId == id;
    StateTree second = makeRandomTree(S, rng, 0.7);
    while (S > 3 && second.parent == tree.parent)
        second = makeRandomTree(S, rng, 0.7);
    ModelArrays secondModel = modelArrays(second);
    h.setEigenDecomposition(1, secondModel.vectors.data(), secondModel.inverse.data(), secondModel.values.data());
    const int secondId = h.modelOps(1).topologyId;
    idsOk = idsOk && secondId >= 0 && (secondId != id || second.parent == tree.parent);
    referenceBundle(second, rates.data(), C, t, bundle);
    h.setTransitionMatrix(3, bundle.data(), 0.0);
    idsOk = idsOk && h.slot(3).topologyId == secondId;
    h.setEigenDecomposition(1, model.vectors.data(), model.inverse.data(), model.values.data());
    idsOk = idsOk && h.modelOps(1).topologyId == id;
    report(name + " topology ids", idsOk,
           "first " + std::to_string(id) + ", second " + std::to_string(secondId));

    const int ops2[7] = { 4, BEAGLE_OP_NONE, BEAGLE_OP_NONE, 0, 2, 1, 1 };
    h.prepare(ops2, 1);
    report(name + " recovery under a reordered bundle", internalError(h.slot(2), tree, rates, t) <= tolerance,
           relDetail(internalError(h.slot(2), tree, rates, t)));
}

struct SparseData {
    int S, K, stateTips, partialTips, C;
    std::vector<std::vector<int>> states;
    std::vector<std::vector<double>> partials;
    std::vector<std::vector<double>> planes;
};

static SparseData makeSparse(int S, int K, int C, std::mt19937_64& rng, int poolMax = 3) {
    SparseData d{ S, K, 4, 3, C, {}, {}, {} };
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    d.states.assign(d.stateTips, std::vector<int>(K));
    d.partials.assign(d.partialTips, std::vector<double>((size_t) K * S, 0.0));
    for (int k = 0; k < K; ++k) {
        std::vector<int> pool;
        const int n = 1 + (int) (rng() % poolMax);
        for (int j = 0; j < n; ++j)
            pool.push_back((int) (rng() % S));
        const bool allGap = k == 3;
        for (int t = 0; t < d.stateTips; ++t)
            d.states[t][k] = (allGap || unit(rng) < 0.1) ? S + (int) (rng() % 3) : pool[rng() % pool.size()];
        for (int t = 0; t < d.partialTips; ++t) {
            double* col = d.partials[t].data() + (size_t) k * S;
            const int kind = allGap ? 3 : (int) (rng() % 6);
            if (kind == 0) {
                col[pool[rng() % pool.size()]] = 1.0;
            } else if (kind == 1) {
                for (int x : pool)
                    col[x] = 1.0;
                col[(int) (rng() % S)] = 1.0;
            } else if (kind == 2) {
                for (int i = 0; i < S; ++i)
                    col[i] = 0.5;
            } else if (kind == 3) {
                for (int i = 0; i < S; ++i)
                    col[i] = 1.0;
            } else if (kind == 5 && k % 5 == 0) {
                for (int i = 0; i < S; ++i)
                    col[i] = (rng() % 2) ? 0.1 + 0.01 * i : 0.0;
            } else if (kind == 4 && k % 7 == 0) {
                for (int i = 0; i < S; ++i)
                    col[i] = 0.1 + unit(rng);
            } else {
                col[pool[0]] = 0.3;
                col[pool.back()] = 0.9;
            }
        }
    }
    d.planes.assign(C, std::vector<double>((size_t) K * S, 0.0));
    for (int l = 0; l < C; ++l)
        for (int k = 0; k < K; ++k)
            for (int i = 0; i < S; ++i)
                d.planes[l][(size_t) k * S + i] = (k % 4 != 0 || i == (k + l) % S) ? 1.0 : 0.0;
    return d;
}

template <typename Hier, typename Real>
static size_t roundTripMismatches(Probe<Hier, Real>& h, const HierarchicalOps& ops, int S, int K, int tips,
                                  int live = 0) {
    size_t bad = 0;
    std::vector<int> rowOf;
    std::vector<Real> col(S), red, back(S);
    for (int k = 0; k < K; ++k) {
        const HierarchicalReduced<Real>& r = h.classList()[h.classOf()[k]].reduced[live];
        beagle::cpu::hierarchicalRowOfState(ops, S, r, rowOf);
        for (int t = 0; t < tips; ++t) {
            const int planes = t < 4 ? 1 : h.categories();
            for (int l = 0; l < planes; ++l) {
                for (int i = 0; i < S; ++i)
                    col[i] = t < 4 ? ((h.tipState(t, k) >= S || h.tipState(t, k) == i) ? Real(1) : Real(0))
                                   : h.tipValue(t, l, k, i);
                red.resize(r.stateCount);
                for (int x = 0; x < r.stateCount; ++x)
                    red[x] = col[r.repOfRow[x]];
                for (int i = 0; i < S; ++i)
                    back[i] = red[rowOf[i]];
                if (back != col)
                    ++bad;
            }
        }
    }
    return bad;
}

template <typename Real, typename Hier>
static void classCase(const char* label, int S, std::mt19937_64& rng) {
    char tag[128];
    snprintf(tag, sizeof(tag), "%s classes S=%d", label, S);
    const std::string name(tag);
    const int K = 60, C = 2, tips = 8;
    SparseData d = makeSparse(S, K, C, rng);
    setenv("BEAGLE_HRATE_AGGREGATE", "1", 1);
    Probe<Hier, Real> h;
    int rc = h.createInstance(tips, 2 * tips, 4, S, K, 2, 6, C, 0, 0, 0, 0, 0);
    unsetenv("BEAGLE_HRATE_AGGREGATE");
    StateTree tree = makeRandomTree(S, rng, 0.7);
    ModelArrays model = modelArrays(tree);
    std::vector<double> pi = tipFrequencies(tree), rates = { 0.5, 1.5 }, weights(K);
    for (int k = 0; k < K; ++k)
        weights[k] = 1.0 + k;
    rc |= h.setStateFrequencies(0, pi.data()) | h.setCategoryRates(rates.data()) | h.setPatternWeights(weights.data()) |
          h.setEigenDecomposition(0, model.vectors.data(), model.inverse.data(), model.values.data());
    for (int t = 0; t < 4; ++t)
        rc |= h.setTipStates(t, d.states[t].data());
    for (int t = 0; t < 3; ++t)
        rc |= h.setTipPartials(4 + t, d.partials[t].data());
    std::vector<double> full((size_t) C * K * S);
    for (int l = 0; l < C; ++l)
        std::copy(d.planes[l].begin(), d.planes[l].end(), full.begin() + (size_t) l * K * S);
    rc |= h.setPartials(7, full.data());
    const int matrices[2] = { 0, 1 };
    const double lengths[2] = { 0.2, 0.3 };
    rc |= h.updateTransitionMatrices(0, matrices, NULL, NULL, lengths, 2);
    if (rc != 0) {
        report(name + " setup", false, "code " + std::to_string(rc));
        return;
    }
    const int ops[7] = { 9, BEAGLE_OP_NONE, BEAGLE_OP_NONE, 0, 0, 1, 1 };
    h.classes(ops, 1);
    const HierarchicalOps& full0 = h.modelOps(0);
    report(name + " built and forced on", h.classesValid() && h.aggregated() && (int) h.classOf().size() == K, "");
    report(name + " round trip of every tip column", roundTripMismatches(h, full0, S, K, tips) == 0,
           std::to_string(roundTripMismatches(h, full0, S, K, tips)) + " columns differ");
    const HierarchicalReduced<Real>& gap = h.classList()[h.classOf()[3]].reduced[0];
    report(name + " all-gap pattern has S_c = 1", gap.stateCount == 1 && h.classList()[h.classOf()[3]].observed.empty(),
           "S_c " + std::to_string(gap.stateCount));
    bool fullClass = false;
    for (int k = 0; k < K; k += 7)
        fullClass = fullClass || h.classList()[h.classOf()[k]].reduced[0].stateCount == S;
    report(name + " a non-constant column without zeros gives the full class", fullClass, "");

    bool offsetsOk = h.offset().size() == (size_t) K + 1 && h.offset()[K] == h.raggedSize() &&
                     h.stride().size() == (size_t) K;
    std::vector<char> used(offsetsOk ? h.raggedSize() : 0, 0);
    for (int k = 0; k < K && offsetsOk; ++k) {
        const size_t st = (size_t) h.stride()[k];
        offsetsOk = st >= 1 && (st > 1 || h.offset()[k] % 8 == 0) &&
                    h.capacity()[k] == h.classList()[h.classOf()[k]].reduced[0].stateCount;
        for (size_t i = 0; offsetsOk && i < (size_t) C * h.capacity()[k]; ++i) {
            const size_t a = h.offset()[k] + i * st;
            offsetsOk = a < h.raggedSize() && !used[a];
            if (offsetsOk)
                used[a] = 1;
        }
    }
    report(name + " ragged offsets", offsetsOk, "size " + std::to_string(h.raggedSize()));

    const auto* before = h.classList().data();
    h.classes(ops, 1);
    report(name + " no rebuild without a change", h.classList().data() == before, "");

    StateTree other = withFrequencies(tree, rng);
    std::vector<double> otherPi = tipFrequencies(other);
    h.setStateFrequencies(0, otherPi.data());
    h.classes(ops, 1);
    size_t piBad = 0;
    for (const auto& c : h.classList())
        for (int x = 0; x < c.reduced[0].stateCount; ++x)
            if (c.reduced[0].piRed[x] != (Real) other.pi[c.reduced[0].localToFull[x]])
                ++piBad;
    report(name + " piRed follows frequency buffer 0", piBad == 0, std::to_string(piBad) + " rows differ");

    std::vector<int> changed = d.states[0];
    for (int k = 0; k < K; ++k)
        changed[k] = (int) ((k * 5 + 1) % S);
    h.setTipStates(0, changed.data());
    h.classes(ops, 1);
    const HierarchicalClass<Real>& rebuilt = h.classList()[h.classOf()[3]];
    bool leavesOk = std::find(rebuilt.observed.begin(), rebuilt.observed.end(), changed[3]) != rebuilt.observed.end();
    for (int x : rebuilt.observed)
        leavesOk = leavesOk && std::find(rebuilt.reduced[0].tipOf.begin(), rebuilt.reduced[0].tipOf.end(), x) !=
                               rebuilt.reduced[0].tipOf.end();
    report(name + " tip change rebuilds", roundTripMismatches(h, full0, S, K, tips) == 0 && leavesOk, "");

    std::vector<int> partitions(K);
    for (int k = 0; k < K; ++k)
        partitions[k] = (k * 7 + k / 5) % 3;
    h.setPatternPartitions(3, partitions.data());
    report(name + " reorder invalidates", !h.classesValid() && !h.aggregated(), "");
    h.setTipStates(1, d.states[1].data());
    h.setPatternWeights(weights.data());
    bool permuted = true;
    for (int k = 0; k < K; ++k) {
        const int s = d.states[1][k];
        permuted = permuted && h.tipState(1, h.newOrder(k)) == (s < S ? s : S) && h.weight(h.newOrder(k)) == weights[k];
    }
    report(name + " setTipStates and setPatternWeights after a reorder", permuted, "");
    h.classes(ops, 1);
    report(name + " round trip after a reorder", h.aggregated() && roundTripMismatches(h, full0, S, K, tips) == 0, "");

    StateTree second = makeRandomTree(S, rng, 0.7);
    ModelArrays secondModel = modelArrays(second);
    h.setEigenDecomposition(1, secondModel.vectors.data(), secondModel.inverse.data(), secondModel.values.data());
    const int matrix2 = 2;
    h.updateTransitionMatrices(1, &matrix2, NULL, NULL, lengths, 1);
    const int mixedOps[7] = { 9, BEAGLE_OP_NONE, BEAGLE_OP_NONE, 0, 0, 1, 2 };
    h.classes(mixedOps, 1);
    report(name + " a mixed operation turns it off", !h.aggregated() && h.classesValid(), "");
    const int secondOps[7] = { 9, BEAGLE_OP_NONE, BEAGLE_OP_NONE, 0, 2, 1, 2 };
    h.classes(secondOps, 1);
    report(name + " a second character tree takes live slot 1", h.aggregated() &&
           h.liveSlot(h.modelOps(1).topologyId) == 1 && h.liveSlot(h.modelOps(0).topologyId) == 0 &&
           roundTripMismatches(h, h.modelOps(1), S, K, tips, 1) == 0 &&
           roundTripMismatches(h, h.modelOps(0), S, K, tips, 0) == 0, "");
}

template <typename Real, typename Hier>
static void ruleCase(const char* label, int S, int K, const char* env, const char* kernel, bool expectMay,
                     std::mt19937_64& rng) {
    char tag[160];
    const char* blocksEnv = getenv("BEAGLE_HRATE_BLOCKS");
    snprintf(tag, sizeof(tag), "%s rule S=%d K=%d AGGREGATE=%s KERNEL=%s BLOCKS=%s", label, S, K, env ? env : "unset",
             kernel ? kernel : "default", blocksEnv ? blocksEnv : "unset");
    const std::string name(tag);
    if (env)
        setenv("BEAGLE_HRATE_AGGREGATE", env, 1);
    if (kernel)
        setenv("BEAGLE_HRATE_KERNEL", kernel, 1);
    const int tips = 32;
    Probe<Hier, Real> h;
    int rc = h.createInstance(tips, 2 * tips, tips, S, K, 1, 4, 1, 0, 0, 0, 0, 0);
    unsetenv("BEAGLE_HRATE_AGGREGATE");
    unsetenv("BEAGLE_HRATE_KERNEL");
    report(name, rc == 0 && h.mayAggregate() == expectMay, expectMay ? "expected may" : "expected off");
    if (rc != 0 || !expectMay)
        return;
    StateTree tree = makeShapedTree(S, false, rng, 0.7);
    ModelArrays model = modelArrays(tree);
    std::vector<double> pi = tipFrequencies(tree), rates = { 1.0 };
    h.setStateFrequencies(0, pi.data());
    h.setCategoryRates(rates.data());
    h.setEigenDecomposition(0, model.vectors.data(), model.inverse.data(), model.values.data());
    const int matrices[2] = { 0, 1 };
    const double lengths[2] = { 0.2, 0.3 };
    h.updateTransitionMatrices(0, matrices, NULL, NULL, lengths, 2);
    std::vector<int> sparse(K, 0), dense(K);
    for (int t = 0; t < tips; ++t) {
        for (int k = 0; k < K; ++k)
            dense[k] = (int) (rng() % S);
        h.setTipStates(t, dense.data());
    }
    const int ops[7] = { tips + 1, BEAGLE_OP_NONE, BEAGLE_OP_NONE, 0, 0, 1, 1 };
    h.classes(ops, 1);
    const bool forced = env && std::string(env) == "1";
    const bool denseDecision = h.aggregated();
    for (int t = 0; t < tips; ++t)
        h.setTipStates(t, sparse.data());
    h.classes(ops, 1);
    const bool sparseDecision = h.aggregated();
    const bool shapeRoute = forced && !kernel && S <= 8 && S != 7 && !(blocksEnv && std::string(blocksEnv) == "0");
    if (shapeRoute)
        report(name + " forced on runs the shape kernels", h.blocks() && !denseDecision && !sparseDecision, "");
    else if (forced)
        report(name + " forced on for dense and sparse data", denseDecision && sparseDecision, "");
    else if (S >= 256)
        report(name + " decision follows r", denseDecision == (K <= 2) && sparseDecision, "");
    else
        report(name + " r above the threshold at C = 1 keeps it off", !denseDecision && !sparseDecision, "");
}

static double maxRel(const std::vector<double>& a, const std::vector<double>& b) {
    double worst = a.size() == b.size() ? 0.0 : 1.0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        const double scale = std::max(std::fabs(b[i]), 1e-300);
        if (std::isnan(a[i]) || std::isnan(b[i]))
            return std::numeric_limits<double>::infinity();
        if (a[i] != b[i])
            worst = std::max(worst, std::fabs(a[i] - b[i]) / scale);
    }
    return worst;
}

template <typename Hier, typename Real>
struct EntryRun {
    Probe<Hier, Real> h;
    int rc = 0;
    double logL = 0.0;
};

template <typename Hier, typename Real>
static void entrySetup(EntryRun<Hier, Real>& run, const char* env, int S, int K, int C, const SparseData& d,
                       const StateTree& tree, const StateTree& other, bool partitioned) {
    const int tips = 8;
    setenv("BEAGLE_HRATE_AGGREGATE", env, 1);
    Probe<Hier, Real>& h = run.h;
    run.rc = h.createInstance(tips, 12, 4, S, K, 2, 14, C, 8, 0, 0,
                              BEAGLE_FLAG_SCALING_MANUAL | BEAGLE_FLAG_SCALERS_LOG, 0);
    unsetenv("BEAGLE_HRATE_AGGREGATE");
    ModelArrays model = modelArrays(tree);
    std::vector<double> pi = tipFrequencies(tree), otherPi = tipFrequencies(other), weights(K);
    std::vector<double> rates(C), catWeights(C, 1.0 / C);
    for (int l = 0; l < C; ++l)
        rates[l] = 0.4 + 1.2 * l;
    for (int k = 0; k < K; ++k)
        weights[k] = 1.0 + k % 5;
    run.rc |= h.setStateFrequencies(0, pi.data()) | h.setStateFrequencies(1, otherPi.data()) |
              h.setCategoryRates(rates.data()) | h.setCategoryWeights(0, catWeights.data()) |
              h.setPatternWeights(weights.data()) |
              h.setEigenDecomposition(0, model.vectors.data(), model.inverse.data(), model.values.data());
    if (partitioned) {
        std::vector<int> partitions(K);
        for (int k = 0; k < K; ++k)
            partitions[k] = (k * 7 + k / 5) % 3;
        run.rc |= h.setPatternPartitions(3, partitions.data());
        run.rc |= h.setPatternWeights(weights.data());
    }
    for (int t = 0; t < 4; ++t)
        run.rc |= h.setTipStates(t, d.states[t].data());
    for (int t = 0; t < 3; ++t)
        run.rc |= h.setTipPartials(4 + t, d.partials[t].data());
    std::vector<double> full((size_t) C * K * S);
    for (int l = 0; l < C; ++l)
        std::copy(d.planes[l].begin(), d.planes[l].end(), full.begin() + (size_t) l * K * S);
    run.rc |= h.setPartials(7, full.data());
    int matrices[14];
    double lengths[14];
    for (int m = 0; m < 14; ++m) {
        matrices[m] = m;
        lengths[m] = 0.05 + 0.03 * m;
    }
    run.rc |= h.updateTransitionMatrices(0, matrices, NULL, NULL, lengths, 14);
}

static const int kEntryChildren[7][2] = { { 0, 1 }, { 2, 3 }, { 4, 5 }, { 6, 7 }, { 8, 9 }, { 10, 11 }, { 12, 13 } };

template <typename Hier, typename Real>
static double entryEvaluate(EntryRun<Hier, Real>& run, bool partitioned, int frequency, double* byPartition) {
    Probe<Hier, Real>& h = run.h;
    const int cumulative = 7;
    if (!partitioned) {
        int ops[7 * 7];
        for (int n = 0; n < 7; ++n) {
            const int o[7] = { 8 + n, n, BEAGLE_OP_NONE, kEntryChildren[n][0], kEntryChildren[n][0],
                               kEntryChildren[n][1], kEntryChildren[n][1] };
            std::copy(o, o + 7, ops + 7 * n);
        }
        run.rc |= h.updatePartials(ops, 7, BEAGLE_OP_NONE, BEAGLE_PARTIALS_BOTTOM);
        const int scales[7] = { 0, 1, 2, 3, 4, 5, 6 };
        run.rc |= h.resetScaleFactors(cumulative);
        run.rc |= h.accumulate(scales, 7, cumulative);
        const int root = 14, weightsIndex = 0;
        double logL = 0.0;
        run.rc |= h.calculateRootLogLikelihoods(&root, &weightsIndex, &frequency, &cumulative, 1, &logL);
        return logL;
    }
    int ops[3 * 7 * 9];
    int count = 0;
    for (int p = 0; p < 3; ++p)
        for (int n = 0; n < 7; ++n) {
            const int o[9] = { 8 + n, n, BEAGLE_OP_NONE, kEntryChildren[n][0], kEntryChildren[n][0],
                               kEntryChildren[n][1], kEntryChildren[n][1], p, BEAGLE_OP_NONE };
            std::copy(o, o + 9, ops + 9 * count++);
        }
    run.rc |= h.updatePartialsByPartition(ops, count);
    const int scales[7] = { 0, 1, 2, 3, 4, 5, 6 };
    for (int p = 0; p < 3; ++p) {
        run.rc |= h.resetScaleFactorsByPartition(cumulative, p);
        run.rc |= h.accumulateScaleFactorsByPartition(scales, 7, cumulative, p);
    }
    const int roots[3] = { 14, 14, 14 }, weightsIndex[3] = { 0, 0, 0 }, freqs[3] = { frequency, frequency, frequency },
              cums[3] = { cumulative, cumulative, cumulative }, parts[3] = { 0, 1, 2 };
    double logL = 0.0;
    run.rc |= h.calculateRootLogLikelihoodsByPartition(roots, weightsIndex, freqs, cums, parts, 3, 1, byPartition,
                                                       &logL);
    return logL;
}

template <typename Hier, typename Real>
static std::vector<double> entryPartials(EntryRun<Hier, Real>& run, int buffer, int scale, int S, int K, int C) {
    std::vector<double> out((size_t) C * K * S);
    run.rc |= run.h.getPartials(buffer, scale, out.data());
    return out;
}

template <typename Real, typename Hier>
static void entryCase(const char* label, int S, bool partitioned, std::mt19937_64& rng) {
    char tag[128];
    snprintf(tag, sizeof(tag), "%s entry points S=%d%s", label, S, partitioned ? " partitioned" : "");
    const std::string name(tag);
    const int K = 60, C = 2;
    const bool dp = sizeof(Real) == 8;
    const double tolL = dp ? 1e-13 : 1e-6, tolP = dp ? 1e-12 : 2e-5;
    SparseData d = makeSparse(S, K, C, rng);
    StateTree tree = makeRandomTree(S, rng, 0.7);
    StateTree other = withFrequencies(tree, rng);
    EntryRun<Hier, Real> a, b;
    entrySetup(a, "0", S, K, C, d, tree, other, partitioned);
    entrySetup(b, "1", S, K, C, d, tree, other, partitioned);
    double partsA[3] = { 0, 0, 0 }, partsB[3] = { 0, 0, 0 };
    const double logLA = entryEvaluate(a, partitioned, 0, partsA);
    const double logLB = entryEvaluate(b, partitioned, 0, partsB);
    if (a.rc != 0 || b.rc != 0) {
        report(name + " setup", false, "codes " + std::to_string(a.rc) + " " + std::to_string(b.rc));
        return;
    }
    report(name + " ragged root used when aggregated", b.h.raggedLive(14) && !a.h.raggedLive(14) && b.h.aggregated(),
           "");
    double dl = std::fabs(logLB - logLA) / std::fabs(logLA);
    for (int p = 0; partitioned && p < 3; ++p)
        dl = std::max(dl, std::fabs(partsB[p] - partsA[p]) / std::fabs(partsA[p]));
    report(name + " root likelihood", dl <= tolL, relDetail(dl));

    double dp1 = 0.0, dp2 = 0.0;
    for (int n = 8; n <= 14; ++n) {
        dp1 = std::max(dp1, maxRel(entryPartials(b, n, BEAGLE_OP_NONE, S, K, C), entryPartials(a, n, BEAGLE_OP_NONE, S, K, C)));
        dp2 = std::max(dp2, maxRel(entryPartials(b, n, 7, S, K, C), entryPartials(a, n, 7, S, K, C)));
    }
    report(name + " getPartials broadcast", dp1 <= tolP, relDetail(dp1));
    report(name + " getPartials with the cumulative scale", dp2 <= tolP, relDetail(dp2));

    size_t tipBad = 0;
    for (int t = 4; t < 8; ++t) {
        for (int k = 0; k < K; ++k) {
            const HierarchicalReduced<Real>& r = b.h.classList()[b.h.classOf()[k]].reduced[0];
            for (int x = 0; x < r.stateCount; ++x)
                for (int l = 0; l < C; ++l)
                    if (b.h.ragged(t)[b.h.offset()[k] + (size_t) (x * C + l) * b.h.stride()[k]] != b.h.denseValue(t, l, k, r.repOfRow[x]))
                        ++tipBad;
        }
    }
    report(name + " ragged tip copies", tipBad == 0, std::to_string(tipBad) + " values differ");

    double logL1A = 0.0, logL1B = 0.0;
    const int root = 14, weightsIndex = 0, frequency = 1, cumulative = 7;
    a.rc |= a.h.calculateRootLogLikelihoods(&root, &weightsIndex, &frequency, &cumulative, 1, &logL1A);
    b.rc |= b.h.calculateRootLogLikelihoods(&root, &weightsIndex, &frequency, &cumulative, 1, &logL1B);
    const double dlf = std::fabs(logL1B - logL1A) / std::fabs(logL1A);
    report(name + " root likelihood with frequency buffer 1", dlf <= tolL && logL1A != logLA, relDetail(dlf));

    const int spare = 15;
    const std::vector<double> rootA = entryPartials(a, 14, BEAGLE_OP_NONE, S, K, C);
    b.rc |= b.h.setPartials(spare, rootA.data());
    double logLS = 0.0;
    const int zero = 0;
    b.rc |= b.h.calculateRootLogLikelihoods(&spare, &weightsIndex, &zero, &cumulative, 1, &logLS);
    const double dls = std::fabs(logLS - logLA) / std::fabs(logLA);
    report(name + " setPartials compresses an internal buffer", b.h.raggedLive(spare) && dls <= tolL, relDetail(dls));
    const double dlsP = maxRel(entryPartials(b, spare, BEAGLE_OP_NONE, S, K, C), rootA);
    report(name + " setPartials then getPartials", dlsP <= tolP, relDetail(dlsP));

    b.rc |= b.h.setRootPrePartials(&spare, &frequency, 1);
    std::vector<double> pre = entryPartials(b, spare, BEAGLE_OP_NONE, S, K, C);
    const std::vector<double> otherPi = tipFrequencies(other);
    size_t preBad = b.h.raggedLive(spare) ? 1 : 0;
    for (int l = 0; l < C; ++l)
        for (int k = 0; k < K; ++k)
            for (int i = 0; i < S; ++i)
                if (pre[((size_t) l * K + k) * S + i] != (double) (Real) otherPi[i])
                    ++preBad;
    const double* piNode = b.h.piNode(1, b.h.classOps());
    for (int k = 0; k < K; ++k) {
        const HierarchicalReduced<Real>& r = b.h.classList()[b.h.classOf()[k]].reduced[0];
        for (int x = 0; x < r.stateCount; ++x)
            for (int l = 0; l < C; ++l)
                if (b.h.ragged(spare)[b.h.offset()[k] + (size_t) (x * C + l) * b.h.stride()[k]] != (Real) piNode[r.localToFull[x]])
                    ++preBad;
    }
    report(name + " setRootPrePartials writes piNode per row, getPartials stays dense", preBad == 0,
           std::to_string(preBad) + " values differ");

    std::vector<double> newWeights(K);
    for (int k = 0; k < K; ++k)
        newWeights[k] = 0.5 + (k * 3) % 7;
    a.rc |= a.h.setPatternWeights(newWeights.data());
    b.rc |= b.h.setPatternWeights(newWeights.data());
    const double logLWA = entryEvaluate(a, partitioned, 0, partsA);
    const double logLWB = entryEvaluate(b, partitioned, 0, partsB);
    const double dlw = std::fabs(logLWB - logLWA) / std::fabs(logLWA);
    report(name + " setPatternWeights after the first evaluation", dlw <= tolL && logLWA != logLA, relDetail(dlw));

    StateTree secondTree = makeRandomTree(S, rng, 0.7);
    ModelArrays second = modelArrays(secondTree);
    const int matrix13 = 13;
    const double length13 = 0.05 + 0.03 * 13;
    for (EntryRun<Hier, Real>* run : { &a, &b }) {
        run->rc |= run->h.setEigenDecomposition(1, second.vectors.data(), second.inverse.data(), second.values.data());
        run->rc |= run->h.updateTransitionMatrices(1, &matrix13, NULL, NULL, &length13, 1);
    }
    const int rootOp[7] = { 14, 6, BEAGLE_OP_NONE, 12, 12, 13, 13 };
    const int offOps[14] = { 12, 4, BEAGLE_OP_NONE, 8, 8, 9, 9, 14, 6, BEAGLE_OP_NONE, 12, 12, 13, 13 };
    const int matrix8 = 8;
    const double length8 = 0.7;
    for (EntryRun<Hier, Real>* run : { &a, &b }) {
        run->rc |= run->h.updateTransitionMatrices(0, &matrix8, NULL, NULL, &length8, 1);
        run->rc |= run->h.updatePartials(offOps, 2, BEAGLE_OP_NONE, BEAGLE_PARTIALS_BOTTOM);
    }
    double dpe = maxRel(entryPartials(b, 14, BEAGLE_OP_NONE, S, K, C), entryPartials(a, 14, BEAGLE_OP_NONE, S, K, C));
    for (int n = 8; n < 14; ++n)
        dpe = std::max(dpe, maxRel(entryPartials(b, n, BEAGLE_OP_NONE, S, K, C),
                                   entryPartials(a, n, BEAGLE_OP_NONE, S, K, C)));
    report(name + " turning aggregation off expands the buffers", a.rc == 0 && b.rc == 0 && !b.h.aggregated() &&
           !b.h.raggedLive(12) && dpe <= tolP, relDetail(dpe));
    for (EntryRun<Hier, Real>* run : { &a, &b })
        run->rc |= run->h.updateTransitionMatrices(0, &matrix13, NULL, NULL, &length13, 1);
    a.rc |= a.h.updatePartials(rootOp, 1, BEAGLE_OP_NONE, BEAGLE_PARTIALS_BOTTOM);
    b.rc |= b.h.updatePartials(rootOp, 1, BEAGLE_OP_NONE, BEAGLE_PARTIALS_BOTTOM);
    const double dpc = maxRel(entryPartials(b, 14, BEAGLE_OP_NONE, S, K, C),
                              entryPartials(a, 14, BEAGLE_OP_NONE, S, K, C));
    size_t childBad = 0;
    for (int n : { 12, 13 })
        for (int k = 0; k < K; ++k) {
            const HierarchicalReduced<Real>& r = b.h.classList()[b.h.classOf()[k]].reduced[0];
            for (int x = 0; x < r.stateCount; ++x)
                for (int l = 0; l < C; ++l)
                    if (b.h.ragged(n)[b.h.offset()[k] + (size_t) (x * C + l) * b.h.stride()[k]] != b.h.denseValue(n, l, k, r.repOfRow[x]))
                        ++childBad;
        }
    report(name + " turning it back on compresses the dense children", a.rc == 0 && b.rc == 0 && b.h.aggregated() &&
           b.h.raggedLive(12) && b.h.raggedLive(14) && childBad == 0 && dpc <= tolP, relDetail(dpc));

    std::vector<int> changed = d.states[0];
    for (int k = 0; k < K; ++k)
        changed[k] = (int) ((k * 5 + 1) % S);
    entryEvaluate(b, partitioned, 0, partsB);
    a.rc |= a.h.setTipStates(0, changed.data());
    b.rc |= b.h.setTipStates(0, changed.data());
    const unsigned long generation = b.h.classGeneration();
    const double logL2A = entryEvaluate(a, partitioned, 0, partsA);
    const double logL2B = entryEvaluate(b, partitioned, 0, partsB);
    const double dl2 = std::fabs(logL2B - logL2A) / std::fabs(logL2A);
    report(name + " a tip change rebuilds and recompresses", b.h.classGeneration() == generation + 1 &&
           b.h.raggedLive(14) && !b.h.raggedLive(spare) && dl2 <= tolL && logL2A != logLA, relDetail(dl2));
}

template <typename Real, typename Hier>
static void laneCase(const char* label, int S, int C, int poolMax, std::mt19937_64& rng) {
    char tag[128];
    snprintf(tag, sizeof(tag), "%s lane kernels S=%d C=%d pool=%d", label, S, C, poolMax);
    const std::string name(tag);
    const int K = 60;
    const bool dp = sizeof(Real) == 8;
    const double tolL = dp ? 1e-13 : 1e-6, tolP = dp ? 1e-12 : 2e-5;
    SparseData d = makeSparse(S, K, C, rng, poolMax);
    StateTree tree = makeRandomTree(S, rng, 0.7);
    StateTree other = withFrequencies(tree, rng);
    EntryRun<Hier, Real> a, b;
    entrySetup(a, "0", S, K, C, d, tree, other, false);
    entrySetup(b, "1", S, K, C, d, tree, other, false);
    double parts[3] = { 0, 0, 0 };
    const double logLA = entryEvaluate(a, false, 0, parts);
    const double logLB = entryEvaluate(b, false, 0, parts);
    if (a.rc != 0 || b.rc != 0 || !b.h.aggregated()) {
        report(name + " setup", false, "codes " + std::to_string(a.rc) + " " + std::to_string(b.rc));
        return;
    }
    size_t wide = 0, tables = 0;
    for (const auto& c : b.h.classList()) {
        const HierarchicalReduced<Real>& r = c.reduced[0];
        if (r.stateCount < 2)
            continue;
        if (r.observedCount > beagle::cpu::kHierarchicalLaneStateMax)
            ++wide;
        if (!r.laneDepth.empty())
            ++tables;
    }
    const bool shape = poolMax > beagle::cpu::kHierarchicalLaneStateMax ? wide > 0 : tables > 0;
    report(name + " classes take the expected state-child form", shape,
           std::to_string(wide) + " wide, " + std::to_string(tables) + " with path tables");
    const double dl = std::fabs(logLB - logLA) / std::fabs(logLA);
    report(name + " root likelihood", dl <= tolL, relDetail(dl));
    double dp1 = 0.0;
    for (int n = 8; n <= 14; ++n)
        dp1 = std::max(dp1, maxRel(entryPartials(b, n, BEAGLE_OP_NONE, S, K, C), entryPartials(a, n, BEAGLE_OP_NONE, S, K, C)));
    report(name + " partials", dp1 <= tolP, relDetail(dp1));
}

template <typename Real, typename Hier>
static void autoEntryCase(const char* label, std::mt19937_64& rng) {
    const std::string name = std::string(label) + " entry points S=256 automatic rule";
    const int S = 256, K = 60, C = 1;
    SparseData d = makeSparse(S, K, C, rng);
    for (int t = 0; t < 3; ++t)
        for (int k = 0; k < K; ++k)
            for (int i = 0; i < S; ++i)
                d.partials[t][(size_t) k * S + i] = (d.states[t][k] >= S || d.states[t][k] == i) ? 1.0 : 0.0;
    std::fill(d.planes[0].begin(), d.planes[0].end(), 1.0);
    StateTree tree = makeRandomTree(S, rng, 0.7);
    StateTree other = withFrequencies(tree, rng);
    EntryRun<Hier, Real> a, b;
    entrySetup(a, "0", S, K, C, d, tree, other, false);
    entrySetup(b, "auto", S, K, C, d, tree, other, false);
    const double logLA = entryEvaluate(a, false, 0, NULL);
    const double logLB = entryEvaluate(b, false, 0, NULL);
    const double dl = std::fabs(logLB - logLA) / std::fabs(logLA);
    const double dp = maxRel(entryPartials(b, 14, 7, S, K, C), entryPartials(a, 14, 7, S, K, C));
    report(name + " aggregates", a.rc == 0 && b.rc == 0 && b.h.aggregated() && b.h.raggedLive(14) &&
           !a.h.raggedLive(14) && dl <= 1e-13 && dp <= 1e-12, relDetail(std::max(dl, dp)));
}

template <typename Hier, typename Real>
struct MoveChain {
    Probe<Hier, Real> h;
    int rc = 0;
    int eigen = 0;
    int nodeSet[7] = { 0, 0, 0, 0, 0, 0, 0 };
    int matrixSet[14] = { 0 };
    double length[14] = { 0 };
    bool partitioned = false;

    int nodeBuffer(int n) const { return 8 + n + 7 * nodeSet[n]; }
    int childBuffer(int c) const { return c < 8 ? c : nodeBuffer(c - 8); }
    int matrix(int b) const { return b + 14 * matrixSet[b]; }

    void setup(const char* env, int S, int K, int C, const SparseData& d, const StateTree& tree, bool byPartition) {
        partitioned = byPartition;
        setenv("BEAGLE_HRATE_AGGREGATE", env, 1);
        rc = h.createInstance(8, 18, 4, S, K, 2, 32, C, 17, 0, 0,
                              BEAGLE_FLAG_SCALING_MANUAL | BEAGLE_FLAG_SCALERS_LOG, 0);
        unsetenv("BEAGLE_HRATE_AGGREGATE");
        std::vector<double> pi = tipFrequencies(tree), weights(K), rates(C), catWeights(C, 1.0 / C);
        for (int l = 0; l < C; ++l)
            rates[l] = 0.4 + 1.2 * l;
        for (int k = 0; k < K; ++k)
            weights[k] = 1.0 + k % 5;
        rc |= h.setStateFrequencies(0, pi.data()) | h.setCategoryRates(rates.data()) |
              h.setCategoryWeights(0, catWeights.data()) | h.setPatternWeights(weights.data());
        if (partitioned) {
            std::vector<int> partitions(K);
            for (int k = 0; k < K; ++k)
                partitions[k] = (k * 7 + k / 5) % 3;
            rc |= h.setPatternPartitions(3, partitions.data());
            rc |= h.setPatternWeights(weights.data());
        }
        for (int t = 0; t < 4; ++t)
            rc |= h.setTipStates(t, d.states[t].data());
        for (int t = 0; t < 3; ++t)
            rc |= h.setTipPartials(4 + t, d.partials[t].data());
        std::vector<double> full((size_t) C * K * S);
        for (int l = 0; l < C; ++l)
            std::copy(d.planes[l].begin(), d.planes[l].end(), full.begin() + (size_t) l * K * S);
        rc |= h.setPartials(7, full.data());
        for (int b = 0; b < 14; ++b)
            length[b] = 0.05 + 0.03 * b;
    }

    void upload(int e, const StateTree& tree) {
        ModelArrays model = modelArrays(tree);
        rc |= h.setEigenDecomposition(e, model.vectors.data(), model.inverse.data(), model.values.data());
    }

    void matrices(const std::vector<int>& branches) {
        for (int b : branches) {
            const int m = matrix(b);
            rc |= h.updateTransitionMatrices(eigen, &m, NULL, NULL, &length[b], 1);
        }
    }

    void nodes(const std::vector<int>& list) {
        std::vector<int> ops;
        for (int p = 0; p < (partitioned ? 3 : 1); ++p)
            for (int n : list) {
                const int c1 = kEntryChildren[n][0], c2 = kEntryChildren[n][1];
                const int o[7] = { nodeBuffer(n), nodeBuffer(n) - 8, BEAGLE_OP_NONE, childBuffer(c1), matrix(c1),
                                   childBuffer(c2), matrix(c2) };
                ops.insert(ops.end(), o, o + 7);
                if (partitioned) {
                    ops.push_back(p);
                    ops.push_back(BEAGLE_OP_NONE);
                }
            }
        if (partitioned)
            rc |= h.updatePartialsByPartition(ops.data(), (int) ops.size() / 9);
        else
            rc |= h.updatePartials(ops.data(), (int) ops.size() / 7, BEAGLE_OP_NONE, BEAGLE_PARTIALS_BOTTOM);
    }

    double evaluate() {
        int scales[7];
        for (int n = 0; n < 7; ++n)
            scales[n] = nodeBuffer(n) - 8;
        const int cumulative = 16, root = nodeBuffer(6), weightsIndex = 0, frequency = 0;
        double logL = 0.0;
        if (!partitioned) {
            rc |= h.resetScaleFactors(cumulative);
            rc |= h.accumulate(scales, 7, cumulative);
            rc |= h.calculateRootLogLikelihoods(&root, &weightsIndex, &frequency, &cumulative, 1, &logL);
            return logL;
        }
        for (int p = 0; p < 3; ++p) {
            rc |= h.resetScaleFactorsByPartition(cumulative, p);
            rc |= h.accumulateScaleFactorsByPartition(scales, 7, cumulative, p);
        }
        const int roots[3] = { root, root, root }, w[3] = { 0, 0, 0 }, f[3] = { 0, 0, 0 },
                  cums[3] = { cumulative, cumulative, cumulative }, parts[3] = { 0, 1, 2 };
        double byPartition[3];
        rc |= h.calculateRootLogLikelihoodsByPartition(roots, w, f, cums, parts, 3, 1, byPartition, &logL);
        return logL;
    }
};

static const int kMoveParent[7] = { 4, 4, 5, 5, 6, 6, -1 };

template <typename Hier, typename Real>
static void chainFull(MoveChain<Hier, Real>& c, const StateTree& tree) {
    c.eigen = 1 - c.eigen;
    c.upload(c.eigen, tree);
    std::vector<int> all;
    for (int b = 0; b < 14; ++b) {
        c.matrixSet[b] = 1 - c.matrixSet[b];
        all.push_back(b);
    }
    c.matrices(all);
    for (int n = 0; n < 7; ++n)
        c.nodeSet[n] = 1 - c.nodeSet[n];
    c.nodes({ 0, 1, 2, 3, 4, 5, 6 });
}

template <typename Hier, typename Real>
static void chainBranch(MoveChain<Hier, Real>& c, int branch, double length) {
    c.matrixSet[branch] = 1 - c.matrixSet[branch];
    c.length[branch] = length;
    c.matrices({ branch });
    int n = 0;
    while (kEntryChildren[n][0] != branch && kEntryChildren[n][1] != branch)
        ++n;
    std::vector<int> path;
    for (; n >= 0; n = kMoveParent[n]) {
        c.nodeSet[n] = 1 - c.nodeSet[n];
        path.push_back(n);
    }
    c.nodes(path);
}

static StateTree withScaledLambda(const StateTree& tree, double factor) {
    StateTree out = tree;
    for (double& l : out.lambda)
        l *= factor;
    return out;
}

template <typename Real, typename Hier>
static void topologyMoveCase(const char* label, int S, bool partitioned, std::mt19937_64& rng) {
    char tag[128];
    snprintf(tag, sizeof(tag), "%s topology moves S=%d%s", label, S, partitioned ? " partitioned" : "");
    const std::string name(tag);
    const int K = 60, C = 2;
    const bool dp = sizeof(Real) == 8;
    const double tol = dp ? 1e-12 : 1e-5;
    SparseData d = makeSparse(S, K, C, rng);
    StateTree current = makeRandomTree(S, rng, 0.7);
    MoveChain<Hier, Real> a, b;
    a.setup("0", S, K, C, d, current, partitioned);
    b.setup("1", S, K, C, d, current, partitioned);
    double worst = 0.0;
    int evaluations = 0, raggedMisses = 0, notAggregated = 0;
    auto check = [&]() {
        const double la = a.evaluate(), lb = b.evaluate();
        worst = std::max(worst, std::fabs(lb - la) / std::fabs(la));
        ++evaluations;
        notAggregated += b.h.aggregated() ? 0 : 1;
        for (int n = 0; n < 7; ++n)
            raggedMisses += b.h.raggedLive(b.nodeBuffer(n)) ? 0 : 1;
    };
    auto both = [&](auto&& step) {
        step(a);
        step(b);
    };
    both([&](auto& c) { chainFull(c, current); });
    check();
    const size_t firstSize = b.h.raggedSize();
    size_t peakSize = firstSize;
    struct Saved { int eigen; int nodeSet[7]; int matrixSet[14]; double length[14]; };
    auto save = [](auto& c) {
        Saved s;
        s.eigen = c.eigen;
        std::copy(c.nodeSet, c.nodeSet + 7, s.nodeSet);
        std::copy(c.matrixSet, c.matrixSet + 14, s.matrixSet);
        std::copy(c.length, c.length + 14, s.length);
        return s;
    };
    auto restore = [](auto& c, const Saved& s) {
        c.eigen = s.eigen;
        std::copy(s.nodeSet, s.nodeSet + 7, c.nodeSet);
        std::copy(s.matrixSet, s.matrixSet + 14, c.matrixSet);
        std::copy(s.length, s.length + 14, c.length);
    };
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    int accepted = 0, rejected = 0, peakLive = 0;
    for (int step = 0; step < 24; ++step) {
        const Saved sa = save(a), sb = save(b);
        const int kind = step % 3;
        StateTree proposal = current;
        if (kind == 0) {
            proposal = makeRandomTree(S, rng, 0.7);
            both([&](auto& c) { chainFull(c, proposal); });
        } else if (kind == 1) {
            proposal = withScaledLambda(current, 0.8 + 0.4 * unit(rng));
            both([&](auto& c) { chainFull(c, proposal); });
        } else {
            const int branch = (int) (rng() % 14);
            const double length = 0.02 + 0.3 * unit(rng);
            both([&](auto& c) { chainBranch(c, branch, length); });
        }
        check();
        int live = 0;
        for (int s = 0; s < 3; ++s)
            live += b.h.liveId(s) >= 0 ? 1 : 0;
        peakLive = std::max(peakLive, live);
        peakSize = std::max(peakSize, b.h.raggedSize());
        if ((step / 3) % 2 == 1) {
            restore(a, sa);
            restore(b, sb);
            ++rejected;
            check();
        } else {
            current = proposal;
            ++accepted;
        }
    }
    report(name + " chain against the dense oracle", a.rc == 0 && b.rc == 0 && worst <= tol,
           relDetail(worst) + ", " + std::to_string(evaluations) + " evaluations, " + std::to_string(accepted) +
           " accepted, " + std::to_string(rejected) + " rejected");
    report(name + " memory stays ragged", raggedMisses == 0 && notAggregated == 0 && peakLive >= 2,
           std::to_string(raggedMisses) + " node buffers dense, " + std::to_string(notAggregated) +
           " dense calls, peak live trees " + std::to_string(peakLive) + ", ragged values per buffer " +
           std::to_string(firstSize) + " first, " + std::to_string(peakSize) + " peak, dense " +
           std::to_string((size_t) C * K * S));

    size_t staleRagged = 0;
    for (int buffer = 8; buffer < 22; ++buffer)
        staleRagged += b.h.raggedLive(buffer) ? 1 : 0;
    report(name + " stale buffers keep their ragged copies", staleRagged == 14, std::to_string(staleRagged) + " of 14");
}

template <typename Real, typename Hier>
static void topologyEvictionCase(const char* label, int S, std::mt19937_64& rng) {
    char tag[128];
    snprintf(tag, sizeof(tag), "%s topology eviction S=%d", label, S);
    const std::string name(tag);
    const int K = 60, C = 2;
    const bool dp = sizeof(Real) == 8;
    const double tol = dp ? 1e-12 : 1e-5;
    SparseData d = makeSparse(S, K, C, rng);
    std::vector<StateTree> trees;
    for (int i = 0; i < 4; ++i)
        trees.push_back(makeRandomTree(S, rng, 0.7));
    MoveChain<Hier, Real> a, b;
    a.setup("0", S, K, C, d, trees[0], false);
    b.setup("1", S, K, C, d, trees[0], false);
    double worst = 0.0;
    auto rootOf = [&](auto& c, int buffer) {
        const int cumulative = 16, weightsIndex = 0, frequency = 0;
        double logL = 0.0;
        c.rc |= c.h.resetScaleFactors(cumulative);
        c.rc |= c.h.calculateRootLogLikelihoods(&buffer, &weightsIndex, &frequency, &cumulative, 1, &logL);
        return logL;
    };
    auto compare = [&](int buffer) {
        const double la = rootOf(a, buffer), lb = rootOf(b, buffer);
        worst = std::max(worst, std::fabs(lb - la) / std::fabs(la));
    };
    auto subtree = [&](auto& c, int tree, int eigen, int buffer, int m1, int m2, int child1, int child2) {
        c.upload(eigen, trees[tree]);
        const int ms[2] = { m1, m2 };
        const double ls[2] = { 0.11 + 0.01 * tree, 0.23 };
        c.rc |= c.h.updateTransitionMatrices(eigen, ms, NULL, NULL, ls, 2);
        const int op[7] = { buffer, BEAGLE_OP_NONE, BEAGLE_OP_NONE, child1, m1, child2, m2 };
        c.rc |= c.h.updatePartials(op, 1, BEAGLE_OP_NONE, BEAGLE_PARTIALS_BOTTOM);
    };
    for (auto* c : { &a, &b }) {
        subtree(*c, 0, 0, 8, 0, 1, 0, 1);
        subtree(*c, 1, 1, 9, 2, 3, 2, 3);
        subtree(*c, 2, 0, 10, 4, 5, 4, 5);
    }
    for (int buffer : { 8, 9, 10 })
        compare(buffer);
    const bool threeLive = b.h.raggedLive(8) && b.h.raggedLive(9) && b.h.raggedLive(10);
    for (auto* c : { &a, &b })
        subtree(*c, 3, 1, 11, 6, 7, 6, 7);
    compare(11);
    const bool evicted = !b.h.raggedLive(8) && b.h.raggedLive(9) && b.h.raggedLive(10) && b.h.raggedLive(11);
    compare(8);
    report(name + " a fourth tree evicts the oldest and expands its buffer", threeLive && evicted && worst <= tol,
           relDetail(worst));
    for (auto* c : { &a, &b })
        subtree(*c, 0, 0, 12, 8, 9, 8, 4);
    compare(12);
    report(name + " the expanded buffer feeds its own tree again", b.h.aggregated() && b.h.raggedLive(12) &&
           worst <= tol, relDetail(worst));
    for (auto* c : { &a, &b })
        subtree(*c, 0, 0, 13, 10, 11, 9, 5);
    compare(13);
    report(name + " a child from another tree runs the call dense", !b.h.aggregated() && !b.h.raggedLive(13) &&
           worst <= tol, relDetail(worst));
    for (auto* c : { &a, &b })
        subtree(*c, 0, 0, 14, 12, 13, 12, 6);
    compare(14);
    report(name + " the next consistent call aggregates again", b.h.aggregated() && b.h.raggedLive(14) &&
           worst <= tol && a.rc == 0 && b.rc == 0, relDetail(worst));
}


template <typename Hier, typename Real>
struct SupportRun {
    Probe<Hier, Real> h;
    int rc = 0;
};

template <typename Real, typename Hier>
static void supportCase(const char* label, int S, int C, std::mt19937_64& rng) {
    char tag[128];
    snprintf(tag, sizeof(tag), "%s support build S=%d C=%d", label, S, C);
    const std::string name(tag);
    const int K = 3, tips = 8;
    const bool dp = sizeof(Real) == 8;
    const double tol = dp ? 1e-12 : 1e-5;
    std::vector<std::vector<int>> states(tips, std::vector<int>(K));
    for (int k = 0; k < K; ++k) {
        const int pool[2] = { (int) (rng() % S), (int) (rng() % S) };
        for (int t = 0; t < tips; ++t)
            states[t][k] = pool[rng() % 2];
    }
    StateTree tree = makeRandomTree(S, rng, 0.7);
    SupportRun<Hier, Real> a, b, c;
    std::vector<double> rates(C), weights(C, 1.0 / C), patternWeights(K, 1.0);
    for (int l = 0; l < C; ++l)
        rates[l] = 0.4 + 1.2 * l;
    double length[14];
    for (int m = 0; m < 14; ++m)
        length[m] = 0.05 + 0.03 * m;
    int matrices[14];
    for (int m = 0; m < 14; ++m)
        matrices[m] = m;
    auto setup = [&](SupportRun<Hier, Real>& run, const char* env, const char* support) {
        setenv("BEAGLE_HRATE_AGGREGATE", env, 1);
        if (support)
            setenv("BEAGLE_HRATE_SUPPORT", support, 1);
        run.rc = run.h.createInstance(tips, 7, 8, S, K, 2, 14, C, 8, 0, 0,
                                      BEAGLE_FLAG_SCALING_MANUAL | BEAGLE_FLAG_SCALERS_LOG, 0);
        unsetenv("BEAGLE_HRATE_AGGREGATE");
        unsetenv("BEAGLE_HRATE_SUPPORT");
        ModelArrays model = modelArrays(tree);
        std::vector<double> pi = tipFrequencies(tree);
        run.rc |= run.h.setStateFrequencies(0, pi.data()) | run.h.setCategoryRates(rates.data()) |
                  run.h.setCategoryWeights(0, weights.data()) | run.h.setPatternWeights(patternWeights.data()) |
                  run.h.setEigenDecomposition(0, model.vectors.data(), model.inverse.data(), model.values.data());
        for (int t = 0; t < tips; ++t)
            run.rc |= run.h.setTipStates(t, states[t].data());
    };
    setup(a, "0", NULL);
    setup(b, "1", NULL);
    setup(c, "1", "0");
    auto evaluate = [&](SupportRun<Hier, Real>& run) {
        run.rc |= run.h.updateTransitionMatrices(0, matrices, NULL, NULL, length, 14);
        int ops[7 * 7];
        for (int n = 0; n < 7; ++n) {
            const int o[7] = { 8 + n, n, BEAGLE_OP_NONE, kEntryChildren[n][0], kEntryChildren[n][0],
                               kEntryChildren[n][1], kEntryChildren[n][1] };
            std::copy(o, o + 7, ops + 7 * n);
        }
        run.rc |= run.h.updatePartials(ops, 7, BEAGLE_OP_NONE, BEAGLE_PARTIALS_BOTTOM);
        const int scales[7] = { 0, 1, 2, 3, 4, 5, 6 }, cumulative = 7, root = 14, w = 0, f = 0;
        run.rc |= run.h.resetScaleFactors(cumulative);
        run.rc |= run.h.accumulate(scales, 7, cumulative);
        double logL = 0.0;
        run.rc |= run.h.calculateRootLogLikelihoods(&root, &w, &f, &cumulative, 1, &logL);
        return logL;
    };
    double worst = 0.0;
    bool bitwise = true;
    auto step = [&]() {
        const double la = evaluate(a), lb = evaluate(b), lc = evaluate(c);
        worst = std::max(worst, std::fabs(lb - la) / std::fabs(la));
        bitwise = bitwise && lb == lc;
        return lb;
    };
    step();
    for (int m = 0; m < 14; ++m)
        length[m] *= 1.3;
    step();
    const bool restricted = b.h.slot(0).supportGeneration != 0 && c.h.slot(0).supportGeneration == 0 &&
                            b.h.supportNodes(0) < (size_t) (S - 1);
    report(name + " restricted after the first build", restricted && bitwise && worst <= tol,
           std::to_string(b.h.supportNodes(0)) + " of " + std::to_string(S - 1) + " internal nodes, " +
           relDetail(worst));
    std::vector<double> pb((size_t) C * S * S), pc((size_t) C * S * S);
    b.rc |= b.h.getTransitionMatrix(3, pb.data());
    c.rc |= c.h.getTransitionMatrix(3, pc.data());
    report(name + " getTransitionMatrix completes the slot", pb == pc && b.h.slot(3).supportGeneration == 0, "");
    std::vector<double> pi = tipFrequencies(withFrequencies(tree, rng));
    for (auto* run : { &a, &b, &c })
        run->rc |= run->h.setStateFrequencies(0, pi.data());
    step();
    for (int l = 0; l < C; ++l)
        rates[l] *= 1.1;
    for (auto* run : { &a, &b, &c })
        run->rc |= run->h.setCategoryRates(rates.data());
    step();
    ModelArrays scaled = modelArrays(withScaledLambda(tree, 1.4));
    for (auto* run : { &a, &b, &c })
        run->rc |= run->h.setEigenDecomposition(0, scaled.vectors.data(), scaled.inverse.data(), scaled.values.data());
    step();
    report(name + " frequency, rate and lambda changes", bitwise && worst <= tol, relDetail(worst));
    for (int k = 0; k < K; ++k)
        states[0][k] = (states[0][k] + S / 2) % S;
    for (auto* run : { &a, &b, &c })
        run->rc |= run->h.setTipStates(0, states[0].data());
    int ops[7 * 7];
    for (int n = 0; n < 7; ++n) {
        const int o[7] = { 8 + n, n, BEAGLE_OP_NONE, kEntryChildren[n][0], kEntryChildren[n][0],
                           kEntryChildren[n][1], kEntryChildren[n][1] };
        std::copy(o, o + 7, ops + 7 * n);
    }
    double logL[3];
    int i = 0;
    for (auto* run : { &a, &b, &c }) {
        run->rc |= run->h.updatePartials(ops, 7, BEAGLE_OP_NONE, BEAGLE_PARTIALS_BOTTOM);
        const int scales[7] = { 0, 1, 2, 3, 4, 5, 6 }, cumulative = 7, root = 14, w = 0, f = 0;
        run->rc |= run->h.resetScaleFactors(cumulative);
        run->rc |= run->h.accumulate(scales, 7, cumulative);
        run->rc |= run->h.calculateRootLogLikelihoods(&root, &w, &f, &cumulative, 1, &logL[i++]);
    }
    const double dt = std::fabs(logL[1] - logL[0]) / std::fabs(logL[0]);
    report(name + " a tip change completes the stale slots", logL[1] == logL[2] && dt <= tol &&
           b.h.slot(0).supportGeneration == 0 && a.rc == 0 && b.rc == 0 && c.rc == 0, relDetail(dt));
}

static const long kAggregateOn = BEAGLE_FLAG_HIERARCHICAL_AGGREGATE_ON;
static const long kAggregateOff = BEAGLE_FLAG_HIERARCHICAL_AGGREGATE_OFF;

static const char* flagName(long flags) {
    if (flags == (kAggregateOn | kAggregateOff))
        return "ON|OFF";
    return flags == kAggregateOn ? "ON" : flags == kAggregateOff ? "OFF" : "none";
}

template <typename Real, typename Hier>
static void flagCase(int S, long flags, bool inPreference, const char* env, long expectFlag, bool expectMay) {
    char tag[160];
    snprintf(tag, sizeof(tag), "flags S=%d %s in %s AGGREGATE=%s", S, flagName(flags),
             inPreference ? "preference" : "requirement", env ? env : "unset");
    const std::string name(tag);
    if (env)
        setenv("BEAGLE_HRATE_AGGREGATE", env, 1);
    else
        unsetenv("BEAGLE_HRATE_AGGREGATE");
    Probe<Hier, Real> h;
    const long requirement = BEAGLE_FLAG_HIERARCHICAL_REPRESENTATION | (inPreference ? 0 : flags);
    const int rc = h.createInstance(4, 8, 4, S, 200, 1, 4, 1, 0, 0, 0, inPreference ? flags : 0, requirement);
    unsetenv("BEAGLE_HRATE_AGGREGATE");
    if (expectFlag < 0) {
        report(name + " refused", rc != 0, "");
        return;
    }
    BeagleInstanceDetails details;
    h.getInstanceDetails(&details);
    const long reported = details.flags & (kAggregateOn | kAggregateOff);
    char detail[96];
    snprintf(detail, sizeof(detail), "rc %d reported %s may %d", rc, flagName(reported), (int) h.mayAggregate());
    report(name, rc == 0 && reported == expectFlag && h.mayAggregate() == expectMay &&
                 (details.flags & BEAGLE_FLAG_HIERARCHICAL_REPRESENTATION) != 0, detail);
}

static void apiFlagCase(long flags, const char* env, long expectFlag, bool expectInstance) {
    char tag[160];
    snprintf(tag, sizeof(tag), "api flags %s AGGREGATE=%s", flagName(flags), env ? env : "unset");
    const std::string name(tag);
    if (env)
        setenv("BEAGLE_HRATE_AGGREGATE", env, 1);
    else
        unsetenv("BEAGLE_HRATE_AGGREGATE");
    BeagleInstanceDetails details;
    const int instance = beagleCreateInstance(4, 8, 4, 64, 200, 1, 4, 1, 0, NULL, 0, BEAGLE_FLAG_PRECISION_DOUBLE,
                                              BEAGLE_FLAG_HIERARCHICAL_REPRESENTATION | flags, &details);
    unsetenv("BEAGLE_HRATE_AGGREGATE");
    if (!expectInstance) {
        report(name + " refused", instance < 0, "");
        if (instance >= 0)
            beagleFinalizeInstance(instance);
        return;
    }
    const long reported = instance >= 0 ? details.flags & (kAggregateOn | kAggregateOff) : -1;
    char detail[128];
    snprintf(detail, sizeof(detail), "instance %d impl %s reported %s", instance,
             instance >= 0 ? details.implName : "-", instance >= 0 ? flagName(reported) : "-");
    report(name, instance >= 0 && reported == expectFlag &&
                 std::string(details.implName).find("Hierarchical") != std::string::npos, detail);
    if (instance >= 0)
        beagleFinalizeInstance(instance);
}

int main() {
    std::mt19937_64 rng(20261101);
    const int stateCounts[5] = { 4, 8, 9, 17, 61 };
    const char* envs[3] = { NULL, "0", "1" };
    for (int S : stateCounts)
        for (const char* env : envs) {
            instanceCase<double, BeagleCPUHierarchicalImpl<double, 1, 0>>("double", S, env, rng);
            instanceCase<float, BeagleCPUHierarchicalImpl<float, 1, 0>>("single", S, env, rng);
        }
    for (int S : { 9, 17, 61 }) {
        classCase<double, BeagleCPUHierarchicalImpl<double, 1, 0>>("double", S, rng);
        classCase<float, BeagleCPUHierarchicalImpl<float, 1, 0>>("single", S, rng);
    }
    for (int S : { 17, 61 })
        for (bool partitioned : { false, true }) {
            entryCase<double, BeagleCPUHierarchicalImpl<double, 1, 0>>("double", S, partitioned, rng);
            entryCase<float, BeagleCPUHierarchicalImpl<float, 1, 0>>("single", S, partitioned, rng);
        }
    autoEntryCase<double, BeagleCPUHierarchicalImpl<double, 1, 0>>("double", rng);
    for (int C : { 1, 4 })
        for (int pool : { 3, 24 }) {
            laneCase<double, BeagleCPUHierarchicalImpl<double, 1, 0>>("double", 61, C, pool, rng);
            laneCase<float, BeagleCPUHierarchicalImpl<float, 1, 0>>("single", 61, C, pool, rng);
        }
    for (int S : { 17, 61 })
        for (bool partitioned : { false, true }) {
            topologyMoveCase<double, BeagleCPUHierarchicalImpl<double, 1, 0>>("double", S, partitioned, rng);
            topologyMoveCase<float, BeagleCPUHierarchicalImpl<float, 1, 0>>("single", S, partitioned, rng);
        }
    topologyEvictionCase<double, BeagleCPUHierarchicalImpl<double, 1, 0>>("double", 61, rng);
    topologyEvictionCase<float, BeagleCPUHierarchicalImpl<float, 1, 0>>("single", 61, rng);
    for (int S : { 61, 256 })
        for (int C : { 1, 4 }) {
            supportCase<double, BeagleCPUHierarchicalImpl<double, 1, 0>>("double", S, C, rng);
            supportCase<float, BeagleCPUHierarchicalImpl<float, 1, 0>>("single", S, C, rng);
        }
    ruleCase<double, BeagleCPUHierarchicalImpl<double, 1, 0>>("double", 8, 200, NULL, NULL, false, rng);
    ruleCase<double, BeagleCPUHierarchicalImpl<double, 1, 0>>("double", 8, 200, "1", NULL, true, rng);
    setenv("BEAGLE_HRATE_BLOCKS", "0", 1);
    ruleCase<double, BeagleCPUHierarchicalImpl<double, 1, 0>>("double", 8, 200, "1", NULL, true, rng);
    unsetenv("BEAGLE_HRATE_BLOCKS");
    ruleCase<double, BeagleCPUHierarchicalImpl<double, 1, 0>>("double", 64, 200, NULL, NULL, false, rng);
    ruleCase<double, BeagleCPUHierarchicalImpl<double, 1, 0>>("double", 64, 200, NULL, "tiled", true, rng);
    ruleCase<double, BeagleCPUHierarchicalImpl<double, 1, 0>>("double", 64, 200, "1", NULL, true, rng);
    ruleCase<double, BeagleCPUHierarchicalImpl<double, 1, 0>>("double", 64, 200, "0", NULL, false, rng);
    ruleCase<double, BeagleCPUHierarchicalImpl<double, 1, 0>>("double", 64, 1200, NULL, NULL, false, rng);
    ruleCase<double, BeagleCPUHierarchicalImpl<double, 1, 0>>("double", 64, 1200, NULL, "tiled", true, rng);
    ruleCase<double, BeagleCPUHierarchicalImpl<double, 1, 0>>("double", 64, 200, NULL, "fused", false, rng);
    ruleCase<double, BeagleCPUHierarchicalImpl<double, 1, 0>>("double", 256, 1200, NULL, NULL, true, rng);
    ruleCase<float, BeagleCPUHierarchicalImpl<float, 1, 0>>("single", 256, 200, NULL, NULL, true, rng);
    ruleCase<double, BeagleCPUHierarchicalImpl<double, 1, 0>>("double", 256, 1, NULL, NULL, true, rng);
    ruleCase<double, BeagleCPUHierarchicalImpl<double, 1, 0>>("double", 256, 2, NULL, NULL, true, rng);
    ruleCase<double, BeagleCPUHierarchicalImpl<double, 1, 0>>("double", 256, 1, "0", NULL, false, rng);
    ruleCase<double, BeagleCPUHierarchicalImpl<double, 1, 0>>("double", 128, 1, NULL, NULL, false, rng);
    const double limits[][4] = {
        { 129, 1, 1, 1.0 }, { 300, 2, 4, 1.0 }, { 300, 3, 1, 0.50 }, { 300, 8, 3, 0.50 }, { 300, 9, 3, 0.25 },
        { 300, 5000, 1, 0.25 }, { 300, 3, 4, 0.90 }, { 300, 8, 4, 0.90 }, { 300, 9, 4, 0.55 }, { 300, 1000, 4, 0.55 },
        { 300, 1001, 4, 0.40 }, { 128, 1, 1, 0.08 }, { 128, 1, 2, 0.15 }, { 128, 1, 4, 0.25 } };
    bool limitsMatch = true;
    for (const double* limit : limits)
        limitsMatch = limitsMatch &&
                      beagle::cpu::hierarchicalAggregateThreshold((int) limit[0], (int) limit[1], (int) limit[2]) == limit[3];
    report("limits of the automatic rule", limitsMatch, "");
    for (bool inPreference : { false, true }) {
        flagCase<double, BeagleCPUHierarchicalImpl<double, 1, 0>>(8, 0, inPreference, NULL, 0, false);
        flagCase<double, BeagleCPUHierarchicalImpl<double, 1, 0>>(64, 0, inPreference, NULL, 0, false);
        flagCase<double, BeagleCPUHierarchicalImpl<double, 1, 0>>(256, 0, inPreference, NULL, 0, true);
        flagCase<double, BeagleCPUHierarchicalImpl<double, 1, 0>>(8, kAggregateOn, inPreference, NULL, kAggregateOn, true);
        flagCase<double, BeagleCPUHierarchicalImpl<double, 1, 0>>(64, kAggregateOff, inPreference, NULL, kAggregateOff, false);
        flagCase<double, BeagleCPUHierarchicalImpl<double, 1, 0>>(64, kAggregateOn | kAggregateOff, inPreference, NULL, -1, false);
    }
    flagCase<double, BeagleCPUHierarchicalImpl<double, 1, 0>>(64, kAggregateOn, false, "0", kAggregateOff, false);
    flagCase<double, BeagleCPUHierarchicalImpl<double, 1, 0>>(8, kAggregateOff, false, "1", kAggregateOn, true);
    flagCase<double, BeagleCPUHierarchicalImpl<double, 1, 0>>(8, 0, false, "1", kAggregateOn, true);
    flagCase<double, BeagleCPUHierarchicalImpl<double, 1, 0>>(64, 0, false, "0", kAggregateOff, false);
    flagCase<double, BeagleCPUHierarchicalImpl<double, 1, 0>>(8, kAggregateOn, false, "auto", kAggregateOn, true);
    flagCase<double, BeagleCPUHierarchicalImpl<double, 1, 0>>(64, kAggregateOff, false, "", kAggregateOff, false);
    flagCase<float, BeagleCPUHierarchicalImpl<float, 1, 0>>(8, kAggregateOn, false, NULL, kAggregateOn, true);
    flagCase<float, BeagleCPUHierarchicalImpl<float, 1, 0>>(64, kAggregateOff, false, NULL, kAggregateOff, false);
    apiFlagCase(0, NULL, 0, true);
    apiFlagCase(kAggregateOn, NULL, kAggregateOn, true);
    apiFlagCase(kAggregateOff, NULL, kAggregateOff, true);
    apiFlagCase(kAggregateOn, "0", kAggregateOff, true);
    apiFlagCase(kAggregateOn | kAggregateOff, NULL, 0, false);
    printf("%d of %d checks passed\n", checks - failures, checks);
    return failures == 0 ? 0 : 1;
}
