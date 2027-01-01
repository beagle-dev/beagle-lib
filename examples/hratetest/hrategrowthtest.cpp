#include <climits>
#include <cmath>
#include <random>
#include <vector>

#include "hrategpu.h"
#include "hratereference.h"

static int checks = 0;
static int failures = 0;

static void report(const std::string& name, bool pass) {
    ++checks;
    if (!pass) {
        ++failures;
        printf("FAIL: %s\n", name.c_str());
    }
}

static void require(int code, const char* call) {
    if (code != BEAGLE_SUCCESS) {
        fprintf(stderr, "FAIL: %s returned %d\n", call, code);
        exit(1);
    }
}

struct Case {
    int S, C, K, threads;
    bool dp, compact;
    long long scaling;
    const char* aggregate;
    const char* kernel;
};

static const int kTips = 7;
static const int kNodes = 2 * kTips - 1;
static const int kBranches = kNodes - 1;
static const int kModels = 2;

struct Data {
    StateTree trees[kModels];
    std::vector<double> pi, rates, lengths;
    std::vector<std::vector<int> > states;
};

static Data makeData(const Case& c, std::mt19937_64& rng) {
    Data d;
    d.trees[0] = makeRandomTree(c.S, rng, 2.0);
    d.pi.assign(d.trees[0].pi.begin(), d.trees[0].pi.begin() + c.S);
    d.trees[1] = makeShapedTree(c.S, true, rng, 1.0, &d.pi);
    for (int l = 0; l < c.C; ++l)
        d.rates.push_back(0.4 + 0.7 * l);
    for (int n = 0; n < 2 * kBranches; ++n)
        d.lengths.push_back(0.02 + 0.01 * (rng() % 40));
    const int used = std::min(c.S, 6);
    for (int t = 0; t < kTips; ++t) {
        std::vector<int> row;
        for (int k = 0; k < c.K; ++k)
            row.push_back(rng() % 12 == 0 ? c.S : (int) (rng() % (k % 2 ? 2 : used)));
        d.states.push_back(row);
    }
    return d;
}

struct Run {
    const Case& c;
    const Data& d;
    int instance;

    Run(const Case& oneCase, const Data& data, int partials, int matrices, int scale) : c(oneCase), d(data) {
        BeagleInstanceDetails details;
        const int compact = c.compact ? kTips : 0;
        instance = beagleCreateInstance(kTips, partials - compact, compact, c.S, c.K, kModels, matrices, c.C, scale,
                                        nullptr, 0, c.scaling | (c.threads > 1 ? BEAGLE_FLAG_THREADING_CPP : 0),
                                        BEAGLE_FLAG_HIERARCHICAL_REPRESENTATION | BEAGLE_FLAG_PROCESSOR_CPU |
                                        (c.dp ? BEAGLE_FLAG_PRECISION_DOUBLE : BEAGLE_FLAG_PRECISION_SINGLE), &details);
        if (instance < 0)
            require(instance, "beagleCreateInstance");
        if (c.threads > 1)
            require(beagleSetCPUThreadCount(instance, c.threads), "beagleSetCPUThreadCount");
        for (int m = 0; m < kModels; ++m) {
            const ModelArrays model = modelArrays(d.trees[m]);
            require(beagleSetEigenDecomposition(instance, m, model.vectors.data(), model.inverse.data(),
                                                model.values.data()), "beagleSetEigenDecomposition");
        }
        const std::vector<double> weights(c.C, 1.0 / c.C), ones(c.K, 1.0);
        require(beagleSetStateFrequencies(instance, 0, d.pi.data()), "beagleSetStateFrequencies");
        require(beagleSetCategoryRates(instance, d.rates.data()), "beagleSetCategoryRates");
        require(beagleSetCategoryWeights(instance, 0, weights.data()), "beagleSetCategoryWeights");
        require(beagleSetPatternWeights(instance, ones.data()), "beagleSetPatternWeights");
        for (int t = 0; t < kTips; ++t)
            require(c.compact ? beagleSetTipStates(instance, t, d.states[t].data()) :
                                beagleSetTipPartials(instance, t, partialsFromStates(d.states[t], c.S).data()),
                    "tip data");
    }

    ~Run() { beagleFinalizeInstance(instance); }

    void matrices(int model, int first, const double* lengths) {
        std::vector<int> index;
        for (int b = 0; b < kBranches; ++b)
            index.push_back(first + b);
        require(beagleUpdateTransitionMatrices(instance, model, index.data(), nullptr, nullptr, lengths, kBranches),
                "beagleUpdateTransitionMatrices");
    }

    void bundle(int model, int matrix, double length) {
        std::vector<double> values;
        referenceBundle(d.trees[model], d.rates.data(), c.C, length, values);
        require(beagleSetTransitionMatrix(instance, matrix, values.data(), 1.0), "beagleSetTransitionMatrix");
    }

    std::vector<double> root(int buffer, int cumulative) {
        const int zero = 0;
        if (c.scaling == 0)
            cumulative = BEAGLE_OP_NONE;
        double lnL = 0.0;
        std::vector<double> result(c.K);
        require(beagleCalculateRootLogLikelihoods(instance, &buffer, &zero, &zero, &cumulative, 1, &lnL),
                "beagleCalculateRootLogLikelihoods");
        require(beagleGetSiteLogLikelihoods(instance, result.data()), "beagleGetSiteLogLikelihoods");
        result.push_back(lnL);
        return result;
    }

    std::vector<double> prune(int firstBuffer, int firstMatrix, int firstScale) {
        std::vector<BeagleOperation> ops;
        for (int i = 0; i < kTips - 1; ++i) {
            const int left = i < 3 ? 2 * i : (i == 3 ? 0 : (i == 4 ? 2 : 4));
            const int right = i < 3 ? 2 * i + 1 : (i == 3 ? 1 : (i == 4 ? kTips - 1 : 3));
            const int a = i < 3 ? left : firstBuffer + left, b = i < 3 || i == 4 ? right : firstBuffer + right;
            ops.push_back({ firstBuffer + i, c.scaling == 0 ? BEAGLE_OP_NONE : firstScale + i, BEAGLE_OP_NONE, a,
                            firstMatrix + 2 * i, b, firstMatrix + 2 * i + 1 });
        }
        const int cumulative = c.scaling == 0 ? BEAGLE_OP_NONE : firstScale + kTips - 1;
        if (c.scaling != 0)
            require(beagleResetScaleFactors(instance, cumulative), "beagleResetScaleFactors");
        require(beagleUpdatePartials(instance, ops.data(), (int) ops.size(), cumulative), "beagleUpdatePartials");
        return root(firstBuffer + kTips - 2, cumulative);
    }

    std::vector<double> partials(int buffer) {
        std::vector<double> p((size_t) c.C * c.K * c.S);
        require(beagleGetPartials(instance, buffer, BEAGLE_OP_NONE, p.data()), "beagleGetPartials");
        return p;
    }

    std::vector<double> matrix(int index) {
        std::vector<double> p((size_t) c.C * c.S * c.S);
        require(beagleGetTransitionMatrix(instance, index, p.data()), "beagleGetTransitionMatrix");
        return p;
    }
};

static void runCase(const Case& c, std::mt19937_64& rng) {
    if (c.aggregate)
        setenv("BEAGLE_HRATE_AGGREGATE", c.aggregate, 1);
    if (c.kernel)
        setenv("BEAGLE_HRATE_KERNEL", c.kernel, 1);
    const Data d = makeData(c, rng);
    const bool manual = c.scaling != 0;
    const int inner = kTips - 1, compact = c.compact ? kTips : 0;
    const int finalBuffers = kNodes + 2 * inner + 40, finalMatrices = 3 * kBranches + 50;
    const int finalScale = manual ? 3 * kTips : 0;
    std::string name = (c.dp ? "double S=" : "single S=") + std::to_string(c.S) + " C=" + std::to_string(c.C) + " K=" +
                       std::to_string(c.K) + " threads=" + std::to_string(c.threads) +
                       (c.compact ? " tip states" : "") + (manual ? " scaled" : "") + " aggregate=" +
                       (c.aggregate ? c.aggregate : "auto") + " kernel=" + (c.kernel ? c.kernel : "default") + ": ";
    {
        Run grown(c, d, kNodes, kBranches, manual ? kTips : 0);
        Run full(c, d, finalBuffers, finalMatrices, finalScale);
        Run* runs[2] = { &grown, &full };
        std::vector<std::vector<double> > got[2];
        auto grow = [&](int buffers, int matrices, int scale) {
            require(beagleEnsureBufferCounts(grown.instance, buffers - compact, matrices, scale),
                    "beagleEnsureBufferCounts");
        };

        for (int i = 0; i < 2; ++i) {
            runs[i]->matrices(0, 0, d.lengths.data());
            got[i].push_back(runs[i]->prune(kTips, 0, 0));
        }
        const std::vector<double> oldPartials = grown.partials(kTips + 1), oldMatrix = grown.matrix(3);

        grow(kNodes + 1, kBranches + 1, manual ? kTips + 1 : 0);
        for (int i = 0; i < 2; ++i) {
            runs[i]->bundle(0, kBranches, 0.25);
            got[i].push_back(runs[i]->matrix(kBranches));
            std::vector<double> values;
            for (int j = 0; j < c.C * c.K * c.S; ++j)
                values.push_back(0.01 + 0.03 * (j % 29));
            require(beagleSetPartials(runs[i]->instance, kNodes, values.data()), "beagleSetPartials");
            got[i].push_back(runs[i]->partials(kNodes));
        }
        grow(compact, 1, 0);
        require(beagleEnsureBufferCounts(grown.instance, 0, 0, 0), "beagleEnsureBufferCounts");
        report(name + "negative count", beagleEnsureBufferCounts(grown.instance, -1, 0, 0) == BEAGLE_ERROR_OUT_OF_RANGE);
        report(name + "too many buffers",
               beagleEnsureBufferCounts(grown.instance, INT_MAX - kTips, 0, 0) == BEAGLE_ERROR_OUT_OF_RANGE);
        report(name + "index past the counts",
               beagleSetPartials(grown.instance, kNodes + 1, got[0].back().data()) == BEAGLE_ERROR_OUT_OF_RANGE);

        grow(finalBuffers, finalMatrices, finalScale);
        report(name + "old partials kept", grown.partials(kTips + 1) == oldPartials);
        report(name + "old matrix kept", grown.matrix(3) == oldMatrix);
        for (int i = 0; i < 2; ++i) {
            std::vector<double> unset((size_t) c.C * c.S * c.S);
            report(name + "new matrix is not set",
                   beagleGetTransitionMatrix(runs[i]->instance, finalMatrices - 1, unset.data()) != BEAGLE_SUCCESS);
            got[i].push_back(runs[i]->root(kNodes - 1, kTips - 1));
            runs[i]->matrices(1, kBranches + 1, d.lengths.data() + kBranches);
            got[i].push_back(runs[i]->prune(kNodes + 1, kBranches + 1, kTips));
            runs[i]->matrices(0, 2 * kBranches + 50, d.lengths.data() + kBranches);
            got[i].push_back(runs[i]->prune(finalBuffers - inner, 2 * kBranches + 50, 2 * kTips));
            const int pre = kNodes + inner + 3, zero = 0;
            require(beagleSetRootPrePartials(runs[i]->instance, &pre, &zero, 1), "beagleSetRootPrePartials");
            got[i].push_back(runs[i]->partials(pre));
            got[i].push_back(runs[i]->partials(finalBuffers - 1));
            got[i].push_back(runs[i]->matrix(2 * kBranches + 53));
            got[i].push_back(runs[i]->prune(kTips, 0, 0));
        }
        const char* names[] = { "before growing", "bundle in a new slot", "partials set in a new buffer",
                                "old root after growing", "second model in new buffers", "first model in new buffers",
                                "root pre-order partials", "new root partials", "new matrix", "old buffers again" };
        for (size_t i = 0; i < got[0].size(); ++i) {
            bool finite = true;
            for (double x : got[0][i])
                finite = finite && std::isfinite(x);
            report(name + names[i], finite && got[0][i] == got[1][i]);
        }
        report(name + "first and last likelihood", got[0].front() == got[0].back());
    }
    if (c.aggregate)
        unsetenv("BEAGLE_HRATE_AGGREGATE");
    if (c.kernel)
        unsetenv("BEAGLE_HRATE_KERNEL");
}

int main() {
    std::mt19937_64 rng(20270101);
    for (int S : { 4, 20, 150 })
        for (bool dp : { true, false })
            for (bool compact : { true, false })
                for (long long scaling : { 0LL, (long long) BEAGLE_FLAG_SCALING_MANUAL })
                    for (const char* aggregate : { (const char*) nullptr, "0", "1" })
                        runCase({ S, 2, S == 150 ? 2 : 40, 1, dp, compact, scaling, aggregate, nullptr }, rng);
    for (int S : { 4, 20 })
        for (const char* kernel : { "tiled", "dense", "fused" })
            for (const char* aggregate : { "0", "1" })
                runCase({ S, 1, 33, 1, true, true, 0, aggregate, kernel }, rng);
    for (const char* aggregate : { "0", "1" })
        runCase({ 20, 2, 600, 4, true, true, 0, aggregate, nullptr }, rng);
    printf("%d of %d checks passed\n", checks - failures, checks);
    return failures == 0 ? 0 : 1;
}
