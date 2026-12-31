#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "hrategpu.h"
#include "hratereference.h"

static int checks = 0;
static int failures = 0;

static void report(const std::string& name, bool pass, const std::string& detail) {
    ++checks;
    if (!pass)
        ++failures;
    printf("%-78s %s  %s\n", name.c_str(), pass ? "ok" : "FAIL", detail.c_str());
}

static void require(int code, const char* call) {
    if (code != BEAGLE_SUCCESS) {
        fprintf(stderr, "FAIL: %s returned %d\n", call, code);
        exit(1);
    }
}

struct Case {
    int S, C, K, tips;
    bool dp, compact, scaling, logScalers, caterpillar;
};

struct Data {
    Case c;
    StateTree trees[2];
    ModelArrays models[2];
    std::vector<double> pi, rates[2], patternWeights, categoryWeights, lengths;
    std::vector<std::vector<int> > states;
    std::vector<int> left, right;
};

static Data makeData(const Case& c, std::mt19937_64& rng) {
    Data d;
    d.c = c;
    d.trees[0] = c.caterpillar ? makeShapedTree(c.S, true, rng, 2.0) : makeRandomTree(c.S, rng, 2.0);
    d.pi.assign(d.trees[0].pi.begin(), d.trees[0].pi.begin() + c.S);
    d.trees[1] = makeShapedTree(c.S, !c.caterpillar, rng, 1.0, &d.pi);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    for (int m = 0; m < 2; ++m) {
        d.models[m] = modelArrays(d.trees[m]);
        for (int l = 0; l < c.C; ++l)
            d.rates[m].push_back(0.2 + 1.5 * u(rng));
    }
    d.categoryWeights.assign(c.C, 1.0 / c.C);
    for (int k = 0; k < c.K; ++k)
        d.patternWeights.push_back(1.0 + (int) (3.0 * u(rng)));
    for (int n = 0; n < 2 * c.tips; ++n)
        d.lengths.push_back(0.02 + 0.3 * u(rng));
    for (int t = 0; t < c.tips; ++t) {
        std::vector<int> row;
        for (int k = 0; k < c.K; ++k)
            row.push_back((int) ((c.S + 0.2) * u(rng)));
        d.states.push_back(row);
    }
    std::vector<int> open;
    for (int t = 0; t < c.tips; ++t)
        open.push_back(t);
    for (int n = c.tips; open.size() > 1; ++n) {
        int picked[2];
        for (int& p : picked) {
            const size_t at = (size_t) (u(rng) * open.size());
            p = open[at];
            open.erase(open.begin() + at);
        }
        d.left.push_back(picked[0]);
        d.right.push_back(picked[1]);
        open.push_back(n);
    }
    return d;
}

struct Run {
    const Data& d;
    int instance, nodes, cumulative;

    Run(const Data& data, bool gpu, bool deviceBranches, int spare = 0) : d(data) {
        const Case& c = d.c;
        nodes = 2 * c.tips - 1;
        cumulative = c.tips - 1;
        BeagleInstanceDetails details;
        const int saved = hrateGpu;
        if (!gpu)
            hrateGpu = -1;
        setenv("BEAGLE_HRATE_DEVICE_BRANCHES", deviceBranches ? "1" : "0", 1);
        const long long precision = gpu && !c.dp ? BEAGLE_FLAG_PRECISION_SINGLE : BEAGLE_FLAG_PRECISION_DOUBLE;
        const long long scaling = c.scaling ? BEAGLE_FLAG_SCALING_MANUAL |
                                              (gpu && c.logScalers ? BEAGLE_FLAG_SCALERS_LOG : BEAGLE_FLAG_SCALERS_RAW) : 0;
        instance = beagleCreateInstance(c.tips, c.compact ? c.tips - 1 : nodes, c.compact ? c.tips : 0, c.S, c.K, 2,
                                        nodes + spare, c.C, c.scaling ? c.tips : 0, nullptr, 0, scaling,
                                        BEAGLE_FLAG_HIERARCHICAL_REPRESENTATION | precision |
                                        (gpu ? 0 : BEAGLE_FLAG_PROCESSOR_CPU), &details);
        hrateGpu = saved;
        if (instance < 0)
            require(instance, "beagleCreateInstance");
        for (int m = 0; m < 2; ++m) {
            require(beagleSetEigenDecomposition(instance, m, d.models[m].vectors.data(), d.models[m].inverse.data(),
                                                d.models[m].values.data()), "beagleSetEigenDecomposition");
            require(beagleSetCategoryRatesWithIndex(instance, m, d.rates[m].data()), "beagleSetCategoryRates");
        }
        require(beagleSetStateFrequencies(instance, 0, d.pi.data()), "beagleSetStateFrequencies");
        require(beagleSetCategoryWeights(instance, 0, d.categoryWeights.data()), "beagleSetCategoryWeights");
        require(beagleSetPatternWeights(instance, d.patternWeights.data()), "beagleSetPatternWeights");
        for (int t = 0; t < c.tips; ++t) {
            if (c.compact)
                require(beagleSetTipStates(instance, t, d.states[t].data()), "beagleSetTipStates");
            else
                require(beagleSetTipPartials(instance, t, partialsFromStates(d.states[t], c.S).data()),
                        "beagleSetTipPartials");
        }
    }

    ~Run() { beagleFinalizeInstance(instance); }

    void matrices(int model, const std::vector<int>& index, const std::vector<double>& lengths) {
        require(beagleUpdateTransitionMatrices(instance, model, index.data(), nullptr, nullptr, lengths.data(),
                                               (int) index.size()), "beagleUpdateTransitionMatrices");
    }

    void mixed(const std::vector<int>& index, const std::vector<double>& lengths) {
        std::vector<int> model;
        for (size_t i = 0; i < index.size(); ++i)
            model.push_back(index[i] % 3 == 0);
        require(beagleUpdateTransitionMatricesWithMultipleModels(instance, model.data(), model.data(), index.data(),
                nullptr, nullptr, lengths.data(), (int) index.size()), "beagleUpdateTransitionMatricesWithMultipleModels");
    }

    std::vector<double> sites(bool rescale, const std::vector<char>* dirty = nullptr) {
        const Case& c = d.c;
        std::vector<int> ops, scale;
        for (int i = 0; i < c.tips - 1; ++i) {
            if (c.scaling)
                scale.push_back(i);
            if (dirty && !(*dirty)[c.tips + i])
                continue;
            const int op[7] = { c.tips + i, c.scaling && rescale ? i : BEAGLE_OP_NONE,
                                c.scaling && !rescale ? i : BEAGLE_OP_NONE, d.left[i], d.left[i], d.right[i], d.right[i] };
            ops.insert(ops.end(), op, op + 7);
        }
        require(beagleUpdatePartials(instance, (const BeagleOperation*) ops.data(), (int) ops.size() / 7,
                                     BEAGLE_OP_NONE), "beagleUpdatePartials");
        if (c.scaling && rescale) {
            require(beagleResetScaleFactors(instance, cumulative), "beagleResetScaleFactors");
            require(beagleAccumulateScaleFactors(instance, scale.data(), (int) scale.size(), cumulative),
                    "beagleAccumulateScaleFactors");
        }
        const int root = 2 * c.tips - 2, zero = 0, cumulativeIndex = c.scaling ? cumulative : BEAGLE_OP_NONE;
        double lnL = 0.0;
        require(beagleCalculateRootLogLikelihoods(instance, &root, &zero, &zero, &cumulativeIndex, 1, &lnL),
                "beagleCalculateRootLogLikelihoods");
        std::vector<double> result(c.K);
        require(beagleGetSiteLogLikelihoods(instance, result.data()), "beagleGetSiteLogLikelihoods");
        result.push_back(lnL);
        return result;
    }

    std::vector<double> matrix(int index) {
        std::vector<double> p((size_t) d.c.C * d.c.S * d.c.S);
        require(beagleGetTransitionMatrix(instance, index, p.data()), "beagleGetTransitionMatrix");
        return p;
    }
};

static double worst(const std::vector<double>& a, const std::vector<double>& b) {
    double w = a.size() == b.size() ? 0.0 : INFINITY;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        const double r = std::fabs(a[i] - b[i]) / std::max(std::fabs(b[i]), 1e-300);
        w = std::isfinite(a[i]) && std::isfinite(b[i]) ? (a[i] == b[i] ? w : std::max(w, r)) : INFINITY;
    }
    return w;
}

static void compare(const std::string& name, const std::vector<double>& mine, const std::vector<double>& reference,
                    double tolerance) {
    const double w = worst(mine, reference);
    char detail[120];
    snprintf(detail, sizeof(detail), "lnL %.6f, largest relative difference %.1e, tolerance %.0e", reference.back(), w,
             tolerance);
    report(name, w <= tolerance, detail);
}

static std::string label(const Case& c, bool device) {
    char text[160];
    snprintf(text, sizeof(text), "%s S=%d C=%d K=%d taxa=%d%s%s%s, branches on the %s: ", c.dp ? "double" : "single",
             c.S, c.C, c.K, c.tips, c.compact ? " tip states" : "", c.scaling ? (c.logScalers ? " log" : " raw") : "",
             c.caterpillar ? " caterpillar" : "", device ? "card" : "host");
    return text;
}

static void sequence(const Case& c, std::mt19937_64& rng) {
    const Data d = makeData(c, rng);
    const double tolerance = c.dp ? 1e-10 : 1e-5;
    const int branches = 2 * c.tips - 2;
    std::vector<int> all;
    for (int n = 0; n < branches; ++n)
        all.push_back(n);
    std::vector<int> parent(branches + 1, -1);
    for (int i = 0; i < c.tips - 1; ++i)
        parent[d.left[i]] = parent[d.right[i]] = c.tips + i;

    std::vector<int> some;
    std::vector<double> newLengths;
    std::vector<char> dirty(branches + 1, 0);
    for (int i = 0; i < 3; ++i) {
        some.push_back((int) (rng() % branches));
        newLengths.push_back(0.05 + 0.1 * i);
        for (int n = parent[some[i]]; n >= 0; n = parent[n])
            dirty[n] = 1;
    }
    some.push_back(some[0]);
    newLengths.push_back(0.7);
    std::vector<int> spare;
    for (int i = 0; i < 40; ++i)
        spare.push_back(branches + 1 + i);

    std::vector<std::vector<double> > reference;
    for (int mode = -1; mode < 2; ++mode) {
        Run run(d, mode >= 0, mode == 1, mode < 0 ? 40 : 0);
        std::vector<std::vector<double> > got;
        run.matrices(0, all, d.lengths);
        got.push_back(run.sites(true));
        run.matrices(0, some, newLengths);
        got.push_back(run.sites(false, &dirty));
        got.push_back(run.sites(false));
        run.mixed(all, d.lengths);
        got.push_back(run.sites(true));
        got.push_back(run.matrix(some[0]));
        if (mode >= 0)
            require(beagleEnsureBufferCounts(run.instance, branches + 9, branches + 41, c.scaling ? c.tips + 5 : 0),
                    "beagleEnsureBufferCounts");
        run.matrices(1, spare, std::vector<double>(40, 0.4));
        got.push_back(run.sites(true));
        got.push_back(run.matrix(branches + 40));
        const char* names[7] = { "all branches", "three changed branches", "all nodes again", "two models mixed",
                                 "matrix read back", "enlarged instance", "matrix of a new slot" };
        if (mode < 0)
            reference = got;
        else
            for (int i = 0; i < 7; ++i)
                compare(label(c, mode == 1) + names[i], got[i], reference[i], i == 4 || i == 6 ? 1e-12 : tolerance);
    }
}

static void limits() {
    for (int S : { 1, 2, 384, 385, 50000 }) {
        BeagleInstanceDetails details;
        const int instance = beagleCreateInstance(2, 3, 0, S, 1, 1, 2, 1, 0, nullptr, 0, 0,
                                                  BEAGLE_FLAG_HIERARCHICAL_REPRESENTATION, &details);
        const bool allowed = S >= 2;
        report(std::to_string(S) + " states are " + (allowed ? "accepted" : "refused"), (instance >= 0) == allowed,
               "code " + std::to_string(instance));
        if (instance >= 0)
            beagleFinalizeInstance(instance);
    }
}

static void unusualCalls(std::mt19937_64& rng) {
    const Case c = { 5, 2, 7, 4, true, true, true, false, false };
    const Data d = makeData(c, rng);
    std::vector<std::vector<double> > partials;
    for (bool gpu : { false, true }) {
        Run run(d, gpu, false);
        std::vector<int> all = { 0, 1, 2, 3, 4, 5 };
        run.matrices(0, all, std::vector<double>(d.lengths.begin(), d.lengths.begin() + 6));
        std::vector<BeagleOperation> ops;
        for (int i = 0; i < 3; ++i)
            ops.push_back({ 4 + i, i == 2 ? 1 : 0, BEAGLE_OP_NONE, d.left[i], d.left[i], d.right[i], d.right[i] });
        require(beagleResetScaleFactors(run.instance, 3), "beagleResetScaleFactors");
        require(beagleUpdatePartials(run.instance, ops.data(), 3, 3), "beagleUpdatePartials");
        const int root = 6, zero = 0, cumulative = 3;
        double lnL = 0.0;
        require(beagleCalculateRootLogLikelihoods(run.instance, &root, &zero, &zero, &cumulative, 1, &lnL),
                "beagleCalculateRootLogLikelihoods");
        partials.push_back(std::vector<double>(1, lnL));
        std::vector<double> scaled((size_t) c.S * c.K * c.C), plain(scaled.size());
        require(beagleGetPartials(run.instance, root, cumulative, scaled.data()), "beagleGetPartials");
        require(beagleGetPartials(run.instance, root, BEAGLE_OP_NONE, plain.data()), "beagleGetPartials");
        scaled.resize((size_t) c.S * c.K);
        partials.push_back(scaled);
        partials.push_back(plain);
        if (!gpu)
            continue;
        const int partition = 0;
        double other = 0.0;
        const int codes[7] = {
            beagleUpdatePartials(run.instance, ops.data(), 3, 99),
            beagleGetPartials(run.instance, 77, BEAGLE_OP_NONE, plain.data()),
            beagleGetPartials(run.instance, 0, BEAGLE_OP_NONE, plain.data()),
            beagleGetPartials(run.instance, root, 99, plain.data()),
            beagleCalculateRootLogLikelihoodsByPartition(run.instance, &root, &zero, &zero, &cumulative, &partition, 1,
                                                         1, &other, &other),
            beagleEnsureBufferCounts(run.instance, 0, 0, 0), beagleUpdatePartials(run.instance, ops.data(), 3, 3) };
        std::string text = "codes";
        for (int code : codes)
            text += " " + std::to_string(code);
        report("calls with an index out of range, or by partition, are refused",
               codes[0] == BEAGLE_ERROR_OUT_OF_RANGE && codes[1] == BEAGLE_ERROR_OUT_OF_RANGE &&
               codes[2] == BEAGLE_ERROR_OUT_OF_RANGE && codes[3] == BEAGLE_ERROR_OUT_OF_RANGE &&
               codes[4] == BEAGLE_ERROR_NO_IMPLEMENTATION && codes[5] == 0 && codes[6] == 0, text);
    }
    compare("a scale buffer written twice in one call", partials[3], partials[0], 1e-10);
    compare("partials read with a scale index", partials[4], partials[1], 1e-10);
    compare("partials read without a scale index", partials[5], partials[2], 1e-12);

    BeagleInstanceDetails details;
    const int instance = beagleCreateInstance(3, 5, 0, 382, 1, 1, 4, 4, 0, nullptr, 0, 0,
                                              BEAGLE_FLAG_HIERARCHICAL_REPRESENTATION, &details);
    const BeagleOperation op = { 3, BEAGLE_OP_NONE, BEAGLE_OP_NONE, 0, 0, 1, 1 };
    const int grown = beagleEnsureBufferCounts(instance, 0, 3600, 0);
    report("382 states and 4 categories grow to 3,600 matrices", grown == BEAGLE_SUCCESS,
           "code " + std::to_string(grown));
    const int noData = beagleUpdatePartials(instance, &op, 1, BEAGLE_OP_NONE);
    report("an operation on tips without data is refused", noData == BEAGLE_ERROR_OUT_OF_RANGE,
           "code " + std::to_string(noData));
    beagleFinalizeInstance(instance);
}

static void severalRoots(int S, std::mt19937_64& rng) {
    const Case c = { S, 3, 200, 6, true, true, true, false, false };
    const Data d = makeData(c, rng);
    std::vector<double> frequencies(d.pi.rbegin(), d.pi.rend()), weights[2] = { { 0.1, 0.2, 0.3 }, { 0.2, 0.1, 0.1 } };
    std::vector<std::vector<double> > got[2];
    for (bool gpu : { false, true }) {
        Run run(d, gpu, true);
        std::vector<int> all;
        for (int n = 0; n < 2 * c.tips - 2; ++n)
            all.push_back(n);
        run.matrices(0, all, d.lengths);
        run.sites(true);
        require(beagleSetStateFrequencies(run.instance, 1, frequencies.data()), "beagleSetStateFrequencies");
        for (int i = 0; i < 2; ++i)
            require(beagleSetCategoryWeights(run.instance, i, weights[i].data()), "beagleSetCategoryWeights");
        const int last = 2 * c.tips - 2;
        const int roots[2] = { last, last - 1 }, index[2] = { 0, 1 };
        const int scales[2][2] = { { c.tips - 1, 0 }, { 1, c.tips - 1 } };
        for (int i = 0; i < 2; ++i) {
            double lnL = 0.0;
            std::vector<double> sites(c.K, 0.0);
            if (gpu) {
                require(beagleCalculateRootLogLikelihoods(run.instance, roots, index, index, scales[i], 2, &lnL),
                        "beagleCalculateRootLogLikelihoods");
                require(beagleGetSiteLogLikelihoods(run.instance, sites.data()), "beagleGetSiteLogLikelihoods");
            } else {
                std::vector<double> one[2] = { sites, sites };
                for (int r = 0; r < 2; ++r) {
                    require(beagleCalculateRootLogLikelihoods(run.instance, roots + r, index + r, index + r,
                                                              scales[i] + r, 1, &lnL),
                            "beagleCalculateRootLogLikelihoods");
                    require(beagleGetSiteLogLikelihoods(run.instance, one[r].data()), "beagleGetSiteLogLikelihoods");
                }
                lnL = 0.0;
                for (int k = 0; k < c.K; ++k) {
                    const double top = std::max(one[0][k], one[1][k]);
                    sites[k] = top + std::log(std::exp(one[0][k] - top) + std::exp(one[1][k] - top));
                    lnL += d.patternWeights[k] * sites[k];
                }
            }
            sites.push_back(lnL);
            got[gpu].push_back(sites);
        }
    }
    for (int i = 0; i < 2; ++i)
        compare("two roots, " + std::to_string(S) + " states, scale buffers " + std::to_string(i), got[1][i], got[0][i],
                1e-10);
}

int main(int argc, char** argv) {
    if (const int code = hrateGpuOptions(argc, argv))
        return code;
    if (hrateGpu < 0) {
        printf("SKIP: needs --gpu <resource>\n");
        return 77;
    }
    const Case cases[] = {
        { 2, 1, 1, 6, true, false, false, false, false },     { 3, 4, 33, 9, true, true, false, false, true },
        { 4, 4, 70, 1000, true, false, true, false, false },  { 4, 2, 35, 40, false, true, true, true, false },
        { 16, 1, 9, 30, true, false, true, true, true },      { 17, 3, 5, 60, true, true, true, false, false },
        { 20, 4, 40, 1000, true, true, true, true, false },   { 20, 4, 21, 50, false, false, true, false, true },
        { 33, 2, 3, 40, true, false, false, false, true },    { 49, 1, 7, 40, true, true, true, false, false },
        { 61, 4, 11, 100, true, false, true, true, false },   { 65, 1, 2, 40, true, false, true, false, false },
        { 70, 1, 1, 1000, true, false, true, false, false },  { 81, 2, 3, 30, false, true, true, false, false },
        { 128, 1, 3, 30, true, true, true, true, true },      { 129, 1, 2, 30, true, false, true, false, false },
        { 193, 2, 2, 30, true, false, false, false, false },  { 257, 1, 2, 30, true, false, true, true, true },
        { 382, 1, 1, 300, true, false, true, false, false },  { 384, 2, 2, 20, false, false, true, false, false },
        { 384, 1, 3, 20, true, true, false, false, true },    { 61, 8, 5, 20, true, false, true, false, false },
        { 65, 9, 5, 20, true, true, true, true, false },      { 385, 2, 3, 20, true, true, true, false, false },
        { 400, 1, 5, 200, false, true, true, true, false },   { 512, 3, 2, 12, true, false, true, true, true },
        { 513, 9, 2, 8, true, true, false, false, false },    { 1000, 2, 4, 15, true, true, true, false, true },
        { 1025, 1, 1, 60, false, false, true, false, false }, { 2050, 2, 3, 6, true, false, true, false, false }
    };
    int seed = 20261230;
    for (const Case& c : cases) {
        std::mt19937_64 rng(++seed);
        if (!hrateGpuOtherPart())
            sequence(c, rng);
    }
    if (!hrateGpuOtherPart())
        limits();
    if (!hrateGpuOtherPart()) {
        std::mt19937_64 rng(seed + 1);
        unusualCalls(rng);
    }
    for (int S : { 20, 300, 700 }) {
        std::mt19937_64 rng(seed + 1 + S);
        if (!hrateGpuOtherPart())
            severalRoots(S, rng);
    }
    printf("%d of %d checks passed\n", checks - failures, checks);
    return failures == 0 ? 0 : 1;
}
