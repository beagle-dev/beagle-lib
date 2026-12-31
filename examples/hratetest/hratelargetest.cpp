#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "hrategpu.h"
#include "hratereference.h"

static int checks = 0;
static int failures = 0;

static void require(int code, const char* call) {
    if (code != BEAGLE_SUCCESS) {
        fprintf(stderr, "FAIL: %s returned %d\n", call, code);
        exit(1);
    }
}

struct Case {
    int S, C, K;
    bool caterpillar, compact, bundles, scaling;
};

static const int kTips = 4;

struct Reference {
    std::vector<double> sites, root;
};

static std::vector<double> applyBranch(const StateTree& tree, const std::vector<int>& post, double t,
                                       const std::vector<double>& x) {
    std::vector<double> prZ0, H, sum(tree.nodeCount()), above(tree.nodeCount(), 0.0), y(tree.S);
    nodeScalars(tree, t, prZ0, H);
    for (int s = 0; s < tree.S; ++s)
        sum[s] = tree.pi[s] * x[s];
    for (int m : post)
        sum[m] = sum[tree.left[m]] + sum[tree.right[m]];
    for (size_t i = post.size(); i-- > 0;) {
        const int m = post[i];
        above[m] += H[m] * sum[m];
        above[tree.left[m]] = above[tree.right[m]] = above[m];
    }
    for (int s = 0; s < tree.S; ++s)
        y[s] = prZ0[s] * x[s] + above[s];
    return y;
}

static Reference reference(const Case& c, const StateTree& tree, const std::vector<int>& post,
                           const std::vector<std::vector<int> >& states, const std::vector<double>& lengths,
                           const std::vector<double>& rates) {
    Reference r;
    r.sites.assign(c.K, 0.0);
    r.root.resize((size_t) c.C * c.K * c.S);
    for (int l = 0; l < c.C; ++l)
        for (int k = 0; k < c.K; ++k) {
            std::vector<std::vector<double> > nodes;
            for (int t = 0; t < kTips; ++t)
                nodes.push_back(partialsFromStates(std::vector<int>(1, states[t][k]), c.S));
            for (int i = 0; i < kTips - 1; ++i) {
                const int a = i == 0 ? 0 : kTips + i - 1, b = i + 1;
                std::vector<double> x = applyBranch(tree, post, lengths[a] * rates[l], nodes[a]);
                const std::vector<double> y = applyBranch(tree, post, lengths[b] * rates[l], nodes[b]);
                for (int s = 0; s < c.S; ++s)
                    x[s] *= y[s];
                nodes.push_back(x);
            }
            double sum = 0.0;
            for (int s = 0; s < c.S; ++s)
                sum += tree.pi[s] * nodes.back()[s];
            r.sites[k] += sum / c.C;
            std::copy(nodes.back().begin(), nodes.back().end(), r.root.begin() + ((size_t) l * c.K + k) * c.S);
        }
    for (double& site : r.sites)
        site = std::log(site);
    return r;
}

static double worst(const std::vector<double>& a, const std::vector<double>& b) {
    double w = 0.0;
    for (size_t i = 0; i < a.size(); ++i)
        w = std::isfinite(a[i]) ? std::max(w, std::fabs(a[i] - b[i]) / std::max(std::fabs(b[i]), 1e-300)) : INFINITY;
    return w;
}

static void run(const Case& c, const StateTree& tree, const std::vector<int>& post,
                const std::vector<std::vector<int> >& states, const std::vector<double>& lengths,
                const std::vector<double>& rates, const Reference& expected, bool dp, const char* mode) {
    const int nodes = 2 * kTips - 1, n = c.S - 1;
    BeagleInstanceDetails details;
    const int instance = beagleCreateInstance(
            kTips, c.compact ? kTips - 1 : nodes, c.compact ? kTips : 0, c.S, c.K, 1, nodes, c.C, c.scaling ? kTips : 0,
            nullptr, 0, BEAGLE_FLAG_SCALING_MANUAL,
            BEAGLE_FLAG_HIERARCHICAL_REPRESENTATION | (hrateGpu < 0 ? BEAGLE_FLAG_PROCESSOR_CPU : 0) |
            (dp ? BEAGLE_FLAG_PRECISION_DOUBLE : BEAGLE_FLAG_PRECISION_SINGLE), &details);
    if (instance < 0)
        require(instance, "beagleCreateInstance");
    const std::vector<double> weights(c.C, 1.0 / c.C), ones(c.K, 1.0);
    require(beagleSetStateFrequencies(instance, 0, tree.pi.data()), "beagleSetStateFrequencies");
    require(beagleSetCategoryWeights(instance, 0, weights.data()), "beagleSetCategoryWeights");
    require(beagleSetCategoryRates(instance, rates.data()), "beagleSetCategoryRates");
    require(beagleSetPatternWeights(instance, ones.data()), "beagleSetPatternWeights");
    for (int t = 0; t < kTips; ++t)
        require(c.compact ? beagleSetTipStates(instance, t, states[t].data()) :
                            beagleSetTipPartials(instance, t, partialsFromStates(states[t], c.S).data()), "tip data");
    if (c.bundles) {
        std::vector<double> bundle;
        for (int m = 0; m < nodes - 1; ++m) {
            referenceBundle(tree, rates.data(), c.C, lengths[m], bundle);
            require(beagleSetTransitionMatrix(instance, m, bundle.data(), 1.0), "beagleSetTransitionMatrix");
        }
    } else {
        std::vector<double> vectors(3 * (size_t) n), values(1, 65536 + n);
        for (int i = 0; i < n; ++i) {
            vectors[3 * i] = post[i];
            vectors[3 * i + 1] = tree.left[post[i]];
            vectors[3 * i + 2] = tree.right[post[i]];
        }
        values.insert(values.end(), tree.lambda.begin() + c.S, tree.lambda.end());
        require(beagleSetEigenDecomposition(instance, 0, vectors.data(), vectors.data(), values.data()),
                "beagleSetEigenDecomposition");
        std::vector<int> index;
        for (int m = 0; m < nodes - 1; ++m)
            index.push_back(m);
        require(beagleUpdateTransitionMatrices(instance, 0, index.data(), nullptr, nullptr, lengths.data(), nodes - 1),
                "beagleUpdateTransitionMatrices");
    }
    std::vector<BeagleOperation> ops;
    for (int i = 0; i < kTips - 1; ++i) {
        const int a = i == 0 ? 0 : kTips + i - 1, b = i + 1;
        ops.push_back({ kTips + i, c.scaling ? i : BEAGLE_OP_NONE, BEAGLE_OP_NONE, a, a, b, b });
    }
    const int root = nodes - 1, zero = 0, cumulative = c.scaling ? kTips - 1 : BEAGLE_OP_NONE;
    if (c.scaling)
        require(beagleResetScaleFactors(instance, cumulative), "beagleResetScaleFactors");
    require(beagleUpdatePartials(instance, ops.data(), (int) ops.size(), cumulative), "beagleUpdatePartials");
    double lnL = 0.0, sum = 0.0;
    require(beagleCalculateRootLogLikelihoods(instance, &root, &zero, &zero, &cumulative, 1, &lnL),
            "beagleCalculateRootLogLikelihoods");
    for (double site : expected.sites)
        sum += site;
    std::vector<double> sites(c.K), partials(expected.root.size());
    require(beagleGetSiteLogLikelihoods(instance, sites.data()), "beagleGetSiteLogLikelihoods");
    require(beagleGetPartials(instance, root, cumulative, partials.data()), "beagleGetPartials");
    require(beagleFinalizeInstance(instance), "beagleFinalizeInstance");

    const double tolerance = dp ? 1e-10 : 1e-4;
    const double w = std::max(worst(sites, expected.sites), std::fabs(lnL - sum) / std::fabs(sum));
    if (hrateGpu < 0 && c.scaling)
        partials.resize((size_t) c.K * c.S);
    const double p = worst(partials, expected.root);
    const bool pass = w <= tolerance && p <= tolerance;
    ++checks;
    failures += !pass;
    printf("%s S=%d C=%d K=%d%s%s%s%s, %s: %s  lnL %.6f, largest relative differences %.1e and %.1e\n",
           dp ? "double" : "single", c.S, c.C, c.K, c.caterpillar ? " caterpillar" : "", c.compact ? " tip states" : "",
           c.bundles ? " bundles" : "", c.scaling ? " scaled" : "", mode, pass ? "ok" : "FAIL", lnL, w, p);
    fflush(stdout);
}

static StateTree largeTree(int S, bool caterpillar, std::mt19937_64& rng) {
    StateTree tree;
    tree.S = S;
    tree.parent.assign(tree.nodeCount(), -1);
    tree.left.assign(tree.nodeCount(), -1);
    tree.right.assign(tree.nodeCount(), -1);
    tree.lambda.assign(tree.nodeCount(), 0.0);
    std::vector<int> open;
    for (int s = 0; s < S; ++s)
        open.push_back(s);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    for (int m = S; m < tree.nodeCount(); ++m) {
        int picked[2];
        for (int& p : picked) {
            const size_t at = caterpillar ? open.size() - 1 : (size_t) (u(rng) * open.size());
            p = open[at];
            open[at] = open.back();
            open.pop_back();
        }
        join(tree, m, picked[0], picked[1]);
        open.push_back(m);
        tree.lambda[m] = caterpillar ? 4.0 * u(rng) / S : 0.5 * u(rng);
    }
    std::vector<double> pi(S);
    double total = 0.0;
    for (double& p : pi)
        total += p = 0.1 + u(rng);
    for (double& p : pi)
        p /= total;
    finishTree(tree, pi);
    return tree;
}

int main(int argc, char** argv) {
    if (const int code = hrateGpuOptions(argc, argv))
        return code;
    const Case cases[] = {
        { 1000, 2, 5, false, true, false, true },    { 2049, 3, 2, true, false, false, true },
        { 5000, 1, 9, false, false, true, false },   { 9000, 2, 3, true, true, true, false },
        { 47000, 1, 2, false, false, false, true },  { 65535, 1, 1, false, true, true, false },
        { 65536, 2, 2, false, true, false, false },  { 65537, 1, 1, false, false, true, true },
        { 100000, 2, 3, false, true, false, true }
    };
    int seed = 20261231;
    for (const Case& c : cases) {
        std::mt19937_64 rng(++seed);
        if (hrateGpuOtherPart())
            continue;
        const StateTree tree = largeTree(c.S, c.caterpillar, rng);
        std::vector<int> post;
        postOrder(tree, tree.root(), post);
        std::vector<std::vector<int> > states(kTips);
        for (std::vector<int>& row : states)
            for (int k = 0; k < c.K; ++k)
                row.push_back(rng() % 10 == 0 ? c.S : (int) (rng() % c.S));
        std::vector<double> lengths, rates;
        for (int m = 0; m < 2 * kTips; ++m)
            lengths.push_back(0.05 + 0.1 * (rng() % 10));
        for (int l = 0; l < c.C; ++l)
            rates.push_back(0.3 + 0.8 * l);
        const Reference expected = reference(c, tree, post, states, lengths, rates);
        if (hrateGpu >= 0) {
            setenv("BEAGLE_HRATE_DEVICE_BRANCHES", "0", 1);
            run(c, tree, post, states, lengths, rates, expected, true, "branches on the host");
            setenv("BEAGLE_HRATE_DEVICE_BRANCHES", "1", 1);
            run(c, tree, post, states, lengths, rates, expected, true, "branches on the card");
            run(c, tree, post, states, lengths, rates, expected, false, "branches on the card");
            continue;
        }
        run(c, tree, post, states, lengths, rates, expected, true, "default");
        run(c, tree, post, states, lengths, rates, expected, false, "default");
        for (const char* kernel : { "tiled", "fused", "dense" }) {
            setenv("BEAGLE_HRATE_KERNEL", kernel, 1);
            run(c, tree, post, states, lengths, rates, expected, true, kernel);
        }
        unsetenv("BEAGLE_HRATE_KERNEL");
        setenv("BEAGLE_HRATE_AGGREGATE", "1", 1);
        run(c, tree, post, states, lengths, rates, expected, true, "unobserved states merged");
        unsetenv("BEAGLE_HRATE_AGGREGATE");
    }
    printf("%d of %d checks passed\n", checks - failures, checks);
    return failures == 0 ? 0 : 1;
}
