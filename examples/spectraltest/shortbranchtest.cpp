/*
 *  shortbranchtest.cpp
 *
 * Copyright 2026 Phylogenetic Likelihood Working Group
 *
 * This file is part of BEAGLE.
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 *
 * Every entry of a short branch's transition probabilities, on every CPU and GPU resource, dense and spectral, single and double:
 * the relative error of the matrix (beagleGetTransitionMatrix), of post-order partials (a tip's state seen from its parent) and of
 * BOTTOM and TOP pre-order partials, which are single columns or rows of it. P = V exp(D t) V^{-1} as it stands loses the small
 * entries to cancellation (in single precision up to all of their digits); I + V (exp(D t) - I) V^{-1} does not. The models are
 * circulant, with rates that spread over orders of magnitude (real eigenvalues when symmetric, else complex pairs), so that their
 * eigen decompositions are known; the reference is their uniformization series, whose terms are positive.
 *
 * Then the matrices alone, dense and fused, with two rate categories: of one model and of several, and of one with its first and
 * with both derivatives (real eigenvalues only; compared relative to their largest entry): on a GPU, a kernel each.
 */

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "libhmsbeagle/beagle.h"

namespace {

struct Model {
    int n;
    bool complex;
    std::vector<double> rate, evec, ivec, eval;   // rate[d] from i to i + d
};

Model circulant(std::mt19937& rng, const int n, const bool symmetric) {
    Model m;
    m.n = n;
    m.complex = !symmetric;
    std::normal_distribution<double> spread(0.0, 1.5);
    m.rate.assign(n, 0.0);
    double sum = 0.0;
    for (int d = 1; d < n; ++d) m.rate[d] = std::exp(spread(rng));
    if (symmetric) for (int d = 1; d < n; ++d) m.rate[n - d] = m.rate[d];
    for (double r : m.rate) sum += r;
    for (double& r : m.rate) r /= sum;
    m.evec.assign(n * n, 0.0); m.ivec.assign(n * n, 0.0); m.eval.assign(2 * n, 0.0);
    for (int p = 0, column = 0; column < n; ++p) {   // the frequencies: 0 and n / 2 alone, the others in pairs
        const double theta = 2.0 * M_PI * p / n;
        double a = 0.0, b = 0.0;
        for (int d = 1; d < n; ++d) { a += m.rate[d] * (std::cos(theta * d) - 1.0); b += m.rate[d] * std::sin(theta * d); }
        const bool pair = (p != 0 && 2 * p != n);
        const double scale = pair ? 2.0 : 1.0;
        for (int j = 0; j < n; ++j) {
            m.evec[j * n + column] = std::cos(theta * j) / n;
            m.ivec[column * n + j] = scale * std::cos(theta * j);
            if (pair) {
                m.evec[j * n + column + 1] = std::sin(theta * j) / n;
                m.ivec[(column + 1) * n + j] = scale * std::sin(theta * j);
            }
        }
        m.eval[column] = a;
        if (pair) {
            m.eval[column + 1] = a;
            if (!symmetric) { m.eval[n + column] = b; m.eval[n + column + 1] = -b; }
        }
        column += pair ? 2 : 1;
    }
    return m;
}

// first row of exp(Q t) = exp(-t) sum_k t^k / k! R^k, R = I + Q with exit rates of 1: P(i, j) is entry (j - i) mod n of it
std::vector<double> reference(const Model& m, const double t) {
    const int n = m.n;
    std::vector<double> term(n, 0.0), sum(n, 0.0);
    term[0] = std::exp(-t);
    for (int k = 1; k < 200; ++k) {
        std::vector<double> next(n, 0.0);
        for (int i = 0; i < n; ++i) {
            sum[i] += term[i];
            for (int d = 1; d < n; ++d) next[(i + d) % n] += term[i] * m.rate[d] * t / k;
        }
        term = next;
    }
    return sum;
}

// the order-th derivative of exp(Q rate t) with respect to t, its first row
std::vector<double> derivative(const Model& m, const double t, const double rate, const int order) {
    const int n = m.n;
    std::vector<double> p = reference(m, t * rate);
    for (int o = 0; o < order; ++o) {
        std::vector<double> next(n);
        for (int i = 0; i < n; ++i) {
            next[i] -= rate * p[i];
            for (int d = 1; d < n; ++d) next[(i + d) % n] += rate * p[i] * m.rate[d];
        }
        p = next;
    }
    return p;
}

bool matrices(int resource, const long long form, const bool single, const int S, const bool symmetric, int& runs) {
    std::mt19937 rng(S);
    const Model models[] = {circulant(rng, S, symmetric), circulant(rng, S, symmetric)};
    const double rates[] = {0.5, 2.0}, weights[] = {0.5, 0.5};
    BeagleInstanceDetails details;
    const int inst = beagleCreateInstance(3, 5, 3, S, 4, 2, 24, 2, 0, &resource, 1, 0,
                                          form | (single ? BEAGLE_FLAG_PRECISION_SINGLE : BEAGLE_FLAG_PRECISION_DOUBLE) | BEAGLE_FLAG_VECTOR_NONE |
                                          (symmetric ? BEAGLE_FLAG_EIGEN_REAL : BEAGLE_FLAG_EIGEN_COMPLEX), &details);
    if (inst < 0) return true;
    int rc = beagleSetCategoryRates(inst, rates);
    rc |= beagleSetCategoryWeights(inst, 0, weights);
    for (int m = 0; m < 2; ++m)
        rc |= beagleSetEigenDecomposition(inst, m, models[m].evec.data(), models[m].ivec.data(), models[m].eval.data());
    printf("%-34s %2d states, %-7s:", details.implName, S, symmetric ? "real" : "complex");

    bool pass = true;
    // the largest error of these matrices, the order-th derivatives
    auto compare = [&](const char* name, const int* indices, const int* eigens, const double* lengths, const int count, const int order) {
        double worst = 0.0;
        for (int b = 0; b < count; ++b) {
            std::vector<double> out(2 * S * S);
            rc |= beagleGetTransitionMatrix(inst, indices[b], out.data());
            for (int c = 0; c < 2; ++c) {
                const std::vector<double> row = derivative(models[eigens[b]], lengths[b], rates[c], order);
                double largest = 0.0;
                for (double x : row) largest = std::max(largest, std::fabs(x));
                for (int i = 0; i < S; ++i) for (int j = 0; j < S; ++j) {
                    const double p = row[(j - i + S) % S], x = out[(c * S + i) * S + j];
                    worst = std::max(worst, std::isfinite(x) ? std::fabs(x - p) / (order ? largest : p) : INFINITY);
                }
            }
        }
        printf(" %s %.1e", name, worst);
        pass = pass && worst < (order ? (single ? 1e-5 : 1e-12) : S > 61 ? (single ? 4e-3 : 1e-9) : (single ? 2e-3 : 1e-10));
    };

    const double lengths[] = {1e-5, 1e-3, 0.05, 1.0, 1e-5, 1e-3, 0.05, 1.0};
    const int first[] = {0, 0, 0, 0}, second[] = {1, 1, 1, 1}, mixed[] = {0, 1, 0, 1, 1, 0, 1, 0}, rateSets[8] = {0};
    const int p[] = {0, 1, 2, 3}, d1[] = {4, 5, 6, 7}, d2[] = {8, 9, 10, 11}, p2[] = {12, 13, 14, 15}, several[] = {16, 17, 18, 19, 20, 21, 22, 23};
    rc |= beagleUpdateTransitionMatrices(inst, 0, p, NULL, NULL, lengths, 4);
    compare("one model", p, first, lengths, 4, 0);
    rc |= beagleUpdateTransitionMatricesWithMultipleModels(inst, mixed, rateSets, several, NULL, NULL, lengths, 8);
    compare("several", several, mixed, lengths, 8, 0);
    if (symmetric) {
        rc |= beagleUpdateTransitionMatrices(inst, 1, p2, d1, NULL, lengths, 4);
        compare("with d1", p2, second, lengths, 4, 0);
        compare("d1", d1, second, lengths, 4, 1);
        rc |= beagleUpdateTransitionMatrices(inst, 1, p, d1, d2, lengths, 4);
        compare("with d1, d2", p, second, lengths, 4, 0);
        compare("d1", d1, second, lengths, 4, 1);
        compare("d2", d2, second, lengths, 4, 2);
    }
    pass = pass && rc == BEAGLE_SUCCESS;
    printf("%s\n", pass ? "" : rc == BEAGLE_SUCCESS ? "  FAIL" : "  FAIL (return code)");
    runs++;
    beagleFinalizeInstance(inst);
    return pass;
}

}   // namespace

int main(int, char**) {
    BeagleResourceList* resources = beagleGetResourceList();
    const double lengths[] = {1e-5, 1e-3, 0.05, 1.0};
    int runs = 0;
    bool ok = true;

    for (int r = 0; r < resources->length; ++r) for (int kind = 0; kind < 3; ++kind) for (int single = 1; single >= 0; --single)
    for (const long long vector : {BEAGLE_FLAG_VECTOR_NONE, BEAGLE_FLAG_VECTOR_SSE}) {
        // dense, spectral and (dense) fused
        const long long form = kind == 1 ? BEAGLE_FLAG_SPECTRAL_REPRESENTATION : kind == 2 ? BEAGLE_FLAG_PARALLELOPS_FUSED : 0;
        const long long precision = single ? BEAGLE_FLAG_PRECISION_SINGLE : BEAGLE_FLAG_PRECISION_DOUBLE;
        for (const int S : {4, 20, 61}) for (const bool symmetric : {true, false}) {
            std::mt19937 rng(S);
            const Model model = circulant(rng, S, symmetric);
            const long long wanted = form | precision | vector | (symmetric ? BEAGLE_FLAG_EIGEN_REAL : BEAGLE_FLAG_EIGEN_COMPLEX);
            if ((resources->list[r].supportFlags & (form | precision | vector)) != (form | precision | vector)) continue;
            // tips 0, 1 and 2, nodes 3 = (0, 1) and 4 = (3, 2); pre-order buffers 5 + node. Pattern k: tip 0 in state k, 1 and 2 missing
            int resource = r;
            BeagleInstanceDetails details;
            const int inst = beagleCreateInstance(3, 15, 3, S, S, 1, 5, 1, 0, &resource, 1, 0,
                                                  wanted | BEAGLE_FLAG_PREORDER_TRANSPOSE_AUTO | BEAGLE_FLAG_SCALING_MANUAL, &details);
            if (inst < 0) continue;
            std::vector<int> states(S), missing(S, S);
            for (int k = 0; k < S; ++k) states[k] = k;
            const double one = 1.0;
            const std::vector<double> uniform(S, 1.0 / S), weights(S, 1.0);
            std::vector<double> identity(S * S, 0.0);   // the root's pre-order partials: pattern k in state k
            for (int k = 0; k < S; ++k) identity[k * S + k] = 1.0;
            int rc = beagleSetTipStates(inst, 0, states.data());
            rc |= beagleSetTipStates(inst, 1, missing.data());
            rc |= beagleSetTipStates(inst, 2, missing.data());
            rc |= beagleSetEigenDecomposition(inst, 0, model.evec.data(), model.ivec.data(), model.eval.data());
            rc |= beagleSetCategoryRates(inst, &one);
            rc |= beagleSetCategoryWeights(inst, 0, &one);
            rc |= beagleSetStateFrequencies(inst, 0, uniform.data());
            rc |= beagleSetPatternWeights(inst, weights.data());
            double worst[4] = {0.0, 0.0, 0.0, 0.0};   // matrix, post-order, BOTTOM, TOP
            bool done[4] = {false, false, false, false};
            for (const double t : lengths) {
                const std::vector<double> P = reference(model, t);
                auto compare = [&](const int what, const std::vector<double>& x, const bool transposed) {   // x[k * S + i]: P(k, i), or P(i, k)
                    done[what] = true;
                    for (int k = 0; k < S; ++k) for (int i = 0; i < S; ++i) {
                        const double p = P[transposed ? (k - i + S) % S : (i - k + S) % S];
                        worst[what] = std::max(worst[what], std::isfinite(x[k * S + i]) ? std::fabs(x[k * S + i] - p) / p : INFINITY);
                    }
                };
                const int matrices[] = {0, 1, 2, 3};
                const double branches[] = {t, t, t, t};
                rc |= beagleUpdateTransitionMatrices(inst, 0, matrices, NULL, NULL, branches, 4);
                std::vector<double> out(S * S);
                if (beagleGetTransitionMatrix(inst, 0, out.data()) == BEAGLE_SUCCESS) compare(0, out, false);
                const BeagleOperation post = {3, BEAGLE_OP_NONE, BEAGLE_OP_NONE, 0, 0, 1, 1};
                const BeagleOperation post4 = {4, BEAGLE_OP_NONE, BEAGLE_OP_NONE, 3, 3, 2, 2};
                rc |= beagleUpdatePartials(inst, &post, 1, BEAGLE_OP_NONE);
                rc |= beagleGetPartials(inst, 3, BEAGLE_OP_NONE, out.data());
                compare(1, out, true);      // pattern k, state i: P(i, k)
                rc |= beagleUpdatePartials(inst, &post4, 1, BEAGLE_OP_NONE);
                // pre-order, the siblings missing: pattern k of node 3's BOTTOM partials is row k of its branch's matrix; its TOP
                // partials are e_k, and pattern k of node 0's TOP partials is then row k of 3's matrix too
                rc |= beagleSetPartials(inst, 5 + 4, identity.data());
                const BeagleOperation bottom = {5 + 3, BEAGLE_OP_NONE, BEAGLE_OP_NONE, 5 + 4, 3, 2, 2};
                if (beagleUpdatePrePartials_v5(inst, &bottom, 1, BEAGLE_OP_NONE, BEAGLE_PARTIALS_BOTTOM) == BEAGLE_SUCCESS) {
                    rc |= beagleGetPartials(inst, 5 + 3, BEAGLE_OP_NONE, out.data());
                    compare(2, out, false);
                }
                const BeagleOperation top[2] = {{5 + 3, BEAGLE_OP_NONE, BEAGLE_OP_NONE, 5 + 4, BEAGLE_OP_NONE, 2, 2},
                                                {5 + 0, BEAGLE_OP_NONE, BEAGLE_OP_NONE, 5 + 3, 3, 1, 1}};
                if (beagleUpdatePrePartials_v5(inst, top, 2, BEAGLE_OP_NONE, BEAGLE_PARTIALS_TOP) == BEAGLE_SUCCESS) {
                    rc |= beagleGetPartials(inst, 5 + 0, BEAGLE_OP_NONE, out.data());
                    compare(3, out, false);
                }
            }
            const double tolerance = single ? 2e-3 : 1e-10;
            bool pass = (rc == BEAGLE_SUCCESS);
            printf("%-34s %2d states, %-7s:", details.implName, S, symmetric ? "real" : "complex");
            const char* names[] = {"matrix", "post-order", "BOTTOM", "TOP"};
            for (int w = 0; w < 4; ++w) if (done[w]) {
                pass = pass && worst[w] < tolerance;
                printf(" %s %.1e", names[w], worst[w]);
            }
            printf("%s\n", pass ? "" : rc == BEAGLE_SUCCESS ? "  FAIL" : "  FAIL (return code)");
            ok = ok && pass;
            runs++;
            beagleFinalizeInstance(inst);
        }
    }
    for (int r = 0; r < resources->length; ++r) for (const long long form : {0LL, BEAGLE_FLAG_PARALLELOPS_FUSED}) for (const bool single : {true, false}) {
        const long long needed = form | (single ? BEAGLE_FLAG_PRECISION_SINGLE : BEAGLE_FLAG_PRECISION_DOUBLE) | BEAGLE_FLAG_VECTOR_NONE;
        if ((resources->list[r].supportFlags & needed) != needed) continue;
        for (const int S : {4, 20, 61, 128}) for (const bool symmetric : {true, false})
            ok = matrices(r, form, single, S, symmetric, runs) && ok;
    }
    printf("%s (%d instances, largest relative error of an entry below 2e-3 in single and 1e-10 in double precision, 4e-3 and 1e-9 at 128 states)\n",
           ok && runs > 0 ? "PASS" : "FAIL", runs);
    return ok && runs > 0 ? 0 : 1;
}
