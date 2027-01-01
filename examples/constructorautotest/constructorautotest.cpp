/*
 * Copyright 2027 Phylogenetic Likelihood Working Group
 * This file is part of BEAGLE.
 * Use of this source code is governed by an MIT-style license
 * that can be found in the LICENSE file.
 *
 * Check constructor CPU partitioning against an independent likelihood and
 * finite-difference derivative reference, including a one-edge call.
 */

#include "libhmsbeagle/beagle.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

using Vector = std::vector<double>;

#define CHECK(call) do { \
    const int status = (call); \
    if (status != BEAGLE_SUCCESS) { \
        std::fprintf(stderr, "%s returned %d\n", #call, status); \
        return 2; \
    } \
} while (0)

static int expectedPartitionCount(int states, int patterns) {
    int threads = static_cast<int>(std::thread::hardware_concurrency());
    const int minimum = states <= 4 ? (threads < 16 ? 768 : 256) : 2;
    if (states <= 4 && threads >= 16 && patterns < 262144)
        threads = 16;
    if (threads <= 2 || patterns < minimum)
        return 1;
    return std::min(patterns / (minimum / 2), threads / 2);
}

static int runCase(int states, bool always) {
    constexpr int patterns = 1537;
    const int statePatterns = states * patterns;
    const int categoryStatePatterns = 2 * statePatterns;
    const long long flags = BEAGLE_FLAG_PROCESSOR_CPU | BEAGLE_FLAG_VECTOR_NONE |
        BEAGLE_FLAG_PRECISION_DOUBLE | BEAGLE_FLAG_THREADING_CPP |
        (always ? BEAGLE_FLAG_SCALING_ALWAYS : BEAGLE_FLAG_SCALING_MANUAL);
    BeagleInstanceDetails details{};
    const int instance = beagleCreateInstance(3, 10, 1, states, patterns,
                                               1, 4, 2, 10, nullptr, 0, 0,
                                               flags, &details);
    if (instance < 0 || (details.flags & flags) != flags) {
        std::fprintf(stderr, "Could not create requested CPU instance: %d\n", instance);
        return 2;
    }

    Vector frequencies(states), weights(patterns, 1.0);
    Vector left(statePatterns), sibling(statePatterns);
    Vector matrix(2 * states * states), differential(matrix.size());
    Vector root(categoryStatePatterns), actual(categoryStatePatterns);
    Vector expected(categoryStatePatterns), sentinel(categoryStatePatterns, 4.0);
    std::vector<int> tipStates(patterns);
    const double categoryWeights[] = {0.35, 0.65};
    const double rates[] = {0.5, 1.5};
    for (int state = 0; state < states; ++state)
        frequencies[state] = 2.0 * (state + 1) / (states * (states + 1));
    for (int pattern = 0; pattern < patterns; ++pattern) {
        tipStates[pattern] = pattern % states;
        for (int state = 0; state < states; ++state) {
            left[pattern * states + state] = 0.1 + ((pattern + 7 * state) % 13) * 0.04;
            sibling[pattern * states + state] = 0.2 + ((5 * pattern + state) % 17) * 0.03;
        }
    }
    const auto transition = [&](int category, int from, int to, double length) {
        const double uniform = 1.0 / states;
        return uniform + ((from == to) - uniform) * std::exp(-rates[category] * length);
    };
    for (int category = 0; category < 2; ++category) {
        for (int from = 0; from < states; ++from) {
            for (int to = 0; to < states; ++to) {
                const int index = (category * states + from) * states + to;
                matrix[index] = transition(category, from, to, 0.3);
                differential[index] = rates[category] * (1.0 / states - (from == to));
            }
        }
    }

    CHECK(beagleSetPatternWeights(instance, weights.data()));
    CHECK(beagleSetStateFrequencies(instance, 0, frequencies.data()));
    CHECK(beagleSetCategoryWeights(instance, 0, categoryWeights));
    CHECK(beagleSetCategoryRates(instance, rates));
    CHECK(beagleSetTipPartials(instance, 0, left.data()));
    CHECK(beagleSetTipPartials(instance, 1, sibling.data()));
    CHECK(beagleSetTipStates(instance, 2, tipStates.data()));
    CHECK(beagleSetTransitionMatrix(instance, 0, matrix.data(), 1.0));
    CHECK(beagleSetTransitionMatrix(instance, 1, matrix.data(), 1.0));
    CHECK(beagleSetDifferentialMatrix(instance, 2, differential.data()));

    const int rootBuffer = 3, preBuffer = 4, postBuffer = 5, zero = 0;
    const int noScale = BEAGLE_OP_NONE;
    CHECK(beagleSetPartials(instance, rootBuffer, sentinel.data()));
    CHECK(beagleSetRootPrePartials(instance, &rootBuffer, &zero, 1));
    CHECK(beagleGetPartials(instance, rootBuffer, BEAGLE_OP_NONE, root.data()));
    BeagleOperation post = {postBuffer, BEAGLE_OP_NONE, BEAGLE_OP_NONE,
                            0, 0, 1, 1};
    CHECK(beagleUpdatePartials(instance, &post, 1, BEAGLE_OP_NONE));
    double logLikelihood = 0.0;
    CHECK(beagleCalculateRootLogLikelihoods(instance, &postBuffer, &zero,
                                            &zero, &noScale, 1, &logLikelihood));
    double referenceLikelihood = 0.0;
    for (int pattern = 0; pattern < patterns; ++pattern) {
        double siteLikelihood = 0.0;
        for (int category = 0; category < 2; ++category) {
            for (int from = 0; from < states; ++from) {
                double a = 0.0, b = 0.0;
                for (int to = 0; to < states; ++to) {
                    const double p = transition(category, from, to, 0.3);
                    a += p * left[pattern * states + to];
                    b += p * sibling[pattern * states + to];
                }
                siteLikelihood += categoryWeights[category] * frequencies[from] * a * b;
            }
        }
        referenceLikelihood += std::log(siteLikelihood);
    }

    int failures = 0;
    double maxPartialError = 0.0, maxDerivativeError = 0.0;
    const auto comparePartial = [&](double value, double reference) {
        const double error = std::abs(value - reference);
        maxPartialError = std::max(maxPartialError, error);
        if (!std::isfinite(error) || error > 1e-11)
            ++failures;
    };
    if (!std::isfinite(logLikelihood) ||
        std::abs(logLikelihood - referenceLikelihood) > patterns * 1e-10)
        ++failures;
    for (int index = 0; index < categoryStatePatterns; ++index)
        comparePartial(root[index], frequencies[index % states]);

    for (int siblingBuffer : {1, 2}) {
        for (int top = 0; top < 2; ++top) {
            std::fill(expected.begin(), expected.end(), 0.0);
            Vector referenceDerivative(patterns);
            for (int pattern = 0; pattern < patterns; ++pattern) {
                double plus = 0.0, minus = 0.0;
                for (int category = 0; category < 2; ++category) {
                    for (int from = 0; from < states; ++from) {
                        double side = 0.0, up = 0.0;
                        for (int to = 0; to < states; ++to) {
                            const double siblingValue = siblingBuffer == 1 ?
                                sibling[pattern * states + to] :
                                static_cast<double>(tipStates[pattern] == to);
                            side += transition(category, from, to, 0.3) * siblingValue;
                            up += frequencies[to] * transition(category, to, from, 0.3);
                        }
                        if (top) {
                            expected[category * statePatterns + pattern * states + from] = side * up;
                        } else {
                            for (int to = 0; to < states; ++to) {
                                expected[category * statePatterns + pattern * states + to] +=
                                    frequencies[from] * side * transition(category, from, to, 0.3);
                                const double factor = categoryWeights[category] *
                                    frequencies[from] * side * left[pattern * states + to];
                                plus += factor * transition(category, from, to, 0.30001);
                                minus += factor * transition(category, from, to, 0.29999);
                            }
                        }
                    }
                }
                if (!top)
                    referenceDerivative[pattern] = (std::log(plus) - std::log(minus)) / 0.00002;
            }
            if (always && !top) {
                for (int pattern = 0; pattern < patterns; ++pattern) {
                    double peak = 0.0;
                    for (int category = 0; category < 2; ++category)
                        for (int state = 0; state < states; ++state)
                            peak = std::max(peak, expected[category * statePatterns +
                                pattern * states + state]);
                    for (int category = 0; category < 2; ++category)
                        for (int state = 0; state < states; ++state)
                            expected[category * statePatterns + pattern * states + state] /= peak;
                }
            }

            BeagleOperation pre = {preBuffer, BEAGLE_OP_NONE, BEAGLE_OP_NONE,
                                   rootBuffer, 0, siblingBuffer, 1};
            const int kind = top ? BEAGLE_PARTIALS_TOP : BEAGLE_PARTIALS_BOTTOM;
            for (int repeat = 0; repeat < 2; ++repeat) {
                CHECK(beagleSetPartials(instance, preBuffer, sentinel.data()));
                CHECK(beagleUpdatePrePartials_v5(instance, &pre, 1, BEAGLE_OP_NONE, kind));
                CHECK(beagleGetPartials(instance, preBuffer, BEAGLE_OP_NONE, actual.data()));
                for (int index = 0; index < categoryStatePatterns; ++index)
                    comparePartial(actual[index], expected[index]);
            }
            if (top)
                continue;

            const int differentialMatrix = 2;
            const int partitions = expectedPartitionCount(states, patterns);
            for (int count : {1, std::max(1, partitions - 1), partitions,
                              partitions + 1, 16}) {
                std::vector<int> posts(count, zero), pres(count, preBuffer);
                std::vector<int> matrices(count, differentialMatrix), weightIndices(count, zero);
                Vector derivatives(count * patterns), sums(count);
                CHECK(beagleCalculateEdgeDerivatives(instance, posts.data(), pres.data(),
                    matrices.data(), weightIndices.data(), count,
                    derivatives.data(), sums.data(), nullptr));
                for (int edge = 0; edge < count; ++edge) {
                    double referenceSum = 0.0;
                    for (int pattern = 0; pattern < patterns; ++pattern) {
                        const double error = std::abs(derivatives[edge * patterns + pattern] -
                                                      referenceDerivative[pattern]);
                        maxDerivativeError = std::max(maxDerivativeError, error);
                        if (!std::isfinite(error) || error > 1e-7)
                            ++failures;
                        referenceSum += referenceDerivative[pattern];
                    }
                    if (!std::isfinite(sums[edge]) ||
                        std::abs(sums[edge] - referenceSum) > patterns * 1e-7)
                        ++failures;
                }
            }
        }
    }

    CHECK(beagleFinalizeInstance(instance));
    std::printf("%s states=%d scaling=%s partitions=%d failures=%d "
                "partial_error=%g derivative_error=%g\n",
                details.implName, states, always ? "ALWAYS" : "MANUAL",
                expectedPartitionCount(states, patterns), failures,
                maxPartialError, maxDerivativeError);
    return failures ? 1 : 0;
}

int main(int argc, char** argv) {
    if (argc != 3)
        return 2;
    const int states = std::atoi(argv[1]);
    const int scaling = std::atoi(argv[2]);
    if ((states != 4 && states != 20) || (scaling != 0 && scaling != 1))
        return 2;
    return runCase(states, scaling == 1);
}
