// The effective ALWAYS scale index must reach both partitioned integrations.
// With identity matrices and constant tips, each site's likelihood is exact.
#include "libhmsbeagle/beagle.h"
#include <cmath>
#include <cstdio>
#include <thread>
#include <vector>

#define CHECK(call) do { int rc = (call); if (rc != BEAGLE_SUCCESS) { \
    std::printf("%s failed (%d)\n", #call, rc); return 2; } } while (0)

int main() {
    // setCPUThreadCount leaves partitioning off on hosts with at most two hardware threads.
    if (std::thread::hardware_concurrency() <= 2) return 77;
    const int states = 4, patterns = 4097;
    const long long flags = BEAGLE_FLAG_PROCESSOR_CPU | BEAGLE_FLAG_SCALING_ALWAYS |
                            BEAGLE_FLAG_PRECISION_DOUBLE | BEAGLE_FLAG_VECTOR_NONE |
                            BEAGLE_FLAG_THREADING_CPP;
    BeagleInstanceDetails info{};
    int b = beagleCreateInstance(3, 4, 0, states, patterns, 1, 1, 1, 2,
                                 nullptr, 0, 0, flags, &info);
    if (b < 0) {
        std::printf("create returned %d\n", b);
        return 2;
    }
    std::printf("%s ", info.implName);
    CHECK(beagleSetCPUThreadCount(b, 4));
    std::vector<double> tip(states * patterns, 0.5), matrix(states * states, 0);
    std::vector<double> freq(states, 1.0 / states), weights(patterns, 1);
    for (int i = 0; i < states; ++i) matrix[i * states + i] = 1;
    for (int i = 0; i < 3; ++i) CHECK(beagleSetTipPartials(b, i, tip.data()));
    CHECK(beagleSetStateFrequencies(b, 0, freq.data()));
    CHECK(beagleSetCategoryWeights(b, 0, weights.data()));
    CHECK(beagleSetPatternWeights(b, weights.data()));
    CHECK(beagleSetTransitionMatrix(b, 0, matrix.data(), 1));
    int parent = 3, child = 2, zero = 0, none = BEAGLE_OP_NONE;
    BeagleOperation op = {parent, none, none, 0, zero, 1, zero};
    CHECK(beagleUpdatePartials(b, &op, 1, none));
    double root = NAN, edge = NAN;
    CHECK(beagleCalculateRootLogLikelihoods(b, &parent, &zero, &zero, &none, 1, &root));
    CHECK(beagleCalculateEdgeLogLikelihoods(b, &parent, &child, &zero, nullptr, nullptr,
                                            &zero, &zero, &none, 1, &edge, nullptr, nullptr));
    CHECK(beagleFinalizeInstance(b));
    // Two tips contribute at the root and the third contributes across the edge.
    double r = std::abs(root / patterns - std::log(0.25));
    double e = std::abs(edge / patterns - std::log(0.125));
    std::printf("root_error=%.12g edge_error=%.12g\n", r, e);
    const double tol = 1e-10;
    return r <= tol && e <= tol ? 0 : 1;
}
