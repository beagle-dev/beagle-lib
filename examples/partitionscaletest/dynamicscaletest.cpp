// Updating one partition must leave the other partition's cumulative scale intact.
#include "libhmsbeagle/beagle.h"
#include <cmath>
#include <cstdio>

#define CHECK(call) do { int rc = (call); if (rc != BEAGLE_SUCCESS) { \
    std::printf("%s returned %d\n", #call, rc); return 2; } } while (0)

int main() {
    const long long flags = BEAGLE_FLAG_PROCESSOR_CPU | BEAGLE_FLAG_PRECISION_DOUBLE |
                            BEAGLE_FLAG_SCALING_DYNAMIC | BEAGLE_FLAG_VECTOR_NONE |
                            BEAGLE_FLAG_THREADING_NONE;
    BeagleInstanceDetails info{};
    int b = beagleCreateInstance(2, 3, 0, 4, 2, 1, 1, 1, 2, nullptr, 0, 0, flags, &info);
    if (b < 0) return 2;
    int parts[] = {0, 1};
    double tip[] = {.5, .5, .5, .5, .25, .25, .25, .25};
    double freq[] = {.25, .25, .25, .25}, weights[] = {1, 1}, identity[16] = {};
    for (int i = 0; i < 4; ++i) identity[5 * i] = 1;
    CHECK(beagleSetPatternPartitions(b, 2, parts));
    CHECK(beagleSetTipPartials(b, 0, tip));
    CHECK(beagleSetTipPartials(b, 1, tip));
    CHECK(beagleSetTransitionMatrix(b, 0, identity, 1));
    CHECK(beagleSetStateFrequencies(b, 0, freq));
    CHECK(beagleSetCategoryWeights(b, 0, weights));
    CHECK(beagleSetPatternWeights(b, weights));
    int root = 2, zero = 0, cumulative = 1;
    CHECK(beagleResetScaleFactors(b, cumulative));
    for (int round = 0; round < 2; ++round) {
        for (int k = 0; k < 2; ++k) {
            BeagleOperationByPartition op = {root, 0, 0, 0, 0, 1, 0, k ^ round, cumulative};
            CHECK(beagleUpdatePartialsByPartition(b, &op, 1));
        }
        double total, sites[2];
        CHECK(beagleCalculateRootLogLikelihoods(b, &root, &zero, &zero, &cumulative, 1, &total));
        CHECK(beagleGetSiteLogLikelihoods(b, sites));
        for (int i = 0; i < 2; ++i) {
            double expected = 2 * std::log(tip[4 * i]);
            if (!(std::abs(sites[i] - expected) < 1e-10)) {
                std::printf("round %d site %d got %.12g expected %.12g\n", round, i, sites[i], expected);
                beagleFinalizeInstance(b);
                return 1;
            }
        }
    }
    CHECK(beagleFinalizeInstance(b));
    return 0;
}
