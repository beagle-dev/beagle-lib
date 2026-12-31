#ifndef HRATE_GPU_H
#define HRATE_GPU_H

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>

#include "libhmsbeagle/beagle.h"

static int hrateGpu = -1;
static int hrateGpuPart = 0, hrateGpuParts = 1, hrateGpuUnits = 0;
static std::map<std::string, int> hrateGpuLeftOut;

static inline bool hrateGpuLeaveOut(const std::string& what) {
    if (hrateGpu < 0)
        return false;
    ++hrateGpuLeftOut[what];
    return true;
}

static inline bool hrateGpuOtherPart() {
    return hrateGpuUnits++ % hrateGpuParts != hrateGpuPart;
}

static inline void hrateGpuSummary() {
    for (const auto& entry : hrateGpuLeftOut)
        printf("left out on the GPU: %d x %s\n", entry.second, entry.first.c_str());
}

static int hrateGpuCheck() {
    if (hrateGpu < 0)
        return 0;
    const long long need = BEAGLE_FLAG_PROCESSOR_GPU | BEAGLE_FLAG_HIERARCHICAL_REPRESENTATION;
    BeagleResourceList* list = beagleGetResourceList();
    if (hrateGpu < list->length && (list->list[hrateGpu].supportFlags & need) == need)
        return 0;
    printf("SKIP: resource %d is not a GPU with the hierarchical representation\n", hrateGpu);
    return 77;
}

static int hrateGpuOptions(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--gpu") && i + 1 < argc) {
            hrateGpu = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--part") && i + 1 < argc && hrateGpu >= 0 &&
                   sscanf(argv[i + 1], "%d/%d", &hrateGpuPart, &hrateGpuParts) == 2 && hrateGpuPart >= 0 &&
                   hrateGpuPart < hrateGpuParts) {
            ++i;
        } else {
            fprintf(stderr, "usage: %s [--gpu <resource> [--part <from 0>/<parts>]]\n", argv[0]);
            return 2;
        }
    }
    return hrateGpuCheck();
}

static int hrateCreateInstance(int tips, int partials, int compact, int S, int K, int eigen, int matrices, int C,
                               int scale, int* resources, int resourceCount, long long preferences,
                               long long requirements, BeagleInstanceDetails* details) {
    if (hrateGpu < 0 || !((preferences | requirements) & BEAGLE_FLAG_HIERARCHICAL_REPRESENTATION))
        return beagleCreateInstance(tips, partials, compact, S, K, eigen, matrices, C, scale, resources, resourceCount,
                                    preferences, requirements, details);
    requirements = (requirements & ~BEAGLE_FLAG_PROCESSOR_CPU) | BEAGLE_FLAG_PROCESSOR_GPU;
    const int instance = beagleCreateInstance(tips, partials, compact, S, K, eigen, matrices, C, scale, &hrateGpu, 1,
                                              preferences, requirements, details);
    const long long want = BEAGLE_FLAG_PROCESSOR_GPU | BEAGLE_FLAG_HIERARCHICAL_REPRESENTATION;
    if (instance >= 0 && ((details->flags & want) != want || details->resourceNumber != hrateGpu)) {
        fprintf(stderr, "FAIL: instance %s on resource %d, not on GPU %d\n", details->implName,
                details->resourceNumber, hrateGpu);
        exit(1);
    }
    return instance;
}

#define beagleCreateInstance hrateCreateInstance

#endif
