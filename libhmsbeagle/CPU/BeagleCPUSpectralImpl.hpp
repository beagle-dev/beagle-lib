
/*
 *  BeagleCPUSpectralImpl.cpp
 *  BEAGLE
 *
 * Copyright 2026 Phylogenetic Likelihood Working Group
 *
 * This file is part of BEAGLE.
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 *
 * @author Marc Suchard
 */

#ifndef BEAGLE_CPU_SPECTRAL_IMPL_HPP
#define BEAGLE_CPU_SPECTRAL_IMPL_HPP

#ifdef HAVE_CONFIG_H
#include "libhmsbeagle/config.h"
#endif

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <cstring>
#include <cmath>
#include <cassert>
#include <array>
#include <type_traits>

#include "libhmsbeagle/beagle.h"
#include "libhmsbeagle/CPU/BeagleCPUImpl.h"
#include "libhmsbeagle/CPU/BeagleCPUSpectralImpl.h"
#include "libhmsbeagle/CPU/EigenDecompositionSpectral.h"
#include "libhmsbeagle/CPU/AdjointMethods.h"

namespace beagle {
namespace cpu {

BEAGLE_CPU_FACTORY_TEMPLATE
inline const char* getBeagleCPUSpectralName(){ return "CPU-Spectral-Unknown"; };

template<>
inline const char* getBeagleCPUSpectralName<double>(){ return "CPU-Spectral-Double"; };

template<>
inline const char* getBeagleCPUSpectralName<float>(){ return "CPU-Spectral-Single"; };

BEAGLE_CPU_TEMPLATE
int BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::createInstance(int tipCount,
                                  int partialsBufferCount,
                                  int compactBufferCount,
                                  int stateCount,
                                  int patternCount,
                                  int eigenDecompositionCount,
                                  int matrixCount,
                                  int categoryCount,
                                  int scaleBufferCount,
                                  int resourceNumber,
                                  int pluginResourceNumber,
                                  long long preferenceFlags,
                                  long long requirementFlags) {

    // EigenDecompositionSpectral reads the inverse eigenvectors in the standard layout only
    if (requirementFlags & BEAGLE_FLAG_INVEVEC_TRANSPOSED) {
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    }
    preferenceFlags &= ~BEAGLE_FLAG_INVEVEC_TRANSPOSED;

    int returnCode = BeagleCPUImpl<BEAGLE_CPU_GENERIC>::createInstance(tipCount, partialsBufferCount, compactBufferCount,
                                                              stateCount, patternCount, eigenDecompositionCount,
                                                              matrixCount, categoryCount, scaleBufferCount,
                                                              resourceNumber, pluginResourceNumber,
                                                              preferenceFlags, requirementFlags);
    kStateCountModFour = (kStateCount / 4) * 4;
    kFlags |= BEAGLE_FLAG_SPECTRAL_REPRESENTATION; // reported by getInstanceDetails, as on the GPU

    kUseSpectralCache = ((preferenceFlags | requirementFlags) & BEAGLE_FLAG_SPECTRAL_CACHE) != 0;
    if (kUseSpectralCache) {
        kFlags |= BEAGLE_FLAG_SPECTRAL_CACHE;
    }
    if (const char* verify = getenv("BEAGLE_SPECTRAL_CACHE_VERIFY")) {
        kVerifySpectralCache = (atoi(verify) != 0);
    }
    if (const char* verbose = getenv("BEAGLE_SPECTRAL_CACHE_VERBOSE")) {
        kVerboseSpectralCache = (atoi(verbose) != 0);
    }
    kCacheBufferCount = -1; // allocated by the first use

    return returnCode;
}

///////////////////////////////////////////////////////////////////////////////
// Message and push-down caches (BEAGLE_FLAG_SPECTRAL_CACHE)

BEAGLE_CPU_TEMPLATE
void BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::ensureCacheSizes() {
    const int partitions = std::max(kPartitionCount, 1);
    auto sizesMatch = [&]() {
        return kCacheBufferCount.load(std::memory_order_acquire) == kBufferCount &&
               kCacheMatrixCount == kMatrixCount && kCacheEigenCount == kEigenDecompCount &&
               kCachePartitionCount == partitions;
    };
    if (sizesMatch()) {
        return;
    }
    // threads of a partitioned update may arrive together
    std::lock_guard<std::mutex> lock(gCacheMutex);
    if (sizesMatch()) {
        return;
    }
    kCacheMatrixCount = kMatrixCount;
    kCacheEigenCount = kEigenDecompCount;
    kCachePartitionCount = partitions;

    const uint64_t generation = ++gCacheCounter;
    gPartialsGeneration.assign(size_t(kBufferCount) * partitions, generation);
    gMatrixGeneration.assign(kMatrixCount, generation);
    gEigenGeneration.assign(kEigenDecompCount, generation);
    resetSlots(gMessageCache, kBufferCount);
    resetSlots(gPushDownCache, kBufferCount);
    gMessageStamp.assign(size_t(kBufferCount) * partitions, CacheStamp());
    gPushDownStamp.assign(size_t(kBufferCount) * partitions, CacheStamp());
    gOpContext.assign(partitions, OpContext());
    gCacheScratch.assign(size_t(partitions) * 3 * kPartialsPaddedStateCount, REALTYPE(0));
    kCacheBufferCount.store(kBufferCount, std::memory_order_release); // last: publishes the sizes
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::bumpPartials(int buffer, int partition) {
    if (!kUseSpectralCache || buffer < 0 || buffer >= kCacheBufferCount) {
        return;
    }
    const uint64_t generation = ++gCacheCounter;
    if (partition < 0) {
        for (int p = 0; p < kCachePartitionCount; ++p) {
            gPartialsGeneration[size_t(buffer) * kCachePartitionCount + p] = generation;
        }
    } else {
        gPartialsGeneration[size_t(buffer) * kCachePartitionCount + partition] = generation;
    }
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::setOpContext(int partition, const int* operation) {
    OpContext& context = gOpContext[partition];
    if (operation == nullptr) {
        context = OpContext();
    } else {
        context.index1 = operation[3];
        context.matrix1 = operation[4];
        context.index2 = operation[5];
        context.matrix2 = operation[6];
    }
}

BEAGLE_CPU_TEMPLATE
typename BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::CacheStamp
BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::makeStamp(int buffer, int partition, int matrixIndex) const {
    const int eigenIndex = gBranchEigenInfo[matrixIndex].eigenIndex;
    CacheStamp stamp;
    stamp.partials = gPartialsGeneration[size_t(buffer) * kCachePartitionCount + partition];
    stamp.matrix = gMatrixGeneration[matrixIndex];
    stamp.eigen = gEigenGeneration[eigenIndex];
    stamp.matrixIndex = matrixIndex;
    stamp.eigenIndex = eigenIndex;
    return stamp;
}

BEAGLE_CPU_TEMPLATE
bool BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::cacheValid(const CacheStamp& stamp, int buffer, int partition,
                                                          int matrixIndex) const {
    const int eigenIndex = gBranchEigenInfo[matrixIndex].eigenIndex;
    return stamp.partials != 0 &&
           stamp.partials == gPartialsGeneration[size_t(buffer) * kCachePartitionCount + partition] &&
           stamp.matrixIndex == matrixIndex && stamp.matrix == gMatrixGeneration[matrixIndex] &&
           stamp.eigenIndex == eigenIndex && stamp.eigen == gEigenGeneration[eigenIndex];
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::resetSlots(CacheSlots& cache, int bufferCount) {
    cache.pointers.reset(new std::atomic<REALTYPE*>[bufferCount]);
    for (int b = 0; b < bufferCount; ++b) {
        cache.pointers[b].store(nullptr, std::memory_order_relaxed);
    }
    cache.storage.clear();
    cache.storage.resize(bufferCount);
}

BEAGLE_CPU_TEMPLATE
REALTYPE* BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::cacheSlot(CacheSlots& cache, int buffer) {
    REALTYPE* slot = cache.pointers[buffer].load(std::memory_order_acquire);
    if (slot == nullptr) {
        std::lock_guard<std::mutex> lock(gCacheMutex);
        slot = cache.pointers[buffer].load(std::memory_order_relaxed);
        if (slot == nullptr) {
            cache.storage[buffer].reset(new REALTYPE[kPartialsSize]());
            slot = cache.storage[buffer].get();
            cache.pointers[buffer].store(slot, std::memory_order_release);
        }
    }
    return slot;
}

BEAGLE_CPU_TEMPLATE
typename BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::PostOrderCache
BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::beginPostOrderCache(int branchEigenIndex1, int branchEigenIndex2,
                                                               int partition) {
    PostOrderCache cache;
    if (!kUseSpectralCache || branchEigenIndex2 < 0) {
        return cache;
    }
    // the kernel's children may be the operation's in either order (a tip first): match them by matrix index
    const OpContext& context = gOpContext[partition];
    if (context.matrix1 == context.matrix2) {
        return cache;
    }
    if (branchEigenIndex1 == context.matrix1 && branchEigenIndex2 == context.matrix2) {
        cache.buffer1 = context.index1;
        cache.buffer2 = context.index2;
    } else if (branchEigenIndex1 == context.matrix2 && branchEigenIndex2 == context.matrix1) {
        cache.buffer1 = context.index2;
        cache.buffer2 = context.index1;
    }
    if (cache.buffer1 >= 0) {
        cache.message1 = cacheSlot(gMessageCache, cache.buffer1);
    }
    if (cache.buffer2 >= 0) {
        cache.message2 = cacheSlot(gMessageCache, cache.buffer2);
    }
    return cache;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::endPostOrderCache(const PostOrderCache& cache,
                                                                  int branchEigenIndex1, int branchEigenIndex2,
                                                                  int partition) {
    if (cache.buffer1 >= 0) {
        gMessageStamp[size_t(cache.buffer1) * kCachePartitionCount + partition] =
                makeStamp(cache.buffer1, partition, branchEigenIndex1);
    }
    if (cache.buffer2 >= 0) {
        gMessageStamp[size_t(cache.buffer2) * kCachePartitionCount + partition] =
                makeStamp(cache.buffer2, partition, branchEigenIndex2);
    }
}

BEAGLE_CPU_TEMPLATE
typename BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::PreOrderCache
BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::beginPreOrderCache(SpectralPreOrder type, bool hasSibling,
                                                              int branchEigenIndex1, int branchEigenIndex2,
                                                              int partition) {
    PreOrderCache cache;
    if (!kUseSpectralCache) {
        return cache;
    }
    const OpContext& context = gOpContext[partition];

    // the sibling's message, when this operation's sibling is known
    if (hasSibling && context.index2 >= 0 && context.matrix2 == branchEigenIndex2) {
        cache.siblingBuffer = context.index2;
        cache.messageSlot = cacheSlot(gMessageCache, cache.siblingBuffer);
        cache.messageHit = cacheValid(gMessageStamp[size_t(cache.siblingBuffer) * kCachePartitionCount + partition],
                                      cache.siblingBuffer, partition, branchEigenIndex2);
        if (cache.messageHit && !kVerifySpectralCache) {
            cache.message = cache.messageSlot;
        }
    }

    // the parent's push-down, for TOP partials with a sibling
    if (type == SpectralPreOrder::Top && hasSibling && context.index1 >= 0 &&
            context.matrix1 == branchEigenIndex1) {
        cache.parentBuffer = context.index1;
        cache.pushDownSlot = cacheSlot(gPushDownCache, cache.parentBuffer);
        cache.pushDownHit = cacheValid(gPushDownStamp[size_t(cache.parentBuffer) * kCachePartitionCount + partition],
                                       cache.parentBuffer, partition, branchEigenIndex1);
        if (cache.pushDownHit && !kVerifySpectralCache) {
            cache.pushDown = cache.pushDownSlot;
        }
    }
    return cache;
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::endPreOrderCache(const PreOrderCache& cache,
                                                                 int branchEigenIndex1, int branchEigenIndex2,
                                                                 int partition) {
    if (cache.siblingBuffer >= 0) {
        if (cache.messageHit) {
            ++gMessageHits;
        } else if (cache.messageStored) {
            ++gMessageMisses;
            gMessageStamp[size_t(cache.siblingBuffer) * kCachePartitionCount + partition] =
                    makeStamp(cache.siblingBuffer, partition, branchEigenIndex2);
        }
    }
    if (cache.parentBuffer >= 0) {
        if (cache.pushDownHit) {
            ++gPushDownHits;
        } else if (cache.pushDownStored) {
            ++gPushDownMisses;
            gPushDownStamp[size_t(cache.parentBuffer) * kCachePartitionCount + partition] =
                    makeStamp(cache.parentBuffer, partition, branchEigenIndex1);
        }
    }
    if (cache.mismatches != 0) {
        gCacheMismatches += cache.mismatches;
    }
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::setTipStates(int tipIndex, const int* inStates) {
    const int returnCode = BeagleCPUImpl<BEAGLE_CPU_GENERIC>::setTipStates(tipIndex, inStates);
    if (kUseSpectralCache) {
        ensureCacheSizes();
        bumpPartials(tipIndex, -1);
    }
    return returnCode;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::setTipPartials(int tipIndex, const double* inPartials) {
    const int returnCode = BeagleCPUImpl<BEAGLE_CPU_GENERIC>::setTipPartials(tipIndex, inPartials);
    if (kUseSpectralCache) {
        ensureCacheSizes();
        bumpPartials(tipIndex, -1);
    }
    return returnCode;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::setPartials(int bufferIndex, const double* inPartials) {
    const int returnCode = BeagleCPUImpl<BEAGLE_CPU_GENERIC>::setPartials(bufferIndex, inPartials);
    if (kUseSpectralCache) {
        ensureCacheSizes();
        bumpPartials(bufferIndex, -1);
    }
    return returnCode;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::setRootPrePartials(const int* bufferIndices,
                                                                 const int* stateFrequenciesIndices, int count) {
    const int returnCode = BeagleCPUImpl<BEAGLE_CPU_GENERIC>::setRootPrePartials(bufferIndices,
                                                                                  stateFrequenciesIndices, count);
    if (kUseSpectralCache) {
        ensureCacheSizes();
        for (int i = 0; i < count; ++i) {
            bumpPartials(bufferIndices[i], -1);
        }
    }
    return returnCode;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::setEigenDecomposition(int eigenIndex,
                                                                    const double* inEigenVectors,
                                                                    const double* inInverseEigenVectors,
                                                                    const double* inEigenValues) {
    const int returnCode = BeagleCPUImpl<BEAGLE_CPU_GENERIC>::setEigenDecomposition(eigenIndex, inEigenVectors,
                                                                                     inInverseEigenVectors,
                                                                                     inEigenValues);
    if (kUseSpectralCache) {
        ensureCacheSizes();
        if (eigenIndex >= 0 && eigenIndex < kCacheEigenCount) {
            gEigenGeneration[eigenIndex] = ++gCacheCounter;
        }
    }
    return returnCode;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::setPatternPartitions(int partitionCount,
                                                                   const int* inPatternPartitions) {
    const int returnCode = BeagleCPUImpl<BEAGLE_CPU_GENERIC>::setPatternPartitions(partitionCount,
                                                                                    inPatternPartitions);
    kCacheBufferCount = -1; // the tips may have been reordered: empty the caches
    return returnCode;
}

BEAGLE_CPU_TEMPLATE
BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::~BeagleCPUSpectralImpl() {
    // Do nothing
}

// BEAGLE_CPU_TEMPLATE
// int BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::setCPUThreadCount(int threadCount) {

//     int returnCode = BeagleCPUImpl<BEAGLE_CPU_GENERIC>::setCPUThreadCount(threadCount);

//     return returnCode;
// }


BEAGLE_CPU_TEMPLATE
int BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::updateTransitionMatrices(int eigenIndex,
                                                                        const int* probabilityIndices,
                                                                        const int* firstDerivativeIndices,
                                                                        const int* secondDerivativeIndices,
                                                                        const double* edgeLengths,
                                                                        int count) {
    const int returnCode = this->updateBranchEigenInfo(eigenIndex, probabilityIndices, edgeLengths, count);
    if (kUseSpectralCache) {
        ensureCacheSizes();
        for (int i = 0; i < count; ++i) {
            const int matrix = probabilityIndices[i];
            if (matrix >= 0 && matrix < kCacheMatrixCount) {
                gMatrixGeneration[matrix] = ++gCacheCounter;
            }
        }
    }
    return returnCode;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::getTransitionMatrix(int matrixIndex,
                                                                    double* outMatrix) {
    if (matrixIndex < 0 || matrixIndex >= kMatrixCount)
        return BEAGLE_ERROR_OUT_OF_RANGE;

    // dense contents first, written by the setters, convolve or transpose
    if (gTransitionMatrices[matrixIndex] != NULL)
        return BeagleCPUImpl<BEAGLE_CPU_GENERIC>::getTransitionMatrix(matrixIndex, outMatrix);

    // otherwise the matrix of the branch's eigen info, if beagleUpdateTransitionMatrices has set it
    const BranchEigenInfo& info = gBranchEigenInfo[matrixIndex];
    if (info.expat == NULL)
        return BEAGLE_ERROR_OUT_OF_RANGE;
    const int eigenIndex = info.eigenIndex;

    const REALTYPE* Evec = gEigenDecomposition->getEigenVectorsPtr(eigenIndex);
    const REALTYPE* Ievc = gEigenDecomposition->getInverseEigenVectorsPtr(eigenIndex);
    const REALTYPE* EvalImag = (kFlags & BEAGLE_FLAG_EIGEN_COMPLEX) ? (info.eval + kStateCount) : NULL;

    const int stride = kStateCount + T_PAD;

    std::vector<REALTYPE> matrixTmp(kStateCount * kStateCount);

    double* offsetOutMatrix = outMatrix;
    for (int l = 0; l < kCategoryCount; l++) {
        // Reuse the exp(eval*t)/cos(bt)/sin(bt) products already computed per branch
        // in updateBranchEigenInfo() rather than recomputing exp/cos/sin here.
        const REALTYPE* expm1cosbt = &info.expm1cosbt[l * kPartialsPaddedStateCount];
        const REALTYPE* expatsinbt = &info.expatsinbt[l * kPartialsPaddedStateCount];

        for (int i = 0; i < kStateCount; i++) {
            if (EvalImag == NULL || EvalImag[i] == REALTYPE(0)) {
                for (int j = 0; j < kStateCount; j++) {
                    matrixTmp[i * kStateCount + j] = Ievc[i * stride + j] * expm1cosbt[i];
                }
            } else {
                const int i2 = i + 1;
                for (int j = 0; j < kStateCount; j++) {
                    matrixTmp[i * kStateCount + j]  = expm1cosbt[i]  * Ievc[i * stride + j] +
                                                       expatsinbt[i] * Ievc[i2 * stride + j];
                    matrixTmp[i2 * kStateCount + j] = expatsinbt[i2] * Ievc[i * stride + j] +
                                                       expm1cosbt[i2] * Ievc[i2 * stride + j];
                }
                i++; // processed two conjugate rows
            }
        }

        for (int i = 0; i < kStateCount; i++) {
            for (int j = 0; j < kStateCount; j++) {
                REALTYPE sum = 0;
                for (int k = 0; k < kStateCount; k++) {
                    sum += Evec[i * stride + k] * matrixTmp[k * kStateCount + j];
                }
                if (i == j) sum += 1; // P = I + V (exp(D t) - 1) V^{-1}
                *offsetOutMatrix++ = (sum > 0) ? (double) sum : 0.0;
            }
        }
    }

    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::upPartials(bool byPartition,
                                                  const int* operations,
                                                  int count,
                                                  int cumulativeScaleIndex,
                                                  BeaglePartialsType partialsType) {

    REALTYPE* cumulativeScaleBuffer = NULL;
    if (cumulativeScaleIndex != BEAGLE_OP_NONE) {
        cumulativeScaleBuffer = gScaleBuffers[cumulativeScaleIndex];
    }
    if (kUseSpectralCache) {
        ensureCacheSizes();
    }

    for (int op = 0; op < count; op++) {

        int numOps = BEAGLE_OP_COUNT;
        if (byPartition)
            numOps = BEAGLE_PARTITION_OP_COUNT;

        if (DEBUGGING_OUTPUT) {
            fprintf(stderr, "op[%d] = ", op);
            for (int j = 0; j < numOps; j++) {
                std::cerr << operations[op*numOps+j] << " ";
            }
            fprintf(stderr, "\n");
        }

        const int parIndex = operations[op * numOps];
        const int writeScalingIndex = operations[op * numOps + 1];
        const int readScalingIndex = operations[op * numOps + 2];
        const int child1Index = operations[op * numOps + 3];
        const int child1TransMatIndex = operations[op * numOps + 4];
        const int child2Index = operations[op * numOps + 5];
        const int child2TransMatIndex = operations[op * numOps + 6];
        int currentPartition = 0;
        if (byPartition) {
            currentPartition = operations[op * numOps + 7];
            cumulativeScaleIndex = operations[op * numOps + 8];
            if (cumulativeScaleIndex != BEAGLE_OP_NONE)
                cumulativeScaleBuffer = gScaleBuffers[cumulativeScaleIndex];
            else
                cumulativeScaleBuffer = NULL;
        }

        // a second child of BEAGLE_OP_NONE makes this a degree-2 (single-child) node
        const bool singleChild = (child2Index == BEAGLE_OP_NONE);

        if (kUseSpectralCache) {
            setOpContext(currentPartition, operations + op * numOps);
        }

        const REALTYPE* partials1 = gPartials[child1Index];
        const REALTYPE* partials2 = singleChild ? NULL : gPartials[child2Index];

        const int* tipStates1 = gTipStates[child1Index];
        const int* tipStates2 = singleChild ? NULL : gTipStates[child2Index];

        const int branchEigenIndex1 = child1TransMatIndex;
        const int branchEigenIndex2 = child2TransMatIndex;

        REALTYPE* destPartials = gPartials[parIndex];

        int startPattern = 0;
        int endPattern = kPatternCount;
        if (byPartition) {
            startPattern = gPatternPartitionsStartPatterns[currentPartition];
            endPattern = gPatternPartitionsStartPatterns[currentPartition + 1];
        }

        int rescale = BEAGLE_OP_NONE;
        REALTYPE* scalingFactors = NULL;

        if (kFlags & BEAGLE_FLAG_SCALING_AUTO) {
            gActiveScalingFactors[parIndex - kTipCount] = 0;
            if (tipStates1 == 0 && tipStates2 == 0)
                rescale = 2;
        } else if (kFlags & BEAGLE_FLAG_SCALING_ALWAYS) {
            rescale = 1;
            scalingFactors = gScaleBuffers[parIndex - kTipCount];
        } else if (kFlags & BEAGLE_FLAG_SCALING_DYNAMIC) { // TODO: this is a quick and dirty implementation just so it returns correct results
            if (tipStates1 == 0 && tipStates2 == 0) {
                rescale = 1;
                removeScaleFactors(&readScalingIndex, 1, cumulativeScaleIndex);
                scalingFactors = gScaleBuffers[writeScalingIndex];
            }
        } else if (writeScalingIndex >= 0) {
            rescale = 1;
            scalingFactors = gScaleBuffers[writeScalingIndex];
        } else if (readScalingIndex >= 0) {
            rescale = 0;
            scalingFactors = gScaleBuffers[readScalingIndex];
        }

        if (DEBUGGING_OUTPUT) {
            std::cerr << "Rescale= " << rescale << " writeIndex= " << writeScalingIndex
                     << " readIndex = " << readScalingIndex << "\n";
        }

        if (singleChild) {
            // auto-scaling (rescale == 2) is not applied to a single child, which is left unscaled
            if (tipStates1 != NULL) {
                if (rescale == 0) {
                    spectralDegree2Partials(destPartials, tipStates1, nullptr, branchEigenIndex1,
                                            scalingFactors, startPattern, endPattern, currentPartition);
                } else {
                    spectralDegree2Partials(destPartials, tipStates1, nullptr, branchEigenIndex1,
                                            nullptr, startPattern, endPattern, currentPartition);
                }
            } else {
                if (rescale == 0) {
                    spectralDegree2Partials(destPartials, nullptr, partials1, branchEigenIndex1,
                                            scalingFactors, startPattern, endPattern, currentPartition);
                } else {
                    spectralDegree2Partials(destPartials, nullptr, partials1, branchEigenIndex1,
                                            nullptr, startPattern, endPattern, currentPartition);
                }
            }
            if (rescale == 1) { // Recompute scaleFactors
                if (byPartition) {
                    rescalePartialsByPartition(destPartials,scalingFactors,cumulativeScaleBuffer,0, currentPartition);
                } else {
                    rescalePartials(destPartials,scalingFactors,cumulativeScaleBuffer,0);
                }
            }
        } else if (tipStates1 != NULL) {
            if (tipStates2 != NULL ) {
                if (rescale == 0) { // Use fixed scaleFactors
                    spectralStatesStates(destPartials, tipStates1, branchEigenIndex1, tipStates2, branchEigenIndex2,
                                         scalingFactors, startPattern, endPattern, currentPartition);
                } else {
                    // First compute without any scaling
                    spectralStatesStates(destPartials, tipStates1, branchEigenIndex1, tipStates2, branchEigenIndex2,
                                         nullptr, startPattern, endPattern, currentPartition);
                    if (rescale == 1) { // Recompute scaleFactors
                        if (byPartition) {
                            rescalePartialsByPartition(destPartials,scalingFactors,cumulativeScaleBuffer,0, currentPartition);
                        } else {
                            rescalePartials(destPartials,scalingFactors,cumulativeScaleBuffer,0);
                        }
                    }
                }
            } else {
                if (rescale == 0) {
                    spectralStatesPartials(destPartials, tipStates1, branchEigenIndex1, partials2, branchEigenIndex2,
                                           scalingFactors, startPattern, endPattern, currentPartition);
                } else {
                    spectralStatesPartials(destPartials, tipStates1, branchEigenIndex1, partials2, branchEigenIndex2,
                                           nullptr, startPattern, endPattern, currentPartition);
                    if (rescale == 1) { // Recompute scaleFactors
                        if (byPartition) {
                            rescalePartialsByPartition(destPartials,scalingFactors,cumulativeScaleBuffer,0, currentPartition);
                        } else {
                            rescalePartials(destPartials,scalingFactors,cumulativeScaleBuffer,0);
                        }
                    }
                }
            }
        } else {
            if (tipStates2 != NULL) {
                if (rescale == 0) {
                    spectralStatesPartials(destPartials, tipStates2, branchEigenIndex2, partials1, branchEigenIndex1,
                                           scalingFactors, startPattern, endPattern, currentPartition);
                } else {
                    spectralStatesPartials(destPartials, tipStates2, branchEigenIndex2, partials1, branchEigenIndex1,
                                           nullptr, startPattern, endPattern, currentPartition);
                    if (rescale == 1) {// Recompute scaleFactors
                        if (byPartition) {
                            rescalePartialsByPartition(destPartials,scalingFactors,cumulativeScaleBuffer,0, currentPartition);
                        } else {
                            rescalePartials(destPartials,scalingFactors,cumulativeScaleBuffer,0);
                        }
                    }
                }
            } else {
                if (rescale == 2) {
                    int sIndex = parIndex - kTipCount;
                    // calcPartialsPartialsAutoScaling(destPartials,partials1,matrices1,partials2,matrices2,
                    //                                  &gActiveScalingFactors[sIndex]);
                    fprintf(stderr, "calcPartialsPartialsAutoScaling is not yet implemented for spectral representation\n");
                    exit(-1);
                    if (gActiveScalingFactors[sIndex]) {
                        autoRescalePartials(destPartials, gAutoScaleBuffers[sIndex]);
                    }

                } else if (rescale == 0) {
                    spectralPartialsPartials(destPartials, partials1, branchEigenIndex1, partials2, branchEigenIndex2,
                                             scalingFactors, startPattern, endPattern, currentPartition);
                } else {
                    spectralPartialsPartials(destPartials, partials1, branchEigenIndex1, partials2, branchEigenIndex2,
                                             nullptr, startPattern, endPattern, currentPartition);
                    if (rescale == 1) {// Recompute scaleFactors
                        if (byPartition) {
                            rescalePartialsByPartition(destPartials,scalingFactors,cumulativeScaleBuffer,0, currentPartition);
                        } else {
                            rescalePartials(destPartials,scalingFactors,cumulativeScaleBuffer,0);
                        }
                    }
                }
            }
        }

        if (kFlags & BEAGLE_FLAG_SCALING_ALWAYS) {
            int parScalingIndex = parIndex - kTipCount;
            int child1ScalingIndex = child1Index - kTipCount;
            int child2ScalingIndex = child2Index - kTipCount;
            int scalingIndices[2];
            int scalingCount = 0;
            if (child1ScalingIndex >= 0)
                scalingIndices[scalingCount++] = child1ScalingIndex;
            if (child2ScalingIndex >= 0)
                scalingIndices[scalingCount++] = child2ScalingIndex;
            // by partition, only this partition's patterns: each partition has its own operation on the node
            if (scalingCount > 0 && byPartition)
                accumulateScaleFactorsByPartition(scalingIndices, scalingCount, parScalingIndex, currentPartition);
            else if (scalingCount > 0)
                accumulateScaleFactors(scalingIndices, scalingCount, parScalingIndex);
        }

        if (kUseSpectralCache) {
            setOpContext(currentPartition, nullptr);
            bumpPartials(parIndex, byPartition ? currentPartition : -1);
        }

        if (DEBUGGING_OUTPUT) {
            if (scalingFactors != NULL && rescale == 0) {
                for(int i=0; i<kPatternCount; i++)
                    fprintf(stderr,"old scaleFactor[%d] = %.5f\n",i,scalingFactors[i]);
            }
            fprintf(stderr,"Result partials:\n");
            for(int i = 0; i < kPartialsSize; i++)
                fprintf(stderr,"destP[%d] = %.5f\n",i,destPartials[i]);
        }
    }

    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_TEMPLATE
int BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::upPrePartials(
        bool byPartition,
        const int* operations,
        int count,
        int cumulativeScaleIndex,
        BeaglePartialsType partialsType) {

    if (partialsType & BEAGLE_PARTIALS_TOP) {
        return upPrePartialsImpl<Top>(byPartition, operations, count, cumulativeScaleIndex);
    } else {
        return upPrePartialsImpl<Bottom>(byPartition, operations, count, cumulativeScaleIndex);
    }
}

BEAGLE_CPU_TEMPLATE template <typename T>
int BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::upPrePartialsImpl(
        bool byPartition,
        const int* operations,
        int count,
        int cumulativeScaleIndex) {

    if (kUseSpectralCache) {
        ensureCacheSizes();
    }

    for (int op = 0; op < count; op++) {

        int numOps = BEAGLE_OP_COUNT;
        if (byPartition) {
            numOps = BEAGLE_PARTITION_OP_COUNT;
        }

        // create a list of partial likelihood update operations
        // the order is [dest, destScaling, source1, matrix1, source2, matrix2]
        // destPartials point to the pre-order partials
        // partials1 = pre-order partials of the parent node
        // matrices1 = Ptr matrices of the current node (to the parent node)
        // partials2 = post-order partials of the sibling node
        // matrices2 = Ptr matrices of the sibling node (to the parent node)
        const int parIndex = operations[op * numOps];
        const int writeScalingIndex = operations[op * numOps + 1];
        const int readScalingIndex = operations[op * numOps + 2];
        const int parentIndex = operations[op * numOps + 3];
        const int parentTransMatIndex = operations[op * numOps + 4];
        const int siblingIndex = operations[op * numOps + 5];
        const int siblingTransMatIndex = operations[op * numOps + 6];

        int currentPartition = 0;
        if (byPartition) {
            currentPartition = operations[op * numOps + 7];
        }

        // a sibling of BEAGLE_OP_NONE makes the parent a degree-2 (single-child) node
        const bool singleChild = (siblingIndex == BEAGLE_OP_NONE);

        /// non-root nodes, can be a tip
        const REALTYPE *partials1 = gPartials[parentIndex];
        const REALTYPE *partials2 = singleChild ? NULL : gPartials[siblingIndex];

        const int *tipStates2 = singleChild ? NULL : gTipStates[siblingIndex];

        const int branchEigenIndex1 = parentTransMatIndex;
        const int branchEigenIndex2 = siblingTransMatIndex;

        REALTYPE *destPartials = gPartials[parIndex];

        int startPattern = 0;
        int endPattern = kPatternCount;
        if (byPartition) {
            startPattern = gPatternPartitionsStartPatterns[currentPartition];
            endPattern = gPatternPartitionsStartPatterns[currentPartition + 1];
        }

        SpectralPreOrder type = SpectralPreOrder::Bottom;
        if constexpr (std::is_same_v<T, Top>) {
            type = (branchEigenIndex1 < 0) ? SpectralPreOrder::TopRoot : SpectralPreOrder::Top; // parent node is root
        }

        if (kUseSpectralCache) {
            // the parent's pre-order partials, its matrix, the sibling and its matrix
            setOpContext(currentPartition, operations + op * numOps);
        }

        if (singleChild) {
            calcDegree2PrePartials(destPartials, partials1, branchEigenIndex1,
                                   startPattern, endPattern, currentPartition);
        } else if (tipStates2 != NULL) {
            spectralPrePartialsStates(destPartials, type, partials1, branchEigenIndex1, tipStates2, branchEigenIndex2,
                                      startPattern, endPattern, currentPartition);
        } else {
            spectralPrePartialsPartials(destPartials, type, partials1, branchEigenIndex1, partials2, branchEigenIndex2,
                                        startPattern, endPattern, currentPartition);
        }

        if ((kFlags & BEAGLE_FLAG_PREORDER_SCALE_READ) && readScalingIndex >= 0)
            this->divideByScaleFactors(destPartials, gScaleBuffers[readScalingIndex], startPattern, endPattern);

        if (kUseSpectralCache) {
            setOpContext(currentPartition, nullptr);
            bumpPartials(parIndex, byPartition ? currentPartition : -1);
        }
    }

    if (kVerboseSpectralCache) {
        fprintf(stderr, "spectral cache%s: messages %lld hit %lld miss, push-downs %lld hit %lld miss, "
                        "verify mismatches %lld\n", kUseSpectralCache ? "" : " (off)",
                gMessageHits.load(), gMessageMisses.load(), gPushDownHits.load(), gPushDownMisses.load(),
                gCacheMismatches.load());
    }

    return BEAGLE_SUCCESS;
}

#define INIT(ifo,evr,evi,evec,ievc,bl,cr) \
    const BranchEigenInfo& ifo##_1 = gBranchEigenInfo[branchEigenIndex1]; \
    const BranchEigenInfo& ifo##_2 = gBranchEigenInfo[branchEigenIndex2]; \
    \
    const REALTYPE* evr##1 = gEigenDecomposition->getEigenValuesPtr(ifo##_1.eigenIndex); \
    const REALTYPE* evr##2 = gEigenDecomposition->getEigenValuesPtr(ifo##_2.eigenIndex); \
    \
    const REALTYPE* evi##1 = evr##1 + kStateCount; \
    const REALTYPE* evi##2 = evr##2 + kStateCount; \
    \
    const REALTYPE* evec##1 = gEigenDecomposition->getEigenVectorsPtr(ifo##_1.eigenIndex); \
    const REALTYPE* evec##2 = gEigenDecomposition->getEigenVectorsPtr(ifo##_2.eigenIndex); \
    \
    const REALTYPE* ievc##1 = gEigenDecomposition->getInverseEigenVectorsPtr(ifo##_1.eigenIndex); \
    const REALTYPE* ievc##2 = gEigenDecomposition->getInverseEigenVectorsPtr(ifo##_2.eigenIndex); \
    \
    const REALTYPE bl##1 = ifo##_1.branchLength; \
    const REALTYPE bl##2 = ifo##_2.branchLength; \
    \
    const double* cr##1 = gCategoryRates[ifo##_1.categoryRatesIndex]; \
    const double* cr##2 = gCategoryRates[ifo##_2.categoryRatesIndex];

 // TODO: do not init with eigenIndex == -1 \

#define INIT_TRANSPOSE1(ifo,evr,evi,evec,ievc,bl,cr) \
    const BranchEigenInfo& ifo##_1 = gBranchEigenInfo[branchEigenIndex1]; \
    const BranchEigenInfo& ifo##_2 = gBranchEigenInfo[branchEigenIndex2]; \
    \
    const REALTYPE* evr##2 = gEigenDecomposition->getEigenValuesPtr(ifo##_2.eigenIndex); \
    \
    const REALTYPE* evi##2 = evr##2 + kStateCount; \
    \
    const REALTYPE* evec##1 = gEigenDecomposition->getBackwardsEigenVectorsPtr(ifo##_1.eigenIndex); \
    const REALTYPE* evec##2 = gEigenDecomposition->getEigenVectorsPtr(ifo##_2.eigenIndex); \
    \
    const REALTYPE* ievc##1 = gEigenDecomposition->getBackwardsInverseEigenVectorsPtr(ifo##_1.eigenIndex); \
    const REALTYPE* ievc##2 = gEigenDecomposition->getInverseEigenVectorsPtr(ifo##_2.eigenIndex); \
    \
    const REALTYPE bl##1 = ifo##_1.branchLength; \
    const REALTYPE bl##2 = ifo##_2.branchLength; \
    \
    const double* cr##1 = gCategoryRates[ifo##_1.categoryRatesIndex]; \
    const double* cr##2 = gCategoryRates[ifo##_2.categoryRatesIndex];

// #define MATRIX_VECTOR(output, mat, vec) \
//     for (int i = 0; i < kStateCount; i++) { \
//         REALTYPE sum1 = 0.0, sum2 = 0.0; \
//         for (int j = 0; j < kStateCount; j++) { \
//             sum1 += mat##1[i * matrixIncr + j] * vec##1[j]; \
//             sum2 += mat##2[i * matrixIncr + j] * vec##2[j]; \
//         } \
//         output; \
//     }

#define MATRIX_VECTOR_SINGLE(output, mat, vec, sum) \
    for (int i = 0; i < kStateCount; i++) { \
        REALTYPE sum = 0.0; \
        for (int j = 0; j < kStateCount; j++) { \
            sum += mat[i * matrixIncr + j] * vec[j]; \
        } \
        output; \
    }

// #define MATRIX_VECTOR_HADAMARD_PRODUCT(out, mat, vec) \
//     MATRIX_VECTOR(out[i] = sum1 * sum2, mat, vec)

// #define MATRIX_VECTOR_HADAMARD_PRODUCT_SCALE(out, mat, vec, scale) \
//     MATRIX_VECTOR(out[i] = sum1 * sum2 * scale, mat, vec)

BEAGLE_CPU_TEMPLATE
void BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::spectralPartialsPartials(
        REALTYPE* destP,
        const REALTYPE* partials1, const int branchEigenIndex1,
        const REALTYPE* partials2, const int branchEigenIndex2,
        const REALTYPE* scaleFactors,
        int startPattern, int endPattern, int currentPartition) {
    if (scaleFactors != nullptr) {
        calcPartialsPartials<WithScaling>(destP, partials1, branchEigenIndex1, partials2, branchEigenIndex2,
                                          scaleFactors, startPattern, endPattern, currentPartition);
    } else {
        calcPartialsPartials<NoScaling>(destP, partials1, branchEigenIndex1, partials2, branchEigenIndex2,
                                        nullptr, startPattern, endPattern, currentPartition);
    }
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::spectralStatesPartials(
        REALTYPE* destP,
        const int* states1, const int branchEigenIndex1,
        const REALTYPE* partials2, const int branchEigenIndex2,
        const REALTYPE* scaleFactors,
        int startPattern, int endPattern, int currentPartition) {
    if (scaleFactors != nullptr) {
        calcStatesPartials<WithScaling>(destP, states1, branchEigenIndex1, partials2, branchEigenIndex2,
                                        scaleFactors, startPattern, endPattern, currentPartition);
    } else {
        calcStatesPartials<NoScaling>(destP, states1, branchEigenIndex1, partials2, branchEigenIndex2,
                                      nullptr, startPattern, endPattern, currentPartition);
    }
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::spectralStatesStates(
        REALTYPE* destP,
        const int* states1, const int branchEigenIndex1,
        const int* states2, const int branchEigenIndex2,
        const REALTYPE* scaleFactors,
        int startPattern, int endPattern, int currentPartition) {
    if (scaleFactors != nullptr) {
        calcStatesStates<WithScaling>(destP, states1, branchEigenIndex1, states2, branchEigenIndex2,
                                      scaleFactors, startPattern, endPattern, currentPartition);
    } else {
        calcStatesStates<NoScaling>(destP, states1, branchEigenIndex1, states2, branchEigenIndex2,
                                    nullptr, startPattern, endPattern, currentPartition);
    }
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::spectralDegree2Partials(
        REALTYPE* destP,
        const int* states1, const REALTYPE* partials1,
        const int branchEigenIndex1,
        const REALTYPE* scaleFactors,
        int startPattern, int endPattern, int currentPartition) {
    if (states1 != nullptr) {
        if (scaleFactors != nullptr) {
            calcDegree2Partials<States, WithScaling>(destP, states1, nullptr, branchEigenIndex1,
                                                     scaleFactors, startPattern, endPattern, currentPartition);
        } else {
            calcDegree2Partials<States, NoScaling>(destP, states1, nullptr, branchEigenIndex1,
                                                   nullptr, startPattern, endPattern, currentPartition);
        }
    } else {
        if (scaleFactors != nullptr) {
            calcDegree2Partials<Partials, WithScaling>(destP, nullptr, partials1, branchEigenIndex1,
                                                       scaleFactors, startPattern, endPattern, currentPartition);
        } else {
            calcDegree2Partials<Partials, NoScaling>(destP, nullptr, partials1, branchEigenIndex1,
                                                     nullptr, startPattern, endPattern, currentPartition);
        }
    }
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::spectralPrePartialsPartials(
        REALTYPE* destP, SpectralPreOrder type,
        const REALTYPE* partials1, const int branchEigenIndex1,
        const REALTYPE* partials2, const int branchEigenIndex2,
        int startPattern, int endPattern, int currentPartition) {
    switch (type) {
        case SpectralPreOrder::Bottom:
            calcPrePartialsPartials<Bottom, NotUsed>(destP, partials1, branchEigenIndex1, partials2, branchEigenIndex2,
                                                     startPattern, endPattern, currentPartition);
            break;
        case SpectralPreOrder::Top:
            calcPrePartialsPartials<Top, NotRoot>(destP, partials1, branchEigenIndex1, partials2, branchEigenIndex2,
                                                  startPattern, endPattern, currentPartition);
            break;
        case SpectralPreOrder::TopRoot: // the root has no branch; index 0 is only read, never used
            calcPrePartialsPartials<Top, Root>(destP, partials1, 0, partials2, branchEigenIndex2,
                                               startPattern, endPattern, currentPartition);
            break;
    }
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::spectralPrePartialsStates(
        REALTYPE* destP, SpectralPreOrder type,
        const REALTYPE* partials1, const int branchEigenIndex1,
        const int* states2, const int branchEigenIndex2,
        int startPattern, int endPattern, int currentPartition) {
    switch (type) {
        case SpectralPreOrder::Bottom:
            calcPrePartialsStates<Bottom, NotUsed>(destP, partials1, branchEigenIndex1, states2, branchEigenIndex2,
                                                   startPattern, endPattern, currentPartition);
            break;
        case SpectralPreOrder::Top:
            calcPrePartialsStates<Top, NotRoot>(destP, partials1, branchEigenIndex1, states2, branchEigenIndex2,
                                                startPattern, endPattern, currentPartition);
            break;
        case SpectralPreOrder::TopRoot: // the root has no branch; index 0 is only read, never used
            calcPrePartialsStates<Top, Root>(destP, partials1, 0, states2, branchEigenIndex2,
                                             startPattern, endPattern, currentPartition);
            break;
    }
}

BEAGLE_CPU_TEMPLATE template <typename First, typename Second, typename Direction>
void BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::expScaledMatrixVectorMultiple2(
        REALTYPE* out1, REALTYPE* out2,
        const REALTYPE* partials1, const int state1,
            const BranchEigenInfo& info1,
            const REALTYPE* matrix1,
        const REALTYPE* partials2, const int state2,
            const BranchEigenInfo& info2,
            const REALTYPE* matrix2,
            const int matrixIncr,
            const int catOffset) {

    if constexpr (
        !(std::is_same_v<First,  None> || std::is_same_v<First,  States> || std::is_same_v<First,  Partials>) ||
        !(std::is_same_v<Second, None> || std::is_same_v<Second, States> || std::is_same_v<Second, Partials>)
        ) {
        static_assert(always_false<First>::value, "Unsupported type T");
    }

    // Each child has its own eigen decomposition (branch-specific substitution models), so its own complex
    // conjugate pairs; only the first is ever propagated backward
    if constexpr (!std::is_same_v<First, None>) {
        expScaledMatrixVector<First, Direction>(out1, partials1, state1, info1, matrix1, matrixIncr, catOffset);
    }
    if constexpr (!std::is_same_v<Second, None>) {
        expScaledMatrixVector<Second, Forward>(out2, partials2, state2, info2, matrix2, matrixIncr, catOffset);
    }
}

/*
 * out = (exp(D t) - I) V^{-1} x for one child, where exp(D t) is diagonal except for a 2x2 rotation block
 * exp(at) [cos(bt) sin(bt); -sin(bt) cos(bt)] for each complex conjugate pair a +/- bi. The caller adds x to V out:
 * P x = x + V (exp(D t) - I) V^{-1} x, as V exp(D t) V^{-1} x loses the small entries of a short branch's P x to
 * cancellation.
 */
BEAGLE_CPU_TEMPLATE template <typename T, typename Direction>
void BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::expScaledMatrixVector(
        REALTYPE* out,
        const REALTYPE* partials, const int state,
        const BranchEigenInfo& info,
        const REALTYPE* matrix,
        const int matrixIncr,
        const int catOffset) {

    static_assert(std::is_same_v<T, States> || std::is_same_v<T, Partials>, "Unsupported type T");

    // The eigenvalues decide which rows are conjugate pairs; sin(bt) cannot, since it vanishes for a category
    // with rate 0 (and whenever bt is a multiple of pi)
    const REALTYPE* imag = (kFlags & BEAGLE_FLAG_EIGEN_COMPLEX) ? info.eval + kStateCount : nullptr;

    for (int i = 0; i < kStateCount; i++) {

        const int row_i = i * matrixIncr;

        if (imag == nullptr || imag[i] == REALTYPE(0)) {
            REALTYPE sum;
            if constexpr (std::is_same_v<T, States>) {
                sum = matrix[row_i + state];
            } else {
                // four independent accumulators, as for the four sums of a conjugate pair
                REALTYPE suma = REALTYPE(0), sumb = REALTYPE(0), sumc = REALTYPE(0), sumd = REALTYPE(0);
                int j = 0;
                for (; j < kStateCountModFour; j += 4) {
                    suma += matrix[row_i + j + 0] * partials[j + 0];
                    sumb += matrix[row_i + j + 1] * partials[j + 1];
                    sumc += matrix[row_i + j + 2] * partials[j + 2];
                    sumd += matrix[row_i + j + 3] * partials[j + 3];
                }
                for (; j < kStateCount; j++) {
                    suma += matrix[row_i + j] * partials[j];
                }
                sum = (suma + sumb) + (sumc + sumd);
            }

            out[i] = info.expm1cosbt[catOffset + i] * sum;

        } else {
            // 2x2 conjugate block: if A is 2x2 with complex conjugate pair eigenvalues a +/- bi, then
            // exp(At) = exp(at)*( cos(bt)I + \frac{sin(bt)}{b}(A - aI)).
            const int i2 = i + 1;
            const int row_i2 = i2 * matrixIncr;

            const REALTYPE expatcosbt = info.expm1cosbt[catOffset + i];
            const REALTYPE expatsinbt = std::is_same_v<Direction, Backward> ?
                    -info.expatsinbt[catOffset + i] : info.expatsinbt[catOffset + i];

            REALTYPE sAa, sAb, sBa, sBb;
            if constexpr (std::is_same_v<T, States>) {
                sAa = expatcosbt * matrix[row_i  + state] + expatsinbt * matrix[row_i2 + state];
                sBa = expatcosbt * matrix[row_i2 + state] - expatsinbt * matrix[row_i  + state];
                sAb = REALTYPE(0);
                sBb = REALTYPE(0);
            } else {
                sAa = REALTYPE(0); sAb = REALTYPE(0);
                sBa = REALTYPE(0); sBb = REALTYPE(0);
                int j = 0;
                for (; j < kStateCountModFour; j += 4) {
                    sAa += (expatcosbt * matrix[row_i  + j+0] + expatsinbt * matrix[row_i2 + j+0]) * partials[j+0];
                    sAb += (expatcosbt * matrix[row_i  + j+1] + expatsinbt * matrix[row_i2 + j+1]) * partials[j+1];
                    sAa += (expatcosbt * matrix[row_i  + j+2] + expatsinbt * matrix[row_i2 + j+2]) * partials[j+2];
                    sAb += (expatcosbt * matrix[row_i  + j+3] + expatsinbt * matrix[row_i2 + j+3]) * partials[j+3];

                    sBa += (expatcosbt * matrix[row_i2 + j+0] - expatsinbt * matrix[row_i  + j+0]) * partials[j+0];
                    sBb += (expatcosbt * matrix[row_i2 + j+1] - expatsinbt * matrix[row_i  + j+1]) * partials[j+1];
                    sBa += (expatcosbt * matrix[row_i2 + j+2] - expatsinbt * matrix[row_i  + j+2]) * partials[j+2];
                    sBb += (expatcosbt * matrix[row_i2 + j+3] - expatsinbt * matrix[row_i  + j+3]) * partials[j+3];
                }
                for (; j < kStateCount; j++) {
                    sAa += (expatcosbt * matrix[row_i  + j] + expatsinbt * matrix[row_i2 + j]) * partials[j];
                    sBa += (expatcosbt * matrix[row_i2 + j] - expatsinbt * matrix[row_i  + j]) * partials[j];
                }
            }

            out[i]  = sAa + sAb;
            out[i2] = sBa + sBb;

            i++; // processed two conjugate rows
        }
    }
}

template <typename REALTYPE>
void printVector(const char* prompt, const int index, const REALTYPE* vec, const int dim) {
    fprintf(stderr, "%s", prompt);
    fprintf(stderr, "%d:", index);
    for (int i = 0; i < dim; ++i) {
        fprintf(stderr, " %.5e", vec[i]);
    }
    fprintf(stderr, "\n");
}


/*
 * P x is non-negative, but computed in the eigen basis, V (exp(D t) (V^{-1} x)), cancellation can leave small
 * negative values, e.g. for slowly mixing models with complex eigenvalues and many states. Each child's P x is
 * clamped at zero, as the standard implementation clamps the entries of P. NaN passes through.
 */
template <typename REALTYPE>
inline REALTYPE nonNegative(const REALTYPE x) {
    return x < REALTYPE(0) ? REALTYPE(0) : x;
}

/* A tip's partials: e_state, or all ones for a missing state (S or more) */
template <typename REALTYPE>
inline REALTYPE tipPartial(const int state, const int i, const int S) {
    return (i == state || state >= S) ? REALTYPE(1) : REALTYPE(0);
}

BEAGLE_CPU_TEMPLATE template <typename Sibling>
void BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::prePartialsTopCached(REALTYPE* dest, ptrdiff_t offset,
        const REALTYPE* parentPartials, const BranchEigenInfo& info1,
        const REALTYPE* inverseEigenVectors1, const REALTYPE* eigenVectors1,
        const REALTYPE* siblingPartials, int siblingState, const BranchEigenInfo& info2,
        const REALTYPE* inverseEigenVectors2, const REALTYPE* eigenVectors2,
        int matrixIncr, int catOffset, PreOrderCache& cache, int partition) {

    REALTYPE* input = gCacheScratch.data() + size_t(partition) * 3 * kPartialsPaddedStateCount;
    REALTYPE* message = input + kPartialsPaddedStateCount;
    REALTYPE* pushDown = message + kPartialsPaddedStateCount;

    // the sibling's max(P x, 0): the second half of expScaledMatrixVectorMultiple2 and matVecDual
    const REALTYPE* m = (cache.message != nullptr) ? cache.message + offset : nullptr;
    if (m == nullptr) {
        expScaledMatrixVectorMultiple2<None, Sibling, Backward>(
            nullptr, input,
            nullptr, 0, info1, nullptr,
            siblingPartials, siblingState, info2, inverseEigenVectors2,
            matrixIncr, catOffset);
        this->template matVecDual<None, Partials>(
            nullptr, nullptr, 0,
            eigenVectors2, input, 0,
            matrixIncr,
            [&](int i, REALTYPE, REALTYPE sum2) {
                const REALTYPE x = std::is_same_v<Sibling, States> ? tipPartial<REALTYPE>(siblingState, i, kStateCount) : siblingPartials[i];
                message[i] = nonNegative(sum2 + x);
            });
        cache.computedMessage(offset, message, kStateCount);
        m = message;
    }

    // the parent's max(P^T top, 0): the first half
    const REALTYPE* b = (cache.pushDown != nullptr) ? cache.pushDown + offset : nullptr;
    if (b == nullptr) {
        expScaledMatrixVectorMultiple2<Partials, None, Backward>(
            input, nullptr,
            parentPartials, 0, info1, inverseEigenVectors1,
            nullptr, 0, info2, nullptr,
            matrixIncr, catOffset);
        this->template matVecDual<Partials, None>(
            eigenVectors1, input, 0,
            nullptr, nullptr, 0,
            matrixIncr,
            [&](int i, REALTYPE sum1, REALTYPE) {
                pushDown[i] = nonNegative(sum1 + parentPartials[i]);
            });
        cache.computedPushDown(offset, pushDown, kStateCount);
        b = pushDown;
    }

    for (int i = 0; i < kStateCount; ++i) {
        dest[i] = b[i] * m[i];
    }
}


template <typename REALTYPE>
inline REALTYPE branchLikelihoodInEigenBasis(
        const REALTYPE* lhs,
        const REALTYPE* rhs,
        const REALTYPE* evalR,
        const REALTYPE* evalI,
        const REALTYPE time,
        const int kStateCount) {

    REALTYPE sum = REALTYPE(0);
    for (int i = 0; i < kStateCount; ++i) {
        const REALTYPE real = evalR[i];
        const REALTYPE imag = evalI[i];
        const REALTYPE expReal = std::exp(time * real); // TODO cache;

        if (imag == 0.0) {
            sum += lhs[i] * expReal * rhs[i];
        } else {

            const REALTYPE c = expReal * std::cos(time * imag); // TODO cache
            const REALTYPE s = expReal * std::sin(time * imag); // TODO cache
            const REALTYPE x = rhs[i];
            const REALTYPE y = rhs[i + 1];

            sum += lhs[i] * (c * x + s * y) + lhs[i + 1] * (c * y - s * x);

            ++i;
        }
    }

    return sum;
}

BEAGLE_CPU_TEMPLATE template <typename T>
void BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::calcPartialsPartials(
        REALTYPE *destPartials,
        const REALTYPE *partials1,
        const int branchEigenIndex1,
        const REALTYPE *partials2,
        const int branchEigenIndex2,
        const REALTYPE *scaleFactors,
        int startPattern,
        int endPattern,
        int currentPartition) {

    INIT(info,
         eigenValuesReal, eigenValuesImag,
         eigenVectors, inverseEigenVectors,
         branchLength, categoryRate);

    // each child's message max(P x, 0) for the cache
    const PostOrderCache cache = beginPostOrderCache(branchEigenIndex1, branchEigenIndex2, currentPartition);

    const int matrixIncr = kStateCount + T_PAD;
    const int stateCountModFour = (kStateCount / 4) * 4;

#if defined(_OPENMP)
    #pragma omp parallel for num_threads(kCategoryCount)
#endif
    for (int l = 0; l < kCategoryCount; l++) {
        int v = l * kPartialsPaddedStateCount * kPatternCount + kPartialsPaddedStateCount * startPattern;

        const REALTYPE scaledBranchLength1 = static_cast<REALTYPE>(categoryRate1[l]) * branchLength1;
        const REALTYPE scaledBranchLength2 = static_cast<REALTYPE>(categoryRate2[l]) * branchLength2;

        const REALTYPE* partials1Ptr = &partials1[v];
        const REALTYPE* partials2Ptr = &partials2[v];
        REALTYPE* destPtr = &destPartials[v];

        for (int k = startPattern; k < endPattern; k++) {

            REALTYPE* BEAGLE_RESTRICT tmp1 = gPartialTmp1.data() + currentPartition * kPartialsPaddedStateCount;
            REALTYPE* BEAGLE_RESTRICT tmp2 = gPartialTmp2.data() + currentPartition * kPartialsPaddedStateCount;

            expScaledMatrixVectorMultiple2<Partials,Partials,Forward>(
                tmp1, tmp2,
                partials1Ptr, 0, info_1, inverseEigenVectors1,
                partials2Ptr, 0, info_2, inverseEigenVectors2,
                matrixIncr, l * kPartialsPaddedStateCount);

            // x * 1 is exact, so the unscaled product is the same arithmetic
            const REALTYPE oneOverScaleFactor = T::useScaleFactors ? REALTYPE(1.0) / scaleFactors[k] : REALTYPE(1.0);
            const ptrdiff_t offset = destPtr - destPartials;
            REALTYPE* message1 = (cache.message1 != nullptr) ? cache.message1 + offset : nullptr;
            REALTYPE* message2 = (cache.message2 != nullptr) ? cache.message2 + offset : nullptr;
            this->template matVecDual<Partials, Partials>(
                eigenVectors1, tmp1, 0,
                eigenVectors2, tmp2, 0,
                matrixIncr,
                [&](int i, REALTYPE sum1, REALTYPE sum2) {
                    const REALTYPE m1 = nonNegative(sum1 + partials1Ptr[i]);
                    const REALTYPE m2 = nonNegative(sum2 + partials2Ptr[i]);
                    if (message1 != nullptr) {
                        message1[i] = m1;
                    }
                    if (message2 != nullptr) {
                        message2[i] = m2;
                    }
                    destPtr[i] = m1 * m2 * oneOverScaleFactor;
                });

            destPtr += kPartialsPaddedStateCount;
            partials1Ptr += kPartialsPaddedStateCount;
            partials2Ptr += kPartialsPaddedStateCount;
        }
    }

    endPostOrderCache(cache, branchEigenIndex1, branchEigenIndex2, currentPartition);
}

BEAGLE_CPU_TEMPLATE template <typename T>
void BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::calcStatesPartials(
        REALTYPE* destPartials,
        const int* states1,
        const int branchEigenIndex1,
        const REALTYPE* partials2,
        const int branchEigenIndex2,
        const REALTYPE* scaleFactors,
        int startPattern,
        int endPattern,
        int currentPartition) {

    INIT(info,
         eigenValuesReal, eigenValuesImag,
         eigenVectors, inverseEigenVectors,
         branchLength, categoryRate);

    // each child's message max(P x, 0) for the cache
    const PostOrderCache cache = beginPostOrderCache(branchEigenIndex1, branchEigenIndex2, currentPartition);

    const int matrixIncr = kStateCount + T_PAD;
    const int stateCountModFour = (kStateCount / 4) * 4;

#if defined(_OPENMP)
#pragma omp parallel for num_threads(kCategoryCount)
#endif
    for (int l = 0; l < kCategoryCount; l++) {
        int v = l * kPartialsPaddedStateCount * kPatternCount + kPartialsPaddedStateCount * startPattern;

        const REALTYPE scaledBranchLength1 = static_cast<REALTYPE>(categoryRate1[l]) * branchLength1;
        const REALTYPE scaledBranchLength2 = static_cast<REALTYPE>(categoryRate2[l]) * branchLength2;

        const REALTYPE* partials2Ptr = &partials2[v];
        REALTYPE* destPtr = &destPartials[v];

        for (int k = startPattern; k < endPattern; k++) {

            const int state1 = states1[k];

            REALTYPE* BEAGLE_RESTRICT tmp1 = gPartialTmp1.data() + currentPartition * kPartialsPaddedStateCount;
            REALTYPE* BEAGLE_RESTRICT tmp2 = gPartialTmp2.data() + currentPartition * kPartialsPaddedStateCount;

            expScaledMatrixVectorMultiple2<States,Partials,Forward>(
                tmp1, tmp2,
                nullptr, state1, info_1, inverseEigenVectors1,
                partials2Ptr, 0, info_2, inverseEigenVectors2,
                matrixIncr, l * kPartialsPaddedStateCount);

            // x * 1 is exact, so the unscaled product is the same arithmetic
            const REALTYPE oneOverScaleFactor = T::useScaleFactors ? REALTYPE(1.0) / scaleFactors[k] : REALTYPE(1.0);
            const ptrdiff_t offset = destPtr - destPartials;
            REALTYPE* message1 = (cache.message1 != nullptr) ? cache.message1 + offset : nullptr;
            REALTYPE* message2 = (cache.message2 != nullptr) ? cache.message2 + offset : nullptr;
            this->template matVecDual<Partials, Partials>(
                eigenVectors1, tmp1, 0,
                eigenVectors2, tmp2, 0,
                matrixIncr,
                [&](int i, REALTYPE sum1, REALTYPE sum2) {
                    const REALTYPE m1 = nonNegative(sum1 + tipPartial<REALTYPE>(state1, i, kStateCount));
                    const REALTYPE m2 = nonNegative(sum2 + partials2Ptr[i]);
                    if (message1 != nullptr) {
                        message1[i] = m1;
                    }
                    if (message2 != nullptr) {
                        message2[i] = m2;
                    }
                    destPtr[i] = m1 * m2 * oneOverScaleFactor;
                });

            destPtr += kPartialsPaddedStateCount;
            partials2Ptr += kPartialsPaddedStateCount;
        }
    }

    endPostOrderCache(cache, branchEigenIndex1, branchEigenIndex2, currentPartition);
}


BEAGLE_CPU_TEMPLATE template <typename T>
void BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::calcStatesStates(
        REALTYPE* destPartials,
        const int* states1,
        const int branchEigenIndex1,
        const int* states2,
        const int branchEigenIndex2,
        const REALTYPE* scaleFactors,
        int startPattern,
        int endPattern,
        int currentPartition) {

    INIT(info,
         eigenValuesReal, eigenValuesImag,
         eigenVectors, inverseEigenVectors,
         branchLength, categoryRate);

    // each child's message max(P x, 0) for the cache
    const PostOrderCache cache = beginPostOrderCache(branchEigenIndex1, branchEigenIndex2, currentPartition);

    const int matrixIncr = kStateCount + T_PAD;
    const int stateCountModFour = (kStateCount / 4) * 4;

#if defined(_OPENMP)
#pragma omp parallel for num_threads(kCategoryCount)
#endif
    for (int l = 0; l < kCategoryCount; l++) {
        int v = l * kPartialsPaddedStateCount * kPatternCount + kPartialsPaddedStateCount * startPattern;

        // const REALTYPE scaledBranchLength1 = static_cast<REALTYPE>(categoryRate1[l]) * branchLength1;
        // const REALTYPE scaledBranchLength2 = static_cast<REALTYPE>(categoryRate2[l]) * branchLength2;

        REALTYPE* BEAGLE_RESTRICT destPtr = &destPartials[v];

        REALTYPE* BEAGLE_RESTRICT tmp1 = gPartialTmp1.data() + currentPartition * kPartialsPaddedStateCount;
        REALTYPE* BEAGLE_RESTRICT tmp2 = gPartialTmp2.data() + currentPartition * kPartialsPaddedStateCount;

        for (int k = startPattern; k < endPattern; k++) {

            const int state1 = states1[k];
            const int state2 = states2[k];

            expScaledMatrixVectorMultiple2<States,States,Forward>(
                tmp1, tmp2,
                nullptr, state1, info_1, inverseEigenVectors1,
                nullptr, state2, info_2, inverseEigenVectors2,
                matrixIncr, l * kPartialsPaddedStateCount);

            // x * 1 is exact, so the unscaled product is the same arithmetic
            const REALTYPE oneOverScaleFactor = T::useScaleFactors ? REALTYPE(1.0) / scaleFactors[k] : REALTYPE(1.0);
            const ptrdiff_t offset = destPtr - destPartials;
            REALTYPE* message1 = (cache.message1 != nullptr) ? cache.message1 + offset : nullptr;
            REALTYPE* message2 = (cache.message2 != nullptr) ? cache.message2 + offset : nullptr;
            this->template matVecDual<Partials, Partials>(
                eigenVectors1, tmp1, 0,
                eigenVectors2, tmp2, 0,
                matrixIncr,
                [&](int i, REALTYPE sum1, REALTYPE sum2) {
                    const REALTYPE m1 = nonNegative(sum1 + tipPartial<REALTYPE>(state1, i, kStateCount));
                    const REALTYPE m2 = nonNegative(sum2 + tipPartial<REALTYPE>(state2, i, kStateCount));
                    if (message1 != nullptr) {
                        message1[i] = m1;
                    }
                    if (message2 != nullptr) {
                        message2[i] = m2;
                    }
                    destPtr[i] = m1 * m2 * oneOverScaleFactor;
                });

            destPtr += kPartialsPaddedStateCount;
        }
    }

    endPostOrderCache(cache, branchEigenIndex1, branchEigenIndex2, currentPartition);
}

BEAGLE_CPU_TEMPLATE template <typename T, typename V>
void BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::calcPrePartialsPartials(
            REALTYPE *destPartials,
            const REALTYPE *partials1,
            const int branchEigenIndex1,
            const REALTYPE *partials2,
            const int branchEigenIndex2,
            int startPattern,
            int endPattern,
            int currentPartition) {

    INIT_TRANSPOSE1(info,
        eigenValuesReal, eigenValuesImag,
        eigenVectors, inverseEigenVectors,
        branchLength, categoryRate);

    // the sibling's message and the parent's push-down from the caches (TOP below a non-root parent)
    constexpr SpectralPreOrder cacheType = std::is_same_v<T, Bottom> ? SpectralPreOrder::Bottom :
            (std::is_same_v<V, Root> ? SpectralPreOrder::TopRoot : SpectralPreOrder::Top);
    PreOrderCache cache = beginPreOrderCache(cacheType, true, branchEigenIndex1, branchEigenIndex2, currentPartition);

    const int matrixIncr = kStateCount + T_PAD;
    const int stateCountModFour = (kStateCount / 4) * 4;

#if defined(_OPENMP)
    #pragma omp parallel for num_threads(kCategoryCount)
#endif
    for (int l = 0; l < kCategoryCount; l++) {
        int v = l * kPartialsPaddedStateCount * kPatternCount + kPartialsPaddedStateCount * startPattern;

        const REALTYPE scaledBranchLength1 = static_cast<REALTYPE>(categoryRate1[l]) * branchLength1;
        const REALTYPE scaledBranchLength2 = static_cast<REALTYPE>(categoryRate2[l]) * branchLength2;

        const REALTYPE* BEAGLE_RESTRICT partials1Ptr = &partials1[v];
        const REALTYPE* BEAGLE_RESTRICT partials2Ptr = &partials2[v];
        REALTYPE* BEAGLE_RESTRICT destPtr = &destPartials[v];

        REALTYPE* BEAGLE_RESTRICT intermediate = gPartialTmp2.data() + currentPartition * kPartialsPaddedStateCount;
        REALTYPE* BEAGLE_RESTRICT parent = gPartialTmp1.data() + currentPartition * kPartialsPaddedStateCount;

        for (int k = startPattern; k < endPattern; k++) {

            if constexpr (std::is_same_v<T, Bottom>) {

                // first step
                expScaledMatrixVectorMultiple2<Partials,None,Forward>(
                    intermediate, nullptr,
                    partials2Ptr, 0, info_2, inverseEigenVectors2,
                    nullptr, 0, info_1, nullptr,
                    matrixIncr, l * kPartialsPaddedStateCount);

                MATRIX_VECTOR_SINGLE(parent[i] = nonNegative(sum2 + partials2Ptr[i]) * partials1Ptr[i], // fused Hadamard product
                    eigenVectors2, intermediate, sum2)

                // second step
                expScaledMatrixVectorMultiple2<Partials,None,Backward>(
                    intermediate, nullptr,
                    parent, 0, info_1, inverseEigenVectors1,
                    nullptr, 0, info_2, nullptr,
                    matrixIncr, l * kPartialsPaddedStateCount);

                MATRIX_VECTOR_SINGLE(destPtr[i] = nonNegative(sum1 + parent[i]), eigenVectors1, intermediate, sum1);

            } else if constexpr (std::is_same_v<T, Top>) {

                if constexpr (std::is_same_v<V, Root>) {

                    expScaledMatrixVectorMultiple2<Partials,None,Forward>(
                        intermediate, nullptr,
                        partials2Ptr, 0, info_2, inverseEigenVectors2,
                        nullptr, 0, info_1, nullptr,
                        matrixIncr, l * kPartialsPaddedStateCount);

                    MATRIX_VECTOR_SINGLE(destPtr[i] = nonNegative(sum2 + partials2Ptr[i]) * partials1Ptr[i], // fused Hadamard product
                        eigenVectors2, intermediate, sum2)

                } else if (cache.messageSlot != nullptr && cache.pushDownSlot != nullptr) {

                    prePartialsTopCached<Partials>(destPtr, destPtr - destPartials,
                        partials1Ptr, info_1, inverseEigenVectors1, eigenVectors1,
                        partials2Ptr, 0, info_2, inverseEigenVectors2, eigenVectors2,
                        matrixIncr, l * kPartialsPaddedStateCount, cache, currentPartition);

                } else {

                //   printVector("", 0, eigenValuesReal1, 2 * kStateCount);
                //   printVector("", 1, info_1.eval, 2 * kStateCount);
                    expScaledMatrixVectorMultiple2<Partials,Partials,Backward>(
                        intermediate, parent,
                        partials1Ptr, 0, info_1, inverseEigenVectors1,
                        partials2Ptr, 0, info_2, inverseEigenVectors2,
                        matrixIncr, l * kPartialsPaddedStateCount);

                    this->template matVecDual<Partials, Partials>(
                        eigenVectors1, intermediate, 0,
                        eigenVectors2, parent, 0,
                        matrixIncr,
                        [&](int i, REALTYPE sum1, REALTYPE sum2) {
                            destPtr[i] = nonNegative(sum1 + partials1Ptr[i]) * nonNegative(sum2 + partials2Ptr[i]);
                        });

                }
            } else {
                static_assert(!sizeof(T), "calcPrePartialsPartials called with unknown type");
            }

            // end
            destPtr += kPartialsPaddedStateCount;
            partials1Ptr += kPartialsPaddedStateCount;
            partials2Ptr += kPartialsPaddedStateCount;
        }
    }

    endPreOrderCache(cache, branchEigenIndex1, branchEigenIndex2, currentPartition);
}

BEAGLE_CPU_TEMPLATE template <typename T, typename V>
void BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::calcPrePartialsStates(
            REALTYPE *destPartials,
            const REALTYPE *partials1,
            const int branchEigenIndex1,
            const int *states2,
            const int branchEigenIndex2,
            int startPattern,
            int endPattern,
            int currentPartition) {

    INIT_TRANSPOSE1(info,
        eigenValuesReal, eigenValuesImag,
        eigenVectors, inverseEigenVectors,
        branchLength, categoryRate);

    // the sibling's message and the parent's push-down from the caches (TOP below a non-root parent)
    constexpr SpectralPreOrder cacheType = std::is_same_v<T, Bottom> ? SpectralPreOrder::Bottom :
            (std::is_same_v<V, Root> ? SpectralPreOrder::TopRoot : SpectralPreOrder::Top);
    PreOrderCache cache = beginPreOrderCache(cacheType, true, branchEigenIndex1, branchEigenIndex2, currentPartition);

    const int matrixIncr = kStateCount + T_PAD;
    const int stateCountModFour = (kStateCount / 4) * 4;

#if defined(_OPENMP)
    #pragma omp parallel for num_threads(kCategoryCount)
#endif
    for (int l = 0; l < kCategoryCount; l++) {
        int v = l * kPartialsPaddedStateCount * kPatternCount + kPartialsPaddedStateCount * startPattern;

        const REALTYPE scaledBranchLength1 = static_cast<REALTYPE>(categoryRate1[l]) * branchLength1;
        const REALTYPE scaledBranchLength2 = static_cast<REALTYPE>(categoryRate2[l]) * branchLength2;

        const REALTYPE* BEAGLE_RESTRICT partials1Ptr = &partials1[v];
        REALTYPE* BEAGLE_RESTRICT destPtr = &destPartials[v];

        REALTYPE* BEAGLE_RESTRICT intermediate = gPartialTmp2.data() + currentPartition * kPartialsPaddedStateCount;
        REALTYPE* BEAGLE_RESTRICT parent = gPartialTmp1.data() + currentPartition * kPartialsPaddedStateCount;

        for (int k = startPattern; k < endPattern; k++) {

            const int state2 = states2[k];

            if constexpr (std::is_same_v<T, Bottom>) {

                // first step
                expScaledMatrixVectorMultiple2<States,None,Forward>(
                    intermediate, nullptr,
                    nullptr, state2, info_2, inverseEigenVectors2,
                    nullptr, 0, info_1, nullptr,
                    matrixIncr, l * kPartialsPaddedStateCount);

                MATRIX_VECTOR_SINGLE(parent[i] = nonNegative(sum2 + tipPartial<REALTYPE>(state2, i, kStateCount)) * partials1Ptr[i], // fused Hadamard product
                    eigenVectors2, intermediate, sum2)

                // second step
                expScaledMatrixVectorMultiple2<Partials,None,Backward>(
                    intermediate, nullptr,
                    parent, 0, info_1, inverseEigenVectors1,
                    nullptr, 0, info_2, nullptr,
                    matrixIncr, l * kPartialsPaddedStateCount);

                MATRIX_VECTOR_SINGLE(destPtr[i] = nonNegative(sum1 + parent[i]), eigenVectors1, intermediate, sum1);

            } else if constexpr (std::is_same_v<T, Top>) {

                if constexpr (std::is_same_v<V, Root>) {

                    expScaledMatrixVectorMultiple2<States,None,Forward>(
                        intermediate, nullptr,
                        nullptr, state2, info_2, inverseEigenVectors2,
                        nullptr, 0, info_1, nullptr,
                        matrixIncr, l * kPartialsPaddedStateCount);

                    MATRIX_VECTOR_SINGLE(destPtr[i] = nonNegative(sum2 + tipPartial<REALTYPE>(state2, i, kStateCount)) * partials1Ptr[i], // fused Hadamard product
                        eigenVectors2, intermediate, sum2)

                } else if (cache.messageSlot != nullptr && cache.pushDownSlot != nullptr) {

                    prePartialsTopCached<States>(destPtr, destPtr - destPartials,
                        partials1Ptr, info_1, inverseEigenVectors1, eigenVectors1,
                        nullptr, state2, info_2, inverseEigenVectors2, eigenVectors2,
                        matrixIncr, l * kPartialsPaddedStateCount, cache, currentPartition);

                } else {

                    expScaledMatrixVectorMultiple2<Partials,States,Backward>(
                        intermediate, parent,
                        partials1Ptr, 0, info_1, inverseEigenVectors1,
                        nullptr, state2, info_2, inverseEigenVectors2,
                        matrixIncr, l * kPartialsPaddedStateCount);

                    this->template matVecDual<Partials, Partials>(
                        eigenVectors1, intermediate, 0,
                        eigenVectors2, parent, 0,
                        matrixIncr,
                        [&](int i, REALTYPE sum1, REALTYPE sum2) {
                            destPtr[i] = nonNegative(sum1 + partials1Ptr[i]) * nonNegative(sum2 + tipPartial<REALTYPE>(state2, i, kStateCount));
                        });
                }

            } else {
                static_assert(!sizeof(T), "calcPrePartialsStates called with unknown type");
            }

            // end
            destPtr += kPartialsPaddedStateCount;
            partials1Ptr += kPartialsPaddedStateCount;
        }
    }

    endPreOrderCache(cache, branchEigenIndex1, branchEigenIndex2, currentPartition);
}

BEAGLE_CPU_TEMPLATE template <typename First, typename T>
void BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::calcDegree2Partials(
        REALTYPE* destPartials,
        const int* states1,
        const REALTYPE* partials1,
        const int branchEigenIndex1,
        const REALTYPE* scaleFactors,
        int startPattern,
        int endPattern,
        int currentPartition) {

    static_assert(std::is_same_v<First, States> || std::is_same_v<First, Partials>, "Unsupported child type");

    const BranchEigenInfo& info_1 = gBranchEigenInfo[branchEigenIndex1];
    const REALTYPE* eigenVectors1 = gEigenDecomposition->getEigenVectorsPtr(info_1.eigenIndex);
    const REALTYPE* inverseEigenVectors1 = gEigenDecomposition->getInverseEigenVectorsPtr(info_1.eigenIndex);

    const int matrixIncr = kStateCount + T_PAD;

#if defined(_OPENMP)
#pragma omp parallel for num_threads(kCategoryCount)
#endif
    for (int l = 0; l < kCategoryCount; l++) {
        int v = l * kPartialsPaddedStateCount * kPaddedPatternCount + kPartialsPaddedStateCount * startPattern;

        const REALTYPE* partials1Ptr = std::is_same_v<First, Partials> ? &partials1[v] : nullptr;
        REALTYPE* destPtr = &destPartials[v];

        REALTYPE* BEAGLE_RESTRICT tmp1 = gPartialTmp1.data() + currentPartition * kPartialsPaddedStateCount;

        for (int k = startPattern; k < endPattern; k++) {

            const int state1 = std::is_same_v<First, States> ? states1[k] : 0;
            auto x1 = [&](int i) {
                return std::is_same_v<First, States> ? tipPartial<REALTYPE>(state1, i, kStateCount) : partials1Ptr[i];
            };

            expScaledMatrixVectorMultiple2<First,None,Forward>(
                tmp1, nullptr,
                partials1Ptr, state1, info_1, inverseEigenVectors1,
                nullptr, 0, info_1, nullptr,
                matrixIncr, l * kPartialsPaddedStateCount);

            if constexpr (T::useScaleFactors) {
                const REALTYPE oneOverScaleFactor = REALTYPE(1.0) / scaleFactors[k];
                MATRIX_VECTOR_SINGLE(destPtr[i] = nonNegative(sum1 + x1(i)) * oneOverScaleFactor, eigenVectors1, tmp1, sum1);
            } else {
                MATRIX_VECTOR_SINGLE(destPtr[i] = nonNegative(sum1 + x1(i)), eigenVectors1, tmp1, sum1);
            }

            destPtr += kPartialsPaddedStateCount;
            if constexpr (std::is_same_v<First, Partials>) {
                partials1Ptr += kPartialsPaddedStateCount;
            }
        }
    }
}

BEAGLE_CPU_TEMPLATE
void BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::calcDegree2PrePartials(
        REALTYPE* destPartials,
        const REALTYPE* partials1,
        const int branchEigenIndex1,
        int startPattern,
        int endPattern,
        int currentPartition) {

    if (branchEigenIndex1 < 0) { // top partials below the root: nothing to propagate through
        for (int l = 0; l < kCategoryCount; l++) {
            const int v = l * kPartialsPaddedStateCount * kPaddedPatternCount + kPartialsPaddedStateCount * startPattern;
            std::copy(partials1 + v, partials1 + v + kPartialsPaddedStateCount * (endPattern - startPattern),
                      destPartials + v);
        }
        return;
    }

    const BranchEigenInfo& info_1 = gBranchEigenInfo[branchEigenIndex1];
    const REALTYPE* eigenVectors1 = gEigenDecomposition->getBackwardsEigenVectorsPtr(info_1.eigenIndex);
    const REALTYPE* inverseEigenVectors1 = gEigenDecomposition->getBackwardsInverseEigenVectorsPtr(info_1.eigenIndex);

    const int matrixIncr = kStateCount + T_PAD;

#if defined(_OPENMP)
    #pragma omp parallel for num_threads(kCategoryCount)
#endif
    for (int l = 0; l < kCategoryCount; l++) {
        int v = l * kPartialsPaddedStateCount * kPaddedPatternCount + kPartialsPaddedStateCount * startPattern;

        const REALTYPE* BEAGLE_RESTRICT partials1Ptr = &partials1[v];
        REALTYPE* BEAGLE_RESTRICT destPtr = &destPartials[v];

        REALTYPE* BEAGLE_RESTRICT intermediate = gPartialTmp2.data() + currentPartition * kPartialsPaddedStateCount;

        for (int k = startPattern; k < endPattern; k++) {

            expScaledMatrixVectorMultiple2<Partials,None,Backward>(
                intermediate, nullptr,
                partials1Ptr, 0, info_1, inverseEigenVectors1,
                nullptr, 0, info_1, nullptr,
                matrixIncr, l * kPartialsPaddedStateCount);

            MATRIX_VECTOR_SINGLE(destPtr[i] = nonNegative(sum1 + partials1Ptr[i]), eigenVectors1, intermediate, sum1);

            destPtr += kPartialsPaddedStateCount;
            partials1Ptr += kPartialsPaddedStateCount;
        }
    }
}

BEAGLE_CPU_TEMPLATE
EigenDecomposition<BEAGLE_CPU_EIGEN_GENERIC>* BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::createEigenDecomposition(
        int decompositionCount,
        int stateCount,
        int categoryCount,
        long long flags) {

    return new EigenDecompositionSpectral<BEAGLE_CPU_EIGEN_GENERIC>(
        decompositionCount, stateCount, categoryCount, flags);
}

BEAGLE_CPU_TEMPLATE
const char* BeagleCPUSpectralImpl<BEAGLE_CPU_GENERIC>::getName() {
	return getBeagleCPUSpectralName<BEAGLE_CPU_FACTORY_GENERIC>();
}

///////////////////////////////////////////////////////////////////////////////
// BeagleCPUImplFactory public methods

BEAGLE_CPU_FACTORY_TEMPLATE
BeagleImpl* BeagleCPUSpectralImplFactory<BEAGLE_CPU_FACTORY_GENERIC>::createImpl(int tipCount,
                                             int partialsBufferCount,
                                             int compactBufferCount,
                                             int stateCount,
                                             int patternCount,
                                             int eigenBufferCount,
                                             int matrixBufferCount,
                                             int categoryCount,
                                             int scaleBufferCount,
                                             int resourceNumber,
                                             int pluginResourceNumber,
                                             long long preferenceFlags,
                                             long long requirementFlags,
                                             int* errorCode) {

    BeagleImpl* impl = new BeagleCPUSpectralImpl<REALTYPE, T_PAD_DEFAULT, P_PAD_DEFAULT>();

    try {
        if (impl->createInstance(tipCount, partialsBufferCount, compactBufferCount, stateCount,
                                 patternCount, eigenBufferCount, matrixBufferCount,
                                 categoryCount,scaleBufferCount, resourceNumber,
                                 pluginResourceNumber,
                                 preferenceFlags, requirementFlags) == 0)
            return impl;
    }
    catch(...) {
        if (DEBUGGING_OUTPUT)
            std::cerr << "exception in initialize\n";
        delete impl;
        throw;
    }

    delete impl;

    return NULL;
}

BEAGLE_CPU_FACTORY_TEMPLATE
const char* BeagleCPUSpectralImplFactory<BEAGLE_CPU_FACTORY_GENERIC>::getName() {
	return getBeagleCPUSpectralName<BEAGLE_CPU_FACTORY_GENERIC>();
}

BEAGLE_CPU_FACTORY_TEMPLATE
const long long BeagleCPUSpectralImplFactory<BEAGLE_CPU_FACTORY_GENERIC>::getFlags() {
    long long flags =  BEAGLE_FLAG_COMPUTATION_SYNCH |
                  BEAGLE_FLAG_SCALING_MANUAL | BEAGLE_FLAG_SCALING_ALWAYS | BEAGLE_FLAG_SCALING_AUTO |
                  BEAGLE_FLAG_THREADING_NONE | BEAGLE_FLAG_THREADING_CPP |
                  BEAGLE_FLAG_PROCESSOR_CPU |
                  BEAGLE_FLAG_VECTOR_NONE |
                  BEAGLE_FLAG_SCALERS_LOG | BEAGLE_FLAG_SCALERS_RAW |
                  BEAGLE_FLAG_EIGEN_COMPLEX | BEAGLE_FLAG_EIGEN_REAL |
                  BEAGLE_FLAG_INVEVEC_STANDARD |
                  BEAGLE_FLAG_PREORDER_TRANSPOSE_MANUAL | BEAGLE_FLAG_PREORDER_TRANSPOSE_AUTO |
                  BEAGLE_FLAG_SPECTRAL_REPRESENTATION | BEAGLE_FLAG_SPECTRAL_CACHE |
                  BEAGLE_FLAG_FRAMEWORK_CPU;

    if (DOUBLE_PRECISION)
    	flags |= BEAGLE_FLAG_PRECISION_DOUBLE | BEAGLE_FLAG_ADJOINT_BATCHED;
    else
    	flags |= BEAGLE_FLAG_PRECISION_SINGLE;
    return flags;
}

}	// namespace cpu
}	// namespace beagle

/*

__attribute__((always_inline)) / [[clang::always_inline]]

*/

#endif // BEAGLE_CPU_SPECTRAL_IMPL_HPP
