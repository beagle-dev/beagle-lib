/*
 *  HierarchicalMethods.h
 *  BEAGLE
 *
 * Copyright 2026 Phylogenetic Likelihood Working Group
 *
 * This file is part of BEAGLE.
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 */

#ifndef HIERARCHICALMETHODS_H_
#define HIERARCHICALMETHODS_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "libhmsbeagle/CPU/HierarchicalShapes.h"

namespace beagle {
namespace cpu {

const int kHierarchicalBundleVersion = 1;
const int kHierarchicalModelVersion = 1;
const int kHierarchicalBundleVersionShift = 65536;
const size_t kHierarchicalTileBudget = 768 * 1024;
const int kHierarchicalShapeMaxStates = 8;
const int kHierarchicalShapeBandLimit = 8;

inline bool hierarchicalShapeCompiled(int stateCount) {
    return (stateCount >= 2 && stateCount <= 6) || stateCount == 8;
}
const int kHierarchicalGroupLanes = 128;
const int kHierarchicalGroupMaxLanes = 256;
const int kHierarchicalFusedDefaultMinStates = 5;
const size_t kHierarchicalTableBudget = 64 * 1024 * 1024;
const double kHierarchicalAggregateTableMin = 0.8;
const double kHierarchicalAggregateTableMinCategories = 1.6;
#if defined(__GNUC__) && !defined(__clang__)
const bool kHierarchicalFixedPair = true;
#else
const bool kHierarchicalFixedPair = false;
#endif
const int kHierarchicalAggregateMinStates = 9;
const int kHierarchicalAggregateFusedMinStates = 129;
const int kHierarchicalAggregateGroupMin = 4;
const size_t kHierarchicalTopologyCacheSize = 8;
const int kHierarchicalRaggedAlign = 8;
const int kHierarchicalLiveTopologies = 3;
const int kHierarchicalLaneStateMax = 16;
const int kHierarchicalMixedTopology = -2;

inline double hierarchicalAggregateThreshold(int stateCount, int patternCount, int categoryCount) {
    if (stateCount < kHierarchicalAggregateFusedMinStates)
        return categoryCount <= 1 ? 0.08 : (categoryCount <= 3 ? 0.15 : 0.25);
    if (patternCount <= 2)
        return 1.0;
    if (categoryCount <= 3)
        return patternCount <= 8 ? 0.50 : 0.25;
    return patternCount <= 8 ? 0.90 : (patternCount <= 1000 ? 0.55 : 0.40);
}

inline int hierarchicalAggregateLanes(int categoryCount) {
    return std::max(8, 128 / categoryCount);
}

struct HierarchicalAggregateBlock {
    int first;
    int count;
    size_t offset;
};

enum HierarchicalAggregateMode {
    kHierarchicalAggregateOff = 0,
    kHierarchicalAggregateOn = 1,
    kHierarchicalAggregateAuto = 2
};

enum HierarchicalKernel {
    kHierarchicalKernelTiled = 0,
    kHierarchicalKernelShape = 1,
    kHierarchicalKernelDense = 2,
    kHierarchicalKernelFused = 3
};

enum HierarchicalGroupOrder {
    kHierarchicalOrderCategory = 0,
    kHierarchicalOrderGroup = 1
};

enum HierarchicalSmallPlan {
    kHierarchicalSmallNone = 0,
    kHierarchicalSmallRegSingle,
    kHierarchicalSmallColSingle,
    kHierarchicalSmallRegPair,
    kHierarchicalSmallDensePair,
    kHierarchicalSmallRegCol,
    kHierarchicalSmallColReg,
    kHierarchicalSmallDenseCol,
    kHierarchicalSmallColDense,
    kHierarchicalSmallColCol
};

struct HierarchicalOps {
    std::vector<int> postOps;
    std::vector<int> preOps;
    std::vector<int> parentOf;
    int shapeId = -1;
    std::vector<int> tipOfSlot;
    std::vector<int> intOfSlot;
    std::vector<int> mrca;
    std::vector<int> mrcaParentOf;
    int topologyId = -1;
};

struct HierarchicalModel {
    bool set = false;
    HierarchicalOps ops;
    std::vector<double> lambda;
};

struct HierarchicalBuildInputs {
    std::vector<double> lambda;
    std::vector<double> piNode;
    std::vector<double> rates;
};

struct HierarchicalSupport {
    std::vector<int> ops;
    unsigned long generation = 0;
};

template <typename REALTYPE>
struct HierarchicalSlot {
    bool set = false;
    const HierarchicalOps* ops = nullptr;
    std::shared_ptr<HierarchicalOps> owned;
    std::vector<REALTYPE> values;
    unsigned long stamp = 0;
    unsigned long tableStamp = 0;
    unsigned long tableFrequencyStamp = 0;
    bool tableSet = false;
    std::vector<REALTYPE> columnTable;
    std::vector<REALTYPE> aggregateTable;
    unsigned long aggregateTableStamp = 0;
    unsigned long aggregateTableFrequencyStamp = 0;
    bool aggregateTableSet = false;
    int aggregateTableTip = -1;
    unsigned long aggregateTableGeneration = 0;
    int topologyId = -1;
    std::vector<REALTYPE> prZ0Internal;
    unsigned long prZ0Stamp = 0;
    unsigned long prZ0FrequencyStamp = 0;
    unsigned long supportGeneration = 0;
    std::shared_ptr<const HierarchicalBuildInputs> inputs;
    double edgeLength = 0.0;
};

template <typename REALTYPE>
struct HierarchicalReduced {
    int stateCount = 0;
    std::vector<int> localToFull;
    std::vector<int> repOfRow;
    std::vector<int> tipOf;
    std::vector<REALTYPE> piRed;
    HierarchicalOps ops;
    int observedCount = 0;
    int laneRoot = 0;
    std::vector<int> laneInternal;
    std::vector<int> laneLeaf;
    std::vector<int> laneAggregate;
    std::vector<int> lanePath;
    std::vector<int> lanePathStart;
    std::vector<uint16_t> laneDepth;
};

template <typename REALTYPE>
struct HierarchicalClass {
    std::vector<int> observed;
    HierarchicalReduced<REALTYPE> reduced[kHierarchicalLiveTopologies];
};

inline int hierarchicalBundleLength(int stateCount, int categoryCount) {
    const int internalCount = stateCount - 1;
    return 1 + 6 * internalCount + categoryCount * (internalCount + stateCount);
}

inline int hierarchicalBlockLength(int stateCount) {
    return (stateCount - 1) + stateCount;
}

template <typename REALTYPE>
int unpackHierarchicalBundle(const double* bundle,
                             int stateCount,
                             int categoryCount,
                             HierarchicalSlot<REALTYPE>& slot);

inline int decodeHierarchicalModel(const double* eigenVectors,
                            const double* eigenValues,
                            int stateCount,
                            HierarchicalModel& model);

inline void hierarchicalNodeFrequencies(const HierarchicalOps& ops,
                                        const double* pi,
                                        int stateCount,
                                        double* piNode);

inline void hierarchicalNodeFrequencies(const HierarchicalModel& model,
                                 const double* pi,
                                 int stateCount,
                                 double* piNode);

template <typename REALTYPE>
void hierarchicalBuildBundle(const HierarchicalModel& model,
                             const double* piNode,
                             const double* categoryRates,
                             int categoryCount,
                             double edgeLength,
                             double* prZ0Tmp,
                             bool writeInternal,
                             HierarchicalSlot<REALTYPE>& slot);

template <typename REALTYPE>
void hierarchicalBuildBundle(const HierarchicalOps& ops,
                             const double* lambda,
                             int stateCount,
                             const double* piNode,
                             const double* categoryRates,
                             int categoryCount,
                             double edgeLength,
                             double* prZ0Tmp,
                             bool writeInternal,
                             HierarchicalSlot<REALTYPE>& slot);

template <typename REALTYPE>
void hierarchicalBuildSupportBundle(const HierarchicalOps& ops,
                                    const HierarchicalSupport& support,
                                    int stateCount,
                                    const std::shared_ptr<const HierarchicalBuildInputs>& inputs,
                                    int categoryCount,
                                    double edgeLength,
                                    double* prZ0Tmp,
                                    HierarchicalSlot<REALTYPE>& slot);

template <typename REALTYPE>
void hierarchicalSupport(const HierarchicalOps& full,
                         int stateCount,
                         const std::vector<HierarchicalClass<REALTYPE>>& classes,
                         int live,
                         HierarchicalSupport& support);

template <typename REALTYPE>
void hierarchicalRecoverInternalPrZ0(const HierarchicalOps& ops,
                                     int stateCount,
                                     int categoryCount,
                                     const double* piNode,
                                     unsigned long frequencyStamp,
                                     HierarchicalSlot<REALTYPE>& slot);

inline void hierarchicalComputeMrca(HierarchicalOps& ops, int stateCount);

template <typename REALTYPE>
void hierarchicalClassify(const std::vector<int>& observedOffsets,
                          const std::vector<int>& observedValues,
                          int patternCount,
                          std::vector<HierarchicalClass<REALTYPE>>& classes,
                          std::vector<int>& classOfPattern);

template <typename REALTYPE>
void hierarchicalMergeObserved(const HierarchicalOps& full,
                               int stateCount,
                               int patternCount,
                               int groupMin,
                               std::vector<int>& offsets,
                               std::vector<int>& values);

template <typename REALTYPE>
void hierarchicalBuildReduced(const HierarchicalOps& full,
                              int stateCount,
                              const double* piNode,
                              const std::vector<int>& observed,
                              HierarchicalReduced<REALTYPE>& red);

template <typename REALTYPE>
void hierarchicalRowOfState(const HierarchicalOps& full,
                            int stateCount,
                            const HierarchicalReduced<REALTYPE>& red,
                            std::vector<int>& rowOfState);

template <typename REALTYPE>
void hierarchicalLaneProgram(int stateCount, int observedCount, HierarchicalReduced<REALTYPE>& red);

enum HierarchicalLaneTips {
    kHierarchicalLaneRows = 0,
    kHierarchicalLaneOnes = 1,
    kHierarchicalLaneIndicator = 2
};

template <int Tips, bool Multiply, int FixedCategories, typename REALTYPE>
void hierarchicalLaneSweep(const HierarchicalSlot<REALTYPE>& slot,
                           const HierarchicalReduced<REALTYPE>& red,
                           int stateCount,
                           int categoryCount,
                           int row,
                           const REALTYPE* __restrict__ childRows,
                           REALTYPE* __restrict__ dest,
                           REALTYPE* __restrict__ U);

template <bool Multiply, int FixedCategories, typename REALTYPE>
void hierarchicalLanePath(const HierarchicalSlot<REALTYPE>& slot,
                          const HierarchicalReduced<REALTYPE>& red,
                          int stateCount,
                          int categoryCount,
                          int row,
                          REALTYPE* __restrict__ dest,
                          REALTYPE* __restrict__ U);

template <bool Multiply, int FixedCategories, typename REALTYPE>
void hierarchicalLaneChild(const HierarchicalSlot<REALTYPE>& slot,
                           const HierarchicalReduced<REALTYPE>& red,
                           int stateCount,
                           int categoryCount,
                           int state,
                           int row,
                           const REALTYPE* childRows,
                           REALTYPE* dest,
                           REALTYPE* U);

template <typename REALTYPE>
int hierarchicalLaneRow(const HierarchicalReduced<REALTYPE>& red, int state);

inline void hierarchicalDetectShape(HierarchicalOps& ops, int stateCount);

template <typename REALTYPE>
void hierarchicalColumnTable(HierarchicalSlot<REALTYPE>& slot,
                             const REALTYPE* pi,
                             int stateCount,
                             int categoryCount,
                             double* sumH);

template <typename REALTYPE>
void hierarchicalTransitionMatrices(const HierarchicalSlot<REALTYPE>& slot,
                                    const REALTYPE* pi,
                                    int stateCount,
                                    int categoryCount,
                                    double* outMatrices);

enum HierarchicalOutput {
    kHierarchicalWrite = 0,
    kHierarchicalWriteScaled = 1,
    kHierarchicalMultiply = 2,
    kHierarchicalMultiplyScaled = 3
};

template <typename REALTYPE>
struct HierarchicalPartialsTip {
    const REALTYPE* __restrict__ row;
    inline REALTYPE operator[](int k) const { return row[k]; }
};

template <typename REALTYPE>
struct HierarchicalStatesTip {
    const int* __restrict__ states;
    int state;
    int stateCount;
    inline REALTYPE operator[](int k) const {
        return (states[k] == state || states[k] >= stateCount) ? REALTYPE(1) : REALTYPE(0);
    }
};

template <typename REALTYPE>
struct HierarchicalPartialsSource {
    const REALTYPE* rows;
    int stride;
    int categoryStride;
    inline HierarchicalPartialsSource category(int l) const {
        return HierarchicalPartialsSource{ rows + (size_t) l * categoryStride, stride, categoryStride };
    }
    inline HierarchicalPartialsTip<REALTYPE> tip(int x) const {
        return HierarchicalPartialsTip<REALTYPE>{ rows + (size_t) x * stride };
    }
    inline HierarchicalPartialsTip<REALTYPE> tip(int x, int k) const {
        return HierarchicalPartialsTip<REALTYPE>{ rows + (size_t) x * stride + k };
    }
};

template <typename REALTYPE>
struct HierarchicalStatesSource {
    const int* states;
    int stateCount;
    inline HierarchicalStatesSource category(int l) const {
        return *this;
    }
    inline HierarchicalStatesTip<REALTYPE> tip(int x) const {
        return HierarchicalStatesTip<REALTYPE>{ states, x, stateCount };
    }
    inline HierarchicalStatesTip<REALTYPE> tip(int x, int k) const {
        return HierarchicalStatesTip<REALTYPE>{ states + k, x, stateCount };
    }
};

template <int Mode, typename REALTYPE, typename Source>
void hierarchicalSweep(const HierarchicalSlot<REALTYPE>& slot,
                       int stateCount,
                       int category,
                       const REALTYPE* pi,
                       const Source& source,
                       REALTYPE* dest,
                       int destStride,
                       const REALTYPE* invScale,
                       REALTYPE* W,
                       REALTYPE* V,
                       int rowStride,
                       int startPattern,
                       int endPattern);

const int kHierarchicalBlockMinPatterns = 64;

struct HierarchicalRun {
    int block;
    int start;
    int end;
};

struct HierarchicalBlock {
    int kind = 0;
    int stateCount = 0;
    int agg = -1;
    int top = -1;
    int row[3] = { 0, 0, 0 };
    int zNode[3] = { 0, 0, 0 };
    int height[2] = { 0, 0 };
    int extra[2] = { 0, 0 };
    int extraCount = 0;
};

struct HierarchicalBlockTable {
    int topologyId = -1;
    int lumpKey = -1;
    bool valid = false;
    signed char blockOfMask[16];
    int blockCount = 0;
    HierarchicalBlock blocks[2];
};

inline bool hierarchicalBlockOf(const HierarchicalOps& ops, int keptBits, HierarchicalBlock& block);

inline bool hierarchicalBlockTable(const HierarchicalOps& ops, HierarchicalBlockTable& table);

inline void hierarchicalBlockRuns(const signed char* blockOfMask,
                                  const unsigned char* maskOfPattern,
                                  int start,
                                  int end,
                                  int align,
                                  int minRun,
                                  std::vector<HierarchicalRun>& out);

}
}

#include "libhmsbeagle/CPU/HierarchicalMethods.hpp"

#endif
