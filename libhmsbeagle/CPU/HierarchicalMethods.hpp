/*
 *  HierarchicalMethods.hpp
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

#ifndef HIERARCHICALMETHODS_HPP_
#define HIERARCHICALMETHODS_HPP_

#include <algorithm>
#include <cmath>
#include <string>
#include <unordered_map>
#include <vector>

#include "libhmsbeagle/beagle.h"
#include "libhmsbeagle/CPU/HierarchicalMethods.h"

namespace beagle {
namespace cpu {

inline bool hierarchicalIndex(double value, int lower, int upper, int& out) {
    if (!std::isfinite(value) || value != std::floor(value) || value < lower || value >= upper)
        return false;
    out = (int) value;
    return true;
}

inline bool hierarchicalTriples(const double* in,
                                int stateCount,
                                std::vector<int>& ops) {
    const int internalCount = stateCount - 1;
    const int nodeCount = 2 * stateCount - 1;
    ops.resize(3 * internalCount);
    for (int t = 0; t < internalCount; t++) {
        int p, l, r;
        if (!hierarchicalIndex(in[3 * t + 0], stateCount, nodeCount, p) ||
            !hierarchicalIndex(in[3 * t + 1], 0, nodeCount, l) ||
            !hierarchicalIndex(in[3 * t + 2], 0, nodeCount, r) ||
            l == r || l == p || r == p)
            return false;
        ops[3 * t + 0] = p;
        ops[3 * t + 1] = l;
        ops[3 * t + 2] = r;
    }
    return true;
}

inline bool hierarchicalCheckOrders(const std::vector<int>& postOps,
                                    const std::vector<int>& preOps,
                                    int stateCount) {
    const int internalCount = stateCount - 1;
    const int nodeCount = 2 * stateCount - 1;

    std::vector<int> parentOf(nodeCount, -1);
    std::vector<int> tripleOf(nodeCount, -1);
    std::vector<bool> done(nodeCount, false);

    for (int t = 0; t < internalCount; t++) {
        const int p = postOps[3 * t];
        if (tripleOf[p] >= 0 || parentOf[p] >= 0)
            return false;
        tripleOf[p] = t;
        for (int c = 1; c <= 2; c++) {
            const int child = postOps[3 * t + c];
            if (parentOf[child] >= 0)
                return false;
            if (child >= stateCount && tripleOf[child] < 0)
                return false;
            parentOf[child] = p;
        }
    }

    const int root = postOps[3 * (internalCount - 1)];
    for (int m = 0; m < nodeCount; m++) {
        if ((m == root) != (parentOf[m] < 0))
            return false;
    }

    if (preOps[0] != root)
        return false;
    for (int t = 0; t < internalCount; t++) {
        const int p = preOps[3 * t];
        const int u = tripleOf[p];
        if (u < 0 || done[p])
            return false;
        if (p != root && !done[parentOf[p]])
            return false;
        if (preOps[3 * t + 1] != postOps[3 * u + 1] || preOps[3 * t + 2] != postOps[3 * u + 2])
            return false;
        done[p] = true;
    }
    return true;
}

inline void hierarchicalParents(HierarchicalOps& ops, int stateCount) {
    ops.parentOf.assign(2 * stateCount - 1, -1);
    for (int t = 0; t < stateCount - 1; t++) {
        ops.parentOf[ops.postOps[3 * t + 1]] = ops.postOps[3 * t];
        ops.parentOf[ops.postOps[3 * t + 2]] = ops.postOps[3 * t];
    }
}

inline int decodeHierarchicalModel(const double* eigenVectors,
                                   const double* eigenValues,
                                   int stateCount,
                                   HierarchicalModel& model) {
    const int n = stateCount - 1;
    int header;
    if (eigenVectors == NULL || eigenValues == NULL ||
        !hierarchicalIndex(eigenValues[0], 0, 1 << 30, header) ||
        header / kHierarchicalBundleVersionShift != kHierarchicalModelVersion ||
        header % kHierarchicalBundleVersionShift != n)
        return BEAGLE_ERROR_OUT_OF_RANGE;
    HierarchicalOps ops;
    if (!hierarchicalTriples(eigenVectors, stateCount, ops.postOps))
        return BEAGLE_ERROR_OUT_OF_RANGE;
    ops.preOps.resize(3 * n);
    for (int t = 0; t < n; t++)
        for (int c = 0; c < 3; c++)
            ops.preOps[3 * t + c] = ops.postOps[3 * (n - 1 - t) + c];
    if (!hierarchicalCheckOrders(ops.postOps, ops.preOps, stateCount))
        return BEAGLE_ERROR_OUT_OF_RANGE;
    for (int m = 0; m < n; m++)
        if (!std::isfinite(eigenValues[1 + m]) || eigenValues[1 + m] < 0.0)
            return BEAGLE_ERROR_OUT_OF_RANGE;
    hierarchicalParents(ops, stateCount);
    model.ops.postOps.swap(ops.postOps);
    model.ops.preOps.swap(ops.preOps);
    model.ops.parentOf.swap(ops.parentOf);
    model.lambda.assign(eigenValues + 1, eigenValues + stateCount);
    model.set = true;
    return BEAGLE_SUCCESS;
}

inline void hierarchicalNodeFrequencies(const HierarchicalOps& ops,
                                        const double* pi,
                                        int stateCount,
                                        double* piNode) {
    const int* post = ops.postOps.data();
    for (int x = 0; x < stateCount; x++)
        piNode[x] = pi[x];
    for (int t = 0; t < stateCount - 1; t++)
        piNode[post[3 * t]] = piNode[post[3 * t + 1]] + piNode[post[3 * t + 2]];
}

inline void hierarchicalNodeFrequencies(const HierarchicalModel& model,
                                        const double* pi,
                                        int stateCount,
                                        double* piNode) {
    hierarchicalNodeFrequencies(model.ops, pi, stateCount, piNode);
}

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
                             HierarchicalSlot<REALTYPE>& slot) {
    const int S = stateCount;
    const int n = S - 1;
    const int block = hierarchicalBlockLength(S);
    const int* pre = ops.preOps.data();
    slot.values.resize((size_t) categoryCount * block);
    if (writeInternal)
        slot.prZ0Internal.resize((size_t) categoryCount * n);
    for (int l = 0; l < categoryCount; l++) {
        const double distance = edgeLength * categoryRates[l];
        REALTYPE* H = slot.values.data() + (size_t) l * block;
        REALTYPE* prZ0 = H + n;
        prZ0Tmp[pre[0]] = 1.0;
        for (int t = 0; t < n; t++) {
            const int p = pre[3 * t];
            const double x = -lambda[p - S] * distance;
            const double pass = prZ0Tmp[p] * std::exp(x);
            prZ0Tmp[pre[3 * t + 1]] = pass;
            prZ0Tmp[pre[3 * t + 2]] = pass;
            H[p - S] = (REALTYPE) (prZ0Tmp[p] * -std::expm1(x) / piNode[p]);
        }
        for (int x = 0; x < S; x++)
            prZ0[x] = (REALTYPE) prZ0Tmp[x];
        if (writeInternal) {
            REALTYPE* internal = slot.prZ0Internal.data() + (size_t) l * n;
            for (int m = 0; m < n; m++)
                internal[m] = (REALTYPE) prZ0Tmp[S + m];
        }
    }
    slot.ops = &ops;
    slot.owned.reset();
    slot.topologyId = ops.topologyId;
    slot.set = true;
    slot.stamp++;
    slot.supportGeneration = 0;
    slot.inputs.reset();
    if (writeInternal)
        slot.prZ0Stamp = slot.stamp;
}

template <typename REALTYPE>
void hierarchicalBuildBundle(const HierarchicalModel& model,
                             const double* piNode,
                             const double* categoryRates,
                             int categoryCount,
                             double edgeLength,
                             double* prZ0Tmp,
                             bool writeInternal,
                             HierarchicalSlot<REALTYPE>& slot) {
    hierarchicalBuildBundle(model.ops, model.lambda.data(), (int) model.lambda.size() + 1, piNode, categoryRates,
                            categoryCount, edgeLength, prZ0Tmp, writeInternal, slot);
}

template <typename REALTYPE>
void hierarchicalBuildSupportBundle(const HierarchicalOps& ops,
                                    const HierarchicalSupport& support,
                                    int stateCount,
                                    const std::shared_ptr<const HierarchicalBuildInputs>& inputs,
                                    int categoryCount,
                                    double edgeLength,
                                    double* prZ0Tmp,
                                    HierarchicalSlot<REALTYPE>& slot) {
    const int S = stateCount;
    const int n = S - 1;
    const int block = hierarchicalBlockLength(S);
    const int count = (int) support.ops.size() / 3;
    const int* sup = support.ops.data();
    const double* lambda = inputs->lambda.data();
    const double* piNode = inputs->piNode.data();
    slot.values.resize((size_t) categoryCount * block);
    slot.prZ0Internal.resize((size_t) categoryCount * n);
    for (int l = 0; l < categoryCount && count > 0; l++) {
        const double distance = edgeLength * inputs->rates[l];
        REALTYPE* H = slot.values.data() + (size_t) l * block;
        REALTYPE* prZ0 = H + n;
        REALTYPE* internal = slot.prZ0Internal.data() + (size_t) l * n;
        prZ0Tmp[sup[0]] = 1.0;
        internal[sup[0] - S] = (REALTYPE) 1.0;
        for (int t = 0; t < count; t++) {
            const int p = sup[3 * t];
            const double x = -lambda[p - S] * distance;
            const double pass = prZ0Tmp[p] * std::exp(x);
            H[p - S] = (REALTYPE) (prZ0Tmp[p] * -std::expm1(x) / piNode[p]);
            for (int c = 1; c <= 2; c++) {
                const int child = sup[3 * t + c];
                if (child < 0)
                    continue;
                prZ0Tmp[child] = pass;
                if (child < S)
                    prZ0[child] = (REALTYPE) pass;
                else
                    internal[child - S] = (REALTYPE) pass;
            }
        }
    }
    slot.ops = &ops;
    slot.owned.reset();
    slot.topologyId = ops.topologyId;
    slot.set = true;
    slot.stamp++;
    slot.prZ0Stamp = slot.stamp;
    slot.supportGeneration = support.generation;
    slot.inputs = inputs;
    slot.edgeLength = edgeLength;
}

template <typename REALTYPE>
void hierarchicalSupport(const HierarchicalOps& full,
                         int stateCount,
                         const std::vector<HierarchicalClass<REALTYPE>>& classes,
                         int live,
                         HierarchicalSupport& support) {
    const int S = stateCount;
    std::vector<char> kept(2 * S - 1, 0), marked(2 * S - 1, 0);
    for (const auto& c : classes) {
        const HierarchicalReduced<REALTYPE>& red = c.reduced[live];
        for (int i = 0; i < 2 * red.stateCount - 1; i++)
            kept[red.localToFull[i]] = 1;
        for (int i = red.stateCount; i < 2 * red.stateCount - 1; i++)
            marked[red.localToFull[i]] = 1;
    }
    support.ops.clear();
    for (int t = 0; t < S - 1; t++) {
        const int p = full.preOps[3 * t];
        if (!marked[p])
            continue;
        const int a = full.preOps[3 * t + 1], b = full.preOps[3 * t + 2];
        support.ops.push_back(p);
        support.ops.push_back(kept[a] ? a : -1);
        support.ops.push_back(kept[b] ? b : -1);
    }
}

template <typename REALTYPE>
void hierarchicalRecoverInternalPrZ0(const HierarchicalOps& ops,
                                     int stateCount,
                                     int categoryCount,
                                     const double* piNode,
                                     unsigned long frequencyStamp,
                                     HierarchicalSlot<REALTYPE>& slot) {
    const int S = stateCount, n = S - 1, block = hierarchicalBlockLength(S);
    const int* post = ops.postOps.data();
    std::vector<double> z(2 * S - 1);
    slot.prZ0Internal.resize((size_t) categoryCount * n);
    for (int l = 0; l < categoryCount; l++) {
        const REALTYPE* H = slot.values.data() + (size_t) l * block;
        for (int x = 0; x < S; x++)
            z[x] = (double) H[n + x];
        for (int t = 0; t < n; t++) {
            const int p = post[3 * t], a = post[3 * t + 1];
            z[p] = piNode[p] * (double) H[p - S] + z[a];
            slot.prZ0Internal[(size_t) l * n + p - S] = (REALTYPE) z[p];
        }
    }
    slot.prZ0Stamp = slot.stamp;
    slot.prZ0FrequencyStamp = frequencyStamp;
}

template <typename REALTYPE>
int unpackHierarchicalBundle(const double* bundle,
                             int stateCount,
                             int categoryCount,
                             HierarchicalSlot<REALTYPE>& slot) {
    const int internalCount = stateCount - 1;
    const int blockLength = hierarchicalBlockLength(stateCount);

    int header;
    if (!hierarchicalIndex(bundle[0], 0, 1 << 30, header) ||
        header / kHierarchicalBundleVersionShift != kHierarchicalBundleVersion ||
        header % kHierarchicalBundleVersionShift != internalCount)
        return BEAGLE_ERROR_OUT_OF_RANGE;

    std::shared_ptr<HierarchicalOps> ops = std::make_shared<HierarchicalOps>();
    if (!hierarchicalTriples(bundle + 1, stateCount, ops->postOps) ||
        !hierarchicalTriples(bundle + 1 + 3 * internalCount, stateCount, ops->preOps) ||
        !hierarchicalCheckOrders(ops->postOps, ops->preOps, stateCount))
        return BEAGLE_ERROR_OUT_OF_RANGE;

    const double* blocks = bundle + 1 + 6 * internalCount;
    for (int l = 0; l < categoryCount; l++) {
        const double* block = blocks + l * blockLength;
        for (int m = 0; m < internalCount; m++) {
            if (!std::isfinite(block[m]) || block[m] < 0.0)
                return BEAGLE_ERROR_OUT_OF_RANGE;
        }
        for (int x = 0; x < stateCount; x++) {
            const double prZ0 = block[internalCount + x];
            if (!std::isfinite(prZ0) || prZ0 < 0.0 || prZ0 > 1.0)
                return BEAGLE_ERROR_OUT_OF_RANGE;
        }
    }

    hierarchicalParents(*ops, stateCount);
    slot.owned = ops;
    slot.ops = slot.owned.get();
    slot.supportGeneration = 0;
    slot.inputs.reset();
    slot.values.resize(categoryCount * blockLength);
    for (int i = 0; i < categoryCount * blockLength; i++)
        slot.values[i] = (REALTYPE) blocks[i];
    slot.set = true;
    slot.stamp++;
    return BEAGLE_SUCCESS;
}

struct HierarchicalObservedHash {
    size_t operator()(const std::vector<int>& v) const {
        size_t h = v.size();
        for (int x : v)
            h = h * 1000003u ^ (size_t) x;
        return h;
    }
};

template <typename REALTYPE>
void hierarchicalClassify(const std::vector<int>& observedOffsets,
                          const std::vector<int>& observedValues,
                          int patternCount,
                          std::vector<HierarchicalClass<REALTYPE>>& classes,
                          std::vector<int>& classOfPattern) {
    std::unordered_map<std::vector<int>, int, HierarchicalObservedHash> index;
    classes.clear();
    classOfPattern.assign(patternCount, -1);
    std::vector<int> key;
    for (int k = 0; k < patternCount; k++) {
        key.assign(observedValues.begin() + observedOffsets[k], observedValues.begin() + observedOffsets[k + 1]);
        auto found = index.find(key);
        if (found == index.end()) {
            found = index.emplace(key, (int) classes.size()).first;
            classes.emplace_back();
            classes.back().observed = key;
        }
        classOfPattern[k] = found->second;
    }
}

template <typename REALTYPE>
void hierarchicalBuildReduced(const HierarchicalOps& full,
                              int stateCount,
                              const double* piNode,
                              const std::vector<int>& observed,
                              HierarchicalReduced<REALTYPE>& red) {
    const int S = stateCount, N = S - 1;
    std::vector<int> left(2 * S - 1, -1);
    for (int t = 0; t < N; t++)
        left[full.postOps[3 * t]] = full.postOps[3 * t + 1];
    std::vector<char> marked(2 * S - 1, 0), isObserved(S, 0);
    for (int x : observed) {
        isObserved[x] = 1;
        for (int m = full.parentOf[x]; m >= 0 && !marked[m]; m = full.parentOf[m])
            marked[m] = 1;
    }
    std::vector<int> tips(observed), internal;
    for (int t = 0; t < N; t++) {
        const int m = full.postOps[3 * t];
        if (!marked[m])
            continue;
        internal.push_back(m);
        for (int ci = 1; ci <= 2; ci++) {
            const int ch = full.postOps[3 * t + ci];
            if ((ch >= S && marked[ch]) || (ch < S && isObserved[ch]))
                continue;
            tips.push_back(ch);
        }
    }
    if (internal.empty())
        tips.assign(1, full.postOps[3 * (N - 1)]);
    const int Sc = (int) tips.size();
    red.stateCount = Sc;
    red.localToFull = tips;
    red.localToFull.insert(red.localToFull.end(), internal.begin(), internal.end());
    std::vector<int> local(2 * S - 1, -1);
    for (int i = 0; i < 2 * Sc - 1; i++)
        local[red.localToFull[i]] = i;
    red.ops = HierarchicalOps();
    red.ops.postOps.resize(3 * (Sc - 1));
    red.ops.preOps.resize(3 * (Sc - 1));
    int t2 = 0;
    for (int t = 0; t < N; t++) {
        if (!marked[full.postOps[3 * t]])
            continue;
        for (int c = 0; c < 3; c++)
            red.ops.postOps[3 * t2 + c] = local[full.postOps[3 * t + c]];
        t2++;
    }
    for (int t = 0; t < Sc - 1; t++)
        for (int c = 0; c < 3; c++)
            red.ops.preOps[3 * t + c] = red.ops.postOps[3 * (Sc - 2 - t) + c];
    hierarchicalParents(red.ops, Sc);
    red.ops.topologyId = full.topologyId;
    red.piRed.resize(Sc);
    red.tipOf.resize(Sc);
    red.repOfRow.resize(Sc);
    for (int x = 0; x < Sc; x++) {
        int c = tips[x];
        red.piRed[x] = (REALTYPE) piNode[c];
        red.tipOf[x] = c < S ? c : -1;
        while (c >= S)
            c = left[c];
        red.repOfRow[x] = c;
    }
    hierarchicalLaneProgram(S, (int) observed.size(), red);
}

template <typename REALTYPE>
void hierarchicalLaneProgram(int stateCount, int observedCount, HierarchicalReduced<REALTYPE>& red) {
    const int S = stateCount, Sc = red.stateCount, n = Sc - 1, nFull = S - 1;
    red.observedCount = observedCount;
    red.laneInternal.clear();
    red.laneLeaf.clear();
    red.laneAggregate.clear();
    red.lanePath.clear();
    red.lanePathStart.clear();
    red.laneDepth.clear();
    if (n < 1)
        return;
    const int* pre = red.ops.preOps.data();
    const int* l2f = red.localToFull.data();
    const std::vector<int>& parentOf = red.ops.parentOf;
    red.laneRoot = pre[0];
    for (int t = 0; t < n; t++) {
        const int p = pre[3 * t];
        for (int ci = 1; ci <= 2; ci++) {
            const int c = pre[3 * t + ci];
            const int f = l2f[c];
            std::vector<int>& list = c >= Sc ? red.laneInternal : (f < S ? red.laneLeaf : red.laneAggregate);
            list.push_back(c);
            list.push_back(p);
            list.push_back(c >= Sc ? f - S : (f < S ? nFull + f : f - S));
        }
    }
    if (observedCount < 1 || observedCount > kHierarchicalLaneStateMax || Sc > 65535)
        return;
    red.lanePathStart.assign(1, 0);
    red.laneDepth.resize((size_t) observedCount * Sc);
    std::vector<int> chain, pos(2 * Sc - 1, -1), at(2 * Sc - 1, 0);
    for (int o = 0; o < observedCount; o++) {
        chain.clear();
        for (int m = parentOf[o]; m >= 0; m = parentOf[m])
            chain.push_back(m);
        const int d = (int) chain.size();
        for (int j = 0; j < d; j++) {
            const int m = chain[d - 1 - j];
            pos[m] = j;
            red.lanePath.push_back(l2f[m] - S);
        }
        red.lanePathStart.push_back((int) red.lanePath.size());
        at[pre[0]] = 0;
        for (int t = 0; t < n; t++) {
            const int p = pre[3 * t];
            for (int ci = 1; ci <= 2; ci++) {
                const int c = pre[3 * t + ci];
                if (c >= Sc)
                    at[c] = pos[c] >= 0 ? pos[c] : at[p];
                else
                    red.laneDepth[(size_t) o * Sc + c] = (uint16_t) at[p];
            }
        }
        for (int m : chain)
            pos[m] = -1;
    }
}

template <typename REALTYPE>
void hierarchicalRowOfState(const HierarchicalOps& full,
                            int stateCount,
                            const HierarchicalReduced<REALTYPE>& red,
                            std::vector<int>& rowOfState) {
    const int S = stateCount;
    std::vector<int> left(2 * S - 1, -1), right(2 * S - 1, -1);
    for (int t = 0; t < S - 1; t++) {
        left[full.postOps[3 * t]] = full.postOps[3 * t + 1];
        right[full.postOps[3 * t]] = full.postOps[3 * t + 2];
    }
    rowOfState.assign(S, -1);
    std::vector<int> stack;
    for (int x = 0; x < red.stateCount; x++) {
        stack.assign(1, red.localToFull[x]);
        while (!stack.empty()) {
            const int m = stack.back();
            stack.pop_back();
            if (m < S) {
                rowOfState[m] = x;
            } else {
                stack.push_back(left[m]);
                stack.push_back(right[m]);
            }
        }
    }
}

template <typename REALTYPE>
int hierarchicalLaneRow(const HierarchicalReduced<REALTYPE>& red, int state) {
    const int* tipOf = red.tipOf.data();
    int lo = 0, hi = red.observedCount;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (tipOf[mid] < state)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo < red.observedCount && tipOf[lo] == state ? lo : -1;
}

template <int Tips, bool Multiply, int FixedCategories, typename REALTYPE>
void hierarchicalLaneSweep(const HierarchicalSlot<REALTYPE>& slot,
                           const HierarchicalReduced<REALTYPE>& red,
                           int stateCount,
                           int categoryCount,
                           int row,
                           const REALTYPE* __restrict__ childRows,
                           REALTYPE* __restrict__ dest,
                           REALTYPE* __restrict__ U) {
    const int C = FixedCategories > 0 ? FixedCategories : categoryCount;
    const int S = stateCount, Sc = red.stateCount, n = Sc - 1, nFull = S - 1;
    const size_t fullBlock = (size_t) hierarchicalBlockLength(S);
    const REALTYPE* __restrict__ H0 = slot.values.data();
    const REALTYPE* __restrict__ zInt0 = slot.prZ0Internal.data();
    const REALTYPE* __restrict__ pi = red.piRed.data();
    auto tip = [&](int x, int l) -> REALTYPE {
        if (Tips == kHierarchicalLaneRows)
            return childRows[(size_t) x * C + l];
        if (Tips == kHierarchicalLaneOnes)
            return REALTYPE(1);
        return x == row ? REALTYPE(1) : REALTYPE(0);
    };
    for (int x = 0; x < Sc; x++)
        for (int l = 0; l < C; l++)
            U[(size_t) x * C + l] = pi[x] * tip(x, l);
    const int* __restrict__ post = red.ops.postOps.data();
    for (int t = 0; t < n; t++) {
        REALTYPE* u = U + (size_t) post[3 * t] * C;
        const REALTYPE* a = U + (size_t) post[3 * t + 1] * C;
        const REALTYPE* b = U + (size_t) post[3 * t + 2] * C;
        for (int l = 0; l < C; l++)
            u[l] = a[l] + b[l];
    }
    {
        const int r = red.laneRoot;
        const int fr = red.localToFull[r] - S;
        REALTYPE* u = U + (size_t) r * C;
        for (int l = 0; l < C; l++)
            u[l] = H0[l * fullBlock + fr] * u[l];
    }
    const int* __restrict__ q = red.laneInternal.data();
    const int ni = (int) red.laneInternal.size();
    for (int j = 0; j < ni; j += 3) {
        REALTYPE* u = U + (size_t) q[j] * C;
        const REALTYPE* v = U + (size_t) q[j + 1] * C;
        const int f = q[j + 2];
        for (int l = 0; l < C; l++)
            u[l] = v[l] + H0[l * fullBlock + f] * u[l];
    }
    q = red.laneLeaf.data();
    const int nl = (int) red.laneLeaf.size();
    for (int j = 0; j < nl; j += 3) {
        const int x = q[j];
        REALTYPE* out = dest + (size_t) x * C;
        const REALTYPE* v = U + (size_t) q[j + 1] * C;
        const int f = q[j + 2];
        for (int l = 0; l < C; l++) {
            const REALTYPE val = v[l] + H0[l * fullBlock + f] * tip(x, l);
            out[l] = Multiply ? out[l] * val : val;
        }
    }
    q = red.laneAggregate.data();
    const int na = (int) red.laneAggregate.size();
    for (int j = 0; j < na; j += 3) {
        const int x = q[j];
        REALTYPE* out = dest + (size_t) x * C;
        const REALTYPE* v = U + (size_t) q[j + 1] * C;
        const int f = q[j + 2];
        for (int l = 0; l < C; l++) {
            const REALTYPE val = v[l] + zInt0[(size_t) l * nFull + f] * tip(x, l);
            out[l] = Multiply ? out[l] * val : val;
        }
    }
}

template <bool Multiply, int FixedCategories, typename REALTYPE>
void hierarchicalLanePath(const HierarchicalSlot<REALTYPE>& slot,
                          const HierarchicalReduced<REALTYPE>& red,
                          int stateCount,
                          int categoryCount,
                          int row,
                          REALTYPE* __restrict__ dest,
                          REALTYPE* __restrict__ U) {
    const int C = FixedCategories > 0 ? FixedCategories : categoryCount;
    const int S = stateCount, Sc = red.stateCount, nFull = S - 1;
    const size_t fullBlock = (size_t) hierarchicalBlockLength(S);
    const REALTYPE* __restrict__ H0 = slot.values.data();
    const int* __restrict__ path = red.lanePath.data() + red.lanePathStart[row];
    const int d = red.lanePathStart[row + 1] - red.lanePathStart[row];
    const uint16_t* __restrict__ depth = red.laneDepth.data() + (size_t) row * Sc;
    const REALTYPE pi = red.piRed[row];
    for (int l = 0; l < C; l++)
        U[l] = H0[l * fullBlock + path[0]] * pi;
    for (int j = 1; j < d; j++)
        for (int l = 0; l < C; l++)
            U[(size_t) j * C + l] = U[(size_t) (j - 1) * C + l] + H0[l * fullBlock + path[j]] * pi;
    for (int y = 0; y < Sc; y++) {
        if (y == row)
            continue;
        const REALTYPE* v = U + (size_t) depth[y] * C;
        REALTYPE* out = dest + (size_t) y * C;
        for (int l = 0; l < C; l++)
            out[l] = Multiply ? out[l] * v[l] : v[l];
    }
    const int f = nFull + red.localToFull[row];
    const REALTYPE* v = U + (size_t) depth[row] * C;
    REALTYPE* out = dest + (size_t) row * C;
    for (int l = 0; l < C; l++) {
        const REALTYPE val = v[l] + H0[l * fullBlock + f];
        out[l] = Multiply ? out[l] * val : val;
    }
}

template <bool Multiply, int FixedCategories, typename REALTYPE>
void hierarchicalLaneChild(const HierarchicalSlot<REALTYPE>& slot,
                           const HierarchicalReduced<REALTYPE>& red,
                           int stateCount,
                           int categoryCount,
                           int state,
                           int row,
                           const REALTYPE* childRows,
                           REALTYPE* dest,
                           REALTYPE* U) {
    if (childRows != NULL) {
        hierarchicalLaneSweep<kHierarchicalLaneRows, Multiply, FixedCategories>(slot, red, stateCount, categoryCount,
                                                                                 -1, childRows, dest, U);
        return;
    }
    if (state >= stateCount) {
        hierarchicalLaneSweep<kHierarchicalLaneOnes, Multiply, FixedCategories>(slot, red, stateCount, categoryCount,
                                                                                 -1, (const REALTYPE*) NULL, dest, U);
        return;
    }
    if (row >= 0 && !red.laneDepth.empty())
        hierarchicalLanePath<Multiply, FixedCategories>(slot, red, stateCount, categoryCount, row, dest, U);
    else
        hierarchicalLaneSweep<kHierarchicalLaneIndicator, Multiply, FixedCategories>(slot, red, stateCount,
                                                                                      categoryCount, row, (const REALTYPE*) NULL, dest, U);
}

template <typename REALTYPE>
static inline void hierarchicalBlockScaleRow(REALTYPE* __restrict__ out, REALTYPE a, const REALTYPE* __restrict__ x,
                                             int n) {
    for (int p = 0; p < n; p++)
        out[p] = a * x[p];
}

template <typename REALTYPE>
static inline void hierarchicalBlockAddRow(REALTYPE* __restrict__ out, const REALTYPE* __restrict__ x,
                                           const REALTYPE* __restrict__ y, int n) {
    for (int p = 0; p < n; p++)
        out[p] = x[p] + y[p];
}

template <typename REALTYPE>
static inline void hierarchicalBlockMulRow(REALTYPE* __restrict__ io, REALTYPE a, int n) {
    for (int p = 0; p < n; p++)
        io[p] *= a;
}

template <typename REALTYPE>
static inline void hierarchicalBlockFmaRow(REALTYPE* __restrict__ io, REALTYPE a, const REALTYPE* __restrict__ v,
                                           int n) {
    for (int p = 0; p < n; p++)
        io[p] = v[p] + a * io[p];
}

template <bool Multiply, typename REALTYPE>
static inline void hierarchicalBlockOutRow(REALTYPE* __restrict__ out, REALTYPE a, const REALTYPE* __restrict__ in,
                                           const REALTYPE* __restrict__ v, int n) {
    for (int p = 0; p < n; p++) {
        const REALTYPE val = v[p] + a * in[p];
        out[p] = Multiply ? out[p] * val : val;
    }
}

template <bool Multiply, int FixedCategories, typename REALTYPE>
void hierarchicalBlockLaneSweep(const HierarchicalSlot<REALTYPE>& slot,
                                const HierarchicalReduced<REALTYPE>& red,
                                int stateCount,
                                int categoryCount,
                                int n,
                                const REALTYPE* __restrict__ in,
                                REALTYPE* __restrict__ out,
                                REALTYPE* __restrict__ U) {
    const int C = FixedCategories > 0 ? FixedCategories : categoryCount;
    const int S = stateCount, Sc = red.stateCount, nInt = Sc - 1, nFull = S - 1;
    const size_t fullBlock = (size_t) hierarchicalBlockLength(S);
    const REALTYPE* H0 = slot.values.data();
    const REALTYPE* zInt0 = slot.prZ0Internal.data();
    const REALTYPE* pi = red.piRed.data();
    const size_t stride = (size_t) n;
    for (int x = 0; x < Sc; x++)
        for (int l = 0; l < C; l++)
            hierarchicalBlockScaleRow(U + ((size_t) x * C + l) * stride, pi[x], in + ((size_t) x * C + l) * stride, n);
    const int* post = red.ops.postOps.data();
    for (int t = 0; t < nInt; t++)
        for (int l = 0; l < C; l++)
            hierarchicalBlockAddRow(U + ((size_t) post[3 * t] * C + l) * stride,
                                    U + ((size_t) post[3 * t + 1] * C + l) * stride,
                                    U + ((size_t) post[3 * t + 2] * C + l) * stride, n);
    {
        const int r = red.laneRoot;
        const int fr = red.localToFull[r] - S;
        for (int l = 0; l < C; l++)
            hierarchicalBlockMulRow(U + ((size_t) r * C + l) * stride, H0[l * fullBlock + fr], n);
    }
    const int* q = red.laneInternal.data();
    const int ni = (int) red.laneInternal.size();
    for (int j = 0; j < ni; j += 3)
        for (int l = 0; l < C; l++)
            hierarchicalBlockFmaRow(U + ((size_t) q[j] * C + l) * stride, H0[l * fullBlock + q[j + 2]],
                                    U + ((size_t) q[j + 1] * C + l) * stride, n);
    q = red.laneLeaf.data();
    const int nl = (int) red.laneLeaf.size();
    for (int j = 0; j < nl; j += 3)
        for (int l = 0; l < C; l++) {
            const size_t xo = ((size_t) q[j] * C + l) * stride;
            hierarchicalBlockOutRow<Multiply>(out + xo, H0[l * fullBlock + q[j + 2]], in + xo,
                                              U + ((size_t) q[j + 1] * C + l) * stride, n);
        }
    q = red.laneAggregate.data();
    const int na = (int) red.laneAggregate.size();
    for (int j = 0; j < na; j += 3)
        for (int l = 0; l < C; l++) {
            const size_t xo = ((size_t) q[j] * C + l) * stride;
            hierarchicalBlockOutRow<Multiply>(out + xo, zInt0[(size_t) l * nFull + q[j + 2]], in + xo,
                                              U + ((size_t) q[j + 1] * C + l) * stride, n);
        }
}

inline void hierarchicalCloseObserved(const HierarchicalOps& full,
                                      int stateCount,
                                      int patternCount,
                                      std::vector<int>& offsets,
                                      std::vector<int>& values) {
    const int S = stateCount, N = S - 1;
    std::vector<int> outOffsets(patternCount + 1, 0), outValues;
    std::vector<char> marked(2 * S - 1, 0), keep(S, 0);
    for (int k = 0; k < patternCount; k++) {
        for (int i = offsets[k]; i < offsets[k + 1]; i++)
            for (int m = full.parentOf[values[i]]; m >= 0 && !marked[m]; m = full.parentOf[m])
                marked[m] = 1;
        for (int i = offsets[k]; i < offsets[k + 1]; i++)
            keep[values[i]] = 1;
        for (int t = 0; t < N; t++) {
            if (!marked[full.postOps[3 * t]])
                continue;
            for (int ci = 1; ci <= 2; ci++)
                if (full.postOps[3 * t + ci] < S)
                    keep[full.postOps[3 * t + ci]] = 1;
        }
        for (int x = 0; x < S; x++)
            if (keep[x]) {
                outValues.push_back(x);
                keep[x] = 0;
            }
        std::fill(marked.begin(), marked.end(), 0);
        outOffsets[k + 1] = (int) outValues.size();
    }
    offsets.swap(outOffsets);
    values.swap(outValues);
}

template <typename REALTYPE>
void hierarchicalMergeObserved(const HierarchicalOps& full,
                               int stateCount,
                               int patternCount,
                               int groupMin,
                               std::vector<int>& offsets,
                               std::vector<int>& values) {
    std::vector<int> closedOffsets(offsets), closedValues(values), classOf;
    hierarchicalCloseObserved(full, stateCount, patternCount, closedOffsets, closedValues);
    std::vector<HierarchicalClass<REALTYPE>> closed;
    hierarchicalClassify(closedOffsets, closedValues, patternCount, closed, classOf);
    std::vector<int> count(closed.size(), 0);
    for (int k = 0; k < patternCount; k++)
        count[classOf[k]]++;
    std::vector<int> outOffsets(1, 0), outValues;
    for (int k = 0; k < patternCount; k++) {
        const bool merge = count[classOf[k]] >= groupMin;
        const std::vector<int>& from = merge ? closedOffsets : offsets;
        const std::vector<int>& list = merge ? closedValues : values;
        outValues.insert(outValues.end(), list.begin() + from[k], list.begin() + from[k + 1]);
        outOffsets.push_back((int) outValues.size());
    }
    offsets.swap(outOffsets);
    values.swap(outValues);
}

template <typename REALTYPE>
void hierarchicalTransitionMatrices(const HierarchicalSlot<REALTYPE>& slot,
                                    const REALTYPE* pi,
                                    int stateCount,
                                    int categoryCount,
                                    double* outMatrices) {
    const int internalCount = stateCount - 1;
    const int nodeCount = 2 * stateCount - 1;
    const int blockLength = hierarchicalBlockLength(stateCount);

    const int* pre = slot.ops->preOps.data();
    const std::vector<int>& parentOf = slot.ops->parentOf;
    std::vector<int> depth(nodeCount, 0);
    for (int t = 0; t < internalCount; t++) {
        const int p = pre[3 * t];
        depth[pre[3 * t + 1]] = depth[p] + 1;
        depth[pre[3 * t + 2]] = depth[p] + 1;
    }

    std::vector<int> mrca(stateCount * stateCount);
    for (int x = 0; x < stateCount; x++) {
        for (int y = 0; y < stateCount; y++) {
            int a = x, b = y;
            if (a == b) {
                mrca[x * stateCount + y] = a;
                continue;
            }
            while (depth[a] > depth[b]) a = parentOf[a];
            while (depth[b] > depth[a]) b = parentOf[b];
            while (a != b) {
                a = parentOf[a];
                b = parentOf[b];
            }
            mrca[x * stateCount + y] = a;
        }
    }

    const int root = pre[0];
    std::vector<double> sumH(nodeCount, 0.0);
    for (int l = 0; l < categoryCount; l++) {
        const REALTYPE* H = slot.values.data() + l * blockLength;
        const REALTYPE* prZ0 = H + internalCount;

        sumH[root] = (double) H[root - stateCount];
        for (int t = 0; t < internalCount; t++) {
            const int p = pre[3 * t];
            for (int c = 1; c <= 2; c++) {
                const int child = pre[3 * t + c];
                if (child >= stateCount)
                    sumH[child] = (double) H[child - stateCount] + sumH[p];
            }
        }

        double* out = outMatrices + l * stateCount * stateCount;
        for (int x = 0; x < stateCount; x++) {
            for (int y = 0; y < stateCount; y++) {
                if (x == y)
                    out[x * stateCount + y] = (double) prZ0[x] + (double) pi[x] * sumH[parentOf[x]];
                else
                    out[x * stateCount + y] = (double) pi[y] * sumH[mrca[x * stateCount + y]];
            }
        }
    }
}

inline std::string hierarchicalCanonNode(const std::vector<int>& left,
                                         const std::vector<int>& right,
                                         int stateCount,
                                         int m,
                                         std::vector<int>& tipOrder,
                                         std::vector<int>& intOrder,
                                         int& minTip) {
    if (m < stateCount) {
        tipOrder.push_back(m);
        minTip = m;
        return "L";
    }
    std::vector<int> tipA, tipB, intA, intB;
    int minA, minB;
    std::string ca = hierarchicalCanonNode(left, right, stateCount, left[m], tipA, intA, minA);
    std::string cb = hierarchicalCanonNode(left, right, stateCount, right[m], tipB, intB, minB);
    if (cb < ca || (ca == cb && minB < minA)) {
        ca.swap(cb);
        tipA.swap(tipB);
        intA.swap(intB);
        std::swap(minA, minB);
    }
    tipOrder.insert(tipOrder.end(), tipA.begin(), tipA.end());
    tipOrder.insert(tipOrder.end(), tipB.begin(), tipB.end());
    intOrder.insert(intOrder.end(), intA.begin(), intA.end());
    intOrder.insert(intOrder.end(), intB.begin(), intB.end());
    intOrder.push_back(m);
    minTip = minA;
    return "(" + ca + cb + ")";
}

inline void hierarchicalComputeMrca(HierarchicalOps& ops, int stateCount) {
    const int S = stateCount;
    if (ops.mrca.size() == (size_t) S * S && ops.mrcaParentOf == ops.parentOf)
        return;
    ops.mrca.resize((size_t) S * S);
    std::vector<std::vector<int> > leaves(2 * S - 1);
    for (int x = 0; x < S; x++) {
        leaves[x].push_back(x);
        ops.mrca[(size_t) x * S + x] = x;
    }
    for (int t = 0; t < S - 1; t++) {
        const int p = ops.postOps[3 * t];
        std::vector<int>& left = leaves[ops.postOps[3 * t + 1]];
        std::vector<int>& right = leaves[ops.postOps[3 * t + 2]];
        for (int x : left)
            for (int y : right)
                ops.mrca[(size_t) x * S + y] = ops.mrca[(size_t) y * S + x] = p;
        if (left.size() < right.size())
            left.swap(right);
        left.insert(left.end(), right.begin(), right.end());
        leaves[p].swap(left);
    }
    ops.mrcaParentOf = ops.parentOf;
}

inline void hierarchicalDetectShape(HierarchicalOps& ops, int stateCount) {
    const int S = stateCount;
    const int n = S - 1;
    const int nodeCount = 2 * S - 1;
    std::vector<int> left(nodeCount, -1), right(nodeCount, -1);
    for (int t = 0; t < n; t++) {
        left[ops.postOps[3 * t]] = ops.postOps[3 * t + 1];
        right[ops.postOps[3 * t]] = ops.postOps[3 * t + 2];
    }
    hierarchicalComputeMrca(ops, S);
    ops.tipOfSlot.clear();
    ops.intOfSlot.clear();
    int minTip;
    const std::string code = hierarchicalCanonNode(left, right, S, ops.postOps[3 * (n - 1)],
                                                   ops.tipOfSlot, ops.intOfSlot, minTip);
    ops.shapeId = hierarchicalShapeId(S, code.c_str());
}

template <typename REALTYPE>
void hierarchicalColumnTable(HierarchicalSlot<REALTYPE>& slot,
                             const REALTYPE* pi,
                             int stateCount,
                             int categoryCount,
                             double* sumH) {
    const int S = stateCount;
    const int n = S - 1;
    const int blockLength = hierarchicalBlockLength(S);
    const int width = S + 1;
    const int* pre = slot.ops->preOps.data();
    const int* parentOf = slot.ops->parentOf.data();
    const int* mrca = slot.ops->mrca.data();
    const int root = pre[0];
    slot.columnTable.resize((size_t) categoryCount * S * width);
    for (int l = 0; l < categoryCount; l++) {
        const REALTYPE* H = slot.values.data() + (size_t) l * blockLength;
        const REALTYPE* prZ0 = H + n;
        sumH[root] = (double) H[root - S];
        for (int t = 0; t < n; t++) {
            const int p = pre[3 * t];
            for (int c = 1; c <= 2; c++) {
                const int child = pre[3 * t + c];
                if (child >= S)
                    sumH[child] = (double) H[child - S] + sumH[p];
            }
        }
        REALTYPE* T = slot.columnTable.data() + (size_t) l * S * width;
        for (int x = 0; x < S; x++) {
            double rowSum = 0.0;
            for (int y = 0; y < S; y++) {
                double v;
                if (x == y)
                    v = (double) prZ0[x] + (double) pi[x] * sumH[parentOf[x]];
                else
                    v = (double) pi[y] * sumH[mrca[x * S + y]];
                T[x * width + y] = (REALTYPE) v;
                rowSum += v;
            }
            T[x * width + S] = (REALTYPE) rowSum;
        }
    }
}

template <typename REALTYPE>
static inline void hierarchicalScale(REALTYPE* __restrict__ out, REALTYPE a, const REALTYPE* __restrict__ x,
                                     int k0, int k1) {
    for (int k = k0; k < k1; k++)
        out[k] = a * x[k];
}

template <typename REALTYPE>
static inline void hierarchicalAxpy(REALTYPE* __restrict__ out, REALTYPE a, const REALTYPE* __restrict__ x,
                                    const REALTYPE* __restrict__ z, int k0, int k1) {
    for (int k = k0; k < k1; k++)
        out[k] = a * x[k] + z[k];
}

template <typename REALTYPE>
static inline void hierarchicalAdd(REALTYPE* __restrict__ out, const REALTYPE* __restrict__ x,
                                   const REALTYPE* __restrict__ y, int k0, int k1) {
    for (int k = k0; k < k1; k++)
        out[k] = x[k] + y[k];
}

template <typename REALTYPE, typename Tip>
static inline void hierarchicalTipAxpby(REALTYPE* __restrict__ out, REALTYPE a, const Tip x, REALTYPE b,
                                        const Tip y, int k0, int k1) {
    for (int k = k0; k < k1; k++)
        out[k] = a * x[k] + b * y[k];
}

template <typename REALTYPE, typename Tip>
static inline void hierarchicalTipAxpy(REALTYPE* __restrict__ out, REALTYPE a, const Tip x,
                                       const REALTYPE* __restrict__ z, int k0, int k1) {
    for (int k = k0; k < k1; k++)
        out[k] = a * x[k] + z[k];
}

template <int Mode, typename REALTYPE, typename Tip>
static inline void hierarchicalTipOutput(REALTYPE* __restrict__ out, const REALTYPE* __restrict__ v, REALTYPE a,
                                         const Tip x, const REALTYPE* __restrict__ invScale, int k0, int k1) {
    if (Mode == kHierarchicalWrite) {
        for (int k = k0; k < k1; k++)
            out[k] = v[k] + a * x[k];
    } else if (Mode == kHierarchicalWriteScaled) {
        for (int k = k0; k < k1; k++)
            out[k] = (v[k] + a * x[k]) * invScale[k];
    } else if (Mode == kHierarchicalMultiply) {
        for (int k = k0; k < k1; k++)
            out[k] = out[k] * (v[k] + a * x[k]);
    } else {
        for (int k = k0; k < k1; k++)
            out[k] = out[k] * (v[k] + a * x[k]) * invScale[k];
    }
}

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
                       int endPattern) {
    const int S = stateCount;
    const int internalCount = S - 1;
    const REALTYPE* H = slot.values.data() + category * hierarchicalBlockLength(S);
    const REALTYPE* prZ0 = H + internalCount;
    const int* post = slot.ops->postOps.data();
    const int* pre = slot.ops->preOps.data();

    for (int t = 0; t < internalCount; t++) {
        const int p = post[3 * t];
        const int a = post[3 * t + 1];
        const int b = post[3 * t + 2];
        REALTYPE* w = W + (size_t) (p - S) * rowStride;
        if (a < S && b < S) {
            hierarchicalTipAxpby(w, pi[a], source.tip(a), pi[b], source.tip(b), startPattern, endPattern);
        } else if (a < S) {
            hierarchicalTipAxpy(w, pi[a], source.tip(a), W + (size_t) (b - S) * rowStride, startPattern, endPattern);
        } else if (b < S) {
            hierarchicalTipAxpy(w, pi[b], source.tip(b), W + (size_t) (a - S) * rowStride, startPattern, endPattern);
        } else {
            hierarchicalAdd(w, W + (size_t) (a - S) * rowStride, W + (size_t) (b - S) * rowStride,
                            startPattern, endPattern);
        }
    }

    const int root = pre[0];
    hierarchicalScale(V + (size_t) (root - S) * rowStride, H[root - S], W + (size_t) (root - S) * rowStride,
                      startPattern, endPattern);

    for (int t = 0; t < internalCount; t++) {
        const REALTYPE* v = V + (size_t) (pre[3 * t] - S) * rowStride;
        for (int c = 1; c <= 2; c++) {
            const int child = pre[3 * t + c];
            if (child < S) {
                hierarchicalTipOutput<Mode>(dest + (size_t) child * destStride, v, prZ0[child], source.tip(child),
                                            invScale, startPattern, endPattern);
            } else {
                hierarchicalAxpy(V + (size_t) (child - S) * rowStride, H[child - S],
                                 W + (size_t) (child - S) * rowStride, v, startPattern, endPattern);
            }
        }
    }
}

template <typename REALTYPE>
static inline REALTYPE* hierarchicalGroupScratch(size_t size) {
    static thread_local std::vector<REALTYPE> scratch;
    const size_t line = 64 / sizeof(REALTYPE);
    if (scratch.size() < size + line)
        scratch.resize(size + line);
    const size_t past = (size_t) (reinterpret_cast<uintptr_t>(scratch.data()) % 64) / sizeof(REALTYPE);
    return scratch.data() + (past == 0 ? 0 : line - past);
}

template <typename REALTYPE, typename Source>
static inline void hierarchicalGroupW(const HierarchicalOps& ops, int S, const REALTYPE* pi, const Source& source,
                                      int k, REALTYPE* __restrict__ W, int G, int n) {
    const int* post = ops.postOps.data();
    for (int t = 0; t < S - 1; t++) {
        const int p = post[3 * t], a = post[3 * t + 1], b = post[3 * t + 2];
        REALTYPE* w = W + (size_t) (p - S) * G;
        if (a < S && b < S)
            hierarchicalTipAxpby(w, pi[a], source.tip(a, k), pi[b], source.tip(b, k), 0, n);
        else if (a < S)
            hierarchicalTipAxpy(w, pi[a], source.tip(a, k), W + (size_t) (b - S) * G, 0, n);
        else if (b < S)
            hierarchicalTipAxpy(w, pi[b], source.tip(b, k), W + (size_t) (a - S) * G, 0, n);
        else
            hierarchicalAdd(w, W + (size_t) (a - S) * G, W + (size_t) (b - S) * G, 0, n);
    }
}

template <typename REALTYPE>
static inline void hierarchicalGroupV(const HierarchicalOps& ops, int S, const REALTYPE* H,
                                      const REALTYPE* __restrict__ W, REALTYPE* __restrict__ V, int G, int n) {
    const int* pre = ops.preOps.data();
    const int root = pre[0];
    hierarchicalScale(V + (size_t) (root - S) * G, H[root - S], W + (size_t) (root - S) * G, 0, n);
    for (int t = 0; t < S - 1; t++) {
        const REALTYPE* v = V + (size_t) (pre[3 * t] - S) * G;
        for (int c = 1; c <= 2; c++) {
            const int child = pre[3 * t + c];
            if (child >= S)
                hierarchicalAxpy(V + (size_t) (child - S) * G, H[child - S], W + (size_t) (child - S) * G, v, 0, n);
        }
    }
}

template <bool Scaled, typename REALTYPE, typename Tip1, typename Tip2>
static inline void hierarchicalGroupOutputPair(REALTYPE* __restrict__ out, const REALTYPE* __restrict__ v1, REALTYPE a1,
                                               const Tip1 x1, const REALTYPE* __restrict__ v2, REALTYPE a2,
                                               const Tip2 x2, const REALTYPE* __restrict__ inv, int n) {
    if (Scaled) {
        for (int j = 0; j < n; j++) {
            const REALTYPE d = v1[j] + a1 * x1[j];
            out[j] = d * (v2[j] + a2 * x2[j]) * inv[j];
        }
    } else {
        for (int j = 0; j < n; j++) {
            const REALTYPE d = v1[j] + a1 * x1[j];
            out[j] = d * (v2[j] + a2 * x2[j]);
        }
    }
}

template <bool Scaled, typename REALTYPE, typename Source1, typename Source2>
void hierarchicalGroupSweepPair(const HierarchicalSlot<REALTYPE>& slot1,
                                const HierarchicalSlot<REALTYPE>& slot2,
                                int S,
                                int category,
                                const REALTYPE* pi,
                                const Source1& source1,
                                const Source2& source2,
                                REALTYPE* dest,
                                int destStride,
                                const REALTYPE* fixedScale,
                                int G,
                                int k0,
                                int k1) {
    const size_t scratch = (size_t) (S - 1) * G;
    REALTYPE* W = hierarchicalGroupScratch<REALTYPE>(3 * scratch);
    REALTYPE* V1 = W + scratch;
    REALTYPE* V2 = V1 + scratch;
    alignas(64) REALTYPE inv[kHierarchicalGroupMaxLanes];
    const int blockLength = hierarchicalBlockLength(S);
    const REALTYPE* H1 = slot1.values.data() + (size_t) category * blockLength;
    const REALTYPE* H2 = slot2.values.data() + (size_t) category * blockLength;
    const int* parent1 = slot1.ops->parentOf.data();
    const int* parent2 = slot2.ops->parentOf.data();
    for (int k = k0; k < k1; k += G) {
        const int n = std::min(G, k1 - k);
        if (Scaled)
            for (int j = 0; j < n; j++)
                inv[j] = REALTYPE(1.0) / fixedScale[k + j];
        hierarchicalGroupW(*slot1.ops, S, pi, source1, k, W, G, n);
        hierarchicalGroupV(*slot1.ops, S, H1, W, V1, G, n);
        hierarchicalGroupW(*slot2.ops, S, pi, source2, k, W, G, n);
        hierarchicalGroupV(*slot2.ops, S, H2, W, V2, G, n);
        for (int x = 0; x < S; x++)
            hierarchicalGroupOutputPair<Scaled>(dest + (size_t) x * destStride + k,
                                                V1 + (size_t) (parent1[x] - S) * G, H1[S - 1 + x], source1.tip(x, k),
                                                V2 + (size_t) (parent2[x] - S) * G, H2[S - 1 + x], source2.tip(x, k),
                                                inv, n);
    }
}

template <bool Scaled, typename REALTYPE, typename Source>
void hierarchicalGroupSweepSingle(const HierarchicalSlot<REALTYPE>& slot,
                                  int S,
                                  int category,
                                  const REALTYPE* pi,
                                  const Source& source,
                                  REALTYPE* dest,
                                  int destStride,
                                  const REALTYPE* fixedScale,
                                  int G,
                                  int k0,
                                  int k1) {
    const size_t scratch = (size_t) (S - 1) * G;
    REALTYPE* W = hierarchicalGroupScratch<REALTYPE>(2 * scratch);
    REALTYPE* V = W + scratch;
    alignas(64) REALTYPE inv[kHierarchicalGroupMaxLanes];
    const int blockLength = hierarchicalBlockLength(S);
    const REALTYPE* H = slot.values.data() + (size_t) category * blockLength;
    const int* parent = slot.ops->parentOf.data();
    for (int k = k0; k < k1; k += G) {
        const int n = std::min(G, k1 - k);
        if (Scaled)
            for (int j = 0; j < n; j++)
                inv[j] = REALTYPE(1.0) / fixedScale[k + j];
        hierarchicalGroupW(*slot.ops, S, pi, source, k, W, G, n);
        hierarchicalGroupV(*slot.ops, S, H, W, V, G, n);
        for (int x = 0; x < S; x++)
            hierarchicalTipOutput<Scaled ? kHierarchicalWriteScaled : kHierarchicalWrite>(
                    dest + (size_t) x * destStride + k, V + (size_t) (parent[x] - S) * G, H[S - 1 + x],
                    source.tip(x, k), inv, 0, n);
    }
}

template <bool Scaled, typename REALTYPE, typename Source>
void hierarchicalGroupSweepColumn(const HierarchicalSlot<REALTYPE>& slot,
                                  int S,
                                  int category,
                                  const REALTYPE* pi,
                                  const Source& source,
                                  const int* states,
                                  const REALTYPE* table,
                                  REALTYPE* dest,
                                  int destStride,
                                  const REALTYPE* fixedScale,
                                  int G,
                                  int k0,
                                  int k1) {
    const size_t scratch = (size_t) (S - 1) * G;
    REALTYPE* W = hierarchicalGroupScratch<REALTYPE>(2 * scratch);
    REALTYPE* V = W + scratch;
    alignas(64) REALTYPE inv[kHierarchicalGroupMaxLanes];
    const int width = S + 1;
    const int blockLength = hierarchicalBlockLength(S);
    const REALTYPE* H = slot.values.data() + (size_t) category * blockLength;
    const int* parent = slot.ops->parentOf.data();
    for (int k = k0; k < k1; k += G) {
        const int n = std::min(G, k1 - k);
        if (Scaled)
            for (int j = 0; j < n; j++)
                inv[j] = REALTYPE(1.0) / fixedScale[k + j];
        hierarchicalGroupW(*slot.ops, S, pi, source, k, W, G, n);
        hierarchicalGroupV(*slot.ops, S, H, W, V, G, n);
        const int* __restrict__ s = states + k;
        for (int x = 0; x < S; x++) {
            REALTYPE* __restrict__ out = dest + (size_t) x * destStride + k;
            const REALTYPE* __restrict__ v = V + (size_t) (parent[x] - S) * G;
            const REALTYPE a = H[S - 1 + x];
            const auto tip = source.tip(x, k);
            const REALTYPE* __restrict__ row = table + (size_t) x * width;
            for (int j = 0; j < n; j++) {
                const REALTYPE d = v[j] + a * tip[j];
                out[j] = Scaled ? d * row[s[j]] * inv[j] : d * row[s[j]];
            }
        }
    }
}

template <bool Scaled, typename REALTYPE>
void hierarchicalColumnRows(int S,
                            const int* states1,
                            const REALTYPE* table1,
                            const int* states2,
                            const REALTYPE* table2,
                            REALTYPE* dest,
                            int destStride,
                            const REALTYPE* fixedScale,
                            int k0,
                            int k1) {
    const int width = S + 1;
    const int* __restrict__ s1 = states1;
    const int* __restrict__ s2 = states2;
    const REALTYPE* __restrict__ f = fixedScale;
    for (int x = 0; x < S; x++) {
        REALTYPE* __restrict__ out = dest + (size_t) x * destStride;
        const REALTYPE* __restrict__ row1 = table1 + (size_t) x * width;
        if (states2 != NULL) {
            const REALTYPE* __restrict__ row2 = table2 + (size_t) x * width;
            for (int k = k0; k < k1; k++)
                out[k] = Scaled ? row1[s1[k]] * row2[s2[k]] * (REALTYPE(1.0) / f[k]) : row1[s1[k]] * row2[s2[k]];
        } else {
            for (int k = k0; k < k1; k++)
                out[k] = Scaled ? row1[s1[k]] * (REALTYPE(1.0) / f[k]) : row1[s1[k]];
        }
    }
}

template <typename REALTYPE>
void hierarchicalAggregateTable(HierarchicalSlot<REALTYPE>& slot,
                                const REALTYPE* pi,
                                int stateCount,
                                int categoryCount,
                                const std::vector<int>* states,
                                REALTYPE* __restrict__ sumH) {
    const int S = stateCount;
    const int n = S - 1;
    const int columns = states != NULL ? (int) states->size() : S + 1;
    const int* pre = slot.ops->preOps.data();
    const int* parentOf = slot.ops->parentOf.data();
    const int* mrca = slot.ops->mrca.data();
    slot.aggregateTable.resize((size_t) categoryCount * S * (S + 1));
    for (int l = 0; l < categoryCount; l++) {
        const REALTYPE* H = slot.values.data() + (size_t) l * hierarchicalBlockLength(S);
        const REALTYPE* prZ0 = H + n;
        sumH[pre[0]] = H[pre[0] - S];
        for (int t = 0; t < n; t++)
            for (int c = 1; c <= 2; c++) {
                const int child = pre[3 * t + c];
                if (child >= S)
                    sumH[child] = H[child - S] + sumH[pre[3 * t]];
            }
        REALTYPE* T = slot.aggregateTable.data() + (size_t) l * S * (S + 1);
        for (int j = 0; j < columns; j++) {
            const int y = states != NULL ? (*states)[j] : j;
            REALTYPE* __restrict__ column = T + (size_t) y * S;
            if (y == S) {
                std::fill(column, column + S, REALTYPE(1));
                continue;
            }
            const int* __restrict__ m = mrca + (size_t) y * S;
            const REALTYPE p = pi[y];
            for (int x = 0; x < y; x++)
                column[x] = p * sumH[m[x]];
            column[y] = prZ0[y] + p * sumH[parentOf[y]];
            for (int x = y + 1; x < S; x++)
                column[x] = p * sumH[m[x]];
        }
    }
}

template <typename REALTYPE>
static inline void hierarchicalAggregateCoef(const HierarchicalSlot<REALTYPE>& slot,
                                             const HierarchicalReduced<REALTYPE>& red,
                                             int S,
                                             int category,
                                             REALTYPE* __restrict__ h) {
    const int Sc = red.stateCount, nFull = S - 1;
    const int* f = red.localToFull.data();
    const REALTYPE* H = slot.values.data() + (size_t) category * hierarchicalBlockLength(S);
    const REALTYPE* z = slot.prZ0Internal.data() + (size_t) category * nFull;
    for (int i = Sc; i < 2 * Sc - 1; i++)
        h[i - Sc] = H[f[i] - S];
    for (int x = 0; x < red.observedCount; x++)
        h[Sc - 1 + x] = H[nFull + f[x]];
    for (int x = red.observedCount; x < Sc; x++)
        h[Sc - 1 + x] = f[x] < S ? H[nFull + f[x]] : z[f[x] - S];
}

template <bool Scaled, typename REALTYPE>
void hierarchicalAggregateBlockPair(const HierarchicalReduced<REALTYPE>& red,
                                    const REALTYPE* h1,
                                    const REALTYPE* h2,
                                    const REALTYPE* in1,
                                    const REALTYPE* in2,
                                    REALTYPE* out,
                                    int stride,
                                    const REALTYPE* inv,
                                    REALTYPE* W,
                                    int n) {
    const int Sc = red.stateCount;
    const REALTYPE* pi = red.piRed.data();
    const int* parent = red.ops.parentOf.data();
    REALTYPE* V1 = W + (size_t) (Sc - 1) * n;
    REALTYPE* V2 = V1 + (size_t) (Sc - 1) * n;
    const HierarchicalPartialsSource<REALTYPE> source1 = { in1, stride, 0 };
    const HierarchicalPartialsSource<REALTYPE> source2 = { in2, stride, 0 };
    hierarchicalGroupW(red.ops, Sc, pi, source1, 0, W, n, n);
    hierarchicalGroupV(red.ops, Sc, h1, W, V1, n, n);
    hierarchicalGroupW(red.ops, Sc, pi, source2, 0, W, n, n);
    hierarchicalGroupV(red.ops, Sc, h2, W, V2, n, n);
    for (int x = 0; x < Sc; x++)
        hierarchicalGroupOutputPair<Scaled>(out + (size_t) x * stride,
                                            V1 + (size_t) (parent[x] - Sc) * n, h1[Sc - 1 + x], source1.tip(x, 0),
                                            V2 + (size_t) (parent[x] - Sc) * n, h2[Sc - 1 + x], source2.tip(x, 0),
                                            inv, n);
}

template <bool Scaled, typename REALTYPE>
void hierarchicalAggregateBlockColumn(const HierarchicalReduced<REALTYPE>& red,
                                      const REALTYPE* h,
                                      const REALTYPE* in,
                                      const int* __restrict__ states,
                                      const REALTYPE* table,
                                      REALTYPE* dest,
                                      int stride,
                                      const REALTYPE* __restrict__ inv,
                                      REALTYPE* W,
                                      int n) {
    const int Sc = red.stateCount;
    const int* parent = red.ops.parentOf.data();
    const int* rep = red.repOfRow.data();
    REALTYPE* V = W + (size_t) (Sc - 1) * n;
    const HierarchicalPartialsSource<REALTYPE> source = { in, stride, 0 };
    hierarchicalGroupW(red.ops, Sc, red.piRed.data(), source, 0, W, n, n);
    hierarchicalGroupV(red.ops, Sc, h, W, V, n, n);
    for (int x = 0; x < Sc; x++) {
        REALTYPE* __restrict__ out = dest + (size_t) x * stride;
        const REALTYPE* __restrict__ v = V + (size_t) (parent[x] - Sc) * n;
        const REALTYPE* __restrict__ tip = in + (size_t) x * stride;
        const REALTYPE* __restrict__ row = table + rep[x];
        const REALTYPE a = h[Sc - 1 + x];
        for (int j = 0; j < n; j++) {
            const REALTYPE d = (v[j] + a * tip[j]) * row[states[j]];
            out[j] = Scaled ? d * inv[j] : d;
        }
    }
}

template <bool Scaled, bool Pair, typename REALTYPE>
void hierarchicalAggregateBlockColumns(const HierarchicalReduced<REALTYPE>& red,
                                       const int* __restrict__ states1,
                                       const REALTYPE* table1,
                                       const int* __restrict__ states2,
                                       const REALTYPE* table2,
                                       REALTYPE* dest,
                                       int stride,
                                       const REALTYPE* __restrict__ inv,
                                       int n) {
    const int* rep = red.repOfRow.data();
    for (int x = 0; x < red.stateCount; x++) {
        REALTYPE* __restrict__ out = dest + (size_t) x * stride;
        const REALTYPE* __restrict__ row1 = table1 + rep[x];
        const REALTYPE* __restrict__ row2 = Pair ? table2 + rep[x] : NULL;
        for (int j = 0; j < n; j++) {
            const REALTYPE d = Pair ? row1[states1[j]] * row2[states2[j]] : row1[states1[j]];
            out[j] = Scaled ? d * inv[j] : d;
        }
    }
}

template <bool Pair, int FixedCategories, typename REALTYPE>
void hierarchicalAggregateLane(const HierarchicalSlot<REALTYPE>& slot1,
                               const HierarchicalSlot<REALTYPE>& slot2,
                               const HierarchicalReduced<REALTYPE>& red,
                               int S,
                               int categoryCount,
                               const REALTYPE* __restrict__ in1,
                               const REALTYPE* __restrict__ in2,
                               int state2,
                               REALTYPE* __restrict__ dest,
                               REALTYPE* __restrict__ U) {
    const int C = FixedCategories > 0 ? FixedCategories : categoryCount;
    const int Sc = red.stateCount, nFull = S - 1;
    const size_t block = (size_t) hierarchicalBlockLength(S), tableBlock = (size_t) S * (S + 1);
    const REALTYPE* __restrict__ H1 = slot1.values.data();
    const REALTYPE* __restrict__ H2 = slot2.values.data();
    const REALTYPE* __restrict__ z1 = slot1.prZ0Internal.data();
    const REALTYPE* __restrict__ z2 = slot2.prZ0Internal.data();
    const REALTYPE* __restrict__ table = Pair ? NULL : slot2.aggregateTable.data() + (size_t) state2 * S;
    const REALTYPE* __restrict__ pi = red.piRed.data();
    const int* __restrict__ rep = red.repOfRow.data();
    REALTYPE* __restrict__ X = U + (size_t) (2 * Sc - 1) * C;
    for (int x = 0; x < Sc; x++)
        for (int l = 0; l < C; l++) {
            U[(size_t) x * C + l] = pi[x] * in1[(size_t) x * C + l];
            if (Pair)
                X[(size_t) x * C + l] = pi[x] * in2[(size_t) x * C + l];
        }
    const int* __restrict__ post = red.ops.postOps.data();
    for (int t = 0; t < Sc - 1; t++) {
        const size_t p = (size_t) post[3 * t] * C, a = (size_t) post[3 * t + 1] * C, b = (size_t) post[3 * t + 2] * C;
        for (int l = 0; l < C; l++) {
            U[p + l] = U[a + l] + U[b + l];
            if (Pair)
                X[p + l] = X[a + l] + X[b + l];
        }
    }
    const size_t r = (size_t) red.laneRoot * C;
    const int fr = red.localToFull[red.laneRoot] - S;
    for (int l = 0; l < C; l++) {
        U[r + l] *= H1[l * block + fr];
        if (Pair)
            X[r + l] *= H2[l * block + fr];
    }
    const int* __restrict__ q = red.laneInternal.data();
    for (int j = 0, end = (int) red.laneInternal.size(); j < end; j += 3) {
        const size_t c = (size_t) q[j] * C, p = (size_t) q[j + 1] * C;
        const int f = q[j + 2];
        for (int l = 0; l < C; l++) {
            U[c + l] = U[p + l] + H1[l * block + f] * U[c + l];
            if (Pair)
                X[c + l] = X[p + l] + H2[l * block + f] * X[c + l];
        }
    }
    auto output = [&](const std::vector<int>& list, const REALTYPE* __restrict__ A1, const REALTYPE* __restrict__ A2,
                      size_t step) {
        const int* __restrict__ o = list.data();
        for (int j = 0, end = (int) list.size(); j < end; j += 3) {
            const size_t c = (size_t) o[j] * C, p = (size_t) o[j + 1] * C;
            const int f = o[j + 2];
            const REALTYPE* __restrict__ row = Pair ? NULL : table + rep[o[j]];
            for (int l = 0; l < C; l++) {
                const REALTYPE d = U[p + l] + A1[l * step + f] * in1[c + l];
                dest[c + l] = d * (Pair ? X[p + l] + A2[l * step + f] * in2[c + l] : row[l * tableBlock]);
            }
        }
    };
    output(red.laneLeaf, H1, H2, block);
    output(red.laneAggregate, z1, z2, (size_t) nFull);
}

template <bool Pair, int FixedCategories, typename REALTYPE>
void hierarchicalAggregateColumns(const REALTYPE* __restrict__ table1,
                                  const REALTYPE* __restrict__ table2,
                                  const HierarchicalReduced<REALTYPE>& red,
                                  int S,
                                  int categoryCount,
                                  int state1,
                                  int state2,
                                  REALTYPE* __restrict__ dest) {
    const int C = FixedCategories > 0 ? FixedCategories : categoryCount;
    const size_t tableBlock = (size_t) S * (S + 1);
    const int* __restrict__ rep = red.repOfRow.data();
    for (int x = 0; x < red.stateCount; x++) {
        const size_t row1 = (size_t) state1 * S + rep[x], row2 = (size_t) state2 * S + rep[x];
        for (int l = 0; l < C; l++) {
            const REALTYPE d = table1[l * tableBlock + row1];
            dest[(size_t) x * C + l] = Pair ? d * table2[l * tableBlock + row2] : d;
        }
    }
}

#if defined(__clang__)
#define BEAGLE_HIERARCHICAL_LANE_LOOP _Pragma("clang loop vectorize(assume_safety)")
#define BEAGLE_HIERARCHICAL_UNROLL _Pragma("unroll")
#elif defined(__GNUC__)
#define BEAGLE_HIERARCHICAL_LANE_LOOP _Pragma("GCC ivdep")
#define BEAGLE_HIERARCHICAL_UNROLL _Pragma("GCC unroll 32")
#else
#define BEAGLE_HIERARCHICAL_LANE_LOOP
#define BEAGLE_HIERARCHICAL_UNROLL
#endif

#if defined(__GNUC__) || defined(__clang__)
#define BEAGLE_HIERARCHICAL_INLINE inline __attribute__((always_inline))
#define BEAGLE_HIERARCHICAL_NOINLINE __attribute__((noinline))
#else
#define BEAGLE_HIERARCHICAL_INLINE inline
#define BEAGLE_HIERARCHICAL_NOINLINE
#endif

template <typename REALTYPE, int S>
struct HierarchicalLaneCoef {
    REALTYPE pi[S];
    REALTYPE z[S];
    REALTYPE h[S - 1];
};

template <typename REALTYPE, int S, int ID>
static BEAGLE_HIERARCHICAL_INLINE void hierarchicalLane(const REALTYPE* const* L,
                                                        const HierarchicalLaneCoef<REALTYPE, S>& c,
                                                        int k,
                                                        REALTYPE* out) {
    typedef HierarchicalShape<S, ID> Shape;
    REALTYPE W[S - 1], V[S - 1];
    BEAGLE_HIERARCHICAL_UNROLL
    for (int t = 0; t < S - 1; t++) {
        const int p = Shape::post[3 * t];
        const int a = Shape::post[3 * t + 1];
        const int b = Shape::post[3 * t + 2];
        const int ta = a < S ? a : 0, tb = b < S ? b : 0;
        const int ia = a < S ? 0 : a - S, ib = b < S ? 0 : b - S;
        if (a < S && b < S)
            W[p - S] = c.pi[ta] * L[ta][k] + c.pi[tb] * L[tb][k];
        else if (a < S)
            W[p - S] = c.pi[ta] * L[ta][k] + W[ib];
        else if (b < S)
            W[p - S] = c.pi[tb] * L[tb][k] + W[ia];
        else
            W[p - S] = W[ia] + W[ib];
    }
    const int root = Shape::pre[0];
    V[root - S] = c.h[root - S] * W[root - S];
    BEAGLE_HIERARCHICAL_UNROLL
    for (int t = 0; t < S - 1; t++) {
        const int p = Shape::pre[3 * t];
        BEAGLE_HIERARCHICAL_UNROLL
        for (int ci = 1; ci <= 2; ci++) {
            const int child = Shape::pre[3 * t + ci];
            if (child < S) {
                const int x = child < S ? child : 0;
                out[x] = V[p - S] + c.z[x] * L[x][k];
            } else {
                const int i = child < S ? 0 : child - S;
                V[i] = V[p - S] + c.h[i] * W[i];
            }
        }
    }
}

template <typename REALTYPE, int S, int ID, bool Scaled>
BEAGLE_HIERARCHICAL_NOINLINE void hierarchicalRegSingle(const REALTYPE* const* L_,
                                                        const HierarchicalLaneCoef<REALTYPE, S>& c_,
                                                        REALTYPE* const* dest_,
                                                        const REALTYPE* invScale,
                                                        int k0,
                                                        int k1) {
    const HierarchicalLaneCoef<REALTYPE, S> c = c_;
    const REALTYPE* L[S];
    REALTYPE* dest[S];
    for (int x = 0; x < S; x++) {
        L[x] = L_[x];
        dest[x] = dest_[x];
    }
    BEAGLE_HIERARCHICAL_LANE_LOOP
    for (int k = k0; k < k1; k++) {
        REALTYPE o[S];
        hierarchicalLane<REALTYPE, S, ID>(L, c, k, o);
        BEAGLE_HIERARCHICAL_UNROLL
        for (int x = 0; x < S; x++) {
            REALTYPE v = o[x];
            if (Scaled)
                v = v * invScale[k];
            dest[x][k] = v;
        }
    }
}

template <typename REALTYPE, int S, int ID, bool Scaled>
BEAGLE_HIERARCHICAL_NOINLINE void hierarchicalRegPair(const REALTYPE* const* L1_,
                                                      const HierarchicalLaneCoef<REALTYPE, S>& c1_,
                                                      const REALTYPE* const* L2_,
                                                      const HierarchicalLaneCoef<REALTYPE, S>& c2_,
                                                      REALTYPE* const* dest_,
                                                      const REALTYPE* invScale,
                                                      int k0,
                                                      int k1) {
    const HierarchicalLaneCoef<REALTYPE, S> c1 = c1_;
    const HierarchicalLaneCoef<REALTYPE, S> c2 = c2_;
    const REALTYPE* L1[S];
    const REALTYPE* L2[S];
    REALTYPE* dest[S];
    for (int x = 0; x < S; x++) {
        L1[x] = L1_[x];
        L2[x] = L2_[x];
        dest[x] = dest_[x];
    }
    BEAGLE_HIERARCHICAL_LANE_LOOP
    for (int k = k0; k < k1; k++) {
        REALTYPE o1[S], o2[S];
        hierarchicalLane<REALTYPE, S, ID>(L1, c1, k, o1);
        hierarchicalLane<REALTYPE, S, ID>(L2, c2, k, o2);
        BEAGLE_HIERARCHICAL_UNROLL
        for (int x = 0; x < S; x++) {
            REALTYPE v = o1[x] * o2[x];
            if (Scaled)
                v = v * invScale[k];
            dest[x][k] = v;
        }
    }
}

template <typename REALTYPE, int S, int ID, bool Scaled>
BEAGLE_HIERARCHICAL_NOINLINE void hierarchicalRegColPair(const REALTYPE* const* L1_,
                                                         const HierarchicalLaneCoef<REALTYPE, S>& c1_,
                                                         const int* states2,
                                                         const REALTYPE* T2,
                                                         REALTYPE* const* dest_,
                                                         const REALTYPE* invScale,
                                                         int k0,
                                                         int k1) {
    const HierarchicalLaneCoef<REALTYPE, S> c1 = c1_;
    const REALTYPE* L1[S];
    REALTYPE* dest[S];
    for (int x = 0; x < S; x++) {
        L1[x] = L1_[x];
        dest[x] = dest_[x];
    }
    BEAGLE_HIERARCHICAL_LANE_LOOP
    for (int k = k0; k < k1; k++) {
        REALTYPE o1[S];
        hierarchicalLane<REALTYPE, S, ID>(L1, c1, k, o1);
        const int s = states2[k];
        BEAGLE_HIERARCHICAL_UNROLL
        for (int x = 0; x < S; x++) {
            REALTYPE v = o1[x] * T2[x * (S + 1) + s];
            if (Scaled)
                v = v * invScale[k];
            dest[x][k] = v;
        }
    }
}

template <typename REALTYPE, int S, bool Scaled>
BEAGLE_HIERARCHICAL_NOINLINE void hierarchicalColSingle(const int* states,
                                                        const REALTYPE* T,
                                                        REALTYPE* const* dest_,
                                                        const REALTYPE* invScale,
                                                        int k0,
                                                        int k1) {
    REALTYPE* dest[S];
    for (int x = 0; x < S; x++)
        dest[x] = dest_[x];
    BEAGLE_HIERARCHICAL_LANE_LOOP
    for (int k = k0; k < k1; k++) {
        const int s = states[k];
        BEAGLE_HIERARCHICAL_UNROLL
        for (int x = 0; x < S; x++) {
            REALTYPE v = T[x * (S + 1) + s];
            if (Scaled)
                v = v * invScale[k];
            dest[x][k] = v;
        }
    }
}

template <typename REALTYPE, int S, bool Scaled>
BEAGLE_HIERARCHICAL_NOINLINE void hierarchicalColColPair(const int* states1,
                                                         const REALTYPE* T1,
                                                         const int* states2,
                                                         const REALTYPE* T2,
                                                         REALTYPE* const* dest_,
                                                         const REALTYPE* invScale,
                                                         int k0,
                                                         int k1) {
    REALTYPE* dest[S];
    for (int x = 0; x < S; x++)
        dest[x] = dest_[x];
    BEAGLE_HIERARCHICAL_LANE_LOOP
    for (int k = k0; k < k1; k++) {
        const int a = states1[k], b = states2[k];
        BEAGLE_HIERARCHICAL_UNROLL
        for (int x = 0; x < S; x++) {
            REALTYPE v = T1[x * (S + 1) + a] * T2[x * (S + 1) + b];
            if (Scaled)
                v = v * invScale[k];
            dest[x][k] = v;
        }
    }
}

template <typename REALTYPE, int S>
static BEAGLE_HIERARCHICAL_INLINE void hierarchicalDenseRow(const REALTYPE* const* L, const REALTYPE* P, int k,
                                                            REALTYPE* out) {
    BEAGLE_HIERARCHICAL_UNROLL
    for (int x = 0; x < S; x++) {
        REALTYPE a = P[x * S] * L[0][k];
        BEAGLE_HIERARCHICAL_UNROLL
        for (int y = 1; y < S; y++)
            a = a + P[x * S + y] * L[y][k];
        out[x] = a;
    }
}

template <typename REALTYPE, int S, bool Scaled>
BEAGLE_HIERARCHICAL_NOINLINE void hierarchicalDensePair(const REALTYPE* const* L1_,
                                                        const REALTYPE* T1,
                                                        const REALTYPE* const* L2_,
                                                        const REALTYPE* T2,
                                                        REALTYPE* const* dest_,
                                                        const REALTYPE* invScale,
                                                        int k0,
                                                        int k1) {
    const REALTYPE* L1[S];
    const REALTYPE* L2[S];
    REALTYPE* dest[S];
    REALTYPE P1[S * S], P2[S * S];
    for (int x = 0; x < S; x++) {
        L1[x] = L1_[x];
        L2[x] = L2_[x];
        dest[x] = dest_[x];
        for (int y = 0; y < S; y++) {
            P1[x * S + y] = T1[x * (S + 1) + y];
            P2[x * S + y] = T2[x * (S + 1) + y];
        }
    }
    BEAGLE_HIERARCHICAL_LANE_LOOP
    for (int k = k0; k < k1; k++) {
        REALTYPE o1[S], o2[S];
        hierarchicalDenseRow<REALTYPE, S>(L1, P1, k, o1);
        hierarchicalDenseRow<REALTYPE, S>(L2, P2, k, o2);
        BEAGLE_HIERARCHICAL_UNROLL
        for (int x = 0; x < S; x++) {
            REALTYPE v = o1[x] * o2[x];
            if (Scaled)
                v = v * invScale[k];
            dest[x][k] = v;
        }
    }
}

template <typename REALTYPE, int S, bool Scaled>
BEAGLE_HIERARCHICAL_NOINLINE void hierarchicalDenseColPair(const REALTYPE* const* L1_,
                                                           const REALTYPE* T1,
                                                           const int* states2,
                                                           const REALTYPE* T2,
                                                           REALTYPE* const* dest_,
                                                           const REALTYPE* invScale,
                                                           int k0,
                                                           int k1) {
    const REALTYPE* L1[S];
    REALTYPE* dest[S];
    REALTYPE P1[S * S];
    for (int x = 0; x < S; x++) {
        L1[x] = L1_[x];
        dest[x] = dest_[x];
        for (int y = 0; y < S; y++)
            P1[x * S + y] = T1[x * (S + 1) + y];
    }
    BEAGLE_HIERARCHICAL_LANE_LOOP
    for (int k = k0; k < k1; k++) {
        REALTYPE o1[S];
        hierarchicalDenseRow<REALTYPE, S>(L1, P1, k, o1);
        const int s = states2[k];
        BEAGLE_HIERARCHICAL_UNROLL
        for (int x = 0; x < S; x++) {
            REALTYPE v = o1[x] * T2[x * (S + 1) + s];
            if (Scaled)
                v = v * invScale[k];
            dest[x][k] = v;
        }
    }
}

const int kHierarchicalRescaleMaxRows = 32;

template <typename REALTYPE, int Lo, int Len>
struct HierarchicalTreeMax {
    static BEAGLE_HIERARCHICAL_INLINE REALTYPE get(const REALTYPE* v) {
        const REALTYPE a = HierarchicalTreeMax<REALTYPE, Lo, Len / 2>::get(v);
        const REALTYPE b = HierarchicalTreeMax<REALTYPE, Lo + Len / 2, Len - Len / 2>::get(v);
        return a > b ? a : b;
    }
};

template <typename REALTYPE, int Lo>
struct HierarchicalTreeMax<REALTYPE, Lo, 1> {
    static BEAGLE_HIERARCHICAL_INLINE REALTYPE get(const REALTYPE* v) {
        return v[Lo];
    }
};

template <typename REALTYPE, int N>
BEAGLE_HIERARCHICAL_NOINLINE void hierarchicalRescaleRows(REALTYPE* const* rows_, REALTYPE* siteMax, int k0, int k1) {
    REALTYPE* rows[N];
    for (int i = 0; i < N; i++)
        rows[i] = rows_[i];
    BEAGLE_HIERARCHICAL_LANE_LOOP
    for (int k = k0; k < k1; k++) {
        REALTYPE v[N];
        BEAGLE_HIERARCHICAL_UNROLL
        for (int i = 0; i < N; i++)
            v[i] = rows[i][k];
        const REALTYPE t = HierarchicalTreeMax<REALTYPE, 0, N>::get(v);
        const REALTYPE m = t + REALTYPE(t == REALTYPE(0));
        const REALTYPE f = REALTYPE(1.0) / m;
        BEAGLE_HIERARCHICAL_UNROLL
        for (int i = 0; i < N; i++)
            rows[i][k] = v[i] * f;
        siteMax[k] = m;
    }
}

template <typename REALTYPE, int N = 1>
struct HierarchicalRowsDispatch {
    static bool rescale(int n, REALTYPE* const* rows, REALTYPE* siteMax, int k0, int k1) {
        if constexpr (N <= kHierarchicalRescaleMaxRows) {
            if (n == N) {
                hierarchicalRescaleRows<REALTYPE, N>(rows, siteMax, k0, k1);
                return true;
            }
            return HierarchicalRowsDispatch<REALTYPE, N + 1>::rescale(n, rows, siteMax, k0, k1);
        }
        return false;
    }
};

template <typename REALTYPE, int S, bool Scaled, int ID = 0>
struct HierarchicalShapeDispatch {
    static void single(int id, const REALTYPE* const* L, const HierarchicalLaneCoef<REALTYPE, S>& c,
                       REALTYPE* const* dest, const REALTYPE* invScale, int k0, int k1) {
        if constexpr (ID < HierarchicalShapeCount<S>::value) {
            if (id == ID)
                hierarchicalRegSingle<REALTYPE, S, ID, Scaled>(L, c, dest, invScale, k0, k1);
            else
                HierarchicalShapeDispatch<REALTYPE, S, Scaled, ID + 1>::single(id, L, c, dest, invScale, k0, k1);
        }
    }

    static void pair(int id, const REALTYPE* const* L1, const HierarchicalLaneCoef<REALTYPE, S>& c1,
                     const REALTYPE* const* L2, const HierarchicalLaneCoef<REALTYPE, S>& c2,
                     REALTYPE* const* dest, const REALTYPE* invScale, int k0, int k1) {
        if constexpr (ID < HierarchicalShapeCount<S>::value) {
            if (id == ID)
                hierarchicalRegPair<REALTYPE, S, ID, Scaled>(L1, c1, L2, c2, dest, invScale, k0, k1);
            else
                HierarchicalShapeDispatch<REALTYPE, S, Scaled, ID + 1>::pair(id, L1, c1, L2, c2, dest, invScale, k0, k1);
        }
    }

    static void column(int id, const REALTYPE* const* L1, const HierarchicalLaneCoef<REALTYPE, S>& c1,
                       const int* states2, const REALTYPE* T2,
                       REALTYPE* const* dest, const REALTYPE* invScale, int k0, int k1) {
        if constexpr (ID < HierarchicalShapeCount<S>::value) {
            if (id == ID)
                hierarchicalRegColPair<REALTYPE, S, ID, Scaled>(L1, c1, states2, T2, dest, invScale, k0, k1);
            else
                HierarchicalShapeDispatch<REALTYPE, S, Scaled, ID + 1>::column(id, L1, c1, states2, T2, dest,
                                                                                invScale, k0, k1);
        }
    }
};

inline bool hierarchicalBlockOf(const HierarchicalOps& ops, int keptBits, HierarchicalBlock& block) {
    const int S = 4;
    std::vector<int> left(2 * S - 1, -1), right(2 * S - 1, -1), observed;
    for (int t = 0; t < S - 1; t++) {
        const int m = ops.postOps[3 * t];
        left[m] = ops.postOps[3 * t + 1];
        right[m] = ops.postOps[3 * t + 2];
        if (keptBits & (1 << (m - S)))
            for (int c = 1; c <= 2; c++)
                if (ops.postOps[3 * t + c] < S)
                    observed.push_back(ops.postOps[3 * t + c]);
    }
    std::sort(observed.begin(), observed.end());
    const std::vector<double> piNode(2 * S - 1, 0.0);
    HierarchicalReduced<double> red;
    hierarchicalBuildReduced(ops, S, piNode.data(), observed, red);
    HierarchicalOps reduced = red.ops;
    const int Sc = red.stateCount;
    if (Sc < 2 || Sc > 3)
        return false;
    hierarchicalDetectShape(reduced, Sc);
    if (reduced.shapeId != 0)
        return false;
    block = HierarchicalBlock();
    block.stateCount = Sc;
    for (int i = 0; i < Sc; i++) {
        const int local = reduced.tipOfSlot[i];
        const int node = red.localToFull[local];
        block.row[i] = red.repOfRow[local];
        block.zNode[i] = node;
        if (node >= S) {
            if (block.agg >= 0)
                return false;
            block.agg = i;
            block.top = node;
            std::vector<int> stack(1, node);
            while (!stack.empty()) {
                const int m = stack.back();
                stack.pop_back();
                if (m >= S) {
                    stack.push_back(left[m]);
                    stack.push_back(right[m]);
                } else if (m != block.row[i]) {
                    if (block.extraCount == 2)
                        return false;
                    block.extra[block.extraCount++] = m;
                }
            }
        }
    }
    for (int j = 0; j < Sc - 1; j++)
        block.height[j] = red.localToFull[reduced.intOfSlot[j]] - S;
    if (Sc == 3 && block.agg == 2 && block.extraCount == 1)
        block.kind = 1;
    else if (Sc == 3 && block.agg == 1 && block.extraCount == 1)
        block.kind = 2;
    else if (Sc == 2 && block.agg == 1 && block.extraCount == 2)
        block.kind = 3;
    return block.kind != 0;
}

inline bool hierarchicalBlockTable(const HierarchicalOps& ops, HierarchicalBlockTable& table) {
    const int S = 4;
    table.valid = false;
    table.blockCount = 0;
    table.lumpKey = -1;
    for (int mask = 0; mask < 16; mask++)
        table.blockOfMask[mask] = -1;
    if ((int) ops.postOps.size() != 3 * (S - 1) || (int) ops.parentOf.size() != 2 * S - 1)
        return false;
    std::vector<int> clade(2 * S - 1, 0);
    for (int x = 0; x < S; x++)
        clade[x] = 1 << x;
    for (int t = 0; t < S - 1; t++)
        clade[ops.postOps[3 * t]] = clade[ops.postOps[3 * t + 1]] | clade[ops.postOps[3 * t + 2]];
    int lump[2], n = 0;
    for (int t = 0; t < S - 2; t++)
        lump[n++] = clade[ops.postOps[3 * t]];
    if (lump[0] > lump[1])
        std::swap(lump[0], lump[1]);
    int keys[2] = { 0, 0 };
    for (int mask = 1; mask < 16; mask++) {
        int bits = 0;
        for (int x = 0; x < S; x++)
            if (mask & (1 << x))
                for (int m = ops.parentOf[x]; m >= 0; m = ops.parentOf[m])
                    bits |= 1 << (m - S);
        if (bits == (1 << (S - 1)) - 1)
            continue;
        int b = 0;
        while (b < table.blockCount && keys[b] != bits)
            b++;
        if (b == table.blockCount) {
            if (b == 2 || !hierarchicalBlockOf(ops, bits, table.blocks[b]))
                return false;
            keys[b] = bits;
            table.blockCount++;
        }
        table.blockOfMask[mask] = (signed char) b;
    }
    table.lumpKey = lump[0] * 16 + lump[1];
    table.valid = table.blockCount == 2;
    return table.valid;
}

inline void hierarchicalBlockRuns(const signed char* blockOfMask,
                                  const unsigned char* maskOfPattern,
                                  int start,
                                  int end,
                                  int align,
                                  int minRun,
                                  std::vector<HierarchicalRun>& out) {
    auto addM0 = [&](size_t first, int a, int b) {
        if (b <= a)
            return;
        if (out.size() > first && out.back().block < 0 && out.back().end == a)
            out.back().end = b;
        else
            out.push_back({ -1, a, b });
    };
    const size_t first = out.size();
    int k = start;
    while (k < end) {
        const int b = blockOfMask[maskOfPattern[k] & 15];
        int e = k + 1;
        while (e < end && blockOfMask[maskOfPattern[e] & 15] == b)
            e++;
        const int a0 = k == start ? start : (k + align - 1) / align * align;
        const int b0 = e == end ? end : e / align * align;
        if (b < 0 || b0 - a0 < minRun) {
            addM0(first, k, e);
        } else {
            addM0(first, k, a0);
            out.push_back({ b, a0, b0 });
            addM0(first, b0, e);
        }
        k = e;
    }
}

template <int Kind>
struct HierarchicalBlockKind;

template <>
struct HierarchicalBlockKind<1> {
    static constexpr int Sc = 3;
    static constexpr int Agg = 2;
    static constexpr int Extra = 1;
};

template <>
struct HierarchicalBlockKind<2> {
    static constexpr int Sc = 3;
    static constexpr int Agg = 1;
    static constexpr int Extra = 1;
};

template <>
struct HierarchicalBlockKind<3> {
    static constexpr int Sc = 2;
    static constexpr int Agg = 1;
    static constexpr int Extra = 2;
};

template <typename REALTYPE, int Sc>
inline void hierarchicalBlockCoef(const HierarchicalSlot<REALTYPE>& slot,
                                  int category,
                                  const HierarchicalBlock& block,
                                  const REALTYPE* pi,
                                  REALTYPE piAggregate,
                                  HierarchicalLaneCoef<REALTYPE, Sc>& c) {
    const int S = 4;
    const REALTYPE* H = slot.values.data() + (size_t) category * hierarchicalBlockLength(S);
    const REALTYPE* prZ0 = H + (S - 1);
    const REALTYPE* internal = slot.prZ0Internal.data() + (size_t) category * (S - 1);
    for (int i = 0; i < Sc; i++) {
        const int node = block.zNode[i];
        c.pi[i] = node < S ? pi[node] : piAggregate;
        c.z[i] = node < S ? prZ0[node] : internal[node - S];
    }
    for (int j = 0; j < Sc - 1; j++)
        c.h[j] = H[block.height[j]];
}

template <typename REALTYPE, int Sc>
inline void hierarchicalBlockTableRows(const REALTYPE* T, const HierarchicalBlock& block, REALTYPE* out) {
    const int width = 5;
    for (int i = 0; i < Sc; i++)
        for (int s = 0; s < width; s++)
            out[i * width + s] = T[block.row[i] * width + s];
}

template <typename REALTYPE, int Sc, int Agg, int Extra, bool Scaled>
BEAGLE_HIERARCHICAL_NOINLINE void hierarchicalBlockPair(const REALTYPE* const* L1_,
                                                        const HierarchicalLaneCoef<REALTYPE, Sc>& c1_,
                                                        const REALTYPE* const* L2_,
                                                        const HierarchicalLaneCoef<REALTYPE, Sc>& c2_,
                                                        REALTYPE* const* dest_,
                                                        const REALTYPE* invScale,
                                                        int k0,
                                                        int k1) {
    const HierarchicalLaneCoef<REALTYPE, Sc> c1 = c1_;
    const HierarchicalLaneCoef<REALTYPE, Sc> c2 = c2_;
    const REALTYPE* L1[Sc];
    const REALTYPE* L2[Sc];
    REALTYPE* dest[Sc + Extra];
    for (int x = 0; x < Sc; x++) {
        L1[x] = L1_[x];
        L2[x] = L2_[x];
    }
    for (int x = 0; x < Sc + Extra; x++)
        dest[x] = dest_[x];
    BEAGLE_HIERARCHICAL_LANE_LOOP
    for (int k = k0; k < k1; k++) {
        REALTYPE o1[Sc], o2[Sc];
        hierarchicalLane<REALTYPE, Sc, 0>(L1, c1, k, o1);
        hierarchicalLane<REALTYPE, Sc, 0>(L2, c2, k, o2);
        BEAGLE_HIERARCHICAL_UNROLL
        for (int x = 0; x < Sc; x++) {
            REALTYPE v = o1[x] * o2[x];
            if (Scaled)
                v = v * invScale[k];
            dest[x][k] = v;
            if (x == Agg) {
                BEAGLE_HIERARCHICAL_UNROLL
                for (int e = 0; e < Extra; e++)
                    dest[Sc + e][k] = v;
            }
        }
    }
}

template <typename REALTYPE, int Sc, int Agg, int Extra, bool Scaled>
BEAGLE_HIERARCHICAL_NOINLINE void hierarchicalBlockColPair(const REALTYPE* const* L1_,
                                                           const HierarchicalLaneCoef<REALTYPE, Sc>& c1_,
                                                           const int* states2,
                                                           const REALTYPE* T2,
                                                           REALTYPE* const* dest_,
                                                           const REALTYPE* invScale,
                                                           int k0,
                                                           int k1) {
    const int W = 5;
    const HierarchicalLaneCoef<REALTYPE, Sc> c1 = c1_;
    const REALTYPE* L1[Sc];
    REALTYPE* dest[Sc + Extra];
    for (int x = 0; x < Sc; x++)
        L1[x] = L1_[x];
    for (int x = 0; x < Sc + Extra; x++)
        dest[x] = dest_[x];
    BEAGLE_HIERARCHICAL_LANE_LOOP
    for (int k = k0; k < k1; k++) {
        REALTYPE o1[Sc];
        hierarchicalLane<REALTYPE, Sc, 0>(L1, c1, k, o1);
        const int s = states2[k];
        BEAGLE_HIERARCHICAL_UNROLL
        for (int x = 0; x < Sc; x++) {
            REALTYPE v = o1[x] * T2[x * W + s];
            if (Scaled)
                v = v * invScale[k];
            dest[x][k] = v;
            if (x == Agg) {
                BEAGLE_HIERARCHICAL_UNROLL
                for (int e = 0; e < Extra; e++)
                    dest[Sc + e][k] = v;
            }
        }
    }
}

template <typename REALTYPE, int Sc, int Agg, int Extra, bool Scaled>
BEAGLE_HIERARCHICAL_NOINLINE void hierarchicalBlockColColPair(const int* states1,
                                                              const REALTYPE* T1,
                                                              const int* states2,
                                                              const REALTYPE* T2,
                                                              REALTYPE* const* dest_,
                                                              const REALTYPE* invScale,
                                                              int k0,
                                                              int k1) {
    const int W = 5;
    REALTYPE* dest[Sc + Extra];
    for (int x = 0; x < Sc + Extra; x++)
        dest[x] = dest_[x];
    BEAGLE_HIERARCHICAL_LANE_LOOP
    for (int k = k0; k < k1; k++) {
        const int a = states1[k], b = states2[k];
        BEAGLE_HIERARCHICAL_UNROLL
        for (int x = 0; x < Sc; x++) {
            REALTYPE v = T1[x * W + a] * T2[x * W + b];
            if (Scaled)
                v = v * invScale[k];
            dest[x][k] = v;
            if (x == Agg) {
                BEAGLE_HIERARCHICAL_UNROLL
                for (int e = 0; e < Extra; e++)
                    dest[Sc + e][k] = v;
            }
        }
    }
}

}
}

#endif
