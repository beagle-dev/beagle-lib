/*
 * Copyright 2026 Phylogenetic Likelihood Working Group
 * This file is part of BEAGLE.
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 *
 * @brief buildHessianTopology (HessianTopology.h)
 */

#include <cstddef>
#include <vector>

#include "libhmsbeagle/HessianTopology.h"

namespace beagle {

int buildHessianTopology(const HessianTopologyPolicy& policy,
                         const int* postBufferIndices,
                         const int* preBufferIndices,
                         const int* derivativeMatrixIndices,
                         int count,
                         const BeagleOperation* ops,
                         HessianTopology& t) {
    const int OOR = BEAGLE_ERROR_OUT_OF_RANGE;
    const int bufferCount = policy.bufferCount(), matrixCount = policy.matrixCount();
    const bool pFromSibling = policy.pFromSibling();
    auto badBuffer = [bufferCount](int b) { return b < 0 || b >= bufferCount; };
    auto badMatrix = [matrixCount](int x) { return x < 0 || x >= matrixCount; };

    // indices
    for (int b = 0; b < count; b++) {
        if (badBuffer(postBufferIndices[b]) || badBuffer(preBufferIndices[b]) || badMatrix(derivativeMatrixIndices[b]))
            return OOR;
    }
    for (int o = 0; o < count; o++) {
        const BeagleOperation& op = ops[o];
        if (badBuffer(op.destinationPartials) || badBuffer(op.child1Partials) || badMatrix(op.child1TransitionMatrix))
            return OOR;
        if (op.child2Partials != BEAGLE_OP_NONE && (badBuffer(op.child2Partials) || badMatrix(op.child2TransitionMatrix)))
            return OOR;
    }

    // branch of each pre and post buffer (both unique), operation of each branch
    std::vector<int> branchOfPre(bufferCount, -1), branchOfPost(bufferCount, -1);
    for (int b = 0; b < count; b++) {
        if (branchOfPre[preBufferIndices[b]] != -1 || branchOfPost[postBufferIndices[b]] != -1)
            return OOR;
        branchOfPre[preBufferIndices[b]] = b;
        branchOfPost[postBufferIndices[b]] = b;
    }
    std::vector<int> opOf(count, -1);
    for (int o = 0; o < count; o++) {
        const int b = branchOfPre[ops[o].destinationPartials];
        if (b == -1 || opOf[b] != -1)
            return OOR;
        opOf[b] = o;
    }

    // children of each branch (and of the root) in operation order
    std::vector<std::vector<int> > kids(count);
    std::vector<int> rootKids;
    int rootPre = -1;
    for (int o = 0; o < count; o++) {
        const int b = branchOfPre[ops[o].destinationPartials];
        const int parentPre = ops[o].child1Partials;
        if (branchOfPre[parentPre] != -1) {
            kids[branchOfPre[parentPre]].push_back(b);
        } else {
            if (rootPre != -1 && rootPre != parentPre)
                return OOR; // more than one root
            rootPre = parentPre;
            rootKids.push_back(b);
        }
    }
    if (rootPre == -1 || !policy.hasPartials(rootPre))
        return OOR;
    // one child: no sibling; two: each names the other's post buffer and (unless pFromSibling) the matrix of the
    // other's own branch
    auto kidsOk = [&](const std::vector<int>& ch) {
        if (ch.size() == 1)
            return ops[opOf[ch[0]]].child2Partials == BEAGLE_OP_NONE;
        if (ch.size() != 2)
            return false;
        for (int x = 0; x < 2; x++) {
            const BeagleOperation& op = ops[opOf[ch[x]]];
            const int sib = ch[1 - x];
            if (op.child2Partials != postBufferIndices[sib])
                return false;
            if (!pFromSibling && op.child2TransitionMatrix != ops[opOf[sib]].child1TransitionMatrix)
                return false;
        }
        return true;
    };
    if (!kidsOk(rootKids))
        return OOR;
    for (int b = 0; b < count; b++) {
        if (!kids[b].empty() && !kidsOk(kids[b]))
            return OOR;
    }

    // slots: iterative DFS post-order from the root's children (stack-safe on deep trees)
    std::vector<int> slotOf(count, -1), branchOfSlot, begin;
    branchOfSlot.reserve(count);
    begin.reserve(count);
    struct Frame { int b; size_t next; int begin; };
    std::vector<Frame> stack;
    for (size_t r = 0; r < rootKids.size(); r++) {
        stack.push_back({rootKids[r], 0, (int) branchOfSlot.size()});
        while (!stack.empty()) {
            Frame& f = stack.back();
            if (f.next < kids[f.b].size()) {
                const int c = kids[f.b][f.next++];
                if (slotOf[c] != -1 || (int) stack.size() > count)
                    return OOR; // a cycle
                stack.push_back({c, 0, (int) branchOfSlot.size()});
            } else {
                slotOf[f.b] = (int) branchOfSlot.size();
                begin.push_back(f.begin);
                branchOfSlot.push_back(f.b);
                stack.pop_back();
            }
        }
    }
    if ((int) branchOfSlot.size() != count)
        return OOR; // branches not reachable from the root

    // the sibling of each branch (-1 if none), for pFromSibling
    std::vector<int> siblingOf(count, -1);
    auto pair = [&](const std::vector<int>& ch) {
        if (ch.size() == 2) { siblingOf[ch[0]] = ch[1]; siblingOf[ch[1]] = ch[0]; }
    };
    pair(rootKids);
    for (int b = 0; b < count; b++) pair(kids[b]);

    const int m = count;
    t.m = m;
    t.rootPre = rootPre;
    t.rootChildren.clear();
    for (size_t r = 0; r < rootKids.size(); r++)
        t.rootChildren.push_back(slotOf[rootKids[r]]);
    t.branch = branchOfSlot;
    t.begin = begin;
    t.post.resize(m); t.pre.resize(m); t.P.resize(m); t.Q.resize(m);
    t.child1.assign(m, -1); t.child2.assign(m, -1); t.compact.assign(m, 0);
    for (int x = 0; x < m; x++) {
        const int b = branchOfSlot[x];
        t.post[x] = postBufferIndices[b];
        t.pre[x] = preBufferIndices[b];
        t.P[x] = (pFromSibling && siblingOf[b] != -1) ? ops[opOf[siblingOf[b]]].child2TransitionMatrix
                                                      : ops[opOf[b]].child1TransitionMatrix;
        t.Q[x] = derivativeMatrixIndices[b];
        if (!kids[b].empty()) t.child1[x] = slotOf[kids[b][0]];
        if (kids[b].size() == 2) t.child2[x] = slotOf[kids[b][1]];
        t.compact[x] = policy.isCompact(t.post[x]); // checked first, as upPartials does
        // internal nodes hold partials; every buffer read must be set
        if (t.child1[x] != -1 && (t.compact[x] || !policy.hasPartials(t.post[x])))
            return OOR;
        if (!t.compact[x] && !policy.hasPartials(t.post[x]))
            return OOR;
        if (!policy.hasPartials(t.pre[x]) || !policy.matrixSet(t.P[x]) || !policy.matrixSet(t.Q[x]))
            return OOR;
    }
    return BEAGLE_SUCCESS;
}

} // namespace beagle
