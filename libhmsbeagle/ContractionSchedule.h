/*
 * ContractionSchedule.h
 *
 * Copyright 2026 Phylogenetic Likelihood Working Group
 * This file is part of BEAGLE.
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 *
 * TEST (BEAGLE_FLAG_PARALLELOPS_CONTRACT): reorders a post-order operation list by parallel tree contraction
 * (Miller and Reif 1985), after K. Collienne and D. Kuehnert, "Log(n) likelihood calculation with tree contraction".
 *
 * The dirty operations of one updatePartials call form a forest: an operation's child is either clean (a tip or a
 * partials buffer that no operation of the call writes) or dirty (the parent buffer of an earlier operation). The
 * schedule computes the same partials in O(log n) phases instead of the forest's height:
 *
 *   rake      a node whose dirty children are all complete is computed as usual (both children reached through
 *             their edge operators): a STEP_NODE.
 *   compress  a node m with one complete child a and one pending child c, below a parent p, is removed: c's edge
 *             operator becomes  E_c' = E_m diag(E_a L_a) E_c / sigma_m,  a per-pattern S x S composite (STEP_COMPRESS).
 *             Removed nodes are chosen alternately along each chain, so no two are adjacent.
 *   expand    after the root is complete, the removed nodes are filled in, last round first:
 *             L_m = (E_a L_a) o (E_c L_c) / sigma_m  with c's edge before m's removal (a STEP_NODE that reads sigma_m).
 *
 * Every node still gets exactly one scale factor per pattern (sigma_m for a removed node, written by its compress and
 * read by its expansion), so scale buffers and the cumulative scale buffer mean what they mean for the operations as
 * given. The schedule depends only on the buffer indices of the list, so a backend can cache it.
 *
 * Backend-independent: this header only reads operation lists.
 */

#ifndef __BEAGLE_CONTRACTION_SCHEDULE_H__
#define __BEAGLE_CONTRACTION_SCHEDULE_H__

#include <algorithm>
#include <vector>
#include <unordered_map>
#include <unordered_set>

namespace beagle {
namespace contraction {

enum EdgeKind {
    EDGE_MATRIX    = 0, // a transition-matrix buffer (per category, shared by all patterns)
    EDGE_COMPOSITE = 1  // a composite slot (per category and per pattern, S x S)
};

struct Edge {
    int kind;
    int index;
};

struct Input {
    int buffer; // a partials or tip-states buffer
    Edge edge;  // the operator that carries it to its current parent
};

enum StepKind {
    STEP_NODE     = 0, // dest partials = (E_0 L_0) o (E_1 L_1), scaled as scaleMode says
    STEP_COMPRESS = 1  // dest composite = top diag(E_0 L_0) child[1].edge, scaled as scaleMode says
};

enum ScaleMode {
    SCALE_NONE  = 0,
    SCALE_WRITE = 1, // rescale, store the factors in scaleIndex and add their logs to the cumulative buffer
    SCALE_READ  = 2  // divide by the factors stored in scaleIndex
};

struct Step {
    int kind;
    int op;         // the operation (node) this step belongs to
    int dest;       // STEP_NODE: a partials buffer; STEP_COMPRESS: a composite slot
    int scaleMode;
    int scaleIndex;
    Input child[2]; // STEP_COMPRESS: child[0] = the complete child a; child[1] = the pending child c and its edge
    Edge top;       // STEP_COMPRESS: the removed node's own edge to its parent
};

struct Schedule {
    std::vector<Step> steps;
    std::vector<int> phaseStart;   // phase p is steps[phaseStart[p], phaseStart[p + 1]); its steps are independent
    int compositeSlots = 0;        // composite slots needed (slots are reused once free)
    int compressCount  = 0;
    int rounds         = 0;
    int phaseCount() const { return phaseStart.empty() ? 0 : (int) phaseStart.size() - 1; }
};

/*
 * Builds the schedule for count operations of numOps ints each (BEAGLE_OP_COUNT layout: parent, write scale, read
 * scale, child 1, matrix 1, child 2, matrix 2). minChain 0 only rakes (the level schedule by height); otherwise
 * nodes are compressed on chains of at least minChain nodes (1: every chain, as Miller and Reif).
 * Returns false, with s empty, for a list contraction does not reorder: a degree-2 operation, a buffer written twice
 * or read by two operations, a buffer read before an operation of the list writes it, or a scale buffer written twice
 * or both written and read.
 */
inline bool buildSchedule(const int* ops, int count, int numOps, int minChain, Schedule& s) {
    s = Schedule();
    if (count <= 0)
        return false;

    std::unordered_map<int, int> writer;       // parent buffer -> operation
    std::unordered_set<int> cleanRead;         // buffers read before any operation of the list wrote them
    std::unordered_set<int> readOnce;          // dirty buffers already read
    std::unordered_set<int> scaleWritten, scaleRead;

    std::vector<int> curChild(2 * count, -1);  // dirty child node of each slot, -1 if clean
    std::vector<int> curParent(count, -1), curSlot(count, -1);
    std::vector<Edge> edge(count, Edge{EDGE_MATRIX, -1});

    for (int u = 0; u < count; u++) {
        const int* op = ops + u * numOps;
        const int parent = op[0];
        if (op[3] < 0 || op[5] < 0 || parent == op[3] || parent == op[5])
            return false;
        for (int k = 0; k < 2; k++) {
            const int child = op[3 + 2 * k];
            auto w = writer.find(child);
            if (w == writer.end()) {
                cleanRead.insert(child);
            } else {
                if (!readOnce.insert(child).second)
                    return false;
                const int v = w->second;
                curChild[2 * u + k] = v;
                curParent[v] = u;
                curSlot[v] = k;
                edge[v] = Edge{EDGE_MATRIX, op[4 + 2 * k]};
            }
        }
        if (cleanRead.count(parent) || !writer.emplace(parent, u).second)
            return false;
        if (op[1] >= 0) {
            if (!scaleWritten.insert(op[1]).second || scaleRead.count(op[1]))
                return false;
        } else if (op[2] >= 0) {
            if (scaleWritten.count(op[2]))
                return false;
            scaleRead.insert(op[2]);
        }
    }

    std::vector<char> done(count, 0), removed(count, 0), selected(count, 0);
    std::vector<int> pendingCount(count, 0);       // dirty children not yet complete
    std::vector<std::vector<Step> > expandByRound;
    std::vector<int> freeSlots, releaseAfterPhase, ready, nextReady, active;
    int nextSlot = 0;
    int remaining = count;

    for (int u = 0; u < count; u++) {
        pendingCount[u] = (curChild[2 * u] >= 0) + (curChild[2 * u + 1] >= 0);
        if (pendingCount[u] == 0)
            ready.push_back(u);
        active.push_back(u);
    }

    auto inputOf = [&](int u, int k) -> Input {
        const int v = curChild[2 * u + k];
        if (v < 0)
            return Input{ops[u * numOps + 3 + 2 * k], Edge{EDGE_MATRIX, ops[u * numOps + 4 + 2 * k]}};
        return Input{ops[v * numOps], edge[v]};
    };
    auto pending = [&](int u, int k) -> bool {
        const int v = curChild[2 * u + k];
        return v >= 0 && !done[v];
    };
    auto closePhase = [&](int begin) {
        if ((int) s.steps.size() > begin) {
            if (s.phaseStart.empty())
                s.phaseStart.push_back(begin);
            s.phaseStart.push_back((int) s.steps.size());
        }
    };

    // Phase k holds the compress steps of round k - 1 and the rake steps of round k: a compress reads complete
    // partials and edges, and writes the edge of a pending node, which no rake of the next round reads.
    std::vector<char> candidate(count, 0);
    std::vector<int> above(count, 0), below(count, 0);
    int begin = 0;
    while (remaining > 0) {
        if (ready.empty())
            return false; // not reached for a valid forest

        // rake: complete every node whose dirty children are complete
        std::sort(ready.begin(), ready.end());
        nextReady.clear();
        for (int u : ready) {
            const int* op = ops + u * numOps;
            Step st;
            st.kind = STEP_NODE;
            st.op = u;
            st.dest = op[0];
            st.scaleMode = op[1] >= 0 ? SCALE_WRITE : (op[2] >= 0 ? SCALE_READ : SCALE_NONE);
            st.scaleIndex = op[1] >= 0 ? op[1] : op[2];
            st.child[0] = inputOf(u, 0);
            st.child[1] = inputOf(u, 1);
            st.top = Edge{EDGE_MATRIX, -1};
            s.steps.push_back(st);
        }
        for (int u : ready) {
            done[u] = 1;
            const int p = curParent[u];
            if (p >= 0 && --pendingCount[p] == 0)
                nextReady.push_back(p);
        }
        remaining -= (int) ready.size();
        ready.swap(nextReady);
        closePhase(begin);
        begin = (int) s.steps.size();

        if (minChain > 0 && remaining > 0) {
            // compress: remove alternate nodes of each chain of at least minChain nodes that have one complete and
            // one pending child, skipping a node whose pending child completes in the next rake anyway. Operations
            // are in post-order, so a node's current parent has a larger index: going from the last to the first
            // visits each parent before its child, and from the first to the last each child before its parent.
            std::vector<Step> expand;
            size_t kept = 0;
            for (int u : active)
                if (!done[u] && !removed[u])
                    active[kept++] = u;
            active.resize(kept);
            for (int x = (int) active.size() - 1; x >= 0; x--) {
                const int u = active[x];
                candidate[u] = 0;
                selected[u] = 0;
                if (pendingCount[u] != 1 || curParent[u] < 0)
                    continue;
                const int c = curChild[2 * u + (pending(u, 0) ? 0 : 1)];
                if (pendingCount[c] == 0)
                    continue;
                candidate[u] = 1;
                above[u] = candidate[curParent[u]] ? above[curParent[u]] + 1 : 0;
            }
            for (int u : active) {
                if (!candidate[u])
                    continue;
                const int c = curChild[2 * u + (pending(u, 0) ? 0 : 1)];
                below[u] = candidate[c] ? below[c] + 1 : 0;
            }
            for (int x = (int) active.size() - 1; x >= 0; x--) {
                const int u = active[x];
                if (candidate[u] && above[u] + below[u] + 1 >= minChain && !selected[curParent[u]])
                    selected[u] = 1;
            }
            for (int x = (int) active.size() - 1; x >= 0; x--) {
                const int m = active[x];
                if (!selected[m])
                    continue;
                const int* op = ops + m * numOps;
                const int kp = pending(m, 0) ? 0 : 1; // the pending slot
                const int ka = 1 - kp;                // the complete (or clean) slot
                const int c = curChild[2 * m + kp];
                const int p = curParent[m];
                const int q = curSlot[m];

                int slot;
                if (!freeSlots.empty()) {
                    slot = freeSlots.back();
                    freeSlots.pop_back();
                } else {
                    slot = nextSlot++;
                }

                Step cs;
                cs.kind = STEP_COMPRESS;
                cs.op = m;
                cs.dest = slot;
                cs.scaleMode = op[1] >= 0 ? SCALE_WRITE : (op[2] >= 0 ? SCALE_READ : SCALE_NONE);
                cs.scaleIndex = op[1] >= 0 ? op[1] : op[2];
                cs.child[0] = inputOf(m, ka);
                cs.child[1] = inputOf(m, kp);
                cs.top = edge[m];
                s.steps.push_back(cs);

                Step es;
                es.kind = STEP_NODE;
                es.op = m;
                es.dest = op[0];
                es.scaleMode = cs.scaleMode == SCALE_NONE ? SCALE_NONE : SCALE_READ;
                es.scaleIndex = cs.scaleIndex;
                es.child[ka] = cs.child[0];
                es.child[kp] = cs.child[1]; // c with its edge before this removal
                es.top = Edge{EDGE_MATRIX, -1};
                expand.push_back(es);

                if (edge[m].kind == EDGE_COMPOSITE)
                    releaseAfterPhase.push_back(edge[m].index); // read only by this compress of m
                edge[c] = Edge{EDGE_COMPOSITE, slot};
                curParent[c] = p;
                curSlot[c] = q;
                curChild[2 * p + q] = c;
                removed[m] = 1;
                remaining--;
                s.compressCount++;
            }
            for (int slot : releaseAfterPhase)
                freeSlots.push_back(slot); // reused from the next phase on
            releaseAfterPhase.clear();
            if (!expand.empty())
                expandByRound.push_back(expand);
        }
        s.rounds++;
    }
    closePhase(begin);

    for (int r = (int) expandByRound.size() - 1; r >= 0; r--) {
        const int begin = (int) s.steps.size();
        s.steps.insert(s.steps.end(), expandByRound[r].begin(), expandByRound[r].end());
        closePhase(begin);
    }
    s.compositeSlots = nextSlot;
    return true;
}

} // namespace contraction
} // namespace beagle

#endif // __BEAGLE_CONTRACTION_SCHEDULE_H__
