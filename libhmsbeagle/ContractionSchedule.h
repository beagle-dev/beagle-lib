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
 *             With partial rake (Collienne and Kuehnert's rake), every child is folded into its parent as soon as it is
 *             available (clean, or complete in an earlier phase), even while the parent's other child is pending: the
 *             parent's buffer first holds h = E_a L_a (a STEP_HALF), and the node completes when its last child is
 *             folded in place, L = h o (E_c L_c) (a STEP_NODE whose first child is the node's own buffer through
 *             EDGE_IDENTITY). Compress and expansion then read h instead of computing E_a L_a again. A node still
 *             completes in the phase its last child allows, so the phases are the same; the work moves earlier.
 *   compress  a node m with one complete child a and one pending child c, below a parent p, is removed: c's edge
 *             operator becomes  E_c' = E_m diag(E_a L_a) E_c / sigma_m,  a per-pattern S x S composite (STEP_COMPRESS).
 *             Removed nodes are chosen alternately along each chain, so no two are adjacent.
 *   expand    after the root is complete, the removed nodes are filled in, last round first:
 *             L_m = (E_a L_a) o (E_c L_c) / sigma_m  with c's edge before m's removal (a STEP_NODE that reads sigma_m).
 *             Only on request (expand): without it a removed node's buffer is left as it is (with partial rake, h), so
 *             only the root and the nodes that were not removed hold their partials; Schedule::removed lists the others.
 *
 * Every node still gets exactly one scale factor per pattern (sigma_m for a removed node, written by its compress and
 * read by its expansion), so scale buffers and the cumulative scale buffer mean what they mean for the operations as
 * given. The schedule depends only on the shape of the forest, so Scheduler keeps it between calls.
 *
 * Backend-independent: this header only reads operation lists.
 */

#ifndef __BEAGLE_CONTRACTION_SCHEDULE_H__
#define __BEAGLE_CONTRACTION_SCHEDULE_H__

#include <algorithm>
#include <cstddef>
#include <vector>

namespace beagle {
namespace contraction {

enum EdgeKind {
    EDGE_MATRIX    = 0, // a transition-matrix buffer (per category, shared by all patterns)
    EDGE_COMPOSITE = 1, // a composite slot (per category and per pattern, S x S)
    EDGE_IDENTITY  = 2  // none: the input's partials as they are (partial rake: a node's own h)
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
    STEP_COMPRESS = 1, // dest composite = top diag(E_0 L_0) child[1].edge, scaled as scaleMode says
    STEP_HALF     = 2  // dest partials = E_0 L_0, not scaled (partial rake; child[1] is not used)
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
    int halfCount      = 0;
    int rounds         = 0;
    std::vector<int> removed;      // the operations (positions in the list) compress removed; without expansion their
                                   // buffers do not hold their partials
    int phaseCount() const { return phaseStart.empty() ? 0 : (int) phaseStart.size() - 1; }
};

/*
 * Schedules the operation lists of successive updatePartials calls. Construct one per instance and call update on every
 * call: it validates the list, and rebuilds the schedule only when the shape of the dirty forest differs from the
 * previous call's (which operation reads which operation's result, in which child slot). BEAST flips the buffers an
 * operation writes from call to call, which changes every index and not the shape; the steps are bound to the list's
 * own buffer indices on every call.
 *
 * ops holds count operations of numOps ints each (BEAGLE_OP_COUNT layout: parent, write scale, read scale, child 1,
 * matrix 1, child 2, matrix 2). minChain 0 only rakes (the level schedule by height); otherwise nodes are compressed
 * on chains of at least minChain nodes (1: every chain, as Miller and Reif). expand: fill in the removed nodes at the
 * end; partial: partial rake (above).
 * update returns false, with s empty, for a list contraction does not reorder: a degree-2 operation, a buffer written
 * twice or read by two operations, a buffer read before an operation of the list writes it, or a scale buffer written
 * twice or both written and read.
 */
class Scheduler {
public:
    bool update(const int* ops, int count, int numOps, int minChain, Schedule& s, bool expand = true,
                bool partial = false) {
        if (readList(ops, count, numOps)) {
            if (fMinChain != minChain || fExpand != expand || fPartial != partial || fShape != fLinks) {
                fShape = fLinks;
                fMinChain = minChain;
                fExpand = expand;
                fPartial = partial;
                fValid = plan(count, minChain);
                fBuilds++;
            }
            if (fValid) {
                bind(ops, numOps, s);
                return true;
            }
        }
        s = Schedule();
        return false;
    }

    // how many schedules were built (the other calls re-bound the last one)
    long builds() const { return fBuilds; }

private:
    // a buffer or matrix is named by its place in the operation list, which does not change when the buffers flip
    struct PlanEdge {
        int kind;       // EdgeKind
        int op, slot;   // EDGE_MATRIX: the matrix of child slot of operation op; EDGE_COMPOSITE: op is the slot
    };
    struct PlanInput {
        int op, slot;   // slot < 0: the parent buffer of operation op, else the child buffer in slot of op
        PlanEdge edge;
    };
    struct PlanStep {
        int kind, op;
        int slot;       // STEP_COMPRESS: the composite slot it writes
        bool expand;    // STEP_NODE of a removed node: reads the factors its compress wrote
        PlanInput child[2];
        PlanEdge top;
    };
    struct BufferMark {
        unsigned written = 0, clean = 0, read = 0;   // epoch of this buffer's last write, clean read and dirty read
        int op = 0;                                  // the operation that wrote it
    };
    struct ScaleMark {
        unsigned written = 0, read = 0;
    };

    unsigned fEpoch = 0;
    std::vector<BufferMark> fBuffers;
    std::vector<ScaleMark> fScales;
    std::vector<int> fLinks;    // per operation and child slot: the operation that computes the child, or -1 (clean)
    std::vector<int> fShape;    // the links fPlan was built for
    int fMinChain = -1;
    bool fExpand = true, fPartial = false;
    bool fValid = false;
    long fBuilds = 0;

    std::vector<PlanStep> fPlan;
    std::vector<int> fPhaseStart;
    std::vector<int> fRemovedOps;
    int fSlots = 0, fCompress = 0, fHalves = 0, fRounds = 0;

    // working storage, kept between builds
    std::vector<int> wChild, wParent, wSlot, wPending, wAbove, wBelow, wFree, wRelease, wReady, wNextReady, wActive;
    std::vector<PlanEdge> wEdge;
    std::vector<char> wDone, wRemoved, wSelected, wCandidate, wFolded;   // wFolded: per child slot (partial rake)
    std::vector<PlanStep> wExpand;
    std::vector<int> wExpandStart;

    BufferMark& mark(int buffer) {
        if (buffer >= (int) fBuffers.size())
            fBuffers.resize(std::max((size_t) buffer + 1, 2 * fBuffers.size()));
        return fBuffers[buffer];
    }

    // validates the list and fills fLinks
    bool readList(const int* ops, int count, int numOps) {
        if (count <= 0)
            return false;
        if (++fEpoch == 0) {   // wrapped: the marks of 2^32 calls ago
            std::fill(fBuffers.begin(), fBuffers.end(), BufferMark());
            std::fill(fScales.begin(), fScales.end(), ScaleMark());
            fEpoch = 1;
        }
        fLinks.resize(2 * (size_t) count);
        for (int u = 0; u < count; u++) {
            const int* op = ops + (size_t) u * numOps;
            const int parent = op[0];
            if (parent < 0 || op[3] < 0 || op[5] < 0 || parent == op[3] || parent == op[5])
                return false;
            for (int k = 0; k < 2; k++) {
                BufferMark& m = mark(op[3 + 2 * k]);
                if (m.written != fEpoch) {
                    m.clean = fEpoch;
                    fLinks[2 * u + k] = -1;
                } else {
                    if (m.read == fEpoch)
                        return false;
                    m.read = fEpoch;
                    fLinks[2 * u + k] = m.op;
                }
            }
            BufferMark& m = mark(parent);
            if (m.clean == fEpoch || m.written == fEpoch)
                return false;
            m.written = fEpoch;
            m.op = u;
            const int scale = op[1] >= 0 ? op[1] : op[2];
            if (scale >= 0) {
                if (scale >= (int) fScales.size())
                    fScales.resize(std::max((size_t) scale + 1, 2 * fScales.size()));
                ScaleMark& sm = fScales[scale];
                if (op[1] >= 0) {
                    if (sm.written == fEpoch || sm.read == fEpoch)
                        return false;
                    sm.written = fEpoch;
                } else {
                    if (sm.written == fEpoch)
                        return false;
                    sm.read = fEpoch;
                }
            }
        }
        return true;
    }

    PlanInput inputOf(int u, int k) const {
        const int v = wChild[2 * u + k];
        if (v < 0)
            return PlanInput{u, k, PlanEdge{EDGE_MATRIX, u, k}};
        return PlanInput{v, -1, wEdge[v]};
    }

    // node u's own buffer as it is: the h its folded children left there (partial rake)
    static PlanInput ownHalf(int u) {
        return PlanInput{u, -1, PlanEdge{EDGE_IDENTITY, -1, -1}};
    }

    bool available(int u, int k) const {
        const int v = wChild[2 * u + k];
        return v < 0 || wDone[v];
    }

    bool pending(int u, int k) const {
        const int v = wChild[2 * u + k];
        return v >= 0 && !wDone[v];
    }

    void closePhase(int begin) {
        if ((int) fPlan.size() > begin) {
            if (fPhaseStart.empty())
                fPhaseStart.push_back(begin);
            fPhaseStart.push_back((int) fPlan.size());
        }
    }

    // the schedule of a forest of count operations with links fShape, as steps over positions in the list
    bool plan(int count, int minChain) {
        const bool partial = fPartial, expandRemoved = fExpand;
        fPlan.clear();
        fPhaseStart.clear();
        fSlots = fCompress = fHalves = fRounds = 0;
        fRemovedOps.clear();
        wChild = fShape;
        wParent.assign(count, -1);
        wSlot.assign(count, -1);
        wEdge.assign(count, PlanEdge{EDGE_MATRIX, -1, -1});
        wDone.assign(count, 0);
        wRemoved.assign(count, 0);
        wSelected.assign(count, 0);
        wCandidate.assign(count, 0);
        wFolded.assign(2 * (size_t) count, 0);
        wPending.resize(count);   // dirty children not yet complete
        wAbove.resize(count);
        wBelow.resize(count);
        wFree.clear();
        wRelease.clear();
        wReady.clear();
        wActive.clear();
        wExpand.clear();
        wExpandStart.assign(1, 0);
        int remaining = count;

        for (int u = 0; u < count; u++) {
            for (int k = 0; k < 2; k++) {
                const int v = wChild[2 * u + k];
                if (v >= 0) {
                    wParent[v] = u;
                    wSlot[v] = k;
                    wEdge[v] = PlanEdge{EDGE_MATRIX, u, k};
                }
            }
            wPending[u] = (wChild[2 * u] >= 0) + (wChild[2 * u + 1] >= 0);
            if (wPending[u] == 0)
                wReady.push_back(u);
            wActive.push_back(u);
        }

        // Phase k holds the compress steps of round k - 1 and the rake steps of round k: a compress reads complete
        // partials and edges, and writes the edge of a pending node, which no rake of the next round reads.
        int begin = 0;
        while (remaining > 0) {
            if (wReady.empty())
                return false; // not reached for a valid forest

            // rake: complete every node whose dirty children are complete
            std::sort(wReady.begin(), wReady.end());
            wNextReady.clear();
            for (int u : wReady) {
                PlanStep st;
                st.kind = STEP_NODE;
                st.op = u;
                st.slot = -1;
                st.expand = false;
                const int folded = wFolded[2 * u] ? 0 : (wFolded[2 * u + 1] ? 1 : -1);
                if (folded < 0) {
                    st.child[0] = inputOf(u, 0);
                    st.child[1] = inputOf(u, 1);
                } else {   // the last child into h, in place
                    st.child[0] = ownHalf(u);
                    st.child[1] = inputOf(u, 1 - folded);
                }
                st.top = PlanEdge{EDGE_MATRIX, -1, -1};
                fPlan.push_back(st);
            }
            // partial rake: fold every other available child into its pending parent (h = E_a L_a)
            if (partial) {
                for (int u : wActive) {
                    if (wDone[u] || wRemoved[u] || wPending[u] == 0)
                        continue;
                    for (int k = 0; k < 2; k++) {
                        if (wFolded[2 * u + k] || !available(u, k) || wFolded[2 * u + 1 - k])
                            continue;
                        PlanStep st;
                        st.kind = STEP_HALF;
                        st.op = u;
                        st.slot = -1;
                        st.expand = false;
                        st.child[0] = inputOf(u, k);
                        st.child[1] = inputOf(u, k);   // not read
                        st.top = PlanEdge{EDGE_MATRIX, -1, -1};
                        fPlan.push_back(st);
                        wFolded[2 * u + k] = 1;
                        fHalves++;
                    }
                }
            }
            for (int u : wReady) {
                wDone[u] = 1;
                const int p = wParent[u];
                if (p >= 0 && --wPending[p] == 0)
                    wNextReady.push_back(p);
            }
            remaining -= (int) wReady.size();
            wReady.swap(wNextReady);
            closePhase(begin);
            begin = (int) fPlan.size();

            if (minChain > 0 && remaining > 0)
                compress(minChain, remaining);
            fRounds++;
        }
        closePhase(begin);

        for (int r = (int) wExpandStart.size() - 2; expandRemoved && r >= 0; r--) {
            const int first = (int) fPlan.size();
            fPlan.insert(fPlan.end(), wExpand.begin() + wExpandStart[r], wExpand.begin() + wExpandStart[r + 1]);
            closePhase(first);
        }
        return true;
    }

    // compress: remove alternate nodes of each chain of at least minChain nodes that have one complete and one pending
    // child, skipping a node whose pending child completes in the next rake anyway. Operations are in post-order, so a
    // node's current parent has a larger index: going from the last to the first visits each parent before its child,
    // and from the first to the last each child before its parent.
    void compress(int minChain, int& remaining) {
        size_t kept = 0;
        for (int u : wActive)
            if (!wDone[u] && !wRemoved[u])
                wActive[kept++] = u;
        wActive.resize(kept);
        for (int x = (int) wActive.size() - 1; x >= 0; x--) {
            const int u = wActive[x];
            wCandidate[u] = 0;
            wSelected[u] = 0;
            if (wPending[u] != 1 || wParent[u] < 0)
                continue;
            const int c = wChild[2 * u + (pending(u, 0) ? 0 : 1)];
            if (wPending[c] == 0)
                continue;
            wCandidate[u] = 1;
            wAbove[u] = wCandidate[wParent[u]] ? wAbove[wParent[u]] + 1 : 0;
        }
        for (int u : wActive) {
            if (!wCandidate[u])
                continue;
            const int c = wChild[2 * u + (pending(u, 0) ? 0 : 1)];
            wBelow[u] = wCandidate[c] ? wBelow[c] + 1 : 0;
        }
        for (int x = (int) wActive.size() - 1; x >= 0; x--) {
            const int u = wActive[x];
            if (wCandidate[u] && wAbove[u] + wBelow[u] + 1 >= minChain && !wSelected[wParent[u]])
                wSelected[u] = 1;
        }
        for (int x = (int) wActive.size() - 1; x >= 0; x--) {
            const int m = wActive[x];
            if (!wSelected[m])
                continue;
            const int kp = pending(m, 0) ? 0 : 1; // the pending slot
            const int ka = 1 - kp;                // the complete (or clean) slot
            const int c = wChild[2 * m + kp];
            const int p = wParent[m];
            const int q = wSlot[m];

            int slot;
            if (!wFree.empty()) {
                slot = wFree.back();
                wFree.pop_back();
            } else {
                slot = fSlots++;
            }

            // with partial rake the complete child is already in m's buffer as h, unless it completed in the rake just
            // made (its fold would be in the same phase as this compress): then E_a L_a is computed here, as without
            const bool half = wFolded[2 * m + ka] != 0;
            PlanStep cs;
            cs.kind = STEP_COMPRESS;
            cs.op = m;
            cs.slot = slot;
            cs.expand = false;
            cs.child[0] = half ? ownHalf(m) : inputOf(m, ka);
            cs.child[1] = inputOf(m, kp);
            cs.top = wEdge[m];
            fPlan.push_back(cs);

            PlanStep es;
            es.kind = STEP_NODE;
            es.op = m;
            es.slot = -1;
            es.expand = true;
            es.child[half ? 0 : ka] = cs.child[0];
            es.child[half ? 1 : kp] = cs.child[1]; // c with its edge before this removal
            es.top = PlanEdge{EDGE_MATRIX, -1, -1};
            wExpand.push_back(es);
            fRemovedOps.push_back(m);

            if (wEdge[m].kind == EDGE_COMPOSITE)
                wRelease.push_back(wEdge[m].op); // read only by this compress of m
            wEdge[c] = PlanEdge{EDGE_COMPOSITE, slot, -1};
            wParent[c] = p;
            wSlot[c] = q;
            wChild[2 * p + q] = c;
            wRemoved[m] = 1;
            remaining--;
            fCompress++;
        }
        for (int slot : wRelease)
            wFree.push_back(slot); // reused from the next phase on
        wRelease.clear();
        if ((int) wExpand.size() > wExpandStart.back())
            wExpandStart.push_back((int) wExpand.size());
    }

    // the plan's steps with the buffers, matrices and scale factors of this list
    void bind(const int* ops, int numOps, Schedule& s) const {
        auto edgeOf = [&](const PlanEdge& e) -> Edge {
            if (e.kind == EDGE_COMPOSITE)
                return Edge{EDGE_COMPOSITE, e.op};
            if (e.kind == EDGE_IDENTITY)
                return Edge{EDGE_IDENTITY, -1};
            return Edge{EDGE_MATRIX, e.op < 0 ? -1 : ops[(size_t) e.op * numOps + 4 + 2 * e.slot]};
        };
        auto inputOfStep = [&](const PlanInput& x) -> Input {
            const int* op = ops + (size_t) x.op * numOps;
            return Input{x.slot < 0 ? op[0] : op[3 + 2 * x.slot], edgeOf(x.edge)};
        };
        s.phaseStart = fPhaseStart;
        s.compositeSlots = fSlots;
        s.compressCount = fCompress;
        s.halfCount = fHalves;
        s.rounds = fRounds;
        s.removed = fRemovedOps;
        s.steps.resize(fPlan.size());
        for (size_t i = 0; i < fPlan.size(); i++) {
            const PlanStep& p = fPlan[i];
            const int* op = ops + (size_t) p.op * numOps;
            Step& st = s.steps[i];
            st.kind = p.kind;
            st.op = p.op;
            st.dest = p.kind == STEP_COMPRESS ? p.slot : op[0];
            st.scaleMode = op[1] >= 0 ? (p.expand ? SCALE_READ : SCALE_WRITE) : (op[2] >= 0 ? SCALE_READ : SCALE_NONE);
            st.scaleIndex = op[1] >= 0 ? op[1] : op[2];
            if (p.kind == STEP_HALF)   // h is never scaled: the step that completes or removes the node is
                st.scaleMode = SCALE_NONE;
            st.child[0] = inputOfStep(p.child[0]);
            st.child[1] = inputOfStep(p.child[1]);
            st.top = edgeOf(p.top);
        }
    }
};

// one list, scheduled once
inline bool buildSchedule(const int* ops, int count, int numOps, int minChain, Schedule& s, bool expand = true,
                          bool partial = false) {
    Scheduler scheduler;
    return scheduler.update(ops, count, numOps, minChain, s, expand, partial);
}

} // namespace contraction
} // namespace beagle

#endif // __BEAGLE_CONTRACTION_SCHEDULE_H__
