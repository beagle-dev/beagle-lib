/*
 * Copyright 2026 Phylogenetic Likelihood Working Group
 * This file is part of BEAGLE.
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 *
 * @brief The tree of a beagleCalculateEdgeHessian call, shared by the CPU and GPU implementations (internal, not
 * installed). HessianTopology.cpp is compiled into every plugin that uses it.
 */

#ifndef __HessianTopology__
#define __HessianTopology__

#include <vector>

#include "libhmsbeagle/beagle.h"

namespace beagle {

// Slots are the branches in DFS post-order, children taken in the order of their pre-order operations, so the subtree
// of slot x is the slot range [begin[x], x] and the subtree of a first child precedes that of its sibling.
struct HessianTopology {
    int m = 0;                          // branches = slots
    int rootPre = -1;                   // root prior buffer (the child1Partials that is never a destination)
    std::vector<int> rootChildren;      // slots of the root's children (one at a degree-2 root)
    std::vector<int> branch, post, pre, P, Q, begin, child1, child2;  // per slot; child = -1 if none
    std::vector<char> compact;          // per slot: the post buffer holds compact tip states
};

// What buildHessianTopology needs to know about an instance
class HessianTopologyPolicy {
public:
    virtual ~HessianTopologyPolicy() {}
    virtual int bufferCount() const = 0;
    virtual int matrixCount() const = 0;
    virtual bool isCompact(int buffer) const = 0;    // holds compact tip states (tested before hasPartials)
    virtual bool hasPartials(int buffer) const = 0;  // holds partials
    virtual bool matrixSet(int matrix) const = 0;    // has been written
    // P_x is the sibling operation's child2TransitionMatrix, and the sibling check compares post buffers only (GPU,
    // MANUAL transpose, padded S > 4, where op.child1TransitionMatrix names a transposed copy). Otherwise P_x is
    // op.child1TransitionMatrix and the sibling's child2TransitionMatrix must match it.
    virtual bool pFromSibling() const = 0;
};

// Builds t from the BOTTOM pre-order operations, checking every index and buffer: BEAGLE_SUCCESS, or
// BEAGLE_ERROR_OUT_OF_RANGE (t is then unspecified)
int buildHessianTopology(const HessianTopologyPolicy& policy,
                         const int* postBufferIndices,
                         const int* preBufferIndices,
                         const int* derivativeMatrixIndices,
                         int count,
                         const BeagleOperation* ops,
                         HessianTopology& t);

} // namespace beagle

#endif // __HessianTopology__
