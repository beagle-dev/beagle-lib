/*
 * trees.h
 *
 * Copyright 2026 Phylogenetic Likelihood Working Group
 * This file is part of BEAGLE.
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 *
 * Trees, post-order operation lists and an F81 model for contractiontest and contractiongpu.
 */

#ifndef CONTRACTIONTEST_TREES_H
#define CONTRACTIONTEST_TREES_H

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "libhmsbeagle/beagle.h"

namespace {

std::mt19937_64 gRng;

double uniform() { return std::uniform_real_distribution<double>(0.0, 1.0)(gRng); }
int uniformInt(int n) { return std::uniform_int_distribution<int>(0, n - 1)(gRng); }

// tips 0..n-1, internal nodes n..2n-2; parent[root] = -1; length[v] is the branch above v
struct Tree {
    int n = 0;
    int root = -1;
    std::vector<int> parent, left, right;
    std::vector<double> length;

    explicit Tree(int tips) : n(tips), parent(2 * tips - 1, -1), left(2 * tips - 1, -1),
                              right(2 * tips - 1, -1), length(2 * tips - 1, 0.0) {}

    void join(int v, int a, int b) {
        left[v] = a;
        right[v] = b;
        parent[a] = v;
        parent[b] = v;
    }

    int height(int v) const {
        return v < n ? 0 : 1 + std::max(height(left[v]), height(right[v]));
    }

    // post-order: children before parents
    void postOrder(int v, std::vector<int>& out) const {
        if (v < n)
            return;
        postOrder(left[v], out);
        postOrder(right[v], out);
        out.push_back(v);
    }
};

void randomLengths(Tree& t, double mean) {
    for (int v = 0; v < 2 * t.n - 1; v++)
        t.length[v] = (v == t.root ? 0.0 : mean * (0.2 + 1.6 * uniform()));
}

Tree pectinate(int n) {
    Tree t(n);
    int next = 2 * n - 2;
    t.join(next, n - 2, n - 1); // the deepest cherry
    int below = next--;
    for (int tip = n - 3; tip >= 0; tip--) {
        t.join(next, tip, below);
        below = next--;
    }
    t.root = below;
    randomLengths(t, 0.05);
    return t;
}

Tree balanced(int n) {
    Tree t(n);
    int next = n;
    std::function<int(int, int)> build = [&](int lo, int hi) -> int { // tips [lo, hi)
        if (hi - lo == 1)
            return lo;
        const int mid = lo + (hi - lo) / 2;
        const int a = build(lo, mid), b = build(mid, hi);
        const int v = next++;
        t.join(v, a, b);
        return v;
    };
    t.root = build(0, n);
    randomLengths(t, 0.05);
    return t;
}

// random joining (the Yule-Harding and coalescent topology distribution)
Tree randomJoining(int n) {
    Tree t(n);
    std::vector<int> lineages(n);
    for (int i = 0; i < n; i++)
        lineages[i] = i;
    int next = n;
    while (lineages.size() > 1) {
        const int i = uniformInt((int) lineages.size());
        std::swap(lineages[i], lineages.back());
        const int a = lineages.back();
        lineages.pop_back();
        const int j = uniformInt((int) lineages.size());
        const int b = lineages[j];
        t.join(next, a, b);
        lineages[j] = next++;
    }
    t.root = lineages[0];
    randomLengths(t, 0.05);
    return t;
}

// constant-size coalescent with tips sampled uniformly over span (in units of the population size): ladder-like
// trees for span >> 1, as in serially sampled viral phylodynamics
Tree serialCoalescent(int n, double span) {
    Tree t(n);
    std::vector<double> height(2 * n - 1, 0.0);
    std::vector<int> order(n);
    for (int i = 0; i < n; i++) {
        height[i] = span * uniform();
        order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&](int a, int b) { return height[a] < height[b]; });
    std::vector<int> active;
    size_t added = 0;
    double now = 0.0;
    int next = n;
    while (added < order.size() || active.size() > 1) {
        const double k = (double) active.size();
        const double wait = k >= 2 ? std::exponential_distribution<double>(k * (k - 1) / 2.0)(gRng) : INFINITY;
        if (added < order.size() && height[order[added]] <= now + wait) {
            now = height[order[added]];
            active.push_back(order[added++]);
            continue;
        }
        now += wait;
        const int i = uniformInt((int) active.size());
        std::swap(active[i], active.back());
        const int a = active.back();
        active.pop_back();
        const int j = uniformInt((int) active.size());
        height[next] = now;
        t.join(next, a, active[j]);
        active[j] = next++;
    }
    t.root = active[0];
    for (int v = 0; v < 2 * n - 1; v++)
        t.length[v] = (v == t.root ? 0.0 : 0.02 * (height[t.parent[v]] - height[v]) + 1e-4);
    return t;
}

// flu-like: a trunk of side clades, the latest clade (the highest tip numbers) the deepest. Clade sizes are 1 +
// geometric (mean about 4, at most 32), random joining within a clade, each clade joined to the trunk; the trunk is
// about n / 4 nodes deep. Branch lengths as the other shapes (mean 0.05).
Tree flu(int n) {
    Tree t(n);
    int next = n, tip = n; // tips are taken from the latest (n - 1) down
    auto size = [&]() {
        const int g = (int) std::floor(std::log(1.0 - uniform()) / std::log(0.75)); // geometric, mean 3
        return std::min(std::min(1 + g, 32), tip);
    };
    auto clade = [&](int count) {
        std::vector<int> lineages;
        for (int i = 0; i < count; i++)
            lineages.push_back(--tip);
        while (lineages.size() > 1) {
            const int i = uniformInt((int) lineages.size());
            std::swap(lineages[i], lineages.back());
            const int a = lineages.back();
            lineages.pop_back();
            const int j = uniformInt((int) lineages.size());
            t.join(next, a, lineages[j]);
            lineages[j] = next++;
        }
        return lineages[0];
    };
    int trunk = clade(size());
    while (tip > 0) {
        const int side = clade(size());
        t.join(next, side, trunk);
        trunk = next++;
    }
    t.root = trunk;
    randomLengths(t, 0.05);
    return t;
}

Tree makeTree(const std::string& shape, int n) {
    if (shape == "balanced")
        return balanced(n);
    if (shape == "pectinate")
        return pectinate(n);
    if (shape == "random")
        return randomJoining(n);
    if (shape == "serial")
        return serialCoalescent(n, 0.25 * n);
    if (shape == "flu")
        return flu(n);
    fprintf(stderr, "unknown tree shape %s (balanced, pectinate, random, serial, flu)\n", shape.c_str());
    exit(2);
}

// operations [parent, write, read, child 1, matrix 1, child 2, matrix 2]; matrix index = child node; internal node
// v uses scale buffer v - n
std::vector<int> operationsFor(const Tree& t, const std::vector<int>& nodes, int scaling) {
    std::vector<int> ops;
    for (int v : nodes) {
        const int scale = v - t.n;
        ops.insert(ops.end(), {v, scaling == 1 ? scale : BEAGLE_OP_NONE, scaling == 2 ? scale : BEAGLE_OP_NONE,
                               t.left[v], t.left[v], t.right[v], t.right[v]});
    }
    return ops;
}

std::vector<int> pathToRoot(const Tree& t, int v) {
    std::vector<int> nodes;
    for (int u = t.parent[v]; u >= 0; u = t.parent[u])
        nodes.push_back(u);
    return nodes;
}

// F81 with unequal frequencies: P_ij(t) = pi_j + (delta_ij - pi_j) exp(-beta t)
struct Model {
    int states, categories;
    std::vector<double> freqs, rates, weights;
    double beta;

    Model(int s, int c) : states(s), categories(c), freqs(s), rates(c), weights(c, 1.0 / c) {
        double sum = 0, sq = 0;
        for (double& f : freqs)
            sum += (f = 0.5 + uniform());
        for (double& f : freqs) {
            f /= sum;
            sq += f * f;
        }
        beta = 1.0 / (1.0 - sq);
        double mean = 0;
        for (int c2 = 0; c2 < c; c2++)
            mean += (rates[c2] = 0.2 + 2.0 * c2 + uniform());
        for (double& r : rates)
            r *= c / mean;
    }

    void matrices(double t, std::vector<double>& out) const {
        out.assign((size_t) categories * states * states, 0.0);
        for (int c = 0; c < categories; c++) {
            const double e = exp(-beta * t * rates[c]);
            for (int i = 0; i < states; i++)
                for (int j = 0; j < states; j++)
                    out[((size_t) c * states + i) * states + j] = freqs[j] + ((i == j ? 1.0 : 0.0) - freqs[j]) * e;
        }
    }
};

} // namespace

#endif // CONTRACTIONTEST_TREES_H
