// hessiantest: oracle tests for the branch-length Hessian of log L on the CPU implementations (HESSIAN_PLAN.md, Phase 0(a)).
//
// This phase needs no Hessian API. On today's library it checks that independent references agree:
//   R1  host brute force by edge substitution (P_i -> Q_i P_i, P_j -> Q_j P_j, i == j: Q_i^2 P_i), host expm;
//   R2  central differences of beagleCalculateEdgeDerivatives' gradient over branch lengths;
//   R3  exact diagonal from existing kernels: outSum(r^2 Q^2) - outSumSquared(r Q);
//   R4  BEAGLE's gradient against central differences of the root log likelihood;
//   R5  the Hessian algorithm (note section 5.3, Algorithms 3-4) run on the host from BEAGLE's STORED post- and
//       pre-order partials, transition and differential matrices, fetched through the public API only. The rescaling
//       factor of every node is recovered as rho_k = <p_k, q_k> / <z_c1 o z_c2, q_k>, so no scale buffer is read.
// Every run also calls the library's beagleCalculateEdgeHessian and compares it against R5 and R1. The API contract
// (each error code, outputs untouched after an error, spectral refusal, underflow on a deep ladder without pre-order
// rescaling) is checked at the end.
//
// Covered: the six dense CPU classes (implName asserted), scaling none / MANUAL RAW and LOG (with and without pre-order
// rescaling) / ALWAYS / AUTO / DYNAMIC, dirty-path second evaluations, shuffled buffer and matrix indices, compact tips
// with missing states (also where every pre-order partial has q[0] = 0, with dense host-set transition matrices),
// tiny partials tips, an all-missing column, a zero pattern weight, a rate-0 and a weight-0
// category, reversible and non-reversible Q, degree-2 nodes (also at the root), N = 1 and N = 2, CPU threads, and a deep
// tree whose unscaled likelihood underflows. Known library bugs are avoided (HESSIAN_PLAN.md section 8):
// threaded AUTO (#6), threaded ALWAYS / DYNAMIC log L (#7), DYNAMIC with write = NONE (#8).
//
// Random numbers come from splitmix64, so every platform tests identical data. Every metric is NaN-safe: a non-finite
// value counts as an infinite error.
//
// Usage: hessiantest [-v] [--gpu N]   (-v prints every run, not only failures; --gpu N runs only the GPU tests,
//                                      on resource N)
// Exit: 0 pass, 1 failure, 77 no CPU instance could be created (skipped).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <vector>

#include "libhmsbeagle/beagle.h"

namespace {

typedef std::vector<double> Vec;
const double kPi = 3.14159265358979323846;
bool gVerbose = false;
bool gBig = false;     // -big: the large timed problems (bigTests)
bool gBench = false;   // -bench: the timing table (benchTests)
int gGpuResource = -1; // --gpu N: only the GPU tests, on resource N
int gBeagleErrors = 0;

int chk(int rc, const char* what) {
    if (rc < 0) { ++gBeagleErrors; if (gVerbose) fprintf(stderr, "  BEAGLE error %d in %s\n", rc, what); }
    return rc;
}

// ---------------------------------------------------------------------------------------------------------------------
// portable random numbers (splitmix64)
// ---------------------------------------------------------------------------------------------------------------------
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uniform(double a, double b) { return a + (b - a) * std::ldexp((double) (next() >> 11), -53); }
    int below(int n) { return (int) (next() % (uint64_t) n); }
    template <class T> void shuffle(std::vector<T>& v) {
        for (int i = (int) v.size() - 1; i > 0; --i) std::swap(v[i], v[below(i + 1)]);
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// models and host linear algebra
// ---------------------------------------------------------------------------------------------------------------------
struct Model {
    int S = 0;
    bool complexEigen = false;
    Vec Q;                 // S x S row-major, Q[i*S+j] = rate i -> j
    Vec rootFreqs;         // root distribution
    Vec evec, ivec, eval;  // BEAGLE eigen system (eval has 2S entries when complexEigen)
    bool direct = false;   // no eigen system: transition matrices are computed on the host and set densely
};

void jacobi(Vec& a, int n, Vec& v, Vec& d) {
    v.assign(n * n, 0.0);
    for (int i = 0; i < n; ++i) v[i * n + i] = 1.0;
    for (int sweep = 0; sweep < 100; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < n; ++p) for (int q = p + 1; q < n; ++q) off += a[p * n + q] * a[p * n + q];
        if (off < 1e-30) break;
        for (int p = 0; p < n; ++p) for (int q = p + 1; q < n; ++q) {
            if (std::fabs(a[p * n + q]) < 1e-300) continue;
            const double theta = (a[q * n + q] - a[p * n + p]) / (2.0 * a[p * n + q]);
            const double t = (theta >= 0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
            const double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
            for (int k = 0; k < n; ++k) { const double x = a[k*n+p], y = a[k*n+q]; a[k*n+p] = c*x - s*y; a[k*n+q] = s*x + c*y; }
            for (int k = 0; k < n; ++k) { const double x = a[p*n+k], y = a[q*n+k]; a[p*n+k] = c*x - s*y; a[q*n+k] = s*x + c*y; }
            for (int k = 0; k < n; ++k) { const double x = v[k*n+p], y = v[k*n+q]; v[k*n+p] = c*x - s*y; v[k*n+q] = s*x + c*y; }
        }
    }
    d.resize(n);
    for (int i = 0; i < n; ++i) d[i] = a[i * n + i];
}

// reversible Q (GTR-like) with its stationary distribution at the root
Model randomReversible(Rng& rng, int n) {
    Model m; m.S = n;
    Vec pi(n); double sum = 0.0;
    for (auto& p : pi) { p = rng.uniform(0.5, 1.5); sum += p; }
    for (auto& p : pi) p /= sum;
    Vec r(n * n, 0.0), q(n * n, 0.0);
    for (int i = 0; i < n; ++i) for (int j = i + 1; j < n; ++j) r[i*n+j] = r[j*n+i] = rng.uniform(0.5, 1.5);
    double rate = 0.0;
    for (int i = 0; i < n; ++i) {
        double row = 0.0;
        for (int j = 0; j < n; ++j) if (i != j) { q[i*n+j] = r[i*n+j] * pi[j]; row += q[i*n+j]; }
        q[i*n+i] = -row; rate += pi[i] * row;
    }
    for (auto& x : q) x /= rate;
    Vec b(n * n), uvec, d;
    for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) b[i*n+j] = std::sqrt(pi[i]) * q[i*n+j] / std::sqrt(pi[j]);
    jacobi(b, n, uvec, d);
    m.evec.resize(n * n); m.ivec.resize(n * n);
    for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) {
        m.evec[i*n+j] = uvec[i*n+j] / std::sqrt(pi[i]);
        m.ivec[i*n+j] = uvec[j*n+i] * std::sqrt(pi[j]);
    }
    m.eval = d; m.Q = q; m.rootFreqs = pi;
    return m;
}

// asymmetric circulant Q[j][(j+k)%n] = r[k] (complex-conjugate eigenvalue pairs, EIGEN_COMPLEX); the root
// distribution is random, deliberately not the (uniform) stationary one
Model randomCirculant(Rng& rng, int n) {
    Model m; m.S = n; m.complexEigen = true;
    Vec r(n, 0.0); double sum = 0.0;
    for (int k = 1; k < n; ++k) { r[k] = rng.uniform(0.5, 1.5); sum += r[k]; }
    for (auto& x : r) x /= sum;
    m.Q.assign(n * n, 0.0);
    for (int j = 0; j < n; ++j) { for (int k = 1; k < n; ++k) m.Q[j*n + (j+k)%n] += r[k]; m.Q[j*n+j] = -1.0; }
    const double w = 2.0 * kPi / n; const bool even = (n % 2 == 0); const int pairs = even ? n/2 - 1 : (n-1)/2;
    m.evec.assign(n*n, 0.0); m.ivec.assign(n*n, 0.0); m.eval.assign(2*n, 0.0);
    for (int j = 0; j < n; ++j) { m.evec[j*n] = 1.0 / n; m.ivec[j] = 1.0; }
    for (int p = 1; p <= pairs; ++p) {
        const int re = 2*p - 1, im = 2*p; const double theta = w * p;
        double a = 0.0, b = 0.0;
        for (int k = 1; k < n; ++k) { a += r[k] * (std::cos(theta*k) - 1.0); b += r[k] * std::sin(theta*k); }
        m.eval[re] = a; m.eval[n+re] = b; m.eval[im] = a; m.eval[n+im] = -b;
        for (int j = 0; j < n; ++j) {
            m.evec[j*n+re] = std::cos(theta*j) / n; m.evec[j*n+im] = std::sin(theta*j) / n;
            m.ivec[re*n+j] = 2.0 * std::cos(theta*j); m.ivec[im*n+j] = 2.0 * std::sin(theta*j);
        }
    }
    if (even) {
        const int last = n - 1; double a = 0.0;
        for (int k = 1; k < n; ++k) a += r[k] * (((k % 2 == 0) ? 1.0 : -1.0) - 1.0);
        m.eval[last] = a;
        for (int j = 0; j < n; ++j) { const double s = (j % 2 == 0) ? 1.0 : -1.0; m.evec[j*n+last] = s / n; m.ivec[last*n+j] = s; }
    }
    m.rootFreqs.resize(n); sum = 0.0;
    for (auto& p : m.rootFreqs) { p = rng.uniform(0.5, 1.5); sum += p; }
    for (auto& p : m.rootFreqs) p /= sum;
    return m;
}

// state 0 is unreachable: nothing moves into it (column 0 of Q is zero off the diagonal) and the root frequency of
// state 0 is 0, so every pre-order partial has q[0] = 0. A missing compact state then divided 0 by q[0] in the
// tip-branch gradient (HESSIAN_PLAN.md section 8 #1). States 1..S-1 follow a reversible Q with its stationary root.
Model unreachableState0(Rng& rng, int n) {
    const Model base = randomReversible(rng, n - 1);
    Model m; m.S = n; m.direct = true;
    m.Q.assign(n * n, 0.0); m.rootFreqs.assign(n, 0.0);
    double out = 0.0;
    for (int j = 1; j < n; ++j) { m.Q[j] = rng.uniform(0.1, 0.5); out += m.Q[j]; }
    m.Q[0] = -out;
    for (int a = 1; a < n; ++a) {
        for (int b = 1; b < n; ++b) m.Q[a * n + b] = base.Q[(a - 1) * (n - 1) + (b - 1)];
        m.rootFreqs[a] = base.rootFreqs[a - 1];
    }
    return m;
}

Vec matmul(const Vec& a, const Vec& b, int n) {
    Vec c(n * n, 0.0);
    for (int i = 0; i < n; ++i) for (int k = 0; k < n; ++k) { const double x = a[i*n+k]; for (int j = 0; j < n; ++j) c[i*n+j] += x * b[k*n+j]; }
    return c;
}

Vec expm(const Vec& A, int n) { // scaling and squaring with a degree-24 Taylor series
    double norm = 0.0;
    for (int i = 0; i < n; ++i) { double row = 0.0; for (int j = 0; j < n; ++j) row += std::fabs(A[i*n+j]); norm = std::max(norm, row); }
    int s = 0; while (norm / std::ldexp(1.0, s) > 0.25) ++s;
    Vec B(A); for (auto& x : B) x = std::ldexp(x, -s);
    Vec E(n*n, 0.0), term(n*n, 0.0);
    for (int i = 0; i < n; ++i) { E[i*n+i] = 1.0; term[i*n+i] = 1.0; }
    for (int m = 1; m <= 24; ++m) { term = matmul(term, B, n); for (auto& x : term) x /= m; for (int k = 0; k < n*n; ++k) E[k] += term[k]; }
    for (int k = 0; k < s; ++k) E = matmul(E, E, n);
    return E;
}

// ---------------------------------------------------------------------------------------------------------------------
// trees: nodes 0..N-1 are tips; every other node has one (degree 2) or two children
// ---------------------------------------------------------------------------------------------------------------------
struct Tree {
    int N = 0, M = 0, root = -1;
    std::vector<int> parent;
    std::vector<std::vector<int>> children;
    Vec length;
    std::vector<int> postInternal; // internal nodes, children before parents
    std::vector<int> preInternal;  // internal nodes, parents before children
};

void orderTree(Tree& t) { // iterative DFS (deep caterpillars)
    t.preInternal.clear(); t.postInternal.clear();
    std::vector<std::pair<int, int>> st = {{t.root, 0}};
    while (!st.empty()) {
        auto& f = st.back();
        const int n = f.first;
        if (t.children[n].empty()) { st.pop_back(); continue; }
        if (f.second == 0) t.preInternal.push_back(n);
        if (f.second < (int) t.children[n].size()) { const int c = t.children[n][f.second++]; st.push_back({c, 0}); }
        else { t.postInternal.push_back(n); st.pop_back(); }
    }
}

// `count` degree-2 nodes, each splitting a random non-root branch; with newRoot, also a degree-2 root above the old one
void insertDegree2(Tree& t, Rng& rng, int count, bool newRoot) {
    for (int j = 0; j < count; ++j) {
        int c;
        do { c = rng.below(t.M); } while (c == t.root);
        const int d = t.M++;
        const int p = t.parent[c];
        t.parent.push_back(p); t.children.push_back({c}); t.length.push_back(0.0);
        for (int& x : t.children[p]) if (x == c) x = d;
        t.parent[c] = d;
        const double f = rng.uniform(0.3, 0.7);
        t.length[d] = t.length[c] * (1.0 - f); t.length[c] *= f;
    }
    if (newRoot) {
        const int r = t.M++;
        t.parent.push_back(-1); t.children.push_back({t.root}); t.length.push_back(0.0);
        t.parent[t.root] = r; t.length[t.root] = rng.uniform(0.05, 0.3);
        t.root = r;
    }
    orderTree(t);
}

Tree randomTree(Rng& rng, int tips, bool caterpillar) {
    Tree t; t.N = tips; t.M = 2 * tips - 1;
    t.parent.assign(t.M, -1); t.children.assign(t.M, {});
    std::vector<int> active; for (int i = 0; i < tips; ++i) active.push_back(i);
    for (int next = tips; next < t.M; ++next) {
        int pick[2];
        if (caterpillar) { // the newest internal node always takes the next tip
            pick[0] = active[0]; pick[1] = active[1]; active.erase(active.begin(), active.begin() + 2);
            active.insert(active.begin(), next);
        } else {
            for (int& p : pick) { const int a = rng.below((int) active.size()); p = active[a]; active.erase(active.begin() + a); }
            active.push_back(next);
        }
        t.children[next] = {pick[0], pick[1]};
        t.parent[pick[0]] = t.parent[pick[1]] = next;
    }
    t.root = t.M - 1;
    t.length.assign(t.M, 0.0);
    for (int n = 0; n < t.M; ++n) if (n != t.root) t.length[n] = rng.uniform(0.05, 0.3);
    orderTree(t);
    return t;
}

// ---------------------------------------------------------------------------------------------------------------------
// problem: model, tree, categories and data
// ---------------------------------------------------------------------------------------------------------------------
struct ProblemSpec {
    int S, N, C, K;
    bool complexModel, caterpillar, tinyTips;
    double lengthScale;
    uint64_t seed;
    int degree2;
    bool rootDegree2;
    bool unreachable0 = false;  // the unreachableState0 model; tips never observe state 0
};

struct Problem {
    ProblemSpec spec;
    Model model; Tree tree;
    int C = 0, K = 0;
    Vec rates, catWeights, patternWeights;
    std::vector<std::vector<int>> tipStates; // per tip: compact states (S = missing); empty for a partials tip
    std::vector<Vec> tipPartials;            // per tip: C*S partials [pattern][state]; empty for a compact tip
    std::vector<int> nodeOrder;              // non-root nodes, ascending: the canonical branch order for comparisons
};

// Data features: pattern 0 has weight 0.5 and pattern 1 weight 0; the last pattern is missing at every tip; about 10%
// missing states elsewhere; the last tip (and with tinyTips the last three, scaled by 1e-80) holds partials.
// K = 3: category 1 has weight 0. K = 4: category 0 has rate 0.
Problem makeProblem(const ProblemSpec& ps) {
    Rng rng(ps.seed);
    Problem pr; pr.spec = ps;
    pr.model = ps.unreachable0 ? unreachableState0(rng, ps.S) : ps.complexModel ? randomCirculant(rng, ps.S) : randomReversible(rng, ps.S);
    pr.tree = randomTree(rng, ps.N, ps.caterpillar);
    for (auto& l : pr.tree.length) l *= ps.lengthScale;
    if (ps.degree2 > 0 || ps.rootDegree2) insertDegree2(pr.tree, rng, ps.degree2, ps.rootDegree2);
    pr.C = ps.C; pr.K = ps.K;
    pr.rates.resize(ps.K); pr.catWeights.resize(ps.K);
    for (int k = 0; k < ps.K; ++k) {
        pr.rates[k] = (ps.K == 1) ? 1.0 : 0.25 + 1.5 * k / (ps.K - 1);
        pr.catWeights[k] = (k + 1.0) / (ps.K * (ps.K + 1) / 2.0);
    }
    if (ps.K == 3) { pr.catWeights[1] = 0.0; const double s = pr.catWeights[0] + pr.catWeights[2]; pr.catWeights[0] /= s; pr.catWeights[2] /= s; }
    if (ps.K == 4) pr.rates[0] = 0.0;
    pr.patternWeights.resize(ps.C);
    for (auto& w : pr.patternWeights) w = 1 + rng.below(3);
    pr.patternWeights[0] = 0.5;
    if (ps.C > 3) pr.patternWeights[1] = 0.0;
    const int allMissing = (ps.C > 3) ? ps.C - 1 : -1;
    pr.tipStates.assign(ps.N, {}); pr.tipPartials.assign(ps.N, {});
    for (int n = 0; n < ps.N; ++n) {
        const bool tiny = ps.tinyTips && n >= ps.N - 3;
        if (n == ps.N - 1 || tiny) {
            const double f = tiny ? 1e-80 : 1.0;
            pr.tipPartials[n].resize((size_t) ps.C * ps.S);
            for (auto& v : pr.tipPartials[n]) v = f * rng.uniform(0.1, 1.0);
            if (allMissing >= 0) for (int a = 0; a < ps.S; ++a) pr.tipPartials[n][(size_t) allMissing * ps.S + a] = 1.0;
        } else {
            pr.tipStates[n].resize(ps.C);
            for (auto& s : pr.tipStates[n]) { s = ps.unreachable0 ? 1 + rng.below(ps.S - 1) : rng.below(ps.S); if (rng.below(10) == 0) s = ps.S; }
            if (allMissing >= 0) pr.tipStates[n][allMissing] = ps.S;
        }
    }
    for (int n = 0; n < pr.tree.M; ++n) if (n != pr.tree.root) pr.nodeOrder.push_back(n);
    return pr;
}

// ---------------------------------------------------------------------------------------------------------------------
// R1: host brute force by edge substitution
// ---------------------------------------------------------------------------------------------------------------------
// over `branches` (node ids) in the given order. gAbs and HAbs are the same sums with every term in absolute value
// (sum_s omega_s |L1/L| and sum_s omega_s (|L2/L| + |L1_i/L| |L1_j/L|)): the scale of the rounding error, which on small
// or ill-conditioned trees is far above |g| and |H| (HESSIAN_PLAN.md section 6.5)
struct HostResult { double logL = 0.0; Vec grad, H, gAbs, HAbs; };

HostResult hostReference(const Problem& pr, const Vec& lengths, const std::vector<int>& branches) {
    const Model& m = pr.model; const Tree& t = pr.tree; const int S = m.S, C = pr.C, K = pr.K, B = (int) branches.size();
    std::vector<Vec> tip(t.N, Vec(C * S, 0.0));
    for (int n = 0; n < t.N; ++n) {
        if (!pr.tipPartials[n].empty()) { tip[n] = pr.tipPartials[n]; continue; }
        for (int k = 0; k < C; ++k) {
            const int s = pr.tipStates[n][k];
            for (int j = 0; j < S; ++j) tip[n][k*S+j] = (s == S || s == j) ? 1.0 : 0.0;
        }
    }
    Vec L(C, 0.0), L1((size_t) B * C, 0.0), L2((size_t) B * B * C, 0.0);
    for (int c = 0; c < K; ++c) {
        const double r = pr.rates[c], w = pr.catWeights[c];
        Vec rQ(m.Q); for (auto& x : rQ) x *= r;
        std::vector<Vec> P(t.M), D(t.M), D2(t.M);
        for (int n : branches) {
            Vec A(rQ); for (auto& x : A) x *= lengths[n];
            P[n] = expm(A, S); D[n] = matmul(rQ, P[n], S); D2[n] = matmul(rQ, D[n], S);
        }
        auto lik = [&](int i, int j, Vec& out) { // i, j: substituted branches (-1 none); i == j: second derivative
            std::vector<Vec> part(t.M);
            for (int n = 0; n < t.N; ++n) part[n] = tip[n];
            for (int n : t.postInternal) {
                part[n].assign(C * S, 1.0);
                for (int ch : t.children[n]) {
                    const Vec& Mx = (ch == i && ch == j) ? D2[ch] : (ch == i || ch == j) ? D[ch] : P[ch];
                    for (int k = 0; k < C; ++k) for (int a = 0; a < S; ++a) {
                        double v = 0.0; for (int b = 0; b < S; ++b) v += Mx[a*S+b] * part[ch][k*S+b];
                        part[n][k*S+a] *= v;
                    }
                }
            }
            for (int k = 0; k < C; ++k) { double v = 0.0; for (int a = 0; a < S; ++a) v += m.rootFreqs[a] * part[t.root][k*S+a]; out[k] = v; }
        };
        Vec tmp(C);
        lik(-1, -1, tmp); for (int k = 0; k < C; ++k) L[k] += w * tmp[k];
        for (int bi = 0; bi < B; ++bi) {
            lik(branches[bi], -1, tmp); for (int k = 0; k < C; ++k) L1[(size_t) bi*C+k] += w * tmp[k];
            for (int bj = bi; bj < B; ++bj) {
                lik(branches[bi], branches[bj], tmp);
                for (int k = 0; k < C; ++k) L2[((size_t) bi*B+bj)*C+k] += w * tmp[k];
            }
        }
    }
    HostResult h; h.grad.assign(B, 0.0); h.H.assign((size_t) B * B, 0.0); h.gAbs.assign(B, 0.0); h.HAbs.assign((size_t) B * B, 0.0);
    for (int k = 0; k < C; ++k) {
        const double om = pr.patternWeights[k];
        h.logL += om * std::log(L[k]);
        for (int bi = 0; bi < B; ++bi) {
            const double gi = L1[(size_t) bi*C+k] / L[k];
            h.grad[bi] += om * gi; h.gAbs[bi] += om * std::fabs(gi);
            for (int bj = bi; bj < B; ++bj) { // ratios first: L may be ~1e-240 (tiny tips), so L*L would underflow
                const double gj = L1[(size_t) bj*C+k] / L[k], second = L2[((size_t) bi*B+bj)*C+k] / L[k];
                const double v = om * (second - gi * gj), va = om * (std::fabs(second) + std::fabs(gi * gj));
                h.H[(size_t) bi*B+bj] += v; if (bj != bi) h.H[(size_t) bj*B+bi] += v;
                h.HAbs[(size_t) bi*B+bj] += va; if (bj != bi) h.HAbs[(size_t) bj*B+bi] += va;
            }
        }
    }
    return h;
}

// ---------------------------------------------------------------------------------------------------------------------
// R5: Algorithms 3-4 of the note on BEAGLE's stored buffers, through the public API only
//
// Inputs are those of the planned beagleCalculateEdgeHessian (HESSIAN_PLAN.md section 4.1): per branch its post-order
// buffer, BOTTOM pre-order buffer and differential matrix, plus the BOTTOM pre-order operation list (any order), which
// gives the topology and each branch's transition matrix. Category and pattern weights and the compact tip states are
// what the library reads from its own members. Patterns are processed in blocks of `blockSize`.
//
// Names follow the note: for a node k with children c1, c2 and pattern block,
//   z_c = P_c p_c, u_c = Q_c p_c, s_k = Q_k^T q_k, l_k = <p_k, q_k>, rho_k = l_k / <z_c1 o z_c2, q_k>;
//   zdot[i] holds zdot_{c,i} = d z_c / d tau_i for i in the subtree of c (after the lift it holds pdot_{k,i});
//   A collects case 2 (pairs split at their MRCA) and case 1 (ancestor-descendant pairs); D the diagonal; g the gradient.
// Output H is row-major count x count in input-array order.
// ---------------------------------------------------------------------------------------------------------------------
struct R5Out { Vec H, grad; int rescaledNodes = 0; std::string err; };

int hostEdgeHessian(int inst, int S, int K, int C, const double* catW, const double* patW,
                    const int* postIdx, const int* preIdx, const int* qIdx, int count,
                    const BeagleOperation* ops, int opCount,
                    const std::map<int, const int*>& tipStates, int blockSize, R5Out& out) {
    // ---- topology from the pre-order operations ----
    if (count < 1 || opCount != count) { out.err = "operationCount != count"; return BEAGLE_ERROR_OUT_OF_RANGE; }
    std::map<int, int> branchOfPre;
    for (int b = 0; b < count; ++b)
        if (!branchOfPre.emplace(preIdx[b], b).second) { out.err = "duplicate pre buffer"; return BEAGLE_ERROR_OUT_OF_RANGE; }
    std::vector<int> opOf(count, -1);
    for (int o = 0; o < opCount; ++o) {
        auto it = branchOfPre.find(ops[o].destinationPartials);
        if (it == branchOfPre.end() || opOf[it->second] != -1) { out.err = "op destination not a unique branch pre buffer"; return BEAGLE_ERROR_OUT_OF_RANGE; }
        opOf[it->second] = o;
    }
    std::vector<std::vector<int>> kids(count);
    std::vector<int> rootKids; int rootPre = 0; bool haveRoot = false;
    for (int b = 0; b < count; ++b) {
        const BeagleOperation& op = ops[opOf[b]];
        auto it = branchOfPre.find(op.child1Partials);
        if (it != branchOfPre.end()) { kids[it->second].push_back(b); continue; }
        if (haveRoot && rootPre != op.child1Partials) { out.err = "more than one root pre buffer"; return BEAGLE_ERROR_OUT_OF_RANGE; }
        rootPre = op.child1Partials; haveRoot = true; rootKids.push_back(b);
    }
    auto kidsOk = [&](const std::vector<int>& ch) {
        if (ch.size() == 1) return ops[opOf[ch[0]]].child2Partials == BEAGLE_OP_NONE;
        if (ch.size() != 2) return false;
        for (int t = 0; t < 2; ++t) {
            const BeagleOperation& op = ops[opOf[ch[t]]]; const int sib = ch[1 - t];
            if (op.child2Partials != postIdx[sib] || op.child2TransitionMatrix != ops[opOf[sib]].child1TransitionMatrix) return false;
        }
        return true;
    };
    if (!haveRoot || !kidsOk(rootKids)) { out.err = "bad root"; return BEAGLE_ERROR_OUT_OF_RANGE; }
    for (int b = 0; b < count; ++b) if (!kids[b].empty() && !kidsOk(kids[b])) { out.err = "bad internal node"; return BEAGLE_ERROR_OUT_OF_RANGE; }
    // post-order slots: every subtree is the contiguous slot range [begin(x), x]
    std::vector<int> slotOf(count, -1), branchOfSlot, begin(count, 0);
    struct Frame { int b; size_t next; int begin; };
    std::vector<Frame> st;
    for (int rk : rootKids) {
        st.push_back({rk, 0, (int) branchOfSlot.size()});
        while (!st.empty()) {
            const size_t top = st.size() - 1;
            if (st[top].next < kids[st[top].b].size()) {
                const int c = kids[st[top].b][st[top].next++];
                if (slotOf[c] != -1 || (int) st.size() > count) { out.err = "not a tree"; return BEAGLE_ERROR_OUT_OF_RANGE; }
                st.push_back({c, 0, (int) branchOfSlot.size()});
            } else {
                const int slot = (int) branchOfSlot.size();
                slotOf[st[top].b] = slot; begin[slot] = st[top].begin; branchOfSlot.push_back(st[top].b); st.pop_back();
            }
        }
    }
    if ((int) branchOfSlot.size() != count) { out.err = "not a tree (unreachable branches)"; return BEAGLE_ERROR_OUT_OF_RANGE; }
    const int m = count;
    std::vector<std::vector<int>> kidSlots(m);
    for (int s = 0; s < m; ++s) for (int c : kids[branchOfSlot[s]]) kidSlots[s].push_back(slotOf[c]);
    std::vector<int> rootKidSlots; for (int c : rootKids) rootKidSlots.push_back(slotOf[c]);

    // ---- fetch the stored buffers ----
    const size_t PS = (size_t) K * C * S, MS = (size_t) K * S * S;
    std::vector<Vec> post(m), pre(m); Vec preRoot(PS);
    std::vector<const int*> states(m, nullptr);
    std::map<int, Vec> mats;
    auto getMat = [&](int idx) -> const double* {
        auto it = mats.find(idx);
        if (it == mats.end()) { Vec mm(MS); chk(beagleGetTransitionMatrix(inst, idx, mm.data()), "getTransitionMatrix"); it = mats.emplace(idx, std::move(mm)).first; }
        return it->second.data();
    };
    std::vector<const double*> Pm(m), Qm(m);
    for (int s = 0; s < m; ++s) {
        const int b = branchOfSlot[s];
        if (kidSlots[s].empty()) { auto it = tipStates.find(postIdx[b]); if (it != tipStates.end()) states[s] = it->second; }
        if (!states[s]) { post[s].resize(PS); chk(beagleGetPartials(inst, postIdx[b], BEAGLE_OP_NONE, post[s].data()), "getPartials(post)"); }
        pre[s].resize(PS); chk(beagleGetPartials(inst, preIdx[b], BEAGLE_OP_NONE, pre[s].data()), "getPartials(pre)");
        Pm[s] = getMat(ops[opOf[b]].child1TransitionMatrix);
        Qm[s] = getMat(qIdx[b]);
    }
    chk(beagleGetPartials(inst, rootPre, BEAGLE_OP_NONE, preRoot.data()), "getPartials(root pre)");

    // ---- Algorithms 3-4, one pattern block at a time ----
    blockSize = std::max(1, std::min(blockSize, C));
    const size_t VB = (size_t) K * blockSize * S;
    Vec A((size_t) m * m, 0.0), O((size_t) m * m, 0.0), D(m, 0.0), grad(m, 0.0);
    Vec zdot((size_t) m * VB), sK((size_t) m * VB), gS((size_t) m * blockSize), hS((size_t) m * blockSize);
    Vec z[2] = {Vec(VB), Vec(VB)}, u(VB), pz(VB), X(VB), tmp(S);
    Vec lPrime(blockSize), lk(blockSize), rho(blockSize);
    std::vector<char> rescaled(m, 0);
    for (int s0 = 0; s0 < C; s0 += blockSize) {
        const int nb = std::min(blockSize, C - s0);
        auto V = [&](int cat, int sl, int a) { return ((size_t) cat * nb + sl) * S + a; };     // block-local vector
        auto F = [&](int cat, int pat, int a) { return ((size_t) cat * C + pat) * S + a; };    // fetched buffer
        auto MX = [&](int cat, int a, int b) { return ((size_t) cat * S + a) * S + b; };       // fetched matrix
        const size_t len = (size_t) K * nb * S;

        auto processNode = [&](int kSlot, const std::vector<int>& ch) {
            const double* qk = (kSlot >= 0) ? pre[kSlot].data() : preRoot.data();
            for (size_t ci = 0; ci < ch.size(); ++ci) {
                const int c = ch[ci];
                const double* Pc = Pm[c]; const double* Qc = Qm[c];
                const int* y = states[c];
                const double* pc = y ? nullptr : post[c].data();
                const double* qc = pre[c].data();
                double* zc = z[ci].data();
                // z_c = P_c p_c and u_c = Q_c p_c; a compact tip reads column y (missing: 1 for P, 0 for Q)
                for (int cat = 0; cat < K; ++cat) for (int sl = 0; sl < nb; ++sl) {
                    const int pat = s0 + sl;
                    if (y) {
                        const int ys = y[pat];
                        for (int a = 0; a < S; ++a) {
                            zc[V(cat, sl, a)] = (ys < S) ? Pc[MX(cat, a, ys)] : 1.0;
                            u[V(cat, sl, a)] = (ys < S) ? Qc[MX(cat, a, ys)] : 0.0;
                        }
                    } else {
                        for (int a = 0; a < S; ++a) {
                            double zv = 0.0, uv = 0.0;
                            for (int b2 = 0; b2 < S; ++b2) { const double p = pc[F(cat, pat, b2)]; zv += Pc[MX(cat, a, b2)] * p; uv += Qc[MX(cat, a, b2)] * p; }
                            zc[V(cat, sl, a)] = zv; u[V(cat, sl, a)] = uv;
                        }
                    }
                }
                // s_c (already computed when c is internal), l_c, gradient <u_c, q_c>/l_c, diagonal <u_c, s_c>/l_c
                double* sc = &sK[(size_t) c * VB];
                if (kidSlots[c].empty()) {
                    for (int cat = 0; cat < K; ++cat) for (int sl = 0; sl < nb; ++sl) for (int a = 0; a < S; ++a) {
                        double v = 0.0; for (int b2 = 0; b2 < S; ++b2) v += Qc[MX(cat, b2, a)] * qc[F(cat, s0 + sl, b2)];
                        sc[V(cat, sl, a)] = v;
                    }
                }
                for (int sl = 0; sl < nb; ++sl) {
                    const int pat = s0 + sl;
                    double L = 0.0, num = 0.0, num2 = 0.0;
                    for (int cat = 0; cat < K; ++cat) {
                        double l = 0.0, g = 0.0, h = 0.0;
                        if (y) {
                            const int ys = y[pat];
                            if (ys < S) l = qc[F(cat, pat, ys)]; else for (int a = 0; a < S; ++a) l += qc[F(cat, pat, a)];
                        } else {
                            for (int a = 0; a < S; ++a) l += pc[F(cat, pat, a)] * qc[F(cat, pat, a)];
                        }
                        for (int a = 0; a < S; ++a) { g += u[V(cat, sl, a)] * qc[F(cat, pat, a)]; h += u[V(cat, sl, a)] * sc[V(cat, sl, a)]; }
                        L += catW[cat] * l; num += catW[cat] * g; num2 += catW[cat] * h;
                    }
                    gS[(size_t) c * nb + sl] = num / L;
                    hS[(size_t) c * nb + sl] = num2 / L;
                }
                // zdot_{c,c} = P_c u_c; zdot_{c,i} = P_c pdot_{c,i} for i in the subtree of c below c
                double* zcc = &zdot[(size_t) c * VB];
                for (int cat = 0; cat < K; ++cat) for (int sl = 0; sl < nb; ++sl) for (int a = 0; a < S; ++a) {
                    double v = 0.0; for (int b2 = 0; b2 < S; ++b2) v += Pc[MX(cat, a, b2)] * u[V(cat, sl, b2)];
                    zcc[V(cat, sl, a)] = v;
                }
                for (int i = begin[c]; i < c; ++i) {
                    double* zi = &zdot[(size_t) i * VB];
                    for (int cat = 0; cat < K; ++cat) for (int sl = 0; sl < nb; ++sl) {
                        for (int a = 0; a < S; ++a) { double v = 0.0; for (int b2 = 0; b2 < S; ++b2) v += Pc[MX(cat, a, b2)] * zi[V(cat, sl, b2)]; tmp[a] = v; }
                        for (int a = 0; a < S; ++a) zi[V(cat, sl, a)] = tmp[a];
                    }
                }
            }
            // unscaled product z_c1 o z_c2 (degree 2: z_c1) and its likelihood l'_k = <z_c1 o z_c2, q_k>
            for (size_t idx = 0; idx < len; ++idx) pz[idx] = (ch.size() == 2) ? z[0][idx] * z[1][idx] : z[0][idx];
            for (int sl = 0; sl < nb; ++sl) {
                double L = 0.0;
                for (int cat = 0; cat < K; ++cat) { double l = 0.0; for (int a = 0; a < S; ++a) l += pz[V(cat, sl, a)] * qk[F(cat, s0 + sl, a)]; L += catW[cat] * l; }
                lPrime[sl] = L;
            }
            // case 2 (k is the MRCA): A[i][j] += omega <zdot_{c1,i} o zdot_{c2,j}, q_k> / l'_k  (rho_k cancels)
            if (ch.size() == 2) {
                const int c1 = ch[0], c2 = ch[1];
                for (int i = begin[c1]; i <= c1; ++i) {
                    const double* zi = &zdot[(size_t) i * VB];
                    for (int cat = 0; cat < K; ++cat) for (int sl = 0; sl < nb; ++sl) {
                        const double f = patW[s0 + sl] * catW[cat] / lPrime[sl];
                        for (int a = 0; a < S; ++a) X[V(cat, sl, a)] = f * qk[F(cat, s0 + sl, a)] * zi[V(cat, sl, a)];
                    }
                    for (int j = begin[c2]; j <= c2; ++j) {
                        const double* zj = &zdot[(size_t) j * VB];
                        double acc = 0.0; for (size_t idx = 0; idx < len; ++idx) acc += X[idx] * zj[idx];
                        A[(size_t) i * m + j] += acc;
                    }
                }
            }
            if (kSlot < 0) return; // root: case 2 only
            // rho_k = l_k / l'_k; pdot_{k,i} = rho_k zdot_{c1,i} o z_c2 (and symmetric); s_k = Q_k^T q_k; case 1
            const double* pk = post[kSlot].data();
            for (int sl = 0; sl < nb; ++sl) {
                double L = 0.0;
                for (int cat = 0; cat < K; ++cat) { double l = 0.0; for (int a = 0; a < S; ++a) l += pk[F(cat, s0 + sl, a)] * qk[F(cat, s0 + sl, a)]; L += catW[cat] * l; }
                lk[sl] = L; rho[sl] = L / lPrime[sl];
                if (!(std::fabs(std::log(rho[sl])) <= 1e-3)) rescaled[kSlot] = 1;
            }
            for (size_t ci = 0; ci < ch.size(); ++ci) {
                const int c = ch[ci];
                const double* other = (ch.size() == 2) ? z[1 - ci].data() : nullptr;
                for (int i = begin[c]; i <= c; ++i) {
                    double* zi = &zdot[(size_t) i * VB];
                    for (int cat = 0; cat < K; ++cat) for (int sl = 0; sl < nb; ++sl) for (int a = 0; a < S; ++a) {
                        const size_t idx = V(cat, sl, a);
                        zi[idx] = rho[sl] * (other ? zi[idx] * other[idx] : zi[idx]);
                    }
                }
            }
            double* sk = &sK[(size_t) kSlot * VB];
            const double* Qk = Qm[kSlot];
            for (int cat = 0; cat < K; ++cat) for (int sl = 0; sl < nb; ++sl) for (int a = 0; a < S; ++a) {
                double v = 0.0; for (int b2 = 0; b2 < S; ++b2) v += Qk[MX(cat, b2, a)] * qk[F(cat, s0 + sl, b2)];
                sk[V(cat, sl, a)] = v;
            }
            for (int i = begin[kSlot]; i < kSlot; ++i) {
                const double* pi = &zdot[(size_t) i * VB];
                double acc = 0.0;
                for (int sl = 0; sl < nb; ++sl) {
                    double sum = 0.0;
                    for (int cat = 0; cat < K; ++cat) { double d = 0.0; for (int a = 0; a < S; ++a) d += pi[V(cat, sl, a)] * sk[V(cat, sl, a)]; sum += catW[cat] * d; }
                    acc += patW[s0 + sl] * sum / lk[sl];
                }
                A[(size_t) kSlot * m + i] += acc;
            }
        };
        for (int s = 0; s < m; ++s) if (!kidSlots[s].empty()) processNode(s, kidSlots[s]);
        processNode(-1, rootKidSlots);
        for (int x = 0; x < m; ++x) for (int sl = 0; sl < nb; ++sl) {
            grad[x] += patW[s0 + sl] * gS[(size_t) x * nb + sl];
            D[x] += patW[s0 + sl] * hS[(size_t) x * nb + sl];
        }
        for (int x = 0; x < m; ++x) for (int y2 = 0; y2 <= x; ++y2) {
            double acc = 0.0;
            for (int sl = 0; sl < nb; ++sl) acc += patW[s0 + sl] * gS[(size_t) x * nb + sl] * gS[(size_t) y2 * nb + sl];
            O[(size_t) x * m + y2] += acc;
        }
    }
    // H = A + A^T + diag(D) - sum omega g g^T, in input-array order
    out.H.assign((size_t) m * m, 0.0); out.grad.assign(m, 0.0);
    for (int x = 0; x < m; ++x) {
        out.grad[branchOfSlot[x]] = grad[x];
        for (int y2 = 0; y2 < m; ++y2) {
            const double o = (y2 <= x) ? O[(size_t) x * m + y2] : O[(size_t) y2 * m + x];
            double h = A[(size_t) x * m + y2] + A[(size_t) y2 * m + x] - o;
            if (x == y2) h += D[x];
            out.H[(size_t) branchOfSlot[x] * m + branchOfSlot[y2]] = h;
        }
    }
    for (char r : rescaled) out.rescaledNodes += r;
    return BEAGLE_SUCCESS;
}

// ---------------------------------------------------------------------------------------------------------------------
// BEAGLE harness
// ---------------------------------------------------------------------------------------------------------------------
enum Mode { M_NONE, M_RAW, M_LOG, M_ALWAYS, M_AUTO, M_DYNAMIC };
const char* modeName(Mode m) {
    switch (m) { case M_NONE: return "none"; case M_RAW: return "MANUAL-RAW"; case M_LOG: return "MANUAL-LOG";
                 case M_ALWAYS: return "ALWAYS"; case M_AUTO: return "AUTO"; case M_DYNAMIC: return "DYNAMIC"; }
    return "?";
}

struct ImplSpec {
    const char* name; int S; long long vector; bool single;
    int resource = -1;        // >= 0: a GPU instance on this resource (hessiantest --gpu), else a CPU one
    long long transpose = 0;  // GPU only: BEAGLE_FLAG_PREORDER_TRANSPOSE_AUTO, or 0 for the default MANUAL
};

struct RunSpec {
    Mode mode = M_NONE;
    bool preScale = false;           // MANUAL: write indices on the pre-order ops
    bool preRead = false;            // MANUAL second evaluation: pre-order ops carry only a read index
    int second = 0;                  // dirty-path re-evaluation after 3 branch lengths change:
                                     //   1: MANUAL read-only reuse (w = NONE, r = old); DYNAMIC w = r = old
                                     //   2: DYNAMIC flipped indices (w = fresh, r = old), BEAST-style double buffering
    bool shuffle = false;            // shuffled buffer / matrix / scale indices and branch order
    bool rootViaSetPartials = false; // BEAST-style root prior through beagleSetPartials
    int eigenCount = 1;              // eigen buffers, and so category-weights indices; only index 0 is set
    int threads = 1;
    std::string label() const {
        std::string s = modeName(mode);
        if (preScale) s += "+pre";
        if (preRead) s += "+preRead";
        if (second == 1) s += (mode == M_DYNAMIC) ? " 2nd(w=r)" : " 2nd(read-reuse)";
        if (second == 2) s += " 2nd(w=new,r=old)";
        if (threads > 1) s += " thr" + std::to_string(threads);
        return s;
    }
};

struct Run {
    int inst = -1; std::string impl;
    const Problem* pr = nullptr; RunSpec rs;
    std::vector<int> buf, preBuf, mat, sPost, sPre, sPost2; // per node
    int kQ = 0, kQ2 = 0, cum = 0, preCum = 0;
    std::vector<int> branches;                              // client branch order (node ids)
    std::vector<BeagleOperation> lastPre;
    std::map<int, const int*> tipStatesByBuffer;
    // GPU, PREORDER_TRANSPOSE_MANUAL, S > 4: pre-order operations name matT[n], the transpose of mat[n], and the
    // differential matrices are uploaded transposed (beagle.h, beagleCalculateEdgeHessian)
    bool manualT = false;
    std::vector<int> matT;
    bool gpu = false;
};

// returns the instance's implName, or "" if the instance could not be created
std::string setup(Run& x, const Problem& pr, const ImplSpec& is, const RunSpec& rs, uint64_t shuffleSeed) {
    const Tree& t = pr.tree; const int N = t.N, M = t.M, S = pr.model.S, K = pr.K, C = pr.C;
    x.pr = &pr; x.rs = rs;
    const bool gpu = is.resource >= 0;
    long long req = (gpu ? BEAGLE_FLAG_PROCESSOR_GPU : BEAGLE_FLAG_PROCESSOR_CPU | is.vector) |
                    (is.single ? BEAGLE_FLAG_PRECISION_SINGLE : BEAGLE_FLAG_PRECISION_DOUBLE) |
                    (pr.model.complexEigen ? BEAGLE_FLAG_EIGEN_COMPLEX : BEAGLE_FLAG_EIGEN_REAL) |
                    (rs.threads > 1 ? BEAGLE_FLAG_THREADING_CPP : 0);
    long long pref = (gpu ? is.transpose : (rs.threads > 1 ? 0 : BEAGLE_FLAG_THREADING_NONE));
    switch (rs.mode) { // a requirement for ALWAYS / AUTO; a preference for MANUAL and DYNAMIC (a requirement fails with SSE)
        case M_NONE: pref |= BEAGLE_FLAG_SCALING_MANUAL; break;
        case M_RAW: pref |= BEAGLE_FLAG_SCALING_MANUAL | BEAGLE_FLAG_SCALERS_RAW; break;
        case M_LOG: pref |= BEAGLE_FLAG_SCALING_MANUAL; req |= BEAGLE_FLAG_SCALERS_LOG; break;
        case M_ALWAYS: req |= BEAGLE_FLAG_SCALING_ALWAYS; break;
        case M_AUTO: req |= BEAGLE_FLAG_SCALING_AUTO; break;
        case M_DYNAMIC: pref |= BEAGLE_FLAG_SCALING_DYNAMIC; break;
    }
    // indices: tips in [0,N); internal post and all pre buffers in [N, N+2M); P in [0,M); Q, Q^2 = M, M+1
    Rng rng(shuffleSeed);
    x.buf.assign(M, -1); x.preBuf.assign(M, -1); x.mat.assign(M, -1); x.sPost.assign(M, -1); x.sPre.assign(M, -1); x.sPost2.assign(M, -1);
    std::vector<int> tipPerm(N), intPerm(2 * M - N), matPerm(M);
    std::iota(tipPerm.begin(), tipPerm.end(), 0); std::iota(intPerm.begin(), intPerm.end(), N); std::iota(matPerm.begin(), matPerm.end(), 0);
    const int nInt = M - N;
    const int scaleCount = nInt + M + 2 + nInt;
    std::vector<int> scPerm(scaleCount); std::iota(scPerm.begin(), scPerm.end(), 0);
    if (rs.shuffle) { rng.shuffle(tipPerm); rng.shuffle(intPerm); rng.shuffle(matPerm); rng.shuffle(scPerm); }
    int ip = 0;
    for (int n = 0; n < N; ++n) x.buf[n] = tipPerm[n];
    for (int n = N; n < M; ++n) x.buf[n] = intPerm[ip++];
    for (int n = 0; n < M; ++n) x.preBuf[n] = intPerm[ip++];
    for (int n = 0; n < M; ++n) x.mat[n] = matPerm[n];
    x.kQ = M; x.kQ2 = M + 1;
    for (int n = N; n < M; ++n) x.sPost[n] = scPerm[n - N];
    for (int n = 0; n < M; ++n) x.sPre[n] = scPerm[nInt + n];
    x.cum = scPerm[nInt + M]; x.preCum = scPerm[nInt + M + 1];
    for (int n = N; n < M; ++n) x.sPost2[n] = scPerm[nInt + M + 2 + (n - N)];
    x.branches = pr.nodeOrder;
    if (rs.shuffle) rng.shuffle(x.branches);
    BeagleInstanceDetails d;
    x.gpu = gpu;
    x.manualT = gpu && S > 4 && is.transpose == 0;
    if (x.manualT) { x.matT.resize(M); for (int n = 0; n < M; ++n) x.matT[n] = M + 2 + n; }
    // the GPU allocates partials buffers only for tipCount - compactBufferCount tips, so it gets the true count of
    // compact tips; the CPU keeps N
    int compactTips = 0;
    for (int n = 0; n < N; ++n) compactTips += pr.tipStates[n].empty() ? 0 : 1;
    int resource = is.resource;
    x.inst = beagleCreateInstance(N, 2 * M - N + N, gpu ? compactTips : N, S, C, rs.eigenCount, M + 2 + (int) x.matT.size(), K, scaleCount,
                                  gpu ? &resource : NULL, gpu ? 1 : 0, pref, req, &d);
    if (x.inst < 0) return "";
    x.impl = d.implName;
    if (rs.threads > 1) chk(beagleSetCPUThreadCount(x.inst, rs.threads), "setCPUThreadCount");
    if (!pr.model.direct)
        chk(beagleSetEigenDecomposition(x.inst, 0, pr.model.evec.data(), pr.model.ivec.data(), pr.model.eval.data()), "setEigen");
    chk(beagleSetStateFrequencies(x.inst, 0, pr.model.rootFreqs.data()), "setFreqs");
    chk(beagleSetCategoryRates(x.inst, pr.rates.data()), "setRates");
    chk(beagleSetCategoryWeights(x.inst, 0, pr.catWeights.data()), "setWeights");
    chk(beagleSetPatternWeights(x.inst, pr.patternWeights.data()), "setPatternWeights");
    for (int n = 0; n < N; ++n) {
        if (!pr.tipStates[n].empty()) {
            chk(beagleSetTipStates(x.inst, x.buf[n], pr.tipStates[n].data()), "setTipStates");
            x.tipStatesByBuffer[x.buf[n]] = pr.tipStates[n].data();
        } else {
            chk(beagleSetTipPartials(x.inst, x.buf[n], pr.tipPartials[n].data()), "setTipPartials");
        }
    }
    // differential matrices: category c holds r_c Q and r_c^2 Q^2 (the edge-derivative kernels ignore category rates)
    Vec q((size_t) S * S * K), q2((size_t) S * S * K);
    const Vec QQ = matmul(pr.model.Q, pr.model.Q, S);
    for (int c = 0; c < K; ++c) for (int i = 0; i < S * S; ++i) {
        q[(size_t) c*S*S+i] = pr.rates[c] * pr.model.Q[i];
        q2[(size_t) c*S*S+i] = pr.rates[c] * pr.rates[c] * QQ[i];
    }
    if (x.manualT) { // Q^T and (Q^2)^T per category
        for (Vec* v : {&q, &q2}) {
            Vec tr(v->size());
            for (int c = 0; c < K; ++c) for (int a = 0; a < S; ++a) for (int b = 0; b < S; ++b)
                tr[(size_t) c*S*S + b*S + a] = (*v)[(size_t) c*S*S + a*S + b];
            *v = tr;
        }
    }
    chk(beagleSetDifferentialMatrix(x.inst, x.kQ, q.data()), "setDifferentialMatrix");
    chk(beagleSetDifferentialMatrix(x.inst, x.kQ2, q2.data()), "setDifferentialMatrix2");
    if (rs.mode == M_DYNAMIC) { // DYNAMIC initialises every scale buffer to 1.0: zero the cumulatives
        chk(beagleResetScaleFactors(x.inst, x.cum), "reset cum"); chk(beagleResetScaleFactors(x.inst, x.preCum), "reset preCum");
    }
    return x.impl;
}

struct Eval { double logL = 0.0; Vec g, gsq, g2; };

void setMatricesRaw(Run& x, const Vec& lengths, const std::vector<int>& nodes);

void setMatrices(Run& x, const Vec& lengths, const std::vector<int>& nodes) {
    setMatricesRaw(x, lengths, nodes);
    if (x.manualT) {
        std::vector<int> from, to;
        for (int n : nodes) { from.push_back(x.mat[n]); to.push_back(x.matT[n]); }
        chk(beagleTransposeTransitionMatrices(x.inst, from.data(), to.data(), (int) from.size()), "transposeTransitionMatrices");
    }
}

void setMatricesRaw(Run& x, const Vec& lengths, const std::vector<int>& nodes) {
    if (x.pr->model.direct) { // host expm(r_c Q tau) per category, padded with 1.0
        const Model& md = x.pr->model; const int S = md.S, K = x.pr->K;
        std::vector<int> idx; Vec all;
        for (int n : nodes) {
            idx.push_back(x.mat[n]);
            for (int c = 0; c < K; ++c) { Vec A(md.Q); for (auto& v : A) v *= x.pr->rates[c] * lengths[n]; const Vec P = expm(A, S); all.insert(all.end(), P.begin(), P.end()); }
        }
        const Vec pad(idx.size(), 1.0);
        chk(beagleSetTransitionMatrices(x.inst, idx.data(), all.data(), pad.data(), (int) idx.size()), "setTransitionMatrices");
        return;
    }
    std::vector<int> idx; Vec bl;
    for (int n : nodes) { idx.push_back(x.mat[n]); bl.push_back(lengths[n]); }
    chk(beagleUpdateTransitionMatrices(x.inst, 0, idx.data(), NULL, NULL, bl.data(), (int) idx.size()), "updateTransitionMatrices");
}

void postPass(Run& x, const std::vector<int>& nodes, int second) {
    const Tree& t = x.pr->tree;
    std::vector<BeagleOperation> ops;
    for (int n : nodes) {
        const int c1 = t.children[n][0], c2 = (t.children[n].size() == 2) ? t.children[n][1] : -1;
        int w = BEAGLE_OP_NONE, r = BEAGLE_OP_NONE;
        if (x.rs.mode == M_RAW || x.rs.mode == M_LOG) { if (second == 1) r = x.sPost[n]; else w = x.sPost[n]; }
        if (x.rs.mode == M_DYNAMIC) {
            if (second == 2) { w = x.sPost2[n]; r = x.sPost[n]; }
            else w = r = x.sPost[n];
        }
        ops.push_back({x.buf[n], w, r, x.buf[c1], x.mat[c1], c2 < 0 ? BEAGLE_OP_NONE : x.buf[c2], c2 < 0 ? BEAGLE_OP_NONE : x.mat[c2]});
    }
    chk(beagleUpdatePartials(x.inst, ops.data(), (int) ops.size(), x.rs.mode == M_DYNAMIC ? x.cum : BEAGLE_OP_NONE), "updatePartials");
}

int rootCumulative(Run& x, bool rebuild) {
    const Tree& t = x.pr->tree;
    switch (x.rs.mode) {
        case M_RAW: case M_LOG:
            if (rebuild) {
                std::vector<int> sc; for (int n : t.postInternal) sc.push_back(x.sPost[n]);
                chk(beagleResetScaleFactors(x.inst, x.cum), "reset");
                chk(beagleAccumulateScaleFactors(x.inst, sc.data(), (int) sc.size(), x.cum), "accumulate");
            }
            return x.cum;
        case M_DYNAMIC: return x.cum;
        case M_AUTO: { // AUTO: the indices are partials buffers and the cumulative is scale buffer 0
            std::vector<int> b; for (int n : t.postInternal) b.push_back(x.buf[n]);
            chk(beagleAccumulateScaleFactors(x.inst, b.data(), (int) b.size(), 0), "accumulate AUTO");
            return 0;
        }
        default: return BEAGLE_OP_NONE; // none; ALWAYS ignores it
    }
}

// the BOTTOM pre-order operations of prePass: {pre(x), w, r, pre(parent), P_x, post(sibling), P_sibling}
std::vector<BeagleOperation> preOps(const Run& x, bool inSecond) {
    const Tree& t = x.pr->tree;
    std::vector<BeagleOperation> pre;
    for (int n : t.preInternal) for (size_t k = 0; k < t.children[n].size(); ++k) {
        const int child = t.children[n][k], sib = (t.children[n].size() == 2) ? t.children[n][1 - k] : -1;
        int w = BEAGLE_OP_NONE, r = BEAGLE_OP_NONE;
        if ((x.rs.mode == M_RAW || x.rs.mode == M_LOG) && x.rs.preScale) {
            // the GPU rescales pre-order partials only by reading the parent's post-order factors
            // (BEAGLE_FLAG_PREORDER_SCALE_READ, on by default under MANUAL RAW scaling; beagle.h)
            if (x.gpu) r = x.sPost[n]; else w = x.sPre[child];
        }
        if ((x.rs.mode == M_RAW || x.rs.mode == M_LOG) && x.rs.preRead && inSecond) { w = BEAGLE_OP_NONE; r = x.sPre[child]; }
        if (x.rs.mode == M_DYNAMIC) w = r = x.sPre[child];
        pre.push_back({x.preBuf[child], w, r, x.preBuf[n], x.manualT ? x.matT[child] : x.mat[child],
                       sib < 0 ? BEAGLE_OP_NONE : x.buf[sib], sib < 0 ? BEAGLE_OP_NONE : x.mat[sib]});
    }
    return pre;
}

void prePass(Run& x, bool inSecond) {
    const Tree& t = x.pr->tree; const int root = t.root, S = x.pr->model.S, C = x.pr->C, K = x.pr->K;
    if (x.rs.rootViaSetPartials) {
        Vec rp((size_t) K * C * S);
        for (int c = 0; c < K; ++c) for (int p = 0; p < C; ++p) for (int a = 0; a < S; ++a) rp[((size_t) c * C + p) * S + a] = x.pr->model.rootFreqs[a];
        chk(beagleSetPartials(x.inst, x.preBuf[root], rp.data()), "setPartials(root pre)");
    } else {
        const int f0 = 0;
        chk(beagleSetRootPrePartials(x.inst, &x.preBuf[root], &f0, 1), "setRootPrePartials");
    }
    const std::vector<BeagleOperation> pre = preOps(x, inSecond);
    // DYNAMIC pre-order calls removeScaleFactors(read, cumulative): give it a private cumulative
    chk(beagleUpdatePrePartials(x.inst, pre.data(), (int) pre.size(), x.rs.mode == M_DYNAMIC ? x.preCum : BEAGLE_OP_NONE), "updatePrePartials");
    x.lastPre = pre;
}

void edgeDerivs(Run& x, Eval& e) {
    const int B = (int) x.branches.size();
    std::vector<int> posts, pres, qs(B, x.kQ), q2s(B, x.kQ2);
    for (int n : x.branches) { posts.push_back(x.buf[n]); pres.push_back(x.preBuf[n]); }
    const int w0 = 0;
    e.g.assign(B, 0.0); e.gsq.assign(B, 0.0); e.g2.assign(B, 0.0);
    chk(beagleCalculateEdgeDerivatives(x.inst, posts.data(), pres.data(), qs.data(), &w0, B, NULL, e.g.data(), e.gsq.data()), "edgeDerivatives Q");
    chk(beagleCalculateEdgeDerivatives(x.inst, posts.data(), pres.data(), q2s.data(), &w0, B, NULL, e.g2.data(), NULL), "edgeDerivatives Q2");
}

void rootLL(Run& x, int cum, Eval& e) {
    const int rootBuf = x.buf[x.pr->tree.root], w0 = 0, f0 = 0;
    chk(beagleCalculateRootLogLikelihoods(x.inst, &rootBuf, &w0, &f0, &cum, 1, &e.logL), "rootLogLikelihoods");
}

Eval fullEvaluate(Run& x, const Vec& lengths) {
    setMatrices(x, lengths, x.pr->nodeOrder);
    postPass(x, x.pr->tree.postInternal, 0);
    Eval e;
    rootLL(x, rootCumulative(x, true), e);
    prePass(x, false);
    edgeDerivs(x, e);
    return e;
}

std::vector<int> dirtyPath(const Tree& t, const std::vector<int>& changed) {
    std::set<int> d;
    for (int c : changed) for (int p = t.parent[c]; p != -1; p = t.parent[p]) d.insert(p);
    std::vector<int> out; for (int n : t.postInternal) if (d.count(n)) out.push_back(n);
    return out;
}

Eval secondEvaluate(Run& x, const Vec& lengths1, const std::vector<int>& changed) {
    setMatrices(x, lengths1, changed);
    const std::vector<int> dirty = dirtyPath(x.pr->tree, changed);
    postPass(x, dirty, x.rs.second);
    if (x.rs.mode == M_DYNAMIC && x.rs.second == 2) for (int n : dirty) std::swap(x.sPost[n], x.sPost2[n]);
    Eval e;
    rootLL(x, rootCumulative(x, false), e);
    prePass(x, true);
    edgeDerivs(x, e);
    return e;
}

// ---------------------------------------------------------------------------------------------------------------------
// metrics (NaN-safe: a non-finite entry is an infinite error)
// ---------------------------------------------------------------------------------------------------------------------
double maxAbs(const Vec& a) { double m = 0.0; for (double v : a) m = std::max(m, std::fabs(v)); return m; }
bool allFinite(const Vec& a) { for (double v : a) if (!std::isfinite(v)) return false; return true; }
double relDiff(const Vec& a, const Vec& b) { // max |a - b| / max |b|
    if (a.size() != b.size() || !allFinite(a) || !allFinite(b)) return INFINITY;
    double e = 0.0; for (size_t i = 0; i < a.size(); ++i) e = std::max(e, std::fabs(a[i] - b[i]));
    const double s = maxAbs(b); return s > 0 ? e / s : e;
}
double relDiffScaled(const Vec& a, const Vec& b, const Vec& absRef) { // max |a - b| / max(max |b|, max absRef)
    if (a.size() != b.size() || !allFinite(a) || !allFinite(b)) return INFINITY;
    double e = 0.0; for (size_t i = 0; i < a.size(); ++i) e = std::max(e, std::fabs(a[i] - b[i]));
    const double s = std::max(maxAbs(b), maxAbs(absRef)); return s > 0 ? e / s : e;
}
double relScalar(double a, double b) { return (std::isfinite(a) && std::isfinite(b)) ? std::fabs(a - b) / std::max(1e-300, std::fabs(b)) : INFINITY; }

// client order (branch b <-> node branches[b]) to canonical node order (pr.nodeOrder)
std::vector<int> nodePositions(const Problem& pr, const std::vector<int>& branches) {
    std::map<int, int> pos; for (size_t i = 0; i < pr.nodeOrder.size(); ++i) pos[pr.nodeOrder[i]] = (int) i;
    std::vector<int> out; for (int n : branches) out.push_back(pos[n]);
    return out;
}
Vec toNodeOrderH(const Problem& pr, const std::vector<int>& branches, const Vec& H) {
    const int B = (int) branches.size(); const std::vector<int> p = nodePositions(pr, branches);
    Vec out((size_t) B * B);
    for (int i = 0; i < B; ++i) for (int j = 0; j < B; ++j) out[(size_t) p[i] * B + p[j]] = H[(size_t) i * B + j];
    return out;
}
Vec toNodeOrderV(const Problem& pr, const std::vector<int>& branches, const Vec& v) {
    const std::vector<int> p = nodePositions(pr, branches);
    Vec out(v.size()); for (size_t i = 0; i < v.size(); ++i) out[p[i]] = v[i];
    return out;
}

// ---------------------------------------------------------------------------------------------------------------------
// one run: an instance in one scaling mode, evaluated, R5 computed from its stored buffers, compared with the references
// ---------------------------------------------------------------------------------------------------------------------
struct Tol { double logL, grad, h1, r3, r2, r4, gradBeagle, scaled, block; };
const Tol kTolDouble = {1e-12, 1e-11, 1e-10, 1e-11, 1e-6, 1e-7, 1e-12, 1e-10, 1e-13};
const Tol kTolSingle = {-1, 1e-5, 1e-5, 1e-5, -1, -1, 1e-5, 1e-5, 1e-6};   // -1: not checked

struct Context {
    const Problem* pr = nullptr; ImplSpec is{};
    Vec t0, t1; std::vector<int> changed;                 // lengths of the first and second evaluation
    const HostResult* R1_0 = nullptr; const HostResult* R1_1 = nullptr;   // node order; nullptr: no R1 (deep trees)
    const Vec* Hscaled0 = nullptr; const Vec* Hscaled1 = nullptr;         // node order: R5 in a reference mode
    std::vector<int> r2cols;                              // node-order columns for R2 / R4 (empty: 3 spread columns)
    bool logLValid = true;                                // false: BEAGLE's log L is known wrong in this mode (§8 #7)
    int blockSize = 4;
    double h = 1e-5;
    // library reruns, each with some budgets changed (BEAGLE_HESSIAN_SCRATCH_BYTES: block size and X tiles;
    // BEAGLE_HESSIAN_ACCUMULATOR_BYTES: the thread job count; BEAGLE_HESSIAN_SLOT_FLOPS: when a node's slots are split
    // over a job's workers), equal within the block tolerance
    std::vector<std::vector<std::pair<const char*, size_t>>> budgets;
    bool repeat = false;                                  // a second identical library call must be bitwise equal
};

// one of the library's Hessian budgets (bytes); 0 restores the default
void setBudget(const char* name, size_t bytes) {
    const std::string v = bytes ? std::to_string(bytes) : std::string();
#ifdef _WIN32
    _putenv_s(name, v.c_str()); // "" removes it
#else
    if (bytes) setenv(name, v.c_str(), 1); else unsetenv(name);
#endif
}

struct Metrics {
    bool ran = false, implOk = false; std::string impl, why;
    std::map<std::string, double> err;    // metric -> error
    int rescaled = 0, beagleErrors = 0;
    Vec Hnode;
};

Metrics runOne(const Context& cx, const RunSpec& rs, uint64_t seed) {
    const Problem& pr = *cx.pr; const int B = (int) pr.nodeOrder.size(), C = pr.C, K = pr.K, S = pr.model.S;
    const Tol& tol = cx.is.single ? kTolSingle : kTolDouble;
    Metrics mt;
    const int errors0 = gBeagleErrors;
    Run x;
    mt.impl = setup(x, pr, cx.is, rs, seed);
    if (mt.impl.empty()) { mt.why = "no instance"; return mt; }
    mt.ran = true; mt.implOk = (mt.impl == cx.is.name);
    Eval e = fullEvaluate(x, cx.t0);
    const Vec* tlen = &cx.t0;
    if (rs.second) { e = secondEvaluate(x, cx.t1, cx.changed); tlen = &cx.t1; }
    const HostResult* R1 = rs.second ? cx.R1_1 : cx.R1_0;
    const Vec* Hscaled = rs.second ? cx.Hscaled1 : cx.Hscaled0;

    // R5 on the stored buffers; the pre-order ops are passed in scrambled order
    std::vector<int> posts, pres, qs(B, x.kQ);
    for (int n : x.branches) { posts.push_back(x.buf[n]); pres.push_back(x.preBuf[n]); }
    std::vector<BeagleOperation> ops = x.lastPre;
    Rng orng(seed + 99u); orng.shuffle(ops);
    R5Out r5, r5one;
    if (hostEdgeHessian(x.inst, S, K, C, pr.catWeights.data(), pr.patternWeights.data(), posts.data(), pres.data(), qs.data(), B,
                        ops.data(), (int) ops.size(), x.tipStatesByBuffer, cx.blockSize, r5) != BEAGLE_SUCCESS) {
        mt.why = "R5 topology: " + r5.err; beagleFinalizeInstance(x.inst); return mt;
    }
    hostEdgeHessian(x.inst, S, K, C, pr.catWeights.data(), pr.patternWeights.data(), posts.data(), pres.data(), qs.data(), B,
                    ops.data(), (int) ops.size(), x.tipStatesByBuffer, C, r5one);
    mt.rescaled = r5.rescaledNodes;
    mt.Hnode = toNodeOrderH(pr, x.branches, r5.H);
    const Vec gradNode = toNodeOrderV(pr, x.branches, r5.grad), bgNode = toNodeOrderV(pr, x.branches, e.g);

    auto put = [&](const char* name, double v, double t) { if (t >= 0) mt.err[name] = v / t; }; // stored as error / tolerance
    double sym = 0.0;
    for (int i = 0; i < B; ++i) for (int j = 0; j < B; ++j) {
        const double a = r5.H[(size_t) i*B+j], b = r5.H[(size_t) j*B+i];
        if (!(a == b)) sym = INFINITY;
    }
    mt.err["sym"] = sym;
    put("block", relDiff(r5one.H, r5.H), tol.block);
    put("R5grad-BEAGLE", R1 ? relDiffScaled(gradNode, bgNode, R1->gAbs) : relDiff(r5.grad, e.g), tol.gradBeagle);
    if (R1) {
        if (cx.logLValid) put("logL-R1", relScalar(e.logL, R1->logL), tol.logL);
        put("H-R1", relDiffScaled(mt.Hnode, R1->H, R1->HAbs), tol.h1);
        put("R5grad-R1", relDiffScaled(gradNode, R1->grad, R1->gAbs), tol.grad);
        put("BEAGLEgrad-R1", relDiffScaled(bgNode, R1->grad, R1->gAbs), tol.grad);
    }
    { Vec hd(B), r3(B); for (int b = 0; b < B; ++b) { hd[b] = r5.H[(size_t) b*B+b]; r3[b] = e.g2[b] - e.gsq[b]; } put("diag-R3", relDiff(hd, r3), tol.r3); }
    if (Hscaled) put("scaled-ref", relDiff(mt.Hnode, *Hscaled), tol.scaled);

    // the library: beagleCalculateEdgeHessian on the same inputs (ops in the same scrambled order) against R5 and R1
    {
        const int w0 = 0;
        Vec libH((size_t) B * B, NAN), libG(B, NAN);
        const int rc = beagleCalculateEdgeHessian(x.inst, posts.data(), pres.data(), qs.data(), &w0, B,
                                                  ops.data(), (int) ops.size(), libG.data(), libH.data());
        if (rc != BEAGLE_SUCCESS) {
            mt.why += "beagleCalculateEdgeHessian rc " + std::to_string(rc);
        } else {
            const Vec libNode = toNodeOrderH(pr, x.branches, libH), libGNode = toNodeOrderV(pr, x.branches, libG);
            double lsym = 0.0;
            for (int i = 0; i < B; ++i) for (int j = 0; j < B; ++j) if (!(libH[(size_t) i*B+j] == libH[(size_t) j*B+i])) lsym = INFINITY;
            mt.err["lib-sym"] = lsym;
            put("lib-R5", relDiff(libNode, mt.Hnode), tol.scaled);
            put("libgrad-BEAGLE", R1 ? relDiffScaled(libGNode, bgNode, R1->gAbs) : relDiff(libG, e.g), tol.gradBeagle);
            if (R1) put("lib-R1", relDiffScaled(libNode, R1->H, R1->HAbs), tol.h1);
            // other pattern-block sizes and X tiles give the same H and gradient within the block tolerance
            double eb = 0.0;
            for (const auto& budget : cx.budgets) {
                Vec bH((size_t) B * B, NAN), bG(B, NAN);
                for (const auto& b : budget) setBudget(b.first, b.second);
                const int brc = beagleCalculateEdgeHessian(x.inst, posts.data(), pres.data(), qs.data(), &w0, B,
                                                           ops.data(), (int) ops.size(), bG.data(), bH.data());
                for (const auto& b : budget) setBudget(b.first, 0);
                double bsym = 0.0;
                for (int i = 0; i < B; ++i) for (int j = 0; j < B; ++j) if (!(bH[(size_t) i*B+j] == bH[(size_t) j*B+i])) bsym = INFINITY;
                const double d = (brc == BEAGLE_SUCCESS) ? std::max({relDiff(bH, libH), relDiff(bG, libG), bsym}) : INFINITY;
                eb = std::isfinite(d) ? std::max(eb, d) : INFINITY;
            }
            if (!cx.budgets.empty()) put("lib-budget", eb, tol.block);
            if (cx.repeat) {
                Vec rH((size_t) B * B, NAN), rG(B, NAN);
                const int rrc = beagleCalculateEdgeHessian(x.inst, posts.data(), pres.data(), qs.data(), &w0, B,
                                                           ops.data(), (int) ops.size(), rG.data(), rH.data());
                bool same = rrc == BEAGLE_SUCCESS;
                for (size_t i = 0; same && i < rH.size(); ++i) same = rH[i] == libH[i];
                for (int i = 0; same && i < B; ++i) same = rG[i] == libG[i];
                mt.err["lib-repeat"] = same ? 0.0 : INFINITY;
            }
        }
    }

    // R2 and R4 (central differences; these re-evaluate and overwrite the instance state)
    if (tol.r2 >= 0) {
        std::vector<int> cols = cx.r2cols;
        if (cols.empty()) { cols = {0, B / 2, B - 1}; cols.erase(std::unique(cols.begin(), cols.end()), cols.end()); }
        const std::vector<int> pos = nodePositions(pr, x.branches);
        Vec hostCols, r2; double r4 = 0.0;
        for (int col : cols) {
            const int n = pr.nodeOrder[col];
            int bc = 0; while (x.branches[bc] != n) ++bc;
            Vec lp = *tlen, lm = *tlen; lp[n] += cx.h; lm[n] -= cx.h;
            const Eval ep = fullEvaluate(x, lp), em = fullEvaluate(x, lm);
            for (int bj = 0; bj < B; ++bj) { r2.push_back((ep.g[bj] - em.g[bj]) / (2 * cx.h)); hostCols.push_back(mt.Hnode[(size_t) pos[bj] * B + col]); }
            // |FD - g| / max(1, |g|) <= tol, plus the rounding floor of differencing log L, a sum over C patterns:
            // (4 + sqrt(C)) ulps of |log L| / h
            const double fd = (ep.logL - em.logL) / (2 * cx.h);
            const double floor = (4.0 + std::sqrt((double) C)) * 1.1e-16 * std::fabs(e.logL) / cx.h;
            const double d = std::fabs(fd - e.g[bc]) / (tol.r4 * std::max(1.0, std::fabs(e.g[bc])) + floor);
            r4 = std::isfinite(d) ? std::max(r4, d) : INFINITY;
        }
        put("H-R2", relDiff(hostCols, r2), tol.r2);
        if (cx.logLValid) mt.err["grad-R4"] = r4; // already error / tolerance
    }
    beagleFinalizeInstance(x.inst);
    mt.beagleErrors = gBeagleErrors - errors0;
    return mt;
}

// ---------------------------------------------------------------------------------------------------------------------
// reporting
// ---------------------------------------------------------------------------------------------------------------------
int gRuns = 0, gFailures = 0;
std::map<std::string, double> gWorst;        // "impl|metric" -> worst error / tolerance
std::vector<std::string> gImplOrder;

// Checks a run; extra conditions (e.g. "rescaling happened") are passed as (name, ok) pairs.
void report(const std::string& section, const std::string& prob, const RunSpec& rs, const ImplSpec& is, const Metrics& m,
            const std::vector<std::pair<std::string, bool>>& extra = {}) {
    ++gRuns;
    std::string bad;
    if (!m.ran) bad = m.why;
    else {
        if (!m.implOk) bad += " implName=" + m.impl;
        if (!m.why.empty()) bad += " " + m.why;
        if (m.beagleErrors) bad += " beagleErrors=" + std::to_string(m.beagleErrors);
        for (const auto& kv : m.err) if (!(kv.second <= 1.0)) bad += " " + kv.first;
        for (const auto& ex : extra) if (!ex.second) bad += " " + ex.first;
    }
    if (std::find(gImplOrder.begin(), gImplOrder.end(), is.name) == gImplOrder.end()) gImplOrder.push_back(is.name);
    for (const auto& kv : m.err) { double& w = gWorst[std::string(is.name) + "|" + kv.first]; w = std::max(w, std::isnan(kv.second) ? INFINITY : kv.second); }
    if (!bad.empty()) ++gFailures;
    if (!bad.empty() || gVerbose) {
        printf("%-7s %-22s %-26s %-28s rescaled %3d", section.c_str(), is.name, prob.c_str(), rs.label().c_str(), m.rescaled);
        for (const auto& kv : m.err) printf("  %s %.2g", kv.first.c_str(), kv.second);
        for (const auto& ex : extra) printf("  %s %s", ex.first.c_str(), ex.second ? "ok" : "FAILED");
        printf("%s%s\n", bad.empty() ? "" : "  FAIL:", bad.c_str());
    }
}

// sets t1 / changed for a dirty-path second evaluation: three random branches rescaled by 0.6..1.6
void pickSecond(Context& cx, uint64_t seed) {
    Rng rng(seed * 7u + 1u);
    std::vector<int> nodes = cx.pr->nodeOrder; rng.shuffle(nodes);
    cx.t1 = cx.t0;
    cx.changed.assign(nodes.begin(), nodes.begin() + std::min<size_t>(3, nodes.size()));
    for (int n : cx.changed) cx.t1[n] *= rng.uniform(0.6, 1.6);
}

} // namespace

// ---------------------------------------------------------------------------------------------------------------------
// API contract of beagleCalculateEdgeHessian: every error code, with the outputs untouched after each error
// ---------------------------------------------------------------------------------------------------------------------
namespace {

void contractCheck(const char* what, int rc, int expected, const Vec& H, const Vec& G, double sentinel) {
    ++gRuns;
    bool untouched = true;
    if (expected != BEAGLE_SUCCESS && expected != BEAGLE_ERROR_FLOATING_POINT) {
        for (double v : H) untouched = untouched && v == sentinel;
        for (double v : G) untouched = untouched && v == sentinel;
    }
    const bool ok = (rc == expected) && untouched;
    if (!ok) ++gFailures;
    if (!ok || gVerbose)
        printf("contract %-58s rc %3d (expected %3d)%s%s\n", what, rc, expected, untouched ? "" : "  outputs written",
               ok ? "" : "  FAIL");
}

// The argument and topology cases on one evaluated instance. A case the CPU answers with `code` expects
// mapExpected(code); the stale-partials case expects staleExpected
void contractCases(Run& x, const Problem& pr, int (*mapExpected)(int), int staleExpected) {
    const double sentinel = 12345.0;
    const Tree& t = pr.tree;
    const int B = (int) x.branches.size(), w0 = 0;
    std::vector<int> posts, pres, qs(B, x.kQ);
    for (int n : x.branches) { posts.push_back(x.buf[n]); pres.push_back(x.preBuf[n]); }
    const std::vector<BeagleOperation> ops0 = x.lastPre;
    auto call = [&](const char* what, int expected, std::vector<int> p, std::vector<int> q, std::vector<int> d,
                    std::vector<BeagleOperation> ops, int count, int opCount, int weights = 0,
                    bool nullOut = false, bool nullIn = false) {
        Vec H((size_t) B * B, sentinel), G(B, sentinel);
        const int wi = weights;
        const int rc = beagleCalculateEdgeHessian(x.inst, nullIn ? NULL : p.data(), q.data(), d.data(), &wi, count,
                                                  ops.data(), opCount, G.data(), nullOut ? NULL : H.data());
        char label[96]; snprintf(label, sizeof label, "%s: %s", x.impl.c_str(), what);
        contractCheck(label, rc, mapExpected(expected), H, G, sentinel);
    };
    auto opOfNode = [&](int n) { for (size_t o = 0; o < ops0.size(); ++o) if (ops0[o].destinationPartials == x.preBuf[n]) return (int) o; return -1; };

    call("valid", BEAGLE_SUCCESS, posts, pres, qs, ops0, B, B);
    {   Vec H((size_t) B * B, sentinel); // gradient output may be NULL
        const int rc = beagleCalculateEdgeHessian(x.inst, posts.data(), pres.data(), qs.data(), &w0, B, ops0.data(), B, NULL, H.data());
        contractCheck((x.impl + ": NULL gradient output").c_str(), rc, mapExpected(BEAGLE_SUCCESS), H, {}, sentinel); }
    call("NULL Hessian output", BEAGLE_ERROR_GENERAL, posts, pres, qs, ops0, B, B, 0, true);
    call("NULL input array", BEAGLE_ERROR_GENERAL, posts, pres, qs, ops0, B, B, 0, false, true);
    call("count = 0", BEAGLE_ERROR_OUT_OF_RANGE, posts, pres, qs, ops0, 0, 0);
    call("operationCount != count", BEAGLE_ERROR_OUT_OF_RANGE, posts, pres, qs, ops0, B, B - 1);
    { auto p = posts; p[0] = 1 << 20; call("post index out of range", BEAGLE_ERROR_OUT_OF_RANGE, p, pres, qs, ops0, B, B); }
    { auto d = qs; d[1] = -1; call("derivative matrix index out of range", BEAGLE_ERROR_OUT_OF_RANGE, posts, pres, d, ops0, B, B); }
    call("category weights index out of range", BEAGLE_ERROR_OUT_OF_RANGE, posts, pres, qs, ops0, B, B, 7);
    { auto q = pres; q[1] = q[0]; call("duplicate pre buffer", BEAGLE_ERROR_OUT_OF_RANGE, posts, q, qs, ops0, B, B); }
    { auto p = posts; p[1] = p[0]; call("duplicate post buffer", BEAGLE_ERROR_OUT_OF_RANGE, p, pres, qs, ops0, B, B); }
    { auto o = ops0; o[0].destinationPartials = x.buf[t.root];
      call("op destination in no pre array", BEAGLE_ERROR_OUT_OF_RANGE, posts, pres, qs, o, B, B); }
    { auto o = ops0; o[opOfNode(t.children[t.root][0])].child1Partials = x.buf[t.root]; // a second root prior
      call("two root buffers", BEAGLE_ERROR_OUT_OF_RANGE, posts, pres, qs, o, B, B); }
    {   // the root's child names a descendant's pre buffer as its parent: a cycle, and no root
        int rc0 = t.children[t.root][0]; int deep = rc0; while (!t.children[deep].empty()) deep = t.children[deep][0];
        auto o = ops0; for (int c : t.children[t.root]) o[opOfNode(c)].child1Partials = x.preBuf[deep];
        call("cycle (root prior is a pre buffer)", BEAGLE_ERROR_OUT_OF_RANGE, posts, pres, qs, o, B, B); }
    {   // a node with three children: move a grandchild under an internal node that already has two
        int k = -1; for (int n : t.postInternal) if (n != t.root && t.children[n].size() == 2) { k = n; break; }
        int other = -1; for (int n : pr.nodeOrder) if (n != k && t.parent[n] != k && t.parent[n] != -1 && n != t.parent[k]) { bool under = false; for (int p = t.parent[n]; p != -1; p = t.parent[p]) under = under || p == k; if (!under && n != k) { other = n; break; } }
        auto o = ops0; o[opOfNode(other)].child1Partials = x.preBuf[k];
        call("node with three children", BEAGLE_ERROR_OUT_OF_RANGE, posts, pres, qs, o, B, B); }
    {   auto o = ops0; const int a = opOfNode(t.children[t.root][0]); o[a].child2Partials = x.buf[t.children[t.root][0]];
        call("sibling post buffer mismatch", BEAGLE_ERROR_OUT_OF_RANGE, posts, pres, qs, o, B, B); }
    {   auto o = ops0; const int a = opOfNode(t.children[t.root][0]); o[a].child2TransitionMatrix = x.mat[t.children[t.root][0]];
        call("sibling P mismatch", BEAGLE_ERROR_OUT_OF_RANGE, posts, pres, qs, o, B, B); }
    {   // TOP: child1TransitionMatrix is the parent's own branch, NONE below the root
        auto o = ops0;
        for (auto& op : o) {
            int n = -1; for (int v = 0; v < t.M; ++v) if (x.preBuf[v] == op.destinationPartials) n = v;
            const int par = t.parent[n];
            op.child1TransitionMatrix = (par == t.root) ? BEAGLE_OP_NONE : x.mat[par];
        }
        call("TOP operation list", BEAGLE_ERROR_OUT_OF_RANGE, posts, pres, qs, o, B, B); }
    {   // stale post-order partials: one branch's matrix changes after the traversals
        int c = -1; for (int n : t.postInternal) if (n != t.root) { c = t.children[n][0]; break; }
        const double len = pr.tree.length[c] * 1.7; const int mi = x.mat[c];
        beagleUpdateTransitionMatrices(x.inst, 0, &mi, NULL, NULL, &len, 1);
        Vec H((size_t) B * B, sentinel), G(B, sentinel);
        const int rc = beagleCalculateEdgeHessian(x.inst, posts.data(), pres.data(), qs.data(), &w0, B, ops0.data(), B,
                                                  G.data(), H.data());
        contractCheck((x.impl + ": stale post-order partials (P changed)").c_str(), rc, staleExpected, H, G, sentinel);
        fullEvaluate(x, pr.tree.length);
    }
}

int sameCode(int code) { return code; }

void contractTests(const std::vector<ImplSpec>& impls) {
    const double sentinel = 12345.0;
    for (const ImplSpec& is : {impls[0], impls.back()}) { // CPU-Double and a single-precision class
        const ProblemSpec ps{is.S, 8, 9, 2, true, false, false, 1.0, 8800u + is.S, 0, false};
        const Problem pr = makeProblem(ps);
        Run x; RunSpec rs; rs.mode = M_RAW; rs.preScale = true;
        if (setup(x, pr, is, rs, ps.seed).empty()) { ++gRuns; ++gFailures; printf("contract: no instance\n"); continue; }
        fullEvaluate(x, pr.tree.length);
        contractCases(x, pr, sameCode, BEAGLE_ERROR_GENERAL);
        beagleFinalizeInstance(x.inst);
    }

    // spectral instances refuse without writing
    {
        const ProblemSpec ps{5, 8, 9, 2, false, false, false, 1.0, 8900u, 0, false};
        const Problem pr = makeProblem(ps);
        const int N = pr.tree.N, M = pr.tree.M, B = (int) pr.nodeOrder.size();
        BeagleInstanceDetails d;
        const int inst = beagleCreateInstance(N, 2 * M, N, 5, pr.C, 1, M + 2, pr.K, 0, NULL, 0, BEAGLE_FLAG_SPECTRAL_REPRESENTATION,
                                              BEAGLE_FLAG_PROCESSOR_CPU | BEAGLE_FLAG_PRECISION_DOUBLE | BEAGLE_FLAG_SPECTRAL_REPRESENTATION, &d);
        if (inst >= 0) {
            std::vector<int> idx(B); std::iota(idx.begin(), idx.end(), 0);
            std::vector<BeagleOperation> ops(B, BeagleOperation{0, -1, -1, 0, 0, -1, -1});
            Vec H((size_t) B * B, sentinel), G(B, sentinel); const int w0 = 0;
            const int rc = beagleCalculateEdgeHessian(inst, idx.data(), idx.data(), idx.data(), &w0, B, ops.data(), B, G.data(), H.data());
            contractCheck((std::string(d.implName) + ": spectral refuses").c_str(), rc, BEAGLE_ERROR_NO_IMPLEMENTATION, H, G, sentinel);
            beagleFinalizeInstance(inst);
        }
    }

    // a deep ladder: with only post-order rescaling the local likelihoods underflow (FLOATING_POINT, outputs written);
    // with pre-order rescaling too, the Hessian is finite and its diagonal and gradient match R3 and BEAGLE's gradient
    {
        const ImplSpec is = impls[0];
        const ProblemSpec ps{4, 600, 2, 1, false, true, false, 0.25, 9100u, 0, false};
        const Problem pr = makeProblem(ps);
        for (int preScale = 0; preScale < 2; ++preScale) {
            Run x; RunSpec rs; rs.mode = M_RAW; rs.preScale = preScale == 1;
            if (setup(x, pr, is, rs, ps.seed).empty()) { ++gRuns; ++gFailures; continue; }
            const Eval e = fullEvaluate(x, pr.tree.length);
            const int B = (int) x.branches.size(), w0 = 0;
            std::vector<int> posts, pres, qs(B, x.kQ);
            for (int n : x.branches) { posts.push_back(x.buf[n]); pres.push_back(x.preBuf[n]); }
            Vec H((size_t) B * B, sentinel), G(B, sentinel);
            const int rc = beagleCalculateEdgeHessian(x.inst, posts.data(), pres.data(), qs.data(), &w0, B,
                                                      x.lastPre.data(), (int) x.lastPre.size(), G.data(), H.data());
            if (!preScale) {
                contractCheck("ladder 600 tips, pre-order unscaled: underflow", rc, BEAGLE_ERROR_FLOATING_POINT, H, G, sentinel);
            } else {
                Vec hd(B), r3(B); for (int b = 0; b < B; ++b) { hd[b] = H[(size_t) b * B + b]; r3[b] = e.g2[b] - e.gsq[b]; }
                const double eDiag = relDiff(hd, r3), eGrad = relDiff(G, e.g);
                const bool ok = eDiag <= 1e-9 && eGrad <= 1e-11;
                contractCheck("ladder 600 tips, pre-order rescaled", ok ? rc : -999, BEAGLE_SUCCESS, H, G, sentinel);
                if (gVerbose || !ok) printf("  ladder diag-R3 %.2g grad %.2g\n", eDiag, eGrad);
            }
            beagleFinalizeInstance(x.inst);
        }
    }
}

// hessiantest --gpu N: the GPU edge Hessian on resource N (GPU_HESSIAN_PROPOSAL.md). Where the GPU computes it (the
// double-precision CUDA modules), every contract case expects the CPU's code; elsewhere every call refuses with
// NO_IMPLEMENTATION before reading an argument. Outputs must be untouched after an error. Also: unset
// BEAGLE_HESSIAN_GPU, single precision and degree-2 nodes refuse; an unset category-weights
// index is OUT_OF_RANGE; at padded S > 4 the MANUAL transpose convention (each operation names the transposed copy of
// its own branch's P) is accepted under MANUAL and refused under AUTO. gpuAccuracyTests then compares H and the
// gradient with the CPU's on the same problems. gpuContractTests returns false if no double-precision GPU instance can
// be created on resource N.
bool gGpuComputes = false; // the resource's double-precision module has the Hessian kernels

int gpuExpected(int code) { return gGpuComputes ? code : BEAGLE_ERROR_NO_IMPLEMENTATION; }

void setHessianGpu(bool on) {
#ifdef _WIN32
    _putenv_s("BEAGLE_HESSIAN_GPU", on ? "1" : "");
#else
    if (on) setenv("BEAGLE_HESSIAN_GPU", "1", 1); else unsetenv("BEAGLE_HESSIAN_GPU");
#endif
}

bool gpuContractTests(int resource) {
    const double sentinel = 12345.0;
    const ImplSpec gpuDouble{"GPU-Double", 4, 0, false, resource};
    // one Hessian call with every output preset to the sentinel
    auto hessian = [&](Run& x, const std::vector<BeagleOperation>& ops, int weights, const char* what, int expected) {
        const int B = (int) x.branches.size();
        std::vector<int> posts, pres, qs(B, x.kQ);
        for (int n : x.branches) { posts.push_back(x.buf[n]); pres.push_back(x.preBuf[n]); }
        Vec H((size_t) B * B, sentinel), G(B, sentinel);
        const int rc = beagleCalculateEdgeHessian(x.inst, posts.data(), pres.data(), qs.data(), &weights, B, ops.data(),
                                                  (int) ops.size(), G.data(), H.data());
        char label[112]; snprintf(label, sizeof label, "%s: %s", x.impl.c_str(), what);
        contractCheck(label, rc, expected, H, G, sentinel);
    };

    // S = 4, evaluated: first with BEAGLE_HESSIAN_GPU unset, then every CPU contract case
    {
        const ProblemSpec ps{4, 8, 9, 2, false, false, false, 1.0, 8800u + 4, 0, false};
        const Problem pr = makeProblem(ps);
        Run x; RunSpec rs; rs.mode = M_NONE; rs.eigenCount = 2;
        rs.rootViaSetPartials = true; // the GPU has no beagleSetRootPrePartials
        setHessianGpu(false);
        if (setup(x, pr, gpuDouble, rs, ps.seed).empty()) return false;
        fullEvaluate(x, pr.tree.length);
        hessian(x, x.lastPre, 0, "BEAGLE_HESSIAN_GPU unset", BEAGLE_ERROR_NO_IMPLEMENTATION);
        setHessianGpu(true);
        {   // does this resource compute it? CUDA and OpenCL must
            const int B = (int) x.branches.size(), w0 = 0;
            std::vector<int> posts, pres, qs(B, x.kQ);
            for (int n : x.branches) { posts.push_back(x.buf[n]); pres.push_back(x.preBuf[n]); }
            Vec H((size_t) B * B), G(B);
            gGpuComputes = beagleCalculateEdgeHessian(x.inst, posts.data(), pres.data(), qs.data(), &w0, B,
                                                      x.lastPre.data(), B, G.data(), H.data()) != BEAGLE_ERROR_NO_IMPLEMENTATION;
            const bool must = x.impl.compare(0, 4, "CUDA") == 0 || x.impl.compare(0, 6, "OpenCL") == 0;
            printf("hessiantest --gpu %d: %s, which %s the Hessian\n", resource, x.impl.c_str(),
                   gGpuComputes ? "computes" : "refuses");
            ++gRuns;
            if (must && !gGpuComputes) { ++gFailures; printf("  FAIL: %s must compute it\n", x.impl.c_str()); }
        }
        contractCases(x, pr, gpuExpected, gpuExpected(BEAGLE_ERROR_GENERAL));
        hessian(x, x.lastPre, 1, "category weights index never set", gpuExpected(BEAGLE_ERROR_OUT_OF_RANGE));
        setBudget("BEAGLE_HESSIAN_GPU_PASS_BYTES", 1); // less than one pattern per pass
        hessian(x, x.lastPre, 0, "pass budget below one pattern", gpuExpected(BEAGLE_ERROR_OUT_OF_MEMORY));
        setBudget("BEAGLE_HESSIAN_GPU_PASS_BYTES", 0);
        beagleFinalizeInstance(x.inst);
    }
    // instance-level refusal: single precision. Not evaluated: the refusal comes before any argument is read
    {
        const ProblemSpec ps{4, 8, 9, 2, false, false, false, 1.0, 8810u, 0, false};
        const Problem pr = makeProblem(ps);
        ImplSpec single = gpuDouble; single.single = true;
        Run x; RunSpec rs; rs.mode = M_NONE;
        if (setup(x, pr, single, rs, ps.seed).empty()) {
            ++gRuns; ++gFailures; printf("gpu contract: no single-precision instance\n");
        } else {
            hessian(x, preOps(x, false), 0, "single precision refuses", BEAGLE_ERROR_NO_IMPLEMENTATION);
            beagleFinalizeInstance(x.inst);
        }
    }
    // degree-2 nodes, inside the tree and at the root (GPU post- and pre-order refuse them too, so not evaluated)
    for (int rootDeg2 = 0; rootDeg2 < 2; ++rootDeg2) {
        const ProblemSpec ps{4, 8, 9, 2, false, false, false, 1.0, 8820u, rootDeg2 ? 0 : 1, rootDeg2 == 1};
        const Problem pr = makeProblem(ps);
        Run x; RunSpec rs; rs.mode = M_NONE;
        if (setup(x, pr, gpuDouble, rs, ps.seed).empty()) { ++gRuns; ++gFailures; continue; }
        hessian(x, preOps(x, false), 0, rootDeg2 ? "degree-2 root refuses" : "degree-2 node refuses",
                BEAGLE_ERROR_NO_IMPLEMENTATION);
        beagleFinalizeInstance(x.inst);
    }
    // a deep ladder with only post-order rescaling: the pre-order partials underflow, so FLOATING_POINT with the
    // outputs written (gpuAccuracyTests has the same ladder with pre-order rescaling)
    {
        const ProblemSpec ps{4, 600, 2, 1, false, true, false, 0.25, 9100u, 0, false};
        const Problem pr = makeProblem(ps);
        Run x; RunSpec rs; rs.mode = M_RAW; rs.rootViaSetPartials = true;
        if (setup(x, pr, gpuDouble, rs, ps.seed).empty()) { ++gRuns; ++gFailures; }
        else {
            fullEvaluate(x, pr.tree.length);
            hessian(x, x.lastPre, 0, "ladder 600 tips, pre-order unscaled: underflow",
                    gpuExpected(BEAGLE_ERROR_FLOATING_POINT));
            beagleFinalizeInstance(x.inst);
        }
    }
    // padded S > 4, evaluated: under MANUAL the list names the transposed copies (P comes from the sibling's
    // operation); under AUTO transpose the list names P itself, and the MANUAL-convention list is refused
    {
        const ProblemSpec ps{5, 8, 9, 2, false, false, false, 1.0, 8830u, 0, false};
        const Problem pr = makeProblem(ps);
        for (int autoT = 0; autoT < 2; ++autoT) {
            ImplSpec is = gpuDouble; is.S = 5; is.transpose = autoT ? BEAGLE_FLAG_PREORDER_TRANSPOSE_AUTO : 0;
            Run x; RunSpec rs; rs.mode = M_NONE; rs.rootViaSetPartials = true;
            if (setup(x, pr, is, rs, ps.seed).empty()) { ++gRuns; ++gFailures; continue; }
            fullEvaluate(x, pr.tree.length);
            hessian(x, x.lastPre, 0, autoT ? "S=5 AUTO transpose" : "S=5 MANUAL", gpuExpected(BEAGLE_SUCCESS));
            if (autoT) {
                std::vector<BeagleOperation> manual = x.lastPre;
                for (auto& op : manual) op.child1TransitionMatrix = x.kQ; // a "transposed copy"
                hessian(x, manual, 0, "S=5 AUTO transpose, MANUAL-convention list", gpuExpected(BEAGLE_ERROR_OUT_OF_RANGE));
            }
            beagleFinalizeInstance(x.inst);
        }
    }
    return true;
}

// The GPU's H and gradient against the CPU's (CPU-Double, itself checked against R1-R5 above) on the same problems
// and scaling modes: relative differences of at most 1e-11 (H, scaled by max |H|) and 1e-12 (gradient, scaled by
// max |g|); bitwise symmetric; a second identical call bitwise equal; forced passes (BEAGLE_HESSIAN_GPU_PASS_BYTES)
// within 1e-12 of one pass. S > 4 runs use PREORDER_TRANSPOSE_AUTO, as BEAST does, plus MANUAL runs with transposed
// copies. AUTO runs (P4) also compare the log likelihood, which needs the GPU's 16-bit AUTO exponents. Known GPU
// bugs are avoided (GPU_HESSIAN_PROPOSAL decision 3): no ALWAYS scaling, no LOG reuse
// BeagleGPUImpl::calcEdgeHessianDevice's bytes per pattern, for a pass budget of a given number of patterns
size_t gpuBytesPerPattern(int S, int N, int K) {
    int SP = 4;
    if (S > 4) for (int p : {16, 32, 48, 64, 80, 128, 192, 256}) if (p >= S) { SP = p; break; }
    const size_t m = 2 * (size_t) N - 2, nodes = N;
    return sizeof(double) * (size_t) K * SP * (3 * m + 7 * nodes) + sizeof(double) * (3 * m * K + 3 * m) +
           sizeof(int) * m * K;
}

void gpuAccuracyTests(int resource) {
    struct Case { const char* name; int S, N, C, K; bool caterpillar, complexModel, tiny; double scale; Mode mode;
                  bool preScale; long long transpose; };
    const long long AUTO_T = BEAGLE_FLAG_PREORDER_TRANSPOSE_AUTO;
    const std::vector<Case> cases = {
        {"rnd8 S=4 K=4",            4,   8,  37, 4, false, false, false, 1.0,  M_NONE, false, 0},
        {"rnd8 S=4 K=1",            4,   8,  37, 1, false, false, false, 1.0,  M_NONE, false, 0},
        {"rnd8 S=4 K=3 complex",    4,   8,  37, 3, false, true,  false, 1.0,  M_NONE, false, 0},
        {"rnd40 S=4 K=4 RAW",       4,  40, 101, 4, false, false, false, 1.0,  M_RAW,  false, 0},
        {"rnd40 S=4 K=4 RAW+pre",   4,  40, 101, 4, false, false, false, 1.0,  M_RAW,  true,  0},
        {"rnd40 S=4 K=2 LOG+pre",   4,  40, 101, 2, false, false, false, 1.0,  M_LOG,  true,  0},
        {"rnd40 S=4 K=4 DYNAMIC",   4,  40, 101, 4, false, false, false, 1.0,  M_DYNAMIC, false, 0},
        {"lad60 S=4 K=4",           4,  60,  64, 4, true,  false, false, 1.0,  M_RAW,  true,  0},
        {"rnd12 S=4 K=4 tiny tips", 4,  12,  29, 4, false, false, true,  1.0,  M_RAW,  true,  0},
        {"rnd8 S=5 K=4 AUTO-T",     5,   8,  37, 4, false, false, false, 1.0,  M_NONE, false, AUTO_T},
        {"rnd8 S=5 K=4 MANUAL-T",   5,   8,  37, 4, false, false, false, 1.0,  M_NONE, false, 0},
        {"rnd8 S=6 K=2 complex",    6,   8,  37, 2, false, true,  false, 1.0,  M_NONE, false, AUTO_T},
        {"rnd30 S=20 K=4 RAW+pre", 20,  30,  45, 4, false, false, false, 1.0,  M_RAW,  true,  AUTO_T},
        {"rnd30 S=20 K=4 MANUAL-T",20,  30,  45, 4, false, false, false, 1.0,  M_RAW,  true,  0},
        {"lad25 S=61 K=4",         61,  25,  17, 4, true,  false, false, 1.0,  M_RAW,  true,  AUTO_T},
        // the chained walk at 16 to 48 padded states (kernelHessianChainX): split chunks (Z > 1), and one chunk (Z = 1);
        // the random trees also have light sides (a wide node whose smaller child has at most 8 walkers)
        {"lad80 S=20 K=4 RAW+pre", 20,  80,  45, 4, true,  false, false, 1.0,  M_RAW,  true,  AUTO_T},
        {"lad40 S=20 K=1 C=9",     20,  40,   9, 1, true,  false, false, 1.0,  M_RAW,  true,  0},
        {"lad70 S=12 K=3 cplx",    12,  70,  50, 3, true,  true,  false, 1.0,  M_RAW,  true,  AUTO_T},
        {"rnd120 S=8 K=4 RAW+pre",  8, 120,  33, 4, false, false, false, 1.0,  M_RAW,  true,  0},
        {"rnd90 S=32 K=2 MANUAL-T",32,  90,  21, 2, false, false, false, 1.0,  M_RAW,  true,  0},
        {"rnd60 S=20 K=1 C=9",     20,  60,   9, 1, false, false, false, 1.0,  M_RAW,  true,  0},
        {"lad60 S=45 K=2 RAW+pre", 45,  60,  19, 2, true,  false, false, 1.0,  M_RAW,  true,  AUTO_T},
        {"rnd70 S=40 K=3 cplx",    40,  70,  20, 3, false, true,  false, 1.0,  M_RAW,  true,  AUTO_T},
        {"rnd80 S=61 K=1 C=7",     61,  80,   7, 1, false, false, false, 1.0,  M_RAW,  true,  0},
        {"rnd200 S=4 K=4 RAW+pre",  4, 200, 300, 4, false, false, false, 1.0,  M_RAW,  true,  0},
        {"lad600 S=4 K=1 RAW+pre",  4, 600,   2, 1, true,  false, false, 0.25, M_RAW,  true,  0},
        {"rnd300 S=4 K=4 C=17",     4, 300,  17, 4, false, false, false, 1.0,  M_RAW,  true,  0},
        {"rnd300 S=4 K=1 C=17",     4, 300,  17, 1, false, false, false, 1.0,  M_RAW,  true,  0},
        // AUTO scaling (P4): each (pattern, category) keeps its own exponents, which the Hessian aligns. Random trees:
        // AUTO rescales only nodes whose children both hold partials, which a ladder of compact tips never has
        {"rnd200 S=4 K=4 AUTO",     4, 200, 300, 4, false, false, false, 1.0,  M_AUTO, false, 0},
        {"rnd200 S=4 K=1 AUTO",     4, 200, 300, 1, false, false, false, 1.0,  M_AUTO, false, 0},
        {"rnd200 S=4 K=3 AUTO cplx",4, 200,  57, 3, false, true,  false, 1.0,  M_AUTO, false, 0},
        {"rnd400 S=4 K=2 AUTO long",4, 400,  64, 2, false, false, false, 2.0,  M_AUTO, false, 0},
        {"rnd60 S=4 K=4 AUTO tiny", 4,  60,  29, 4, false, false, true,  1.0,  M_AUTO, false, 0},
        {"rnd150 S=20 K=2 AUTO",   20, 150,  45, 2, false, false, false, 1.0,  M_AUTO, false, AUTO_T},
        {"rnd100 S=61 K=4 AUTO",   61, 100,  17, 4, false, false, false, 1.0,  M_AUTO, false, AUTO_T},
    };
    const ImplSpec cpuDouble{"CPU-Double", 4, BEAGLE_FLAG_VECTOR_NONE, false};
    setHessianGpu(true);
    for (const Case& c : cases) {
        const ProblemSpec ps{c.S, c.N, c.C, c.K, c.complexModel, c.caterpillar, c.tiny, c.scale, 9300u + c.N + c.S, 0,
                             false};
        const Problem pr = makeProblem(ps);
        RunSpec rs; rs.mode = c.mode; rs.preScale = c.preScale; rs.rootViaSetPartials = true;
        ImplSpec cs = cpuDouble; cs.S = c.S;
        ImplSpec gs{"GPU-Double", c.S, 0, false, resource, c.transpose};
        Run xc, xg;
        if (setup(xg, pr, gs, rs, ps.seed).empty() && c.mode == M_DYNAMIC) { // DYNAMIC: CUDA only
            if (gVerbose) printf("gpu accuracy %-26s skipped: no DYNAMIC instance on this resource\n", c.name);
            continue;
        }
        ++gRuns;
        if (xg.inst < 0 || setup(xc, pr, cs, rs, ps.seed).empty()) {
            ++gFailures; printf("gpu accuracy %-26s no instance  FAIL\n", c.name); continue;
        }
        const double lc = fullEvaluate(xc, pr.tree.length).logL;
        const int errorsBeforeGpu = gBeagleErrors;
        const double lg = fullEvaluate(xg, pr.tree.length).logL;
        const double eL = std::fabs(lg - lc) / std::max(1.0, std::fabs(lc));
        if (c.mode == M_AUTO && c.S > 4 && !std::isfinite(lg) && xg.impl.compare(0, 4, "CUDA") == 0) {
            // a known GPU bug (decision 3): CUDA's AUTO partials above 4 states are NaN once a node's children both
            // hold partials; the Hessian refuses them (GENERAL, from its residual check). Runs again once fixed
            --gRuns;
            gBeagleErrors = errorsBeforeGpu; // the GPU evaluation's own (its root likelihood is not finite)
            printf("gpu accuracy %-26s skipped: CUDA AUTO log likelihood is %g (known bug above 4 states)\n", c.name, lg);
            beagleFinalizeInstance(xc.inst); beagleFinalizeInstance(xg.inst);
            continue;
        }
        const int B = (int) xc.branches.size(), w0 = 0;
        auto call = [&](Run& x, Vec& H, Vec& G) {
            std::vector<int> posts, pres, qs(B, x.kQ);
            for (int n : x.branches) { posts.push_back(x.buf[n]); pres.push_back(x.preBuf[n]); }
            H.assign((size_t) B * B, 0.0); G.assign(B, 0.0);
            return beagleCalculateEdgeHessian(x.inst, posts.data(), pres.data(), qs.data(), &w0, B, x.lastPre.data(),
                                              (int) x.lastPre.size(), G.data(), H.data());
        };
        Vec Hc, Gc, Hg, Gg, Hg2, Gg2, Hp, Gp;
        const int rcC = call(xc, Hc, Gc), rcG = call(xg, Hg, Gg), rcG2 = call(xg, Hg2, Gg2);
        setBudget("BEAGLE_HESSIAN_GPU_PASS_BYTES", 3 * gpuBytesPerPattern(c.S, c.N, c.K) + 1); // passes of 3 patterns
        const int rcP = call(xg, Hp, Gp);
        setBudget("BEAGLE_HESSIAN_GPU_PASS_BYTES", 0);
        Vec Hr, Gr; // the level-by-level walk (the reference for the chained walk at 4 to 48 padded states)
        setBudget("BEAGLE_HESSIAN_GPU_REFERENCE", 1);
        const int rcR = call(xg, Hr, Gr);
        setBudget("BEAGLE_HESSIAN_GPU_REFERENCE", 0);
        const double eR = std::max(relDiff(Hg, Hr), relDiff(Gg, Gr));
        bool sym = true;
        for (int i = 0; i < B && sym; ++i) for (int j = 0; j < i; ++j) if (!(Hg[(size_t) i*B+j] == Hg[(size_t) j*B+i])) { sym = false; break; }
        const bool repeat = Hg == Hg2 && Gg == Gg2;
        const double eH = relDiff(Hg, Hc), eG = relDiff(Gg, Gc), eP = std::max(relDiff(Hp, Hg), relDiff(Gp, Gg));
        const bool ok = rcC == BEAGLE_SUCCESS && rcG == BEAGLE_SUCCESS && rcG2 == BEAGLE_SUCCESS && rcP == BEAGLE_SUCCESS &&
                        rcR == BEAGLE_SUCCESS && eH <= 1e-11 && eG <= 1e-12 && eP <= 1e-12 && eR <= 1e-13 && sym && repeat &&
                        eL <= 1e-12;
        if (!ok) ++gFailures;
        if (!ok || gVerbose)
            printf("gpu accuracy %-26s m=%3d rc %d/%d/%d/%d/%d  logL %.2g  H %.2g  grad %.2g  passes %.2g  reference %.2g  %s%s%s\n",
                   c.name, B, rcC, rcG, rcG2, rcP, rcR, eL, eH, eG, eP, eR, sym ? "symmetric" : "NOT symmetric",
                   repeat ? "" : ", repeat differs", ok ? "" : "  FAIL");
        beagleFinalizeInstance(xc.inst);
        beagleFinalizeInstance(xg.inst);
    }
    setHessianGpu(false);
}

// A tree large enough (m = 298 branches) that the m x m work after the jobs (the jobs' sum, H in tiles, the scatter
// into branch order) is split over the 4 threads: H and the gradient with 4 threads, also as two jobs and with every
// node's slots split, against one thread; H must be bitwise symmetric. The 4-state case with 150 patterns is below
// the partials' least pattern count for threads (256), which the Hessian does not have
void largeThreadTests(const std::vector<ImplSpec>& impls) {
    std::vector<std::pair<ImplSpec, int>> cases = {{impls[1], 150}, {impls[0], 1024}};
#ifdef HESSIANTEST_HAVE_SSE
    cases.push_back({{"CPU-4State-SSE-Double", 4, BEAGLE_FLAG_VECTOR_SSE, false}, 1024});
    cases.push_back({{"CPU-4State-SSE-Double", 4, BEAGLE_FLAG_VECTOR_SSE, false}, 150});
#endif
    for (const auto& cs : cases) {
        const ImplSpec& is = cs.first;
        const ProblemSpec ps{is.S, 150, cs.second, 2, false, false, false, 1.0, 9150u + is.S, 0, false};
        const Problem pr = makeProblem(ps);
        const size_t m = pr.nodeOrder.size();
        // H and the gradient with `threads` threads under the given budgets; false if no instance or a call failed
        auto hessian = [&](int threads, size_t accumulatorBytes, size_t slotFlops, Vec& H, Vec& G, std::string& impl) {
            Run x; RunSpec rs; rs.mode = M_RAW; rs.preScale = true; rs.threads = threads;
            impl = setup(x, pr, is, rs, ps.seed);
            if (impl.empty()) return false;
            fullEvaluate(x, pr.tree.length);
            const int B = (int) x.branches.size(), w0 = 0;
            std::vector<int> posts, pres, qs(B, x.kQ);
            for (int b : x.branches) { posts.push_back(x.buf[b]); pres.push_back(x.preBuf[b]); }
            H.assign((size_t) B * B, NAN); G.assign(B, NAN);
            setBudget("BEAGLE_HESSIAN_ACCUMULATOR_BYTES", accumulatorBytes);
            setBudget("BEAGLE_HESSIAN_SLOT_FLOPS", slotFlops);
            const int rc = beagleCalculateEdgeHessian(x.inst, posts.data(), pres.data(), qs.data(), &w0, B,
                                                      x.lastPre.data(), (int) x.lastPre.size(), G.data(), H.data());
            setBudget("BEAGLE_HESSIAN_ACCUMULATOR_BYTES", 0);
            setBudget("BEAGLE_HESSIAN_SLOT_FLOPS", 0);
            beagleFinalizeInstance(x.inst);
            return rc == BEAGLE_SUCCESS;
        };
        Vec H1, G1;
        std::string impl1;
        ++gRuns;
        if (!hessian(1, 0, 0, H1, G1, impl1)) {
            ++gFailures;
            printf("large-threads %s: one thread failed  FAIL\n", is.name);
            continue;
        }
        const size_t twoJobs = 2 * sizeof(double) * m * m;
        struct Variant { const char* label; size_t accumulator, slot; };
        const Variant variants[] = {{"4 threads", 0, 0}, {"4 threads, 2 jobs", twoJobs, 0},
                                    {"4 threads, slots split", 1, 1}, {"4 threads, 2 jobs, slots split", twoJobs, 1}};
        for (const Variant& v : variants) {
            Vec H, G;
            std::string impl;
            ++gRuns;
            const bool ran = hessian(4, v.accumulator, v.slot, H, G, impl);
            bool sym = ran;
            for (size_t i = 0; i < m && sym; ++i)
                for (size_t j = 0; j < i; ++j) if (!(H[i * m + j] == H[j * m + i])) { sym = false; break; }
            const double eH = ran ? relDiff(H, H1) : INFINITY, eG = ran ? relDiff(G, G1) : INFINITY;
            const bool ok = ran && impl == is.name && sym && eH <= 1e-10 && eG <= 1e-11;
            if (!ok) ++gFailures;
            printf("large-threads %-22s m=%zu C=%d %-32s H %.2g, grad %.2g, %s%s\n", impl.c_str(), m, pr.C, v.label,
                   eH, eG, sym ? "symmetric" : "NOT symmetric", ok ? "" : "  FAIL");
        }
    }
}

// -bench (not run by ctest; skips every other test): beagleCalculateEdgeHessian timed on random and ladder trees,
// N = 100, 500, 2000 tips, S = 4, 20, 61, K = 4, on the plain and the SSE double class, under the default budgets.
// The pattern count C is chosen so each call does about 4e10 flops. Flop counts per pattern and category: case 2,
// 2 S per (i, j) pair across a node's children; lifts, 2 S^2 per subtree branch below every branch; case 1, 2 S per
// branch pair. The time includes the checks.
// The last column is the speedup with 4 CPU threads (BEAGLE_FLAG_THREADING_CPP and setCPUThreadCount).
void benchTests(const std::vector<ImplSpec>& impls) {
    printf("%-7s %5s %3s %5s %-22s %6s %8s %8s %8s %8s %9s %9s %7s\n", "tree", "N", "S", "C", "class", "sec",
           "case2 GF", "lift GF", "case1 GF", "total GF", "GF/s", "us/pat", "4thr x");
    // HESSIANTEST_BENCH_S (a comma list, e.g. "4") limits the state counts
    std::vector<int> states;
    if (const char* env = getenv("HESSIANTEST_BENCH_S")) {
        for (const char* c = env; *c; ) {
            char* e;
            const long v = strtol(c, &e, 10);
            if (e == c) break;
            states.push_back((int) v);
            c = (*e == ',') ? e + 1 : e;
        }
    }
    if (states.empty()) states = {4, 20, 61};
    for (int ladder = 0; ladder < 2; ++ladder) for (int N : {100, 500, 2000}) for (int S : states)
    for (const char* want : (S == 4) ? std::vector<const char*>{"CPU-4State-Double", "CPU-4State-SSE-Double"}
                                     : std::vector<const char*>{"CPU-Double", "CPU-SSE-Double"}) {
        // the plain and the SSE double class for S (the SSE one only when built)
        ImplSpec is = impls[0];
        bool found = false;
        for (const ImplSpec& c : impls) if (std::string(want) == c.name) { is = c; found = true; break; }
        if (!found) continue;
        is.S = S;
        const int K = 4;
        // flops per pattern from the tree shape: n(c) = branches in the subtree of c, including c
        ProblemSpec ps{S, N, 1, K, false, ladder == 1, false, 1.0, 8100u + N + S, 0, false};
        const Tree shape = makeProblem(ps).tree;
        std::vector<double> n(shape.M, 1.0);
        double pairs = 0.0, lifted = 0.0, below = 0.0;
        for (int k : shape.postInternal) {
            const auto& ch = shape.children[k];
            n[k] = 1.0;
            for (int c : ch) { n[k] += n[c]; lifted += n[c]; }
            if (ch.size() == 2) pairs += n[ch[0]] * n[ch[1]];
            if (k != shape.root) below += n[k] - 1.0;
        }
        const double f2 = 2.0 * pairs * K * S, fl = 2.0 * lifted * K * S * S, f1 = 2.0 * below * K * S;
        ps.C = (int) std::max(4.0, std::min(2000.0, std::floor(4e10 / (f2 + fl + f1))));
        const Problem pr = makeProblem(ps);
        // the best of two calls, single-threaded and with 4 CPU threads
        auto timeCalls = [&](int threads, std::string& impl) -> double {
            Run x; RunSpec rs; rs.mode = M_RAW; rs.preScale = true; rs.threads = threads;
            impl = setup(x, pr, is, rs, ps.seed);
            if (impl.empty()) { printf("bench: no instance\n"); ++gFailures; return NAN; }
            fullEvaluate(x, pr.tree.length);
            const int B = (int) x.branches.size(), w0 = 0;
            std::vector<int> posts, pres, qs(B, x.kQ);
            for (int b : x.branches) { posts.push_back(x.buf[b]); pres.push_back(x.preBuf[b]); }
            Vec H((size_t) B * B), G(B);
            double best = INFINITY;
            for (int rep = 0; rep < 2; ++rep) {
                const auto t0 = std::chrono::steady_clock::now();
                const int rc = beagleCalculateEdgeHessian(x.inst, posts.data(), pres.data(), qs.data(), &w0, B,
                                                          x.lastPre.data(), (int) x.lastPre.size(), G.data(), H.data());
                const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (rc != BEAGLE_SUCCESS) { printf("bench: rc %d\n", rc); ++gFailures; best = NAN; break; }
                best = std::min(best, sec);
            }
            beagleFinalizeInstance(x.inst);
            return best;
        };
        std::string impl, impl4;
        const double best = timeCalls(1, impl), best4 = timeCalls(4, impl4);
        const double C = pr.C;
        printf("%-7s %5d %3d %5d %-22s %6.2f %8.1f %8.1f %8.2f %8.1f %9.1f %9.0f %7.2f\n", ladder ? "ladder" : "random", N, S,
               pr.C, impl.c_str(), best, f2 * C / 1e9, fl * C / 1e9, f1 * C / 1e9, (f2 + fl + f1) * C / 1e9,
               (f2 + fl + f1) * C / 1e9 / best, best / C * 1e6, best / best4);
        fflush(stdout);
    }
}

// -big (not run by ctest): large problems under the default scratch budget, timed. The diagonal and gradient are
// checked against R3 and BEAGLE's gradient, and H must be bitwise symmetric
void bigTests(const std::vector<ImplSpec>& impls) {
    struct Big { int N, S, K, C; };
    for (const Big& bg : {Big{1000, 61, 4, 8}, Big{200, 4, 4, 1000}}) {
        // the fastest double class for S: 4-state SSE for S = 4, else generic SSE (both when built), else impls[0]
        ImplSpec is = impls[0];
        const std::string want = (bg.S == 4) ? "CPU-4State-SSE-Double" : "CPU-SSE-Double";
        for (const ImplSpec& c : impls) if (want == c.name) { is = c; break; }
        const ProblemSpec ps{bg.S, bg.N, bg.C, bg.K, false, false, false, 1.0, 7700u + bg.N, 0, false};
        const Problem pr = makeProblem(ps);
        Run x; RunSpec rs; rs.mode = M_RAW; rs.preScale = true;
        const std::string impl = setup(x, pr, is, rs, ps.seed);
        ++gRuns;
        if (impl.empty()) { ++gFailures; printf("big: no instance\n"); continue; }
        const Eval e = fullEvaluate(x, pr.tree.length);
        const int B = (int) x.branches.size(), w0 = 0;
        std::vector<int> posts, pres, qs(B, x.kQ);
        for (int n : x.branches) { posts.push_back(x.buf[n]); pres.push_back(x.preBuf[n]); }
        Vec H((size_t) B * B, NAN), G(B, NAN);
        const auto t0 = std::chrono::steady_clock::now();
        const int rc = beagleCalculateEdgeHessian(x.inst, posts.data(), pres.data(), qs.data(), &w0, B,
                                                  x.lastPre.data(), (int) x.lastPre.size(), G.data(), H.data());
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        Vec hd(B), r3(B); for (int b = 0; b < B; ++b) { hd[b] = H[(size_t) b * B + b]; r3[b] = e.g2[b] - e.gsq[b]; }
        bool sym = true;
        for (int i = 0; i < B && sym; ++i) for (int j = 0; j < i; ++j) if (!(H[(size_t) i*B+j] == H[(size_t) j*B+i])) { sym = false; break; }
        const double eDiag = relDiff(hd, r3), eGrad = relDiff(G, e.g);
        const bool ok = rc == BEAGLE_SUCCESS && sym && eDiag <= 1e-9 && eGrad <= 1e-11;
        if (!ok) ++gFailures;
        printf("big %-22s N=%d S=%d K=%d C=%d: rc %d, %.2f s, diag-R3 %.2g, grad %.2g, %s%s\n", impl.c_str(), bg.N, bg.S,
               bg.K, bg.C, rc, sec, eDiag, eGrad, sym ? "symmetric" : "NOT symmetric", ok ? "" : "  FAIL");
        beagleFinalizeInstance(x.inst);
    }
}

} // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "-v") gVerbose = true;
        if (std::string(argv[i]) == "-big") gBig = true;
        if (std::string(argv[i]) == "-bench") gBench = true;
        if (std::string(argv[i]) == "--gpu" && i + 1 < argc) gGpuResource = atoi(argv[++i]);
    }
    if (gGpuResource >= 0) { // only the GPU tests; 77 if resource gGpuResource has no double-precision GPU instance
        if (!gpuContractTests(gGpuResource)) {
            printf("hessiantest: no double-precision GPU instance on resource %d; skipped\n", gGpuResource);
            return 77;
        }
        if (gGpuComputes) gpuAccuracyTests(gGpuResource);
        printf("\nhessiantest --gpu %d: %d run(s), %d failure(s), BEAGLE call errors %d\n", gGpuResource, gRuns, gFailures,
               gBeagleErrors);
        return (gFailures || gBeagleErrors) ? 1 : 0;
    }

    // the six dense CPU classes (HESSIAN_PLAN.md section 6.2); the SSE plugin is optional
    std::vector<ImplSpec> impls = {
        {"CPU-Double",            5, BEAGLE_FLAG_VECTOR_NONE, false},
        {"CPU-4State-Double",     4, BEAGLE_FLAG_VECTOR_NONE, false},
#ifdef HESSIANTEST_HAVE_SSE
        {"CPU-4State-SSE-Double", 4, BEAGLE_FLAG_VECTOR_SSE,  false},
        {"CPU-SSE-Double",        5, BEAGLE_FLAG_VECTOR_SSE,  false},
        {"CPU-SSE-Double",        6, BEAGLE_FLAG_VECTOR_SSE,  false},
#endif
        {"CPU-Single",            5, BEAGLE_FLAG_VECTOR_NONE, true},
        {"CPU-4State-Single",     4, BEAGLE_FLAG_VECTOR_NONE, true},
    };
    {   // skip (77) only if no CPU instance can be created at all
        BeagleInstanceDetails d; // returnInfo must not be NULL
        int inst = beagleCreateInstance(2, 3, 2, 5, 1, 1, 2, 1, 0, NULL, 0, 0,
                                        BEAGLE_FLAG_PROCESSOR_CPU | BEAGLE_FLAG_PRECISION_DOUBLE | BEAGLE_FLAG_VECTOR_NONE, &d);
        if (inst < 0) { printf("hessiantest: no CPU instance could be created; skipped\n"); return 77; }
        beagleFinalizeInstance(inst);
    }

    if (gBench) { benchTests(impls); return gFailures ? 1 : 0; }

    // single-thread scaling variants; DYNAMIC with write = NONE (§8 #8) is excluded
    std::vector<RunSpec> modes;
    auto add = [&](Mode m, bool pre, int second, bool preRead = false) {
        RunSpec r; r.mode = m; r.preScale = pre; r.second = second; r.preRead = preRead; modes.push_back(r); };
    add(M_NONE, false, 0);
    add(M_RAW, true, 0); add(M_RAW, false, 0); add(M_LOG, true, 0); add(M_LOG, false, 0);
    add(M_ALWAYS, false, 0); add(M_AUTO, false, 0); add(M_DYNAMIC, false, 0);
    add(M_NONE, false, 1); add(M_DYNAMIC, false, 1); add(M_DYNAMIC, false, 2);
    add(M_RAW, true, 1); add(M_RAW, false, 1); add(M_RAW, true, 1, true);
    add(M_LOG, true, 1); add(M_LOG, false, 1);

    std::map<std::string, Vec> doubleH;   // problem key -> R5 H of the unscaled double run (single vs double check)
    // BEAGLE has no DYNAMIC 4-state class without SSE: it falls back to CPU-Double / CPU-Single, which run DYNAMIC anyway
    auto skipMode = [](const ImplSpec& is, const RunSpec& rs) {
        return rs.mode == M_DYNAMIC && is.vector == BEAGLE_FLAG_VECTOR_NONE && is.S == 4;
    };

    // ---- small trees: every class x K = 1..4 x {random 8 tips, canonical indices / caterpillar 9 tips, shuffled
    //      indices and branch order, root prior through setPartials} x {plain, tiny partials tips}; C = 17 ----
    for (const ImplSpec& is : impls) for (int K = 1; K <= 4; ++K) for (int tk = 0; tk < 2; ++tk) for (int tiny = 0; tiny < (is.single ? 1 : 2); ++tiny) {
        const ProblemSpec ps{is.S, tk ? 9 : 8, 17, K, (K % 2) == 1, tk == 1, tiny == 1, 1.0, 1000u + 37u * is.S + 11u * K + 5u * tk + 3u * tiny, 0, false};
        const Problem pr = makeProblem(ps);
        Context cx; cx.pr = &pr; cx.is = is; cx.h = 1e-5; cx.t0 = pr.tree.length;
        pickSecond(cx, ps.seed);
        const HostResult R1_0 = hostReference(pr, cx.t0, pr.nodeOrder), R1_1 = hostReference(pr, cx.t1, pr.nodeOrder);
        cx.R1_0 = &R1_0; cx.R1_1 = &R1_1;
        RunSpec base; base.shuffle = (tk == 1); base.rootViaSetPartials = (tk == 1);
        Context c1 = cx; c1.t0 = cx.t1; c1.R1_0 = &R1_1;
        const Metrics m0 = runOne(cx, base, ps.seed), m1 = runOne(c1, base, ps.seed + 1);
        cx.Hscaled0 = &m0.Hnode; cx.Hscaled1 = &m1.Hnode;
        char prob[64]; snprintf(prob, sizeof prob, "%s S=%d K=%d%s%s", tk ? "cat9" : "rnd8", is.S, K, ps.complexModel ? " nonrev" : " rev", tiny ? " tiny" : "");
        char key[64]; snprintf(key, sizeof key, "%d|%d|%d", is.S, K, tk);
        std::vector<std::pair<std::string, bool>> extra;
        if (!is.single && !tiny && !doubleH.count(key)) doubleH[key] = m0.Hnode;
        if (is.single && doubleH.count(key)) extra.push_back({"single-vs-double", relDiff(m0.Hnode, doubleH[key]) <= 1e-4});
        report("small", prob, base, is, m0, extra);
        for (RunSpec rs : modes) {
            if ((rs.mode == M_NONE && !rs.second) || skipMode(is, rs)) continue; // m0 above
            rs.shuffle = base.shuffle; rs.rootViaSetPartials = base.rootViaSetPartials;
            const Metrics m = runOne(cx, rs, ps.seed);
            std::vector<std::pair<std::string, bool>> ex;
            if ((rs.mode == M_RAW || rs.mode == M_LOG || rs.mode == M_ALWAYS) && !rs.second) ex.push_back({"no-rescaling", m.rescaled > 0});
            report("small", prob, rs, is, m, ex);
        }
    }

    // ---- degree-2 nodes: three inside the tree, and on the random tree a degree-2 root ----
    for (const ImplSpec& is : impls) {
        if (is.S == 6 || std::string(is.name) == "CPU-4State-Double") continue;
        for (int tk = 0; tk < 2; ++tk) {
            const ProblemSpec ps{is.S, tk ? 9 : 8, 17, 3, true, tk == 1, false, 1.0, 9000u + 13u * is.S + 5u * tk, 3, tk == 0};
            const Problem pr = makeProblem(ps);
            Context cx; cx.pr = &pr; cx.is = is; cx.t0 = pr.tree.length;
            pickSecond(cx, ps.seed);
            const HostResult R1_0 = hostReference(pr, cx.t0, pr.nodeOrder), R1_1 = hostReference(pr, cx.t1, pr.nodeOrder);
            cx.R1_0 = &R1_0; cx.R1_1 = &R1_1;
            RunSpec base; base.shuffle = (tk == 1); base.rootViaSetPartials = (tk == 1);
            Context c1 = cx; c1.t0 = cx.t1; c1.R1_0 = &R1_1;
            const Metrics m0 = runOne(cx, base, ps.seed), m1 = runOne(c1, base, ps.seed + 1);
            cx.Hscaled0 = &m0.Hnode; cx.Hscaled1 = &m1.Hnode;
            char prob[64]; snprintf(prob, sizeof prob, "%s+3deg2%s S=%d K=3", tk ? "cat9" : "rnd8", tk ? "" : "+root", is.S);
            report("deg2", prob, base, is, m0);
            for (RunSpec rs : modes) {
                if ((rs.mode == M_NONE && !rs.second) || skipMode(is, rs)) continue;
                rs.shuffle = base.shuffle; rs.rootViaSetPartials = base.rootViaSetPartials;
                report("deg2", prob, rs, is, runOne(cx, rs, ps.seed));
            }
        }
    }

    // ---- tiny trees: N = 2 (a cherry, reversible with a stationary root) and N = 1 under a degree-2 root (count = 1;
    //      non-reversible, since with a stationary root pi^T P = pi^T makes L independent of the branch) ----
    for (const ImplSpec& is : impls) for (int N : {2, 1}) {
        const ProblemSpec ps{is.S, N, 9, 2, N == 1, false, false, 1.0, 3000u + 7u * is.S + N, 0, N == 1};
        const Problem pr = makeProblem(ps);
        Context cx; cx.pr = &pr; cx.is = is; cx.t0 = pr.tree.length;
        pickSecond(cx, ps.seed);
        const HostResult R1_0 = hostReference(pr, cx.t0, pr.nodeOrder), R1_1 = hostReference(pr, cx.t1, pr.nodeOrder);
        cx.R1_0 = &R1_0; cx.R1_1 = &R1_1;
        RunSpec base;
        Context c1 = cx; c1.t0 = cx.t1; c1.R1_0 = &R1_1;
        const Metrics m0 = runOne(cx, base, ps.seed), m1 = runOne(c1, base, ps.seed + 1);
        cx.Hscaled0 = &m0.Hnode; cx.Hscaled1 = &m1.Hnode;
        char prob[64]; snprintf(prob, sizeof prob, "%s S=%d K=2", N == 2 ? "cherry" : "1tip+root", is.S);
        report("tiny", prob, base, is, m0);
        for (RunSpec rs : modes) {
            if ((rs.mode == M_NONE && !rs.second) || skipMode(is, rs)) continue;
            report("tiny", prob, rs, is, runOne(cx, rs, ps.seed));
        }
    }

    // ---- missing compact states where every pre-order partial has q[0] = 0 (state 0 unreachable, §8 #1); dense
    //      transition matrices set from the host, no eigen system ----
    for (const ImplSpec& is : impls) for (int K : {1, 3}) for (int tk = 0; tk < 2; ++tk) {
        ProblemSpec ps{is.S, tk ? 9 : 8, 17, K, false, tk == 1, false, 1.0, 6000u + 17u * is.S + 3u * K + tk, 0, false};
        ps.unreachable0 = true;
        const Problem pr = makeProblem(ps);
        Context cx; cx.pr = &pr; cx.is = is; cx.t0 = pr.tree.length;
        pickSecond(cx, ps.seed);
        const HostResult R1_0 = hostReference(pr, cx.t0, pr.nodeOrder), R1_1 = hostReference(pr, cx.t1, pr.nodeOrder);
        cx.R1_0 = &R1_0; cx.R1_1 = &R1_1;
        RunSpec base; base.shuffle = (tk == 1); base.rootViaSetPartials = (tk == 1);
        Context c1 = cx; c1.t0 = cx.t1; c1.R1_0 = &R1_1;
        const Metrics m0 = runOne(cx, base, ps.seed), m1 = runOne(c1, base, ps.seed + 1);
        cx.Hscaled0 = &m0.Hnode; cx.Hscaled1 = &m1.Hnode;
        char prob[64]; snprintf(prob, sizeof prob, "%s S=%d K=%d q0=0", tk ? "cat9" : "rnd8", is.S, K);
        report("q0zero", prob, base, is, m0);
        for (RunSpec rs : modes) {
            if ((rs.mode == M_NONE && !rs.second) || skipMode(is, rs)) continue;
            rs.shuffle = base.shuffle; rs.rootViaSetPartials = base.rootViaSetPartials;
            report("q0zero", prob, rs, is, runOne(cx, rs, ps.seed));
        }
    }

    // ---- CPU threads (THREADING_CPP, 4 threads, auto-partitioned patterns). AUTO is excluded (§8 #6); under ALWAYS and
    //      DYNAMIC BEAGLE's own threaded log L is wrong (§8 #7), so log L checks are skipped there ----
    {
        std::vector<ImplSpec> tImpls = {impls[0]};
#ifdef HESSIANTEST_HAVE_SSE
        tImpls.push_back({"CPU-4State-SSE-Double", 4, BEAGLE_FLAG_VECTOR_SSE, false});
#endif
        for (size_t ti = 0; ti < tImpls.size(); ++ti) {
            const ImplSpec& is = tImpls[ti];
            const ProblemSpec ps{is.S, 8, ti ? 1024 : 333, ti ? 1 : 2, true, false, true, 1.0, 4242u + ti, 0, false};
            const Problem pr = makeProblem(ps);
            Context cx; cx.pr = &pr; cx.is = is; cx.t0 = pr.tree.length; cx.blockSize = 64;
            // threaded jobs reproducible, and equal to one job (accumulator budget 1 byte), to B = 1 per job, and to
            // every node's slots split over the workers (slot flops 1): one job with 4 workers, and 2 jobs with 2
            cx.repeat = true;
            const size_t twoJobs = 2 * sizeof(double) * pr.nodeOrder.size() * pr.nodeOrder.size();
            cx.budgets = {{{"BEAGLE_HESSIAN_ACCUMULATOR_BYTES", 1}}, {{"BEAGLE_HESSIAN_SCRATCH_BYTES", 1}},
                          {{"BEAGLE_HESSIAN_ACCUMULATOR_BYTES", 1}, {"BEAGLE_HESSIAN_SLOT_FLOPS", 1}},
                          {{"BEAGLE_HESSIAN_ACCUMULATOR_BYTES", twoJobs}, {"BEAGLE_HESSIAN_SLOT_FLOPS", 1}},
                          {{"BEAGLE_HESSIAN_ACCUMULATOR_BYTES", 1}, {"BEAGLE_HESSIAN_SLOT_FLOPS", 1},
                           {"BEAGLE_HESSIAN_SCRATCH_BYTES", 1}}};
            pickSecond(cx, ps.seed);
            const HostResult R1_0 = hostReference(pr, cx.t0, pr.nodeOrder), R1_1 = hostReference(pr, cx.t1, pr.nodeOrder);
            cx.R1_0 = &R1_0; cx.R1_1 = &R1_1;
            RunSpec base;
            Context c1 = cx; c1.t0 = cx.t1; c1.R1_0 = &R1_1;
            const Metrics m0 = runOne(cx, base, ps.seed), m1 = runOne(c1, base, ps.seed + 1);
            cx.Hscaled0 = &m0.Hnode; cx.Hscaled1 = &m1.Hnode;
            char prob[64]; snprintf(prob, sizeof prob, "rnd8 S=%d K=%d C=%d tiny", is.S, pr.K, pr.C);
            for (RunSpec rs : modes) {
                if (rs.mode == M_AUTO) continue;
                rs.threads = 4;
                Context cr = cx; cr.logLValid = !(rs.mode == M_ALWAYS || rs.mode == M_DYNAMIC);
                report("threads", prob, rs, is, runOne(cr, rs, ps.seed));
            }
        }
    }

    // ---- a deep tree whose unscaled likelihood underflows (no R1): R5 in every scaled mode against R5 in MANUAL-RAW with
    //      pre-order rescaling, plus R2 / R4 columns and the R3 diagonal; AUTO must actually rescale here ----
    {
        const ImplSpec is = impls[0];
        const ProblemSpec ps{20, 400, 3, 2, false, false, false, 6.0, 777u, 0, false};
        const Problem pr = makeProblem(ps);
        Context cx; cx.pr = &pr; cx.is = is; cx.t0 = pr.tree.length; cx.blockSize = 2;
        const int B = (int) pr.nodeOrder.size();
        cx.r2cols = {0, B / 2, B - 1};
        RunSpec ref; ref.mode = M_RAW; ref.preScale = true;
        const Metrics mref = runOne(cx, ref, ps.seed);
        report("deep", "rnd400 S=20 K=2 x6", ref, is, mref, {{"no-rescaling", mref.rescaled > 0}});
        cx.Hscaled0 = &mref.Hnode;
        for (Mode md : {M_RAW, M_LOG, M_ALWAYS, M_AUTO, M_DYNAMIC}) {
            RunSpec rs; rs.mode = md; rs.preScale = (md == M_LOG);
            const Metrics m = runOne(cx, rs, ps.seed);
            report("deep", "rnd400 S=20 K=2 x6", rs, is, m, {{"no-rescaling", m.rescaled > 0}});
        }
    }

    // ---- pattern blocks: C = 150 with zero, fractional and (second variant) negative pattern weights; the library again
    //      with B = 1 and TX = 1, and with B = 5 and TX = m / 4 (several blocks, a short last block, partial X tiles) ----
    for (const ImplSpec& is : impls) for (int neg = 0; neg < 2; ++neg) {
        if (is.S == 6) continue;
        const ProblemSpec ps{is.S, 9, 150, 3, true, false, false, 1.0, 5100u + 7u * is.S + neg, 0, false};
        Problem pr = makeProblem(ps);
        if (neg) { pr.patternWeights[2] = -0.75; pr.patternWeights[7] = -2.0; pr.patternWeights[149] = -1.0; }
        Context cx; cx.pr = &pr; cx.is = is; cx.t0 = pr.tree.length; cx.blockSize = 16;
        const size_t m = pr.nodeOrder.size();
        cx.budgets = {{{"BEAGLE_HESSIAN_SCRATCH_BYTES", 1}},
                      {{"BEAGLE_HESSIAN_SCRATCH_BYTES", 5 * sizeof(double) * m * pr.K * is.S}}};
        pickSecond(cx, ps.seed);
        const HostResult R1_0 = hostReference(pr, cx.t0, pr.nodeOrder), R1_1 = hostReference(pr, cx.t1, pr.nodeOrder);
        cx.R1_0 = &R1_0; cx.R1_1 = &R1_1;
        char prob[64]; snprintf(prob, sizeof prob, "rnd9 S=%d K=3 C=150%s", is.S, neg ? " neg-weights" : "");
        for (RunSpec rs : modes) {
            if (skipMode(is, rs) || !(rs.mode == M_NONE || rs.mode == M_RAW || rs.mode == M_LOG)) continue;
            report("blocks", prob, rs, is, runOne(cx, rs, ps.seed));
        }
    }

    contractTests(impls);
    largeThreadTests(impls);
    if (gBig) bigTests(impls);

    printf("\nworst error / tolerance per class (<= 1 passes; 0 for sym means bitwise symmetric):\n%-22s", "class");
    std::set<std::string> metrics; for (const auto& kv : gWorst) metrics.insert(kv.first.substr(kv.first.find('|') + 1));
    for (const auto& mname : metrics) printf(" %14s", mname.c_str());
    printf("\n");
    for (const auto& impl : gImplOrder) {
        printf("%-22s", impl.c_str());
        for (const auto& mname : metrics) {
            auto it = gWorst.find(impl + "|" + mname);
            if (it == gWorst.end()) printf(" %14s", "-"); else printf(" %14.2g", it->second);
        }
        printf("\n");
    }
    printf("\nhessiantest: %d run(s), %d failure(s), BEAGLE call errors %d\n", gRuns, gFailures, gBeagleErrors);
    return (gFailures || gBeagleErrors) ? 1 : 0;
}
