/*
 * gpuspectraltest: every GPU spectral kernel against CPU spectral (double), in isolation. Each post-order and
 * pre-order (BOTTOM and TOP) operation runs on its own from the CPU's inputs, and the root integration and the
 * adjoint gradient from the CPU's partials, so a wrong kernel is reported as such rather than through the errors it
 * propagates. Each post-order operation also runs with fixed scaling, reading the scale factors it wrote. The
 * adjoint gradient also runs with padded patterns of zero site likelihood, and must not change the site log likelihoods.
 * Each tested partials buffer is filled with NaN before its operation, and a call that fails counts as an infinite
 * error. For the first model the whole post-order also runs under ALWAYS and AUTO scaling, each in one call.
 * The adjoint gradient also runs from rescaled post-order partials, on the CPU and the GPU, corrected by scale indices
 * as BEAST passes them and as beagle.h's whole contract, against the unscaled gradient.
 * The tree has two degree-2 nodes (one child, BEAGLE_OP_NONE as child 2 or sibling), which also run as a whole tree, one
 * call per pass, against the same tree encoded with a ones buffer through a zero-length branch (no degree-2 operation).
 *
 * The models are a random reversible one (real eigenvalues) and a random asymmetric circulant one (complex
 * conjugate pairs; the first eigenvalue of a pair is a + bi or a - bi), the latter also with the sign of every
 * pair's first imaginary part reversed (with the matching eigenvectors) and under a diagonal similarity, so that
 * P^T x differs from P x.
 *
 * --dense: the same on a GPU instance with dense transition matrices (TOP pre-order as pruning operations, the adjoint from the
 * eigen decomposition), on a tree without degree-2 nodes, which such instances refuse. --fused: the fused implementation
 * (BEAGLE_FLAG_PARALLELOPS_FUSED), spectral or dense, on the same tree. Both also run the whole traversals in one call each.
 *
 * usage: gpuspectraltest [--states S ...] [--patterns P] [--scale x] [--resource r] [--tolerance t] [--single] [--dense] [--fused]
 * --patterns: P site patterns (default 37); at most 4 runs the GPU's low-rank adjoint (ADJOINT_LOWRANK_MAX_PATTERNS).
 * --single: single precision on a resource that offers double. Prints SKIP and exits 77 when no GPU resource offers the
 * spectral representation (or --resource names one that does not); a failed GPU instance on such a resource is a FAIL.
 */

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "libhmsbeagle/beagle.h"

#ifdef _WIN32
static int setenv(const char* name, const char* value, int) { return _putenv_s(name, value); }
#endif

namespace {

// Symmetric eigen decomposition by cyclic Jacobi rotations: a = v diag(d) v^T
void jacobi(std::vector<double>& a, int n, std::vector<double>& v, std::vector<double>& d) {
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
            for (int k = 0; k < n; ++k) {
                const double x = a[k * n + p], y = a[k * n + q];
                a[k * n + p] = c * x - s * y; a[k * n + q] = s * x + c * y;
            }
            for (int k = 0; k < n; ++k) {
                const double x = a[p * n + k], y = a[q * n + k];
                a[p * n + k] = c * x - s * y; a[q * n + k] = s * x + c * y;
            }
            for (int k = 0; k < n; ++k) {
                const double x = v[k * n + p], y = v[k * n + q];
                v[k * n + p] = c * x - s * y; v[k * n + q] = s * x + c * y;
            }
        }
    }
    d.resize(n);
    for (int i = 0; i < n; ++i) d[i] = a[i * n + i];
}

struct Model {
    std::string name;
    bool complex = false;
    std::vector<double> pi, evec, ivec, eval; // eval: n real parts, then n imaginary parts
};

// Random reversible rate matrix Q = R diag(pi); V = diag(pi)^-1/2 U, V^-1 = U^T diag(pi)^1/2
Model reversible(std::mt19937& rng, int n) {
    Model m;
    m.name = "reversible";
    std::uniform_real_distribution<double> u(0.5, 1.5);
    m.pi.resize(n);
    double sum = 0.0;
    for (auto& p : m.pi) { p = u(rng); sum += p; }
    for (auto& p : m.pi) p /= sum;
    std::vector<double> r(n * n, 0.0), q(n * n, 0.0);
    for (int i = 0; i < n; ++i) for (int j = i + 1; j < n; ++j) r[i * n + j] = r[j * n + i] = u(rng);
    double rate = 0.0;
    for (int i = 0; i < n; ++i) {
        double row = 0.0;
        for (int j = 0; j < n; ++j) if (i != j) { q[i * n + j] = r[i * n + j] * m.pi[j]; row += q[i * n + j]; }
        q[i * n + i] = -row;
        rate += m.pi[i] * row;
    }
    std::vector<double> b(n * n), uvec, d;
    for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j)
        b[i * n + j] = std::sqrt(m.pi[i]) * q[i * n + j] / rate / std::sqrt(m.pi[j]);
    jacobi(b, n, uvec, d);
    m.evec.resize(n * n); m.ivec.resize(n * n);
    for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) {
        m.evec[i * n + j] = uvec[i * n + j] / std::sqrt(m.pi[i]);
        m.ivec[i * n + j] = uvec[j * n + i] * std::sqrt(m.pi[j]);
    }
    m.eval = d;
    m.eval.resize(2 * n, 0.0);
    return m;
}

// Random asymmetric circulant rate matrix, rate r_k from state i to i + k (mod n). The real Fourier basis
// diagonalizes it into conjugate pairs a_m +/- i b_m, with b_m of either sign.
Model circulant(std::mt19937& rng, int n) {
    Model m;
    m.name = "circulant";
    m.complex = true;
    std::uniform_real_distribution<double> u(0.5, 1.5);
    std::vector<double> r(n, 0.0);
    double sum = 0.0;
    for (int k = 1; k < n; ++k) { r[k] = u(rng); sum += r[k]; }
    for (auto& x : r) x /= sum;
    const double w = 2.0 * M_PI / n;
    const bool even = (n % 2 == 0);
    const int pairs = even ? n / 2 - 1 : (n - 1) / 2;
    m.pi.assign(n, 1.0 / n);
    m.evec.assign(n * n, 0.0); m.ivec.assign(n * n, 0.0); m.eval.assign(2 * n, 0.0);
    for (int j = 0; j < n; ++j) { m.evec[j * n] = 1.0 / n; m.ivec[j] = 1.0; }
    for (int p = 1; p <= pairs; ++p) {
        const int re = 2 * p - 1, im = 2 * p;
        const double theta = w * p;
        double a = 0.0, b = 0.0;
        for (int k = 1; k < n; ++k) { a += r[k] * (std::cos(theta * k) - 1.0); b += r[k] * std::sin(theta * k); }
        m.eval[re] = a; m.eval[n + re] = b; m.eval[im] = a; m.eval[n + im] = -b;
        for (int j = 0; j < n; ++j) {
            m.evec[j * n + re] = std::cos(theta * j) / n; m.evec[j * n + im] = std::sin(theta * j) / n;
            m.ivec[re * n + j] = 2.0 * std::cos(theta * j); m.ivec[im * n + j] = 2.0 * std::sin(theta * j);
        }
    }
    if (even) {
        const int last = n - 1;
        double a = 0.0;
        for (int k = 1; k < n; ++k) a += r[k] * (((k % 2 == 0) ? 1.0 : -1.0) - 1.0);
        m.eval[last] = a;
        for (int j = 0; j < n; ++j) {
            const double s = (j % 2 == 0) ? 1.0 : -1.0;
            m.evec[j * n + last] = s / n; m.ivec[last * n + j] = s;
        }
    }
    return m;
}

// The same transition matrices with every pair's first eigenvalue a - bi: negate both imaginary parts, the pair's
// second column of V and second row of V^-1
Model flipped(Model m, int n) {
    m.name += ", pairs a - bi first";
    for (int i = 0; i < n; ) {
        if (m.eval[n + i] == 0.0) { ++i; continue; }
        m.eval[n + i] = -m.eval[n + i];
        m.eval[n + i + 1] = -m.eval[n + i + 1];
        for (int j = 0; j < n; ++j) {
            m.evec[j * n + i + 1] = -m.evec[j * n + i + 1];
            m.ivec[(i + 1) * n + j] = -m.ivec[(i + 1) * n + j];
        }
        i += 2;
    }
    return m;
}

// D Q D^-1 for a random positive diagonal D: V -> D V, V^-1 -> V^-1 D^-1. P is then not doubly stochastic, so
// P^T x differs from P x for every x (the kernels do not need a rate matrix).
Model skewed(Model m, std::mt19937& rng, int n) {
    m.name += ", skewed";
    std::uniform_real_distribution<double> u(0.5, 2.0);
    std::vector<double> d(n);
    for (auto& x : d) x = u(rng);
    for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) { m.evec[i * n + j] *= d[i]; m.ivec[i * n + j] /= d[j]; }
    return m;
}

// The largest error of a (category, pattern) relative to that pattern's largest partial; stride 0: one block.
// Infinite if x has a NaN or an infinity.
double relativeError(const std::vector<double>& x, const std::vector<double>& ref, size_t stride) {
    if (stride == 0) stride = ref.size();
    double worst = 0.0;
    for (size_t p = 0; p + stride <= ref.size(); p += stride) {
        double d = 0.0, m = 0.0;
        for (size_t i = p; i < p + stride; ++i) {
            if (!std::isfinite(x[i])) return INFINITY;
            d = std::max(d, std::fabs(x[i] - ref[i]));
            m = std::max(m, std::fabs(ref[i]));
        }
        if (m > 0.0) worst = std::max(worst, d / m);
    }
    return worst;
}

// The largest difference of a site's log likelihoods: the relative error of that site's likelihood
double logError(const std::vector<double>& x, const std::vector<double>& ref) {
    double worst = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(x[i])) return INFINITY;
        worst = std::max(worst, std::fabs(x[i] - ref[i]));
    }
    return worst;
}

// ((((0,1),(2,(3))),(4,(5,6))),7) with random branch lengths: every kind of operation occurs, each child type
// in the post-order and each sibling type in the pre-order, at the root and below it; node 9 is degree 2 over tip 3,
// node 14 over node 13. Children have smaller indices than their parents. Tips 0-7, root 16.
struct Tree {
    int tips = 8, nodes = 17, root = 16;
    std::vector<std::vector<int>> children = {{}, {}, {}, {}, {}, {}, {}, {},
        {0, 1}, {3}, {2, 9}, {8, 10}, {5, 6}, {4, 12}, {13}, {11, 14}, {15, 7}};
    std::vector<double> lengths;
};

// Without degree-2 nodes (--dense)
Tree binaryTree() {
    Tree t;
    t.nodes = 15;
    t.root = 14;
    t.children = {{}, {}, {}, {}, {}, {}, {}, {}, {0, 1}, {2, 3}, {8, 9}, {5, 6}, {4, 11}, {10, 12}, {13, 7}};
    return t;
}

// The first 15 lengths, drawn first as before the tree had degree-2 nodes; moreLengths draws the other two after the
// models, so the tips, the prior and the models are drawn as before
Tree randomLengths(std::mt19937& rng, double scale, bool dense) {
    Tree t = dense ? binaryTree() : Tree();
    for (int n = 0; n < 15; n++) t.lengths.push_back(scale * std::uniform_real_distribution<double>(0.1, 0.5)(rng));
    return t;
}

void moreLengths(Tree& t, std::mt19937& rng, double scale) {
    while ((int) t.lengths.size() < t.nodes)
        t.lengths.push_back(scale * std::uniform_real_distribution<double>(0.1, 0.5)(rng));
}

// The number of entries below zero (D1: the degree-2 kernels clamp them, as the CPU's nonNegative)
double belowZero(const std::vector<double>& x) {
    return (double) std::count_if(x.begin(), x.end(), [](double v) { return v < 0.0; });
}

} // namespace

int main(int argc, char** argv) {
    std::vector<int> stateCounts;
    double scale = 10.0, tolerance = -1.0;
    int gpuResource = -1, patterns = 37;
    bool single = false, dense = false, fused = false;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--states")) { while (i + 1 < argc && argv[i + 1][0] != '-') stateCounts.push_back(atoi(argv[++i])); }
        else if (!strcmp(argv[i], "--patterns") && i + 1 < argc) patterns = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--scale") && i + 1 < argc) scale = atof(argv[++i]);
        else if (!strcmp(argv[i], "--resource") && i + 1 < argc) gpuResource = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--tolerance") && i + 1 < argc) tolerance = atof(argv[++i]);
        else if (!strcmp(argv[i], "--single")) single = true;
        else if (!strcmp(argv[i], "--dense")) dense = true;
        else if (!strcmp(argv[i], "--fused")) fused = true;
        else { fprintf(stderr, "usage: gpuspectraltest [--states S ...] [--patterns P] [--scale x] [--resource r] [--tolerance t] [--single] [--dense] [--fused]\n"); return 2; }
    }
    if (fused && !getenv("BEAGLE_FUSED_LEVELS")) setenv("BEAGLE_FUSED_LEVELS", "1", 1);   // the fused spectral kernels are off by default
    // padded 4, 16, 64, 80, 192 and 256: the last two above the adjoint kernel's 128 threads
    if (stateCounts.empty()) stateCounts = {4, 17, 61, 70, 150, 256};

    BeagleResourceList* resources = beagleGetResourceList();
    const bool binary = dense || fused;   // a tree without degree-2 nodes
    const long long gpuSpectral = BEAGLE_FLAG_PROCESSOR_GPU | (dense ? 0 : BEAGLE_FLAG_SPECTRAL_REPRESENTATION) |
                                  (fused ? BEAGLE_FLAG_PARALLELOPS_FUSED : 0);
    if (gpuResource < 0)   // the first GPU resource that offers the spectral representation
        for (int r = 0; r < resources->length && gpuResource < 0; r++)
            if ((resources->list[r].supportFlags & gpuSpectral) == gpuSpectral) gpuResource = r;
    if (gpuResource < 0 || gpuResource >= resources->length ||
        (resources->list[gpuResource].supportFlags & gpuSpectral) != gpuSpectral) {
        printf("SKIP: no GPU resource with the %s\n", binary ? "implementation asked for" : "spectral representation");
        return 77;
    }
    const bool gpuDouble = !single && (resources->list[gpuResource].supportFlags & BEAGLE_FLAG_PRECISION_DOUBLE);
    if (tolerance < 0.0) tolerance = gpuDouble ? 1e-9 : 1e-3;

    const int N = 8, C = patterns, K = 2;
    const double rates[K] = {0.5, 1.5}, weights[K] = {0.5, 0.5};
    bool ok = true;

    // a standard (not spectral) GPU instance refuses degree-2 operations; TinyGPU runs are spectral only
    if (!(resources->list[gpuResource].supportFlags & BEAGLE_FLAG_FRAMEWORK_TINYGPU)) {
        int resource = gpuResource;
        BeagleInstanceDetails details;
        const int standard = beagleCreateInstance(2, 3, 2, 4, 1, 1, 2, 1, 0, &resource, 1, 0, BEAGLE_FLAG_PROCESSOR_GPU |
                                 (gpuDouble ? BEAGLE_FLAG_PRECISION_DOUBLE : BEAGLE_FLAG_PRECISION_SINGLE), &details);
        const BeagleOperation op = {2, BEAGLE_OP_NONE, BEAGLE_OP_NONE, 0, 0, BEAGLE_OP_NONE, BEAGLE_OP_NONE};
        const int rcPost = standard < 0 ? standard : beagleUpdatePartials(standard, &op, 1, BEAGLE_OP_NONE);
        const int rcPre  = standard < 0 ? standard :
                           beagleUpdatePrePartials_v5(standard, &op, 1, BEAGLE_OP_NONE, BEAGLE_PARTIALS_BOTTOM);
        const bool refused = rcPost == BEAGLE_ERROR_NO_IMPLEMENTATION && rcPre == BEAGLE_ERROR_NO_IMPLEMENTATION;
        printf("standard GPU instance, degree 2: post-order %d, pre-order %d%s\n", rcPost, rcPre, refused ? "" : "  FAIL");
        ok = ok && refused;
        if (standard >= 0) beagleFinalizeInstance(standard);
    }

    for (const int S : stateCounts) {
        std::mt19937 rng(S);
        Tree tree = randomLengths(rng, scale, binary);
        const int M = tree.nodes, root = tree.root;
        std::vector<std::vector<int>> states(N, std::vector<int>(C));
        for (auto& tip : states) for (int k = 0; k < C; k++) // every 11th pattern missing, or the last of 2 to 5
            tip[k] = (k % 11 == 5 || (C > 1 && C < 6 && k == C - 1)) ? S : std::uniform_int_distribution<int>(0, S - 1)(rng);
        std::vector<double> prior((size_t) K * C * S); // an arbitrary root prior, so no pre-order partials are uniform
        for (auto& x : prior) x = std::uniform_real_distribution<double>(0.5, 1.5)(rng);

        const Model circ = circulant(rng, S);
        // dense instances give a missing tip the partial 1, which is a row's sum only for a stochastic matrix: no skewed model
        std::vector<Model> models = {reversible(rng, S), circ, flipped(circ, S)};
        if (!dense) models[2] = skewed(models[2], rng, S);
        moreLengths(tree, rng, scale);

        // buffers: post-order 0..M-1, BOTTOM pre-order M..2M-1, TOP pre-order 2M..3M-1; the ones-and-identity encoding
        // 3M..6M-1 (tips shared); ONES 6M, COPY 6M+1. Matrices 0..M-1, and Z = M, of branch length 0 (P = I)
        const int ONES = 6 * M, COPY = 6 * M + 1, Z = M;
        std::vector<BeagleOperation> post, bottom, top;
        for (int n = N; n < M; n++) {
            const std::vector<int>& ch = tree.children[n];
            const int c2 = ch.size() > 1 ? ch[1] : BEAGLE_OP_NONE;   // degree 2: no second child
            post.push_back({n, BEAGLE_OP_NONE, BEAGLE_OP_NONE, ch[0], ch[0], c2, c2});
        }
        for (int n = M - 1; n >= N; n--) for (size_t k = 0; k < tree.children[n].size(); k++) {
            const std::vector<int>& ch = tree.children[n];
            const int c = ch[k], s = ch.size() > 1 ? ch[1 - k] : BEAGLE_OP_NONE;   // degree 2: no sibling
            bottom.push_back({M + c, BEAGLE_OP_NONE, BEAGLE_OP_NONE, M + n, c, s, s});
            top.push_back({2 * M + c, BEAGLE_OP_NONE, BEAGLE_OP_NONE, 2 * M + n, n == root ? BEAGLE_OP_NONE : n, s, s});
        }
        std::vector<BeagleBranchOperation> branches;
        for (int n = 0; n < M; n++) if (n != root) branches.push_back({n, 2 * M + n, n, 0});
        std::vector<int> matrices;
        std::vector<double> lengths;
        for (int n = 0; n < M; n++) if (n != root) { matrices.push_back(n); lengths.push_back(tree.lengths[n]); }
        matrices.push_back(Z); lengths.push_back(0.0);
        auto degree2 = [](const BeagleOperation& op) { return op.child2Partials == BEAGLE_OP_NONE; };
        // the encoding before 621e2e62: a ones sibling through P(0) = I, in buffers shifted by 3M (tips shared)
        auto shift = [&](int b) { return b < N ? b : b + 3 * M; };
        auto ones = [&](std::vector<BeagleOperation> ops) {
            for (BeagleOperation& op : ops) {
                op.destinationPartials = shift(op.destinationPartials);
                op.child1Partials = shift(op.child1Partials);
                if (degree2(op)) { op.child2Partials = ONES; op.child2TransitionMatrix = Z; }
                else op.child2Partials = shift(op.child2Partials);
            }
            return ops;
        };
        const std::vector<BeagleOperation> postOnes = ones(post), bottomOnes = ones(bottom), topOnes = ones(top);
        std::vector<BeagleBranchOperation> branchesOnes = branches;
        for (BeagleBranchOperation& b : branchesOnes) {
            b.postOrderPartials = shift(b.postOrderPartials);
            b.preOrderPartials = shift(b.preOrderPartials);
        }
        const std::vector<double> onesPartials((size_t) K * C * S, 1.0);

        // the post-order destinations whose factors AUTO accumulates (buffergrowthtest.cpp's internalNodes; a degree-2
        // node writes none, so accumulate skips it), in each encoding
        std::vector<int> internal, internalOnes;
        for (const BeagleOperation& op : post) internal.push_back(op.destinationPartials);
        for (const BeagleOperation& op : postOnes) internalOnes.push_back(op.destinationPartials);

        for (const Model& model : models) {
            auto create = [&](bool gpu, std::string& name, long long scaling = BEAGLE_FLAG_SCALING_MANUAL,
                              long long scalers = BEAGLE_FLAG_SCALERS_RAW) -> int {
                const long long flags = (model.complex ? BEAGLE_FLAG_EIGEN_COMPLEX : BEAGLE_FLAG_EIGEN_REAL) |
                                   (gpu && dense ? 0 : BEAGLE_FLAG_SPECTRAL_REPRESENTATION) | (gpu && fused ? BEAGLE_FLAG_PARALLELOPS_FUSED : 0) |
                                   BEAGLE_FLAG_PREORDER_TRANSPOSE_AUTO |
                                   (gpu ? BEAGLE_FLAG_PROCESSOR_GPU : BEAGLE_FLAG_PROCESSOR_CPU) |
                                   (gpu && !gpuDouble ? BEAGLE_FLAG_PRECISION_SINGLE : BEAGLE_FLAG_PRECISION_DOUBLE);
                int resource = gpu ? gpuResource : 0;
                BeagleInstanceDetails details;
                const int instance = beagleCreateInstance(N, 6 * M + 2, N, S, C, 1, M + 1, K, 6 * M + 2 - N, &resource, 1,
                                                          scalers | scaling, flags, &details);
                if (instance < 0) return instance;
                if (scaling != BEAGLE_FLAG_SCALING_MANUAL && !(details.flags & scaling)) {   // not the scaling asked for
                    beagleFinalizeInstance(instance);
                    return BEAGLE_ERROR_NO_IMPLEMENTATION;
                }
                name = details.implName;
                for (int t = 0; t < N; t++) beagleSetTipStates(instance, t, states[t].data());
                std::vector<double> patternWeights(C, 1.0);
                beagleSetCategoryRates(instance, rates);
                beagleSetPatternWeights(instance, patternWeights.data());
                beagleSetStateFrequencies(instance, 0, model.pi.data());
                beagleSetCategoryWeights(instance, 0, weights);
                beagleSetEigenDecomposition(instance, 0, model.evec.data(), model.ivec.data(), model.eval.data());
                beagleUpdateTransitionMatrices(instance, 0, matrices.data(), NULL, NULL, lengths.data(),
                                               (int) matrices.size());
                return instance;
            };
            auto partials = [&](int instance, int buffer) {
                std::vector<double> out((size_t) K * C * S);
                beagleGetPartials(instance, buffer, BEAGLE_OP_NONE, out.data());
                return out;
            };

            std::string cpuName, gpuName;
            const int cpu = create(false, cpuName);
            if (cpu < 0) { printf("FAIL: no CPU spectral instance (%d)\n", cpu); return 1; }
            beagleUpdatePartials(cpu, post.data(), (int) post.size(), BEAGLE_OP_NONE);
            beagleSetPartials(cpu, M + root, prior.data());
            beagleSetPartials(cpu, 2 * M + root, prior.data());
            beagleUpdatePrePartials_v5(cpu, bottom.data(), (int) bottom.size(), BEAGLE_OP_NONE, BEAGLE_PARTIALS_BOTTOM);
            beagleUpdatePrePartials_v5(cpu, top.data(), (int) top.size(), BEAGLE_OP_NONE, BEAGLE_PARTIALS_TOP);
            std::vector<std::vector<double>> ref(3 * M);
            for (int b = N; b < 3 * M; b++) ref[b] = partials(cpu, b);
            std::vector<double> cpuGradient(S * S), gpuGradient(S * S);
            beagleCalculateAdjointDerivative(cpu, branches.data(), 0, 0, root, 0, (int) branches.size(),
                                             cpuGradient.data(), NULL);
            const int zero = 0, noScaling = BEAGLE_OP_NONE;
            double lnL;
            std::vector<double> cpuSites(C), gpuSites(C);
            beagleCalculateRootLogLikelihoods(cpu, &root, &zero, &zero, &noScaling, 1, &lnL);
            beagleGetSiteLogLikelihoods(cpu, cpuSites.data());
            beagleFinalizeInstance(cpu);

            const int gpu = create(true, gpuName);
            if (gpu < 0) {   // the resource offers spectral, so this is a failure, not a skip
                printf("FAIL: no %s instance on resource %d (%d)\n", fused ? "fused" : dense ? "standard" : "spectral", gpuResource, gpu);
                return 1;
            }
            // a NaN fill of each tested destination: an operation that did not run then reads as an infinite error
            const std::vector<double> nan((size_t) K * C * S, NAN);
            auto poison = [&](int instance, int b) { beagleSetPartials(instance, b, nan.data()); };
            // the worst error of each kind of operation
            std::vector<std::pair<std::string, double>> worst;
            auto record = [&](const std::string& kind, double error) {
                for (auto& w : worst) if (w.first == kind) { w.second = std::max(w.second, error); return; }
                worst.push_back({kind, error});
            };
            for (auto& op : post) {
                for (int c : {op.child1Partials, op.child2Partials}) if (c >= N) beagleSetPartials(gpu, c, ref[c].data());
                poison(gpu, op.destinationPartials);
                const int rc = beagleUpdatePartials(gpu, &op, 1, BEAGLE_OP_NONE);
                const std::vector<double> out = partials(gpu, op.destinationPartials);
                const int tipChildren = (op.child1Partials < N) + (op.child2Partials < N);
                record(degree2(op) ? (op.child1Partials < N ? "post-order, degree-2, states child"
                                                            : "post-order, degree-2, partials child") :
                       tipChildren == 2 ? "post-order, states x states" :
                       tipChildren == 1 ? "post-order, states x partials" : "post-order, partials x partials",
                       rc == BEAGLE_SUCCESS ? relativeError(out, ref[op.destinationPartials], S) : INFINITY);
                if (degree2(op)) {
                    record("degree-2, entries below zero", rc == BEAGLE_SUCCESS ? belowZero(out) : INFINITY);
                    // child 2's matrix is ignored (beagle.h): a valid but different one gives the same result, bit for bit
                    BeagleOperation other = op;
                    other.child2TransitionMatrix = Z;
                    poison(gpu, op.destinationPartials);
                    const int rcOther = beagleUpdatePartials(gpu, &other, 1, BEAGLE_OP_NONE);
                    record("degree-2, child 2 matrix ignored", rc == BEAGLE_SUCCESS && rcOther == BEAGLE_SUCCESS &&
                                                               partials(gpu, op.destinationPartials) == out ? 0.0 : INFINITY);
                }
            }
            for (int n = N; n < M; n++) beagleSetPartials(gpu, n, ref[n].data());
            // the root integration, which the adjoint gradient divides by
            std::fill(gpuSites.begin(), gpuSites.end(), NAN);
            int rc = beagleCalculateRootLogLikelihoods(gpu, &root, &zero, &zero, &noScaling, 1, &lnL);
            if (rc == BEAGLE_SUCCESS) rc = beagleGetSiteLogLikelihoods(gpu, gpuSites.data());
            record("root, site log likelihoods", rc == BEAGLE_SUCCESS ? logError(gpuSites, cpuSites) : INFINITY);
            for (const bool isTop : {false, true}) {
                for (auto& op : isTop ? top : bottom) {
                    const int parent = op.child1Partials;
                    const bool atRoot = (parent == M + root || parent == 2 * M + root);
                    beagleSetPartials(gpu, parent, atRoot ? prior.data() : ref[parent].data());
                    poison(gpu, op.destinationPartials);
                    const int rc = beagleUpdatePrePartials_v5(gpu, &op, 1, BEAGLE_OP_NONE,
                                                              isTop ? BEAGLE_PARTIALS_TOP : BEAGLE_PARTIALS_BOTTOM);
                    const std::vector<double> out = partials(gpu, op.destinationPartials);
                    const std::string sibling = degree2(op) ? "degree-2" :
                                                op.child2Partials < N ? "states sibling" : "partials sibling";
                    record(isTop ? (atRoot ? "TOP at the root, " : "TOP, ") + sibling : "BOTTOM, " + sibling,
                           rc == BEAGLE_SUCCESS ? relativeError(out, ref[op.destinationPartials], S) : INFINITY);
                    if (degree2(op)) record("degree-2, entries below zero", rc == BEAGLE_SUCCESS ? belowZero(out) : INFINITY);
                }
            }
            // root copies (op[4] = BEAGLE_OP_NONE, no sibling): exactly the tested instance's own source buffer
            for (const bool isTop : {true, false}) {
                if (binary) break;   // degree 2
                const int source = isTop ? 2 * M + root : M + root;
                const BeagleOperation copy = {COPY, BEAGLE_OP_NONE, BEAGLE_OP_NONE, source, BEAGLE_OP_NONE,
                                              BEAGLE_OP_NONE, BEAGLE_OP_NONE};
                beagleSetPartials(gpu, source, prior.data());
                poison(gpu, COPY);
                const int rc = beagleUpdatePrePartials_v5(gpu, &copy, 1, BEAGLE_OP_NONE,
                                                          isTop ? BEAGLE_PARTIALS_TOP : BEAGLE_PARTIALS_BOTTOM);
                record(isTop ? "TOP at the root, degree-2 (a copy)" : "BOTTOM without a branch, degree-2 (a copy)",
                       rc == BEAGLE_SUCCESS && partials(gpu, COPY) == partials(gpu, source) ? 0.0 : INFINITY);
            }
            for (int b = 2 * M; b < 3 * M; b++) beagleSetPartials(gpu, b, b == 2 * M + root ? prior.data() : ref[b].data());
            std::fill(gpuGradient.begin(), gpuGradient.end(), NAN);
            rc = beagleCalculateAdjointDerivative(gpu, branches.data(), 0, 0, root, 0, (int) branches.size(),
                                                  gpuGradient.data(), NULL);
            record("adjoint gradient", rc == BEAGLE_SUCCESS ? relativeError(gpuGradient, cpuGradient, 0) : INFINITY);
            if (binary) {   // the whole traversals, one call each, then the adjoint from their own partials
                for (int b = N; b < 3 * M; b++) poison(gpu, b);
                beagleSetPartials(gpu, M + root, prior.data());
                beagleSetPartials(gpu, 2 * M + root, prior.data());
                rc = beagleUpdatePartials(gpu, post.data(), (int) post.size(), BEAGLE_OP_NONE);
                rc |= beagleUpdatePrePartials_v5(gpu, bottom.data(), (int) bottom.size(), BEAGLE_OP_NONE, BEAGLE_PARTIALS_BOTTOM);
                rc |= beagleUpdatePrePartials_v5(gpu, top.data(), (int) top.size(), BEAGLE_OP_NONE, BEAGLE_PARTIALS_TOP);
                for (const auto* ops : {&post, &bottom, &top})
                    for (auto& op : *ops)
                        record(ops == &post ? "post-order, one call" : ops == &bottom ? "BOTTOM, one call" : "TOP, one call",
                               rc == BEAGLE_SUCCESS ? relativeError(partials(gpu, op.destinationPartials),
                                                                    ref[op.destinationPartials], S) : INFINITY);
                std::fill(gpuGradient.begin(), gpuGradient.end(), NAN);
                rc |= beagleCalculateAdjointDerivative(gpu, branches.data(), 0, 0, root, 0, (int) branches.size(),
                                                       gpuGradient.data(), NULL);
                record("adjoint gradient, one call each", rc == BEAGLE_SUCCESS ? relativeError(gpuGradient, cpuGradient, 0) : INFINITY);
            }
            // the same on a new instance, whose padded patterns (at 4 states, C = 37 is padded to 40) beagleSetPartials
            // copies from a partials cache: zero at the root, before any beagleGetPartials, so its padded site
            // likelihoods are 0, and not zero in the TOP buffers, after reading a post-order operation's output.
            // The adjoint must leave the padded patterns out.
            {
                std::string name;
                const int padded = create(true, name);
                int rc = padded < 0 ? padded : BEAGLE_SUCCESS;
                if (rc == BEAGLE_SUCCESS) {
                    for (int n = N; n < M; n++) beagleSetPartials(padded, n, ref[n].data());
                    poison(padded, post[0].destinationPartials);
                    rc = beagleUpdatePartials(padded, &post[0], 1, BEAGLE_OP_NONE);
                    partials(padded, post[0].destinationPartials);
                    for (int b = 2 * M; b < 3 * M; b++)
                        beagleSetPartials(padded, b, b == 2 * M + root ? prior.data() : ref[b].data());
                    std::fill(gpuGradient.begin(), gpuGradient.end(), NAN);
                }
                if (rc == BEAGLE_SUCCESS)
                    rc = beagleCalculateAdjointDerivative(padded, branches.data(), 0, 0, root, 0, (int) branches.size(),
                                                          gpuGradient.data(), NULL);
                record("adjoint gradient, padded patterns",
                       rc == BEAGLE_SUCCESS ? relativeError(gpuGradient, cpuGradient, 0) : INFINITY);
                if (padded >= 0) beagleFinalizeInstance(padded);
            }
            // fixed scaling: each post-order operation writing its scale factors (into buffer M + n), then reading
            // them back (the fixed-scale kernels, into buffer 2M + n); the children are still the CPU's
            for (size_t i = 0; i < post.size(); i++) {
                const int n = post[i].destinationPartials;
                BeagleOperation writing = post[i], reading = post[i];
                writing.destinationPartials = M + n;
                writing.destinationScaleWrite = (int) i;
                reading.destinationPartials = 2 * M + n;
                reading.destinationScaleRead = (int) i;
                poison(gpu, M + n);
                poison(gpu, 2 * M + n);
                int rc = beagleUpdatePartials(gpu, &writing, 1, BEAGLE_OP_NONE);
                if (rc == BEAGLE_SUCCESS) rc = beagleUpdatePartials(gpu, &reading, 1, BEAGLE_OP_NONE);
                record("post-order, fixed scaling",
                       rc == BEAGLE_SUCCESS ? relativeError(partials(gpu, 2 * M + n), partials(gpu, M + n), S) : INFINITY);
            }
            // the site log likelihoods of the root's scaled partials (M + root, the last operation above) with its
            // factors (accumulated into the last scale buffer), which an adjoint gradient from that root must not change
            const int rootScale = (int) post.size() - 1, cumulative = (int) post.size(), scaledRoot = M + root;
            std::vector<double> scaledSites(C, NAN), sitesAfterAdjoint(C, NAN);
            rc = beagleResetScaleFactors(gpu, cumulative);
            if (rc == BEAGLE_SUCCESS) rc = beagleAccumulateScaleFactors(gpu, &rootScale, 1, cumulative);
            if (rc == BEAGLE_SUCCESS) rc = beagleCalculateRootLogLikelihoods(gpu, &scaledRoot, &zero, &zero, &cumulative, 1, &lnL);
            if (rc == BEAGLE_SUCCESS) rc = beagleGetSiteLogLikelihoods(gpu, scaledSites.data());
            if (rc == BEAGLE_SUCCESS)
                rc = beagleCalculateAdjointDerivative(gpu, branches.data(), 0, 0, scaledRoot, 0, (int) branches.size(),
                                                      gpuGradient.data(), NULL);
            if (rc == BEAGLE_SUCCESS) rc = beagleGetSiteLogLikelihoods(gpu, sitesAfterAdjoint.data());
            record("site log likelihoods after the adjoint",
                   rc == BEAGLE_SUCCESS ? logError(sitesAfterAdjoint, scaledSites) : INFINITY);
            // the whole tree, one call per pass (post-order, the priors, BOTTOM, TOP), then the root and the adjoint: in the
            // degree-2 encoding against the CPU, then in the ones-and-identity encoding (no degree-2 operation, buffers
            // shifted by 3M) against the degree-2 run, node by node
            std::vector<std::vector<double>> tree2(3 * M);
            std::vector<double> sites2(C, NAN), gradient2(S * S, NAN);
            int rcTree2 = BEAGLE_SUCCESS;
            for (const bool onesEncoding : {false, true}) {
                const int offset = onesEncoding ? 3 * M : 0, rootBuffer = root + offset;
                for (int b = N; b < 3 * M; b++) poison(gpu, b + offset);
                rc = onesEncoding ? beagleSetPartials(gpu, ONES, onesPartials.data()) : BEAGLE_SUCCESS;
                const std::vector<BeagleOperation>& p = onesEncoding ? postOnes : post;
                const std::vector<BeagleOperation>& b = onesEncoding ? bottomOnes : bottom;
                const std::vector<BeagleOperation>& t = onesEncoding ? topOnes : top;
                if (rc == BEAGLE_SUCCESS) rc = beagleUpdatePartials(gpu, p.data(), (int) p.size(), BEAGLE_OP_NONE);
                if (rc == BEAGLE_SUCCESS) rc = beagleSetPartials(gpu, M + root + offset, prior.data());
                if (rc == BEAGLE_SUCCESS) rc = beagleSetPartials(gpu, 2 * M + root + offset, prior.data());
                if (rc == BEAGLE_SUCCESS)
                    rc = beagleUpdatePrePartials_v5(gpu, b.data(), (int) b.size(), BEAGLE_OP_NONE, BEAGLE_PARTIALS_BOTTOM);
                if (rc == BEAGLE_SUCCESS)
                    rc = beagleUpdatePrePartials_v5(gpu, t.data(), (int) t.size(), BEAGLE_OP_NONE, BEAGLE_PARTIALS_TOP);
                const bool compared = rc == BEAGLE_SUCCESS && (!onesEncoding || rcTree2 == BEAGLE_SUCCESS);
                const std::string prefix = onesEncoding ? "degree-2 vs ones and identity: " : "full tree: ";
                for (int x = N; x < 3 * M; x++) {
                    const std::vector<double> out = partials(gpu, x + offset);
                    record(prefix + (x < M ? "post-order" : x < 2 * M ? "BOTTOM" : "TOP"),
                           compared ? relativeError(out, onesEncoding ? tree2[x] : ref[x], S) : INFINITY);
                    if (!onesEncoding) tree2[x] = out;
                }
                if (!onesEncoding) {
                    for (const auto* ops : {&post, &bottom, &top}) for (const BeagleOperation& op : *ops)
                        if (degree2(op))
                            record("degree-2, entries below zero",
                                   rc == BEAGLE_SUCCESS ? belowZero(tree2[op.destinationPartials]) : INFINITY);
                }
                std::fill(gpuSites.begin(), gpuSites.end(), NAN);
                std::fill(gpuGradient.begin(), gpuGradient.end(), NAN);
                if (rc == BEAGLE_SUCCESS)
                    rc = beagleCalculateRootLogLikelihoods(gpu, &rootBuffer, &zero, &zero, &noScaling, 1, &lnL);
                if (rc == BEAGLE_SUCCESS) rc = beagleGetSiteLogLikelihoods(gpu, gpuSites.data());
                const std::vector<BeagleBranchOperation>& br = onesEncoding ? branchesOnes : branches;
                if (rc == BEAGLE_SUCCESS)
                    rc = beagleCalculateAdjointDerivative(gpu, br.data(), 0, 0, rootBuffer, 0, (int) br.size(),
                                                          gpuGradient.data(), NULL);
                const bool computed = rc == BEAGLE_SUCCESS && (!onesEncoding || rcTree2 == BEAGLE_SUCCESS);
                record(prefix + "root site log likelihoods",
                       computed ? logError(gpuSites, onesEncoding ? sites2 : cpuSites) : INFINITY);
                record(prefix + "adjoint gradient",
                       computed ? relativeError(gpuGradient, onesEncoding ? gradient2 : cpuGradient, 0) : INFINITY);
                if (!onesEncoding) { rcTree2 = rc; sites2 = gpuSites; gradient2 = gpuGradient; }
            }
            beagleFinalizeInstance(gpu);
            // today's GPU spectral scaling (first model): the post-order in one call, then the root, against the CPU's
            // unscaled site log likelihoods (CPU-Spectral AUTO exits at a partials x partials node,
            // BeagleCPUSpectralImpl.hpp:337-343)
            if (&model == &models.front())
                for (const bool onesEncoding : {false, true})
                for (const long long scaling : {BEAGLE_FLAG_SCALING_ALWAYS, BEAGLE_FLAG_SCALING_AUTO}) {
                    if (dense && fused) break;   // MANUAL only
                    std::string name;
                    const int scaled = create(true, name, scaling);
                    const int rootBuffer = onesEncoding ? shift(root) : root;
                    const std::vector<BeagleOperation>& p = onesEncoding ? postOnes : post;
                    const std::vector<int>& accumulated = onesEncoding ? internalOnes : internal;
                    std::fill(gpuSites.begin(), gpuSites.end(), NAN);
                    rc = scaled < 0 ? scaled : BEAGLE_SUCCESS;
                    if (rc == BEAGLE_SUCCESS && onesEncoding) rc = beagleSetPartials(scaled, ONES, onesPartials.data());
                    if (rc == BEAGLE_SUCCESS && onesEncoding && scaling == BEAGLE_FLAG_SCALING_ALWAYS)
                        rc = beagleResetScaleFactors(scaled, ONES - N);   // ALWAYS accumulates the ONES child's factors
                    if (rc == BEAGLE_SUCCESS) rc = beagleUpdatePartials(scaled, p.data(), (int) p.size(), BEAGLE_OP_NONE);
                    if (rc == BEAGLE_SUCCESS && scaling == BEAGLE_FLAG_SCALING_AUTO)   // as buffergrowthtest.cpp
                        rc = beagleAccumulateScaleFactors(scaled, accumulated.data(), (int) accumulated.size(),
                                                          BEAGLE_OP_NONE);
                    if (rc == BEAGLE_SUCCESS)   // the GPU picks the scale buffer itself (BeagleGPUImpl.hpp:4145-4151)
                        rc = beagleCalculateRootLogLikelihoods(scaled, &rootBuffer, &zero, &zero, &noScaling, 1, &lnL);
                    if (rc == BEAGLE_SUCCESS) rc = beagleGetSiteLogLikelihoods(scaled, gpuSites.data());
                    record(std::string(scaling == BEAGLE_FLAG_SCALING_ALWAYS ? "ALWAYS, " : "AUTO, ") +
                           (onesEncoding ? "ones and identity, " : "") + "root site log likelihoods",
                           rc == BEAGLE_SUCCESS ? logError(gpuSites, cpuSites) : INFINITY);
                    if (scaled >= 0) beagleFinalizeInstance(scaled);
                }

            // the adjoint gradient from rescaled partials (beagle.h, beagleCalculateAdjointCrossProductDerivative), on
            // the CPU and on the GPU: every internal node n writes its factors (scale buffer n - N) in the post-order,
            // the TOP pre-order is not rescaled (as BEAST's), and the gradient corrected two ways must be the unscaled
            // CPU gradient: BEAST's (only preScaleIndices, each branch's ancestors' factors negated, built top-down as
            // AbstractBeagleGradientDelegate.buildNegAncestorCumulativeScaleBuffer: buffers M + n) and the whole
            // contract (post: the branch's subtree, 2M + n; pre: the rest but its ancestors, 3M + n; the root, 4M).
            // Uncorrected (no scale arrays) it must miss; an all-NONE array is the same as none. First a call on half
            // the branches (GPU against CPU), so the GPU's rows of site log likelihoods grow twice. Raw scalers, and
            // for the first model also log ones.
            for (const long long scalers : {BEAGLE_FLAG_SCALERS_RAW, BEAGLE_FLAG_SCALERS_LOG}) {
                if (scalers == BEAGLE_FLAG_SCALERS_LOG && &model != &models.front()) continue;
                const int count = (int) branches.size(), half = count / 2, rootCumulative = 4 * M;
                auto parentOf = [&](int c) {
                    for (int n = N; n < M; n++)
                        for (int x : tree.children[n]) if (x == c) return n;
                    return -1;
                };
                auto below = [&](int x, int c) { // x is c or a descendant of c
                    for (; x >= 0; x = parentOf(x)) if (x == c) return true;
                    return false;
                };
                std::vector<int> postBuffers, preBuffers, matrixIndices, nonePre(count, BEAGLE_OP_NONE);
                for (const BeagleBranchOperation& b : branches) {
                    postBuffers.push_back(b.postOrderPartials);
                    preBuffers.push_back(b.preOrderPartials);
                    matrixIndices.push_back(b.branchTransitionMatrix);
                }
                std::vector<double> cpuHalf(S * S, NAN);
                for (const bool onGpu : {false, true}) {
                    std::string name;
                    const int inst = create(onGpu, name, BEAGLE_FLAG_SCALING_MANUAL, scalers);
                    int rc = inst < 0 ? inst : BEAGLE_SUCCESS;
                    std::vector<BeagleOperation> scaledPost = post;
                    for (BeagleOperation& op : scaledPost) op.destinationScaleWrite = op.destinationPartials - N;
                    if (rc == BEAGLE_SUCCESS)
                        rc = beagleUpdatePartials(inst, scaledPost.data(), (int) scaledPost.size(), BEAGLE_OP_NONE);
                    if (rc == BEAGLE_SUCCESS) rc = beagleSetPartials(inst, 2 * M + root, prior.data());
                    if (rc == BEAGLE_SUCCESS)
                        rc = beagleUpdatePrePartials_v5(inst, top.data(), (int) top.size(), BEAGLE_OP_NONE,
                                                        BEAGLE_PARTIALS_TOP);
                    // BEAST's: each child's buffer is its parent's (none at the root) less the parent's factors
                    std::vector<int> negAncestors(M, BEAGLE_OP_NONE);
                    for (const BeagleOperation& op : top) {
                        const int c = op.destinationPartials - 2 * M, n = op.child1Partials - 2 * M, parentScale = n - N;
                        if (rc == BEAGLE_SUCCESS)
                            rc = negAncestors[n] != BEAGLE_OP_NONE ? beagleCopyScaleFactors(inst, M + c, negAncestors[n])
                                                                   : beagleResetScaleFactors(inst, M + c);
                        if (rc == BEAGLE_SUCCESS) rc = beagleRemoveScaleFactors(inst, &parentScale, 1, M + c);
                        negAncestors[c] = M + c;
                    }
                    // the whole contract: accumulated from the individual buffers, NONE where nothing is
                    auto accumulate = [&](const std::vector<int>& nodes, int buffer) -> int {
                        if (nodes.empty()) return BEAGLE_OP_NONE;
                        std::vector<int> scales;
                        for (int x : nodes) scales.push_back(x - N);
                        if (rc == BEAGLE_SUCCESS) rc = beagleResetScaleFactors(inst, buffer);
                        if (rc == BEAGLE_SUCCESS)
                            rc = beagleAccumulateScaleFactors(inst, scales.data(), (int) scales.size(), buffer);
                        return buffer;
                    };
                    std::vector<int> internalNodes;
                    for (int x = N; x < M; x++) internalNodes.push_back(x);
                    accumulate(internalNodes, rootCumulative);
                    std::vector<int> beastPre, wholePost, wholePre;
                    for (int c : postBuffers) {
                        std::vector<int> subtree, rest;
                        for (int x = N; x < M; x++) {
                            if (below(x, c)) subtree.push_back(x);
                            else if (!below(c, x)) rest.push_back(x);
                        }
                        beastPre.push_back(negAncestors[c]);
                        wholePost.push_back(accumulate(subtree, 2 * M + c));
                        wholePre.push_back(accumulate(rest, 3 * M + c));
                    }
                    auto adjoint = [&](int n, const int* postScale, const int* preScale, int cumulative) {
                        std::vector<double> g(S * S, NAN);
                        if (rc == BEAGLE_SUCCESS)
                            rc = beagleCalculateAdjointCrossProductDerivative(inst, postBuffers.data(), preBuffers.data(),
                                    matrixIndices.data(), &zero, &zero, root, 0, n, g.data(), NULL,
                                    postScale, preScale, cumulative);
                        return g;
                    };
                    const std::vector<double> uncorrected = adjoint(count, NULL, NULL, BEAGLE_OP_NONE);
                    const std::vector<double> allNone = adjoint(count, NULL, nonePre.data(), BEAGLE_OP_NONE);
                    const std::vector<double> halfBeast = adjoint(half, NULL, beastPre.data(), BEAGLE_OP_NONE);
                    const std::vector<double> beast = adjoint(count, NULL, beastPre.data(), BEAGLE_OP_NONE);
                    const std::vector<double> whole = adjoint(count, wholePost.data(), wholePre.data(), rootCumulative);
                    const std::string prefix = std::string("rescaled adjoint") + (onGpu ? "" : " (CPU)") +
                                               (scalers == BEAGLE_FLAG_SCALERS_LOG ? ", log scalers" : "") + ": ";
                    const bool computed = rc == BEAGLE_SUCCESS;
                    record(prefix + "BEAST's", computed ? relativeError(beast, cpuGradient, 0) : INFINITY);
                    record(prefix + "post, pre and root", computed ? relativeError(whole, cpuGradient, 0) : INFINITY);
                    record(prefix + "uncorrected misses",
                           computed && relativeError(uncorrected, cpuGradient, 0) > 0.1 ? 0.0 : INFINITY);
                    record(prefix + "all NONE as none", computed ? relativeError(allNone, uncorrected, 0) : INFINITY);
                    if (scalers == BEAGLE_FLAG_SCALERS_RAW) {   // the TOP pre-order divided by the parents' factors (read as raw)
                        std::vector<BeagleOperation> readTop = top;
                        for (BeagleOperation& op : readTop) op.destinationScaleRead = op.child1Partials - 2 * M - N;
                        if (rc == BEAGLE_SUCCESS)
                            rc = beagleUpdatePrePartials_v5(inst, readTop.data(), (int) readTop.size(), BEAGLE_OP_NONE,
                                                            BEAGLE_PARTIALS_TOP);
                        const std::vector<double> read = adjoint(count, NULL, NULL, BEAGLE_OP_NONE);
                        record(prefix + "TOP reads the factors", rc == BEAGLE_SUCCESS ? relativeError(read, cpuGradient, 0) : INFINITY);
                        // BOTTOM: at every node, its post-order and pre-order partials together are the root's scaled likelihoods
                        std::vector<BeagleOperation> readBottom = bottom;
                        for (BeagleOperation& op : readBottom) op.destinationScaleRead = op.child1Partials - M - N;
                        if (rc == BEAGLE_SUCCESS) rc = beagleSetPartials(inst, M + root, prior.data());
                        if (rc == BEAGLE_SUCCESS)
                            rc = beagleUpdatePrePartials_v5(inst, readBottom.data(), (int) readBottom.size(), BEAGLE_OP_NONE,
                                                            BEAGLE_PARTIALS_BOTTOM);
                        auto likelihoods = [&](int n) {
                            const std::vector<double> below = n < N ? std::vector<double>() : partials(inst, n), above = partials(inst, M + n);
                            std::vector<double> sites(C, 0.0);
                            for (int l = 0; l < K; l++) for (int k = 0; k < C; k++) for (int i = 0; i < S; i++) {
                                const size_t u = ((size_t) l * C + k) * S + i;
                                const double x = n >= N ? below[u] : states[n][k] == S || states[n][k] == i ? 1.0 : 0.0;
                                sites[k] += weights[l] * above[u] * x;
                            }
                            return sites;
                        };
                        const std::vector<double> atRoot = rc == BEAGLE_SUCCESS ? likelihoods(root) : std::vector<double>(C, NAN);
                        for (int n = 0; n < M; n++)
                            if (n != root)
                                record(prefix + "BOTTOM reads the factors", rc == BEAGLE_SUCCESS ? relativeError(likelihoods(n), atRoot, 1) : INFINITY);
                    }
                    if (!onGpu) cpuHalf = halfBeast;
                    else record(prefix + "half the branches", computed ? relativeError(halfBeast, cpuHalf, 0) : INFINITY);
                    // the GPU refuses a real index under AUTO (char exponents) and one past its scale buffers
                    if (onGpu && scalers == BEAGLE_FLAG_SCALERS_RAW && &model == &models.front()) {
                        std::vector<int> pastEnd(count, BEAGLE_OP_NONE);
                        pastEnd[0] = 6 * M + 2 - N;
                        std::vector<double> g(S * S);
                        const int rcRange = rc != BEAGLE_SUCCESS ? rc :
                            beagleCalculateAdjointCrossProductDerivative(inst, postBuffers.data(), preBuffers.data(),
                                    matrixIndices.data(), &zero, &zero, root, 0, count, g.data(), NULL,
                                    NULL, pastEnd.data(), BEAGLE_OP_NONE);
                        std::string autoName;
                        const int automatic = create(true, autoName, BEAGLE_FLAG_SCALING_AUTO);
                        const int rcAuto = automatic < 0 ? automatic :
                            beagleCalculateAdjointCrossProductDerivative(automatic, postBuffers.data(), preBuffers.data(),
                                    matrixIndices.data(), &zero, &zero, root, 0, count, g.data(), NULL,
                                    NULL, beastPre.data(), BEAGLE_OP_NONE);
                        if (automatic >= 0) beagleFinalizeInstance(automatic);
                        record("rescaled adjoint: refused past the buffers, and under AUTO",
                               rcRange == BEAGLE_ERROR_OUT_OF_RANGE && rcAuto == BEAGLE_ERROR_NO_IMPLEMENTATION ?
                               0.0 : INFINITY);
                    }
                    if (inst >= 0) beagleFinalizeInstance(inst);
                }
            }

            // a deep tree (a caterpillar), where single precision needs the TOP pre-order divided by the parents' factors: an
            // unscaled pre-order partial underflows well before the root's far end. On the CPU (double) and the GPU, against
            // the CPU's unscaled TOP pre-order with BEAST's scale indices
            if (S <= 80) {
                const int D = 120, E = 2 * D - 1, deepRoot = E - 1, Q = C;
                std::mt19937 deepRng(S);
                std::vector<std::vector<int>> deepStates(D, std::vector<int>(Q));
                for (auto& tip : deepStates) for (int& x : tip) x = std::uniform_int_distribution<int>(0, S - 1)(deepRng);
                std::vector<int> deepMatrices;
                std::vector<double> deepLengths, ones(Q, 1.0);
                for (int n = 0; n < deepRoot; n++) {
                    deepMatrices.push_back(n);
                    deepLengths.push_back(0.1 * scale * std::uniform_real_distribution<double>(0.1, 0.5)(deepRng));
                }
                // post-order n, TOP and then BOTTOM E + n; node n writes scale buffer n - D. Matrix E: an arbitrary differential matrix
                std::vector<BeagleOperation> up, down, downBottom;
                for (int n = D; n < E; n++) up.push_back({n, n - D, BEAGLE_OP_NONE, n == D ? 0 : n - 1, n == D ? 0 : n - 1, n - D + 1, n - D + 1});
                std::vector<int> deepPost, deepPre, deepNeg(E, BEAGLE_OP_NONE);
                for (int n = deepRoot; n >= D; n--) for (int k = 0; k < 2; k++) {
                    const int ch[2] = {up[n - D].child1Partials, up[n - D].child2Partials};
                    down.push_back({E + ch[k], BEAGLE_OP_NONE, BEAGLE_OP_NONE, E + n, n == deepRoot ? BEAGLE_OP_NONE : n, ch[1 - k], ch[1 - k]});
                    downBottom.push_back({E + ch[k], BEAGLE_OP_NONE, BEAGLE_OP_NONE, E + n, ch[k], ch[1 - k], ch[1 - k]});
                    deepPost.push_back(ch[k]);
                    deepPre.push_back(E + ch[k]);
                }
                std::vector<int> edgePost, edgePre, edgeMatrix;   // the edges in shuffled order: tips and partials mixed
                for (int n = 0; n < deepRoot; n++) { edgePost.push_back(n); edgeMatrix.push_back(E); }
                std::shuffle(edgePost.begin(), edgePost.end(), deepRng);
                std::vector<double> edgeLengths;
                for (int n : edgePost) { edgePre.push_back(E + n); edgeLengths.push_back(deepLengths[n]); }
                std::vector<double> differential((size_t) K * S * S);
                for (double& x : differential) x = std::uniform_real_distribution<double>(-1.0, 1.0)(deepRng);
                std::vector<double> deepRef, edgeRef, siteRef, squareRef, crossRef, deepPrior;
                for (int x = 0; x < K * Q; x++) deepPrior.insert(deepPrior.end(), model.pi.begin(), model.pi.begin() + S);
                for (const int run : {0, 1, 2, 3}) {   // the reference, the CPU, the CPU with dense matrices, the GPU
                    const bool onGpu = (run == 3), reads = (run > 0);
                    const long long flags = (model.complex ? BEAGLE_FLAG_EIGEN_COMPLEX : BEAGLE_FLAG_EIGEN_REAL) |
                                       (run == 2 || (onGpu && dense) ? 0 : BEAGLE_FLAG_SPECTRAL_REPRESENTATION) | (onGpu && fused ? BEAGLE_FLAG_PARALLELOPS_FUSED : 0) |
                                       BEAGLE_FLAG_PREORDER_TRANSPOSE_AUTO | (onGpu ? BEAGLE_FLAG_PROCESSOR_GPU : BEAGLE_FLAG_PROCESSOR_CPU) |
                                       (onGpu && !gpuDouble ? BEAGLE_FLAG_PRECISION_SINGLE : BEAGLE_FLAG_PRECISION_DOUBLE);
                    int resource = onGpu ? gpuResource : 0;
                    BeagleInstanceDetails details;
                    const int inst = beagleCreateInstance(D, 2 * E, D, S, Q, 1, E + 1, K, D + E, &resource, 1,
                                                          BEAGLE_FLAG_SCALERS_RAW | BEAGLE_FLAG_SCALING_MANUAL, flags, &details);
                    int rc = inst < 0 ? inst : BEAGLE_SUCCESS;
                    if (rc == BEAGLE_SUCCESS && !(details.flags & BEAGLE_FLAG_PREORDER_SCALE_READ)) rc = BEAGLE_ERROR_NO_IMPLEMENTATION;
                    for (int t = 0; t < D && rc == BEAGLE_SUCCESS; t++) rc = beagleSetTipStates(inst, t, deepStates[t].data());
                    if (rc == BEAGLE_SUCCESS) {
                        beagleSetCategoryRates(inst, rates);
                        beagleSetPatternWeights(inst, ones.data());
                        beagleSetStateFrequencies(inst, 0, model.pi.data());
                        beagleSetCategoryWeights(inst, 0, weights);
                        beagleSetEigenDecomposition(inst, 0, model.evec.data(), model.ivec.data(), model.eval.data());
                        rc = beagleUpdateTransitionMatrices(inst, 0, deepMatrices.data(), NULL, NULL, deepLengths.data(), deepRoot);
                    }
                    std::vector<BeagleOperation> ops = down;
                    if (reads) for (BeagleOperation& op : ops) op.destinationScaleRead = op.child1Partials - E - D;
                    if (rc == BEAGLE_SUCCESS) rc = beagleUpdatePartials(inst, up.data(), (int) up.size(), BEAGLE_OP_NONE);
                    if (rc == BEAGLE_SUCCESS) rc = beagleSetPartials(inst, E + deepRoot, deepPrior.data());
                    if (rc == BEAGLE_SUCCESS)
                        rc = beagleUpdatePrePartials_v5(inst, ops.data(), (int) ops.size(), BEAGLE_OP_NONE, BEAGLE_PARTIALS_TOP);
                    std::vector<int> preScale;
                    for (const BeagleOperation& op : down) {   // BEAST's indices, for the reference
                        const int c = op.destinationPartials - E, n = op.child1Partials - E, parentScale = n - D;
                        deepNeg[c] = D + c;
                        preScale.push_back(D + c);
                        if (reads || rc != BEAGLE_SUCCESS) continue;
                        rc = n == deepRoot ? beagleResetScaleFactors(inst, D + c) : beagleCopyScaleFactors(inst, D + c, deepNeg[n]);
                        if (rc == BEAGLE_SUCCESS) rc = beagleRemoveScaleFactors(inst, &parentScale, 1, D + c);
                    }
                    std::vector<double> g(S * S, NAN);
                    if (rc == BEAGLE_SUCCESS)
                        rc = beagleCalculateAdjointCrossProductDerivative(inst, deepPost.data(), deepPre.data(), deepPost.data(), &zero, &zero,
                                deepRoot, 0, (int) deepPost.size(), g.data(), NULL, NULL, reads ? NULL : preScale.data(), BEAGLE_OP_NONE);
                    ops = downBottom;
                    if (reads) for (BeagleOperation& op : ops) op.destinationScaleRead = op.child1Partials - E - D;
                    std::vector<double> edges(deepRoot, NAN), squares(deepRoot, NAN), edgeSites((size_t) deepRoot * Q, NAN), cross(S * S, 0.0);
                    if (rc == BEAGLE_SUCCESS) rc = beagleSetPartials(inst, E + deepRoot, deepPrior.data());
                    if (rc == BEAGLE_SUCCESS)
                        rc = beagleUpdatePrePartials_v5(inst, ops.data(), (int) ops.size(), BEAGLE_OP_NONE, BEAGLE_PARTIALS_BOTTOM);
                    if (rc == BEAGLE_SUCCESS) rc = beagleSetDifferentialMatrix(inst, E, differential.data());
                    if (rc == BEAGLE_SUCCESS)
                        rc = beagleCalculateEdgeDerivatives(inst, edgePost.data(), edgePre.data(), edgeMatrix.data(), &zero, deepRoot,
                                                            edgeSites.data(), edges.data(), squares.data());
                    if (rc == BEAGLE_SUCCESS)
                        rc = beagleCalculateCrossProductDerivative(inst, edgePost.data(), edgePre.data(), &zero, &zero, edgeLengths.data(),
                                                                   deepRoot, cross.data(), NULL);
                    // a call of one edge: a tip's, and an internal one's
                    double alone[2] = {NAN, NAN};
                    const int tip = (int) (std::find_if(edgePost.begin(), edgePost.end(), [&](int n) { return n < D; }) - edgePost.begin());
                    const int inner = (int) (std::find_if(edgePost.begin(), edgePost.end(), [&](int n) { return n >= D; }) - edgePost.begin());
                    for (int e = 0; e < 2 && rc == BEAGLE_SUCCESS; e++)
                        rc = beagleCalculateEdgeDerivatives(inst, &edgePost[e ? inner : tip], &edgePre[e ? inner : tip], edgeMatrix.data(), &zero, 1,
                                                            NULL, &alone[e], NULL);
                    // the sums without the sites: both, and the squares alone
                    std::vector<double> sums(deepRoot, NAN), sumSquares(deepRoot, NAN), onlySquares(deepRoot, NAN);
                    if (rc == BEAGLE_SUCCESS)
                        rc = beagleCalculateEdgeDerivatives(inst, edgePost.data(), edgePre.data(), edgeMatrix.data(), &zero, deepRoot,
                                                            NULL, sums.data(), sumSquares.data());
                    if (rc == BEAGLE_SUCCESS)
                        rc = beagleCalculateEdgeDerivatives(inst, edgePost.data(), edgePre.data(), edgeMatrix.data(), &zero, deepRoot,
                                                            NULL, NULL, onlySquares.data());
                    const std::string where = onGpu ? "" : run == 1 ? " (CPU)" : " (CPU, dense)";
                    if (run == 0) {
                        deepRef = g;
                        edgeRef = edges;
                        siteRef = edgeSites;
                        squareRef = squares;
                        crossRef = cross;
                    } else {
                        const std::vector<double> aloneRef = {edgeRef[tip], edgeRef[inner]}, aloneOut = {alone[0], alone[1]};
                        record("deep tree, edge derivatives alone" + where, rc == BEAGLE_SUCCESS ? relativeError(aloneOut, aloneRef, 0) : INFINITY);
                        record("deep tree, edge site derivatives" + where, rc == BEAGLE_SUCCESS ? relativeError(edgeSites, siteRef, 0) : INFINITY);
                        record("deep tree, edge squares" + where, rc == BEAGLE_SUCCESS ? relativeError(squares, squareRef, 0) : INFINITY);
                        record("deep tree, edge sums without sites" + where, rc == BEAGLE_SUCCESS ? relativeError(sums, edgeRef, 0) : INFINITY);
                        record("deep tree, edge squares without sites" + where, rc == BEAGLE_SUCCESS ? relativeError(sumSquares, squareRef, 0) : INFINITY);
                        record("deep tree, edge squares alone" + where, rc == BEAGLE_SUCCESS ? relativeError(onlySquares, squareRef, 0) : INFINITY);
                        record("deep tree, cross products" + where, rc == BEAGLE_SUCCESS ? relativeError(cross, crossRef, 0) : INFINITY);
                        record("deep tree, TOP reads the factors" + where, rc == BEAGLE_SUCCESS ? relativeError(g, deepRef, 0) : INFINITY);
                        record("deep tree, edge derivatives" + where, rc == BEAGLE_SUCCESS ? relativeError(edges, edgeRef, 0) : INFINITY);
                    }
                    if (inst >= 0) beagleFinalizeInstance(inst);
                }
            }

            printf("%d states, %s, branch scale %g: %s against %s\n", S, model.name.c_str(), scale,
                   gpuName.c_str(), cpuName.c_str());
            for (auto& w : worst) {
                const bool pass = w.second < tolerance;
                ok = ok && pass;
                printf("  %-34s %.1e%s\n", w.first.c_str(), w.second, pass ? "" : "  FAIL");
            }
        }
    }
    printf("%s (tolerance %.0e, relative to each pattern's largest partial)\n", ok ? "PASS" : "FAIL", tolerance);
    return ok ? 0 : 1;
}
