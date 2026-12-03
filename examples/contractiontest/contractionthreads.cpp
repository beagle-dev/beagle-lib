/*
 * contractionthreads.cpp
 *
 * Copyright 2026 Phylogenetic Likelihood Working Group
 * This file is part of BEAGLE.
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 *
 * TEST (BEAGLE_FLAG_PARALLELOPS_CONTRACT, prototype): the BEAGLE-style thread mappings of the contraction phase
 * kernels (libhmsbeagle/GPU/kernels/kernelsContractionThreads.cu) on an OpenCL GPU, outside BEAGLE, in single
 * precision, against the old kernel (kernelContractPhase, kernelsContraction.cu) and a double-precision CPU reference.
 * Derived from contractiongpu.cpp (unchanged, so its tables still reproduce); with the same options it draws the same
 * trees, models and tip data.
 *
 * For every tree (--shape, --n), pattern count (--patterns), category count (--categories), scaling (--scaling none,
 * read, write), expansion (--expand) and partial rake (--partial), and for the full post-order traversal and the path
 * from the deepest tip (--traversal), it runs:
 *   old kernel   per-op (one launch per operation), levels (minimum chain 0) and contract (--min-chain) schedules
 *   new kernels  every variant of --variants on the levels and contract schedules; with --noscale and scaling none,
 *                each variant's NoScale kernels as well (checked against the CPU reference, as the regular kernels,
 *                and element-wise against the same variant's regular kernels in NONE mode)
 * and prints one row per run: the minimum wall time per updatePartials call (launches queued back to back, one
 * clFinish; one warm-up call, then --reps calls) and a check against the reference.
 *
 * Scaling: write = every operation writes its scale buffer; read = the factors written by a preceding write call of
 * the same kernel and schedule (untimed), as BEAST reads after a rescaling evaluation; none = no scale buffers. With
 * none, the reference predicts each (buffer, pattern)'s unscaled maximum (the sum of the log maxima over the node's
 * subtree; for the path, over the path nodes at or below it, the siblings being normalized): a pair whose largest float
 * partial is not above 1e-30 is skipped if the prediction is not above 1e-25, and fails otherwise; the other pairs are
 * divided by the predicted maximum (so their magnitude is checked as well as their shape), and the log likelihood is
 * compared over the root patterns not skipped.
 * The path is run from a known state: the reference partials of the path's clean siblings and the reference scale
 * factors of every node are uploaded first, so each row is independent of the others, with or without expansion.
 * Before every run, the buffers it writes (partials, composites, written scale factors) are poisoned with a finite
 * sentinel (1e30), so a kernel that writes nothing fails. Without expansion the buffers of the removed nodes
 * (Schedule::removed) are not compared.
 *
 * Build (macOS), from the beagle-lib root:
 *   clang++ -std=c++17 -O2 -I. examples/contractiontest/contractionthreads.cpp -framework OpenCL -o contractionthreads
 * Run from the beagle-lib root, or give --kernel-dir.
 *
 * Options (the list options repeat):
 *   --shape S        balanced, random, serial, pectinate, flu (default the first four)
 *   --n N            tips (default 100, 1000)          --patterns P   (default 100, 1000)
 *   --categories C   (default 4)                       --scaling none|read|write (default write)
 *   --expand 0|1     (default 0)                       --partial 0|1  (default 0)
 *   --config S:E:P   an explicit (scaling, expand, partial), e.g. read:1:0, repeatable; replaces the product of the
 *                    --scaling, --expand and --partial lists
 *   --traversal full|path (default both)               --sched perop|levels|contract (default all three; perop is
 *                                                                        the old kernel's only)
 *   --variants SPEC  presets quick (default: cats=0,1,2 tps=1,4 tpc=1,16 scale=in,sep block=128 launch=one), all
 *                    (every value), none, and/or key=list items separated by spaces or ';', e.g.
 *                    "cats=0,1,2 tps=1,2,4 tpc=1,4,16 scale=in,sep block=64,128 launch=one,split"; a key overrides
 *                    the preset's list. Groups separated by '|' are unioned, e.g. "cats=0 tps=1 tpc=1 scale=in |
 *                    cats=2 tps=4 tpc=16". scale=in with cats=1 is skipped (invalid). wshare=0,1 (default 0): 1 =
 *                    CT_WSHARE (w shared through local memory by a compress unit; tpc 4 and 16 only, tpc 1 skipped)
 *   --noscale        with scaling none, also run each variant's NoScale kernels
 *   --baselines 0|1  the old kernel's rows (default 1)
 *   --reps R (10)    --check-only (one call per run: no timing)   --min-chain K (8)   --seed X (1234)
 *   --kernel-dir D   (default libhmsbeagle/GPU/kernels)
 *   --compile-all    build every variant (regular and NoScale) into one OpenCL program under distinct suffixes,
 *                    report the kernel count and exit
 *
 * Output: '#' lines (banner, header, summary) and one whitespace-separated row per run:
 *   shape n P C trav ops sched exp part scal kern cats tps tpc sc blk launch phases compr halves slots launches us
 *   check dlogL worst uf vsreg
 * kern: old, ct (regular), ctNS (NoScale); '-' where a column does not apply. tpc: 'w' appended for wshare=1. us:
 * minimum wall time per call in microseconds. check: PASS or FAIL. dlogL: GPU - reference log likelihood (scaling none: over the root patterns not
 * skipped; 'uf' when every root pattern underflowed). worst: largest |normalized GPU partial - normalized reference|
 * over the compared buffers (scaling none: normalized by the reference's predicted maximum; inf: a non-finite,
 * negative or zero partial maximum, or one that underflowed against the prediction). uf: (buffer, pattern) pairs not
 * compared because they underflowed as predicted. vsreg: NoScale against the regular kernels in NONE mode (largest
 * relative difference). Exit status 1 if any row fails.
 */

#define CL_SILENCE_DEPRECATION
#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "libhmsbeagle/ContractionSchedule.h"
#include "trees.h"

namespace {

namespace bc = beagle::contraction;

const int S = 4;
const float kSentinel = 1e30f;   // poison: finite, so a step that writes nothing (or reads poison) fails the checks
const double kUnderflow = 1e-30; // scaling none: a pattern whose largest float partial is not above this underflowed
const double kPresent = 1e-25;   // scaling none: ... which fails if the reference's unscaled maximum is above this

enum Scaling { NONE = 0, WRITE = 1, READ = 2 };

struct Config {
    int scaling, expand, partial;
};

int scalingOf(const std::string& name) { return name == "none" ? NONE : name == "read" ? READ : WRITE; }

struct Options {
    std::vector<std::string> shapes, scaling, traversals, schedules;
    std::vector<int> n, patterns, categories, expand, partial;
    std::vector<Config> configs; // --config, else every (scaling, expand, partial) of the three lists
    std::vector<std::map<std::string, std::vector<int> > > variantGroups; // --variants (default: the quick preset)
    bool baselines = true, noscale = false, checkOnly = false, compileAll = false;
    int reps = 10, minChain = 8;
    unsigned seed = 1234;
    std::string kernelDir = "libhmsbeagle/GPU/kernels";
} gOpt;

#define CL_CHECK(x)                                                                                                \
    do {                                                                                                           \
        cl_int e_ = (x);                                                                                           \
        if (e_ != CL_SUCCESS) {                                                                                    \
            fprintf(stderr, "OpenCL error %d at %s:%d: %s\n", e_, __FILE__, __LINE__, #x);                        \
            exit(1);                                                                                               \
        }                                                                                                          \
    } while (0)

std::string readFile(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        fprintf(stderr, "cannot read %s\n", path.c_str());
        exit(1);
    }
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// the KW_ macros of GPUImplDefs.h for FW_OPENCL, single precision, 4 states
const char* kPrefix =
    "#define REAL float\n#define STATE_COUNT 4\n#define FW_OPENCL\n"
    "#define KW_GLOBAL_KERNEL __kernel\n#define KW_DEVICE_FUNC\n#define KW_GLOBAL_VAR __global\n"
    "#define KW_LOCAL_VAR __local\n#define KW_LOCAL_MEM __local\n#define KW_LOCAL_FENCE barrier(CLK_LOCAL_MEM_FENCE)\n"
    "#define KW_LOCAL_ID_0 get_local_id(0)\n#define KW_LOCAL_SIZE_0 get_local_size(0)\n"
    "#define KW_LOCAL_ID_1 get_local_id(1)\n#define KW_LOCAL_SIZE_1 get_local_size(1)\n"
    "#define KW_GROUP_ID_0 get_group_id(0)\n#define KW_GROUP_ID_1 get_group_id(1)\n"
    "#define KW_NUM_GROUPS_0 get_num_groups(0)\n#define KW_RESTRICT restrict\n#define KW_NO_UNROLL\n";

struct Gpu {
    cl_device_id device;
    cl_context context;
    cl_command_queue queue;
    std::string name;
    cl_ulong maxAlloc = 0;

    void init() {
        cl_platform_id platform;
        CL_CHECK(clGetPlatformIDs(1, &platform, NULL));
        CL_CHECK(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, NULL));
        char buf[256];
        clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(buf), buf, NULL);
        name = buf;
        clGetDeviceInfo(device, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(maxAlloc), &maxAlloc, NULL);
        cl_int err;
        context = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
        CL_CHECK(err);
        queue = clCreateCommandQueue(context, device, 0, &err);
        CL_CHECK(err);
    }

    cl_program build(const std::string& source, const std::string& what) {
        const char* src = source.c_str();
        cl_int err;
        cl_program program = clCreateProgramWithSource(context, 1, &src, NULL, &err);
        CL_CHECK(err);
        if (clBuildProgram(program, 1, &device, "-cl-fast-relaxed-math", NULL, NULL) != CL_SUCCESS) {
            size_t size = 0;
            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, NULL, &size);
            std::vector<char> log(size + 1, 0);
            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, size, log.data(), NULL);
            fprintf(stderr, "build of %s failed:\n%s\n", what.c_str(), log.data());
            exit(1);
        }
        return program;
    }

    cl_kernel kernel(cl_program program, const std::string& name) {
        cl_int err;
        cl_kernel k = clCreateKernel(program, name.c_str(), &err);
        if (err != CL_SUCCESS) {
            fprintf(stderr, "no kernel %s (error %d)\n", name.c_str(), err);
            exit(1);
        }
        return k;
    }

    size_t maxGroup(cl_kernel k) const {
        size_t size = 0;
        CL_CHECK(clGetKernelWorkGroupInfo(k, device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(size), &size, NULL));
        return size;
    }

    cl_mem buffer(size_t bytes, const void* host = NULL) {
        cl_int err;
        cl_mem m = clCreateBuffer(context, CL_MEM_READ_WRITE | (host ? CL_MEM_COPY_HOST_PTR : 0),
                                  std::max(bytes, (size_t) 16), (void*) host, &err);
        CL_CHECK(err);
        return m;
    }
} gGpu;

// ------------------------------------------------------------------------------------------------ variants ----

struct Variant {
    int cats, tps, tpc, scaleIn, block, split, wshare;
};

const char* launchName(int split) { return split ? "split" : "one"; }

// the program of a (tps, tpc, cats, scaleIn): the regular and the NoScale kernels (the threads file included twice)
struct Program {
    cl_kernel steps[2], compress[2], nodes[2]; // [noscale]
    cl_kernel rescale;
    size_t maxGroup;
};

std::string variantDefines(int tps, int tpc, int cats, int scaleIn, int noscale, const std::string& suffix,
                           int wshare) {
    char buf[256];
    snprintf(buf, sizeof(buf),
             "\n#define CT_TPS %d\n#define CT_TPC %d\n#define CT_CATS %d\n#define CT_SCALE_IN %d\n#define CT_NOSCALE %d\n"
             "#define CT_WSHARE %d\n#define CT_SUFFIX %s\n",
             tps, tpc, cats, scaleIn, noscale, wshare, suffix.c_str());
    return buf;
}

std::string gOldSource, gThreadsSource;
std::map<std::vector<int>, Program> gPrograms;
cl_kernel gOldKernel;

Program& program(const Variant& v) {
    const std::vector<int> key = {v.tps, v.tpc, v.cats, v.scaleIn, v.wshare};
    auto found = gPrograms.find(key);
    if (found != gPrograms.end())
        return found->second;
    const std::string source = std::string(kPrefix) + gOldSource +
                               variantDefines(v.tps, v.tpc, v.cats, v.scaleIn, 0, "_v", v.wshare) + gThreadsSource +
                               variantDefines(v.tps, v.tpc, v.cats, v.scaleIn, 1, "_v", v.wshare) + gThreadsSource;
    char what[80];
    snprintf(what, sizeof(what), "tps %d tpc %d cats %d scale_in %d wshare %d", v.tps, v.tpc, v.cats, v.scaleIn, v.wshare);
    cl_program prog = gGpu.build(source, what);
    Program p;
    const char* ns[2] = {"", "NoScale"};
    p.maxGroup = 1 << 20;
    for (int x = 0; x < 2; x++) {
        p.steps[x] = gGpu.kernel(prog, std::string("kernelContractSteps") + ns[x] + "_v");
        p.compress[x] = gGpu.kernel(prog, std::string("kernelContractCompress") + ns[x] + "_v");
        p.nodes[x] = gGpu.kernel(prog, std::string("kernelContractNodes") + ns[x] + "_v");
        for (cl_kernel k : {p.steps[x], p.compress[x], p.nodes[x]})
            p.maxGroup = std::min(p.maxGroup, gGpu.maxGroup(k));
    }
    p.rescale = gGpu.kernel(prog, "kernelContractRescale");
    p.maxGroup = std::min(p.maxGroup, gGpu.maxGroup(p.rescale));
    return gPrograms[key] = p;
}

typedef std::map<std::string, std::vector<int> > VariantKeys; // cats, tps, tpc, scale (1 in, 0 sep), block, launch, wshare

VariantKeys preset(const std::string& name) {
    if (name == "all")
        return {{"cats", {0, 1, 2}}, {"tps", {1, 2, 4}}, {"tpc", {1, 4, 16}}, {"scale", {1, 0}},
                {"block", {64, 128, 256}}, {"launch", {0, 1}}, {"wshare", {0}}};
    if (name == "quick")
        return {{"cats", {0, 1, 2}}, {"tps", {1, 4}}, {"tpc", {1, 16}}, {"scale", {1, 0}}, {"block", {128}},
                {"launch", {0}}, {"wshare", {0}}};
    if (name == "none")
        return VariantKeys();
    fprintf(stderr, "unknown variant preset %s (quick, all, none)\n", name.c_str());
    exit(2);
}

// groups separated by '|', each the product of its keys' lists (a key overrides the quick preset's list, or the list
// of a preset named earlier in the group); the variants are the union of the groups
void parseVariants(const std::string& spec) {
    gOpt.variantGroups.clear();
    std::string s = spec;
    for (char& c : s)
        if (c == ';')
            c = ' ';
    std::stringstream groups(s);
    std::string group;
    while (std::getline(groups, group, '|')) {
        VariantKeys keys = preset("quick");
        std::stringstream ss(group);
        std::string token;
        while (ss >> token) {
            const size_t eq = token.find('=');
            if (eq == std::string::npos) {
                keys = preset(token);
                continue;
            }
            const std::string key = token.substr(0, eq);
            if (key != "cats" && key != "tps" && key != "tpc" && key != "scale" && key != "block" && key != "launch" &&
                key != "wshare") {
                fprintf(stderr, "unknown variant key %s\n", key.c_str());
                exit(2);
            }
            std::vector<int> values;
            std::stringstream vs(token.substr(eq + 1));
            std::string item;
            while (std::getline(vs, item, ',')) {
                if (key == "scale")
                    values.push_back(item == "in" ? 1 : item == "sep" ? 0 : -1);
                else if (key == "launch")
                    values.push_back(item == "one" ? 0 : item == "split" ? 1 : -1);
                else
                    values.push_back(atoi(item.c_str()));
                if (values.back() < 0) {
                    fprintf(stderr, "bad value %s for %s\n", item.c_str(), key.c_str());
                    exit(2);
                }
            }
            keys[key] = values;
        }
        gOpt.variantGroups.push_back(keys);
    }
}

std::vector<Variant> variants() {
    std::vector<Variant> list;
    for (VariantKeys& k : gOpt.variantGroups) {
        if (k.size() != 7) // "none"
            continue;
        for (int cats : k["cats"])
            for (int scaleIn : k["scale"])
                for (int tps : k["tps"])
                    for (int tpc : k["tpc"])
                        for (int block : k["block"])
                            for (int split : k["launch"])
                              for (int wshare : k["wshare"]) {
                                if ((scaleIn && cats == 1) || (wshare && tpc == 1))
                                    continue;
                                if (wshare != 0 && wshare != 1) {
                                    fprintf(stderr, "invalid wshare %d\n", wshare);
                                    exit(2);
                                }
                                if ((tps != 1 && tps != 2 && tps != 4) || (tpc != 1 && tpc != 4 && tpc != 16) ||
                                    cats < 0 || cats > 2 || block < 16 || block > 256 || block % 16) {
                                    fprintf(stderr, "invalid variant cats %d tps %d tpc %d block %d\n", cats, tps,
                                            tpc, block);
                                    exit(2);
                                }
                                bool seen = false;
                                for (const Variant& v : list)
                                    seen = seen || (v.cats == cats && v.tps == tps && v.tpc == tpc &&
                                                    v.scaleIn == scaleIn && v.block == block && v.split == split &&
                                                    v.wshare == wshare);
                                if (!seen)
                                    list.push_back({cats, tps, tpc, scaleIn, block, split, wshare});
                            }
    }
    return list;
}

int compileAll() {
    std::string source = std::string(kPrefix) + gOldSource;
    int units = 0;
    for (int tps : {1, 2, 4})
        for (int tpc : {1, 4, 16})
            for (int cats : {0, 1, 2})
                for (int scaleIn : {0, 1})
                    for (int wshare : {0, 1}) {
                        if ((scaleIn && cats == 1) || (wshare && tpc == 1))
                            continue;
                        char suffix[64];
                        snprintf(suffix, sizeof(suffix), "_s%dc%dk%di%d%s", tps, tpc, cats, scaleIn, wshare ? "w" : "");
                        for (int noscale : {0, 1})
                            source += variantDefines(tps, tpc, cats, scaleIn, noscale, suffix, wshare) + gThreadsSource;
                        units++;
                    }
    const auto start = std::chrono::steady_clock::now();
    cl_program prog = gGpu.build(source, "every variant");
    cl_uint count = 0;
    CL_CHECK(clCreateKernelsInProgram(prog, 0, NULL, &count));
    printf("# compile-all: %d variants x (regular, NoScale) in one program: %u kernels, %.1f s\n", units, count,
           std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    // 2 old + 1 rescale + per variant 3 regular + 3 NoScale
    return count == (cl_uint) (3 + 6 * units) ? 0 : 1;
}

// -------------------------------------------------------------------------------------------------- plans ----

struct Problem {
    const Tree& t;
    int P, C;
    size_t partialsSize() const { return (size_t) C * P * S; }
    int partialsOffset(int buffer) const { return (int) ((buffer - t.n) * partialsSize()); }
    int matrixOffset(int index) const { return index * C * S * S; }
    int compositeOffset(int slot) const { return (int) ((size_t) slot * C * P * S * S); }
    int scaleOffset(int index) const { return index * P; }
};

// a phase's steps by kind, in the schedule's order [COMPRESS][NODE][HALF]
struct Phase {
    int first, nc, nn, nh;
    bool write; // a COMPRESS or NODE step writes its scale factors
};

struct Plan {
    std::vector<int> records; // 16 ints per step
    std::vector<Phase> phases;
    int compositeSlots = 0, compressCount = 0, halfCount = 0;
    std::vector<int> removed; // buffers that hold no partials after the call (removed, no expansion)
};

void encodeInput(const Problem& pr, const bc::Input& in, int* r) {
    if (in.edge.kind == bc::EDGE_IDENTITY) { // the node's own buffer as it is
        r[0] = pr.partialsOffset(in.buffer);
        r[1] = 0;
        r[2] = 0;
        r[3] = 2;
        return;
    }
    const bool tip = in.buffer < pr.t.n;
    r[0] = tip ? in.buffer * pr.P : pr.partialsOffset(in.buffer);
    r[1] = tip ? 1 : 0;
    const bool composite = in.edge.kind == bc::EDGE_COMPOSITE;
    r[2] = composite ? pr.compositeOffset(in.edge.index) : pr.matrixOffset(in.edge.index);
    r[3] = composite ? 1 : 0;
}

void encodeStep(const Problem& pr, const bc::Step& st, std::vector<int>& records) {
    int r[16] = {0};
    r[0] = st.kind;
    r[1] = st.kind == bc::STEP_COMPRESS ? pr.compositeOffset(st.dest) : pr.partialsOffset(st.dest);
    r[2] = st.scaleMode;
    r[3] = st.scaleMode != bc::SCALE_NONE ? pr.scaleOffset(st.scaleIndex) : 0;
    encodeInput(pr, st.child[0], r + 4);
    encodeInput(pr, st.child[1], r + 8);
    if (st.kind == bc::STEP_COMPRESS) {
        const bool composite = st.top.kind == bc::EDGE_COMPOSITE;
        r[12] = composite ? pr.compositeOffset(st.top.index) : pr.matrixOffset(st.top.index);
        r[13] = composite ? 1 : 0;
    }
    records.insert(records.end(), r, r + 16);
}

Plan planFromSchedule(const Problem& pr, const bc::Schedule& s, const std::vector<int>& ops, bool expand) {
    Plan plan;
    for (const auto& st : s.steps)
        encodeStep(pr, st, plan.records);
    for (int p = 0; p < s.phaseCount(); p++) {
        Phase ph{s.phaseStart[p], 0, 0, 0, false};
        int x = ph.first;
        const int end = s.phaseStart[p + 1];
        for (; x < end && s.steps[x].kind == bc::STEP_COMPRESS; x++)
            ph.nc++;
        for (; x < end && s.steps[x].kind == bc::STEP_NODE; x++)
            ph.nn++;
        for (; x < end && s.steps[x].kind == bc::STEP_HALF; x++)
            ph.nh++;
        if (x != end) {
            fprintf(stderr, "phase %d is not ordered [COMPRESS][NODE][HALF]\n", p);
            exit(1);
        }
        for (int y = ph.first; y < ph.first + ph.nc + ph.nn; y++)
            ph.write = ph.write || s.steps[y].scaleMode == bc::SCALE_WRITE;
        plan.phases.push_back(ph);
    }
    plan.compositeSlots = s.compositeSlots;
    plan.compressCount = s.compressCount;
    plan.halfCount = s.halfCount;
    if (!expand)
        for (int u : s.removed)
            plan.removed.push_back(ops[(size_t) u * BEAGLE_OP_COUNT]);
    return plan;
}

// the operations as given, one phase each
Plan planPerOp(const Problem& pr, const std::vector<int>& ops) {
    Plan plan;
    const int count = (int) ops.size() / BEAGLE_OP_COUNT;
    for (int u = 0; u < count; u++) {
        const int* op = &ops[(size_t) u * BEAGLE_OP_COUNT];
        bc::Step st;
        st.kind = bc::STEP_NODE;
        st.op = u;
        st.dest = op[0];
        st.scaleMode = op[1] >= 0 ? bc::SCALE_WRITE : op[2] >= 0 ? bc::SCALE_READ : bc::SCALE_NONE;
        st.scaleIndex = op[1] >= 0 ? op[1] : op[2];
        st.child[0] = {op[3], {bc::EDGE_MATRIX, op[4]}};
        st.child[1] = {op[5], {bc::EDGE_MATRIX, op[6]}};
        st.top = {bc::EDGE_MATRIX, -1};
        encodeStep(pr, st, plan.records);
        plan.phases.push_back({u, 0, 1, 0, st.scaleMode == bc::SCALE_WRITE});
    }
    return plan;
}

// ---------------------------------------------------------------------------------------------- reference ----

// double precision, every internal node scaled by its maximum per pattern (normalized partials, factors, log L)
struct Reference {
    std::vector<std::vector<double> > partials; // [internal node][C][P][S]
    std::vector<float> factors;                 // [internal node][P]: the maxima, to seed path runs
    std::vector<double> logMax;   // [internal node][P]: log of the unscaled maximum (the sum of the log maxima over
                                  // the node's internal subtree), what scaling none computes (underflow, magnitude)
    std::vector<double> siteLogL; // [P]: the per-pattern log likelihood
};

Reference reference(const Problem& pr, const Model& m, const std::vector<std::vector<int> >& tips,
                    const std::vector<int>& order) {
    const Tree& t = pr.t;
    Reference ref;
    ref.partials.assign(t.n - 1, std::vector<double>(pr.partialsSize()));
    ref.factors.assign((size_t) (t.n - 1) * pr.P, 1.0f);
    ref.logMax.assign((size_t) (t.n - 1) * pr.P, 0.0);
    ref.siteLogL.assign(pr.P, 0.0);
    std::vector<double> logScale(pr.P, 0.0);
    std::vector<std::vector<double> > mats(2 * t.n - 1);
    for (int v = 0; v < 2 * t.n - 1; v++)
        if (v != t.root)
            m.matrices(t.length[v], mats[v]); // [c][i][j]
    for (int v : order) {
        std::vector<double>& out = ref.partials[v - t.n];
        for (int k = 0; k < pr.P; k++) {
            double max = 0;
            for (int c = 0; c < pr.C; c++) {
                for (int i = 0; i < S; i++) {
                    double prod = 1;
                    for (int child : {t.left[v], t.right[v]}) {
                        const double* M = &mats[child][(size_t) c * S * S + i * S];
                        double sum = 0;
                        if (child < t.n) {
                            const int s = tips[child][k];
                            sum = s < S ? M[s] : 1.0;
                        } else {
                            const double* L = &ref.partials[child - t.n][((size_t) c * pr.P + k) * S];
                            for (int j = 0; j < S; j++)
                                sum += M[j] * L[j];
                        }
                        prod *= sum;
                    }
                    out[((size_t) c * pr.P + k) * S + i] = prod;
                    max = std::max(max, prod);
                }
            }
            for (int c = 0; c < pr.C; c++)
                for (int i = 0; i < S; i++)
                    out[((size_t) c * pr.P + k) * S + i] /= max;
            logScale[k] += log(max);
            ref.factors[(size_t) (v - t.n) * pr.P + k] = (float) max;
            double& logMax = ref.logMax[(size_t) (v - t.n) * pr.P + k];
            logMax = log(max);
            for (int child : {t.left[v], t.right[v]})
                if (child >= t.n)
                    logMax += ref.logMax[(size_t) (child - t.n) * pr.P + k];
        }
    }
    const std::vector<double>& root = ref.partials[t.root - t.n];
    for (int k = 0; k < pr.P; k++) {
        double site = 0;
        for (int c = 0; c < pr.C; c++)
            for (int i = 0; i < S; i++)
                site += m.weights[c] * m.freqs[i] * root[((size_t) c * pr.P + k) * S + i];
        ref.siteLogL[k] = log(site) + logScale[k];
    }
    return ref;
}

// --------------------------------------------------------------------------------------------- device runs ----

struct Device {
    cl_mem partials = 0, states = 0, matrices = 0, composites = 0, scale = 0, records = 0;
    size_t compositeBytes = 0, recordBytes = 0;
};

// a traversal: the operations' nodes, and for the path the state it starts from
struct Traversal {
    std::string name;
    std::vector<int> nodes;
    bool path = false;
    std::vector<int> siblings;      // path: internal clean children of path nodes
    std::vector<float> siblingData; // their reference partials
    std::vector<double> logMax;     // path: Reference::logMax from the normalized siblings, the path nodes at or below
};

// clEnqueueFillBuffer writes garbage on Apple's OpenCL (M1 Ultra, macOS 26), whatever the pattern: a kernel fills
cl_kernel gFillKernel;
const char* kFillSource =
    "__kernel void harnessFill(__global float* p, float value, ulong offset, ulong count) {\n"
    "    const ulong i = get_global_id(0);\n"
    "    if (i < count) p[offset + i] = value;\n"
    "}\n";

void fill(cl_mem buffer, float value, size_t offset, size_t count) {
    if (!count)
        return;
    const cl_ulong off = offset, cnt = count;
    CL_CHECK(clSetKernelArg(gFillKernel, 0, sizeof(cl_mem), &buffer));
    CL_CHECK(clSetKernelArg(gFillKernel, 1, sizeof(float), &value));
    CL_CHECK(clSetKernelArg(gFillKernel, 2, sizeof(cl_ulong), &off));
    CL_CHECK(clSetKernelArg(gFillKernel, 3, sizeof(cl_ulong), &cnt));
    const size_t local = 256, global = (count + local - 1) / local * local;
    CL_CHECK(clEnqueueNDRangeKernel(gGpu.queue, gFillKernel, 1, NULL, &global, &local, 0, NULL, NULL));
}

void uploadSiblings(Device& d, const Problem& pr, const Traversal& tr) {
    for (size_t x = 0; x < tr.siblings.size(); x++)
        CL_CHECK(clEnqueueWriteBuffer(gGpu.queue, d.partials, CL_FALSE,
                                      (size_t) (tr.siblings[x] - pr.t.n) * pr.partialsSize() * sizeof(float),
                                      pr.partialsSize() * sizeof(float), &tr.siblingData[x * pr.partialsSize()], 0,
                                      NULL, NULL));
}

// the state before a call whose first scaling is first: every partial and composite poisoned, and the scale factors
// the call writes; the path starts from the reference state (its clean siblings' partials, every other node's factors)
void prepare(Device& d, const Problem& pr, const Traversal& tr, const Reference& ref, int first) {
    const int n = pr.t.n;
    const float scaleValue = first == NONE ? 1.0f : kSentinel;
    fill(d.composites, kSentinel, 0, d.compositeBytes / sizeof(float));
    fill(d.partials, kSentinel, 0, (size_t) (n - 1) * pr.partialsSize());
    if (!tr.path) {
        fill(d.scale, scaleValue, 0, (size_t) (n - 1) * pr.P);
        return;
    }
    std::vector<float> scale = ref.factors;
    for (int v : tr.nodes)
        std::fill(scale.begin() + (size_t) (v - n) * pr.P, scale.begin() + (size_t) (v - n + 1) * pr.P, scaleValue);
    CL_CHECK(clEnqueueWriteBuffer(gGpu.queue, d.scale, CL_FALSE, 0, scale.size() * sizeof(float), scale.data(), 0, NULL,
                                  NULL));
    uploadSiblings(d, pr, tr);
    CL_CHECK(clFinish(gGpu.queue)); // the uploads read host memory
}

// between the write call and the read call: the partials and composites poisoned again, the factors kept
void poisonWritten(Device& d, const Problem& pr, const Traversal& tr) {
    fill(d.composites, kSentinel, 0, d.compositeBytes / sizeof(float));
    fill(d.partials, kSentinel, 0, (size_t) (pr.t.n - 1) * pr.partialsSize());
    if (tr.path)
        uploadSiblings(d, pr, tr);
}

void uploadRecords(Device& d, const Plan& plan) {
    const size_t needRecords = plan.records.size() * sizeof(int);
    if (needRecords > d.recordBytes) {
        if (d.recordBytes)
            clReleaseMemObject(d.records);
        d.records = gGpu.buffer(needRecords);
        d.recordBytes = needRecords;
    }
    CL_CHECK(clEnqueueWriteBuffer(gGpu.queue, d.records, CL_TRUE, 0, needRecords, plan.records.data(), 0, NULL, NULL));
}

// one kernel launch with its per-launch int arguments
struct Cmd {
    cl_kernel kernel;
    int argBase, argCount, args[4];
    cl_uint dims;
    size_t global[2], local[2];
};

void setStatic(cl_kernel k, Device& d, const Problem& pr, bool rescale, bool old) {
    if (rescale) {
        CL_CHECK(clSetKernelArg(k, 0, sizeof(cl_mem), &d.partials));
        CL_CHECK(clSetKernelArg(k, 1, sizeof(cl_mem), &d.composites));
        CL_CHECK(clSetKernelArg(k, 2, sizeof(cl_mem), &d.scale));
        CL_CHECK(clSetKernelArg(k, 3, sizeof(cl_mem), &d.records));
        CL_CHECK(clSetKernelArg(k, 6, sizeof(int), &pr.P));
        CL_CHECK(clSetKernelArg(k, 7, sizeof(int), &pr.C));
        return;
    }
    CL_CHECK(clSetKernelArg(k, 0, sizeof(cl_mem), &d.partials));
    CL_CHECK(clSetKernelArg(k, 1, sizeof(cl_mem), &d.states));
    CL_CHECK(clSetKernelArg(k, 2, sizeof(cl_mem), &d.matrices));
    CL_CHECK(clSetKernelArg(k, 3, sizeof(cl_mem), &d.composites));
    CL_CHECK(clSetKernelArg(k, 4, sizeof(cl_mem), &d.scale));
    CL_CHECK(clSetKernelArg(k, 5, sizeof(cl_mem), &d.records));
    CL_CHECK(clSetKernelArg(k, old ? 8 : 10, sizeof(int), &pr.P));
    CL_CHECK(clSetKernelArg(k, old ? 9 : 11, sizeof(int), &pr.C));
}

size_t ceilDiv(size_t a, size_t b) { return (a + b - 1) / b; }

// the old kernel: one launch per phase, blocks of CONTRACT_BLOCK_SIZE (64)
std::vector<Cmd> oldCommands(Device& d, const Problem& pr, const Plan& plan) {
    setStatic(gOldKernel, d, pr, false, true);
    std::vector<Cmd> cmds;
    for (const Phase& ph : plan.phases) {
        const int count = ph.nc + ph.nn + ph.nh;
        Cmd c{gOldKernel, 6, 2, {ph.first, count, 0, 0}, 1, {ceilDiv((size_t) count * pr.P, 64) * 64, 1}, {64, 1}};
        cmds.push_back(c);
    }
    return cmds;
}

// a new variant: per phase one launch (the segmented kernel only for a phase with both kinds, else the one kind's
// kernel) or a compress and a node launch, then the separate rescale of the phase's scale writes when the variant does
// not rescale in the kernel
std::vector<Cmd> variantCommands(Device& d, const Problem& pr, const Plan& plan, const Variant& v, bool noscale) {
    Program& prog = program(v);
    const int ns = noscale ? 1 : 0;
    for (cl_kernel k : {prog.steps[ns], prog.compress[ns], prog.nodes[ns]})
        setStatic(k, d, pr, false, false);
    setStatic(prog.rescale, d, pr, true, false);
    const size_t B = v.block;
    const bool rescale = !noscale && (v.scaleIn == 0 || v.cats == 1);
    // CT_CATS 2: groups of X x C, X = floor(B / C) rounded down to a multiple of max(TPS, TPC) (runTree skips smaller)
    const size_t T = std::max(v.tps, v.tpc);
    const size_t X = v.cats == 2 ? B / pr.C / T * T : B, ly = v.cats == 2 ? pr.C : 1;
    const cl_uint dims = v.cats ? 2 : 1;
    const size_t gy = v.cats ? pr.C : 1;
    std::vector<Cmd> cmds;
    for (const Phase& ph : plan.phases) {
        const int nnh = ph.nn + ph.nh;
        size_t cb, nb;
        if (v.cats == 2) {
            cb = ceilDiv((size_t) ph.nc * pr.P, X / v.tpc);
            nb = ceilDiv((size_t) nnh * pr.P, X / v.tps);
        } else {
            cb = ceilDiv((size_t) ph.nc * pr.P * v.tpc, B);
            nb = ceilDiv((size_t) nnh * pr.P * v.tps, B);
        }
        const int args[4] = {ph.first, ph.nc, nnh, (int) cb};
        if (!v.split) {
            cl_kernel k = !cb ? prog.nodes[ns] : !nb ? prog.compress[ns] : prog.steps[ns];
            cmds.push_back({k, 6, 4, {args[0], args[1], args[2], args[3]}, dims, {(cb + nb) * X, gy}, {X, ly}});
        } else {
            if (cb)
                cmds.push_back({prog.compress[ns], 6, 4, {args[0], args[1], args[2], args[3]}, dims, {cb * X, gy},
                                {X, ly}});
            if (nb)
                cmds.push_back({prog.nodes[ns], 6, 4, {args[0], args[1], args[2], args[3]}, dims, {nb * X, gy},
                                {X, ly}});
        }
        if (rescale && ph.write) {
            const int count = ph.nc + ph.nn;
            cmds.push_back({prog.rescale, 4, 2, {ph.first, count, 0, 0}, 1, {ceilDiv((size_t) count * pr.P, B) * B, 1},
                            {B, 1}});
        }
    }
    return cmds;
}

void enqueue(const std::vector<Cmd>& cmds) {
    for (const Cmd& c : cmds) {
        for (int a = 0; a < c.argCount; a++)
            CL_CHECK(clSetKernelArg(c.kernel, c.argBase + a, sizeof(int), &c.args[a]));
        CL_CHECK(clEnqueueNDRangeKernel(gGpu.queue, c.kernel, c.dims, NULL, c.global, c.local, 0, NULL, NULL));
    }
}

// the minimum wall time per call over reps calls after one warm-up (with no reps, the one call's time)
double timeCalls(const std::vector<Cmd>& cmds, int reps) {
    double best = 1e300, first = 0;
    for (int rep = 0; rep <= reps; rep++) {
        const auto start = std::chrono::steady_clock::now();
        enqueue(cmds);
        CL_CHECK(clFinish(gGpu.queue));
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        if (rep == 0)
            first = us;
        else
            best = std::min(best, us);
    }
    return reps > 0 ? best : first;
}

// ------------------------------------------------------------------------------------------------- checks ----

struct Check {
    bool pass = true, logLChecked = true;
    double dlogL = 0, worst = 0, vsTwin = -1;
    long uf = 0;
};

// the compared buffers' partials and the scale factors read back into host (partials laid out by buffer), checked
// against the reference; twin: the regular kernels' partials for a NoScale run. Scaling none: logMax is the reference's
// prediction of the unscaled maximum per (buffer, pattern); a pair at or below kUnderflow is skipped only if the
// prediction is at most kPresent (else it fails), and the GPU partials are divided by the predicted maximum, not their
// own, so that their magnitude is checked too; the log likelihood is compared over the root patterns not skipped
Check verify(Device& d, const Problem& pr, const Model& m, const Reference& ref, const std::vector<double>& logMax,
             const std::vector<int>& nodes, bool none, std::vector<float>& host, std::vector<float>& scale,
             const std::vector<float>* twin) {
    const Tree& t = pr.t;
    const size_t ps = pr.partialsSize();
    if (4 * nodes.size() > (size_t) t.n)
        CL_CHECK(clEnqueueReadBuffer(gGpu.queue, d.partials, CL_FALSE, 0, host.size() * sizeof(float), host.data(), 0,
                                     NULL, NULL));
    else
        for (int v : nodes)
            CL_CHECK(clEnqueueReadBuffer(gGpu.queue, d.partials, CL_FALSE, (size_t) (v - t.n) * ps * sizeof(float),
                                         ps * sizeof(float), &host[(size_t) (v - t.n) * ps], 0, NULL, NULL));
    CL_CHECK(clEnqueueReadBuffer(gGpu.queue, d.scale, CL_FALSE, 0, scale.size() * sizeof(float), scale.data(), 0, NULL,
                                 NULL));
    CL_CHECK(clFinish(gGpu.queue));
    Check c;
    std::vector<char> rootKept(pr.P, 1); // the root patterns of the log likelihood
    for (int v : nodes) {
        const float* g = &host[(size_t) (v - t.n) * ps];
        const std::vector<double>& r = ref.partials[v - t.n];
        for (int k = 0; k < pr.P; k++) {
            double mg = 0;
            bool bad = false;
            for (int l = 0; l < pr.C; l++)
                for (int i = 0; i < S; i++) {
                    const double x = g[((size_t) l * pr.P + k) * S + i];
                    if (!(x >= 0) || !std::isfinite(x))
                        bad = true;
                    else if (x > mg)
                        mg = x;
                }
            double norm = mg;
            if (none && !bad) {
                const double pred = logMax[(size_t) (v - t.n) * pr.P + k];
                if (mg <= kUnderflow && pred <= log(kPresent)) { // underflowed, as the reference predicts
                    c.uf++;
                    if (v == t.root)
                        rootKept[k] = 0;
                    continue;
                }
                bad = mg <= kUnderflow; // underflowed although the reference's maximum is above kPresent
                norm = exp(pred);
            }
            if (bad || mg == 0) {
                c.worst = INFINITY;
                continue;
            }
            for (int l = 0; l < pr.C; l++)
                for (int i = 0; i < S; i++) {
                    const size_t x = ((size_t) l * pr.P + k) * S + i;
                    const double diff = std::fabs(g[x] / norm - r[x]);
                    if (!(diff <= c.worst))
                        c.worst = std::isnan(diff) ? INFINITY : diff;
                }
        }
        if (twin) {
            const float* a = &(*twin)[(size_t) (v - t.n) * ps];
            for (size_t x = 0; x < ps; x++) {
                const double rel = std::fabs((double) a[x] - g[x]) / (std::max(std::fabs(a[x]), std::fabs(g[x])) + 1e-30);
                if (!(rel <= c.vsTwin))
                    c.vsTwin = std::isnan(rel) ? INFINITY : rel;
            }
        }
    }
    c.pass = c.worst < 1e-3;
    if (twin)
        c.pass = c.pass && c.vsTwin <= 1e-5;
    double logL = 0, refLogL = 0;
    int kept = 0;
    const float* root = &host[(size_t) (t.root - t.n) * ps];
    for (int k = 0; k < pr.P; k++) {
        if (!rootKept[k])
            continue;
        kept++;
        double site = 0;
        for (int l = 0; l < pr.C; l++)
            for (int i = 0; i < S; i++)
                site += m.weights[l] * m.freqs[i] * root[((size_t) l * pr.P + k) * S + i];
        double logScale = 0;
        for (int v = t.n; v < 2 * t.n - 1; v++)
            logScale += log((double) scale[(size_t) (v - t.n) * pr.P + k]);
        logL += log(site) + logScale;
        refLogL += ref.siteLogL[k];
    }
    if (!kept) {
        c.logLChecked = false;
        return c;
    }
    c.dlogL = logL - refLogL;
    c.pass = c.pass && std::isfinite(logL) && std::fabs(c.dlogL) <= 2e-5 * std::fabs(refLogL) + 1e-2;
    return c;
}

int gRows = 0, gFailures = 0;

// ---------------------------------------------------------------------------------------------------- runs ----

struct Context {
    const Problem& pr;
    const Model& m;
    const Reference& ref;
    Device& d;
    const Traversal& tr;
    std::string shape;
    int scaling, expand, partial;
    std::vector<float>& host;
    std::vector<float>& scale;
};

const char* scalingName(int s) { return s == NONE ? "none" : s == WRITE ? "write" : "read"; }

void ensureComposites(Device& d, const Plan& plan, const Problem& pr) {
    const size_t need = std::max((size_t) 1, (size_t) plan.compositeSlots) * pr.C * pr.P * S * S * sizeof(float);
    if (need > d.compositeBytes) {
        if (d.compositeBytes)
            clReleaseMemObject(d.composites);
        d.composites = gGpu.buffer(need);
        d.compositeBytes = need;
    }
}

// one row: pre (the write call before a read call, or null) then the timed main plan
void runRow(Context& x, const std::string& sched, const Plan* pre, const Plan& main, const char* kern,
            const Variant* v, bool noscale, const std::vector<float>* twin, std::vector<float>* keep) {
    Device& d = x.d;
    const Problem& pr = x.pr;
    ensureComposites(d, main, pr);
    if (pre)
        ensureComposites(d, *pre, pr);
    prepare(d, pr, x.tr, x.ref, pre ? WRITE : x.scaling);
    if (pre) {
        uploadRecords(d, *pre);
        const std::vector<Cmd> cmds = v ? variantCommands(d, pr, *pre, *v, noscale) : oldCommands(d, pr, *pre);
        enqueue(cmds);
        poisonWritten(d, pr, x.tr);
        CL_CHECK(clFinish(gGpu.queue));
    }
    uploadRecords(d, main);
    const std::vector<Cmd> cmds = v ? variantCommands(d, pr, main, *v, noscale) : oldCommands(d, pr, main);
    const double us = timeCalls(cmds, gOpt.checkOnly ? 0 : gOpt.reps);

    std::vector<int> nodes;
    for (int u : x.tr.nodes)
        if (std::find(main.removed.begin(), main.removed.end(), u) == main.removed.end())
            nodes.push_back(u);
    const Check c = verify(d, pr, x.m, x.ref, x.tr.path ? x.tr.logMax : x.ref.logMax, nodes, x.scaling == NONE,
                           x.host, x.scale, twin);
    if (keep)
        *keep = x.host;

    char cols[128], dl[32], vs[32];
    if (v)
        snprintf(cols, sizeof(cols), "%-4s %d %d %2d%s %-3s %3d %-5s", kern, v->cats, v->tps, v->tpc,
                 v->wshare ? "w" : "", noscale ? "-" : v->scaleIn ? "in" : "sep", v->block, launchName(v->split));
    else
        snprintf(cols, sizeof(cols), "%-4s - - %2s %-3s %3d %-5s", kern, "-", "-", 64, "-");
    if (c.logLChecked)
        snprintf(dl, sizeof(dl), "%.3e", c.dlogL);
    else
        snprintf(dl, sizeof(dl), "uf");
    if (c.vsTwin >= 0)
        snprintf(vs, sizeof(vs), "%.1e", c.vsTwin);
    else
        snprintf(vs, sizeof(vs), "-");
    printf("%-9s %5d %5d %d %-4s %5zu %-8s %d %d %-5s %s %5zu %5d %5d %5d %6zu %10.1f %s %10s %.2e %ld %s\n",
           x.shape.c_str(), pr.t.n, pr.P, pr.C, x.tr.name.c_str(), x.tr.nodes.size(), sched.c_str(), x.expand,
           x.partial, scalingName(x.scaling), cols, main.phases.size(), main.compressCount, main.halfCount,
           main.compositeSlots, cmds.size(), us, c.pass ? "PASS" : "FAIL", dl, c.worst, c.uf, vs);
    fflush(stdout);
    gRows++;
    if (!c.pass)
        gFailures++;
}

bool selected(const std::vector<std::string>& list, const std::string& name) {
    return std::find(list.begin(), list.end(), name) != list.end();
}

void runTree(const std::string& shape, int n, int P, int C) {
    Tree t = makeTree(shape, n);
    Model m(S, C);
    Problem pr{t, P, C};
    std::vector<std::vector<int> > tips(n, std::vector<int>(P));
    for (auto& tip : tips)
        for (int& s : tip)
            s = uniform() < 0.02 ? S : uniformInt(S);

    if ((double) (n - 1) * pr.partialsSize() >= 2147483647.0 ||
        (double) (n - 1) * pr.partialsSize() * sizeof(float) > (double) gGpu.maxAlloc) {
        printf("# skip %s n %d P %d C %d: partials exceed int offsets or the device's largest allocation\n",
               shape.c_str(), n, P, C);
        return;
    }

    std::vector<int> all;
    t.postOrder(t.root, all);
    std::vector<int> depth(2 * n - 1, 0);
    for (auto it = all.rbegin(); it != all.rend(); ++it) // parents before children
        for (int child : {t.left[*it], t.right[*it]})
            depth[child] = depth[*it] + 1;
    int deepest = 0;
    for (int v = 1; v < n; v++)
        if (depth[v] > depth[deepest])
            deepest = v;
    const Reference ref = reference(pr, m, tips, all);

    std::vector<int> states((size_t) n * P);
    for (int v = 0; v < n; v++)
        std::copy(tips[v].begin(), tips[v].end(), states.begin() + (size_t) v * P);
    std::vector<float> mats((size_t) (2 * n - 1) * C * S * S, 0.0f);
    std::vector<double> p;
    for (int v = 0; v < 2 * n - 1; v++) {
        if (v == t.root)
            continue;
        m.matrices(t.length[v], p); // [c][i][j]
        for (int c = 0; c < C; c++)
            for (int i = 0; i < S; i++)
                for (int j = 0; j < S; j++)
                    mats[(size_t) v * C * S * S + c * S * S + j * S + i] = (float) p[(size_t) c * S * S + i * S + j];
    }
    Device d;
    d.partials = gGpu.buffer((size_t) (n - 1) * pr.partialsSize() * sizeof(float));
    d.states = gGpu.buffer(states.size() * sizeof(int), states.data());
    d.matrices = gGpu.buffer(mats.size() * sizeof(float), mats.data());
    d.scale = gGpu.buffer((size_t) (n - 1) * P * sizeof(float));
    std::vector<float> host((size_t) (n - 1) * pr.partialsSize()), scale((size_t) (n - 1) * P), twin;

    std::vector<Traversal> travs;
    if (selected(gOpt.traversals, "full")) {
        Traversal tr;
        tr.name = "full";
        tr.nodes = all;
        travs.push_back(tr);
    }
    if (selected(gOpt.traversals, "path")) {
        Traversal tr;
        tr.name = "path";
        tr.nodes = pathToRoot(t, deepest);
        tr.path = true;
        std::vector<char> onPath(2 * n - 1, 0);
        for (int u : tr.nodes)
            onPath[u] = 1;
        for (int u : tr.nodes)
            for (int child : {t.left[u], t.right[u]})
                if (child >= n && !onPath[child]) {
                    tr.siblings.push_back(child);
                    const std::vector<double>& r = ref.partials[child - n];
                    tr.siblingData.insert(tr.siblingData.end(), r.begin(), r.end());
                }
        tr.logMax.assign((size_t) (n - 1) * P, 0.0);
        for (size_t x = 0; x < tr.nodes.size(); x++) // from the tip's parent up, so tr.nodes[x - 1] is a child
            for (int k = 0; k < P; k++)
                tr.logMax[(size_t) (tr.nodes[x] - n) * P + k] =
                    log((double) ref.factors[(size_t) (tr.nodes[x] - n) * P + k]) +
                    (x ? tr.logMax[(size_t) (tr.nodes[x - 1] - n) * P + k] : 0.0);
        travs.push_back(tr);
    }
    const std::vector<Variant> vars = variants();

    for (const Traversal& tr : travs)
        for (const Config& config : gOpt.configs) {
            const int scaling = config.scaling, expand = config.expand, partial = config.partial;
            const std::vector<int> ops = operationsFor(t, tr.nodes, scaling);
            const std::vector<int> writeOps = operationsFor(t, tr.nodes, WRITE);
            const int count = (int) tr.nodes.size();
            Context x{pr, m, ref, d, tr, shape, scaling, expand, partial, host, scale};
            for (const std::string& sched : {"perop", "levels", "contract"}) {
                if (!selected(gOpt.schedules, sched))
                    continue;
                if (sched == std::string("perop") && !gOpt.baselines)
                    continue;
                Plan main, pre;
                if (sched == std::string("perop")) {
                    main = planPerOp(pr, ops);
                    pre = planPerOp(pr, writeOps);
                } else {
                    const int chain = sched == std::string("levels") ? 0 : gOpt.minChain;
                    bc::Schedule s, sw;
                    if (!bc::buildSchedule(ops.data(), count, BEAGLE_OP_COUNT, chain, s, expand, partial) ||
                        !bc::buildSchedule(writeOps.data(), count, BEAGLE_OP_COUNT, chain, sw, expand,
                                           partial)) {
                        fprintf(stderr, "schedule rejected the operations\n");
                        exit(1);
                    }
                    main = planFromSchedule(pr, s, ops, expand);
                    pre = planFromSchedule(pr, sw, writeOps, expand);
                }
                const size_t slotsElements = (size_t) std::max(1, main.compositeSlots) * C * P * S * S;
                if ((double) slotsElements >= 2147483647.0 ||
                    (double) slotsElements * sizeof(float) > (double) gGpu.maxAlloc) {
                    printf("# skip %s n %d P %d %s %s: %d composite slots exceed int offsets or the device's "
                           "largest allocation\n", shape.c_str(), n, P, tr.name.c_str(), sched.c_str(),
                           main.compositeSlots);
                    continue;
                }
                const Plan* prePlan = scaling == READ ? &pre : NULL;
                if (gOpt.baselines)
                    runRow(x, sched, prePlan, main, "old", NULL, false, NULL, NULL);
                if (sched == std::string("perop"))
                    continue;
                std::vector<std::vector<int> > twinsDone;
                for (const Variant& v : vars) {
                    if (v.cats == 2 && (v.block < v.tpc * C || v.block < v.tps * C)) {
                        printf("# skip cats 2 tps %d tpc %d block %d: needs a block of at least %d with C %d\n",
                               v.tps, v.tpc, v.block, std::max(v.tps, v.tpc) * C, C);
                        continue;
                    }
                    if ((size_t) v.block > program(v).maxGroup) {
                        printf("# skip block %d: the kernels take at most %zu\n", v.block, program(v).maxGroup);
                        continue;
                    }
                    const std::vector<int> key = {v.cats, v.tps, v.tpc, v.block, v.split, v.wshare};
                    const bool twinRun = scaling == NONE && gOpt.noscale &&
                                      std::find(twinsDone.begin(), twinsDone.end(), key) == twinsDone.end();
                    runRow(x, sched, prePlan, main, "ct", &v, false, NULL, twinRun ? &twin : NULL);
                    if (twinRun) {
                        twinsDone.push_back(key);
                        runRow(x, sched, prePlan, main, "ctNS", &v, true, &twin, NULL);
                    }
                }
            }
        }

    clReleaseMemObject(d.partials);
    clReleaseMemObject(d.states);
    clReleaseMemObject(d.matrices);
    clReleaseMemObject(d.scale);
    if (d.compositeBytes)
        clReleaseMemObject(d.composites);
    if (d.recordBytes)
        clReleaseMemObject(d.records);
}

} // namespace

int main(int argc, char** argv) {
    parseVariants("quick");
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                fprintf(stderr, "%s needs a value\n", a.c_str());
                exit(2);
            }
            return argv[++i];
        };
        if (a == "--shape")
            gOpt.shapes.push_back(next());
        else if (a == "--n")
            gOpt.n.push_back(atoi(next().c_str()));
        else if (a == "--patterns")
            gOpt.patterns.push_back(atoi(next().c_str()));
        else if (a == "--categories")
            gOpt.categories.push_back(atoi(next().c_str()));
        else if (a == "--scaling") {
            gOpt.scaling.push_back(next());
            if (gOpt.scaling.back() != "none" && gOpt.scaling.back() != "read" && gOpt.scaling.back() != "write") {
                fprintf(stderr, "--scaling none|read|write\n");
                return 2;
            }
        } else if (a == "--config") {
            const std::string c = next();
            char name[16];
            int e, p;
            if (sscanf(c.c_str(), "%15[a-z]:%d:%d", name, &e, &p) != 3 ||
                !selected({"none", "read", "write"}, name)) {
                fprintf(stderr, "--config SCALING:EXPAND:PARTIAL, e.g. read:1:0\n");
                return 2;
            }
            gOpt.configs.push_back({scalingOf(name), e != 0, p != 0});
        } else if (a == "--expand")
            gOpt.expand.push_back(atoi(next().c_str()) != 0);
        else if (a == "--partial")
            gOpt.partial.push_back(atoi(next().c_str()) != 0);
        else if (a == "--traversal") {
            gOpt.traversals.push_back(next());
            if (gOpt.traversals.back() != "full" && gOpt.traversals.back() != "path") {
                fprintf(stderr, "--traversal full|path\n");
                return 2;
            }
        } else if (a == "--sched") {
            gOpt.schedules.push_back(next());
            if (!selected({"perop", "levels", "contract"}, gOpt.schedules.back())) {
                fprintf(stderr, "--sched perop|levels|contract\n");
                return 2;
            }
        } else if (a == "--variants")
            parseVariants(next());
        else if (a == "--noscale")
            gOpt.noscale = true;
        else if (a == "--baselines")
            gOpt.baselines = atoi(next().c_str()) != 0;
        else if (a == "--reps")
            gOpt.reps = atoi(next().c_str());
        else if (a == "--check-only")
            gOpt.checkOnly = true;
        else if (a == "--min-chain")
            gOpt.minChain = atoi(next().c_str());
        else if (a == "--seed")
            gOpt.seed = (unsigned) atoi(next().c_str());
        else if (a == "--kernel-dir")
            gOpt.kernelDir = next();
        else if (a == "--compile-all")
            gOpt.compileAll = true;
        else {
            fprintf(stderr, "unknown option %s\n", a.c_str());
            return 2;
        }
    }
    if (gOpt.shapes.empty())
        gOpt.shapes = {"balanced", "random", "serial", "pectinate"};
    if (gOpt.n.empty())
        gOpt.n = {100, 1000};
    if (gOpt.patterns.empty())
        gOpt.patterns = {100, 1000};
    if (gOpt.categories.empty())
        gOpt.categories = {4};
    if (gOpt.scaling.empty())
        gOpt.scaling = {"write"};
    if (gOpt.expand.empty())
        gOpt.expand = {0};
    if (gOpt.partial.empty())
        gOpt.partial = {0};
    if (gOpt.configs.empty())
        for (const std::string& sc : gOpt.scaling)
            for (int expand : gOpt.expand)
                for (int partial : gOpt.partial)
                    gOpt.configs.push_back({scalingOf(sc), expand, partial});
    if (gOpt.traversals.empty())
        gOpt.traversals = {"full", "path"};
    if (gOpt.schedules.empty())
        gOpt.schedules = {"perop", "levels", "contract"};

    gGpu.init();
    gOldSource = readFile(gOpt.kernelDir + "/kernelsContraction.cu");
    gThreadsSource = readFile(gOpt.kernelDir + "/kernelsContractionThreads.cu");
    if (gOpt.compileAll)
        return compileAll();
    gFillKernel = gGpu.kernel(gGpu.build(kFillSource, "harnessFill"), "harnessFill");
    gOldKernel = gGpu.kernel(gGpu.build(std::string(kPrefix) + gOldSource, "kernelsContraction.cu"),
                             "kernelContractPhase");
    gRng.seed(gOpt.seed);
    printf("# %s, OpenCL single precision, S %d; minimum wall time (us) per updatePartials call over %d calls after a "
           "warm-up%s; contraction minimum chain %d\n", gGpu.name.c_str(), S, gOpt.checkOnly ? 0 : gOpt.reps,
           gOpt.checkOnly ? " (check only: the one call's time)" : "", gOpt.minChain);
    printf("#%-8s %5s %5s %s %-4s %5s %-8s %s %s %-5s %-4s %s %s %2s %-3s %3s %-5s %5s %5s %5s %5s %6s %10s %s %10s %8s %s "
           "%s\n", "shape", "n", "P", "C", "trav", "ops", "sched", "exp", "part", "scal", "kern", "cats", "tps", "tpc",
           "sc", "blk", "launch", "phases", "compr", "halves", "slots", "launches", "us", "check", "dlogL", "worst",
           "uf", "vsreg");
    for (int C : gOpt.categories)
        for (int P : gOpt.patterns)
            for (int n : gOpt.n)
                for (const std::string& shape : gOpt.shapes)
                    runTree(shape, n, P, C);
    printf("# %s: %d rows, %d failures\n", gFailures ? "FAILED" : "PASSED", gRows, gFailures);
    return gFailures ? 1 : 0;
}
