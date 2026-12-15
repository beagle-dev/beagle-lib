"""kernelsFused.cu's kernels of the build's FUSED_ HSACOs against the standard kernels of the same HSACO, executed by tinygrad's
RDNA emulator (test/mockgpu/amd/emu.py at the pinned tree), no hardware: random forests of partials-partials,
states-partials and states-states operations, without scaling, reading factors and writing them (raw and log), each computed
by per-operation standard launches, by kernelUpPartialsFused and by kernelUpPartialsFusedLevels (the launches
BeagleGPUFusedImpl makes, or with the group sizes given), and their pre-order counterparts (no scaling) by per-operation
kernelPartials{Partials,States}Growing launches and by kernelPrePartialsFusedLevels; and random branches' derivatives, summed
over the patterns, by kernelPartials{Partials,States}EdgeFirstDerivatives and kernelMultipleNodeSite{,Squared}Reduction and by
kernelEdgeDerivativesFused. Every partial, every factor and every sum must be equal bit for bit.

  amd_fused_emu.py [--arch gfx1100|gfx1201] [--variants SP_4,SP_16,...] [--quick] [--reciprocal 0|1]

The emulator flushes subnormal numbers, which these inputs do not reach, and orders nothing between work-items but the
barriers: a missing fence that only a real cache shows is not found here. One line per case; exit 0 only if all are equal."""
import os, sys, mmap, ctypes, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tgpaths
tgpaths.setup()
import numpy as np
sys.path.insert(0, tgpaths.TINYGRAD_PATH)
import types
import amd_compile_helper as ach
from tinygrad.runtime.support.elf import elf_loader
from tinygrad.runtime.autogen import amdgpu_kd

ap = argparse.ArgumentParser()
ap.add_argument("--arch", default="gfx1100")
ap.add_argument("--variants", default="SP_4,DP_4,SP_16,DP_16,SP_32,SP_48,SP_64,DP_64,SP_128")
ap.add_argument("--quick", action="store_true")
ap.add_argument("--reciprocal", type=int, default=1)
ap.add_argument("--dir", default=str(tgpaths.GPU_DIR / "kernels/tinygpu_hsaco"))
opt = ap.parse_args()
EMU_ARCH = {"gfx1100": "rdna3", "gfx1201": "rdna4"}[opt.arch]

# the emulator, with local memory as 4 GiB of its own: it reads the addresses inactive lanes hold too, and a small buffer faults
_lds = mmap.mmap(-1, 1 << 32)
src = open(os.path.join(tgpaths.TINYGRAD_PATH, "test/mockgpu/amd/emu.py")).read()
old = "lds_buf = Buffer('CPU', max(lds_size // 4, 1), dtypes.uint32).ensure_allocated()"
assert src.count(old) == 1
emu = types.ModuleType("test.mockgpu.amd.emu")
emu.__package__ = "test.mockgpu.amd"
emu.__file__ = "emu.py"
sys.modules["test.mockgpu.amd.emu"] = emu
exec(compile(src.replace(old, f"lds_buf = Buffer('CPU', 1 << 30, dtypes.uint32, options=BufferSpec(external_ptr="
                              f"{ctypes.addressof(ctypes.c_char.from_buffer(_lds))})).ensure_allocated()"), "emu.py", "exec"), emu.__dict__)

class Mem:   # a mapping of its own, whose address the emulator reaches
    def __init__(self, nbytes):
        self.m = mmap.mmap(-1, max(nbytes, 4096))
        self.va = ctypes.addressof(ctypes.c_char.from_buffer(self.m))
    def array(self, dtype, n): return np.frombuffer(self.m, dtype=dtype, count=n)

class Program:
    def __init__(self, path):
        hsaco = open(path, "rb").read()
        image, _, relocs = elf_loader(hsaco)
        for off, sym, typ, add in relocs:
            assert typ == 5, typ
            image[off:off + 8] = int(sym - off + add).to_bytes(8, "little", signed=True)
        self.mem = Mem(len(image))
        self.mem.m[:len(image)] = bytes(image)
        _, kernels = ach.parse_kernels(hsaco)
        self.kernels = {}
        for name, (kd_off, _) in kernels.items():
            d = bytes(image[kd_off:kd_off + 64])
            group, private, kernarg = (int.from_bytes(d[o:o + 4], "little") for o in (0, 4, 8))
            entry = int.from_bytes(d[16:24], "little", signed=True)
            rsrc2 = int.from_bytes(d[52:56], "little")
            self.kernels[name] = (kd_off + entry, group, private, kernarg, rsrc2)
        self.size = len(image)
    def run(self, name, ptrs, ints, grid, block):
        off, group, private, kernarg, rsrc2 = self.kernels[name]
        args = Mem(max(kernarg, 4096))
        b = bytearray(max(kernarg, 8 * len(ptrs) + 4 * len(ints) + 32))
        for i, p in enumerate(ptrs): b[8 * i:8 * i + 8] = int(p).to_bytes(8, "little")
        for i, v in enumerate(ints): b[8 * len(ptrs) + 4 * i:8 * len(ptrs) + 4 * i + 4] = int(v).to_bytes(4, "little", signed=True)
        hidden = (8 * len(ptrs) + 4 * len(ints) + 7) // 8 * 8
        if kernarg > hidden:
            for i in range(3):
                b[hidden + 4 * i:hidden + 4 * i + 4] = int(grid[i]).to_bytes(4, "little")
                b[hidden + 12 + 2 * i:hidden + 14 + 2 * i] = int(block[i]).to_bytes(2, "little")
        args.m[:len(b)] = bytes(b)
        rsrc2 |= ((group + 511) // 512 & 0x1ff) << 15
        assert emu.run_asm(self.mem.va + off, self.size - off, *grid, *block, args.va, rsrc2, private, EMU_ARCH) == 0

def forest(rng, tips, inner):
    """inner operations over tips buffers: (parent, child 1, child 2), children before parents, bushy"""
    roots, ops = list(range(tips)), []
    for k in range(inner):
        a = roots.pop(rng.integers(len(roots))); b = roots.pop(rng.integers(len(roots)))
        ops.append((tips + k, a, b)); roots.append(tips + k)
    return ops

def levels(ops, tips):
    height = {t: 0 for t in range(tips)}
    for p, a, b in ops: height[p] = 1 + max(height[a], height[b])
    order = sorted(ops, key=lambda o: height[o[0]])
    starts = [0] + [i for i in range(1, len(order)) if height[order[i][0]] != height[order[i - 1][0]]] + [len(order)]
    return order, starts

# The fused kernels and the edge derivatives get the partials' slots as of a pool in which the buffers start past 2^32 elements: a
# multiple of the stride (size) is added to each, and the pool's origin is that much lower. A step that keeps 32 bits reaches the
# wrong address.
def first(size): return (1 << 32) // size + 1
def far(origin, size, realBytes): return (origin - first(size) * size * realBytes) % (1 << 64)

failures = 0
def case(prog, prec, S, C, P, mode, log, seed, tips=7, group=None, perGroup=None):
    global failures
    rng = np.random.default_rng(seed)
    dt = np.float32 if prec == "SP" else np.float64
    ops = forest(rng, tips, tips - 1)
    nbuf = tips + len(ops)
    size = P * S * C
    nstates = [t for t in range(tips) if rng.random() < 0.6]
    def mem(a):
        m = Mem(a.nbytes); m.array(a.dtype, a.size)[:] = a; return m
    tipPartials = np.zeros((nbuf, size), dt)
    tipPartials[:tips] = rng.random((tips, size)) * 10.0 ** rng.integers(-6, 3, (tips, size)).astype(dt)
    if S > 16: tipPartials.reshape(nbuf, C, P, S)[:, :, :, S - 3:] = 0          # padding states, as 61 of 64
    matrices = rng.random((2 * len(ops), C * S * S)).astype(dt)
    if S > 16:
        m = matrices.reshape(2 * len(ops), C, S, S); m[:, :, S - 3:, :] = 0; m[:, :, :, S - 3:] = 0
    states = rng.integers(0, S + 1, (tips, P)).astype(np.int32)   # S: missing
    scale = (rng.random((len(ops), P)) * 10.0 ** rng.integers(-3, 3, (len(ops), P))).astype(dt)
    mMat, mStates = mem(matrices.reshape(-1)), mem(states.reshape(-1))
    def fresh(): return mem(tipPartials.reshape(-1)), mem(scale.reshape(-1))
    e = dt().nbytes
    pbs, mbs = {4: 16, 128: 4, 192: 2, 256: 2}.get(S, 8), 8   # GPUImplDefs.h: PATTERN_BLOCK_SIZE, MATRIX_BLOCK_SIZE
    gridPeel = ((P + pbs * 4 - 1) // (pbs * 4), C, 1) if S == 4 else ((P + pbs - 1) // pbs, C, 1)
    blockPeel = (16, pbs, 1) if S == 4 else (S, pbs, 1)

    # the standard kernels, one launch per operation
    mP, mS = fresh()
    pv = lambda b: mP.va + b * size * e
    mv = lambda i: mMat.va + i * C * S * S * e
    stv = lambda b: mStates.va + b * P * 4
    sv = lambda k: mS.va + k * P * e
    def kinds(a, b): return (a in nstates), (b in nstates)
    for k, (p, a, b) in enumerate(ops):
        sa, sb = kinds(a, b); m1, m2 = 2 * k, 2 * k + 1
        if sb and not sa: a, b, m1, m2, sa, sb = b, a, m2, m1, sb, sa
        name, x = (("StatesStates", (stv(a), stv(b))) if sa and sb else ("StatesPartials", (stv(a), pv(b))) if sa else ("PartialsPartials", (pv(a), pv(b))))
        ptrs = [*x, pv(p), mv(m1), mv(m2)]
        if mode == 1: prog.run(f"kernel{name}FixedScale", ptrs + [sv(k)], [P], gridPeel, blockPeel)
        else: prog.run(f"kernel{name}NoScale", ptrs, [P], gridPeel, blockPeel)
        if mode == 2:
            prog.run("kernelPartialsDynamicScaling" + ("ScalersLog" if log else ""), [pv(p), sv(k)], [C],
                     (P // 4, 1, 1) if S == 4 else (P, 1, 1), (16, mbs, 1) if S == 4 else (S, mbs, 1))
    ref = mP.array(dt, nbuf * size).copy(), mS.array(dt, len(ops) * P).copy()

    F = first(size)
    def record(k):
        p, a, b = ops[k]; sa, sb = kinds(a, b); m1, m2 = 2 * k, 2 * k + 1
        if sb and not sa: a, b, m1, m2, sa, sb = b, a, m2, m1, sb, sa
        kind = 3 if sa and sb else 2 if sa else 1
        return [kind | (mode << 2), 0, a if sa else F + a, b if sb else F + b, F + p, m1 * C * S * S, m2 * C * S * S, k * P]
    def compare(label):
        global failures
        got = mP2.array(dt, nbuf * size), mS2.array(dt, len(ops) * P)
        u = np.uint32 if prec == "SP" else np.uint64
        bad = sum(int((x.view(u) != y.view(u)).sum()) for x, y in zip(ref, got))
        finite = bool(np.isfinite(ref[0]).all() and (np.abs(ref[0][tips * size:]) > 0).any())
        if bad or not finite: failures += 1
        print(f"{'ok  ' if not bad and finite else 'FAIL'} {opt.arch} {prec}_{S} C {C} P {P} mode {mode}{' log' if log else ''} seed {seed} {label}"
              + (f": {bad} values differ" if bad else "") + ("" if finite else ": not a usable reference"), flush=True)

    flags = 2 if log else 0
    mP2, mS2 = fresh()
    table = mem(np.array([record(k) for k in range(len(ops))], np.uint32).reshape(-1))
    if S == 4:
        rows = 16 // C
        grid, block, layout = ((P + 4 * rows - 1) // (4 * rows), 1, 1), (16, rows, C), rows
    else:
        gy = 1 if mode == 2 else C
        grid, block, layout = ((P + pbs - 1) // pbs, gy, 1), (S, pbs, 1), gy
    prog.run("kernelUpPartialsFused", [far(mP2.va, size, e), mStates.va, mMat.va, mS2.va, table.va], [len(ops), P, C, layout, 0, flags, size, P], grid, block)
    compare("fused")

    order, starts = levels(ops, tips)
    index = {o: k for k, o in enumerate(ops)}
    head = (len(starts) + 7) // 8
    words = np.zeros((head + len(ops)) * 8, np.uint32)
    words[:len(starts)] = starts
    for i, o in enumerate(order): words[(head + i) * 8:(head + i + 1) * 8] = record(index[o])
    table2 = mem(words)
    tiles = 1 if S == 4 else S // 4
    for g, pg in ([(group, perGroup)] if group else [(64 if S == 4 else max(1, 64 // tiles) * tiles, 3), (32 if S == 4 else tiles, 1)]):
        mP2, mS2 = fresh()
        fl = flags | (4 if mode == 2 else 0) | (8 if opt.reciprocal else 0)
        prog.run("kernelUpPartialsFusedLevels", [far(mP2.va, size, e), mStates.va, mMat.va, mS2.va, table2.va],
                 [head, len(starts) - 1, P, C, pg, g, fl, size, P], ((P + pg - 1) // pg, 1, 1), (g, 1, 1))
        compare(f"levels (group {g}, {pg} patterns per group, {len(starts) - 1} levels)")

def pre_case(prog, prec, S, C, P, seed, reads, tips=7):   # reads: most operations read scale factors (their parents')
    global failures
    rng = np.random.default_rng(seed)
    dt = np.float32 if prec == "SP" else np.float64
    e = dt().nbytes
    post = forest(rng, tips, tips - 1)
    nodes = tips + len(post)
    nstates = [t for t in range(tips) if rng.random() < 0.6]
    children = {p: (a, b) for p, a, b in post}
    root, ops = post[-1][0], []          # (self, parent, sibling), parents before children
    open_ = [root]
    while open_:
        p = open_.pop(rng.integers(len(open_)))
        if p in children:
            a, b = children[p]
            ops += [(a, p, b), (b, p, a)]
            open_ += [a, b]
    size = P * S * C                     # buffers: nodes of post-order partials, then nodes of pre-order ones
    def mem(x):
        m = Mem(x.nbytes); m.array(x.dtype, x.size)[:] = x; return m
    partials = np.zeros((2 * nodes, size), dt)
    partials[:nodes] = rng.random((nodes, size)) * 10.0 ** rng.integers(-4, 2, (nodes, size)).astype(dt)
    partials[nodes + root] = rng.random(size)
    matrices = rng.random((nodes, C, S, S)).astype(dt)
    if S > 16:
        partials.reshape(2 * nodes, C, P, S)[:, :, :, S - 3:] = 0
        matrices[:, :, S - 3:, :] = 0; matrices[:, :, :, S - 3:] = 0
    transposed = matrices.transpose(0, 1, 3, 2).copy()
    both = np.concatenate([matrices.reshape(nodes, -1), transposed.reshape(nodes, -1)]).reshape(-1)   # matrix v, then its transpose
    states = rng.integers(0, S + 1, (tips, P)).astype(np.int32)
    mMat, mStates = mem(both), mem(states.reshape(-1))
    mScale = mem((rng.random((nodes, P)) + 0.01).astype(dt).reshape(-1))
    fixed = {v: int(reads and rng.random() < 0.7) for v, _, _ in ops}
    sv = lambda p: mScale.va + p * P * e
    own = (lambda v: v) if S == 4 else (lambda v: nodes + v)   # above 4 states the kernels read the transpose
    pbs = {4: 16, 128: 4, 192: 2, 256: 2}.get(S, 8)
    gridPeel = ((P + pbs * 4 - 1) // (pbs * 4), C, 1) if S == 4 else ((P + pbs - 1) // pbs, C, 1)
    blockPeel = (16, pbs, 1) if S == 4 else (S, pbs, 1)
    m1 = mem(partials.reshape(-1))
    pv = lambda b: m1.va + b * size * e
    mv = lambda v: mMat.va + v * C * S * S * e
    for v, p, sib in ops:
        if sib in nstates: prog.run("kernelPartialsStatesGrowing", [pv(nodes + p), mStates.va + sib * P * 4, pv(nodes + v), mv(own(v)), mv(sib), sv(p)], [P, fixed[v]], gridPeel, blockPeel)
        else: prog.run("kernelPartialsPartialsGrowing", [pv(nodes + p), pv(sib), pv(nodes + v), mv(own(v)), mv(sib), sv(p)], [P, fixed[v]], gridPeel, blockPeel)
    ref = m1.array(dt, 2 * nodes * size).copy()
    depth = {root: 0}
    for v, p, _ in ops: depth[v] = depth[p] + 1
    order = sorted(ops, key=lambda o: depth[o[0]])
    starts = [0] + [i for i in range(1, len(order)) if depth[order[i][0]] != depth[order[i - 1][0]]] + [len(order)]
    head = (len(starts) + 7) // 8
    words = np.zeros((head + len(ops)) * 8, np.uint32)
    words[:len(starts)] = starts
    F = first(size)
    for i, (v, p, sib) in enumerate(order):
        words[(head + i) * 8:(head + i + 1) * 8] = [(2 if sib in nstates else 1) | fixed[v] << 2, 0, F + nodes + p, sib if sib in nstates else F + sib,
                                                    F + nodes + v, own(v) * C * S * S, sib * C * S * S, p * P if fixed[v] else 0]
    table = mem(words)
    tiles = 1 if S == 4 else S // 4
    for g, pg in [(64 if S == 4 else max(1, 64 // tiles) * tiles, 3), (32 if S == 4 else tiles, 1)]:
        m2 = mem(partials.reshape(-1))
        prog.run("kernelPrePartialsFusedLevels", [far(m2.va, size, e), mStates.va, mMat.va, mScale.va, table.va], [head, len(starts) - 1, P, C, pg, g, size, P],
                 ((P + pg - 1) // pg, 1, 1), (g, 1, 1))
        u = np.uint32 if prec == "SP" else np.uint64
        bad = int((ref.view(u) != m2.array(dt, 2 * nodes * size).view(u)).sum())
        finite = bool(np.isfinite(ref).all() and all((ref.reshape(2 * nodes, size)[nodes + o[0]] != 0).any() for o in ops))
        if bad or not finite: failures += 1
        print(f"{'ok  ' if not bad and finite else 'FAIL'} {opt.arch} {prec}_{S} C {C} P {P} pre-order{' reading' if reads else ''} seed {seed} (group {g}, {pg} patterns per group, "
              f"{len(starts) - 1} levels)" + (f": {bad} values differ" if bad else "") + ("" if finite else ": not a usable reference"), flush=True)

def edge_case(prog, prec, S, C, P, seed, edges=6):
    global failures
    rng = np.random.default_rng(seed)
    dt = np.float32 if prec == "SP" else np.float64
    e = dt().nbytes
    size = P * S * C                     # buffers: the branches' post-order partials, then their pre-order ones
    def mem(x):
        m = Mem(x.nbytes); m.array(x.dtype, x.size)[:] = x; return m
    partials = (rng.random((2 * edges, size)) * 10.0 ** rng.integers(-4, 2, (2 * edges, size))).astype(dt)
    matrices = (rng.random((2, C, S, S)) - 0.5).astype(dt)
    if S > 16:
        partials.reshape(2 * edges, C, P, S)[:, :, :, S - 3:] = 0
        matrices[:, :, S - 3:, :] = 0; matrices[:, :, :, S - 3:] = 0
    states = rng.integers(0, S + 1, (edges, P)).astype(np.int32)
    if S > 16: states = np.where(states >= S - 3, S, states).astype(np.int32)
    isStates = [i < edges // 2 for i in range(edges)]   # the state tips first, as the standard path queues them
    which = rng.integers(0, 2, edges)
    queue = np.zeros((edges, 3), np.uint32)
    words = np.zeros((edges, 4), np.uint32)
    F = first(size)
    for i in range(edges):
        below = i if isStates[i] else F + i
        queue[i] = [below, F + edges + i, which[i] * C * S * S]
        words[i] = [2 if isStates[i] else 1, below, F + edges + i, which[i] * C * S * S]
    mP, mS, mM = mem(partials.reshape(-1)), mem(states.reshape(-1)), mem(matrices.reshape(-1))
    mW, mPW = mem((rng.random(C) + 0.1).astype(dt)), mem(rng.integers(1, 9, P).astype(dt))
    mQ, mT, mSites = mem(queue.reshape(-1)), mem(words.reshape(-1)), Mem(edges * P * e)
    mRef, mOut = Mem(2 * edges * e), Mem(2 * edges * e)
    pbs = {4: 16, 128: 4, 192: 2, 256: 2}.get(S, 8)
    blocks, block = ((P + pbs * 4 - 1) // (pbs * 4), (16, pbs, 1)) if S == 4 else ((P + pbs - 1) // pbs, (S, pbs, 1))
    n = edges // 2
    prog.run("kernelPartialsStatesEdgeFirstDerivatives", [mSites.va, mS.va, far(mP.va, size, e), mM.va, mQ.va, mW.va], [0, P, C, size, P], (blocks, n, 1), block)
    prog.run("kernelPartialsPartialsEdgeFirstDerivatives", [mSites.va, far(mP.va, size, e), mM.va, mQ.va, mW.va], [n, P, C, size], (blocks, edges - n, 1), block)
    prog.run("kernelMultipleNodeSiteReduction", [mRef.va, mSites.va, mPW.va], [0, P], (edges, 1, 1), (128, 1, 1))
    prog.run("kernelMultipleNodeSiteSquaredReduction", [mRef.va, mSites.va, mPW.va], [edges, P], (edges, 1, 1), (128, 1, 1))
    tiles = S // 4
    per = 128 if S == 4 else min(256 // tiles, P)                                    # BeagleGPUFusedImpl's patterns and branches per group
    together = 1 if S == 4 or per < P else 256 // tiles // per
    g = 128 if S == 4 else together * per * tiles
    prog.run("kernelEdgeDerivativesFused", [far(mP.va, size, e), mS.va, mM.va, mT.va, mW.va, mPW.va, mOut.va], [P, C, g, per, edges, edges, 3, size, P],
             ((edges + together - 1) // together, 1, 1), (g, 1, 1))
    u = np.uint32 if prec == "SP" else np.uint64
    ref, out = mRef.array(dt, 2 * edges).copy(), mOut.array(dt, 2 * edges).copy()
    bad = int((ref.view(u) != out.view(u)).sum())
    usable = bool(np.isfinite(ref).all() and (ref != 0).all())
    if bad or not usable: failures += 1
    print(f"{'ok  ' if not bad and usable else 'FAIL'} {opt.arch} {prec}_{S} C {C} P {P} edge derivatives seed {seed} (group {g}, {together} at once)"
          + (f": {bad} of {2 * edges} sums differ" if bad else "") + ("" if usable else ": not a usable reference"), flush=True)

for v in opt.variants.split(","):
    prec, S = v.split("_")[0], int(v.split("_")[1])
    prog = Program(f"{opt.dir}/FUSED_{v}_{opt.arch}.hsaco")
    P = 12 if S == 4 else 5
    for C in ((1,) if opt.quick else (1, 2)):
        for mode, log in ((0, 0), (1, 0), (2, 0), (2, 1)):
            case(prog, prec, S, C, P, mode, log, seed=100 * C + 10 * mode + log)
        for seed in (7, 8): pre_case(prog, prec, S, C, P, seed + C, seed == 8)
        edge_case(prog, prec, S, C, P, 20 + C)
    edge_case(prog, prec, S, 1, 4 if S == 4 else 1, 40, 8)   # a pattern: several branches per group
    if S <= 16: edge_case(prog, prec, S, 1, 140, 30, 4)   # more patterns than a block of the sums
print("amd_fused_emu:", "all equal" if not failures else f"{failures} FAILED")
sys.exit(1 if failures else 0)
