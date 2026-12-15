#!/bin/bash
# The TinyGPU fused implementation on the AMD card, offline (a BUILD_FUSED build with comgr; FAKE_AMD_CHIP=gfx1201 for the
# RDNA 4 card): the resource offers BEAGLE_FLAG_PARALLELOPS_FUSED when the build's HSACOs include the FUSED_ variants, and a
# fused instance loads its own. Every f1_runs.txt line marked fake or both, but the A-only and route ones, runs fusedbench with
# --k 1 --reps 1 on fake_amd_device.py's card through the crash guard, each dispatch checked against the build's HSACO of the
# run's variants (FAKE_AMD_HSACO), once per BEAGLE_FUSED_LEVELS 0 and 1: amd_fused_verdict (env.sh). The fake runs no kernel,
# so fusedbench's checks fail and its exit status means nothing here; amd_fused_emu.py executes the kernels. Also
# gpuspectraltest --dense --fused at 4 and 17 states: the pre-order calls of a fused instance are kernelPrePartialsFusedLevels
# launches and no kernelPartials{Partials,States}Growing ones, and its edge derivatives' sums kernelEdgeDerivativesFused ones.
# The runs go in parallel (env.sh pjob), then one PASS or FAIL line per check; exit 0 only if all pass.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
require_no_launch_guard
GUARD_BIN="$BEAGLE_BUILD/libhmsbeagle/GPU/CMake_TinyGPU/beagle-tinygpu-guard"
[ -x "$GUARD_BIN" ] && [ -x "$BEAGLE_BUILD/examples/fusedbench" ] && [ -x "$BEAGLE_BUILD/examples/gpuspectraltest" ] \
    || { echo "no $GUARD_BIN, fusedbench or gpuspectraltest (a BUILD_FUSED and BUILD_SPECTRAL build); not running"; exit 2; }
grep -q '"FUSED_' "$GPU_DIR/kernels/TinyGPUAMDHsaco.h" 2>/dev/null || { echo "the build has no FUSED_ HSACOs (BUILD_FUSED with comgr); not running"; exit 2; }
W="$TINYGPU_TEST_WORK/f2_${FAKE_AMD_CHIP:-gfx1100}"; rm -rf "$W"; mkdir -p "$W"
TG_PIDS="$W/pids"
fails=0
pass() { echo "PASS $1"; }
fail() { echo "FAIL $1"; fails=$((fails + 1)); }
check() { if eval "$2"; then pass "$1"; else fail "$1"; fi; }
verdict() { grep -E "fake TinyGPU.app \(AMD device\): (NO ERRORS|[0-9]+ ERRORS)" "$W/$1.dev" | tail -1; }
padded() { local n=$1 p; for p in 4 16 32 48 64 80 128 192 256; do [ $n -le $p ] && { echo $p; return; }; done; }

run() {   # <label> <variants> <BEAGLE_FUSED_LEVELS> [fusedbench arguments]: test_a7.sh's run
    local l=$1 v=$2 lv=$3; shift 3
    run_prog $l $v $lv fusedbench "$@" --k 1 --reps 1
}
run_prog() {   # <label> <variants> <BEAGLE_FUSED_LEVELS> <program> [arguments]
    local l=$1 v=$2 lv=$3 prog=$4; shift 4
    local d; d=$(mktemp -d /tmp/tgf2.XXXXXX)
    mkdir -p "$W/mem_$l"; : > "$W/$l.tglog"
    FAKE_AMD_HSACO=$v "$BEAGLE_PYTHON" "$TG_TESTS/fake_amd_device.py" "$d/dev.sock" "$W/mem_$l" > "$W/$l.dev" 2>&1 &
    local srv=$!; track_pid $srv fake_amd_device
    for i in $(seq 300); do grep -q listening "$W/$l.dev" 2>/dev/null && break; kill -0 $srv 2>/dev/null || break; sleep 0.1; done
    env BEAGLE_TINYGPU_NO_LAUNCH=1 BEAGLE_TINYGPU_NO_DOWNLOAD=1 BEAGLE_TINYGPU_LOG="$W/$l.tglog" APL_REMOTE_SOCK="$d/dev.sock" TMPDIR="$d" \
        BEAGLE_AMD_GUARD="$TG_TESTS/replay/crash_guard_wrap.sh" BEAGLE_TG_GUARD_BIN="$GUARD_BIN" BEAGLE_TG_GUARD_PIDFILE="$d/guard.pid" \
        BEAGLE_AMD_DATA_MB=${POOL_MB:-2048} BEAGLE_AMD_PROFILE=1 BEAGLE_FUSED_LEVELS=$lv DYLD_LIBRARY_PATH="$TEST_LIBS" \
        "$BEAGLE_BUILD/examples/$prog" "$@" > "$W/$l.out" 2> "$W/$l.err" < /dev/null
    echo $? > "$W/$l.rc"
    local gpid; gpid=$(cat "$d/guard.pid" 2>/dev/null); track_pid "$gpid" beagle-tinygpu-guard
    if [ -n "$gpid" ]; then
        for i in $(seq 600); do kill -0 "$gpid" 2>/dev/null || break; grep -q "then kill $gpid\." "$W/$l.tglog" && break; sleep 0.1; done
        if kill -0 "$gpid" 2>/dev/null; then
            echo "[$l] the guard (pid $gpid) held the fake connection; ending it" > "$W/$l.held"; kill -KILL "$gpid"
            for i in $(seq 50); do kill -0 "$gpid" 2>/dev/null || break; sleep 0.1; done
        fi
    fi
    for i in $(seq 100); do [ "$(grep -cE 'fake TinyGPU.app \(AMD device\): (NO ERRORS|[0-9]+ ERRORS)' "$W/$l.dev")" -ge 2 ] && break; sleep 0.1; done
    kill $srv 2>/dev/null; wait $srv 2>/dev/null; rm -rf "$d" "$W/mem_$l"
}
lines() { grep -E '^[A-Za-z0-9_]+\|.*\|(fake|both)$' "$TG_TESTS/f1_runs.txt" | grep -vE '^(wrap|route)\|'; }
variants() {   # <fusedbench arguments>: the variants its instances use
    local p=SP s; grep -q -- "--double" <<< "$1" && p=DP
    s=$(padded $(sed -nE 's/.*--states ([0-9]+).*/\1/p' <<< "$1"))
    grep -qE -- "--impls A,B" <<< "$1" && echo "${p}_$s,FUSED_${p}_$s" || echo "FUSED_${p}_$s"
}

pjob_init "$W"
while IFS='|' read -r label args where; do
    for lv in 0 1; do pjob f2_${label}_$lv run ${label}_$lv "$(variants "$args")" $lv $args; done
done < <(lines)
GRADIENT="--resource 1 --dense --fused --single --patterns 9"
pjob f2_grad4 run_prog grad4 FUSED_SP_4 1 gpuspectraltest $GRADIENT --states 4
pjob f2_grad17 run_prog grad17 FUSED_SP_32 1 gpuspectraltest $GRADIENT --states 17
pwait

while IFS='|' read -r label args where; do
    bonly=0; [[ " $args " == *" --impls B "* ]] && bonly=1
    for lv in 0 1; do
        l=${label}_$lv
        why=$(amd_fused_verdict "$W/$l.out" "$W/$l.err" $bonly)
        check "$label on ${FAKE_AMD_CHIP:-gfx1100}, levels $lv ($(variants "$args")): one boot, the fused variant, one launch per B call, each dispatch the build's HSACO's, the card finalized${why:+ ($why)} $(verdict $l | grep -v 'NO ERRORS' | cut -c1-120)" \
            "[ -z \"\$why\" ] && grep -q 'the plugin finalized the GPU itself; exiting' $W/$l.tglog && verdict $l | grep -q 'NO ERRORS'"
    done
done < <(lines)
for s in 4 17; do
    check "gradient at $s states on ${FAKE_AMD_CHIP:-gfx1100}: pre-order in kernelPrePartialsFusedLevels launches only, sums in kernelEdgeDerivativesFused ones, the card finalized $(verdict grad$s | grep -v 'NO ERRORS' | cut -c1-120)" \
        "grep -qE 'kernel kernelPrePartialsFusedLevels n=[1-9]' $W/grad$s.err && grep -qE 'kernel kernelEdgeDerivativesFused n=[1-9]' $W/grad$s.err && ! grep -q 'Growing n=' $W/grad$s.err && ! grep -qE \"not found in the build's HSACO|TinyGPU/AMD: .*(failed|this instance fails|the GPU is lost)\" $W/grad$s.err \
         && grep -q 'the plugin finalized the GPU itself; exiting' $W/grad$s.tglog && verdict grad$s | grep -q 'NO ERRORS'"
done
check "the level kernel ran where it is asked for, and never where it is off" \
    "grep -qE 'kernel kernelUpPartialsFusedLevels n=[1-9]' $W/f4_c2_1.err && grep -qE 'kernel kernelUpPartialsFusedLevels n=[1-9]' $W/fx_sp20_1.err \
     && ! grep -l 'kernelUpPartialsFusedLevels n=' $W/*_0.err"
left=$(tracked_alive | wc -l | tr -d ' ')
check "no fake or guard is left running" "[ $left -eq 0 ]"
echo; [ $fails -eq 0 ] && echo "test_f2: PASS" || echo "test_f2: $fails FAILED"
[ $fails -eq 0 ]
