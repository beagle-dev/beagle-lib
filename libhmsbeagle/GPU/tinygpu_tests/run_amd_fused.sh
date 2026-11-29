#!/bin/bash
# HARDWARE: one fusedbench run on the AMD eGPU: the f1_runs.txt line <label> (hw or both), on the plugin's C++ boot and runtime,
# with run_amd_spectral.sh's protections (amd_hw_begin, amd_boot_check: env.sh). A BUILD_FUSED build with comgr and
# -DBEAGLE_TINYGPU_STATUS=ON. Never Ctrl-C or kill a run; a crash guard that holds is a STOP (unplug the eGPU before anything
# is killed).
#   [BEAGLE_FUSED_LEVELS=0|1] [BEAGLE_FUSED_RECIPROCAL=0] run_amd_fused.sh <label>
#   [BEAGLE_FUSED_RECIPROCAL=0] run_amd_fused.sh replay [contractiontest --tinygpu --replay options]
# replay: contractiontest's replay of recorded operation lists (PLAN-tree-contraction.md section 8j), for example
#   --replay FILE --categories 4 --cpu --fused --kinds 3,0,5,10,11
# kinds 0 (standard), 5 (fused), 10 (its level kernel) and 11 (its choice) only: the AMD card has no contraction kernels.
# A line may run again without a power cycle, as run_fused.sh's: fusedbench poisons every internal partials buffer with NaN
# before its checks and compares B with A in the same process. Run test_f2.sh and amd_fused_emu.py (both offline) first.
# Keeps stdout, stderr, fusedbench's CSV (bench lines), the log stream and the TinyGPULog lines under
# $BEAGLE_TINYGPU_DATA/runs/. Exit codes:
#   0  PASS: fusedbench exited 0 with PASS as its last line and every CSV row is ok, the crash guard exited at the plugin's own
#      fini, log stream was clean, the boot the predicted one, and amd_fused_verdict (env.sh)
#   1  STOP all hardware work: a crash guard still holds; the log stream died or saw eGPU events; a mode1 reset or a boot
#      other than the predicted one; no plugin finalize; or the program killed by a signal
#   2  nothing was started
#   3  a clean teardown, but fusedbench exited non-zero or failed the verdict (recorded; the next run may go ahead)
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
LABEL=$1
if [ "$LABEL" = replay ]; then
    shift; PROG=contractiontest; ARGS="--tinygpu $*"
else
    PROG=fusedbench
    IFS='|' read -r _ ARGS WHERE < <(grep "^$LABEL|" "$TG_TESTS/f1_runs.txt")
    [ -n "$LABEL" ] && [ -n "$ARGS" ] && [ "$WHERE" != fake ] || { echo "usage: run_amd_fused.sh <label of an hw or both line in f1_runs.txt> | replay ..."; exit 2; }
    ARGS=${ARGS//\$REPO/$REPO}   # --configs paths are absolute: the run below starts in $REPO
fi
[ -x "$BEAGLE_BUILD/examples/$PROG" ] || { echo "no $BEAGLE_BUILD/examples/$PROG (BEAGLE_BUILD=$BEAGLE_BUILD; a BUILD_FUSED build); not running"; exit 2; }
pgrep -f "^[^ ]*/examples/contractiontest( |$)" > /dev/null && { echo "another BEAGLE example is running; not running"; exit 2; }
grep -q '"FUSED_' "$GPU_DIR/kernels/TinyGPUAMDHsaco.h" 2>/dev/null || { echo "the build has no FUSED_ HSACOs (BUILD_FUSED with comgr); not running"; exit 2; }
RUNS="$BEAGLE_TINYGPU_DATA/runs"
amd_hw_begin
amd_boot_check
STAMP=$(date +%Y%m%d-%H%M%S)_$HW_HOST; OUT="$RUNS/${STAMP}_amd_fused_$LABEL.out"; ERR="${OUT%.out}.err"; LS="${OUT%.out}_logstream.txt"
CSV="${OUT%.out}.csv"
TLOG="${OUT%.out}_tinygpulog.txt"   # the plugin's and the crash guard's TinyGPULog lines
# from here a stray Ctrl-C or a closed terminal cannot end the run: the program inherits these as ignored (log stream, which
# handles SIGINT itself, runs in its own process group: hw_logstream)
trap '' INT HUP
hw_logstream "$LS"
cd "$REPO"
caffeinate -ims env DEBUG=2 BEAGLE_AMD_PROFILE=1 BEAGLE_TINYGPU_LOG="$TLOG" DYLD_LIBRARY_PATH="$TEST_LIBS" \
    "$BEAGLE_BUILD/examples/$PROG" $ARGS $([ $PROG = fusedbench ] && echo --csv "$CSV") > "$OUT" 2> "$ERR" < /dev/null
rc=$?
for i in $(seq 60); do pgrep -f "$GUARD_RE" > /dev/null || break; grep -q "HOLDING" "$TLOG" 2>/dev/null && break; sleep 1; done
amd_hw_end "$ERR"; hw=$?
echo "amd fused $LABEL exit=$rc output=$OUT $ERR"
grep -E "^(config|fusedbench --check|stress|replay)|^  (REF|A|A2|B) |CHECK FAILED|B unavailable|B updatePartials calls|^(PASS|FAIL)| \| .* \| .* \| " "$OUT" | cut -c1-160 | tail -40
grep -E "TinyGPU/AMD: (C\+\+ boot|C\+\+ runtime|.*failed|.*fails|.*lost|.*crash guard)|not found in the build|rror" "$ERR" | cut -c1-200 | head -30
grep -E "\[profile\]   kernel kernelUpPartialsFused" "$ERR" | cut -c1-120
echo "boot: $(grep -oE "^am [^:]*: AM_[A-Z0-9]+ initialized" "$ERR" | sed -E 's/.*AM_([A-Z0-9]+) .*/\1/' | xargs)"
grep -E "guard [0-9]+: (the plugin|the GPU is|no queue)|HOLDING" "$TLOG" | cut -c1-240
hw_hold_check || exit 1
[ $hw -eq 0 ] || exit 1
grep -q "the plugin finalized the GPU itself; exiting" "$TLOG" || { echo "STOP: the crash guard did not take the plugin's clean ($TLOG): stop all hardware work"; exit 1; }
[ $rc -lt 128 ] || { echo "STOP: the program was killed by a signal (exit $rc): stop all hardware work"; exit 1; }
[ $rc -eq 0 ] || { echo "FAIL (fused): $PROG exited $rc (77: B unavailable); the card was finalized"; exit 3; }
[[ "$(tail -1 "$OUT")" == PASS* ]] || { echo "FAIL (fused): $PROG's last line is not PASS; the card was finalized"; exit 3; }
if [ $PROG = fusedbench ] && [[ " $ARGS " != *" --check "* ]]; then   # bench lines: one CSV row per timed instance and configuration, each ok
    awk -F, '/^(#|machine,)/ { next } { n++; if ($NF != 1) bad++ } END { exit !(n > 0 && !bad) }' "$CSV" 2>/dev/null \
        || { echo "FAIL (fused): $CSV has no rows, or a row that is not ok; the card was finalized"; exit 3; }
fi
bonly=0; [[ " $ARGS " == *" --impls B "* ]] && bonly=1
why=$(amd_fused_verdict "$OUT" "$ERR" $bonly) || { echo "FAIL (fused): $why; the card was finalized"; exit 3; }
echo "OK: PASS, the crash guard exited at the plugin's clean, log stream clean"
