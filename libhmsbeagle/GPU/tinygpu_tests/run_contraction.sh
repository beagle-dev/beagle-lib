#!/bin/bash
# HARDWARE: PLAN-tree-contraction.md, one contractiontest --tinygpu run on the NVIDIA eGPU (a BUILD_CONTRACT build with
# -DBEAGLE_TINYGPU_STATUS=ON), in the C++ runtime, with run_fused.sh's protections. Boots the GPU, so the eGPU must be cold
# (power-cycled) or torn down by the previous run; a warm GPU is refused with nothing written, unless it is an Ada GPU whose
# GSP-RM was unloaded, which the boot tears down first (plan step P4, the default). Never Ctrl-C or kill a run; a hung or
# holding GPU must be unplugged before anything is killed.
#   run_contraction.sh [contractiontest --tinygpu options, e.g. --n 1000 --patterns 100 --reps 5]
# contractiontest checks every instance against a CPU double reference after writing every internal buffer, so a result
# left in VRAM by an earlier run cannot pass for a new one. Keeps stdout, stderr and the log stream under
# $BEAGLE_TINYGPU_DATA/runs/. Exit codes as run_fused.sh:
#   0  PASS: contractiontest exited 0 with PASS as its last line, the teardown was clean, one boot, a standard module
#      loaded, no launch rejected, no kernel missing, no failed step, and kernelContractPhase launched
#   1  STOP all hardware work: a crash guard still holds; the log stream died or saw eGPU events; a bad fini report; no boot
#      line; or the program killed by a signal
#   2  nothing was started
#   3  a clean teardown, but contractiontest exited non-zero or failed the verdict (recorded; the next run may go ahead)
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
[ -x "$BEAGLE_BUILD/examples/contractiontest" ] || { echo "no $BEAGLE_BUILD/examples/contractiontest (BEAGLE_BUILD=$BEAGLE_BUILD; a BUILD_CONTRACT build); not running"; exit 2; }
RUNS="$BEAGLE_TINYGPU_DATA/runs"
pgrep -f "$GUARD_RE" > /dev/null && { echo "a crash guard is still running (it may hold the GPU); not running"; exit 2; }
# TinyGPU.app serves one client: a second BEAGLE example would hang in tg_cfg_read (plan decision 8's ps check)
pgrep -f "^[^ ]*/examples/(tinygputest|synthetictest|hmctest|gpuspectraltest|adjointtest4|fusedbench|contractiontest)( |$)" > /dev/null && { echo "another BEAGLE example is running; not running"; exit 2; }
hw_begin
for i in $(seq 1 30); do [ "$(ioreg -l -w0 2>/dev/null | grep -c de100000)" -gt 0 ] && break; sleep 2; done
if [ "$(ioreg -l -w0 2>/dev/null | grep -c de100000)" -eq 0 ]; then echo "eGPU not enumerated; not running"; exit 2; fi
STAMP=$(date +%Y%m%d-%H%M%S); OUT="$RUNS/${STAMP}_${HW_HOST}_contraction.out"; ERR="${OUT%.out}.err"; LS="${OUT%.out}_logstream.txt"
# from here a stray Ctrl-C or a closed terminal cannot end the run: the program inherits these as ignored (log stream, which
# handles SIGINT itself, runs in its own process group: hw_logstream)
trap '' INT HUP
hw_logstream "$LS"
cd "$REPO"
env -u BEAGLE_NV_FILL_LAUNCH_DIMS BEAGLE_NV_PROFILE=1 DYLD_LIBRARY_PATH="$TEST_LIBS" \
    "$BEAGLE_BUILD/examples/contractiontest" --tinygpu "$@" > "$OUT" 2> "$ERR"
rc=$?
for i in $(seq 60); do pgrep -f "$GUARD_RE" > /dev/null || break; sleep 1; done   # it exits at the plugin's clean, or decides at EOF
hw_logstream_stop; ls_ok=$?
echo "contraction exit=$rc output=$OUT $ERR"
cut -c1-200 "$OUT" | tail -80
grep -E "C\+\+ runtime:|launches in|\[profile\]   kernel|not launched|kernel not found|timed out|failed|rror|out of GPU memory" "$ERR" | head -40
grep -E "GPU teardown|TinyGPU/NV: teardown:|no teardown result|keeps the TinyGPU.app" "$ERR"
hw_hold_check || exit 1
[ $ls_ok -eq 0 ] || { echo "STOP: log stream ended during the run ($LS): the eGPU check was blind: stop all hardware work"; exit 1; }
# eGPU events: as run_d1.sh, every line but HW_LOG_BENIGN's (the filter's header, the Neural Engine's DART lines, ...)
EVENTS=$(grep -cvE "$HW_LOG_BENIGN" "$LS")
[ "$EVENTS" -eq 0 ] || { echo "STOP: log stream saw $EVENTS eGPU event line(s) ($LS): stop all hardware work"; exit 1; }
grep -q "TinyGPU/NV: level boot: the C++ boot, with no daemon" "$ERR" || { echo "STOP: NOT RUN: the GPU was never booted (see $OUT, $ERR)"; exit 1; }
fini_verdict "$ERR" || { echo "STOP: bad fini report (lines above): replug the eGPU before the next run"; exit 1; }
[ $rc -lt 128 ] || { echo "STOP: the program was killed by a signal (exit $rc): stop all hardware work"; exit 1; }
[ $rc -eq 0 ] || { echo "FAIL (contraction): contractiontest exited $rc (77: no TinyGPU resource); the teardown was clean"; exit 3; }
[ "$(tail -1 "$OUT" | cut -c1-4)" = PASS ] || { echo "FAIL (contraction): contractiontest's last line is not PASS; the teardown was clean"; exit 3; }
[ "$(grep -c "TinyGPU/NV: level boot: the C++ boot, with no daemon" "$ERR")" -eq 1 ] || { echo "FAIL (contraction): not exactly one boot"; exit 3; }
grep -qE "TinyGPU/NV: C\+\+ runtime: embedded cubin [SD]P_" "$ERR" || { echo "FAIL (contraction): no standard module loaded"; exit 3; }
! grep -qE "not launched|kernel not found|TinyGPU/NV: .*failed" "$ERR" || { echo "FAIL (contraction): a launch was rejected, a kernel missing or a step failed"; exit 3; }
grep -qE "^TinyGPU/NV: \[profile\]   kernel kernelContractPhase n=[1-9]" "$ERR" || { echo "FAIL (contraction): kernelContractPhase never launched"; exit 3; }
echo "OK: PASS; WPR2 is down, the next boot needs no power cycle"
