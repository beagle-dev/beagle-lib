#!/bin/bash
# HARDWARE: one contractiontest --tinygpu run on the AMD eGPU (TEST, BUILD_CONTRACT): TinyGPU-Single-Contract on the CONTRACT_
# HSACOs (the old kernel, kernelContractPhase, on the levels and contraction schedules, and with --ct-variants the
# kernelsContractionThreads.cu variants) against the standard implementation, the fused one (--fused) and the CPU (--cpu), on
# the plugin's C++ boot and runtime, with run_amd_fused.sh's protections (amd_hw_begin, amd_boot_check: env.sh). A
# BUILD_CONTRACT build with comgr and -DBEAGLE_TINYGPU_STATUS=ON (and BUILD_FUSED for --fused). Never Ctrl-C or kill a run; a
# crash guard that holds is a STOP (unplug the eGPU before anything is killed).
#   [BEAGLE_BUILD=<build>] run_amd_contraction.sh [--profile] [contractiontest --tinygpu options]
# for example: --n 100 --patterns 100 --shape flu --reps 5 --ct-variants s1c4k2i1,s4c16k0i0
# --profile sets BEAGLE_AMD_PROFILE=1: a stderr line for every copy and launch batch, inside the timed loops, so off by default;
# without it the plugin counts each kernel's launches only (BEAGLE_AMD_KERNEL_COUNTS=1), which the verdict reads. A run may
# follow another without a power cycle: every instance writes the buffers it is checked on, and with --ct-variants each ct
# instance first fills its partials with a sentinel (--ct-poison). Keeps stdout, stderr, the log stream and the TinyGPULog
# lines under $BEAGLE_TINYGPU_DATA/runs/. Exit codes:
#   0  PASS: contractiontest exited 0 with PASS as its last line, the crash guard exited at the plugin's own fini, log stream
#      was clean, the boot the predicted one, and amd_contraction_verdict (below)
#   1  STOP all hardware work: a crash guard still holds; the log stream died or saw eGPU events; a mode1 reset or a boot other
#      than the predicted one; no plugin finalize; or the program killed by a signal
#   2  nothing was started
#   3  a clean teardown, but contractiontest exited non-zero or failed the verdict (recorded; the next run may go ahead); or
#      it exited before booting the card (2: a bad option, 77: no TinyGPU resource): no crash guard and no boot in its logs
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
COUNTS=BEAGLE_AMD_KERNEL_COUNTS
[ "$1" = --profile ] && { COUNTS=BEAGLE_AMD_PROFILE; shift; }
PROG=contractiontest; ARGS=(--tinygpu "$@")
[ -x "$BEAGLE_BUILD/examples/$PROG" ] || { echo "no $BEAGLE_BUILD/examples/$PROG (BEAGLE_BUILD=$BEAGLE_BUILD; a BUILD_CONTRACT build); not running"; exit 2; }
pgrep -f "^[^ ]*/examples/contractiontest( |$)" > /dev/null && { echo "another BEAGLE example is running; not running"; exit 2; }
grep -q '"CONTRACT_' "$GPU_DIR/kernels/TinyGPUAMDHsaco.h" 2>/dev/null || { echo "the build has no CONTRACT_ HSACOs (BUILD_CONTRACT with comgr); not running"; exit 2; }
[ -z "${BEAGLE_CONTRACT_KERNEL+x}" ] || { echo "BEAGLE_CONTRACT_KERNEL is set (a --replay run would measure that variant, not the old kernel); unset it and use --ct-variants; not running"; exit 2; }

# amd_contraction_verdict <stdout file> <stderr file>: one C++ boot; a CONTRACT_ variant's programs loaded and no SPEC_ one; no
# kernel missing, step failed, instance refused or GPU lost; no instance unavailable; a contraction kernel launched, and with
# --ct-variants a kernelsContractionThreads.cu one (the counts the plugin reports at its fini)
amd_contraction_verdict() {
    [ "$(grep -c "TinyGPU/AMD: C++ boot done" "$2")" -eq 1 ] || { echo "not exactly one boot"; return 1; }
    grep -qE "TinyGPU/AMD: C\+\+ runtime: CONTRACT_[SD]P_4's programs loaded" "$2" || { echo "no contraction variant loaded"; return 1; }
    ! grep -qE "TinyGPU/AMD: C\+\+ runtime: SPEC_[SD]P_[0-9]+'s programs loaded" "$2" || { echo "a spectral variant loaded"; return 1; }
    ! grep -qE "not found in the build's HSACO|TinyGPU/AMD: .*(failed|this instance fails|the GPU is lost)|^BeagleGPUContractImpl: " "$2" \
        || { echo "a kernel missing, an instance refused, a step failed or the GPU was lost"; return 1; }
    ! grep -qE "unavailable\(" "$1" || { echo "an instance was unavailable"; return 1; }
    grep -qE "^TinyGPU/AMD: \[profile\]   kernel kernelContract[A-Za-z_0-9]* n=[1-9]" "$2" || { echo "no contraction kernel launched"; return 1; }
    [[ " ${ARGS[*]} " != *" --ct-variants "* ]] \
        || grep -qE "^TinyGPU/AMD: \[profile\]   kernel kernelContract(Steps|Compress|Nodes)(NoScale)?_s[0-9a-z]+ n=[1-9]" "$2" \
        || { echo "no kernelsContractionThreads.cu kernel launched"; return 1; }
}

RUNS="$BEAGLE_TINYGPU_DATA/runs"
amd_hw_begin
amd_boot_check
STAMP=$(date +%Y%m%d-%H%M%S)_$HW_HOST; OUT="$RUNS/${STAMP}_amd_contraction.out"; ERR="${OUT%.out}.err"; LS="${OUT%.out}_logstream.txt"
TLOG="${OUT%.out}_tinygpulog.txt"   # the plugin's and the crash guard's TinyGPULog lines
# from here a stray Ctrl-C or a closed terminal cannot end the run: the program inherits these as ignored (log stream, which
# handles SIGINT itself, runs in its own process group: hw_logstream)
trap '' INT HUP
hw_logstream "$LS"
cd "$REPO"
caffeinate -ims env DEBUG=2 $COUNTS=1 BEAGLE_TINYGPU_LOG="$TLOG" DYLD_LIBRARY_PATH="$TEST_LIBS" \
    "$BEAGLE_BUILD/examples/$PROG" "${ARGS[@]}" > "$OUT" 2> "$ERR" < /dev/null
rc=$?
for i in $(seq 60); do pgrep -f "$GUARD_RE" > /dev/null || break; grep -q "HOLDING" "$TLOG" 2>/dev/null && break; sleep 1; done
amd_hw_end "$ERR"; hw=$?
echo "amd contraction exit=$rc output=$OUT $ERR"
grep -E "^(TinyGPU resource|lat |pipe |ct  |#ct|PASS|FAIL)" "$OUT" | cut -c1-200 | tail -60
grep -E "TinyGPU/AMD: (C\+\+ boot|C\+\+ runtime|.*failed|.*fails|.*lost|.*crash guard)|not found in the build|^BeagleGPUContractImpl: |rror" "$ERR" | cut -c1-200 | head -30
grep -E "\[profile\]   kernel kernelContract" "$ERR" | cut -c1-120 | head -40
echo "boot: $(grep -oE "^am [^:]*: AM_[A-Z0-9]+ initialized" "$ERR" | sed -E 's/.*AM_([A-Z0-9]+) .*/\1/' | xargs)"
grep -E "guard [0-9]+: (the plugin|the GPU is|no queue)|HOLDING" "$TLOG" | cut -c1-240
hw_hold_check || exit 1
[ $hw -eq 0 ] || exit 1
# it never booted: no crash guard (it starts before the boot's first request to the GPU) and no boot in either log
if [ $rc -lt 128 ] && ! grep -qE "guard|C\+\+ boot" "$TLOG" 2>/dev/null && ! grep -qE "TinyGPU/AMD: the (C\+\+ boot|crash guard)" "$ERR"; then
    echo "FAIL (contraction): $PROG exited $rc before booting the card (2: a bad option, 77: no TinyGPU resource); nothing reached the GPU"
    exit 3
fi
grep -q "the plugin finalized the GPU itself; exiting" "$TLOG" || { echo "STOP: the crash guard did not take the plugin's clean ($TLOG): stop all hardware work"; exit 1; }
[ $rc -lt 128 ] || { echo "STOP: the program was killed by a signal (exit $rc): stop all hardware work"; exit 1; }
[ $rc -eq 0 ] || { echo "FAIL (contraction): $PROG exited $rc; the card was finalized"; exit 3; }
[[ "$(tail -1 "$OUT")" == PASS* ]] || { echo "FAIL (contraction): $PROG's last line is not PASS; the card was finalized"; exit 3; }
why=$(amd_contraction_verdict "$OUT" "$ERR") || { echo "FAIL (contraction): $why; the card was finalized"; exit 3; }
echo "OK: PASS, the crash guard exited at the plugin's clean, log stream clean"
