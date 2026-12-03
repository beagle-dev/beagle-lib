#!/bin/bash

# Generates BeagleOpenCLContract_kernels.h (TEST: BUILD_CONTRACT with TinyGPU's AMD HSACOs), which
# tinygpu_amd_compile_contract compiles into the CONTRACT_SP_4 and CONTRACT_DP_4 variants a TinyGPU contraction instance
# loads on AMD. Its two strings, KERNELS_STRING_SP_4 and KERNELS_STRING_DP_4, are the standard 4-state text of
# make_opencl_kernels.sh (KernelLauncher looks up every standard kernel), then kernelsContraction.cu (kernelContractPhase,
# kernelContractFused), then kernelsContractionThreads.cu once per variant and CT_NOSCALE value: comgr compiles one string
# with no include path, so each inclusion is the file's whole text after its #define block, as
# contractionthreads.cpp --compile-all builds its program. The variants are the lines of contract_threads_variants.txt.

set -e -o pipefail

srcdir="."
out=BeagleOpenCLContract_kernels.h
tmp="${out}.tmp"
variants="$srcdir/contract_threads_variants.txt"

esc() { sed 's/\\/\\\\/g' | sed 's/\"/\\"/g' | sed 's/$/\\n\\/'; }

# the #define block of one inclusion: <variant line> <CT_NOSCALE>; every key=value as CT_<KEY>, the suffix from tps, tpc,
# cats and scale_in (_s<tps>c<tpc>k<cats>i<scale_in>, and 'w' when wshare=1)
defines() {
    local kv key value tps= tpc= cats= si= w= block=""
    for kv in $1; do
        key=${kv%%=*}; value=${kv#*=}
        [[ "$kv" == *=* && "$key" =~ ^[a-z_][a-z0-9_]*$ && "$value" =~ ^[0-9]+$ ]] \
            || { echo "$variants: bad item '$kv' in '$1'" >&2; return 1; }
        case $key in
            tps) tps=$value ;; tpc) tpc=$value ;; cats) cats=$value ;; scale_in) si=$value ;; wshare) [ "$value" = 1 ] && w=w ;;
            noscale|suffix) echo "$variants: '$key' is set here, not in the file ('$1')" >&2; return 1 ;;
        esac
        block="${block}#define CT_$(echo "$key" | tr a-z A-Z) $value"$'\n'
    done
    [ -n "$tps" ] && [ -n "$tpc" ] && [ -n "$cats" ] && [ -n "$si" ] \
        || { echo "$variants: '$1' needs tps, tpc, cats and scale_in" >&2; return 1; }
    printf '%s#define CT_NOSCALE %s\n#define CT_SUFFIX _s%sc%sk%si%s%s\n' "$block" "$2" "$tps" "$tpc" "$cats" "$si" "$w"
}

# one string: <SP|DP>
string() {
    echo "#define KERNELS_STRING_$1_4 \"" | sed 's/$/\\n\\/'
    echo "#define STATE_COUNT 4" | sed 's/$/\\n\\/'
    [ "$1" = DP ] && echo "#define DOUBLE_PRECISION" | sed 's/$/\\n\\/'
    cat $srcdir/../GPUImplDefs.h | esc
    cat $srcdir/kernelsAll.cu | esc
    cat $srcdir/kernels4.cu | esc
    cat $srcdir/kernels4Derivatives.cu | esc
    cat $srcdir/kernelsAdjoint4.cu | esc
    cat $srcdir/kernelsContraction.cu | esc
    local line n=0
    while IFS= read -r line || [ -n "$line" ]; do
        line=${line%%#*}
        [ -n "${line// /}" ] || continue
        for noscale in 0 1; do
            defines "$line" $noscale | esc
            cat $srcdir/kernelsContractionThreads.cu | esc
        done
        n=$((n + 1))
    done < "$variants"
    [ $n -gt 0 ] || { echo "$variants: no variants" >&2; return 1; }
    echo "\""
    echo "Making OpenCL contract $1 4-state: $n kernelsContractionThreads.cu variants" >&2
}

rm -f "$out"
trap 'rm -f "$tmp"' EXIT   # a failed run leaves no header
echo "// auto-generated header file with the TinyGPU AMD contraction kernels code (make_opencl_contract_kernels.sh)" > "$tmp"
string SP >> "$tmp"
string DP >> "$tmp"
mv "$tmp" "$out"
