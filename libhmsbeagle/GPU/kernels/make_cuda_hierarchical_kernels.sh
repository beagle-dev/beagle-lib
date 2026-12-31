#!/bin/bash

NVCC="$1"
NVCCFLAGS="$2"
INCLUDE_DIRS="$3"
STATE_COUNTS="4 16 32 48 64 80 128 192 256 384"

srcdir="$(cd "$(dirname "$0")" && pwd)"
outheader="${srcdir}/BeagleCUDAHierarchical_kernels.h"
tmpdir="$(mktemp -d "${srcdir}/hierarchical_ptx.XXXXXX")"
trap 'rm -rf "${tmpdir}"' EXIT

compile() {
    local precision=""
    [ "$1" = DP ] && precision="-DDOUBLE_PRECISION"
    ${NVCC} -o "${tmpdir}/$1_$2.ptx" --default-stream per-thread -ptx -DCUDA -DSTATE_COUNT=$2 ${precision} \
        "${srcdir}/kernelsHierarchical.cu" ${NVCCFLAGS} -DHAVE_CONFIG_H ${INCLUDE_DIRS}
}

for s in ${STATE_COUNTS}; do
    echo "Making CUDA Hierarchical state count = $s"
    compile SP $s &
    single=$!
    compile DP $s &
    double=$!
    wait ${single} || failed=1
    wait ${double} || failed=1
    [ -z "${failed}" ] || { rm -f "${outheader}"; exit 1; }
done

{
    echo "// auto-generated header file with CUDA hierarchical kernels PTX code"
    for p in SP DP; do
        for s in ${STATE_COUNTS}; do
            printf '#define KERNELS_STRING_%s_%s "\\n\\\n' $p $s
            sed -e 's/"/\\"/g' -e 's/$/\\n\\/' "${tmpdir}/${p}_${s}.ptx"
            echo '"'
        done
    done
} > "${outheader}"
