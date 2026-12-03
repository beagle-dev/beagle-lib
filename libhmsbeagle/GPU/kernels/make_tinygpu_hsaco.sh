#!/bin/bash

# Generates the TinyGPU AMD C++ runtime's ahead-of-time HSACOs (TODO.md plan step A1j): every SP and DP variant of
# BeagleOpenCL_kernels.h, compiled for each architecture in ARCH_LIST by tinygpu_amd_compile (tinygrad's compile_hip in
# C++, through comgr), the source the AMD daemon compiled at run time before plan step A2l. A variant whose kernels spill
# registers to scratch fails the compiler, and so this script and the build. Outputs:
#   BeagleTinyGPU_hsaco.S  the HSACOs, embedded with .incbin (Mach-O)
#   TinyGPUAMDHsaco.h      their table {variant, arch, begin, end} and a stamp
# With a further argument, tinygpu_amd_compile_spectral (BUILD_SPECTRAL; TODO.md plan step S8.1), also the SPEC_ variants of
# BeagleOpenCLSpectral_kernels.h, in the same table: the standard kernels plus the spectral ones, which a TinyGPU spectral
# instance loads. That compiler also refuses a variant the plugin's loader would. Likewise with tinygpu_amd_compile_fused
# (BUILD_FUSED, TEST), the FUSED_ variants of BeagleOpenCLFused_kernels.h, which a TinyGPU fused instance loads, and with
# tinygpu_amd_compile_contract (BUILD_CONTRACT, TEST), CONTRACT_SP_4 and CONTRACT_DP_4 of BeagleOpenCLContract_kernels.h, which a
# TinyGPU contraction instance loads. They are told apart by name, in any order.
#   make_tinygpu_hsaco.sh <tinygpu_amd_compile> <libamd_comgr> [<tinygpu_amd_compile_spectral>] [<tinygpu_amd_compile_fused>]
#                         [<tinygpu_amd_compile_contract>]

set -e

COMPILER="$1"
COMGR="$2"
shift 2
SPEC_COMPILER=; FUSED_COMPILER=; CONTRACT_COMPILER=
for c in "$@"; do
	case "$(basename "$c")" in
		*_spectral) SPEC_COMPILER="$c" ;;
		*_fused) FUSED_COMPILER="$c" ;;
		*_contract) CONTRACT_COMPILER="$c" ;;
	esac
done

VARIANT_LIST='SP_4 SP_16 SP_32 SP_48 SP_64 SP_80 SP_128 SP_192 SP_256 DP_4 DP_16 DP_32 DP_48 DP_64 DP_80 DP_128 DP_192 DP_256'
SPEC_VARIANT_LIST=""
[ -z "${SPEC_COMPILER}" ] || for v in ${VARIANT_LIST}; do SPEC_VARIANT_LIST="${SPEC_VARIANT_LIST} SPEC_$v"; done
FUSED_VARIANT_LIST=""
[ -z "${FUSED_COMPILER}" ] || for v in ${VARIANT_LIST}; do FUSED_VARIANT_LIST="${FUSED_VARIANT_LIST} FUSED_$v"; done
CONTRACT_VARIANT_LIST=""   # 4 states only
[ -z "${CONTRACT_COMPILER}" ] || CONTRACT_VARIANT_LIST="CONTRACT_SP_4 CONTRACT_DP_4"
ARCH_LIST='gfx1100 gfx1201'   # am::kChips' arches (TODO.md plan step N13: only the cards' own, decision 11)

srcdir="$(cd "$(dirname "$0")" && pwd)"
hsacodir="${srcdir}/tinygpu_hsaco"
outasm="${srcdir}/BeagleTinyGPU_hsaco.S"
outindex="${srcdir}/TinyGPUAMDHsaco.h"
# both are written under .tmp names and renamed at the end, the .S last: an interrupted run never leaves a partial pair
tmpasm="${outasm}.tmp"
tmpindex="${outindex}.tmp"
mkdir -p "${hsacodir}"

echo "// auto-generated assembler file embedding TinyGPU's ahead-of-time AMD HSACOs (table: TinyGPUAMDHsaco.h)" > "${tmpasm}"
echo "	.section __TEXT,__const" >> "${tmpasm}"
echo "// auto-generated header file with the table of TinyGPU's ahead-of-time AMD HSACOs (BeagleTinyGPU_hsaco.S)" > "${tmpindex}"
echo "struct TinyGPUAMDHsaco { const char* variant; const char* arch; const unsigned char* begin; const unsigned char* end; };" >> "${tmpindex}"
table=""

for a in $ARCH_LIST; do
	echo "Making TinyGPU AMD HSACOs for $a"
	"${COMPILER}" "${COMGR}" "$a" "${hsacodir}" ${VARIANT_LIST} || { rm -f "${outasm}" "${outindex}" "${tmpasm}" "${tmpindex}"; exit 1; }
	if [ -n "${SPEC_COMPILER}" ]; then
		"${SPEC_COMPILER}" "${COMGR}" "$a" "${hsacodir}" ${SPEC_VARIANT_LIST} || { rm -f "${outasm}" "${outindex}" "${tmpasm}" "${tmpindex}"; exit 1; }
	fi
	if [ -n "${FUSED_COMPILER}" ]; then
		"${FUSED_COMPILER}" "${COMGR}" "$a" "${hsacodir}" ${FUSED_VARIANT_LIST} || { rm -f "${outasm}" "${outindex}" "${tmpasm}" "${tmpindex}"; exit 1; }
	fi
	if [ -n "${CONTRACT_COMPILER}" ]; then
		"${CONTRACT_COMPILER}" "${COMGR}" "$a" "${hsacodir}" ${CONTRACT_VARIANT_LIST} || { rm -f "${outasm}" "${outindex}" "${tmpasm}" "${tmpindex}"; exit 1; }
	fi
	for v in $VARIANT_LIST $SPEC_VARIANT_LIST $FUSED_VARIANT_LIST $CONTRACT_VARIANT_LIST; do
		hsaco="${hsacodir}/${v}_$a.hsaco"
		sym="tinygpu_hsaco_${v}_$a"
		# nothing between .incbin and the end label: end - begin is the HSACO's size
		printf '\t.private_extern _%s\n\t.p2align 4\n_%s:\n\t.incbin "%s"\n\t.private_extern _%s_end\n_%s_end:\n' \
			"${sym}" "${sym}" "${hsaco}" "${sym}" "${sym}" >> "${tmpasm}"
		echo "extern \"C\" const unsigned char ${sym}[], ${sym}_end[];" >> "${tmpindex}"
		table="${table}	{ \"$v\", \"$a\", ${sym}, ${sym}_end },\n"
	done
done

printf "static const TinyGPUAMDHsaco kTinyGPUAMDHsacos[] = {\n${table}};\n" >> "${tmpindex}"
mv "${tmpindex}" "${outindex}"
mv "${tmpasm}" "${outasm}"
