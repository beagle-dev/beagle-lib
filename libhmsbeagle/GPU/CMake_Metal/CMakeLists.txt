# hmsbeagle-metal (PLAN-metal.md): BEAGLE's GPU kernels on Apple GPUs through Metal, single precision.
#
# kernels/BeagleMetal_kernels.h is the OpenCL plugin's kernel text per state count with the kernel signatures in
# their Metal form (make_metal_kernels.sh, metal_kernel_signatures.py); GPUInterfaceMetal.mm compiles it at run time.
# The rule and its consumer are in this one directory, so the Makefile generator reruns it when a kernel changes.

find_library(METAL_FRAMEWORK Metal REQUIRED)
find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)
find_program(METAL_PYTHON3 python3 REQUIRED)

set(METAL_KERNELS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../kernels")
add_custom_command(
        OUTPUT "${METAL_KERNELS_DIR}/BeagleMetal_kernels.h"
        COMMAND "${METAL_KERNELS_DIR}/make_metal_kernels.sh" "${METAL_PYTHON3}"
        WORKING_DIRECTORY "${METAL_KERNELS_DIR}"
        DEPENDS "${METAL_KERNELS_DIR}/kernelsAll.cu" "${METAL_KERNELS_DIR}/kernels4.cu"
                "${METAL_KERNELS_DIR}/kernels4Derivatives.cu" "${METAL_KERNELS_DIR}/kernelsAdjoint4.cu"
                "${METAL_KERNELS_DIR}/kernelsX.cu" "${METAL_KERNELS_DIR}/kernelsXDerivatives.cu"
                "${METAL_KERNELS_DIR}/kernelsAdjoint.cu" "${CMAKE_CURRENT_SOURCE_DIR}/../GPUImplDefs.h"
                "${METAL_KERNELS_DIR}/make_metal_kernels.sh" "${METAL_KERNELS_DIR}/metal_kernel_signatures.py"
        COMMENT "Building Metal kernels"
        VERBATIM)
add_custom_target(MetalKernels DEPENDS "${METAL_KERNELS_DIR}/BeagleMetal_kernels.h")

# BUILD_FUSED: BeagleMetalFused_kernels.h, every string with kernelsFused.cu appended, and the fused implementation,
# which the plugin offers when BEAGLE_FLAG_PARALLELOPS_FUSED is asked for (as TinyGPU's plugin does) and by default
if(BUILD_FUSED)
    add_custom_command(
            OUTPUT "${METAL_KERNELS_DIR}/BeagleMetalFused_kernels.h"
            COMMAND "${METAL_KERNELS_DIR}/make_metal_kernels.sh" "${METAL_PYTHON3}" fused
            WORKING_DIRECTORY "${METAL_KERNELS_DIR}"
            DEPENDS "${METAL_KERNELS_DIR}/kernelsAll.cu" "${METAL_KERNELS_DIR}/kernels4.cu"
                    "${METAL_KERNELS_DIR}/kernels4Derivatives.cu" "${METAL_KERNELS_DIR}/kernelsAdjoint4.cu"
                    "${METAL_KERNELS_DIR}/kernelsX.cu" "${METAL_KERNELS_DIR}/kernelsXDerivatives.cu"
                    "${METAL_KERNELS_DIR}/kernelsAdjoint.cu" "${METAL_KERNELS_DIR}/kernelsFused.cu"
                    "${CMAKE_CURRENT_SOURCE_DIR}/../GPUImplDefs.h"
                    "${METAL_KERNELS_DIR}/make_metal_kernels.sh" "${METAL_KERNELS_DIR}/metal_kernel_signatures.py"
            COMMENT "Building Metal fused kernels"
            VERBATIM)
    add_custom_target(MetalFusedKernels DEPENDS "${METAL_KERNELS_DIR}/BeagleMetalFused_kernels.h")
endif()

# BUILD_SPECTRAL: BeagleMetalSpectral_kernels.h for hmsbeagle-metal-spectral, the strings of make_opencl_spectral_kernels.sh
if(BUILD_SPECTRAL)
    add_custom_command(
            OUTPUT "${METAL_KERNELS_DIR}/BeagleMetalSpectral_kernels.h"
            COMMAND "${METAL_KERNELS_DIR}/make_metal_kernels.sh" "${METAL_PYTHON3}" spectral
            WORKING_DIRECTORY "${METAL_KERNELS_DIR}"
            DEPENDS "${METAL_KERNELS_DIR}/kernelsAll.cu" "${METAL_KERNELS_DIR}/kernels4.cu"
                    "${METAL_KERNELS_DIR}/kernels4Derivatives.cu" "${METAL_KERNELS_DIR}/kernelsAdjoint4.cu"
                    "${METAL_KERNELS_DIR}/kernelsX.cu" "${METAL_KERNELS_DIR}/kernelsXDerivatives.cu"
                    "${METAL_KERNELS_DIR}/kernelsAdjoint.cu" "${METAL_KERNELS_DIR}/kernelsSpectralIfDef4.cu"
                    "${METAL_KERNELS_DIR}/kernelsSpectralIfDef.cu" "${METAL_KERNELS_DIR}/kernelsSpectralFused.cu"
                    "${CMAKE_CURRENT_SOURCE_DIR}/../GPUImplDefs.h"
                    "${METAL_KERNELS_DIR}/make_metal_kernels.sh" "${METAL_KERNELS_DIR}/metal_kernel_signatures.py"
            COMMENT "Building Metal spectral kernels"
            VERBATIM)
    add_custom_target(MetalSpectralKernels DEPENDS "${METAL_KERNELS_DIR}/BeagleMetalSpectral_kernels.h")
endif()

add_definitions(-DFW_METAL)

add_library(hmsbeagle-metal SHARED
        ../BeagleGPUImpl.h
        ../BeagleGPUImpl.hpp
        ../GPUImplDefs.h
        ../GPUImplHelper.cpp
        ../GPUImplHelper.h
        ../GPUInterfaceMetal.mm
        ../KernelLauncher.cpp
        ../KernelLauncher.h
        ../KernelResource.cpp
        ../KernelResource.h
        ../MetalPlugin.cpp
        ../MetalPlugin.h
        ../Precision.h
        )

add_dependencies(hmsbeagle-metal MetalKernels)

if(BUILD_FUSED)
    target_sources(hmsbeagle-metal PRIVATE ../BeagleGPUFusedImpl.h ../BeagleGPUFusedImpl.hpp)
    target_compile_definitions(hmsbeagle-metal PRIVATE BEAGLE_FUSED_KERNELS)
    add_dependencies(hmsbeagle-metal MetalFusedKernels)
endif()

set_source_files_properties(../GPUInterfaceMetal.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")

target_link_libraries(hmsbeagle-metal ${METAL_FRAMEWORK} ${FOUNDATION_FRAMEWORK})

install(TARGETS hmsbeagle-metal
    DESTINATION ${BEAGLE_INSTALL_DIR}
    COMPONENT metal
    )

SET_TARGET_PROPERTIES(hmsbeagle-metal
    PROPERTIES
    SOVERSION "${BEAGLE_PLUGIN_VERSION_EXTENDED}"
    SUFFIX "${BEAGLE_PLUGIN_SUFFIX}"
    )

target_compile_options(hmsbeagle-metal PRIVATE -fvisibility=hidden -fvisibility-inlines-hidden)

# BUILD_SPECTRAL: hmsbeagle-metal-spectral, the spectral implementation on Metal, as hmsbeagle-opencl-spectral
# (CMake_OpenCLSpectral): the same interface, compiled with BEAGLE_SPECTRAL_KERNELS
if(BUILD_SPECTRAL)
    add_library(hmsbeagle-metal-spectral SHARED
            ../BeagleGPUImpl.h
            ../BeagleGPUImpl.hpp
            ../BeagleGPUSpectralImpl.h
            ../BeagleGPUSpectralImpl.hpp
            ../GPUImplDefs.h
            ../GPUImplHelper.cpp
            ../GPUImplHelper.h
            ../GPUInterfaceMetal.mm
            ../KernelLauncher.cpp
            ../KernelLauncher.h
            ../KernelResource.cpp
            ../KernelResource.h
            ../MetalSpectralPlugin.cpp
            ../MetalSpectralPlugin.h
            ../Precision.h
            )
    add_dependencies(hmsbeagle-metal-spectral MetalSpectralKernels)
    target_compile_definitions(hmsbeagle-metal-spectral PRIVATE BEAGLE_SPECTRAL_KERNELS)
    if(BUILD_FUSED)
        target_compile_definitions(hmsbeagle-metal-spectral PRIVATE BEAGLE_SPECTRAL_FUSED)
    endif()
    target_link_libraries(hmsbeagle-metal-spectral ${METAL_FRAMEWORK} ${FOUNDATION_FRAMEWORK})
    install(TARGETS hmsbeagle-metal-spectral
        DESTINATION ${BEAGLE_INSTALL_DIR}
        COMPONENT metal_spectral
        )
    SET_TARGET_PROPERTIES(hmsbeagle-metal-spectral
        PROPERTIES
        SOVERSION "${BEAGLE_PLUGIN_VERSION_EXTENDED}"
        SUFFIX "${BEAGLE_PLUGIN_SUFFIX}"
        )
    target_compile_options(hmsbeagle-metal-spectral PRIVATE -fvisibility=hidden -fvisibility-inlines-hidden)
endif()
