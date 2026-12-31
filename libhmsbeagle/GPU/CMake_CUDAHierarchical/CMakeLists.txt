
include_directories(
        ${CUDA_INCLUDE_DIRS}
)

add_definitions(-DCUDA)

link_directories(${CUDA_TOOLKIT_ROOT_DIR}/lib
     ${CUDA_TOOLKIT_ROOT_DIR}/lib/x64
     ${CUDA_TOOLKIT_ROOT_DIR}/lib64
     ${CUDA_TOOLKIT_ROOT_DIR}/lib64/stubs # libcuda.so stub, for building without an NVIDIA driver
     )

set(NVCC "${CUDA_TOOLKIT_ROOT_DIR}/bin/nvcc")
set(NVCCFLAGS "-O3 -Wno-deprecated-gpu-targets -ccbin ${CMAKE_CXX_COMPILER} -m64 -D_POSIX_C_SOURCE -std=c++11")
set(NVCC_INC "-I${CMAKE_SOURCE_DIR}")
set(CMD_NAME make_cuda_hierarchical_kernels.sh)

add_custom_command(
        OUTPUT ${CMAKE_CURRENT_SOURCE_DIR}/../kernels/BeagleCUDAHierarchical_kernels.h
        COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/../kernels/${CMD_NAME} ${NVCC} "${NVCCFLAGS}" "${NVCC_INC}"
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../kernels
        DEPENDS
            "../kernels/${CMD_NAME}"
            "../kernels/kernels4.cu"
            "../kernels/kernels4Derivatives.cu"
            "../kernels/kernelsX.cu"
            "../kernels/kernelsXDerivatives.cu"
            "../kernels/kernelsAdjoint4.cu"
            "../kernels/kernelsAdjoint.cu"
            "../kernels/kernelsAll.cu"
            "../kernels/kernelsHierarchical.cu"
            "../GPUImplDefs.h"
            "../HierarchicalGPUDefs.h"
        COMMENT "Building CUDA hierarchical kernels"
        VERBATIM)

add_custom_target(CudaHierarchicalKernels DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/../kernels/BeagleCUDAHierarchical_kernels.h)

add_library(hmsbeagle-cuda-hierarchical SHARED
        ../BeagleGPUImpl.h
        ../BeagleGPUImpl.hpp
        ../../HessianTopology.cpp
        ../../HessianTopology.h
        ../BeagleGPUHierarchicalImpl.h
        ../BeagleGPUHierarchicalImpl.hpp
        ../GPUImplDefs.h
        ../HierarchicalGPUDefs.h
        ../GPUImplHelper.cpp
        ../GPUImplHelper.h
        ../GPUInterfaceCUDA.cpp
        ../KernelLauncher.cpp
        ../KernelLauncher.h
        ../KernelResource.cpp
        ../KernelResource.h
        ../CUDAHierarchicalPlugin.cpp
        ../CUDAHierarchicalPlugin.h
        ../Precision.h
        )

add_dependencies(hmsbeagle-cuda-hierarchical CudaHierarchicalKernels)

target_compile_definitions(hmsbeagle-cuda-hierarchical PRIVATE BEAGLE_HIERARCHICAL_KERNELS)

target_link_libraries(hmsbeagle-cuda-hierarchical cuda ${CUDA_LIBRARIES})

install(TARGETS hmsbeagle-cuda-hierarchical
    DESTINATION ${BEAGLE_INSTALL_DIR}
    COMPONENT cuda_hierarchical
    )

SET_TARGET_PROPERTIES(hmsbeagle-cuda-hierarchical
    PROPERTIES
    SOVERSION "${BEAGLE_PLUGIN_VERSION_EXTENDED}"
    SUFFIX "${BEAGLE_PLUGIN_SUFFIX}"
    )

if(NOT MSVC)
	target_compile_options(hmsbeagle-cuda-hierarchical PRIVATE -fvisibility=hidden -fvisibility-inlines-hidden)
endif(NOT MSVC)
