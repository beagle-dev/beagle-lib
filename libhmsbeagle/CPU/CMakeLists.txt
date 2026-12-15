# The matrix products of the CPU implementations (BeagleCPUAdjointBatched.hpp: the batched adjoint gradient and
# beagleCalculateEdgeHessian) call a CBLAS: Accelerate on macOS; elsewhere MKL or OpenBLAS as BEAGLE_CPU_BLAS says,
# else plain loops. AUTO takes MKL on an Intel build host and OpenBLAS on any other, then the other one, then the
# loops; MKL or OPENBLAS must be found. MKL is its mkl_rt library (under MKLROOT or the default paths) or else one
# of FindBLAS's MKL layouts; OpenBLAS is FindBLAS's (the default paths; CMAKE_PREFIX_PATH adds others for both). Each
# header must declare that library's thread control, so that a reference CBLAS is not taken for either
function(beagle_find_mkl)
	# mkl_rt, MKL's single dynamic library, also under its versioned names only (as pip's mkl-devel installs it);
	# else FindBLAS's MKL layouts
	find_library(BEAGLE_MKL_RT_LIBRARY NAMES mkl_rt libmkl_rt.so.3 libmkl_rt.so.2 libmkl_rt.so.1
		HINTS ENV MKLROOT PATH_SUFFIXES lib lib/intel64)
	if(BEAGLE_MKL_RT_LIBRARY)
		set(BLAS_FOUND TRUE)
		set(BLAS_LIBRARIES ${BEAGLE_MKL_RT_LIBRARY} ${CMAKE_DL_LIBS})
		if(UNIX)
			list(APPEND BLAS_LIBRARIES m)
		endif()
	endif()
	foreach(vendor Intel10_64_dyn Intel10_64lp)
		if(NOT BLAS_FOUND)
			set(BLA_VENDOR ${vendor})
			find_package(BLAS QUIET)
		endif()
	endforeach()
	find_path(BEAGLE_MKL_INCLUDE_DIR mkl.h HINTS ENV MKLROOT PATH_SUFFIXES include include/mkl mkl)
	if(BLAS_FOUND AND BEAGLE_MKL_INCLUDE_DIR)
		include(CheckSymbolExists)
		set(CMAKE_REQUIRED_INCLUDES ${BEAGLE_MKL_INCLUDE_DIR})
		set(CMAKE_REQUIRED_LIBRARIES ${BLAS_LIBRARIES})
		unset(BEAGLE_MKL_WORKS CACHE) # checked again on every configure, so that an installation is seen
		check_symbol_exists(mkl_set_num_threads_local "mkl.h" BEAGLE_MKL_WORKS)
	endif()
	set(BEAGLE_MKL_WORKS ${BEAGLE_MKL_WORKS} PARENT_SCOPE)
	set(BEAGLE_MKL_LIBRARIES ${BLAS_LIBRARIES} PARENT_SCOPE)
endfunction()

function(beagle_find_openblas)
	set(BLA_VENDOR OpenBLAS)
	find_package(BLAS QUIET)
	find_path(BEAGLE_OPENBLAS_INCLUDE_DIR cblas.h
		PATH_SUFFIXES openblas openblas-pthread openblas-openmp x86_64-linux-gnu/openblas-pthread
		              x86_64-linux-gnu/openblas-openmp aarch64-linux-gnu/openblas-pthread)
	if(BLAS_FOUND AND BEAGLE_OPENBLAS_INCLUDE_DIR)
		include(CheckSymbolExists)
		set(CMAKE_REQUIRED_INCLUDES ${BEAGLE_OPENBLAS_INCLUDE_DIR})
		set(CMAKE_REQUIRED_LIBRARIES ${BLAS_LIBRARIES})
		unset(BEAGLE_OPENBLAS_WORKS CACHE) # checked again on every configure, so that an installation is seen
		check_symbol_exists(openblas_set_num_threads "cblas.h" BEAGLE_OPENBLAS_WORKS)
	endif()
	set(BEAGLE_OPENBLAS_WORKS ${BEAGLE_OPENBLAS_WORKS} PARENT_SCOPE)
	set(BEAGLE_OPENBLAS_LIBRARIES ${BLAS_LIBRARIES} PARENT_SCOPE)
endfunction()

set(BEAGLE_CPU_BLAS_USED NONE)
if(APPLE)
	message(STATUS "CPU matrix products: Accelerate")
elseif(NOT BEAGLE_CPU_BLAS STREQUAL "NONE")
	set(order ${BEAGLE_CPU_BLAS})
	if(BEAGLE_CPU_BLAS STREQUAL "AUTO")
		cmake_host_system_information(RESULT cpu QUERY PROCESSOR_DESCRIPTION)
		if(cpu MATCHES "Intel")
			set(order MKL OPENBLAS)
		else()
			set(order OPENBLAS MKL)
		endif()
		string(REPLACE ";" ", then " tried "${order}")
		message(STATUS "CPU matrix products: build host CPU \"${cpu}\", trying ${tried}")
	endif()
	foreach(library ${order})
		if(BEAGLE_CPU_BLAS_USED STREQUAL "NONE")
			if(library STREQUAL "MKL")
				beagle_find_mkl()
				if(BEAGLE_MKL_WORKS)
					set(BEAGLE_CPU_BLAS_USED MKL)
				endif()
			elseif(library STREQUAL "OPENBLAS")
				beagle_find_openblas()
				if(BEAGLE_OPENBLAS_WORKS)
					set(BEAGLE_CPU_BLAS_USED OPENBLAS)
				endif()
			else()
				message(FATAL_ERROR "BEAGLE_CPU_BLAS must be AUTO, MKL, OPENBLAS or NONE, not ${BEAGLE_CPU_BLAS}")
			endif()
		endif()
	endforeach()
	if(BEAGLE_CPU_BLAS_USED STREQUAL "NONE" AND NOT BEAGLE_CPU_BLAS STREQUAL "AUTO")
		message(FATAL_ERROR "BEAGLE_CPU_BLAS=${BEAGLE_CPU_BLAS}, but it was not found (set MKLROOT or CMAKE_PREFIX_PATH)")
	endif()
	if(BEAGLE_CPU_BLAS_USED STREQUAL "MKL")
		message(STATUS "CPU matrix products: MKL (${BEAGLE_MKL_LIBRARIES}; mkl.h in ${BEAGLE_MKL_INCLUDE_DIR})")
	elseif(BEAGLE_CPU_BLAS_USED STREQUAL "OPENBLAS")
		message(STATUS "CPU matrix products: OpenBLAS (${BEAGLE_OPENBLAS_LIBRARIES}; cblas.h in ${BEAGLE_OPENBLAS_INCLUDE_DIR})")
	else()
		message(STATUS "CPU matrix products: no MKL or OpenBLAS found, plain loops")
	endif()
endif()

function(beagle_cpu_blas target)
	if(APPLE)
		target_link_libraries(${target} "-framework Accelerate")
		target_compile_definitions(${target} PRIVATE BEAGLE_HAVE_ACCELERATE)
	elseif(BEAGLE_CPU_BLAS_USED STREQUAL "MKL")
		target_link_libraries(${target} ${BEAGLE_MKL_LIBRARIES})
		target_include_directories(${target} PRIVATE ${BEAGLE_MKL_INCLUDE_DIR})
		target_compile_definitions(${target} PRIVATE BEAGLE_HAVE_MKL)
	elseif(BEAGLE_CPU_BLAS_USED STREQUAL "OPENBLAS")
		target_link_libraries(${target} ${BEAGLE_OPENBLAS_LIBRARIES})
		target_include_directories(${target} PRIVATE ${BEAGLE_OPENBLAS_INCLUDE_DIR})
		target_compile_definitions(${target} PRIVATE BEAGLE_HAVE_OPENBLAS)
	endif()
endfunction()

add_library(hmsbeagle-cpu SHARED
        BeagleCPU4StateImpl.h
        BeagleCPU4StateImpl.hpp
        BeagleCPUImpl.h
        BeagleCPUImpl.hpp
        ../HessianTopology.cpp
        ../HessianTopology.h
        BeagleCPUPlugin.cpp
        BeagleCPUPlugin.h
        EigenDecomposition.h
        EigenDecompositionCube.h
        EigenDecompositionCube.hpp
        EigenDecompositionSquare.h
        EigenDecompositionSquare.hpp
        Precision.h
        SSEDefinitions.h
        BeagleCPUAdjointBatched.hpp
        BeagleCPUMtbd.hpp
        )
beagle_cpu_blas(hmsbeagle-cpu)

install(TARGETS hmsbeagle-cpu
    DESTINATION ${BEAGLE_INSTALL_DIR}
    COMPONENT cpu
    )

SET_TARGET_PROPERTIES(hmsbeagle-cpu
    PROPERTIES
    SOVERSION "${BEAGLE_PLUGIN_VERSION_EXTENDED}"
	SUFFIX "${BEAGLE_PLUGIN_SUFFIX}"
    )

if(NOT MSVC)
	target_compile_options(hmsbeagle-cpu PRIVATE -fvisibility=hidden -fvisibility-inlines-hidden)
endif(NOT MSVC)

if(BUILD_SSE)
add_library(hmsbeagle-cpu-sse SHARED
        BeagleCPU4StateSSEImpl.h
        BeagleCPU4StateSSEImpl.hpp
        BeagleCPU4StateImpl.h
        BeagleCPU4StateImpl.hpp
        BeagleCPUSSEImpl.h
        BeagleCPUSSEImpl.hpp
        BeagleCPUImpl.h
        BeagleCPUImpl.hpp
        ../HessianTopology.cpp
        ../HessianTopology.h
        BeagleCPUSSEPlugin.cpp
        BeagleCPUSSEPlugin.h
        EigenDecomposition.h
        EigenDecompositionCube.h
        EigenDecompositionCube.hpp
        EigenDecompositionSquare.h
        EigenDecompositionSquare.hpp
        Precision.h
        SSEDefinitions.h
        SSEKernels.h
        BeagleCPUAdjointSSE.h
        BeagleCPUAdjointSSE.hpp
        BeagleCPUAdjointBatched.hpp
        BeagleCPUMtbd.hpp
        BeagleCPUAdjoint4StateSSE.h
        BeagleCPUAdjoint4StateSSE.hpp
        )

beagle_cpu_blas(hmsbeagle-cpu-sse)

install(TARGETS hmsbeagle-cpu-sse
	DESTINATION ${BEAGLE_INSTALL_DIR}
	COMPONENT cpu_sse
    )

SET_TARGET_PROPERTIES(hmsbeagle-cpu-sse
    PROPERTIES
    SOVERSION "${BEAGLE_PLUGIN_VERSION_EXTENDED}"
	SUFFIX "${BEAGLE_PLUGIN_SUFFIX}"
    )

if(NOT MSVC)
	target_compile_options(hmsbeagle-cpu-sse PRIVATE -fvisibility=hidden -fvisibility-inlines-hidden)
endif(NOT MSVC)
endif(BUILD_SSE)

if(BUILD_SPECTRAL)
add_library(hmsbeagle-cpu-spectral SHARED
        BeagleCPUSpectralImpl.h
        BeagleCPUSpectralImpl.hpp
        ../HessianTopology.cpp
        ../HessianTopology.h
        BeagleCPUSpectralPlugin.cpp
        BeagleCPUSpectralPlugin.h
        BeagleCPUSpectralSSEImpl.h
        BeagleCPUSpectralSSEImpl.hpp
        BeagleCPU4StateSpectralSSEImpl.h
        BeagleCPU4StateSpectralSSEImpl.hpp
        SSEDefinitions.h
        SSEKernels.h
        BeagleCPUAdjointSSE.h
        BeagleCPUAdjointSSE.hpp
        BeagleCPUAdjoint4StateSSE.h
        BeagleCPUAdjoint4StateSSE.hpp
        EigenDecomposition.h
        EigenDecompositionSpectral.h
        EigenDecompositionSpectral.hpp
        AdjointMethods.h
        AdjointMethods.hpp
        BeagleCPUAdjointBatched.hpp
        BeagleCPUMtbd.hpp
        Precision.h
        )

beagle_cpu_blas(hmsbeagle-cpu-spectral)
        
# target_compile_options(hmsbeagle-cpu-spectral PRIVATE
#     -fno-math-errno      # safe: no errno for math funcs
#     -fno-trapping-math   # safe: assumes FP exceptions don't trap
#     )        
#     
# target_compile_options(hmsbeagle-cpu-spectral PRIVATE
#     -Rpass=loop-vectorize          # shows vectorized loops
#     -Rpass-missed=loop-vectorize   # shows WHY a loop was skipped
#     -Rpass-analysis=loop-vectorize # detailed analysis
# 	)    

install(TARGETS hmsbeagle-cpu-spectral
	DESTINATION ${BEAGLE_INSTALL_DIR}
	COMPONENT cpu_spectral
    )

SET_TARGET_PROPERTIES(hmsbeagle-cpu-spectral
    PROPERTIES
    SOVERSION "${BEAGLE_PLUGIN_VERSION_EXTENDED}"
	SUFFIX "${BEAGLE_PLUGIN_SUFFIX}"
    )

if(NOT MSVC)
	target_compile_options(hmsbeagle-cpu-spectral PRIVATE -fvisibility=hidden -fvisibility-inlines-hidden)
endif(NOT MSVC)
endif(BUILD_SPECTRAL)

if(BUILD_HIERARCHICAL)
add_library(hmsbeagle-cpu-hierarchical SHARED
        BeagleCPUHierarchicalImpl.h
        BeagleCPUHierarchicalImpl.hpp
        BeagleCPUHierarchicalPlugin.cpp
        BeagleCPUHierarchicalPlugin.h
        HierarchicalMethods.h
        HierarchicalMethods.hpp
        HierarchicalShapes.h
        EigenDecomposition.h
        Precision.h
        ../HessianTopology.cpp
        ../HessianTopology.h
        )

install(TARGETS hmsbeagle-cpu-hierarchical
	DESTINATION ${BEAGLE_INSTALL_DIR}
	COMPONENT cpu_hierarchical
    )

SET_TARGET_PROPERTIES(hmsbeagle-cpu-hierarchical
    PROPERTIES
    SOVERSION "${BEAGLE_PLUGIN_VERSION_EXTENDED}"
	SUFFIX "${BEAGLE_PLUGIN_SUFFIX}"
    )

target_compile_options(hmsbeagle-cpu-hierarchical PRIVATE -fvisibility=hidden -fvisibility-inlines-hidden -fno-strict-aliasing)
endif(BUILD_HIERARCHICAL)

if(BUILD_OPENMP)
	add_subdirectory("CMake_OpenMP")
endif(BUILD_OPENMP)
