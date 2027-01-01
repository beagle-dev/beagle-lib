if(WIN32)
	add_definitions(-D_USE_MATH_DEFINES) # M_PI from MSVC's <cmath>
endif(WIN32)

add_executable(hmctest
        hmctest/hmctest.cpp)

add_executable(hmctest5
		hmctest/hmctest5.cpp)

add_executable(adjointtest4
		hmctest/adjointtest4.cpp)

add_executable(adjointbench
		hmctest/adjointbench.cpp)

add_executable(prunebench
		hmctest/prunebench.cpp)

add_executable(tensorcores_4_state
		tensor_cores/test_4_state.cpp)

add_executable(tensorcores_4_state_postOrder
		tensor_cores/test_4_state_postOrder.cpp)

add_executable(tensorcores_X_state
		tensor_cores/test_X_state.cpp)

add_executable(tensorcores_X_state_postOrder
		tensor_cores/test_X_state_postOrder.cpp)

add_executable(test_plugin
		tensor_cores/test_plugin.cpp)

#add_executable(hmcGaptest
#    	hmctest/hmcGapTest.cpp)

#add_executable(tinytest
#        tinytest/tinytest.cpp)

#add_executable(hmctestMedium
#        hmctest/hmctestMedium.cpp)

#add_executable(genomictest
#        genomictest/genomictest.cpp
#        genomictest/linalg.cpp
#        genomictest/linalg.h
#        )

add_executable(synthetictest
		synthetictest/synthetictest.cpp
		synthetictest/linalg.cpp
		synthetictest/linalg.h
		)

#add_executable(complextest
#        complextest/complextest.cpp)
if(BEAGLE_BENCHMARK)
#	list(APPEND BENCHMARK_LIBS nvidia-ml) # Needed for nvml.h
endif()

target_link_libraries(hmctest
	hmsbeagle
#	hmsbeagle-cpu-sse
	hmsbeagle-cpu
	${BENCHMARK_LIBS}
	${CMAKE_DL_LIBS})

if(BUILD_SSE)
	target_link_libraries(hmctest hmsbeagle-cpu-sse)
endif(BUILD_SSE)

target_link_libraries(hmctest5
	hmsbeagle
	hmsbeagle-cpu
	${BENCHMARK_LIBS}
	${CMAKE_DL_LIBS})
if(BUILD_SSE)
	target_link_libraries(hmctest5 hmsbeagle-cpu-sse)
endif(BUILD_SSE)

target_link_libraries(adjointtest4
	hmsbeagle
	hmsbeagle-cpu
	${BENCHMARK_LIBS}
	${CMAKE_DL_LIBS})

target_link_libraries(adjointbench
	hmsbeagle
	hmsbeagle-cpu
	${BENCHMARK_LIBS}
	${CMAKE_DL_LIBS})

target_link_libraries(prunebench
	hmsbeagle
	hmsbeagle-cpu
	${BENCHMARK_LIBS}
	${CMAKE_DL_LIBS})


target_link_libraries(synthetictest
		hmsbeagle
#		hmsbeagle-cpu-sse
		hmsbeagle-cpu
		${BENCHMARK_LIBS}
		${CMAKE_DL_LIBS})
if(BUILD_SSE)
	target_link_libraries(synthetictest hmsbeagle-cpu-sse)
endif(BUILD_SSE)

if(BUILD_SSE)
	target_link_libraries(hmctest
		hmsbeagle-cpu-sse)
		
	target_link_libraries(synthetictest
		hmsbeagle-cpu-sse)		
endif(BUILD_SSE)

add_test(hmctest hmctest)

# beagleUpdatePrePartialsByPartition (3 arguments, BOTTOM) and its _v5 against the whole-pattern pre-order updates on
# the CPU; written in C, so that it also compiles beagle.h as C
add_executable(prepartialstest
		prepartialstest/prepartialstest.c)
target_link_libraries(prepartialstest
		hmsbeagle
		hmsbeagle-cpu
		${CMAKE_DL_LIBS})
add_test(prepartialstest prepartialstest)

# oracle references for the branch-length Hessian on the CPU classes (host brute force, finite differences, exact
# diagonal, and the Hessian algorithm run on the stored buffers); exit 77 = skipped (no CPU instance)
add_executable(hessiantest hessiantest/hessiantest.cpp)
target_link_libraries(hessiantest hmsbeagle hmsbeagle-cpu ${CMAKE_DL_LIBS})
if(BUILD_SSE)
	target_link_libraries(hessiantest hmsbeagle-cpu-sse)
	target_compile_definitions(hessiantest PRIVATE HESSIANTEST_HAVE_SSE)
endif(BUILD_SSE)
add_test(hessiantest hessiantest)
set_tests_properties(hessiantest PROPERTIES SKIP_RETURN_CODE 77)
if(BUILD_OPENCL OR BUILD_CUDA)
	# the GPU entry point's contract on resource 1 (GPU_HESSIAN_PROPOSAL P0); skipped without a double-precision GPU
	add_test(hessiantest-gpu hessiantest --gpu 1)
	set_tests_properties(hessiantest-gpu PROPERTIES SKIP_RETURN_CODE 77)
endif(BUILD_OPENCL OR BUILD_CUDA)

# the 9-integer BASTA _v5 functions and the population-size buffers against the 8-integer BASTA functions on the CPU
# (and with --gpu, below, on a GPU); written in C, so that it also compiles BastaOperation_v5 as C
add_executable(bastav5test
		bastav5test/bastav5test.c)
set_target_properties(bastav5test PROPERTIES C_STANDARD 99)
target_link_libraries(bastav5test
		hmsbeagle
		hmsbeagle-cpu
		${CMAKE_DL_LIBS})
if(NOT WIN32)
	target_link_libraries(bastav5test m)
endif(NOT WIN32)
add_test(bastav5test bastav5test)
if(BUILD_OPENCL OR BUILD_CUDA)
	# the forward pass and log likelihood on GPU resource 1, skipped without a GPU. Not with BEAGLE_DEBUG_OPENCL_ALIGN:
	# the BASTA operation queue (8-integer and _v5) addresses transition matrices S * S apart, not at the padded stride
	# of the matrix pool, so with padded matrices both log likelihoods are NaN
	add_test(bastav5test-gpu bastav5test --gpu 1)
	set_tests_properties(bastav5test-gpu PROPERTIES SKIP_RETURN_CODE 77)
endif(BUILD_OPENCL OR BUILD_CUDA)

# setTransitionMatrices, getTransitionMatrix, convolve and transpose on a GPU against the CPU; skipped without a GPU
add_executable(gpumatrixtest
		gpumatrixtest/gpumatrixtest.cpp)
target_link_libraries(gpumatrixtest
		hmsbeagle
		hmsbeagle-cpu
		${CMAKE_DL_LIBS})
if(BUILD_OPENCL)
	add_test(gpumatrixtest gpumatrixtest)
	set_tests_properties(gpumatrixtest PROPERTIES SKIP_RETURN_CODE 77)
endif(BUILD_OPENCL)

if(BUILD_SPECTRAL)
    add_executable(openclspectraltest
            openclspectraltest/openclspectraltest.cpp)
    target_link_libraries(openclspectraltest
            hmsbeagle
            hmsbeagle-cpu
            hmsbeagle-cpu-spectral
            ${CMAKE_DL_LIBS})
    add_test(openclspectraltest openclspectraltest)

    add_executable(spectralcomplextest
            spectraltest/spectralcomplextest.cpp)
    target_link_libraries(spectralcomplextest
            hmsbeagle
            hmsbeagle-cpu
            hmsbeagle-cpu-spectral
            ${CMAKE_DL_LIBS})
    add_test(spectralcomplextest spectralcomplextest)

    # the flags at bit 31 and above are 64-bit, from C (so beagle.h must compile as C), and reach the CPU resource
    # and instances without truncation or sign extension; see flagbitstest/flagbitstest.c
    add_executable(flagbitstest
            flagbitstest/flagbitstest.c)
    set_target_properties(flagbitstest PROPERTIES C_STANDARD 99)
    target_link_libraries(flagbitstest
            hmsbeagle
            hmsbeagle-cpu
            hmsbeagle-cpu-spectral
            ${CMAKE_DL_LIBS})
    add_test(flagbitstest flagbitstest)

    # every GPU spectral kernel against CPU spectral; skipped (77) without a GPU resource that offers spectral
    add_executable(gpuspectraltest
            spectraltest/gpuspectraltest.cpp)
    target_link_libraries(gpuspectraltest
            hmsbeagle
            hmsbeagle-cpu
            hmsbeagle-cpu-spectral
            ${CMAKE_DL_LIBS})
    add_test(gpuspectraltest gpuspectraltest)
    set_tests_properties(gpuspectraltest PROPERTIES SKIP_RETURN_CODE 77)
    add_test(gpudensetest gpuspectraltest --dense)
    add_test(gpudensetest-fused gpuspectraltest --dense --fused)
    set_tests_properties(gpudensetest gpudensetest-fused PROPERTIES SKIP_RETURN_CODE 77)

    # the small entries of short branches' transition probabilities, on every resource
    add_executable(shortbranchtest
            spectraltest/shortbranchtest.cpp)
    target_link_libraries(shortbranchtest
            hmsbeagle
            hmsbeagle-cpu
            hmsbeagle-cpu-spectral
            ${CMAKE_DL_LIBS})
    add_test(shortbranchtest shortbranchtest)

    # spectral adjoint gradients against finite differences on the CPU (17 and 56 states), and on a GPU against the CPU
    target_link_libraries(adjointtest4 hmsbeagle-cpu-spectral)
    add_test(adjointtest4 adjointtest4 --all)
    if(BUILD_OPENCL OR BUILD_CUDA)
        add_test(adjointtest4-gpu adjointtest4 --gpu 1 --all)
        set_tests_properties(adjointtest4-gpu PROPERTIES SKIP_RETURN_CODE 77)
    endif(BUILD_OPENCL OR BUILD_CUDA)
    if(BUILD_OPENCL)
        # the model at eigen index 1, so the adjoint reaches the eigen-indexed offsets of its pools; a
        # BEAGLE_DEBUG_MEMORY build also pads every sub-buffer, as AMD and Intel OpenCL do
        add_test(adjointtest4-gpu-eigenindex adjointtest4 --gpu 1 --all --eigenindex 1)
        set_tests_properties(adjointtest4-gpu-eigenindex PROPERTIES SKIP_RETURN_CODE 77)
        if(BEAGLE_DEBUG_MEMORY)
            set_tests_properties(adjointtest4-gpu-eigenindex PROPERTIES ENVIRONMENT BEAGLE_DEBUG_OPENCL_ALIGN=128)
        endif(BEAGLE_DEBUG_MEMORY)
        # pre-order with PREORDER_TRANSPOSE_AUTO and edge derivatives on a GPU; skipped without one
        add_test(hmctest5-gpu hmctest5 --gpu 1)
        set_tests_properties(hmctest5-gpu PROPERTIES SKIP_RETURN_CODE 77)
    endif(BUILD_OPENCL)

    # dense matrices on GPU spectral (pool allocated by the first dense write) against CPU spectral; skipped without
    # a GPU
    add_executable(gpuspectraldensetest
            spectraltest/gpuspectraldensetest.cpp)
    target_link_libraries(gpuspectraldensetest
            hmsbeagle
            hmsbeagle-cpu
            hmsbeagle-cpu-spectral
            ${CMAKE_DL_LIBS})
    if(BUILD_OPENCL OR BUILD_CUDA)
        add_test(gpuspectraldensetest gpuspectraldensetest)
        set_tests_properties(gpuspectraldensetest PROPERTIES SKIP_RETURN_CODE 77)
    endif(BUILD_OPENCL OR BUILD_CUDA)

    # standard vs spectral timings; see spectraltest/spectral_benchmark.py
    add_executable(spectralbench
            spectraltest/spectralbench.cpp)
    target_link_libraries(spectralbench
            hmsbeagle
            hmsbeagle-cpu
            hmsbeagle-cpu-spectral
            ${CMAKE_DL_LIBS})
    if(BUILD_SSE)
        target_link_libraries(spectralbench hmsbeagle-cpu-sse)
    endif(BUILD_SSE)
endif(BUILD_SPECTRAL)

if(BUILD_HIERARCHICAL)
    add_executable(hratetest
            hratetest/hratetest.cpp)
    target_link_libraries(hratetest
            hmsbeagle
            hmsbeagle-cpu
            hmsbeagle-cpu-hierarchical
            ${CMAKE_DL_LIBS})
    add_test(hratetest hratetest)
    add_test(hratetest-double hratetest --double)
    add_test(hratetest-states hratetest --states)
    add_test(hratetest-threads hratetest --threads 8)
    add_test(hratetest-scaling hratetest --scaling manual)
    add_test(hratetest-highstates hratetest --highstates)
    add_test(hratetest-kappa hratetest --kappa 2 --double)
    add_executable(hratelayouttest
            hratetest/hratelayouttest.cpp
            ../libhmsbeagle/HessianTopology.cpp) # the test instantiates BeagleCPUImpl, whose calculateEdgeHessian uses it
    target_link_libraries(hratelayouttest
            hmsbeagle
            hmsbeagle-cpu
            hmsbeagle-cpu-hierarchical
            ${CMAKE_DL_LIBS})
    add_test(hratelayouttest hratelayouttest)
    add_executable(hratelargetest
            hratetest/hratelargetest.cpp)
    target_link_libraries(hratelargetest
            hmsbeagle
            hmsbeagle-cpu
            hmsbeagle-cpu-hierarchical
            ${CMAKE_DL_LIBS})
    add_test(hratelargetest hratelargetest)
    add_executable(hrategrowthtest
            hratetest/hrategrowthtest.cpp)
    target_link_libraries(hrategrowthtest
            hmsbeagle
            hmsbeagle-cpu
            hmsbeagle-cpu-hierarchical
            ${CMAKE_DL_LIBS})
    add_test(hrategrowthtest hrategrowthtest)
    add_executable(hrateaggregationtest
            hratetest/hrateaggregationtest.cpp
            ../libhmsbeagle/HessianTopology.cpp) # the test instantiates BeagleCPUImpl, whose calculateEdgeHessian uses it
    target_link_libraries(hrateaggregationtest
            hmsbeagle
            hmsbeagle-cpu
            hmsbeagle-cpu-hierarchical
            ${CMAKE_DL_LIBS})
    add_test(hrateaggregationtest hrateaggregationtest)
    add_test(hrateaggregationtest-ungrouped hrateaggregationtest)
    set_tests_properties(hrateaggregationtest-ungrouped PROPERTIES ENVIRONMENT "BEAGLE_HRATE_AGGREGATE_GROUP_MIN=1000000")
    add_executable(hrateblocktest
            hratetest/hrateblocktest.cpp)
    add_test(hrateblocktest hrateblocktest)
    add_executable(hrateblockapitest
            hratetest/hrateblockapitest.cpp)
    target_link_libraries(hrateblockapitest
            hmsbeagle
            hmsbeagle-cpu
            hmsbeagle-cpu-hierarchical
            ${CMAKE_DL_LIBS})
    add_test(hrateblockapitest hrateblockapitest)
    add_executable(hratebundletest
            hratetest/hratebundletest.cpp)
    target_link_libraries(hratebundletest
            hmsbeagle
            hmsbeagle-cpu
            hmsbeagle-cpu-hierarchical
            ${CMAKE_DL_LIBS})
    add_test(hratebundletest hratebundletest)
    add_executable(hratepruningtest
            hratetest/hratepruningtest.cpp)
    target_link_libraries(hratepruningtest
            hmsbeagle
            hmsbeagle-cpu
            hmsbeagle-cpu-hierarchical
            ${CMAKE_DL_LIBS})
    add_test(hratepruningtest hratepruningtest)
    foreach(HRATE_KERNEL tiled dense fused)
        add_test(hratepruningtest-${HRATE_KERNEL} hratepruningtest)
        set_property(TEST hratepruningtest-${HRATE_KERNEL} PROPERTY ENVIRONMENT "BEAGLE_HRATE_KERNEL=${HRATE_KERNEL}")
        add_test(hratebundletest-${HRATE_KERNEL} hratebundletest)
        set_property(TEST hratebundletest-${HRATE_KERNEL} PROPERTY ENVIRONMENT "BEAGLE_HRATE_KERNEL=${HRATE_KERNEL}")
        add_test(hratetest-states-${HRATE_KERNEL} hratetest --states)
        set_property(TEST hratetest-states-${HRATE_KERNEL} PROPERTY ENVIRONMENT "BEAGLE_HRATE_KERNEL=${HRATE_KERNEL}")
    endforeach()
    add_test(hratepruningtest-shape4 hratepruningtest)
    set_property(TEST hratepruningtest-shape4 PROPERTY ENVIRONMENT "BEAGLE_HRATE_SHAPE_MAX=4")
    add_test(hratepruningtest-aggregate hratepruningtest)
    set_property(TEST hratepruningtest-aggregate PROPERTY ENVIRONMENT "BEAGLE_HRATE_AGGREGATE=1")
    add_test(hratepruningtest-aggregate-lane4 hratepruningtest)
    set_property(TEST hratepruningtest-aggregate-lane4 PROPERTY ENVIRONMENT
                 "BEAGLE_HRATE_AGGREGATE=1;BEAGLE_HRATE_BLOCKS=0")
    add_test(hratebundletest-shape4 hratebundletest)
    set_property(TEST hratebundletest-shape4 PROPERTY ENVIRONMENT "BEAGLE_HRATE_SHAPE_MAX=4")
    foreach(HRATE_BUDGET 0 2000)
        add_test(hratepruningtest-fused-budget-${HRATE_BUDGET} hratepruningtest)
        set_property(TEST hratepruningtest-fused-budget-${HRATE_BUDGET} PROPERTY ENVIRONMENT
                     "BEAGLE_HRATE_KERNEL=fused;BEAGLE_HRATE_TABLE_BUDGET=${HRATE_BUDGET}")
    endforeach()
    add_executable(hratebench
            hratetest/hratebench.cpp)
    target_link_libraries(hratebench
            hmsbeagle
            hmsbeagle-cpu
            hmsbeagle-cpu-hierarchical
            ${CMAKE_DL_LIBS})
    if(BUILD_SSE)
        target_link_libraries(hratebench hmsbeagle-cpu-sse)
    endif(BUILD_SSE)
    if(APPLE)
        target_link_libraries(hratebench "-framework Accelerate")
        target_compile_definitions(hratebench PRIVATE ACCELERATE_NEW_LAPACK)
    elseif(HRATEBENCH_LAPACK)
        target_link_libraries(hratebench ${HRATEBENCH_LAPACK})
        target_compile_definitions(hratebench PRIVATE HRATEBENCH_LAPACK)
    endif()
    add_test(hratebench-smoke hratebench --states 17 --patterns 1008 --tips 8 --budget 0.2 --minreps 2 --check)
    add_test(hratebench-smoke-standard hratebench --impl standard --vector none --states 17 --patterns 1008 --tips 8 --budget 0.2 --minreps 2)
    add_test(hratebench-single-vs-double-4 hratebench --precision single --states 4 --patterns 1008 --tips 8 --budget 0.2 --minreps 2 --check)
    add_test(hratebench-single-vs-double-17 hratebench --precision single --states 17 --patterns 1008 --tips 8 --budget 0.2 --minreps 2 --check)
    add_test(hratebench-fused-smoke hratebench --kernel fused --states 17 --patterns 1008 --tips 8 --budget 0.2 --minreps 2 --check)
    add_test(hratebench-fused-states hratebench --kernel fused --tipdata states --states 20 --patterns 1003 --tips 8 --budget 0.2 --minreps 2 --check)
    add_test(hratebench-fused-scaling hratebench --kernel fused --scaling always --states 20 --patterns 1003 --tips 8 --budget 0.2 --minreps 2 --check)
    add_test(hratebench-fused-single-4 hratebench --kernel fused --precision single --states 4 --patterns 1008 --tips 8 --budget 0.2 --minreps 2 --check)
    add_executable(hrategputest
            hratetest/hrategputest.cpp)
    target_link_libraries(hrategputest
            hmsbeagle)
    if(TARGET hmsbeagle-cuda-hierarchical)
        get_target_property(HRATE_GPU_PLUGIN_DIR hmsbeagle-cuda-hierarchical BINARY_DIR)
        add_test(hratetest-gpu hratetest --gpu 1)
        add_test(hratetest-gpu-double hratetest --gpu 1 --double)
        add_test(hratetest-gpu-states hratetest --gpu 1 --states --double)
        add_test(hratetest-gpu-scaling hratetest --gpu 1 --scaling manual)
        add_test(hratelayouttest-gpu hratelayouttest --gpu 1)
        add_test(hratebundletest-gpu hratebundletest --gpu 1)
        set(HRATE_GPU_TESTS hratetest-gpu hratetest-gpu-double hratetest-gpu-states hratetest-gpu-scaling
            hratelayouttest-gpu hratebundletest-gpu)
        add_test(hratelargetest-gpu hratelargetest --gpu 1)
        list(APPEND HRATE_GPU_TESTS hratelargetest-gpu)
        foreach(PART RANGE 5)
            add_test(hrategputest-${PART} hrategputest --gpu 1 --part ${PART}/6)
            list(APPEND HRATE_GPU_TESTS hrategputest-${PART})
        endforeach()
        foreach(PART RANGE 15)
            add_test(hratepruningtest-gpu-${PART} hratepruningtest --gpu 1 --part ${PART}/16)
            list(APPEND HRATE_GPU_TESTS hratepruningtest-gpu-${PART})
        endforeach()
        set_tests_properties(${HRATE_GPU_TESTS} PROPERTIES SKIP_RETURN_CODE 77 LABELS hrate-gpu ENVIRONMENT
            "DYLD_LIBRARY_PATH=${HRATE_GPU_PLUGIN_DIR};LD_LIBRARY_PATH=${HRATE_GPU_PLUGIN_DIR}")
    endif()
endif(BUILD_HIERARCHICAL)

if(BUILD_SSE)
    # SIMD CPU implementations against their scalar counterparts
    add_executable(simdtest
            simdtest/simdtest.cpp)
    target_link_libraries(simdtest
            hmsbeagle
            hmsbeagle-cpu
            hmsbeagle-cpu-sse
            ${CMAKE_DL_LIBS})
    if(BUILD_SPECTRAL)
        target_link_libraries(simdtest hmsbeagle-cpu-spectral)
    endif(BUILD_SPECTRAL)
    add_test(simdtest simdtest)
endif(BUILD_SSE)

if(BUILD_SSE AND BUILD_SPECTRAL)
    # spectral dense matrix storage (written on demand) against the standard SSE implementation
    add_executable(spectraldensetest
            spectraltest/spectraldensetest.cpp)
    target_link_libraries(spectraldensetest
            hmsbeagle
            hmsbeagle-cpu
            hmsbeagle-cpu-sse
            hmsbeagle-cpu-spectral
            ${CMAKE_DL_LIBS})
    add_test(spectraldensetest spectraldensetest)

    # BEAGLE_INDEX_CHECKS rejects out-of-range buffer indices; without the option the test exits 77 (skipped)
    add_executable(indexchecktest
            indexchecktest/indexchecktest.cpp)
    target_link_libraries(indexchecktest
            hmsbeagle
            hmsbeagle-cpu
            hmsbeagle-cpu-sse
            hmsbeagle-cpu-spectral
            ${CMAKE_DL_LIBS})
    add_test(indexchecktest indexchecktest)
    set_tests_properties(indexchecktest PROPERTIES SKIP_RETURN_CODE 77)

    # beagleEnsureBufferCounts: instances grown in steps against instances created at the final counts
    add_executable(buffergrowthtest
            buffergrowthtest/buffergrowthtest.cpp)
    target_link_libraries(buffergrowthtest
            hmsbeagle
            hmsbeagle-cpu
            hmsbeagle-cpu-sse
            hmsbeagle-cpu-spectral
            ${CMAKE_DL_LIBS})
    add_test(buffergrowthtest buffergrowthtest)
    if(BUILD_OPENCL OR BUILD_CUDA)
        # its GPU axis on resource 1, skipped without a GPU; a BEAGLE_DEBUG_MEMORY build also checks the counters and
        # forces allocations to fail, with every sub-buffer padded, as AMD and Intel OpenCL do
        add_test(buffergrowthtest-gpu buffergrowthtest --gpu 1)
        set_tests_properties(buffergrowthtest-gpu PROPERTIES SKIP_RETURN_CODE 77)
        if(BEAGLE_DEBUG_MEMORY)
            set_tests_properties(buffergrowthtest-gpu PROPERTIES ENVIRONMENT BEAGLE_DEBUG_OPENCL_ALIGN=128)
        endif(BEAGLE_DEBUG_MEMORY)
    endif(BUILD_OPENCL OR BUILD_CUDA)

    # SCALING_ALWAYS with pattern partitions against an unscaled instance: by-partition operations add their own
    # partition's scale factors only
    add_executable(partitionscaletest
            partitionscaletest/partitionscaletest.cpp)
    target_link_libraries(partitionscaletest
            hmsbeagle
            hmsbeagle-cpu
            hmsbeagle-cpu-sse
            hmsbeagle-cpu-spectral
            ${CMAKE_DL_LIBS})
    add_test(partitionscaletest partitionscaletest)
    if(BUILD_OPENCL OR BUILD_CUDA)
        add_test(partitionscaletest-gpu partitionscaletest --gpu 1)
        set_tests_properties(partitionscaletest-gpu PROPERTIES SKIP_RETURN_CODE 77)
    endif(BUILD_OPENCL OR BUILD_CUDA)
endif(BUILD_SSE AND BUILD_SPECTRAL)

if(BUILD_TINYGPU)
    add_executable(tinygputest
            tinygputest/tinygputest.cpp)
    target_link_libraries(tinygputest
            hmsbeagle
            hmsbeagle-cpu
            ${CMAKE_DL_LIBS})
    if(BUILD_SSE)
        target_link_libraries(tinygputest hmsbeagle-cpu-sse)
    endif()
    # boots the attached eGPU through TinyGPU.app; with none it finds no TinyGPU resource and skips. The plugin is loaded by
    # name at run time, so ctest gives the test the build-tree plugin directory, where the crash guard is built too
    add_test(tinygputest tinygputest)
    get_target_property(TINYGPU_PLUGIN_DIR hmsbeagle-tinygpu BINARY_DIR)
    set_tests_properties(tinygputest PROPERTIES SKIP_RETURN_CODE 77
        ENVIRONMENT "DYLD_LIBRARY_PATH=${TINYGPU_PLUGIN_DIR}")
endif()

if(BUILD_FUSED)
    # the fused updatePartials TEST implementation (BEAGLE_FLAG_PARALLELOPS_FUSED) against the standard GPU one in one
    # process; see fusedbench/fusedbench.cpp. fusedcheck skips (77) without a fused plugin. The plugins are loaded by
    # name at run time, so ctest gives it the build-tree directories of whichever OpenCL plugins exist
    add_executable(fusedbench
            fusedbench/fusedbench.cpp)
    target_link_libraries(fusedbench
            hmsbeagle
            hmsbeagle-cpu
            ${CMAKE_DL_LIBS})
    add_test(fusedcheck fusedbench --check --quick)
    set_tests_properties(fusedcheck PROPERTIES SKIP_RETURN_CODE 77)
    set(FUSED_PLUGIN_DIRS "")
    foreach(GPU_PLUGIN hmsbeagle-opencl hmsbeagle-opencl-spectral hmsbeagle-opencl-fused)
        if(TARGET ${GPU_PLUGIN})
            get_target_property(GPU_PLUGIN_DIR ${GPU_PLUGIN} BINARY_DIR)
            list(APPEND FUSED_PLUGIN_DIRS ${GPU_PLUGIN_DIR})
        endif()
    endforeach()
    if(FUSED_PLUGIN_DIRS)
        string(REPLACE ";" ":" FUSED_PLUGIN_DIRS "${FUSED_PLUGIN_DIRS}")
        set_tests_properties(fusedcheck PROPERTIES
            ENVIRONMENT "DYLD_LIBRARY_PATH=${FUSED_PLUGIN_DIRS};LD_LIBRARY_PATH=${FUSED_PLUGIN_DIRS}")
    endif()
endif(BUILD_FUSED)

add_executable(hellobeagle
		standalone/hellobeagle/hello.cpp)
target_link_libraries(hellobeagle hmsbeagle)

#target_link_libraries(hmctest5 hmsbeagle ${CMAKE_DL_LIBS})
#target_link_libraries(hmcGaptest hmsbeagle ${CMAKE_DL_LIBS})
#target_link_libraries(genomictest beagle_lib)
#target_link_libraries(tinytest hmsbeagle)

# The GPU plugins are loaded by name at run time and no example links them, so ctest gives the GPU tests the
# build-tree plugin directories (otherwise they find no GPU resource and skip)
if(TARGET hmsbeagle-opencl)
	get_target_property(GPU_PLUGIN_DIRS hmsbeagle-opencl BINARY_DIR) # where the plugin is built
	if(TARGET hmsbeagle-opencl-spectral)
		get_target_property(GPU_SPECTRAL_PLUGIN_DIR hmsbeagle-opencl-spectral BINARY_DIR)
		string(APPEND GPU_PLUGIN_DIRS ":${GPU_SPECTRAL_PLUGIN_DIR}")
	endif()
	foreach(GPU_TEST gpumatrixtest adjointtest4-gpu-eigenindex hmctest5-gpu openclspectraltest)
		if(TEST ${GPU_TEST})
			set_property(TEST ${GPU_TEST} APPEND PROPERTY ENVIRONMENT
				"DYLD_LIBRARY_PATH=${GPU_PLUGIN_DIRS}" "LD_LIBRARY_PATH=${GPU_PLUGIN_DIRS}")
		endif()
	endforeach()
endif()
# These tests get the CUDA plugin directories as well, so that their GPU cases do not skip on a CUDA build. The CUDA
# plugins are loaded first (beagle.cpp), so with both frameworks built their GPU resource is a CUDA device
set(ALL_GPU_PLUGIN_DIRS "")
foreach(GPU_PLUGIN hmsbeagle-opencl hmsbeagle-opencl-spectral hmsbeagle-cuda hmsbeagle-cuda-spectral)
	if(TARGET ${GPU_PLUGIN})
		get_target_property(GPU_PLUGIN_DIR ${GPU_PLUGIN} BINARY_DIR)
		list(APPEND ALL_GPU_PLUGIN_DIRS ${GPU_PLUGIN_DIR})
	endif()
endforeach()
if(ALL_GPU_PLUGIN_DIRS)
	string(REPLACE ";" ":" ALL_GPU_PLUGIN_DIRS "${ALL_GPU_PLUGIN_DIRS}")
	foreach(GPU_TEST buffergrowthtest-gpu partitionscaletest-gpu gpuspectraltest gpudensetest gpudensetest-fused gpuspectraldensetest shortbranchtest adjointtest4-gpu bastav5test-gpu hessiantest-gpu)
		if(TEST ${GPU_TEST})
			set_property(TEST ${GPU_TEST} APPEND PROPERTY ENVIRONMENT
				"DYLD_LIBRARY_PATH=${ALL_GPU_PLUGIN_DIRS}" "LD_LIBRARY_PATH=${ALL_GPU_PLUGIN_DIRS}")
		endif()
	endforeach()
	if(TEST gpudensetest-fused AND TARGET hmsbeagle-opencl-fused)
		get_target_property(GPU_PLUGIN_DIR hmsbeagle-opencl-fused BINARY_DIR)
		set_property(TEST gpudensetest-fused PROPERTY ENVIRONMENT
			"DYLD_LIBRARY_PATH=${GPU_PLUGIN_DIR}:${ALL_GPU_PLUGIN_DIRS}" "LD_LIBRARY_PATH=${GPU_PLUGIN_DIR}:${ALL_GPU_PLUGIN_DIRS}")
	endif()
endif()
