/**
 * libhmsbeagle plugin system: the Metal plugin (hmsbeagle-metal; PLAN-metal.md), as OpenCLPlugin.cpp, single
 * precision only (Apple GPUs have no FP64)
 */

#include "libhmsbeagle/GPU/BeagleGPUImpl.h"
#ifdef BEAGLE_FUSED_KERNELS
#include "libhmsbeagle/GPU/BeagleGPUFusedImpl.h"
#endif
#include "libhmsbeagle/GPU/MetalPlugin.h"

namespace beagle {
namespace gpu {

MetalPlugin::MetalPlugin() :
Plugin("GPU-Metal", "GPU-Metal")
    {
        GPUInterface gpu;
        bool anyGPU = false;
        std::vector<int> appleGPUs;   // every Metal device reports itself as an Apple GPU
        if (gpu.Initialize()) {
            int gpuDeviceCount = gpu.GetDeviceCount();
            anyGPU = (gpuDeviceCount > 0);
            for (int i = 0; i < gpuDeviceCount; i++) {
                int nameDescSize = 256;
                char* dName = (char*) malloc(sizeof(char) * nameDescSize);
                char* dDesc = (char*) malloc(sizeof(char) * nameDescSize);
                gpu.GetDeviceName(i, dName, nameDescSize);
                gpu.GetDeviceDescription(i, dDesc);
                BeagleResource resource;
                resource.name = dName;
                resource.description = dDesc;
                resource.supportFlags = BEAGLE_FLAG_COMPUTATION_SYNCH | BEAGLE_FLAG_COMPUTATION_ASYNCH |
                                        BEAGLE_FLAG_PRECISION_SINGLE |
                                        BEAGLE_FLAG_SCALING_MANUAL | BEAGLE_FLAG_SCALING_ALWAYS |
                                        BEAGLE_FLAG_SCALING_AUTO | BEAGLE_FLAG_SCALING_DYNAMIC |
                                        BEAGLE_FLAG_THREADING_NONE |
                                        BEAGLE_FLAG_VECTOR_NONE |
                                        BEAGLE_FLAG_SCALERS_LOG | BEAGLE_FLAG_SCALERS_RAW |
                                        BEAGLE_FLAG_EIGEN_COMPLEX | BEAGLE_FLAG_EIGEN_REAL |
                                        BEAGLE_FLAG_PREORDER_TRANSPOSE_MANUAL | BEAGLE_FLAG_PREORDER_TRANSPOSE_AUTO |
                                        BEAGLE_FLAG_INVEVEC_STANDARD | BEAGLE_FLAG_INVEVEC_TRANSPOSED |
                                        BEAGLE_FLAG_PARALLELOPS_GRID | BEAGLE_FLAG_PARALLELOPS_STREAMS |
                                        BEAGLE_FLAG_FRAMEWORK_METAL;
                resource.supportFlags |= gpu.GetDeviceTypeFlag(i);
#ifdef BEAGLE_FUSED_KERNELS
                resource.supportFlags |= BEAGLE_FLAG_PARALLELOPS_FUSED;   // BUILD_FUSED: kernelsFused.cu in every string
                if (gpu.GetDeviceImplementationCode(i) == BEAGLE_METAL_DEVICE_APPLE_GPU)
                    appleGPUs.push_back(i);
#endif
                resource.requiredFlags = BEAGLE_FLAG_FRAMEWORK_METAL;
                beagleResources.push_back(resource);
            }
        }

        if (anyGPU) {
            using namespace metal;
#ifdef BEAGLE_FUSED_KERNELS
            beagleFactories.push_back(new BeagleGPUFusedImplFactory<float>(appleGPUs));   // on request, and by default on Apple GPUs
#endif
            beagleFactories.push_back(new BeagleGPUImplFactory<float>());
        }
    }

MetalPlugin::~MetalPlugin()
{
}

}	// namespace gpu
}	// namespace beagle

extern "C" {
BEAGLE_PLUGIN_EXPORT void* plugin_init(void){
	return new beagle::gpu::MetalPlugin();
}
}
