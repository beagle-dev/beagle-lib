/**
 * libhmsbeagle plugin system
 * @author Aaron E. Darling
 * Based on code found in "Dynamic Plugins for C++" by Arthur J. Musgrove
 * and published in Dr. Dobbs Journal, July 1, 2004.
 */

#include "libhmsbeagle/GPU/BeagleGPUImpl.h"
#include "libhmsbeagle/GPU/BeagleGPUHierarchicalImpl.h"
#include "libhmsbeagle/GPU/CUDAHierarchicalPlugin.h"

namespace beagle {
namespace gpu {

CUDAHierarchicalPlugin::CUDAHierarchicalPlugin() :
Plugin("GPU-CUDA-Hierarchical", "GPU-CUDA-Hierarchical")
{
    GPUInterface gpu;
    bool anyGPUSupportsCUDA = false;
    bool anyGPUSupportsDP = false;
    if (gpu.Initialize()) {
        int gpuDeviceCount = gpu.GetDeviceCount();
        anyGPUSupportsCUDA = (gpuDeviceCount > 0);
        for (int i = 0; i < gpuDeviceCount; i++) {
            int nameDescSize = 256;
            char* dName = (char*) malloc(sizeof(char) * nameDescSize);
            char* dDesc = (char*) malloc(sizeof(char) * nameDescSize);
            gpu.GetDeviceName(i, dName, nameDescSize);
            gpu.GetDeviceDescription(i, dDesc);

            BeagleResource resource;
            resource.name = dName;
            resource.description = dDesc;
            resource.supportFlags = BEAGLE_FLAG_COMPUTATION_SYNCH | BEAGLE_FLAG_PRECISION_SINGLE |
                                    BEAGLE_FLAG_SCALING_MANUAL | BEAGLE_FLAG_SCALERS_LOG | BEAGLE_FLAG_SCALERS_RAW |
                                    BEAGLE_FLAG_THREADING_NONE | BEAGLE_FLAG_VECTOR_NONE |
                                    BEAGLE_FLAG_HIERARCHICAL_REPRESENTATION | BEAGLE_FLAG_HIERARCHICAL_AGGREGATE_OFF |
                                    BEAGLE_FLAG_PROCESSOR_GPU | BEAGLE_FLAG_FRAMEWORK_CUDA;
            if (gpu.GetSupportsDoublePrecision(i)) {
                resource.supportFlags |= BEAGLE_FLAG_PRECISION_DOUBLE;
                anyGPUSupportsDP = true;
            }

            resource.requiredFlags = BEAGLE_FLAG_FRAMEWORK_CUDA;

            beagleResources.push_back(resource);
        }
    }

    if (anyGPUSupportsCUDA) {
        using namespace cuda;
        if (anyGPUSupportsDP) {
            beagleFactories.push_back(new BeagleGPUHierarchicalImplFactory<double>());
        }
        beagleFactories.push_back(new BeagleGPUHierarchicalImplFactory<float>());
    }
}

CUDAHierarchicalPlugin::~CUDAHierarchicalPlugin()
{
}

}
}


extern "C" {
BEAGLE_PLUGIN_EXPORT void* plugin_init(void) {
    return new beagle::gpu::CUDAHierarchicalPlugin();
}
}
