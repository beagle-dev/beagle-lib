/**
 * libhmsbeagle plugin system: the Metal spectral plugin (hmsbeagle-metal-spectral; PLAN-metal.md), as
 * OpenCLSpectralPlugin.cpp, single precision only (Apple GPUs have no FP64). Its kernels are
 * kernels/BeagleMetalSpectral_kernels.h (make_metal_kernels.sh spectral).
 */

#include "libhmsbeagle/GPU/BeagleGPUImpl.h"
#include "libhmsbeagle/GPU/BeagleGPUSpectralImpl.h"
#include "libhmsbeagle/GPU/MetalSpectralPlugin.h"

namespace beagle {
namespace gpu {

MetalSpectralPlugin::MetalSpectralPlugin() :
Plugin("GPU-Metal-Spectral", "GPU-Metal-Spectral")
{
    GPUInterface gpu;
    bool anyGPU = false;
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
                                    BEAGLE_FLAG_SPECTRAL_REPRESENTATION |
#ifdef BEAGLE_SPECTRAL_FUSED
                                    BEAGLE_FLAG_PARALLELOPS_FUSED |
#endif
                                    BEAGLE_FLAG_FRAMEWORK_METAL;
            resource.supportFlags |= gpu.GetDeviceTypeFlag(i);
            resource.requiredFlags = BEAGLE_FLAG_FRAMEWORK_METAL;
            beagleResources.push_back(resource);
        }
    }

    if (anyGPU) {
        using namespace metal;
        beagleFactories.push_back(new BeagleGPUSpectralImplFactory<float>());
    }
}

MetalSpectralPlugin::~MetalSpectralPlugin()
{
}

}   // namespace gpu
}   // namespace beagle

extern "C" {
BEAGLE_PLUGIN_EXPORT void* plugin_init(void) {
    return new beagle::gpu::MetalSpectralPlugin();
}
}
