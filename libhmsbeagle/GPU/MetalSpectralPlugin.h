/**
 * libhmsbeagle plugin system: the Metal spectral plugin (hmsbeagle-metal-spectral; PLAN-metal.md), as
 * OpenCLSpectralPlugin.h
 */

#ifndef __BEAGLE_METAL_SPECTRAL_PLUGIN_H__
#define __BEAGLE_METAL_SPECTRAL_PLUGIN_H__

#ifdef HAVE_CONFIG_H
#include "libhmsbeagle/config.h"
#endif

#include "libhmsbeagle/platform.h"
#include "libhmsbeagle/plugin/Plugin.h"

namespace beagle {
namespace gpu {

class BEAGLE_DLLEXPORT MetalSpectralPlugin : public beagle::plugin::Plugin
{
public:
    MetalSpectralPlugin();
    ~MetalSpectralPlugin();
private:
    MetalSpectralPlugin(const MetalSpectralPlugin& cp);  // disallow copy
};

} // namespace gpu
} // namespace beagle

extern "C" {
    BEAGLE_DLLEXPORT void* plugin_init(void);
}

#endif  // __BEAGLE_METAL_SPECTRAL_PLUGIN_H__
