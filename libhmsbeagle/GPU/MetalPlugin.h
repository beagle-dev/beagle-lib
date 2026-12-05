/**
 * libhmsbeagle plugin system: the Metal plugin (hmsbeagle-metal; PLAN-metal.md)
 */

#ifndef __BEAGLE_METAL_PLUGIN_H__
#define __BEAGLE_METAL_PLUGIN_H__

#ifdef HAVE_CONFIG_H
#include "libhmsbeagle/config.h"
#endif

#include "libhmsbeagle/platform.h"
#include "libhmsbeagle/plugin/Plugin.h"

namespace beagle {
namespace gpu {

class BEAGLE_DLLEXPORT MetalPlugin : public beagle::plugin::Plugin
{
public:
	MetalPlugin();
	~MetalPlugin();
private:
	MetalPlugin( const MetalPlugin& cp );	// disallow copy by defining this private
};

} // namespace gpu
} // namespace beagle

extern "C" {
	BEAGLE_DLLEXPORT void* plugin_init(void);
}

#endif	// __BEAGLE_METAL_PLUGIN_H__
