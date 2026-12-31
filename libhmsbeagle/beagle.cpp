/*
 *  beagle.cpp
 *  BEAGLE
 *
 * Copyright 2009 Phylogenetic Likelihood Working Group
 *
 * This file is part of BEAGLE.
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 *
 * @author Andrew Rambaut
 * @author Marc Suchard
 * @author Daniel Ayres
 * @author Aaron Darling
 */

#ifdef HAVE_CONFIG_H
#include "libhmsbeagle/config.h"
#endif

#ifdef _WIN32
#include <windows.h>
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>    // for exception, bad_exception
#include <stdexcept>    // for std exception hierarchy
#include <list>
#include <utility>
#include <vector>
#include <iostream>
#include <cassert>

#ifdef BEAGLE_DEBUG_FLOW
#include <bitset>
#endif


#include "libhmsbeagle/beagle.h"
#include "libhmsbeagle/BeagleImpl.h"
#include "libhmsbeagle/benchmark/BeagleBenchmark.h"
#include "libhmsbeagle/benchmark/BenchmarkHelper.h"

#include "libhmsbeagle/plugin/Plugin.h"
#include "beagle.h"

#define BEAGLE_VERSION  PACKAGE_VERSION  " (PRE-RELEASE)"
#define BEAGLE_CITATION "Using BEAGLE library v" BEAGLE_VERSION " for accelerated, parallel likelihood evaluation\n\
2009-, BEAGLE Working Group - https://beagle-dev.github.io/\n\
Citation: Ayres et al (2019) Systematic Biology 68: 1052-1061 | doi:10.1093/sysbio/syz020\n"

typedef std::pair<int, int> IntPair;
typedef std::list<IntPair> PairedList;
typedef std::pair<int, std::pair<int, beagle::BeagleImplFactory*> > RsrcImpl;
typedef std::list<RsrcImpl> RsrcImplList;
typedef std::list<BeagleBenchmarkedResource> RsrcBenchPairList;

//std::map<std::string,std::pair<std::chrono::duration<double>, int>> benchmarkDuration;
//std::map<std::string, unsigned long long int> energyConsumption;

// #define BEAGLE_DEBUG_LOAD
#define BEAGLE_PREORDER

// #define BEAGLE_DEBUG_FP_REDUCED_PRECISION
#ifdef BEAGLE_DEBUG_FP_REDUCED_PRECISION
#define FP_REDUCED_PRECISION_MASK 0xFFFFFFFFFFFFFFE0 // throwing away last 5 bits of significand

int debugPatternCount;
#endif

//@CHANGED make this a std::vector<BeagleImpl *> and use at to reference.
std::vector<beagle::BeagleImpl*> *instances = NULL;

/// returns an initialized instance or NULL if the index refers to an invalid instance
namespace beagle {
BeagleImpl* getBeagleInstance(int instanceIndex);


BeagleImpl* getBeagleInstance(int instanceIndex) {
    if (instances == NULL || instanceIndex < 0 || instanceIndex >= (int) instances->size())
        return NULL;
    return (*instances)[instanceIndex];
}

}   // end namespace beagle


// A specialized comparator that only reorders based on score
bool compareRsrcImpl(const RsrcImpl &left, const RsrcImpl &right) {
    return left.first < right.first;
}

// A specialized comparator that only reorders based on first entry
bool compareOnFirst(const IntPair &left, const IntPair &right) {
    return left.first < right.first;
}

// A specialized comparator that only reorders based on benchmark result
bool compareBenchmarkResult(const BeagleBenchmarkedResource &left, const BeagleBenchmarkedResource &right) {
    return left.benchmarkResult < right.benchmarkResult;
}

std::list<beagle::BeagleImplFactory*>* implFactory = NULL;

BeagleResourceList* rsrcList = NULL;
BeagleBenchmarkedResourceList* rsrcBenchList = NULL;
std::map<int, int> ResourceMap;

int loaded = 0; // Indicates is the initial library constructors have been run
                // This patches a bug with JVM under Linux that calls the finalizer twice

/** The list of plugins that provide implementations of likelihood calculators */
std::list<beagle::plugin::Plugin*>* plugins;

void beagleLoadPlugins(void) {
    if(plugins==NULL){
        plugins = new std::list<beagle::plugin::Plugin*>();
    }

    beagle::plugin::PluginManager& pm = beagle::plugin::PluginManager::instance();

    // Check if threading is explicitly disabled
    bool skipOpenMP = false;
    const char* threadingType = getenv("BEAGLE_THREADING_TYPE");
    if (threadingType && strcmp(threadingType, "none") == 0) {
        skipOpenMP = true;
    }

    if (!skipOpenMP) {
        try{
#ifdef BEAGLE_DEBUG_LOAD
            std::cerr << "Loading hmsbeagle-cpu-omp" << std::endl;
#endif
            beagle::plugin::Plugin* openmpplug = pm.findPlugin("hmsbeagle-cpu-omp");
            plugins->push_back(openmpplug);
        }catch(beagle::plugin::SharedLibraryException sle){
#ifdef BEAGLE_DEBUG_LOAD
            std::cerr << "Unable to load hmsbeagle-cpu-omp: " << sle.getError() << std::endl;
#endif
        }
    }

    try{
#ifdef BEAGLE_DEBUG_LOAD
        std::cerr << "Loading hmsbeagle-cpu-sse" << std::endl;
#endif
        beagle::plugin::Plugin* sseplug = pm.findPlugin("hmsbeagle-cpu-sse");
        plugins->push_back(sseplug);
    }catch(beagle::plugin::SharedLibraryException sle){
#ifdef BEAGLE_DEBUG_LOAD
        std::cerr << "Unable to load hmsbeagle-cpu-sse: " << sle.getError() << std::endl;
#endif
    }

    try{
#ifdef BEAGLE_DEBUG_LOAD
        std::cerr << "Loading hmsbeagle-cpu-spectral" << std::endl;
#endif
        beagle::plugin::Plugin* spectralplug = pm.findPlugin("hmsbeagle-cpu-spectral");
        plugins->push_back(spectralplug);
    }catch(beagle::plugin::SharedLibraryException sle) {
#ifdef BEAGLE_DEBUG_LOAD
        std::cerr << "Unable to load hmsbeagle-cpu-spectral: " << sle.getError() << std::endl;
#endif
    }

    try{
#ifdef BEAGLE_DEBUG_LOAD
        std::cerr << "Loading hmsbeagle-cpu-hierarchical" << std::endl;
#endif
        beagle::plugin::Plugin* hierarchicalplug = pm.findPlugin("hmsbeagle-cpu-hierarchical");
        plugins->push_back(hierarchicalplug);
    }catch(beagle::plugin::SharedLibraryException sle) {
#ifdef BEAGLE_DEBUG_LOAD
        std::cerr << "Unable to load hmsbeagle-cpu-hierarchical: " << sle.getError() << std::endl;
#endif
    }

    try{
        beagle::plugin::Plugin* cpuplug = pm.findPlugin("hmsbeagle-cpu");
        plugins->push_back(cpuplug);
    }catch(beagle::plugin::SharedLibraryException sle){
        // this one should always work
        std::cerr << "Unable to load CPU plugin!\n";
        std::cerr << "Please check for proper libhmsbeagle installation.\n";
        std::cerr << "Detail: " << sle.getError() << std::endl;
    }

    try{
#ifdef BEAGLE_DEBUG_LOAD
        std::cerr << "Loading hmsbeagle-cuda-spectral" << std::endl;
#endif
        beagle::plugin::Plugin* cudaplug = pm.findPlugin("hmsbeagle-cuda-spectral");
        plugins->push_back(cudaplug);
    }catch(beagle::plugin::SharedLibraryException sle) {
#ifdef BEAGLE_DEBUG_LOAD
        std::cerr << "Unable to load hmsbeagle-cuda-spectral: " << sle.getError() << std::endl;
#endif
    }

    try{
#ifdef BEAGLE_DEBUG_LOAD
        std::cerr << "Loading hmsbeagle-cuda" << std::endl;
#endif
        beagle::plugin::Plugin* cudaplug = pm.findPlugin("hmsbeagle-cuda");
        plugins->push_back(cudaplug);
    }catch(beagle::plugin::SharedLibraryException sle) {
#ifdef BEAGLE_DEBUG_LOAD
        std::cerr << "Unable to load hmsbeagle-cuda: " << sle.getError() << std::endl;
#endif
    }

    try{
#ifdef BEAGLE_DEBUG_LOAD
        std::cerr << "Loading hmsbeagle-cuda-hierarchical" << std::endl;
#endif
        beagle::plugin::Plugin* cudaplug = pm.findPlugin("hmsbeagle-cuda-hierarchical");
        plugins->push_back(cudaplug);
    }catch(beagle::plugin::SharedLibraryException sle) {
#ifdef BEAGLE_DEBUG_LOAD
        std::cerr << "Unable to load hmsbeagle-cuda-hierarchical: " << sle.getError() << std::endl;
#endif
    }

    try{
#ifdef BEAGLE_DEBUG_LOAD
        std::cerr << "Loading hmsbeagle-tensor-cores" << std::endl;
#endif
        beagle::plugin::Plugin* tensorCoresPlug = pm.findPlugin("hmsbeagle-tensor-cores");
        plugins->push_back(tensorCoresPlug);
    }catch(beagle::plugin::SharedLibraryException sle) {
#ifdef BEAGLE_DEBUG_LOAD
        std::cerr << "Unable to load hmsbeagle-tensor-cores: " << sle.getError() << std::endl;
#endif
    }

    try{
#ifdef BEAGLE_DEBUG_LOAD
        std::cerr << "Loading hmsbeagle-opencl-spectral" << std::endl;
#endif
        beagle::plugin::Plugin* openclplug = pm.findPlugin("hmsbeagle-opencl-spectral");
        plugins->push_back(openclplug);
    }catch(beagle::plugin::SharedLibraryException sle) {
#ifdef BEAGLE_DEBUG_LOAD
        std::cerr << "Unable to load hmsbeagle-opencl-spectral: " << sle.getError() << std::endl;
#endif
    }

    try{
#ifdef BEAGLE_DEBUG_LOAD
        std::cerr << "Loading hmsbeagle-opencl" << std::endl;
#endif
        beagle::plugin::Plugin* openclplug = pm.findPlugin("hmsbeagle-opencl");
        plugins->push_back(openclplug);
    }catch(beagle::plugin::SharedLibraryException sle) {
#ifdef BEAGLE_DEBUG_LOAD
        std::cerr << "Unable to load hmsbeagle-opencl: " << sle.getError() << std::endl;
#endif
    }

    try{
#ifdef BEAGLE_DEBUG_LOAD
        std::cerr << "Loading hmsbeagle-opencl-fused" << std::endl;
#endif
        beagle::plugin::Plugin* openclplug = pm.findPlugin("hmsbeagle-opencl-fused");
        plugins->push_back(openclplug);
    }catch(beagle::plugin::SharedLibraryException sle) {
#ifdef BEAGLE_DEBUG_LOAD
        std::cerr << "Unable to load hmsbeagle-opencl-fused: " << sle.getError() << std::endl;
#endif
    }

    try{
#ifdef BEAGLE_DEBUG_LOAD
        std::cerr << "Loading hmsbeagle-tinygpu" << std::endl;
#endif
        beagle::plugin::Plugin* tinygpuplug = pm.findPlugin("hmsbeagle-tinygpu");
        plugins->push_back(tinygpuplug);
    }catch(beagle::plugin::SharedLibraryException sle) {
#ifdef BEAGLE_DEBUG_LOAD
        std::cerr << "Unable to load hmsbeagle-tinygpu: " << sle.getError() << std::endl;
#endif
    }

    try{
#ifdef BEAGLE_DEBUG_LOAD
        std::cerr << "Loading hmsbeagle-metal" << std::endl;
#endif
        beagle::plugin::Plugin* metalplug = pm.findPlugin("hmsbeagle-metal");
        plugins->push_back(metalplug);
    }catch(beagle::plugin::SharedLibraryException sle) {
#ifdef BEAGLE_DEBUG_LOAD
        std::cerr << "Unable to load hmsbeagle-metal: " << sle.getError() << std::endl;
#endif
    }

    try{
#ifdef BEAGLE_DEBUG_LOAD
        std::cerr << "Loading hmsbeagle-metal-spectral" << std::endl;
#endif
        beagle::plugin::Plugin* metalspectralplug = pm.findPlugin("hmsbeagle-metal-spectral");
        plugins->push_back(metalspectralplug);
    }catch(beagle::plugin::SharedLibraryException sle) {
#ifdef BEAGLE_DEBUG_LOAD
        std::cerr << "Unable to load hmsbeagle-metal-spectral: " << sle.getError() << std::endl;
#endif
    }

    try{
        beagle::plugin::Plugin* openclalteraplug = pm.findPlugin("hmsbeagle-opencl-altera");
        plugins->push_back(openclalteraplug);
    }catch(beagle::plugin::SharedLibraryException sle){}

    try{
        beagle::plugin::Plugin* avxplug = pm.findPlugin("hmsbeagle-cpu-avx");
        plugins->push_back(avxplug);
    }catch(beagle::plugin::SharedLibraryException sle){}
}

std::list<beagle::BeagleImplFactory*>* beagleGetFactoryList(void) {
    if (implFactory == NULL) {
        implFactory = new std::list<beagle::BeagleImplFactory*>;
        // Set-up a list of implementation factories in trial-order
        std::list<beagle::plugin::Plugin*>::iterator plugin_iter = plugins->begin();
        for(; plugin_iter != plugins->end(); plugin_iter++ ){
            std::list<beagle::BeagleImplFactory*> factories = (*plugin_iter)->getBeagleFactories();
            implFactory->insert(implFactory->end(), factories.begin(), factories.end());
        }
    }
    return implFactory;
}

void beagle_library_initialize(void) {
//  beagleGetResourceList(); // Generate resource list at library initialization, causes Bus error on Mac
//  beagleGetFactoryList(); // Generate factory list at library initialization, causes Bus error on Mac
}

void beagle_library_finalize(void) {
//   DEBUG_FINALIZE_TIME();
    // FIXME: need to destroy each plugin
    // the following code segfaults
/*  std::list<beagle::plugin::Plugin*>::iterator plugin_iter = plugins.begin();
    for(; plugin_iter != plugins.end(); plugin_iter++ ){
        delete *plugin_iter;
    }
    plugins.clear();
*/

    if(plugins!=NULL && loaded){
        delete plugins;
    }
    // Destroy implFactory.
    // The contained factory pointers will be deleted by the plugins themselves
    if (implFactory && loaded) {
        try {
        delete implFactory;
        } catch (...) {

        }
    }

    // Destroy rsrcList
    // The resources will be deleted by the plugins themselves
    if (rsrcList && loaded) {
        free(rsrcList->list);
        free(rsrcList);
    }

    if (rsrcBenchList && loaded) {
        free(rsrcBenchList->list);
        free(rsrcBenchList);
    }


    // Destroy instances
    if (instances && loaded) {
        delete instances;
    }
    loaded = 0;
}

#ifdef __GNUC__
void __attribute__ ((constructor)) beagle_gnu_init(void) {
    beagle_library_initialize();
}
void __attribute__ ((destructor)) beagle_gnu_finalize(void) {
    beagle_library_finalize();
}
#endif

#ifdef _WIN32
BOOL WINAPI DllMain(HINSTANCE hInstance, DWORD fdwReason, LPVOID lpvReserved) {
    switch (fdwReason) {
    case DLL_PROCESS_ATTACH:
        beagle_library_initialize();
        break;
    case DLL_PROCESS_DETACH:
        beagle_library_finalize();
        break;
    }
    return TRUE;
}
#endif

int beagleFinalize() {
    if (loaded)
        beagle_library_finalize();
    return BEAGLE_SUCCESS;
}

const char* beagleGetVersion() {
    return BEAGLE_VERSION;
}

const char* beagleGetCitation() {
    return BEAGLE_CITATION;
}

BeagleResourceList* beagleGetResourceList() {
    // plugins must be loaded before resources
    if (plugins==NULL)
        beagleLoadPlugins();

    if (rsrcList == NULL) {
        // count the total resources across plugins
        rsrcList = (BeagleResourceList*) malloc(sizeof(BeagleResourceList));
        rsrcList->length = 0;
        std::list<beagle::plugin::Plugin*>::iterator plugin_iter = plugins->begin();
        for(; plugin_iter != plugins->end(); plugin_iter++ ){
            rsrcList->length += (*plugin_iter)->getBeagleResources().size();
        }

        // allocate space for a complete list of resources
        rsrcList->list = (BeagleResource*) malloc(sizeof(BeagleResource) * rsrcList->length);

        // copy in resource lists from each plugin
        int rI=0;
        for(plugin_iter = plugins->begin(); plugin_iter != plugins->end(); plugin_iter++ ){
            std::list<BeagleResource> rList = (*plugin_iter)->getBeagleResources();
            std::list<BeagleResource>::iterator r_iter = rList.begin();
            int prev_rI = rI;
            for(; r_iter != rList.end(); r_iter++){
                bool rsrcExists = false;
                for(int i=0; i<prev_rI; i++){
                    if (strcmp(rsrcList->list[i].name, r_iter->name) == 0) {
                        if (!rsrcExists) {
                            rsrcExists = true;
                            rsrcList->length--;
                        }
                        rsrcList->list[i].supportFlags |= r_iter->supportFlags;
                    }
                }

                if (!rsrcExists) {
                    ResourceMap.insert(std::pair<int, int>(rI, (rI - prev_rI)));
                    rsrcList->list[rI++] = *r_iter;
                }
            }
        }
    }
    return rsrcList;
}

int scoreFlags(long long flags1, long long flags2) {
    int score = 0;
    long long trait = 1;
    for(int bits=0; bits<62; bits++) {
        if ( (flags1 & trait) &&
             (flags2 & trait) )
            score++;
        trait <<= 1;
    }
    return -score;
}

int filterResources(int* resourceList,
                    int resourceCount,
                    long long preferenceFlags,
                    long long requirementFlags,
                    PairedList* possibleResources) {

    const long long THREADING_FLAGS = BEAGLE_FLAG_THREADING_NONE | BEAGLE_FLAG_THREADING_CPP | BEAGLE_FLAG_THREADING_OPENMP;

    if (preferenceFlags & BEAGLE_FLAG_THREADING_NONE) {
        // User explicitly requested no threading
        requirementFlags |= BEAGLE_FLAG_THREADING_NONE;
    } else if (preferenceFlags & BEAGLE_FLAG_THREADING_OPENMP) {
        // User explicitly requested OpenMP threading
        requirementFlags |= BEAGLE_FLAG_THREADING_OPENMP;
    } else if ((preferenceFlags & THREADING_FLAGS) == 0) {
        // User did not specify any threading preference -> assume they want single-threaded
        requirementFlags |= BEAGLE_FLAG_THREADING_NONE;
    }

    // First determine a list of possible resources
    if (resourceList == NULL || resourceCount == 0) { // No list given
        for(int i=0; i<rsrcList->length; i++)
            possibleResources->push_back(std::make_pair(
                scoreFlags(preferenceFlags,rsrcList->list[i].supportFlags), // Score
                i)); // ID
    } else {
        for(int i=0; i<resourceCount; i++)
            possibleResources->push_back(std::make_pair(
                scoreFlags(preferenceFlags,rsrcList->list[resourceList[i]].supportFlags), // Score
                resourceList[i])); // ID
    }

    if (requirementFlags != 0) { // If requirements given do restriction
        bool openMPResourceFound = false;
        
        for(PairedList::iterator it = possibleResources->begin();
            it != possibleResources->end(); ++it) {
            int resource = (*it).second;
            long long resourceFlag = rsrcList->list[resource].supportFlags;
            if ( (resourceFlag & requirementFlags) < requirementFlags) {
                if(it==possibleResources->begin()){
                    possibleResources->remove(*(it));
                    it=possibleResources->begin();
                }else
                    possibleResources->remove(*(it--));
            } else {
                if (resourceFlag & BEAGLE_FLAG_THREADING_OPENMP) {
                    openMPResourceFound = true;
                }
            }
            if(it==possibleResources->end())
                break;
        }
        if ((requirementFlags & BEAGLE_FLAG_THREADING_OPENMP) && !openMPResourceFound) {
            return BEAGLE_ERROR_NO_RESOURCE;
        }
    }

    if (possibleResources->size() == 0) {
        return BEAGLE_ERROR_NO_RESOURCE;
    }

    return BEAGLE_SUCCESS;
}

int rankResourceImplementationPairs(long long preferenceFlags,
                                    long long requirementFlags,
                                    PairedList* possibleResources,
                                    RsrcImplList* possibleResourceImplementations) {

    possibleResources->sort(compareOnFirst); // Attempt in rank order, lowest score wins

    // A spectral-representation implementation changes how transition matrices are represented, so it is only a
    // candidate when asked for; otherwise it can tie with the standard implementation and win on list order
    const bool spectralRequested =
            ((preferenceFlags | requirementFlags) & BEAGLE_FLAG_SPECTRAL_REPRESENTATION) != 0;
    const bool hierarchicalRequested =
            ((preferenceFlags | requirementFlags) & BEAGLE_FLAG_HIERARCHICAL_REPRESENTATION) != 0;

    // Score each resource-implementation pair given preferences

    for(PairedList::iterator it = possibleResources->begin();
        it != possibleResources->end(); ++it) {
        int resource = (*it).second;
        long long resourceRequiredFlags = rsrcList->list[resource].requiredFlags;
        long long resourceSupportedFlags = rsrcList->list[resource].supportFlags;
        int resourceScore = (*it).first;
#ifdef BEAGLE_DEBUG_FLOW
        fprintf(stderr,"Possible resource: %s (%d)\n",rsrcList->list[resource].name,resourceScore);
#endif

        for (std::list<beagle::BeagleImplFactory*>::iterator factory =
             implFactory->begin(); factory != implFactory->end(); factory++) {
            long long factoryFlags = (*factory)->getFlags();
#ifdef BEAGLE_DEBUG_FLOW
            fprintf(stderr,"\tExamining implementation: %s\n",(*factory)->getName());
#endif
            if ( ((requirementFlags & factoryFlags) >= requirementFlags) // Factory meets requirementFlags
                && ((resourceRequiredFlags & factoryFlags) >= resourceRequiredFlags) // Factory meets resourceFlags
                && ((requirementFlags & resourceSupportedFlags) >= requirementFlags) // Resource meets requirementFlags
                && (spectralRequested || !(factoryFlags & BEAGLE_FLAG_SPECTRAL_REPRESENTATION)) // Spectral only if asked
                && (hierarchicalRequested || !(factoryFlags & BEAGLE_FLAG_HIERARCHICAL_REPRESENTATION))
                ) {
                int implementationScore = scoreFlags(preferenceFlags,factoryFlags);
                // Penalize unrequested factory capabilities so a minimal
                // factory beats a more-capable one when they otherwise tie.
                // Optional behaviors a factory offers are not counted, so listing one changes no choice
                // unless it is asked for.
                const long long optionalBehaviors = BEAGLE_FLAG_SPECTRAL_CACHE | BEAGLE_FLAG_ADJOINT_BATCHED;
                long long unneeded = factoryFlags & ~(preferenceFlags | requirementFlags) & ~optionalBehaviors;
                int penalty = 0;
                for (long long f = unneeded; f; f &= (f - 1)) penalty++;
                int totalScore = 2 * resourceScore + implementationScore + penalty / 2;
#ifdef BEAGLE_DEBUG_FLOW
                fprintf(stderr,"\tPossible implementation: %s (%d = %d + %d + %d)\n",
                        (*factory)->getName(),totalScore, resourceScore, implementationScore, penalty);
                std::bitset<64> tmpFlag(factoryFlags);
                fprintf(stderr, "Factory flags: %s \n", tmpFlag.to_string().c_str());
                tmpFlag = std::bitset<64>(preferenceFlags);
                fprintf(stderr, "Preference flags: %s \n", tmpFlag.to_string().c_str());
                tmpFlag = std::bitset<64>(resourceRequiredFlags);
                fprintf(stderr, "Resource required flags: %s \n", tmpFlag.to_string().c_str());
                tmpFlag = std::bitset<64>(resourceSupportedFlags);
                fprintf(stderr, "Resource supported flags: %s \n", tmpFlag.to_string().c_str());
#endif

                possibleResourceImplementations->push_back(std::make_pair(totalScore, std::make_pair(resource, (*factory))));

            }
        }
    }

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr,"\nOriginal list of possible implementations:\n");
    for (RsrcImplList::iterator it = possibleResourceImplementations->begin();
            it != possibleResourceImplementations->end(); ++it) {
        beagle::BeagleImplFactory* factory = (*it).second.second;
        fprintf(stderr,"\t %s (%d)\n", factory->getName(), (*it).first);
    }
#endif

    possibleResourceImplementations->sort(compareRsrcImpl);

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr,"\nSorted list of possible implementations:\n");
    for (RsrcImplList::iterator it = possibleResourceImplementations->begin();
            it != possibleResourceImplementations->end(); ++it) {
        beagle::BeagleImplFactory* factory = (*it).second.second;
        fprintf(stderr,"\t %s (%d)  (%d)\n", factory->getName(), (*it).first, (*it).second.first);
    }
#endif


    return BEAGLE_SUCCESS;
}

BeagleBenchmarkedResourceList* beagleGetBenchmarkedResourceList(int tipCount,
                                                                int compactBufferCount,
                                                                int stateCount,
                                                                int patternCount,
                                                                int categoryCount,
                                                                int* resourceList,
                                                                int resourceCount,
                                                                long long preferenceFlags,
                                                                long long requirementFlags,
                                                                int eigenModelCount,
                                                                int partitionCount,
                                                                int calculateDerivatives,
                                                                long long benchmarkFlags) {

#ifdef BEAGLE_DEBUG_FP_REDUCED_PRECISION
    debugPatternCount = patternCount;
#endif

    if (rsrcList == NULL)
        beagleGetResourceList();

    if (implFactory == NULL)
        beagleGetFactoryList();

    int errorCode = BEAGLE_SUCCESS;

    PairedList* possibleResources = new PairedList;

    errorCode = filterResources(resourceList,
                                resourceCount,
                                preferenceFlags,
                                requirementFlags,
                                possibleResources);

    if (errorCode != BEAGLE_SUCCESS) {
        delete possibleResources;
        return NULL;
    }

    RsrcBenchPairList *filteredRsrcBenchList = new RsrcBenchPairList;

    for(PairedList::iterator it = possibleResources->begin(); it != possibleResources->end(); ++it) {
        int resource = (*it).second;

        BeagleBenchmarkedResource itResource;
        itResource.number        = resource;
        itResource.name          = rsrcList->list[resource].name;
        itResource.description   = rsrcList->list[resource].description;
        itResource.supportFlags  = rsrcList->list[resource].supportFlags;
        itResource.requiredFlags = rsrcList->list[resource].requiredFlags;

        filteredRsrcBenchList->push_back(itResource);
    }

    delete possibleResources;

    bool manualScaling = (benchmarkFlags & BEAGLE_BENCHFLAG_SCALING_NONE ? false : true);
    int benchmarkReplicates = BENCHMARK_REPLICATES;
    int rescaleFrequency =
        (benchmarkFlags & BEAGLE_BENCHFLAG_SCALING_ALWAYS ? 1 : BENCHMARK_REPLICATES*2);

    int resourceNumber;
    char* implName;
    long long benchedFlags;
    double benchmarkResultCPU;

    bool instOnly = false;

    errorCode = beagle::benchmark::benchmarkResource(0,
                                  stateCount,
                                  tipCount,
                                  patternCount,
                                  manualScaling,
                                  categoryCount,
                                  benchmarkReplicates,
                                  compactBufferCount,
                                  rescaleFrequency,
                                  (calculateDerivatives ? true : false),
                                  calculateDerivatives,
                                  eigenModelCount,
                                  partitionCount,
                                  preferenceFlags | requirementFlags,
                                  0,
                                  &resourceNumber,
                                  &implName,
                                  &benchedFlags,
                                  &benchmarkResultCPU,
                                  instOnly);

    if (errorCode != BEAGLE_SUCCESS) {
        return NULL;
    }

    for(RsrcBenchPairList::iterator it = filteredRsrcBenchList->begin();
        it != filteredRsrcBenchList->end(); ++it) {

        if ((*it).number == 0) {
            instOnly = true;
        } else {
            instOnly = false;
        }

        double itBenchmarkResult;

        (*it).returnCode = beagle::benchmark::benchmarkResource((*it).number,
                                                     stateCount,
                                                     tipCount,
                                                     patternCount,
                                                     manualScaling,
                                                     categoryCount,
                                                     benchmarkReplicates,
                                                     compactBufferCount,
                                                     rescaleFrequency,
                                                     (calculateDerivatives ? true : false),
                                                     calculateDerivatives,
                                                     eigenModelCount,
                                                     partitionCount,
                                                     preferenceFlags,
                                                     requirementFlags,
                                                     &resourceNumber,
                                                     &implName,
                                                     &benchedFlags,
                                                     &itBenchmarkResult,
                                                     instOnly);

        (*it).number         = resourceNumber;
        (*it).benchedFlags   = benchedFlags;
        (*it).implName       = implName;

        if ((*it).number == 0) {
            (*it).benchmarkResult = benchmarkResultCPU;
            (*it).performanceRatio = 1.0;
        } else {
            (*it).benchmarkResult = itBenchmarkResult;
            (*it).performanceRatio = benchmarkResultCPU / (*it).benchmarkResult;
        }
    }

    filteredRsrcBenchList->sort(compareBenchmarkResult); // order from fastest to slowest

   if (rsrcBenchList != NULL) {
        free(rsrcBenchList->list);
        free(rsrcBenchList);
    }

    rsrcBenchList = (BeagleBenchmarkedResourceList*) malloc(sizeof(BeagleBenchmarkedResourceList));
    rsrcBenchList->length = filteredRsrcBenchList->size();
    rsrcBenchList->list = (BeagleBenchmarkedResource*) malloc(sizeof(BeagleBenchmarkedResource) * rsrcBenchList->length);

    int i = 0;
    for(RsrcBenchPairList::iterator it = filteredRsrcBenchList->begin();
        it != filteredRsrcBenchList->end(); ++it) {
        rsrcBenchList->list[i].number           = (*it).number;
        rsrcBenchList->list[i].name             = (*it).name;
        rsrcBenchList->list[i].description      = (*it).description;
        rsrcBenchList->list[i].supportFlags     = (*it).supportFlags;
        rsrcBenchList->list[i].requiredFlags    = (*it).requiredFlags;
        rsrcBenchList->list[i].returnCode       = (*it).returnCode;
        rsrcBenchList->list[i].implName         = (*it).implName;
        rsrcBenchList->list[i].benchedFlags     = (*it).benchedFlags;
        rsrcBenchList->list[i].benchmarkResult  = (*it).benchmarkResult;
        rsrcBenchList->list[i].performanceRatio = (*it).performanceRatio;
        i++;
    }

    delete filteredRsrcBenchList;

    return rsrcBenchList;
}

int beagleCreateInstance(int tipCount,
                         int partialsBufferCount,
                         int compactBufferCount,
                         int stateCount,
                         int patternCount,
                         int eigenBufferCount,
                         int matrixBufferCount,
                         int categoryCount,
                         int scaleBufferCount,
                         int* resourceList,
                         int resourceCount,
                         long long preferenceFlags,
                         long long requirementFlags,
                         BeagleInstanceDetails* returnInfo) {
    try {
        if (instances == NULL) {
            DEBUG_CREATE_ENERGY();
            instances = new std::vector<beagle::BeagleImpl*>;
        }

        if (rsrcList == NULL)
            beagleGetResourceList();

        if (implFactory == NULL)
            beagleGetFactoryList();

        loaded = 1;

        int errorCode = BEAGLE_SUCCESS;

        PairedList* possibleResources = new PairedList;

        errorCode = filterResources(resourceList,
                                    resourceCount,
                                    preferenceFlags,
                                    requirementFlags,
                                    possibleResources);

        if (errorCode != BEAGLE_SUCCESS) {
            delete possibleResources;
            return errorCode;
        }

        RsrcImplList* possibleResourceImplementations = new RsrcImplList;

        errorCode = rankResourceImplementationPairs(preferenceFlags,
                                                    requirementFlags,
                                                    possibleResources,
                                                    possibleResourceImplementations);

        delete possibleResources;

        if (errorCode != BEAGLE_SUCCESS) {
            delete possibleResourceImplementations;
            return errorCode;
        }

        beagle::BeagleImpl* bestBeagle = NULL;
        errorCode = BEAGLE_ERROR_NO_RESOURCE;

        for(RsrcImplList::iterator it = possibleResourceImplementations->begin(); it != possibleResourceImplementations->end(); ++it) {
            int resource = (*it).second.first;
            beagle::BeagleImplFactory* factory = (*it).second.second;

            bestBeagle = factory->createImpl(tipCount, partialsBufferCount,
                                                                compactBufferCount, stateCount,
                                                                patternCount, eigenBufferCount,
                                                                matrixBufferCount, categoryCount,
                                                                scaleBufferCount,
                                                                resource,
                                                                ResourceMap[resource],
                                                                preferenceFlags,
                                                                requirementFlags,
                                                                &errorCode);

            if (bestBeagle != NULL)
                break;
        }

        delete possibleResourceImplementations;

        if (bestBeagle != NULL) {

            int instance = instances->size();
            instances->push_back(bestBeagle);
            DEBUG_CREATE_TIME();

            int returnValue = bestBeagle->getInstanceDetails(returnInfo);
            if (returnValue == BEAGLE_SUCCESS) {
                returnInfo->resourceName = rsrcList->list[returnInfo->resourceNumber].name;
                // TODO: move implDescription to inside the implementation
                returnInfo->implDescription = (char*) "none";

                returnValue = instance;
            }
            return returnValue;
        }

        // No implementations found or appropriate, return last error code
        return errorCode;
    }
    catch (std::bad_alloc &) {
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    catch (std::out_of_range &) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    catch (...) {
        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    }
    loaded = 1;

}

int beagleFinalizeInstance(int instance) {
    DEBUG_FINALIZE_TIME();
    DEBUG_FINALIZE_ENERGY(); // TODO: Figure out why this doesn't work on L248.
    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        delete beagleInstance;
        (*instances)[instance] = NULL;
        return BEAGLE_SUCCESS;
    }
    catch (std::bad_alloc &) {
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    catch (std::out_of_range &) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    catch (...) {
        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    }
}

int beagleSetCPUThreadCount(int instance,
                            int threadCount) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
    if (beagleInstance == NULL)
        return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    int returnValue = beagleInstance->setCPUThreadCount(threadCount);
    DEBUG_END_TIME();
    DEBUG_END_ENERGY();
    return returnValue;
}

int beagleEnsureBufferCounts(int instance,
                             int partialsBufferCount,
                             int matrixBufferCount,
                             int scaleBufferCount) {
    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        return beagleInstance->ensureBufferCounts(partialsBufferCount, matrixBufferCount, scaleBufferCount);
    }
    catch (std::bad_alloc &) {
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    catch (std::out_of_range &) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    catch (...) {
        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    }
}

int beagleSetTipStates(int instance,
                 int tipIndex,
                 const int* inStates) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->setTipStates(tipIndex, inStates);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
    }
    catch (std::bad_alloc &) {
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    catch (std::out_of_range &) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    catch (...) {
        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    }
}

int beagleSetTipPartials(int instance,
                   int tipIndex,
                   const double* inPartials) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->setTipPartials(tipIndex, inPartials);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
    }
    catch (std::bad_alloc &) {
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    catch (std::out_of_range &) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    catch (...) {
        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    }
}

int beagleSetPartials(int instance,
                int bufferIndex,
                const double* inPartials) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->setPartials(bufferIndex, inPartials);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
    }
    catch (std::bad_alloc &) {
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    catch (std::out_of_range &) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    catch (...) {
        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    }
}

int beagleSetRootPrePartials(const int instance,
                             const int *bufferIndices,
                             const int *stateFrequenciesIndices,
                             int count){
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->setRootPrePartials(bufferIndices,
                                                             stateFrequenciesIndices,
                                                             count);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
    }
    catch (std::bad_alloc &) {
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    catch (std::out_of_range &) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    catch (...) {
        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    }
}

int beagleGetPartials(int instance, int bufferIndex, int scaleIndex, double* outPartials) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->getPartials(bufferIndex, scaleIndex, outPartials);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
    }
    catch (std::bad_alloc &) {
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    catch (std::out_of_range &) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    catch (...) {
        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    }
}

int beagleGetPartialsBatch(int instance,
                      const int* bufferIndices,
                      const int* scaleIndices,
                      int count,
                      double* outPartials) {
    DEBUG_START_TIME();
    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->getPartialsBatch(bufferIndices, scaleIndices, count, outPartials);
        DEBUG_END_TIME();
        return returnValue;
    }
    catch (std::bad_alloc &) {
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    catch (std::out_of_range &) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    catch (...) {
        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    }
}

int beagleSetEigenDecomposition(int instance,
                          int eigenIndex,
                          const double* inEigenVectors,
                          const double* inInverseEigenVectors,
                          const double* inEigenValues) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->setEigenDecomposition(eigenIndex, inEigenVectors,
                                                     inInverseEigenVectors, inEigenValues);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
    }
    catch (std::bad_alloc &) {
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    catch (std::out_of_range &) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    catch (...) {
        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    }
}

int beagleSetStateFrequencies(int instance,
                              int stateFrequenciesIndex,
                              const double* inStateFrequencies) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
    if (beagleInstance == NULL)
        return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    int returnValue = beagleInstance->setStateFrequencies(stateFrequenciesIndex, inStateFrequencies);
    DEBUG_END_TIME();
    DEBUG_END_ENERGY();
    return returnValue;
}

int beagleSetCategoryWeights(int instance,
                             int categoryWeightsIndex,
                             const double* inCategoryWeights) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
    if (beagleInstance == NULL)
        return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    int returnValue = beagleInstance->setCategoryWeights(categoryWeightsIndex, inCategoryWeights);
    DEBUG_END_TIME();
    DEBUG_END_ENERGY();
    return returnValue;
}

int beagleSetPatternWeights(int instance,
                            const double* inPatternWeights) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
    if (beagleInstance == NULL)
        return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    int returnValue = beagleInstance->setPatternWeights(inPatternWeights);
    DEBUG_END_TIME();
    DEBUG_END_ENERGY();
    return returnValue;
}

int beagleSetPatternPartitions(int instance,
                               int partitionCount,
                               const int* inPatternPartitions) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
    if (beagleInstance == NULL)
        return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    int returnValue = beagleInstance->setPatternPartitions(partitionCount, inPatternPartitions);
    DEBUG_END_TIME();
    DEBUG_END_ENERGY();
    return returnValue;
}

int beagleSetCategoryRates(int instance,
                     const double* inCategoryRates) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
//    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->setCategoryRates(inCategoryRates);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
//    }
//    catch (std::bad_alloc &) {
//        return BEAGLE_ERROR_OUT_OF_MEMORY;
//    }
//    catch (std::out_of_range &) {
//        return BEAGLE_ERROR_OUT_OF_RANGE;
//    }
//    catch (...) {
//        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
//    }
}

int beagleSetCategoryRatesWithIndex(int instance,
                                    int categoryRatesIndex,
                                    const double* inCategoryRates) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
    if (beagleInstance == NULL)
        return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    int returnValue = beagleInstance->setCategoryRatesWithIndex(categoryRatesIndex, inCategoryRates);
    DEBUG_END_TIME();
    DEBUG_END_ENERGY();
    return returnValue;
}

int beagleSetTransitionMatrix(int instance,
                        int matrixIndex,
                        const double* inMatrix,
                        double paddedValue) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
//    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->setTransitionMatrix(matrixIndex, inMatrix, paddedValue);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
//    }
//    catch (std::bad_alloc &) {
//        return BEAGLE_ERROR_OUT_OF_MEMORY;
//    }
//    catch (std::out_of_range &) {
//        return BEAGLE_ERROR_OUT_OF_RANGE;
//    }
//    catch (...) {
//        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
//    }
}

int beagleSetDifferentialMatrix(int instance,
                                int matrixIndex,
                                const double* inMatrix) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();

    beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
    if (beagleInstance == NULL)
        return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    int returnValue = beagleInstance->setDifferentialMatrix(matrixIndex, inMatrix);
    DEBUG_END_TIME();
    DEBUG_END_ENERGY();
    return returnValue;
}

int beagleSetTransitionMatrices(int instance,
                              const int* matrixIndices,
                              const double* inMatrices,
                              const double* paddedValues,
                              int count) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    //    try {
    beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
    if (beagleInstance == NULL)
        return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    int returnValue = beagleInstance->setTransitionMatrices(matrixIndices, inMatrices, paddedValues, count);
    DEBUG_END_TIME();
    DEBUG_END_ENERGY();
    return returnValue;
    //    }
    //    catch (std::bad_alloc &) {
    //        return BEAGLE_ERROR_OUT_OF_MEMORY;
    //    }
    //    catch (std::out_of_range &) {
    //        return BEAGLE_ERROR_OUT_OF_RANGE;
    //    }
    //    catch (...) {
    //        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    //    }
}

int beagleGetTransitionMatrix(int instance,
                              int matrixIndex,
                              double* outMatrix) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
    if (beagleInstance == NULL)
        return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    int returnValue = beagleInstance->getTransitionMatrix(matrixIndex,outMatrix);
    DEBUG_END_TIME();
    DEBUG_END_ENERGY();
    return returnValue;
}

int beagleConvolveTransitionMatrices(int instance,
                                     const int* firstIndices,
                                     const int* secondIndices,
                                     const int* resultIndices,
                                     const int matrixCount) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);

    if (beagleInstance == NULL) {
        return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    } else {
        int returnValue = beagleInstance->convolveTransitionMatrices(firstIndices,
                                           secondIndices, resultIndices, matrixCount);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
    }
}

int beagleAddTransitionMatrices(int instance,
                                const int* firstIndices,
                                const int* secondIndices,
                                const int* resultIndices,
                                int matrixCount) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);

    if (beagleInstance == NULL) {
        return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    } else {
        int returnValue = beagleInstance->addTransitionMatrices(
                firstIndices, secondIndices,
                resultIndices, matrixCount);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
    }
}

int beagleTransposeTransitionMatrices(int instance,
                                      const int* inputIndices,
                                      const int* resultIndices,
                                      int matrixCount) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);

    if (beagleInstance == NULL) {
        return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    } else {
        int returnValue = beagleInstance->transposeTransitionMatrices(
                inputIndices, resultIndices, matrixCount);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
    }
}

int beagleUpdateTransitionMatrices(int instance,
                             int eigenIndex,
                             const int* probabilityIndices,
                             const int* firstDerivativeIndices,
                             const int* secondDerivativeIndices,
                             const double* edgeLengths,
                             int count) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
//    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->updateTransitionMatrices(eigenIndex, probabilityIndices,
                                                        firstDerivativeIndices,
                                                        secondDerivativeIndices, edgeLengths, count);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
//    }
//    catch (std::bad_alloc &) {
//        return BEAGLE_ERROR_OUT_OF_MEMORY;
//    }
//    catch (std::out_of_range &) {
//        return BEAGLE_ERROR_OUT_OF_RANGE;
//    }
//    catch (...) {
//        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
//    }
}

int beagleUpdateTransitionMatricesGrad(int instance,
                                       const int* probabilityIndices,
                                       const double* edgeLengths,
                                       int count) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->updateTransitionMatricesGrad(probabilityIndices, edgeLengths, count);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
    }
    catch (std::bad_alloc &) {
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    catch (std::out_of_range &) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    catch (...) {
        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    }
}

int beagleUpdateTransitionMatricesWithModelCategories(int instance,
                             int* eigenIndices,
                             const int* probabilityIndices,
                             const int* firstDerivativeIndices,
                             const int* secondDerivativeIndices,
                             const double* edgeLengths,
                             int count) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
//    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->updateTransitionMatricesWithModelCategories(eigenIndices, probabilityIndices,
                                                        firstDerivativeIndices,
                                                        secondDerivativeIndices, edgeLengths, count);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
//    }
//    catch (std::bad_alloc &) {
//        return BEAGLE_ERROR_OUT_OF_MEMORY;
//    }
//    catch (std::out_of_range &) {
//        return BEAGLE_ERROR_OUT_OF_RANGE;
//    }
//    catch (...) {
//        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
//    }
}


int beagleUpdateTransitionMatricesWithMultipleModels(int instance,
                                                     const int* eigenIndices,
                                                     const int* categoryRateIndices,
                                                     const int* probabilityIndices,
                                                     const int* firstDerivativeIndices,
                                                     const int* secondDerivativeIndices,
                                                     const double* edgeLengths,
                                                     int count) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
    if (beagleInstance == NULL)
        return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    int returnValue = beagleInstance->updateTransitionMatricesWithMultipleModels(eigenIndices, categoryRateIndices,
                                                                                 probabilityIndices, firstDerivativeIndices,
                                                                                 secondDerivativeIndices, edgeLengths, count);
    DEBUG_END_TIME();
    DEBUG_END_ENERGY();
    return returnValue;
}


int beagleUpdatePartials(const int instance,
                         const BeagleOperation* operations,
                         int operationCount,
                         int cumulativeScalingIndex) {
    return beagleUpdatePartials_v5(instance, operations, operationCount, cumulativeScalingIndex, BEAGLE_PARTIALS_BOTTOM);
}

int beagleUpdatePartials_v5(const int instance,
                         const BeagleOperation* operations,
                         int operationCount,
                         int cumulativeScalingIndex,
                         BeaglePartialsType partialsType) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
//    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->updatePartials((const int*)operations, operationCount, cumulativeScalingIndex, partialsType);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
//    }
//    catch (std::bad_alloc &) {
//        return BEAGLE_ERROR_OUT_OF_MEMORY;
//    }
//    catch (std::out_of_range &) {
//        return BEAGLE_ERROR_OUT_OF_RANGE;
//    }
//    catch (...) {
//        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
//    }
}

int beagleUpdatePrePartials(const int instance,
                            const BeagleOperation* operations,
                            int operationCount,
                            int cumulativeScalingIndex){
    return beagleUpdatePrePartials_v5(instance, operations, operationCount, cumulativeScalingIndex, BEAGLE_PARTIALS_BOTTOM);
}

int beagleUpdatePrePartials_v5(const int instance,
                               const BeagleOperation* operations,
                               int operationCount,
                               int cumulativeScalingIndex,
                               BeaglePartialsType partialsType){
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
    if (beagleInstance == NULL)
        return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    int returnValue = beagleInstance->updatePrePartials((const int *) operations, operationCount,
                                                        cumulativeScalingIndex, partialsType);
    DEBUG_END_TIME();
    DEBUG_END_ENERGY();
    return returnValue;
}

int beagleUpdatePartialsByPartition(const int instance,
                                    const BeagleOperationByPartition* operations,
                                    int operationCount) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
    if (beagleInstance == NULL)
        return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    int returnValue = beagleInstance->updatePartialsByPartition((const int*)operations, operationCount);
    DEBUG_END_TIME();
    DEBUG_END_ENERGY();
    return returnValue;
}

int beagleUpdatePrePartialsByPartition(const int instance,
                                       const BeagleOperationByPartition* operations,
                                       int operationCount) {
    return beagleUpdatePrePartialsByPartition_v5(instance, operations, operationCount, BEAGLE_PARTIALS_BOTTOM);
}

int beagleUpdatePrePartialsByPartition_v5(const int instance,
                                          const BeagleOperationByPartition* operations,
                                          int operationCount,
                                          BeaglePartialsType partialsType) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
    if (beagleInstance == NULL)
        return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    int returnValue = beagleInstance->updatePrePartialsByPartition((const int*)operations, operationCount, partialsType);
    DEBUG_END_TIME();
    DEBUG_END_ENERGY();
    return returnValue;
}

int beagleWaitForPartials(const int instance,
                    const int* destinationPartials,
                    int destinationPartialsCount) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
//    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->waitForPartials(destinationPartials,
                                                  destinationPartialsCount);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
//    }
//    catch (std::bad_alloc &) {
//        return BEAGLE_ERROR_OUT_OF_MEMORY;
//    }
//    catch (std::out_of_range &) {
//        return BEAGLE_ERROR_OUT_OF_RANGE;
//    }
//    catch (...) {
//        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
//    }
}

int beagleAccumulateScaleFactors(int instance,
						   const int* scalingIndices,
						   int count,
						   int cumulativeScalingIndex) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
//    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
         return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->accumulateScaleFactors(scalingIndices, count, cumulativeScalingIndex);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
//    }
//    catch (std::bad_alloc &) {
//        return BEAGLE_ERROR_OUT_OF_MEMORY;
//    }
//    catch (std::out_of_range &) {
//        return BEAGLE_ERROR_OUT_OF_RANGE;
//    }
//    catch (...) {
//        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
//    }
}

int beagleAccumulateScaleFactorsByPartition(int instance,
                                            const int* scalingIndices,
                                            int count,
                                            int cumulativeScalingIndex,
                                            int partitionIndex) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
//    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
         return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->accumulateScaleFactorsByPartition(scalingIndices, count, cumulativeScalingIndex, partitionIndex);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
//    }
//    catch (std::bad_alloc &) {
//        return BEAGLE_ERROR_OUT_OF_MEMORY;
//    }
//    catch (std::out_of_range &) {
//        return BEAGLE_ERROR_OUT_OF_RANGE;
//    }
//    catch (...) {
//        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
//    }
}

int beagleRemoveScaleFactors(int instance,
                           const int* scalingIndices,
                           int count,
                           int cumulativeScalingIndex) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
//    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->removeScaleFactors(scalingIndices, count, cumulativeScalingIndex);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
//    }
//    catch (std::bad_alloc &) {
//        return BEAGLE_ERROR_OUT_OF_MEMORY;
//    }
//    catch (std::out_of_range &) {
//        return BEAGLE_ERROR_OUT_OF_RANGE;
//    }
//    catch (...) {
//        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
//    }
}

int beagleRemoveScaleFactorsByPartition(int instance,
                                        const int* scalingIndices,
                                        int count,
                                        int cumulativeScalingIndex,
                                        int partitionIndex) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
//    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->removeScaleFactorsByPartition(scalingIndices, count, cumulativeScalingIndex, partitionIndex);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
//    }
//    catch (std::bad_alloc &) {
//        return BEAGLE_ERROR_OUT_OF_MEMORY;
//    }
//    catch (std::out_of_range &) {
//        return BEAGLE_ERROR_OUT_OF_RANGE;
//    }
//    catch (...) {
//        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
//    }
}

int beagleResetScaleFactors(int instance,
                      int cumulativeScalingIndex) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
//    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->resetScaleFactors(cumulativeScalingIndex);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
//    }
//    catch (std::bad_alloc &) {
//        return BEAGLE_ERROR_OUT_OF_MEMORY;
//    }
//    catch (std::out_of_range &) {
//        return BEAGLE_ERROR_OUT_OF_RANGE;
//    }
//    catch (...) {
//        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
//    }
}

int beagleResetScaleFactorsByPartition(int instance,
                                       int cumulativeScalingIndex,
                                       int partitionIndex) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
//    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->resetScaleFactorsByPartition(cumulativeScalingIndex, partitionIndex);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
//    }
//    catch (std::bad_alloc &) {
//        return BEAGLE_ERROR_OUT_OF_MEMORY;
//    }
//    catch (std::out_of_range &) {
//        return BEAGLE_ERROR_OUT_OF_RANGE;
//    }
//    catch (...) {
//        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
//    }
}

int beagleCopyScaleFactors(int instance,
                           int destScalingIndex,
                           int srcScalingIndex) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    //    try {
    beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
    if (beagleInstance == NULL)
        return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    int returnValue = beagleInstance->copyScaleFactors(destScalingIndex, srcScalingIndex);
    DEBUG_END_TIME();
    DEBUG_END_ENERGY();
    return returnValue;
    //    }
    //    catch (std::bad_alloc &) {
    //        return BEAGLE_ERROR_OUT_OF_MEMORY;
    //    }
    //    catch (std::out_of_range &) {
    //        return BEAGLE_ERROR_OUT_OF_RANGE;
    //    }
    //    catch (...) {
    //        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    //    }
}

int beagleGetScaleFactors(int instance,
                           int srcScalingIndex,
                           double* scaleFactors) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    //    try {
    beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
    if (beagleInstance == NULL)
        return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    int returnValue = beagleInstance->getScaleFactors(srcScalingIndex, scaleFactors);
    DEBUG_END_TIME();
    DEBUG_END_ENERGY();
    return returnValue;
    //    }
    //    catch (std::bad_alloc &) {
    //        return BEAGLE_ERROR_OUT_OF_MEMORY;
    //    }
    //    catch (std::out_of_range &) {
    //        return BEAGLE_ERROR_OUT_OF_RANGE;
    //    }
    //    catch (...) {
    //        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    //    }
}

int beagleCalculateRootLogLikelihoods(int instance,
                                      const int* bufferIndices,
                                      const int* categoryWeightsIndices,
                                      const int* stateFrequenciesIndices,
                                      const int* cumulativeScaleIndices,
                                      int count,
                                      double* outSumLogLikelihood) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
//    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->calculateRootLogLikelihoods(bufferIndices, categoryWeightsIndices,
                                                           stateFrequenciesIndices,
                                                           cumulativeScaleIndices,
                                                           count,
                                                           outSumLogLikelihood);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();

#ifdef BEAGLE_DEBUG_FP_REDUCED_PRECISION
        union {double f; long l;} dfp;
        dfp.f = *outSumLogLikelihood;
        dfp.l = dfp.l & FP_REDUCED_PRECISION_MASK;
        *outSumLogLikelihood = dfp.f;
#endif

        return returnValue;
//    }
//    catch (std::bad_alloc &) {
//        return BEAGLE_ERROR_OUT_OF_MEMORY;
//    }
//    catch (std::out_of_range &) {
//        return BEAGLE_ERROR_OUT_OF_RANGE;
//    }
//    catch (...) {
//        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
//    }


}

int beagleCalculateRootLogLikelihoodsByPartition(int instance,
                                                 const int* bufferIndices,
                                                 const int* categoryWeightsIndices,
                                                 const int* stateFrequenciesIndices,
                                                 const int* cumulativeScaleIndices,
                                                 const int* partitionIndices,
                                                 int partitionCount,
                                                 int count,
                                                 double* outSumLogLikelihoodByPartition,
                                                 double* outSumLogLikelihood) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
//    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->calculateRootLogLikelihoodsByPartition(bufferIndices,
                                                                                 categoryWeightsIndices,
                                                                                 stateFrequenciesIndices,
                                                                                 cumulativeScaleIndices,
                                                                                 partitionIndices,
                                                                                 partitionCount,
                                                                                 count,
                                                                                 outSumLogLikelihoodByPartition,
                                                                                 outSumLogLikelihood);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();

#ifdef BEAGLE_DEBUG_FP_REDUCED_PRECISION
        union {double f; long l;} dfp;
        for(int i=0; i < partitionCount; i++) {
            dfp.f = outSumLogLikelihoodByPartition[i];
            dfp.l = dfp.l & FP_REDUCED_PRECISION_MASK;
            outSumLogLikelihoodByPartition[i] = dfp.f;
        }
        dfp.f = *outSumLogLikelihood;
        dfp.l = dfp.l & FP_REDUCED_PRECISION_MASK;
        *outSumLogLikelihood = dfp.f;
#endif

        return returnValue;

//    }
//    catch (std::bad_alloc &) {
//        return BEAGLE_ERROR_OUT_OF_MEMORY;
//    }
//    catch (std::out_of_range &) {
//        return BEAGLE_ERROR_OUT_OF_RANGE;
//    }
//    catch (...) {
//        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
//    }


}

int beagleCalculateEdgeLogLikelihoods(int instance,
                                      const int* parentBufferIndices,
                                      const int* childBufferIndices,
                                      const int* probabilityIndices,
                                      const int* firstDerivativeIndices,
                                      const int* secondDerivativeIndices,
                                      const int* categoryWeightsIndices,
                                      const int* stateFrequenciesIndices,
                                      const int* cumulativeScaleIndices,
                                      int count,
                                      double* outSumLogLikelihood,
                                      double* outSumFirstDerivative,
                                      double* outSumSecondDerivative) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
//    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->calculateEdgeLogLikelihoods(parentBufferIndices, childBufferIndices,
                                                           probabilityIndices,
                                                           firstDerivativeIndices,
                                                           secondDerivativeIndices, categoryWeightsIndices,
                                                           stateFrequenciesIndices, cumulativeScaleIndices,
                                                           count,
                                                           outSumLogLikelihood, outSumFirstDerivative,
                                                           outSumSecondDerivative);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();

#ifdef BEAGLE_DEBUG_FP_REDUCED_PRECISION
        union {double f; long l;} dfp;
        dfp.f = *outSumLogLikelihood;
        dfp.l = dfp.l & FP_REDUCED_PRECISION_MASK;
        *outSumLogLikelihood = dfp.f;
        dfp.f = *outSumFirstDerivative;
        dfp.l = dfp.l & FP_REDUCED_PRECISION_MASK;
        *outSumFirstDerivative = dfp.f;
        dfp.f = *outSumSecondDerivative;
        dfp.l = dfp.l & FP_REDUCED_PRECISION_MASK;
        *outSumSecondDerivative = dfp.f;
#endif

        return returnValue;
//    }
//    catch (std::bad_alloc &) {
//        return BEAGLE_ERROR_OUT_OF_MEMORY;
//    }
//    catch (std::out_of_range &) {
//        return BEAGLE_ERROR_OUT_OF_RANGE;
//    }
//    catch (...) {
//        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
//    }
}

int beagleCalculateEdgeLogLikelihoodsByPartition(int instance,
                                                 const int* parentBufferIndices,
                                                 const int* childBufferIndices,
                                                 const int* probabilityIndices,
                                                 const int* firstDerivativeIndices,
                                                 const int* secondDerivativeIndices,
                                                 const int* categoryWeightsIndices,
                                                 const int* stateFrequenciesIndices,
                                                 const int* cumulativeScaleIndices,
                                                 const int* partitionIndices,
                                                 int partitionCount,
                                                 int count,
                                                 double* outSumLogLikelihoodByPartition,
                                                 double* outSumLogLikelihood,
                                                 double* outSumFirstDerivativeByPartition,
                                                 double* outSumFirstDerivative,
                                                 double* outSumSecondDerivativeByPartition,
                                                 double* outSumSecondDerivative) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
//    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->calculateEdgeLogLikelihoodsByPartition(
                                                        parentBufferIndices,
                                                        childBufferIndices,
                                                        probabilityIndices,
                                                        firstDerivativeIndices,
                                                        secondDerivativeIndices,
                                                        categoryWeightsIndices,
                                                        stateFrequenciesIndices,
                                                        cumulativeScaleIndices,
                                                        partitionIndices,
                                                        partitionCount,
                                                        count,
                                                        outSumLogLikelihoodByPartition,
                                                        outSumLogLikelihood,
                                                        outSumFirstDerivativeByPartition,
                                                        outSumFirstDerivative,
                                                        outSumSecondDerivativeByPartition,
                                                        outSumSecondDerivative);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();

#ifdef BEAGLE_DEBUG_FP_REDUCED_PRECISION
        union {double f; long l;} dfp;
        for(int i=0; i < partitionCount; i++) {
            dfp.f = outSumLogLikelihoodByPartition[i];
            dfp.l = dfp.l & FP_REDUCED_PRECISION_MASK;
            outSumLogLikelihoodByPartition[i] = dfp.f;
            dfp.f = outSumFirstDerivativeByPartition[i];
            dfp.l = dfp.l & FP_REDUCED_PRECISION_MASK;
            outSumFirstDerivativeByPartition[i] = dfp.f;
            dfp.f = outSumSecondDerivativeByPartition[i];
            dfp.l = dfp.l & FP_REDUCED_PRECISION_MASK;
            outSumSecondDerivativeByPartition[i] = dfp.f;
        }
        dfp.f = *outSumLogLikelihood;
        dfp.l = dfp.l & FP_REDUCED_PRECISION_MASK;
        *outSumLogLikelihood = dfp.f;
#endif


        return returnValue;
//    }
//    catch (std::bad_alloc &) {
//        return BEAGLE_ERROR_OUT_OF_MEMORY;
//    }
//    catch (std::out_of_range &) {
//        return BEAGLE_ERROR_OUT_OF_RANGE;
//    }
//    catch (...) {
//        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
//    }
}

int beagleGetLogLikelihood(int instance,
                            double* outSumLogLikelihood) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
    if (beagleInstance == NULL)
        return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    int returnValue = beagleInstance->getLogLikelihood(outSumLogLikelihood);
    DEBUG_END_TIME();
    DEBUG_END_ENERGY();

#ifdef BEAGLE_DEBUG_FP_REDUCED_PRECISION
        union {double f; long l;} dfp;
        dfp.f = *outSumLogLikelihood;
        dfp.l = dfp.l & FP_REDUCED_PRECISION_MASK;
        *outSumLogLikelihood = dfp.f;
#endif

    return returnValue;
}

int beagleGetDerivatives(int instance,
                            double* outSumFirstDerivative,
                            double* outSumSecondDerivative) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
    if (beagleInstance == NULL)
        return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    int returnValue = beagleInstance->getDerivatives(outSumFirstDerivative,
                                                     outSumSecondDerivative);
    DEBUG_END_TIME();
    DEBUG_END_ENERGY();

#ifdef BEAGLE_DEBUG_FP_REDUCED_PRECISION
        union {double f; long l;} dfp;
        dfp.f = *outSumFirstDerivative;
        dfp.l = dfp.l & FP_REDUCED_PRECISION_MASK;
        *outSumFirstDerivative = dfp.f;
        dfp.f = *outSumSecondDerivative;
        dfp.l = dfp.l & FP_REDUCED_PRECISION_MASK;
        *outSumSecondDerivative = dfp.f;
#endif

    return returnValue;
}

int beagleGetSiteLogLikelihoods(int instance,
                                double* outLogLikelihoods) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
    if (beagleInstance == NULL)
        return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    int returnValue = beagleInstance->getSiteLogLikelihoods(outLogLikelihoods);
    DEBUG_END_TIME();
    DEBUG_END_ENERGY();

#ifdef BEAGLE_DEBUG_FP_REDUCED_PRECISION
        union {double f; long l;} dfp;
        for(int i=0; i < debugPatternCount; i++) {
            dfp.f = outLogLikelihoods[i];
            dfp.l = dfp.l & FP_REDUCED_PRECISION_MASK;
            outLogLikelihoods[i] = dfp.f;
        }
#endif

    return returnValue;
}

int beagleGetSiteDerivatives(int instance,
                             double* outFirstDerivatives,
                             double* outSecondDerivatives) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
    if (beagleInstance == NULL)
        return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    int returnValue = beagleInstance->getSiteDerivatives(outFirstDerivatives, outSecondDerivatives);
    DEBUG_END_TIME();
    DEBUG_END_ENERGY();

#ifdef BEAGLE_DEBUG_FP_REDUCED_PRECISION
        union {double f; long l;} dfp;
        for(int i=0; i < debugPatternCount; i++) {
            dfp.f = outFirstDerivatives[i];
            dfp.l = dfp.l & FP_REDUCED_PRECISION_MASK;
            outFirstDerivatives[i] = dfp.f;
            dfp.f = outSecondDerivatives[i];
            dfp.l = dfp.l & FP_REDUCED_PRECISION_MASK;
            outSecondDerivatives[i] = dfp.f;
        }
#endif

    return returnValue;
}

int beagleCalculateEdgeDerivatives(int instance,
                                   const int *postBufferIndices,
                                   const int *preBufferIndices,
                                   const int *derivativeMatrixIndices,
                                   const int *categoryWeightsIndices,
                                   int count,
                                   double *outDerivatives,
                                   double *outSumDerivatives,
                                   double *outSumSquaredDerivatives) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();

    beagle::BeagleImpl *beagleInstance = beagle::getBeagleInstance(instance);
    if (beagleInstance == NULL) {
        return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    }

    int returnValue = beagleInstance->calculateEdgeDerivatives(postBufferIndices,
                                                               preBufferIndices,
                                                               derivativeMatrixIndices,
                                                               categoryWeightsIndices,
                                                               NULL,
                                                               NULL,
                                                               count,
                                                               outDerivatives,
                                                               outSumDerivatives,
                                                               outSumSquaredDerivatives);

    DEBUG_END_TIME();
    DEBUG_END_ENERGY();

    return returnValue;
}

int beagleCalculateCrossProductDerivative(int instance,
                                   const int *postBufferIndices,
                                   const int *preBufferIndices,
                                   const int *categoryRatesIndices,
                                   const int *categoryWeightsIndices,
                                   const double *edgeLengths,
                                   int count,
                                   double *outSumDerivatives,
                                   double *outSumSquaredDerivatives) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();

    beagle::BeagleImpl *beagleInstance = beagle::getBeagleInstance(instance);
    if (beagleInstance == NULL) {
        return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    }

    int returnValue = beagleInstance->calculateCrossProducts(postBufferIndices,
                                                               preBufferIndices,
                                                               categoryRatesIndices,
                                                               categoryWeightsIndices,
                                                               edgeLengths,
                                                               count,
                                                               outSumDerivatives,
                                                               outSumSquaredDerivatives);

    DEBUG_END_TIME();
    DEBUG_END_ENERGY();

    return returnValue;
}

int beagleCalculateAdjointCrossProductDerivative(int instance,
                                   const int *postBufferIndices,
                                   const int *preBufferIndices,
                                   const int *eigenIndices,
                                   const int *categoryRatesIndices,
                                   const int *categoryWeightsIndices,
                                   const int rootPostOrderIndex,
                                   const int stateFrequenciesIndex,
                                   int count,
                                   double *outSumDerivatives,
                                   double *outSumSquaredDerivatives,
                                   const int *postScaleIndices,
                                   const int *preScaleIndices,
                                   const int cumulativeScaleIndex) {
    DEBUG_START_TIME();

    beagle::BeagleImpl *beagleInstance = beagle::getBeagleInstance(instance);
    if (beagleInstance == NULL) {
        return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    }

    int returnValue = beagleInstance->calculateAdjointCrossProducts(postBufferIndices,
                                                               preBufferIndices,
                                                               eigenIndices,
                                                               categoryRatesIndices,
                                                               categoryWeightsIndices,
                                                               rootPostOrderIndex,
                                                               stateFrequenciesIndex,
                                                               count,
                                                               outSumDerivatives,
                                                               outSumSquaredDerivatives,
                                                               postScaleIndices,
                                                               preScaleIndices,
                                                               cumulativeScaleIndex);

    DEBUG_END_TIME();

    return returnValue;
}

int beagleCalculateAdjointDerivative(
        const int instance,
        const BeagleBranchOperation *operations,
        const int categoryRatesIndex,
        const int categoryWeightsIndex,
        const int rootPostOrderIndex,
        const int stateFrequenciesIndex,
        const int operationCount,
        double *outSumDerivatives,
        double *outSumSquaredDerivatives) {
    DEBUG_START_TIME();

    beagle::BeagleImpl *beagleInstance = beagle::getBeagleInstance(instance);
    if (beagleInstance == NULL) {
        return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    }

    int returnValue = beagleInstance->calculateAdjointDerivative(
            operations,
            categoryRatesIndex,
            categoryWeightsIndex,
            rootPostOrderIndex,
            stateFrequenciesIndex,
            operationCount,
            outSumDerivatives,
            outSumSquaredDerivatives);

    DEBUG_END_TIME();

    return returnValue;
}

int beagleCalculateEdgeHessian(int instance,
                               const int* postBufferIndices,
                               const int* preBufferIndices,
                               const int* derivativeMatrixIndices,
                               const int* categoryWeightsIndices,
                               int count,
                               const BeagleOperation* preOrderOperations,
                               int operationCount,
                               double* outSumDerivatives,
                               double* outHessian) {
    DEBUG_START_TIME();
    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->calculateEdgeHessian(postBufferIndices, preBufferIndices,
                                                               derivativeMatrixIndices, categoryWeightsIndices, count,
                                                               preOrderOperations, operationCount,
                                                               outSumDerivatives, outHessian);
        DEBUG_END_TIME();
        return returnValue;
    }
    catch (std::bad_alloc &) {
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    catch (std::out_of_range &) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    catch (...) {
        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    }
}

int beagleCalculateEdgeDerivative(int instance, const int *postBufferIndices, const int *preBufferIndices,
                                  const int rootBufferIndex,
                                  const int *firstDerivativeIndices, const int *secondDerivativeIndices,
                                  const int categoryWeightsIndex, const int categoryRatesIndex,
                                  const int stateFrequenciesIndex, const int *cumulativeScaleIndices, int count,
                                  double *outFirstDerivative, double *outDiagonalSecondDerivative) {
    fprintf(stderr, "Function beagleCalculateEdgeDerivative is deprecated.\n");
    return BEAGLE_ERROR_NO_IMPLEMENTATION;
}

int beagleAllocateBastaGradBuffers(const int instance,
                                    int partialsCount) {
    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->allocateBastaGradBuffers(partialsCount);
        return returnValue;
    }
    catch (std::bad_alloc &) {
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    catch (std::out_of_range &) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    catch (...) {
        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    }
}

int beagleAllocateBastaBuffers(const int instance,
                                int bufferCount,
                                int bufferLength,
                                int partialsCount,
                                int initial,
                                int numThreads) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->allocateBastaBuffers(bufferCount, bufferLength, partialsCount, initial,
                                                               numThreads);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
    }
    catch (std::bad_alloc &) {
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    catch (std::out_of_range &) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    catch (...) {
        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    }
}


int beagleGetBastaBuffer(const int instance,
                         const int bufferIndex,
                         double* out) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->getBastaBuffer(bufferIndex, out);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
    }
    catch (std::bad_alloc &) {
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    catch (std::out_of_range &) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    catch (...) {
        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    }
}

int beagleAccumulateEigenBasisGradient(const int instance,
                                       int eigenIndex,
                                       int matrixAdjointBufferBase,
                                       const double* branchLengths,
                                       const int matrixCount,
                                       const int hasComplexEigenvalues,
                                       double* outRateGradient) {
    DEBUG_START_TIME();
    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->accumulateEigenBasisGradient(eigenIndex,
                                                                       matrixAdjointBufferBase,
                                                                       branchLengths,
                                                                       matrixCount, hasComplexEigenvalues,
                                                                       outRateGradient);
        DEBUG_END_TIME();
        return returnValue;
    }
    catch (std::bad_alloc &) {
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    catch (std::out_of_range &) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    catch (...) {
        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    }
}

int beagleUpdateBastaPartials(const int instance,
                              const BastaOperation* operations,
                              int operationCount,
                              const int* intervals,
                              int intervalCount,
                              int populationSizesIndex,
                              int coalescentIndex) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->updateBastaPartials((const int*) operations,
            operationCount, intervals, intervalCount, populationSizesIndex, coalescentIndex);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
    }
    catch (std::bad_alloc &) {
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    catch (std::out_of_range &) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    catch (...) {
        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    }
}

int beagleUpdateBastaPartialsGrad(const int instance,
                                const BastaOperation* operations,
                                int operationCount,
                                const int* intervals,
                                int intervalCount,
                                int populationSizesIndex,
                                int coalescentIndex) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->updateBastaPartialsGrad((const int*) operations,
            operationCount, intervals, intervalCount, populationSizesIndex, coalescentIndex);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
    }
    catch (std::bad_alloc &) {
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    catch (std::out_of_range &) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    catch (...) {
        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    }
}

int beagleAccumulateBastaPartials(const int instance,
                                  const BastaOperation* operations,
                                  int operationCount,
                                  const int* intervalStarts,
                                  int intervalCount,
                                  const double* intervalLengths,
                                  const int populationSizesIndex,
                                  int coalescentIndex,
                                  double* out) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->accumulateBastaPartials((const int*) operations, operationCount,
                                                                  intervalStarts, intervalCount, intervalLengths,
                                                                  populationSizesIndex, coalescentIndex,
                                                                  out);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
    }
    catch (std::bad_alloc &) {
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    catch (std::out_of_range &) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    catch (...) {
        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    }
}

int beagleAccumulateBastaPartialsGrad(const int instance,
                                  const BastaOperation* operations,
                                  int operationCount,
                                  const int* intervalStarts,
                                  int intervalCount,
                                  const double* intervalLengths,
                                  const int populationSizesIndex,
                                  int coalescentIndex,
                                  int eigenIndex,
                                  int partialAdjointBufferBase,
                                  int matrixAdjointBufferBase,
                                  double* popSizeGradOut,
                                  double* out) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->accumulateBastaPartialsGrad((const int*) operations, operationCount,
                                                                      intervalStarts, intervalCount, intervalLengths,
                                                                      populationSizesIndex, coalescentIndex,
                                                                      eigenIndex,
                                                                      partialAdjointBufferBase,
                                                                      matrixAdjointBufferBase,
                                                                      popSizeGradOut,
                                                                      out);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
    }
    catch (std::bad_alloc &) {
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    catch (std::out_of_range &) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    catch (...) {
        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    }
}

int beagleUploadBastaSlabMetadata(const int instance,
                                  const int* packed,
                                  int packedLen) {
    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->uploadBastaSlabMetadata(packed, packedLen);
        return returnValue;
    }
    catch (std::bad_alloc &) {
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    catch (std::out_of_range &) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    catch (...) {
        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    }
}

int beagleGetBastaSlabConstants(const int instance,
                                int* opsPerBlock,
                                int* indexOffsetPat) {
    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->getBastaSlabConstants(opsPerBlock, indexOffsetPat);
        return returnValue;
    }
    catch (std::bad_alloc &) {
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    catch (std::out_of_range &) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    catch (...) {
        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    }
}

int beagleSetBastaPopulationSizes(const int instance,
                                  const double* combinedSizesIntegrals,
                                  const int requiredStorageSize) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->setBastaPopulationSizes(combinedSizesIntegrals, requiredStorageSize);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
    }
    catch (std::bad_alloc &) {
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    catch (std::out_of_range &) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    catch (...) {
        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    }
}

int beagleSetBastaPopulationSizesBuffer(const int instance,
                                        const double* combinedSizesIntegrals,
                                        const int requiredStorageSize,
                                        const int bufferIndex) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->setBastaPopulationSizesBuffer(combinedSizesIntegrals, requiredStorageSize,
                                                                        bufferIndex);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
    }
    catch (std::bad_alloc &) {
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    catch (std::out_of_range &) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    catch (...) {
        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    }
}

int beagleSetCurrentPopulationSizeBuffer(const int instance,
                                         const int bufferIndex) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->setCurrentPopulationSizeBuffer(bufferIndex);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
    }
    catch (std::bad_alloc &) {
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    catch (std::out_of_range &) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    catch (...) {
        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    }
}

int beagleUpdateBastaPartials_v5(const int instance,
                                 const BastaOperation_v5* operations,
                                 int operationCount,
                                 const int* intervalStarts,
                                 int intervalCount,
                                 int populationSizeIndex,
                                 int coalescentIndex) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->updateBastaPartials_v5((const int*) operations, operationCount,
                                                                 intervalStarts, intervalCount,
                                                                 populationSizeIndex, coalescentIndex);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
    }
    catch (std::bad_alloc &) {
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    catch (std::out_of_range &) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    catch (...) {
        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    }
}

int beagleUpdateBastaPartialsGrad_v5(const int instance,
                                     const BastaOperation_v5* operations,
                                     int operationCount,
                                     const int* intervalStarts,
                                     int intervalCount,
                                     int populationSizeIndex,
                                     int coalescentIndex) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->updateBastaPartialsGrad_v5((const int*) operations, operationCount,
                                                                     intervalStarts, intervalCount,
                                                                     populationSizeIndex, coalescentIndex);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
    }
    catch (std::bad_alloc &) {
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    catch (std::out_of_range &) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    catch (...) {
        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    }
}

int beagleAccumulateBastaPartials_v5(const int instance,
                                     const BastaOperation_v5* operations,
                                     int operationCount,
                                     const int* intervalStarts,
                                     int intervalCount,
                                     const double* intervalLengths,
                                     const int populationSizesIndex,
                                     int coalescentIndex,
                                     double* out) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->accumulateBastaPartials_v5((const int*) operations, operationCount,
                                                                     intervalStarts, intervalCount, intervalLengths,
                                                                     populationSizesIndex, coalescentIndex,
                                                                     out);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
    }
    catch (std::bad_alloc &) {
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    catch (std::out_of_range &) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    catch (...) {
        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    }
}

int beagleAccumulateBastaPartialsGrad_v5(const int instance,
                                         const BastaOperation_v5* operations,
                                         int operationCount,
                                         const int* intervalStarts,
                                         int intervalCount,
                                         const double* intervalLengths,
                                         const int populationSizesIndex,
                                         int coalescentIndex,
                                         int eigenIndex,
                                         int partialAdjointBufferBase,
                                         int matrixAdjointBufferBase,
                                         double* popSizeGradOut,
                                         double* out) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->accumulateBastaPartialsGrad_v5((const int*) operations, operationCount,
                                                                         intervalStarts, intervalCount,
                                                                         intervalLengths,
                                                                         populationSizesIndex, coalescentIndex,
                                                                         eigenIndex,
                                                                         partialAdjointBufferBase,
                                                                         matrixAdjointBufferBase,
                                                                         popSizeGradOut,
                                                                         out);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
    }
    catch (std::bad_alloc &) {
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    catch (std::out_of_range &) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    catch (...) {
        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    }
}

int beagleAllocateMtbdBuffers(const int instance,
                              const int extinctionPointCapacity,
                              const int tableNodeCapacity,
                              const int operationCapacity,
                              const double cellRateTime,
                              const double blockRateTime,
                              const int tableReadOrder,
                              const int magnusOrder,
                              const MtbdTableIndexPlan* plan) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->allocateMtbdBuffers(extinctionPointCapacity, tableNodeCapacity,
                                                              operationCapacity, cellRateTime, blockRateTime,
                                                              tableReadOrder, magnusOrder, plan);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
    }
    catch (std::bad_alloc &) {
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    catch (std::out_of_range &) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    catch (...) {
        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    }
}

int beagleUpdateMtbdTable(const int instance,
                          const MtbdExtinctionGrid* grid,
                          const double* pieceAges,
                          const int* pieceSteps,
                          const int* pieceEpochs,
                          const double* changeTimes,
                          const MtbdRateBuffers* rates) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->updateMtbdTable(grid, pieceAges, pieceSteps, pieceEpochs, changeTimes,
                                                          rates);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
    }
    catch (std::bad_alloc &) {
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    catch (std::out_of_range &) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    catch (...) {
        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    }
}

int beagleUpdateMtbdPartials(const int instance,
                             const MtbdOperation* operations,
                             int operationCount,
                             const double* opAges,
                             const MtbdRateBuffers* rates) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->updateMtbdPartials((const int*) operations, operationCount, opAges,
                                                             rates);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
    }
    catch (std::bad_alloc &) {
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    catch (std::out_of_range &) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    catch (...) {
        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    }
}

int beagleUpdateMtbdPartialsIncremental(const int instance,
                                        const MtbdOperation* operations,
                                        int operationCount,
                                        const double* opAges,
                                        const MtbdTreeOperation* trees,
                                        int treeCount,
                                        const double* treeAges,
                                        const int* nodeRows,
                                        const MtbdRateBuffers* rates,
                                        double* outTreeLogLikelihoods) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->updateMtbdPartialsIncremental((const int*) operations, operationCount,
                                                                        opAges, (const int*) trees, treeCount,
                                                                        treeAges, nodeRows, rates,
                                                                        outTreeLogLikelihoods);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
    }
    catch (std::bad_alloc &) {
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    catch (std::out_of_range &) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    catch (...) {
        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    }
}

int beagleAccumulateMtbdPartials(const int instance,
                                 const MtbdOperation* operations,
                                 int operationCount,
                                 const MtbdTreeOperation* trees,
                                 int treeCount,
                                 const double* treeAges,
                                 const MtbdRateBuffers* rates,
                                 double* outTreeLogLikelihoods) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->accumulateMtbdPartials((const int*) operations, operationCount,
                                                                 (const int*) trees, treeCount, treeAges, rates,
                                                                 outTreeLogLikelihoods);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
    }
    catch (std::bad_alloc &) {
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    catch (std::out_of_range &) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    catch (...) {
        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    }
}

int beagleAccumulateMtbdPartialsGrad(const int instance,
                                     const MtbdOperation* operations,
                                     int operationCount,
                                     const MtbdTreeOperation* trees,
                                     int treeCount,
                                     const double* treeAges,
                                     const MtbdRateBuffers* rates,
                                     int partialAdjointBufferBase,
                                     int matrixAdjointBufferBase,
                                     double* treeRateGradients) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->accumulateMtbdPartialsGrad((const int*) operations, operationCount,
                                                                     (const int*) trees, treeCount, treeAges, rates,
                                                                     partialAdjointBufferBase,
                                                                     matrixAdjointBufferBase,
                                                                     treeRateGradients);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
    }
    catch (std::bad_alloc &) {
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    catch (std::out_of_range &) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    catch (...) {
        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    }
}

int beagleUpdateMtbdFlowCellsGrad(const int instance,
                                  const MtbdRateBuffers* rates,
                                  int matrixAdjointBufferBase,
                                  double* rateGradient) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->updateMtbdFlowCellsGrad(rates, matrixAdjointBufferBase, rateGradient);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
    }
    catch (std::bad_alloc &) {
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    catch (std::out_of_range &) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    catch (...) {
        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    }
}

int beagleUpdateMtbdExtinctionGrad(const int instance,
                                   const MtbdRateBuffers* rates,
                                   double* rateGradient) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->updateMtbdExtinctionGrad(rates, rateGradient);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
    }
    catch (std::bad_alloc &) {
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    catch (std::out_of_range &) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    catch (...) {
        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    }
}

int beagleGetMtbdBuffer(const int instance,
                        const int bufferIndex,
                        double* out) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->getMtbdBuffer(bufferIndex, out);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
    }
    catch (std::bad_alloc &) {
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    catch (std::out_of_range &) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    catch (...) {
        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    }
}

int beagleSetMtbdBuffer(const int instance,
                        const int bufferIndex,
                        const double* in) {
    DEBUG_START_TIME();
    DEBUG_START_ENERGY();
    try {
        beagle::BeagleImpl* beagleInstance = beagle::getBeagleInstance(instance);
        if (beagleInstance == NULL)
            return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
        int returnValue = beagleInstance->setMtbdBuffer(bufferIndex, in);
        DEBUG_END_TIME();
        DEBUG_END_ENERGY();
        return returnValue;
    }
    catch (std::bad_alloc &) {
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    }
    catch (std::out_of_range &) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    catch (...) {
        return BEAGLE_ERROR_UNIDENTIFIED_EXCEPTION;
    }
}
