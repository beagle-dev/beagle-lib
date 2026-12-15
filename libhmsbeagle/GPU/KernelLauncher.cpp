/*
 *
 * Copyright 2009 Phylogenetic Likelihood Working Group
 *
 * This file is part of BEAGLE.
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 *
 * @author Marc Suchard
 * @author Daniel Ayres
 */

/**************INCLUDES***********/
#ifdef HAVE_CONFIG_H
#include "libhmsbeagle/config.h"
#endif

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "libhmsbeagle/beagle.h"
#include "libhmsbeagle/GPU/GPUImplDefs.h"
#include "libhmsbeagle/GPU/KernelLauncher.h"

/**************CODE***********/

// A sync after a launch that only orders it before the next one. TinyGPU runs a process's launches in order on one queue
// and flushes and waits for them before every copy, so there it would only add a round trip to the eGPU per launch
// (STATUS.md R120); the other frameworks keep it.
#ifdef FW_TINYGPU
#define SYNCHRONIZE_FOR_ORDER()
#else
#define SYNCHRONIZE_FOR_ORDER() gpu->SynchronizeDevice()
#endif

#ifdef CUDA
namespace cuda_device {
#elif defined(FW_TINYGPU)
namespace tinygpu_device {
#elif defined(FW_METAL)
namespace metal_device {
#else
namespace opencl_device {
#endif

REAL* ones = NULL; // TODO: Memory leak, need to free at some point.

KernelLauncher::KernelLauncher(GPUInterface* inGpu) {
    gpu = inGpu;
    SetupKernelBlocksAndGrids(); // Delegate, so can be overridden as necessary
    LoadKernels(); // Delegate, so can be overridden as necessary
}

KernelLauncher::~KernelLauncher() {
}

void KernelLauncher::SetupKernelBlocksAndGrids() {
    kCPUImplementation = false;
    kAppleCPUImplementation = false;
    kAdjointBlockSizeN = ADJOINT_BLOCK_SP_N_DEFAULT;

#ifdef FW_OPENCL
    BeagleDeviceImplementationCodes deviceCode = gpu->GetDeviceImplementationCode(-1);
    if (deviceCode == BEAGLE_OPENCL_DEVICE_INTEL_CPU ||
        deviceCode == BEAGLE_OPENCL_DEVICE_INTEL_MIC ||
        deviceCode == BEAGLE_OPENCL_DEVICE_AMD_CPU) {
        kCPUImplementation = true;
    } else if (deviceCode == BEAGLE_OPENCL_DEVICE_APPLE_CPU) {
        kCPUImplementation = true;
        kAppleCPUImplementation = true;
    }
    // the devices whose kernels GPUInterface::SetDevice builds with FW_OPENCL_AMDGPU
    if (deviceCode == BEAGLE_OPENCL_DEVICE_AMD_GPU ||
        deviceCode == BEAGLE_OPENCL_DEVICE_APPLE_AMD_GPU ||
        deviceCode == BEAGLE_OPENCL_DEVICE_APPLE_APPLE_GPU) {
        kAdjointBlockSizeN = ADJOINT_BLOCK_SP_N_AMDGPU;
    }
#elif defined(FW_METAL)
    kAdjointBlockSizeN = ADJOINT_BLOCK_SP_N_AMDGPU; // GPUInterfaceMetal.mm builds every Metal library with FW_OPENCL_AMDGPU
#endif

    kPaddedStateCount = gpu->kernelResource->paddedStateCount;
    kCategoryCount = gpu->kernelResource->categoryCount;
    kPatternCount = gpu->kernelResource->patternCount;
    kUnpaddedPatternCount = gpu->kernelResource->unpaddedPatternCount;
    kMultiplyBlockSize = gpu->kernelResource->multiplyBlockSize;
    kSumIntervalBlockSize = gpu->kernelResource->sumIntervalBlockSize;
    kSumAcrossBlockSize = gpu->kernelResource->sumAcrossBlockSize;
    kPatternBlockSize = gpu->kernelResource->patternBlockSize;
    kSlowReweighing = gpu->kernelResource->slowReweighing;
    kMatrixBlockSize = gpu->kernelResource->matrixBlockSize;
    kSumSitesBlockSize = SUM_SITES_BLOCK_SIZE;
    kFlags = gpu->kernelResource->flags;
    if (getenv("ADJBENCH_DEBUG_BLOCKSIZE"))
        fprintf(stderr, "DEBUG kPaddedStateCount=%d kPatternBlockSize=%d\n",
                kPaddedStateCount, kPatternBlockSize);

    // Set up block/grid for transition matrices computation
    bgTransitionProbabilitiesBlock = Dim3Int(kMultiplyBlockSize, kMultiplyBlockSize);
    bgTransitionProbabilitiesGrid = Dim3Int(kPaddedStateCount/kMultiplyBlockSize,
                                            kPaddedStateCount/kMultiplyBlockSize);
    if(kPaddedStateCount % kMultiplyBlockSize != 0) {
        bgTransitionProbabilitiesGrid.x += 1;
        bgTransitionProbabilitiesGrid.y += 1;
    }

    // Set up block/grid for peeling computation
    if (kPaddedStateCount == 4) {
        if (kCPUImplementation) {
            bgPeelingBlock = Dim3Int(kPatternBlockSize, 1);
            bgPeelingGrid  = Dim3Int(kPatternCount / kPatternBlockSize, kCategoryCount);
        } else {
            bgPeelingBlock = Dim3Int(16, kPatternBlockSize);
            bgPeelingGrid  = Dim3Int(kPatternCount / (kPatternBlockSize * 4),
                                     kCategoryCount);
            if (kPatternCount % (kPatternBlockSize * 4) != 0) {
                bgPeelingGrid.x += 1;
            }
        }
    } else {
        if (kAppleCPUImplementation) {
            bgPeelingBlock = Dim3Int(kPaddedStateCount, 1, 1);
            bgPeelingGrid  = Dim3Int(kPatternCount / kPatternBlockSize, kPatternBlockSize, kCategoryCount);
        } else if (kCPUImplementation) {
            bgPeelingBlock = Dim3Int(kPaddedStateCount, kPatternBlockSize, 1);
            bgPeelingGrid  = Dim3Int(kPatternCount / kPatternBlockSize, 1, kCategoryCount);
        } else {
            bgPeelingBlock = Dim3Int(kPaddedStateCount, kPatternBlockSize);
            bgPeelingGrid  = Dim3Int(kPatternCount / kPatternBlockSize, kCategoryCount);
        }
        if (!kCPUImplementation && (kPatternCount % kPatternBlockSize != 0)) {
            bgPeelingGrid.x += 1;
        }
    }

    // Set up block/grid for spectral peeling kernels.
    // Spectral kernels always use a (state, patIdx) thread layout regardless of state count:
    //   KW_LOCAL_ID_0 = state (0..S-1), KW_LOCAL_ID_1 = patIdx (0..PBS-1)
    //   KW_GROUP_ID_0 = pattern block,  KW_GROUP_ID_1 = category
    // For kPaddedStateCount == 4, bgPeelingBlock uses (16, PBS) to pack state+pat into
    // dimension 0 (non-spectral layout), so a separate spectral block/grid is required.
    // For kPaddedStateCount >= 16, bgPeelingBlock == (S, PBS) already matches the
    // spectral layout, but we set bgSpectralPeelingBlock explicitly for clarity.
    bgSpectralPeelingBlock = Dim3Int(kPaddedStateCount, kPatternBlockSize);
    bgSpectralPeelingGrid  = Dim3Int(kPatternCount / kPatternBlockSize, kCategoryCount);
    if (kPatternCount % kPatternBlockSize != 0)
        bgSpectralPeelingGrid.x += 1;

    // Set up block/grid for likelihood computation
    if (kPaddedStateCount == 4) {
        int likePatternBlockSize = kPatternBlockSize;
        if (kCPUImplementation) {
            bgLikelihoodBlock = Dim3Int(likePatternBlockSize,1);
        } else {
            bgLikelihoodBlock = Dim3Int(4,likePatternBlockSize);
        }
        bgLikelihoodGrid = Dim3Int(kPatternCount/likePatternBlockSize);
        if (kPatternCount % likePatternBlockSize != 0)
            bgLikelihoodGrid.x += 1;
    } else {
        if (kCPUImplementation) {
            bgLikelihoodBlock = Dim3Int(1);
        } else {
            bgLikelihoodBlock = Dim3Int(kPaddedStateCount);
        }
        bgLikelihoodGrid  = Dim3Int(kPatternCount);
    }

    // Set up block/grid for cross-product computation
    if (kPaddedStateCount == 4) {
        bgCrossProductBlock = Dim3Int(16,1,1);
        bgCrossProductGrid = Dim3Int(1,1,1);
    } else {
        bgCrossProductBlock = Dim3Int(256, 1, 1);
        const int array = kPaddedStateCount / 16;
        bgCrossProductGrid = Dim3Int(1,1, array * array);
    }

    // Set up block/grid for derivative computation
    if (kPaddedStateCount == 4) {
        if (kCPUImplementation) {
            bgDerivativeBlock = Dim3Int(kPatternBlockSize, 1);
            bgDerivativeGrid  = Dim3Int(kPatternCount / kPatternBlockSize, 1);
        } else {
            bgDerivativeBlock = Dim3Int(16, kPatternBlockSize);
            bgDerivativeGrid  = Dim3Int(kPatternCount / (kPatternBlockSize * 4),
                                        1);
            if (kPatternCount % (kPatternBlockSize * 4) != 0) {
                bgDerivativeGrid.x += 1;
            }
        }
    } else {
        if (kAppleCPUImplementation) {
            bgDerivativeBlock = Dim3Int(kPaddedStateCount, 1, 1);
            bgDerivativeGrid  = Dim3Int(kPatternCount / kPatternBlockSize, kPatternBlockSize, 1);
        } else if (kCPUImplementation) {
            bgDerivativeBlock = Dim3Int(kPaddedStateCount, kPatternBlockSize, 1);
            bgDerivativeGrid  = Dim3Int(kPatternCount / kPatternBlockSize, 1, 1);
        } else {
            bgDerivativeBlock = Dim3Int(kPaddedStateCount, kPatternBlockSize);
            bgDerivativeGrid  = Dim3Int(kPatternCount / kPatternBlockSize, 1);
        }
        if (!kCPUImplementation && (kPatternCount % kPatternBlockSize != 0)) {
            bgDerivativeGrid.x += 1;
        }
    }

    // Set up block/grid for scale factor accumulation
    bgAccumulateBlock = Dim3Int(kPatternBlockSize);
    if (kFlags & BEAGLE_FLAG_SCALING_AUTO)
        bgAccumulateGrid  = Dim3Int(kPatternCount / kPatternBlockSize, kCategoryCount);
    else
        bgAccumulateGrid  = Dim3Int(kPatternCount / kPatternBlockSize);

    if (kPatternCount % kPatternBlockSize != 0)
        bgAccumulateGrid.x += 1;

    // Set up block/grid for scaling partials
    if (kCPUImplementation) {
        bgScaleBlock = Dim3Int(kPatternBlockSize);
        bgScaleGrid  = Dim3Int(kPatternCount/kPatternBlockSize);
    } else {
        if (kSlowReweighing) {
            bgScaleBlock = Dim3Int(kPaddedStateCount);
            bgScaleGrid  = Dim3Int(kPatternCount);
        } else {
            if (kPaddedStateCount == 4) {
                bgScaleBlock = Dim3Int(16, kMatrixBlockSize);
                bgScaleGrid  = Dim3Int(kPatternCount / 4, kCategoryCount/kMatrixBlockSize);
                if (kPatternCount % 4 != 0) {
                    bgScaleGrid.x += 1; //
                    fprintf(stderr,"PATTERNS SHOULD BE PADDED! Inform Marc, please.\n");
                    exit(-1);
                }
            } else {
                bgScaleBlock = Dim3Int(kPaddedStateCount, kMatrixBlockSize);
                bgScaleGrid  = Dim3Int(kPatternCount, kCategoryCount/kMatrixBlockSize);
            }
            if (kCategoryCount % kMatrixBlockSize != 0)
                bgScaleGrid.y += 1;
            if (bgScaleGrid.y > 1) {
                fprintf(stderr, "Not yet implemented! Try slow reweighing.\n");
                exit(-1);
            }
        }
    }

    // Set up block for site likelihood accumulation
    if (kCPUImplementation) {
        bgSumSitesBlock = Dim3Int(1);
    } else {
        bgSumSitesBlock = Dim3Int(kSumSitesBlockSize);
    }
    bgSumSitesGrid  = Dim3Int(kUnpaddedPatternCount / kSumSitesBlockSize);
    if (kUnpaddedPatternCount % kSumSitesBlockSize != 0)
        bgSumSitesGrid.x += 1;

    // Set up block for multiple node accumulation
    if (kCPUImplementation) {
        bgMultiNodeSumBlock = Dim3Int(1);
    } else {
        bgMultiNodeSumBlock = Dim3Int(MULTI_NODE_SUM_BLOCK_SIZE);
    }
    bgMultiNodeSumGrid  = Dim3Int(1);

    // Set up block for reordering partials
    if (kAppleCPUImplementation) {
        bgReorderPatternsBlock = Dim3Int(REORDER_BLOCK_SIZE_APPLECPU);
    } else if (kCPUImplementation) {
        bgReorderPatternsBlock = Dim3Int(REORDER_BLOCK_SIZE_CPU);
    } else {
        bgReorderPatternsBlock = Dim3Int(kPaddedStateCount, REORDER_BLOCK_SIZE);
    }
    bgReorderPatternsGrid = Dim3Int((kUnpaddedPatternCount + REORDER_BLOCK_SIZE - 1) / REORDER_BLOCK_SIZE, kCategoryCount);

    //Set up block for basta partials

    bgBastaPeelingBlock = Dim3Int(kPaddedStateCount, kSumAcrossBlockSize);
    bgBastaPeelingGrid = Dim3Int(10,1);

    bgBastaReductionBlock = Dim3Int(kPaddedStateCount, kSumIntervalBlockSize);
    bgBastaReductionGrid = Dim3Int(10,1);

    // bgBastaPreBlock = Dim3Int(32);
    // bgBastaPreGrid = Dim3Int(1);

    bgBastaSumBlock = Dim3Int(kSumAcrossBlockSize * kPaddedStateCount);
    bgBastaSumGrid = Dim3Int(10);

    bgAdjointBastaPeelingBlock = Dim3Int(kPaddedStateCount, kSumAcrossBlockSize);
    bgAdjointBastaPeelingGrid = Dim3Int(10, 1);

    int hazardMaxIntervalsPerBlock = gpu->kernelResource->hazardMaxIntervalsPerBlock;
    int hazardIntervalsPerBlock = 1024 / kPaddedStateCount;
    if (hazardIntervalsPerBlock > hazardMaxIntervalsPerBlock)
        hazardIntervalsPerBlock = hazardMaxIntervalsPerBlock;
    if (hazardIntervalsPerBlock < 2) hazardIntervalsPerBlock = 2;
    bgHazardAdjointBlock = Dim3Int(kPaddedStateCount, hazardIntervalsPerBlock);

    bgEigenTileBlock = Dim3Int(16, 16);
    bgReduceBlock = Dim3Int(256, 1);

    bgCoalescentSlabBlock = Dim3Int(kPaddedStateCount,
                                    (unsigned int)gpu->kernelResource->coalEventsPerBlock);
    bgPartialProjectBlock = Dim3Int(kPaddedStateCount,
                                    (unsigned int)gpu->kernelResource->projectOpsPerBlock);
    bgHazardEigenBlock = Dim3Int(kPaddedStateCount,
                                 (unsigned int)gpu->kernelResource->heigOpsPerBlock);

    kSlabOpsPerBlock = (unsigned int)gpu->kernelResource->slabOpsPerBlock;
    bgSlabSegLocalBlock = Dim3Int(kPaddedStateCount, kSlabOpsPerBlock);
    bgSlabSegApplyBlock = Dim3Int(kPaddedStateCount, kSlabOpsPerBlock);
}



void KernelLauncher::LoadKernels() {

#ifdef FW_OPENCL_TESTING
	fMatrixMulADB = gpu->GetFunction("kernelMatrixMulADB");
    fPartialsPartialsByPatternBlockCoherent = gpu->GetFunction(
            "kernelPartialsPartialsNoScale");
    fIntegrateLikelihoods = gpu->GetFunction("kernelIntegrateLikelihoods");
    fSumSites1 = gpu->GetFunction("kernelSumSites1");
#else

	fMatrixConvolution = gpu ->GetFunction("kernelMatrixConvolution");

	fMatrixTranspose = gpu->GetFunction("kernelMatrixTranspose");

    if (kFlags & BEAGLE_FLAG_EIGEN_COMPLEX) {
        fMatrixMulADBMulti = gpu->GetFunction("kernelMatrixMulADBComplexMulti");
    } else {
        fMatrixMulADBMulti = gpu->GetFunction("kernelMatrixMulADBMulti");
    }

    fMatrixMulADBFirstDeriv = gpu->GetFunction("kernelMatrixMulADBFirstDeriv");

    fMatrixMulADBSecondDeriv = gpu->GetFunction("kernelMatrixMulADBSecondDeriv");

	if (kFlags & BEAGLE_FLAG_EIGEN_COMPLEX) {
		fMatrixMulADB = gpu->GetFunction("kernelMatrixMulADBComplex");
	} else {
		fMatrixMulADB = gpu->GetFunction("kernelMatrixMulADB");
	}

    fPartialsPartialsByPatternBlockCoherent = gpu->GetFunction(
            (kFlags & BEAGLE_FLAG_SPECTRAL_REPRESENTATION) ?
            "kernelPartialsPartialsNoScaleSpectral" :
            "kernelPartialsPartialsNoScale");

//    fPartialsPartialsByPatternBlockCoherentTensorCores = gpu->GetFunction(
//            "kernelPartialsPartialsNoScaleTensorCores");

    fPartialsPartialsByPatternBlockFixedScaling = gpu->GetFunction(
            (kFlags & BEAGLE_FLAG_SPECTRAL_REPRESENTATION) ?
            "kernelPartialsPartialsFixedScaleSpectral" :
            "kernelPartialsPartialsFixedScale");

    fPartialsPartialsByPatternBlockAutoScaling = gpu->GetFunction(
            (kFlags & BEAGLE_FLAG_SPECTRAL_REPRESENTATION) ?
            "kernelPartialsPartialsAutoScaleSpectral" :
            "kernelPartialsPartialsAutoScale");

    fPartialsPartialsGrowing = gpu->GetFunction("kernelPartialsPartialsGrowing");
    fPartialsStatesGrowing   = gpu->GetFunction("kernelPartialsStatesGrowing");

//    fPartialsPartialsGrowingTensorCores = gpu->GetFunction(
//            "kernelPartialsPartialsGrowingTensorCores");

    if (kFlags & BEAGLE_FLAG_SPECTRAL_REPRESENTATION) {
        fPartialsPartialsGrowingSpectral       = gpu->GetFunction("kernelPartialsPartialsGrowingSpectral");
        fPartialsStatesGrowingSpectral         = gpu->GetFunction("kernelPartialsStatesGrowingSpectral");
        fPartialsPartialsGrowingTopSpectral    = gpu->GetFunction("kernelPartialsPartialsGrowingTopSpectral");
        fPartialsStatesGrowingTopSpectral      = gpu->GetFunction("kernelPartialsStatesGrowingTopSpectral");
        fPartialsPartialsGrowingTopRootSpectral= gpu->GetFunction("kernelPartialsPartialsGrowingTopRootSpectral");
        fPartialsStatesGrowingTopRootSpectral  = gpu->GetFunction("kernelPartialsStatesGrowingTopRootSpectral");
        fPartialsDegree2NoScaleSpectral        = gpu->GetFunction("kernelPartialsDegree2NoScaleSpectral");
        fPartialsDegree2FixedScaleSpectral     = gpu->GetFunction("kernelPartialsDegree2FixedScaleSpectral");
        fStatesDegree2NoScaleSpectral          = gpu->GetFunction("kernelStatesDegree2NoScaleSpectral");
        fStatesDegree2FixedScaleSpectral       = gpu->GetFunction("kernelStatesDegree2FixedScaleSpectral");
        fPartialsDegree2GrowingSpectral        = gpu->GetFunction("kernelPartialsDegree2GrowingSpectral");
        fPartialsDivideSpectral                = gpu->GetFunction("kernelPartialsDivideSpectral");

        if (kPaddedStateCount != 4) {
            fPruningLevel        = gpu->GetFunction("kernelPruningLevel");
            fGrowingLevel        = gpu->GetFunction("kernelGrowingLevel");
            fGrowingTopLevel     = gpu->GetFunction("kernelGrowingTopLevel");
            fGrowingTopRootLevel = gpu->GetFunction("kernelGrowingTopRootLevel");
        }
    }

    kAdjoint = !kCPUImplementation || (kFlags & BEAGLE_FLAG_SPECTRAL_REPRESENTATION) != 0;
    // the edge Hessian: loaded at its first call (supportsHessian)
    fHessianZero = fHessianBranch = fHessianBranchSites = fHessianSlotSums = fHessianNode = 0;
    fHessianChildDots = fHessianWalk = fHessianGemm = fHessianOuter = fHessianChain = fHessianChainReduce = fHessianAssemble = 0;
    kHessianChainX = false;
    fHessianBeta = 0;
    kHessian = false;
    kHessianLoaded = false;
    if (kAdjoint) {
        if (kPaddedStateCount == 4) {
            fAdjointMerged4 = gpu->GetFunction("kernelAdjointMerged4");
        } else {
            fAdjointMergedN = gpu->GetFunction("kernelAdjointMergedN");
            fAdjointLowRankPrepN   = gpu->GetFunction("kernelAdjointLowRankPrepN");
            fAdjointLowRankSlabN   = gpu->GetFunction("kernelAdjointLowRankSlabN");
            fAdjointLowRankReduceN = gpu->GetFunction("kernelAdjointLowRankReduceN");
        }
        fAdjointScaledSiteLogLk = gpu->GetFunction("kernelAdjointScaledSiteLogLk");
    }

    fPartialsPartialsEdgeFirstDerivatives = gpu->GetFunction(
            "kernelPartialsPartialsEdgeFirstDerivatives");

    fPartialsStatesEdgeFirstDerivatives = gpu->GetFunction(
            "kernelPartialsStatesEdgeFirstDerivatives");

    fMultipleNodeSiteReduction = gpu->GetFunction(
            "kernelMultipleNodeSiteReduction");

    fMultipleNodeSiteSquaredReduction = gpu->GetFunction(
            "kernelMultipleNodeSiteSquaredReduction");

    fPartialsPartialsCrossProducts = gpu->GetFunction(
            "kernelPartialsPartialsCrossProducts");

    fPartialsStatesCrossProducts = gpu->GetFunction(
            "kernelPartialsStatesCrossProducts");

    if (kPaddedStateCount == 4) { // TODO Temporary hack until kernels are written
    fPartialsPartialsByPatternBlockCheckScaling = gpu->GetFunction(
            "kernelPartialsPartialsCheckScale");


    fPartialsPartialsByPatternBlockFixedCheckScaling = gpu->GetFunction(
           "kernelPartialsPartialsFixedCheckScale");
    }

    fStatesPartialsByPatternBlockCoherent = gpu->GetFunction(
            (kFlags & BEAGLE_FLAG_SPECTRAL_REPRESENTATION) ?
            "kernelStatesPartialsNoScaleSpectral" :
            "kernelStatesPartialsNoScale");

    fStatesStatesByPatternBlockCoherent = gpu->GetFunction(
            (kFlags & BEAGLE_FLAG_SPECTRAL_REPRESENTATION) ?
            "kernelStatesStatesNoScaleSpectral" :
            "kernelStatesStatesNoScale");

//    if (kPaddedStateCount != 4) {
        fStatesPartialsByPatternBlockFixedScaling = gpu->GetFunction(
            (kFlags & BEAGLE_FLAG_SPECTRAL_REPRESENTATION) ?
            "kernelStatesPartialsFixedScaleSpectral" :
            "kernelStatesPartialsFixedScale");

        fStatesStatesByPatternBlockFixedScaling = gpu->GetFunction(
            (kFlags & BEAGLE_FLAG_SPECTRAL_REPRESENTATION) ?
            "kernelStatesStatesFixedScaleSpectral" :
            "kernelStatesStatesFixedScale");
//    }

    fPartialsPartialsEdgeLikelihoods = gpu->GetFunction(
            "kernelPartialsPartialsEdgeLikelihoods");

    fPartialsPartialsEdgeLikelihoodsSecondDeriv = gpu->GetFunction(
            "kernelPartialsPartialsEdgeLikelihoodsSecondDeriv");

    fStatesPartialsEdgeLikelihoods = gpu->GetFunction(
            "kernelStatesPartialsEdgeLikelihoods");

    fStatesPartialsEdgeLikelihoodsSecondDeriv = gpu->GetFunction(
            "kernelStatesPartialsEdgeLikelihoodsSecondDeriv");

    fIntegrateLikelihoodsDynamicScalingSecondDeriv = gpu->GetFunction(
            "kernelIntegrateLikelihoodsFixedScaleSecondDeriv");

    if (kFlags & BEAGLE_FLAG_SCALING_AUTO) {
        fIntegrateLikelihoodsDynamicScaling = gpu->GetFunction("kernelIntegrateLikelihoodsAutoScaling");
    } else {
        fIntegrateLikelihoodsDynamicScaling = gpu->GetFunction("kernelIntegrateLikelihoodsFixedScale");
    }

    if (kFlags & BEAGLE_FLAG_SCALERS_LOG) {
        fAccumulateFactorsDynamicScaling = gpu->GetFunction("kernelAccumulateFactorsScalersLog");
        fRemoveFactorsDynamicScaling = gpu->GetFunction("kernelRemoveFactorsScalersLog");
    } else {
        fAccumulateFactorsDynamicScaling = gpu->GetFunction("kernelAccumulateFactors");
        fRemoveFactorsDynamicScaling = gpu->GetFunction("kernelRemoveFactors");
    }

    fAccumulateFactorsAutoScaling = gpu->GetFunction("kernelAccumulateFactorsAutoScaling");

    if (!kSlowReweighing) {
        if (kFlags & BEAGLE_FLAG_SCALERS_LOG) {
            fPartialsDynamicScaling = gpu->GetFunction(
                   "kernelPartialsDynamicScalingScalersLog");
            fPartialsDynamicScalingAccumulate = gpu->GetFunction(
                    "kernelPartialsDynamicScalingAccumulateScalersLog");
        } else {
            fPartialsDynamicScaling = gpu->GetFunction(
                    "kernelPartialsDynamicScaling");
            fPartialsDynamicScalingAccumulate = gpu->GetFunction(
                    "kernelPartialsDynamicScalingAccumulate");
        }
    } else {
        if (kFlags & BEAGLE_FLAG_SCALERS_LOG) {
            fPartialsDynamicScaling = gpu->GetFunction(
                    "kernelPartialsDynamicScalingSlowScalersLog");
            fPartialsDynamicScalingAccumulate = gpu->GetFunction(
                    "kernelPartialsDynamicScalingAccumulateScalersLog");
        } else {
            fPartialsDynamicScaling = gpu->GetFunction(
                    "kernelPartialsDynamicScalingSlow");
            fPartialsDynamicScalingAccumulate = gpu->GetFunction(
                    "kernelPartialsDynamicScalingAccumulate"); // TODO Write kernel
        }
    }

    if (kPaddedStateCount == 4) { // TODO Temporary
    fPartialsDynamicScalingAccumulateDifference = gpu->GetFunction(
           "kernelPartialsDynamicScalingAccumulateDifference");

    fPartialsDynamicScalingAccumulateReciprocal = gpu->GetFunction(
           "kernelPartialsDynamicScalingAccumulateReciprocal");
    }

    fIntegrateLikelihoods = gpu->GetFunction("kernelIntegrateLikelihoods");

    fIntegrateLikelihoodsSecondDeriv = gpu->GetFunction("kernelIntegrateLikelihoodsSecondDeriv");

    fIntegrateLikelihoodsMulti = gpu->GetFunction("kernelIntegrateLikelihoodsMulti");

	fIntegrateLikelihoodsFixedScaleMulti = gpu->GetFunction("kernelIntegrateLikelihoodsFixedScaleMulti");

    fSumSites1 = gpu->GetFunction("kernelSumSites1");
    fSumSites2 = gpu->GetFunction("kernelSumSites2");
    fSumSites3 = gpu->GetFunction("kernelSumSites3");

    fInnerBastaPartialsCoalescent = gpu->GetFunction("kernelInnerBastaPartialsCoalescent");
    fReduceWithinIntervalMerged = gpu->GetFunction("kernelBastaReduceWithinIntervalMerged");
    fReduceWithinIntervalMergedSlab = gpu->GetFunction("kernelBastaReduceWithinIntervalMergedSlab");
    fReduceAcrossInterval = gpu->GetFunction("kernelBastaReduceAcrossInterval");
    fReduceAcrossInterval_v5 = gpu->GetFunction("kernelBastaReduceAcrossInterval_v5");

    fComputeHazardAdjoints = gpu->GetFunction("kernelComputeHazardAdjoints");
    fAdjointBastaPartials = gpu->GetFunction("kernelAdjointBastaPartials");
    fTiledBatchGemmABt = gpu->GetFunction("kernelTiledBatchGemmABt");
    fTiledBatchGemmAtB = gpu->GetFunction("kernelTiledBatchGemmAtB");
    fReduceMatrices = gpu->GetFunction("kernelReduceMatrices");
    fApplyComplexLoewnerInPlace = gpu->GetFunction("kernelApplyComplexLoewnerInPlace");
    fLoewnerExpPrecompute = gpu->GetFunction("kernelLoewnerExpPrecompute");
    fApplyComplexLoewnerInPlacePrecomp = gpu->GetFunction("kernelApplyComplexLoewnerInPlacePrecomp");
    fTiledSingleGemmAtB = gpu->GetFunction("kernelTiledSingleGemmAtB");
    fTiledSingleGemmABt = gpu->GetFunction("kernelTiledSingleGemmABt");
    fAccumulateMatrixAdjoints = gpu->GetFunction("kernelAccumulateMatrixAdjoints");
    fAccumulateMatrixAdjointsSlabEigen = gpu->GetFunction("kernelAccumulateMatrixAdjointsSlabEigen");
#ifdef CUDA
    if ((kFlags & BEAGLE_FLAG_PRECISION_DOUBLE) && kPaddedStateCount <= MTBD_MAX_PADDED_STATE_COUNT) {
        fMtbdPartialsGradSeeds = gpu->GetFunction("kernelMtbdPartialsGradSeeds");
        fMtbdAdjointRows = gpu->GetFunction("kernelMtbdAdjointRows");
        fMtbdCopy = gpu->GetFunction("kernelMtbdCopy");
        fMtbdCopyList = gpu->GetFunction("kernelMtbdCopyList");
        fMtbdRatesRead = gpu->GetFunction("kernelMtbdRatesRead");
        fMtbdRatesSame = gpu->GetFunction("kernelMtbdRatesSame");
        fMtbdForwardSteps = gpu->GetFunction("kernelMtbdForwardSteps");
        fMtbdForwardTips = gpu->GetFunction("kernelMtbdForwardTips");
        fMtbdReverseTips = gpu->GetFunction("kernelMtbdReverseTips");
        fMtbdLogNorms = gpu->GetFunction("kernelMtbdLogNorms");
        fMtbdStems = gpu->GetFunction("kernelMtbdStems");
        fMtbdReverseSteps = gpu->GetFunction("kernelMtbdReverseSteps");
        fMtbdTreeGradients = gpu->GetFunction("kernelMtbdTreeGradients");
        fMtbdTableUpload = gpu->GetFunction("kernelMtbdTableUpload");
        fMtbdTableReads = gpu->GetFunction("kernelMtbdTableReads");
        fMtbdCellExponents = gpu->GetFunction("kernelMtbdCellExponents");
        fMtbdCellExponentials = gpu->GetFunction("kernelMtbdCellExponentials");
        fMtbdTableChains = gpu->GetFunction("kernelMtbdTableChains");
        fMtbdTableLevels = gpu->GetFunction("kernelMtbdTableLevels");
        fMtbdGatheredLevels = gpu->GetFunction("kernelMtbdGatheredLevels");
        fMtbdTableNodesGrad = gpu->GetFunction("kernelMtbdTableNodesGrad");
        fMtbdTableChainGrad = gpu->GetFunction("kernelMtbdTableChainGrad");
        fMtbdTableCellsGrad = gpu->GetFunction("kernelMtbdTableCellsGrad");
        fMtbdCellExponentialsGrad = gpu->GetFunction("kernelMtbdCellExponentialsGrad");
        fMtbdMagnusGrad = gpu->GetFunction("kernelMtbdMagnusGrad");
        fMtbdSinkCalls = gpu->GetFunction("kernelMtbdSinkCalls");
        fMtbdSinkDeposit = gpu->GetFunction("kernelMtbdSinkDeposit");
        fMtbdSinkSums = gpu->GetFunction("kernelMtbdSinkSums");
        fMtbdSinkTotals = gpu->GetFunction("kernelMtbdSinkTotals");
        fMtbdStepStages = gpu->GetFunction("kernelMtbdStepStages");
        fMtbdCostateFlush = gpu->GetFunction("kernelMtbdCostateFlush");
        fMtbdCostateSegments = gpu->GetFunction("kernelMtbdCostateSegments");
        fMtbdCostateMerge = gpu->GetFunction("kernelMtbdCostateMerge");
        fMtbdCostateScan = gpu->GetFunction("kernelMtbdCostateScan");
        fMtbdCostateStages = gpu->GetFunction("kernelMtbdCostateStages");
        fMtbdCostateRates = gpu->GetFunction("kernelMtbdCostateRates");
        fMtbdCostateTotals = gpu->GetFunction("kernelMtbdCostateTotals");
    }
#endif


    fProjectPartialsToEigenbasis = gpu->GetFunction("kernelProjectPartialsToEigenbasis");
    fProjectHazardsToEigen = gpu->GetFunction("kernelProjectHazardsToEigen");
    fCoalescentSlab = gpu->GetFunction("kernelCoalescentSlab");
    fAdjointBranchSlabLocal = gpu->GetFunction("kernelAdjointBranchSlabLocal");
    fAdjointBranchSlabSpinePerBranch = gpu->GetFunction("kernelAdjointBranchSlabSpinePerBranch");
    fAdjointBranchSlabApply = gpu->GetFunction("kernelAdjointBranchSlabApply");
    fForwardBranchSlab = gpu->GetFunction("kernelForwardBranchSlab");
    fForwardCoalescentSlab = gpu->GetFunction("kernelForwardCoalescentSlab");

    fReorderPatterns = gpu->GetFunction("kernelReorderPatterns");

    // partitioning and multi-op kernels
    if (kPaddedStateCount == 4) {
        fPartialsPartialsByPatternBlockCoherentMulti = gpu->GetFunction(
                "kernelPartialsPartialsNoScaleMulti");

        fPartialsPartialsByPatternBlockCoherentPartition = gpu->GetFunction(
                "kernelPartialsPartialsNoScalePartition");

        fPartialsPartialsByPatternBlockFixedScalingMulti = gpu->GetFunction(
                "kernelPartialsPartialsFixedScaleMulti");

        fPartialsPartialsByPatternBlockFixedScalingPartition = gpu->GetFunction(
                "kernelPartialsPartialsFixedScalePartition");

        fStatesPartialsByPatternBlockCoherentMulti = gpu->GetFunction(
                "kernelStatesPartialsNoScaleMulti");

        fStatesPartialsByPatternBlockCoherentPartition = gpu->GetFunction(
                "kernelStatesPartialsNoScalePartition");

        fStatesStatesByPatternBlockCoherentMulti = gpu->GetFunction(
                "kernelStatesStatesNoScaleMulti");

        fStatesStatesByPatternBlockCoherentPartition = gpu->GetFunction(
                "kernelStatesStatesNoScalePartition");

        fStatesPartialsByPatternBlockFixedScalingMulti = gpu->GetFunction(
                "kernelStatesPartialsFixedScaleMulti");

        fStatesPartialsByPatternBlockFixedScalingPartition = gpu->GetFunction(
                "kernelStatesPartialsFixedScalePartition");

        fStatesStatesByPatternBlockFixedScalingMulti = gpu->GetFunction(
                "kernelStatesStatesFixedScaleMulti");

        fStatesStatesByPatternBlockFixedScalingPartition = gpu->GetFunction(
                "kernelStatesStatesFixedScalePartition");

        fPartialsPartialsEdgeLikelihoodsByPartition = gpu->GetFunction(
                "kernelPartialsPartialsEdgeLikelihoodsByPartition");

        fStatesPartialsEdgeLikelihoodsByPartition = gpu->GetFunction(
                "kernelStatesPartialsEdgeLikelihoodsByPartition");

        fIntegrateLikelihoodsDynamicScalingPartition = gpu->GetFunction(
                "kernelIntegrateLikelihoodsFixedScalePartition");

        fResetFactorsDynamicScalingByPartition = gpu->GetFunction(
                "kernelResetFactorsByPartition");

        if (kFlags & BEAGLE_FLAG_SCALERS_LOG) {
            fAccumulateFactorsDynamicScalingByPartition = gpu->GetFunction(
                "kernelAccumulateFactorsScalersLogByPartition");
            fRemoveFactorsDynamicScalingByPartition = gpu->GetFunction(
                "kernelRemoveFactorsScalersLogByPartition");
        } else {
            fRemoveFactorsDynamicScalingByPartition = gpu->GetFunction(
                "kernelRemoveFactorsByPartition");
            fAccumulateFactorsDynamicScalingByPartition = gpu->GetFunction(
                "kernelAccumulateFactorsByPartition");
        }

        if (!kSlowReweighing) {
            if (kFlags & BEAGLE_FLAG_SCALERS_LOG) {
                fPartialsDynamicScalingByPartition = gpu->GetFunction(
                       "kernelPartialsDynamicScalingScalersLogByPartition");
                fPartialsDynamicScalingAccumulateByPartition = gpu->GetFunction(
                        "kernelPartialsDynamicScalingAccumulateScalersLogByPartition");
            } else {
                fPartialsDynamicScalingByPartition = gpu->GetFunction(
                        "kernelPartialsDynamicScalingByPartition");
                fPartialsDynamicScalingAccumulateByPartition = gpu->GetFunction(
                        "kernelPartialsDynamicScalingAccumulateByPartition");
            }
        } else {
            if (kFlags & BEAGLE_FLAG_SCALERS_LOG) {
                fPartialsDynamicScalingByPartition = gpu->GetFunction(
                       "kernelPartialsDynamicScalingSlowScalersLogByPartition"); // TODO write kernel
                fPartialsDynamicScalingAccumulateByPartition = gpu->GetFunction(
                        "kernelPartialsDynamicScalingAccumulateScalersLogByPartition");
            } else {
                fPartialsDynamicScalingByPartition = gpu->GetFunction(
                        "kernelPartialsDynamicScalingSlowByPartition"); // TODO write kernel
                fPartialsDynamicScalingAccumulateByPartition = gpu->GetFunction(
                        "kernelPartialsDynamicScalingAccumulateByPartition");
            }
        }

        fIntegrateLikelihoodsPartition = gpu->GetFunction("kernelIntegrateLikelihoodsPartition");

        fSumSites1Partition = gpu->GetFunction("kernelSumSites1Partition");
    }
#ifdef FW_TINYGPU
    // resetScaleFactors and copyScaleFactors as launches at every state count (BeagleGPUImpl)
    fResetFactorsDynamicScalingByPartition = gpu->GetFunction("kernelResetFactorsByPartition");
    fCopyFactors = gpu->GetFunction("kernelCopyFactors");
    fLevelScaleFactors = gpu->GetFunction((kFlags & BEAGLE_FLAG_SCALERS_LOG) ? "kernelLevelScaleFactorsScalersLog" :
                                                                               "kernelLevelScaleFactors");
#endif
#endif // !FW_OPENCL_TESTING
}

// void KernelLauncher::SetupPartitioningKernelGrid(unsigned int partitionBlockCount) {
// #ifdef BEAGLE_DEBUG_FLOW
//     fprintf(stderr, "\t \t Entering KernelLauncher::SetupPartitioningKernelBlocksAndGrids \n");
// #endif

//     bgPeelingGrid.x = partitionBlockCount;

// #ifdef BEAGLE_DEBUG_FLOW
//     fprintf(stderr, "\t \t Leaving  KernelLauncher::SetupPartitioningKernelBlocksAndGrids \n");
// #endif
// }

void KernelLauncher::ReorderPatterns(GPUPtr dPartials,
                                     GPUPtr dStates,
                                     GPUPtr dStatesSort,
                                     GPUPtr dTipSlots,
                                     GPUPtr dTipTypes,
                                     GPUPtr dPatternsNewOrder,
                                     GPUPtr dPatternWeights,
                                     GPUPtr dPatternWeightsSort,
                                     int    patternCount,
                                     int    paddedPatternCount,
                                     int    tipCount) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::ReorderPatterns\n");
#endif

    bgReorderPatternsGrid.z = tipCount;

    int parameterCountV = 8;
    int totalParameterCount = 12;
    gpu->LaunchKernel(fReorderPatterns,
                      bgReorderPatternsBlock, bgReorderPatternsGrid,
                      parameterCountV, totalParameterCount,
                      dPartials, dStates, dStatesSort, dTipSlots, dTipTypes,
                      dPatternsNewOrder, dPatternWeights, dPatternWeightsSort,
                      patternCount, paddedPatternCount, kPartialsStride, kStatesStride);

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::ReorderPatterns\n");
#endif
}


void KernelLauncher::ConvolveTransitionMatrices(GPUPtr dMatrices,
		                                        GPUPtr dPtrQueue,
		                                        unsigned int totalMatrixCount) {

#ifdef BEAGLE_DEBUG_FLOW
	fprintf(stderr, "\t \t Entering KernelLauncher::ConvolveMatrices \n");
#endif

	bgTransitionProbabilitiesGrid.x *= totalMatrixCount;

	//Dim3Int grid(1);// = totalMatrixCount;
	//Dim3Int block(4,4);// = totalMatrixCount;

	int parameterCountV = 2;
	int totalParameterCount = 3;

	gpu->LaunchKernel(fMatrixConvolution, bgTransitionProbabilitiesBlock,
			bgTransitionProbabilitiesGrid, parameterCountV,
			totalParameterCount, dMatrices, dPtrQueue, totalMatrixCount);

	bgTransitionProbabilitiesGrid.x /= totalMatrixCount; // Reset value

#ifdef BEAGLE_DEBUG_FLOW
	fprintf(stderr, "\t \t Leaving  KernelLauncher::ConvolveMatrices \n");
#endif
}

void KernelLauncher::TransposeTransitionMatrices(GPUPtr dMatrices,
		                                         GPUPtr dPtrQueue,
		                                         unsigned int totalMatrixCount) {

#ifdef BEAGLE_DEBUG_FLOW
	fprintf(stderr, "\t \t Entering KernelLauncher::TransposeMatrices \n");
#endif

	bgTransitionProbabilitiesGrid.x *= totalMatrixCount;

	int parameterCountV = 2;
	int totalParameterCount = 3;

	gpu->LaunchKernel(fMatrixTranspose, bgTransitionProbabilitiesBlock,
			bgTransitionProbabilitiesGrid, parameterCountV,
			totalParameterCount, dMatrices, dPtrQueue, totalMatrixCount);

    SYNCHRONIZE_FOR_ORDER();

	bgTransitionProbabilitiesGrid.x /= totalMatrixCount; // Reset value

#ifdef BEAGLE_DEBUG_FLOW
	fprintf(stderr, "\t \t Leaving  KernelLauncher::TransposeMatrices \n");
#endif
}

void KernelLauncher::GetTransitionProbabilitiesSquareMulti(GPUPtr dMatrices,
                                                           GPUPtr dPtrQueue,
                                                           GPUPtr dEvec,
                                                           GPUPtr dIevc,
                                                           GPUPtr dEigenValues,
                                                           GPUPtr distanceQueue,
                                                           unsigned int totalMatrix) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::GetTransitionProbabilitiesSquareMulti\n");
#endif

    bgTransitionProbabilitiesGrid.x *= totalMatrix;

    // Transposed (interchanged Ievc and Evec)
    int parameterCountV = 6;
    int totalParameterCount = 9;
    gpu->LaunchKernel(fMatrixMulADBMulti,
                      bgTransitionProbabilitiesBlock, bgTransitionProbabilitiesGrid,
                      parameterCountV, totalParameterCount,
                      dMatrices, dPtrQueue, dIevc, dEigenValues, dEvec, distanceQueue,
                      kPaddedStateCount, kPaddedStateCount,
                      totalMatrix);

    bgTransitionProbabilitiesGrid.x /= totalMatrix; // Reset value

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::GetTransitionProbabilitiesSquareMulti\n");
#endif
}

void KernelLauncher::GetTransitionProbabilitiesSquare(GPUPtr dMatrices,
                                                      GPUPtr dPtrQueue,
                                                      GPUPtr dEvec,
                                                      GPUPtr dIevc,
                                                      GPUPtr dEigenValues,
                                                      GPUPtr distanceQueue,
                                                      unsigned int totalMatrix) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::GetTransitionProbabilitiesSquare\n");
#endif

   bgTransitionProbabilitiesGrid.x *= totalMatrix;

    // Transposed (interchanged Ievc and Evec)
    int parameterCountV = 6;
    int totalParameterCount = 9;
    gpu->LaunchKernel(fMatrixMulADB,
                               bgTransitionProbabilitiesBlock, bgTransitionProbabilitiesGrid,
                               parameterCountV, totalParameterCount,
                               dMatrices, dPtrQueue, dIevc, dEigenValues, dEvec, distanceQueue,
                               kPaddedStateCount, kPaddedStateCount,
                               totalMatrix);

    bgTransitionProbabilitiesGrid.x /= totalMatrix; // Reset value


#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::GetTransitionProbabilitiesSquare\n");
#endif
}

void KernelLauncher::GetTransitionProbabilitiesSquareFirstDeriv(GPUPtr dMatrices,
                                                                GPUPtr dPtrQueue,
                                                                 GPUPtr dEvec,
                                                                 GPUPtr dIevc,
                                                                 GPUPtr dEigenValues,
                                                                 GPUPtr distanceQueue,
                                                                 unsigned int totalMatrix) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::GetTransitionProbabilitiesSquareFirstDeriv\n");
#endif

    bgTransitionProbabilitiesGrid.x *= totalMatrix;

    // Transposed (interchanged Ievc and Evec)
    int parameterCountV = 6;
    int totalParameterCount = 9;
    gpu->LaunchKernel(fMatrixMulADBFirstDeriv,
                               bgTransitionProbabilitiesBlock, bgTransitionProbabilitiesGrid,
                               parameterCountV, totalParameterCount,
                               dMatrices, dPtrQueue, dIevc, dEigenValues, dEvec, distanceQueue,
                               kPaddedStateCount, kPaddedStateCount,
                               totalMatrix);

    bgTransitionProbabilitiesGrid.x /= totalMatrix; // Reset value


#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::GetTransitionProbabilitiesSquareFirstDeriv\n");
#endif
}

void KernelLauncher::GetTransitionProbabilitiesSquareSecondDeriv(GPUPtr dMatrices,
                                                                 GPUPtr dPtrQueue,
                                                      GPUPtr dEvec,
                                                      GPUPtr dIevc,
                                                      GPUPtr dEigenValues,
                                                      GPUPtr distanceQueue,
                                                      unsigned int totalMatrix) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::GetTransitionProbabilitiesSquareSecondDeriv\n");
#endif

    bgTransitionProbabilitiesGrid.x *= totalMatrix;

    // Transposed (interchanged Ievc and Evec)
    int parameterCountV = 6;
    int totalParameterCount = 9;
    gpu->LaunchKernel(fMatrixMulADBSecondDeriv,
                               bgTransitionProbabilitiesBlock, bgTransitionProbabilitiesGrid,
                               parameterCountV, totalParameterCount,
                               dMatrices, dPtrQueue, dIevc, dEigenValues, dEvec, distanceQueue,
                               kPaddedStateCount, kPaddedStateCount,
                               totalMatrix);

    bgTransitionProbabilitiesGrid.x /= totalMatrix; // Reset value


#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::GetTransitionProbabilitiesSquareSecondDeriv\n");
#endif
}

void KernelLauncher::PartialsStatesEdgeFirstDerivatives(GPUPtr out,
                                                        GPUPtr states0,
                                                        GPUPtr partials0,
                                                        GPUPtr matrices0,
                                                        GPUPtr instructions,
                                                        GPUPtr weights,
                                                        unsigned int instructionOffset,
                                                        unsigned int nodeCount,
                                                        unsigned int patternCount,
                                                        unsigned int categoryCount,
                                                        bool synchronize) {

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::PartialsStatesEdgeFirstDerivatives\n");
#endif
    unsigned int saved = bgDerivativeGrid.y;
    bgDerivativeGrid.y = nodeCount;
#ifdef CUDA_TENSOR_CORES // TODO: Temporary fix. Ideally define new peeling block sizes for tensor cores
    int tmpBgDerivativeBlocky = bgDerivativeBlock.y;
    if (kPaddedStateCount > 4 && !kCPUImplementation && ! kAppleCPUImplementation) {
        bgDerivativeBlock.y = 4;
    }
#endif
    gpu->LaunchKernel(fPartialsStatesEdgeFirstDerivatives,
                      bgDerivativeBlock, bgDerivativeGrid,
                      6, 11,
                      out, states0, partials0, matrices0, instructions, weights,
                      instructionOffset, patternCount, categoryCount, kPartialsStride, kStatesStride);
#ifdef CUDA_TENSOR_CORES // TODO: Temporary fix. Ideally define new peeling block sizes for tensor cores
    if (kPaddedStateCount > 4 && !kCPUImplementation && ! kAppleCPUImplementation) {
        bgDerivativeBlock.y = tmpBgDerivativeBlocky;
    }
#endif
    if (synchronize) {
        SYNCHRONIZE_FOR_ORDER();
    }

    bgDerivativeGrid.y = saved;
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving KernelLauncher::PartialsStatesEdgeFirstDerivatives\n");
#endif
}

void KernelLauncher::PartialsPartialsEdgeFirstDerivatives(GPUPtr out,
                                                          GPUPtr partials0,
                                                          GPUPtr matrices0,
                                                          GPUPtr instructions,
                                                          GPUPtr weights,
                                                          unsigned int instructionOffset,
                                                          unsigned int nodeCount,
                                                          unsigned int patternCount,
                                                          unsigned int categoryCount,
                                                          bool synchronize) {

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::PartialsPartialsEdgeFirstDerivatives\n");
#endif

    unsigned int saved = bgDerivativeGrid.y;
    bgDerivativeGrid.y = nodeCount;

#ifdef CUDA_TENSOR_CORES // TODO: Temporary fix. Ideally define new peeling block sizes for tensor cores
    int tmpBgDerivativeBlocky = bgDerivativeBlock.y;
    if (kPaddedStateCount > 4 && !kCPUImplementation && ! kAppleCPUImplementation) {
        bgDerivativeBlock.y = 4;
    }
#endif

//    fprintf(stderr, "Executing for %d nodes\n", nodeCount);
//    fprintf(stderr, "block = %d %d\n", bgDerivativeBlock.x, bgDerivativeBlock.y);
//    fprintf(stderr, "grid  = %d %d\n", bgDerivativeGrid.x, bgDerivativeGrid.y);

    gpu->LaunchKernel(fPartialsPartialsEdgeFirstDerivatives,
                      bgDerivativeBlock, bgDerivativeGrid,
                      5, 9,
                      out, partials0, matrices0, instructions, weights,
                      instructionOffset, patternCount, categoryCount, kPartialsStride);

#ifdef CUDA_TENSOR_CORES // TODO: Temporary fix. Ideally define new peeling block sizes for tensor cores
    if (kPaddedStateCount > 4 && !kCPUImplementation && ! kAppleCPUImplementation) {
        bgDerivativeBlock.y = tmpBgDerivativeBlocky;
    }
#endif

    if (synchronize) {
        SYNCHRONIZE_FOR_ORDER();
    }

    bgDerivativeGrid.y = saved;

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving KernelLauncher::PartialsPartialsEdgeFirstDerivatives\n");
#endif
}

void KernelLauncher::PartialsStatesCrossProducts(GPUPtr out,
                                                 GPUPtr states0,
                                                   GPUPtr partials,
                                                   GPUPtr lengths,
                                                   GPUPtr instructions,
                                                   GPUPtr categoryWeights,
                                                   GPUPtr patternWeights,
                                                   unsigned int instructionOffset,
                                                   unsigned int nodeCount,
                                                   unsigned int rateOffset,
                                                   unsigned int patternCount,
                                                   unsigned int categoryCount,
                                                   bool accumulate,
                                                   unsigned int nodeBlocks,
                                                   unsigned int patternBlocks,
                                                   unsigned int missingState) {

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::PartialsStatesCrossProducts\n");
#endif

    Dim3Int grid = bgCrossProductGrid;  // Dim3Int(patternBlocks, nodeBlocks, 1);
    grid.x = patternBlocks;
    grid.y = nodeBlocks;

//    fprintf(stderr, "Executing for %d nodes\n", nodeCount);
//    fprintf(stderr, "block = %d %d\n", bgCrossProductBlock.x, bgCrossProductBlock.y);
//    fprintf(stderr, "grid  = %d %d\n", grid.x, grid.y);

    gpu->LaunchKernel(fPartialsStatesCrossProducts,
                      bgCrossProductBlock, grid,
                      7, 16,
                      out, states0, partials, lengths, instructions,
                      categoryWeights, patternWeights,
                      instructionOffset,
                      patternCount, nodeCount, categoryCount, rateOffset, accumulate, missingState, kPartialsStride, kStatesStride);

    SYNCHRONIZE_FOR_ORDER();

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving KernelLauncher::PartialsStatesCrossProducts\n");
#endif
}

void KernelLauncher::PartialsPartialsCrossProducts(GPUPtr out,
                                                   GPUPtr partials,
                                                   GPUPtr lengths,
                                                   GPUPtr instructions,
                                                   GPUPtr categoryWeights,
                                                   GPUPtr patternWeights,
                                                   unsigned int instructionOffset,
                                                   unsigned int nodeCount,
                                                   unsigned int rateOffset,
                                                   unsigned int patternCount,
                                                   unsigned int categoryCount,
                                                   bool accumulate,
                                                   unsigned int nodeBlocks,
                                                   unsigned int patternBlocks) {

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::PartialsPartialsCrossProducts\n");
#endif

    Dim3Int grid = bgCrossProductGrid;  // Dim3Int(patternBlocks, nodeBlocks, 1);
    grid.x = patternBlocks;
    grid.y = nodeBlocks;

//    fprintf(stderr, "Executing for %d nodes\n", nodeCount);
//    fprintf(stderr, "block = %d %d\n", bgCrossProductBlock.x, bgCrossProductBlock.y);
//    fprintf(stderr, "grid  = %d %d %d\n", grid.x, grid.y, grid.z);
//    fprintf(stderr, "accumulate = %d\n", accumulate);

    gpu->LaunchKernel(fPartialsPartialsCrossProducts,
                      bgCrossProductBlock, grid,
                      6, 13,
                      out, partials, lengths, instructions,
                      categoryWeights, patternWeights,
                      instructionOffset,
                      patternCount, nodeCount, categoryCount, rateOffset, accumulate, kPartialsStride);

    SYNCHRONIZE_FOR_ORDER();

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving KernelLauncher::PartialsPartialsCrossProducts\n");
#endif
}

static unsigned int hessianBlocks(unsigned int n, unsigned int size) { return (n + size - 1) / size; }

// The edge Hessian's kernels, at its first call: GPUs only, never OpenCL CPU devices, and only modules that have every
// kernel (the double-precision CUDA modules and, once BuildHessianProgram builds it, OpenCL's Hessian program), each
// able to run its launch's block size
bool KernelLauncher::supportsHessian() {
    if (kHessianLoaded)
        return kHessian;
    kHessianLoaded = true;
    kHessian = false;
    if (kCPUImplementation || !gpu->BuildHessianProgram())
        return false;
    fHessianZero        = gpu->TryGetFunction("kernelHessianZero");
    fHessianBranch      = gpu->TryGetFunction("kernelHessianBranch");
    fHessianBranchSites = gpu->TryGetFunction("kernelHessianBranchSites");
    fHessianSlotSums    = gpu->TryGetFunction("kernelHessianSlotSums");
    fHessianNode        = gpu->TryGetFunction("kernelHessianNode");
    fHessianChildDots   = gpu->TryGetFunction("kernelHessianChildDots");
    fHessianWalk        = gpu->TryGetFunction("kernelHessianWalk");
    fHessianGemm        = gpu->TryGetFunction("kernelHessianGemm");
    fHessianOuter       = gpu->TryGetFunction("kernelHessianOuter");
    fHessianBeta        = gpu->TryGetFunction("kernelHessianBeta");
    fHessianAssemble    = gpu->TryGetFunction("kernelHessianAssemble");
    fHessianChain       = gpu->TryGetFunction("kernelHessianChain4"); // optional, as a pair with the reduce
    if (!fHessianChain) {
        fHessianChain = gpu->TryGetFunction("kernelHessianChainX");
        kHessianChainX = fHessianChain != 0;
    }
    fHessianChainReduce = gpu->TryGetFunction("kernelHessianChainReduce");
    if (fHessianChain && !gpu->KernelFitsBlock(fHessianChain, hessianChainBlock()))
        fHessianChain = 0;
    if (fHessianChainReduce && !gpu->KernelFitsBlock(fHessianChainReduce, HESSIAN_BLOCK))
        fHessianChainReduce = 0;
    const GPUFunction blocks128[] = {fHessianZero, fHessianBranch, fHessianBranchSites, fHessianSlotSums, fHessianNode,
                                     fHessianChildDots, fHessianWalk, fHessianBeta};
    const GPUFunction blocks256[] = {fHessianGemm, fHessianOuter, fHessianAssemble};
    for (GPUFunction f : blocks128)
        if (!f || !gpu->KernelFitsBlock(f, HESSIAN_BLOCK)) return false;
    for (GPUFunction f : blocks256)
        if (!f || !gpu->KernelFitsBlock(f, HESSIAN_TILE * HESSIAN_TILE)) return false;
    kHessian = true;
    return true;
}

void KernelLauncher::HessianZero(GPUPtr x, unsigned int n) {
    Dim3Int block(128), grid(std::max(1u, std::min(hessianBlocks(n, 128), 65535u)));
    gpu->LaunchKernel(fHessianZero, block, grid, 1, 2, x, n);
}

void KernelLauncher::HessianBranch(GPUPtr G, GPUPtr Zv, GPUPtr Sv, GPUPtr rowSc, GPUPtr partials, GPUPtr states,
                                   GPUPtr matrices, GPUPtr rec, unsigned int slots, unsigned int R, unsigned int Cp,
                                   unsigned int p0, unsigned int PP, unsigned int S, unsigned int qLikeP) {
    Dim3Int block(128), grid(hessianBlocks(R, 128), slots);
    gpu->LaunchKernel(fHessianBranch, block, grid, 8, 16, G, Zv, Sv, rowSc, partials, states, matrices, rec,
                      R, Cp, p0, PP, S, qLikeP, kPartialsStride, kStatesStride);
}

void KernelLauncher::HessianBeta(GPUPtr beta, GPUPtr scales, GPUPtr rec, unsigned int nodes, unsigned int R,
                                 unsigned int Cp, unsigned int p0, unsigned int PP, unsigned int scaleStride) {
    Dim3Int block(128), grid(hessianBlocks(R, 128));
    gpu->LaunchKernel(fHessianBeta, block, grid, 3, 9, beta, scales, rec, nodes, R, Cp, p0, PP, scaleStride);
}

void KernelLauncher::HessianBranchSites(GPUPtr rowSc, GPUPtr gS, GPUPtr gW, GPUPtr hS, GPUPtr catW, GPUPtr patW,
                                        GPUPtr flags, GPUPtr beta, unsigned int slots, unsigned int R,
                                        unsigned int Cp, unsigned int p0, unsigned int K, unsigned int useBeta) {
    Dim3Int block(128), grid(hessianBlocks(Cp, 128), slots);
    gpu->LaunchKernel(fHessianBranchSites, block, grid, 8, 13, rowSc, gS, gW, hS, catW, patW, flags, beta, R, Cp, p0,
                      K, useBeta);
}

void KernelLauncher::HessianSlotSums(GPUPtr Dg, GPUPtr gW, GPUPtr hS, unsigned int slots, unsigned int Cp,
                                     unsigned int m) {
    Dim3Int block(128), grid(slots);
    gpu->LaunchKernel(fHessianSlotSums, block, grid, 3, 5, Dg, gW, hS, Cp, m);
}

void KernelLauncher::HessianNode(GPUPtr G, GPUPtr Zv, GPUPtr Sv, GPUPtr NV, GPUPtr partials, GPUPtr catW, GPUPtr patW,
                                 GPUPtr flags, GPUPtr rec, GPUPtr beta, GPUPtr scales, unsigned int nodes,
                                 unsigned int R, unsigned int Cp, unsigned int p0, unsigned int PP, unsigned int S,
                                 unsigned int K, unsigned int useBeta, unsigned int scaleStride) {
    Dim3Int block(128), grid(hessianBlocks(Cp, 128), nodes);
    gpu->LaunchKernel(fHessianNode, block, grid, 11, 20, G, Zv, Sv, NV, partials, catW, patW, flags, rec, beta, scales,
                      R, Cp, p0, PP, S, K, kPartialsStride, useBeta, scaleStride);
}

void KernelLauncher::HessianChildDots(GPUPtr G, GPUPtr NV, GPUPtr A, GPUPtr rec, unsigned int nodes, unsigned int R,
                                      unsigned int m) {
    Dim3Int block(128), grid(nodes, 3);
    gpu->LaunchKernel(fHessianChildDots, block, grid, 4, 6, G, NV, A, rec, R, m);
}

void KernelLauncher::HessianWalk(GPUPtr G, GPUPtr NV, GPUPtr A, GPUPtr matrices, GPUPtr rec, unsigned int hs0,
                                 unsigned int hs1, unsigned int first, unsigned int walkers, unsigned int R,
                                 unsigned int Cp, unsigned int S, unsigned int m) {
    Dim3Int block(128), grid(walkers);
    gpu->LaunchKernel(fHessianWalk, block, grid, 5, 12, G, NV, A, matrices, rec, hs0, hs1, first, R, Cp, S, m);
}

// the chained walk's block: HESSIAN_BLOCK threads, except kernelHessianChainX at 48 padded states
unsigned int KernelLauncher::hessianChainBlock() const {
    return (kHessianChainX && kPaddedStateCount > 32) ? HESSIAN_CHAINX_WIDE_BLOCK : HESSIAN_BLOCK;
}

unsigned int KernelLauncher::hessianChainChunks(unsigned int K, unsigned int Cp) const {
    return kHessianChainX ? K * hessianBlocks(Cp, hessianChainBlock() / HESSIAN_CHAIN_WALKERS)
                          : hessianBlocks(K * Cp, HESSIAN_BLOCK);
}

void KernelLauncher::HessianChain(GPUPtr G, GPUPtr NV, GPUPtr A, GPUPtr matrices, GPUPtr tiles, GPUPtr steps,
                                  GPUPtr table, GPUPtr lightTable, unsigned int first, unsigned int count,
                                  unsigned int Z, unsigned int R, unsigned int Cp, unsigned int S, unsigned int m) {
    Dim3Int block(hessianChainBlock()), grid(count * Z);
    if (kHessianChainX)
        gpu->LaunchKernel(fHessianChain, block, grid, 8, 14, G, NV, A, matrices, tiles, steps, table, lightTable,
                          first, Z, R, Cp, S, m);
    else
        gpu->LaunchKernel(fHessianChain, block, grid, 8, 13, G, NV, A, matrices, tiles, steps, table, lightTable,
                          first, Z, R, Cp, m);
}

void KernelLauncher::HessianChainReduce(GPUPtr A, GPUPtr tiles, GPUPtr steps, GPUPtr table, GPUPtr lightTable,
                                        unsigned int first, unsigned int count, unsigned int Z, unsigned int m) {
    Dim3Int block(HESSIAN_BLOCK), grid(count);
    gpu->LaunchKernel(fHessianChainReduce, block, grid, 5, 8, A, tiles, steps, table, lightTable, first, Z, m);
}

void KernelLauncher::HessianGemm(GPUPtr G, GPUPtr NV, GPUPtr A, GPUPtr rec, unsigned int first, unsigned int tiles,
                                 unsigned int R, unsigned int m) {
    Dim3Int block(16, 16), grid(tiles);
    gpu->LaunchKernel(fHessianGemm, block, grid, 4, 7, G, NV, A, rec, first, R, m);
}

void KernelLauncher::HessianOuter(GPUPtr gW, GPUPtr gS, GPUPtr A, unsigned int Cp, unsigned int m) {
    const unsigned int T = hessianBlocks(m, 16);
    Dim3Int block(16, 16), grid(T, T);
    gpu->LaunchKernel(fHessianOuter, block, grid, 3, 5, gW, gS, A, Cp, m);
}

void KernelLauncher::HessianAssemble(GPUPtr H, GPUPtr A, GPUPtr Dg, GPUPtr slotOf, GPUPtr flags, unsigned int m,
                                     int packed) {
    const unsigned int T = hessianBlocks(m, 16);
    Dim3Int block(16, 16), grid(T, T);
    gpu->LaunchKernel(fHessianAssemble, block, grid, 5, 7, H, A, Dg, slotOf, flags, m, packed);
}

void KernelLauncher::MultipleNodeSiteReduction(GPUPtr outSiteValues,
                                               GPUPtr inSiteValues,
                                               GPUPtr weights,
                                               unsigned int outputOffset,
                                               unsigned int stride,
                                               unsigned int count) {

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::MultipleNodeSiteReduction\n");
#endif

    unsigned int saved = bgMultiNodeSumGrid.y;
    bgMultiNodeSumGrid.x = count;

//    fprintf(stderr, "Executing for %d nodes\n", count);
//    fprintf(stderr, "block = %d %d\n", bgMultiNodeSumBlock.x, bgMultiNodeSumBlock.y);
//    fprintf(stderr, "grid  = %d %d\n", bgMultiNodeSumGrid.x, bgMultiNodeSumGrid.y);

    gpu->LaunchKernel(fMultipleNodeSiteReduction,
                      bgMultiNodeSumBlock, bgMultiNodeSumGrid,
                      3, 5,
                      outSiteValues, inSiteValues, weights, outputOffset, stride);
    SYNCHRONIZE_FOR_ORDER();

    bgMultiNodeSumGrid.x = saved;

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving KernelLauncher::MultipleNodeSiteReduction\n");
#endif
}

void KernelLauncher::MultipleNodeSiteSquaredReduction(GPUPtr outSiteValues,
                                                      GPUPtr inSiteValues,
                                                      GPUPtr weights,
                                                      unsigned int outputOffset,
                                                      unsigned int stride,
                                                      unsigned int count) {

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::MultipleNodeSiteSquaredReduction\n");
#endif

    unsigned int saved = bgMultiNodeSumGrid.y;
    bgMultiNodeSumGrid.x = count;

//    fprintf(stderr, "Executing for %d nodes\n", count);
//    fprintf(stderr, "block = %d %d\n", bgMultiNodeSumBlock.x, bgMultiNodeSumBlock.y);
//    fprintf(stderr, "grid  = %d %d\n", bgMultiNodeSumGrid.x, bgMultiNodeSumGrid.y);

    gpu->LaunchKernel(fMultipleNodeSiteSquaredReduction,
                      bgMultiNodeSumBlock, bgMultiNodeSumGrid,
                      3, 5,
                      outSiteValues, inSiteValues, weights, outputOffset, stride);
    SYNCHRONIZE_FOR_ORDER();

    bgMultiNodeSumGrid.x = saved;

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving KernelLauncher::MultipleNodeSiteSquaredReduction\n");
#endif
}

void KernelLauncher::PartialsStatesGrowing(GPUPtr partials1,
                                           GPUPtr states2,
                                           GPUPtr partials3,
                                           GPUPtr matrices1,
                                           GPUPtr matrices2,
                                           GPUPtr scalingFactors,
                                           int fixedScale,
                                           unsigned int patternCount,
                                           unsigned int categoryCount,
                                           int sizeReal) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::PartialsStatesGrowing\n");
#endif
#ifdef CUDA_TENSOR_CORES // TODO: Temporary fix. Ideally define new peeling block sizes for tensor cores
    int tmpBgPeelingBlocky = bgPeelingBlock.y;
    if (kPaddedStateCount > 4 && !kCPUImplementation && ! kAppleCPUImplementation) {
        bgPeelingBlock.y = 4;
    }
#endif
    gpu->LaunchKernel(fPartialsStatesGrowing,
                      bgPeelingBlock, bgPeelingGrid,
                      6, 8,
                      partials1, states2, partials3, matrices1, matrices2, scalingFactors,
                      patternCount, fixedScale);
    SYNCHRONIZE_FOR_ORDER();
#ifdef CUDA_TENSOR_CORES
    if (kPaddedStateCount > 4 && !kCPUImplementation && ! kAppleCPUImplementation) {
        bgPeelingBlock.y = tmpBgPeelingBlocky;
    }
#endif
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving KernelLauncher::PartialsStatesGrowing\n");
#endif
}

void KernelLauncher::PartialsPartialsGrowing(GPUPtr partials1,
                                             GPUPtr partials2,
                                             GPUPtr partials3,
                                             GPUPtr matrices1,
                                             GPUPtr matrices2,
                                             GPUPtr scalingFactors,
                                             int fixedScale,
                                             unsigned int patternCount,
                                             unsigned int categoryCount,
                                             int sizeReal) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::PartialsPartialsGrowing\n");
#endif

//#ifdef BEAGLE_TENSOR_CORES
//
//#ifdef BEAGLE_DEBUG_FLOW
//    fprintf(stderr, "\t\tEntering PartialsPartialsGrowing on tensor cores\n");
//    fprintf(stderr, "\t\t\tBlock size %d %d\n", bgPeelingBlock.x, bgPeelingBlock.y);
//#endif
//    GPUPtr tmpAcc = gpu->AllocateMemory(256 * sizeof(double));
//    int tmpPeelingBlocky = bgPeelingBlock.y;
//    bgPeelingBlock.y = 4;// TODO: Setup new block sizes for tensor core kernels
//    gpu->LaunchKernel(fPartialsPartialsGrowingTensorCores,
//                      bgPeelingBlock, bgPeelingGrid,
//                      5, 6,
//                      partials1, partials2, partials3, matrices1, matrices2,
//                      patternCount);
//    gpu->SynchronizeDevice();
//    bgPeelingBlock.y = tmpPeelingBlocky;
//    fprintf(stderr, "\n\n\t\tNumber of patterns: %d\n", patternCount);
//    fprintf(stderr, "\n\n\t\tblock: %d %d %d\n", bgPeelingBlock.x, bgPeelingBlock.y, bgPeelingBlock.z);
//    fprintf(stderr, "\n\n\t\tgrid: %d %d %d\n", bgPeelingGrid.x, bgPeelingGrid.y, bgPeelingGrid.z);
//    double tmp[256] ={-1};
//    int npartials = patternCount * 4;
//    fprintf(stderr, "\n\n\t\tPrinting partials1\n");
//    gpu->MemcpyDeviceToHost(&tmp, partials1, sizeof(double) * npartials);
//    for(int i = 0; i < npartials; i++) {
//        fprintf(stderr, " %f, ", tmp[i]);
//        tmp[i] = 0;
//    }
//    fprintf(stderr, "\n\n\t\tPrinting matrices1\n");
//    gpu->MemcpyDeviceToHost(&tmp, matrices1, sizeof(double) * 16);
//    for(int i = 0; i < 16; i++) {
//        fprintf(stderr, " %f, ", tmp[i]);
//        tmp[i] = 0;
//    }
//    fprintf(stderr, "\n\n\t\tPrinting partials2\n");
//    gpu->MemcpyDeviceToHost(&tmp, partials2, sizeof(double) * npartials);
//    for(int i = 0; i < npartials; i++) {
//        fprintf(stderr, " %f, ", tmp[i]);
//        tmp[i] = 0;
//    }
//    fprintf(stderr, "\n\n\t\tPrinting matrices2\n");
//    gpu->MemcpyDeviceToHost(&tmp, matrices2, sizeof(double) * 16);
//    for(int i = 0; i < 16; i++) {
//        fprintf(stderr, " %f, ", tmp[i]);
//        tmp[i] = 0;
//    }
//    fprintf(stderr, "\n\n\t\tPrinting tmpAcc\n");
//    gpu->MemcpyDeviceToHost(&tmp, tmpAcc, sizeof(double) * 256);
//    for(int i = 0; i < 256; i++) {
//        fprintf(stderr, " %f, ", tmp[i]);
//        tmp[i] = 0;
//    }
//    fprintf(stderr, "\n\n\t\tPrinting partials3\n");
//    gpu->MemcpyDeviceToHost(&tmp, partials3, sizeof(double) * npartials);
//    for(int i = 0; i < npartials; i++) {
//        fprintf(stderr, " %f, ", tmp[i]);
//        tmp[i] = 0;
//    }
//#ifdef BEAGLE_DEBUG_FLOW
//    fprintf(stderr, "\n\t\tLeaving PartialsPartialsGrowing on tensor cores\n");
//#endif
//#else
//    GPUPtr tmpAcc = gpu->AllocateMemory(256 * sizeof(double));
#ifdef CUDA_TENSOR_CORES // TODO: Temporary fix. Ideally define new peeling block sizes for tensor cores
    int tmpBgPeelingBlocky = bgPeelingBlock.y;
    if (kPaddedStateCount > 4 && !kCPUImplementation && ! kAppleCPUImplementation) {
        bgPeelingBlock.y = 4;
    }
#endif
    gpu->LaunchKernel(fPartialsPartialsGrowing,
                      bgPeelingBlock, bgPeelingGrid,
                      6, 8,
                      partials1, partials2, partials3, matrices1, matrices2, scalingFactors,
                      patternCount, fixedScale);
    SYNCHRONIZE_FOR_ORDER();
#ifdef CUDA_TENSOR_CORES
    if (kPaddedStateCount > 4 && !kCPUImplementation && ! kAppleCPUImplementation) {
        bgPeelingBlock.y = tmpBgPeelingBlocky;
    }
#endif
//    double tmp[256] ={-1};
//    int npartials = 256;
//    fprintf(stderr, "\n\n\t\tPrinting tmpAcc\n");
//    gpu->MemcpyDeviceToHost(&tmp, tmpAcc, sizeof(double) * npartials);
//    for(int i = 0; i < npartials; i++) {
//        fprintf(stderr, " %f, ", tmp[i]);
//        tmp[i] = 0;
//    }
//    fprintf(stderr, "\n\n\t\tPrinting partials1\n");
//    gpu->MemcpyDeviceToHost(&tmp, partials1, sizeof(double) * npartials);
//    for(int i = 0; i < npartials; i++) {
//        fprintf(stderr, " %f, ", tmp[i]);
//        tmp[i] = 0;
//    }
//    fprintf(stderr, "\n\n\t\tPrinting partials2\n");
//    gpu->MemcpyDeviceToHost(&tmp, partials2, sizeof(double) * npartials);
//    for(int i = 0; i < npartials; i++) {
//        fprintf(stderr, " %f, ", tmp[i]);
//        tmp[i] = 0;
//    }
//#endif
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving KernelLauncher::PartialsPartialsGrowing\n");
#endif
}

void KernelLauncher::PartialsPartialsGrowingSpectral(GPUPtr partials1,
                                                     GPUPtr partials2,
                                                     GPUPtr partials3,
                                                     GPUPtr evecT1, GPUPtr ievcT1,
                                                     GPUPtr eigenValues1, GPUPtr distances1,
                                                     GPUPtr ievc2, GPUPtr evec2,
                                                     GPUPtr eigenValues2, GPUPtr distances2,
                                                     unsigned int patternCount,
                                                     unsigned int categoryCount) {
    gpu->LaunchKernel(fPartialsPartialsGrowingSpectral,
                      bgSpectralPeelingBlock, bgSpectralPeelingGrid,
                      11, 12,
                      partials1, partials2, partials3,
                      evecT1, ievcT1, eigenValues1, distances1,
                      ievc2, evec2, eigenValues2, distances2,
                      patternCount);
    SYNCHRONIZE_FOR_ORDER();
}

void KernelLauncher::PartialsStatesGrowingSpectral(GPUPtr partials1,
                                                   GPUPtr states2,
                                                   GPUPtr partials3,
                                                   GPUPtr evecT1, GPUPtr ievcT1,
                                                   GPUPtr eigenValues1, GPUPtr distances1,
                                                   GPUPtr ievc2, GPUPtr evec2,
                                                   GPUPtr eigenValues2, GPUPtr distances2,
                                                   unsigned int patternCount,
                                                   unsigned int categoryCount) {
    gpu->LaunchKernel(fPartialsStatesGrowingSpectral,
                      bgSpectralPeelingBlock, bgSpectralPeelingGrid,
                      11, 12,
                      partials1, states2, partials3,
                      evecT1, ievcT1, eigenValues1, distances1,
                      ievc2, evec2, eigenValues2, distances2,
                      patternCount);
    SYNCHRONIZE_FOR_ORDER();
}

void KernelLauncher::PartialsPartialsGrowingSpectralTop(GPUPtr partials1,
                                                        GPUPtr partials2,
                                                        GPUPtr partials3,
                                                        GPUPtr evecT1, GPUPtr ievcT1,
                                                        GPUPtr eigenValues1, GPUPtr distances1,
                                                        GPUPtr ievc2, GPUPtr evec2,
                                                        GPUPtr eigenValues2, GPUPtr distances2,
                                                        unsigned int patternCount,
                                                        unsigned int categoryCount) {
    gpu->LaunchKernel(fPartialsPartialsGrowingTopSpectral,
                      bgSpectralPeelingBlock, bgSpectralPeelingGrid,
                      11, 12,
                      partials1, partials2, partials3,
                      evecT1, ievcT1, eigenValues1, distances1,
                      ievc2, evec2, eigenValues2, distances2,
                      patternCount);
    SYNCHRONIZE_FOR_ORDER();
}

void KernelLauncher::PartialsStatesGrowingSpectralTop(GPUPtr partials1,
                                                      GPUPtr states2,
                                                      GPUPtr partials3,
                                                      GPUPtr evecT1, GPUPtr ievcT1,
                                                      GPUPtr eigenValues1, GPUPtr distances1,
                                                      GPUPtr ievc2, GPUPtr evec2,
                                                      GPUPtr eigenValues2, GPUPtr distances2,
                                                      unsigned int patternCount,
                                                      unsigned int categoryCount) {
    gpu->LaunchKernel(fPartialsStatesGrowingTopSpectral,
                      bgSpectralPeelingBlock, bgSpectralPeelingGrid,
                      11, 12,
                      partials1, states2, partials3,
                      evecT1, ievcT1, eigenValues1, distances1,
                      ievc2, evec2, eigenValues2, distances2,
                      patternCount);
    SYNCHRONIZE_FOR_ORDER();
}

void KernelLauncher::PartialsPartialsGrowingSpectralTopRoot(GPUPtr partials1,
                                                            GPUPtr partials2,
                                                            GPUPtr partials3,
                                                            GPUPtr ievc2, GPUPtr evec2,
                                                            GPUPtr eigenValues2, GPUPtr distances2,
                                                            unsigned int patternCount,
                                                            unsigned int categoryCount) {
    gpu->LaunchKernel(fPartialsPartialsGrowingTopRootSpectral,
                      bgSpectralPeelingBlock, bgSpectralPeelingGrid,
                      7, 8,
                      partials1, partials2, partials3,
                      ievc2, evec2, eigenValues2, distances2,
                      patternCount);
    SYNCHRONIZE_FOR_ORDER();
}

void KernelLauncher::PartialsStatesGrowingSpectralTopRoot(GPUPtr partials1,
                                                          GPUPtr states2,
                                                          GPUPtr partials3,
                                                          GPUPtr ievc2, GPUPtr evec2,
                                                          GPUPtr eigenValues2, GPUPtr distances2,
                                                          unsigned int patternCount,
                                                          unsigned int categoryCount) {
    gpu->LaunchKernel(fPartialsStatesGrowingTopRootSpectral,
                      bgSpectralPeelingBlock, bgSpectralPeelingGrid,
                      7, 8,
                      partials1, states2, partials3,
                      ievc2, evec2, eigenValues2, distances2,
                      patternCount);
    SYNCHRONIZE_FOR_ORDER();
}

void KernelLauncher::PartialsDegree2GrowingSpectral(GPUPtr partials1,
                                                    GPUPtr partials3,
                                                    GPUPtr evecT1, GPUPtr ievcT1,
                                                    GPUPtr eigenValues1, GPUPtr distances1,
                                                    unsigned int patternCount,
                                                    unsigned int categoryCount) {
    gpu->LaunchKernel(fPartialsDegree2GrowingSpectral,
                      bgSpectralPeelingBlock, bgSpectralPeelingGrid,
                      6, 7,
                      partials1, partials3,
                      evecT1, ievcT1, eigenValues1, distances1,
                      patternCount);
    SYNCHRONIZE_FOR_ORDER();
}

void KernelLauncher::PartialsDivideSpectral(GPUPtr partials3,
                                            GPUPtr scalingFactors,
                                            unsigned int patternCount) {
    gpu->LaunchKernel(fPartialsDivideSpectral,
                      bgSpectralPeelingBlock, bgSpectralPeelingGrid,
                      2, 3,
                      partials3, scalingFactors,
                      patternCount);
    SYNCHRONIZE_FOR_ORDER();
}

void KernelLauncher::PruningLevelSpectral(GPUPtr partialsOrigin,
                                          GPUPtr statesOrigin,
                                          GPUPtr ievcOrigin, GPUPtr evecOrigin,
                                          GPUPtr evalOrigin, GPUPtr distOrigin,
                                          GPUPtr scaleOrigin,
                                          GPUPtr levelQueue,
                                          int queueStart,
                                          int opCount,
                                          unsigned int patternCount) {
    for (int first = 0; first < opCount; first += kLevelMaxGridZ) {
        const int ops = (opCount - first < kLevelMaxGridZ) ? opCount - first : kLevelMaxGridZ;
        Dim3Int grid(bgSpectralPeelingGrid.x, bgSpectralPeelingGrid.y, ops);
        gpu->LaunchKernel(fPruningLevel,
                          bgSpectralPeelingBlock, grid,
                          8, 12,
                          partialsOrigin, statesOrigin,
                          ievcOrigin, evecOrigin, evalOrigin, distOrigin,
                          scaleOrigin, levelQueue,
                          queueStart + first, patternCount, kPartialsStride, kStatesStride);
    }
    SYNCHRONIZE_FOR_ORDER();
}

void KernelLauncher::GrowingLevelSpectral(bool isTop, bool isRoot,
                                          GPUPtr partialsOrigin,
                                          GPUPtr statesOrigin,
                                          GPUPtr evecTOrigin, GPUPtr ievcTOrigin,
                                          GPUPtr ievcOrigin, GPUPtr evecOrigin,
                                          GPUPtr evalOrigin, GPUPtr distOrigin,
                                          GPUPtr scaleOrigin,
                                          GPUPtr levelQueue,
                                          int queueStart,
                                          int opCount,
                                          unsigned int patternCount) {
    for (int first = 0; first < opCount; first += kLevelMaxGridZ) {
        const int ops = (opCount - first < kLevelMaxGridZ) ? opCount - first : kLevelMaxGridZ;
        Dim3Int grid(bgSpectralPeelingGrid.x, bgSpectralPeelingGrid.y, ops);
        gpu->LaunchKernel(!isTop ? fGrowingLevel : (isRoot ? fGrowingTopRootLevel : fGrowingTopLevel),
                          bgSpectralPeelingBlock, grid,
                          10, 14,
                          partialsOrigin, statesOrigin,
                          evecTOrigin, ievcTOrigin, ievcOrigin, evecOrigin, evalOrigin, distOrigin,
                          scaleOrigin, levelQueue,
                          queueStart + first, patternCount, kPartialsStride, kStatesStride);
    }
    SYNCHRONIZE_FOR_ORDER();
}


void KernelLauncher::AdjointCrossProductMergedSpectral4(GPUPtr partialsOrigin,
                                                         GPUPtr statesOrigin,
                                                         GPUPtr evecTOrigin,
                                                         GPUPtr ievcOrigin,
                                                         GPUPtr evalOrigin,
                                                         GPUPtr distOrigin,
                                                         GPUPtr patternWeights,
                                                         GPUPtr categoryWeights,
                                                         GPUPtr perSiteLikelihoods,
                                                         GPUPtr gradientOrigin,
                                                         GPUPtr adjointQueue,
                                                         unsigned int patternCount,
                                                         unsigned int categoryCount,
                                                         int branchCount) {
    Dim3Int block(128);
    Dim3Int grid(categoryCount, branchCount);
    gpu->LaunchKernel(fAdjointMerged4, block, grid, 11, 15,
        partialsOrigin, statesOrigin, evecTOrigin, ievcOrigin, evalOrigin,
        distOrigin, patternWeights, categoryWeights, perSiteLikelihoods,
        gradientOrigin, adjointQueue,
        (int)patternCount, (int)kUnpaddedPatternCount, // the row stride, and the patterns summed
        kPartialsStride, kStatesStride);
    SYNCHRONIZE_FOR_ORDER();
}

void KernelLauncher::AdjointCrossProductMergedSpectralN(GPUPtr partialsOrigin,
                                                         GPUPtr statesOrigin,
                                                         GPUPtr evecTOrigin,
                                                         GPUPtr ievcOrigin,
                                                         GPUPtr evalOrigin,
                                                         GPUPtr distOrigin,
                                                         GPUPtr patternWeights,
                                                         GPUPtr categoryWeights,
                                                         GPUPtr perSiteLikelihoods,
                                                         GPUPtr gradientOrigin,
                                                         GPUPtr adjointQueue,
                                                         unsigned int patternCount,
                                                         unsigned int categoryCount,
                                                         int branchCount) {
    Dim3Int block(kAdjointBlockSizeN);
    Dim3Int grid(kPaddedStateCount, categoryCount, branchCount);
    gpu->LaunchKernel(fAdjointMergedN, block, grid, 11, 15,
        partialsOrigin, statesOrigin, evecTOrigin, ievcOrigin, evalOrigin,
        distOrigin, patternWeights, categoryWeights, perSiteLikelihoods,
        gradientOrigin, adjointQueue,
        (int)patternCount, (int)kUnpaddedPatternCount, // the row stride, and the patterns summed
        kPartialsStride, kStatesStride);
    SYNCHRONIZE_FOR_ORDER();
}

void KernelLauncher::AdjointCrossProductLowRankSpectralN(GPUPtr partialsOrigin,
                                                          GPUPtr statesOrigin,
                                                          GPUPtr evecTOrigin,
                                                          GPUPtr ievcOrigin,
                                                          GPUPtr evalOrigin,
                                                          GPUPtr distOrigin,
                                                          GPUPtr patternWeights,
                                                          GPUPtr categoryWeights,
                                                          GPUPtr perSiteLikelihoods,
                                                          GPUPtr gradientOrigin,
                                                          GPUPtr adjointQueue,
                                                          GPUPtr scratch,
                                                          unsigned int patternCount,
                                                          unsigned int categoryCount,
                                                          int firstSlot,
                                                          int slotCount,
                                                          int slabSlots,
                                                          unsigned int evalOffset,
                                                          unsigned int gradOffset,
                                                          unsigned int planeOffset,
                                                          int stateCount) {
    const int B = kAdjointBlockSizeN;   // the kernels' ADJOINT_BLOCK_SP_N
    const int units = stateCount * stateCount;   // at least the kernels' (nr + np)^2, from Prep's unit lists
    const int slabCount = (slotCount + slabSlots - 1) / slabSlots;
    Dim3Int block(B);
    gpu->LaunchKernel(fAdjointLowRankPrepN, block, Dim3Int(slotCount), 11, 18,
        partialsOrigin, statesOrigin, evecTOrigin, ievcOrigin, evalOrigin,
        distOrigin, patternWeights, categoryWeights, perSiteLikelihoods,
        scratch, adjointQueue,
        (int)patternCount, (int)kUnpaddedPatternCount, (int)categoryCount, stateCount, firstSlot, // the row stride, the patterns summed
        kPartialsStride, kStatesStride);
    // Slab's four regions in tiles of B units: at most one tile more each than the units fill
    gpu->LaunchKernel(fAdjointLowRankSlabN, block, Dim3Int((units + B - 1) / B + 4, slabCount), 2, 7,
        scratch, evalOrigin,
        (int)kUnpaddedPatternCount, slotCount, slabSlots, evalOffset, planeOffset);
    gpu->LaunchKernel(fAdjointLowRankReduceN, block, Dim3Int((units + B - 1) / B), 3, 7,
        scratch, evalOrigin, gradientOrigin,
        slabCount, evalOffset, gradOffset, planeOffset);
    SYNCHRONIZE_FOR_ORDER();
}

void KernelLauncher::AdjointScaledSiteLogLkSpectral(GPUPtr siteLogLkOrigin,
                                                    GPUPtr scaleOrigin,
                                                    GPUPtr adjointQueue,
                                                    int branchCount) {
    Dim3Int block(kAdjointBlockSizeN); // a width every adjoint device takes; the kernel strides by its block
    Dim3Int grid(branchCount);
    gpu->LaunchKernel(fAdjointScaledSiteLogLk, block, grid, 3, 4,
        siteLogLkOrigin, scaleOrigin, adjointQueue,
        (int)kUnpaddedPatternCount); // the merged kernels read no more
    SYNCHRONIZE_FOR_ORDER();
}


void KernelLauncher::PartialsPartialsPruningDynamicCheckScaling(GPUPtr partials1,
                                                           GPUPtr partials2,
                                                           GPUPtr partials3,
                                                           GPUPtr matrices1,
                                                           GPUPtr matrices2,
                                                           int writeScalingIndex,
                                                           int readScalingIndex,
                                                           int cumulativeScalingIndex,
                                                           GPUPtr* dScalingFactors,
                                                           GPUPtr* dScalingFactorsMaster,
                                                           unsigned int patternCount,
                                                           unsigned int categoryCount,
                                                           int doRescaling,
                                                           int* hRescalingTrigger,
                                                           GPUPtr dRescalingTrigger,
                                                           int sizeReal) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::PartialsPartialsPruningDynamicCheckScaling\n");
#endif

    if (dScalingFactors[readScalingIndex] == 0) {
        *hRescalingTrigger = 0;
        // Compute partials without any rescaling but check values
        gpu->LaunchKernel(fPartialsPartialsByPatternBlockCheckScaling,
                          bgPeelingBlock, bgPeelingGrid,
                          6, 7,
                          partials1, partials2, partials3, matrices1, matrices2, dRescalingTrigger,
                          patternCount);

        // the kernel writes the trigger into mapped host memory, read just below; the host waits for LaunchKernel's
        // stream only (only CUDA has dynamic scaling): a context-wide wait fails while another instance captures a graph
        gpu->SynchronizeGraph();
//        printf("hRescalingTrigger (no factors) %d\n", *hRescalingTrigger);
        if (*hRescalingTrigger) { // check if any partials need rescaling
            if (dScalingFactors[writeScalingIndex] != dScalingFactorsMaster[writeScalingIndex])
                dScalingFactors[writeScalingIndex] = dScalingFactorsMaster[writeScalingIndex];

            if (dScalingFactors[writeScalingIndex] == 0) {
                dScalingFactors[writeScalingIndex] = gpu->AllocateMemory(patternCount * sizeReal);
                dScalingFactorsMaster[writeScalingIndex] = dScalingFactors[writeScalingIndex];
            }

            if (dScalingFactors[cumulativeScalingIndex] != dScalingFactorsMaster[cumulativeScalingIndex]) {
                gpu->MemcpyDeviceToDevice(dScalingFactorsMaster[cumulativeScalingIndex], dScalingFactors[cumulativeScalingIndex], sizeReal *patternCount);
                gpu->SynchronizeDevice();
                dScalingFactors[cumulativeScalingIndex] = dScalingFactorsMaster[cumulativeScalingIndex];
            }

            gpu->LaunchKernel(fPartialsDynamicScalingAccumulateReciprocal,
                              bgScaleBlock, bgScaleGrid,
                              3, 4,
                              partials3, dScalingFactors[writeScalingIndex], dScalingFactors[cumulativeScalingIndex],
                              categoryCount);
        }
    } else {
        *hRescalingTrigger = 0;
        // Compute partials with known rescalings
        gpu->LaunchKernel(fPartialsPartialsByPatternBlockFixedCheckScaling,
                          bgPeelingBlock, bgPeelingGrid,
                          7, 8,
                          partials1, partials2, partials3, matrices1, matrices2,
                          dScalingFactors[readScalingIndex], dRescalingTrigger,
                          patternCount);

        // the kernel writes the trigger into mapped host memory, read just below; the host waits for LaunchKernel's
        // stream only (only CUDA has dynamic scaling): a context-wide wait fails while another instance captures a graph
        gpu->SynchronizeGraph();
//        printf("hRescalingTrigger (existing factors) %d\n", *hRescalingTrigger);
        if (*hRescalingTrigger) { // check if any partials need rescaling
            if (dScalingFactors[writeScalingIndex] != dScalingFactorsMaster[writeScalingIndex])
                dScalingFactors[writeScalingIndex] = dScalingFactorsMaster[writeScalingIndex];

            if (dScalingFactors[writeScalingIndex] == 0) {
                dScalingFactors[writeScalingIndex] = gpu->AllocateRealMemory(patternCount);
                dScalingFactorsMaster[writeScalingIndex] = dScalingFactors[writeScalingIndex];
            }

            if (dScalingFactors[cumulativeScalingIndex] != dScalingFactorsMaster[cumulativeScalingIndex]) {
                gpu->MemcpyDeviceToDevice(dScalingFactorsMaster[cumulativeScalingIndex], dScalingFactors[cumulativeScalingIndex], sizeReal * patternCount);
                gpu->SynchronizeDevice();
                dScalingFactors[cumulativeScalingIndex] = dScalingFactorsMaster[cumulativeScalingIndex];
            }

            gpu->LaunchKernel(fPartialsDynamicScalingAccumulateDifference,
                              bgScaleBlock, bgScaleGrid,
                              4, 5,
                              partials3, dScalingFactors[writeScalingIndex], dScalingFactors[readScalingIndex], dScalingFactors[cumulativeScalingIndex],
                              categoryCount);
        } else if (readScalingIndex != writeScalingIndex) {
            dScalingFactors[writeScalingIndex] = dScalingFactors[readScalingIndex];
        }
    }

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::PartialsPartialsPruningDynamicCheckScaling\n");
#endif

}

void KernelLauncher::PartialsPartialsPruningMulti(GPUPtr partials,
                                                  GPUPtr matrices,
                                                  GPUPtr scalingFactors,
                                                  GPUPtr ptrOffsets,
                                                  unsigned int patternCount,
                                                  int gridStartOp,
                                                  int gridSize,
                                                  int doRescaling) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::PartialsPartialsPruningMulti\n");
#endif

    int tmpGridx = bgPeelingGrid.x;
    bgPeelingGrid.x = gridSize;

    if (doRescaling != 0) {
        gpu->LaunchKernel(fPartialsPartialsByPatternBlockCoherentMulti,
                          bgPeelingBlock, bgPeelingGrid,
                          3, 6,
                          partials, matrices, ptrOffsets,
                          gridStartOp, patternCount, kPartialsStride);
    } else {
        gpu->LaunchKernel(fPartialsPartialsByPatternBlockFixedScalingMulti,
                          bgPeelingBlock, bgPeelingGrid,
                          4, 7,
                          partials, matrices, scalingFactors, ptrOffsets,
                          gridStartOp, patternCount, kPartialsStride);
    }

    bgPeelingGrid.x = tmpGridx;

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::PartialsPartialsPruningMulti\n");
#endif
}

void KernelLauncher::PartialsPartialsPruningDynamicScaling(GPUPtr partials1,
                                                           GPUPtr partials2,
                                                           GPUPtr partials3,
                                                           GPUPtr matrices1,
                                                           GPUPtr matrices2,
                                                           GPUPtr scalingFactors,
                                                           GPUPtr cumulativeScaling,
                                                           unsigned int startPattern,
                                                           unsigned int endPattern,
                                                           unsigned int patternCount,
                                                           unsigned int categoryCount,
                                                           int doRescaling,
                                                           int streamIndex,
                                                           int waitIndex) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::PartialsPartialsPruningDynamicScaling\n");
#endif

    int tmpGridx = bgPeelingGrid.x;
    if (endPattern != 0) {
        int launchPatternCount = endPattern - startPattern;
        int blockPatternCount = kPatternBlockSize;
        if (kPaddedStateCount == 4 && !kCPUImplementation) {
            blockPatternCount *= 4;
        }
        bgPeelingGrid.x = (launchPatternCount + blockPatternCount - 1) / blockPatternCount;
    }

    if (doRescaling == 2) { // auto-rescaling
        bgPeelingGrid.x = tmpGridx;
#ifdef BEAGLE_DEBUG_FLOW
        fprintf(stderr, "\t\tLaunching fPartialsPartialsByPatternBlockAutoScaling\n");
#endif
        gpu->LaunchKernel(fPartialsPartialsByPatternBlockAutoScaling,
                          bgPeelingBlock, bgPeelingGrid,
                          6, 7,
                          partials1, partials2, partials3, matrices1, matrices2, scalingFactors,
                          patternCount);
#ifdef BEAGLE_DEBUG_FLOW
        fprintf(stderr, "\t\tLeaving fPartialsPartialsByPatternBlockAutoScaling\n");
#endif
    } else if (doRescaling != 0) {
        // Compute partials without any rescaling

        if (endPattern != 0) {
#ifdef BEAGLE_DEBUG_FLOW
            fprintf(stderr, "\t\tLaunching fPartialsPartialsByPatternBlockCoherentPartition doRescaling = %d\n", doRescaling);
#endif
            gpu->LaunchKernelConcurrent(fPartialsPartialsByPatternBlockCoherentPartition,
                                        bgPeelingBlock, bgPeelingGrid,
                                        streamIndex, waitIndex,
                                        5, 8,
                                        partials1, partials2, partials3, matrices1, matrices2,
                                        startPattern, endPattern, patternCount);
#ifdef BEAGLE_DEBUG_FLOW
            fprintf(stderr, "\t\tLeaving fPartialsPartialsByPatternBlockCoherentPartition\n");
#endif
        } else {
//#ifdef BEAGLE_TENSOR_CORES
//            fprintf(stderr, "\n\t\tEntering PartialsPartialsNoScale on tensor cores doRescaling = %d\n", doRescaling);
//            int tmpPeelingBlocky = bgPeelingBlock.y;
//            bgPeelingBlock.y = 4; // TODO: Setup new block sizes for tensor core kernels
//            GPUPtr tmpAcc = gpu->AllocateMemory(256 * sizeof(double));
//            gpu->LaunchKernelConcurrent(fPartialsPartialsByPatternBlockCoherentTensorCores,
//                                        bgPeelingBlock, bgPeelingGrid,
//                                        streamIndex, waitIndex,
//                                        5, 6,
//                                        partials1, partials2, partials3, matrices1, matrices2,
//                                        patternCount);
//            bgPeelingBlock.y = tmpPeelingBlocky;
//            fprintf(stderr, "\n\n\t\tPrinting tmpAcc\n");
//            double tmp[256] = {-1};
//            gpu->MemcpyDeviceToHost(&tmp, tmpAcc, sizeof(double) * 256);
//            for(int i = 0; i < 256; i++) {
//                fprintf(stderr, " %f, ", tmp[i]);
//                tmp[i] = 0;
//            }
//            fprintf(stderr, "\n\t\tLeaving PartialsPartialsNoScale on tensor cores\n");
//#else
#ifdef CUDA_TENSOR_CORES // TODO: Temporary fix. Ideally define new peeling block sizes for tensor cores
    int tmpBgPeelingBlocky = bgPeelingBlock.y;
    if (kPaddedStateCount > 4 && !kCPUImplementation && ! kAppleCPUImplementation) {
        bgPeelingBlock.y = 4;
    }
#endif
            gpu->LaunchKernelConcurrent(fPartialsPartialsByPatternBlockCoherent,
                                        bgPeelingBlock, bgPeelingGrid,
                                        streamIndex, waitIndex,
                                        5, 6,
                                        partials1, partials2, partials3, matrices1, matrices2,
                                        patternCount);
#ifdef CUDA_TENSOR_CORES
            if (kPaddedStateCount > 4 && !kCPUImplementation && ! kAppleCPUImplementation) {
                bgPeelingBlock.y = tmpBgPeelingBlocky;
            }
#endif
//#endif
        }

        // Rescale partials and save scaling factors
        if (doRescaling > 0) {
            if (endPattern == 0 ) {
                KernelLauncher::RescalePartials(partials3, scalingFactors, cumulativeScaling,
                                                patternCount, categoryCount, 0, streamIndex, -1);
            } else {
                KernelLauncher::RescalePartialsByPartition(partials3, scalingFactors, cumulativeScaling,
                                                patternCount, categoryCount, 0, streamIndex, -1,
                                                startPattern, endPattern);
            }
        }

    } else {
        // Compute partials with known rescalings
        if (endPattern != 0) {
#ifdef BEAGLE_DEBUG_FLOW
            fprintf(stderr, "\t\tLaunching fPartialsPartialsByPatternBlockFixedScalingPartition doRescaling = %d\n", doRescaling);
#endif
            gpu->LaunchKernelConcurrent(fPartialsPartialsByPatternBlockFixedScalingPartition,
                                        bgPeelingBlock, bgPeelingGrid,
                                        streamIndex, waitIndex,
                                        6, 9,
                                        partials1, partials2, partials3, matrices1, matrices2,
                                        scalingFactors,
                                        startPattern, endPattern, patternCount);
#ifdef BEAGLE_DEBUG_FLOW
            fprintf(stderr, "\t\tLeaving fPartialsPartialsByPatternBlockFixedScalingPartition\n");
#endif
        } else {
#ifdef BEAGLE_DEBUG_FLOW
            fprintf(stderr, "\t\tLaunching fPartialsPartialsByPatternBlockFixedScaling doRescaling = %d\n", doRescaling);
#endif
            gpu->LaunchKernelConcurrent(fPartialsPartialsByPatternBlockFixedScaling,
                              bgPeelingBlock, bgPeelingGrid,
                              streamIndex, waitIndex,
                              6, 7,
                              partials1, partials2, partials3, matrices1, matrices2,
                              scalingFactors,
                              patternCount);
#ifdef BEAGLE_DEBUG_FLOW
            fprintf(stderr, "\t\tLaunching fPartialsPartialsByPatternBlockFixedScaling\n");
#endif
        }
    }

    bgPeelingGrid.x = tmpGridx;

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::PartialsPartialsPruningDynamicScaling\n");
#endif

}


void KernelLauncher::StatesPartialsPruningMulti(GPUPtr states,
                                                GPUPtr partials,
                                                GPUPtr matrices,
                                                GPUPtr scalingFactors,
                                                GPUPtr ptrOffsets,
                                                unsigned int patternCount,
                                                int gridStartOp,
                                                int gridSize,
                                                int doRescaling) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::StatesPartialsPruningMulti\n");
#endif

    int tmpGridx = bgPeelingGrid.x;
    bgPeelingGrid.x = gridSize;

    if (doRescaling != 0) {
        gpu->LaunchKernel(fStatesPartialsByPatternBlockCoherentMulti,
                          bgPeelingBlock, bgPeelingGrid,
                          4, 8,
                          states, partials, matrices, ptrOffsets,
                          gridStartOp, patternCount, kPartialsStride, kStatesStride);
    } else {
        gpu->LaunchKernel(fStatesPartialsByPatternBlockFixedScalingMulti,
                          bgPeelingBlock, bgPeelingGrid,
                          5, 9,
                          states, partials, matrices, scalingFactors, ptrOffsets,
                          gridStartOp, patternCount, kPartialsStride, kStatesStride);
    }

    bgPeelingGrid.x = tmpGridx;

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::StatesPartialsPruningMulti\n");
#endif
}


void KernelLauncher::StatesPartialsPruningDynamicScaling(GPUPtr states1,
                                                         GPUPtr partials2,
                                                         GPUPtr partials3,
                                                         GPUPtr matrices1,
                                                         GPUPtr matrices2,
                                                         GPUPtr scalingFactors,
                                                         GPUPtr cumulativeScaling,
                                                         unsigned int startPattern,
                                                         unsigned int endPattern,
                                                         unsigned int patternCount,
                                                         unsigned int categoryCount,
                                                         int doRescaling,
                                                         int streamIndex,
                                                         int waitIndex) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::StatesPartialsPruningDynamicScaling\n");
#endif

#ifdef FW_OPENCL
    // fix for Apple CPU OpenCL limitations
    size_t blockX = bgPeelingBlock.x;
    size_t gridX  = bgPeelingGrid.x;
    bool AppleCPUImplementation = false;
    if (kAppleCPUImplementation &&
        kPaddedStateCount == 4) {
        bgPeelingBlock.x = 1;
        bgPeelingGrid.x  = gridX * blockX;
        AppleCPUImplementation = true;
    }
#endif

    int tmpGridx = bgPeelingGrid.x;
    if (endPattern != 0) {
        int launchPatternCount = endPattern - startPattern;
        int blockPatternCount = kPatternBlockSize;
        if (kAppleCPUImplementation)
            blockPatternCount = 1;
        if (kPaddedStateCount == 4 && !kCPUImplementation) {
            blockPatternCount *= 4;
        }
        int tmpGridx = bgPeelingGrid.x;
        bgPeelingGrid.x = (launchPatternCount + blockPatternCount - 1) / blockPatternCount;
    }

    if (doRescaling != 0)    {
        // Compute partials without any rescaling
        if (endPattern != 0) {
            gpu->LaunchKernelConcurrent(fStatesPartialsByPatternBlockCoherentPartition,
                                        bgPeelingBlock, bgPeelingGrid,
                                        streamIndex, waitIndex,
                                        5, 8,
                                        states1, partials2, partials3, matrices1, matrices2,
                                        startPattern, endPattern, patternCount);

        } else {
#ifdef CUDA_TENSOR_CORES // TODO: Temporary fix. Ideally define new peeling block sizes for tensor cores
            int tmpBgPeelingBlocky = bgPeelingBlock.y;
    if (kPaddedStateCount > 4 && !kCPUImplementation && ! kAppleCPUImplementation) {
        bgPeelingBlock.y = 4;
    }
#endif
            gpu->LaunchKernelConcurrent(fStatesPartialsByPatternBlockCoherent,
                                        bgPeelingBlock, bgPeelingGrid,
                                        streamIndex, waitIndex,
                                        5, 6,
                                        states1, partials2, partials3, matrices1, matrices2,
                                        patternCount);
#ifdef CUDA_TENSOR_CORES
            if (kPaddedStateCount > 4 && !kCPUImplementation && ! kAppleCPUImplementation) {
        bgPeelingBlock.y = tmpBgPeelingBlocky;
    }
#endif
        }

        // Rescale partials and save scaling factors
        if (doRescaling > 0) {
            if (endPattern == 0 ) {
                KernelLauncher::RescalePartials(partials3, scalingFactors, cumulativeScaling,
                                                patternCount, categoryCount,
#ifdef BEAGLE_FILL_4_STATE_SCALAR_SP
                                                1
#else
                                                0
#endif
                                                , streamIndex, -1);
            } else {
                KernelLauncher::RescalePartialsByPartition(partials3, scalingFactors, cumulativeScaling,
                                                patternCount, categoryCount,
#ifdef BEAGLE_FILL_4_STATE_SCALAR_SP
                                                1
#else
                                                0
#endif
                                                , streamIndex, -1, startPattern, endPattern);
            }
        }

    } else {

        // Compute partials with known rescalings
#ifdef BEAGLE_FILL_4_STATE_SCALAR_SP
        if (kPaddedStateCount == 4) { // Ignore rescaling
            if (endPattern != 0) {
                gpu->LaunchKernelConcurrent(fStatesPartialsByPatternBlockCoherentPartition,
                                            bgPeelingBlock, bgPeelingGrid,
                                            streamIndex, waitIndex,
                                            5, 8,
                                            states1, partials2, partials3, matrices1, matrices2,
                                            startPattern, endPattern, patternCount);

            } else {
                gpu->LaunchKernelConcurrent(fStatesPartialsByPatternBlockCoherent,
                                            bgPeelingBlock, bgPeelingGrid,
                                            streamIndex, waitIndex,
                                            5, 6,
                                            states1, partials2, partials3, matrices1, matrices2,
                                            patternCount);
            }
        } else {
#endif
        if (endPattern != 0) {
            gpu->LaunchKernelConcurrent(fStatesPartialsByPatternBlockFixedScalingPartition,
                                        bgPeelingBlock, bgPeelingGrid,
                                        streamIndex, waitIndex,
                                        6, 9,
                                        states1, partials2, partials3, matrices1, matrices2,
                                        scalingFactors,
                                        startPattern, endPattern, patternCount);
        } else {
            gpu->LaunchKernelConcurrent(fStatesPartialsByPatternBlockFixedScaling,
                                   bgPeelingBlock, bgPeelingGrid,
                                   streamIndex, waitIndex,
                                   6, 7,
                                   states1, partials2, partials3, matrices1, matrices2,
                                   scalingFactors,
                                   patternCount);
        }
#ifdef BEAGLE_FILL_4_STATE_SCALAR_SP
        }
#endif
    }

    bgPeelingGrid.x = tmpGridx;

#ifdef FW_OPENCL
    // restore values if used fix for Apple CPU OpenCL limitations
    if (AppleCPUImplementation) {
        bgPeelingBlock.x = blockX;
        bgPeelingGrid.x  = gridX;
    }
#endif

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr,"\t\tLeaving  KernelLauncher::StatesPartialsPruningDynamicScaling\n");
#endif

}

void KernelLauncher::StatesStatesPruningMulti(GPUPtr states,
                                              GPUPtr partials,
                                              GPUPtr matrices,
                                              GPUPtr scalingFactors,
                                              GPUPtr ptrOffsets,
                                              unsigned int patternCount,
                                              int gridStartOp,
                                              int gridSize,
                                              int doRescaling) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::StatesStatesPruningMulti\n");
#endif

    int tmpGridx = bgPeelingGrid.x;
    bgPeelingGrid.x = gridSize;

    if (doRescaling != 0) {
        gpu->LaunchKernel(fStatesStatesByPatternBlockCoherentMulti,
                          bgPeelingBlock, bgPeelingGrid,
                          4, 8,
                          states, partials, matrices, ptrOffsets,
                          gridStartOp, patternCount, kPartialsStride, kStatesStride);
    } else {
        gpu->LaunchKernel(fStatesStatesByPatternBlockFixedScalingMulti,
                          bgPeelingBlock, bgPeelingGrid,
                          5, 9,
                          states, partials, matrices, scalingFactors, ptrOffsets,
                          gridStartOp, patternCount, kPartialsStride, kStatesStride);
    }

    bgPeelingGrid.x = tmpGridx;

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::StatesStatesPruningMulti\n");
#endif
}


void KernelLauncher::StatesStatesPruningDynamicScaling(GPUPtr states1,
                                                       GPUPtr states2,
                                                       GPUPtr partials3,
                                                       GPUPtr matrices1,
                                                       GPUPtr matrices2,
                                                       GPUPtr scalingFactors,
                                                       GPUPtr cumulativeScaling,
                                                       unsigned int startPattern,
                                                       unsigned int endPattern,
                                                       unsigned int patternCount,
                                                       unsigned int categoryCount,
                                                       int doRescaling,
                                                       int streamIndex,
                                                       int waitIndex) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::StatesStatesPruningDynamicScaling\n");
#endif

#ifdef FW_OPENCL
    // fix for Apple CPU OpenCL limitations
    size_t blockX = bgPeelingBlock.x;
    size_t gridX  = bgPeelingGrid.x;
    bool AppleCPUImplementation = false;
    if (kAppleCPUImplementation &&
        kPaddedStateCount == 4) {
        bgPeelingBlock.x = 1;
        bgPeelingGrid.x  = gridX * blockX;
        AppleCPUImplementation = true;
    }
#endif

    int tmpGridx = bgPeelingGrid.x;
    if (endPattern != 0) {
        int launchPatternCount = endPattern - startPattern;
        int blockPatternCount = kPatternBlockSize;
        if (kAppleCPUImplementation)
            blockPatternCount = 1;
        if (kPaddedStateCount == 4 && !kCPUImplementation) {
            blockPatternCount *= 4;
        }
        int tmpGridx = bgPeelingGrid.x;
        bgPeelingGrid.x = (launchPatternCount + blockPatternCount - 1) / blockPatternCount;
    }

    if (doRescaling != 0)    {

        // Compute partials without any rescaling
        if (endPattern != 0) {
            gpu->LaunchKernelConcurrent(fStatesStatesByPatternBlockCoherentPartition,
                                        bgPeelingBlock, bgPeelingGrid,
                                        streamIndex, waitIndex,
                                        5, 8,
                                        states1, states2, partials3, matrices1, matrices2,
                                        startPattern, endPattern, patternCount);
        } else {
            gpu->LaunchKernelConcurrent(fStatesStatesByPatternBlockCoherent,
                                        bgPeelingBlock, bgPeelingGrid,
                                        streamIndex, waitIndex,
                                        5, 6,
                                        states1, states2, partials3, matrices1, matrices2,
                                        patternCount);
        }
        // Rescale partials and save scaling factors
        if (doRescaling > 0) {
            if (endPattern == 0 ) {
                KernelLauncher::RescalePartials(partials3, scalingFactors, cumulativeScaling,
                                                patternCount, categoryCount,
#ifdef BEAGLE_FILL_4_STATE_SCALAR_SS
                                                1
#else
                                                0
#endif
                                                , streamIndex, -1);
            } else {
                KernelLauncher::RescalePartialsByPartition(partials3, scalingFactors, cumulativeScaling,
                                                patternCount, categoryCount,
#ifdef BEAGLE_FILL_4_STATE_SCALAR_SS
                                                1
#else
                                                0
#endif
                                                , streamIndex, -1, startPattern, endPattern);
            }
        }

    } else {

        // Compute partials with known rescalings
#ifdef BEAGLE_FILL_4_STATE_SCALAR_SS
        if (kPaddedStateCount == 4) {
            if (endPattern != 0) {
                gpu->LaunchKernelConcurrent(fStatesStatesByPatternBlockCoherentPartition,
                                            bgPeelingBlock, bgPeelingGrid,
                                            streamIndex, waitIndex,
                                            5, 8,
                                            states1, states2, partials3, matrices1, matrices2,
                                            startPattern, endPattern, patternCount);
            } else {
                gpu->LaunchKernelConcurrent(fStatesStatesByPatternBlockCoherent,
                                            bgPeelingBlock, bgPeelingGrid,
                                            streamIndex, waitIndex,
                                            5, 6,
                                            states1, states2, partials3, matrices1, matrices2,
                                            patternCount);
            }
        } else {
#endif
            if (endPattern != 0) {
                gpu->LaunchKernelConcurrent(fStatesStatesByPatternBlockFixedScalingPartition,
                                            bgPeelingBlock, bgPeelingGrid,
                                            streamIndex, waitIndex,
                                            6, 9,
                                            states1, states2, partials3, matrices1, matrices2,
                                            scalingFactors,
                                            startPattern, endPattern, patternCount);
            } else {
                gpu->LaunchKernelConcurrent(fStatesStatesByPatternBlockFixedScaling,
                                       bgPeelingBlock, bgPeelingGrid,
                                       streamIndex, waitIndex,
                                       6, 7,
                                       states1, states2, partials3, matrices1, matrices2,
                                       scalingFactors,
                                       patternCount);
            }
#ifdef BEAGLE_FILL_4_STATE_SCALAR_SS
        }
#endif
    }

    bgPeelingGrid.x = tmpGridx;

#ifdef FW_OPENCL
    // restore values if used fix for Apple CPU OpenCL limitations
    if (AppleCPUImplementation) {
        bgPeelingBlock.x = blockX;
        bgPeelingGrid.x  = gridX;
    }
#endif

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::StatesStatesPruningDynamicScaling\n");
#endif
}

void KernelLauncher::PartialsPartialsPruningSpectral(GPUPtr partials1,
                                                      GPUPtr partials2,
                                                      GPUPtr partials3,
                                                      GPUPtr ievc1, GPUPtr evec1,
                                                      GPUPtr eigenValues1, GPUPtr distances1,
                                                      GPUPtr ievc2, GPUPtr evec2,
                                                      GPUPtr eigenValues2, GPUPtr distances2,
                                                      GPUPtr scalingFactors,
                                                      GPUPtr cumulativeScaling,
                                                      unsigned int patternCount,
                                                      unsigned int categoryCount,
                                                      int doRescaling,
                                                      int streamIndex,
                                                      int waitIndex) {
    if (doRescaling == 2) { // auto-rescaling
        gpu->LaunchKernel(fPartialsPartialsByPatternBlockAutoScaling,
                          bgSpectralPeelingBlock, bgSpectralPeelingGrid,
                          12, 13,
                          partials1, partials2, partials3,
                          ievc1, evec1, eigenValues1, distances1,
                          ievc2, evec2, eigenValues2, distances2,
                          scalingFactors,
                          patternCount);
    } else if (doRescaling != 0) {
        gpu->LaunchKernelConcurrent(fPartialsPartialsByPatternBlockCoherent,
                                    bgSpectralPeelingBlock, bgSpectralPeelingGrid,
                                    streamIndex, waitIndex,
                                    11, 12,
                                    partials1, partials2, partials3,
                                    ievc1, evec1, eigenValues1, distances1,
                                    ievc2, evec2, eigenValues2, distances2,
                                    patternCount);
        if (doRescaling > 0) {
            KernelLauncher::RescalePartials(partials3, scalingFactors, cumulativeScaling,
                                            patternCount, categoryCount, 0, streamIndex, -1);
        }
    } else {
        gpu->LaunchKernelConcurrent(fPartialsPartialsByPatternBlockFixedScaling,
                                    bgSpectralPeelingBlock, bgSpectralPeelingGrid,
                                    streamIndex, waitIndex,
                                    12, 13,
                                    partials1, partials2, partials3,
                                    ievc1, evec1, eigenValues1, distances1,
                                    ievc2, evec2, eigenValues2, distances2,
                                    scalingFactors,
                                    patternCount);
    }
}

void KernelLauncher::StatesPartialsPruningSpectral(GPUPtr states1,
                                                    GPUPtr partials2,
                                                    GPUPtr partials3,
                                                    GPUPtr ievc1, GPUPtr evec1,
                                                    GPUPtr eigenValues1, GPUPtr distances1,
                                                    GPUPtr ievc2, GPUPtr evec2,
                                                    GPUPtr eigenValues2, GPUPtr distances2,
                                                    GPUPtr scalingFactors,
                                                    GPUPtr cumulativeScaling,
                                                    unsigned int patternCount,
                                                    unsigned int categoryCount,
                                                    int doRescaling,
                                                    int streamIndex,
                                                    int waitIndex) {
    if (doRescaling != 0) {
        gpu->LaunchKernelConcurrent(fStatesPartialsByPatternBlockCoherent,
                                    bgSpectralPeelingBlock, bgSpectralPeelingGrid,
                                    streamIndex, waitIndex,
                                    11, 12,
                                    states1, partials2, partials3,
                                    ievc1, evec1, eigenValues1, distances1,
                                    ievc2, evec2, eigenValues2, distances2,
                                    patternCount);
        if (doRescaling > 0) {
            KernelLauncher::RescalePartials(partials3, scalingFactors, cumulativeScaling,
                                            patternCount, categoryCount, 0, streamIndex, -1);
        }
    } else {
        gpu->LaunchKernelConcurrent(fStatesPartialsByPatternBlockFixedScaling,
                                    bgSpectralPeelingBlock, bgSpectralPeelingGrid,
                                    streamIndex, waitIndex,
                                    12, 13,
                                    states1, partials2, partials3,
                                    ievc1, evec1, eigenValues1, distances1,
                                    ievc2, evec2, eigenValues2, distances2,
                                    scalingFactors,
                                    patternCount);
    }
}

void KernelLauncher::StatesStatesPruningSpectral(GPUPtr states1,
                                                  GPUPtr states2,
                                                  GPUPtr partials3,
                                                  GPUPtr ievc1, GPUPtr evec1,
                                                  GPUPtr eigenValues1, GPUPtr distances1,
                                                  GPUPtr ievc2, GPUPtr evec2,
                                                  GPUPtr eigenValues2, GPUPtr distances2,
                                                  GPUPtr scalingFactors,
                                                  GPUPtr cumulativeScaling,
                                                  unsigned int patternCount,
                                                  unsigned int categoryCount,
                                                  int doRescaling,
                                                  int streamIndex,
                                                  int waitIndex) {
    if (doRescaling != 0) {
        gpu->LaunchKernelConcurrent(fStatesStatesByPatternBlockCoherent,
                                    bgSpectralPeelingBlock, bgSpectralPeelingGrid,
                                    streamIndex, waitIndex,
                                    11, 12,
                                    states1, states2, partials3,
                                    ievc1, evec1, eigenValues1, distances1,
                                    ievc2, evec2, eigenValues2, distances2,
                                    patternCount);
        if (doRescaling > 0) {
            KernelLauncher::RescalePartials(partials3, scalingFactors, cumulativeScaling,
                                            patternCount, categoryCount, 0, streamIndex, -1);
        }
    } else {
        gpu->LaunchKernelConcurrent(fStatesStatesByPatternBlockFixedScaling,
                                    bgSpectralPeelingBlock, bgSpectralPeelingGrid,
                                    streamIndex, waitIndex,
                                    12, 13,
                                    states1, states2, partials3,
                                    ievc1, evec1, eigenValues1, distances1,
                                    ievc2, evec2, eigenValues2, distances2,
                                    scalingFactors,
                                    patternCount);
    }
}

// a single child never gets AUTO's doRescaling 2 (BeagleGPUImpl::upPartials leaves it unscaled, as the CPU does)
void KernelLauncher::PartialsDegree2PruningSpectral(GPUPtr partials1,
                                                    GPUPtr partials3,
                                                    GPUPtr ievc1, GPUPtr evec1,
                                                    GPUPtr eigenValues1, GPUPtr distances1,
                                                    GPUPtr scalingFactors,
                                                    GPUPtr cumulativeScaling,
                                                    unsigned int patternCount,
                                                    unsigned int categoryCount,
                                                    int doRescaling,
                                                    int streamIndex,
                                                    int waitIndex) {
    if (doRescaling != 0) {
        gpu->LaunchKernelConcurrent(fPartialsDegree2NoScaleSpectral,
                                    bgSpectralPeelingBlock, bgSpectralPeelingGrid,
                                    streamIndex, waitIndex,
                                    6, 7,
                                    partials1, partials3,
                                    ievc1, evec1, eigenValues1, distances1,
                                    patternCount);
        if (doRescaling > 0) {
            KernelLauncher::RescalePartials(partials3, scalingFactors, cumulativeScaling,
                                            patternCount, categoryCount, 0, streamIndex, -1);
        }
    } else {
        gpu->LaunchKernelConcurrent(fPartialsDegree2FixedScaleSpectral,
                                    bgSpectralPeelingBlock, bgSpectralPeelingGrid,
                                    streamIndex, waitIndex,
                                    7, 8,
                                    partials1, partials3,
                                    ievc1, evec1, eigenValues1, distances1,
                                    scalingFactors,
                                    patternCount);
    }
}

void KernelLauncher::StatesDegree2PruningSpectral(GPUPtr states1,
                                                  GPUPtr partials3,
                                                  GPUPtr ievc1, GPUPtr evec1,
                                                  GPUPtr eigenValues1, GPUPtr distances1,
                                                  GPUPtr scalingFactors,
                                                  GPUPtr cumulativeScaling,
                                                  unsigned int patternCount,
                                                  unsigned int categoryCount,
                                                  int doRescaling,
                                                  int streamIndex,
                                                  int waitIndex) {
    if (doRescaling != 0) {
        gpu->LaunchKernelConcurrent(fStatesDegree2NoScaleSpectral,
                                    bgSpectralPeelingBlock, bgSpectralPeelingGrid,
                                    streamIndex, waitIndex,
                                    6, 7,
                                    states1, partials3,
                                    ievc1, evec1, eigenValues1, distances1,
                                    patternCount);
        if (doRescaling > 0) {
            KernelLauncher::RescalePartials(partials3, scalingFactors, cumulativeScaling,
                                            patternCount, categoryCount, 0, streamIndex, -1);
        }
    } else {
        gpu->LaunchKernelConcurrent(fStatesDegree2FixedScaleSpectral,
                                    bgSpectralPeelingBlock, bgSpectralPeelingGrid,
                                    streamIndex, waitIndex,
                                    7, 8,
                                    states1, partials3,
                                    ievc1, evec1, eigenValues1, distances1,
                                    scalingFactors,
                                    patternCount);
    }
}

void KernelLauncher::IntegrateLikelihoodsDynamicScaling(GPUPtr dResult,
                                                        GPUPtr dRootPartials,
                                                        GPUPtr dWeights,
                                                        GPUPtr dFrequencies,
                                                        GPUPtr dRootScalingFactors,
                                                        unsigned int patternCount,
                                                        unsigned int categoryCount) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::IntegrateLikelihoodsDynamicScaling\n");
#endif

    gpu->LaunchKernel(fIntegrateLikelihoodsDynamicScaling,
                               bgLikelihoodBlock, bgLikelihoodGrid,
                               5, 7,
                               dResult, dRootPartials, dWeights, dFrequencies, dRootScalingFactors,
                               categoryCount,patternCount);
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::IntegrateLikelihoodsDynamicScaling\n");
#endif
}

void KernelLauncher::IntegrateLikelihoodsDynamicScalingPartition(GPUPtr dResult,
                                                                 GPUPtr dRootPartials,
                                                                 GPUPtr dWeights,
                                                                 GPUPtr dFrequencies,
                                                                 GPUPtr dRootScalingFactors,
                                                                 GPUPtr dPtrOffsets,
                                                                 unsigned int patternCount,
                                                                 unsigned int categoryCount,
                                                                 int gridSize) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::IntegrateLikelihoodsDynamicScalingPartition\n");
#endif

    Dim3Int bgLikelihoodPartitionGrid = Dim3Int(gridSize);

    gpu->LaunchKernel(fIntegrateLikelihoodsDynamicScalingPartition,
                      bgLikelihoodBlock, bgLikelihoodPartitionGrid,
                      6, 9,
                      dResult, dRootPartials, dWeights, dFrequencies, dRootScalingFactors, dPtrOffsets,
                      categoryCount, patternCount, kPartialsStride);

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::IntegrateLikelihoodsDynamicScalingPartition\n");
#endif
}

void KernelLauncher::IntegrateLikelihoodsDynamicScalingSecondDeriv(GPUPtr dResult,
                                                                   GPUPtr dFirstDerivResult,
                                                                   GPUPtr dSecondDerivResult,
                                                                   GPUPtr dRootPartials,
                                                                   GPUPtr dRootFirstDeriv,
                                                                   GPUPtr dRootSecondDeriv,
                                                                   GPUPtr dWeights,
                                                                   GPUPtr dFrequencies,
                                                                   GPUPtr dRootScalingFactors,
                                                                   unsigned int patternCount,
                                                                   unsigned int categoryCount) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::IntegrateLikelihoodsDynamicScalingSecondDeriv\n");
#endif

    gpu->LaunchKernel(fIntegrateLikelihoodsDynamicScalingSecondDeriv,
                               bgLikelihoodBlock, bgLikelihoodGrid,
                               9, 11,
                               dResult, dFirstDerivResult, dSecondDerivResult,
                               dRootPartials, dRootFirstDeriv, dRootSecondDeriv,
                               dWeights, dFrequencies, dRootScalingFactors,
                               categoryCount, patternCount);
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::IntegrateLikelihoodsDynamicScalingSecondDeriv\n");
#endif
}


void KernelLauncher::PartialsPartialsEdgeLikelihoods(GPUPtr dPartialsTmp,
                                                     GPUPtr dParentPartials,
                                                     GPUPtr dChildParials,
                                                     GPUPtr dTransMatrix,
                                                     unsigned int patternCount,
                                                     unsigned int categoryCount) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr,"\t\tEntering KernelLauncher::PartialsPartialsEdgeLikelihoods\n");
#endif

    gpu->LaunchKernel(fPartialsPartialsEdgeLikelihoods,
                               bgPeelingBlock, bgPeelingGrid,
                               4, 5,
                               dPartialsTmp, dParentPartials, dChildParials, dTransMatrix,
                               patternCount);

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::PartialsPartialsEdgeLikelihoods\n");
#endif

}

void KernelLauncher::PartialsPartialsEdgeLikelihoodsByPartition(GPUPtr dPartialsTmp,
                                                                GPUPtr dPartialsOrigin,
                                                                GPUPtr dMatricesOrigin,
                                                                GPUPtr dPtrOffsets,
                                                                unsigned int patternCount,
                                                                int gridSize) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr,"\t\tEntering KernelLauncher::PartialsPartialsEdgeLikelihoodsByPartition\n");
#endif

    int tmpGridx = bgPeelingGrid.x;
    bgPeelingGrid.x = gridSize;

    gpu->LaunchKernel(fPartialsPartialsEdgeLikelihoodsByPartition,
                      bgPeelingBlock, bgPeelingGrid,
                      4, 6,
                      dPartialsTmp, dPartialsOrigin, dMatricesOrigin, dPtrOffsets,
                      patternCount, kPartialsStride);

    bgPeelingGrid.x = tmpGridx;

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::PartialsPartialsEdgeLikelihoodsByPartition\n");
#endif

}

void KernelLauncher::PartialsPartialsEdgeLikelihoodsSecondDeriv(GPUPtr dPartialsTmp,
                                                                GPUPtr dFirstDerivTmp,
                                                                GPUPtr dSecondDerivTmp,
                                                                GPUPtr dParentPartials,
                                                                GPUPtr dChildParials,
                                                                GPUPtr dTransMatrix,
                                                                GPUPtr dFirstDerivMatrix,
                                                                GPUPtr dSecondDerivMatrix,
                                                                unsigned int patternCount,
                                                                unsigned int categoryCount) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr,"\t\tEntering KernelLauncher::PartialsPartialsEdgeLikelihoodsSecondDeriv\n");
#endif

    gpu->LaunchKernel(fPartialsPartialsEdgeLikelihoodsSecondDeriv,
                               bgPeelingBlock, bgPeelingGrid,
                               8, 9,
                               dPartialsTmp, dFirstDerivTmp, dSecondDerivTmp,
                               dParentPartials, dChildParials,
                               dTransMatrix, dFirstDerivMatrix, dSecondDerivMatrix,
                               patternCount);

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::PartialsPartialsEdgeLikelihoodsSecondDeriv\n");
#endif

}

void KernelLauncher::StatesPartialsEdgeLikelihoods(GPUPtr dPartialsTmp,
                                                   GPUPtr dParentPartials,
                                                   GPUPtr dChildStates,
                                                   GPUPtr dTransMatrix,
                                                   unsigned int patternCount,
                                                   unsigned int categoryCount) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr,"\t\tEntering KernelLauncher::StatesPartialsEdgeLikelihoods\n");
#endif

#ifdef FW_OPENCL
    // fix for Apple CPU OpenCL limitations
    size_t blockX = bgPeelingBlock.x;
    size_t gridX  = bgPeelingGrid.x;
    bool AppleCPUImplementation = false;
    if (kAppleCPUImplementation &&
        kPaddedStateCount == 4) {
        bgPeelingBlock.x = 1;
        bgPeelingGrid.x  = gridX * blockX;
        AppleCPUImplementation = true;
    }
#endif

    gpu->LaunchKernel(fStatesPartialsEdgeLikelihoods,
                               bgPeelingBlock, bgPeelingGrid,
                               4, 5,
                               dPartialsTmp, dParentPartials, dChildStates, dTransMatrix,
                               patternCount);

#ifdef FW_OPENCL
    // restore values if used fix for Apple CPU OpenCL limitations
    if (AppleCPUImplementation) {
        bgPeelingBlock.x = blockX;
        bgPeelingGrid.x  = gridX;
    }
#endif

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::StatesPartialsEdgeLikelihoods\n");
#endif

}

void KernelLauncher::StatesPartialsEdgeLikelihoodsByPartition(GPUPtr dPartialsTmp,
                                                              GPUPtr dPartialsOrigin,
                                                              GPUPtr dStatesOrigin,
                                                              GPUPtr dMatricesOrigin,
                                                              GPUPtr dPtrOffsets,
                                                              unsigned int patternCount,
                                                              int gridSize) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr,"\t\tEntering KernelLauncher::StatesPartialsEdgeLikelihoodsByPartition\n");
#endif

    int tmpGridx = bgPeelingGrid.x;
    bgPeelingGrid.x = gridSize;

    gpu->LaunchKernel(fStatesPartialsEdgeLikelihoodsByPartition,
                      bgPeelingBlock, bgPeelingGrid,
                      5, 8,
                      dPartialsTmp, dPartialsOrigin, dStatesOrigin, dMatricesOrigin, dPtrOffsets,
                      patternCount, kPartialsStride, kStatesStride);

    bgPeelingGrid.x = tmpGridx;

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::StatesPartialsEdgeLikelihoodsByPartition\n");
#endif

}

void KernelLauncher::StatesPartialsEdgeLikelihoodsSecondDeriv(GPUPtr dPartialsTmp,
                                                   GPUPtr dFirstDerivTmp,
                                                   GPUPtr dSecondDerivTmp,
                                                   GPUPtr dParentPartials,
                                                   GPUPtr dChildStates,
                                                   GPUPtr dTransMatrix,
                                                   GPUPtr dFirstDerivMatrix,
                                                   GPUPtr dSecondDerivMatrix,
                                                   unsigned int patternCount,
                                                   unsigned int categoryCount) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr,"\t\tEntering KernelLauncher::StatesPartialsEdgeLikelihoodsSecondDeriv\n");
#endif

#ifdef FW_OPENCL
    // fix for Apple CPU OpenCL limitations
    size_t blockX = bgPeelingBlock.x;
    size_t gridX  = bgPeelingGrid.x;
    bool AppleCPUImplementation = false;
    if (kAppleCPUImplementation &&
        kPaddedStateCount == 4) {
        bgPeelingBlock.x = 1;
        bgPeelingGrid.x  = gridX * blockX;
        AppleCPUImplementation = true;
    }
#endif

    gpu->LaunchKernel(fStatesPartialsEdgeLikelihoodsSecondDeriv,
                               bgPeelingBlock, bgPeelingGrid,
                               8, 9,
                               dPartialsTmp, dFirstDerivTmp, dSecondDerivTmp,
                               dParentPartials, dChildStates,
                               dTransMatrix, dFirstDerivMatrix, dSecondDerivMatrix,
                               patternCount);

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::StatesPartialsEdgeLikelihoodsSecondDeriv\n");
#endif

#ifdef FW_OPENCL
    // restore values if used fix for Apple CPU OpenCL limitations
    if (AppleCPUImplementation) {
        bgPeelingBlock.x = blockX;
        bgPeelingGrid.x  = gridX;
    }
#endif

}

void KernelLauncher::AccumulateFactorsDynamicScaling(GPUPtr dScalingFactors,
                                                     GPUPtr dNodePtrQueue,
                                                     GPUPtr dRootScalingFactors,
                                                     unsigned int nodeCount,
                                                     unsigned int patternCount) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::AccumulateFactorsDynamicScaling\n");
#endif

    int parameterCountV = 3;
    int totalParameterCount = 5;
    gpu->LaunchKernel(fAccumulateFactorsDynamicScaling,
                               bgAccumulateBlock, bgAccumulateGrid,
                               parameterCountV, totalParameterCount,
                               dScalingFactors, dNodePtrQueue, dRootScalingFactors,
                               nodeCount, patternCount);

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::AccumulateFactorsDynamicScaling\n");
#endif

}


void KernelLauncher::AccumulateFactorsDynamicScalingByPartition(GPUPtr dScalingFactors,
                                                                GPUPtr dNodePtrQueue,
                                                                GPUPtr dRootScalingFactors,
                                                                unsigned int nodeCount,
                                                                int startPattern,
                                                                int endPattern) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::AccumulateFactorsDynamicScalingByPartition\n");
#endif

    int partitionPatternCount = endPattern - startPattern;
    Dim3Int bgAccumulatePartitionGrid  = Dim3Int(partitionPatternCount / kPatternBlockSize);

    if (partitionPatternCount % kPatternBlockSize != 0)
        bgAccumulatePartitionGrid.x += 1;

    int parameterCountV = 3;
    int totalParameterCount = 6;
    gpu->LaunchKernel(fAccumulateFactorsDynamicScalingByPartition,
                      bgAccumulateBlock, bgAccumulatePartitionGrid,
                      parameterCountV, totalParameterCount,
                      dScalingFactors, dNodePtrQueue, dRootScalingFactors,
                      nodeCount, startPattern, endPattern);

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::AccumulateFactorsDynamicScalingByPartition\n");
#endif

}

void KernelLauncher::AccumulateFactorsAutoScaling(GPUPtr dScalingFactors,
                                                  GPUPtr dNodePtrQueue,
                                                  GPUPtr dRootScalingFactors,
                                                  unsigned int nodeCount,
                                                  unsigned int patternCount,
                                                  unsigned int scaleBufferSize) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::AccumulateFactorsAutoScaling\n");
#endif

    int parameterCountV = 3;
    int totalParameterCount = 6;
    gpu->LaunchKernel(fAccumulateFactorsAutoScaling,
                      bgAccumulateBlock, bgAccumulateGrid,
                      parameterCountV, totalParameterCount,
                      dScalingFactors, dNodePtrQueue, dRootScalingFactors,
                      nodeCount, patternCount, scaleBufferSize);

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::AccumulateFactorsAutoScaling\n");
#endif

}


void KernelLauncher::RemoveFactorsDynamicScaling(GPUPtr dScalingFactors,
                                                 GPUPtr dNodePtrQueue,
                                                     GPUPtr dRootScalingFactors,
                                                     unsigned int nodeCount,
                                                     unsigned int patternCount) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::RemoveFactorsDynamicScaling\n");
#endif

    int parameterCountV = 3;
    int totalParameterCount = 5;
    gpu->LaunchKernel(fRemoveFactorsDynamicScaling,
                               bgAccumulateBlock, bgAccumulateGrid,
                               parameterCountV, totalParameterCount,
                               dScalingFactors, dNodePtrQueue, dRootScalingFactors,
                               nodeCount, patternCount);

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::RemoveFactorsDynamicScaling\n");
#endif

}

void KernelLauncher::RemoveFactorsDynamicScalingByPartition(GPUPtr dScalingFactors,
                                                            GPUPtr dNodePtrQueue,
                                                            GPUPtr dRootScalingFactors,
                                                            unsigned int nodeCount,
                                                            int startPattern,
                                                            int endPattern) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::RemoveFactorsDynamicScalingByPartition\n");
#endif

    int partitionPatternCount = endPattern - startPattern;
    Dim3Int bgAccumulatePartitionGrid  = Dim3Int(partitionPatternCount / kPatternBlockSize);

    if (partitionPatternCount % kPatternBlockSize != 0)
        bgAccumulatePartitionGrid.x += 1;

    int parameterCountV = 3;
    int totalParameterCount = 6;
    gpu->LaunchKernel(fRemoveFactorsDynamicScalingByPartition,
                      bgAccumulateBlock, bgAccumulatePartitionGrid,
                      parameterCountV, totalParameterCount,
                      dScalingFactors, dNodePtrQueue, dRootScalingFactors,
                      nodeCount, startPattern, endPattern);

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::RemoveFactorsDynamicScalingByPartition\n");
#endif

}

void KernelLauncher::ResetFactorsDynamicScalingByPartition(GPUPtr dScalingFactors,
                                                           int startPattern,
                                                           int endPattern) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::ResetFactorsDynamicScalingByPartition\n");
#endif

    int partitionPatternCount = endPattern - startPattern;
    Dim3Int bgAccumulatePartitionGrid  = Dim3Int(partitionPatternCount / kPatternBlockSize);

    if (partitionPatternCount % kPatternBlockSize != 0)
        bgAccumulatePartitionGrid.x += 1;

    int parameterCountV = 1;
    int totalParameterCount = 3;
    gpu->LaunchKernel(fResetFactorsDynamicScalingByPartition,
                      bgAccumulateBlock, bgAccumulatePartitionGrid,
                      parameterCountV, totalParameterCount,
                      dScalingFactors,
                      startPattern, endPattern);

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::ResetFactorsDynamicScalingByPartition\n");
#endif

}

#ifdef FW_TINYGPU
void KernelLauncher::CopyFactors(GPUPtr dScalingFactorsDest,
                                 GPUPtr dScalingFactorsSource,
                                 unsigned int count) {
    Dim3Int grid((count + kPatternBlockSize - 1) / kPatternBlockSize);
    gpu->LaunchKernel(fCopyFactors,
                      bgAccumulateBlock, grid,
                      2, 3,
                      dScalingFactorsDest, dScalingFactorsSource,
                      count);
}

void KernelLauncher::LevelScaleFactors(GPUPtr scaleOrigin,
                                       GPUPtr scaleOpQueue,
                                       int queueStart,
                                       int opCount,
                                       unsigned int copyCount,
                                       unsigned int patternCount) {
    Dim3Int grid(opCount);
    gpu->LaunchKernel(fLevelScaleFactors,
                      bgAccumulateBlock, grid,
                      2, 5,
                      scaleOrigin, scaleOpQueue,
                      queueStart, copyCount, patternCount);
}
#endif

void KernelLauncher::RescalePartials(GPUPtr partials3,
                                     GPUPtr scalingFactors,
                                     GPUPtr cumulativeScaling,
                                     unsigned int patternCount,
                                     unsigned int categoryCount,
                                     unsigned int fillWithOnes,
                                     int streamIndex,
                                     int waitIndex) {

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::RescalePartials\n");
#endif

    // TODO: remove fillWithOnes and leave it up to client?
// printf("RESCALE ON STREAM %d\n",streamIndex );
    // Rescale partials and save scaling factors
    if (kPaddedStateCount == 4) {
        if (fillWithOnes != 0) {
//            if (ones == NULL) {
//                ones = (REAL*) malloc(SIZE_REAL * patternCount);
//                if (kFlags & BEAGLE_FLAG_SCALERS_LOG) {
//                    for(int i = 0; i < patternCount; i++)
//                        ones[i] = 0.0;
//                } else {
//                    for(int i = 0; i < patternCount; i++)
//                        ones[i] = 1.0;
//                }
//            }
//            gpu->MemcpyHostToDevice(scalingFactors, ones, SIZE_REAL * patternCount);
//            return;
        	fprintf(stderr,"Old legacy code; should not get here!\n");
        	exit(0);
        }
    }

    // TODO: Totally incoherent for kPaddedStateCount == 4

    if (cumulativeScaling != 0) {

        if (kSlowReweighing) {
            fprintf(stderr,"Simultaneous slow reweighing and accumulation is not yet implemented.\n");
            exit(-1);
            // TODO: add support for accumulate scaling as you rescale for SLOW_REWEIGHING
        }

        int parameterCountV = 3;
        int totalParameterCount = 4;
        gpu->LaunchKernelConcurrent(fPartialsDynamicScalingAccumulate,
                                   bgScaleBlock, bgScaleGrid,
                                   streamIndex, waitIndex,
                                   parameterCountV, totalParameterCount,
                                   partials3, scalingFactors, cumulativeScaling,
                                   categoryCount);
    } else {
        int parameterCountV = 2;
        int totalParameterCount = 3;
        gpu->LaunchKernelConcurrent(fPartialsDynamicScaling,
                                   bgScaleBlock, bgScaleGrid,
                                   streamIndex, waitIndex,
                                   parameterCountV, totalParameterCount,
                                   partials3, scalingFactors,
                                   categoryCount);
    }

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::RescalePartials\n");
#endif
}

void KernelLauncher::RescalePartialsByPartition(GPUPtr partials3,
                                                GPUPtr scalingFactors,
                                                GPUPtr cumulativeScaling,
                                                unsigned int patternCount,
                                                unsigned int categoryCount,
                                                unsigned int fillWithOnes,
                                                int streamIndex,
                                                int waitIndex,
                                                int startPattern,
                                                int endPattern) {

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::RescalePartialsByPartition\n");
#endif

    int partitionPatternCount = endPattern - startPattern;

    Dim3Int bgScalePartitionGrid = bgScaleGrid;

    if (kCPUImplementation) {
        bgScalePartitionGrid.x  = partitionPatternCount/kPatternBlockSize;
        if (partitionPatternCount % kPatternBlockSize != 0)
            bgScalePartitionGrid.x += 1;
    } else {
        if (kSlowReweighing) {
            fprintf(stderr,"Slow reweighing and partitioning not yet implemented\n");
            exit(-1);
        } else {
            if (kPaddedStateCount == 4) {
                bgScalePartitionGrid.x  = partitionPatternCount / 4;
                if (partitionPatternCount % 4 != 0) {
                    bgScalePartitionGrid.x += 1; //
                    // fprintf(stderr,"PATTERNS SHOULD BE PADDED! Inform Marc, please.\n");
                    // exit(-1);
                }
            } else {
                fprintf(stderr,"Partitioning and state count != 4 not implemented\n");
                exit(-1);
            }
        }
    }

// printf("p %d, s %2d, e %2d, bgScaleGrid.x %2d, bgScalePartitionGrid.x %2d\n", partials3, startPattern, endPattern, bgScaleGrid.x, bgScalePartitionGrid.x );

    if (kPaddedStateCount == 4) {
        if (fillWithOnes != 0) {
            fprintf(stderr,"Old legacy code; should not get here!\n");
            exit(0);
        }
    }

    // TODO: Totally incoherent for kPaddedStateCount == 4
    if (cumulativeScaling != 0) {
        int parameterCountV = 3;
        int totalParameterCount = 7;
        gpu->LaunchKernelConcurrent(fPartialsDynamicScalingAccumulateByPartition,
                                    bgScaleBlock, bgScalePartitionGrid,
                                    streamIndex, waitIndex,
                                    parameterCountV, totalParameterCount,
                                    partials3, scalingFactors, cumulativeScaling,
                                    categoryCount, startPattern, endPattern, patternCount);
    } else {
        int parameterCountV = 2;
        int totalParameterCount = 6;
        gpu->LaunchKernelConcurrent(fPartialsDynamicScalingByPartition,
                                    bgScaleBlock, bgScalePartitionGrid,
                                    streamIndex, waitIndex,
                                    parameterCountV, totalParameterCount,
                                    partials3, scalingFactors,
                                    categoryCount, startPattern, endPattern, patternCount);
    }

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::RescalePartialsByPartition\n");
#endif
}

void KernelLauncher::IntegrateLikelihoods(GPUPtr dResult,
                                          GPUPtr dRootPartials,
                                          GPUPtr dWeights,
                                          GPUPtr dFrequencies,
                                          unsigned int patternCount,
                                          unsigned int categoryCount) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr,"\t\tEntering KernelLauncher::IntegrateLikelihoods\n");
#endif

    int parameterCountV = 4;
    int totalParameterCount = 6;
    gpu->LaunchKernel(fIntegrateLikelihoods,
                               bgLikelihoodBlock, bgLikelihoodGrid,
                               parameterCountV, totalParameterCount,
                               dResult, dRootPartials, dWeights, dFrequencies,
                               categoryCount, patternCount);

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::IntegrateLikelihoods\n");
#endif

}

void KernelLauncher::IntegrateLikelihoodsPartition(GPUPtr dResult,
                                                   GPUPtr dRootPartials,
                                                   GPUPtr dWeights,
                                                   GPUPtr dFrequencies,
                                                   GPUPtr dPtrOffsets,
                                                   unsigned int patternCount,
                                                   unsigned int categoryCount,
                                                   int gridSize) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr,"\t\tEntering KernelLauncher::IntegrateLikelihoodsPartition\n");
#endif

    Dim3Int bgLikelihoodPartitionGrid = Dim3Int(gridSize);

    int parameterCountV = 5;
    int totalParameterCount = 8;
    gpu->LaunchKernel(fIntegrateLikelihoodsPartition,
                      bgLikelihoodBlock, bgLikelihoodPartitionGrid,
                      parameterCountV, totalParameterCount,
                      dResult, dRootPartials, dWeights, dFrequencies, dPtrOffsets,
                      categoryCount, patternCount, kPartialsStride);

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::IntegrateLikelihoodsPartition\n");
#endif

}


void KernelLauncher::IntegrateLikelihoodsSecondDeriv(GPUPtr dResult,
                                          GPUPtr dFirstDerivResult,
                                          GPUPtr dSecondDerivResult,
                                          GPUPtr dRootPartials,
                                          GPUPtr dRootFirstDeriv,
                                          GPUPtr dRootSecondDeriv,
                                          GPUPtr dWeights,
                                          GPUPtr dFrequencies,
                                          unsigned int patternCount,
                                          unsigned int categoryCount) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr,"\t\tEntering KernelLauncher::IntegrateLikelihoodsSecondDeriv\n");
#endif

    int parameterCountV = 8;
    int totalParameterCount = 10;
    gpu->LaunchKernel(fIntegrateLikelihoodsSecondDeriv,
                               bgLikelihoodBlock, bgLikelihoodGrid,
                               parameterCountV, totalParameterCount,
                               dResult, dFirstDerivResult, dSecondDerivResult,
                               dRootPartials, dRootFirstDeriv, dRootSecondDeriv,
                               dWeights, dFrequencies,
                               categoryCount, patternCount);

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::IntegrateLikelihoodsSecondDeriv\n");
#endif

}


void KernelLauncher::IntegrateLikelihoodsMulti(GPUPtr dResult,
											   GPUPtr dRootPartials,
											   GPUPtr dWeights,
											   GPUPtr dFrequencies,
											   unsigned int patternCount,
											   unsigned int categoryCount,
											   unsigned int takeLog) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr,"\t\tEntering KernelLauncher::IntegrateLikelihoodsNoLog\n");
#endif

    int parameterCountV = 4;
    int totalParameterCount = 7;
    gpu->LaunchKernel(fIntegrateLikelihoodsMulti,
                               bgLikelihoodBlock, bgLikelihoodGrid,
                               parameterCountV, totalParameterCount,
                               dResult, dRootPartials, dWeights, dFrequencies,
                               categoryCount, patternCount, takeLog);

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::IntegrateLikelihoodsNoLog\n");
#endif

}

void KernelLauncher::IntegrateLikelihoodsFixedScaleMulti(GPUPtr dResult,
														 GPUPtr dRootPartials,
														 GPUPtr dWeights,
														 GPUPtr dFrequencies,
                                                         GPUPtr dScalingFactors,
														 GPUPtr dPtrQueue,
														 GPUPtr dMaxScalingFactors,
														 GPUPtr dIndexMaxScalingFactors,
														 unsigned int patternCount,
														 unsigned int categoryCount,
														 unsigned int subsetCount,
														 unsigned int subsetIndex) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::IntegrateLikelihoodsFixedScaleMulti\n");
#endif

    gpu->LaunchKernel(fIntegrateLikelihoodsFixedScaleMulti,
                               bgLikelihoodBlock, bgLikelihoodGrid,
                               8, 12,
                               dResult, dRootPartials, dWeights, dFrequencies, dScalingFactors, dPtrQueue,
							   dMaxScalingFactors, dIndexMaxScalingFactors,
                               categoryCount, patternCount, subsetCount, subsetIndex);
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::IntegrateLikelihoodsFixedScaleMulti\n");
#endif
}

void KernelLauncher::SumSites1(GPUPtr dArray1,
                              GPUPtr dSum1,
                              GPUPtr dPatternWeights,
                              unsigned int patternCount) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::SumSites1\n");
#endif

    int parameterCountV = 3;
    int totalParameterCount = 4;
    gpu->LaunchKernel(fSumSites1,
                      bgSumSitesBlock, bgSumSitesGrid,
                      parameterCountV, totalParameterCount,
                      dArray1, dSum1, dPatternWeights,
                      patternCount);

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::SumSites1\n");
#endif

}

void KernelLauncher::SumSites1Partition(GPUPtr dArray1,
                                        GPUPtr dSum1,
                                        GPUPtr dPatternWeights,
                                        int startPattern,
                                        int endPattern,
                                        int blockCount) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::SumSites1Partition\n");
#endif

    Dim3Int bgSumSitesPartitionGrid = Dim3Int(blockCount);

    int parameterCountV = 3;
    int totalParameterCount = 5;
    gpu->LaunchKernel(fSumSites1Partition,
                      bgSumSitesBlock, bgSumSitesPartitionGrid,
                      parameterCountV, totalParameterCount,
                      dArray1, dSum1, dPatternWeights,
                      startPattern, endPattern);

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::SumSites1Partition\n");
#endif

}

void KernelLauncher::SumSites2(GPUPtr dArray1,
                              GPUPtr dSum1,
                              GPUPtr dArray2,
                              GPUPtr dSum2,
                              GPUPtr dPatternWeights,
                              unsigned int patternCount) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::SumSites2\n");
#endif

    int parameterCountV = 5;
    int totalParameterCount = 6;
    gpu->LaunchKernel(fSumSites2,
                      bgSumSitesBlock, bgSumSitesGrid,
                      parameterCountV, totalParameterCount,
                      dArray1, dSum1, dArray2, dSum2, dPatternWeights,
                      patternCount);

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::SumSites2\n");
#endif

}

void KernelLauncher::SumSites3(GPUPtr dArray1,
                              GPUPtr dSum1,
                              GPUPtr dArray2,
                              GPUPtr dSum2,
                              GPUPtr dArray3,
                              GPUPtr dSum3,
                              GPUPtr dPatternWeights,
                              unsigned int patternCount) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::SumSites3\n");
#endif

    int parameterCountV = 7;
    int totalParameterCount = 8;
    gpu->LaunchKernel(fSumSites3,
                      bgSumSitesBlock, bgSumSitesGrid,
                      parameterCountV, totalParameterCount,
                      dArray1, dSum1, dArray2, dSum2, dArray3, dSum3, dPatternWeights,
                      patternCount);

#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::SumSites3\n");
#endif

}


void KernelLauncher::InnerBastaPartialsCoalescent(GPUPtr partials,
                              GPUPtr matrices,
                              GPUPtr operations,
                              const GPUPtr sizes,
                              GPUPtr coalescent,
                              unsigned int start,
                              unsigned int numOps,
                              unsigned int patternCount,
                              unsigned int sizesStride) {
#ifdef BEAGLE_DEBUG_FLOW
        fprintf(stderr, "\t\tEntering KernelLauncher::InnerBastaPartialsCoalescent\n");
#endif
    int peelingGrid = patternCount / kSumAcrossBlockSize + 1;
    bgBastaPeelingGrid = Dim3Int(peelingGrid, 1);

        int parameterCountV = 5;
        int totalParameterCount = 9;
        gpu->LaunchKernel(fInnerBastaPartialsCoalescent,
                          bgBastaPeelingBlock, bgBastaPeelingGrid,
                          parameterCountV, totalParameterCount,
                          partials, matrices, operations, sizes, coalescent,
                          start, numOps, patternCount, sizesStride);

#ifdef BEAGLE_DEBUG_FLOW
        fprintf(stderr, "\t\tLeaving  KernelLauncher::InnerBastaPartialsCoalescent\n");
#endif

    }

// void KernelLauncher::InnerBastaPartialsCoalescent(GPUPtr partials1,
//                           GPUPtr partials2,
//                           GPUPtr partials3,
//                           GPUPtr matrices1,
//                           GPUPtr matrices2,
//                           GPUPtr accumulation1,
//                           GPUPtr accumulation2,
//                           const GPUPtr sizes,
//                           GPUPtr coalescent,
//                           unsigned int intervalNUmber,
//                           unsigned int patternCount,
//                           unsigned int child2Index) {
// #ifdef BEAGLE_DEBUG_FLOW
//         fprintf(stderr, "\t\tEntering KernelLauncher::InnerBastaPartialsCoalescent\n");
// #endif
//
//         int parameterCountV = 9;
//         int totalParameterCount = 12;
//         gpu->LaunchKernel(fInnerBastaPartialsCoalescent,
//                           bgBastaPeelingBlock, bgBastaPeelingGrid,
//                           parameterCountV, totalParameterCount,
//                           partials1, partials2, partials3, matrices1, matrices2, accumulation1, accumulation2, sizes, coalescent,
//                           intervalNUmber, patternCount, child2Index);
//
// #ifdef BEAGLE_DEBUG_FLOW
//         fprintf(stderr, "\t\tLeaving  KernelLauncher::InnerBastaPartialsCoalescent\n");
// #endif
//
// }

    void KernelLauncher::reduceWithinIntervalMerged(GPUPtr operations,
                                                    GPUPtr partials,
                                                    GPUPtr dBastaMemory,
                                                    unsigned int numOps,
                                                    unsigned int start,
                                                    unsigned int end,
                                                    unsigned int numBlocks,
                                                    unsigned int kCoalescentBufferLength) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::ReduceWithinInterval\n");
#endif
    int parameterCountV = 3;
    int totalParameterCount = 8;
    bgBastaReductionGrid = Dim3Int(numBlocks, 1);
    gpu->LaunchKernel(fReduceWithinIntervalMerged,
                      bgBastaReductionBlock, bgBastaReductionGrid,
                      parameterCountV, totalParameterCount,
                      operations, partials, dBastaMemory, numOps, start, end, numBlocks, kCoalescentBufferLength);
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::ReduceWithinInterval\n");
#endif

}


void KernelLauncher::reduceWithinIntervalMergedSlab(GPUPtr reduceOps,
                                                    GPUPtr partials,
                                                    GPUPtr dBastaMemory,
                                                    unsigned int start,
                                                    unsigned int end,
                                                    unsigned int numBlocks,
                                                    unsigned int kCoalescentBufferLength) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::reduceWithinIntervalMergedSlab\n");
#endif
    int parameterCountV = 3;
    int totalParameterCount = 7;
    bgBastaReductionGrid = Dim3Int(numBlocks, 1);
    gpu->LaunchKernel(fReduceWithinIntervalMergedSlab,
                      bgBastaReductionBlock, bgBastaReductionGrid,
                      parameterCountV, totalParameterCount,
                      reduceOps, partials, dBastaMemory, start, end, numBlocks, kCoalescentBufferLength);
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::reduceWithinIntervalMergedSlab\n");
#endif
}

void KernelLauncher::reduceAcrossIntervals(GPUPtr dBastaMemory,
                              GPUPtr distance,
                              GPUPtr dLogL,
                              const GPUPtr sizes,
                              GPUPtr coalescent,
                              unsigned int intervalNumber,
                              unsigned int kCoalescentBufferLength) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::ReduceAcrossinInterval\n");
#endif
    int parameterCountV = 5;
    int totalParameterCount = 7;
    int reductionGrid = intervalNumber / kSumAcrossBlockSize + 1;
    bgBastaSumGrid = Dim3Int(reductionGrid);
    gpu->LaunchKernel(fReduceAcrossInterval,
                      bgBastaSumBlock, bgBastaSumGrid,
                      parameterCountV, totalParameterCount,
                      dBastaMemory, distance, dLogL, sizes, coalescent, intervalNumber, kCoalescentBufferLength);
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::ReduceAcrossinInterval\n");
#endif

}

void KernelLauncher::reduceAcrossIntervals_v5(GPUPtr dBastaMemory,
                                              GPUPtr integrals,
                                              GPUPtr dLogL,
                                              GPUPtr coalescent,
                                              unsigned int intervalStartsCount,
                                              unsigned int kCoalescentBufferLength) {
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tEntering KernelLauncher::reduceAcrossIntervals_v5\n");
#endif
    int parameterCountV = 4;
    int totalParameterCount = 6;
    int reductionGrid = intervalStartsCount / kSumAcrossBlockSize + 1;
    bgBastaSumGrid = Dim3Int(reductionGrid);
    gpu->LaunchKernel(fReduceAcrossInterval_v5,
                      bgBastaSumBlock, bgBastaSumGrid,
                      parameterCountV, totalParameterCount,
                      dBastaMemory, integrals, dLogL, coalescent, intervalStartsCount, kCoalescentBufferLength);
#ifdef BEAGLE_DEBUG_FLOW
    fprintf(stderr, "\t\tLeaving  KernelLauncher::reduceAcrossIntervals_v5\n");
#endif
}

void KernelLauncher::ComputeHazardAdjoints(GPUPtr dBastaMemory,
                                            GPUPtr intervalLengths,
                                            GPUPtr intervalNumbers,
                                            GPUPtr sizes,
                                            GPUPtr dHazardAdjoints,
                                            GPUPtr dPopSizeGrad,
                                            unsigned int numIntervals,
                                            unsigned int kCoalescentBufferLength) {
    int intervalsPerBlock = bgHazardAdjointBlock.y;
    int numBlocks = (numIntervals + intervalsPerBlock - 1) / intervalsPerBlock;
    Dim3Int grid(numBlocks, 1);
    int parameterCountV = 6;
    int totalParameterCount = 8;
    gpu->LaunchKernel(fComputeHazardAdjoints,
                      bgHazardAdjointBlock, grid,
                      parameterCountV, totalParameterCount,
                      dBastaMemory, intervalLengths, intervalNumbers, sizes,
                      dHazardAdjoints, dPopSizeGrad,
                      numIntervals, kCoalescentBufferLength);
}

void KernelLauncher::AdjointBastaPartials(GPUPtr partials, GPUPtr partialAdj,
                                           GPUPtr matrices,
                                           GPUPtr scratchYBar, GPUPtr scratchX,
                                           GPUPtr coalRightYBar, GPUPtr coalRightX,
                                           GPUPtr operations, GPUPtr sizes,
                                           GPUPtr coalescent,
                                           GPUPtr dHazardAdjoints, GPUPtr dPopSizeGrad,
                                           unsigned int interval, unsigned int start,
                                           unsigned int totalPatterns,
                                           unsigned int matTransIndex,
                                           unsigned int stateCount, int coalOp) {
    int peelingGrid = totalPatterns / kSumAcrossBlockSize + 1;
    Dim3Int grid(peelingGrid, 1);


    int parameterCountV = 12;
    int totalParameterCount = 18;
    gpu->LaunchKernel(fAdjointBastaPartials,
                      bgAdjointBastaPeelingBlock, grid,
                      parameterCountV, totalParameterCount,
                      partials, partialAdj, matrices, scratchYBar, scratchX,
                      coalRightYBar, coalRightX,
                      operations, sizes, coalescent, dHazardAdjoints, dPopSizeGrad,
                      interval, start, totalPatterns, matTransIndex, stateCount, coalOp);
}

void KernelLauncher::AccumulateMatrixAdjoints(GPUPtr scratchYBar, GPUPtr scratchX,
                                              GPUPtr coalRightYBar, GPUPtr coalRightX,
                                              GPUPtr intervalStarts,
                                              GPUPtr matTransIndices,
                                              GPUPtr coalOps,
                                              GPUPtr matrixAdj,
                                              unsigned int intervalCount) {
    int tilesPerRow = (kPaddedStateCount + 16 - 1) / 16;
    int tilesPerCol = tilesPerRow;
    Dim3Int grid(intervalCount, tilesPerRow * tilesPerCol);

    int parameterCountV = 8;
    int totalParameterCount = 9;
    gpu->LaunchKernel(fAccumulateMatrixAdjoints,
                      bgEigenTileBlock, grid,
                      parameterCountV, totalParameterCount,
                      scratchYBar, scratchX,
                      coalRightYBar, coalRightX,
                      intervalStarts, matTransIndices, coalOps,
                      matrixAdj,
                      intervalCount);
}

void KernelLauncher::AccumulateMatrixAdjointsSlabEigen(
        GPUPtr scratchYBar, GPUPtr partialsTilde,
        GPUPtr opInBufOff,
        GPUPtr intervalOpStart, GPUPtr intervalOpList,
        GPUPtr matrixAdj, unsigned int intervalCount) {
    if (intervalCount == 0) return;
    int tilesPerRow = (kPaddedStateCount + 16 - 1) / 16;
    int tilesPerCol = tilesPerRow;
    Dim3Int grid(intervalCount, tilesPerRow * tilesPerCol);


    int parameterCountV = 6;
    int totalParameterCount = 7;
    gpu->LaunchKernel(fAccumulateMatrixAdjointsSlabEigen,
                      bgEigenTileBlock, grid,
                      parameterCountV, totalParameterCount,
                      scratchYBar, partialsTilde,
                      opInBufOff,
                      intervalOpStart, intervalOpList,
                      matrixAdj,
                      intervalCount);
}

#ifdef CUDA
void KernelLauncher::MtbdPartialsGradSeeds(GPUPtr density, GPUPtr adjoint, GPUPtr forward, GPUPtr inverse,
                                           GPUPtr trees, GPUPtr priors, GPUPtr priorOffsets, GPUPtr branches, GPUPtr weights,
                                           GPUPtr entries, GPUPtr blockLast, GPUPtr scratchYBar, GPUPtr scratchX,
                                           unsigned int start, unsigned int count, unsigned int stateCount,
                                           unsigned int derivatives, unsigned int levelStride) {
    Dim3Int block(kPaddedStateCount, 1);
    Dim3Int grid(count, 1);
    int parameterCountV = 13;
    int totalParameterCount = 17;
    gpu->LaunchKernel(fMtbdPartialsGradSeeds,
                      block, grid,
                      parameterCountV, totalParameterCount,
                      density, adjoint, forward, inverse, trees, priors, priorOffsets, branches, weights, entries,
                      blockLast, scratchYBar, scratchX,
                      start, stateCount, derivatives, levelStride);
}

void KernelLauncher::MtbdAdjointRows(GPUPtr adjoint, GPUPtr partials, GPUPtr rows, unsigned int rowCount,
                                     unsigned int stateCount) {
    Dim3Int block(kPaddedStateCount, 1);
    Dim3Int grid(rowCount, 1);
    int parameterCountV = 3;
    int totalParameterCount = 4;
    gpu->LaunchKernel(fMtbdAdjointRows,
                      block, grid,
                      parameterCountV, totalParameterCount,
                      adjoint, partials, rows, stateCount);
}

static inline unsigned int mtbdTileCells(unsigned int T) {
    const unsigned int cells = 256 / (T * T);
    return cells > 16 ? 16 : (cells > 0 ? cells : 1);
}

void KernelLauncher::SetupMtbdBlocks(int stateCount) {
    const int d = stateCount;
    const int tiles = (d + 31) / 32;
    const int T = (d + tiles - 1) / tiles;
    const int nodeTiles = 2 * ((d + 31) / 32);
    const int nodeT = T > 28 ? (d + nodeTiles - 1) / nodeTiles : T;
    kMtbdTileEdge = T;
    kMtbdNodesGradTileEdge = nodeT;
    bgMtbdTileBlock = Dim3Int(T, T, mtbdTileCells(T));
    bgMtbdNodesGradBlock = Dim3Int(nodeT, nodeT, mtbdTileCells(nodeT));
}

void KernelLauncher::MtbdCopy(GPUPtr dst, GPUPtr src, unsigned int count) {
    if (count == 0) return;
    Dim3Int block(256, 1);
    Dim3Int grid((count + 255) / 256, 1);
    int parameterCountV = 2;
    int totalParameterCount = 3;
    gpu->LaunchKernel(fMtbdCopy,
                      block, grid,
                      parameterCountV, totalParameterCount,
                      dst, src, count);
}

void KernelLauncher::MtbdCopyList(GPUPtr dst, GPUPtr src, GPUPtr srcOffsets, unsigned int rowCount,
                                  unsigned int rowLength) {
    if (rowCount == 0) return;
    Dim3Int block(kPaddedStateCount, 1);
    Dim3Int grid(rowCount, 1);
    int parameterCountV = 3;
    int totalParameterCount = 4;
    gpu->LaunchKernel(fMtbdCopyList,
                      block, grid,
                      parameterCountV, totalParameterCount,
                      dst, src, srcOffsets, rowLength);
}

void KernelLauncher::MtbdRatesRead(GPUPtr frequencies, GPUPtr migration, GPUPtr crossBirth, GPUPtr saved,
                                   GPUPtr mapped, unsigned int frequencyCount, unsigned int matrixCount,
                                   unsigned int crossCount) {
    Dim3Int block(256, 1);
    Dim3Int grid((frequencyCount + matrixCount + crossCount + 255) / 256, 1);
    int parameterCountV = 5;
    int totalParameterCount = 8;
    gpu->LaunchKernel(fMtbdRatesRead,
                      block, grid,
                      parameterCountV, totalParameterCount,
                      frequencies, migration, crossBirth, saved, mapped, frequencyCount, matrixCount, crossCount);
}

void KernelLauncher::MtbdRatesSame(GPUPtr frequencies, GPUPtr migration, GPUPtr crossBirth, GPUPtr saved, GPUPtr flag,
                                   unsigned int frequencyCount, unsigned int matrixCount, unsigned int crossCount,
                                   unsigned int d, unsigned int matrixStride) {
    Dim3Int block(256, 1);
    Dim3Int grid((frequencyCount + matrixCount + crossCount + 255) / 256, 1);
    int parameterCountV = 5;
    int totalParameterCount = 10;
    gpu->LaunchKernel(fMtbdRatesSame,
                      block, grid,
                      parameterCountV, totalParameterCount,
                      frequencies, migration, crossBirth, saved, flag, frequencyCount, matrixCount, crossCount, d,
                      matrixStride);
}

void KernelLauncher::MtbdForwardSteps(GPUPtr partials, GPUPtr density, GPUPtr top, GPUPtr scale, GPUPtr branchX,
                                      GPUPtr tableF, GPUPtr tableG, GPUPtr opInts, GPUPtr opReals, GPUPtr opCoef,
                                      GPUPtr epoch, GPUPtr blockLast, GPUPtr levelOps, GPUPtr chunks, GPUPtr steps,
                                      unsigned int firstChunk, unsigned int d, unsigned int levelStride,
                                      unsigned int derivatives, unsigned int cladogenetic, unsigned int storeX,
                                      unsigned int chunkCount, unsigned int width) {
    if (chunkCount == 0) return;
    Dim3Int block(d, 2 * (derivatives + 1), width);
    Dim3Int grid(chunkCount, 1);
    int parameterCountV = 15;
    int totalParameterCount = 21;
    gpu->LaunchKernel(fMtbdForwardSteps,
                      block, grid,
                      parameterCountV, totalParameterCount,
                      partials, density, top, scale, branchX, tableF, tableG, opInts, opReals, opCoef, epoch,
                      blockLast, levelOps, chunks, steps, firstChunk, d, levelStride, derivatives, cladogenetic,
                      storeX);
}

void KernelLauncher::MtbdLogNorms(GPUPtr scale, GPUPtr logNorm, GPUPtr scaleBuffers, GPUPtr opInts, GPUPtr levelOps,
                                  unsigned int count) {
    if (count == 0) return;
    Dim3Int block(256, 1);
    Dim3Int grid((count + 255) / 256, 1);
    int parameterCountV = 5;
    int totalParameterCount = 6;
    gpu->LaunchKernel(fMtbdLogNorms,
                      block, grid,
                      parameterCountV, totalParameterCount,
                      scale, logNorm, scaleBuffers, opInts, levelOps, count);
}

void KernelLauncher::MtbdStems(GPUPtr density, GPUPtr tableF, GPUPtr tableG, GPUPtr branches, GPUPtr weights,
                               GPUPtr blockLast, GPUPtr top, GPUPtr partials, GPUPtr stemOffsets,
                               unsigned int stemCount, unsigned int d, unsigned int derivatives,
                               unsigned int levelStride) {
    if (stemCount == 0) return;
    Dim3Int block(kPaddedStateCount, 1);
    Dim3Int grid(stemCount, 1);
    int parameterCountV = 9;
    int totalParameterCount = 13;
    gpu->LaunchKernel(fMtbdStems,
                      block, grid,
                      parameterCountV, totalParameterCount,
                      density, tableF, tableG, branches, weights, blockLast, top, partials, stemOffsets, stemCount, d,
                      derivatives, levelStride);
}

void KernelLauncher::MtbdReverseSteps(GPUPtr density, GPUPtr scales, GPUPtr tops, GPUPtr adjoint, GPUPtr branchX,
                                      GPUPtr tableF, GPUPtr tableG, GPUPtr opInts, GPUPtr opReals, GPUPtr opValues,
                                      GPUPtr epoch, GPUPtr blockLast, GPUPtr levelOps, GPUPtr chunks, GPUPtr steps,
                                      GPUPtr opEntries, GPUPtr entries, GPUPtr terms, GPUPtr sources,
                                      GPUPtr scratchYBar, GPUPtr scratchX, unsigned int firstChunk, unsigned int d,
                                      unsigned int levelStride, unsigned int derivatives, unsigned int cladogenetic,
                                      unsigned int chunkCount, unsigned int width) {
    if (chunkCount == 0) return;
    const unsigned int slotThreads = 2 * (derivatives + 1) * d;
    Dim3Int block(d > 8 && d < 16 ? (slotThreads + 15) / 16 * 16 : slotThreads, 1, width);
    Dim3Int grid(chunkCount, 1);
    int parameterCountV = 21;
    int totalParameterCount = 26;
    gpu->LaunchKernel(fMtbdReverseSteps,
                      block, grid,
                      parameterCountV, totalParameterCount,
                      density, scales, tops, adjoint, branchX, tableF, tableG, opInts, opReals, opValues, epoch,
                      blockLast, levelOps, chunks, steps, opEntries, entries, terms, sources, scratchYBar, scratchX,
                      firstChunk, d, levelStride, derivatives, cladogenetic);
}

void KernelLauncher::MtbdTreeGradients(GPUPtr segments, GPUPtr segmentOps, GPUPtr terms, GPUPtr gradients,
                                       unsigned int segmentCount, unsigned int d, unsigned int cladogenetic) {
    if (segmentCount == 0) return;
    Dim3Int block(128, 1);
    Dim3Int grid(segmentCount, ((cladogenetic ? d * (d + 1) : d) + 127) / 128);
    int parameterCountV = 4;
    int totalParameterCount = 6;
    gpu->LaunchKernel(fMtbdTreeGradients,
                      block, grid,
                      parameterCountV, totalParameterCount,
                      segments, segmentOps, terms, gradients, d, cladogenetic);
}

void KernelLauncher::MtbdForwardTips(GPUPtr partials, GPUPtr density, GPUPtr scale, GPUPtr opInts, GPUPtr opCoef,
                                     GPUPtr levelOps, unsigned int count, unsigned int d) {
    if (count == 0) return;
    Dim3Int block(256, 1);
    Dim3Int grid((count + 255) / 256, 1);
    int parameterCountV = 6;
    int totalParameterCount = 8;
    gpu->LaunchKernel(fMtbdForwardTips,
                      block, grid,
                      parameterCountV, totalParameterCount,
                      partials, density, scale, opInts, opCoef, levelOps, count, d);
}

void KernelLauncher::MtbdReverseTips(GPUPtr density, GPUPtr scales, GPUPtr adjoint, GPUPtr opInts, GPUPtr opValues,
                                     GPUPtr epoch, GPUPtr levelOps, GPUPtr terms, GPUPtr sources, unsigned int count,
                                     unsigned int d, unsigned int cladogenetic) {
    if (count == 0) return;
    Dim3Int block(256, 1);
    Dim3Int grid((count + 255) / 256, 1);
    int parameterCountV = 9;
    int totalParameterCount = 12;
    gpu->LaunchKernel(fMtbdReverseTips,
                      block, grid,
                      parameterCountV, totalParameterCount,
                      density, scales, adjoint, opInts, opValues, epoch, levelOps, terms, sources, count, d, cladogenetic);
}

void KernelLauncher::MtbdTableUpload(GPUPtr src, GPUPtr rates, GPUPtr eGrid, GPUPtr pieces, GPUPtr ages, GPUPtr blockH,
                                     GPUPtr nodeInfo, GPUPtr blocks, GPUPtr cellBlock, GPUPtr blockLast,
                                     const unsigned int* ends) {
    Dim3Int block(256, 1);
    Dim3Int grid((ends[8] + 255) / 256, 1);
    int parameterCountV = 10;
    int totalParameterCount = 19;
    gpu->LaunchKernel(fMtbdTableUpload,
                      block, grid,
                      parameterCountV, totalParameterCount,
                      src, rates, eGrid, pieces, ages, blockH, nodeInfo, blocks, cellBlock, blockLast,
                      ends[0], ends[1], ends[2], ends[3], ends[4], ends[5], ends[6], ends[7], ends[8]);
}

void KernelLauncher::MtbdTableReads(GPUPtr eGrid, GPUPtr pieces, GPUPtr ages, GPUPtr readRows, GPUPtr readWeights,
                                    GPUPtr nodeE, GPUPtr gaussE, unsigned int nodeCount, unsigned int gaussCount,
                                    unsigned int gridSize, unsigned int pieceCount, unsigned int d) {
    Dim3Int block(256, 1);
    Dim3Int grid(((nodeCount + gaussCount) * d + 255) / 256, 1);
    int parameterCountV = 7;
    int totalParameterCount = 12;
    gpu->LaunchKernel(fMtbdTableReads,
                      block, grid,
                      parameterCountV, totalParameterCount,
                      eGrid, pieces, ages, readRows, readWeights, nodeE, gaussE, nodeCount, gaussCount, gridSize,
                      pieceCount, d);
}

void KernelLauncher::MtbdCellExponents(GPUPtr epoch, GPUPtr nodeInfo, GPUPtr cellBlock, GPUPtr blockH, GPUPtr nodeE,
                                       GPUPtr nodeSlope, GPUPtr gaussE, GPUPtr nodeA, GPUPtr nodeASlope,
                                       GPUPtr gaussA, GPUPtr omega, GPUPtr work, unsigned int nodeCount,
                                       unsigned int cellCount, unsigned int d, unsigned int points,
                                       unsigned int derivatives, unsigned int cladogenetic) {
    const unsigned int Z = bgMtbdTileBlock.z;
    Dim3Int grid((nodeCount + Z - 1) / Z, 1);
    int parameterCountV = 12;
    int totalParameterCount = 19;
    gpu->LaunchKernel(fMtbdCellExponents,
                      bgMtbdTileBlock, grid,
                      parameterCountV, totalParameterCount,
                      epoch, nodeInfo, cellBlock, blockH, nodeE, nodeSlope, gaussE, nodeA, nodeASlope, gaussA, omega,
                      work, nodeCount, cellCount, d, points, derivatives, cladogenetic, kMtbdTileEdge);
}

void KernelLauncher::MtbdCellExponentials(GPUPtr omega, GPUPtr powers, GPUPtr m, GPUPtr mInverse, GPUPtr work,
                                          GPUPtr cellBlock, unsigned int cellCount, unsigned int d,
                                          unsigned int squarings) {
    if (cellCount == 0) return;
    const unsigned int Z = bgMtbdTileBlock.z;
    Dim3Int grid((cellCount + Z - 1) / Z, 1);
    int parameterCountV = 6;
    int totalParameterCount = 10;
    gpu->LaunchKernel(fMtbdCellExponentials,
                      bgMtbdTileBlock, grid,
                      parameterCountV, totalParameterCount,
                      omega, powers, m, mInverse, work, cellBlock, cellCount, d, squarings, kMtbdTileEdge);
}

void KernelLauncher::MtbdTableChains(GPUPtr m, GPUPtr mInverse, GPUPtr f, GPUPtr g, GPUPtr blocks,
                                     unsigned int blockCount, unsigned int d) {
    if (blockCount == 0) return;
    Dim3Int block(kMtbdTileEdge, kMtbdTileEdge, 1);
    Dim3Int grid(blockCount, 1);
    int parameterCountV = 5;
    int totalParameterCount = 7;
    gpu->LaunchKernel(fMtbdTableChains,
                      block, grid,
                      parameterCountV, totalParameterCount,
                      m, mInverse, f, g, blocks, d, kMtbdTileEdge);
}

void KernelLauncher::MtbdTableLevels(GPUPtr nodeA, GPUPtr nodeASlope, GPUPtr f, GPUPtr g, GPUPtr work, GPUPtr nodeInfo,
                                     GPUPtr blockH, unsigned int nodeCount, unsigned int d, unsigned int levelStride,
                                     unsigned int derivatives, unsigned int slopeDiagonal) {
    if (nodeCount == 0) return;
    const unsigned int Z = bgMtbdTileBlock.z;
    Dim3Int grid((nodeCount + Z - 1) / Z, 1);
    int parameterCountV = 7;
    int totalParameterCount = 13;
    gpu->LaunchKernel(fMtbdTableLevels,
                      bgMtbdTileBlock, grid,
                      parameterCountV, totalParameterCount,
                      nodeA, nodeASlope, f, g, work, nodeInfo, blockH, nodeCount, d, levelStride, derivatives,
                      slopeDiagonal, kMtbdTileEdge);
}

void KernelLauncher::MtbdGatheredLevels(GPUPtr gathered, GPUPtr slotList, GPUPtr forwardBar, GPUPtr inverseBar,
                                        unsigned int nodeCount, unsigned int levels, unsigned int d,
                                        unsigned int levelStride, unsigned int slotCount) {
    if (slotCount == 0) return;
    Dim3Int block(kPaddedStateCount, 1);
    Dim3Int grid(slotCount, 1);
    int parameterCountV = 4;
    int totalParameterCount = 8;
    gpu->LaunchKernel(fMtbdGatheredLevels,
                      block, grid,
                      parameterCountV, totalParameterCount,
                      gathered, slotList, forwardBar, inverseBar, nodeCount, levels, d, levelStride);
}

void KernelLauncher::MtbdTableNodesGrad(GPUPtr nodeA, GPUPtr nodeASlope, GPUPtr f, GPUPtr g, GPUPtr fBar, GPUPtr gBar,
                                        GPUPtr aBar, GPUPtr aSlopeBar, GPUPtr nodeInfo, GPUPtr blockH, GPUPtr work,
                                        unsigned int nodeCount, unsigned int d, unsigned int derivatives,
                                        unsigned int slopeDiagonal, unsigned int levelStride) {
    if (nodeCount == 0) return;
    const unsigned int Z = bgMtbdNodesGradBlock.z;
    Dim3Int grid((nodeCount + Z - 1) / Z, 1);
    int parameterCountV = 11;
    int totalParameterCount = 17;
    gpu->LaunchKernel(fMtbdTableNodesGrad,
                      bgMtbdNodesGradBlock, grid,
                      parameterCountV, totalParameterCount,
                      nodeA, nodeASlope, f, g, fBar, gBar, aBar, aSlopeBar, nodeInfo, blockH, work,
                      nodeCount, d, derivatives, slopeDiagonal, levelStride, kMtbdNodesGradTileEdge);
}

void KernelLauncher::MtbdTableChainGrad(GPUPtr m, GPUPtr mInverse, GPUPtr work, GPUPtr blocks, unsigned int d,
                                        unsigned int blockCount) {
    if (blockCount == 0) return;
    Dim3Int block(kMtbdTileEdge, kMtbdTileEdge, 1);
    Dim3Int grid(blockCount, 1);
    int parameterCountV = 4;
    int totalParameterCount = 6;
    gpu->LaunchKernel(fMtbdTableChainGrad,
                      block, grid,
                      parameterCountV, totalParameterCount,
                      m, mInverse, work, blocks, d, kMtbdTileEdge);
}

void KernelLauncher::MtbdTableCellsGrad(GPUPtr f, GPUPtr g, GPUPtr work, GPUPtr cellBlock, GPUPtr mBar,
                                        GPUPtr mInverseBar, unsigned int cellCount, unsigned int d) {
    if (cellCount == 0) return;
    const unsigned int Z = bgMtbdTileBlock.z;
    Dim3Int grid((cellCount + Z - 1) / Z, 1);
    int parameterCountV = 6;
    int totalParameterCount = 9;
    gpu->LaunchKernel(fMtbdTableCellsGrad,
                      bgMtbdTileBlock, grid,
                      parameterCountV, totalParameterCount,
                      f, g, work, cellBlock, mBar, mInverseBar, cellCount, d, kMtbdTileEdge);
}

void KernelLauncher::MtbdCellExponentialsGrad(GPUPtr omega, GPUPtr powers, GPUPtr mBar, GPUPtr mInverseBar,
                                              GPUPtr omegaBar, GPUPtr work, GPUPtr cellBlock, unsigned int cellCount,
                                              unsigned int d, unsigned int squarings) {
    if (cellCount == 0) return;
    const unsigned int Z = bgMtbdTileBlock.z;
    Dim3Int grid((cellCount + Z - 1) / Z, 1);
    int parameterCountV = 7;
    int totalParameterCount = 11;
    gpu->LaunchKernel(fMtbdCellExponentialsGrad,
                      bgMtbdTileBlock, grid,
                      parameterCountV, totalParameterCount,
                      omega, powers, mBar, mInverseBar, omegaBar, work, cellBlock, cellCount, d, squarings, kMtbdTileEdge);
}

void KernelLauncher::MtbdMagnusGrad(GPUPtr gaussA, GPUPtr omegaBar, GPUPtr gaussBar, GPUPtr blockH, GPUPtr cellBlock,
                                    GPUPtr work, unsigned int cellCount, unsigned int d, unsigned int points) {
    if (cellCount == 0) return;
    const unsigned int Z = bgMtbdTileBlock.z;
    Dim3Int grid((cellCount + Z - 1) / Z, 1);
    int parameterCountV = 6;
    int totalParameterCount = 10;
    gpu->LaunchKernel(fMtbdMagnusGrad,
                      bgMtbdTileBlock, grid,
                      parameterCountV, totalParameterCount,
                      gaussA, omegaBar, gaussBar, blockH, cellBlock, work, cellCount, d, points, kMtbdTileEdge);
}

void KernelLauncher::MtbdSinkCalls(GPUPtr epoch, GPUPtr sinkInfo, GPUPtr aBar, GPUPtr aSlopeBar, GPUPtr gaussBar,
                                   GPUPtr nodeE, GPUPtr nodeSlope, GPUPtr gaussE, GPUPtr terms, GPUPtr cotangent,
                                   GPUPtr source, GPUPtr pointSources, GPUPtr slopeSources, unsigned int clear,
                                   unsigned int nodeCount, unsigned int d, unsigned int derivatives,
                                   unsigned int cladogenetic, unsigned int groupCount) {
    if (groupCount == 0) return;
    Dim3Int block(d, 256 / d > 0 ? 256 / d : 1);
    Dim3Int grid(groupCount, 1);
    int parameterCountV = 13;
    int totalParameterCount = 18;
    gpu->LaunchKernel(fMtbdSinkCalls,
                      block, grid,
                      parameterCountV, totalParameterCount,
                      epoch, sinkInfo, aBar, aSlopeBar, gaussBar, nodeE, nodeSlope, gaussE, terms, cotangent, source,
                      pointSources, slopeSources, clear, nodeCount, d, derivatives, cladogenetic);
}

void KernelLauncher::MtbdSinkDeposit(GPUPtr source, GPUPtr readRows, GPUPtr readWeights, GPUPtr sinkChunks,
                                     GPUPtr pointSources, GPUPtr slopeSources, unsigned int color,
                                     unsigned int chunkCount, unsigned int nodeCount, unsigned int d,
                                     unsigned int slots) {
    const unsigned int chunks = (chunkCount + 1 - color) / 2;
    if (chunks == 0) return;
    Dim3Int block(d, slots);
    Dim3Int grid(chunks, 1);
    int parameterCountV = 6;
    int totalParameterCount = 10;
    gpu->LaunchKernel(fMtbdSinkDeposit,
                      block, grid,
                      parameterCountV, totalParameterCount,
                      source, readRows, readWeights, sinkChunks, pointSources, slopeSources, color, chunkCount,
                      nodeCount, d);
}

void KernelLauncher::MtbdSinkSums(GPUPtr aBar, GPUPtr aSlopeBar, GPUPtr gaussBar, GPUPtr nodeE, GPUPtr nodeSlope,
                                  GPUPtr gaussE, GPUPtr terms, GPUPtr cotangent, GPUPtr sinkChunks, GPUPtr sums,
                                  unsigned int chunkCount, unsigned int threads, unsigned int entries,
                                  unsigned int nodeCount, unsigned int d, unsigned int derivatives,
                                  unsigned int cladogenetic) {
    if (chunkCount == 0) return;
    Dim3Int block(32, 1);
    Dim3Int grid((chunkCount * threads + 31) / 32, 1);
    int parameterCountV = 10;
    int totalParameterCount = 17;
    gpu->LaunchKernel(fMtbdSinkSums,
                      block, grid,
                      parameterCountV, totalParameterCount,
                      aBar, aSlopeBar, gaussBar, nodeE, nodeSlope, gaussE, terms, cotangent, sinkChunks, sums,
                      chunkCount, threads, entries, nodeCount, d, derivatives, cladogenetic);
}

void KernelLauncher::MtbdSinkTotals(GPUPtr sums, GPUPtr epochSums, GPUPtr epochChunks, unsigned int entries,
                                    unsigned int epochs) {
    if (entries == 0 || epochs == 0) return;
    Dim3Int block(32, 1);
    Dim3Int grid((epochs * entries + 31) / 32, 1);
    int parameterCountV = 3;
    int totalParameterCount = 5;
    gpu->LaunchKernel(fMtbdSinkTotals,
                      block, grid,
                      parameterCountV, totalParameterCount,
                      sums, epochSums, epochChunks, entries, epochs);
}

void KernelLauncher::MtbdStepStages(GPUPtr eGrid, GPUPtr epoch, GPUPtr stepInfo, GPUPtr stepH, GPUPtr stepE,
                                    GPUPtr stepShift, unsigned int stepCount, unsigned int d,
                                    unsigned int cladogenetic) {
    if (stepCount == 0) return;
    const unsigned int rowsPerBlock = 256 / d > 0 ? 256 / d : 1;
    Dim3Int block(d, rowsPerBlock);
    Dim3Int grid((3 * stepCount + rowsPerBlock - 1) / rowsPerBlock, 1);
    int parameterCountV = 6;
    int totalParameterCount = 9;
    gpu->LaunchKernel(fMtbdStepStages,
                      block, grid,
                      parameterCountV, totalParameterCount,
                      eGrid, epoch, stepInfo, stepH, stepE, stepShift, stepCount, d, cladogenetic);
}

void KernelLauncher::MtbdCostateFlush(GPUPtr stepInfo, GPUPtr epoch, GPUPtr eGrid, GPUPtr pointSources,
                                      GPUPtr slopeSources, unsigned int nodeCount, unsigned int pointActive,
                                      unsigned int d, unsigned int cladogenetic) {
    if (nodeCount == 0) return;
    const unsigned int rowsPerBlock = 256 / d > 0 ? 256 / d : 1;
    Dim3Int block(d, rowsPerBlock);
    Dim3Int grid((nodeCount + rowsPerBlock - 1) / rowsPerBlock, 1);
    int parameterCountV = 5;
    int totalParameterCount = 9;
    gpu->LaunchKernel(fMtbdCostateFlush,
                      block, grid,
                      parameterCountV, totalParameterCount,
                      stepInfo, epoch, eGrid, pointSources, slopeSources, nodeCount, pointActive, d, cladogenetic);
}

void KernelLauncher::MtbdCostateSegments(GPUPtr stepE, GPUPtr stepShift, GPUPtr stepH, GPUPtr epoch,
                                         GPUPtr pointSources, GPUPtr segments, GPUPtr q, unsigned int segmentCount,
                                         unsigned int d, unsigned int cladogenetic) {
    if (segmentCount == 0) return;
    const unsigned int perBlock = 128 / d > 0 ? 128 / d : 1;
    const unsigned int C = perBlock < d + 1 ? perBlock : d + 1;
    Dim3Int block(d, C);
    Dim3Int grid(segmentCount, (d + C) / C);
    int parameterCountV = 7;
    int totalParameterCount = 9;
    gpu->LaunchKernel(fMtbdCostateSegments,
                      block, grid,
                      parameterCountV, totalParameterCount,
                      stepE, stepShift, stepH, epoch, pointSources, segments, q, d, cladogenetic);
}

void KernelLauncher::MtbdCostateMerge(GPUPtr q, GPUPtr prefix, unsigned int groupSize, unsigned int groupCount,
                                      unsigned int segmentCount, unsigned int d) {
    const unsigned int perBlock = 128 / d > 0 ? 128 / d : 1;
    const unsigned int C = perBlock < d + 1 ? perBlock : d + 1;
    Dim3Int block(d, C);
    Dim3Int grid(groupCount, (d + C) / C);
    int parameterCountV = 2;
    int totalParameterCount = 5;
    gpu->LaunchKernel(fMtbdCostateMerge,
                      block, grid,
                      parameterCountV, totalParameterCount,
                      q, prefix, groupSize, segmentCount, d);
}

void KernelLauncher::MtbdCostateScan(GPUPtr prefix, GPUPtr y, unsigned int groupSize, unsigned int groupCount,
                                     unsigned int d) {
    Dim3Int block(d, 1);
    Dim3Int grid(1, 1);
    int parameterCountV = 2;
    int totalParameterCount = 5;
    gpu->LaunchKernel(fMtbdCostateScan,
                      block, grid,
                      parameterCountV, totalParameterCount,
                      prefix, y, groupSize, groupCount, d);
}

void KernelLauncher::MtbdCostateStages(GPUPtr stepE, GPUPtr stepShift, GPUPtr stepH, GPUPtr epoch, GPUPtr pointSources,
                                       GPUPtr slopeSources, GPUPtr segments, GPUPtr prefix, GPUPtr y, GPUPtr stepY,
                                       unsigned int groupSize, unsigned int slopeActive, unsigned int segmentCount,
                                       unsigned int d, unsigned int cladogenetic) {
    if (segmentCount == 0) return;
    Dim3Int block(d, 1);
    Dim3Int grid(segmentCount, 1);
    int parameterCountV = 10;
    int totalParameterCount = 14;
    gpu->LaunchKernel(fMtbdCostateStages,
                      block, grid,
                      parameterCountV, totalParameterCount,
                      stepE, stepShift, stepH, epoch, pointSources, slopeSources, segments, prefix, y, stepY, groupSize,
                      slopeActive, d, cladogenetic);
}

void KernelLauncher::MtbdCostateRates(GPUPtr stepE, GPUPtr stepY, GPUPtr segments, GPUPtr sums,
                                      unsigned int segmentCount, unsigned int entries, unsigned int d) {
    if (segmentCount == 0) return;
    Dim3Int block(256, 1);
    Dim3Int grid((segmentCount * entries + 255) / 256, 1);
    int parameterCountV = 4;
    int totalParameterCount = 7;
    gpu->LaunchKernel(fMtbdCostateRates,
                      block, grid,
                      parameterCountV, totalParameterCount,
                      stepE, stepY, segments, sums, segmentCount, entries, d);
}

void KernelLauncher::MtbdCostateTotals(GPUPtr sums, GPUPtr segments, GPUPtr totals, unsigned int segmentCount,
                                       unsigned int entries, unsigned int epochs) {
    if (entries == 0) return;
    Dim3Int block(16, 1);
    Dim3Int grid(epochs * entries, 1);
    int parameterCountV = 3;
    int totalParameterCount = 6;
    gpu->LaunchKernel(fMtbdCostateTotals,
                      block, grid,
                      parameterCountV, totalParameterCount,
                      sums, segments, totals, segmentCount, entries, epochs);
}
#endif

void KernelLauncher::TiledBatchGemmABt(GPUPtr A, GPUPtr B, GPUPtr C,
                                       unsigned int matrixCount) {
    int tilesPerRow = (kPaddedStateCount + 16 - 1) / 16;
    int tilesPerCol = tilesPerRow;
    Dim3Int grid(matrixCount * tilesPerRow, tilesPerCol);
    int parameterCountV = 3;
    int totalParameterCount = 4;
    gpu->LaunchKernel(fTiledBatchGemmABt,
                      bgEigenTileBlock, grid,
                      parameterCountV, totalParameterCount,
                      A, B, C,
                      matrixCount);
}

void KernelLauncher::TiledBatchGemmAtB(GPUPtr A, GPUPtr B, GPUPtr C,
                                        unsigned int matrixCount) {
    int tilesPerRow = (kPaddedStateCount + 16 - 1) / 16;
    int tilesPerCol = tilesPerRow;
    Dim3Int grid(matrixCount * tilesPerRow, tilesPerCol);
    int parameterCountV = 3;
    int totalParameterCount = 4;
    gpu->LaunchKernel(fTiledBatchGemmAtB,
                      bgEigenTileBlock, grid,
                      parameterCountV, totalParameterCount,
                      A, B, C,
                      matrixCount);
}

void KernelLauncher::ReduceMatrices(GPUPtr src, GPUPtr dst,
                                     unsigned int matrixCount) {
    int S2 = kPaddedStateCount * kPaddedStateCount;
    int numGridBlocks = (S2 + 256 - 1) / 256;

    int numChunks = 1;
    if (matrixCount > 0) {
        const int targetBlocks = 512;
        int desired = (targetBlocks + numGridBlocks - 1) / numGridBlocks;
        int maxByWork = (int) matrixCount / 8;
        numChunks = (desired < maxByWork) ? desired : maxByWork;
        if (numChunks > (int) matrixCount) numChunks = (int) matrixCount;
        if (numChunks < 1) numChunks = 1;
    }

    if (numChunks > 1) {
        size_t realBytes = (kFlags & BEAGLE_FLAG_PRECISION_DOUBLE)
                           ? sizeof(double) : sizeof(float);
        gpu->MemsetZeroAsync(dst, (size_t) S2 * realBytes);
    }

    Dim3Int grid(numGridBlocks, numChunks);
    int parameterCountV = 2;
    int totalParameterCount = 3;
    gpu->LaunchKernel(fReduceMatrices,
                      bgReduceBlock, grid,
                      parameterCountV, totalParameterCount,
                      src, dst,
                      matrixCount);
}

void KernelLauncher::ApplyComplexLoewnerInPlace(GPUPtr transformed, GPUPtr eigenValues,
                                                 GPUPtr branchLengths, GPUPtr blockStarts,
                                                 GPUPtr blockDims,
                                                 unsigned int matrixCount,
                                                 unsigned int stateCount,
                                                 unsigned int /*numBlocks*/) {

    const unsigned int effectiveBlocks = (unsigned int) kPaddedStateCount;
    unsigned int numPairs = effectiveBlocks * effectiveBlocks;
    unsigned int blockSize = 64;
    unsigned int numMatrixBlocks = (matrixCount + blockSize - 1) / blockSize;
    if (numMatrixBlocks == 0) numMatrixBlocks = 1;
    Dim3Int block((int) blockSize, 1);
    Dim3Int grid((int) numPairs, (int) numMatrixBlocks);
    int parameterCountV = 5;
    int totalParameterCount = 8;
    gpu->LaunchKernel(fApplyComplexLoewnerInPlace,
                      block, grid,
                      parameterCountV, totalParameterCount,
                      transformed, eigenValues, branchLengths, blockStarts, blockDims,
                      matrixCount, stateCount, effectiveBlocks);
}

void KernelLauncher::LoewnerExpPrecompute(GPUPtr eigenValues, GPUPtr branchLengths,
                                          GPUPtr blockStarts, GPUPtr blockDims,
                                          GPUPtr loewnerExp,
                                          unsigned int matrixCount,
                                          unsigned int stateCount,
                                          unsigned int) {
    const unsigned int effectiveBlocks = (unsigned int) kPaddedStateCount;
    unsigned int blockSize = 64;
    unsigned int numMatrixBlocks = (matrixCount + blockSize - 1) / blockSize;
    if (numMatrixBlocks == 0) numMatrixBlocks = 1;
    Dim3Int block((int) blockSize, 1);
    Dim3Int grid((int) effectiveBlocks, (int) numMatrixBlocks);
    int parameterCountV = 5;
    int totalParameterCount = 8;
    gpu->LaunchKernel(fLoewnerExpPrecompute,
                      block, grid,
                      parameterCountV, totalParameterCount,
                      eigenValues, branchLengths, blockStarts, blockDims, loewnerExp,
                      matrixCount, stateCount, effectiveBlocks);
}

void KernelLauncher::ApplyComplexLoewnerInPlacePrecomp(GPUPtr transformed, GPUPtr eigenValues,
                                                       GPUPtr branchLengths, GPUPtr blockStarts,
                                                       GPUPtr blockDims, GPUPtr loewnerExp,
                                                       unsigned int matrixCount,
                                                       unsigned int stateCount,
                                                       unsigned int) {
    const unsigned int effectiveBlocks = (unsigned int) kPaddedStateCount;
    unsigned int numPairs = effectiveBlocks * effectiveBlocks;
    unsigned int blockSize = 64;
    unsigned int numMatrixBlocks = (matrixCount + blockSize - 1) / blockSize;
    if (numMatrixBlocks == 0) numMatrixBlocks = 1;
    Dim3Int block((int) blockSize, 1);
    Dim3Int grid((int) numPairs, (int) numMatrixBlocks);
    int parameterCountV = 6;
    int totalParameterCount = 9;
    gpu->LaunchKernel(fApplyComplexLoewnerInPlacePrecomp,
                      block, grid,
                      parameterCountV, totalParameterCount,
                      transformed, eigenValues, branchLengths, blockStarts, blockDims, loewnerExp,
                      matrixCount, stateCount, effectiveBlocks);
}

void KernelLauncher::TiledSingleGemmAtB(GPUPtr A, GPUPtr B, GPUPtr C) {
    int tilesPerRow = (kPaddedStateCount + 16 - 1) / 16;
    int tilesPerCol = tilesPerRow;
    Dim3Int grid(tilesPerRow, tilesPerCol);
    int parameterCountV = 3;
    int totalParameterCount = 3;
    gpu->LaunchKernel(fTiledSingleGemmAtB,
                      bgEigenTileBlock, grid,
                      parameterCountV, totalParameterCount,
                      A, B, C);
}

void KernelLauncher::TiledSingleGemmABt(GPUPtr A, GPUPtr B, GPUPtr C) {
    int tilesPerRow = (kPaddedStateCount + 16 - 1) / 16;
    int tilesPerCol = tilesPerRow;
    Dim3Int grid(tilesPerRow, tilesPerCol);
    int parameterCountV = 3;
    int totalParameterCount = 3;
    gpu->LaunchKernel(fTiledSingleGemmABt,
                      bgEigenTileBlock, grid,
                      parameterCountV, totalParameterCount,
                      A, B, C);
}



void KernelLauncher::ProjectPartialsToEigenbasis(GPUPtr partials,
                                                  GPUPtr inverseEvec,
                                                  GPUPtr partialsTilde,
                                                  GPUPtr bufferIndices,
                                                  unsigned int bufferCount,
                                                  unsigned int stateCount,
                                                  unsigned int stride) {
    int OPS_PER_BLOCK = gpu->kernelResource->projectOpsPerBlock;
    int numBlocks = ((int)bufferCount + OPS_PER_BLOCK - 1) / OPS_PER_BLOCK;
    Dim3Int grid(numBlocks, 1);
    int parameterCountV = 4;
    int totalParameterCount = 7;
    gpu->LaunchKernel(fProjectPartialsToEigenbasis,
                      bgPartialProjectBlock, grid,
                      parameterCountV, totalParameterCount,
                      partials, inverseEvec, partialsTilde, bufferIndices,
                      bufferCount, stateCount, stride);
}


void KernelLauncher::ProjectHazardsToEigen(GPUPtr partials,
                                            GPUPtr hazardAdjoints,
                                            GPUPtr evecT,
                                            GPUPtr opUOff, GPUPtr opKIn,
                                            GPUPtr opKAcc, GPUPtr opHasAcc,
                                            GPUPtr hazardEigenPerOp,
                                            unsigned int opCount,
                                            unsigned int stateCount) {

    const int OPS_PER_BLOCK = gpu->kernelResource->heigOpsPerBlock;
    int numBlocks = ((int)opCount + OPS_PER_BLOCK - 1) / OPS_PER_BLOCK;
    Dim3Int grid(numBlocks, 1);
    int parameterCountV = 8;
    int totalParameterCount = 10;
    gpu->LaunchKernel(fProjectHazardsToEigen,
                      bgHazardEigenBlock, grid,
                      parameterCountV, totalParameterCount,
                      partials, hazardAdjoints, evecT,
                      opUOff, opKIn, opKAcc, opHasAcc,
                      hazardEigenPerOp,
                      opCount, stateCount);
}


void KernelLauncher::CoalescentSlab(GPUPtr partials, GPUPtr partialAdj,
                                     GPUPtr sizes, GPUPtr coalescent,
                                     GPUPtr popSizeGrad,
                                     GPUPtr coalDestBufs,
                                     GPUPtr coalLeftAccBufs,
                                     GPUPtr coalRightAccBufs,
                                     GPUPtr coalIntervals,
                                     unsigned int coalSlabOffset,
                                     unsigned int coalCount,
                                     unsigned int stateCount,
                                     unsigned int stride) {
    const int EVENTS_PER_BLOCK = gpu->kernelResource->coalEventsPerBlock;
    int numBlocks = ((int)coalCount + EVENTS_PER_BLOCK - 1) / EVENTS_PER_BLOCK;
    if (numBlocks < 1) numBlocks = 1;
    Dim3Int grid(numBlocks, 1);
    int parameterCountV = 9;
    int totalParameterCount = 13;
    gpu->LaunchKernel(fCoalescentSlab,
                      bgCoalescentSlabBlock, grid,
                      parameterCountV, totalParameterCount,
                      partials, partialAdj, sizes, coalescent, popSizeGrad,
                      coalDestBufs, coalLeftAccBufs, coalRightAccBufs,
                      coalIntervals,
                      coalSlabOffset, coalCount, stateCount, stride);
}



void KernelLauncher::AdjointBranchSlabLocal(
        GPUPtr partials, GPUPtr partialAdj, GPUPtr scratchYBar,
        GPUPtr evecT,
        GPUPtr eigenValues, GPUPtr blockStarts, GPUPtr blockDims,
        GPUPtr hazardAdjoints, GPUPtr hazardEigenPerOp,
        GPUPtr slabBlockBranchIdx, GPUPtr slabBlockChunkStart,
        GPUPtr slabBlockChunkLen,  GPUPtr slabBlockChunkIdx,
        GPUPtr branchKb, GPUPtr branchKTop,
        GPUPtr branchTopBuf, GPUPtr branchOpFirst,
        GPUPtr branchTimeStart, GPUPtr branchT,
        GPUPtr slabCarryOut, GPUPtr slabAStash, GPUPtr slabYBottomEigen,
        GPUPtr slabAlpha,
        int useAnchor,
        unsigned int blockBase, unsigned int numBlocks,
        unsigned int numEvBlocks,
        unsigned int stateCount, unsigned int stride) {
    Dim3Int grid(numBlocks, 1);
    int parameterCountV = 23;
    int totalParameterCount = 29;
    gpu->LaunchKernel(fAdjointBranchSlabLocal,
                      bgSlabSegLocalBlock, grid,
                      parameterCountV, totalParameterCount,
                      partials, partialAdj, scratchYBar,
                      evecT,
                      eigenValues, blockStarts, blockDims,
                      hazardAdjoints, hazardEigenPerOp,
                      slabBlockBranchIdx, slabBlockChunkStart,
                      slabBlockChunkLen, slabBlockChunkIdx,
                      branchKb, branchKTop,
                      branchTopBuf, branchOpFirst,
                      branchTimeStart, branchT,
                      slabCarryOut, slabAStash, slabYBottomEigen,
                      slabAlpha,
                      useAnchor,
                      blockBase, numBlocks, numEvBlocks,
                      stateCount, stride);
}


void KernelLauncher::AdjointBranchSlabSpinePerBranch(
        GPUPtr slabCarryOut, GPUPtr slabCarryPrefix,
        GPUPtr slabAlpha, GPUPtr blockStarts, GPUPtr blockDims,
        GPUPtr branchSlabList, GPUPtr branchKb, GPUPtr branchFirstBlock,
        int useAnchor,
        unsigned int branchSlabOffset, unsigned int numBranches,
        unsigned int opsPerBlock, unsigned int stateCount) {
    if (numBranches == 0) return;
    Dim3Int block(kPaddedStateCount, 1);
    Dim3Int grid((int)numBranches, 1);
    int parameterCountV = 8;
    int totalParameterCount = 13;
    gpu->LaunchKernel(fAdjointBranchSlabSpinePerBranch,
                      block, grid,
                      parameterCountV, totalParameterCount,
                      slabCarryOut, slabCarryPrefix,
                      slabAlpha, blockStarts, blockDims,
                      branchSlabList, branchKb, branchFirstBlock,
                      useAnchor,
                      branchSlabOffset, numBranches,
                      opsPerBlock, stateCount);
}



void KernelLauncher::AdjointBranchSlabApply(
        GPUPtr partialAdj, GPUPtr scratchYBar,
        GPUPtr inverseEvecT,
        GPUPtr slabAStash, GPUPtr slabCarryPrefix, GPUPtr slabYBottomEigen,
        GPUPtr slabBlockBranchIdx, GPUPtr slabBlockChunkStart,
        GPUPtr slabBlockChunkLen,  GPUPtr slabBlockChunkIdx,
        GPUPtr branchKb, GPUPtr branchBotBuf, GPUPtr branchOpFirst,
        GPUPtr blockStarts, GPUPtr blockDims,
        unsigned int blockBase, unsigned int numBlocks,
        unsigned int numEvBlocks, unsigned int opsPerBlock,
        unsigned int stateCount, unsigned int stride) {
    Dim3Int grid(numBlocks, 1);
    int parameterCountV = 15;
    int totalParameterCount = 21;
    gpu->LaunchKernel(fAdjointBranchSlabApply,
                      bgSlabSegApplyBlock, grid,
                      parameterCountV, totalParameterCount,
                      partialAdj, scratchYBar,
                      inverseEvecT,
                      slabAStash, slabCarryPrefix, slabYBottomEigen,
                      slabBlockBranchIdx, slabBlockChunkStart,
                      slabBlockChunkLen, slabBlockChunkIdx,
                      branchKb, branchBotBuf, branchOpFirst,
                      blockStarts, blockDims,
                      blockBase, numBlocks,
                      numEvBlocks, opsPerBlock,
                      stateCount, stride);
}


void KernelLauncher::ForwardBranchSlab(
        GPUPtr partials, GPUPtr partialsTilde,
        GPUPtr evecT,
        GPUPtr eigenValues, GPUPtr blockStarts, GPUPtr blockDims,
        GPUPtr slabBlockBranchIdx, GPUPtr slabBlockChunkStart,
        GPUPtr slabBlockChunkLen,  GPUPtr slabBlockChunkIdx,
        GPUPtr branchKb, GPUPtr branchTopBuf, GPUPtr branchBotBuf,
        GPUPtr branchOpFirst, GPUPtr branchTimeStart, GPUPtr branchT,
        GPUPtr opInBufOff,
        unsigned int blockBase, unsigned int numBlocks,
        unsigned int numEvBlocks,
        unsigned int stateCount, unsigned int stride) {
    Dim3Int grid(numBlocks, 1);
    int parameterCountV = 17;
    int totalParameterCount = 22;
    gpu->LaunchKernel(fForwardBranchSlab,
                      bgSlabSegLocalBlock, grid,
                      parameterCountV, totalParameterCount,
                      partials, partialsTilde,
                      evecT, eigenValues, blockStarts, blockDims,
                      slabBlockBranchIdx, slabBlockChunkStart,
                      slabBlockChunkLen,  slabBlockChunkIdx,
                      branchKb, branchTopBuf, branchBotBuf,
                      branchOpFirst, branchTimeStart, branchT,
                      opInBufOff,
                      blockBase, numBlocks, numEvBlocks,
                      stateCount, stride);
}


void KernelLauncher::ForwardCoalescentSlab(
        GPUPtr partials, GPUPtr partialsTilde,
        GPUPtr inverseEvecT,
        GPUPtr sizes, GPUPtr coalescent,
        GPUPtr coalDestBufs, GPUPtr coalLeftAccBufs, GPUPtr coalRightAccBufs,
        GPUPtr coalIntervals,
        unsigned int coalSlabOffset, unsigned int coalCount,
        unsigned int stateCount, unsigned int stride) {
    Dim3Int grid(coalCount, 1);
    Dim3Int fwdCoalBlock(bgCoalescentSlabBlock.x, 1);
    int parameterCountV = 9;
    int totalParameterCount = 13;
    gpu->LaunchKernel(fForwardCoalescentSlab,
                      fwdCoalBlock, grid,
                      parameterCountV, totalParameterCount,
                      partials, partialsTilde,
                      inverseEvecT,
                      sizes, coalescent,
                      coalDestBufs, coalLeftAccBufs, coalRightAccBufs,
                      coalIntervals,
                      coalSlabOffset, coalCount, stateCount, stride);
}


}; // namespace



