/*
 * EigenDecompositionSquare.cpp
 *
 *  Created on: Sep 24, 2009
 *      Author: msuchard
 */
#ifndef _EigenDecompositionSquare_hpp_
#define _EigenDecompositionSquare_hpp_

#include "libhmsbeagle/CPU/EigenDecompositionSquare.h"
#include "libhmsbeagle/beagle.h"

//#if defined (BEAGLE_IMPL_DEBUGGING_OUTPUT) && BEAGLE_IMPL_DEBUGGING_OUTPUT
//const bool DEBUGGING_OUTPUT = true;
//#else
//const bool DEBUGGING_OUTPUT = false;
//#endif

//#define DEBUG_COMPLEX

namespace beagle {
namespace cpu {

BEAGLE_CPU_EIGEN_TEMPLATE
EigenDecompositionSquare<BEAGLE_CPU_EIGEN_GENERIC>::EigenDecompositionSquare(int decompositionCount,
											       int stateCount,
											       int categoryCount,
											       long long flags)
	: EigenDecomposition<BEAGLE_CPU_EIGEN_GENERIC>(decompositionCount,stateCount,categoryCount, flags),
	  gAdjointStale(decompositionCount, false) {

	isComplex = kFlags & BEAGLE_FLAG_EIGEN_COMPLEX;

	if (isComplex)
		kEigenValuesSize = 2 * kStateCount;
	else
		kEigenValuesSize = kStateCount;

    this->gEigenValues = (REALTYPE**) malloc(sizeof(REALTYPE*) * kEigenDecompCount);
    if (gEigenValues == NULL)
        throw std::bad_alloc();

    gEMatrices = (REALTYPE**) malloc(sizeof(REALTYPE*) * kEigenDecompCount);
    if (gEMatrices == NULL)
    	throw std::bad_alloc();

    gIMatrices = (REALTYPE**) malloc(sizeof(REALTYPE*) * kEigenDecompCount);
       if (gIMatrices == NULL)
       	throw std::bad_alloc();

    gRawIMatrices = (REALTYPE**) malloc(sizeof(REALTYPE*) * kEigenDecompCount);
    if (gRawIMatrices == NULL)
        throw std::bad_alloc();

    for (int i = 0; i < kEigenDecompCount; i++) {
    	gEMatrices[i] = (REALTYPE*) malloc(sizeof(REALTYPE) * kStateCount * kStateCount);
    	if (gEMatrices[i] == NULL)
    		throw std::bad_alloc();

    	gIMatrices[i] = (REALTYPE*) malloc(sizeof(REALTYPE) * kStateCount * kStateCount);
    	if (gIMatrices[i] == NULL)
    		throw std::bad_alloc();

    	gRawIMatrices[i] = (REALTYPE*) malloc(sizeof(REALTYPE) * kStateCount * kStateCount);
    	if (gRawIMatrices[i] == NULL)
    		throw std::bad_alloc();

    	gEigenValues[i] = (REALTYPE*) malloc(sizeof(REALTYPE) * kEigenValuesSize);
    	if (gEigenValues[i] == NULL)
    		throw std::bad_alloc();
    }

    matrixTmp = (REALTYPE*) malloc(sizeof(REALTYPE) * kStateCount * kStateCount);
}

BEAGLE_CPU_EIGEN_TEMPLATE
EigenDecompositionSquare<BEAGLE_CPU_EIGEN_GENERIC>::~EigenDecompositionSquare() {

	for(int i=0; i<kEigenDecompCount; i++) {
		free(gEMatrices[i]);
		free(gIMatrices[i]);
		free(gRawIMatrices[i]);
		free(gEigenValues[i]);
	}
	free(gEMatrices);
	free(gIMatrices);
	free(gRawIMatrices);
	free(gEigenValues);
	free(matrixTmp);
}

/**
 * @brief Transposes a square matrix in place
 */
template<typename REALTYPE>
void transposeSquareMatrix(REALTYPE* mat,
                           int size) {
    for (int i = 0; i < size - 1; i++) {
        for (int j = i + 1; j < size; j++) {
            REALTYPE tmp = mat[i * size + j];
            mat[i * size + j] = mat[j * size + i];
            mat[j * size + i] = tmp;
        }
    }
}

BEAGLE_CPU_EIGEN_TEMPLATE
void EigenDecompositionSquare<BEAGLE_CPU_EIGEN_GENERIC>::setEigenDecomposition(int eigenIndex,
										             const double* inEigenVectors,
                                                     const double* inInverseEigenVectors,
                                                     const double* inEigenValues) {

	beagleMemCpy(gEigenValues[eigenIndex],inEigenValues,kEigenValuesSize);
	const int len = kStateCount * kStateCount;
	beagleMemCpy(gEMatrices[eigenIndex],inEigenVectors,len);
	beagleMemCpy(gIMatrices[eigenIndex],inInverseEigenVectors,len);

	beagleMemCpy(gRawIMatrices[eigenIndex],inInverseEigenVectors,len);
    if (kFlags & BEAGLE_FLAG_INVEVEC_TRANSPOSED) // TODO: optimize, might not need to transpose here
        transposeSquareMatrix(gIMatrices[eigenIndex], kStateCount);

    gAdjointStale[eigenIndex] = true; // the adjoint gradient's matrices are built on first use (prepareAdjoint)
}

BEAGLE_CPU_EIGEN_TEMPLATE
void EigenDecompositionSquare<BEAGLE_CPU_EIGEN_GENERIC>::prepareAdjoint(int eigenIndex) {
    if (!gAdjointStale[eigenIndex]) {
        return;
    }
    if (!gAdjointStorage) {
        gAdjointStorage.reset(new EigenDecompositionSpectral<BEAGLE_CPU_EIGEN_GENERIC>(
                kEigenDecompCount, kStateCount, kCategoryCount, standardInverseFlags(kFlags)));
    }
    // gIMatrices is in the standard layout already
    const int size = kStateCount * kStateCount;
    const std::vector<double> vectors(gEMatrices[eigenIndex], gEMatrices[eigenIndex] + size);
    const std::vector<double> inverse(gIMatrices[eigenIndex], gIMatrices[eigenIndex] + size);
    const std::vector<double> values(gEigenValues[eigenIndex], gEigenValues[eigenIndex] + kEigenValuesSize);
    gAdjointStorage->setEigenDecomposition(eigenIndex, vectors.data(), inverse.data(), values.data());
    gAdjointStale[eigenIndex] = false;
}

BEAGLE_CPU_EIGEN_TEMPLATE
int EigenDecompositionSquare<BEAGLE_CPU_EIGEN_GENERIC>::getRawEigenDecomposition(
        int eigenIndex,
        const REALTYPE** outEigenVectors,
        const REALTYPE** outInverseEigenVectors,
        const REALTYPE** outEigenValues) {
    if (eigenIndex < 0 || eigenIndex >= kEigenDecompCount) {
        return BEAGLE_ERROR_OUT_OF_RANGE;
    }
    if (outEigenVectors != NULL) *outEigenVectors = gEMatrices[eigenIndex];
    if (outInverseEigenVectors != NULL) *outInverseEigenVectors = gRawIMatrices[eigenIndex];
    if (outEigenValues != NULL) *outEigenValues = gEigenValues[eigenIndex];
    return BEAGLE_SUCCESS;
}

BEAGLE_CPU_EIGEN_TEMPLATE
void EigenDecompositionSquare<BEAGLE_CPU_EIGEN_GENERIC>::updateTransitionMatrices(int eigenIndex,
                                                        const int* probabilityIndices,
                                                        const int* firstDerivativeIndices,
                                                        const int* secondDerivativeIndices,
                                                        const double* edgeLengths,
                                                        const double* categoryRates,
                                                        REALTYPE** transitionMatrices,
                                                        int count) {

	const REALTYPE* Ievc = gIMatrices[eigenIndex];
	const REALTYPE* Evec = gEMatrices[eigenIndex];
	const REALTYPE* Eval = gEigenValues[eigenIndex];
	const REALTYPE* EvalImag = Eval + kStateCount;
    for (int u = 0; u < count; u++) {
        REALTYPE* transitionMat = transitionMatrices[probabilityIndices[u]];
        const double edgeLength = edgeLengths[u];
        int n = 0;
        for (int l = 0; l < kCategoryCount; l++) {
			const REALTYPE distance = static_cast<REALTYPE>(categoryRates[l] * edgeLength);
        	for(int i=0; i<kStateCount; i++) {
        		if (!isComplex || EvalImag[i] == 0) {
        			const REALTYPE tmp = expm1(Eval[i] * distance);
        			for(int j=0; j<kStateCount; j++) {
        				matrixTmp[i*kStateCount+j] = Ievc[i*kStateCount+j] * tmp;
        			}
        		} else {
        			// 2 x 2 conjugate block
        			int i2 = i + 1;
        			const REALTYPE b = EvalImag[i];
        			const REALTYPE expat = exp(Eval[i] * distance);
        			const REALTYPE sinHalf = sin((REALTYPE) 0.5 * b * distance); // cos(bt) = 1 - 2 sin(bt/2)^2
        			const REALTYPE expatcosbt = expm1(Eval[i] * distance) - 2 * expat * sinHalf * sinHalf; // less 1
        			const REALTYPE expatsinbt = expat * sin(b * distance);
        			for(int j=0; j<kStateCount; j++) {
        				matrixTmp[ i*kStateCount+j] = expatcosbt * Ievc[ i*kStateCount+j] +
        						                      expatsinbt * Ievc[i2*kStateCount+j];
        				matrixTmp[i2*kStateCount+j] = expatcosbt * Ievc[i2*kStateCount+j] -
												      expatsinbt * Ievc[ i*kStateCount+j];
        			}
        			i++; // processed two conjugate rows
        		}
        	}

#ifdef DEBUG_COMPLEX
           	fprintf(stderr,"[");
            	for(int i=0; i<16; i++)
            		fprintf(stderr," %7.5e,",matrixTmp[i]);
            	fprintf(stderr,"] -- complex debug\n");
            	exit(0);
#endif


            for (int i = 0; i < kStateCount; i++) {
                for (int j = 0; j < kStateCount; j++) {
                    REALTYPE sum = 0.0;
                    for (int k = 0; k < kStateCount; k++)
                        sum += Evec[i*kStateCount+k] * matrixTmp[k*kStateCount+j];
                    if (i == j) sum += 1;
                    if (sum > 0)
                        transitionMat[n] = sum;
                    else
                        transitionMat[n] = 0;
                    n++;
                }
                if (T_PAD != 0) {
                    transitionMat[n] = 1.0;
                    n += T_PAD;
                }
            }
        }

        if (DEBUGGING_OUTPUT) {
        	int kMatrixSize = kStateCount * kStateCount;
            fprintf(stderr,"transitionMat index=%d brlen=%.5f\n", probabilityIndices[u], edgeLengths[u]);
            for ( int w = 0; w < (20 > kMatrixSize ? 20 : kMatrixSize); ++w)
                fprintf(stderr,"transitionMat[%d] = %.5f\n", w, transitionMat[w]);
        }
    }
}

BEAGLE_CPU_EIGEN_TEMPLATE
const REALTYPE* EigenDecompositionSquare<BEAGLE_CPU_EIGEN_GENERIC>::getEigenValuesPtr(int eigenIndex) const {
    return gEigenValues[eigenIndex];
}

BEAGLE_CPU_EIGEN_TEMPLATE
const REALTYPE* EigenDecompositionSquare<BEAGLE_CPU_EIGEN_GENERIC>::getEigenVectorsPtr(int eigenIndex) const {
    return gAdjointStorage ? gAdjointStorage->getEigenVectorsPtr(eigenIndex) : nullptr;
}

BEAGLE_CPU_EIGEN_TEMPLATE
const REALTYPE* EigenDecompositionSquare<BEAGLE_CPU_EIGEN_GENERIC>::getInverseEigenVectorsPtr(int eigenIndex) const {
    return gAdjointStorage ? gAdjointStorage->getInverseEigenVectorsPtr(eigenIndex) : nullptr;
}

BEAGLE_CPU_EIGEN_TEMPLATE
const REALTYPE* EigenDecompositionSquare<BEAGLE_CPU_EIGEN_GENERIC>::getBackwardsEigenVectorsPtr(int eigenIndex) const {
    return gAdjointStorage ? gAdjointStorage->getBackwardsEigenVectorsPtr(eigenIndex) : nullptr;
}

BEAGLE_CPU_EIGEN_TEMPLATE
const REALTYPE* EigenDecompositionSquare<BEAGLE_CPU_EIGEN_GENERIC>::getBackwardsInverseEigenVectorsPtr(
        int eigenIndex) const {
    return gAdjointStorage ? gAdjointStorage->getBackwardsInverseEigenVectorsPtr(eigenIndex) : nullptr;
}

BEAGLE_CPU_EIGEN_TEMPLATE
AdjointIntegralPlan<REALTYPE>* EigenDecompositionSquare<BEAGLE_CPU_EIGEN_GENERIC>::getAdjointMethodsPtr(
        int eigenIndex) const {
    return gAdjointStorage ? gAdjointStorage->getAdjointMethodsPtr(eigenIndex) : nullptr;
}

BEAGLE_CPU_EIGEN_TEMPLATE
void EigenDecompositionSquare<BEAGLE_CPU_EIGEN_GENERIC>::updateTransitionMatricesParallel(
    int eigenIndex,
    const int* probabilityIndices,
    const int* firstDerivativeIndices,
    const int* secondDerivativeIndices,
    const double* edgeLengths,
    const double* categoryRates,
    REALTYPE** transitionMatrices,
    int count,
    int numThreads)
{
    const REALTYPE* Ievc     = gIMatrices[eigenIndex];
    const REALTYPE* Evec     = gEMatrices[eigenIndex];
    const REALTYPE* Eval     = gEigenValues[eigenIndex];
    const REALTYPE* EvalImag = Eval + kStateCount;
    const int matrixSize     = kStateCount * kStateCount;

    #pragma omp parallel for num_threads(numThreads)
    for (int u = 0; u < count; u++) {
    	std::vector<REALTYPE> matrixTmp_local(matrixSize);
//         REALTYPE matrixTmp_local[matrixSize];

        REALTYPE* transitionMat = transitionMatrices[probabilityIndices[u]];
        const double edgeLength   = edgeLengths[u];
        int n = 0;

        for (int l = 0; l < kCategoryCount; l++) {
            const REALTYPE distance = static_cast<REALTYPE>(categoryRates[l] * edgeLength);

            for (int i = 0; i < kStateCount; i++) {
                if (!isComplex || EvalImag[i] == 0) {
                    const REALTYPE tmp = expm1(Eval[i] * distance);

                    for (int j = 0; j < kStateCount; j++) {
                        matrixTmp_local[i * kStateCount + j] = Ievc[i * kStateCount + j] * tmp;
                    }
                } else {
                    int i2 = i + 1;
                    const REALTYPE b            = EvalImag[i];
                    const REALTYPE expat        = exp(Eval[i] * distance);
                    const REALTYPE sinHalf = sin((REALTYPE) 0.5 * b * distance); // cos(bt) = 1 - 2 sin(bt/2)^2
                    const REALTYPE expatcosbt   = expm1(Eval[i] * distance) - 2 * expat * sinHalf * sinHalf; // less 1
                    const REALTYPE expatsinbt   = expat * sin(b * distance);

                    for (int j = 0; j < kStateCount; j++) {
                        matrixTmp_local[i * kStateCount + j] =
                            expatcosbt * Ievc[i * kStateCount + j] + expatsinbt * Ievc[i2 * kStateCount + j];
                        matrixTmp_local[i2 * kStateCount + j] =
                            expatcosbt * Ievc[i2 * kStateCount + j] - expatsinbt * Ievc[i * kStateCount + j];
                    }
                    i++;
                }
            }

            for (int i = 0; i < kStateCount; i++) {
                for (int j = 0; j < kStateCount; j++) {
                    REALTYPE sum = 0.0;

                    for (int k = 0; k < kStateCount; k++) {
                        sum += Evec[i * kStateCount + k] * matrixTmp_local[k * kStateCount + j];
                    }
                    if (i == j) sum += 1;
                    transitionMat[n++] = (sum > 0) ? sum : 0;
                }
                if (T_PAD != 0) {
                    transitionMat[n] = 1.0;
                    n += T_PAD;
                }
            }
        }

        if (DEBUGGING_OUTPUT) {
            const int kMatrixSize = kStateCount * kStateCount;
            #pragma omp critical
            {
                fprintf(stderr, "transitionMat index=%d brlen=%.5f\n", probabilityIndices[u], edgeLength);
                for (int w = 0; w < ((20 > kMatrixSize) ? 20 : kMatrixSize); w++) {
                    fprintf(stderr, "transitionMat[%d] = %.5f\n", w, transitionMat[w]);
                }
            }
        }
    }
}

BEAGLE_CPU_EIGEN_TEMPLATE
void EigenDecompositionSquare<BEAGLE_CPU_EIGEN_GENERIC>::updateTransitionMatricesWithModelCategories(int* eigenIndices,
                                                        const int* probabilityIndices,
                                                        const int* firstDerivativeIndices,
                                                        const int* secondDerivativeIndices,
                                                        const double* edgeLengths,
                                                        REALTYPE** transitionMatrices,
                                                        int count) {

    for (int u = 0; u < count; u++) {
        REALTYPE* transitionMat = transitionMatrices[probabilityIndices[u]];
        const double edgeLength = edgeLengths[u];
        int n = 0;
        for (int l = 0; l < kCategoryCount; l++) {
            const REALTYPE distance = static_cast<REALTYPE>(edgeLength);
            const REALTYPE* Ievc = gIMatrices[eigenIndices[l]];
            const REALTYPE* Evec = gEMatrices[eigenIndices[l]];
            const REALTYPE* Eval = gEigenValues[eigenIndices[l]];
            const REALTYPE* EvalImag = Eval + kStateCount;
            for(int i=0; i<kStateCount; i++) {
                if (!isComplex || EvalImag[i] == 0) {
                    const REALTYPE tmp = expm1(Eval[i] * distance);
                    for(int j=0; j<kStateCount; j++) {
                        matrixTmp[i*kStateCount+j] = Ievc[i*kStateCount+j] * tmp;
                    }
                } else {
                    // 2 x 2 conjugate block
                    int i2 = i + 1;
                    const REALTYPE b = EvalImag[i];
                    const REALTYPE expat = exp(Eval[i] * distance);
                    const REALTYPE sinHalf = sin((REALTYPE) 0.5 * b * distance); // cos(bt) = 1 - 2 sin(bt/2)^2
                    const REALTYPE expatcosbt = expm1(Eval[i] * distance) - 2 * expat * sinHalf * sinHalf; // less 1
                    const REALTYPE expatsinbt = expat * sin(b * distance);
                    for(int j=0; j<kStateCount; j++) {
                        matrixTmp[ i*kStateCount+j] = expatcosbt * Ievc[ i*kStateCount+j] +
                                                      expatsinbt * Ievc[i2*kStateCount+j];
                        matrixTmp[i2*kStateCount+j] = expatcosbt * Ievc[i2*kStateCount+j] -
                                                      expatsinbt * Ievc[ i*kStateCount+j];
                    }
                    i++; // processed two conjugate rows
                }
            }

#ifdef DEBUG_COMPLEX
            fprintf(stderr,"[");
                for(int i=0; i<16; i++)
                    fprintf(stderr," %7.5e,",matrixTmp[i]);
                fprintf(stderr,"] -- complex debug\n");
                exit(0);
#endif


            for (int i = 0; i < kStateCount; i++) {
                for (int j = 0; j < kStateCount; j++) {
                    REALTYPE sum = 0.0;
                    for (int k = 0; k < kStateCount; k++)
                        sum += Evec[i*kStateCount+k] * matrixTmp[k*kStateCount+j];
                    if (i == j) sum += 1;
                    if (sum > 0)
                        transitionMat[n] = sum;
                    else
                        transitionMat[n] = 0;
                    n++;
                }
if (T_PAD != 0) {
                transitionMat[n] = 1.0;
                n += T_PAD;
}
            }
        }

        if (DEBUGGING_OUTPUT) {
            int kMatrixSize = kStateCount * kStateCount;
            fprintf(stderr,"transitionMat index=%d brlen=%.5f\n", probabilityIndices[u], edgeLengths[u]);
            for ( int w = 0; w < (20 > kMatrixSize ? 20 : kMatrixSize); ++w)
                fprintf(stderr,"transitionMat[%d] = %.5f\n", w, transitionMat[w]);
        }
    }
}

}
}

#endif

