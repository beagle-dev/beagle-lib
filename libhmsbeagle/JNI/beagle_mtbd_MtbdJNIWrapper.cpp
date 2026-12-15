#include <jni.h>

#include "libhmsbeagle/beagle.h"
#include "libhmsbeagle/JNI/beagle_mtbd_MtbdJNIWrapper.h"

static_assert(sizeof(MtbdTableIndexPlan) / sizeof(int) == BEAGLE_MTBD_TABLE_PLAN_COUNT, "MtbdTableIndexPlan");
static_assert(sizeof(MtbdRateBuffers) / sizeof(int) == BEAGLE_MTBD_RATE_BUFFERS_COUNT, "MtbdRateBuffers");
static_assert(sizeof(MtbdExtinctionGrid) / sizeof(int) == BEAGLE_MTBD_EXTINCTION_GRID_COUNT, "MtbdExtinctionGrid");

static bool mtbdFits(JNIEnv *env, jarray array, jlong length) {
    return length <= 0 || (array != NULL && (jlong) env->GetArrayLength(array) >= length);
}

static jlong mtbdNodeRowCount(const jint *trees, jint treeCount) {
    const MtbdTreeOperation* records = (const MtbdTreeOperation*) trees;
    jlong rows = 0;
    for (jint t = 0; t < treeCount; t++) {
        if (records[t].nodeCount > 0) rows += records[t].nodeCount;
    }
    return rows;
}

static jlong mtbdFixedBufferLength(jint bufferIndex) {
    switch (bufferIndex) {
        case BEAGLE_MTBD_BUFFER_TABLE_COUNTS: return 2;
        case BEAGLE_MTBD_BUFFER_ARITHMETIC: return 1;
        case BEAGLE_MTBD_BUFFER_PASS_PARALLEL_MIN_OPERATIONS: return 1;
        default: return 0;
    }
}

JNIEXPORT jint JNICALL Java_beagle_mtbd_MtbdJNIWrapper_allocateMtbdBuffers
  (JNIEnv *env, jobject obj, jint instance, jint extinctionPointCapacity, jint tableNodeCapacity,
   jint operationCapacity, jdouble cellRateTime, jdouble blockRateTime, jint tableReadOrder, jint magnusOrder,
   jintArray inPlan) {

    if (!mtbdFits(env, inPlan, BEAGLE_MTBD_TABLE_PLAN_COUNT)) {
        return (jint) BEAGLE_ERROR_OUT_OF_RANGE;
    }

    jint *plan = env->GetIntArrayElements(inPlan, NULL);

    jint errCode = (jint)beagleAllocateMtbdBuffers(instance, extinctionPointCapacity, tableNodeCapacity,
                                                   operationCapacity, cellRateTime, blockRateTime,
                                                   tableReadOrder, magnusOrder,
                                                   (const MtbdTableIndexPlan*) plan);

    env->ReleaseIntArrayElements(inPlan, plan, JNI_ABORT);
    return errCode;
}

JNIEXPORT jint JNICALL Java_beagle_mtbd_MtbdJNIWrapper_updateMtbdTable
  (JNIEnv *env, jobject obj, jint instance, jintArray inGrid, jdoubleArray inPieceAges, jintArray inPieceSteps,
   jintArray inPieceEpochs, jdoubleArray inChangeTimes, jintArray inRates) {

    if (!mtbdFits(env, inGrid, BEAGLE_MTBD_EXTINCTION_GRID_COUNT) ||
        !mtbdFits(env, inRates, BEAGLE_MTBD_RATE_BUFFERS_COUNT)) {
        return (jint) BEAGLE_ERROR_OUT_OF_RANGE;
    }

    jint *grid = env->GetIntArrayElements(inGrid, NULL);
    jint *rates = env->GetIntArrayElements(inRates, NULL);

    const jlong pieces = ((const MtbdExtinctionGrid*) grid)->pieceCount;
    const jlong epochs = ((const MtbdRateBuffers*) rates)->epochCount;
    if (!mtbdFits(env, inPieceAges, pieces + 1) || !mtbdFits(env, inPieceSteps, pieces) ||
        !mtbdFits(env, inPieceEpochs, pieces) || !mtbdFits(env, inChangeTimes, epochs - 1)) {
        env->ReleaseIntArrayElements(inGrid, grid, JNI_ABORT);
        env->ReleaseIntArrayElements(inRates, rates, JNI_ABORT);
        return (jint) BEAGLE_ERROR_OUT_OF_RANGE;
    }

    jdouble *pieceAges = (inPieceAges == NULL) ? NULL : env->GetDoubleArrayElements(inPieceAges, NULL);
    jint *pieceSteps = (inPieceSteps == NULL) ? NULL : env->GetIntArrayElements(inPieceSteps, NULL);
    jint *pieceEpochs = (inPieceEpochs == NULL) ? NULL : env->GetIntArrayElements(inPieceEpochs, NULL);
    jdouble *changeTimes = (inChangeTimes == NULL) ? NULL : env->GetDoubleArrayElements(inChangeTimes, NULL);

    jint errCode = (jint)beagleUpdateMtbdTable(instance, (const MtbdExtinctionGrid*) grid,
                                               (const double*) pieceAges, (const int*) pieceSteps,
                                               (const int*) pieceEpochs, (const double*) changeTimes,
                                               (const MtbdRateBuffers*) rates);

    env->ReleaseIntArrayElements(inGrid, grid, JNI_ABORT);
    if (pieceAges != NULL) {
        env->ReleaseDoubleArrayElements(inPieceAges, pieceAges, JNI_ABORT);
    }
    if (pieceSteps != NULL) {
        env->ReleaseIntArrayElements(inPieceSteps, pieceSteps, JNI_ABORT);
    }
    if (pieceEpochs != NULL) {
        env->ReleaseIntArrayElements(inPieceEpochs, pieceEpochs, JNI_ABORT);
    }
    if (changeTimes != NULL) {
        env->ReleaseDoubleArrayElements(inChangeTimes, changeTimes, JNI_ABORT);
    }
    env->ReleaseIntArrayElements(inRates, rates, JNI_ABORT);
    return errCode;
}

JNIEXPORT jint JNICALL Java_beagle_mtbd_MtbdJNIWrapper_updateMtbdPartials
  (JNIEnv *env, jobject obj, jint instance, jintArray inOperations, jint operationCount, jdoubleArray inOpAges,
   jintArray inRates) {

    if (!mtbdFits(env, inOperations, (jlong) BEAGLE_MTBD_OP_COUNT * operationCount) ||
        !mtbdFits(env, inOpAges, (jlong) BEAGLE_MTBD_OP_AGE_COUNT * operationCount) ||
        !mtbdFits(env, inRates, BEAGLE_MTBD_RATE_BUFFERS_COUNT)) {
        return (jint) BEAGLE_ERROR_OUT_OF_RANGE;
    }

    jint *operations = (inOperations == NULL) ? NULL : env->GetIntArrayElements(inOperations, NULL);
    jdouble *opAges = (inOpAges == NULL) ? NULL : env->GetDoubleArrayElements(inOpAges, NULL);
    jint *rates = env->GetIntArrayElements(inRates, NULL);

    jint errCode = (jint)beagleUpdateMtbdPartials(instance, (const MtbdOperation*) operations, operationCount,
                                                  (const double*) opAges, (const MtbdRateBuffers*) rates);

    if (operations != NULL) {
        env->ReleaseIntArrayElements(inOperations, operations, JNI_ABORT);
    }
    if (opAges != NULL) {
        env->ReleaseDoubleArrayElements(inOpAges, opAges, JNI_ABORT);
    }
    env->ReleaseIntArrayElements(inRates, rates, JNI_ABORT);
    return errCode;
}

JNIEXPORT jint JNICALL Java_beagle_mtbd_MtbdJNIWrapper_updateMtbdPartialsIncremental
  (JNIEnv *env, jobject obj, jint instance, jintArray inOperations, jint operationCount, jdoubleArray inOpAges,
   jintArray inTrees, jint treeCount, jdoubleArray inTreeAges, jintArray inNodeRows, jintArray inRates,
   jdoubleArray outTreeLogLikelihoods) {

    if (!mtbdFits(env, inOperations, (jlong) BEAGLE_MTBD_OP_COUNT * operationCount) ||
        !mtbdFits(env, inOpAges, (jlong) BEAGLE_MTBD_OP_AGE_COUNT * operationCount) ||
        !mtbdFits(env, inTrees, (jlong) BEAGLE_MTBD_TREE_OP_COUNT * treeCount) ||
        !mtbdFits(env, inTreeAges, (jlong) BEAGLE_MTBD_TREE_AGE_COUNT * treeCount) ||
        !mtbdFits(env, inRates, BEAGLE_MTBD_RATE_BUFFERS_COUNT) ||
        !(outTreeLogLikelihoods == NULL || mtbdFits(env, outTreeLogLikelihoods, treeCount))) {
        return (jint) BEAGLE_ERROR_OUT_OF_RANGE;
    }

    jint *trees = (inTrees == NULL) ? NULL : env->GetIntArrayElements(inTrees, NULL);

    if (!mtbdFits(env, inNodeRows, mtbdNodeRowCount(trees, treeCount))) {
        if (trees != NULL) {
            env->ReleaseIntArrayElements(inTrees, trees, JNI_ABORT);
        }
        return (jint) BEAGLE_ERROR_OUT_OF_RANGE;
    }

    jint *operations = (inOperations == NULL) ? NULL : env->GetIntArrayElements(inOperations, NULL);
    jdouble *opAges = (inOpAges == NULL) ? NULL : env->GetDoubleArrayElements(inOpAges, NULL);
    jdouble *treeAges = (inTreeAges == NULL) ? NULL : env->GetDoubleArrayElements(inTreeAges, NULL);
    jint *nodeRows = (inNodeRows == NULL) ? NULL : env->GetIntArrayElements(inNodeRows, NULL);
    jint *rates = env->GetIntArrayElements(inRates, NULL);
    jdouble *logLikelihoods = (outTreeLogLikelihoods == NULL)
            ? NULL
            : env->GetDoubleArrayElements(outTreeLogLikelihoods, NULL);

    jint errCode = (jint)beagleUpdateMtbdPartialsIncremental(instance, (const MtbdOperation*) operations,
                                                             operationCount, (const double*) opAges,
                                                             (const MtbdTreeOperation*) trees, treeCount,
                                                             (const double*) treeAges, (const int*) nodeRows,
                                                             (const MtbdRateBuffers*) rates,
                                                             (double*) logLikelihoods);

    if (operations != NULL) {
        env->ReleaseIntArrayElements(inOperations, operations, JNI_ABORT);
    }
    if (opAges != NULL) {
        env->ReleaseDoubleArrayElements(inOpAges, opAges, JNI_ABORT);
    }
    if (trees != NULL) {
        env->ReleaseIntArrayElements(inTrees, trees, JNI_ABORT);
    }
    if (treeAges != NULL) {
        env->ReleaseDoubleArrayElements(inTreeAges, treeAges, JNI_ABORT);
    }
    if (nodeRows != NULL) {
        env->ReleaseIntArrayElements(inNodeRows, nodeRows, JNI_ABORT);
    }
    env->ReleaseIntArrayElements(inRates, rates, JNI_ABORT);
    if (logLikelihoods != NULL) {
        env->ReleaseDoubleArrayElements(outTreeLogLikelihoods, logLikelihoods, 0);
    }
    return errCode;
}

JNIEXPORT jint JNICALL Java_beagle_mtbd_MtbdJNIWrapper_accumulateMtbdPartials
  (JNIEnv *env, jobject obj, jint instance, jintArray inOperations, jint operationCount, jintArray inTrees,
   jint treeCount, jdoubleArray inTreeAges, jintArray inRates, jdoubleArray outTreeLogLikelihoods) {

    if (!mtbdFits(env, inOperations, (jlong) BEAGLE_MTBD_OP_COUNT * operationCount) ||
        !mtbdFits(env, inTrees, (jlong) BEAGLE_MTBD_TREE_OP_COUNT * treeCount) ||
        !mtbdFits(env, inTreeAges, (jlong) BEAGLE_MTBD_TREE_AGE_COUNT * treeCount) ||
        !mtbdFits(env, inRates, BEAGLE_MTBD_RATE_BUFFERS_COUNT) ||
        !(outTreeLogLikelihoods == NULL || mtbdFits(env, outTreeLogLikelihoods, treeCount))) {
        return (jint) BEAGLE_ERROR_OUT_OF_RANGE;
    }

    jint *operations = (inOperations == NULL) ? NULL : env->GetIntArrayElements(inOperations, NULL);
    jint *trees = (inTrees == NULL) ? NULL : env->GetIntArrayElements(inTrees, NULL);
    jdouble *treeAges = (inTreeAges == NULL) ? NULL : env->GetDoubleArrayElements(inTreeAges, NULL);
    jint *rates = env->GetIntArrayElements(inRates, NULL);
    jdouble *logLikelihoods = (outTreeLogLikelihoods == NULL)
            ? NULL
            : env->GetDoubleArrayElements(outTreeLogLikelihoods, NULL);

    jint errCode = (jint)beagleAccumulateMtbdPartials(instance, (const MtbdOperation*) operations, operationCount,
                                                      (const MtbdTreeOperation*) trees, treeCount,
                                                      (const double*) treeAges, (const MtbdRateBuffers*) rates,
                                                      (double*) logLikelihoods);

    if (operations != NULL) {
        env->ReleaseIntArrayElements(inOperations, operations, JNI_ABORT);
    }
    if (trees != NULL) {
        env->ReleaseIntArrayElements(inTrees, trees, JNI_ABORT);
    }
    if (treeAges != NULL) {
        env->ReleaseDoubleArrayElements(inTreeAges, treeAges, JNI_ABORT);
    }
    env->ReleaseIntArrayElements(inRates, rates, JNI_ABORT);
    if (logLikelihoods != NULL) {
        env->ReleaseDoubleArrayElements(outTreeLogLikelihoods, logLikelihoods, 0);
    }
    return errCode;
}

JNIEXPORT jint JNICALL Java_beagle_mtbd_MtbdJNIWrapper_accumulateMtbdPartialsGrad
  (JNIEnv *env, jobject obj, jint instance, jintArray inOperations, jint operationCount, jintArray inTrees,
   jint treeCount, jdoubleArray inTreeAges, jintArray inRates, jint partialAdjointBufferBase,
   jint matrixAdjointBufferBase, jdoubleArray treeRateGradients) {

    if (!mtbdFits(env, inOperations, (jlong) BEAGLE_MTBD_OP_COUNT * operationCount) ||
        !mtbdFits(env, inTrees, (jlong) BEAGLE_MTBD_TREE_OP_COUNT * treeCount) ||
        !mtbdFits(env, inTreeAges, (jlong) BEAGLE_MTBD_TREE_AGE_COUNT * treeCount) ||
        !mtbdFits(env, inRates, BEAGLE_MTBD_RATE_BUFFERS_COUNT)) {
        return (jint) BEAGLE_ERROR_OUT_OF_RANGE;
    }

    jint *operations = (inOperations == NULL) ? NULL : env->GetIntArrayElements(inOperations, NULL);
    jint *trees = (inTrees == NULL) ? NULL : env->GetIntArrayElements(inTrees, NULL);
    jdouble *treeAges = (inTreeAges == NULL) ? NULL : env->GetDoubleArrayElements(inTreeAges, NULL);
    jint *rates = env->GetIntArrayElements(inRates, NULL);
    jdouble *gradients = (treeRateGradients == NULL) ? NULL : env->GetDoubleArrayElements(treeRateGradients, NULL);

    jint errCode = (jint)beagleAccumulateMtbdPartialsGrad(instance, (const MtbdOperation*) operations,
                                                          operationCount, (const MtbdTreeOperation*) trees,
                                                          treeCount, (const double*) treeAges,
                                                          (const MtbdRateBuffers*) rates, partialAdjointBufferBase,
                                                          matrixAdjointBufferBase, (double*) gradients);

    if (operations != NULL) {
        env->ReleaseIntArrayElements(inOperations, operations, JNI_ABORT);
    }
    if (trees != NULL) {
        env->ReleaseIntArrayElements(inTrees, trees, JNI_ABORT);
    }
    if (treeAges != NULL) {
        env->ReleaseDoubleArrayElements(inTreeAges, treeAges, JNI_ABORT);
    }
    env->ReleaseIntArrayElements(inRates, rates, JNI_ABORT);
    if (gradients != NULL) {
        env->ReleaseDoubleArrayElements(treeRateGradients, gradients, 0);
    }
    return errCode;
}

JNIEXPORT jint JNICALL Java_beagle_mtbd_MtbdJNIWrapper_updateMtbdFlowCellsGrad
  (JNIEnv *env, jobject obj, jint instance, jintArray inRates, jint matrixAdjointBufferBase,
   jdoubleArray rateGradient) {

    if (!mtbdFits(env, inRates, BEAGLE_MTBD_RATE_BUFFERS_COUNT)) {
        return (jint) BEAGLE_ERROR_OUT_OF_RANGE;
    }

    jint *rates = env->GetIntArrayElements(inRates, NULL);
    jdouble *gradient = (rateGradient == NULL) ? NULL : env->GetDoubleArrayElements(rateGradient, NULL);

    jint errCode = (jint)beagleUpdateMtbdFlowCellsGrad(instance, (const MtbdRateBuffers*) rates,
                                                       matrixAdjointBufferBase, (double*) gradient);

    env->ReleaseIntArrayElements(inRates, rates, JNI_ABORT);
    if (gradient != NULL) {
        env->ReleaseDoubleArrayElements(rateGradient, gradient, 0);
    }
    return errCode;
}

JNIEXPORT jint JNICALL Java_beagle_mtbd_MtbdJNIWrapper_updateMtbdExtinctionGrad
  (JNIEnv *env, jobject obj, jint instance, jintArray inRates, jdoubleArray rateGradient) {

    if (!mtbdFits(env, inRates, BEAGLE_MTBD_RATE_BUFFERS_COUNT)) {
        return (jint) BEAGLE_ERROR_OUT_OF_RANGE;
    }

    jint *rates = env->GetIntArrayElements(inRates, NULL);
    jdouble *gradient = (rateGradient == NULL) ? NULL : env->GetDoubleArrayElements(rateGradient, NULL);

    jint errCode = (jint)beagleUpdateMtbdExtinctionGrad(instance, (const MtbdRateBuffers*) rates,
                                                        (double*) gradient);

    env->ReleaseIntArrayElements(inRates, rates, JNI_ABORT);
    if (gradient != NULL) {
        env->ReleaseDoubleArrayElements(rateGradient, gradient, 0);
    }
    return errCode;
}

JNIEXPORT jint JNICALL Java_beagle_mtbd_MtbdJNIWrapper_getMtbdBuffer
  (JNIEnv *env, jobject obj, jint instance, jint bufferIndex, jdoubleArray out) {

    if (!mtbdFits(env, out, mtbdFixedBufferLength(bufferIndex))) {
        return (jint) BEAGLE_ERROR_OUT_OF_RANGE;
    }

    jdouble *array = (out == NULL) ? NULL : env->GetDoubleArrayElements(out, NULL);

    jint errCode = (jint)beagleGetMtbdBuffer(instance, bufferIndex, (double*) array);

    if (array != NULL) {
        env->ReleaseDoubleArrayElements(out, array, 0);
    }
    return errCode;
}

JNIEXPORT jint JNICALL Java_beagle_mtbd_MtbdJNIWrapper_setMtbdBuffer
  (JNIEnv *env, jobject obj, jint instance, jint bufferIndex, jdoubleArray in) {

    if (!mtbdFits(env, in, mtbdFixedBufferLength(bufferIndex))) {
        return (jint) BEAGLE_ERROR_OUT_OF_RANGE;
    }

    jdouble *array = (in == NULL) ? NULL : env->GetDoubleArrayElements(in, NULL);

    jint errCode = (jint)beagleSetMtbdBuffer(instance, bufferIndex, (const double*) array);

    if (array != NULL) {
        env->ReleaseDoubleArrayElements(in, array, JNI_ABORT);
    }
    return errCode;
}
