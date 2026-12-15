#include <jni.h>

#ifndef _Included_beagle_mtbd_MtbdJNIWrapper
#define _Included_beagle_mtbd_MtbdJNIWrapper
#ifdef __cplusplus
extern "C" {
#endif
JNIEXPORT jint JNICALL Java_beagle_mtbd_MtbdJNIWrapper_allocateMtbdBuffers
  (JNIEnv *, jobject, jint, jint, jint, jint, jdouble, jdouble, jint, jint, jintArray);

JNIEXPORT jint JNICALL Java_beagle_mtbd_MtbdJNIWrapper_updateMtbdTable
  (JNIEnv *, jobject, jint, jintArray, jdoubleArray, jintArray, jintArray, jdoubleArray, jintArray);

JNIEXPORT jint JNICALL Java_beagle_mtbd_MtbdJNIWrapper_updateMtbdPartials
  (JNIEnv *, jobject, jint, jintArray, jint, jdoubleArray, jintArray);

JNIEXPORT jint JNICALL Java_beagle_mtbd_MtbdJNIWrapper_updateMtbdPartialsIncremental
  (JNIEnv *, jobject, jint, jintArray, jint, jdoubleArray, jintArray, jint, jdoubleArray, jintArray, jintArray, jdoubleArray);

JNIEXPORT jint JNICALL Java_beagle_mtbd_MtbdJNIWrapper_accumulateMtbdPartials
  (JNIEnv *, jobject, jint, jintArray, jint, jintArray, jint, jdoubleArray, jintArray, jdoubleArray);

JNIEXPORT jint JNICALL Java_beagle_mtbd_MtbdJNIWrapper_accumulateMtbdPartialsGrad
  (JNIEnv *, jobject, jint, jintArray, jint, jintArray, jint, jdoubleArray, jintArray, jint, jint, jdoubleArray);

JNIEXPORT jint JNICALL Java_beagle_mtbd_MtbdJNIWrapper_updateMtbdFlowCellsGrad
  (JNIEnv *, jobject, jint, jintArray, jint, jdoubleArray);

JNIEXPORT jint JNICALL Java_beagle_mtbd_MtbdJNIWrapper_updateMtbdExtinctionGrad
  (JNIEnv *, jobject, jint, jintArray, jdoubleArray);

JNIEXPORT jint JNICALL Java_beagle_mtbd_MtbdJNIWrapper_getMtbdBuffer
  (JNIEnv *, jobject, jint, jint, jdoubleArray);

JNIEXPORT jint JNICALL Java_beagle_mtbd_MtbdJNIWrapper_setMtbdBuffer
  (JNIEnv *, jobject, jint, jint, jdoubleArray);

#ifdef __cplusplus
}
#endif
#endif
