#ifndef COMPUTE_CUDA_H
#define COMPUTE_CUDA_H

#include "vector.h"

#ifdef __cplusplus
extern "C" {
#endif

void computeCuda(vector3 *hPos, vector3 *hVel, double *mass);

#ifdef __cplusplus
}
#endif

#endif