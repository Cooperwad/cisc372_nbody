#include "vector.h"
#include "config.h"
#include "compute_cuda.h"

// compute: Updates the positions and velocities of the objects in the system.
// CUDA version: the actual work is done in compute_cuda.cu.
void compute()
{
    computeCuda(hPos, hVel, mass);
}