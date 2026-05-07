#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>

#include "vector.h"
#include "config.h"

#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t err = call;                                             \
        if (err != cudaSuccess) {                                           \
            fprintf(stderr, "CUDA error at %s:%d: %s\n",                   \
                    __FILE__, __LINE__, cudaGetErrorString(err));           \
            exit(1);                                                       \
        }                                                                  \
    } while (0)

static vector3 *d_pos = NULL;
static vector3 *d_vel = NULL;
static vector3 *d_accels = NULL;
static double *d_mass = NULL;
static int initialized = 0;

static void cleanupCuda()
{
    if (d_pos) cudaFree(d_pos);
    if (d_vel) cudaFree(d_vel);
    if (d_accels) cudaFree(d_accels);
    if (d_mass) cudaFree(d_mass);

    d_pos = NULL;
    d_vel = NULL;
    d_accels = NULL;
    d_mass = NULL;
    initialized = 0;
}

/*
 * accels[i][j] = acceleration effect of object j on object i.
 */
__global__ void computePairwiseAccelerations(vector3 *pos, double *mass, vector3 *accels)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= NUMENTITIES || j >= NUMENTITIES) {
        return;
    }

    int idx = i * NUMENTITIES + j;

    if (i == j) {
        accels[idx][0] = 0.0;
        accels[idx][1] = 0.0;
        accels[idx][2] = 0.0;
        return;
    }

    double dx = pos[i][0] - pos[j][0];
    double dy = pos[i][1] - pos[j][1];
    double dz = pos[i][2] - pos[j][2];

    double magnitude_sq = dx * dx + dy * dy + dz * dz;
    double magnitude = sqrt(magnitude_sq);
    double accelmag = -1.0 * GRAV_CONSTANT * mass[j] / magnitude_sq;

    accels[idx][0] = accelmag * dx / magnitude;
    accels[idx][1] = accelmag * dy / magnitude;
    accels[idx][2] = accelmag * dz / magnitude;
}

/*
 * One thread handles one object.
 * It sums all acceleration effects on that object, then updates velocity and position.
 */
__global__ void sumAndUpdate(vector3 *pos, vector3 *vel, vector3 *accels)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= NUMENTITIES) {
        return;
    }

    double ax = 0.0;
    double ay = 0.0;
    double az = 0.0;

    for (int j = 0; j < NUMENTITIES; j++) {
        int idx = i * NUMENTITIES + j;
        ax += accels[idx][0];
        ay += accels[idx][1];
        az += accels[idx][2];
    }

    vel[i][0] += ax * INTERVAL;
    vel[i][1] += ay * INTERVAL;
    vel[i][2] += az * INTERVAL;

    pos[i][0] += vel[i][0] * INTERVAL;
    pos[i][1] += vel[i][1] * INTERVAL;
    pos[i][2] += vel[i][2] * INTERVAL;
}

extern "C" void computeCuda(vector3 *hPos, vector3 *hVel, double *mass)
{
    if (!initialized) {
        CUDA_CHECK(cudaMalloc((void **)&d_pos, sizeof(vector3) * NUMENTITIES));
        CUDA_CHECK(cudaMalloc((void **)&d_vel, sizeof(vector3) * NUMENTITIES));
        CUDA_CHECK(cudaMalloc((void **)&d_mass, sizeof(double) * NUMENTITIES));
        CUDA_CHECK(cudaMalloc((void **)&d_accels, sizeof(vector3) * NUMENTITIES * NUMENTITIES));

        CUDA_CHECK(cudaMemcpy(d_pos, hPos, sizeof(vector3) * NUMENTITIES, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vel, hVel, sizeof(vector3) * NUMENTITIES, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_mass, mass, sizeof(double) * NUMENTITIES, cudaMemcpyHostToDevice));

        atexit(cleanupCuda);
        initialized = 1;
    }

    dim3 block2d(16, 16);
    dim3 grid2d(
        (NUMENTITIES + block2d.x - 1) / block2d.x,
        (NUMENTITIES + block2d.y - 1) / block2d.y
    );

    computePairwiseAccelerations<<<grid2d, block2d>>>(d_pos, d_mass, d_accels);
    CUDA_CHECK(cudaGetLastError());

    int block1d = 256;
    int grid1d = (NUMENTITIES + block1d - 1) / block1d;

    sumAndUpdate<<<grid1d, block1d>>>(d_pos, d_vel, d_accels);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(hPos, d_pos, sizeof(vector3) * NUMENTITIES, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hVel, d_vel, sizeof(vector3) * NUMENTITIES, cudaMemcpyDeviceToHost));
}