#ifndef CUDA_UTILS_CUH
#define CUDA_UTILS_CUH

#include <cuda_runtime.h>
#include <device_launch_parameters.h>

// CUDA error checking macro
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d - %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

// CUDA block and thread configuration
#define BLOCK_SIZE_X 8
#define BLOCK_SIZE_Y 8
#define BLOCK_SIZE_Z 8

// Device helper functions
__device__ inline int d_IXYZ(int i, int j, int k, int N, int M) {
    return k * N * M + j * N + i;
}

__device__ inline float d_lerp(float a, float b, float t) {
    return a + t * (b - a);
}

__device__ inline float d_clamp(float x, float min_val, float max_val) {
    return fmaxf(min_val, fminf(max_val, x));
}

__device__ inline int d_max(int a, int b) {
    return (a > b) ? a : b;
}

__device__ inline int d_min(int a, int b) {
    return (a < b) ? a : b;
}

// Device interpolation functions (exact copy of CPU version)
__device__ inline float d_interpolate_u_3d(float* d_u, int N, int M, int L, float x, float y, float z) {
    float adjusted_y = y - 0.5f;
    float adjusted_z = z - 0.5f;
    
    int ix = (int)x;
    int iy = (int)adjusted_y;
    int iz = (int)adjusted_z;
    
    // Clamp to grid bounds
    ix = d_max(0, d_min(N, ix));
    iy = d_max(0, d_min(M-1, iy));
    iz = d_max(0, d_min(L-1, iz));
    
    int ix1 = d_min(N, ix + 1);
    int iy1 = d_min(M-1, iy + 1);
    int iz1 = d_min(L-1, iz + 1);
    
    float fx = x - (float)ix;
    float fy = adjusted_y - (float)iy;
    float fz = adjusted_z - (float)iz;
    
    // Trilinear interpolation
    float v000 = d_u[d_IXYZ(ix, iy, iz, N+1, M)];
    float v001 = d_u[d_IXYZ(ix, iy, iz1, N+1, M)];
    float v010 = d_u[d_IXYZ(ix, iy1, iz, N+1, M)];
    float v011 = d_u[d_IXYZ(ix, iy1, iz1, N+1, M)];
    float v100 = d_u[d_IXYZ(ix1, iy, iz, N+1, M)];
    float v101 = d_u[d_IXYZ(ix1, iy, iz1, N+1, M)];
    float v110 = d_u[d_IXYZ(ix1, iy1, iz, N+1, M)];
    float v111 = d_u[d_IXYZ(ix1, iy1, iz1, N+1, M)];
    
    float c00 = d_lerp(v000, v100, fx);
    float c01 = d_lerp(v001, v101, fx);
    float c10 = d_lerp(v010, v110, fx);
    float c11 = d_lerp(v011, v111, fx);
    
    float c0 = d_lerp(c00, c10, fy);
    float c1 = d_lerp(c01, c11, fy);
    
    return d_lerp(c0, c1, fz);
}

__device__ inline float d_interpolate_v_3d(float* d_v, int N, int M, int L, float x, float y, float z) {
    float adjusted_x = x - 0.5f;
    float adjusted_z = z - 0.5f;
    
    int ix = (int)adjusted_x;
    int iy = (int)y;
    int iz = (int)adjusted_z;
    
    // Clamp to grid bounds
    ix = d_max(0, d_min(N-1, ix));
    iy = d_max(0, d_min(M, iy));
    iz = d_max(0, d_min(L-1, iz));
    
    int ix1 = d_min(N-1, ix + 1);
    int iy1 = d_min(M, iy + 1);
    int iz1 = d_min(L-1, iz + 1);
    
    float fx = adjusted_x - (float)ix;
    float fy = y - (float)iy;
    float fz = adjusted_z - (float)iz;
    
    // Trilinear interpolation
    float v000 = d_v[d_IXYZ(ix, iy, iz, N, M+1)];
    float v001 = d_v[d_IXYZ(ix, iy, iz1, N, M+1)];
    float v010 = d_v[d_IXYZ(ix, iy1, iz, N, M+1)];
    float v011 = d_v[d_IXYZ(ix, iy1, iz1, N, M+1)];
    float v100 = d_v[d_IXYZ(ix1, iy, iz, N, M+1)];
    float v101 = d_v[d_IXYZ(ix1, iy, iz1, N, M+1)];
    float v110 = d_v[d_IXYZ(ix1, iy1, iz, N, M+1)];
    float v111 = d_v[d_IXYZ(ix1, iy1, iz1, N, M+1)];
    
    float c00 = d_lerp(v000, v100, fx);
    float c01 = d_lerp(v001, v101, fx);
    float c10 = d_lerp(v010, v110, fx);
    float c11 = d_lerp(v011, v111, fx);
    
    float c0 = d_lerp(c00, c10, fy);
    float c1 = d_lerp(c01, c11, fy);
    
    return d_lerp(c0, c1, fz);
}

__device__ inline float d_interpolate_w_3d(float* d_w, int N, int M, int L, float x, float y, float z) {
    float adjusted_x = x - 0.5f;
    float adjusted_y = y - 0.5f;
    
    int ix = (int)adjusted_x;
    int iy = (int)adjusted_y;
    int iz = (int)z;
    
    // Clamp to grid bounds
    ix = d_max(0, d_min(N-1, ix));
    iy = d_max(0, d_min(M-1, iy));
    iz = d_max(0, d_min(L, iz));
    
    int ix1 = d_min(N-1, ix + 1);
    int iy1 = d_min(M-1, iy + 1);
    int iz1 = d_min(L, iz + 1);
    
    float fx = adjusted_x - (float)ix;
    float fy = adjusted_y - (float)iy;
    float fz = z - (float)iz;
    
    // Trilinear interpolation
    float v000 = d_w[d_IXYZ(ix, iy, iz, N, M)];
    float v001 = d_w[d_IXYZ(ix, iy, iz1, N, M)];
    float v010 = d_w[d_IXYZ(ix, iy1, iz, N, M)];
    float v011 = d_w[d_IXYZ(ix, iy1, iz1, N, M)];
    float v100 = d_w[d_IXYZ(ix1, iy, iz, N, M)];
    float v101 = d_w[d_IXYZ(ix1, iy, iz1, N, M)];
    float v110 = d_w[d_IXYZ(ix1, iy1, iz, N, M)];
    float v111 = d_w[d_IXYZ(ix1, iy1, iz1, N, M)];
    
    float c00 = d_lerp(v000, v100, fx);
    float c01 = d_lerp(v001, v101, fx);
    float c10 = d_lerp(v010, v110, fx);
    float c11 = d_lerp(v011, v111, fx);
    
    float c0 = d_lerp(c00, c10, fy);
    float c1 = d_lerp(c01, c11, fy);
    
    return d_lerp(c0, c1, fz);
}

// Device backtrace functions using RK3 integration (exact copy of CPU version)
__device__ inline void d_backtrace_u_3d(float* d_u, float* d_v, float* d_w, int N, int M, int L, 
                                        float x, float y, float z, float dt,
                                        float& back_x, float& back_y, float& back_z) {
    // RK3 integration for u component at position (x, y+0.5, z+0.5)
    // Stage 1
    float u1 = 0.0f;
    if (x > 0.5f && x < N - 0.5f) {
        int ix_l = (int)(x - 0.5f);
        int ix_r = (int)(x + 0.5f);
        ix_l = d_max(0, d_min(N, ix_l));
        ix_r = d_max(0, d_min(N, ix_r));
        u1 = 0.5f * (d_u[d_IXYZ(ix_l, (int)y, (int)z, N+1, M)] + d_u[d_IXYZ(ix_r, (int)y, (int)z, N+1, M)]);
    }
    
    float v1 = 0.0f;
    if (y > 0.5f && y < M - 0.5f) {
        int ix = (int)x;
        int iy = (int)y;
        int iz = (int)z;
        v1 = 0.25f * (d_v[d_IXYZ(d_max(0, ix-1), iy, iz, N, M+1)] + d_v[d_IXYZ(d_min(N-1, ix), iy, iz, N, M+1)] + 
                      d_v[d_IXYZ(d_max(0, ix-1), iy+1, iz, N, M+1)] + d_v[d_IXYZ(d_min(N-1, ix), iy+1, iz, N, M+1)]);
    }
    
    float w1 = 0.0f;
    if (z > 0.5f && z < L - 0.5f) {
        int ix = (int)x;
        int iy = (int)y;
        int iz = (int)z;
        w1 = 0.25f * (d_w[d_IXYZ(d_max(0, ix-1), iy, iz, N, M)] + d_w[d_IXYZ(d_min(N-1, ix), iy, iz, N, M)] + 
                      d_w[d_IXYZ(d_max(0, ix-1), iy, iz+1, N, M)] + d_w[d_IXYZ(d_min(N-1, ix), iy, iz+1, N, M)]);
    }
    
    float x1 = x - 0.5f * dt * u1;
    float y1 = y - 0.5f * dt * v1;
    float z1 = z - 0.5f * dt * w1;
    
    // Stage 2
    float u2 = 0.0f;
    if (x1 > 0.5f && x1 < N - 0.5f) {
        int ix_l = (int)(x1 - 0.5f);
        int ix_r = (int)(x1 + 0.5f);
        ix_l = d_max(0, d_min(N, ix_l));
        ix_r = d_max(0, d_min(N, ix_r));
        u2 = 0.5f * (d_u[d_IXYZ(ix_l, (int)y1, (int)z1, N+1, M)] + d_u[d_IXYZ(ix_r, (int)y1, (int)z1, N+1, M)]);
    }
    
    float v2 = 0.0f;
    if (y1 > 0.5f && y1 < M - 0.5f) {
        int ix = (int)x1;
        int iy = (int)y1;
        int iz = (int)z1;
        v2 = 0.25f * (d_v[d_IXYZ(d_max(0, ix-1), iy, iz, N, M+1)] + d_v[d_IXYZ(d_min(N-1, ix), iy, iz, N, M+1)] + 
                      d_v[d_IXYZ(d_max(0, ix-1), iy+1, iz, N, M+1)] + d_v[d_IXYZ(d_min(N-1, ix), iy+1, iz, N, M+1)]);
    }
    
    float w2 = 0.0f;
    if (z1 > 0.5f && z1 < L - 0.5f) {
        int ix = (int)x1;
        int iy = (int)y1;
        int iz = (int)z1;
        w2 = 0.25f * (d_w[d_IXYZ(d_max(0, ix-1), iy, iz, N, M)] + d_w[d_IXYZ(d_min(N-1, ix), iy, iz, N, M)] + 
                      d_w[d_IXYZ(d_max(0, ix-1), iy, iz+1, N, M)] + d_w[d_IXYZ(d_min(N-1, ix), iy, iz+1, N, M)]);
    }
    
    float x2 = x - 0.75f * dt * u2;
    float y2 = y - 0.75f * dt * v2;
    float z2 = z - 0.75f * dt * w2;
    
    // Stage 3
    float u3 = 0.0f;
    if (x2 > 0.5f && x2 < N - 0.5f) {
        int ix_l = (int)(x2 - 0.5f);
        int ix_r = (int)(x2 + 0.5f);
        ix_l = d_max(0, d_min(N, ix_l));
        ix_r = d_max(0, d_min(N, ix_r));
        u3 = 0.5f * (d_u[d_IXYZ(ix_l, (int)y2, (int)z2, N+1, M)] + d_u[d_IXYZ(ix_r, (int)y2, (int)z2, N+1, M)]);
    }
    
    float v3 = 0.0f;
    if (y2 > 0.5f && y2 < M - 0.5f) {
        int ix = (int)x2;
        int iy = (int)y2;
        int iz = (int)z2;
        v3 = 0.25f * (d_v[d_IXYZ(d_max(0, ix-1), iy, iz, N, M+1)] + d_v[d_IXYZ(d_min(N-1, ix), iy, iz, N, M+1)] + 
                      d_v[d_IXYZ(d_max(0, ix-1), iy+1, iz, N, M+1)] + d_v[d_IXYZ(d_min(N-1, ix), iy+1, iz, N, M+1)]);
    }
    
    float w3 = 0.0f;
    if (z2 > 0.5f && z2 < L - 0.5f) {
        int ix = (int)x2;
        int iy = (int)y2;
        int iz = (int)z2;
        w3 = 0.25f * (d_w[d_IXYZ(d_max(0, ix-1), iy, iz, N, M)] + d_w[d_IXYZ(d_min(N-1, ix), iy, iz, N, M)] + 
                      d_w[d_IXYZ(d_max(0, ix-1), iy, iz+1, N, M)] + d_w[d_IXYZ(d_min(N-1, ix), iy, iz+1, N, M)]);
    }
    
    // Final position
    back_x = x - dt * ((2.0f/9.0f) * u1 + (1.0f/3.0f) * u2 + (4.0f/9.0f) * u3);
    back_y = y - dt * ((2.0f/9.0f) * v1 + (1.0f/3.0f) * v2 + (4.0f/9.0f) * v3);
    back_z = z - dt * ((2.0f/9.0f) * w1 + (1.0f/3.0f) * w2 + (4.0f/9.0f) * w3);
}

__device__ inline void d_backtrace_v_3d(float* d_u, float* d_v, float* d_w, int N, int M, int L, 
                                        float x, float y, float z, float dt,
                                        float& back_x, float& back_y, float& back_z) {
    // RK3 integration for v component at position (x+0.5, y, z+0.5)
    // Stage 1
    float u1 = 0.0f;
    if (x > 0.5f && x < N - 0.5f) {
        int ix = (int)x;
        int iy = (int)y;
        int iz = (int)z;
        u1 = 0.25f * (d_u[d_IXYZ(ix, d_max(0, iy-1), iz, N+1, M)] + d_u[d_IXYZ(ix+1, d_max(0, iy-1), iz, N+1, M)] + 
                      d_u[d_IXYZ(ix, d_min(M-1, iy), iz, N+1, M)] + d_u[d_IXYZ(ix+1, d_min(M-1, iy), iz, N+1, M)]);
    }
    
    float v1 = 0.0f;
    if (y > 0.5f && y < M - 0.5f) {
        int iy_l = (int)(y - 0.5f);
        int iy_r = (int)(y + 0.5f);
        iy_l = d_max(0, d_min(M, iy_l));
        iy_r = d_max(0, d_min(M, iy_r));
        v1 = 0.5f * (d_v[d_IXYZ((int)x, iy_l, (int)z, N, M+1)] + d_v[d_IXYZ((int)x, iy_r, (int)z, N, M+1)]);
    }
    
    float w1 = 0.0f;
    if (z > 0.5f && z < L - 0.5f) {
        int ix = (int)x;
        int iy = (int)y;
        int iz = (int)z;
        w1 = 0.25f * (d_w[d_IXYZ(ix, d_max(0, iy-1), iz, N, M)] + d_w[d_IXYZ(ix, d_min(M-1, iy), iz, N, M)] + 
                      d_w[d_IXYZ(ix, d_max(0, iy-1), iz+1, N, M)] + d_w[d_IXYZ(ix, d_min(M-1, iy), iz+1, N, M)]);
    }
    
    float x1 = x - 0.5f * dt * u1;
    float y1 = y - 0.5f * dt * v1;
    float z1 = z - 0.5f * dt * w1;
    
    // Stage 2
    float u2 = 0.0f;
    if (x1 > 0.5f && x1 < N - 0.5f) {
        int ix = (int)x1;
        int iy = (int)y1;
        int iz = (int)z1;
        u2 = 0.25f * (d_u[d_IXYZ(ix, d_max(0, iy-1), iz, N+1, M)] + d_u[d_IXYZ(ix+1, d_max(0, iy-1), iz, N+1, M)] + 
                      d_u[d_IXYZ(ix, d_min(M-1, iy), iz, N+1, M)] + d_u[d_IXYZ(ix+1, d_min(M-1, iy), iz, N+1, M)]);
    }
    
    float v2 = 0.0f;
    if (y1 > 0.5f && y1 < M - 0.5f) {
        int iy_l = (int)(y1 - 0.5f);
        int iy_r = (int)(y1 + 0.5f);
        iy_l = d_max(0, d_min(M, iy_l));
        iy_r = d_max(0, d_min(M, iy_r));
        v2 = 0.5f * (d_v[d_IXYZ((int)x1, iy_l, (int)z1, N, M+1)] + d_v[d_IXYZ((int)x1, iy_r, (int)z1, N, M+1)]);
    }
    
    float w2 = 0.0f;
    if (z1 > 0.5f && z1 < L - 0.5f) {
        int ix = (int)x1;
        int iy = (int)y1;
        int iz = (int)z1;
        w2 = 0.25f * (d_w[d_IXYZ(ix, d_max(0, iy-1), iz, N, M)] + d_w[d_IXYZ(ix, d_min(M-1, iy), iz, N, M)] + 
                      d_w[d_IXYZ(ix, d_max(0, iy-1), iz+1, N, M)] + d_w[d_IXYZ(ix, d_min(M-1, iy), iz+1, N, M)]);
    }
    
    float x2 = x - 0.75f * dt * u2;
    float y2 = y - 0.75f * dt * v2;
    float z2 = z - 0.75f * dt * w2;
    
    // Stage 3
    float u3 = 0.0f;
    if (x2 > 0.5f && x2 < N - 0.5f) {
        int ix = (int)x2;
        int iy = (int)y2;
        int iz = (int)z2;
        u3 = 0.25f * (d_u[d_IXYZ(ix, d_max(0, iy-1), iz, N+1, M)] + d_u[d_IXYZ(ix+1, d_max(0, iy-1), iz, N+1, M)] + 
                      d_u[d_IXYZ(ix, d_min(M-1, iy), iz, N+1, M)] + d_u[d_IXYZ(ix+1, d_min(M-1, iy), iz, N+1, M)]);
    }
    
    float v3 = 0.0f;
    if (y2 > 0.5f && y2 < M - 0.5f) {
        int iy_l = (int)(y2 - 0.5f);
        int iy_r = (int)(y2 + 0.5f);
        iy_l = d_max(0, d_min(M, iy_l));
        iy_r = d_max(0, d_min(M, iy_r));
        v3 = 0.5f * (d_v[d_IXYZ((int)x2, iy_l, (int)z2, N, M+1)] + d_v[d_IXYZ((int)x2, iy_r, (int)z2, N, M+1)]);
    }
    
    float w3 = 0.0f;
    if (z2 > 0.5f && z2 < L - 0.5f) {
        int ix = (int)x2;
        int iy = (int)y2;
        int iz = (int)z2;
        w3 = 0.25f * (d_w[d_IXYZ(ix, d_max(0, iy-1), iz, N, M)] + d_w[d_IXYZ(ix, d_min(M-1, iy), iz, N, M)] + 
                      d_w[d_IXYZ(ix, d_max(0, iy-1), iz+1, N, M)] + d_w[d_IXYZ(ix, d_min(M-1, iy), iz+1, N, M)]);
    }
    
    // Final position
    back_x = x - dt * ((2.0f/9.0f) * u1 + (1.0f/3.0f) * u2 + (4.0f/9.0f) * u3);
    back_y = y - dt * ((2.0f/9.0f) * v1 + (1.0f/3.0f) * v2 + (4.0f/9.0f) * v3);
    back_z = z - dt * ((2.0f/9.0f) * w1 + (1.0f/3.0f) * w2 + (4.0f/9.0f) * w3);
}

__device__ inline void d_backtrace_w_3d(float* d_u, float* d_v, float* d_w, int N, int M, int L, 
                                        float x, float y, float z, float dt,
                                        float& back_x, float& back_y, float& back_z) {
    // RK3 integration for w component at position (x+0.5, y+0.5, z)
    // Stage 1
    float u1 = 0.0f;
    if (x > 0.5f && x < N - 0.5f) {
        int ix = (int)x;
        int iy = (int)y;
        int iz = (int)z;
        u1 = 0.25f * (d_u[d_IXYZ(ix, iy, d_max(0, iz-1), N+1, M)] + d_u[d_IXYZ(ix+1, iy, d_max(0, iz-1), N+1, M)] + 
                      d_u[d_IXYZ(ix, iy, d_min(L-1, iz), N+1, M)] + d_u[d_IXYZ(ix+1, iy, d_min(L-1, iz), N+1, M)]);
    }
    
    float v1 = 0.0f;
    if (y > 0.5f && y < M - 0.5f) {
        int ix = (int)x;
        int iy = (int)y;
        int iz = (int)z;
        v1 = 0.25f * (d_v[d_IXYZ(ix, iy, d_max(0, iz-1), N, M+1)] + d_v[d_IXYZ(ix, iy+1, d_max(0, iz-1), N, M+1)] + 
                      d_v[d_IXYZ(ix, iy, d_min(L-1, iz), N, M+1)] + d_v[d_IXYZ(ix, iy+1, d_min(L-1, iz), N, M+1)]);
    }
    
    float w1 = 0.0f;
    if (z > 0.5f && z < L - 0.5f) {
        int iz_l = (int)(z - 0.5f);
        int iz_r = (int)(z + 0.5f);
        iz_l = d_max(0, d_min(L, iz_l));
        iz_r = d_max(0, d_min(L, iz_r));
        w1 = 0.5f * (d_w[d_IXYZ((int)x, (int)y, iz_l, N, M)] + d_w[d_IXYZ((int)x, (int)y, iz_r, N, M)]);
    }
    
    float x1 = x - 0.5f * dt * u1;
    float y1 = y - 0.5f * dt * v1;
    float z1 = z - 0.5f * dt * w1;
    
    // Stage 2
    float u2 = 0.0f;
    if (x1 > 0.5f && x1 < N - 0.5f) {
        int ix = (int)x1;
        int iy = (int)y1;
        int iz = (int)z1;
        u2 = 0.25f * (d_u[d_IXYZ(ix, iy, d_max(0, iz-1), N+1, M)] + d_u[d_IXYZ(ix+1, iy, d_max(0, iz-1), N+1, M)] + 
                      d_u[d_IXYZ(ix, iy, d_min(L-1, iz), N+1, M)] + d_u[d_IXYZ(ix+1, iy, d_min(L-1, iz), N+1, M)]);
    }
    
    float v2 = 0.0f;
    if (y1 > 0.5f && y1 < M - 0.5f) {
        int ix = (int)x1;
        int iy = (int)y1;
        int iz = (int)z1;
        v2 = 0.25f * (d_v[d_IXYZ(ix, iy, d_max(0, iz-1), N, M+1)] + d_v[d_IXYZ(ix, iy+1, d_max(0, iz-1), N, M+1)] + 
                      d_v[d_IXYZ(ix, iy, d_min(L-1, iz), N, M+1)] + d_v[d_IXYZ(ix, iy+1, d_min(L-1, iz), N, M+1)]);
    }
    
    float w2 = 0.0f;
    if (z1 > 0.5f && z1 < L - 0.5f) {
        int iz_l = (int)(z1 - 0.5f);
        int iz_r = (int)(z1 + 0.5f);
        iz_l = d_max(0, d_min(L, iz_l));
        iz_r = d_max(0, d_min(L, iz_r));
        w2 = 0.5f * (d_w[d_IXYZ((int)x1, (int)y1, iz_l, N, M)] + d_w[d_IXYZ((int)x1, (int)y1, iz_r, N, M)]);
    }
    
    float x2 = x - 0.75f * dt * u2;
    float y2 = y - 0.75f * dt * v2;
    float z2 = z - 0.75f * dt * w2;
    
    // Stage 3
    float u3 = 0.0f;
    if (x2 > 0.5f && x2 < N - 0.5f) {
        int ix = (int)x2;
        int iy = (int)y2;
        int iz = (int)z2;
        u3 = 0.25f * (d_u[d_IXYZ(ix, iy, d_max(0, iz-1), N+1, M)] + d_u[d_IXYZ(ix+1, iy, d_max(0, iz-1), N+1, M)] + 
                      d_u[d_IXYZ(ix, iy, d_min(L-1, iz), N+1, M)] + d_u[d_IXYZ(ix+1, iy, d_min(L-1, iz), N+1, M)]);
    }
    
    float v3 = 0.0f;
    if (y2 > 0.5f && y2 < M - 0.5f) {
        int ix = (int)x2;
        int iy = (int)y2;
        int iz = (int)z2;
        v3 = 0.25f * (d_v[d_IXYZ(ix, iy, d_max(0, iz-1), N, M+1)] + d_v[d_IXYZ(ix, iy+1, d_max(0, iz-1), N, M+1)] + 
                      d_v[d_IXYZ(ix, iy, d_min(L-1, iz), N, M+1)] + d_v[d_IXYZ(ix, iy+1, d_min(L-1, iz), N, M+1)]);
    }
    
    float w3 = 0.0f;
    if (z2 > 0.5f && z2 < L - 0.5f) {
        int iz_l = (int)(z2 - 0.5f);
        int iz_r = (int)(z2 + 0.5f);
        iz_l = d_max(0, d_min(L, iz_l));
        iz_r = d_max(0, d_min(L, iz_r));
        w3 = 0.5f * (d_w[d_IXYZ((int)x2, (int)y2, iz_l, N, M)] + d_w[d_IXYZ((int)x2, (int)y2, iz_r, N, M)]);
    }
    
    // Final position
    back_x = x - dt * ((2.0f/9.0f) * u1 + (1.0f/3.0f) * u2 + (4.0f/9.0f) * u3);
    back_y = y - dt * ((2.0f/9.0f) * v1 + (1.0f/3.0f) * v2 + (4.0f/9.0f) * v3);
    back_z = z - dt * ((2.0f/9.0f) * w1 + (1.0f/3.0f) * w2 + (4.0f/9.0f) * w3);
}

// Diffusion kernels
__global__ void diffuse_u_kernel(float* d_u, float* d_u_temp, float viscosity, float dt,
                                 int width, int height, int depth) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (i >= width + 1 || j >= height || k >= depth) return;
    
    int idx = d_IXYZ(i, j, k, width + 1, height);
    
    // Skip boundaries at i=0 and i=width
    if (i == 0 || i == width) {
        d_u_temp[idx] = 0.0f;  // Boundary condition
        return;
    }
    
    float dx = 1.0f;
    float coeff = viscosity * dt / (dx * dx);
    float u_center = d_u[idx];
    
    // 6-point stencil for 3D Laplacian
    float u_left  = d_u[d_IXYZ(i - 1, j, k, width + 1, height)];
    float u_right = d_u[d_IXYZ(i + 1, j, k, width + 1, height)];
    float u_down  = (j > 0)        ? d_u[d_IXYZ(i, j - 1, k, width + 1, height)] : u_center;
    float u_up    = (j < height - 1) ? d_u[d_IXYZ(i, j + 1, k, width + 1, height)] : u_center;
    float u_back  = (k > 0)        ? d_u[d_IXYZ(i, j, k - 1, width + 1, height)] : u_center;
    float u_front = (k < depth - 1) ? d_u[d_IXYZ(i, j, k + 1, width + 1, height)] : u_center;
    
    float lap = u_left + u_right + u_down + u_up + u_back + u_front - 6.0f * u_center;
    d_u_temp[idx] = u_center + coeff * lap;
}

__global__ void diffuse_v_kernel(float* d_v, float* d_v_temp, float viscosity, float dt,
                                 int width, int height, int depth) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (i >= width || j >= height + 1 || k >= depth) return;
    
    int idx = d_IXYZ(i, j, k, width, height + 1);
    
    // Skip boundaries at j=0 and j=height
    if (j == 0 || j == height) {
        d_v_temp[idx] = 0.0f;  // Boundary condition
        return;
    }
    
    float dx = 1.0f;
    float coeff = viscosity * dt / (dx * dx);
    float v_center = d_v[idx];
    
    // 6-point stencil for 3D Laplacian
    float v_left  = (i > 0)        ? d_v[d_IXYZ(i - 1, j, k, width, height + 1)] : v_center;
    float v_right = (i < width - 1) ? d_v[d_IXYZ(i + 1, j, k, width, height + 1)] : v_center;
    float v_down  = d_v[d_IXYZ(i, j - 1, k, width, height + 1)];
    float v_up    = d_v[d_IXYZ(i, j + 1, k, width, height + 1)];
    float v_back  = (k > 0)        ? d_v[d_IXYZ(i, j, k - 1, width, height + 1)] : v_center;
    float v_front = (k < depth - 1) ? d_v[d_IXYZ(i, j, k + 1, width, height + 1)] : v_center;
    
    float lap = v_left + v_right + v_down + v_up + v_back + v_front - 6.0f * v_center;
    d_v_temp[idx] = v_center + coeff * lap;
}

__global__ void diffuse_w_kernel(float* d_w, float* d_w_temp, float viscosity, float dt,
                                 int width, int height, int depth) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (i >= width || j >= height || k >= depth + 1) return;
    
    int idx = d_IXYZ(i, j, k, width, height);
    
    // Skip boundaries at k=0 and k=depth
    if (k == 0 || k == depth) {
        d_w_temp[idx] = 0.0f;  // Boundary condition
        return;
    }
    
    float dx = 1.0f;
    float coeff = viscosity * dt / (dx * dx);
    float w_center = d_w[idx];
    
    // 6-point stencil for 3D Laplacian
    float w_left  = (i > 0)        ? d_w[d_IXYZ(i - 1, j, k, width, height)] : w_center;
    float w_right = (i < width - 1) ? d_w[d_IXYZ(i + 1, j, k, width, height)] : w_center;
    float w_down  = (j > 0)        ? d_w[d_IXYZ(i, j - 1, k, width, height)] : w_center;
    float w_up    = (j < height - 1) ? d_w[d_IXYZ(i, j + 1, k, width, height)] : w_center;
    float w_back  = d_w[d_IXYZ(i, j, k - 1, width, height)];
    float w_front = d_w[d_IXYZ(i, j, k + 1, width, height)];
    
    float lap = w_left + w_right + w_down + w_up + w_back + w_front - 6.0f * w_center;
    d_w_temp[idx] = w_center + coeff * lap;
}

// MacCormack combination kernels with clamp extrema
__global__ void maccormack_combine_u_kernel(float* d_u_pred, float* d_u_corr, float* d_u_orig, float* d_u_result,
                                           int width, int height, int depth) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (i >= width + 1 || j >= height || k >= depth) return;
    
    int idx = d_IXYZ(i, j, k, width + 1, height);
    
    // MacCormack combination: result = pred + 0.5 * (orig - corr)
    float maccormack_result = d_u_pred[idx] + 0.5f * (d_u_orig[idx] - d_u_corr[idx]);
    
    // Clamp extrema: sample 8 corner values around the traced position for u component
    // Current position (u is at face centers in x direction)
    float curr_x = (float)i;
    float curr_y = (float)j + 0.5f;
    float curr_z = (float)k + 0.5f;
    
    // Sample the 8 corners of the cube containing the current position
    int i0 = max(0, min(width, (int)curr_x));
    int i1 = max(0, min(width, i0 + 1));
    int j0 = max(0, min(height-1, (int)(curr_y - 0.5f)));
    int j1 = max(0, min(height-1, j0 + 1));
    int k0 = max(0, min(depth-1, (int)(curr_z - 0.5f)));
    int k1 = max(0, min(depth-1, k0 + 1));
    
    float v000 = d_u_orig[d_IXYZ(i0, j0, k0, width + 1, height)];
    float v001 = d_u_orig[d_IXYZ(i0, j0, k1, width + 1, height)];
    float v010 = d_u_orig[d_IXYZ(i0, j1, k0, width + 1, height)];
    float v011 = d_u_orig[d_IXYZ(i0, j1, k1, width + 1, height)];
    float v100 = d_u_orig[d_IXYZ(i1, j0, k0, width + 1, height)];
    float v101 = d_u_orig[d_IXYZ(i1, j0, k1, width + 1, height)];
    float v110 = d_u_orig[d_IXYZ(i1, j1, k0, width + 1, height)];
    float v111 = d_u_orig[d_IXYZ(i1, j1, k1, width + 1, height)];
    
    float min_value = fminf(v000, fminf(v001, fminf(v010, fminf(v011, fminf(v100, fminf(v101, fminf(v110, v111)))))));
    float max_value = fmaxf(v000, fmaxf(v001, fmaxf(v010, fmaxf(v011, fmaxf(v100, fmaxf(v101, fmaxf(v110, v111)))))));
    
    // If MacCormack result is outside the extrema range, use semi-Lagrangian result instead
    if (maccormack_result < min_value || maccormack_result > max_value) {
        d_u_result[idx] = d_u_pred[idx];  // Fall back to semi-Lagrangian result
    } else {
        d_u_result[idx] = maccormack_result;
    }
}

__global__ void maccormack_combine_v_kernel(float* d_v_pred, float* d_v_corr, float* d_v_orig, float* d_v_result,
                                           int width, int height, int depth) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (i >= width || j >= height + 1 || k >= depth) return;
    
    int idx = d_IXYZ(i, j, k, width, height + 1);
    
    // MacCormack combination: result = pred + 0.5 * (orig - corr)
    float maccormack_result = d_v_pred[idx] + 0.5f * (d_v_orig[idx] - d_v_corr[idx]);
    
    // Clamp extrema: sample 8 corner values around the traced position for v component
    // Current position (v is at face centers in y direction)
    float curr_x = (float)i + 0.5f;
    float curr_y = (float)j;
    float curr_z = (float)k + 0.5f;
    
    // Sample the 8 corners of the cube containing the current position
    int i0 = max(0, min(width-1, (int)(curr_x - 0.5f)));
    int i1 = max(0, min(width-1, i0 + 1));
    int j0 = max(0, min(height, (int)curr_y));
    int j1 = max(0, min(height, j0 + 1));
    int k0 = max(0, min(depth-1, (int)(curr_z - 0.5f)));
    int k1 = max(0, min(depth-1, k0 + 1));
    
    float v000 = d_v_orig[d_IXYZ(i0, j0, k0, width, height + 1)];
    float v001 = d_v_orig[d_IXYZ(i0, j0, k1, width, height + 1)];
    float v010 = d_v_orig[d_IXYZ(i0, j1, k0, width, height + 1)];
    float v011 = d_v_orig[d_IXYZ(i0, j1, k1, width, height + 1)];
    float v100 = d_v_orig[d_IXYZ(i1, j0, k0, width, height + 1)];
    float v101 = d_v_orig[d_IXYZ(i1, j0, k1, width, height + 1)];
    float v110 = d_v_orig[d_IXYZ(i1, j1, k0, width, height + 1)];
    float v111 = d_v_orig[d_IXYZ(i1, j1, k1, width, height + 1)];
    
    float min_value = fminf(v000, fminf(v001, fminf(v010, fminf(v011, fminf(v100, fminf(v101, fminf(v110, v111)))))));
    float max_value = fmaxf(v000, fmaxf(v001, fmaxf(v010, fmaxf(v011, fmaxf(v100, fmaxf(v101, fmaxf(v110, v111)))))));
    
    // If MacCormack result is outside the extrema range, use semi-Lagrangian result instead
    if (maccormack_result < min_value || maccormack_result > max_value) {
        d_v_result[idx] = d_v_pred[idx];  // Fall back to semi-Lagrangian result
    } else {
        d_v_result[idx] = maccormack_result;
    }
}

__global__ void maccormack_combine_w_kernel(float* d_w_pred, float* d_w_corr, float* d_w_orig, float* d_w_result,
                                           int width, int height, int depth) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (i >= width || j >= height || k >= depth + 1) return;
    
    int idx = d_IXYZ(i, j, k, width, height);
    
    // MacCormack combination: result = pred + 0.5 * (orig - corr)
    float maccormack_result = d_w_pred[idx] + 0.5f * (d_w_orig[idx] - d_w_corr[idx]);
    
    // Clamp extrema: sample 8 corner values around the traced position for w component
    // Current position (w is at face centers in z direction)
    float curr_x = (float)i + 0.5f;
    float curr_y = (float)j + 0.5f;
    float curr_z = (float)k;
    
    // Sample the 8 corners of the cube containing the current position
    int i0 = max(0, min(width-1, (int)(curr_x - 0.5f)));
    int i1 = max(0, min(width-1, i0 + 1));
    int j0 = max(0, min(height-1, (int)(curr_y - 0.5f)));
    int j1 = max(0, min(height-1, j0 + 1));
    int k0 = max(0, min(depth, (int)curr_z));
    int k1 = max(0, min(depth, k0 + 1));
    
    float v000 = d_w_orig[d_IXYZ(i0, j0, k0, width, height)];
    float v001 = d_w_orig[d_IXYZ(i0, j0, k1, width, height)];
    float v010 = d_w_orig[d_IXYZ(i0, j1, k0, width, height)];
    float v011 = d_w_orig[d_IXYZ(i0, j1, k1, width, height)];
    float v100 = d_w_orig[d_IXYZ(i1, j0, k0, width, height)];
    float v101 = d_w_orig[d_IXYZ(i1, j0, k1, width, height)];
    float v110 = d_w_orig[d_IXYZ(i1, j1, k0, width, height)];
    float v111 = d_w_orig[d_IXYZ(i1, j1, k1, width, height)];
    
    float min_value = fminf(v000, fminf(v001, fminf(v010, fminf(v011, fminf(v100, fminf(v101, fminf(v110, v111)))))));
    float max_value = fmaxf(v000, fmaxf(v001, fmaxf(v010, fmaxf(v011, fmaxf(v100, fmaxf(v101, fmaxf(v110, v111)))))));
    
    // If MacCormack result is outside the extrema range, use semi-Lagrangian result instead
    if (maccormack_result < min_value || maccormack_result > max_value) {
        d_w_result[idx] = d_w_pred[idx];  // Fall back to semi-Lagrangian result
    } else {
        d_w_result[idx] = maccormack_result;
    }
}

#endif // CUDA_UTILS_CUH
