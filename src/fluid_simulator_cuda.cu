#include "fluid_simulator_cuda.h"
#include "cuda_utils.cuh"
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <stdio.h>
#include <vector>
#include <algorithm>

// Memory management functions
void cuda_allocate_memory(float** d_u, float** d_v, float** d_w,
                         float** d_u_temp, float** d_v_temp, float** d_w_temp,
                         float** d_pressure, float** d_pressure_temp,
                         float** d_dye, float** d_dye_temp,
                         float** d_divergence,
                         int width, int height, int depth) {
    
    int u_size = (width + 1) * height * depth * sizeof(float);
    int v_size = width * (height + 1) * depth * sizeof(float);
    int w_size = width * height * (depth + 1) * sizeof(float);
    int p_size = width * height * depth * sizeof(float);
    
    CUDA_CHECK(cudaMalloc(d_u, u_size));
    CUDA_CHECK(cudaMalloc(d_v, v_size));
    CUDA_CHECK(cudaMalloc(d_w, w_size));
    CUDA_CHECK(cudaMalloc(d_u_temp, u_size));
    CUDA_CHECK(cudaMalloc(d_v_temp, v_size));
    CUDA_CHECK(cudaMalloc(d_w_temp, w_size));
    CUDA_CHECK(cudaMalloc(d_pressure, p_size));
    CUDA_CHECK(cudaMalloc(d_pressure_temp, p_size));
    CUDA_CHECK(cudaMalloc(d_dye, p_size));
    CUDA_CHECK(cudaMalloc(d_dye_temp, p_size));
    CUDA_CHECK(cudaMalloc(d_divergence, p_size));
}

void cuda_free_memory(float* d_u, float* d_v, float* d_w,
                     float* d_u_temp, float* d_v_temp, float* d_w_temp,
                     float* d_pressure, float* d_pressure_temp,
                     float* d_dye, float* d_dye_temp,
                     float* d_divergence) {
    
    CUDA_CHECK(cudaFree(d_u));
    CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_u_temp));
    CUDA_CHECK(cudaFree(d_v_temp));
    CUDA_CHECK(cudaFree(d_w_temp));
    CUDA_CHECK(cudaFree(d_pressure));
    CUDA_CHECK(cudaFree(d_pressure_temp));
    CUDA_CHECK(cudaFree(d_dye));
    CUDA_CHECK(cudaFree(d_dye_temp));
    CUDA_CHECK(cudaFree(d_divergence));
}

// Data transfer functions
void cuda_copy_to_device(const std::vector<float>& h_u, const std::vector<float>& h_v, const std::vector<float>& h_w,
                        const std::vector<float>& h_pressure, const std::vector<float>& h_dye,
                        float* d_u, float* d_v, float* d_w,
                        float* d_pressure, float* d_dye,
                        int width, int height, int depth) {
    
    int u_size = (width + 1) * height * depth * sizeof(float);
    int v_size = width * (height + 1) * depth * sizeof(float);
    int w_size = width * height * (depth + 1) * sizeof(float);
    int p_size = width * height * depth * sizeof(float);
    
    CUDA_CHECK(cudaMemcpy(d_u, h_u.data(), u_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), v_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), w_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pressure, h_pressure.data(), p_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dye, h_dye.data(), p_size, cudaMemcpyHostToDevice));
}

void cuda_copy_to_host(std::vector<float>& h_u, std::vector<float>& h_v, std::vector<float>& h_w,
                      std::vector<float>& h_pressure, std::vector<float>& h_dye,
                      float* d_u, float* d_v, float* d_w,
                      float* d_pressure, float* d_dye,
                      int width, int height, int depth) {
    
    int u_size = (width + 1) * height * depth * sizeof(float);
    int v_size = width * (height + 1) * depth * sizeof(float);
    int w_size = width * height * (depth + 1) * sizeof(float);
    int p_size = width * height * depth * sizeof(float);
    
    CUDA_CHECK(cudaMemcpy(h_u.data(), d_u, u_size, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_v.data(), d_v, v_size, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_w.data(), d_w, w_size, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_pressure.data(), d_pressure, p_size, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_dye.data(), d_dye, p_size, cudaMemcpyDeviceToHost));
}

// CUDA kernels
__global__ void apply_forces_kernel(float* d_v, float dt, bool enable_gravity, int width, int height, int depth) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (i >= width || j >= height + 1 || k >= depth) return;
    
    int idx = d_IXYZ(i, j, k, width, height + 1);
    
    if (enable_gravity) {
        d_v[idx] += -9.8f * dt; // Apply gravity in negative Y direction
    }
}

// Compute vorticity ω = ∇ × u
__global__ void compute_vorticity_kernel(float* d_u, float* d_v, float* d_w,
                                        float* d_vort_x, float* d_vort_y, float* d_vort_z,
                                        float h, int width, int height, int depth) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (i >= width || j >= height || k >= depth) return;
    
    int idx = d_IXYZ(i, j, k, width, height);
    
    // Compute vorticity components using central differences
    // ω_x = ∂w/∂y - ∂v/∂z
    float dw_dy = 0.0f, dv_dz = 0.0f;
    if (j > 0 && j < height - 1) {
        int idx_yp = d_IXYZ(i, j+1, k, width, height+1);
        int idx_yn = d_IXYZ(i, j-1, k, width, height+1);
        dw_dy = (d_w[d_IXYZ(i, j+1, k, width, height)] - d_w[d_IXYZ(i, j-1, k, width, height)]) / (2.0f * h);
    }
    if (k > 0 && k < depth - 1) {
        dv_dz = (d_v[d_IXYZ(i, j, k+1, width, height+1)] - d_v[d_IXYZ(i, j, k-1, width, height+1)]) / (2.0f * h);
    }
    d_vort_x[idx] = dw_dy - dv_dz;
    
    // ω_y = ∂u/∂z - ∂w/∂x
    float du_dz = 0.0f, dw_dx = 0.0f;
    if (k > 0 && k < depth - 1) {
        du_dz = (d_u[d_IXYZ(i, j, k+1, width+1, height)] - d_u[d_IXYZ(i, j, k-1, width+1, height)]) / (2.0f * h);
    }
    if (i > 0 && i < width - 1) {
        dw_dx = (d_w[d_IXYZ(i+1, j, k, width, height)] - d_w[d_IXYZ(i-1, j, k, width, height)]) / (2.0f * h);
    }
    d_vort_y[idx] = du_dz - dw_dx;
    
    // ω_z = ∂v/∂x - ∂u/∂y
    float dv_dx = 0.0f, du_dy = 0.0f;
    if (i > 0 && i < width - 1) {
        dv_dx = (d_v[d_IXYZ(i+1, j, k, width, height+1)] - d_v[d_IXYZ(i-1, j, k, width, height+1)]) / (2.0f * h);
    }
    if (j > 0 && j < height - 1) {
        du_dy = (d_u[d_IXYZ(i, j+1, k, width+1, height)] - d_u[d_IXYZ(i, j-1, k, width+1, height)]) / (2.0f * h);
    }
    d_vort_z[idx] = dv_dx - du_dy;
}

// Compute vorticity magnitude |ω|
__global__ void compute_vorticity_magnitude_kernel(float* d_vort_x, float* d_vort_y, float* d_vort_z,
                                                  float* d_vort_mag, int width, int height, int depth) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (i >= width || j >= height || k >= depth) return;
    
    int idx = d_IXYZ(i, j, k, width, height);
    
    float wx = d_vort_x[idx];
    float wy = d_vort_y[idx];
    float wz = d_vort_z[idx];
    
    d_vort_mag[idx] = sqrtf(wx*wx + wy*wy + wz*wz);
}

// Compute gradient of vorticity magnitude η = ∇|ω|
__global__ void compute_vorticity_gradient_kernel(float* d_vort_mag,
                                                 float* d_eta_x, float* d_eta_y, float* d_eta_z,
                                                 float h, int width, int height, int depth) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (i >= width || j >= height || k >= depth) return;
    
    int idx = d_IXYZ(i, j, k, width, height);
    
    // Compute gradient of vorticity magnitude using central differences
    float dvm_dx = 0.0f, dvm_dy = 0.0f, dvm_dz = 0.0f;
    
    if (i > 0 && i < width - 1) {
        int idx_xp = d_IXYZ(i+1, j, k, width, height);
        int idx_xn = d_IXYZ(i-1, j, k, width, height);
        dvm_dx = (d_vort_mag[idx_xp] - d_vort_mag[idx_xn]) / (2.0f * h);
    }
    
    if (j > 0 && j < height - 1) {
        int idx_yp = d_IXYZ(i, j+1, k, width, height);
        int idx_yn = d_IXYZ(i, j-1, k, width, height);
        dvm_dy = (d_vort_mag[idx_yp] - d_vort_mag[idx_yn]) / (2.0f * h);
    }
    
    if (k > 0 && k < depth - 1) {
        int idx_zp = d_IXYZ(i, j, k+1, width, height);
        int idx_zn = d_IXYZ(i, j, k-1, width, height);
        dvm_dz = (d_vort_mag[idx_zp] - d_vort_mag[idx_zn]) / (2.0f * h);
    }
    
    d_eta_x[idx] = dvm_dx;
    d_eta_y[idx] = dvm_dy;
    d_eta_z[idx] = dvm_dz;
}

// Compute vorticity confinement force f_conf = ε h (N × ω)
__global__ void compute_vorticity_force_kernel(float* d_vort_x, float* d_vort_y, float* d_vort_z,
                                              float* d_eta_x, float* d_eta_y, float* d_eta_z,
                                              float* d_force_x, float* d_force_y, float* d_force_z,
                                              float epsilon, float h, int width, int height, int depth) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (i >= width || j >= height || k >= depth) return;
    
    int idx = d_IXYZ(i, j, k, width, height);
    
    float eta_x = d_eta_x[idx];
    float eta_y = d_eta_y[idx];
    float eta_z = d_eta_z[idx];
    
    // Normalize η to get N = η/|η|
    float eta_mag = sqrtf(eta_x*eta_x + eta_y*eta_y + eta_z*eta_z);
    if (eta_mag < 1e-6f) {
        d_force_x[idx] = 0.0f;
        d_force_y[idx] = 0.0f;
        d_force_z[idx] = 0.0f;
        return;
    }
    
    float nx = eta_x / eta_mag;
    float ny = eta_y / eta_mag;
    float nz = eta_z / eta_mag;
    
    float wx = d_vort_x[idx];
    float wy = d_vort_y[idx];
    float wz = d_vort_z[idx];
    
    // Compute cross product N × ω
    float cross_x = ny * wz - nz * wy;
    float cross_y = nz * wx - nx * wz;
    float cross_z = nx * wy - ny * wx;
    
    // Apply scaling factor ε h
    d_force_x[idx] = epsilon * h * cross_x;
    d_force_y[idx] = epsilon * h * cross_y;
    d_force_z[idx] = epsilon * h * cross_z;
}

// Apply vorticity confinement forces to velocity field
__global__ void apply_vorticity_force_kernel(float* d_u, float* d_v, float* d_w,
                                            float* d_force_x, float* d_force_y, float* d_force_z,
                                            float dt, int width, int height, int depth) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    
    // Apply forces to u component (staggered grid)
    if (i < width + 1 && j < height && k < depth) {
        int idx_u = d_IXYZ(i, j, k, width + 1, height);
        
        // Interpolate force from cell centers to u face centers
        float force_x = 0.0f;
        if (i > 0 && i < width) {
            int idx_c1 = d_IXYZ(i-1, j, k, width, height);
            int idx_c2 = d_IXYZ(i, j, k, width, height);
            force_x = 0.5f * (d_force_x[idx_c1] + d_force_x[idx_c2]);
        }
        d_u[idx_u] += force_x * dt;
    }
    
    // Apply forces to v component (staggered grid)
    if (i < width && j < height + 1 && k < depth) {
        int idx_v = d_IXYZ(i, j, k, width, height + 1);
        
        // Interpolate force from cell centers to v face centers
        float force_y = 0.0f;
        if (j > 0 && j < height) {
            int idx_c1 = d_IXYZ(i, j-1, k, width, height);
            int idx_c2 = d_IXYZ(i, j, k, width, height);
            force_y = 0.5f * (d_force_y[idx_c1] + d_force_y[idx_c2]);
        }
        d_v[idx_v] += force_y * dt;
    }
    
    // Apply forces to w component (staggered grid)
    if (i < width && j < height && k < depth + 1) {
        int idx_w = d_IXYZ(i, j, k, width, height);
        
        // Interpolate force from cell centers to w face centers
        float force_z = 0.0f;
        if (k > 0 && k < depth) {
            int idx_c1 = d_IXYZ(i, j, k-1, width, height);
            int idx_c2 = d_IXYZ(i, j, k, width, height);
            force_z = 0.5f * (d_force_z[idx_c1] + d_force_z[idx_c2]);
        }
        d_w[idx_w] += force_z * dt;
    }
}

__global__ void advect_u_kernel(float* d_u, float* d_v, float* d_w, float* d_u_temp, 
                                float dt, int width, int height, int depth) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (i >= width + 1 || j >= height || k >= depth) return;
    
    int idx = d_IXYZ(i, j, k, width + 1, height);
    
    // Boundary conditions for u component
    if (i == 0 || i == width) {
        d_u_temp[idx] = 0.0f;  // No-slip at left/right boundaries
        return;
    }
    
    // Current position (u is at face centers)
    float curr_x = (float)i;
    float curr_y = (float)j + 0.5f;
    float curr_z = (float)k + 0.5f;
    
    // RK3 backtrace (same as CPU version)
    float back_x, back_y, back_z;
    d_backtrace_u_3d(d_u, d_v, d_w, width, height, depth, curr_x, curr_y, curr_z, dt, back_x, back_y, back_z);
    
    // Clamp to grid bounds
    back_x = d_clamp(back_x, 0.0f, (float)width);
    back_y = d_clamp(back_y, 0.5f, (float)height - 0.5f);
    back_z = d_clamp(back_z, 0.5f, (float)depth - 0.5f);
    
    // Interpolate using specialized u interpolation function
    d_u_temp[idx] = d_interpolate_u_3d(d_u, width, height, depth, back_x, back_y, back_z);
}

__global__ void advect_v_kernel(float* d_u, float* d_v, float* d_w, float* d_v_temp, 
                                float dt, int width, int height, int depth) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (i >= width || j >= height + 1 || k >= depth) return;
    
    int idx = d_IXYZ(i, j, k, width, height + 1);
    
    // Boundary conditions for v component
    if (j == 0 || j == height) {
        d_v_temp[idx] = 0.0f;  // No-slip at top/bottom boundaries
        return;
    }
    
    // Current position (v is at face centers)
    float curr_x = (float)i + 0.5f;
    float curr_y = (float)j;
    float curr_z = (float)k + 0.5f;
    
    // RK3 backtrace
    float back_x, back_y, back_z;
    d_backtrace_v_3d(d_u, d_v, d_w, width, height, depth, curr_x, curr_y, curr_z, dt, back_x, back_y, back_z);
    
    // Clamp to grid bounds
    back_x = d_clamp(back_x, 0.5f, (float)width - 0.5f);
    back_y = d_clamp(back_y, 0.0f, (float)height);
    back_z = d_clamp(back_z, 0.5f, (float)depth - 0.5f);

    // Interpolate using specialized v interpolation function
    d_v_temp[idx] = d_interpolate_v_3d(d_v, width, height, depth, back_x, back_y, back_z);
}

__global__ void advect_w_kernel(float* d_u, float* d_v, float* d_w, float* d_w_temp, 
                                float dt, int width, int height, int depth) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (i >= width || j >= height || k >= depth + 1) return;
    
    int idx = d_IXYZ(i, j, k, width, height);
    
    // Boundary conditions for w component (same as CPU version)
    if (k == 0 || k == depth) {
        d_w_temp[idx] = 0.0f;  // No-slip at front/back boundaries
        return;
    }
    
    // Current position (w is at face centers)
    float curr_x = (float)i + 0.5f;
    float curr_y = (float)j + 0.5f;
    float curr_z = (float)k;
    
    // RK3 backtrace
    float back_x, back_y, back_z;
    d_backtrace_w_3d(d_u, d_v, d_w, width, height, depth, curr_x, curr_y, curr_z, dt, back_x, back_y, back_z);
    
    // Clamp to grid bounds
    back_x = d_clamp(back_x, 0.5f, (float)width - 0.5f);
    back_y = d_clamp(back_y, 0.5f, (float)height - 0.5f);
    back_z = d_clamp(back_z, 0.0f, (float)depth);

    // Interpolate using specialized w interpolation function
    d_w_temp[idx] = d_interpolate_w_3d(d_w, width, height, depth, back_x, back_y, back_z);
}

// Wrapper functions for CUDA kernels
void cuda_apply_forces(float* d_v, float dt, bool enable_gravity,
                      int width, int height, int depth) {
    dim3 blockSize(BLOCK_SIZE_X, BLOCK_SIZE_Y, BLOCK_SIZE_Z);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                 (height + 1 + blockSize.y - 1) / blockSize.y,
                 (depth + blockSize.z - 1) / blockSize.z);
    
    apply_forces_kernel<<<gridSize, blockSize>>>(d_v, dt, enable_gravity, width, height, depth);
    CUDA_CHECK(cudaDeviceSynchronize());
}

void cuda_advect_velocity(float* d_u, float* d_v, float* d_w,
                         float* d_u_temp, float* d_v_temp, float* d_w_temp,
                         float dt, int width, int height, int depth) {    
    // Advect u component
    dim3 blockSize_u(BLOCK_SIZE_X, BLOCK_SIZE_Y, BLOCK_SIZE_Z);
    dim3 gridSize_u((width + 1 + blockSize_u.x - 1) / blockSize_u.x,
                   (height + blockSize_u.y - 1) / blockSize_u.y,
                   (depth + blockSize_u.z - 1) / blockSize_u.z);
    
    advect_u_kernel<<<gridSize_u, blockSize_u>>>(d_u, d_v, d_w, d_u_temp, dt, width, height, depth);
    
    // Advect v component
    dim3 blockSize_v(BLOCK_SIZE_X, BLOCK_SIZE_Y, BLOCK_SIZE_Z);
    dim3 gridSize_v((width + blockSize_v.x - 1) / blockSize_v.x,
                   (height + 1 + blockSize_v.y - 1) / blockSize_v.y,
                   (depth + blockSize_v.z - 1) / blockSize_v.z);
    
    advect_v_kernel<<<gridSize_v, blockSize_v>>>(d_u, d_v, d_w, d_v_temp, dt, width, height, depth);
    
    // Advect w component
    dim3 blockSize_w(BLOCK_SIZE_X, BLOCK_SIZE_Y, BLOCK_SIZE_Z);
    dim3 gridSize_w((width + blockSize_w.x - 1) / blockSize_w.x,
                   (height + blockSize_w.y - 1) / blockSize_w.y,
                   (depth + 1 + blockSize_w.z - 1) / blockSize_w.z);
    
    advect_w_kernel<<<gridSize_w, blockSize_w>>>(d_u, d_v, d_w, d_w_temp, dt, width, height, depth);
    
    CUDA_CHECK(cudaDeviceSynchronize());
}

// Compute divergence kernel
__global__ void compute_divergence_kernel(float* d_u, float* d_v, float* d_w, float* d_divergence,
                                         int width, int height, int depth) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (i >= width || j >= height || k >= depth) return;
    
    int idx = d_IXYZ(i, j, k, width, height);
    
    float div = 0.0f;
    
    // du/dx
    float u_right = d_u[d_IXYZ(i+1, j, k, width+1, height)];
    float u_left = d_u[d_IXYZ(i, j, k, width+1, height)];
    
    // dv/dy
    float v_top = d_v[d_IXYZ(i, j+1, k, width, height+1)];
    float v_bottom = d_v[d_IXYZ(i, j, k, width, height+1)];
    
    // dw/dz
    float w_front = d_w[d_IXYZ(i, j, k+1, width, height)];
    float w_back = d_w[d_IXYZ(i, j, k, width, height)];
    
    div += (u_right - u_left) + (v_top - v_bottom) + (w_front - w_back);
    
    d_divergence[idx] = div;
}

// CUDA Conjugate Gradient solver kernels
__global__ void cg_dot_product_kernel(float* a, float* b, float* result, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    __shared__ float sdata[256];
    
    float val = 0.0f;
    if (idx < n) {
        val = a[idx] * b[idx];
    }
    
    int tid = threadIdx.x;
    sdata[tid] = val;
    __syncthreads();
    
    // Reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        atomicAdd(result, sdata[0]);
    }
}

__global__ void cg_axpy_kernel(float alpha, float* x, float* y, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        y[idx] += alpha * x[idx];
    }
}

__global__ void cg_copy_kernel(float* src, float* dst, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = src[idx];
    }
}

__global__ void cg_scale_kernel(float alpha, float* x, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        x[idx] *= alpha;
    }
}

__global__ void cg_zero_kernel(float* x, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        x[idx] = 0.0f;
    }
}

// Sparse matrix-vector multiplication for 3D Laplacian (same structure as pressure_solve_kernel)
__global__ void cg_spmv_kernel(float* x, float* y, int width, int height, int depth) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (i >= width || j >= height || k >= depth) return;
    
    int idx = d_IXYZ(i, j, k, width, height);
    
    float center = x[idx];
    float sum = 0.0f;
    int count = 0;
    
    // Left neighbor
    if (i > 0) {
        sum += x[d_IXYZ(i-1, j, k, width, height)];
        count++;
    }
    // Right neighbor
    if (i < width - 1) {
        sum += x[d_IXYZ(i+1, j, k, width, height)];
        count++;
    }
    // Bottom neighbor
    if (j > 0) {
        sum += x[d_IXYZ(i, j-1, k, width, height)];
        count++;
    }
    // Top neighbor
    if (j < height - 1) {
        sum += x[d_IXYZ(i, j+1, k, width, height)];
        count++;
    }
    // Back neighbor
    if (k > 0) {
        sum += x[d_IXYZ(i, j, k-1, width, height)];
        count++;
    }
    // Front neighbor
    if (k < depth - 1) {
        sum += x[d_IXYZ(i, j, k+1, width, height)];
        count++;
    }
    
    // y = A*x where A is the 3D Laplacian matrix
    y[idx] = (float)count * center - sum;
}

// CUDA Conjugate Gradient solver
void cuda_solve_pressure_cg(float* d_pressure, float* d_divergence,
                           float* d_temp1, float* d_temp2, float* d_temp3,
                           float tolerance, int max_iterations,
                           int width, int height, int depth) {
    
    int n = width * height * depth;
    
    // Thread configuration
    dim3 blockSize(256);
    dim3 gridSize((n + blockSize.x - 1) / blockSize.x);
    
    dim3 blockSize3D(BLOCK_SIZE_X, BLOCK_SIZE_Y, BLOCK_SIZE_Z);
    dim3 gridSize3D((width + blockSize3D.x - 1) / blockSize3D.x,
                   (height + blockSize3D.y - 1) / blockSize3D.y,
                   (depth + blockSize3D.z - 1) / blockSize3D.z);
    
    // Allocate GPU variables for scalars
    float *d_alpha, *d_beta, *d_rho, *d_rho_new, *d_temp_scalar;
    CUDA_CHECK(cudaMalloc(&d_alpha, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_beta, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rho, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rho_new, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_temp_scalar, sizeof(float)));
    
    // Use available temporary arrays:
    // d_temp1 = r (residual)
    // d_temp2 = p (search direction) 
    // d_temp3 = Ap (matrix-vector product)
    float* r = d_temp1;
    float* p = d_temp2;
    float* Ap = d_temp3;
    
    // Initialize: x = 0, r = b (divergence), p = r
    cg_zero_kernel<<<gridSize, blockSize>>>(d_pressure, n);
    cg_copy_kernel<<<gridSize, blockSize>>>(d_divergence, r, n);
    cg_copy_kernel<<<gridSize, blockSize>>>(r, p, n);
    
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // rho = r^T * r
    CUDA_CHECK(cudaMemset(d_rho, 0, sizeof(float)));
    cg_dot_product_kernel<<<gridSize, blockSize>>>(r, r, d_rho, n);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    float h_rho, h_alpha, h_beta, h_rho_old;
    CUDA_CHECK(cudaMemcpy(&h_rho, d_rho, sizeof(float), cudaMemcpyDeviceToHost));
    
    float initial_residual = sqrtf(h_rho);
    float target_residual = tolerance * initial_residual;
    
    for (int iter = 0; iter < max_iterations; iter++) {
        // Ap = A * p
        cg_spmv_kernel<<<gridSize3D, blockSize3D>>>(p, Ap, width, height, depth);
        CUDA_CHECK(cudaDeviceSynchronize());
        
        // alpha = rho / (p^T * Ap)
        CUDA_CHECK(cudaMemset(d_temp_scalar, 0, sizeof(float)));
        cg_dot_product_kernel<<<gridSize, blockSize>>>(p, Ap, d_temp_scalar, n);
        CUDA_CHECK(cudaDeviceSynchronize());
        
        CUDA_CHECK(cudaMemcpy(&h_alpha, d_temp_scalar, sizeof(float), cudaMemcpyDeviceToHost));
        h_alpha = h_rho / h_alpha;
        
        // x = x + alpha * p
        cg_axpy_kernel<<<gridSize, blockSize>>>(h_alpha, p, d_pressure, n);
        
        // r = r - alpha * Ap
        cg_axpy_kernel<<<gridSize, blockSize>>>(-h_alpha, Ap, r, n);
        
        CUDA_CHECK(cudaDeviceSynchronize());
        
        // Store old rho
        h_rho_old = h_rho;
        
        // rho_new = r^T * r
        CUDA_CHECK(cudaMemset(d_rho_new, 0, sizeof(float)));
        cg_dot_product_kernel<<<gridSize, blockSize>>>(r, r, d_rho_new, n);
        CUDA_CHECK(cudaDeviceSynchronize());
        
        CUDA_CHECK(cudaMemcpy(&h_rho, d_rho_new, sizeof(float), cudaMemcpyDeviceToHost));
        
        // Check convergence
        float current_residual = sqrtf(h_rho);
        if (current_residual < target_residual) {
            printf("CG converged in %d iterations, residual: %e\n", iter + 1, current_residual);
            break;
        }
        
        // beta = rho_new / rho_old
        h_beta = h_rho / (h_rho_old > 1e-20f ? h_rho_old : 1e-10f);
        
        // p = r + beta * p
        cg_scale_kernel<<<gridSize, blockSize>>>(h_beta, p, n);
        cg_axpy_kernel<<<gridSize, blockSize>>>(1.0f, r, p, n);
        
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    
    // Cleanup
    CUDA_CHECK(cudaFree(d_alpha));
    CUDA_CHECK(cudaFree(d_beta));
    CUDA_CHECK(cudaFree(d_rho));
    CUDA_CHECK(cudaFree(d_rho_new));
    CUDA_CHECK(cudaFree(d_temp_scalar));
}

// Apply pressure gradient kernel
__global__ void apply_pressure_gradient_u_kernel(float* d_u, float* d_pressure, int width, int height, int depth) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (i >= width + 1 || j >= height || k >= depth) return;
    
    int idx = d_IXYZ(i, j, k, width + 1, height);
    
    if (i > 0 && i < width) {
        float p_right = d_pressure[d_IXYZ(i, j, k, width, height)];
        float p_left = d_pressure[d_IXYZ(i-1, j, k, width, height)];
        d_u[idx] -= (p_right - p_left);
    }
}

__global__ void apply_pressure_gradient_v_kernel(float* d_v, float* d_pressure, int width, int height, int depth) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (i >= width || j >= height + 1 || k >= depth) return;
    
    int idx = d_IXYZ(i, j, k, width, height + 1);
    
    if (j > 0 && j < height) {
        float p_top = d_pressure[d_IXYZ(i, j, k, width, height)];
        float p_bottom = d_pressure[d_IXYZ(i, j-1, k, width, height)];
        d_v[idx] -= (p_top - p_bottom);
    }
}

__global__ void apply_pressure_gradient_w_kernel(float* d_w, float* d_pressure, int width, int height, int depth) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (i >= width || j >= height || k >= depth + 1) return;
    
    int idx = d_IXYZ(i, j, k, width, height);
    
    if (k > 0 && k < depth) {
        float p_front = d_pressure[d_IXYZ(i, j, k, width, height)];
        float p_back = d_pressure[d_IXYZ(i, j, k-1, width, height)];
        d_w[idx] -= (p_front - p_back);
    }
}

// Dye advection kernel
__global__ void advect_dye_kernel(float* d_dye, float* d_dye_temp, float* d_u, float* d_v, float* d_w,
                                 float dt, int width, int height, int depth) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (i >= width || j >= height || k >= depth) return;
    
    int idx = d_IXYZ(i, j, k, width, height);
    
    // Current position (dye is at cell centers)
    float x = (float)i + 0.5f;
    float y = (float)j + 0.5f;
    float z = (float)k + 0.5f;
    
    // Interpolate velocity at cell center
    float u_vel = 0.5f * (d_u[d_IXYZ(i, j, k, width+1, height)] + d_u[d_IXYZ(i+1, j, k, width+1, height)]);
    float v_vel = 0.5f * (d_v[d_IXYZ(i, j, k, width, height+1)] + d_v[d_IXYZ(i, j+1, k, width, height+1)]);
    float w_vel = 0.5f * (d_w[d_IXYZ(i, j, k, width, height)] + d_w[d_IXYZ(i, j, k+1, width, height)]);
    
    // Backtrace
    float back_x = x - dt * u_vel;
    float back_y = y - dt * v_vel;
    float back_z = z - dt * w_vel;
    
    // Clamp to grid bounds
    back_x = d_clamp(back_x, 0.5f, (float)width - 0.5f);
    back_y = d_clamp(back_y, 0.5f, (float)height - 0.5f);
    back_z = d_clamp(back_z, 0.5f, (float)depth - 0.5f);
    
    // Trilinear interpolation
    int i0 = (int)(back_x - 0.5f); int i1 = i0 + 1;
    int j0 = (int)(back_y - 0.5f); int j1 = j0 + 1;
    int k0 = (int)(back_z - 0.5f); int k1 = k0 + 1;
    
    i0 = max(0, min(width-1, i0));
    i1 = max(0, min(width-1, i1));
    j0 = max(0, min(height-1, j0));
    j1 = max(0, min(height-1, j1));
    k0 = max(0, min(depth-1, k0));
    k1 = max(0, min(depth-1, k1));
    
    float tx = (back_x - 0.5f) - (float)i0;
    float ty = (back_y - 0.5f) - (float)j0;
    float tz = (back_z - 0.5f) - (float)k0;
    
    float v000 = d_dye[d_IXYZ(i0, j0, k0, width, height)];
    float v001 = d_dye[d_IXYZ(i0, j0, k1, width, height)];
    float v010 = d_dye[d_IXYZ(i0, j1, k0, width, height)];
    float v011 = d_dye[d_IXYZ(i0, j1, k1, width, height)];
    float v100 = d_dye[d_IXYZ(i1, j0, k0, width, height)];
    float v101 = d_dye[d_IXYZ(i1, j0, k1, width, height)];
    float v110 = d_dye[d_IXYZ(i1, j1, k0, width, height)];
    float v111 = d_dye[d_IXYZ(i1, j1, k1, width, height)];
    
    float c00 = d_lerp(v000, v100, tx);
    float c01 = d_lerp(v001, v101, tx);
    float c10 = d_lerp(v010, v110, tx);
    float c11 = d_lerp(v011, v111, tx);
    
    float c0 = d_lerp(c00, c10, ty);
    float c1 = d_lerp(c01, c11, ty);
    
    d_dye_temp[idx] = d_lerp(c0, c1, tz);
}

// Dye dissipation kernel
__global__ void dissipate_dye_kernel(float* d_dye, float dissipation, float dt, int width, int height, int depth) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (i >= width || j >= height || k >= depth) return;
    
    int idx = d_IXYZ(i, j, k, width, height);
    d_dye[idx] *= (1.0f - dissipation * dt);
}

// Boundary conditions kernels
__global__ void apply_unified_boundary_kernel(float* d_u, float* d_v, float* d_w, 
                                              int width, int height, int depth) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (i >= width || j >= height || k >= depth) return;
    
    // Apply no-slip boundary conditions: all velocity components are zero at boundaries
    // Following the CPU implementation logic
    
    // Left boundary (i == 0)
    if (i == 0) {
        d_u[d_IXYZ(i, j, k, width + 1, height)] = 0.0f;
        d_u[d_IXYZ(i + 1, j, k, width + 1, height)] = 0.0f;
        if (j < height) {
            d_v[d_IXYZ(i, j, k, width, height + 1)] = 0.0f;
            d_v[d_IXYZ(i, j + 1, k, width, height + 1)] = 0.0f;
        }
        if (k < depth) {
            d_w[d_IXYZ(i, j, k, width, height)] = 0.0f;
            d_w[d_IXYZ(i, j, k + 1, width, height)] = 0.0f;
        }
    }
    
    // Right boundary (i == width - 1)
    if (i == width - 1) {
        d_u[d_IXYZ(i, j, k, width + 1, height)] = 0.0f;
        d_u[d_IXYZ(i + 1, j, k, width + 1, height)] = 0.0f;
        if (j < height) {
            d_v[d_IXYZ(i, j, k, width, height + 1)] = 0.0f;
            d_v[d_IXYZ(i, j + 1, k, width, height + 1)] = 0.0f;
        }
        if (k < depth) {
            d_w[d_IXYZ(i, j, k, width, height)] = 0.0f;
            d_w[d_IXYZ(i, j, k + 1, width, height)] = 0.0f;
        }
    }
    
    // Bottom boundary (j == 0)
    if (j == 0) {
        if (i <= width) {
            d_u[d_IXYZ(i, j, k, width + 1, height)] = 0.0f;
        }
        d_v[d_IXYZ(i, j, k, width, height + 1)] = 0.0f;
        d_v[d_IXYZ(i, j + 1, k, width, height + 1)] = 0.0f;
        if (k < depth) {
            d_w[d_IXYZ(i, j, k, width, height)] = 0.0f;
            d_w[d_IXYZ(i, j, k + 1, width, height)] = 0.0f;
        }
    }
    
    // Top boundary (j == height - 1)
    if (j == height - 1) {
        if (i <= width) {
            d_u[d_IXYZ(i, j, k, width + 1, height)] = 0.0f;
        }
        d_v[d_IXYZ(i, j, k, width, height + 1)] = 0.0f;
        d_v[d_IXYZ(i, j + 1, k, width, height + 1)] = 0.0f;
        if (k < depth) {
            d_w[d_IXYZ(i, j, k, width, height)] = 0.0f;
            d_w[d_IXYZ(i, j, k + 1, width, height)] = 0.0f;
        }
    }
    
    // Back boundary (k == 0)
    if (k == 0) {
        if (i <= width) {
            d_u[d_IXYZ(i, j, k, width + 1, height)] = 0.0f;
        }
        if (j <= height) {
            d_v[d_IXYZ(i, j, k, width, height + 1)] = 0.0f;
        }
        d_w[d_IXYZ(i, j, k, width, height)] = 0.0f;
        d_w[d_IXYZ(i, j, k + 1, width, height)] = 0.0f;
    }
    
    // Front boundary (k == depth - 1)
    if (k == depth - 1) {
        if (i <= width) {
            d_u[d_IXYZ(i, j, k, width + 1, height)] = 0.0f;
        }
        if (j <= height) {
            d_v[d_IXYZ(i, j, k, width, height + 1)] = 0.0f;
        }
        d_w[d_IXYZ(i, j, k, width, height)] = 0.0f;
        d_w[d_IXYZ(i, j, k + 1, width, height)] = 0.0f;
    }
}

// Legacy boundary kernels (kept for compatibility if needed elsewhere)
__global__ void apply_boundary_u_kernel(float* d_u, int width, int height, int depth) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int k = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (j >= height || k >= depth) return;
    
    // Left and right boundaries
    d_u[d_IXYZ(0, j, k, width+1, height)] = 0.0f;
    d_u[d_IXYZ(width, j, k, width+1, height)] = 0.0f;
}

__global__ void apply_boundary_v_kernel(float* d_v, int width, int height, int depth) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int k = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (i >= width || k >= depth) return;
    
    // Bottom and top boundaries
    d_v[d_IXYZ(i, 0, k, width, height+1)] = 0.0f;
    d_v[d_IXYZ(i, height, k, width, height+1)] = 0.0f;
}

__global__ void apply_boundary_w_kernel(float* d_w, int width, int height, int depth) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (i >= width || j >= height) return;
    
    // Back and front boundaries
    d_w[d_IXYZ(i, j, 0, width, height)] = 0.0f;
    d_w[d_IXYZ(i, j, depth, width, height)] = 0.0f;
}

// Inside source kernel
__global__ void apply_inside_source_kernel(float* d_u, float* d_v, float* d_w, float* d_dye,
                                          float center_x, float center_y, float center_z, float radius,
                                          float vel_x, float vel_y, float vel_z,
                                          int width, int height, int depth) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (i >= width || j >= height || k >= depth) return;
    
    float cell_x = (float)i + 0.5f;
    float cell_y = (float)j + 0.5f;
    float cell_z = (float)k + 0.5f;
    
    float dx = cell_x - center_x;
    float dy = cell_y - center_y;
    float dz = cell_z - center_z;
    float dist = sqrtf(dx*dx + dy*dy + dz*dz);
    
    if (dist <= radius) {
        // Set dye concentration
        int dye_idx = d_IXYZ(i, j, k, width, height);
        d_dye[dye_idx] = 1.0f;
        
        // Set u velocity (at left and right faces)
        if (i < width) {
            int u_left_idx = d_IXYZ(i, j, k, width+1, height);
            d_u[u_left_idx] = vel_x;
            int u_right_idx = d_IXYZ(i+1, j, k, width+1, height);
            d_u[u_right_idx] = vel_x;
        }
        
        // Set v velocity (at bottom and top faces)
        if (j < height) {
            int v_bottom_idx = d_IXYZ(i, j, k, width, height+1);
            d_v[v_bottom_idx] = vel_y;
            int v_top_idx = d_IXYZ(i, j+1, k, width, height+1);
            d_v[v_top_idx] = vel_y;
        }
        
        // Set w velocity (at back and front faces)
        if (k < depth) {
            int w_back_idx = d_IXYZ(i, j, k, width, height);
            d_w[w_back_idx] = vel_z;
            int w_front_idx = d_IXYZ(i, j, k+1, width, height);
            d_w[w_front_idx] = vel_z;
        }
    }
}

// More wrapper functions
void cuda_compute_divergence(float* d_u, float* d_v, float* d_w, float* d_divergence,
                            int width, int height, int depth) {
    dim3 blockSize(BLOCK_SIZE_X, BLOCK_SIZE_Y, BLOCK_SIZE_Z);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                 (height + blockSize.y - 1) / blockSize.y,
                 (depth + blockSize.z - 1) / blockSize.z);
    
    compute_divergence_kernel<<<gridSize, blockSize>>>(d_u, d_v, d_w, d_divergence, width, height, depth);
    CUDA_CHECK(cudaDeviceSynchronize());
}

void cuda_solve_pressure(float* d_pressure, float* d_pressure_temp, float* d_divergence,
                        int iterations, int width, int height, int depth) {
    // Use CG solver instead of simple Gauss-Seidel iterations
    int n = width * height * depth;
    float *d_temp1, *d_temp2, *d_temp3;
    
    CUDA_CHECK(cudaMalloc(&d_temp1, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_temp2, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_temp3, n * sizeof(float)));
    
    // Prepare RHS: negate divergence for Poisson equation
    dim3 blockSize(256);
    dim3 gridSize((n + blockSize.x - 1) / blockSize.x);
    
    cg_copy_kernel<<<gridSize, blockSize>>>(d_divergence, d_temp1, n);
    cg_scale_kernel<<<gridSize, blockSize>>>(-1.0f, d_temp1, n);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Use CG solver with adaptive tolerance based on iterations
    float tolerance = 1e-6f / sqrtf((float)iterations);
    cuda_solve_pressure_cg(d_pressure, d_temp1, d_temp1, d_temp2, d_temp3,
                          tolerance, iterations, width, height, depth);
    
    // Clean up temporary buffers
    CUDA_CHECK(cudaFree(d_temp1));
    CUDA_CHECK(cudaFree(d_temp2));
    CUDA_CHECK(cudaFree(d_temp3));
}

void cuda_apply_pressure_gradient(float* d_u, float* d_v, float* d_w, float* d_pressure,
                                 int width, int height, int depth) {
    // Apply to u component
    dim3 blockSize_u(BLOCK_SIZE_X, BLOCK_SIZE_Y, BLOCK_SIZE_Z);
    dim3 gridSize_u((width + 1 + blockSize_u.x - 1) / blockSize_u.x,
                   (height + blockSize_u.y - 1) / blockSize_u.y,
                   (depth + blockSize_u.z - 1) / blockSize_u.z);
    
    apply_pressure_gradient_u_kernel<<<gridSize_u, blockSize_u>>>(d_u, d_pressure, width, height, depth);
    
    // Apply to v component
    dim3 blockSize_v(BLOCK_SIZE_X, BLOCK_SIZE_Y, BLOCK_SIZE_Z);
    dim3 gridSize_v((width + blockSize_v.x - 1) / blockSize_v.x,
                   (height + 1 + blockSize_v.y - 1) / blockSize_v.y,
                   (depth + blockSize_v.z - 1) / blockSize_v.z);
    
    apply_pressure_gradient_v_kernel<<<gridSize_v, blockSize_v>>>(d_v, d_pressure, width, height, depth);
    
    // Apply to w component
    dim3 blockSize_w(BLOCK_SIZE_X, BLOCK_SIZE_Y, BLOCK_SIZE_Z);
    dim3 gridSize_w((width + blockSize_w.x - 1) / blockSize_w.x,
                   (height + blockSize_w.y - 1) / blockSize_w.y,
                   (depth + 1 + blockSize_w.z - 1) / blockSize_w.z);
    
    apply_pressure_gradient_w_kernel<<<gridSize_w, blockSize_w>>>(d_w, d_pressure, width, height, depth);
    
    CUDA_CHECK(cudaDeviceSynchronize());
}

void cuda_advect_dye(float* d_dye, float* d_dye_temp,
                    float* d_u, float* d_v, float* d_w,
                    float dt, int width, int height, int depth) {
    dim3 blockSize(BLOCK_SIZE_X, BLOCK_SIZE_Y, BLOCK_SIZE_Z);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                 (height + blockSize.y - 1) / blockSize.y,
                 (depth + blockSize.z - 1) / blockSize.z);
    
    advect_dye_kernel<<<gridSize, blockSize>>>(d_dye, d_dye_temp, d_u, d_v, d_w, dt, width, height, depth);
    CUDA_CHECK(cudaDeviceSynchronize());
}

void cuda_dissipate_dye(float* d_dye, float dissipation, float dt,
                       int width, int height, int depth) {
    dim3 blockSize(BLOCK_SIZE_X, BLOCK_SIZE_Y, BLOCK_SIZE_Z);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                 (height + blockSize.y - 1) / blockSize.y,
                 (depth + blockSize.z - 1) / blockSize.z);
    
    dissipate_dye_kernel<<<gridSize, blockSize>>>(d_dye, dissipation, dt, width, height, depth);
    CUDA_CHECK(cudaDeviceSynchronize());
}

void cuda_apply_boundary_conditions(float* d_u, float* d_v, float* d_w,
                                   int width, int height, int depth) {
    // Use unified boundary conditions - if any velocity component is at boundary, 
    // set all velocity components at that cell to zero
    dim3 blockSize(BLOCK_SIZE_X, BLOCK_SIZE_Y, BLOCK_SIZE_Z);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                 (height + blockSize.y - 1) / blockSize.y,
                 (depth + blockSize.z - 1) / blockSize.z);
    
    apply_unified_boundary_kernel<<<gridSize, blockSize>>>(d_u, d_v, d_w, width, height, depth);
    
    CUDA_CHECK(cudaDeviceSynchronize());
}

void cuda_apply_inside_source(float* d_u, float* d_v, float* d_w, float* d_dye,
                             float center_x, float center_y, float center_z,
                             float radius, float vel_x, float vel_y, float vel_z,
                             int width, int height, int depth) {
    dim3 blockSize(BLOCK_SIZE_X, BLOCK_SIZE_Y, BLOCK_SIZE_Z);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                 (height + blockSize.y - 1) / blockSize.y,
                 (depth + blockSize.z - 1) / blockSize.z);
    
    apply_inside_source_kernel<<<gridSize, blockSize>>>(d_u, d_v, d_w, d_dye,
                                                       center_x, center_y, center_z, radius,
                                                       vel_x, vel_y, vel_z,
                                                       width, height, depth);
    CUDA_CHECK(cudaDeviceSynchronize());
}

void cuda_advect_maccormack_velocity(float* d_u, float* d_v, float* d_w,
                                    float* d_u_temp, float* d_v_temp, float* d_w_temp,
                                    float dt, int width, int height, int depth) {
    // We need additional temporary buffers for MacCormack scheme
    float *d_u_pred, *d_v_pred, *d_w_pred;
    float *d_u_corr, *d_v_corr, *d_w_corr;
    
    int u_size = (width + 1) * height * depth * sizeof(float);
    int v_size = width * (height + 1) * depth * sizeof(float);
    int w_size = width * height * (depth + 1) * sizeof(float);
    
    // Allocate temporary buffers
    CUDA_CHECK(cudaMalloc(&d_u_pred, u_size));
    CUDA_CHECK(cudaMalloc(&d_v_pred, v_size));
    CUDA_CHECK(cudaMalloc(&d_w_pred, w_size));
    CUDA_CHECK(cudaMalloc(&d_u_corr, u_size));
    CUDA_CHECK(cudaMalloc(&d_v_corr, v_size));
    CUDA_CHECK(cudaMalloc(&d_w_corr, w_size));
    
    // Step 1: Predictor (forward advection)
    cuda_advect_velocity(d_u, d_v, d_w, d_u_pred, d_v_pred, d_w_pred, dt, width, height, depth);
    
    // Step 2: Corrector (backward advection using predicted values)
    cuda_advect_velocity(d_u_pred, d_v_pred, d_w_pred, d_u_corr, d_v_corr, d_w_corr, -dt, width, height, depth);
    
    // Step 3: Combine for second-order accuracy
    // Launch kernels for combining results
    
    // Combine u component
    dim3 blockSize_u(BLOCK_SIZE_X, BLOCK_SIZE_Y, BLOCK_SIZE_Z);
    dim3 gridSize_u((width + 1 + blockSize_u.x - 1) / blockSize_u.x,
                   (height + blockSize_u.y - 1) / blockSize_u.y,
                   (depth + blockSize_u.z - 1) / blockSize_u.z);
    
    maccormack_combine_u_kernel<<<gridSize_u, blockSize_u>>>(d_u_pred, d_u_corr, d_u, d_u_temp, width, height, depth);
    
    // Combine v component
    dim3 blockSize_v(BLOCK_SIZE_X, BLOCK_SIZE_Y, BLOCK_SIZE_Z);
    dim3 gridSize_v((width + blockSize_v.x - 1) / blockSize_v.x,
                   (height + 1 + blockSize_v.y - 1) / blockSize_v.y,
                   (depth + blockSize_v.z - 1) / blockSize_v.z);
    
    maccormack_combine_v_kernel<<<gridSize_v, blockSize_v>>>(d_v_pred, d_v_corr, d_v, d_v_temp, width, height, depth);
    
    // Combine w component
    dim3 blockSize_w(BLOCK_SIZE_X, BLOCK_SIZE_Y, BLOCK_SIZE_Z);
    dim3 gridSize_w((width + blockSize_w.x - 1) / blockSize_w.x,
                   (height + blockSize_w.y - 1) / blockSize_w.y,
                   (depth + 1 + blockSize_w.z - 1) / blockSize_w.z);
    
    maccormack_combine_w_kernel<<<gridSize_w, blockSize_w>>>(d_w_pred, d_w_corr, d_w, d_w_temp, width, height, depth);
    
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Free temporary buffers
    CUDA_CHECK(cudaFree(d_u_pred));
    CUDA_CHECK(cudaFree(d_v_pred));
    CUDA_CHECK(cudaFree(d_w_pred));
    CUDA_CHECK(cudaFree(d_u_corr));
    CUDA_CHECK(cudaFree(d_v_corr));
    CUDA_CHECK(cudaFree(d_w_corr));
}

void cuda_diffuse_velocity(float* d_u, float* d_v, float* d_w,
                          float* d_u_temp, float* d_v_temp, float* d_w_temp,
                          float viscosity, float dt, int iterations,
                          int width, int height, int depth) {
    
    // For explicit diffusion, we only need one iteration
    // If iterations > 1, we can implement implicit diffusion with Jacobi iteration
    
    // Diffuse u component
    dim3 blockSize_u(BLOCK_SIZE_X, BLOCK_SIZE_Y, BLOCK_SIZE_Z);
    dim3 gridSize_u((width + 1 + blockSize_u.x - 1) / blockSize_u.x,
                   (height + blockSize_u.y - 1) / blockSize_u.y,
                   (depth + blockSize_u.z - 1) / blockSize_u.z);
    
    diffuse_u_kernel<<<gridSize_u, blockSize_u>>>(d_u, d_u_temp, viscosity, dt, width, height, depth);
    
    // Diffuse v component
    dim3 blockSize_v(BLOCK_SIZE_X, BLOCK_SIZE_Y, BLOCK_SIZE_Z);
    dim3 gridSize_v((width + blockSize_v.x - 1) / blockSize_v.x,
                   (height + 1 + blockSize_v.y - 1) / blockSize_v.y,
                   (depth + blockSize_v.z - 1) / blockSize_v.z);
    
    diffuse_v_kernel<<<gridSize_v, blockSize_v>>>(d_v, d_v_temp, viscosity, dt, width, height, depth);
    
    // Diffuse w component
    dim3 blockSize_w(BLOCK_SIZE_X, BLOCK_SIZE_Y, BLOCK_SIZE_Z);
    dim3 gridSize_w((width + blockSize_w.x - 1) / blockSize_w.x,
                   (height + blockSize_w.y - 1) / blockSize_w.y,
                   (depth + 1 + blockSize_w.z - 1) / blockSize_w.z);
    
    diffuse_w_kernel<<<gridSize_w, blockSize_w>>>(d_w, d_w_temp, viscosity, dt, width, height, depth);
    
    CUDA_CHECK(cudaDeviceSynchronize());
}

void cuda_apply_vorticity_confinement(float* d_u, float* d_v, float* d_w,
                                     float* d_u_force, float* d_v_force, float* d_w_force,
                                     float dt, float epsilon, float h,
                                     int width, int height, int depth) {
    // Allocate temporary arrays for vorticity computation
    float *d_vort_x, *d_vort_y, *d_vort_z;
    float *d_vort_mag;
    float *d_eta_x, *d_eta_y, *d_eta_z;
    float *d_force_x, *d_force_y, *d_force_z;
    
    int cell_count = width * height * depth;
    size_t cell_size = cell_count * sizeof(float);
    
    CUDA_CHECK(cudaMalloc(&d_vort_x, cell_size));
    CUDA_CHECK(cudaMalloc(&d_vort_y, cell_size));
    CUDA_CHECK(cudaMalloc(&d_vort_z, cell_size));
    CUDA_CHECK(cudaMalloc(&d_vort_mag, cell_size));
    CUDA_CHECK(cudaMalloc(&d_eta_x, cell_size));
    CUDA_CHECK(cudaMalloc(&d_eta_y, cell_size));
    CUDA_CHECK(cudaMalloc(&d_eta_z, cell_size));
    CUDA_CHECK(cudaMalloc(&d_force_x, cell_size));
    CUDA_CHECK(cudaMalloc(&d_force_y, cell_size));
    CUDA_CHECK(cudaMalloc(&d_force_z, cell_size));
    
    dim3 blockSize(BLOCK_SIZE_X, BLOCK_SIZE_Y, BLOCK_SIZE_Z);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                 (height + blockSize.y - 1) / blockSize.y,
                 (depth + blockSize.z - 1) / blockSize.z);
    
    // Step 1: Compute vorticity ω = ∇ × u
    compute_vorticity_kernel<<<gridSize, blockSize>>>(
        d_u, d_v, d_w, d_vort_x, d_vort_y, d_vort_z, h, width, height, depth);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Step 2: Compute vorticity magnitude |ω|
    compute_vorticity_magnitude_kernel<<<gridSize, blockSize>>>(
        d_vort_x, d_vort_y, d_vort_z, d_vort_mag, width, height, depth);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Step 3: Compute gradient of vorticity magnitude η = ∇|ω|
    compute_vorticity_gradient_kernel<<<gridSize, blockSize>>>(
        d_vort_mag, d_eta_x, d_eta_y, d_eta_z, h, width, height, depth);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Step 4: Compute vorticity confinement force f_conf = ε h (N × ω)
    compute_vorticity_force_kernel<<<gridSize, blockSize>>>(
        d_vort_x, d_vort_y, d_vort_z, d_eta_x, d_eta_y, d_eta_z,
        d_force_x, d_force_y, d_force_z, epsilon, h, width, height, depth);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Step 5: Apply vorticity forces to velocity field
    dim3 gridSize_staggered((width + 1 + blockSize.x - 1) / blockSize.x,
                           (height + 1 + blockSize.y - 1) / blockSize.y,
                           (depth + 1 + blockSize.z - 1) / blockSize.z);
    
    apply_vorticity_force_kernel<<<gridSize_staggered, blockSize>>>(
        d_u, d_v, d_w, d_force_x, d_force_y, d_force_z, dt, width, height, depth);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Clean up temporary arrays
    CUDA_CHECK(cudaFree(d_vort_x));
    CUDA_CHECK(cudaFree(d_vort_y));
    CUDA_CHECK(cudaFree(d_vort_z));
    CUDA_CHECK(cudaFree(d_vort_mag));
    CUDA_CHECK(cudaFree(d_eta_x));
    CUDA_CHECK(cudaFree(d_eta_y));
    CUDA_CHECK(cudaFree(d_eta_z));
    CUDA_CHECK(cudaFree(d_force_x));
    CUDA_CHECK(cudaFree(d_force_y));
    CUDA_CHECK(cudaFree(d_force_z));
}
