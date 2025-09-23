#ifndef FLUID_SIMULATOR_CUDA_H
#define FLUID_SIMULATOR_CUDA_H

#include <vector>

// Memory management
void cuda_allocate_memory(float** d_u, float** d_v, float** d_w,
                         float** d_u_temp, float** d_v_temp, float** d_w_temp,
                         float** d_pressure, float** d_pressure_temp,
                         float** d_dye, float** d_dye_temp,
                         float** d_divergence,
                         int width, int height, int depth);

void cuda_free_memory(float* d_u, float* d_v, float* d_w,
                     float* d_u_temp, float* d_v_temp, float* d_w_temp,
                     float* d_pressure, float* d_pressure_temp,
                     float* d_dye, float* d_dye_temp,
                     float* d_divergence);

// Data transfer
void cuda_copy_to_device(const std::vector<float>& h_u, const std::vector<float>& h_v, const std::vector<float>& h_w,
                        const std::vector<float>& h_pressure, const std::vector<float>& h_dye,
                        float* d_u, float* d_v, float* d_w,
                        float* d_pressure, float* d_dye,
                        int width, int height, int depth);

void cuda_copy_to_host(std::vector<float>& h_u, std::vector<float>& h_v, std::vector<float>& h_w,
                      std::vector<float>& h_pressure, std::vector<float>& h_dye,
                      float* d_u, float* d_v, float* d_w,
                      float* d_pressure, float* d_dye,
                      int width, int height, int depth);

// Simulation kernels
void cuda_apply_forces(float* d_v, float dt, bool enable_gravity,
                      int width, int height, int depth);

void cuda_apply_vorticity_confinement(float* d_u, float* d_v, float* d_w,
                                     float* d_u_force, float* d_v_force, float* d_w_force,
                                     float dt, float epsilon, float h,
                                     int width, int height, int depth);

void cuda_advect_velocity(float* d_u, float* d_v, float* d_w,
                         float* d_u_temp, float* d_v_temp, float* d_w_temp,
                         float dt, int width, int height, int depth);

void cuda_advect_maccormack_velocity(float* d_u, float* d_v, float* d_w,
                                    float* d_u_temp, float* d_v_temp, float* d_w_temp,
                                    float dt, int width, int height, int depth);

void cuda_diffuse_velocity(float* d_u, float* d_v, float* d_w,
                          float* d_u_temp, float* d_v_temp, float* d_w_temp,
                          float viscosity, float dt, int iterations,
                          int width, int height, int depth);

void cuda_compute_divergence(float* d_u, float* d_v, float* d_w, float* d_divergence,
                            int width, int height, int depth);

void cuda_solve_pressure(float* d_pressure, float* d_pressure_temp, float* d_divergence,
                        int iterations, int width, int height, int depth);

void cuda_solve_pressure_cg(float* d_pressure, float* d_divergence,
                           float* d_temp1, float* d_temp2, float* d_temp3,
                           float tolerance, int max_iterations,
                           int width, int height, int depth);

void cuda_apply_pressure_gradient(float* d_u, float* d_v, float* d_w, float* d_pressure,
                                 int width, int height, int depth);

void cuda_advect_dye(float* d_dye, float* d_dye_temp,
                    float* d_u, float* d_v, float* d_w,
                    float dt, int width, int height, int depth);

void cuda_dissipate_dye(float* d_dye, float dissipation, float dt,
                       int width, int height, int depth);

void cuda_apply_boundary_conditions(float* d_u, float* d_v, float* d_w,
                                   int width, int height, int depth);

void cuda_apply_inside_source(float* d_u, float* d_v, float* d_w, float* d_dye,
                             float center_x, float center_y, float center_z,
                             float radius, float vel_x, float vel_y, float vel_z,
                             int width, int height, int depth);

#endif // FLUID_SIMULATOR_CUDA_H
