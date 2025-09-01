#ifndef STABLE_FLUID_3D_H
#define STABLE_FLUID_3D_H

#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>
#include <tbb/tbb.h>
#include <tbb/parallel_for.h>
#include <tbb/blocked_range3d.h>

/**
 * @brief Data aggregation of current and next frame
 * @tparam T the type of data stored in aggregation
 */
template <typename T> struct TexPair
{
  public:
    T &cur;
    T &nxt;
    TexPair(T &a, T &b) : cur(a), nxt(b) {}
    void Swap()
    {
        T tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
};

template <typename T> inline T min(T a, T b)
{
    return a < b ? a : b;
}
template <typename T> inline T max(T a, T b)
{
    return a > b ? a : b;
}

/**
 * @brief Get index of 1d array out of 3d index (i,j,k)
 *
 * @param i index of x-axis
 * @param j index of y-axis
 * @param k index of z-axis
 * @param N width of 3d array
 * @param M height of 3d array
 */
inline int IXYZ(int i, int j, int k, int N, int M)
{
    return k * N * M + j * N + i;
}

template <typename T, typename SCALAR> inline T lerp(T l, T r, SCALAR t)
{
    return l + t * (r - l);
}

/**
 * @brief Backtrace for u component in 3D MAC grid using RK3 integration
 */
template <typename SCALAR>
void backtrace_u_3d(const int N, const int M, const int L, SCALAR x, SCALAR y, SCALAR z, SCALAR dt,
                    const std::vector<SCALAR> &u_vel, const std::vector<SCALAR> &v_vel, const std::vector<SCALAR> &w_vel,
                    SCALAR &back_x, SCALAR &back_y, SCALAR &back_z)
{
    // RK3 integration for u component at position (x, y+0.5, z+0.5)
    // Stage 1
    SCALAR u1 = (x > 0.5f && x < N - 0.5f) ? 0.5f * (u_vel[IXYZ(static_cast<int>(x-0.5f), static_cast<int>(y), static_cast<int>(z), N+1, M)] + 
                                                     u_vel[IXYZ(static_cast<int>(x+0.5f), static_cast<int>(y), static_cast<int>(z), N+1, M)]) : 0.0f;
    SCALAR v1 = 0.0f;
    if (y > 0.5f && y < M - 0.5f) {
        int ix = static_cast<int>(x);
        int iy = static_cast<int>(y);
        int iz = static_cast<int>(z);
        v1 = 0.25f * (v_vel[IXYZ(max(0, ix-1), iy, iz, N, M+1)] + v_vel[IXYZ(min(N-1, ix), iy, iz, N, M+1)] + 
                      v_vel[IXYZ(max(0, ix-1), iy+1, iz, N, M+1)] + v_vel[IXYZ(min(N-1, ix), iy+1, iz, N, M+1)]);
    }
    SCALAR w1 = 0.0f;
    if (z > 0.5f && z < L - 0.5f) {
        int ix = static_cast<int>(x);
        int iy = static_cast<int>(y);
        int iz = static_cast<int>(z);
        w1 = 0.25f * (w_vel[IXYZ(max(0, ix-1), iy, iz, N, M)] + w_vel[IXYZ(min(N-1, ix), iy, iz, N, M)] + 
                      w_vel[IXYZ(max(0, ix-1), iy, iz+1, N, M)] + w_vel[IXYZ(min(N-1, ix), iy, iz+1, N, M)]);
    }
    
    SCALAR x1 = x - 0.5f * dt * u1;
    SCALAR y1 = y - 0.5f * dt * v1;
    SCALAR z1 = z - 0.5f * dt * w1;
    
    // Stage 2
    SCALAR u2 = (x1 > 0.5f && x1 < N - 0.5f) ? 0.5f * (u_vel[IXYZ(static_cast<int>(x1-0.5f), static_cast<int>(y1), static_cast<int>(z1), N+1, M)] + 
                                                        u_vel[IXYZ(static_cast<int>(x1+0.5f), static_cast<int>(y1), static_cast<int>(z1), N+1, M)]) : 0.0f;
    SCALAR v2 = 0.0f;
    if (y1 > 0.5f && y1 < M - 0.5f) {
        int ix = static_cast<int>(x1);
        int iy = static_cast<int>(y1);
        int iz = static_cast<int>(z1);
        v2 = 0.25f * (v_vel[IXYZ(max(0, ix-1), iy, iz, N, M+1)] + v_vel[IXYZ(min(N-1, ix), iy, iz, N, M+1)] + 
                      v_vel[IXYZ(max(0, ix-1), iy+1, iz, N, M+1)] + v_vel[IXYZ(min(N-1, ix), iy+1, iz, N, M+1)]);
    }
    SCALAR w2 = 0.0f;
    if (z1 > 0.5f && z1 < L - 0.5f) {
        int ix = static_cast<int>(x1);
        int iy = static_cast<int>(y1);
        int iz = static_cast<int>(z1);
        w2 = 0.25f * (w_vel[IXYZ(max(0, ix-1), iy, iz, N, M)] + w_vel[IXYZ(min(N-1, ix), iy, iz, N, M)] + 
                      w_vel[IXYZ(max(0, ix-1), iy, iz+1, N, M)] + w_vel[IXYZ(min(N-1, ix), iy, iz+1, N, M)]);
    }
    
    SCALAR x2 = x - 0.75f * dt * u2;
    SCALAR y2 = y - 0.75f * dt * v2;
    SCALAR z2 = z - 0.75f * dt * w2;
    
    // Stage 3
    SCALAR u3 = (x2 > 0.5f && x2 < N - 0.5f) ? 0.5f * (u_vel[IXYZ(static_cast<int>(x2-0.5f), static_cast<int>(y2), static_cast<int>(z2), N+1, M)] + 
                                                        u_vel[IXYZ(static_cast<int>(x2+0.5f), static_cast<int>(y2), static_cast<int>(z2), N+1, M)]) : 0.0f;
    SCALAR v3 = 0.0f;
    if (y2 > 0.5f && y2 < M - 0.5f) {
        int ix = static_cast<int>(x2);
        int iy = static_cast<int>(y2);
        int iz = static_cast<int>(z2);
        v3 = 0.25f * (v_vel[IXYZ(max(0, ix-1), iy, iz, N, M+1)] + v_vel[IXYZ(min(N-1, ix), iy, iz, N, M+1)] + 
                      v_vel[IXYZ(max(0, ix-1), iy+1, iz, N, M+1)] + v_vel[IXYZ(min(N-1, ix), iy+1, iz, N, M+1)]);
    }
    SCALAR w3 = 0.0f;
    if (z2 > 0.5f && z2 < L - 0.5f) {
        int ix = static_cast<int>(x2);
        int iy = static_cast<int>(y2);
        int iz = static_cast<int>(z2);
        w3 = 0.25f * (w_vel[IXYZ(max(0, ix-1), iy, iz, N, M)] + w_vel[IXYZ(min(N-1, ix), iy, iz, N, M)] + 
                      w_vel[IXYZ(max(0, ix-1), iy, iz+1, N, M)] + w_vel[IXYZ(min(N-1, ix), iy, iz+1, N, M)]);
    }
    
    // Final position
    back_x = x - dt * ((2.0f/9.0f) * u1 + (1.0f/3.0f) * u2 + (4.0f/9.0f) * u3);
    back_y = y - dt * ((2.0f/9.0f) * v1 + (1.0f/3.0f) * v2 + (4.0f/9.0f) * v3);
    back_z = z - dt * ((2.0f/9.0f) * w1 + (1.0f/3.0f) * w2 + (4.0f/9.0f) * w3);
}

/**
 * @brief Backtrace for v component in 3D MAC grid using RK3 integration
 */
template <typename SCALAR>
void backtrace_v_3d(const int N, const int M, const int L, SCALAR x, SCALAR y, SCALAR z, SCALAR dt,
                    const std::vector<SCALAR> &u_vel, const std::vector<SCALAR> &v_vel, const std::vector<SCALAR> &w_vel,
                    SCALAR &back_x, SCALAR &back_y, SCALAR &back_z)
{
    // RK3 integration for v component at position (x+0.5, y, z+0.5)
    // Stage 1
    SCALAR u1 = 0.0f;
    if (x > 0.5f && x < N - 0.5f) {
        int ix = static_cast<int>(x);
        int iy = static_cast<int>(y);
        int iz = static_cast<int>(z);
        u1 = 0.25f * (u_vel[IXYZ(ix, max(0, iy-1), iz, N+1, M)] + u_vel[IXYZ(ix+1, max(0, iy-1), iz, N+1, M)] + 
                      u_vel[IXYZ(ix, min(M-1, iy), iz, N+1, M)] + u_vel[IXYZ(ix+1, min(M-1, iy), iz, N+1, M)]);
    }
    SCALAR v1 = (y > 0.5f && y < M - 0.5f) ? 0.5f * (v_vel[IXYZ(static_cast<int>(x), static_cast<int>(y-0.5f), static_cast<int>(z), N, M+1)] + 
                                                     v_vel[IXYZ(static_cast<int>(x), static_cast<int>(y+0.5f), static_cast<int>(z), N, M+1)]) : 0.0f;
    SCALAR w1 = 0.0f;
    if (z > 0.5f && z < L - 0.5f) {
        int ix = static_cast<int>(x);
        int iy = static_cast<int>(y);
        int iz = static_cast<int>(z);
        w1 = 0.25f * (w_vel[IXYZ(ix, max(0, iy-1), iz, N, M)] + w_vel[IXYZ(ix, min(M-1, iy), iz, N, M)] + 
                      w_vel[IXYZ(ix, max(0, iy-1), iz+1, N, M)] + w_vel[IXYZ(ix, min(M-1, iy), iz+1, N, M)]);
    }
    
    SCALAR x1 = x - 0.5f * dt * u1;
    SCALAR y1 = y - 0.5f * dt * v1;
    SCALAR z1 = z - 0.5f * dt * w1;
    
    // Stage 2
    SCALAR u2 = 0.0f;
    if (x1 > 0.5f && x1 < N - 0.5f) {
        int ix = static_cast<int>(x1);
        int iy = static_cast<int>(y1);
        int iz = static_cast<int>(z1);
        u2 = 0.25f * (u_vel[IXYZ(ix, max(0, iy-1), iz, N+1, M)] + u_vel[IXYZ(ix+1, max(0, iy-1), iz, N+1, M)] + 
                      u_vel[IXYZ(ix, min(M-1, iy), iz, N+1, M)] + u_vel[IXYZ(ix+1, min(M-1, iy), iz, N+1, M)]);
    }
    SCALAR v2 = (y1 > 0.5f && y1 < M - 0.5f) ? 0.5f * (v_vel[IXYZ(static_cast<int>(x1), static_cast<int>(y1-0.5f), static_cast<int>(z1), N, M+1)] + 
                                                        v_vel[IXYZ(static_cast<int>(x1), static_cast<int>(y1+0.5f), static_cast<int>(z1), N, M+1)]) : 0.0f;
    SCALAR w2 = 0.0f;
    if (z1 > 0.5f && z1 < L - 0.5f) {
        int ix = static_cast<int>(x1);
        int iy = static_cast<int>(y1);
        int iz = static_cast<int>(z1);
        w2 = 0.25f * (w_vel[IXYZ(ix, max(0, iy-1), iz, N, M)] + w_vel[IXYZ(ix, min(M-1, iy), iz, N, M)] + 
                      w_vel[IXYZ(ix, max(0, iy-1), iz+1, N, M)] + w_vel[IXYZ(ix, min(M-1, iy), iz+1, N, M)]);
    }
    
    SCALAR x2 = x - 0.75f * dt * u2;
    SCALAR y2 = y - 0.75f * dt * v2;
    SCALAR z2 = z - 0.75f * dt * w2;
    
    // Stage 3
    SCALAR u3 = 0.0f;
    if (x2 > 0.5f && x2 < N - 0.5f) {
        int ix = static_cast<int>(x2);
        int iy = static_cast<int>(y2);
        int iz = static_cast<int>(z2);
        u3 = 0.25f * (u_vel[IXYZ(ix, max(0, iy-1), iz, N+1, M)] + u_vel[IXYZ(ix+1, max(0, iy-1), iz, N+1, M)] + 
                      u_vel[IXYZ(ix, min(M-1, iy), iz, N+1, M)] + u_vel[IXYZ(ix+1, min(M-1, iy), iz, N+1, M)]);
    }
    SCALAR v3 = (y2 > 0.5f && y2 < M - 0.5f) ? 0.5f * (v_vel[IXYZ(static_cast<int>(x2), static_cast<int>(y2-0.5f), static_cast<int>(z2), N, M+1)] + 
                                                        v_vel[IXYZ(static_cast<int>(x2), static_cast<int>(y2+0.5f), static_cast<int>(z2), N, M+1)]) : 0.0f;
    SCALAR w3 = 0.0f;
    if (z2 > 0.5f && z2 < L - 0.5f) {
        int ix = static_cast<int>(x2);
        int iy = static_cast<int>(y2);
        int iz = static_cast<int>(z2);
        w3 = 0.25f * (w_vel[IXYZ(ix, max(0, iy-1), iz, N, M)] + w_vel[IXYZ(ix, min(M-1, iy), iz, N, M)] + 
                      w_vel[IXYZ(ix, max(0, iy-1), iz+1, N, M)] + w_vel[IXYZ(ix, min(M-1, iy), iz+1, N, M)]);
    }
    
    // Final position
    back_x = x - dt * ((2.0f/9.0f) * u1 + (1.0f/3.0f) * u2 + (4.0f/9.0f) * u3);
    back_y = y - dt * ((2.0f/9.0f) * v1 + (1.0f/3.0f) * v2 + (4.0f/9.0f) * v3);
    back_z = z - dt * ((2.0f/9.0f) * w1 + (1.0f/3.0f) * w2 + (4.0f/9.0f) * w3);
}

/**
 * @brief Backtrace for w component in 3D MAC grid using RK3 integration
 */
template <typename SCALAR>
void backtrace_w_3d(const int N, const int M, const int L, SCALAR x, SCALAR y, SCALAR z, SCALAR dt,
                    const std::vector<SCALAR> &u_vel, const std::vector<SCALAR> &v_vel, const std::vector<SCALAR> &w_vel,
                    SCALAR &back_x, SCALAR &back_y, SCALAR &back_z)
{
    // RK3 integration for w component at position (x+0.5, y+0.5, z)
    // Stage 1
    SCALAR u1 = 0.0f;
    if (x > 0.5f && x < N - 0.5f) {
        int ix = static_cast<int>(x);
        int iy = static_cast<int>(y);
        int iz = static_cast<int>(z);
        u1 = 0.25f * (u_vel[IXYZ(ix, iy, max(0, iz-1), N+1, M)] + u_vel[IXYZ(ix+1, iy, max(0, iz-1), N+1, M)] + 
                      u_vel[IXYZ(ix, iy, min(L-1, iz), N+1, M)] + u_vel[IXYZ(ix+1, iy, min(L-1, iz), N+1, M)]);
    }
    SCALAR v1 = 0.0f;
    if (y > 0.5f && y < M - 0.5f) {
        int ix = static_cast<int>(x);
        int iy = static_cast<int>(y);
        int iz = static_cast<int>(z);
        v1 = 0.25f * (v_vel[IXYZ(ix, iy, max(0, iz-1), N, M+1)] + v_vel[IXYZ(ix, iy+1, max(0, iz-1), N, M+1)] + 
                      v_vel[IXYZ(ix, iy, min(L-1, iz), N, M+1)] + v_vel[IXYZ(ix, iy+1, min(L-1, iz), N, M+1)]);
    }
    SCALAR w1 = (z > 0.5f && z < L - 0.5f) ? 0.5f * (w_vel[IXYZ(static_cast<int>(x), static_cast<int>(y), static_cast<int>(z-0.5f), N, M)] + 
                                                     w_vel[IXYZ(static_cast<int>(x), static_cast<int>(y), static_cast<int>(z+0.5f), N, M)]) : 0.0f;
    
    SCALAR x1 = x - 0.5f * dt * u1;
    SCALAR y1 = y - 0.5f * dt * v1;
    SCALAR z1 = z - 0.5f * dt * w1;
    
    // Stage 2
    SCALAR u2 = 0.0f;
    if (x1 > 0.5f && x1 < N - 0.5f) {
        int ix = static_cast<int>(x1);
        int iy = static_cast<int>(y1);
        int iz = static_cast<int>(z1);
        u2 = 0.25f * (u_vel[IXYZ(ix, iy, max(0, iz-1), N+1, M)] + u_vel[IXYZ(ix+1, iy, max(0, iz-1), N+1, M)] + 
                      u_vel[IXYZ(ix, iy, min(L-1, iz), N+1, M)] + u_vel[IXYZ(ix+1, iy, min(L-1, iz), N+1, M)]);
    }
    SCALAR v2 = 0.0f;
    if (y1 > 0.5f && y1 < M - 0.5f) {
        int ix = static_cast<int>(x1);
        int iy = static_cast<int>(y1);
        int iz = static_cast<int>(z1);
        v2 = 0.25f * (v_vel[IXYZ(ix, iy, max(0, iz-1), N, M+1)] + v_vel[IXYZ(ix, iy+1, max(0, iz-1), N, M+1)] + 
                      v_vel[IXYZ(ix, iy, min(L-1, iz), N, M+1)] + v_vel[IXYZ(ix, iy+1, min(L-1, iz), N, M+1)]);
    }
    SCALAR w2 = (z1 > 0.5f && z1 < L - 0.5f) ? 0.5f * (w_vel[IXYZ(static_cast<int>(x1), static_cast<int>(y1), static_cast<int>(z1-0.5f), N, M)] + 
                                                        w_vel[IXYZ(static_cast<int>(x1), static_cast<int>(y1), static_cast<int>(z1+0.5f), N, M)]) : 0.0f;
    
    SCALAR x2 = x - 0.75f * dt * u2;
    SCALAR y2 = y - 0.75f * dt * v2;
    SCALAR z2 = z - 0.75f * dt * w2;
    
    // Stage 3
    SCALAR u3 = 0.0f;
    if (x2 > 0.5f && x2 < N - 0.5f) {
        int ix = static_cast<int>(x2);
        int iy = static_cast<int>(y2);
        int iz = static_cast<int>(z2);
        u3 = 0.25f * (u_vel[IXYZ(ix, iy, max(0, iz-1), N+1, M)] + u_vel[IXYZ(ix+1, iy, max(0, iz-1), N+1, M)] + 
                      u_vel[IXYZ(ix, iy, min(L-1, iz), N+1, M)] + u_vel[IXYZ(ix+1, iy, min(L-1, iz), N+1, M)]);
    }
    SCALAR v3 = 0.0f;
    if (y2 > 0.5f && y2 < M - 0.5f) {
        int ix = static_cast<int>(x2);
        int iy = static_cast<int>(y2);
        int iz = static_cast<int>(z2);
        v3 = 0.25f * (v_vel[IXYZ(ix, iy, max(0, iz-1), N, M+1)] + v_vel[IXYZ(ix, iy+1, max(0, iz-1), N, M+1)] + 
                      v_vel[IXYZ(ix, iy, min(L-1, iz), N, M+1)] + v_vel[IXYZ(ix, iy+1, min(L-1, iz), N, M+1)]);
    }
    SCALAR w3 = (z2 > 0.5f && z2 < L - 0.5f) ? 0.5f * (w_vel[IXYZ(static_cast<int>(x2), static_cast<int>(y2), static_cast<int>(z2-0.5f), N, M)] + 
                                                        w_vel[IXYZ(static_cast<int>(x2), static_cast<int>(y2), static_cast<int>(z2+0.5f), N, M)]) : 0.0f;
    
    // Final position
    back_x = x - dt * ((2.0f/9.0f) * u1 + (1.0f/3.0f) * u2 + (4.0f/9.0f) * u3);
    back_y = y - dt * ((2.0f/9.0f) * v1 + (1.0f/3.0f) * v2 + (4.0f/9.0f) * v3);
    back_z = z - dt * ((2.0f/9.0f) * w1 + (1.0f/3.0f) * w2 + (4.0f/9.0f) * w3);
}

/**
 * @brief Trilinear interpolation for u component in 3D MAC grid
 */
template <typename SCALAR>
SCALAR interpolate_u_3d(const int N, const int M, const int L, const std::vector<SCALAR> &u_vel, SCALAR x, SCALAR y, SCALAR z)
{
    SCALAR adjusted_y = y - 0.5f;
    SCALAR adjusted_z = z - 0.5f;
    
    int ix = static_cast<int>(x);
    int iy = static_cast<int>(adjusted_y);
    int iz = static_cast<int>(adjusted_z);
    SCALAR fx = x - ix;
    SCALAR fy = adjusted_y - iy;
    SCALAR fz = adjusted_z - iz;
    
    ix = max<int>(0, min<int>(N, ix));
    iy = max<int>(0, min<int>(M-1, iy));
    iz = max<int>(0, min<int>(L-1, iz));
    
    SCALAR u000 = (ix <= N && iy < M && iz < L) ? u_vel[IXYZ(ix, iy, iz, N+1, M)] : 0.0f;
    SCALAR u100 = (ix+1 <= N && iy < M && iz < L) ? u_vel[IXYZ(ix+1, iy, iz, N+1, M)] : 0.0f;
    SCALAR u010 = (ix <= N && iy+1 < M && iz < L) ? u_vel[IXYZ(ix, iy+1, iz, N+1, M)] : 0.0f;
    SCALAR u110 = (ix+1 <= N && iy+1 < M && iz < L) ? u_vel[IXYZ(ix+1, iy+1, iz, N+1, M)] : 0.0f;
    SCALAR u001 = (ix <= N && iy < M && iz+1 < L) ? u_vel[IXYZ(ix, iy, iz+1, N+1, M)] : 0.0f;
    SCALAR u101 = (ix+1 <= N && iy < M && iz+1 < L) ? u_vel[IXYZ(ix+1, iy, iz+1, N+1, M)] : 0.0f;
    SCALAR u011 = (ix <= N && iy+1 < M && iz+1 < L) ? u_vel[IXYZ(ix, iy+1, iz+1, N+1, M)] : 0.0f;
    SCALAR u111 = (ix+1 <= N && iy+1 < M && iz+1 < L) ? u_vel[IXYZ(ix+1, iy+1, iz+1, N+1, M)] : 0.0f;
    
    SCALAR u_bottom_back = u000 * (1.0f - fx) + u100 * fx;
    SCALAR u_top_back = u010 * (1.0f - fx) + u110 * fx;
    SCALAR u_bottom_front = u001 * (1.0f - fx) + u101 * fx;
    SCALAR u_top_front = u011 * (1.0f - fx) + u111 * fx;
    
    SCALAR u_back = u_bottom_back * (1.0f - fy) + u_top_back * fy;
    SCALAR u_front = u_bottom_front * (1.0f - fy) + u_top_front * fy;
    
    return u_back * (1.0f - fz) + u_front * fz;
}

/**
 * @brief Trilinear interpolation for v component in 3D MAC grid
 */
template <typename SCALAR>
SCALAR interpolate_v_3d(const int N, const int M, const int L, const std::vector<SCALAR> &v_vel, SCALAR x, SCALAR y, SCALAR z)
{
    SCALAR adjusted_x = x - 0.5f;
    SCALAR adjusted_z = z - 0.5f;
    
    int ix = static_cast<int>(adjusted_x);
    int iy = static_cast<int>(y);
    int iz = static_cast<int>(adjusted_z);
    SCALAR fx = adjusted_x - ix;
    SCALAR fy = y - iy;
    SCALAR fz = adjusted_z - iz;
    
    ix = max<int>(0, min<int>(N-1, ix));
    iy = max<int>(0, min<int>(M, iy));
    iz = max<int>(0, min<int>(L-1, iz));
    
    SCALAR v000 = (ix < N && iy <= M && iz < L) ? v_vel[IXYZ(ix, iy, iz, N, M+1)] : 0.0f;
    SCALAR v100 = (ix+1 < N && iy <= M && iz < L) ? v_vel[IXYZ(ix+1, iy, iz, N, M+1)] : 0.0f;
    SCALAR v010 = (ix < N && iy+1 <= M && iz < L) ? v_vel[IXYZ(ix, iy+1, iz, N, M+1)] : 0.0f;
    SCALAR v110 = (ix+1 < N && iy+1 <= M && iz < L) ? v_vel[IXYZ(ix+1, iy+1, iz, N, M+1)] : 0.0f;
    SCALAR v001 = (ix < N && iy <= M && iz+1 < L) ? v_vel[IXYZ(ix, iy, iz+1, N, M+1)] : 0.0f;
    SCALAR v101 = (ix+1 < N && iy <= M && iz+1 < L) ? v_vel[IXYZ(ix+1, iy, iz+1, N, M+1)] : 0.0f;
    SCALAR v011 = (ix < N && iy+1 <= M && iz+1 < L) ? v_vel[IXYZ(ix, iy+1, iz+1, N, M+1)] : 0.0f;
    SCALAR v111 = (ix+1 < N && iy+1 <= M && iz+1 < L) ? v_vel[IXYZ(ix+1, iy+1, iz+1, N, M+1)] : 0.0f;
    
    SCALAR v_bottom_back = v000 * (1.0f - fx) + v100 * fx;
    SCALAR v_top_back = v010 * (1.0f - fx) + v110 * fx;
    SCALAR v_bottom_front = v001 * (1.0f - fx) + v101 * fx;
    SCALAR v_top_front = v011 * (1.0f - fx) + v111 * fx;
    
    SCALAR v_back = v_bottom_back * (1.0f - fy) + v_top_back * fy;
    SCALAR v_front = v_bottom_front * (1.0f - fy) + v_top_front * fy;
    
    return v_back * (1.0f - fz) + v_front * fz;
}

/**
 * @brief Trilinear interpolation for w component in 3D MAC grid
 */
template <typename SCALAR>
SCALAR interpolate_w_3d(const int N, const int M, const int L, const std::vector<SCALAR> &w_vel, SCALAR x, SCALAR y, SCALAR z)
{
    SCALAR adjusted_x = x - 0.5f;
    SCALAR adjusted_y = y - 0.5f;
    
    int ix = static_cast<int>(adjusted_x);
    int iy = static_cast<int>(adjusted_y);
    int iz = static_cast<int>(z);
    SCALAR fx = adjusted_x - ix;
    SCALAR fy = adjusted_y - iy;
    SCALAR fz = z - iz;
    
    ix = max<int>(0, min<int>(N-1, ix));
    iy = max<int>(0, min<int>(M-1, iy));
    iz = max<int>(0, min<int>(L, iz));
    
    SCALAR w000 = (ix < N && iy < M && iz <= L) ? w_vel[IXYZ(ix, iy, iz, N, M)] : 0.0f;
    SCALAR w100 = (ix+1 < N && iy < M && iz <= L) ? w_vel[IXYZ(ix+1, iy, iz, N, M)] : 0.0f;
    SCALAR w010 = (ix < N && iy+1 < M && iz <= L) ? w_vel[IXYZ(ix, iy+1, iz, N, M)] : 0.0f;
    SCALAR w110 = (ix+1 < N && iy+1 < M && iz <= L) ? w_vel[IXYZ(ix+1, iy+1, iz, N, M)] : 0.0f;
    SCALAR w001 = (ix < N && iy < M && iz+1 <= L) ? w_vel[IXYZ(ix, iy, iz+1, N, M)] : 0.0f;
    SCALAR w101 = (ix+1 < N && iy < M && iz+1 <= L) ? w_vel[IXYZ(ix+1, iy, iz+1, N, M)] : 0.0f;
    SCALAR w011 = (ix < N && iy+1 < M && iz+1 <= L) ? w_vel[IXYZ(ix, iy+1, iz+1, N, M)] : 0.0f;
    SCALAR w111 = (ix+1 < N && iy+1 < M && iz+1 <= L) ? w_vel[IXYZ(ix+1, iy+1, iz+1, N, M)] : 0.0f;
    
    SCALAR w_bottom_back = w000 * (1.0f - fx) + w100 * fx;
    SCALAR w_top_back = w010 * (1.0f - fx) + w110 * fx;
    SCALAR w_bottom_front = w001 * (1.0f - fx) + w101 * fx;
    SCALAR w_top_front = w011 * (1.0f - fx) + w111 * fx;
    
    SCALAR w_back = w_bottom_back * (1.0f - fy) + w_top_back * fy;
    SCALAR w_front = w_bottom_front * (1.0f - fy) + w_top_front * fy;
    
    return w_back * (1.0f - fz) + w_front * fz;
}

/**
 * @brief Interpolate velocity at a given position using 3D MAC grid
 */
template <typename SCALAR>
SCALAR interpolate_velocity_at_center_3d(const int N, const int M, const int L,
                                        const std::vector<SCALAR> &u_vel, const std::vector<SCALAR> &v_vel, const std::vector<SCALAR> &w_vel,
                                        SCALAR x, SCALAR y, SCALAR z, int component)
{
    if (component == 0) // u component
    {
        // u is stored at (i, j+0.5, k+0.5)
        int i = static_cast<int>(x);
        int j = static_cast<int>(y - 0.5f);
        int k = static_cast<int>(z - 0.5f);
        SCALAR fx = x - i;
        SCALAR fy = (y - 0.5f) - j;
        SCALAR fz = (z - 0.5f) - k;
        
        i = max<int>(0, min<int>(N, i));
        j = max<int>(0, min<int>(M-1, j));
        k = max<int>(0, min<int>(L-1, k));
        
        SCALAR u000 = (i < N+1 && j < M && k < L) ? u_vel[IXYZ(i, j, k, N+1, M)] : 0.0f;
        SCALAR u100 = (i+1 < N+1 && j < M && k < L) ? u_vel[IXYZ(i+1, j, k, N+1, M)] : 0.0f;
        SCALAR u010 = (i < N+1 && j+1 < M && k < L) ? u_vel[IXYZ(i, j+1, k, N+1, M)] : 0.0f;
        SCALAR u110 = (i+1 < N+1 && j+1 < M && k < L) ? u_vel[IXYZ(i+1, j+1, k, N+1, M)] : 0.0f;
        SCALAR u001 = (i < N+1 && j < M && k+1 < L) ? u_vel[IXYZ(i, j, k+1, N+1, M)] : 0.0f;
        SCALAR u101 = (i+1 < N+1 && j < M && k+1 < L) ? u_vel[IXYZ(i+1, j, k+1, N+1, M)] : 0.0f;
        SCALAR u011 = (i < N+1 && j+1 < M && k+1 < L) ? u_vel[IXYZ(i, j+1, k+1, N+1, M)] : 0.0f;
        SCALAR u111 = (i+1 < N+1 && j+1 < M && k+1 < L) ? u_vel[IXYZ(i+1, j+1, k+1, N+1, M)] : 0.0f;
        
        SCALAR u_bottom_back = u000 * (1.0f - fx) + u100 * fx;
        SCALAR u_top_back = u010 * (1.0f - fx) + u110 * fx;
        SCALAR u_bottom_front = u001 * (1.0f - fx) + u101 * fx;
        SCALAR u_top_front = u011 * (1.0f - fx) + u111 * fx;
        
        SCALAR u_back = u_bottom_back * (1.0f - fy) + u_top_back * fy;
        SCALAR u_front = u_bottom_front * (1.0f - fy) + u_top_front * fy;
        
        return u_back * (1.0f - fz) + u_front * fz;
    }
    else if (component == 1) // v component
    {
        // v is stored at (i+0.5, j, k+0.5)
        int i = static_cast<int>(x - 0.5f);
        int j = static_cast<int>(y);
        int k = static_cast<int>(z - 0.5f);
        SCALAR fx = (x - 0.5f) - i;
        SCALAR fy = y - j;
        SCALAR fz = (z - 0.5f) - k;
        
        i = max<int>(0, min<int>(N-1, i));
        j = max<int>(0, min<int>(M, j));
        k = max<int>(0, min<int>(L-1, k));
        
        SCALAR v000 = (i < N && j < M+1 && k < L) ? v_vel[IXYZ(i, j, k, N, M+1)] : 0.0f;
        SCALAR v100 = (i+1 < N && j < M+1 && k < L) ? v_vel[IXYZ(i+1, j, k, N, M+1)] : 0.0f;
        SCALAR v010 = (i < N && j+1 < M+1 && k < L) ? v_vel[IXYZ(i, j+1, k, N, M+1)] : 0.0f;
        SCALAR v110 = (i+1 < N && j+1 < M+1 && k < L) ? v_vel[IXYZ(i+1, j+1, k, N, M+1)] : 0.0f;
        SCALAR v001 = (i < N && j < M+1 && k+1 < L) ? v_vel[IXYZ(i, j, k+1, N, M+1)] : 0.0f;
        SCALAR v101 = (i+1 < N && j < M+1 && k+1 < L) ? v_vel[IXYZ(i+1, j, k+1, N, M+1)] : 0.0f;
        SCALAR v011 = (i < N && j+1 < M+1 && k+1 < L) ? v_vel[IXYZ(i, j+1, k+1, N, M+1)] : 0.0f;
        SCALAR v111 = (i+1 < N && j+1 < M+1 && k+1 < L) ? v_vel[IXYZ(i+1, j+1, k+1, N, M+1)] : 0.0f;
        
        SCALAR v_bottom_back = v000 * (1.0f - fx) + v100 * fx;
        SCALAR v_top_back = v010 * (1.0f - fx) + v110 * fx;
        SCALAR v_bottom_front = v001 * (1.0f - fx) + v101 * fx;
        SCALAR v_top_front = v011 * (1.0f - fx) + v111 * fx;
        
        SCALAR v_back = v_bottom_back * (1.0f - fy) + v_top_back * fy;
        SCALAR v_front = v_bottom_front * (1.0f - fy) + v_top_front * fy;
        
        return v_back * (1.0f - fz) + v_front * fz;
    }
    else // w component
    {
        // w is stored at (i+0.5, j+0.5, k)
        int i = static_cast<int>(x - 0.5f);
        int j = static_cast<int>(y - 0.5f);
        int k = static_cast<int>(z);
        SCALAR fx = (x - 0.5f) - i;
        SCALAR fy = (y - 0.5f) - j;
        SCALAR fz = z - k;
        
        i = max<int>(0, min<int>(N-1, i));
        j = max<int>(0, min<int>(M-1, j));
        k = max<int>(0, min<int>(L, k));
        
        SCALAR w000 = (i < N && j < M && k < L+1) ? w_vel[IXYZ(i, j, k, N, M)] : 0.0f;
        SCALAR w100 = (i+1 < N && j < M && k < L+1) ? w_vel[IXYZ(i+1, j, k, N, M)] : 0.0f;
        SCALAR w010 = (i < N && j+1 < M && k < L+1) ? w_vel[IXYZ(i, j+1, k, N, M)] : 0.0f;
        SCALAR w110 = (i+1 < N && j+1 < M && k < L+1) ? w_vel[IXYZ(i+1, j+1, k, N, M)] : 0.0f;
        SCALAR w001 = (i < N && j < M && k+1 < L+1) ? w_vel[IXYZ(i, j, k+1, N, M)] : 0.0f;
        SCALAR w101 = (i+1 < N && j < M && k+1 < L+1) ? w_vel[IXYZ(i+1, j, k+1, N, M)] : 0.0f;
        SCALAR w011 = (i < N && j+1 < M && k+1 < L+1) ? w_vel[IXYZ(i, j+1, k+1, N, M)] : 0.0f;
        SCALAR w111 = (i+1 < N && j+1 < M && k+1 < L+1) ? w_vel[IXYZ(i+1, j+1, k+1, N, M)] : 0.0f;
        
        SCALAR w_bottom_back = w000 * (1.0f - fx) + w100 * fx;
        SCALAR w_top_back = w010 * (1.0f - fx) + w110 * fx;
        SCALAR w_bottom_front = w001 * (1.0f - fx) + w101 * fx;
        SCALAR w_top_front = w011 * (1.0f - fx) + w111 * fx;
        
        SCALAR w_back = w_bottom_back * (1.0f - fy) + w_top_back * fy;
        SCALAR w_front = w_bottom_front * (1.0f - fy) + w_top_front * fy;
        
        return w_back * (1.0f - fz) + w_front * fz;
    }
}

/**
 * @brief Trilinear interpolation of scalar field at cell centers in 3D
 */
template <typename SCALAR>
SCALAR interpolate_scalar_field_3d(const int N, const int M, const int L, const std::vector<SCALAR> &field, SCALAR x, SCALAR y, SCALAR z)
{
    // Convert from cell center coordinates to array indices
    SCALAR grid_x = x - 0.5f;
    SCALAR grid_y = y - 0.5f;
    SCALAR grid_z = z - 0.5f;
    
    int i = static_cast<int>(grid_x);
    int j = static_cast<int>(grid_y);
    int k = static_cast<int>(grid_z);
    SCALAR fx = grid_x - i;
    SCALAR fy = grid_y - j;
    SCALAR fz = grid_z - k;
    
    i = max<int>(0, min<int>(N-1, i));
    j = max<int>(0, min<int>(M-1, j));
    k = max<int>(0, min<int>(L-1, k));
    
    SCALAR f000 = (i < N && j < M && k < L) ? field[IXYZ(i, j, k, N, M)] : 0.0f;
    SCALAR f100 = (i+1 < N && j < M && k < L) ? field[IXYZ(i+1, j, k, N, M)] : 0.0f;
    SCALAR f010 = (i < N && j+1 < M && k < L) ? field[IXYZ(i, j+1, k, N, M)] : 0.0f;
    SCALAR f110 = (i+1 < N && j+1 < M && k < L) ? field[IXYZ(i+1, j+1, k, N, M)] : 0.0f;
    SCALAR f001 = (i < N && j < M && k+1 < L) ? field[IXYZ(i, j, k+1, N, M)] : 0.0f;
    SCALAR f101 = (i+1 < N && j < M && k+1 < L) ? field[IXYZ(i+1, j, k+1, N, M)] : 0.0f;
    SCALAR f011 = (i < N && j+1 < M && k+1 < L) ? field[IXYZ(i, j+1, k+1, N, M)] : 0.0f;
    SCALAR f111 = (i+1 < N && j+1 < M && k+1 < L) ? field[IXYZ(i+1, j+1, k+1, N, M)] : 0.0f;
    
    SCALAR f_bottom_back = f000 * (1.0f - fx) + f100 * fx;
    SCALAR f_top_back = f010 * (1.0f - fx) + f110 * fx;
    SCALAR f_bottom_front = f001 * (1.0f - fx) + f101 * fx;
    SCALAR f_top_front = f011 * (1.0f - fx) + f111 * fx;
    
    SCALAR f_back = f_bottom_back * (1.0f - fy) + f_top_back * fy;
    SCALAR f_front = f_bottom_front * (1.0f - fy) + f_top_front * fy;
    
    return f_back * (1.0f - fz) + f_front * fz;
}

/**
 * @brief Advection of scalar field using MAC grid velocity in 3D
 */
template <typename SCALAR>
void advection_dye_3d(const int N, const int M, const int L,
                      const std::vector<SCALAR> &u_vel, const std::vector<SCALAR> &v_vel, 
                      const std::vector<SCALAR> &w_vel, const std::vector<SCALAR> &old_field, 
                      std::vector<SCALAR> &new_field, SCALAR dt)
{
    // Advect scalar field stored at cell centers (i+0.5, j+0.5, k+0.5)
    for (int i = 0; i < N; i++)
        for (int j = 0; j < M; j++)
            for (int k = 0; k < L; k++)
            {
                // Current cell center position
                SCALAR curr_x = static_cast<SCALAR>(i) + 0.5f;
                SCALAR curr_y = static_cast<SCALAR>(j) + 0.5f;
                SCALAR curr_z = static_cast<SCALAR>(k) + 0.5f;
                
                // Interpolate velocity at cell center using MAC grid
                SCALAR u_center = 0.5f * (u_vel[IXYZ(i, j, k, N+1, M)] + u_vel[IXYZ(i+1, j, k, N+1, M)]);
                SCALAR v_center = 0.5f * (v_vel[IXYZ(i, j, k, N, M+1)] + v_vel[IXYZ(i, j+1, k, N, M+1)]);
                SCALAR w_center = 0.5f * (w_vel[IXYZ(i, j, k, N, M)] + w_vel[IXYZ(i, j, k+1, N, M)]);
                
                // RK3 integration to find where this particle came from
                // Stage 1
                SCALAR x1 = curr_x - 0.5f * dt * u_center;
                SCALAR y1 = curr_y - 0.5f * dt * v_center;
                SCALAR z1 = curr_z - 0.5f * dt * w_center;
                
                // Clamp to grid bounds
                x1 = max<SCALAR>(0.5f, min<SCALAR>(static_cast<SCALAR>(N) - 0.5f, x1));
                y1 = max<SCALAR>(0.5f, min<SCALAR>(static_cast<SCALAR>(M) - 0.5f, y1));
                z1 = max<SCALAR>(0.5f, min<SCALAR>(static_cast<SCALAR>(L) - 0.5f, z1));
                
                // Interpolate velocity at x1, y1, z1
                SCALAR u1 = interpolate_velocity_at_center_3d<SCALAR>(N, M, L, u_vel, v_vel, w_vel, x1, y1, z1, 0);
                SCALAR v1 = interpolate_velocity_at_center_3d<SCALAR>(N, M, L, u_vel, v_vel, w_vel, x1, y1, z1, 1);
                SCALAR w1 = interpolate_velocity_at_center_3d<SCALAR>(N, M, L, u_vel, v_vel, w_vel, x1, y1, z1, 2);
                
                // Stage 2
                SCALAR x2 = curr_x - 0.75f * dt * u1;
                SCALAR y2 = curr_y - 0.75f * dt * v1;
                SCALAR z2 = curr_z - 0.75f * dt * w1;
                
                x2 = max<SCALAR>(0.5f, min<SCALAR>(static_cast<SCALAR>(N) - 0.5f, x2));
                y2 = max<SCALAR>(0.5f, min<SCALAR>(static_cast<SCALAR>(M) - 0.5f, y2));
                z2 = max<SCALAR>(0.5f, min<SCALAR>(static_cast<SCALAR>(L) - 0.5f, z2));
                
                SCALAR u2 = interpolate_velocity_at_center_3d<SCALAR>(N, M, L, u_vel, v_vel, w_vel, x2, y2, z2, 0);
                SCALAR v2 = interpolate_velocity_at_center_3d<SCALAR>(N, M, L, u_vel, v_vel, w_vel, x2, y2, z2, 1);
                SCALAR w2 = interpolate_velocity_at_center_3d<SCALAR>(N, M, L, u_vel, v_vel, w_vel, x2, y2, z2, 2);
                
                // Final position
                SCALAR back_x = curr_x - dt * ((2.0f/9.0f) * u_center + (1.0f/3.0f) * u1 + (4.0f/9.0f) * u2);
                SCALAR back_y = curr_y - dt * ((2.0f/9.0f) * v_center + (1.0f/3.0f) * v1 + (4.0f/9.0f) * v2);
                SCALAR back_z = curr_z - dt * ((2.0f/9.0f) * w_center + (1.0f/3.0f) * w1 + (4.0f/9.0f) * w2);
                
                // Clamp final position
                back_x = max<SCALAR>(0.5f, min<SCALAR>(static_cast<SCALAR>(N) - 0.5f, back_x));
                back_y = max<SCALAR>(0.5f, min<SCALAR>(static_cast<SCALAR>(M) - 0.5f, back_y));
                back_z = max<SCALAR>(0.5f, min<SCALAR>(static_cast<SCALAR>(L) - 0.5f, back_z));
                
                // Trilinear interpolation of scalar field at back-traced position
                new_field[IXYZ(i, j, k, N, M)] = interpolate_scalar_field_3d<SCALAR>(N, M, L, old_field, back_x, back_y, back_z);
            }
}

/**
 * @brief Velocity advection for MAC grid in 3D with proper boundary conditions (TBB parallelized)
 */
template <typename SCALAR>
void advection_velocity_3d(const int N, const int M, const int L,
                           const std::vector<SCALAR> &u_vel, const std::vector<SCALAR> &v_vel, 
                           const std::vector<SCALAR> &w_vel, std::vector<SCALAR> &new_u_vel, 
                           std::vector<SCALAR> &new_v_vel, std::vector<SCALAR> &new_w_vel, SCALAR dt)
{
    // Original serial implementation (commented out)
    /*
    // Advect u component
    for (int i = 0; i < N + 1; i++)
        for (int j = 0; j < M; j++)
            for (int k = 0; k < L; k++)
            {
                // Boundary conditions for u component
                if (i == 0 || i == N)
                {
                    new_u_vel[IXYZ(i, j, k, N + 1, M)] = 0.0f;  // No-slip at left/right boundaries
                }
                else
                {
                    SCALAR curr_x = static_cast<SCALAR>(i);
                    SCALAR curr_y = static_cast<SCALAR>(j) + 0.5f;
                    SCALAR curr_z = static_cast<SCALAR>(k) + 0.5f;
                    SCALAR back_x, back_y, back_z;
                    backtrace_u_3d<SCALAR>(N, M, L, curr_x, curr_y, curr_z, dt, u_vel, v_vel, w_vel, back_x, back_y, back_z);
                    
                    back_x = max<SCALAR>(0.0f, min<SCALAR>(static_cast<SCALAR>(N), back_x));
                    back_y = max<SCALAR>(0.5f, min<SCALAR>(static_cast<SCALAR>(M) - 0.5f, back_y));
                    back_z = max<SCALAR>(0.5f, min<SCALAR>(static_cast<SCALAR>(L) - 0.5f, back_z));
                    new_u_vel[IXYZ(i, j, k, N + 1, M)] = interpolate_u_3d<SCALAR>(N, M, L, u_vel, back_x, back_y, back_z);
                }
            }
    
    // Advect v component
    for (int i = 0; i < N; i++)
        for (int j = 0; j < M + 1; j++)
            for (int k = 0; k < L; k++)
            {
                // Boundary conditions for v component
                if (j == 0 || j == M)
                {
                    new_v_vel[IXYZ(i, j, k, N, M + 1)] = 0.0f;  // No-slip at top/bottom boundaries
                }
                else
                {
                    SCALAR curr_x = static_cast<SCALAR>(i) + 0.5f;
                    SCALAR curr_y = static_cast<SCALAR>(j);
                    SCALAR curr_z = static_cast<SCALAR>(k) + 0.5f;
                    SCALAR back_x, back_y, back_z;
                    backtrace_v_3d<SCALAR>(N, M, L, curr_x, curr_y, curr_z, dt, u_vel, v_vel, w_vel, back_x, back_y, back_z);
                    
                    back_x = max<SCALAR>(0.5f, min<SCALAR>(static_cast<SCALAR>(N) - 0.5f, back_x));
                    back_y = max<SCALAR>(0.0f, min<SCALAR>(static_cast<SCALAR>(M), back_y));
                    back_z = max<SCALAR>(0.5f, min<SCALAR>(static_cast<SCALAR>(L) - 0.5f, back_z));
                    new_v_vel[IXYZ(i, j, k, N, M + 1)] = interpolate_v_3d<SCALAR>(N, M, L, v_vel, back_x, back_y, back_z);
                }
            }
    
    // Advect w component
    for (int i = 0; i < N; i++)
        for (int j = 0; j < M; j++)
            for (int k = 0; k < L + 1; k++)
            {
                // Boundary conditions for w component
                if (k == 0 || k == L)
                {
                    new_w_vel[IXYZ(i, j, k, N, M)] = 0.0f;  // No-slip at front/back boundaries
                }
                else
                {
                    SCALAR curr_x = static_cast<SCALAR>(i) + 0.5f;
                    SCALAR curr_y = static_cast<SCALAR>(j) + 0.5f;
                    SCALAR curr_z = static_cast<SCALAR>(k);
                    SCALAR back_x, back_y, back_z;
                    backtrace_w_3d<SCALAR>(N, M, L, curr_x, curr_y, curr_z, dt, u_vel, v_vel, w_vel, back_x, back_y, back_z);
                    
                    back_x = max<SCALAR>(0.5f, min<SCALAR>(static_cast<SCALAR>(N) - 0.5f, back_x));
                    back_y = max<SCALAR>(0.5f, min<SCALAR>(static_cast<SCALAR>(M) - 0.5f, back_y));
                    back_z = max<SCALAR>(0.0f, min<SCALAR>(static_cast<SCALAR>(L), back_z));
                    new_w_vel[IXYZ(i, j, k, N, M)] = interpolate_w_3d<SCALAR>(N, M, L, w_vel, back_x, back_y, back_z);
                }
            }
    */

    // TBB parallelized implementation
    // Advect u component using TBB parallel_for
    tbb::parallel_for(tbb::blocked_range3d<int>(0, N + 1, 0, M, 0, L),
        [&](const tbb::blocked_range3d<int>& range) {
            for (int i = range.pages().begin(); i != range.pages().end(); ++i) {
                for (int j = range.rows().begin(); j != range.rows().end(); ++j) {
                    for (int k = range.cols().begin(); k != range.cols().end(); ++k) {
                        // Boundary conditions for u component
                        if (i == 0 || i == N)
                        {
                            new_u_vel[IXYZ(i, j, k, N + 1, M)] = 0.0f;  // No-slip at left/right boundaries
                        }
                        else
                        {
                            SCALAR curr_x = static_cast<SCALAR>(i);
                            SCALAR curr_y = static_cast<SCALAR>(j) + 0.5f;
                            SCALAR curr_z = static_cast<SCALAR>(k) + 0.5f;
                            SCALAR back_x, back_y, back_z;
                            backtrace_u_3d<SCALAR>(N, M, L, curr_x, curr_y, curr_z, dt, u_vel, v_vel, w_vel, back_x, back_y, back_z);
                            
                            back_x = max<SCALAR>(0.0f, min<SCALAR>(static_cast<SCALAR>(N), back_x));
                            back_y = max<SCALAR>(0.5f, min<SCALAR>(static_cast<SCALAR>(M) - 0.5f, back_y));
                            back_z = max<SCALAR>(0.5f, min<SCALAR>(static_cast<SCALAR>(L) - 0.5f, back_z));
                            new_u_vel[IXYZ(i, j, k, N + 1, M)] = interpolate_u_3d<SCALAR>(N, M, L, u_vel, back_x, back_y, back_z);
                        }
                    }
                }
            }
        });
    
    // Advect v component using TBB parallel_for
    tbb::parallel_for(tbb::blocked_range3d<int>(0, N, 0, M + 1, 0, L),
        [&](const tbb::blocked_range3d<int>& range) {
            for (int i = range.pages().begin(); i != range.pages().end(); ++i) {
                for (int j = range.rows().begin(); j != range.rows().end(); ++j) {
                    for (int k = range.cols().begin(); k != range.cols().end(); ++k) {
                        // Boundary conditions for v component
                        if (j == 0 || j == M)
                        {
                            new_v_vel[IXYZ(i, j, k, N, M + 1)] = 0.0f;  // No-slip at top/bottom boundaries
                        }
                        else
                        {
                            SCALAR curr_x = static_cast<SCALAR>(i) + 0.5f;
                            SCALAR curr_y = static_cast<SCALAR>(j);
                            SCALAR curr_z = static_cast<SCALAR>(k) + 0.5f;
                            SCALAR back_x, back_y, back_z;
                            backtrace_v_3d<SCALAR>(N, M, L, curr_x, curr_y, curr_z, dt, u_vel, v_vel, w_vel, back_x, back_y, back_z);
                            
                            back_x = max<SCALAR>(0.5f, min<SCALAR>(static_cast<SCALAR>(N) - 0.5f, back_x));
                            back_y = max<SCALAR>(0.0f, min<SCALAR>(static_cast<SCALAR>(M), back_y));
                            back_z = max<SCALAR>(0.5f, min<SCALAR>(static_cast<SCALAR>(L) - 0.5f, back_z));
                            new_v_vel[IXYZ(i, j, k, N, M + 1)] = interpolate_v_3d<SCALAR>(N, M, L, v_vel, back_x, back_y, back_z);
                        }
                    }
                }
            }
        });
    
    // Advect w component using TBB parallel_for
    tbb::parallel_for(tbb::blocked_range3d<int>(0, N, 0, M, 0, L + 1),
        [&](const tbb::blocked_range3d<int>& range) {
            for (int i = range.pages().begin(); i != range.pages().end(); ++i) {
                for (int j = range.rows().begin(); j != range.rows().end(); ++j) {
                    for (int k = range.cols().begin(); k != range.cols().end(); ++k) {
                        // Boundary conditions for w component
                        if (k == 0 || k == L)
                        {
                            new_w_vel[IXYZ(i, j, k, N, M)] = 0.0f;  // No-slip at front/back boundaries
                        }
                        else
                        {
                            SCALAR curr_x = static_cast<SCALAR>(i) + 0.5f;
                            SCALAR curr_y = static_cast<SCALAR>(j) + 0.5f;
                            SCALAR curr_z = static_cast<SCALAR>(k);
                            SCALAR back_x, back_y, back_z;
                            backtrace_w_3d<SCALAR>(N, M, L, curr_x, curr_y, curr_z, dt, u_vel, v_vel, w_vel, back_x, back_y, back_z);
                            
                            back_x = max<SCALAR>(0.5f, min<SCALAR>(static_cast<SCALAR>(N) - 0.5f, back_x));
                            back_y = max<SCALAR>(0.5f, min<SCALAR>(static_cast<SCALAR>(M) - 0.5f, back_y));
                            back_z = max<SCALAR>(0.0f, min<SCALAR>(static_cast<SCALAR>(L), back_z));
                            new_w_vel[IXYZ(i, j, k, N, M)] = interpolate_w_3d<SCALAR>(N, M, L, w_vel, back_x, back_y, back_z);
                        }
                    }
                }
            }
        });
}

/**
 * @brief MacCormack advection for velocity field in 3D (second-order accuracy)
 * @param N width
 * @param M height  
 * @param L depth
 * @param u_vel current u component field
 * @param v_vel current v component field
 * @param w_vel current w component field
 * @param new_u_vel new u component field after MacCormack advection
 * @param new_v_vel new v component field after MacCormack advection
 * @param new_w_vel new w component field after MacCormack advection
 * @param dt time step
 */
template <typename SCALAR>
void macCormackVelocity_3d(const int N, const int M, const int L,
                           const std::vector<SCALAR> &u_vel, const std::vector<SCALAR> &v_vel, 
                           const std::vector<SCALAR> &w_vel,
                           std::vector<SCALAR> &new_u_vel, std::vector<SCALAR> &new_v_vel, 
                           std::vector<SCALAR> &new_w_vel, SCALAR dt)
{
    // Step 1: Predictor (forward)
    std::vector<SCALAR> u_pred(u_vel.size());
    std::vector<SCALAR> v_pred(v_vel.size());
    std::vector<SCALAR> w_pred(w_vel.size());
    advection_velocity_3d(N, M, L, u_vel, v_vel, w_vel, u_pred, v_pred, w_pred, dt);

    // Step 2: Corrector (backward)
    std::vector<SCALAR> u_corr(u_vel.size());
    std::vector<SCALAR> v_corr(v_vel.size());
    std::vector<SCALAR> w_corr(w_vel.size());
    advection_velocity_3d(N, M, L, u_pred, v_pred, w_pred, u_corr, v_corr, w_corr, -dt);

    // Step 3: Combine for second-order accuracy
    // new_vel = pred + 0.5 * (original - corr)
    for (size_t i = 0; i < u_vel.size(); ++i) {
        new_u_vel[i] = u_pred[i] + SCALAR(0.5) * (u_vel[i] - u_corr[i]);
    }
    for (size_t i = 0; i < v_vel.size(); ++i) {
        new_v_vel[i] = v_pred[i] + SCALAR(0.5) * (v_vel[i] - v_corr[i]);
    }
    for (size_t i = 0; i < w_vel.size(); ++i) {
        new_w_vel[i] = w_pred[i] + SCALAR(0.5) * (w_vel[i] - w_corr[i]);
    }
}

/**
 * @brief Diffusion of velocity field for MAC grid in 3D
 * @param N width
 * @param M height  
 * @param L depth
 * @param u_vel current u component field (size: (N+1) x M x L)
 * @param v_vel current v component field (size: N x (M+1) x L)
 * @param w_vel current w component field (size: N x M x (L+1))
 * @param new_u_vel new u component field after diffusion
 * @param new_v_vel new v component field after diffusion
 * @param new_w_vel new w component field after diffusion
 * @param nu kinematic viscosity
 * @param dt time step
 */
template <typename SCALAR>
void diffusion_velocity_3d(const int N, const int M, const int L,
                           const std::vector<SCALAR> &u_vel, const std::vector<SCALAR> &v_vel, 
                           const std::vector<SCALAR> &w_vel,
                           std::vector<SCALAR> &new_u_vel, std::vector<SCALAR> &new_v_vel, 
                           std::vector<SCALAR> &new_w_vel,
                           SCALAR nu, SCALAR dt)
{
    // u^{t+1} = u^t + nu*dt*laplace(u^t)
    SCALAR dx = SCALAR(1.0);
    SCALAR coeff = nu * dt / (dx * dx);

    // Initialize output arrays
    new_u_vel = u_vel;
    new_v_vel = v_vel;
    new_w_vel = w_vel;

    // Diffusion of u component
    for (int k = 0; k < L; ++k) {
        for (int j = 0; j < M; ++j) {
            for (int i = 1; i < N; ++i) {  // Skip boundaries at i=0 and i=N
                int id = IXYZ(i, j, k, N + 1, M);
                SCALAR u_center = u_vel[id];
                
                // 6-point stencil for 3D Laplacian
                SCALAR u_left   = u_vel[IXYZ(i - 1, j, k, N + 1, M)];
                SCALAR u_right  = u_vel[IXYZ(i + 1, j, k, N + 1, M)];
                SCALAR u_down   = (j > 0)     ? u_vel[IXYZ(i, j - 1, k, N + 1, M)] : u_center;
                SCALAR u_up     = (j < M - 1) ? u_vel[IXYZ(i, j + 1, k, N + 1, M)] : u_center;
                SCALAR u_back   = (k > 0)     ? u_vel[IXYZ(i, j, k - 1, N + 1, M)] : u_center;
                SCALAR u_front  = (k < L - 1) ? u_vel[IXYZ(i, j, k + 1, N + 1, M)] : u_center;
                
                SCALAR lap = u_left + u_right + u_down + u_up + u_back + u_front - SCALAR(6.0) * u_center;
                new_u_vel[id] = u_center + coeff * lap;
            }
        }
    }

    // Diffusion of v component  
    for (int k = 0; k < L; ++k) {
        for (int j = 1; j < M; ++j) {  // Skip boundaries at j=0 and j=M
            for (int i = 0; i < N; ++i) {
                int id = IXYZ(i, j, k, N, M + 1);
                SCALAR v_center = v_vel[id];
                
                // 6-point stencil for 3D Laplacian
                SCALAR v_left   = (i > 0)     ? v_vel[IXYZ(i - 1, j, k, N, M + 1)] : v_center;
                SCALAR v_right  = (i < N - 1) ? v_vel[IXYZ(i + 1, j, k, N, M + 1)] : v_center;
                SCALAR v_down   = v_vel[IXYZ(i, j - 1, k, N, M + 1)];
                SCALAR v_up     = v_vel[IXYZ(i, j + 1, k, N, M + 1)];
                SCALAR v_back   = (k > 0)     ? v_vel[IXYZ(i, j, k - 1, N, M + 1)] : v_center;
                SCALAR v_front  = (k < L - 1) ? v_vel[IXYZ(i, j, k + 1, N, M + 1)] : v_center;
                
                SCALAR lap = v_left + v_right + v_down + v_up + v_back + v_front - SCALAR(6.0) * v_center;
                new_v_vel[id] = v_center + coeff * lap;
            }
        }
    }

    // Diffusion of w component
    for (int k = 1; k < L; ++k) {  // Skip boundaries at k=0 and k=L
        for (int j = 0; j < M; ++j) {
            for (int i = 0; i < N; ++i) {
                int id = IXYZ(i, j, k, N, M);
                SCALAR w_center = w_vel[id];
                
                // 6-point stencil for 3D Laplacian
                SCALAR w_left   = (i > 0)     ? w_vel[IXYZ(i - 1, j, k, N, M)] : w_center;
                SCALAR w_right  = (i < N - 1) ? w_vel[IXYZ(i + 1, j, k, N, M)] : w_center;
                SCALAR w_down   = (j > 0)     ? w_vel[IXYZ(i, j - 1, k, N, M)] : w_center;
                SCALAR w_up     = (j < M - 1) ? w_vel[IXYZ(i, j + 1, k, N, M)] : w_center;
                SCALAR w_back   = w_vel[IXYZ(i, j, k - 1, N, M)];
                SCALAR w_front  = w_vel[IXYZ(i, j, k + 1, N, M)];
                
                SCALAR lap = w_left + w_right + w_down + w_up + w_back + w_front - SCALAR(6.0) * w_center;
                new_w_vel[id] = w_center + coeff * lap;
            }
        }
    }
}

/**
 * @brief Apply global forces in 3D
 */
template <typename SCALAR>
void apply_force_3d(const int N, const int M, const int L, 
                    std::vector<SCALAR> &u_vel, std::vector<SCALAR> &v_vel, std::vector<SCALAR> &w_vel,
                    const SCALAR g = -9.8f, const SCALAR dt = 0.03f)
{
    // Apply gravity to v component (downward)
    int v_total = N * (M + 1) * L;
    for(int i = 0; i < v_total; i++)
    {
        v_vel[i] += g * 1.0 * dt;
    }
}

/**
 * @brief Get divergence of velocity field for MAC grid in 3D
 */
template <typename SCALAR>
void get_divergence_3d(const int N, const int M, const int L, 
                       const std::vector<SCALAR> &u_vel, const std::vector<SCALAR> &v_vel, 
                       const std::vector<SCALAR> &w_vel, std::vector<SCALAR> &divergence)
{
    // Original serial implementation (commented out)
    /*
    for (int k = 0; k < L; ++k) {
        for (int j = 0; j < M; ++j) {
            for (int i = 0; i < N; ++i) {
                int idx = IXYZ(i, j, k, N, M);
                
                SCALAR du_dx = u_vel[IXYZ(i + 1, j, k, N + 1, M)] - u_vel[IXYZ(i, j, k, N + 1, M)];
                SCALAR dv_dy = v_vel[IXYZ(i, j + 1, k, N, M + 1)] - v_vel[IXYZ(i, j, k, N, M + 1)];
                SCALAR dw_dz = w_vel[IXYZ(i, j, k + 1, N, M)] - w_vel[IXYZ(i, j, k, N, M)];
                
                divergence[idx] = du_dx + dv_dy + dw_dz;
            }
        }
    }
    */

    // TBB parallelized implementation
    tbb::parallel_for(tbb::blocked_range3d<int>(0, N, 0, M, 0, L),
        [&](const tbb::blocked_range3d<int>& range) {
            for (int i = range.pages().begin(); i != range.pages().end(); ++i) {
                for (int j = range.rows().begin(); j != range.rows().end(); ++j) {
                    for (int k = range.cols().begin(); k != range.cols().end(); ++k) {
                        int idx = IXYZ(i, j, k, N, M);
                        
                        SCALAR du_dx = u_vel[IXYZ(i + 1, j, k, N + 1, M)] - u_vel[IXYZ(i, j, k, N + 1, M)];
                        SCALAR dv_dy = v_vel[IXYZ(i, j + 1, k, N, M + 1)] - v_vel[IXYZ(i, j, k, N, M + 1)];
                        SCALAR dw_dz = w_vel[IXYZ(i, j, k + 1, N, M)] - w_vel[IXYZ(i, j, k, N, M)];
                        
                        divergence[idx] = du_dx + dv_dy + dw_dz;
                    }
                }
            }
        });
}

 /**
 * @brief Apply pressure gradient to velocity field for MAC grid in 3D (TBB parallelized)
 */
template <typename SCALAR>
void subtract_gradient_3d(const int N, const int M, const int L, 
                          std::vector<SCALAR> &u_vel, std::vector<SCALAR> &v_vel, 
                          std::vector<SCALAR> &w_vel, const std::vector<SCALAR> &pressure)
{
    // Original serial implementation (commented out)
    /*
    // Update u component
    for (int k = 0; k < L; ++k) {
        for (int j = 0; j < M; ++j) {
            for (int i = 1; i < N; ++i) {
                int idx = IXYZ(i, j, k, N + 1, M);
                u_vel[idx] -= (pressure[IXYZ(i, j, k, N, M)] - pressure[IXYZ(i - 1, j, k, N, M)]);
            }
        }
    }
    
    // Update v component
    for (int k = 0; k < L; ++k) {
        for (int j = 1; j < M; ++j) {
            for (int i = 0; i < N; ++i) {
                int idx = IXYZ(i, j, k, N, M + 1);
                v_vel[idx] -= (pressure[IXYZ(i, j, k, N, M)] - pressure[IXYZ(i, j - 1, k, N, M)]);
            }
        }
    }
    
    // Update w component
    for (int k = 1; k < L; ++k) {
        for (int j = 0; j < M; ++j) {
            for (int i = 0; i < N; ++i) {
                int idx = IXYZ(i, j, k, N, M);
                w_vel[idx] -= (pressure[IXYZ(i, j, k, N, M)] - pressure[IXYZ(i, j, k - 1, N, M)]);
            }
        }
    }
    */

    // TBB parallelized implementation
    // Update u component
    tbb::parallel_for(tbb::blocked_range3d<int>(1, N, 0, M, 0, L),
        [&](const tbb::blocked_range3d<int>& range) {
            for (int i = range.pages().begin(); i != range.pages().end(); ++i) {
                for (int j = range.rows().begin(); j != range.rows().end(); ++j) {
                    for (int k = range.cols().begin(); k != range.cols().end(); ++k) {
                        int idx = IXYZ(i, j, k, N + 1, M);
                        u_vel[idx] -= (pressure[IXYZ(i, j, k, N, M)] - pressure[IXYZ(i - 1, j, k, N, M)]);
                    }
                }
            }
        });
    
    // Update v component
    tbb::parallel_for(tbb::blocked_range3d<int>(0, N, 1, M, 0, L),
        [&](const tbb::blocked_range3d<int>& range) {
            for (int i = range.pages().begin(); i != range.pages().end(); ++i) {
                for (int j = range.rows().begin(); j != range.rows().end(); ++j) {
                    for (int k = range.cols().begin(); k != range.cols().end(); ++k) {
                        int idx = IXYZ(i, j, k, N, M + 1);
                        v_vel[idx] -= (pressure[IXYZ(i, j, k, N, M)] - pressure[IXYZ(i, j - 1, k, N, M)]);
                    }
                }
            }
        });
    
    // Update w component
    tbb::parallel_for(tbb::blocked_range3d<int>(0, N, 0, M, 1, L),
        [&](const tbb::blocked_range3d<int>& range) {
            for (int i = range.pages().begin(); i != range.pages().end(); ++i) {
                for (int j = range.rows().begin(); j != range.rows().end(); ++j) {
                    for (int k = range.cols().begin(); k != range.cols().end(); ++k) {
                        int idx = IXYZ(i, j, k, N, M);
                        w_vel[idx] -= (pressure[IXYZ(i, j, k, N, M)] - pressure[IXYZ(i, j, k - 1, N, M)]);
                    }
                }
            }
        });
}


/**
 * @brief Apply dissipation to scalar field in 3D (TBB parallelized)
 */
template <typename SCALAR>
void dissipate_3d(const int N, const int M, const int L, std::vector<SCALAR> &field, 
                  const SCALAR dissipation_rate, const SCALAR dt)
{
    SCALAR factor = SCALAR(1) / (SCALAR(1) + dt * dissipation_rate);
    
    // Original serial implementation (commented out)
    /*
    for (int k = 0; k < L; ++k) {
        for (int j = 0; j < M; ++j) {
            for (int i = 0; i < N; ++i) {
                int idx = IXYZ(i, j, k, N, M);
                field[idx] *= factor;
            }
        }
    }
    */

    // TBB parallelized implementation
    tbb::parallel_for(tbb::blocked_range3d<int>(0, N, 0, M, 0, L),
        [&](const tbb::blocked_range3d<int>& range) {
            for (int i = range.pages().begin(); i != range.pages().end(); ++i) {
                for (int j = range.rows().begin(); j != range.rows().end(); ++j) {
                    for (int k = range.cols().begin(); k != range.cols().end(); ++k) {
                        int idx = IXYZ(i, j, k, N, M);
                        field[idx] *= factor;
                    }
                }
            }
        });
}

#endif // STABLE_FLUID_3D_H
