#include <cuda_runtime.h>
#include "math.cuh"
#include "state.cuh"

// 计算 3D 协方差矩阵 (Sigma = R * S * S^T * R^T)


// 核心 Kernel：将 3D 高斯投影到 2D 屏幕
__global__ void project_gaussians_kernel(
    int num_points,
    const float3* orig_points,  
    const float3* scales,       
    const float4* rotations,    
    const float* view_matrix,   
    float focal_x, float focal_y,
    int width, int height,
    // --- Outputs ---
    float3* out_cov2d_conic,    
    float2* out_uvs,            
    int* out_radii,
    float* out_depths           // <--- 【修复点 1】加上这个参数！
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    float3 p_orig = orig_points[idx];
    
    float p_view_x = view_matrix[0]*p_orig.x + view_matrix[1]*p_orig.y + view_matrix[2]*p_orig.z + view_matrix[3];
    float p_view_y = view_matrix[4]*p_orig.x + view_matrix[5]*p_orig.y + view_matrix[6]*p_orig.z + view_matrix[7];
    float p_view_z = view_matrix[8]*p_orig.x + view_matrix[9]*p_orig.y + view_matrix[10]*p_orig.z + view_matrix[11];

    if (p_view_z <= 0.2f) {
        out_radii[idx] = 0;
        return;
    }

    // 【修复点 2】记录深度值，这对于后续 CUB 进行基数排序至关重要！
    out_depths[idx] = p_view_z; 

    // 3. 计算 3D 协方差
    mat3 cov3D = compute_cov3D(scales[idx], rotations[idx]);

    // 4. 提取 View 矩阵的旋转部分 (3x3)
    mat3 W;
    W.m[0][0] = view_matrix[0]; W.m[0][1] = view_matrix[1]; W.m[0][2] = view_matrix[2];
    W.m[1][0] = view_matrix[4]; W.m[1][1] = view_matrix[5]; W.m[1][2] = view_matrix[6];
    W.m[2][0] = view_matrix[8]; W.m[2][1] = view_matrix[9]; W.m[2][2] = view_matrix[10];

    // 计算 W * Sigma3D * W^T
    mat3 cov3D_cam = W * cov3D * transpose(W);

    // 5. 构造雅可比矩阵 J 计算 2D 协方差 (Sigma' = J * cov3D_cam * J^T)
    float tx = p_view_x / p_view_z;
    float ty = p_view_y / p_view_z;
    
    float max_limit = 1.2f;
    tx = min(max(tx, -max_limit), max_limit);
    ty = min(max(ty, -max_limit), max_limit);

    float J_00 = focal_x / p_view_z; float J_02 = -(focal_x * tx) / p_view_z;
    float J_11 = focal_y / p_view_z; float J_12 = -(focal_y * ty) / p_view_z;

    float cov2D_00 = J_00 * (J_00*cov3D_cam.m[0][0] + J_02*cov3D_cam.m[2][0]) + 
                     J_02 * (J_00*cov3D_cam.m[0][2] + J_02*cov3D_cam.m[2][2]);
                     
    float cov2D_01 = J_00 * (J_11*cov3D_cam.m[0][1] + J_12*cov3D_cam.m[2][1]) + 
                     J_02 * (J_11*cov3D_cam.m[0][2] + J_12*cov3D_cam.m[2][2]);
                     
    float cov2D_11 = J_11 * (J_11*cov3D_cam.m[1][1] + J_12*cov3D_cam.m[2][1]) + 
                     J_12 * (J_11*cov3D_cam.m[1][2] + J_12*cov3D_cam.m[2][2]);

    cov2D_00 += 0.3f;
    cov2D_11 += 0.3f;

    float det = cov2D_00 * cov2D_11 - cov2D_01 * cov2D_01;
    if (det == 0.0f) {
        out_radii[idx] = 0;
        return;
    }
    
    float inv_det = 1.0f / det;
    float3 conic = make_float3(cov2D_11 * inv_det, -cov2D_01 * inv_det, cov2D_00 * inv_det);
    out_cov2d_conic[idx] = conic;

    float mid = 0.5f * (cov2D_00 + cov2D_11);
    float lambda1 = mid + sqrt(max(0.1f, mid * mid - det));
    float lambda2 = mid - sqrt(max(0.1f, mid * mid - det));
    int my_radius = ceil(3.0f * sqrt(max(lambda1, lambda2))); 
    
    out_radii[idx] = my_radius;

    out_uvs[idx] = make_float2(
        (tx + 1.0f) * width * 0.5f,
        (ty + 1.0f) * height * 0.5f
    );
}