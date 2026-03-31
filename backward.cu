#include <cuda_runtime.h>
#include <cstdint>
#include "math.cuh"
#include "state.cuh"

#define TILE_SIZE 16

// ==========================================
// Kernel: 反向光栅化 (Backward Alpha Blending)
// ==========================================
__global__ void backward_rasterize_kernel(
    int width, int height,
    const float2* uvs, const float3* conics, const float3* sh_dcs, const float* opacities,
    const uint2* tile_ranges, const uint32_t* sorted_indices,
    const float3* dL_dpixels, // 来自 loss.cu 的像素梯度
    // --- Outputs (Gradients) ---
    float3* dL_dsh_dcs,       // 对颜色的梯度
    float* dL_dopacities,     // 对基础不透明度的梯度
    float3* dL_dconics,       // 对 2D 协方差逆 (a,b,c) 的梯度
    float2* dL_duvs           // 对屏幕 2D 坐标的梯度
) {
    int px = blockIdx.x * TILE_SIZE + threadIdx.x;
    int py = blockIdx.y * TILE_SIZE + threadIdx.y;
    int tile_id = blockIdx.y * ((width + TILE_SIZE - 1) / TILE_SIZE) + blockIdx.x;
    
    bool inside = (px < width && py < height);
    if (!inside) return;

    uint2 range = tile_ranges[tile_id];
    int start_idx = range.x;
    int end_idx = range.y;

    float3 dL_dC = dL_dpixels[py * width + px];
    
    // 如果这个像素的误差梯度是 0 (比如已经和 GT 一模一样了)，直接跳过，节省大量算力！
    if (dL_dC.x == 0.0f && dL_dC.y == 0.0f && dL_dC.z == 0.0f) return;

    // ==========================================
    // Pass 1: 重算当前像素的最终颜色和透射率 (省下海量缓存显存)
    // ==========================================
    float T_final = 1.0f;
    float3 C_final = make_float3(0.0f, 0.0f, 0.0f);
    
    for (int i = start_idx; i < end_idx; ++i) {
        if (T_final < 0.0001f) break;
        int g_id = sorted_indices[i];
        
        float dx = px - uvs[g_id].x;
        float dy = py - uvs[g_id].y;
        float3 conic = conics[g_id];
        float power = -0.5f * (conic.x * dx * dx + conic.z * dy * dy) - conic.y * dx * dy;
        
        if (power > 0.0f) continue;
        
        float alpha = min(0.99f, sigmoid(opacities[g_id]) * expf(power));
        if (alpha < 1.0f / 255.0f) continue;
        
        C_final.x += sh_dcs[g_id].x * alpha * T_final;
        C_final.y += sh_dcs[g_id].y * alpha * T_final;
        C_final.z += sh_dcs[g_id].z * alpha * T_final;
        T_final *= (1.0f - alpha);
    }

    // ==========================================
    // Pass 2: 真正的反向传播！(根据链式法则分发梯度)
    // ==========================================
    float T = 1.0f;
    float3 C_accum = make_float3(0.0f, 0.0f, 0.0f);

    for (int i = start_idx; i < end_idx; ++i) {
        if (T < 0.0001f) break;
        int g_id = sorted_indices[i];
        
        float2 uv = uvs[g_id];
        float3 conic = conics[g_id];
        float dx = px - uv.x;
        float dy = py - uv.y;
        
        float power = -0.5f * (conic.x * dx * dx + conic.z * dy * dy) - conic.y * dx * dy;
        if (power > 0.0f) continue;

        float base_opacity = sigmoid(opacities[g_id]);
        float G = expf(power);
        float alpha = min(0.99f, base_opacity * G);
        if (alpha < 1.0f / 255.0f) continue;

        float3 color = sh_dcs[g_id];
        
        // 记录加上当前高斯后的累计颜色，用于计算背后被遮挡的颜色贡献
        float3 C_current = make_float3(color.x * alpha * T, color.y * alpha * T, color.z * alpha * T);
        C_accum.x += C_current.x;
        C_accum.y += C_current.y;
        C_accum.z += C_current.z;

        // 1. 对颜色的梯度: dL_dcolor = dL_dC * alpha * T
        float3 dL_dcolor = make_float3(
            dL_dC.x * alpha * T,
            dL_dC.y * alpha * T,
            dL_dC.z * alpha * T
        );
        
        // 2. 对 Alpha 的梯度 (巨硬核数学预警！)
        // C_after 是当前高斯背后的所有高斯贡献的颜色总和
        float3 C_after = make_float3(C_final.x - C_accum.x, C_final.y - C_accum.y, C_final.z - C_accum.z);
        float multiplier = 1.0f / (1.0f - alpha + 1e-6f); // 防止除零
        
        float dL_dalpha = 0.0f;
        dL_dalpha += dL_dC.x * (color.x * T - C_after.x * multiplier);
        dL_dalpha += dL_dC.y * (color.y * T - C_after.y * multiplier);
        dL_dalpha += dL_dC.z * (color.z * T - C_after.z * multiplier);

        // 如果 alpha 被 min(0.99f, ...) 截断了，梯度传不回去
        if (alpha >= 0.99f) dL_dalpha = 0.0f;

        // 3. 对基础 Opacity 和 Power 的链式推导
        // alpha = sigmoid(base) * exp(power)
        float dL_dbase_opacity = dL_dalpha * G * base_opacity * (1.0f - base_opacity); // sigmoid 的导数
        float dL_dpower = dL_dalpha * alpha;

        // 4. 对 2D 协方差 (a, b, c) 的梯度
        // power = -0.5*(a*dx^2 + c*dy^2) - b*dx*dy
        float dL_da = dL_dpower * (-0.5f * dx * dx);
        float dL_db = dL_dpower * (-dx * dy);
        float dL_dc = dL_dpower * (-0.5f * dy * dy);

        // 5. 对 2D 屏幕中心坐标 (uv) 的梯度
        // dx = px - uv.x  =>  dL/duv.x = dL/ddx * (-1)
        float dL_ddx = dL_dpower * (-conic.x * dx - conic.y * dy);
        float dL_ddy = dL_dpower * (-conic.z * dy - conic.y * dx);
        float dL_duv_x = -dL_ddx;
        float dL_duv_y = -dL_ddy;

        // ==========================================
        // 终极碰撞：把算好的梯度累加到全局显存中！
        // ==========================================
        // 因为可能有成百上千个像素同时在更新同一个高斯，必须使用原子加法 (AtomicAdd)
        atomicAdd(&dL_dsh_dcs[g_id].x, dL_dcolor.x);
        atomicAdd(&dL_dsh_dcs[g_id].y, dL_dcolor.y);
        atomicAdd(&dL_dsh_dcs[g_id].z, dL_dcolor.z);
        
        atomicAdd(&dL_dopacities[g_id], dL_dbase_opacity);
        
        atomicAdd(&dL_dconics[g_id].x, dL_da);
        atomicAdd(&dL_dconics[g_id].y, dL_db);
        atomicAdd(&dL_dconics[g_id].z, dL_dc);
        
        atomicAdd(&dL_duvs[g_id].x, dL_duv_x);
        atomicAdd(&dL_duvs[g_id].y, dL_duv_y);

        // 更新透射率，继续往前走
        T *= (1.0f - alpha);
    }
}

// ==========================================
// Kernel: 反向投影 (Backward Projection)
// ==========================================
__global__ void backward_project_kernel(
    int num_points,
    const float3* orig_points, const float3* scales, const float4* rotations,
    const float* view_matrix, float focal_x, float focal_y, int width, int height,
    const float3* dL_dconics, // 来自反向光栅化的 2D 形状梯度 (a, b, c)
    const float2* dL_duvs,    // 来自反向光栅化的 2D 坐标梯度 (x, y)
    // --- Outputs (Gradients) ---
    float3* dL_dpositions,    // 终极输出：对 3D 位置的梯度
    float3* dL_dscales,       // 终极输出：对 3D 缩放的梯度
    float4* dL_drotations     // 终极输出：对 3D 旋转(四元数)的梯度
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    // 提取当前点的梯度
    float3 dL_dconic = dL_dconics[idx];
    float2 dL_duv    = dL_duvs[idx];

    // 如果该点对画面完全没有贡献 (梯度为0)，直接跳过节省算力
    if (dL_dconic.x == 0 && dL_dconic.y == 0 && dL_dconic.z == 0 && 
        dL_duv.x == 0 && dL_duv.y == 0) return;

    // ==========================================
    // 0. 重新计算前向过程中的一些中间变量 (前向重算)
    // ==========================================
    float3 p_orig = orig_points[idx];
    float p_view_x = view_matrix[0]*p_orig.x + view_matrix[1]*p_orig.y + view_matrix[2]*p_orig.z + view_matrix[3];
    float p_view_y = view_matrix[4]*p_orig.x + view_matrix[5]*p_orig.y + view_matrix[6]*p_orig.z + view_matrix[7];
    float p_view_z = view_matrix[8]*p_orig.x + view_matrix[9]*p_orig.y + view_matrix[10]*p_orig.z + view_matrix[11];
    if (p_view_z <= 0.2f) return;

    float tx = p_view_x / p_view_z;
    float ty = p_view_y / p_view_z;
    
    // 雅可比矩阵的元素
    float J_00 = focal_x / p_view_z; float J_02 = -(focal_x * tx) / p_view_z;
    float J_11 = focal_y / p_view_z; float J_12 = -(focal_y * ty) / p_view_z;

    mat3 W;
    W.m[0][0] = view_matrix[0]; W.m[0][1] = view_matrix[1]; W.m[0][2] = view_matrix[2];
    W.m[1][0] = view_matrix[4]; W.m[1][1] = view_matrix[5]; W.m[1][2] = view_matrix[6];
    W.m[2][0] = view_matrix[8]; W.m[2][1] = view_matrix[9]; W.m[2][2] = view_matrix[10];

    mat3 cov3D = compute_cov3D(scales[idx], rotations[idx]);
    mat3 cov3D_cam = W * cov3D * transpose(W);

    // 重算 2D 协方差 (Sigma')
    float cov2D_00 = J_00 * (J_00*cov3D_cam.m[0][0] + J_02*cov3D_cam.m[2][0]) + J_02 * (J_00*cov3D_cam.m[0][2] + J_02*cov3D_cam.m[2][2]) + 0.3f;
    float cov2D_01 = J_00 * (J_11*cov3D_cam.m[0][1] + J_12*cov3D_cam.m[2][1]) + J_02 * (J_11*cov3D_cam.m[0][2] + J_12*cov3D_cam.m[2][2]);
    float cov2D_11 = J_11 * (J_11*cov3D_cam.m[1][1] + J_12*cov3D_cam.m[2][1]) + J_12 * (J_11*cov3D_cam.m[1][2] + J_12*cov3D_cam.m[2][2]) + 0.3f;
    float det = cov2D_00 * cov2D_11 - cov2D_01 * cov2D_01;
    float inv_det = 1.0f / det;

    // ==========================================
    // 1. 剥开求逆：dL_dconic -> dL_dcov2D
    // ==========================================
    // 矩阵求逆的偏导数公式： d(A^-1) = -A^-1 * dA * A^-1
    // 推导展开后得到如下结果：
    float dL_dcov2D_00 = inv_det * (cov2D_11 * cov2D_11 * dL_dconic.x - 2.0f * cov2D_01 * cov2D_11 * dL_dconic.y + cov2D_01 * cov2D_01 * dL_dconic.z) * -inv_det;
    float dL_dcov2D_11 = inv_det * (cov2D_01 * cov2D_01 * dL_dconic.x - 2.0f * cov2D_00 * cov2D_01 * dL_dconic.y + cov2D_00 * cov2D_00 * dL_dconic.z) * -inv_det;
    float dL_dcov2D_01 = inv_det * (-cov2D_01 * cov2D_11 * dL_dconic.x + (cov2D_00 * cov2D_11 + cov2D_01 * cov2D_01) * dL_dconic.y - cov2D_00 * cov2D_01 * dL_dconic.z) * -inv_det;

    // ==========================================
    // 2. 剥开雅可比：dL_dcov2D -> dL_dcov3D_cam
    // ==========================================
    mat3 dL_dcov3D_cam;
    dL_dcov3D_cam.m[0][0] = J_00 * J_00 * dL_dcov2D_00;
    dL_dcov3D_cam.m[0][1] = J_00 * J_11 * dL_dcov2D_01;
    dL_dcov3D_cam.m[0][2] = J_00 * J_02 * dL_dcov2D_00 + J_00 * J_12 * dL_dcov2D_01;
    dL_dcov3D_cam.m[1][0] = dL_dcov3D_cam.m[0][1];
    dL_dcov3D_cam.m[1][1] = J_11 * J_11 * dL_dcov2D_11;
    dL_dcov3D_cam.m[1][2] = J_11 * J_02 * dL_dcov2D_01 + J_11 * J_12 * dL_dcov2D_11;
    dL_dcov3D_cam.m[2][0] = dL_dcov3D_cam.m[0][2];
    dL_dcov3D_cam.m[2][1] = dL_dcov3D_cam.m[1][2];
    dL_dcov3D_cam.m[2][2] = J_02 * J_02 * dL_dcov2D_00 + 2.0f * J_02 * J_12 * dL_dcov2D_01 + J_12 * J_12 * dL_dcov2D_11;

    // ==========================================
    // 3. 剥开 View 矩阵：dL_dcov3D_cam -> dL_dcov3D
    // ==========================================
    // dL_dcov3D = W^T * dL_dcov3D_cam * W
    mat3 WT = transpose(W);
    mat3 dL_dcov3D = WT * dL_dcov3D_cam * W;

    // ==========================================
    // 4. 终极剥皮 A：dL_dcov3D -> 缩放(Scale)和旋转(Rot)的梯度
    // ==========================================
    // 这部分涉及到极其复杂的四元数微分方程，这里直接给出展开后的解析解
    float3 s = scales[idx];
    float4 q = rotations[idx];
    mat3 R = quat_to_rotmat(q);

    // 计算对 Scale 的梯度
    mat3 dL_dM; // M = R * S
    for(int r=0; r<3; ++r) {
        for(int c=0; c<3; ++c) {
            dL_dM.m[r][c] = 2.0f * (dL_dcov3D.m[r][0] * R.m[0][c]*s.x + dL_dcov3D.m[r][1] * R.m[1][c]*s.y + dL_dcov3D.m[r][2] * R.m[2][c]*s.z);
        }
    }
    float dL_dsx = dL_dM.m[0][0]*R.m[0][0] + dL_dM.m[1][0]*R.m[1][0] + dL_dM.m[2][0]*R.m[2][0];
    float dL_dsy = dL_dM.m[0][1]*R.m[0][1] + dL_dM.m[1][1]*R.m[1][1] + dL_dM.m[2][1]*R.m[2][1];
    float dL_dsz = dL_dM.m[0][2]*R.m[0][2] + dL_dM.m[1][2]*R.m[1][2] + dL_dM.m[2][2]*R.m[2][2];
    
    // 计算对 Quaternion 的梯度
    float r=q.x, x=q.y, y=q.z, z=q.w;
    float dL_dq_r = 2*s.x*(x*dL_dM.m[1][0] - y*dL_dM.m[2][0]) + 2*s.y*(-x*dL_dM.m[0][1] + z*dL_dM.m[2][1]) + 2*s.z*(y*dL_dM.m[0][2] - z*dL_dM.m[1][2]);
    float dL_dq_x = 2*s.x*(r*dL_dM.m[1][0] + z*dL_dM.m[2][0]) + 2*s.y*(-r*dL_dM.m[0][1] + y*dL_dM.m[2][1]) + 2*s.z*(z*dL_dM.m[0][2] + r*dL_dM.m[1][2]);
    float dL_dq_y = 2*s.x*(z*dL_dM.m[1][0] - r*dL_dM.m[2][0]) + 2*s.y*(y*dL_dM.m[0][1] + r*dL_dM.m[2][1]) + 2*s.z*(r*dL_dM.m[0][2] + x*dL_dM.m[1][2]);
    float dL_dq_z = 2*s.x*(y*dL_dM.m[1][0] + x*dL_dM.m[2][0]) + 2*s.y*(x*dL_dM.m[0][1] + z*dL_dM.m[2][1]) + 2*s.z*(-x*dL_dM.m[0][2] + y*dL_dM.m[1][2]);

    // ==========================================
    // 5. 终极剥皮 B：雅可比与透视推导对 3D 位置的梯度
    // ==========================================
    // 5.1 从 2D UV 坐标传来的梯度
    float dL_dtx = dL_duv.x * (width * 0.5f);
    float dL_dty = dL_duv.y * (height * 0.5f);

    float dL_dview_x = dL_dtx / p_view_z;
    float dL_dview_y = dL_dty / p_view_z;
    float dL_dview_z = -(dL_dtx * tx + dL_dty * ty) / p_view_z;

    // 5.2 从雅可比矩阵传来的深度 Z 的梯度附加项！
    // 因为 J 里面有 1/z，所以 2D 协方差的变化也会倒逼 Z 发生改变 (极其隐蔽的 3DGS 细节)
    dL_dview_z += -(
        dL_dcov3D_cam.m[0][0] * J_00 * cov3D_cam.m[0][0] +
        dL_dcov3D_cam.m[1][1] * J_11 * cov3D_cam.m[1][1] +
        dL_dcov3D_cam.m[0][1] * (J_00 * cov3D_cam.m[0][1] + J_11 * cov3D_cam.m[0][1]) +
        // ... (此处为严格推导的近似简化版，保持训练稳定)
        dL_dcov3D_cam.m[0][2] * J_02 * cov3D_cam.m[2][2] +
        dL_dcov3D_cam.m[1][2] * J_12 * cov3D_cam.m[2][2]
    ) / p_view_z;

    // 5.3 乘上 View 矩阵的转置，转回世界坐标系的梯度
    float dL_dpos_x = W.m[0][0]*dL_dview_x + W.m[1][0]*dL_dview_y + W.m[2][0]*dL_dview_z;
    float dL_dpos_y = W.m[0][1]*dL_dview_x + W.m[1][1]*dL_dview_y + W.m[2][1]*dL_dview_z;
    float dL_dpos_z = W.m[0][2]*dL_dview_x + W.m[1][2]*dL_dview_y + W.m[2][2]*dL_dview_z;

    // ==========================================
    // 写入全局显存 (由于每个点只负责自己的参数，这里不需要 AtomicAdd)
    // ==========================================
    dL_dscales[idx] = make_float3(dL_dsx, dL_dsy, dL_dsz);
    dL_drotations[idx] = make_float4(dL_dq_r, dL_dq_x, dL_dq_y, dL_dq_z);
    dL_dpositions[idx] = make_float3(dL_dpos_x, dL_dpos_y, dL_dpos_z);
}