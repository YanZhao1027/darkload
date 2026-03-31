#include <cuda_runtime.h>
#include <math.h>
#include "state.cuh"

// ==========================================
// 辅助设备函数：单变量的 Adam 步进计算
// ==========================================
__device__ inline void adam_step_scalar(
    float& param, float grad, float& m, float& v,
    float lr, float b1, float b2, float eps, int step
) {
    // 1. 更新有偏一阶矩估计 (动量 Momentum)
    m = b1 * m + (1.0f - b1) * grad;
    // 2. 更新有偏二阶矩估计 (方差 Variance)
    v = b2 * v + (1.0f - b2) * grad * grad;
    
    // 3. 偏差校正 (Bias correction，防止训练初期更新步子太小)
    float m_hat = m / (1.0f - powf(b1, step));
    float v_hat = v / (1.0f - powf(b2, step));
    
    // 4. 更新参数
    param -= lr * m_hat / (sqrtf(v_hat) + eps);
}

// ==========================================
// 核心 Kernel：并行 Adam 优化器
// ==========================================
__global__ void adam_update_kernel(
    int num_points, int step,
    // 针对不同参数的独立学习率 (Learning Rates)
    float lr_pos, float lr_scale, float lr_rot, float lr_opac, float lr_sh,
    
    // --- Gradients (来自 backward.cu 的梯度数组) ---
    const float3* grad_pos, const float3* grad_scale, const float4* grad_rot,
    const float* grad_opac, const float3* grad_sh,
    
    // --- Parameters (需要被更新的 3DGS 属性) ---
    float3* pos, float3* scale, float4* rot, float* opac, float3* sh,
    
    // --- Adam States (一阶矩 m 和二阶矩 v) ---
    float3* m_pos, float3* v_pos,
    float3* m_scale, float3* v_scale,
    float4* m_rot, float4* v_rot,
    float* m_opac, float* v_opac,
    float3* m_sh, float3* v_sh
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    // Adam 标准超参数
    float b1 = 0.9f;
    float b2 = 0.999f;
    float eps = 1e-8f;

    // 1. 更新 3D 位置 (Position)
    adam_step_scalar(pos[idx].x, grad_pos[idx].x, m_pos[idx].x, v_pos[idx].x, lr_pos, b1, b2, eps, step);
    adam_step_scalar(pos[idx].y, grad_pos[idx].y, m_pos[idx].y, v_pos[idx].y, lr_pos, b1, b2, eps, step);
    adam_step_scalar(pos[idx].z, grad_pos[idx].z, m_pos[idx].z, v_pos[idx].z, lr_pos, b1, b2, eps, step);

    // 2. 更新 3D 缩放 (Scale)
    adam_step_scalar(scale[idx].x, grad_scale[idx].x, m_scale[idx].x, v_scale[idx].x, lr_scale, b1, b2, eps, step);
    adam_step_scalar(scale[idx].y, grad_scale[idx].y, m_scale[idx].y, v_scale[idx].y, lr_scale, b1, b2, eps, step);
    adam_step_scalar(scale[idx].z, grad_scale[idx].z, m_scale[idx].z, v_scale[idx].z, lr_scale, b1, b2, eps, step);

    // 3. 更新颜色 (SH DC)
    adam_step_scalar(sh[idx].x, grad_sh[idx].x, m_sh[idx].x, v_sh[idx].x, lr_sh, b1, b2, eps, step);
    adam_step_scalar(sh[idx].y, grad_sh[idx].y, m_sh[idx].y, v_sh[idx].y, lr_sh, b1, b2, eps, step);
    adam_step_scalar(sh[idx].z, grad_sh[idx].z, m_sh[idx].z, v_sh[idx].z, lr_sh, b1, b2, eps, step);

    // 4. 更新基础不透明度 (Opacity)
    adam_step_scalar(opac[idx], grad_opac[idx], m_opac[idx], v_opac[idx], lr_opac, b1, b2, eps, step);

    // 5. 更新旋转四元数 (Rotation)
    adam_step_scalar(rot[idx].x, grad_rot[idx].x, m_rot[idx].x, v_rot[idx].x, lr_rot, b1, b2, eps, step); // 实部 w
    adam_step_scalar(rot[idx].y, grad_rot[idx].y, m_rot[idx].y, v_rot[idx].y, lr_rot, b1, b2, eps, step); // 虚部 x
    adam_step_scalar(rot[idx].z, grad_rot[idx].z, m_rot[idx].z, v_rot[idx].z, lr_rot, b1, b2, eps, step); // 虚部 y
    adam_step_scalar(rot[idx].w, grad_rot[idx].w, m_rot[idx].w, v_rot[idx].w, lr_rot, b1, b2, eps, step); // 虚部 z

    // 【极其重要的一步：四元数归一化！】
    // 因为通过梯度下降胡乱更新后的四元数，其长度很可能不再是 1。
    // 如果不归一化，它转化出的旋转矩阵会变成一个“放大/缩小+扭曲”的怪物矩阵，导致画面瞬间变成黑屏 NaN。
    float4 q = rot[idx];
    float norm = sqrtf(q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w);
    if (norm > 0.0f) {
        rot[idx].x = q.x / norm;
        rot[idx].y = q.y / norm;
        rot[idx].z = q.z / norm;
        rot[idx].w = q.w / norm;
    }
}