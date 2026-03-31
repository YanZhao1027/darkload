#pragma once
#include <cuda_runtime.h>

// ==========================================
// 1. 相机与视图状态
// ==========================================
struct CameraState {
    int width;
    int height;
    float focal_x;
    float focal_y;
    float view_matrix[16]; // 4x4 外参矩阵 (按行优先存储)
};

// ==========================================
// 2. 3D 高斯核心数据 (SoA 架构，极致压榨显存带宽)
// ==========================================
struct GaussianData {
    int num_points;           // 当前高斯点的数量
    int max_points;           // 预先分配的最大显存容量

    // --- 前向渲染参数 (Forward Parameters) ---
    float3* positions;        // 中心坐标 (x, y, z)
    float3* scales;           // 缩放因子 (sx, sy, sz)
    float4* rotations;        // 旋转四元数 (qw, qx, qy, qz)
    float* opacities;        // 不透明度 (alpha)
    float3* sh_dc;            // 基础颜色 (Spherical Harmonics 0阶，RGB)
    
    // 注意：如果是完整的 3DGS，这里还需要高阶 SH 球谐系数。
    // 为了起步顺利，我们先只用基础颜色 (SH DC)，这能省下大量显存和计算。

    // --- 反向传播梯度预留 (Backward Gradients) ---
    // 等我们写反向传播时，会在这里加入 grad_positions 等指针
};