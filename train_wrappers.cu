// ==========================================
// 文件: train_wrappers.cu
// 作用: 为 main.cpp 提供调用 CUDA Kernel 的 C++ 接口
// ==========================================
#include <cuda_runtime.h>
#include <iostream>

// =========================================================
// 1. 声明各个 .cu 文件里的 __global__ 核函数 (Kernel Declarations)
// =========================================================

// 来自 loss.cu
extern __global__ void compute_loss_kernel(
    int width, int height,
    const uint8_t* render_img, const uint8_t* target_img,
    float* dL_dpixels, float* out_loss
);

// 来自 backward.cu (反向光栅化)
extern __global__ void backward_rasterize_kernel(
    int width, int height, int num_points,
    const float2* uvs, const int* radii, const float3* conics, const float* opacities, const float3* colors,
    const uint2* tile_ranges, const uint32_t* values_sorted,
    const float* dL_dpixels,
    float2* dL_duvs, float3* dL_dconics, float3* dL_dcolors, float* dL_dopacities
);

// 来自 backward.cu (我们手搓的反向投影)
extern __global__ void backward_project_kernel(
    int num_points,
    const float3* orig_points, const float3* scales, const float4* rotations,
    const float* view_matrix, float focal_x, float focal_y, int width, int height,
    const float3* dL_dconics, const float2* dL_duvs,
    float3* dL_dpositions, float3* dL_dscales, float4* dL_drotations
);

// 来自 optimizer.cu (我们手搓的 Adam)
extern __global__ void adam_step_kernel(
    int num_points, int step,
    float beta1, float beta2, float eps,
    float lr_pos, float lr_scale, float lr_rot, float lr_color,
    float3* positions, float3* scales, float4* rotations, float3* colors,
    const float3* dL_dpositions, const float3* dL_dscales, 
    const float4* dL_drotations, const float3* dL_dcolors,
    float3* m_pos, float3* m_scale, float4* m_rot, float3* m_color,
    float3* v_pos, float3* v_scale, float4* v_rot, float3* v_color
);


// =========================================================
// 2. 实现供 main.cpp 调用的 Host Wrapper 函数
// =========================================================

// 辅助宏：每次调用 Kernel 后检查是否有显存越界或配置错误
#define CHECK_CUDA(call_name) \
    cudaError_t err_##call_name = cudaGetLastError(); \
    if (err_##call_name != cudaSuccess) { \
        std::cerr << "[Kernel Error] " << #call_name << " failed: " \
                  << cudaGetErrorString(err_##call_name) << std::endl; \
    }

void compute_loss_wrapper(
    int width, int height,
    const uint8_t* render_img, const uint8_t* target_img,
    float* dL_dpixels, float* out_loss
) {
    int total_pixels = width * height;
    int threads = 256;
    int blocks = (total_pixels + threads - 1) / threads; // 按像素并发

    compute_loss_kernel<<<blocks, threads>>>(
        width, height, render_img, target_img, dL_dpixels, out_loss
    );
    CHECK_CUDA(compute_loss_kernel);
}

void backward_rasterize_wrapper(
    int width, int height, int num_points,
    const float2* uvs, const int* radii, const float3* conics, const float* opacities, const float3* colors,
    const uint2* tile_ranges, const uint32_t* values_sorted,
    const float* dL_dpixels,
    float2* dL_duvs, float3* dL_dconics, float3* dL_dcolors, float* dL_dopacities
) {
    // 反向光栅化通常也是按照像素级并发，或者按 tile 并发。这里假设按像素并发。
    int total_pixels = width * height;
    int threads = 256;
    int blocks = (total_pixels + threads - 1) / threads;

    backward_rasterize_kernel<<<blocks, threads>>>(
        width, height, num_points,
        uvs, radii, conics, opacities, colors,
        tile_ranges, values_sorted,
        dL_dpixels,
        dL_duvs, dL_dconics, dL_dcolors, dL_dopacities
    );
    CHECK_CUDA(backward_rasterize_kernel);
}

void backward_project_wrapper(
    int num_points,
    const float3* orig_points, const float3* scales, const float4* rotations,
    const float* view_matrix, float focal_x, float focal_y, int width, int height,
    const float3* dL_dconics, const float2* dL_duvs,
    float3* dL_dpositions, float3* dL_dscales, float4* dL_drotations
) {
    int threads = 256;
    int blocks = (num_points + threads - 1) / threads; // 按高斯点并发

    backward_project_kernel<<<blocks, threads>>>(
        num_points, orig_points, scales, rotations,
        view_matrix, focal_x, focal_y, width, height,
        dL_dconics, dL_duvs,
        dL_dpositions, dL_dscales, dL_drotations
    );
    CHECK_CUDA(backward_project_kernel);
}

void adam_step_wrapper(
    int num_points, int step,
    float beta1, float beta2, float eps,
    float lr_pos, float lr_scale, float lr_rot, float lr_color,
    float3* positions, float3* scales, float4* rotations, float3* colors,
    const float3* dL_dpositions, const float3* dL_dscales, 
    const float4* dL_drotations, const float3* dL_dcolors,
    float3* m_pos, float3* m_scale, float4* m_rot, float3* m_color,
    float3* v_pos, float3* v_scale, float4* v_rot, float3* v_color
) {
    int threads = 256;
    int blocks = (num_points + threads - 1) / threads; // 按高斯点并发

    adam_step_kernel<<<blocks, threads>>>(
        num_points, step,
        beta1, beta2, eps,
        lr_pos, lr_scale, lr_rot, lr_color,
        positions, scales, rotations, colors,
        dL_dpositions, dL_dscales, dL_drotations, dL_dcolors,
        m_pos, m_scale, m_rot, m_color,
        v_pos, v_scale, v_rot, v_color
    );
    CHECK_CUDA(adam_step_kernel);
}