#include <cuda_runtime.h>
#include <cstdint>
#include "math.cuh"

// ==========================================
// Kernel: 计算 L1 Loss 和像素级梯度 (dL/dPixel)
// ==========================================
__global__ void compute_l1_loss_and_gradient_kernel(
    int width, int height,
    const uint8_t* render_buffer, // 渲染出的图像 (BGRA, 0-255)
    const uint8_t* gt_buffer,     // 真实的 Ground Truth 图像 (BGRA, 0-255)
    float3* out_dL_dpixels,       // 输出：每个像素的 RGB 梯度
    float* out_total_loss         // 输出：累加的总 Loss
) {
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;

    if (px >= width || py >= height) return;

    int pixel_idx = (py * width + px) * 4;

    // 1. 读取渲染颜色与真实颜色 (将其从 0-255 归一化到 0.0-1.0 空间进行计算)
    // 注意：内存里是 B G R A
    float3 render_color = make_float3(
        render_buffer[pixel_idx + 2] / 255.0f, // R
        render_buffer[pixel_idx + 1] / 255.0f, // G
        render_buffer[pixel_idx + 0] / 255.0f  // B
    );

    float3 gt_color = make_float3(
        gt_buffer[pixel_idx + 2] / 255.0f, // R
        gt_buffer[pixel_idx + 1] / 255.0f, // G
        gt_buffer[pixel_idx + 0] / 255.0f  // B
    );

    // 2. 计算 L1 差异
    float3 diff = render_color - gt_color;
    float pixel_loss = abs(diff.x) + abs(diff.y) + abs(diff.z);

    // 将当前像素的 Loss 累加到全局变量中
    // 注意：在数百万线程中大量使用 atomicAdd 浮点数会极大地拖慢性能。
    // 在生产环境中应使用 Block Reduce 规约，但为了第一版代码的简洁易读，我们先暴力累加。
    atomicAdd(out_total_loss, pixel_loss);

    // 3. 计算对当前像素的梯度 (dL / dPixel)
    // 根据 L1 Loss 的导数：如果 render > gt，梯度为正；反之梯度为负
    // 此外，我们需要除以总通道数或像素数来做均值化，这里为了保持梯度幅度，先暂不除以 N
    float3 grad = make_float3(
        diff.x > 0.0f ? 1.0f : (diff.x < 0.0f ? -1.0f : 0.0f),
        diff.y > 0.0f ? 1.0f : (diff.y < 0.0f ? -1.0f : 0.0f),
        diff.z > 0.0f ? 1.0f : (diff.z < 0.0f ? -1.0f : 0.0f)
    );

    // 保存梯度，供下一步反向光栅化 (Backward Rasterization) 使用
    // 我们将其存为一维数组，按照 Y * Width + X 索引
    out_dL_dpixels[py * width + px] = grad;
}