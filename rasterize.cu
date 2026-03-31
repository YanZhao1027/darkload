#include <cuda_runtime.h>
#include "math.cuh"
#include "state.cuh"
#include <cstdint>

// 屏幕分块大小 (3DGS 标配 16x16)
#define TILE_SIZE 16

// ==========================================
// 前向光栅化 Kernel (Tile-based Alpha Blending)
// ==========================================
__global__ void rasterize_forward_kernel(
    int width, int height,
    const float2* uvs,              // 屏幕坐标 (来自 project.cu)
    const float3* conics,           // 2D协方差逆 (a, b, c) (来自 project.cu)
    const float3* sh_dcs,           // 高斯的颜色 (RGB)
    const float* opacities,         // 高斯的基础不透明度
    const uint2* tile_ranges,       // 每个 Tile 在排序后数组中的 [start, end) 索引范围
    const uint32_t* sorted_indices, // 按深度从前往后排序好的高斯 ID
    uint8_t* out_frame_buffer       // 最终的屏幕像素数组 (BGRA 格式，直接喂给 Win32!)
) {
    // 1. 确定当前线程负责的像素坐标
    int px = blockIdx.x * TILE_SIZE + threadIdx.x;
    int py = blockIdx.y * TILE_SIZE + threadIdx.y;
    
    // 当前 Tile 的一维 ID
    int tile_x = blockIdx.x;
    int tile_y = blockIdx.y;
    int grid_width = (width + TILE_SIZE - 1) / TILE_SIZE;
    int tile_id = tile_y * grid_width + tile_x;

    // 如果线程超出了屏幕范围，直接退出
    bool inside = (px < width && py < height);

    // 2. 获取当前 Tile 需要处理的高斯点范围
    // tile_ranges 存储了该 Tile 中第一个和最后一个高斯在 sorted_indices 中的位置
    uint2 range = tile_ranges[tile_id];
    int start_idx = range.x;
    int end_idx = range.y;

    // 3. 准备 Alpha 混合的累加器
    float T = 1.0f;           // 透射率 (Transmittance)，初始为 1 (完全透光)
    float3 color = make_float3(0.0f, 0.0f, 0.0f); // 累加的 RGB 颜色

    // 4. 从前往后遍历该 Tile 内的所有高斯点
    for (int i = start_idx; i < end_idx; ++i) {
        // 如果透射率已经极低 (画面已经不透明了)，提前终止！(Early Stop，极致性能的核心)
        if (T < 0.0001f) break; 
        
        // 我们只在有效像素内计算，但循环要在整个 Thread Block 内同步(如果是共享内存版本)
        // 这里为了代码精简，我们直接从全局显存读取 (V1版本)
        if (!inside) continue;

        // 获取当前高斯的真实 ID
        int gaussian_id = sorted_indices[i];

        // 读取 2D 坐标和协方差
        float2 uv = uvs[gaussian_id];
        float3 conic = conics[gaussian_id];

        // 计算当前像素到高斯中心的距离
        float dx = px - uv.x;
        float dy = py - uv.y;

        // 核心数学：计算高斯衰减指数 power
        // p = -0.5 * (a*dx^2 + c*dy^2) - b*dx*dy
        // 注意：conic.x = a, conic.y = b, conic.z = c
        float power = -0.5f * (conic.x * dx * dx + conic.z * dy * dy) - conic.y * dx * dy;

        // 如果像素离高斯中心太远 (3个标准差之外)，跳过计算以节省性能
        if (power > 0.0f) continue;

        // 计算最终的 Alpha 值 (结合了激活函数 sigmoid 后的基础不透明度)
        float base_opacity = sigmoid(opacities[gaussian_id]);
        float alpha = min(0.99f, base_opacity * expf(power));

        // 如果 Alpha 太小，对颜色没贡献，直接跳过
        if (alpha < 1.0f / 255.0f) continue;

        // 读取基础颜色 (为了简单，这里假设 sh_dc 已经经过了 sigmoid 或归一化到 0~1)
        float3 base_color = sh_dcs[gaussian_id];

        // Alpha Blending (体积渲染方程)
        color.x += base_color.x * alpha * T; // R
        color.y += base_color.y * alpha * T; // G
        color.z += base_color.z * alpha * T; // B

        // 更新透射率
        T = T * (1.0f - alpha);
    }

    // 5. 将计算好的颜色写入帧缓冲区 (Frame Buffer)
    if (inside) {
        // 加上背景色 (通常是黑色或白色，这里假设背景是纯黑的 T * 0)
        
        // 转换为 0~255 的整数
        uint8_t r = (uint8_t)(min(1.0f, max(0.0f, color.x)) * 255.0f);
        uint8_t g = (uint8_t)(min(1.0f, max(0.0f, color.y)) * 255.0f);
        uint8_t b = (uint8_t)(min(1.0f, max(0.0f, color.z)) * 255.0f);

        // 计算在一维数组中的索引 (每个像素占 4 个字节：BGRA)
        int pixel_idx = (py * width + px) * 4;

        // 【极其重要】为了直接配合 Win32 的 StretchDIBits，我们按 B-G-R-A 顺序写入！
        out_frame_buffer[pixel_idx + 0] = b; // Blue
        out_frame_buffer[pixel_idx + 1] = g; // Green
        out_frame_buffer[pixel_idx + 2] = r; // Red
        out_frame_buffer[pixel_idx + 3] = 255; // Alpha
    }
}