#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <iostream>
#include "state.cuh"
#include "math.cuh"
#include <cstdint>

#define TILE_SIZE 16

// ==========================================
// 胶水 Kernel 1：生成排序键 (Duplicate & Generate Keys)
// ==========================================
__global__ void generate_keys_kernel(
    int num_points, int width, int height,int max_instances,
    const float2* uvs, const int* radii, const float* depths,
    uint64_t* out_keys, uint32_t* out_values, int* out_num_instances
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    int radius = radii[idx];
    if (radius <= 0) return; // 剔除不可见点

    float2 uv = uvs[idx];
    
    // 计算高斯覆盖的 Tile 范围
    int min_tx = max(0, (int)(uv.x - radius) / TILE_SIZE);
    int min_ty = max(0, (int)(uv.y - radius) / TILE_SIZE);
    int max_tx = min((width + TILE_SIZE - 1) / TILE_SIZE - 1, (int)(uv.x + radius) / TILE_SIZE);
    int max_ty = min((height + TILE_SIZE - 1) / TILE_SIZE - 1, (int)(uv.y + radius) / TILE_SIZE);

    int grid_width = (width + TILE_SIZE - 1) / TILE_SIZE;

    // 将浮点深度转换为可按位比较的 uint32 (假设深度 > 0)
    uint32_t depth_ui = *(uint32_t*)&depths[idx];

    // 为每个覆盖的 Tile 生成一个 Key
    for (int ty = min_ty; ty <= max_ty; ++ty) {
        for (int tx = min_tx; tx <= max_tx; ++tx) {
            uint64_t tile_id = ty * grid_width + tx;
            
            // 拼接 64位 Key: 高 32位是 Tile ID, 低 32位是 Depth
            uint64_t key = (tile_id << 32) | depth_ui;
            
            // 使用原子加法动态分配输出位置 (纯底层的暴力美学)
            int insert_idx = atomicAdd(out_num_instances, 1);
            
            if (insert_idx < max_instances) {
                out_keys[insert_idx] = key;
                out_values[insert_idx] = idx;
            }
        }
    }
}

// ==========================================
// 胶水 Kernel 2：识别 Tile 边界 (Identify Tile Ranges)
// ==========================================
__global__ void identify_tile_ranges_kernel(
    int num_instances,
    const uint64_t* sorted_keys,
    uint2* out_tile_ranges
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_instances) return;

    uint64_t key = sorted_keys[idx];
    uint32_t tile_id = key >> 32;

    if (idx == 0) {
        out_tile_ranges[tile_id].x = 0;
    } else {
        uint64_t prev_key = sorted_keys[idx - 1];
        uint32_t prev_tile_id = prev_key >> 32;
        
        // 当 Tile ID 发生变化时，记录上一个 Tile 的结束点和当前 Tile 的起始点
        if (tile_id != prev_tile_id) {
            out_tile_ranges[tile_id].x = idx;        // 新 Tile 开始
            out_tile_ranges[prev_tile_id].y = idx;   // 旧 Tile 结束
        }
    }

    if (idx == num_instances - 1) {
        out_tile_ranges[tile_id].y = num_instances;
    }
}

// 声明外部的投影和光栅化 Kernel (假设在 project.cu 和 rasterize.cu)
// ==========================================
// 声明外部的投影和光栅化 Kernel
// ==========================================

extern __global__ void project_gaussians_kernel(
    int num_points,
    const float3* orig_points,
    const float3* scales,
    const float4* rotations,
    const float* view_matrix,
    float focal_x, float focal_y,
    int width, int height,
    float3* out_cov2d_conic,
    float2* out_uvs,
    int* out_radii,
    float* out_depths  // <--- 之前打补丁加上的深度输出
);

extern __global__ void rasterize_forward_kernel(
    int width, int height,
    const float2* uvs,
    const float3* conics,
    const float3* sh_dcs,
    const float* opacities,
    const uint2* tile_ranges,
    const uint32_t* sorted_indices,
    uint8_t* out_frame_buffer
);

// ==========================================
// Host 端主调度函数：跑通一帧的完整生命周期
// ==========================================
void render_frame(
    GaussianData& gs, CameraState& cam,
    uint8_t* d_frame_buffer, // GPU 显存中的 BGRA 像素数组
    // --- 预先分配的 Workspace 显存指针 (生产环境应封装进结构体) ---
    float2* d_uvs, int* d_radii, float* d_depths, float3* d_conics,
    uint64_t* d_keys_unsorted, uint64_t* d_keys_sorted,
    uint32_t* d_values_unsorted, uint32_t* d_values_sorted,
    int* d_num_instances, uint2* d_tile_ranges
) {
    int threads = 256;
    int blocks = (gs.num_points + threads - 1) / threads;

    // 1. 清理背景 (纯黑)
    cudaMemset(d_frame_buffer, 0, cam.width * cam.height * 4);
    cudaMemset(d_num_instances, 0, sizeof(int));
    
    int num_tiles = ((cam.width + TILE_SIZE - 1) / TILE_SIZE) * ((cam.height + TILE_SIZE - 1) / TILE_SIZE);
    cudaMemset(d_tile_ranges, 0, num_tiles * sizeof(uint2));

    // 2. 前向投影
    int max_instances = gs.max_points * 64;
    // ==========================================
    // 1.5 为 View 矩阵办理 GPU "签证" (修复非法内存访问！)
    // ==========================================
    float* d_view_matrix;
    cudaMalloc(&d_view_matrix, 16 * sizeof(float));
    cudaMemcpy(d_view_matrix, cam.view_matrix, 16 * sizeof(float), cudaMemcpyHostToDevice);

    // ==========================================
    // 2. 前向投影
    // ==========================================
    project_gaussians_kernel<<<blocks, threads>>>(
        gs.num_points, gs.positions, gs.scales, gs.rotations,
        d_view_matrix, cam.focal_x, cam.focal_y, cam.width, cam.height, // <--- 这里改成 d_view_matrix
        d_conics, d_uvs, d_radii, d_depths
    );
    cudaDeviceSynchronize();

    // 投影完了，销毁签证释放显存
    cudaFree(d_view_matrix);

    // 3. 生成排序键 (复制高斯)
    generate_keys_kernel<<<blocks, threads>>>(
        gs.num_points, cam.width, cam.height, max_instances, // <--- 加上 max_instances
        d_uvs, d_radii, d_depths,
        d_keys_unsorted, d_values_unsorted, d_num_instances
    );
    cudaDeviceSynchronize();

    // 将生成的实例总数拷回 CPU 用于配置后续 Kernel
    int host_num_instances = 0;
    cudaMemcpy(&host_num_instances, d_num_instances, sizeof(int), cudaMemcpyDeviceToHost);
    
    if (host_num_instances == 0) return; // 画面中没有高斯点

    // 4. 调用 CUB 进行极速基数排序
    size_t temp_storage_bytes = 0;
    void* d_temp_storage = nullptr;
    
    // 第一遍：获取所需的临时显存大小
    cub::DeviceRadixSort::SortPairs(nullptr, temp_storage_bytes, 
        d_keys_unsorted, d_keys_sorted, d_values_unsorted, d_values_sorted, host_num_instances);
    
    cudaMalloc(&d_temp_storage, temp_storage_bytes);
    
    // 第二遍：执行真正的排序
    cub::DeviceRadixSort::SortPairs(d_temp_storage, temp_storage_bytes, 
        d_keys_unsorted, d_keys_sorted, d_values_unsorted, d_values_sorted, host_num_instances);
    
    cudaFree(d_temp_storage);

    // 5. 识别 Tile 边界
    int instance_blocks = (host_num_instances + threads - 1) / threads;
    identify_tile_ranges_kernel<<<instance_blocks, threads>>>(
        host_num_instances, d_keys_sorted, d_tile_ranges
    );
    cudaDeviceSynchronize();

    // 6. 执行光栅化渲染！
    dim3 block_dim(TILE_SIZE, TILE_SIZE);
    dim3 grid_dim((cam.width + TILE_SIZE - 1) / TILE_SIZE, (cam.height + TILE_SIZE - 1) / TILE_SIZE);
    
    rasterize_forward_kernel<<<grid_dim, block_dim>>>(
        cam.width, cam.height,
        d_uvs, d_conics, gs.sh_dc, gs.opacities,
        d_tile_ranges, d_values_sorted,
        d_frame_buffer
    );
    cudaDeviceSynchronize();
}