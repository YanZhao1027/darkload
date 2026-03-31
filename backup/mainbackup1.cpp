#include <iostream>
#include <vector>
#include <random>
#include <cuda_runtime.h>
#include "window.hpp"
#include "state.cuh"

// 声明我们在 render.cu 中写好的胶水函数
extern void render_frame(
    GaussianData& gs, CameraState& cam,
    uint8_t* d_frame_buffer, 
    float2* d_uvs, int* d_radii, float* d_depths, float3* d_conics,
    uint64_t* d_keys_unsorted, uint64_t* d_keys_sorted,
    uint32_t* d_values_unsorted, uint32_t* d_values_sorted,
    int* d_num_instances, uint2* d_tile_ranges
);

// 辅助函数：初始化一个由随机彩色高斯点组成的“星团”
void init_dummy_scene(GaussianData& gs, int num_points) {
    gs.num_points = num_points;
    gs.max_points = num_points; // 初始设为相等，后续加上分裂剔除时再放大容量

    // CPU 端分配临时数组
    std::vector<float3> h_pos(num_points);
    std::vector<float3> h_scale(num_points);
    std::vector<float4> h_rot(num_points);
    std::vector<float>  h_opacity(num_points);
    std::vector<float3> h_sh_dc(num_points);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist_pos(-2.0f, 2.0f);
    std::uniform_real_distribution<float> dist_color(0.0f, 1.0f);

    for (int i = 0; i < num_points; ++i) {
        // 随机位置 (-2 到 2 的立方体内)
        h_pos[i] = make_float3(dist_pos(rng), dist_pos(rng), dist_pos(rng));
        // 缩放：统一设为很小的球体 (注意：这里存的是 log 激活前的值，我们假设直接用极小值)
        h_scale[i] = make_float3(0.05f, 0.05f, 0.05f); 
        // 旋转：无旋转 (单位四元数)
        h_rot[i] = make_float4(1.0f, 0.0f, 0.0f, 0.0f);
        // 不透明度：极高 (Sigmoid(2.0) ≈ 0.88)
        h_opacity[i] = 2.0f;
        // 颜色：随机 RGB
        h_sh_dc[i] = make_float3(dist_color(rng), dist_color(rng), dist_color(rng));
    }

    // GPU 端分配显存 (VRAM)
    cudaMalloc(&gs.positions, num_points * sizeof(float3));
    cudaMalloc(&gs.scales,    num_points * sizeof(float3));
    cudaMalloc(&gs.rotations, num_points * sizeof(float4));
    cudaMalloc(&gs.opacities, num_points * sizeof(float));
    cudaMalloc(&gs.sh_dc,     num_points * sizeof(float3));

    // 将数据从 CPU 拷贝到 GPU
    cudaMemcpy(gs.positions, h_pos.data(), num_points * sizeof(float3), cudaMemcpyHostToDevice);
    cudaMemcpy(gs.scales,    h_scale.data(), num_points * sizeof(float3), cudaMemcpyHostToDevice);
    cudaMemcpy(gs.rotations, h_rot.data(), num_points * sizeof(float4), cudaMemcpyHostToDevice);
    cudaMemcpy(gs.opacities, h_opacity.data(), num_points * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(gs.sh_dc,     h_sh_dc.data(), num_points * sizeof(float3), cudaMemcpyHostToDevice);
    
    std::cout << "[Scene] 成功初始化 " << num_points << " 个高斯点至显存.\n";
}

int main() {
    system("chcp 65001 > nul");
    std::cout << "--- Hardcore 3DGS 引擎启动 ---\n";

    // ==========================================
    // 1. 初始化相机 (Camera Setup)
    // ==========================================
    CameraState cam;
    cam.width = 800;
    cam.height = 600;
    cam.focal_x = 800.0f; // 焦距决定视场角 (FOV)
    cam.focal_y = 800.0f;
    
    // 设置 View 矩阵：为了能看到原点 (0,0,0) 的星团，
    // 我们把相机向后拉 5 个单位，即世界坐标的 Z 在相机视角下 +5
    float view_mat[16] = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 6.0f,  // 注意这里：把所有物体沿 Z 轴推远 6 米
        0.0f, 0.0f, 0.0f, 1.0f
    };
    memcpy(cam.view_matrix, view_mat, 16 * sizeof(float));

    // ==========================================
    // 2. 初始化高斯数据 (Data Setup)
    // ==========================================
    GaussianData gs;
    int num_gaussians = 20000; // 2 万个测试点
    init_dummy_scene(gs, num_gaussians);

    // ==========================================
    // 3. 分配渲染管线所需的 Workspace 显存
    // ==========================================
    std::cout << "[Memory] 正在分配渲染管线临时显存...\n";
    float2* d_uvs;       cudaMalloc(&d_uvs, gs.max_points * sizeof(float2));
    int* d_radii;     cudaMalloc(&d_radii, gs.max_points * sizeof(int));
    float* d_depths;    cudaMalloc(&d_depths, gs.max_points * sizeof(float));
    float3* d_conics;    cudaMalloc(&d_conics, gs.max_points * sizeof(float3));

    // 排序需要的实例数组容量 (假设每个点最多覆盖 16 个 Tile)
    int max_instances = gs.max_points * 64; 
    uint64_t* d_keys_unsorted;   cudaMalloc(&d_keys_unsorted, max_instances * sizeof(uint64_t));
    uint64_t* d_keys_sorted;     cudaMalloc(&d_keys_sorted, max_instances * sizeof(uint64_t));
    uint32_t* d_values_unsorted; cudaMalloc(&d_values_unsorted, max_instances * sizeof(uint32_t));
    uint32_t* d_values_sorted;   cudaMalloc(&d_values_sorted, max_instances * sizeof(uint32_t));
    
    int* d_num_instances; cudaMalloc(&d_num_instances, sizeof(int));
    
    int num_tiles = ((cam.width + 15) / 16) * ((cam.height + 15) / 16);
    uint2* d_tile_ranges; cudaMalloc(&d_tile_ranges, num_tiles * sizeof(uint2));

    // 帧缓冲区 (Frame Buffer: BGRA)
    uint8_t* d_frame_buffer;
    cudaMalloc(&d_frame_buffer, cam.width * cam.height * 4 * sizeof(uint8_t));

    // ==========================================
    // 4. 调用 CUDA 渲染核心！
    // ==========================================
    std::cout << "[Render] 正在 GPU 上执行前向光栅化...\n";
    render_frame(gs, cam, d_frame_buffer, 
                 d_uvs, d_radii, d_depths, d_conics,
                 d_keys_unsorted, d_keys_sorted, d_values_unsorted, d_values_sorted,
                 d_num_instances, d_tile_ranges);

    // 【添加这几行诊断探针！】
    int host_num_instances = 0;
    cudaMemcpy(&host_num_instances, d_num_instances, sizeof(int), cudaMemcpyDeviceToHost);
    std::cout << "[Debug] 生成的高斯分身总数 (Instances): " << host_num_instances << "\n";
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::cerr << "[Fatal] CUDA 发生致命错误: " << cudaGetErrorString(err) << "\n";
    }

    // ==========================================
    // 5. 将结果拷回 CPU 并用 Win32 绘制
    // ==========================================
    Image final_img;
    final_img.width = cam.width;
    final_img.height = cam.height;
    final_img.pixels.resize(cam.width * cam.height * 4);
    
    // 把 GPU 算好的图拉回内存
    cudaMemcpy(final_img.pixels.data(), d_frame_buffer, cam.width * cam.height * 4, cudaMemcpyDeviceToHost);

    std::cout << "[Display] 启动 Win32 窗口...\n";
    Win32Window app(cam.width, cam.height, "Hardcore 3DGS - First Render!");
    app.SetImage(&final_img);
    app.Show();
    app.RunLoop();

    return 0;
}