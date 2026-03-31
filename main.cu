#include <iostream>
#include <vector>
#include <random>
#include <cuda_runtime.h>
#include "io.hpp"
#include "window.hpp"
#include "state.cuh"

// ==========================================
// 声明我们手搓的所有外部 Kernel 和调度函数
// ==========================================
extern void render_frame(
    GaussianData& gs, CameraState& cam, uint8_t* d_frame_buffer, 
    float2* d_uvs, int* d_radii, float* d_depths, float3* d_conics,
    uint64_t* d_keys_unsorted, uint64_t* d_keys_sorted, uint32_t* d_values_unsorted, uint32_t* d_values_sorted,
    int* d_num_instances, uint2* d_tile_ranges
);

extern __global__ void compute_l1_loss_and_gradient_kernel(
    int width, int height, const uint8_t* render_buffer, const uint8_t* gt_buffer,
    float3* out_dL_dpixels, float* out_total_loss
);

extern __global__ void backward_rasterize_kernel(
    int width, int height,
    const float2* uvs, const float3* conics, const float3* sh_dcs, const float* opacities,
    const uint2* tile_ranges, const uint32_t* sorted_indices, const float3* dL_dpixels,
    float3* dL_dsh_dcs, float* dL_dopacities, float3* dL_dconics, float2* dL_duvs
);

extern __global__ void backward_project_kernel(
    int num_points,
    const float3* orig_points, const float3* scales, const float4* rotations,
    const float* view_matrix, float focal_x, float focal_y, int width, int height,
    const float3* dL_dconics, const float2* dL_duvs,
    float3* dL_dpositions, float3* dL_dscales, float4* dL_drotations
);

extern __global__ void adam_update_kernel(
    int num_points, int step,
    float lr_pos, float lr_scale, float lr_rot, float lr_opac, float lr_sh,
    const float3* grad_pos, const float3* grad_scale, const float4* grad_rot, const float* grad_opac, const float3* grad_sh,
    float3* pos, float3* scale, float4* rot, float* opac, float3* sh,
    float3* m_pos, float3* v_pos, float3* m_scale, float3* v_scale,
    float4* m_rot, float4* v_rot, float* m_opac, float* v_opac, float3* m_sh, float3* v_sh
);

// 初始化随机星团
void init_dummy_scene(GaussianData& gs, int num_points) {
    gs.num_points = num_points;
    gs.max_points = num_points; 

    std::vector<float3> h_pos(num_points);
    std::vector<float3> h_scale(num_points);
    std::vector<float4> h_rot(num_points);
    std::vector<float>  h_opacity(num_points);
    std::vector<float3> h_sh_dc(num_points);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist_pos(-2.0f, 2.0f);
    std::uniform_real_distribution<float> dist_color(0.1f, 0.9f);

    for (int i = 0; i < num_points; ++i) {
        h_pos[i] = make_float3(dist_pos(rng), dist_pos(rng), dist_pos(rng));
        h_scale[i] = make_float3(0.05f, 0.05f, 0.05f); 
        h_rot[i] = make_float4(1.0f, 0.0f, 0.0f, 0.0f);
        h_opacity[i] = 2.0f; // 激活前的值
        h_sh_dc[i] = make_float3(dist_color(rng), dist_color(rng), dist_color(rng));
    }

    cudaMalloc(&gs.positions, num_points * sizeof(float3));
    cudaMalloc(&gs.scales,    num_points * sizeof(float3));
    cudaMalloc(&gs.rotations, num_points * sizeof(float4));
    cudaMalloc(&gs.opacities, num_points * sizeof(float));
    cudaMalloc(&gs.sh_dc,     num_points * sizeof(float3));

    cudaMemcpy(gs.positions, h_pos.data(), num_points * sizeof(float3), cudaMemcpyHostToDevice);
    cudaMemcpy(gs.scales,    h_scale.data(), num_points * sizeof(float3), cudaMemcpyHostToDevice);
    cudaMemcpy(gs.rotations, h_rot.data(), num_points * sizeof(float4), cudaMemcpyHostToDevice);
    cudaMemcpy(gs.opacities, h_opacity.data(), num_points * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(gs.sh_dc,     h_sh_dc.data(), num_points * sizeof(float3), cudaMemcpyHostToDevice);
}

// 辅助宏：分配显存并清零 (极其重要，梯度不清零直接爆炸)
#define ALLOC_ZERO(ptr, size) cudaMalloc(&ptr, size); cudaMemset(ptr, 0, size);

int main() {
    system("chcp 65001 > nul"); // 解决终端中文乱码
    std::cout << "--- Hardcore 3DGS 终极训练器启动 ---\n";

    // 1. 读取真实训练图片 (Ground Truth)
    Image gt_image = load_bmp("test2.bmp");
    if (gt_image.width == 0) return -1;

    // 2. 初始化相机 (匹配图片尺寸)
    CameraState cam;
    cam.width = gt_image.width;
    cam.height = gt_image.height;
    cam.focal_x = 800.0f; 
    cam.focal_y = 800.0f;
    float view_mat[16] = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 6.0f, 
        0.0f, 0.0f, 0.0f, 1.0f
    };
    memcpy(cam.view_matrix, view_mat, 16 * sizeof(float));

    // 给反向投影使用的 GPU View 矩阵
    float* d_view_matrix;
    cudaMalloc(&d_view_matrix, 16 * sizeof(float));
    cudaMemcpy(d_view_matrix, view_mat, 16 * sizeof(float), cudaMemcpyHostToDevice);

    // 3. 初始化 3D 高斯星团 (5 万个点，给它足够的像素去拟合原图！)
    GaussianData gs;
    init_dummy_scene(gs, 50000);

    // 4. 分配海量的显存 (前向、反向、优化器)
    std::cout << "[Memory] 正在分配前向、反向及 Adam 优化器显存...\n";
    
    // -- 前向渲染中间变量 --
    float2* d_uvs;       ALLOC_ZERO(d_uvs, gs.max_points * sizeof(float2));
    int* d_radii;        ALLOC_ZERO(d_radii, gs.max_points * sizeof(int));
    float* d_depths;     ALLOC_ZERO(d_depths, gs.max_points * sizeof(float));
    float3* d_conics;    ALLOC_ZERO(d_conics, gs.max_points * sizeof(float3));
    
    int max_instances = gs.max_points * 64; 
    uint64_t* d_keys_unsorted;   ALLOC_ZERO(d_keys_unsorted, max_instances * sizeof(uint64_t));
    uint64_t* d_keys_sorted;     ALLOC_ZERO(d_keys_sorted, max_instances * sizeof(uint64_t));
    uint32_t* d_values_unsorted; ALLOC_ZERO(d_values_unsorted, max_instances * sizeof(uint32_t));
    uint32_t* d_values_sorted;   ALLOC_ZERO(d_values_sorted, max_instances * sizeof(uint32_t));
    int* d_num_instances;        ALLOC_ZERO(d_num_instances, sizeof(int));
    int num_tiles = ((cam.width + 15) / 16) * ((cam.height + 15) / 16);
    uint2* d_tile_ranges;        ALLOC_ZERO(d_tile_ranges, num_tiles * sizeof(uint2));

    // -- 图像 Buffer --
    uint8_t* d_frame_buffer; ALLOC_ZERO(d_frame_buffer, cam.width * cam.height * 4);
    uint8_t* d_gt_buffer;    ALLOC_ZERO(d_gt_buffer, cam.width * cam.height * 4);
    cudaMemcpy(d_gt_buffer, gt_image.pixels.data(), cam.width * cam.height * 4, cudaMemcpyHostToDevice);

    // -- 梯度数组 (Gradients) --
    float3* dL_dpixels; ALLOC_ZERO(dL_dpixels, cam.width * cam.height * sizeof(float3));
    float* d_total_loss; ALLOC_ZERO(d_total_loss, sizeof(float));
    
    float3* grad_pos;   ALLOC_ZERO(grad_pos, gs.max_points * sizeof(float3));
    float3* grad_scale; ALLOC_ZERO(grad_scale, gs.max_points * sizeof(float3));
    float4* grad_rot;   ALLOC_ZERO(grad_rot, gs.max_points * sizeof(float4));
    float* grad_opac;  ALLOC_ZERO(grad_opac, gs.max_points * sizeof(float));
    float3* grad_sh;    ALLOC_ZERO(grad_sh, gs.max_points * sizeof(float3));
    float3* grad_conic; ALLOC_ZERO(grad_conic, gs.max_points * sizeof(float3));
    float2* grad_uv;    ALLOC_ZERO(grad_uv, gs.max_points * sizeof(float2));

    // -- Adam 状态 (Momentum & Variance) --
    float3* m_pos; float3* v_pos; ALLOC_ZERO(m_pos, gs.max_points*sizeof(float3)); ALLOC_ZERO(v_pos, gs.max_points*sizeof(float3));
    float3* m_scale; float3* v_scale; ALLOC_ZERO(m_scale, gs.max_points*sizeof(float3)); ALLOC_ZERO(v_scale, gs.max_points*sizeof(float3));
    float4* m_rot; float4* v_rot; ALLOC_ZERO(m_rot, gs.max_points*sizeof(float4)); ALLOC_ZERO(v_rot, gs.max_points*sizeof(float4));
    float* m_opac; float* v_opac; ALLOC_ZERO(m_opac, gs.max_points*sizeof(float)); ALLOC_ZERO(v_opac, gs.max_points*sizeof(float));
    float3* m_sh; float3* v_sh; ALLOC_ZERO(m_sh, gs.max_points*sizeof(float3)); ALLOC_ZERO(v_sh, gs.max_points*sizeof(float3));

    // 5. 打开 Windows 窗口
    Win32Window app(cam.width, cam.height, "Hardcore 3DGS - 正在训练...");
    app.Show();
    Image display_img;
    display_img.width = cam.width;
    display_img.height = cam.height;
    display_img.pixels.resize(cam.width * cam.height * 4);

    // ==========================================
    // 6. 终极闭环：训练主循环 (Training Loop)
    // ==========================================
    std::cout << "\n[Train] 点火！开始迭代训练...\n";
    int step = 1;
    MSG msg = {};
    
    // 线程块配置
    dim3 block_img(16, 16);
    dim3 grid_img((cam.width + 15) / 16, (cam.height + 15) / 16);
    int threads_pts = 256;
    int blocks_pts = (gs.num_points + threads_pts - 1) / threads_pts;

    // 非阻塞消息循环：只要窗口没被关掉，就死命榨干显卡！
    while (msg.message != WM_QUIT) {
        if (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageA(&msg);
        } else {
            // ----- 训练步骤开始 -----
            
            // 步骤 A：清理上一轮的残余梯度 (极其关键)
            cudaMemset(grad_pos, 0, gs.num_points * sizeof(float3));
            cudaMemset(grad_scale, 0, gs.num_points * sizeof(float3));
            cudaMemset(grad_rot, 0, gs.num_points * sizeof(float4));
            cudaMemset(grad_opac, 0, gs.num_points * sizeof(float));
            cudaMemset(grad_sh, 0, gs.num_points * sizeof(float3));
            cudaMemset(grad_conic, 0, gs.num_points * sizeof(float3));
            cudaMemset(grad_uv, 0, gs.num_points * sizeof(float2));
            cudaMemset(d_total_loss, 0, sizeof(float));

            // 步骤 B：前向渲染 (Forward)
            render_frame(gs, cam, d_frame_buffer, d_uvs, d_radii, d_depths, d_conics,
                         d_keys_unsorted, d_keys_sorted, d_values_unsorted, d_values_sorted,
                         d_num_instances, d_tile_ranges);

            // 步骤 C：计算 Loss 和像素梯度
            compute_l1_loss_and_gradient_kernel<<<grid_img, block_img>>>(
                cam.width, cam.height, d_frame_buffer, d_gt_buffer, dL_dpixels, d_total_loss);
            cudaDeviceSynchronize();

            // 步骤 D：反向光栅化 (Backward Rasterize)
            backward_rasterize_kernel<<<grid_img, block_img>>>(
                cam.width, cam.height, d_uvs, d_conics, gs.sh_dc, gs.opacities,
                d_tile_ranges, d_values_sorted, dL_dpixels,
                grad_sh, grad_opac, grad_conic, grad_uv);
            cudaDeviceSynchronize();

            // 步骤 E：反向投影 (Backward Project)
            backward_project_kernel<<<blocks_pts, threads_pts>>>(
                gs.num_points, gs.positions, gs.scales, gs.rotations,
                d_view_matrix, cam.focal_x, cam.focal_y, cam.width, cam.height,
                grad_conic, grad_uv, grad_pos, grad_scale, grad_rot);
            cudaDeviceSynchronize();

            // 步骤 F：Adam 优化器更新参数！
            // 这里设置了 3DGS 经验学习率
            float lr_pos = 0.00016f, lr_scale = 0.005f, lr_rot = 0.001f, lr_opac = 0.05f, lr_sh = 0.002f;
            adam_update_kernel<<<blocks_pts, threads_pts>>>(
                gs.num_points, step, lr_pos, lr_scale, lr_rot, lr_opac, lr_sh,
                grad_pos, grad_scale, grad_rot, grad_opac, grad_sh,
                gs.positions, gs.scales, gs.rotations, gs.opacities, gs.sh_dc,
                m_pos, v_pos, m_scale, v_scale, m_rot, v_rot, m_opac, v_opac, m_sh, v_sh);
            cudaDeviceSynchronize();

            // ----- 训练步骤结束 -----

            // 步骤 G：每 10 步向屏幕输出一次画面，并打印 Loss
            if (step % 10 == 0) {
                float host_loss = 0.0f;
                cudaMemcpy(&host_loss, d_total_loss, sizeof(float), cudaMemcpyDeviceToHost);
                // 均值化 Loss
                host_loss /= (cam.width * cam.height); 
                
                std::cout << "\r[Iter " << step << "] L1 Loss: " << host_loss << std::flush;

                cudaMemcpy(display_img.pixels.data(), d_frame_buffer, cam.width * cam.height * 4, cudaMemcpyDeviceToHost);
                app.SetImage(&display_img);
            }

            step++;
        }
    }

    return 0;
}