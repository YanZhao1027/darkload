#pragma once
#include <vector>
#include <string>
#include <fstream>
#include <iostream>
#include <cstdint>

// 干净的图像数据容器
struct Image {
    int width;
    int height;
    std::vector<uint8_t> pixels; // 统一转换为 RGBA (4 bytes/pixel)，极其便于显存对齐
};

// 极简且鲁棒的 24-bit BMP 解析器
inline Image load_bmp(const std::string& filepath) {
    Image img = {0, 0, {}};
    std::ifstream file(filepath, std::ios::binary);
    if (!file) {
        std::cerr << "[IO Error] 无法打开 BMP 文件: " << filepath << "\n";
        return img;
    }

    // 读取 54 字节标准 BMP 文件头
    uint8_t header[54];
    file.read(reinterpret_cast<char*>(header), 54);

    if (header[0] != 'B' || header[1] != 'M') {
        std::cerr << "[IO Error] 不是有效的 BMP 文件头.\n";
        return img;
    }

    // 提取宽高信息 (假设小端序，x86/Win 环境安全)
    img.width = *(reinterpret_cast<int*>(&header[18]));
    img.height = *(reinterpret_cast<int*>(&header[22]));
    int bpp = *(reinterpret_cast<short*>(&header[28]));

    if (bpp != 24) {
        std::cerr << "[IO Error] 目前仅支持 24-位 无压缩 BMP.\n";
        return img;
    }

    // 计算包含 Padding 的实际行字节数 (必须是 4 的倍数)
    int row_padded = (img.width * 3 + 3) & (~3);
    
    // 分配 RGBA 内存
    img.pixels.resize(img.width * img.height * 4);
    std::vector<uint8_t> row_data(row_padded);
    
    // BMP 核心坑点处理：从下往上读，且处理 BGR -> RGB 转换
    for (int y = img.height - 1; y >= 0; --y) {
        file.read(reinterpret_cast<char*>(row_data.data()), row_padded);
        
        // for (int x = 0; x < img.width; ++x) {
        //     int bmp_idx = x * 3;
        //     int img_idx = (y * img.width + x) * 4;
            
        //     img.pixels[img_idx + 0] = row_data[bmp_idx + 2]; // R (翻转 BGR)
        //     img.pixels[img_idx + 1] = row_data[bmp_idx + 1]; // G
        //     img.pixels[img_idx + 2] = row_data[bmp_idx + 0]; // B
        //     img.pixels[img_idx + 3] = 255;                   // A (默认完全不透明)
        // }
        for (int x = 0; x < img.width; ++x) {
            int bmp_idx = x * 3;
            int img_idx = (y * img.width + x) * 4;
            
            img.pixels[img_idx + 0] = row_data[bmp_idx + 0]; // B (直接拿原来的蓝)
            img.pixels[img_idx + 1] = row_data[bmp_idx + 1]; // G (直接拿原来的绿)
            img.pixels[img_idx + 2] = row_data[bmp_idx + 2]; // R (直接拿原来的红)
            img.pixels[img_idx + 3] = 255;                   // A (Alpha填满)
        }
    }
    
    std::cout << "[IO Success] 加载图片: " << img.width << "x" << img.height << "\n";
    return img;
}