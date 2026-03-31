#pragma once
#include <windows.h>
#include <iostream>
#include "io.hpp"

class Win32Window {
private:
    HWND hwnd;
    int width;
    int height;
    const Image* image_to_draw; 

    // Win32 消息处理回调函数
    static LRESULT CALLBACK WindowProc(HWND hwnd, UINT uMsg, WPARAM wParam, LPARAM lParam) {
        Win32Window* window = reinterpret_cast<Win32Window*>(GetWindowLongPtr(hwnd, GWLP_USERDATA));

        switch (uMsg) {
            case WM_PAINT: {
                PAINTSTRUCT ps;
                HDC hdc = BeginPaint(hwnd, &ps);
                if (window && window->image_to_draw && !window->image_to_draw->pixels.empty()) {
                    window->DrawPixels(hdc);
                }
                EndPaint(hwnd, &ps);
                return 0;
            }
            case WM_DESTROY:
                PostQuitMessage(0);
                return 0;
        }
        // 注意这里：显式调用带 'A' 后缀的 ANSI 版本
        return DefWindowProcA(hwnd, uMsg, wParam, lParam); 
    }

    void DrawPixels(HDC hdc) {
        BITMAPINFO bmi = {};
        bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
        bmi.bmiHeader.biWidth = image_to_draw->width;
        bmi.bmiHeader.biHeight = -image_to_draw->height; // 从上往下绘制
        bmi.bmiHeader.biPlanes = 1;
        bmi.bmiHeader.biBitCount = 32; 
        bmi.bmiHeader.biCompression = BI_RGB;

        StretchDIBits(hdc, 
            0, 0, width, height,                     
            0, 0, image_to_draw->width, image_to_draw->height, 
            image_to_draw->pixels.data(),            
            &bmi, DIB_RGB_COLORS, SRCCOPY);
    }

public:
    Win32Window(int w, int h, const char* title) : width(w), height(h), image_to_draw(nullptr) {
        // 注意这里：显式使用 WNDCLASSA 和 RegisterClassA
        WNDCLASSA wc = {};
        wc.lpfnWndProc = WindowProc;
        wc.hInstance = GetModuleHandle(nullptr);
        wc.lpszClassName = "Hardcore3DGSClass";
        RegisterClassA(&wc);

        RECT rect = { 0, 0, width, height };
        AdjustWindowRect(&rect, WS_OVERLAPPEDWINDOW, FALSE);

        // 注意这里：显式调用 CreateWindowExA
        hwnd = CreateWindowExA(
            0, "Hardcore3DGSClass", title,
            WS_OVERLAPPEDWINDOW,
            CW_USEDEFAULT, CW_USEDEFAULT,
            rect.right - rect.left, rect.bottom - rect.top,
            nullptr, nullptr, wc.hInstance, nullptr
        );

        SetWindowLongPtr(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(this));
    }

    void SetImage(const Image* img) {
        image_to_draw = img;
        InvalidateRect(hwnd, nullptr, FALSE); 
    }

    void Show() {
        ShowWindow(hwnd, SW_SHOW);
    }

    void RunLoop() {
        // 注意这里：显式调用带 'A' 的消息函数
        MSG msg = {};
        while (GetMessageA(&msg, nullptr, 0, 0)) {
            TranslateMessage(&msg);
            DispatchMessageA(&msg);
        }
    }
};