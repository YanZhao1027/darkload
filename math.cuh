#ifndef MATH_CUH
#define MATH_CUH

#include <cuda_runtime.h>
#include <math.h>


// ==========================================
// 1. 基础向量操作 (Vector Ops)
// ==========================================

inline __host__ __device__ float3 operator+(const float3& a, const float3& b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

inline __host__ __device__ float3 operator-(const float3& a, const float3& b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

// 标量乘法 (计算梯度更新时必用： param -= lr * grad)
inline __host__ __device__ float3 operator*(float s, const float3& a) {
    return make_float3(s * a.x, s * a.y, s * a.z);
}
inline __host__ __device__ float3 operator*(const float3& a, float s) {
    return make_float3(a.x * s, a.y * s, a.z * s);
}

inline __host__ __device__ float dot(const float3& a, const float3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline __host__ __device__ float3 cross(const float3& a, const float3& b) {
    return make_float3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    );
}

// ==========================================
// 2. 矩阵与四元数 (Matrix & Quat)
// ==========================================

struct mat3 {
    float m[3][3];

    inline __host__ __device__ mat3() {
        for(int i = 0; i < 3; ++i)
            for(int j = 0; j < 3; ++j)
                m[i][j] = 0.0f;
    }
};

// 3x3 矩阵乘法 (前向投影计算协方差时必用)
inline __host__ __device__ mat3 operator*(const mat3& A, const mat3& B) {
    mat3 C;
    for(int i = 0; i < 3; ++i) {
        for(int j = 0; j < 3; ++j) {
            C.m[i][j] = A.m[i][0] * B.m[0][j] + 
                        A.m[i][1] * B.m[1][j] + 
                        A.m[i][2] * B.m[2][j];
        }
    }
    return C;
}

// 四元数转旋转矩阵 (q.x 为实部 w, q.yzw 为虚部 xyz)
inline __host__ __device__ mat3 quat_to_rotmat(const float4& q) {
    mat3 R;
    float r = q.x, x = q.y, y = q.z, z = q.w;

    float x2 = x * x, y2 = y * y, z2 = z * z;
    float xy = x * y, rz = r * z;
    float xz = x * z, ry = r * y;
    float yz = y * z, rx = r * x;

    R.m[0][0] = 1.0f - 2.0f * (y2 + z2);
    R.m[0][1] = 2.0f * (xy - rz);
    R.m[0][2] = 2.0f * (xz + ry);

    R.m[1][0] = 2.0f * (xy + rz);
    R.m[1][1] = 1.0f - 2.0f * (x2 + z2);
    R.m[1][2] = 2.0f * (yz - rx);

    R.m[2][0] = 2.0f * (xz - ry);
    R.m[2][1] = 2.0f * (yz + rx);
    R.m[2][2] = 1.0f - 2.0f * (x2 + y2);

    return R;
}





// ==========================================
// 3. 激活函数 (Activations)
// ==========================================

inline __host__ __device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

inline __host__ __device__ float inverse_sigmoid(float x) {
    return logf(x / (1.0f - x + 1e-7f)); 
}


inline __host__ __device__ mat3 transpose(const mat3& A) {
    mat3 B;
    for(int i=0; i<3; ++i)
        for(int j=0; j<3; ++j)
            B.m[i][j] = A.m[j][i];
    return B;
}



// ... 里面应该还有你之前写的 quat_to_rotmat 等结构体和函数 ...



// ==========================================
// 4. 3D 协方差计算 (全局共享版)
// ==========================================
inline __host__ __device__ mat3 compute_cov3D(const float3& scale, const float4& rot) {
    mat3 R = quat_to_rotmat(rot);
    
    // 构造缩放矩阵并与 R 相乘 (M = R * S)
    mat3 M;
    M.m[0][0] = R.m[0][0] * scale.x; M.m[0][1] = R.m[0][1] * scale.y; M.m[0][2] = R.m[0][2] * scale.z;
    M.m[1][0] = R.m[1][0] * scale.x; M.m[1][1] = R.m[1][1] * scale.y; M.m[1][2] = R.m[1][2] * scale.z;
    M.m[2][0] = R.m[2][0] * scale.x; M.m[2][1] = R.m[2][1] * scale.y; M.m[2][2] = R.m[2][2] * scale.z;

    return M * transpose(M);
}

#endif // MATH_CUH