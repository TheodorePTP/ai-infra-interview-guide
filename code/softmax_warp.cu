#include <cuda_runtime.h>
#include <math.h>

// warp 内 max / sum 归约：用 shfl_xor 让 32 个 lane 都拿到结果
__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}
__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

// one warp per row：每个 warp 处理一行，n <= 1024 时无需 shared memory
// grid = (rows + warps_per_block - 1) / warps_per_block, block = 32 * warps_per_block
__global__ void softmax_warp(const float* __restrict__ x, float* __restrict__ y,
                             int rows, int n) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= rows) return;                     // 整 warp 一起退出，不会破坏 __shfl 的参与性
    const float* xr = x + (size_t)warp_id * n;
    float* yr = y + (size_t)warp_id * n;

    // 第一趟：行最大值（数值稳定，防 exp 上溢）
    float m = -INFINITY;
    for (int i = lane; i < n; i += 32) m = fmaxf(m, xr[i]);
    m = warp_reduce_max(m);

    // 第二趟：exp 与求和，顺手把 e 写回 y，避免第三趟重算 exp
    float s = 0.0f;
    for (int i = lane; i < n; i += 32) {
        float e = __expf(xr[i] - m);
        yr[i] = e;
        s += e;
    }
    s = warp_reduce_sum(s);

    // 第三趟：归一化
    const float inv = 1.0f / s;
    for (int i = lane; i < n; i += 32) yr[i] *= inv;
}
