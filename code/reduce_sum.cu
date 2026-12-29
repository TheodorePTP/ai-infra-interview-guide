#include <cuda_runtime.h>

// grid-stride 累加 + warp shuffle 归约 + 共享内存跨 warp 归约
// 调用方需先 cudaMemset(out, 0, sizeof(float))；grid 取 min(32, SM 数 * 4) 左右即可
__global__ void reduce_sum(const float* __restrict__ x, float* out, int n) {
    float sum = 0.0f;
    // 1) 线程内累加（grid-stride 循环，适应任意 n）
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        sum += x[i];
    // 2) warp 内归约：offset 从 16 折半到 1，lane 0 得到整个 warp 的和
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    // 3) 每个 warp 的 lane 0 写入共享内存，再由 warp 0 做第二级归约
    __shared__ float smem[32];                       // 一个 block 最多 1024 线程 = 32 warp
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        sum = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        if (lane == 0) atomicAdd(out, sum);          // 多 block 之间用原子加合并
    }
}
