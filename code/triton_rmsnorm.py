"""手写 Triton 融合 RMSNorm Kernel（每行一个 program，一次读入、FP32 归约、一次写回）。"""

import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


if HAS_TRITON:
    @triton.jit
    def rmsnorm_fwd_kernel(
        X_ptr, W_ptr, Y_ptr,
        stride_x_row, stride_y_row,
        N, eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < N

        x_ptrs = X_ptr + row * stride_x_row + cols
        y_ptrs = Y_ptr + row * stride_y_row + cols

        # 1) 读入整行（越界处补 0，避免污染平方和）并转 fp32 做归约保证数值精度
        x = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)

        # 2) 计算均方根倒数 rstd = 1 / sqrt(mean(x^2) + eps)
        mean_sq = tl.sum(x * x, axis=0) / N
        rstd = tl.rsqrt(mean_sq + eps)

        # 3) 归一化 + 乘缩放权重，一次写回 HBM（全程无中间张量落盘）
        y = (x * rstd) * w
        tl.store(y_ptrs, y.to(Y_ptr.dtype.element_ty), mask=mask)


def triton_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    assert HAS_TRITON and x.is_cuda, "需要安装 triton 并在 CUDA 设备上运行"
    orig_shape = x.shape
    N = orig_shape[-1]
    x_2d = x.reshape(-1, N).contiguous()
    y_2d = torch.empty_like(x_2d)
    BLOCK_SIZE = triton.next_power_of_2(N)
    grid = (x_2d.shape[0],)
    rmsnorm_fwd_kernel[grid](
        x_2d, weight, y_2d,
        x_2d.stride(0), y_2d.stride(0),
        N, eps,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return y_2d.reshape(orig_shape)


def ref_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rstd).to(x.dtype) * weight


if __name__ == "__main__":
    if HAS_TRITON and torch.cuda.is_available():
        torch.manual_seed(0)
        x = torch.randn(128, 4096, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(4096, device="cuda", dtype=torch.bfloat16)
        y = triton_rmsnorm(x, w)
        ref = ref_rmsnorm(x, w)
        assert torch.allclose(y, ref, atol=1e-2, rtol=1e-2), (y - ref).abs().max()
        print("triton_rmsnorm ok (cuda)")
    else:
        print("triton_rmsnorm skipped (no triton/cuda)")
