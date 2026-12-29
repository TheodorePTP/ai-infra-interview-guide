"""手写 RMSNorm（含自测）。"""
import torch


def rmsnorm(x, w, eps=1e-6):
    """x: [..., D]，w: [D]。只对均方根归一化，不减均值、不带 bias。"""
    rms = x.pow(2).mean(dim=-1, keepdim=True).add(eps).rsqrt()
    return x * rms * w


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(3, 5, 64)
    w = torch.randn(64)
    y = rmsnorm(x, w)
    # 与定义式对照
    ref = x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
    assert torch.allclose(y, ref, atol=1e-6)
    # 不带仿射权重时，每个 token 的均方根为 1
    y0 = rmsnorm(x, torch.ones(64))
    assert torch.allclose(y0.pow(2).mean(-1), torch.ones(3, 5), atol=1e-4)
    print("rmsnorm ok")
