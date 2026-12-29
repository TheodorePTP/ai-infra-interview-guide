"""手写 RoPE（旋转位置编码，interleaved 奇偶配对排布），含自测。"""
import torch


def build_rope_cache(seq_len, head_dim, base=10000.0, device="cpu"):
    """预计算 cos/sin 表: [seq_len, head_dim/2]。"""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    pos = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(pos, inv_freq)              # [seq_len, head_dim/2]
    return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin, offset=0):
    """x: [B, H, S, d]（d 为偶数），cos/sin: [max_len, d/2]。

    每一对 (x[2i], x[2i+1]) 按角度 pos * inv_freq[i] 做二维旋转；
    offset 用于 decode 时从第 offset 个位置继续。
    """
    S = x.size(2)
    c = cos[offset:offset + S][None, None]          # [1, 1, S, d/2]
    s = sin[offset:offset + S][None, None]
    x1, x2 = x[..., ::2], x[..., 1::2]              # interleaved: 奇偶配对
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)


if __name__ == "__main__":
    torch.manual_seed(0)
    B, H, S, d = 2, 3, 8, 16
    x = torch.randn(B, H, S, d)
    cos, sin = build_rope_cache(64, d)
    y = apply_rope(x, cos, sin)
    assert y.shape == x.shape
    # 旋转是正交变换：每个位置的向量范数不变
    assert torch.allclose(y.pow(2).sum(-1), x.pow(2).sum(-1), atol=1e-5)
    # 相对位置性质：<RoPE(q_m), RoPE(k_n)> 只依赖 m - n
    q, k = torch.randn(1, 1, 1, d), torch.randn(1, 1, 1, d)
    dot1 = (apply_rope(q, cos, sin, offset=10) * apply_rope(k, cos, sin, offset=13)).sum()
    dot2 = (apply_rope(q, cos, sin, offset=20) * apply_rope(k, cos, sin, offset=23)).sum()
    assert torch.allclose(dot1, dot2, atol=1e-4)
    print("rope ok")
