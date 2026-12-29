"""手写带因果 mask 的 Multi-Head Attention（含自测）。"""
import math

import torch
import torch.nn.functional as F


def mha(q, k, v, n_heads, causal=True):
    """q, k, v: [B, S, D]，D 需能被 n_heads 整除。返回 [B, S, D]。"""
    B, S, D = q.shape
    assert D % n_heads == 0, "D 必须能被 n_heads 整除"
    d = D // n_heads
    # 1) 拆头: [B, S, D] -> [B, H, S, d]
    q = q.view(B, S, n_heads, d).transpose(1, 2)
    k = k.view(B, S, n_heads, d).transpose(1, 2)
    v = v.view(B, S, n_heads, d).transpose(1, 2)
    # 2) 缩放点积: [B, H, S, S]
    att = (q @ k.transpose(-2, -1)) / math.sqrt(d)
    # 3) 因果 mask: 上三角(不含对角线)置 -inf，注意不是 0
    if causal:
        mask = torch.triu(torch.ones(S, S, device=q.device, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(mask, float("-inf"))
    # 4) softmax 加权求和，再合并头
    att = F.softmax(att, dim=-1)
    out = att @ v                                   # [B, H, S, d]
    return out.transpose(1, 2).contiguous().view(B, S, D)


def _ref(q, k, v, n_heads, causal):
    B, S, D = q.shape
    d = D // n_heads
    q = q.view(B, S, n_heads, d).transpose(1, 2)
    k = k.view(B, S, n_heads, d).transpose(1, 2)
    v = v.view(B, S, n_heads, d).transpose(1, 2)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    return out.transpose(1, 2).contiguous().view(B, S, D)


if __name__ == "__main__":
    torch.manual_seed(0)
    B, S, H, d = 2, 6, 4, 8
    q, k, v = torch.randn(B, S, H * d), torch.randn(B, S, H * d), torch.randn(B, S, H * d)
    out = mha(q, k, v, H, causal=True)
    assert out.shape == q.shape
    assert torch.allclose(out, _ref(q, k, v, H, True), atol=1e-6)
    # 因果性：只改最后一个 token 的 k/v，前 S-1 个位置的输出不应变化
    k2, v2 = k.clone(), v.clone()
    k2[:, -1] += 1.0
    v2[:, -1] += 1.0
    out2 = mha(q, k2, v2, H, causal=True)
    assert torch.allclose(out[:, :-1], out2[:, :-1], atol=1e-6)
    assert not torch.allclose(out[:, -1], out2[:, -1])
    print("mha ok")
