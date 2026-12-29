"""手写 GQA（分组 KV 共享）的 attention，含自测。"""
import math

import torch


def gqa(q, k, v, n_q_heads, n_kv_heads, causal=True):
    """q: [B, S, H*d]，k/v: [B, S, G*d]；要求 H % G == 0。

    第 i 个 Q 头复用第 i // (H // G) 个 KV 头（连续分组）。
    """
    B, S, Dq = q.shape
    H, G = n_q_heads, n_kv_heads
    assert H % G == 0, "n_q_heads 必须是 n_kv_heads 的整数倍"
    d = Dq // H
    assert k.shape[-1] == G * d and v.shape[-1] == G * d, "KV 的 head_dim 必须与 Q 相同"
    q = q.view(B, S, H, d).transpose(1, 2)          # [B, H, S, d]
    k = k.view(B, S, G, d).transpose(1, 2)          # [B, G, S, d]
    v = v.view(B, S, G, d).transpose(1, 2)
    rep = H // G
    k = k.repeat_interleave(rep, dim=1)             # 不能用 repeat，否则头顺序错乱
    v = v.repeat_interleave(rep, dim=1)
    att = (q @ k.transpose(-2, -1)) / math.sqrt(d)
    if causal:
        mask = torch.triu(torch.ones(S, S, device=q.device, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(mask, float("-inf"))
    out = att.softmax(-1) @ v
    return out.transpose(1, 2).contiguous().view(B, S, H * d)


def _mha(q, k, v, n_heads, causal=True):
    """参考实现：标准 MHA，用来验证 GQA 的分组映射。"""
    B, S, D = q.shape
    d = D // n_heads
    q = q.view(B, S, n_heads, d).transpose(1, 2)
    k = k.view(B, S, n_heads, d).transpose(1, 2)
    v = v.view(B, S, n_heads, d).transpose(1, 2)
    att = (q @ k.transpose(-2, -1)) / math.sqrt(d)
    if causal:
        mask = torch.triu(torch.ones(S, S, device=q.device, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(mask, float("-inf"))
    return (att.softmax(-1) @ v).transpose(1, 2).contiguous().view(B, S, D)


if __name__ == "__main__":
    torch.manual_seed(0)
    B, S, H, G, d = 2, 6, 8, 2, 16
    q = torch.randn(B, S, H * d)
    k = torch.randn(B, S, G * d)
    v = torch.randn(B, S, G * d)
    out = gqa(q, k, v, H, G)
    # 参考：把 KV 按 repeat_interleave 展开成 H 份后做标准 attention，结果应完全一致
    k_rep = k.view(B, S, G, d).repeat_interleave(H // G, dim=2).reshape(B, S, H * d)
    v_rep = v.view(B, S, G, d).repeat_interleave(H // G, dim=2).reshape(B, S, H * d)
    assert torch.allclose(out, _mha(q, k_rep, v_rep, H), atol=1e-6)
    # G == H 时退化为 MHA
    assert torch.allclose(gqa(q, q, q, H, H), _mha(q, q, q, H), atol=1e-6)
    print("gqa ok")
