"""手写 FlashAttention 前向（分块 Tiling + Online Softmax + 因果 mask）。"""

import math
import torch
import torch.nn.functional as F


def flash_attention_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_q: int = 32,
    block_kv: int = 32,
    causal: bool = True,
) -> torch.Tensor:
    """
    q, k, v: [B, H, N, D]
    核心：外循环分块遍历 Q，内循环分块遍历 K/V，用 online softmax 增量维护 (m, l, O)，
    全程不物化 N×N 的注意力矩阵。
    """
    B, H, N, D = q.shape
    scale = 1.0 / math.sqrt(D)
    out = torch.zeros_like(q, dtype=torch.float32)

    for qs in range(0, N, block_q):
        qe = min(qs + block_q, N)
        qi = q[:, :, qs:qe, :].float()                             # [B, H, Bq, D]
        bq = qe - qs

        # 每个 Q 块独立维护：当前最大值 m、归一化分母 l、未归一化累加输出 acc
        m = torch.full((B, H, bq, 1), float("-inf"), device=q.device, dtype=torch.float32)
        l = torch.zeros((B, H, bq, 1), device=q.device, dtype=torch.float32)
        acc = torch.zeros((B, H, bq, D), device=q.device, dtype=torch.float32)

        # 因果注意力下，KV 块起始位置大于 qe - 1 时整块在上三角，直接跳过
        kv_limit = qe if causal else N
        for ks in range(0, kv_limit, block_kv):
            ke = min(ks + block_kv, N)
            kj = k[:, :, ks:ke, :].float()                         # [B, H, Bkv, D]
            vj = v[:, :, ks:ke, :].float()                         # [B, H, Bkv, D]

            # 1) 计算当前块的局部注意力分数 S_ij = Q_i K_j^T / sqrt(D)
            s_ij = torch.matmul(qi, kj.transpose(-2, -1)) * scale  # [B, H, Bq, Bkv]

            # 2) 对角线上的块需要元素级因果 mask（ks + col > qs + row）
            if causal and ke > qs:
                q_idx = torch.arange(qs, qe, device=q.device)[:, None]
                k_idx = torch.arange(ks, ke, device=q.device)[None, :]
                s_ij = s_ij.masked_fill(k_idx > q_idx, float("-inf"))

            # 3) Online softmax 更新：合并旧基准 m 与新块最大值 m_ij
            m_ij = s_ij.max(dim=-1, keepdim=True).values           # [B, H, Bq, 1]
            m_new = torch.maximum(m, m_ij)                         # [B, H, Bq, 1]

            alpha = torch.exp(m - m_new)                           # 旧累加的修正系数
            p_ij = torch.exp(s_ij - m_new)                         # 新块的未归一化概率

            l = l * alpha + p_ij.sum(dim=-1, keepdim=True)
            acc = acc * alpha + torch.matmul(p_ij, vj)
            m = m_new

        out[:, :, qs:qe, :] = acc / l

    return out.to(q.dtype)


if __name__ == "__main__":
    torch.manual_seed(0)
    q = torch.randn(2, 4, 73, 32)
    k = torch.randn(2, 4, 73, 32)
    v = torch.randn(2, 4, 73, 32)
    y = flash_attention_forward(q, k, v, block_q=16, block_kv=24, causal=True)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.allclose(y, ref, atol=1e-5), (y - ref).abs().max()
    y_full = flash_attention_forward(q, k, v, block_q=16, block_kv=24, causal=False)
    ref_full = F.scaled_dot_product_attention(q, k, v, is_causal=False)
    assert torch.allclose(y_full, ref_full, atol=1e-5), (y_full - ref_full).abs().max()
    print("flash_attention ok")
