"""手写投机解码的拒绝采样与残差修正（严格保证与目标分布无偏等价）。"""

import torch


def speculative_verify(
    draft_tokens: torch.Tensor,
    p_probs: torch.Tensor,
    q_probs: torch.Tensor,
) -> torch.Tensor:
    """
    draft_tokens: [K]        草稿模型生成的 K 个候选 token id
    p_probs:      [K + 1, V] 目标模型一次前向给出的 K+1 个位置的概率分布
    q_probs:      [K, V]     草稿模型生成这 K 个 token 时的概率分布
    返回：本次验证接受的 token 序列（长度在 1 到 K+1 之间）。
    """
    K = draft_tokens.shape[0]
    accepted = []

    for i in range(K):
        tok = int(draft_tokens[i].item())
        p_x = p_probs[i, tok]
        q_x = q_probs[i, tok].clamp_min(1e-12)
        accept_prob = torch.clamp(p_x / q_x, max=1.0)

        if torch.rand(1, device=p_probs.device).item() < accept_prob.item():
            accepted.append(tok)
        else:
            # 拒绝：从归一化残差分布 norm(max(0, p - q)) 重新采样 1 个 token，并终止
            residual = torch.clamp(p_probs[i] - q_probs[i], min=0.0)
            residual_sum = residual.sum()
            if residual_sum > 0:
                residual = residual / residual_sum
            else:
                residual = p_probs[i]
            new_tok = int(torch.multinomial(residual, num_samples=1).item())
            accepted.append(new_tok)
            return torch.tensor(accepted, dtype=torch.long, device=p_probs.device)

    # 全部 K 个草稿都被接受：免费再从第 K+1 个位置的目标分布采 1 个 bonus token
    bonus_tok = int(torch.multinomial(p_probs[K], num_samples=1).item())
    accepted.append(bonus_tok)
    return torch.tensor(accepted, dtype=torch.long, device=p_probs.device)


if __name__ == "__main__":
    torch.manual_seed(42)
    # 验证单步无偏性：无论草稿分布 q 多偏，经拒绝采样 + 残差修正后，输出分布严格等于 p
    p = torch.tensor([0.10, 0.25, 0.45, 0.20])
    q = torch.tensor([0.40, 0.10, 0.15, 0.35])
    counts = torch.zeros(4)
    trials = 40000
    for _ in range(trials):
        draft = torch.multinomial(q, num_samples=1)
        out = speculative_verify(draft, torch.stack([p, p]), q.unsqueeze(0))
        counts[out[0]] += 1
    empirical = counts / trials
    assert torch.allclose(empirical, p, atol=0.015), (empirical, p)
    print("speculative_sampling ok")
