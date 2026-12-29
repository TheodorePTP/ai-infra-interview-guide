"""手写 top-k 与 top-p（nucleus）采样（含自测）。"""
import torch


def sample(logits, temperature=1.0, top_k=0, top_p=1.0, generator=None):
    """logits: [V] 或 [B, V]；返回 [1] 或 [B, 1] 的 token id。"""
    if temperature <= 0:                             # 温度 0 退化为贪心，避免除零
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / temperature
    if top_k and top_k > 0:                          # 只保留最大的 k 个
        k = min(top_k, logits.size(-1))
        kth = logits.topk(k, dim=-1).values[..., -1, None]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p < 1.0:                                  # 按概率降序累加，保留累积刚超过 p 的最小集合
        sorted_logits, sorted_idx = logits.sort(descending=True, dim=-1)
        probs = sorted_logits.softmax(dim=-1)
        cum = probs.cumsum(dim=-1)
        drop = (cum - probs) > top_p                 # 注意：用「累加前」的概率判定
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        logits = torch.empty_like(logits).scatter_(-1, sorted_idx, sorted_logits)
    return torch.multinomial(logits.softmax(-1), 1, generator=generator)


if __name__ == "__main__":
    logits = torch.tensor([[3.0, 1.0, 0.5, -1.0, 2.0]])
    assert sample(logits, temperature=0.0).item() == 0                     # 贪心 = argmax
    assert sample(logits, top_k=1, generator=torch.Generator().manual_seed(0)).item() == 0
    assert sample(logits, top_p=1e-6, generator=torch.Generator().manual_seed(0)).item() == 0
    # top_k=2 时只会采到最大的两个之一（下标 0 和 4）
    gen = torch.Generator().manual_seed(42)
    ids = {sample(logits, top_k=2, generator=gen).item() for _ in range(200)}
    assert ids <= {0, 4}, ids
    # top_p=0.85：概率降序为 0.624、0.229、0.084...，前两个累加 0.853 已超过 0.85，只保留 {0, 4}
    gen = torch.Generator().manual_seed(42)
    ids = {sample(logits, top_p=0.85, generator=gen).item() for _ in range(200)}
    assert ids <= {0, 4}, ids
    print("sampling ok")
