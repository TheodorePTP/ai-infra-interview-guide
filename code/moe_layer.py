"""手写 MoE Router（Top-K 路由、稀疏分发与 Switch 负载均衡辅助损失）。"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ExpertFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)))


class MoELayer(nn.Module):
    def __init__(self, d_model: int, d_ff: int, num_experts: int, top_k: int = 2):
        super().__init__()
        assert 1 <= top_k <= num_experts
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(d_model, num_experts, bias=False)
        self.experts = nn.ModuleList([ExpertFFN(d_model, d_ff) for _ in range(num_experts)])

    def forward(self, x: torch.Tensor):
        """
        x: [B, S, D] -> out: [B, S, D], aux_loss: scalar
        """
        B, S, D = x.shape
        tokens = x.reshape(-1, D)                                  # [T, D], T = B * S
        T = tokens.shape[0]

        # 1) 路由器打分与概率
        logits = self.gate(tokens)                                 # [T, E]
        probs = F.softmax(logits, dim=-1)                          # [T, E]

        # 2) Top-K 选专家并对选中的权重重新归一化
        topk_w, topk_idx = torch.topk(probs, self.top_k, dim=-1)   # [T, K]
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)

        # 3) Switch 负载均衡辅助损失：E * sum_i (f_i * P_i)
        # f_i = 分到专家 i 的 token 占比，P_i = 所有 token 给专家 i 的平均路由概率
        # 完全均匀时 f_i = P_i = 1/E，aux_loss = 1.0（下界）
        one_hot = F.one_hot(topk_idx, num_classes=self.num_experts).float()  # [T, K, E]
        f = one_hot.mean(dim=(0, 1))                               # [E]，sum(f) = 1
        P = probs.mean(dim=0)                                      # [E]，sum(P) = 1
        aux_loss = self.num_experts * torch.sum(f * P)

        # 4) 按专家稀疏分发计算，再按路由权重累加回原 token 位置
        out = torch.zeros_like(tokens)
        for e_id, expert in enumerate(self.experts):
            tok_pos, k_pos = torch.where(topk_idx == e_id)         # 选中该专家的 token 索引
            if tok_pos.numel() == 0:
                continue
            y_e = expert(tokens[tok_pos])                          # 只算分配给该专家的 token
            w_e = topk_w[tok_pos, k_pos].unsqueeze(-1)             # [n_e, 1]
            out.index_add_(0, tok_pos, y_e * w_e)

        return out.reshape(B, S, D), aux_loss


if __name__ == "__main__":
    torch.manual_seed(0)
    moe = MoELayer(d_model=16, d_ff=32, num_experts=4, top_k=2)
    x = torch.randn(2, 10, 16, requires_grad=True)
    y, aux_loss = moe(x)
    assert y.shape == x.shape
    assert aux_loss.item() >= 0.99, aux_loss.item()
    (y.sum() + 0.01 * aux_loss).backward()
    assert x.grad is not None and moe.gate.weight.grad is not None
    print("moe_layer ok")
