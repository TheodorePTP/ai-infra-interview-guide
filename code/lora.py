"""手写 LoRA 层（含合并到基座权重），含自测。"""
import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=8, alpha=16):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False                      # 冻结基座
        self.A = nn.Parameter(torch.randn(r, base.in_features) * 0.01)   # 小值初始化
        self.B = nn.Parameter(torch.zeros(base.out_features, r))         # 零初始化 -> 初始 ΔW = 0
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale

    @torch.no_grad()
    def merge(self):
        """把 B @ A 加进基座权重，推理时零额外开销。"""
        self.base.weight += (self.B @ self.A) * self.scale
        self.A.zero_()                                   # 清零，避免重复加
        self.B.zero_()


if __name__ == "__main__":
    torch.manual_seed(0)
    base = nn.Linear(64, 32)
    layer = LoRALinear(base, r=4, alpha=8)
    x = torch.randn(2, 64)
    # 1) 初始时 ΔW = 0，输出与基座完全一致
    assert torch.allclose(layer(x), base(x), atol=1e-6)
    # 2) 只有 A、B 需要梯度
    assert sum(p.numel() for p in layer.parameters() if p.requires_grad) == 4 * 64 + 32 * 4
    # 3) 训练一步后 merge，merge 前后输出应一致，且不再有 LoRA 分支贡献
    opt = torch.optim.SGD([p for p in layer.parameters() if p.requires_grad], lr=0.1)
    loss = layer(x).pow(2).mean()
    loss.backward()
    opt.step()
    before = layer(x)
    layer.merge()
    assert torch.allclose(layer(x), before, atol=1e-5)
    assert layer.A.abs().sum() == 0 and layer.B.abs().sum() == 0
    print("lora ok")
