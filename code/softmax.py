"""手写数值稳定的 softmax（含自测）。"""
import torch


def softmax(x, dim=-1):
    """减去该维最大值后再取指数：最大值处指数为 0，不会上溢。"""
    m = x.max(dim=dim, keepdim=True).values
    e = (x - m).exp()
    return e / e.sum(dim=dim, keepdim=True)


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(4, 7) * 100
    y = softmax(x, dim=-1)
    assert torch.allclose(y, torch.softmax(x, dim=-1), atol=1e-5)
    assert torch.allclose(y.sum(-1), torch.ones(4), atol=1e-5)
    # 不减最大值：exp(1000) 直接溢出成 inf，inf/inf = nan
    big = torch.tensor([[1000.0, 0.0]])
    naive = big.exp() / big.exp().sum()
    assert torch.isnan(naive).any()
    assert torch.allclose(softmax(big), torch.tensor([[1.0, 0.0]]), atol=1e-6)
    print("softmax ok")
