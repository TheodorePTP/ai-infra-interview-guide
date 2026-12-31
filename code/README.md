# code/

16 段手撕代码，与 README 第十一章「手撕代码」一一对应。

| 文件 | 语言 | 说明 | 运行 |
|---|---|---|---|
| `mha.py` | Python | 带因果 mask 的 Multi-Head Attention | `python mha.py` |
| `softmax.py` | Python | 数值稳定的 softmax | `python softmax.py` |
| `gqa.py` | Python | GQA 分组 KV 共享 attention | `python gqa.py` |
| `flash_attention.py` | Python | FlashAttention 前向（分块 Tiling + Online Softmax） | `python flash_attention.py` |
| `moe_layer.py` | Python | MoE Top-K 路由、稀疏分发与 Switch 负载均衡损失 | `python moe_layer.py` |
| `rope.py` | Python | RoPE 旋转位置编码 | `python rope.py` |
| `rmsnorm.py` | Python | RMSNorm | `python rmsnorm.py` |
| `sampling.py` | Python | top-k / top-p 采样 | `python sampling.py` |
| `block_allocator.py` | Python | PagedAttention 块分配器（引用计数 / fork / COW） | `python block_allocator.py` |
| `prefix_cache.py` | Python | LRU 前缀缓存 | `python prefix_cache.py` |
| `speculative_sampling.py` | Python | 投机解码拒绝采样与残差修正（无偏性蒙特卡洛自测） | `python speculative_sampling.py` |
| `lora.py` | Python | LoRA 层与 merge | `python lora.py` |
| `reduce_sum.cu` | CUDA | grid-stride + warp shuffle 归约 | `nvcc -arch=sm_80 reduce_sum.cu` |
| `softmax_warp.cu` | CUDA | one warp per row 的 softmax | `nvcc -arch=sm_80 softmax_warp.cu` |
| `triton_rmsnorm.py` | Triton | Triton 融合 RMSNorm Kernel（每行一 program） | `python triton_rmsnorm.py`（需 CUDA+Triton） |
| `spsc_ring_buffer.hpp` | C++17 | 无锁 SPSC 环形队列 | 头文件，直接 include |

Python 文件只依赖 `torch`（CPU 版即可），每个文件都带 `if __name__ == "__main__":` 自测，运行后打印 `xxx ok`。
Triton / CUDA / C++ 文件需在对应的 GPU / 编译器环境下运行或按上面的命令编译。
