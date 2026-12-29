# code/

12 段手撕代码，与 README 第十一章「手撕代码」一一对应。

| 文件 | 语言 | 说明 | 运行 |
|---|---|---|---|
| `mha.py` | Python | 带因果 mask 的 Multi-Head Attention | `python mha.py` |
| `softmax.py` | Python | 数值稳定的 softmax | `python softmax.py` |
| `gqa.py` | Python | GQA 分组 KV 共享 attention | `python gqa.py` |
| `rope.py` | Python | RoPE 旋转位置编码 | `python rope.py` |
| `rmsnorm.py` | Python | RMSNorm | `python rmsnorm.py` |
| `sampling.py` | Python | top-k / top-p 采样 | `python sampling.py` |
| `block_allocator.py` | Python | PagedAttention 块分配器（引用计数 / fork / COW） | `python block_allocator.py` |
| `prefix_cache.py` | Python | LRU 前缀缓存 | `python prefix_cache.py` |
| `lora.py` | Python | LoRA 层与 merge | `python lora.py` |
| `reduce_sum.cu` | CUDA | grid-stride + warp shuffle 归约 | `nvcc -arch=sm_80 reduce_sum.cu` |
| `softmax_warp.cu` | CUDA | one warp per row 的 softmax | `nvcc -arch=sm_80 softmax_warp.cu` |
| `spsc_ring_buffer.hpp` | C++17 | 无锁 SPSC 环形队列 | 头文件，直接 include |

Python 文件只依赖 `torch`（CPU 版即可），每个文件都带 `if __name__ == "__main__":` 自测，运行后打印 `xxx ok`。
CUDA / C++ 文件未在本机编译验证（无 nvcc / g++），使用前请按上面的命令编译。
