# 更新日志

> 版本记录：[v1.0](https://github.com/TheodorePTP/ai-infra-interview-guide/releases/tag/v1.0)

## v1.0 — 2026-12-29

首个公开版本：**150 题 / 14 个专题**。

### 内容

- 按「面试出现频率 × 2025–2026 技术热度」分配题量（不再平均分配）：
  显存与计算量 9、并行策略与分布式训练 11、推理基础与指标 9、KV Cache 与注意力优化 11、推理引擎与调度 12、量化与低精度 10、MoE 与长上下文 12、通信与集群 11、Kernel 调优 11、前沿热点 11、手撕代码 12、系统设计 9、排查 Case 11、数据与训练工程 11。
- 重要度标签：必考 40 / 高频 73 / 进阶 27 / 加分 10；40 道必考题附一句话记忆点。
- 150 题全部配「追问 + 追答」；系统设计 9 题统一为「需求与容量估算 → 架构 → 关键取舍 → 2 个追问」四段式。
- 合并 6 道重复题，新增 19 道 2025–2026 热点题：FlashMLA、KV offload 与分层缓存、Attention sink、PD 分离的 KV 传输、overlap scheduling、量化 kernel 选型、EPLB 与冗余专家、grouped GEMM、DiT 视频生成 infra、Agent 沙箱、TMA/wgmma/tcgen05、1M 上下文服务、跨集群容量调度、掉卡/Xid 排查、loss 正常但评测掉点排查、RL rollout 数据组织、合成数据 pipeline。

### 代码

- `code/` 下 12 段手撕代码：9 段 Python 带 `__main__` 自测并已通过，3 段 CUDA/C++ 附编译说明。
- 修复了原稿缺陷：`gqa.py` / `rope.py` 缺 import、`softmax_warp.cu` 行越界、`spsc_ring_buffer.hpp` 缺头文件与伪共享。
- 每段代码后附「易错点 + 复杂度与测试」。

### 工程

- README 含目录锚点、标签徽章、必考 40 题速查、代码清单。
- README 顶部新增 mermaid「面试知识地图」：① 算得清（容量与并行）→ ② 跑得动（推理链路）→ ③ 撑得住（模型规模与集群）→ ④ 拉开差距（实战），串起 14 个专题。
- 新增 `README.en.md` 英文摘要（专题表、代码表、用法、贡献与协议），与中文 README 顶部互相跳转。
- 新增 MIT LICENSE、CONTRIBUTING、Issue / PR 模板。
- 修复 README 中 463 处加粗标签不生效的问题：`**答：**内容` 这类「闭合 `**` 前是中文标点、后面直接接文字」的写法不满足 CommonMark 闭合规则，GitHub 会把 `**` 原样显示；统一改为 `**答：** 内容`（闭合 `**` 后补一个空格），并在 CONTRIBUTING 里写明该约定。
