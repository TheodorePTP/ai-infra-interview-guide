# 更新日志

> 版本记录：[v2.1](https://github.com/TheodorePTP/ai-infra-interview-guide/releases/tag/v2.1) · [v2.0](https://github.com/TheodorePTP/ai-infra-interview-guide/releases/tag/v2.0) · [v1.6](https://github.com/TheodorePTP/ai-infra-interview-guide/releases/tag/v1.6) · [v1.5](https://github.com/TheodorePTP/ai-infra-interview-guide/releases/tag/v1.5) · [v1.4](https://github.com/TheodorePTP/ai-infra-interview-guide/releases/tag/v1.4) · [v1.3](https://github.com/TheodorePTP/ai-infra-interview-guide/releases/tag/v1.3) · [v1.2](https://github.com/TheodorePTP/ai-infra-interview-guide/releases/tag/v1.2) · [v1.1](https://github.com/TheodorePTP/ai-infra-interview-guide/releases/tag/v1.1) · [v1.0](https://github.com/TheodorePTP/ai-infra-interview-guide/releases/tag/v1.0)

## v2.1 — 2026-12-31

逐题精修与题目优选版（150 → 152 问）：对全部 150 题做逐题去重、口径统一与过时表述清理，替换 1 道高度重叠题、合并 1 对数据科学侧重叠题、新增 3 道 2026–2027 顶级 AI Infra 必杀题，并修复 7 处技术口径/过时描述与重复追问。标签分布：必考 43 / 高频 77 / 进阶 22 / 加分 10。

### 题目优选（替换 1 题 + 合并 2→1 + 新增 3 题）

- **替换 Q37**：原《多轮对话与 Agent 场景 KV Cache 如何复用？》与 Q25/Q43/Q106 高度重叠，替换为《滑动窗口注意力（SWA）与选择性 KV 加载（DuoAttention / Quest）怎么做？混合注意力架构的 KV 管理有哪些坑？》（补齐 Gemma-3/Llama-4 环形缓冲、vLLM V1 Hybrid KV Cache Manager 与动态页级选择）。
- **合并 Q145 + 原 Q150**：将两道偏数据科学侧的题合并精炼为 Q148《大规模预训练与合成数据流水线（去重、配比、过滤、去污染与防模型塌缩）如何工程化？》，补充 PB 级 MinHash 去重内存/Shuffle 工程化与动态防污染追问。
- **新增 Q49【高频】**：《确定性推理（Batch-Invariance / Determinism）为什么难？为什么 temperature=0 换个 batch 结果也会变，如何解决？》——直击浮点非结合律、GEMM Split-K、FlashDecoding Split-KV 与 RL Train-Inference Mismatch 根治方案。
- **新增 Q82【高频】**：《AI 分布式存储（3FS / Lustre / 对象存储 + 本地 NVMe 缓存）怎么设计？如何撑住万卡数据读取与 TB 级 Checkpoint 写入？》——补齐存储系统板块（3FS 无客户端读缓存 + CRAQ + `io_uring`/RDMA + 万卡写洪峰治理）。
- **新增 Q103【高频】**：《国产算力与异构卡（昇腾 NPU / AMD ROCm / 跨厂商混训）适配大模型训推有哪些核心挑战与工程实践？》——Cube/Vector、ACLGraph/MC2、Wavefront 64、HCCL/RCCL、逐层精度对齐五步法与异构 PD 分离/混训架构。

### 逐题修复与深度打磨

- **统一硬件口径**：全篇 H100 BF16 Dense 算力统一为精确口径 989 TFLOPS（原 Q6/Q7 写 990）；修复 Q32 把 H100 片上 SRAM 带宽写成 A100 口径（20TB/s）的问题，对齐为 A100 ~19TB/s / H100 ~33TB/s。
- **清理过时表述**：修复 Q96 中「vLLM disaggregated prefill（实验性/早期）」的过时描述（更新为 vLLM V1 + NIXL / llm-d 生产方案）；更新 Q56 中「2025 年主流」时间口径至 2026–2027。
- **消除内容与追问重复**：重写 Q21 使其聚焦两阶段系统动力学与批处理拐点（不再重复 Q6 的 140GB/42ms 算例）；升级 Q20 补齐 DualPipe 最核心的「双向权重显存翻倍（及 DualPipeV 变体）」代价；替换 Q139 追问 1（原与 Q142 重复）为 TTFT 四段耗时拆解；替换 Q140 追问 2（原与 Q3 重复）为 `expandable_segments` 显存碎片定位与解法。
- **全量校验**：152 题连续、152 锚点/回顶按钮/目录项、334 处交叉引用重映射、知识地图 SVG 与标签徽章同步、0 公式异常、0 死链。

## v2.0 — 2026-12-31

竞争力大升级版（141 → 150 问）：补齐 9 道 2026–2027 面试高含金量盲区题（含 4 段硬核手撕代码 + 1 道 671B MoE 系统设计 + 1 道 RL/GRPO 排查 Case）、新增 3 张自适应深浅色 SVG 架构图（16 → 19 张配图）、深度升级 10 道已有核心题并补齐全部缺失的二阶追问；保持原有 14 专题、四层知识地图与统一排版格式不变。标签分布：必考 43 / 高频 74 / 进阶 23 / 加分 10。

### 新增 9 题（精准补齐高频/必考盲区）

- Q43【高频】SGLang 的 RadixAttention 与 vLLM 的前缀缓存有什么区别？基数树怎么实现复用与淘汰？——压缩前缀树、叶子 LRU 淘汰、Longest Prefix Match 缓存感知调度，附对比图 `assets/diagrams/q-radix.svg`。
- Q82【高频】GPU 集群调度（Slurm vs Kubernetes）有什么区别？Gang Scheduling 与拓扑感知调度怎么做？——补齐集群调度大块空白（Slurm / K8s Volcano / Kueue / DRA / NVLink & Leaf 拓扑亲和 / 潮汐混部 / Ray 分层）。
- Q83【必考】GPU 硬件架构（SM、SRAM、L2、HBM）怎么影响 LLM 性能？H100、H200、B200 的算力与带宽拐点怎么算？——存储金字塔 + H100/H200/B200 Dense 规格与 Roofline 拐点速算口诀，附架构对比图 `assets/diagrams/q-gpu-hw.svg`。
- Q110【必考】手写 FlashAttention 前向（分块 Tiling + Online Softmax）——新增 `code/flash_attention.py`，对照 `torch.nn.functional.scaled_dot_product_attention` 自测。
- Q111【高频】手写 MoE Router（Top-K 路由、稀疏分发与负载均衡损失）——新增 `code/moe_layer.py`，含 Switch aux loss 下界与梯度自测、追问 aux-loss-free 改法。
- Q115【高频】手写投机解码的拒绝采样与残差修正——新增 `code/speculative_sampling.py`，4 万次蒙特卡洛自测证明严格无偏。
- Q118【进阶】手写 Triton 融合 RMSNorm Kernel（含访存分析与 mask 处理）——新增 `code/triton_rmsnorm.py`，补齐 Triton GPU 编程手撕题。
- Q122【必考】设计一个超大规模 MoE 模型（如 671B DeepSeek-V3）的线上推理部署架构——PD 分离 + DP Attention + 大 EP + DeepEP + EPLB + MTP，附架构图 `assets/diagrams/q-moe-serving.svg`。
- Q135【高频】RL / GRPO 训练不收敛、reward 塌缩、KL 爆炸或 rollout 吞吐暴跌怎么排查？——六条核心曲线 + Train-Inference Logprob Mismatch + 权重同步清 Prefix Cache + Dynamic Sampling。

### 深度升级与补齐二阶追问

- Q15 升级为 FSDP / FSDP2（per-parameter DTensor、去掉 FlatParameter、FP8 all-gather、PyTorch DCP）。
- Q26 更新 vLLM V1 / llm-d、SGLang Router、TensorRT-LLM PyTorch 后端与 NVIDIA Dynamo 2026–2027 格局。
- Q30 升级压测与容量规划，补充开环 vs 闭环压测、Goodput 饱和拐点与 GenAI-Perf/AIPerf。
- Q33 升级为 FlashAttention-2 / FA3 / FA4 三代演进，补齐 Blackwell `tcgen05` / TMEM / CuTe-DSL 与 `exp2` SFU 瓶颈分析。
- 为原仅含 1 条追问的非手撕题（Q24、Q26、Q27、Q28、Q30、Q45、Q48、Q142）全部补齐高含金量第 2 条追问（含 PagedAttention 寻址开销、chunked prefill 重读 KV、投机解码无偏性证明、piecewise vs 全图 CUDA Graph、XGrammar 词表拆分、sequence packing 全局 token 归一化）。

### 全文同步与校验

- 全文重编号 Q1–Q150，重映射正文与标题 327 处 `Qxx` 交叉引用；同步 14 处章节区间、目录 150 条、知识地图 `assets/knowledge-map.svg`、`code/README.md` 与所有徽章计数。
- 全面复核 150 题连续性、锚点与回顶按钮、19 张配图文件存在性、LaTeX 公式平衡与 GitHub 渲染兼容性。

## v1.6 — 2026-12-31

内容增删改查版：以 AI Infra 专家视角新增 6 道 2026–2027 热点/高价值题（135 → 141 题），改写「热点方向」一题，补齐交叉引用并再次逐题复查。排版风格、14 个专题与章节顺序不变；标签分布为 必考 40 / 高频 69 / 进阶 22 / 加分 10。

### 新增 6 题（插在相关专题的相邻位置，全文顺延重编号）

- Q16【高频】激活重计算（activation checkpointing）怎么选？selective recompute、offload 的收益和代价怎么算？——三档做法（全量 / 选择性 / offload）+ 算例（hidden 8192、80 层、BF16、TP=8：每层约 805MB、合计 64GB、每卡约 8GB；开重计算后合计约 5.4GB、每卡不到 1GB）+ 与 FSDP/ZeRO-3 同用时的坑。
- Q29【高频】MTP、EAGLE、Medusa 这些「自投机」方法有什么区别？工程落地有哪些坑？——三类方法对比 + 7 个工程坑（树验证与打包、CUDA Graph、KV 回滚、大 batch 收益变负、版本漂移、温度、无偏性）。
- Q57【进阶】低精度训练怎么从 FP8 走到 FP4？MXFP8 / NVFP4 与 Blackwell 的低精度训练栈是什么？——E4M3/E5M2 分工 → E2M1 与块级微缩放（MXFP8/MXFP4 每 32 元素 E8M0、NVFP4 每 16 元素 E4M3 + per-tensor FP32）、Hadamard 与随机舍入、训练栈现状与工程判断。
- Q75【进阶】超节点（GB200 NVL72 这类）是什么？scale-up 域变大对并行策略和推理架构有什么影响？——NVL72 规格、EP 放机柜、TP/EP/DP/PP 摆放原则、故障域与拓扑感知调度、功耗与成本。
- Q100【高频】Agent 长时程任务的上下文与状态管理，对推理 infra 提出什么要求？——前缀复用是生命线、KV 分层与池化、分池隔离与 chunked prefill、异步工具等待、记忆存储、成本可观测。
- Q126【高频】MoE 训练/推理出现负载不均、专家热点、all-to-all 变慢，怎么排查？——指标 → 常见原因 → 排查顺序 → 修复手段的完整排查表，并点明负载均衡与精度/吞吐的权衡。

### 改写与交叉引用

- 原 Q93 → Q97：标题与正文改写为《2026–2027 年大模型 infra 的热点方向有哪些？》，五个方向更新到 2026 年底并链到新增的 4 道专题题；追问答改为「2026–2027 年仍是绝对热点」。
- 在 Q4、Q28、Q37、Q54、Q68、Q74 的主答末尾补交叉引用指向新增题；Q54 的 FP4 段补「低精度训练侧见 Q57」。

### 复查与结构同步

- 全文重编号 Q1–Q141：正文 132 处「Qxx」交叉引用统一重映射（其中新增题占 51 处），逐条核对引用目标标题的语义一致性。
- 141 题连续、141 个题号锚点、141 枚回顶按钮、目录 141 条、14 处章节区间与知识地图（141 题 / 14 专题 / 四层、各层题数与必考数）同步；标题「141 问」、徽章 questions-141 / 必考-40 / 高频-69 / 进阶-22 / 加分-10、尾部仓库结构「141 题正文」同步。
- 公式复核： `$` 521 对（1042 个）、GitHub 渲染后残留 `$` 0、`<em>` 0、`<h3>` 141；修掉一处全角顿号紧贴 `$` 的写法（ `$t+2$、$t+3$` → `$t+2$ 和第 $t+3$` ）。
- README 444,477 bytes / 241,969 字符（约 24.2 万字），较 v1.5 增加 6 题、约 1.6 万字。

## v1.5 — 2026-12-31

逐题校对 + 配图版：对 135 题逐题做技术校对与修正，给 16 道重点题加上插图/动图（14 张自适应深浅色的 SVG + 2 张 GIF），并清理正文里的列表与缩进残留。题量、题号、标签分布与版式均不变（仍为 135 题 / 14 专题，必考 40 / 高频 65 / 进阶 20 / 加分 10）。

### 逐题校对与修正（技术口径）

- Q8（ZeRO-3 能训多大）：原「每卡 16/8=2 字节 → 400/2=200B」口径错误，改为按全局字节数算： $8 \times 80\text{GB}=640\text{GB}$ 扣运行时按 576GB 估，静态上限 $576/16\approx 36\text{B}$，实际可训约 20B–24B（极限约 30B）；并补 70B 验算（静态 1120GB 放不下）与 ZeRO-2 追问（ $2+12/8=3.5\text{B}$/卡 → 全局 28B/参数 → 理论约 20B、实际 10B–15B）。
- Q11（PP 气泡）： $m \approx 4p$ 气泡约 20%，压到 10% 以内需 $m \approx 10p$（原写 $4p$ 压到 10% 以内不成立）。
- Q12（ZeRO 通信）：改为 ZeRO-1 与 DP 同为 all-reduce、通信量相同；ZeRO-2 改用 reduce-scatter 约减半。
- Q14（梯度累积与 PP）：重写全局 batch 换算与 PP 的 $m$ 关系，避免把 grad accum 重复乘一遍。
- Q16（SP/CP）：SP 是把 TP 的 AllReduce 拆成 AllGather + ReduceScatter，在「序列分片」与「hidden 分片」间转换，通信总量不变但峰值显存下降。
- Q18（3D 并行）：补纯 DP 放不下的显存账（TP=8 × PP=8 后每卡 6.25B 参数，DP=16 必须配 ZeRO/FSDP，给出 ZeRO-1 29.7GB、ZeRO-3 6.25GB）。
- Q13（混合精度）、Q21/Q24/Q27/Q29/Q32/Q36（注意力与 MLA）、Q41/Q43/Q46（引擎）、Q50/Q51/Q54（量化）、Q57/Q59/Q63/Q66（MoE）、Q67/Q68/Q70/Q71/Q72/Q73/Q74/Q75/Q76（通信与集群）、Q81/Q82（kernel）、Q91/Q93（前沿）、Q96/Q102/Q108/Q109/Q114（手撕代码与系统设计）逐题修正数字、归属与措辞（如 6400 万 → 约 6700 万个元素；PagedAttention 显存利用率 96% 以上；Q108/Q109 按 TP=8 重算 prefill/decode 卡数与 4:1 配比；Q114 线性投影 FLOPs 约 $1\times10^{16}$；Marlin 归属 Neural Magic；DeepSeek-V3 的 FP8 为 per-block scaling 全 E4M3）。
- 修正正文 20 余处交叉引用编号，使「见 Qxx」指向重排后的正确题目；修复构建脚本中第十一、十二章复用旧题号导致的错位。

### 拆开解释（难点补充）

- Q30 增加 online softmax 的具体数字演算（ $m=2$、 $l=3$、 $O=6$，新块 $m_{\text{new}}=5$、 $\alpha\approx0.05$，旧累加乘 0.05 后再累加），把「换基准只乘一个修正因子」落到可手算的例子。
- Q26 等题的列表改为 ①②③④ 行内分步；清理正文行首 4 空格缩进与 Markdown 列表（此前会被 GitHub 渲染成代码块/列表）。

### 新增配图（16 张，位于 `assets/diagrams/`）

- 显存与并行：Q1 训练显存四份状态与 ZeRO-1/2/3 切分、Q2 KV Cache 公式与 MHA/GQA/MQA 对比、Q6 roofline（prefill 与 decode 落在拐点两侧）、Q10 张量并行列/行并行、Q11 GPipe 与 1F1B 调度时间线。
- 推理与注意力：Q21 TTFT/TPOT/ITL 时间轴、Q23 PagedAttention block table 与物理块池、Q27 投机解码动图（GIF）、Q29 MHA/GQA/MQA/MLA 对比、Q30 FlashAttention 分块与 online softmax 流程、Q40 continuous batching 动图（GIF）。
- 模型与集群：Q55 MoE 路由与 all-to-all、Q58 MLA 低秩压缩与权重吸收、Q68 Ring AllReduce 两阶段状态表、Q87 PD 分离架构、Q88 GRPO 闭环。
- 体积控制：14 张 SVG 共约 150KB（4–30KB/张，用 `<style>` + `@media (prefers-color-scheme: dark)` 自动适配深浅色），2 张 GIF 各约 110–120KB，合计约 380KB；README 内只新增 16 行 `<p align="center"><img …></p>` 引用（约 +1.7KB），图片按需加载，不增加首屏文本体积。

### 校验

- README 411,087 bytes / 225,619 字符（约 22.6 万字），135 题、14 专题、135 个题号锚点、135 个回顶按钮、目录 135 条，公式 489 处。
- GitHub Markdown API 分块渲染复核：489 处公式全部渲染、无残留 `$`、无 `<em>`、无行首缩进/列表残留（文末说明除外）。

## v1.4 — 2026-12-30

题序重排：**每章内部按「子主题分类汇集 + 由浅入深」重新排序**，题量、标签分布、章节区间与版式均不变（仍为 135 题 / 14 专题，必考 40 / 高频 65 / 进阶 20 / 加分 10）。

### 重排（章内分类汇集、由简到难）

- 一、显存与计算量估算：显存估算基础（训练显存 → KV 显存 → 推理显存 → 激活显存）→ 计算量与 roofline → 综合预算题（8 卡 ZeRO-3 上限）。
- 二、并行策略与分布式训练：并行范式与切分（DP/TP/PP）→ 显存优化与训练技巧（ZeRO、混合精度、梯度累积、FSDP）→ 序列/上下文并行 → MoE 与 3D 并行、前沿调度（DualPipe）。
- 三、推理基础与指标：计算特性与指标 → 吞吐延迟权衡 → KV 管理与前缀复用 → 引擎与调度 → 投机解码与容量规划。
- 四、KV Cache 与注意力优化：注意力结构（MHA/GQA/MLA）→ FlashAttention 系列 → RoPE → KV 量化/复用/offload/驱逐 → 长上下文并行（CP）收尾。
- 五、推理引擎与调度：引擎架构与批处理 → 执行优化（CUDA Graph、CPU 瓶颈、overlap scheduling）→ 功能扩展（结构化输出、多 LoRA）→ PD 分离与 KV 传输。
- 六、量化与低精度、八、通信网络与集群、十、前沿热点、十二、系统设计、十四、数据与训练工程：原顺序已按子主题递进，保持不动。
- 七、MoE 与长上下文：MoE 基础 → DeepSeek 关键系统（MLA/FP8/DeepEP）→ 长上下文与稀疏注意力（组合拳并入本组）→ MoE 系统与推理优化（EP 大组、EPLB、grouped GEMM）。
- 九、Kernel 与 GPU 性能调优：方法论与工具（流程、nsys/ncu）→ 常见性能坑 → GEMM 与 tensor core → Attention kernel → 融合与编译 → 进阶硬件特性。
- 十一、手撕代码：基础算子（softmax / RMSNorm / RoPE / 采样）→ 注意力与微调（MHA / GQA / LoRA）→ 系统组件（block allocator / 前缀缓存）→ CUDA 与并发（reduction / softmax / SPSC ring buffer）。
- 十三、排查 Case：训练任务排查（吞吐掉 30%、NCCL hang、loss spike、掉卡、评测掉点）→ 推理服务排查（TTFT 抖动、OOM、GPU 利用率低、扩容变慢、投机变慢、量化掉点）。

### 同步

- 全篇重排 Q1–Q135（61 题题号变化），目录 135 条、14 处章节区间、135 个题号锚点与回顶按钮同步；章节区间与知识地图计数不变，知识地图 SVG 无需改动。
- 正文 75 处「见 Qxx」交叉引用按新题号重映射，并修正 9 处旧引用错位（前缀缓存、投机解码、chunked prefill、稀疏注意力、线性注意力、warp specialization、RoPE 等）。
- 公式仍为 432 处，结构校验与 GitHub 渲染复核通过（432/432、无残留 `$`、无 `<em>`）。

## v1.3 — 2026-12-30

逐题「讲透」版：题量、题号、标签分布与版式均不变（仍为 135 题 / 14 专题），把全部 135 题的解答重写为「小白也能读懂」的版本，正文体量从约 12.7 万字扩到约 20.6 万字（+62%）。

### 讲透（全量重写）

- 第一至十、十三、十四章共 115 题全部重写：每题先搭直觉画面（餐厅、图书馆、医院、流水线等类比），再拆成「为什么需要 → 怎么做 → 数字怎么算 → 易错点」，公式逐步代入具体数字（如 KV 显存逐项乘出 10.7GB、all-reduce 逐项算到每层 0.6ms、1M 上下文逐项算到 327GB）。
- 每题追问由 1 条扩到 2–3 条，且追问本身也按「先讲清为什么，再给结论」重写；追问标签（follow / follow-1 / follow-2）与「回顶」按钮全部保留。
- 第十一章手撕代码 12 题与第十二章系统设计 8 题保留原代码与架构正文（代码、自测不动），在每题开头补一句「一句话讲清」的通俗导语，降低第一遍阅读门槛。
- 术语首次出现处补英文与中文解释（prefill / decode、TTFT / TPOT / ITL / goodput、MHA / MQA / GQA / MLA、PTQ / QAT、EP / CP / SP、TMA / WGMMA / tcgen05、PagedAttention、PD 分离等）。

### 校验

- 公式仍为 LaTeX 行内数学，共 432 处；GitHub 渲染接口分块复核 432/432 全部渲染、无残留 `$`、无 `<em>` 误解析、无公式内中文。
- 结构复核：题号 Q1–Q135 连续、135 个题号锚点、135 枚回顶按钮、14 处章节区间与目录 135 条一致；`<h2>` 21、`<h3>` 135、`<hr>` 137、`<img>` 420。
- 标签分布复核：必考 40 / 高频 65 / 进阶 20 / 加分 10，与 v1.2 完全一致；知识地图 SVG 与计数无需改动。

## v1.2 — 2026-12-30

内容大幅改版：**150 → 135 题**，删掉 15 道重复或低价值题，其余逐题重写为「一句人话 → 关键公式与数字 → 面试口径与易错点」，热点补到 2025–2026。

### 甄选（150 → 135）

- 删除 15 题并合并其要点：70B 至少 2 卡（并入 Q4 追问）、GQA 头数与 TP（并入 Q58 追问）、负载均衡与路由（并入 Q110 前缀感知路由）、显存碎片与 OOM（并入 Q118）、引擎性能评估（并入 Q28 压测）、量化与投机解码叠加 / 蒸馏与量化 / 量化精度回归（并入 Q52、Q121）、多机训练变慢（并入 Q116）、CUDA Graph 原理（并入 Q42）、GRPO 系统难点（并入 Q88）、面试准备路径（非知识题）、灰度发布与回滚（通用 SRE）、变长分桶（并入 Q127 packing）、tokenizer 影响（偏模型）。
- 保留 135 题并重排编号 Q1–Q135，14 个专题与顺序不变；必考 40 / 高频 65 / 进阶 20 / 加分 10。

### 重写

- 第一至十、十三、十四章共 115 题逐题重写，追问同步重写；第十一章手撕代码 12 题（代码与自测不变）与第十二章系统设计 8 题沿用原文，只重排编号。
- 更通俗：每题先用一句人话讲清直觉（如「显存的大头不是权重，而是每个参数要养四份状态」），再落到公式、数字与机制，最后给面试口径与易错点。
- 更热点：DeepSeek-V3/R1/V3.2（MLA、FP8、DeepEP、DualPipe、EPLB、MTP、DSA）、NSA、EAGLE-3 / Medusa、Mooncake / LMCache / Dynamo、NVFP4 / MXFP4、GB200 NVL72、Blackwell tcgen05、Agentic RL 与沙箱、长 CoT 与并行采样、线性与混合注意力。
- 更专业：统一 GQA / MLA 比例口径（128 头 MHA 32768、GQA 8 组 2048、MLA 576，即 1/57 与 1/3.6；70B 同尺寸 MHA 16384 对应 1/28）；MLA 补「128 头 × 128 维」前提；TP 通信量换算到每层约 0.6ms；400B / 1024 卡给出每卡静态状态 6.25GB 的推导；FA2 改为「A100 峰值 60%–70%、比 FA1 快约 2 倍」等。

### 同步

- 标题改为「135 问」，徽章改为 questions-135 / 必考-40 / 高频-65 / 进阶-20 / 加分-10。
- 知识地图 SVG 重算 14 张卡片的题号区间与层合计（① 19 题 · 必考 9，② 35 题 · 必考 13，③ 32 题 · 必考 8，④ 49 题 · 必考 10），由 `gen_knowledge_map_v3.py` 重新生成。
- 目录 135 条、14 处章节标题区间、135 枚回顶按钮、135 个题号锚点全部重排；「仓库结构」的题量同步。
- 公式沿用 LaTeX 行内数学（220 处），GitHub 渲染接口复核 220/220 全部渲染、无残留 `$`。

## v1.1 — 2026-12-29

导航与排版改版：正文 150 题以版式与导航调整为主，另做一轮通读校对（见「校对修正」）。

### 排版

- 150 题统一新版式：正文要点 `A：` 改为粗体 `**答：**`；追问与其答案贴紧成对；题与题之间加 `---` 分隔。
- 追问标签由 `<kbd>追问</kbd>` 改为 SVG 胶囊（`assets/badges/follow.svg`、`follow-1.svg`、`follow-2.svg`，浅蓝底 + 蓝描边、11px 半粗体，深色模式自动换深蓝底 + 亮蓝字），全篇 177 处统一替换；GitHub 会过滤文字上的 `style`/`color`，图片标签是唯一能给正文上色的写法。
- 追问标签用 `<sub>…</sub>` 包裹：`<img>` 默认按基线对齐（图片底边贴在文字基线上），20px 高的胶囊会比 16px 问句的视觉中心高出约 3.5px，看着像被抬起；包一层 `<sub>` 后与问句中心偏差 <1px，行高不变。
- 追问与其答案改用行尾两空格（硬换行）连成同一段，段间距从每题 3 处降到 2 处：题干 / 正文答之间保持段距，追问与其答案贴紧成对。
- 删除全部 40 条「记忆点」（原题干下 `> *记忆点：一句话结论*` 一行）：与紧随的「答」首句重复、每题多一行打断阅读节奏，恢复「题干 → 答 → 追问」三段式；CONTRIBUTING 与 README 格式模板、约定同步移除该行。
- 系统设计题 27 处小节标签 `**【架构】**` 改为灰色胶囊 `assets/badges/sec-*.svg`（8 枚，浅灰底 + 灰描边、深色模式换深灰底）：原来 `**答：** **【架构】**` 是同一行两个粗体，粗体层级打架；改后灰色 = 小节、蓝色 = 追问，标签体系统一。
- 清理 14 处加粗闭合后多出的空格（`** ：` → `**：`），以及表格行尾多余空格。
- 正文 189 处公式改为 LaTeX 行内数学（`$...$`，GitHub 渲染为数学表达式）：显存 / FLOPs / KV / 激活 / roofline / MFU / 流水线气泡 / 通信量 / 量化变换 / attention 与复杂度等，变量与单位用 `\text{}` / `\mathrm{}` 正体，分数用 `\dfrac`，`O(·)` 复杂度统一数学体；纯文字英文受 GitHub 清洗限制（`<font>`、`style`、`class` 都会被移除），正文无法指定 Times New Roman，公式内的英文随数学体呈衬线正体。
- 每题末尾加「回顶」小按钮（`assets/badges/top.svg`，46×18 胶囊、10px 字号、右对齐，深浅色自适应），点击跳到知识地图（`#map`），共 150 枚；由 `gen_top_badge.py` 生成并插入。
- README「参与贡献」与 CONTRIBUTING 的题目格式模板同步更新为新版式。

### 字标

- README 顶部新增字标（wordmark）「AI INFRA / INTERVIEW GUIDE」：按参考图逐字重建为手绘 SVG，`assets/logo-light.svg`（深色字 + 蓝点）与 `assets/logo-dark.svg`（白字 + 蓝点）各一版，`width="400"` 居中，上下各留一行空行（`<br>`）。
- 深浅切换用 GitHub 的主题标记 `#gh-light-mode-only` / `#gh-dark-mode-only`（两枚 `<a>` 各包一张 `<img>`，fragment 同时留在 `href` 与 `src` 上），由 GitHub 按当前站内主题（含手动切换与「跟随系统」）显隐。早前用的 `<picture>` + `prefers-color-scheme` 只读操作系统外观，在 GitHub 里手动切 Dark 不会换图，故弃用。
- 字标全部用几何路径（圆角矩形环、相切圆弧、斜切端点）而非字体，副标 14 个字母逐个按参考图半高宽定笔画粗细与字距；每个字母都是单一闭合轮廓（R 竖 + 碗 + 内孔一笔画完、G 开口直接做进外轮廓、副标 N / E / T 单多边形、W 四斜笔仅底部叠合），不留叠压缝、探出毛刺与发丝线；「仓库结构」同步列出。

### 导航与布局

- 顶部阅读动线精简为：知识地图 → 目录（含全部 150 题可点击索引）→ 正文。
- 删除 10 个冗余章节：顶部简介引述块、「一道题的结构」「按岗位选专题」「考前 1 小时：40 条记忆点」「答题模板」「公式与数字速查」「为什么是这份」「怎么用」「标签说明」「必考 40 题速查」，并清理正文里对它们的引用。
- 知识地图改为手绘 SVG（`assets/knowledge-map.svg`，720×410，浅色/深色自适应）：4 条色带 + 14 张卡片，卡片写「专题名 / 题号区间 / 题量 · 必考」，层标签写本层合计；配色为莫兰迪四色（雾蓝 / 青灰 / 陶土 / 紫灰低饱和分层，每层 6px 左侧色条 + 同色浅底，卡片白底，层名与「必考」数字用层色，深色模式单独配深色阶），层名 15px / 卡片名 12px / 元信息 10px 三级字号；替代 mermaid 版本（GitHub 上会折行、节点乱序、色带留大块空白）。
- 删除知识地图下的「读法」段，依赖顺序的含义并入知识地图导语。
- 目录改为「14 个专题 + 每题一条链接」的两级索引，150 题都能直接点进正文。
- 新增「仓库结构」；新章节加 `<a id>` 锚点，站内链接全部可达。

### 目录、知识地图与英文页

- 目录去掉 14 个专题前的 `1.`–`14.` 序号（标题本身已带「一、」），改为无序列表并去掉组间空行。
- 知识地图导语精简为一句话；SVG 去掉固定 `width/height`、README 内以 `width="100%"` 铺满正文宽度，整图可点击跳转目录，图下新增按四层分行的「专题直达」链接（GitHub 会过滤内联 SVG，`<img>` 内的卡片本身无法点击）。
- 删除 `README.en.md` 英文摘要页与顶部语言切换，后续不再维护英文版；「仓库结构」同步移除该文件。
- 标题年份改为「AI Infra 面试指南 · 150 问（2027 版）」。

### 校对修正

通读全篇 150 题，逐题核对关键数字、公式与前后口径，修正以下问题：

- Q8：题面「每卡 80GB」与答案「 $8 \times 72\ \text{GB}$」口径不一，补明「先扣掉约 8GB 运行时开销，按 72GB 可用估」。
- Q11：追问「Megatron 的序列并行省了什么」与 Q12 整题重复，改为「TP 为什么通常限制在单机 8 卡内」（NVLink 单向 450GB/s vs IB 400G 单向 50GB/s）。
- Q33：GQA 8 组相对 MHA 的 KV 比例 1/8 → 1/16（按 128 头算），`c_KV` 改为数学体 $c_{\text{KV}}$。
- MLA 与 GQA 8 组的 KV 比例统一为 1/3.6（576 / 2048）：Q3 的 32K MLA 显存 2.9GB → 3.0GB，Q30、Q33、Q66、Q102 的 1/3.5 一并改为 1/3.6。
- Q66：补「按 128 头 × 128 维」前提，`c`、`k_pe`、`W_UK`、`W_Q`、`W_UV` 统一为数学体。
- Q90：融合收益公式由 $(\text{before} - \text{after}) / \text{time}$ 改为 $t_{\text{save}} \approx (\text{mem before} - \text{mem after}) / \text{bandwidth}$，并给出新耗时口径。
- Q117：online softmax 的 `exp(old_max − new_max)` 改为数学体 $\exp(m_{\text{old}} - m_{\text{new}})$。
- 修正 `、$` 连写导致公式不解析的问题（`W_Q$、 $W_{UV}` 间补空格）；全篇 200 处公式经 GitHub 渲染接口复核 200/200 全部渲染、无残留 `$`。

## v1.0 — 2026-12-29

首个公开版本：**150 题 / 14 个专题**。

### 内容

- 按「面试出现频率 × 2025–2026 技术热度」分配题量（不再平均分配）：
  显存与计算量 9、并行策略与分布式训练 11、推理基础与指标 9、KV Cache 与注意力优化 11、推理引擎与调度 12、量化与低精度 10、MoE 与长上下文 12、通信与集群 11、Kernel 调优 11、前沿热点 11、手撕代码 12、系统设计 9、排查 Case 11、数据与训练工程 11。
- 重要度标签：必考 40 / 高频 73 / 进阶 27 / 加分 10；40 道必考题附一句话记忆点（v1.1 已移除）。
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
