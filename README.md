<br>

<p align="center">
  <a href="assets/logo-light.svg#gh-light-mode-only"><img src="assets/logo-light.svg#gh-light-mode-only" alt="AI Infra Interview Guide" width="400"></a>
  <a href="assets/logo-dark.svg#gh-dark-mode-only"><img src="assets/logo-dark.svg#gh-dark-mode-only" alt="AI Infra Interview Guide" width="400"></a>
</p>

<br>

# AI Infra 面试指南 · 135 问（2027 版）

![questions](https://img.shields.io/badge/questions-135-blue) ![topics](https://img.shields.io/badge/topics-14-green) ![tags](https://img.shields.io/badge/必考-40-red) ![tags](https://img.shields.io/badge/高频-65-orange) ![tags](https://img.shields.io/badge/进阶-20-yellow) ![tags](https://img.shields.io/badge/加分-10-purple) ![python](https://img.shields.io/badge/python-3.9%2B-blue) ![license](https://img.shields.io/badge/license-MIT-green)

<a id="map"></a>

## 知识地图

四层自上而下，逐层递进：**算得清 → 跑得动 → 撑得住 → 拉开差距**。

<a href="#toc"><img src="assets/knowledge-map.svg" alt="面试知识地图：135 题 / 14 专题 / 四层结构" width="100%"></a>

<p><b>① 算得清</b> <a href="#s1">显存与计算量估算</a> · <a href="#s2">并行与分布式训练</a><br>
<b>② 跑得动</b> <a href="#s3">推理基础与指标</a> · <a href="#s4">KV Cache 优化</a> · <a href="#s5">推理引擎与调度</a> · <a href="#s6">量化与低精度</a><br>
<b>③ 撑得住</b> <a href="#s7">MoE 与长上下文</a> · <a href="#s8">通信、网络与集群</a> · <a href="#s9">Kernel 性能调优</a><br>
<b>④ 拉开差距</b> <a href="#s10">前沿热点</a> · <a href="#s11">手撕代码</a> · <a href="#s12">系统设计</a> · <a href="#s13">排查 Case</a> · <a href="#s14">数据与训练工程</a></p>

<a id="toc"></a>

## 目录

- [一、显存与计算量估算](#s1)
    - [Q1. 【必考】70B 模型全参数训练需要多少显存？ZeRO-1/2/3 各能省到多少？](#q1)
    - [Q2. 【必考】训练 70B 模型、1T token 需要多少 FLOPs？用 1000 张 H100 要多久？](#q2)
    - [Q3. 【必考】KV Cache 显存怎么算？70B、GQA 8 组、128 维、80 层、BF16，32K 上下文占多少？](#q3)
    - [Q4. 【高频】推理时显存都被什么占了？为什么 vLLM 一启动 nvidia-smi 就显示 90%？](#q4)
    - [Q5. 【必考】batch=1、seq=2048 时，prefill 和 decode 各自慢在哪？用 roofline 解释。](#q5)
    - [Q6. 【高频】激活显存怎么估？为什么它随 batch 和序列长度增长得这么快？](#q6)
    - [Q7. 【进阶】一个 8 卡节点、每卡 80GB，用 ZeRO-3 加激活重计算最多能训多大 dense 模型？](#q7)
    - [Q8. 【必考】MFU 怎么算？为什么常见只有 35%–50%？](#q8)
- [二、并行策略与分布式训练](#s2)
    - [Q9. 【必考】DP、TP、PP、ZeRO 各切什么、通信什么、适合什么规模？](#q9)
    - [Q10. 【必考】TP 的列并行与行并行怎么切？为什么每层需要 2 次 all-reduce？](#q10)
    - [Q11. 【进阶】SP（序列并行）与 CP（上下文并行）有什么区别？Megatron 的 SP 到底省了什么？](#q11)
    - [Q12. 【必考】PP 的气泡怎么算？1F1B 为什么能省显存？](#q12)
    - [Q13. 【必考】ZeRO-1/2/3 的显存与通信如何权衡？为什么 ZeRO-3 常更慢？](#q13)
    - [Q14. 【高频】FSDP 的 wrap 策略与 prefetch 怎么调？](#q14)
    - [Q15. 【高频】梯度累积与 PP 的 micro-batch 有什么区别？全局 batch 怎么换算？](#q15)
    - [Q16. 【高频】混合精度训练为什么需要 FP32 主权重？loss scaling 怎么工作？](#q16)
    - [Q17. 【高频】MoE 训练的并行怎么组织？为什么需要 EP 加 all-to-all？](#q17)
    - [Q18. 【进阶】3D 并行的 rank 排布原则？给一个 1024 卡训 400B 模型的方案。](#q18)
    - [Q19. 【加分】DualPipe、zero-bubble 这些新流水线调度解决了什么？为什么 2025 年后又火了？](#q19)
- [三、推理基础与指标](#s3)
    - [Q20. 【必考】prefill 与 decode 的计算特性差异？为什么一个 compute-bound、一个 memory-bound？](#q20)
    - [Q21. 【必考】TTFT、TPOT、ITL、throughput、goodput 的定义与关系？](#q21)
    - [Q22. 【必考】PagedAttention 解决什么问题？block table 怎么工作？](#q22)
    - [Q23. 【高频】vLLM、SGLang、TensorRT-LLM 的核心差异是什么？](#q23)
    - [Q24. 【必考】投机解码的原理？加速比公式与失效场景？](#q24)
    - [Q25. 【必考】prefix caching / prompt caching 的原理与收益边界？](#q25)
    - [Q26. 【高频】推理吞吐与延迟怎么权衡？给定 SLO 怎么选 batch？](#q26)
    - [Q27. 【高频】推理引擎的调度器做什么？chunked prefill 解决什么问题？](#q27)
    - [Q28. 【进阶】如何给推理服务做压测与容量规划？](#q28)
- [四、KV Cache 与注意力优化](#s4)
    - [Q29. 【必考】MHA、MQA、GQA、MLA 的区别？各自 KV Cache 大小怎么比？](#q29)
    - [Q30. 【必考】FlashAttention 为什么快？online softmax 怎么推导？](#q30)
    - [Q31. 【高频】FlashAttention-2 与 FlashAttention-3 的改进点？](#q31)
    - [Q32. 【加分】FlashMLA 是什么？MLA 的 KV 压缩在 kernel 层面怎么落地？](#q32)
    - [Q33. 【高频】RoPE 是什么？长度外推有哪些方法？](#q33)
    - [Q34. 【进阶】KV Cache 量化为什么 K 比 V 难？有哪些方法？](#q34)
    - [Q35. 【高频】多轮对话与 Agent 场景 KV Cache 如何复用？有哪些坑？](#q35)
    - [Q36. 【进阶】长上下文训练中 Ring Attention、Ulysses、CP 怎么选？](#q36)
    - [Q37. 【进阶】KV Cache 的 offload 与分层缓存（GPU→CPU→SSD）怎么做？LMCache 这类方案解决什么问题？](#q37)
    - [Q38. 【加分】Attention sink 是什么？为什么长上下文里 KV 驱逐（eviction）会掉点，StreamingLLM 怎么解决？](#q38)
- [五、推理引擎与调度](#s5)
    - [Q39. 【必考】vLLM 由哪些模块组成？一个请求从进入到返回经历什么？](#q39)
    - [Q40. 【必考】continuous batching 在引擎里如何实现？调度每一步做什么？](#q40)
    - [Q41. 【高频】preemption（抢占）是什么？recompute 与 swap 怎么选？](#q41)
    - [Q42. 【高频】CUDA Graph 在推理中怎么用？piecewise CUDA Graph 是什么？](#q42)
    - [Q43. 【高频】推理的 CPU 瓶颈体现在哪？怎么优化？](#q43)
    - [Q44. 【高频】结构化输出（JSON、正则）如何实现？如何不拖慢 decode？](#q44)
    - [Q45. 【进阶】多 LoRA 与多模型服务怎么做？](#q45)
    - [Q46. 【进阶】PD 分离里 KV 怎么从 Prefill 节点传到 Decode 节点？带宽怎么估？](#q46)
    - [Q47. 【加分】推理引擎里的 overlap scheduling（计算与调度重叠）是什么？为什么 vLLM V1 和 SGLang 都强调它？](#q47)
- [六、量化与低精度](#s6)
    - [Q48. 【必考】量化有哪些路线？PTQ 与 QAT 的区别？](#q48)
    - [Q49. 【必考】GPTQ 与 AWQ 的原理区别？](#q49)
    - [Q50. 【必考】SmoothQuant 解决什么问题？](#q50)
    - [Q51. 【必考】FP8 的 E4M3 与 E5M2 怎么选？per-tensor 与 per-block scaling 差别？](#q51)
    - [Q52. 【高频】INT4 与 FP4 量化的难点与缓解手段？](#q52)
    - [Q53. 【高频】量化模型为什么有时比 BF16 更慢？](#q53)
    - [Q54. 【加分】量化 kernel 为什么对 group size、打包格式这么敏感？Marlin、CUTLASS、Triton 怎么选？](#q54)
- [七、MoE、稀疏与长上下文](#s7)
    - [Q55. 【必考】MoE 的基本结构？总参数量与激活参数量的关系？](#q55)
    - [Q56. 【必考】MoE 的负载均衡怎么做？aux loss 与 aux-loss-free 的区别？](#q56)
    - [Q57. 【高频】MoE 的 all-to-all 通信量怎么算？如何优化？](#q57)
    - [Q58. 【必考】DeepSeek-V3 的 MLA 是什么？为什么能压缩 KV Cache？](#q58)
    - [Q59. 【高频】DeepSeek-V3 的 FP8 训练是怎么做的？](#q59)
    - [Q60. 【高频】DeepEP 是什么？解决什么问题？](#q60)
    - [Q61. 【高频】稀疏注意力 DSA 与 NSA 是什么？为什么成为热点？](#q61)
    - [Q62. 【进阶】线性注意力、SSM、Mamba 与混合架构对推理 infra 的影响？](#q62)
    - [Q63. 【进阶】MoE 推理在 EP 大组（EP64、EP320）下有哪些系统问题？](#q63)
    - [Q64. 【高频】长上下文推理的工程优化组合拳是什么？](#q64)
    - [Q65. 【进阶】推理侧的 MoE 负载均衡怎么做？EPLB 与冗余专家是什么？](#q65)
    - [Q66. 【加分】MoE 推理的 grouped GEMM、token permute / unpermute 是怎么做的？为什么它决定 MoE 推理性能？](#q66)
- [八、通信、网络与集群](#s8)
    - [Q67. 【必考】All-Reduce、All-Gather、Reduce-Scatter、All-to-All 分别用在哪？](#q67)
    - [Q68. 【必考】Ring 与 Tree All-Reduce 的差异？NCCL 怎么选？](#q68)
    - [Q69. 【高频】NVLink、NVSwitch、InfiniBand、RoCE 的区别与定位？](#q69)
    - [Q70. 【高频】RDMA 与 GPUDirect RDMA 是什么？](#q70)
    - [Q71. 【进阶】为什么大规模集群采用 rail-optimized 拓扑？](#q71)
    - [Q72. 【高频】集合通信的 bus bandwidth 怎么算？怎么判断是否打满链路？](#q72)
    - [Q73. 【高频】一次 all-reduce 的通信量是多少？TP=8、hidden=8192、batch×seq=8192、BF16 时每层多少？](#q73)
    - [Q74. 【高频】通信与计算如何重叠？有哪些坑？](#q74)
    - [Q75. 【高频】checkpoint 保存与恢复如何优化？](#q75)
    - [Q76. 【高频】千卡训练的常见故障与容错机制？](#q76)
- [九、Kernel 与 GPU 性能调优](#s9)
    - [Q77. 【必考】一个 CUDA kernel 的优化流程是什么？](#q77)
    - [Q78. 【必考】warp divergence、bank conflict、register spill 是什么？怎么解决？](#q78)
    - [Q79. 【高频】为什么 GEMM 要用 tensor core？MMA 的 tile 与 warp 怎么组织？](#q79)
    - [Q80. 【必考】FlashAttention 在 kernel 层面的优化点有哪些？](#q80)
    - [Q81. 【高频】算子融合的收益如何估算？举一个 LLM 中的例子。](#q81)
    - [Q82. 【高频】如何用 nsys 与 Nsight Compute 定位推理慢的原因？](#q82)
    - [Q83. 【高频】推理中 attention kernel 的优化点有哪些？](#q83)
    - [Q84. 【进阶】persistent kernel 与 warp specialization 是什么？](#q84)
    - [Q85. 【高频】torch.compile 与 Triton 在 LLM 中怎么用？有哪些坑？](#q85)
    - [Q86. 【加分】Hopper/Blackwell 的 TMA、wgmma/tcgen05、cluster 是什么？写 kernel 时怎么用？](#q86)
- [十、前沿热点与工程实践](#s10)
    - [Q87. 【必考】PD 分离是什么？为什么火？有哪些实现？](#q87)
    - [Q88. 【高频】RLHF 与 GRPO 的 infra 架构是什么？](#q88)
    - [Q89. 【高频】Agentic RL 与工具调用训练对 infra 有什么要求？](#q89)
    - [Q90. 【高频】推理时扩展（test-time scaling、长 CoT）对系统提出什么挑战？](#q90)
    - [Q91. 【必考】DeepSeek-V3 与 R1 在 infra 上有哪些关键创新？](#q91)
    - [Q92. 【高频】推理成本如何优化？从哪些维度降本？](#q92)
    - [Q93. 【高频】2025–2026 年大模型 infra 的热点方向有哪些？](#q93)
    - [Q94. 【加分】视频生成 / DiT 模型的训练与推理 infra 有什么特点？和 LLM 的差别在哪？](#q94)
    - [Q95. 【加分】Agent 沙箱与代码执行环境（Firecracker、gVisor、E2B）在 infra 上怎么设计？为什么 Agentic RL 需要它？](#q95)
- [十一、手撕代码](#s11)
    - [Q96. 【必考】手写带因果 mask 的 Multi-Head Attention。](#q96)
    - [Q97. 【必考】手写数值稳定的 softmax，并解释为什么要减最大值。](#q97)
    - [Q98. 【高频】手写 GQA（分组 KV 共享）的 attention，KV 头如何映射到 Q 头。](#q98)
    - [Q99. 【高频】手写 RoPE（旋转位置编码）。](#q99)
    - [Q100. 【高频】手写 RMSNorm，并说明它比 LayerNorm 省在哪。](#q100)
    - [Q101. 【高频】手写 top-k 与 top-p（nucleus）采样。](#q101)
    - [Q102. 【进阶】手写 PagedAttention 的 block allocator（含引用计数与 fork）。](#q102)
    - [Q103. 【进阶】手写 LRU 前缀缓存（prefix cache）。](#q103)
    - [Q104. 【高频】手写 CUDA reduction（warp shuffle 版）。](#q104)
    - [Q105. 【高频】手写 CUDA softmax（one warp per row 版）。](#q105)
    - [Q106. 【高频】手写 C++ 无锁 SPSC ring buffer。](#q106)
    - [Q107. 【高频】手写 LoRA 层（含合并到基座权重）。](#q107)
- [十二、系统设计](#s12)
    - [Q108. 【必考】设计一个支持多租户的在线推理服务。](#q108)
    - [Q109. 【高频】设计 PD 分离的推理集群。](#q109)
    - [Q110. 【高频】设计前缀缓存感知的路由与调度。](#q110)
    - [Q111. 【高频】设计 RLHF 与 GRPO 训练系统。](#q111)
    - [Q112. 【高频】设计千卡训练任务的容错与断点续训。](#q112)
    - [Q113. 【高频】设计一个 Agent 推理服务。](#q113)
    - [Q114. 【加分】设计一个支持 100 万 token 上下文的推理服务。](#q114)
    - [Q115. 【进阶】设计一个跨集群的推理容量调度与弹性伸缩系统。](#q115)
- [十三、排查 Case](#s13)
    - [Q116. 【必考】训练吞吐突然掉了 30%，怎么排查？](#q116)
    - [Q117. 【必考】线上 TTFT 抖动、P99 飙升怎么查？](#q117)
    - [Q118. 【必考】推理服务 OOM 怎么定位？](#q118)
    - [Q119. 【必考】NCCL hang 或超时怎么查？](#q119)
    - [Q120. 【必考】loss spike 或 NaN 的排查流程？](#q120)
    - [Q121. 【高频】量化上线后精度掉点怎么定位？](#q121)
    - [Q122. 【高频】扩容后吞吐不升反降怎么查？](#q122)
    - [Q123. 【高频】GPU 利用率低但请求在排队，怎么查？](#q123)
    - [Q124. 【高频】投机解码上线后反而变慢怎么查？](#q124)
    - [Q125. 【高频】GPU 掉卡、Xid 报错、ECC 错误怎么排查与止损？](#q125)
    - [Q126. 【高频】训练 loss 正常但评测指标明显掉点，怎么排查是不是数据或流程问题？](#q126)
- [十四、数据与训练工程](#s14)
    - [Q127. 【高频】sequence packing 怎么做？attention mask 与 position id 怎么处理？](#q127)
    - [Q128. 【高频】DataLoader 成为瓶颈怎么定位与优化？](#q128)
    - [Q129. 【高频】SFT 的 loss mask 与多轮对话数据怎么组织？](#q129)
    - [Q130. 【高频】数据配比、去重与质量过滤对训练有什么影响？](#q130)
    - [Q131. 【进阶】训练数据加载与 checkpoint 恢复如何保持一致？](#q131)
    - [Q132. 【高频】长上下文训练的数据组织有什么特殊处理？](#q132)
    - [Q133. 【进阶】多模态训练的数据与 infra 有什么特点？](#q133)
    - [Q134. 【高频】RL 训练（GRPO/PPO）的数据组织与 rollout 管理有哪些坑？](#q134)
    - [Q135. 【进阶】合成数据与数据清洗 pipeline 如何工程化？怎么防止模型塌缩？](#q135)
---

<a id="s1"></a>

## 一、显存与计算量估算（Q1–Q8）

<a id="q1"></a>

### Q1. 【必考】70B 模型全参数训练需要多少显存？ZeRO-1/2/3 各能省到多少？

**答：** 显存的大头不是权重，而是「每个参数要养四份状态」：BF16 权重 2B、BF16 梯度 2B、FP32 主权重 4B、Adam 一阶/二阶动量各 4B，合计 $16\ \text{B}$/参数。70B 静态状态就是 $70 \times 10^{9} \times 16\ \text{B} \approx 1120\ \text{GB}$，单卡 80GB 光放静态状态就要 14 张卡，留出激活与通信余量至少 16 张，实际常备 32–64 卡。切分后每参数显存：ZeRO-1 只切优化器状态，约 $4 + 12/N$；ZeRO-2 再切梯度，约 $2 + 12/N$；ZeRO-3 连参数也切，约 $16/N$，其中 $N$ 是数据并行度。

<sub>![追问](assets/badges/follow.svg)</sub> **只做推理不训练，70B 要多少显存？**  
**答：** 推理不存梯度和优化器状态，权重直接减到 $2\ \text{B}$/参数，BF16 70B 约 140GB；再加 KV Cache（见 Q3）与激活、CUDA Graph 等，单卡 80GB 放不下，这也是 70B 常从 TP=2 起步的原因。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q2"></a>

### Q2. 【必考】训练 70B 模型、1T token 需要多少 FLOPs？用 1000 张 H100 要多久？

**答：** 训练算力按「前向 $2ND$ + 反向 $4ND$」估，合计 $6ND$，其中 $N$ 是参数量、 $D$ 是 token 数。代入 70B、1T token： $6 \times 70 \times 10^{9} \times 10^{12} = 4.2 \times 10^{23}\ \text{FLOPs}$。H100 的 BF16 稠密算力约 990 TFLOPS，按 45% MFU 折算有效 445 TFLOPS，单卡要 $4.2 \times 10^{23} / (4.45 \times 10^{14}) \approx 9.4 \times 10^{8}\ \text{s}$，约 30 年；1000 张卡约 11 天，2000 张卡约 5.5 天。通用公式： $T = \dfrac{6ND}{N_{\text{GPU}} \times F_{\text{peak}} \times \text{MFU}}$。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么是 6ND，不是 2ND？**  
**答：** 前向每个参数、每个 token 做一次乘加，约 $2ND$；反向既要算对激活的梯度（约 $2ND$），也要算对权重的梯度（约 $2ND$），合计 $4ND$，所以训练一轮是 $6ND$。推理只有前向，所以 prefill 每 token 约 $2N$，decode 每 token 还要加上读 KV 的流量。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q3"></a>

### Q3. 【必考】KV Cache 显存怎么算？70B、GQA 8 组、128 维、80 层、BF16，32K 上下文占多少？

**答：** 每个 token、每一层都要缓存 K 和 V 两份，所以 KV 显存 $= 2 \times \text{layers} \times H_{\text{kv}} \times d_{\text{head}} \times \text{seq} \times \text{batch} \times \text{bytes}$，前导 2 是 K 和 V 各一份。代入 70B 的配置（80 层、GQA 8 个 KV 头、每头 128 维、BF16）： $2 \times 80 \times 8 \times 128 \times 32768 \times 2\ \text{B} \approx 10.7\ \text{GB}$/请求，折合每 token 约 $0.33\ \text{MB}$。这就是长上下文最贵的地方：上下文翻倍，KV 就翻倍。

<sub>![追问](assets/badges/follow.svg)</sub> **换成 MLA（latent 512 + RoPE 64）能省多少？**  
**答：** MLA 每 token 每层只存 512 维 latent 加 64 维 RoPE 键，共 576 个元素： $576 \times 80 \times 2\ \text{B} \approx 90\ \text{KB}$/token，32K 约 3.0GB，只有 GQA 8 组（10.7GB）的 $1/3.6$；若和同尺寸 MHA（64 头 × 128 维，每 token 每层 16384 个元素）比，约是它的 $1/28$。DeepSeek 按 128 头算的 MHA 基线是 32768 个元素，对应约 $1/57$。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q4"></a>

### Q4. 【高频】推理时显存都被什么占了？为什么 vLLM 一启动 nvidia-smi 就显示 90%？

**答：** 四块：权重、KV Cache 池、激活与临时 workspace、CUDA Graph 与通信缓冲。vLLM 默认 gpu_memory_utilization=0.9，启动时就把「除权重和运行时之外的剩余显存」几乎全部预分配成 KV block pool，空闲块也占着显存，所以 nvidia-smi 看起来一上来就 90%。这不是泄漏，而是用预分配换「运行时不碎片、不 OOM」。

<sub>![追问](assets/badges/follow.svg)</sub> **怎么估算能开多大并发？**  
**答：** 先算可用 KV 显存 $M_{\text{kv}} = M_{\text{total}} \times \text{utilization} - M_{\text{weights}} - M_{\text{runtime}}$，再除以单请求 KV（按平均上下文长度算），得到可同时驻留的序列数；再乘每条序列的 decode 吞吐，就是服务的吞吐上限。上下文越长并发越低，所以长上下文要配 KV 量化、offload 或前缀复用。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么 70B 推理至少 2 张 80GB 卡？TP=2 后每卡还剩多少？**  
**答：** BF16 权重就要 140GB，单卡 80GB 直接放不下。TP=2 后每卡权重 70GB，KV 头按头切（GQA 8 组能被 2 整除），只剩 5–8GB 留给 KV、激活和 CUDA Graph，只能开较小 batch 与上下文；生产上更常用 TP=4/8 或 FP8 量化。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q5"></a>

### Q5. 【必考】batch=1、seq=2048 时，prefill 和 decode 各自慢在哪？用 roofline 解释。

**答：** roofline 的拐点算术强度 $= \text{peak compute} / \text{bandwidth} \approx 990\ \text{TFLOPS} / 3.35\ \text{TB/s} \approx 295\ \text{FLOPs/Byte}$。prefill 一次算 2048 个 token，矩阵乘的 M 维大、权重复用充分，算术强度远高于拐点，是算力受限，慢在算力与 kernel 效率；decode 每步只算 1 个 token，每读一个 BF16 权重（2 字节）只做 2 次 FLOP，强度约 1，是带宽受限——70B 权重 140GB 在 3.35TB/s 下理论就要 42ms/token，单请求上限约 24 tok/s。

<sub>![追问](assets/badges/follow.svg)</sub> **decode 要 batch 多大才能把算力用起来？**  
**答：** 把 decode 的算术强度从 1 拉到拐点 295，batch 要到约 300（还没算读 KV 的流量，计入后阈值更大）。单请求远到不了，所以在线服务靠 continuous batching 把几十上百个请求拼在一起，把「读一次权重」摊给多个请求。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q6"></a>

### Q6. 【高频】激活显存怎么估？为什么它随 batch 和序列长度增长得这么快？

**答：** 每层激活约 $34 \cdot s \cdot b \cdot h + 5 \cdot a \cdot s^2 \cdot b$ 字节：前者是逐 token 的中间量，随 $s \cdot b \cdot h$ 线性长；后者是注意力里的 $s \times s$ 分数矩阵，随序列长度平方长。以 70B、 $h=8192$、 $s=4096$、 $b=1$、80 层粗估，仅线性项就约 91GB，所以长序列训练必须上 activation checkpointing 或 selective recompute，把存激活换成重算。

<sub>![追问](assets/badges/follow.svg)</sub> **logits 为什么也会 OOM？**  
**答：** logits 形状是 batch × seq × vocab，BF16 下 $1 \times 8192 \times 128\text{K} \times 2\ \text{B} \approx 2\ \text{GB}$，后面还有 softmax 与交叉熵的中间量。长序列、大词表时用 chunked cross-entropy 分块算 loss，或 fused linear cross-entropy 直接融合，避免物化完整 logits。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q7"></a>

### Q7. 【进阶】一个 8 卡节点、每卡 80GB，用 ZeRO-3 加激活重计算最多能训多大 dense 模型？

**答：** 先算每参数静态状态：ZeRO-3 下 $16\ \text{B} \div 8 = 2\ \text{B}$；每卡 80GB 先扣掉约 8GB 的 CUDA context、通信缓冲等运行时开销，按 72GB 可用估， $8 \times 72\ \text{GB} \approx 576\ \text{GB}$；再扣激活、通信缓冲与碎片，按 400GB 算，理论上限约 200B 参数。但这是把显存吃满的极限，实际 70B–130B 更现实：参数越大，单层 all-gather 越重、通信越难隐藏。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 8 卡 ZeRO-3 训大模型常卡在通信？**  
**答：** ZeRO-3 每层前向要 all-gather 全部参数、反向再 all-gather 一次并 reduce-scatter 梯度，通信量约参数量的 3 倍；8 卡虽在 NVLink 域内，但小 batch 时每层计算很短，通信占比高又位于关键路径，MFU 明显下降。缓解靠增大 batch、用 FSDP 的 prefetch 提前拉下一层参数，或改成 HSDP 把分片限制在机内。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q8"></a>

### Q8. 【必考】MFU 怎么算？为什么常见只有 35%–50%？

**答：** $\text{MFU} = \text{throughput} \times 6N / \text{peak FLOPs}$，即「实际每秒做的训练 FLOPs」占硬件峰值的比例。常见只有 35%–50%，因为峰值是理想 GEMM 的稠密算力，而真实训练里还有：流水线气泡、通信等待（DP all-reduce、EP all-to-all、TP all-reduce）、显存与调度导致的低占用、非 GEMM 算子（LayerNorm、softmax、激活）、激活重计算带来的额外前向，以及数值与 kernel 效率损失。

<sub>![追问](assets/badges/follow.svg)</sub> **MFU 和 HFU 的区别？**  
**答：** MFU 按「理论必需的 $6ND$」算，HFU 按「硬件实际执行的 FLOPs」算，把重计算也算进去，所以 HFU 总大于 MFU。重计算越多两者差得越大；面试里说「MFU 40%」时最好补一句是否含重计算，避免口径打架。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="s2"></a>

## 二、并行策略与分布式训练（Q9–Q19）

<a id="q9"></a>

### Q9. 【必考】DP、TP、PP、ZeRO 各切什么、通信什么、适合什么规模？

**答：** 记四句话：DP 切数据（每卡一份模型、不同 batch，反向 all-reduce 梯度）；TP 切层内矩阵（MLP/Attention 的权重按行或列切，每层 2 次 all-reduce，通信最频繁，适合机内 NVLink）；PP 切层（不同 stage 放不同卡，只传激活，点对点通信，靠微批填气泡）；ZeRO 是 DP 的省显存版（把优化器状态、梯度、参数切到各卡，用 all-gather/reduce-scatter 换显存）。规模上：单机 8 卡内用 TP+DP，跨机用 PP/EP/DP，超大模型用 3D 并行（TP×PP×DP）。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 TP 不跨机、PP 可以跨机？**  
**答：** TP 每层 2 次 all-reduce，消息小、次数多、卡在关键路径，跨机 IB 的带宽和延迟都扛不住；PP 只在 stage 边界传一次激活，通信量小、频率低，跨机也能接受。所以「机内 TP、机间 PP/DP」是常见排布。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q10"></a>

### Q10. 【必考】TP 的列并行与行并行怎么切？为什么每层需要 2 次 all-reduce？

**答：** MLP 第一层按输出维列切：每卡拿到 $W_1$ 的一部分列，算出部分激活，不需要通信；第二层按输入维行切：每卡拿 $W_2$ 的一部分行，得到部分和，需要一次 all-reduce 求和。Attention 同理：QKV 投影按头列切，输出投影按输入维行切，再一次 all-reduce。所以每个 Transformer block 共 2 次 all-reduce。

<sub>![追问](assets/badges/follow.svg)</sub> **TP 为什么通常限制在单机 8 卡内？**  
**答：** 每层 2 次 all-reduce 都在关键路径上，对延迟和带宽极其敏感；机内 NVLink 单向约 450GB/s、延迟微秒级，跨机 IB 400G 单向只有约 50GB/s、延迟高一个量级，TP 跨机后通信很快压过计算、MFU 断崖下跌。所以 TP 一般不超过 8 卡（正好一个 NVLink 域），跨机扩展交给 DP、PP 或 CP。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q11"></a>

### Q11. 【进阶】SP（序列并行）与 CP（上下文并行）有什么区别？Megatron 的 SP 到底省了什么？

**答：** TP 把每个 token 的 hidden 切到组内各卡，但 LayerNorm、Dropout 这类逐 token 算子会重复算，激活仍是完整序列；Megatron 的 SP 把序列维也切到 TP 组内，LayerNorm 前后的激活按序列分片，同时把 TP 的 AllReduce 换成 AllGather + ReduceScatter，激活显存再降 TP 倍、通信量不增加。CP（Ring Attention / Ulysses）是另一回事：把长序列按 token 切到不同卡，各自算局部 attention 再交换 KV，用来解决「单卡放不下超长序列」。一句话：SP 治 TP 的激活冗余，CP 扩超长序列的显存与算力。

<sub>![追问](assets/badges/follow.svg)</sub> **SP 为什么要把 AllReduce 改成 AllGather + ReduceScatter？**  
**答：** SP 下输入已按序列切分，前向用 AllGather 收齐、反向用 ReduceScatter 汇总梯度，通信总量与 AllReduce 相当，但每个 rank 不再需要持有完整激活，且正好与 TP 的列并行、行并行衔接，省显存不涨通信。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **CP 和 TP 能同时用吗？**  
**答：** 能，而且长上下文常必须一起用：TP 切 hidden、CP 切序列，两者正交，例如 TP=8（机内）× CP=8（跨机）× DP。代价是 CP 的通信发生在 attention 内部（每层 KV 的 ring 传递或 all-to-all），与 TP 的 all-reduce 叠加后可能超过计算，需要把通信与 softmax 计算重叠起来。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q12"></a>

### Q12. 【必考】PP 的气泡怎么算？1F1B 为什么能省显存？

**答：** 气泡比例约 $\dfrac{p-1}{m+p-1}$， $p$ 是流水线阶段数、 $m$ 是微批数：阶段越多、微批越少，气泡越大。1F1B 在 warmup 之后每做一个前向就做一个反向，在途激活从 $O(m)$ 降到 $O(p)$，气泡不变；interleaved 1F1B 把每卡拆成多个虚拟 stage，气泡进一步下降但通信次数增加。经验上 $m$ 取 $4p$ 左右能把气泡压到 10% 以内。

<sub>![追问](assets/badges/follow.svg)</sub> **zero-bubble 怎么做到近乎零气泡？**  
**答：** 把反向拆成算输入梯度的 B 和算权重梯度的 W：W 不依赖前一层的梯度，可以延后塞进气泡里做；配合重排调度与权重梯度累积，理想情况下气泡趋近于零，代价是显存略增与实现复杂。DeepSeek 的 DualPipe 是另一种思路：双向流水线，从两端同时喂数据，并把前反向计算与 all-to-all 通信重叠。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q13"></a>

### Q13. 【必考】ZeRO-1/2/3 的显存与通信如何权衡？为什么 ZeRO-3 常更慢？

**答：** 显存：ZeRO-1 切优化器状态（ $4 + 12/N$）、ZeRO-2 再切梯度（ $2 + 12/N$）、ZeRO-3 连参数也切（ $16/N$）。通信：ZeRO-1 和 ZeRO-2 的通信量与普通 DP 相当（一次 reduce-scatter）；ZeRO-3 每次前向都要 all-gather 参数、反向再 all-gather 并 reduce-scatter，通信量约 3 倍参数量，且在前向关键路径上，小 batch 时很难隐藏，所以常更慢。实践：显存放得下就用 ZeRO-1/2，放不下才用 ZeRO-3/FSDP，并靠增大 batch 与 prefetch 掩盖通信。

<sub>![追问](assets/badges/follow.svg)</sub> **ZeRO-3 和 FSDP 是什么关系？**  
**答：** 思路相同（参数、梯度、优化器状态全分片，用前 all-gather、用完释放），FSDP 是 PyTorch 原生实现并做成了「按 module 包装、逐层拉取与释放」的工程版；FSDP2 进一步改成按参数分片（DTensor），支持更灵活的组合与更低的通信。选型看生态：Megatron 系用 ZeRO，PyTorch 系用 FSDP。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q14"></a>

### Q14. 【高频】FSDP 的 wrap 策略与 prefetch 怎么调？

**答：** FSDP 以 wrap 为单位做 all-gather 与释放：wrap 太细（每个 Linear 一层）通信次数爆炸，太粗（整个模型一层）峰值显存又压不下来，通常按 Transformer block 包一层，必要时把大块再拆。prefetch 让「下一层的 all-gather」和「当前层计算」重叠，forward_prefetch 与 backward_prefetch 要配合网络与显存调：开太早会提前占显存，开太晚遮不住通信。常用组合：wrap 到 block 级 + forward prefetch + 适度增大 batch，并用 torch.compile 降 CPU 开销。

<sub>![追问](assets/badges/follow.svg)</sub> **FSDP 和 TP 怎么选？**  
**答：** TP 切的是层内矩阵，通信频繁、适合机内，能把单层显存和计算都摊薄，但超过 8 卡收益骤降；FSDP 切的是参数与状态，通信量随层大小走、可用 prefetch 掩盖，适合跨机扩展。大模型常规做法是「机内 TP + 机间 FSDP/ZeRO + PP」，即 3D 并行。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q15"></a>

### Q15. 【高频】梯度累积与 PP 的 micro-batch 有什么区别？全局 batch 怎么换算？

**答：** 两者都靠「把大 batch 拆小」省显存，但机制不同：梯度累积是把 $K$ 个 micro-batch 顺序前向反向、梯度相加后再更新一次，不切模型；PP 的 micro-batch 是流水线的调度单位，把 $m$ 个 micro-batch 分给 $p$ 个 stage 填气泡，本身不改变单卡上的 batch。全局 batch $B_{\text{global}} = \text{micro-batch} \times \text{DP} \times \text{grad accum}$；在 PP 下，若每个 stage 上的 micro-batch 数就是 $m$，换算时要把它算进 grad accum 的口径里，避免重复乘。

<sub>![追问](assets/badges/follow.svg)</sub> **梯度累积会影响训练效果吗？**  
**答：** 数学上等价于大 batch，但要注意 BatchNorm（LLM 用 LayerNorm/RMSNorm 无此问题）、学习率要按等效 batch 调、以及梯度累积期间不能更新优化器；另外 gradient checkpointing 与累积叠加时显存更省，但重算开销也叠加。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q16"></a>

### Q16. 【高频】混合精度训练为什么需要 FP32 主权重？loss scaling 怎么工作？

**答：** BF16/FP16 只有 7/10 位尾数，参数更新量常常小于表示精度（例如 $1 + 10^{-5}$ 在 FP16 里还是 1），直接更新会把小梯度吞掉；所以用 FP32 保存一份主权重，更新在 FP32 里做，前反向再用 BF16/FP16 的副本，这就是「主权重」。FP16 的指数范围窄（最小正规数约 $6 \times 10^{-5}$），小梯度会下溢成 0，loss scaling 先把 loss 乘一个大系数 $S$（如 $2^{16}$），反向梯度同比例放大，更新前再除回去；若出现 inf/nan 就跳过这步并调小 $S$。BF16 指数范围与 FP32 相同，一般不需要 loss scaling。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么现在 BF16 比 FP16 更常用？**  
**答：** BF16 指数位和 FP32 一样多（8 位），动态范围大、不容易上溢下溢，不需要 loss scaling；代价是尾数少（7 位），精度略低但训练足够。FP16 精度更高但要 loss scaling，在混合精度训练里更麻烦。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q17"></a>

### Q17. 【高频】MoE 训练的并行怎么组织？为什么需要 EP 加 all-to-all？

**答：** 稠密模型 TP 切每个专家的矩阵，MoE 专家太多（几百个）再逐个 TP 不现实，所以把专家分到不同卡上，这就是 EP（Expert Parallel）：每张卡只放一部分专家，token 经 router 选完专家后，用 all-to-all 把 token 发到对应卡、算完再 all-to-all 收回来。因为每个 token 去的专家不同、通信是「稀疏多对多」，所以必须用 all-to-all 而不是 all-reduce；同时 attention 部分通常仍用 TP，于是形成「TP（attention）+ EP（experts）+ DP（数据）」的组合。

<sub>![追问](assets/badges/follow.svg)</sub> **EP 的通信瓶颈在哪？**  
**答：** all-to-all 的量和「token 数 × top-k × hidden」成正比，跨机走 IB 时带宽有限、延迟敏感；加上专家负载不均会导致某些 rank 成为 straggler。优化靠：DeepEP 这类专门库（NVLink 域内走 NVLink、跨机走 RDMA，支持 FP8 发送）、把 all-to-all 与计算重叠（DualPipe）、EPLB 动态重排专家、以及限制 top-k 与专家粒度。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q18"></a>

### Q18. 【进阶】3D 并行的 rank 排布原则？给一个 1024 卡训 400B 模型的方案。

**答：** 排布原则就一条：把通信最频繁的并行放在最快的链路上。TP 通信最频繁，放机内 NVLink（≤8）；PP 点对点、量小，跨机；DP/EP 的 all-reduce/all-to-all 走跨机 IB。常见顺序：TP 在最内、PP 次之、DP/EP 在最外。1024 卡（128 节点 × 8 卡）训 400B 的一个方案：TP=8（机内）× PP=8（跨机）× DP=16（跨机）= 1024。静态状态 $400 \times 16\ \text{B} = 6.4\ \text{TB}$，三个维度全切后每卡约 $6.4\ \text{TB} / 1024 \approx 6.25\ \text{GB}$，再加激活与通信缓冲余量充足；真正的瓶颈是 PP 气泡与跨机通信，要靠大 micro-batch、DualPipe 类调度与 EP/PP 通信重叠来压。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么不让 DP 最大、PP 最小？**  
**答：** DP 通信是 all-reduce（梯度），虽然可以分桶重叠，但参数/梯度全量通信，跨机压力大；PP 只传激活、量小得多，更适合跨机。所以跨机优先扩 PP（和 EP），机内优先扩 TP，DP 放在最外层且受全局 batch 约束。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q19"></a>

### Q19. 【加分】DualPipe、zero-bubble 这些新流水线调度解决了什么？为什么 2025 年后又火了？

**答：** 它们解决的都是 PP 的气泡与「计算-通信不重叠」：zero-bubble 把反向拆成 B（输入梯度）和 W（权重梯度），把 W 塞进气泡；DualPipe（DeepSeek-V3）用双向流水线从两端同时喂微批，并把前反向计算与 MoE 的 all-to-all 通信重叠，显著压低气泡与通信暴露。2025 年后重新变火，是因为大模型普遍 MoE + 跨机 EP，all-to-all 成了关键路径，而 PP 是把大模型放上多机最省带宽的方式，调度做得好不好直接决定 MFU。

<sub>![追问](assets/badges/follow.svg)</sub> **DualPipe 的代价是什么？**  
**答：** 它需要双向对称的 stage 划分和更多的在途微批，显存压力更大；同时要求 all-to-all 与计算能真正并行（依赖 DeepEP 的低延迟 kernel 与 stream 优先级），实现复杂、调参难，不是拿来就能用。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="s3"></a>

## 三、推理基础与指标（Q20–Q28）

<a id="q20"></a>

### Q20. 【必考】prefill 与 decode 的计算特性差异？为什么一个 compute-bound、一个 memory-bound？

**答：** prefill 一次并行处理整段 prompt，矩阵乘的 M 维是序列长度，权重复用充分，算术强度高，是 compute-bound，指标看 TTFT；decode 每步只算 1 个 token，每步要把全部权重和 KV 读一遍，算术强度约 1 FLOP/Byte，是 memory-bound，指标看 TPOT。两者对硬件的需求相反：prefill 要算力、decode 要带宽，所以最优并行和批处理策略不同，这也是 PD 分离的由来。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 decode 的 batch 越大越划算？**  
**答：** decode 每步读一次权重是固定成本，batch 内所有请求共享这次读取：batch 翻倍计算量翻倍但权重读取不变，算术强度随之上升，直到 KV 读取和算力成为新瓶颈。所以在线服务要尽量把 batch 填满（continuous batching），而单请求延迟（TPOT）又限制 batch 上限，这就是吞吐与延迟的权衡。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q21"></a>

### Q21. 【必考】TTFT、TPOT、ITL、throughput、goodput 的定义与关系？

**答：** TTFT（首 token 延迟）从请求到第一个 token 返回，主要受 prefill 与排队影响；TPOT（每输出 token 时间） $= \dfrac{\text{total latency} - \text{TTFT}}{\text{output tokens} - 1}$，衡量 decode 速度；ITL 是相邻两个 token 的间隔，流式输出时更细粒度；throughput 是系统每秒产出的 token 数（或请求数）；goodput 是「满足 SLO 的有效吞吐」，超时或超 TPOT 的请求不计。关系：吞吐靠大 batch 换，TTFT/TPOT 随 batch 增大而变差，SLO 就是那条不能越过的线。

<sub>![追问](assets/badges/follow.svg)</sub> **P99 的 TPOT 为什么会突然飙升？**  
**答：** 常见原因：新请求的 prefill 插进 batch 把这一拍拉长（chunked prefill 可缓解）、长请求占满 KV 触发抢占重算、batch 内序列长度差异大、以及显存压力下的 offload。看指标时要同时看 batch 内 token 数与抢占次数。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q22"></a>

### Q22. 【必考】PagedAttention 解决什么问题？block table 怎么工作？

**答：** 朴素做法按最大长度给每个请求预留连续 KV，内部碎片大（论文里浪费 60%–80%）；PagedAttention 把 KV 切成固定大小的 block（vLLM 默认 16 token），按需分配、物理上可不连续，每个序列维护一张 block table 记录「逻辑块 → 物理块」，attention kernel 按表 gather。这样显存浪费降到 4% 以下，还能做前缀共享（多个序列指向同一物理块，写时复制）。

<sub>![追问](assets/badges/follow.svg)</sub> **block 大小怎么选？**  
**答：** 太小（如 4）block table 大、寻址开销高；太大（如 128）内部碎片多、共享粒度粗。16 是常用折中；长上下文与 MLA 场景会按 kernel 的 tile 大小调，例如 64。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q23"></a>

### Q23. 【高频】vLLM、SGLang、TensorRT-LLM 的核心差异是什么？

**答：** vLLM 是开源生态最广的通用引擎：PagedAttention、continuous batching、前缀缓存、V1 架构（统一调度、overlap scheduling、piecewise CUDA Graph）；SGLang 以 RadixAttention（基数树前缀缓存）和前端 DSL 起家，调度上最早做 overlap、chunked prefill、跳转解码，对 MoE 大 EP 与 PD 分离支持积极；TensorRT-LLM 是 NVIDIA 的编译式方案：把模型编译成 engine，kernel 与图优化最深、FP8/FP4 性能最好，但改模型要重编译、生态绑定 NVIDIA。选型：要灵活与社区选 vLLM/SGLang，要极限性能与 NVIDIA 全家桶选 TRT-LLM。

<sub>![追问](assets/badges/follow.svg)</sub> **前缀缓存上 vLLM 和 SGLang 有什么不同？**  
**答：** vLLM 用 block 哈希做前缀匹配（按块粒度）；SGLang 用 radix tree 管理 token 序列前缀，粒度更细、淘汰按 LRU，对多轮对话与 few-shot 复用更友好。两者都支持把命中块直接复用、跳过 prefill。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q24"></a>

### Q24. 【必考】投机解码的原理？加速比公式与失效场景？

**答：** 用一个便宜的小模型（草稿模型）先猜 $k$ 个 token，再用目标模型一次前向并行验证这 $k+1$ 个位置，接受最长匹配前缀、拒绝处重采样；因为验证一次前向的耗时和生成 1 个 token 差不多，所以能加速。设单 token 接受率为 $\alpha$，每次验证的期望接受 token 数约 $\dfrac{1 - \alpha^{k+1}}{1 - \alpha}$；加速比还要除以验证成本（草稿开销与额外计算）。失效场景：目标模型本身很小、batch 很大（decode 已接近算力受限，验证变贵）、草稿与目标分布差太多（接受率低）、输出多样性高（温度高）。

<sub>![追问](assets/badges/follow.svg)</sub> **2025 年后投机解码有哪些新做法？**  
**答：** 一是「自投机」：DeepSeek-V3 的 MTP（多 token 预测）在训练时就加了预测下一 token 的模块，推理时直接当草稿头，省掉单独的小模型；二是 EAGLE/EAGLE-3 这类特征级草稿头，用目标模型的隐层特征预测，接受率明显高于独立小模型；三是 Medusa 的多头并行加树状验证（tree attention），一次验证多条候选路径。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q25"></a>

### Q25. 【必考】prefix caching / prompt caching 的原理与收益边界？

**答：** 把 prompt 前缀算过的 KV 按块缓存下来，下次遇到相同前缀直接复用、跳过这部分 prefill。收益边界看「重复率 × 前缀长度」：system prompt、few-shot 示例、多轮对话历史、Agent 的工具定义都很适合；一次性、彼此无关的请求没有收益。实现要点：按块做链式哈希（父块哈希 + 当前块 token）匹配，命中块要加引用计数防被淘汰，写时复制；收益体现在 TTFT 和 prefill 算力，对 decode 带宽没有帮助。

<sub>![追问](assets/badges/follow.svg)</sub> **多轮对话里前缀缓存为什么容易命中不了？**  
**答：** 因为每轮都会在末尾追加新 token，若缓存按「整段 prompt」存，前缀没变但后缀变了，需要按块或前缀树粒度匹配；另外系统提示里带时间戳、随机 ID，或模板在轮次间变化，都会让哈希从某处开始全部失效。做法是把可变内容放最后、模板固定、按 token 级前缀树管理。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q26"></a>

### Q26. 【高频】推理吞吐与延迟怎么权衡？给定 SLO 怎么选 batch？

**答：** 吞吐随 batch 上升而上升，但 TTFT 与 TPOT 随 batch 上升而变差（排队 + 每步计算变多）；SLO 给出 TTFT 与 TPOT 的上限，要选「在 TPOT 不超 SLO 的前提下尽量大的 batch」。实操：先测单请求的 TPOT 与不同 batch 下的 TPOT 曲线，找到 TPOT 刚好等于 SLO 的拐点 batch，再用排队论（如 M/D/1）留余量；长请求与短请求混跑时用 chunked prefill 和按长度分桶，避免长短互相拖累。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么不能只看平均延迟？**  
**答：** 用户感知是尾延迟（P95/P99），而排队与抢占会让少数请求的延迟远高于平均；平均好看但 P99 超标，线上照样被投诉。所以要按 SLO 看 P99，并在压测里注入长尾请求与突发流量。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q27"></a>

### Q27. 【高频】推理引擎的调度器做什么？chunked prefill 解决什么问题？

**答：** 调度器每个 step 决定「这一拍把哪些请求的哪些 token 放进 batch」：新请求的 prefill、在跑请求的 decode、被抢占请求的重算，都要在 token 预算（受显存与算力限制）内排队；同时管理 KV block 分配、前缀缓存命中、优先级与抢占。chunked prefill 把长 prompt 切成小块，和 decode 混在同一拍里：避免一个大 prefill 独占整拍导致其他请求 TPOT 抖动，把长 prefill 的算力需求摊平，显著改善尾延迟。

<sub>![追问](assets/badges/follow.svg)</sub> **调度里的 token budget 怎么定？**  
**答：** 一拍的总 token 数（prefill token + decode token）决定这拍的计算量，预算是「让单拍时间不超过 TPOT SLO」的经验值；太小则吞吐上不去，太大则 TPOT 抖动。不同引擎叫法不同（vLLM V1 的 token budget、SGLang 的 max_num_batched_tokens），通常几百到几千 token，需要按模型大小与硬件实测。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q28"></a>

### Q28. 【进阶】如何给推理服务做压测与容量规划？

**答：** 三步：①定义负载：输入/输出长度分布（用真实分布而非单一值）、并发或 QPS、突发模式；②测单实例能力：固定模型与并行配置，扫 batch 与并发，记录 TTFT/TPOT/吞吐曲线，找到 SLO 拐点；③算容量：按「目标 QPS × 平均 token / 单实例有效吞吐」算卡数，留 20%–30% 余量给突发与故障，再按 PD 分离拆成 prefill 池与 decode 池分别配。压测工具常用 vLLM benchmark_serving、sglang bench，或用 Locust/k6 回放真实流量。

<sub>![追问](assets/badges/follow.svg)</sub> **压测里最常见的坑是什么？**  
**答：** 用固定长度、无并发的「假负载」，结果和线上差很远；忽略 warmup（CUDA Graph 捕获、kernel 编译、前缀缓存预热）；只看吞吐不看 P99；没把 tokenizer、网络、网关算进去；以及没测故障场景（掉卡、节点重启、缓存失效）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="s4"></a>

## 四、KV Cache 与注意力优化（Q29–Q38）

<a id="q29"></a>

### Q29. 【必考】MHA、MQA、GQA、MLA 的区别？各自 KV Cache 大小怎么比？

**答：** MHA 每个 Q 头都有独立的 K/V 头；MQA 所有 Q 头共享 1 组 K/V（KV 降到 $1/n_h$，效果略降）；GQA 把 Q 头分成 $g$ 组，每组共享一组 K/V（KV 降到 $g/n_h$，是当前主流折中）；MLA 更彻底：把 K、V 联合低秩压缩成一个 latent 向量（512 维）加一个解耦的 RoPE 键（64 维），每 token 每层只存 576 个元素。以 128 头 × 128 维为基线：MHA 每 token 每层 32768 个元素，GQA 8 组 2048，MLA 576，约是它们的 $1/57$ 与 $1/3.6$。

<sub>![追问](assets/badges/follow.svg)</sub> **MLA 为什么能压这么小还不掉点？**  
**答：** 因为 K、V 本来就是低秩的：MLA 在训练时就把 K/V 投影到低维 latent，推理时再把上投影矩阵吸收进 Q 的投影和输出投影（weight absorption），所以只存 latent 就能等价算出 attention；它不是「事后压缩」，而是从训练起就按低秩结构学，所以质量接近甚至超过 MHA。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q30"></a>

### Q30. 【必考】FlashAttention 为什么快？online softmax 怎么推导？

**答：** 朴素 attention 要把 $s \times s$ 的分数矩阵写回 HBM 再读出来做 softmax，慢在访存。FlashAttention 把 Q 分块放进 SRAM/寄存器，沿 K/V 分块流式累加，用 online softmax 边算边更新，从不物化完整矩阵。online softmax：维护每行的 running max $m$、running sum $l$ 与输出累加 $O$；来新块时先更新 $m_{\text{new}} = \max(m, m_{\text{blk}})$，把旧累加按 $\exp(m - m_{\text{new}})$ 缩放，再加新块的贡献，最后除以 $l$。反向时不存 $P$，用保存的 $m$、 $l$ 重算，显存从 $O(s^2)$ 降到 $O(s)$。

<sub>![追问](assets/badges/follow.svg)</sub> **FlashAttention 的 FLOPs 没变少，为什么还快？**  
**答：** 因为它把「访存受限」变成了「算力受限」：省掉的是 HBM 读写（ $s^2$ 矩阵的写与读），增加的是少量重算与 rescale 的 FLOPs；GPU 的算力远多于带宽，所以总时间大幅下降。再加上 causal mask 跳过上三角块，实际计算量还能减半。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q31"></a>

### Q31. 【高频】FlashAttention-2 与 FlashAttention-3 的改进点？

**答：** FA2 主要改并行与调度：沿序列维并行、每个 warp 负责一段行、减少非矩阵乘的 rescale 操作，A100 上达到理论峰值的 60%–70%（论文里比 FA1 快约 2 倍），并支持更大的 head dim。FA3 针对 Hopper：用 TMA 做异步搬运、WGMMA 做矩阵乘、warp specialization 把生产者与消费者分开，并把 softmax 与 MMA 重叠，H100 上能到 700+ TFLOPS（约峰值的 75%），还支持 FP8。

<sub>![追问](assets/badges/follow.svg)</sub> **FA3 为什么只能在 Hopper 上用？**  
**答：** 因为它依赖 Hopper 才有的硬件特性：TMA（异步张量拷贝）、WGMMA（warpgroup 级矩阵乘）、以及新的 warp 调度能力；在 Ampere 上这些指令不存在，只能退回 FA2 的写法。这也是「kernel 与架构强绑定」的典型例子。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q32"></a>

### Q32. 【加分】FlashMLA 是什么？MLA 的 KV 压缩在 kernel 层面怎么落地？

**答：** FlashMLA 是 DeepSeek 开源的 Hopper 上 MLA 解码 kernel。难点是 MLA 的头维是 576（512 latent + 64 RoPE），不是 2 的幂、对不上 128 宽的 tensor core tile；做法是把 512 与 64 两段分开做 MMA，decode 用 split-KV 并行加专门 reduction，prefill 用 FlashAttention 风格分块 online softmax，并针对 Hopper 的 TMA、wgmma 做双缓冲与 warp 分工。它在 H800 上把 decode 的 KV 读取带宽打到约 3TB/s、算力约 580 TFLOPS。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 MLA 推理时可以不物化 K/V？**  
**答：** 分数 $q \cdot k$ 可写成含 $W_{\text{UK}}$ 的形式，把 $W_{\text{UK}}$ 吸收进 $W_Q$ 后直接用 $q' \cdot c_{\text{KV}}$ 计算，V 同理；只有 RoPE 那 64 维要单独拼回，所以显存里只存 latent，kernel 内按需解压到寄存器与 shared memory。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q33"></a>

### Q33. 【高频】RoPE 是什么？长度外推有哪些方法？

**答：** RoPE 把 head_dim 两两配对做二维旋转，旋转角 $\theta_i = \text{pos} / \text{base}^{2i/d}$；因为旋转是正交变换，两个位置的内积只依赖相对位置 $m - n$，所以天然编码相对位置，且可按位置预计算 cos/sin。长度外推（训练 4K 用到 32K/128K）的方法：PI（位置插值，把超出范围的位置线性压缩）、NTK-aware（按频率缩放 base）、YaRN（分频段缩放 + 注意力温度补偿），以及用少量长文本继续训练；工程上还要注意 RoPE 的 base 与 scaling 配置必须与模型权重一致。

<sub>![追问](assets/badges/follow.svg)</sub> **RoPE 的 base 调大有什么用？**  
**答：** base 越大，低频分量变化越慢，同样的位置范围能覆盖更长的相对距离，外推更平滑（Llama-3 把 base 从 10000 提到 500000）；但 base 改了必须用长文本继续训练，否则高频位置编码会失配、短文本效果也会掉。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q34"></a>

### Q34. 【进阶】KV Cache 量化为什么 K 比 V 难？有哪些方法？

**答：** K 上要做点积再做 softmax，量化误差会被放大成注意力分布的偏移（尤其长上下文里小误差会改变 top-k 排序），所以 K 对量化更敏感；V 只做加权求和，误差是线性的、更鲁棒。方法：按 token/按 channel 的分组量化（如 KIVI 的 K 按 channel、V 按 token），对 K 做 outlier 处理或保留高精度通道，FP8 KV（E4M3 + per-head / per-token scale），以及混合精度（K 高精度、V 低精度）。注意量化会改变 kernel 的读取宽度与反量化开销，收益要实测。

<sub>![追问](assets/badges/follow.svg)</sub> **KV 量化在什么场景下收益最大？**  
**答：** 长上下文、大 batch、显存吃紧的场景：KV 从 BF16 降到 FP8 直接省一半显存，还能把 decode 的 KV 读取带宽减半；短上下文小 batch 时权重读取占主导，收益不明显。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q35"></a>

### Q35. 【高频】多轮对话与 Agent 场景 KV Cache 如何复用？有哪些坑？

**答：** 多轮对话中历史 token 的 KV 不变，新的一轮只需算新增部分，所以按块或前缀树缓存历史 KV，下一轮直接命中、只 prefill 新内容。坑：①模板里带时间戳、随机 ID、动态工具列表，会让前缀从那里开始全部失效；②工具调用插入的内容改变了角色序列，缓存要按 token 前缀严格匹配；③长会话的 KV 越积越多，需要淘汰策略（LRU/按块）与容量上限；④多轮并发时同一会话要路由到同一实例或共享缓存池；⑤压缩或摘要历史会改写前缀，缓存全部作废。

<sub>![追问](assets/badges/follow.svg)</sub> **会话很长时怎么控制 KV？**  
**答：** 组合拳：滑动窗口 + attention sink 保头尾、KV 量化、把冷块 offload 到 CPU/SSD（LMCache 类）、对历史做摘要压缩（会改变前缀、需重建缓存），以及把不同会话的 KV 放不同优先级。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q36"></a>

### Q36. 【进阶】长上下文训练中 Ring Attention、Ulysses、CP 怎么选？

**答：** Ring Attention 把序列切成块在卡间环形传递 K/V，每张卡算自己那块 Q 对所有 K/V 的贡献，用 online softmax 累加，通信与计算可以重叠，支持任意长度、不需要头数被整除，但通信轮数多、环上的延迟敏感。Ulysses 用 all-to-all 把「头维」与「序列维」互换：先按头切、每卡拿到完整序列的一段头，算完再换回来，通信次数少，适合长序列且头数足够（head 数 ≥ CP），但要求序列长度能被 CP 整除且显存峰值较高。实践里常混合（USP：内层 Ulysses、外层 Ring），并配合 FA3 或变长 kernel。

<sub>![追问](assets/badges/follow.svg)</sub> **CP 和 SP 是一回事吗？**  
**答：** 不是：SP 是把 TP 区域内的激活按序列切分、解决激活冗余，不改变 attention 的计算方式；CP 是把 attention 本身沿序列切到多卡、各卡只算部分 Q，用来放超长序列。两者可以叠加（SP 在内、CP 在外）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q37"></a>

### Q37. 【进阶】KV Cache 的 offload 与分层缓存（GPU→CPU→SSD）怎么做？LMCache 这类方案解决什么问题？

**答：** 把不活跃请求或冷前缀的 KV 按块换出到 CPU 内存甚至 NVMe，需要时再换回，形成 GPU→CPU→SSD 的分层缓存。要点：①块粒度与 PagedAttention 的 block table 对齐（如 64 token）；②命中优先，用前缀哈希建索引，命中直接复用、免重算 prefill；③传输走 pinned memory + RDMA/GPUDirect，PCIe 4.0 x16 约 25GB/s，搬 1GB KV 约 40ms，只有比重算 prefill 便宜才划算；④淘汰按 LRU 与热度，避免抖动。典型收益是把「长 system prompt + 多轮」的 TTFT 从秒级降到百毫秒级，代价是 CPU 内存容量与带宽成为新瓶颈。

<sub>![追问](assets/badges/follow.svg)</sub> **1TB CPU 内存能存多少 token 的 KV？**  
**答：** 按每块 64 token、80 层、GQA 8 头 × 128 维、BF16，每块约 $64 \times 0.33\ \text{MB} \approx 21\ \text{MB}$，1TB 约 4.8 万块、约 300 万 token；再按 PCIe 25GB/s 的换入换出带宽与目标命中率定预留，通常 CPU 内存按 HBM 的 2–4 倍配置。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q38"></a>

### Q38. 【加分】Attention sink 是什么？为什么长上下文里 KV 驱逐（eviction）会掉点，StreamingLLM 怎么解决？

**答：** 现象：序列开头的几个 token（甚至第一个）会吸收掉大量注意力权重，这就是 attention sink；它像一个「不用看的垃圾桶」，让 softmax 的权重有地方放。若按滑动窗口把开头 KV 驱逐掉，模型失去 sink、注意力分布被强行摊到窗口内的 token 上，困惑度会突然崩掉。StreamingLLM 的做法是保留开头 4 个左右 token 的 KV（sink）加最近窗口，就能在流式场景下稳定生成很长文本。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么会有 sink？**  
**答：** 主流解释是 softmax 必须归一化，当模型想「这一层不看任何位置」时，需要一个可投的弃权票；训练中第一个 token 因为对所有位置都可见，自然承担了这个角色。它也和位置编码、LayerNorm 的数值行为有关，具体机制仍有讨论。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="s5"></a>

## 五、推理引擎与调度（Q39–Q47）

<a id="q39"></a>

### Q39. 【必考】vLLM 由哪些模块组成？一个请求从进入到返回经历什么？

**答：** 模块：API 前端（OpenAI 兼容）→ 引擎（Scheduler + BlockManager/KV 池 + 模型执行器）→ Worker（GPU 上的模型、attention backend、CUDA Graph）→ 采样与 detokenize。请求流程：分词 → 调度器把它排进等待队列 → 分配 KV block，命中前缀缓存则跳过对应 prefill → 组成 batch 执行 prefill → 每步 decode 追加 token 并写 KV → 遇到 EOS、长度上限或停止词结束 → 释放 block（或留给缓存）。V1 架构把调度、KV 管理与模型执行解耦，支持统一 token 预算与 overlap scheduling。

<sub>![追问](assets/badges/follow.svg)</sub> **prefill 和 decode 在同一个 batch 里怎么共存？**  
**答：** 引擎按 token 预算把两者混在一拍：prefill 的 token 多、decode 的 token 少，按预算切块（chunked prefill）后一起送进模型，attention 用 varlen kernel 区分每段序列的 query 长度与 KV 位置，这样既填满算力又不让长 prefill 卡住 decode。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q40"></a>

### Q40. 【必考】continuous batching 在引擎里如何实现？调度每一步做什么？

**答：** 传统静态 batch 要等一整批全部结束才换下一批，短请求被长请求拖住；continuous batching（Orca 提出）是迭代级调度：每个 decode step 结束后，调度器都重新决定下一拍跑哪些请求——完成的踢出、新来的加入、被抢占的放回。每步做四件事：①选请求、算 token 预算；②分配或释放 KV block；③组装输入（位置、block table）；④提交执行并更新状态。因为解码一步一调度，GPU 始终填满，吞吐可提升数倍。

<sub>![追问](assets/badges/follow.svg)</sub> **连续批处理下 prefix 缓存命中怎么处理？**  
**答：** 新请求进来先按块哈希查前缀缓存，命中的块直接引用（引用计数 +1）并跳过对应 token 的 prefill，只算剩余后缀；被淘汰的块引用计数归零后回收。注意命中会改变这一拍的 prefill token 数，调度器要按剩余量算预算。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q41"></a>

### Q41. 【高频】preemption（抢占）是什么？recompute 与 swap 怎么选？

**答：** 显存不够时，调度器必须把某些在跑请求的 KV 释放掉腾地方，这就是抢占。两种方式：swap 把 KV 拷到 CPU 内存，之后拷回来继续；recompute 直接丢弃 KV，恢复时重新 prefill。swap 省算力但吃 PCIe 带宽与 CPU 内存，recompute 省内存但浪费 prefill 算力。vLLM 默认优先 recompute（前缀缓存命中时重算很便宜），显存特别紧张才考虑 swap。减少抢占的办法：按长度分桶、限制最大并发、KV 量化、合理设置 max_num_seqs。

<sub>![追问](assets/badges/follow.svg)</sub> **抢占多了有什么信号？**  
**答：** 指标上能看到 preempted sequences 计数上涨、TTFT/TPOT 尾部变差、GPU 利用率反而下降（重复 prefill）；根因是 KV 池不够或 batch 塞太满，要调 gpu_memory_utilization、max_num_seqs、max_num_batched_tokens，或加卡、量化。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q42"></a>

### Q42. 【高频】CUDA Graph 在推理中怎么用？piecewise CUDA Graph 是什么？

**答：** decode 每步要 launch 几百个小 kernel，CPU launch 开销可达毫秒级、还会造成 GPU 空泡；CUDA Graph 把「一串 kernel + 参数」录成图，之后一次 replay 提交，消除逐 kernel 的 launch 与 Python 调度开销。限制：shape 与显存地址必须固定、图内不能有主机同步或动态分配。推理里 batch 会变，于是用 piecewise CUDA Graph：把「attention 之外」的静态部分（embedding、MLP、norm 等）按 batch 分桶各录一张图，attention 因为 KV 地址与长度动态、单独走 eager，两者拼成一拍。

<sub>![追问](assets/badges/follow.svg)</sub> **CUDA Graph 捕获失败或变慢的常见原因？**  
**答：** 图里有动态 shape、.item() 或同步、显存分配（caching allocator 之外）、或用了不支持的通信与自定义算子；另外分桶太细会占显存、太粗则命中率低；还有图 replay 后不能改权重指针，模型热更新要先销毁重建。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q43"></a>

### Q43. 【高频】推理的 CPU 瓶颈体现在哪？怎么优化？

**答：** 每步 decode 的 CPU 工作：Python 调度循环、组装 batch 与 block table、tokenizer/detokenizer、采样、几百次 kernel launch。小模型或大 batch 时 GPU 很快算完，CPU 跟不上就把 GPU 饿出空泡，表现为 GPU 利用率低、ITL 抖动。优化：CUDA Graph（消 launch）、torch.compile 或把调度与采样下沉到 C++/Rust、异步 detokenize、批量采样、overlap scheduling（让 CPU 调度与 GPU 计算并行）、减少每步的 Python 对象分配。

<sub>![追问](assets/badges/follow.svg)</sub> **怎么判断是不是 CPU 瓶颈？**  
**答：** 用 nsys 看时间线：GPU 上 kernel 之间有大段空隙、CPU 线程在跑 Python/C++ 调度；或用 pidstat 看单核打满；还可以对比「同 batch 下换更大模型」或「关掉 CUDA Graph」的吞吐差异。典型信号：GPU 利用率 30%–50%、ITL 远大于单步计算时间。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q44"></a>

### Q44. 【高频】结构化输出（JSON、正则）如何实现？如何不拖慢 decode？

**答：** 把语法（JSON Schema、正则、CFG）编译成状态机或下推自动机，每步解码前算出「当前状态允许的 token 集合」，把不允许的 logits 置为负无穷再采样；生成一个 token 后状态转移。不拖慢的关键：①语法编译与状态缓存（相同 schema 复用）；②用位掩码在 GPU 上批量 apply，避免 CPU 逐 token 循环；③jump-forward：当某状态只有唯一合法 token 时直接批量填、跳过若干步；④尽量用 xgrammar、outlines、llguidance 这类优化过的库。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么结构化输出有时反而变慢？**  
**答：** 状态机每步要查表算 mask，若在 CPU 上同步做、或 schema 复杂导致状态爆炸，CPU 开销会超过 GPU 计算；另外强制语法会改变 token 分布，可能让模型输出更长或频繁触发回退。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q45"></a>

### Q45. 【进阶】多 LoRA 与多模型服务怎么做？

**答：** 多 LoRA：基座权重共享，每个请求带自己的 adapter；batch 里不同请求用不同 LoRA，靠 S-LoRA、vLLM 的多 LoRA 支持把 adapter 放进显存池、按请求切换（kernel 里对每个 token 用对应 adapter 做低秩增量），比每个租户一份模型省几个数量级显存。多模型：按模型分实例或分池，或同一实例多模型分时复用；路由层按模型 ID 分发，配合 LRU 卸载冷模型、热模型常驻。注意 adapter 的 rank 与目标层不同会影响 kernel 与 batch 组装。

<sub>![追问](assets/badges/follow.svg)</sub> **LoRA 在 batch 里混跑要注意什么？**  
**答：** 同一 batch 内不同请求的 adapter 不同，需要 kernel 支持「按 token 选 adapter」（否则只能把同 adapter 的请求凑一批）；还要算 adapter 的显存占用、加载卸载开销，以及 merge 与不 merge 的取舍（merge 后零开销但不能动态切换）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q46"></a>

### Q46. 【进阶】PD 分离里 KV 怎么从 Prefill 节点传到 Decode 节点？带宽怎么估？

**答：** prefill 节点算完把 KV 块通过 RDMA 直传到 decode 节点的显存（GPUDirect RDMA），或先落到共享池（CPU 内存或 NVMe）再由 decode 拉取；库层用 NIXL、Mooncake Transfer Engine、LMCache 这类做后端抽象、多网卡聚合与完成通知。带宽估算：每请求 KV $= 2 \times \text{layers} \times H_{\text{kv}} \times d_{\text{head}} \times \text{input len} \times \text{bytes}$。例：80 层、GQA 8 头 × 128 维、BF16、8K 输入约 2.68GB；200Gb/s 网卡理论 25GB/s、实测约 20GB/s，单请求约 130ms。传输时间要和 decode 时间比：输出越长摊得越薄，长输入短输出时占比高，要靠多网卡并发、分层传输（先传首层让 decode 尽早开跑）与计算重叠来掩盖。

<sub>![追问](assets/badges/follow.svg)</sub> **PD 分离为什么能提升吞吐？**  
**答：** prefill 是算力受限、decode 是带宽受限，混在一起时最优 batch 与并行策略互相打架；拆开后各自按需扩缩（prefill 池吃算力、decode 池吃带宽），互不抢占，TTFT 与 TPOT 都能更稳。代价是 KV 传输与两套池的调度复杂度。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q47"></a>

### Q47. 【加分】推理引擎里的 overlap scheduling（计算与调度重叠）是什么？为什么 vLLM V1 和 SGLang 都强调它？

**答：** decode 每步 GPU 算得很快，CPU 调度（选 batch、分块、组装输入、提交）却可能比 GPU 还慢；overlap scheduling 让「第 $i$ 步的 GPU 执行」与「第 $i+1$ 步的 CPU 调度」并行：GPU 在跑当前 batch 时，CPU 已经在准备下一拍的元数据，等 GPU 空闲立刻提交。vLLM V1 把调度与执行解耦、SGLang 用 overlap mode，都是为了把 CPU 开销从关键路径上拿掉，小 batch 或小模型时吞吐提升尤其明显。

<sub>![追问](assets/badges/follow.svg)</sub> **overlap 会不会破坏正确性？**  
**答：** 要处理依赖：下一拍的调度不能假设上一拍的输出已经写回（比如采样结果、KV 写入），所以要把「需要同步的信息」显式传递或延迟一步；另外取消或抢占请求时要等 GPU 侧确认。实现里靠 event、stream 同步与状态机保证。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="s6"></a>

## 六、量化与低精度（Q48–Q54）

<a id="q48"></a>

### Q48. 【必考】量化有哪些路线？PTQ 与 QAT 的区别？

**答：** 按精度分：W8A16、W4A16（只压权重，decode 带宽敏感最常用）、W8A8（INT8/FP8 权重与激活都压，prefill 算力也受益）、W4A8/W4A4、FP4 等；按方法分：PTQ（训练后量化，用校准数据统计 scale，成本低、主流）与 QAT（量化感知训练，训练时插入伪量化，精度最好但贵）；按粒度分 per-tensor、per-channel、per-group（如 group size 128），以及对称与非对称。工程选型：先看硬件支持哪种 kernel（INT4/FP8/FP4），再看精度回归，最后看是否真省显存与带宽。

<sub>![追问](assets/badges/follow.svg)</sub> **W4A16 为什么能加速 decode？**  
**答：** decode 是带宽受限，W4A16 把权重从 2 字节压到 0.5 字节，读取量降到 1/4，理论上限吞吐接近 4 倍（实际受 KV 与激活读取、反量化开销限制）；prefill 是算力受限，权重压缩收益小，所以 W4A16 主要用在 decode 与显存受限的场景。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q49"></a>

### Q49. 【必考】GPTQ 与 AWQ 的原理区别？

**答：** GPTQ 是逐层的误差补偿：用校准数据的 Hessian（ $H = 2XX^T$）近似，按列量化权重，并把当前列的量化误差按 Hessian 逆补偿到还没量化的列上，让整层输出误差最小；它是 OBQ 的高效工程化，INT4 group 128 常见。AWQ 是激活感知：观察到 1% 的显著通道（激活值大）决定精度，于是给这些通道乘一个 per-channel 缩放 $s$（把显著权重放大、激活缩小）再量化权重，保护显著通道；它不需要反向传播，靠激活统计量找显著通道。一句话：GPTQ 靠二阶误差补偿，AWQ 靠激活感知的通道缩放。

<sub>![追问](assets/badges/follow.svg)</sub> **两者怎么选？**  
**答：** 一般 AWQ 在指令模型上精度更稳、实现简单、对 kernel 友好；GPTQ 在部分模型上困惑度更低、生态成熟（AutoGPTQ、GPTQModel）。最终以任务评测为准，同时看 kernel 支持（Marlin 对 AWQ 与 GPTQ 的 4-bit 都有优化）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q50"></a>

### Q50. 【必考】SmoothQuant 解决什么问题？

**答：** INT8 量化同时压权重和激活（W8A8），难点是激活里有少量极大值（outlier），per-tensor scale 会被这些 outlier 拉大，导致其他通道精度崩掉。SmoothQuant 用一个 per-channel 缩放把「激活的量化难度」迁移到权重： $Y = (X \cdot \mathrm{diag}(s)^{-1})(\mathrm{diag}(s) \cdot W)$，取 $s_j = \max(|X_j|)^{\alpha} / \max(|W_j|)^{1-\alpha}$（ $\alpha = 0.5$），让激活和权重的动态范围都更平滑，从而能 per-tensor 做 W8A8。

<sub>![追问](assets/badges/follow.svg)</sub> **SmoothQuant 和 AWQ 的区别？**  
**答：** SmoothQuant 是 W8A8（权重和激活都 INT8）、靠缩放把激活 outlier 迁到权重；AWQ 是 W4A16（只量化权重）、靠缩放保护显著权重通道。目标不同：前者省算力也省显存，后者主要省显存与带宽。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q51"></a>

### Q51. 【必考】FP8 的 E4M3 与 E5M2 怎么选？per-tensor 与 per-block scaling 差别？

**答：** FP8 两种格式：E4M3（4 位指数、3 位尾数，最大 448，精度高、范围小）和 E5M2（5 位指数、2 位尾数，最大 57344，范围大、精度低）。惯例：前向的权重与激活用 E4M3，反向的梯度用 E5M2（梯度动态范围大）；权重与激活的 scale 用 per-tensor 或 per-block（如 $128 \times 128$），梯度用 per-tensor 或 per-channel。per-block scaling 比 per-tensor 更贴合局部数值分布、精度更好（DeepSeek-V3 的 FP8 训练就用 $128 \times 128$ 块缩放），代价是 scale 的存储与反量化开销略增。

<sub>![追问](assets/badges/follow.svg)</sub> **FP8 训练为什么难？**  
**答：** 要处理精度敏感算子：softmax、LayerNorm、loss、累加器必须保持 FP32；激活的 outlier 与梯度下溢要靠 scaling 和 per-block 量化；还要硬件支持 FP8 tensor core（Hopper 起）。DeepSeek-V3 的经验是「细粒度缩放 + 高精度累加 + 敏感算子保高精度」。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q52"></a>

### Q52. 【高频】INT4 与 FP4 量化的难点与缓解手段？

**答：** 难点：①4 位只有 16 个取值，权重与激活的分布尾部会被截断，误差大；②量化误差在长序列与深层会累积；③outlier 让 per-tensor 不可行，必须 per-group（INT4 常见 group 128）或 per-block；④kernel 支持少、反量化开销大。缓解：分组缩放（group size 32/64/128）、非对称量化或加零点、保留部分通道高精度（混合精度）、激活用 FP8 而权重用 FP4（W4A8）、GPTQ/AWQ 类误差补偿、QAT 微调。FP4 方面：NVFP4 用 E2M1 + 每 16 元素一个 FP8（E4M3）scale + 每张量一个 FP32 scale，MXFP4 用 E2M1 + 每 32 元素一个 E8M0 共享指数 scale，都比 INT4 更贴近小数值分布、更易做硬件加速。

<sub>![追问](assets/badges/follow.svg)</sub> **FP4 能用于训练吗？**  
**答：** 目前主要在推理（权重与激活）与部分训练实验里用：训练对梯度精度更敏感，通常需要 FP8/FP16 混合、随机舍入（stochastic rounding）与更高的 block scale 精度，工程上仍以 FP8 训练为主、FP4 推理先行。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q53"></a>

### Q53. 【高频】量化模型为什么有时比 BF16 更慢？

**答：** 常见原因：①没有对应 kernel：权重是 INT4 但走的是「反量化成 FP16 再算」的慢路径，或 batch/shape 不匹配导致 fallback；②decode 小 batch 时反量化与访存不占优，kernel launch 开销占比高；③group size 太小导致 dequant 的 scale 读取与计算增多；④权重打包格式（交错排布）与硬件 tile 不匹配，tensor core 利用率低；⑤部分层（如 lm_head、embedding）仍保留高精度，收益被摊薄；⑥量化后模型输出变长（质量下降导致重复、啰嗦），端到端 token 数变多反而更慢。

<sub>![追问](assets/badges/follow.svg)</sub> **怎么判断该不该上量化？**  
**答：** 先看瓶颈：decode 带宽受限、显存不足时量化收益大；prefill 算力受限时 W4A16 基本没收益。再测 kernel：同 batch 下对比 BF16 与量化版本的 TPOT、吞吐、显存，并做精度回归；最后看端到端（含输出长度变化）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q54"></a>

### Q54. 【加分】量化 kernel 为什么对 group size、打包格式这么敏感？Marlin、CUTLASS、Triton 怎么选？

**答：** 4-bit 权重在显存里是打包存的（如 8 个 INT4 塞进一个 32 位字），tensor core 的 MMA 要求特定布局与对齐（128 位向量加载、shared memory swizzle、K 维 16 的倍数）；group size 决定每个 scale 覆盖多少元素，太小则 scale 读取与反量化指令占比高、shared memory 放不下，太大则精度差。Marlin 是 NVIDIA 针对 Ampere/Hopper 的 FP16×INT4 权重专用 kernel，把反量化融进 MMA 的流水里、大 batch 利用率高；CUTLASS 提供 FP8/INT4/FP4 的通用模板与 grouped GEMM，性能接近手写；Triton 开发快、易 autotune，但极致性能通常比 CUTLASS/Marlin 差 10%–30%，适合快速验证与自定义算子。

<sub>![追问](assets/badges/follow.svg)</sub> **group size 128 和 64 怎么选？**  
**答：** 64 精度更好但 scale 数量翻倍、kernel 更慢；128 是精度与速度的常见折中；低于 32 基本不划算。还要看权重分布与是否有 outlier 通道。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="s7"></a>

## 七、MoE、稀疏与长上下文（Q55–Q66）

<a id="q55"></a>

### Q55. 【必考】MoE 的基本结构？总参数量与激活参数量的关系？

**答：** MoE 把 Transformer 的 FFN 换成多个专家（expert）加一个 router：每个 token 经 router 打分，只激活 top-k 个专家（再加共享专家），所以总参数量很大、单 token 只算一小部分。例：DeepSeek-V3 总参数 671B、激活 37B，61 层、256 个路由专家 + 1 个共享专家、top-8，专家是细粒度的（每个专家较窄）。关系：激活参数 ≈ 注意力与共享部分 + top-k × 单专家参数，总参数 ≈ 全部专家之和；推理显存按总参数算、算力按激活参数算，这就是 MoE「省算力不省显存」的本质。

<sub>![追问](assets/badges/follow.svg)</sub> **MoE 为什么比同等激活量的稠密模型强？**  
**答：** 在同样算力预算下，MoE 用更多参数存知识、用路由做「按需取用」，容量大、专业化强；代价是显存占用大、训练与推理的通信复杂（EP all-to-all）、负载均衡难做。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q56"></a>

### Q56. 【必考】MoE 的负载均衡怎么做？aux loss 与 aux-loss-free 的区别？

**答：** 不加约束时 router 会塌缩到少数专家（富者愈富），导致多数专家闲置、部分 rank 过载。做法分两类：①aux loss（Switch Transformer）：加一个辅助损失，惩罚「路由概率之和」与「实际分配 token 数」的不均衡，用系数平衡主 loss 与均衡；②aux-loss-free（DeepSeek-V3）：不用辅助损失，而是给每个专家维护一个 bias，只加在「选 top-k」的打分上（不影响最终权重），训练中按专家负载偏差动态调 bias，把负载拉平。后者避免了 aux loss 对模型效果的干扰。

<sub>![追问](assets/badges/follow.svg)</sub> **除了 loss，还有哪些均衡手段？**  
**答：** 容量因子与 token dropping（超容量就丢或重排）、专家并行时的负载感知路由、推理侧的 EPLB 动态重排与冗余专家，以及更细粒度的专家（专家多、每个小，负载更平滑）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q57"></a>

### Q57. 【高频】MoE 的 all-to-all 通信量怎么算？如何优化？

**答：** 每层 EP 的 all-to-all 分 dispatch（把 token 发给目标专家）与 combine（把结果收回）两次；每卡发送量约 $\dfrac{T \cdot k}{EP} \cdot h \cdot \text{bytes}$（ $T$ 是 token 数、 $k$ 是 top-k、 $h$ 是 hidden），一层的总流量是它的 2 倍（dispatch + combine），再乘以层数。优化：①EP 放机内 NVLink 域，跨机用 DeepEP 的低延迟 kernel 与 RDMA；②用 FP8 发送（DeepEP 支持）；③把 all-to-all 与计算重叠（DualPipe、DeepEP hook）；④减少 token 数（增大微批效率、避免重复路由）；⑤限制 top-k 或合并专家。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 MoE 推理比训练更怕 all-to-all？**  
**答：** decode 每步只有很少 token（batch 小），all-to-all 的消息小、延迟占比高，而计算又很短，通信容易暴露在关键路径上；所以推理侧的 MoE 要用低延迟 kernel、EP 放在机内，并把 attention 与 expert 的并行方式分开（attention DP、expert EP）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q58"></a>

### Q58. 【必考】DeepSeek-V3 的 MLA 是什么？为什么能压缩 KV Cache？

**答：** MLA（Multi-head Latent Attention）把 K、V 联合低秩压缩为 latent $c$（512 维）加 RoPE 键 $k_{\text{pe}}$（64 维）。推理时只缓存 $c$ 与 $k_{\text{pe}}$，通过矩阵吸收把 $W_{\text{UK}}$ 并入 $W_Q$、 $W_{\text{UV}}$ 并入输出投影，无需还原 K/V。KV Cache 从 MHA 的 $2 \cdot n_h \cdot d_h$ 降到每 token 每层 576 个元素：按 DeepSeek 的 128 头 × 128 维基线，MHA 为 32768、GQA 8 组为 2048，MLA 约为它们的 $1/57$ 与 $1/3.6$，效果接近 MHA。

<sub>![追问](assets/badges/follow.svg)</sub> **MLA 的代价是什么？**  
**答：** decode 需要先做 latent 上投影或矩阵吸收后的额外矩阵乘，计算比 GQA 复杂；latent 布局不适配标准 paged attention，需要 FlashMLA 这类专门 kernel；TP 时 latent 需要复制或按维度切分（工程上更常用 attention DP，或按 Q 头切、复制 latent），复杂度更高。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q59"></a>

### Q59. 【高频】DeepSeek-V3 的 FP8 训练是怎么做的？

**答：** 主体矩阵乘（GEMM）用 FP8：激活与权重都做 per-block（ $128 \times 128$）缩放量化到 E4M3，tensor core 以 FP8 计算、累加器用 FP32 提升精度，每步用延迟缩放（delayed scaling）根据历史最大绝对值更新 scale；同时保留一批高精度算子：embedding、输出头、MoE 的 router 与 gating、归一化、softmax，以及部分 attention 计算用 BF16/FP32；梯度通信用 BF16。这样在几乎不掉精度的前提下把训练算力需求减半。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么用 per-block 而不是 per-tensor？**  
**答：** 激活里常有 outlier，per-tensor 一个 scale 会被极端值拉大，导致其余数值量化太粗；per-block（如 $128 \times 128$）让每个块有自己的 scale，能贴合局部数值范围，误差显著更小，代价是 scale 存储与计算略增。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q60"></a>

### Q60. 【高频】DeepEP 是什么？解决什么问题？

**答：** DeepEP 是 DeepSeek 开源的 MoE 专家并行通信库，提供 dispatch/combine 的 all-to-all：①普通 kernel（高吞吐，用于训练与 prefill）走 NVLink + RDMA，支持 FP8 发送、按专家分组；②低延迟 kernel（用于 decode）针对小消息优化、减少同步；还提供基于 hook 的计算-通信重叠（让 all-to-all 与 GEMM 在不同 stream 上并行）。它解决的是 MoE 训练与推理里 all-to-all 延迟高、难以与计算重叠的问题。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 MoE 通信库要分「高吞吐」和「低延迟」两套 kernel？**  
**答：** 训练与 prefill 的 token 多、消息大，瓶颈是带宽，要尽量打满 NVLink/IB；decode 的 token 少、消息小，瓶颈是延迟与同步开销，要减少 kernel 步数与等待。两者的最优实现相反，所以分开做。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q61"></a>

### Q61. 【高频】稀疏注意力 DSA 与 NSA 是什么？为什么成为热点？

**答：** 长上下文下全注意力 $O(s^2)$ 的计算与 KV 读取都不可承受，稀疏注意力想只算「重要的」部分。NSA（Native Sparse Attention，DeepSeek 2025-02）用三条分支：压缩块（粗粒度 token 表示）、按块选择的细粒度 token、滑动窗口，用可学习的 gate 融合，从训练起就稀疏，对硬件友好（块状、可并行）。DSA（DeepSeek Sparse Attention，V3.2）用「闪电索引器」给每个 query 选出 top-k（如 2048）个历史 token，只在选中的 token 上算 attention；训练时先稠密、再用索引器蒸馏（indexer distillation）把稀疏能力学出来。热点原因：推理成本随长度近似线性化、能撑 128K/1M 上下文，是 2025–2026 长上下文服务的核心手段之一。

<sub>![追问](assets/badges/follow.svg)</sub> **稀疏注意力为什么难训练？**  
**答：** 选 top-k 是不可导的离散操作，梯度传不回去；常见做法是先稠密训练再稀疏化或蒸馏（DSA 的 indexer 蒸馏、NSA 的可微分支），并保证选块对硬件友好（固定块大小、top-k 稳定），否则 kernel 利用率低、精度掉点。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q62"></a>

### Q62. 【进阶】线性注意力、SSM、Mamba 与混合架构对推理 infra 的影响？

**答：** 线性注意力（如 Gated DeltaNet）、SSM（Mamba-2）把 attention 的 $O(s^2)$ 换成线性或常数状态：每个 token 只更新一个固定大小的状态（矩阵或向量），decode 显存不随长度增长、prefill 可用 chunked parallel scan 并行。对 infra 的影响：①没有传统 KV Cache，长上下文显存大幅下降；②但状态不能像 KV 那样按块共享或前缀缓存，需要专门的状态管理与 chunk 级 kernel；③混合架构（如 Qwen3-Next 的 3:1 Gated DeltaNet 与 Attention、Kimi Linear）保留少量全注意力层，所以仍要维护混合缓存；④kernel 新（chunked scan、state update）、生态不如 attention 成熟。

<sub>![追问](assets/badges/follow.svg)</sub> **混合架构的缓存怎么管？**  
**答：** 按层类型分别存：attention 层存 KV 块（可 paged、可前缀共享），线性层存每序列的状态（随序列独立、不可跨请求共享），调度器要同时分配两类资源；长上下文时线性层状态占常数、attention 层占比小，整体显存显著下降，但状态更新的正确性（多请求并发、抢占恢复）更麻烦。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q63"></a>

### Q63. 【进阶】MoE 推理在 EP 大组（EP64、EP320）下有哪些系统问题？

**答：** ①all-to-all 跨机、跳数多，decode 的小消息延迟被放大；②专家数 × 每专家权重 = 显存总量，EP 大组里每个 rank 只放少量专家，但 attention 的 KV 要复制（attention DP 时每卡存全量 KV，或 TP 切分）；③负载不均：热点专家导致部分 rank 排队；④EP 组大，故障域大，单卡故障影响整个组；⑤通信与计算重叠难（需 DeepEP、双流、微批）；⑥EPLB 重排时要迁移专家权重，成本高。缓解：机内 NVLink 优先、层级 EP（机内 EP 加机间 EP）、冗余专家、低延迟 kernel，以及 PD 分离下 decode 用较小 EP 组。

<sub>![追问](assets/badges/follow.svg)</sub> **EP 和 DP 的取舍？**  
**答：** DP 复制全模型、显存贵；EP 分专家、省显存但通信多；attention 部分通常用 TP 或 DP。DeepSeek 推理里常见「attention 用 DP（每卡独立处理请求、KV 不切）、expert 用 EP（大组、跨机）」的组合，让 all-to-all 只在 expert 上发生。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q64"></a>

### Q64. 【高频】长上下文推理的工程优化组合拳是什么？

**答：** 分五层：①模型层：MLA/GQA 省 KV、稀疏注意力（DSA/NSA）省计算、线性与混合层省显存；②缓存层：prefix cache 复用、KV 量化（FP8）、KV offload（GPU→CPU→SSD）、分层缓存；③调度层：chunked prefill、按长度分桶、长请求优先或隔离、抢占策略、PD 分离；④并行层：CP 与序列并行（单卡放不下时）、attention DP、TP 切分；⑤解码层：投机解码，以及长 CoT 场景的并行采样与树状验证。核心目标：把 $O(s^2)$ 的计算与 $O(s)$ 的 KV 读取压到可接受的 SLO 内。

<sub>![追问](assets/badges/follow.svg)</sub> **1M 上下文的单请求要多少显存？**  
**答：** 按 80 层、GQA 8 头 × 128 维、BF16 算，每 token 每层 $2 \times 8 \times 128 \times 2\ \text{B} \approx 4\ \text{KB}$，1M token 约 $4\ \text{KB} \times 80 \times 10^6 = 327\ \text{GB}$，单机 8×80GB 放不下，必须 CP 切分（8 卡各约 41GB）或稀疏化、FP8 量化减半。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q65"></a>

### Q65. 【进阶】推理侧的 MoE 负载均衡怎么做？EPLB 与冗余专家是什么？

**答：** 推理时请求分布随时间变化，静态的专家放置很快失衡（热点专家所在 rank 排队）。EPLB（DeepSeek 开源的 Expert Parallel Load Balancer）周期性统计各专家负载，用启发式（按负载分组、复制热点专家）重新分配专家到 rank，生成新的放置计划并迁移权重。冗余专家：把热点专家复制多份放到不同 rank，请求可发往任一副本，等价于扩容热点专家；配合 EPLB 可显著降低长尾延迟。代价是显存（副本）与重排时的权重搬运。

<sub>![追问](assets/badges/follow.svg)</sub> **EPLB 的重排开销怎么控制？**  
**答：** 只在负载偏差超过阈值时触发、按层或按组局部重排而非全量迁移、在 decode 低峰时做，并让重排与推理重叠（先加载新副本再切流）；副本数受显存限制，通常只复制最热的专家。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q66"></a>

### Q66. 【加分】MoE 推理的 grouped GEMM、token permute / unpermute 是怎么做的？为什么它决定 MoE 推理性能？

**答：** 一个 batch 里的 token 会被路由到不同专家，每个专家要乘自己的权重矩阵：如果逐个专家调用 GEMM，kernel 启动多、tensor core 利用率低（尤其 decode 每个专家只有几个 token）；grouped GEMM 把所有专家的 GEMM 合成一次 kernel 调用（每组用不同的权重指针与 M），kernel 内部按组调度。配套的 permute 把 token 按专家重排到连续内存（all-to-all 前后各一次），unpermute 再按原顺序还原并加权求和。它决定性能的原因：MoE 的 FFN 计算全是这些小 GEMM，调度与内存布局不优就会「算力用不上、带宽也浪费」。

<sub>![追问](assets/badges/follow.svg)</sub> **decode 时每个专家只有几个 token，怎么优化？**  
**答：** 用低延迟的 grouped GEMM kernel（按专家分组、小 M 的 tile）、把路由与 permute 融进通信（DeepEP 的 dispatch 直接产出按专家排好的 token）、用 FP8/FP4 权重降带宽，以及把多个专家的 GEMM 合并成一次 launch；极端情况下用「专家并行 + 张量并行」让每个专家分到更多 token。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="s8"></a>

## 八、通信、网络与集群（Q67–Q76）

<a id="q67"></a>

### Q67. 【必考】All-Reduce、All-Gather、Reduce-Scatter、All-to-All 分别用在哪？

**答：** All-Reduce：所有卡归约并得到完整结果，用于 DP 梯度同步、TP 的输出投影（每层 2 次）；All-Gather：各卡收齐所有分片，用于 ZeRO-3/FSDP 取参数、TP 的列并行输入、CP 收 KV；Reduce-Scatter：把归约结果按卡分片，用于 ZeRO-1/2 梯度分片、SP 的反向；All-to-All：每卡给每卡发不同的数据，用于 MoE 的 EP dispatch/combine、Ulysses 的 CP。记法：All-Reduce = Reduce-Scatter + All-Gather；通信量上 All-Reduce 约 $2(n-1)/n \cdot S$，All-Gather 约 $(n-1)/n \cdot S$。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 ZeRO 用 Reduce-Scatter 而不是 All-Reduce？**  
**答：** ZeRO 要把梯度或优化器状态分片到各卡，每卡只需要自己那片归约结果，Reduce-Scatter 一步到位（每卡得到 $1/N$ 的归约和），比 All-Reduce 再丢弃省一半通信。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q68"></a>

### Q68. 【必考】Ring 与 Tree All-Reduce 的差异？NCCL 怎么选？

**答：** Ring：卡排成环，数据切成 $n$ 段，做 $2(n-1)$ 步「reduce-scatter + all-gather」，每步只和邻居通信，带宽利用率高、对大规模稳定，但步数随 $n$ 线性增长、延迟敏感；Tree：按树形做 reduce 再 broadcast，步数 $O(\log n)$、延迟低，但上层链路容易成瓶颈、带宽利用率不如 ring。NCCL 会按拓扑与消息大小自动选：大消息（几 MB 以上）用 Ring 或 Tree 混合（NVSwitch 上用 NVLS 做网内归约），小消息用 Tree 或低延迟算法；跨机时还会按 rail 与拓扑建 ring。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 NCCL 的 ring 在大规模下带宽会掉？**  
**答：** ring 的带宽上界受最慢链路与环长影响，跨机时不同 rail、交换机路径不一致、拥塞与跳数增加会让有效带宽下降；另外算法带宽是 $S/t$，总线带宽还要乘 $2(n-1)/n$，接近 $2 \times$ 链路峰值才算打满，跨机很难做到。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q69"></a>

### Q69. 【高频】NVLink、NVSwitch、InfiniBand、RoCE 的区别与定位？

**答：** NVLink/NVSwitch 是节点内 GPU 互联：H100 双向 900GB/s（单向 450GB/s），NVSwitch 让节点内任意 GPU 全互联，承载 TP 这类高频通信；GB200 NVL72 把 NVLink 域扩到 72 卡、聚合约 130TB/s。InfiniBand 是专用 RDMA 网络，400G 单向约 50GB/s，承载 PP、DP、EP 跨机流量，延迟低、支持 SHARP 网内归约；RoCEv2 在以太网上承载 RDMA，成本低但要 PFC/ECN 无损配置与 DCQCN 拥塞控制，运维要求高。定位：机内 NVLink、机间 IB（或 RoCE）。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 TP 不跨机而 EP 可以？**  
**答：** TP 每层多次 all-reduce、消息小、对延迟极敏感，跨机带宽与延迟都差一个量级；EP 的 all-to-all 消息大（token × hidden）、可批量、能用多网卡聚合，且可以与计算重叠，跨机代价可接受。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q70"></a>

### Q70. 【高频】RDMA 与 GPUDirect RDMA 是什么？

**答：** RDMA 让网卡直接读写远端内存，绕过内核与 CPU 拷贝（kernel bypass、zero-copy），延迟微秒级、CPU 占用低，是 IB/RoCE 的基础。GPUDirect RDMA 更进一步：网卡直接读写 GPU 显存（通过 PCIe BAR），数据不经过 CPU 内存与拷贝，用于跨机传 KV、参数、梯度；配套的还有 GPUDirect Storage（网卡或存储直连显存）。要跑好需要：网卡与 GPU 在同一 PCIe 拓扑（尽量同 switch）、注册显存（memory registration）、合适的 MTU 与拥塞控制。

<sub>![追问](assets/badges/follow.svg)</sub> **没有 GPUDirect RDMA 会怎样？**  
**答：** 数据要 GPU→CPU 内存→网卡→对端 CPU 内存→GPU，多两次 PCIe 拷贝与 CPU 参与，带宽和延迟都变差（PCIe 4.0 x16 约 25GB/s 且双向共享），在大规模训练与推理里会成为明显瓶颈。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q71"></a>

### Q71. 【进阶】为什么大规模集群采用 rail-optimized 拓扑？

**答：** rail-optimized 是「每张 GPU 接一张独立网卡、同编号 GPU 跨节点连到同一 rail 的交换机」：例如 8 卡节点有 8 张网卡，GPU0 的流量走 rail0、GPU1 走 rail1……同一 rail 的 GPU 组成非阻塞子网。好处：①TP/EP 组内通信（同号 GPU 之间）只走一条 rail，跳数少、拥塞低；②多网卡天然聚合带宽，单 rail 故障只影响部分 GPU；③与 NCCL 的 ring/tree 排布、拓扑感知调度配合好。代价是布线与交换机数量多、成本高。

<sub>![追问](assets/badges/follow.svg)</sub> **rail 拓扑下 NCCL 怎么配？**  
**答：** 让 NCCL 感知拓扑（NCCL_TOPO_FILE 或默认自动探测），同一 TP/EP 组尽量放在同一 rail，跨 rail 的通信（如 DP）用多 rail 并行；同时设置 NCCL_IB_HCA 指定网卡、NCCL_NET_GDR_LEVEL 开 GPUDirect RDMA、NCCL_IB_QPS_PER_CONNECTION 调并发。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q72"></a>

### Q72. 【高频】集合通信的 bus bandwidth 怎么算？怎么判断是否打满链路？

**答：** 以 all-reduce 为例，算法带宽 $\text{algbw} = \text{size} / \text{time}$，总线带宽 $\text{busbw} = \text{algbw} \times \dfrac{2(n-1)}{n}$（把 ring 的收发都算上）；把它与单卡链路峰值（NVLink 单向 450GB/s、IB 400G 约 50GB/s）对比，达到 80% 以上说明基本打满，远低于峰值就要查拓扑、协议、消息大小、是否绕行 PCIe 或跨 rail。用 nccl-tests 的 all_reduce_perf 直接看 busbw 列。

<sub>![追问](assets/badges/follow.svg)</sub> **小消息为什么 busbw 上不去？**  
**答：** 小消息下延迟与启动开销占主导，带宽再高也跑不满；要增大消息（batch、bucket 大小）或合并通信（梯度分桶、all-to-all 合并）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q73"></a>

### Q73. 【高频】一次 all-reduce 的通信量是多少？TP=8、hidden=8192、batch×seq=8192、BF16 时每层多少？

**答：** ring all-reduce 的通信量是 $2(n-1)/n \cdot S$（每卡），总流量 $2(n-1) S$；TP 每层 2 次 all-reduce，每次消息量 $S = b \cdot s \cdot h \cdot \text{bytes} = 8192 \times 8192 \times 2\ \text{B} = 128\ \text{MiB}$。每层两次共 256MiB，80 层约 20GiB（每卡每 micro-batch）。NVLink 单向 450GB/s 下理论约 48ms，实际还受协议效率与延迟影响。

<sub>![追问](assets/badges/follow.svg)</sub> **这个通信量在训练里意味着什么？**  
**答：** 换算到每层约 0.6ms 通信时间：如果每层计算比 0.6ms 短，TP 就会成为瓶颈——这就是为什么 TP 必须留在 NVLink 域、并且要用大 batch 把计算时间撑起来，也是跨机 TP 不划算的原因。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q74"></a>

### Q74. 【高频】通信与计算如何重叠？有哪些坑？

**答：** 思路是让通信发生在「不依赖它的计算」旁边：①DP/ZeRO 的梯度 all-reduce 按 bucket 分片，反向算出哪个 bucket 就异步 reduce 哪个（FSDP 的 prefetch 与 backward prefetch）；②PP 的 1F1B/DualPipe 把前反向与点对点通信重叠；③EP 的 all-to-all 用双流或多流与 GEMM 重叠（DeepEP hook）；④TP 的 all-reduce 尽量在下一层计算前发起。坑：stream 优先级与 SM 争抢（通信 kernel 占 SM 会拖慢计算）、NCCL 通道数占用、显存带宽争用、消息太小重叠收益低，以及同步点（比如 LayerNorm 前必须等 all-reduce 完）。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么重叠了吞吐还是不涨？**  
**答：** 常见是「关键路径上的通信没被盖住」：例如 TP 的 all-reduce 在每层末尾、下一层依赖它；或者计算与通信抢同一份 SM 与带宽，重叠后两者都变慢；还有显存压力导致 bucket 变小、通信碎片化。用 nsys 看通信 kernel 与计算 kernel 的时间线是否真的并排。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q75"></a>

### Q75. 【高频】checkpoint 保存与恢复如何优化？

**答：** ①异步保存：先把状态拷到 pinned CPU 内存，再由后台线程写盘，训练继续；②分片并行写：每 rank 写自己的 shard（与 FSDP/ZeRO 分片对齐），避免单流写 NFS 的瓶颈；③本地 NVMe 暂存再异步上传；④增量或只存必要状态（优化器可重建时省略，但要权衡恢复精度）；⑤格式与兼容：DCP、safetensors，记录并行度与分片元数据，恢复时能重切分。检查点间隔按 Young/Daly 公式： $T^* \approx \sqrt{2 \times \text{save time} \times \text{MTTF}}$。

<sub>![追问](assets/badges/follow.svg)</sub> **checkpoint 为什么不能存太频繁？**  
**答：** 保存本身占 IO 与时间，太频繁会拉低有效算力；间隔太短收益递减、太长则故障时重算多。最优间隔与保存耗时、MTTF 的平方根关系，实际还受存储带宽与故障率波动影响。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q76"></a>

### Q76. 【高频】千卡训练的常见故障与容错机制？

**答：** 常见故障：GPU 掉卡、Xid、ECC、NVLink 错误、网卡或交换机抖动、NCCL 超时、节点 OOM、磁盘满、慢节点（straggler）。容错机制：①周期性 checkpoint 加自动重启（torchrun elastic、Kubernetes 重启策略）；②故障检测：DCGM 健康检查、NCCL watchdog、心跳与超时；③隔离坏节点（drain 加重调度）；④热备节点缩短恢复时间；⑤弹性训练（卡数变化时重算 batch 与学习率）；⑥慢节点检测（Oobleck 类冗余计算或对比各 rank 耗时）。千卡规模下故障是常态，目标是把「平均无故障时间」和「恢复时间」一起压下来。

<sub>![追问](assets/badges/follow.svg)</sub> **怎么快速定位是哪个节点坏了？**  
**答：** 看 NCCL 日志里的 rank、节点与超时时间、DCGM 的 Xid/ECC 计数、nvidia-smi topo 与 NVLink 状态，以及各 rank 的 step 时间分布（谁慢一目了然）；再对可疑节点跑 nccl-tests 与 GPU 自检（dcgmi diag），确认后隔离。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="s9"></a>

## 九、Kernel 与 GPU 性能调优（Q77–Q86）

<a id="q77"></a>

### Q77. 【必考】一个 CUDA kernel 的优化流程是什么？

**答：** ①先用 roofline 判断瓶颈：算力受限还是带宽受限（看算术强度与硬件拐点）；②profile：nsys 看整体时间线与 kernel 占比，ncu 看单个 kernel 的 SOL（SM 与 DRAM 利用率）、occupancy、stall 原因；③对症优化：带宽受限就做合并访存、向量化加载（float4）、减少读写次数、用 shared memory 复用；算力受限就用 tensor core、减少冗余计算、提高 occupancy 隐藏延迟；④调参：block 与 grid 大小、寄存器上限（launch_bounds）、unroll、autotune；⑤再 profile 验证，避免「优化了非瓶颈」。经验顺序：先算法与数据布局，再访存，再指令级，最后微调。

<sub>![追问](assets/badges/follow.svg)</sub> **occupancy 越高越好吗？**  
**答：** 不一定：occupancy 高能隐藏延迟，但寄存器与共享内存被摊薄、每线程的 ILP 下降；有些 kernel（大 tile GEMM、FlashAttention）故意低 occupancy 换更大的 tile 与更高的数据复用。看 ncu 的 achieved occupancy 与 stall 原因一起判断。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q78"></a>

### Q78. 【必考】warp divergence、bank conflict、register spill 是什么？怎么解决？

**答：** warp divergence：同一 warp 内线程走不同分支，硬件串行执行两条路径，利用率下降；解决：让分支按 warp 对齐（调整数据布局）、用谓词或无分支写法、把条件提到外层。bank conflict：shared memory 有 32 个 bank（4 字节宽），同一 warp 访问同一 bank 的不同地址会串行；解决：加 padding、改变访问顺序、用 swizzle。register spill：每线程寄存器超过上限（255）或动态索引导致溢出到 local memory（走 L1/L2），性能骤降；解决：减少同时活跃变量、拆 kernel、用 launch_bounds 限制、把大数组放 shared memory。

<sub>![追问](assets/badges/follow.svg)</sub> **怎么发现 register spill？**  
**答：** nvcc 加 --ptxas-options=-v 看寄存器用量与 spill 字节数，ncu 看 local memory 流量与 stall 原因；编译期就能看到 spill 就说明要改。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q79"></a>

### Q79. 【高频】为什么 GEMM 要用 tensor core？MMA 的 tile 与 warp 怎么组织？

**答：** tensor core 一条指令做一个小矩阵乘加（如 FP16 的 m16n8k16、Hopper wgmma 的 m64nNk16、Blackwell tcgen05），吞吐是 CUDA core 的数倍到数十倍；GEMM 的计算密度高，正好喂得饱。组织：把 C 矩阵切成 block tile（如 $128 \times 128$）分给 block，block 内再切成 warp tile（如 $64 \times 64$）分给 warp，每个 warp 用 MMA 指令算自己的小片；A/B 从全局内存经 shared memory 分块搬入（double buffer 加 async copy 或 TMA），shared memory 用 swizzle 避免 bank conflict，寄存器做累加，最后 epilogue 写回（可融合 bias 与激活）。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 GEMM 的 K 维要分块？**  
**答：** 因为 shared memory 装不下完整 K 维，沿 K 分块流式累加（每块做 MMA 后累加到寄存器），同时用双缓冲把下一块的加载与当前块的计算重叠；分块大小受 shared memory 与寄存器限制，太小则带宽与指令开销大，太大则 occupancy 低。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q80"></a>

### Q80. 【必考】FlashAttention 在 kernel 层面的优化点有哪些？

**答：** ①分块（tiling）：Q 块常驻 SRAM 或寄存器，K/V 块流式读入，避免物化 $s \times s$ 矩阵；②online softmax：running max 与 sum 边算边 rescale，保证数值稳定且只做一趟；③不存中间矩阵：反向只存 $m$、 $l$，用重算换显存；④causal mask 跳过上三角块，省一半计算；⑤访存优化：shared memory swizzle、128 位向量加载、async copy 或 TMA；⑥warp 分工与流水：Hopper 上 warp specialization（生产者 TMA、消费者 WGMMA）、softmax 与 MMA 重叠；⑦指令级：用 exp2 近似、把除法改成乘倒数、减少非矩阵乘指令。

<sub>![追问](assets/badges/follow.svg)</sub> **FlashAttention 的反向为什么重算而不存 P？**  
**答：** $P$ 是 $s \times s$ 的矩阵，存下来显存是 $O(s^2)$；而重算只需用保存的 $m$、 $l$ 和 Q、K 再算一遍块内 $P$，多花的 FLOPs 远小于省下的显存与访存，所以整体更快。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q81"></a>

### Q81. 【高频】算子融合的收益如何估算？举一个 LLM 中的例子。

**答：** 访存受限时，融合的收益约等于减少的访存量除以有效带宽： $t_{\text{save}} \approx (\text{mem before} - \text{mem after}) / \text{bandwidth}$，新耗时 $t_{\text{after}} = t_{\text{before}} - t_{\text{save}}$。例：RMSNorm 加残差加量化融合，原本要多次读 x、写中间结果，融合后读一次写一次；SwiGLU 融合（silu 与 mul 一个 kernel）省掉中间激活的读写；GEMM 加 bias 加激活的 epilogue 融合；decode 的 QKV 投影融合减少 kernel launch。

<sub>![追问](assets/badges/follow.svg)</sub> **融合的风险是什么？**  
**答：** 融合后单 kernel 的寄存器与 shared memory 需求上升，occupancy 可能下降；不同算子对 tile 与线程布局的要求不同，强行融合可能降低 tensor core 利用率；还会降低代码复用与可维护性，需要逐个实测收益。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q82"></a>

### Q82. 【高频】如何用 nsys 与 Nsight Compute 定位推理慢的原因？

**答：** nsys 看时间线：每步的 kernel 序列与耗时、GPU 空泡（CPU 慢、同步、等通信）、NCCL 与 CUDA API 的占比、是否被 CPU 卡住；先找「最大块」——是某个 kernel 慢，还是 gap 多。ncu 看单 kernel：SOL（SM 与 DRAM 吞吐占峰值比例）、occupancy、stall 原因（long scoreboard、barrier、math pipe）、内存访问模式与 bank conflict，以及 roofline 位置；按需用 --set full 或 --kernel-name 过滤，避免全量采集太慢。

<sub>![追问](assets/badges/follow.svg)</sub> **推理慢但 GPU 利用率看起来不低，怎么查？**  
**答：** 看每步的时间构成：是否被某个非 GEMM kernel（attention、norm、采样）拖住；是否因为 batch 内长度差异导致 padding 浪费；是否因为抢占重算；是否因为 CPU 调度（nsys 里看 CPU 线程与 GPU 的并行度）。利用率是平均值，会掩盖尾部与空泡。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q83"></a>

### Q83. 【高频】推理中 attention kernel 的优化点有哪些？

**答：** decode 的 attention 是「每个 query 读全部 KV」的访存受限算子，优化围绕少读、快读、并行：①GQA/MQA 让多个 Q 头共享 KV，读一次给多个头用；②split-KV（FlashDecoding）：长上下文、小 batch 时把 KV 切给多个 block 并行算，再归并 online softmax；③paged KV 的按块 gather，block table 在 kernel 内解析；④KV 量化（FP8/INT4）减半读取量；⑤MLA 用 576 维 latent 加吸收后的 Q 直接算；⑥warp 级：每个 warp 负责一段 KV、寄存器累加、用 exp2；⑦与 decode 的其他 kernel 融合或减少 launch。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 decode attention 的 batch 大了反而好优化？**  
**答：** batch 大时 KV 读取可被多个 query 复用（尤其 GQA），算术强度上升，从带宽受限转向算力受限，此时 tensor core 与分块更有效；batch 小时只能靠 split-KV 把并行度做上去。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q84"></a>

### Q84. 【进阶】persistent kernel 与 warp specialization 是什么？

**答：** persistent kernel：让一个 kernel 常驻 SM、循环领取任务块（work tile），避免每个 tile 一次 launch 的开销，还能做跨 tile 的流水与同步（grid 级 barrier），常见于 GEMM（DeepGEMM、CUTLASS persistent）、FlashAttention-3 的调度，以及 decode 的小 kernel 合并。warp specialization：把 block 内的 warp 分成角色——生产者（TMA 异步加载）、消费者（WGMMA 计算）、epilogue（写回或归约），用 mbarrier 做流水同步，让搬运、计算、写回真正并行，是 Hopper/Blackwell 上打满算力的关键写法。

<sub>![追问](assets/badges/follow.svg)</sub> **persistent kernel 的缺点？**  
**答：** 实现复杂（要自己管任务分配与同步）、对负载均衡敏感（任务粒度不均会有空转）、调试难；而且它绑死 SM 数量，换 GPU 要重新调参。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q85"></a>

### Q85. 【高频】torch.compile 与 Triton 在 LLM 中怎么用？有哪些坑？

**答：** torch.compile 用 Dynamo 抓图、Inductor 生成 Triton kernel，能自动融合逐点算子（norm、激活、残差）、减少 launch，适合 prefill 与静态 shape 的训练；Triton 是手写 kernel 的 DSL，用块编程写 GEMM、attention、fused 算子，开发效率高、autotune 方便，适合自定义算子与快速迭代。坑：①graph break（数据依赖分支、.item()、print、不支持的算子）导致分段编译；②动态 shape 触发重编译（用 dynamic=True 或 mark_dynamic 缓解）；③编译时间长、首次延迟高；④精度：融合后 fp32 累加与数学等价性要验证；⑤分布式（FSDP/TP）与自定义算子要注册 fake/meta 实现；⑥decode 小 kernel 收益有限，需配合 CUDA Graph。

<sub>![追问](assets/badges/follow.svg)</sub> **Triton 和手写 CUDA 差多少？**  
**答：** 多数算子 Triton 能到 CUDA 的 80%–95%，简单算子接近，复杂算子（需要精细 warp 分工、TMA、WGMMA 的）差距明显；所以生产里常见「Triton 做快速迭代与中低复杂度算子，CUTLASS 或手写 CUDA 做核心 GEMM 与 attention」。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q86"></a>

### Q86. 【加分】Hopper/Blackwell 的 TMA、wgmma/tcgen05、cluster 是什么？写 kernel 时怎么用？

**答：** TMA（Tensor Memory Accelerator）是异步批量拷贝引擎：一条指令把全局内存的 1D–5D 张量块搬到 shared memory（带 swizzle），由 mbarrier 通知完成，省掉地址计算与寄存器搬运。wgmma 是 Hopper 的 warpgroup 级异步矩阵乘（ $64 \times N \times 16$，直接读 shared memory 描述符）；tcgen05 是 Blackwell 的第五代 tensor core，配合 tensor memory（TMEM）做更大的异步 MMA，吞吐约为 Hopper 的两倍。cluster 是 thread block cluster：多个 block 组成一个 cluster，可互相访问 distributed shared memory（DSMEM）、做 cluster 级同步，适合把大 tile 拆给多 block 协作。写法：TMA 做生产者、wgmma/tcgen05 做消费者、mbarrier 做流水，即 warp specialization 的典型结构。

<sub>![追问](assets/badges/follow.svg)</sub> **这些特性为什么让写 kernel 更难？**  
**答：** 异步与多角色意味着要自己管 barrier、流水深度、shared memory 布局与 swizzle、以及 TMEM 的生命周期；出错往往表现为数据竞争或挂死，调试工具也不如 CUDA core 成熟。所以生产上多用 CUTLASS/CuTe 这类模板库封装。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="s10"></a>

## 十、前沿热点与工程实践（Q87–Q95）

<a id="q87"></a>

### Q87. 【必考】PD 分离是什么？为什么火？有哪些实现？

**答：** 把推理拆成两个池：prefill 池负责算 prompt 的 KV（算力受限），decode 池负责逐 token 生成（带宽受限），KV 通过 RDMA 或 NVLink 从 prefill 传到 decode。火的原因：①两者资源需求相反，混跑互相拖累（长 prefill 会拉高 decode 的 TPOT）；②可独立扩缩（prefill 加卡吃算力、decode 加卡吃带宽）；③适合长输入短输出、长输出短输入等差异大的负载。实现：vLLM 的 disaggregated prefill（实验性）、SGLang 的 PD 分离、TensorRT-LLM 的 disaggregated serving、NVIDIA Dynamo，以及 Mooncake（Kimi）的 KV 池加传输引擎。

<sub>![追问](assets/badges/follow.svg)</sub> **PD 分离的代价是什么？**  
**答：** KV 传输的带宽与延迟（见 Q46）、两套池的调度与负载均衡（prefill 与 decode 的配比要动态调）、故障域变大（任一池故障影响全链路），以及额外的显存与网络开销；短请求多时传输开销占比高，不一定划算。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q88"></a>

### Q88. 【高频】RLHF 与 GRPO 的 infra 架构是什么？

**答：** 一条 RL 训练闭环：策略模型（actor）在 rollout 引擎上采样生成 → 奖励模型或规则打分 → 算优势 → 在训练引擎上更新参数 → 新权重同步回 rollout 引擎。PPO 需要 critic 模型估价值、KL 约束、clip；GRPO 去掉 critic：同一 prompt 采一组 $G$ 个回答，用组内相对奖励 $A_i = (r_i - \text{mean}) / \text{std}$ 当优势，省掉 critic 的显存与计算，是 DeepSeek-R1 等推理模型的主流。工程形态：①colocate（训练与推理共用 GPU，分时切换，权重同步走 NVLink 或 CPU 内存）；②分离部署（rollout 池加训练池，权重经 RDMA 广播，吞吐高但通信多）；③编排框架：verl、OpenRLHF、TRL、NeMo-RL。

<sub>![追问](assets/badges/follow.svg)</sub> **GRPO 的 rollout 为什么是瓶颈？**  
**答：** 每个 prompt 要采 $G$ 条（如 8–16 条）长回答，生成长度随训练越来越长（长 CoT 可达几万 token），rollout 的 token 量远大于训练；且长尾样本（超长回答）会拖慢整组，需要 partial rollout、长度分桶、动态采样等工程手段。经验上 rollout 能占 RL 总时间的 70% 以上。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q89"></a>

### Q89. 【高频】Agentic RL 与工具调用训练对 infra 有什么要求？

**答：** Agentic RL 让模型在多轮环境里调工具、执行代码、读结果再决策，轨迹长、环境异构。对 infra 的要求：①高并发环境：每个 rollout 要跑几十到几百次工具调用，沙箱与工具服务要能横向扩、低延迟；②沙箱：隔离、快照恢复、资源配额（见 Q95）；③长轨迹与部分回滚：多轮交互中途失败要能续跑、丢弃部分轨迹；④信用分配：只在关键轮次算 loss 或用 turn-level 优势；⑤工具返回的不确定性：要记录环境状态、支持复现；⑥调度：rollout worker 与训练 worker 解耦，环境慢时不阻塞训练。框架上 verl、rLLM、Agent-R1 等都在做这类编排。

<sub>![追问](assets/badges/follow.svg)</sub> **工具调用的延迟怎么藏？**  
**答：** 异步并发（同时跑多个 rollout 的环境调用）、把环境调用与模型生成重叠、按环境延迟分池调度，以及让沙箱快照复用减少冷启动；训练侧用 off-policy 容忍一定陈旧度，避免等最慢的环境。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q90"></a>

### Q90. 【高频】推理时扩展（test-time scaling、长 CoT）对系统提出什么挑战？

**答：** 输出 token 从几百涨到几万，decode 时间线性增长、KV 线性增长，单请求成本与显存都上去；同时 best-of-N、多数投票、树搜索（MCTS）要并行采样多条轨迹，共享前缀可复用 KV（parallel sampling、tree attention）。系统挑战：①decode 占比压倒 prefill，优化重点转向 KV 读取与投机解码；②长输出下 TPOT SLO 难保，要更细的调度与抢占策略；③并行采样要共享前缀缓存、批量验证；④显存：长 KV 要量化、offload 或稀疏注意力；⑤计费与限流按 token 计，要支持中途取消与超时。本质是把「一次生成」变成「多次采样加验证」的吞吐问题。

<sub>![追问](assets/badges/follow.svg)</sub> **长 CoT 为什么对投机解码不友好？**  
**答：** 长 CoT 里模型经常在推理链上自我纠错，草稿模型很难猜中，接受率下降、加速比打折。改进：用同源 MTP 草稿头、EAGLE 特征级草稿，或在确定性高的片段（代码、格式化输出）开投机。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q91"></a>

### Q91. 【必考】DeepSeek-V3 与 R1 在 infra 上有哪些关键创新？

**答：** V3：①MLA 压缩 KV；②DeepSeekMoE（细粒度专家加共享专家、aux-loss-free 均衡）；③FP8 混合精度训练（per-block 缩放加高精度累加）；④DualPipe 双向流水线；⑤DeepEP 通信库加 EPLB 负载均衡；⑥MTP 多 token 预测（兼作投机解码草稿）；⑦3FS 分布式文件系统支撑数据与 checkpoint。R1：把 RL 推理能力做成可复现的流水线（R1-Zero 纯 RL、冷启动 SFT、拒绝采样、四阶段训练），用 GRPO 做大规模 rollout 训练，再蒸馏到小稠密模型；V3.2 又引入 DSA 稀疏注意力。这些让「MoE + FP8 + 长上下文 + RL」的组合在工程上跑通，成为 2025 年后的行业参考架构。

<sub>![追问](assets/badges/follow.svg)</sub> **R1 的 RL 流水线为什么分多阶段？**  
**答：** 纯 RL（R1-Zero）会出现可读性差、中英混杂、格式不稳；所以加冷启动 SFT 打底，再做 RL 提升推理，然后用拒绝采样生成高质量数据、再做一轮 SFT 与 RL 对齐，兼顾能力与可读性。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q92"></a>

### Q92. 【高频】推理成本如何优化？从哪些维度降本？

**答：** ①模型：蒸馏、更小模型、量化（FP8/INT4/FP4）、MoE 稀疏、投机解码；②缓存：前缀缓存、KV 复用、KV 量化与 offload、结果缓存；③调度：continuous batching、chunked prefill、按长度或 SLO 分池、PD 分离、优先级与抢占；④并行与硬件：TP/EP 选型、GPU 利用率、CUDA Graph、kernel 融合；⑤产品：压缩 prompt、限制 max_tokens、流式输出、批处理接口、缓存与去重、路由到更便宜的模型。降本的核心指标是「每百万 token 成本」与「每卡有效吞吐」，要把 SLO 一起算。

<sub>![追问](assets/badges/follow.svg)</sub> **成本优化的第一优先级是什么？**  
**答：** 先看瓶颈在哪：GPU 利用率低就先修调度与 CPU 开销；decode 带宽受限就先量化与投机解码；前缀重复率高就先上前缀缓存（收益最大、改动最小）；模型本身过大再考虑蒸馏或换小模型。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q93"></a>

### Q93. 【高频】2025–2026 年大模型 infra 的热点方向有哪些？

**答：** ①推理侧：PD 分离与 KV 池化（Mooncake、LMCache、Dynamo）、前缀缓存感知路由、稀疏注意力（DSA/NSA）、长上下文 1M、投机解码与 MTP；②训练侧：MoE 大 EP（EP64–EP320）加 EPLB 加 DeepEP、FP8/FP4 低精度、DualPipe 类流水线、RL 训练基础设施（GRPO、agentic RL、verl）；③硬件与互联：GB200 NVL72 超节点（72 卡 NVLink 域）、Blackwell tcgen05、CPO 与光互联、RDMA 与存储（3FS）；④系统软件：vLLM V1、SGLang、TRT-LLM、Dynamo 的竞争与融合、CUDA Graph 与编译、Agent 沙箱；⑤模型架构对 infra 的反作用：线性与混合注意力、稀疏 MoE、多模态与视频生成。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么「KV Cache 管理」反复成为热点？**  
**答：** 因为推理成本结构里，KV 的显存与读取量随上下文线性增长，长上下文与 Agent 场景让 KV 成为第一瓶颈；谁把 KV 存得省（MLA、量化、稀疏）、放得对（分层、offload）、复用得好（前缀缓存、路由）、传得快（PD 分离、GPUDirect），谁就能把单位 token 成本打下来。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q94"></a>

### Q94. 【加分】视频生成 / DiT 模型的训练与推理 infra 有什么特点？和 LLM 的差别在哪？

**答：** DiT（Diffusion Transformer）把图像或视频的 latent patch 当 token，用 Transformer 去噪，迭代几十步生成。与 LLM 的差别：①没有 KV Cache（每步都是完整前向），推理是「多次全量前向」，延迟由步数乘单步时间决定；②计算是 compute-bound，序列长度等于时空 patch 数（视频很长，常需 3D 并行、序列并行或 CP）；③CFG 会把 batch 翻倍，step 缓存与少步蒸馏是主要加速手段；④训练：大激活、activation checkpointing、变长分辨率与时长、数据是视频解码（IO 重）；⑤推理服务要处理步数、分辨率与并发的长尾，调度以请求级为主而非 token 级。

<sub>![追问](assets/badges/follow.svg)</sub> **DiT 为什么不适合直接套 LLM 的推理引擎？**  
**答：** LLM 引擎的核心是 KV Cache 与逐 token 调度，而 DiT 每步重算全序列、没有 KV 可复用，批处理与显存管理方式不同；不过它的 attention 与 GEMM kernel、并行策略、量化与编译优化可以复用，所以 vLLM、SGLang 也在向多模态与 diffusion 扩展。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q95"></a>

### Q95. 【加分】Agent 沙箱与代码执行环境（Firecracker、gVisor、E2B）在 infra 上怎么设计？为什么 Agentic RL 需要它？

**答：** Agent 要执行模型生成的代码与命令，必须强隔离：Firecracker 这类微虚拟机提供硬件级隔离、启动 125ms 左右、单实例内存开销约 5MB；gVisor 用用户态内核拦 syscall，隔离弱一些但密度高；普通容器共享内核，逃逸风险大。工程要点：①快照与恢复（预热镜像加内存快照，做到毫秒级冷启动）；②资源配额（CPU、内存、磁盘、网络，防 fork 炸弹与挖矿）；③文件系统与网络策略（只读根、出网白名单、代理）；④会话状态持久化（多轮 Agent 复用同一沙箱）；⑤大规模并发下的调度与回收。Agentic RL 里每个 rollout 要跑几十到几百次工具调用，沙箱吞吐直接决定采样吞吐，所以需要沙箱池加快照加本地化部署。

<sub>![追问](assets/badges/follow.svg)</sub> **沙箱冷启动为什么是关键指标？**  
**答：** 每次 rollout 都可能要新建环境，冷启动慢会让 GPU 等环境、把 rollout 吞吐拖垮；用预热池加 snapshot/restore 把冷启动压到毫秒级，才能让环境吞吐跟上模型采样。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="s11"></a>

## 十一、手撕代码（Q96–Q107）

<a id="q96"></a>

### Q96. 【必考】手写带因果 mask 的 Multi-Head Attention。

**答：** 四步：线性投影后拆头 → 缩放点积 → 加因果 mask → softmax 加权求和再合并头。注意缩放因子是 $1/\sqrt{d}$、mask 用负无穷、合并头前要 contiguous。

**`mha.py`**

```python
"""手写带因果 mask 的 Multi-Head Attention（含自测）。"""
import math

import torch
import torch.nn.functional as F


def mha(q, k, v, n_heads, causal=True):
    """q, k, v: [B, S, D]，D 需能被 n_heads 整除。返回 [B, S, D]。"""
    B, S, D = q.shape
    assert D % n_heads == 0, "D 必须能被 n_heads 整除"
    d = D // n_heads
    # 1) 拆头: [B, S, D] -> [B, H, S, d]
    q = q.view(B, S, n_heads, d).transpose(1, 2)
    k = k.view(B, S, n_heads, d).transpose(1, 2)
    v = v.view(B, S, n_heads, d).transpose(1, 2)
    # 2) 缩放点积: [B, H, S, S]
    att = (q @ k.transpose(-2, -1)) / math.sqrt(d)
    # 3) 因果 mask: 上三角(不含对角线)置 -inf，注意不是 0
    if causal:
        mask = torch.triu(torch.ones(S, S, device=q.device, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(mask, float("-inf"))
    # 4) softmax 加权求和，再合并头
    att = F.softmax(att, dim=-1)
    out = att @ v                                   # [B, H, S, d]
    return out.transpose(1, 2).contiguous().view(B, S, D)


def _ref(q, k, v, n_heads, causal):
    B, S, D = q.shape
    d = D // n_heads
    q = q.view(B, S, n_heads, d).transpose(1, 2)
    k = k.view(B, S, n_heads, d).transpose(1, 2)
    v = v.view(B, S, n_heads, d).transpose(1, 2)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    return out.transpose(1, 2).contiguous().view(B, S, D)


if __name__ == "__main__":
    torch.manual_seed(0)
    B, S, H, d = 2, 6, 4, 8
    q, k, v = torch.randn(B, S, H * d), torch.randn(B, S, H * d), torch.randn(B, S, H * d)
    out = mha(q, k, v, H, causal=True)
    assert out.shape == q.shape
    assert torch.allclose(out, _ref(q, k, v, H, True), atol=1e-6)
    # 因果性：只改最后一个 token 的 k/v，前 S-1 个位置的输出不应变化
    k2, v2 = k.clone(), v.clone()
    k2[:, -1] += 1.0
    v2[:, -1] += 1.0
    out2 = mha(q, k2, v2, H, causal=True)
    assert torch.allclose(out[:, :-1], out2[:, :-1], atol=1e-6)
    assert not torch.allclose(out[:, -1], out2[:, -1])
    print("mha ok")
```

易错点：mask 用 0/1 而不是负无穷会污染 softmax；忘记 contiguous 会导致 view 报错；多头拆分的 reshape 顺序必须是 [B, S, H, d] 再 transpose。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么除以 $\sqrt{d}$？**  
**答：** 点积的方差随维度 d 线性增长，不缩放会让 softmax 进入饱和区、梯度接近 0；除以 $\sqrt{d}$ 把方差拉回 1 附近，训练更稳定。

**复杂度与测试：** 时间 $O(B \cdot H \cdot S^2 \cdot d)$、空间 $O(B \cdot H \cdot S^2)$（朴素实现物化了注意力矩阵，生产用 FlashAttention 降到 $O(S)$ 显存）。自测对照 torch 的 scaled_dot_product_attention，并验证「改最后一个 token 的 K/V 不影响前面输出」。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q97"></a>

### Q97. 【必考】手写数值稳定的 softmax，并解释为什么要减最大值。

**答：** 减去当前行的最大值后，最大指数为 0，不会上溢；数学上分子分母同乘 exp(−m)，结果不变。

**`softmax.py`**

```python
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
```

易错点：只减一次全局 max 而不是按行（dim 维）；反向传播时 PyTorch 的 softmax 会保存输出而非 logits，手写 backward 时用 $dS = S \cdot (dO - \sum(dO \cdot S))$。

<sub>![追问](assets/badges/follow.svg)</sub> **如果输入里有 −inf 怎么办？**  
**答：** 整行都是 −inf 时 m 为 −inf，x−m 得到 nan；工程上要么保证每行至少有一个有限值（mask 时保留对角线），要么用 where 把整行置零。

**复杂度与测试：** 时间 $O(n)$、空间 $O(n)$；自测与 torch.softmax 对齐，并验证不减最大值时会出现 nan。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q98"></a>

### Q98. 【高频】手写 GQA（分组 KV 共享）的 attention，KV 头如何映射到 Q 头。

**答：** Q 有 H 个头、K/V 有 G 个头（H 是 G 的整数倍），把 K/V 在头维上 repeat_interleave(H/G) 展开到 H 头，再走标准 attention。

**`gqa.py`**

```python
"""手写 GQA（分组 KV 共享）的 attention，含自测。"""
import math

import torch


def gqa(q, k, v, n_q_heads, n_kv_heads, causal=True):
    """q: [B, S, H*d]，k/v: [B, S, G*d]；要求 H % G == 0。

    第 i 个 Q 头复用第 i // (H // G) 个 KV 头（连续分组）。
    """
    B, S, Dq = q.shape
    H, G = n_q_heads, n_kv_heads
    assert H % G == 0, "n_q_heads 必须是 n_kv_heads 的整数倍"
    d = Dq // H
    assert k.shape[-1] == G * d and v.shape[-1] == G * d, "KV 的 head_dim 必须与 Q 相同"
    q = q.view(B, S, H, d).transpose(1, 2)          # [B, H, S, d]
    k = k.view(B, S, G, d).transpose(1, 2)          # [B, G, S, d]
    v = v.view(B, S, G, d).transpose(1, 2)
    rep = H // G
    k = k.repeat_interleave(rep, dim=1)             # 不能用 repeat，否则头顺序错乱
    v = v.repeat_interleave(rep, dim=1)
    att = (q @ k.transpose(-2, -1)) / math.sqrt(d)
    if causal:
        mask = torch.triu(torch.ones(S, S, device=q.device, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(mask, float("-inf"))
    out = att.softmax(-1) @ v
    return out.transpose(1, 2).contiguous().view(B, S, H * d)


def _mha(q, k, v, n_heads, causal=True):
    """参考实现：标准 MHA，用来验证 GQA 的分组映射。"""
    B, S, D = q.shape
    d = D // n_heads
    q = q.view(B, S, n_heads, d).transpose(1, 2)
    k = k.view(B, S, n_heads, d).transpose(1, 2)
    v = v.view(B, S, n_heads, d).transpose(1, 2)
    att = (q @ k.transpose(-2, -1)) / math.sqrt(d)
    if causal:
        mask = torch.triu(torch.ones(S, S, device=q.device, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(mask, float("-inf"))
    return (att.softmax(-1) @ v).transpose(1, 2).contiguous().view(B, S, D)


if __name__ == "__main__":
    torch.manual_seed(0)
    B, S, H, G, d = 2, 6, 8, 2, 16
    q = torch.randn(B, S, H * d)
    k = torch.randn(B, S, G * d)
    v = torch.randn(B, S, G * d)
    out = gqa(q, k, v, H, G)
    # 参考：把 KV 按 repeat_interleave 展开成 H 份后做标准 attention，结果应完全一致
    k_rep = k.view(B, S, G, d).repeat_interleave(H // G, dim=2).reshape(B, S, H * d)
    v_rep = v.view(B, S, G, d).repeat_interleave(H // G, dim=2).reshape(B, S, H * d)
    assert torch.allclose(out, _mha(q, k_rep, v_rep, H), atol=1e-6)
    # G == H 时退化为 MHA
    assert torch.allclose(gqa(q, q, q, H, H), _mha(q, q, q, H), atol=1e-6)
    print("gqa ok")
```

易错点：用 repeat 而不是 repeat_interleave 会把头顺序搞错；生产实现不会物化展开后的 K/V，而是用 kernel 里的分组索引或广播。

<sub>![追问](assets/badges/follow.svg)</sub> **repeat_interleave 在推理时的代价？**  
**答：** 会把 KV 显存临时放大 H/G 倍、增加一次拷贝；所以 vLLM、FlashAttention 都在 kernel 内部按 group 索引直接读原始 KV，不展开。

**复杂度与测试：** 与 MHA 同阶 $O(B \cdot H \cdot S^2 \cdot d)$，但 KV 显存降为 $1/(H/G)$；自测用 repeat_interleave 展开成 H 份后的标准 MHA 做对照，G==H 时退化为 MHA。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q99"></a>

### Q99. 【高频】手写 RoPE（旋转位置编码）。

**答：** 把 head_dim 两两配对，按角度 $\theta_i = \text{pos} / \text{base}^{2i/d}$ 做二维旋转；cos/sin 可按最大长度预计算缓存，推理时按位置切片。

**`rope.py`**

```python
"""手写 RoPE（旋转位置编码，interleaved 奇偶配对排布），含自测。"""
import torch


def build_rope_cache(seq_len, head_dim, base=10000.0, device="cpu"):
    """预计算 cos/sin 表: [seq_len, head_dim/2]。"""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    pos = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(pos, inv_freq)              # [seq_len, head_dim/2]
    return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin, offset=0):
    """x: [B, H, S, d]（d 为偶数），cos/sin: [max_len, d/2]。

    每一对 (x[2i], x[2i+1]) 按角度 pos * inv_freq[i] 做二维旋转；
    offset 用于 decode 时从第 offset 个位置继续。
    """
    S = x.size(2)
    c = cos[offset:offset + S][None, None]          # [1, 1, S, d/2]
    s = sin[offset:offset + S][None, None]
    x1, x2 = x[..., ::2], x[..., 1::2]              # interleaved: 奇偶配对
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)


if __name__ == "__main__":
    torch.manual_seed(0)
    B, H, S, d = 2, 3, 8, 16
    x = torch.randn(B, H, S, d)
    cos, sin = build_rope_cache(64, d)
    y = apply_rope(x, cos, sin)
    assert y.shape == x.shape
    # 旋转是正交变换：每个位置的向量范数不变
    assert torch.allclose(y.pow(2).sum(-1), x.pow(2).sum(-1), atol=1e-5)
    # 相对位置性质：<RoPE(q_m), RoPE(k_n)> 只依赖 m - n
    q, k = torch.randn(1, 1, 1, d), torch.randn(1, 1, 1, d)
    dot1 = (apply_rope(q, cos, sin, offset=10) * apply_rope(k, cos, sin, offset=13)).sum()
    dot2 = (apply_rope(q, cos, sin, offset=20) * apply_rope(k, cos, sin, offset=23)).sum()
    assert torch.allclose(dot1, dot2, atol=1e-4)
    print("rope ok")
```

易错点：half 排布（前一半与后一半配对）与 interleaved 排布（奇偶配对）必须与模型权重一致，否则效果直接崩；cos/sin 的 dtype 要和 x 一致。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 RoPE 表达的是相对位置？**  
**答：** 旋转矩阵是正交的，两个旋转后的向量内积只与角度差（即位置差 $m - n$）有关，所以天然编码相对位置。

**复杂度与测试：** 预计算 $O(S \cdot d)$、应用 $O(B \cdot H \cdot S \cdot d)$；自测验证旋转保范数，以及「内积只依赖相对位置 $m - n$」。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q100"></a>

### Q100. 【高频】手写 RMSNorm，并说明它比 LayerNorm 省在哪。

**答：** 只对均方根做归一化、不减均值、不带 bias，再乘可学习缩放 w。

**`rmsnorm.py`**

```python
"""手写 RMSNorm（含自测）。"""
import torch


def rmsnorm(x, w, eps=1e-6):
    """x: [..., D]，w: [D]。只对均方根归一化，不减均值、不带 bias。"""
    rms = x.pow(2).mean(dim=-1, keepdim=True).add(eps).rsqrt()
    return x * rms * w


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(3, 5, 64)
    w = torch.randn(64)
    y = rmsnorm(x, w)
    # 与定义式对照
    ref = x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
    assert torch.allclose(y, ref, atol=1e-6)
    # 不带仿射权重时，每个 token 的均方根为 1
    y0 = rmsnorm(x, torch.ones(64))
    assert torch.allclose(y0.pow(2).mean(-1), torch.ones(3, 5), atol=1e-4)
    print("rmsnorm ok")
```

易错点：eps 要加在均值之后、rsqrt 之前；用 rsqrt 比 sqrt 再除更快；w 的 dtype 要和 x 一致。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么现在 LLM 多用 RMSNorm 而不是 LayerNorm？**  
**答：** 少一次减均值的归约与 bias 参数，kernel 更简单、更快，实验上效果与 LayerNorm 相当，所以 LLaMA、Qwen、DeepSeek 等都用它。

**复杂度与测试：** $O(N \cdot D)$；自测与定义式逐元素对照，并验证不带仿射权重时每个 token 的均方根为 1。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q101"></a>

### Q101. 【高频】手写 top-k 与 top-p（nucleus）采样。

**答：** 先按温度缩放 logits；top-k 保留最大的 k 个、其余置负无穷；top-p 按概率降序累加，保留累积概率刚超过 p 的最小集合；最后按概率多项式采样。

**`sampling.py`**

```python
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
```

易错点：top-p 的判定要用「累加前的概率」，否则会把恰好跨过阈值的那个 token 也丢掉；temperature 为 0 时要退化为 argmax（否则除零）。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么采样也要放到 GPU 上做？**  
**答：** logits 在 GPU 上，如果搬到 CPU 采样，每步都要一次设备同步与拷贝，decode 阶段会明显拉高 TPOT；vLLM 用 GPU 上的批量采样 kernel 一次处理整个 batch。

**复杂度与测试：** $O(V \log V)$（排序主导）；自测覆盖贪心、top_k=1、top_p 边界与 top_k=2 的取值集合，同时验证 temperature=0 不除零。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q102"></a>

### Q102. 【进阶】手写 PagedAttention 的 block allocator（含引用计数与 fork）。

**答：** 用 free list 做 $O(1)$ 分配，每个物理块记录引用计数；前缀共享时 fork 增加引用计数，写入前 copy-on-write，释放时引用归零才回收。

**`block_allocator.py`**

```python
"""手写 PagedAttention 的 block allocator：free list + 引用计数 + fork（前缀共享）+ 写时复制。"""


class BlockAllocator:
    def __init__(self, num_blocks):
        self.num_blocks = num_blocks
        self.free = list(range(num_blocks - 1, -1, -1))   # 栈式 free list，pop 出小块号
        self.ref = {}                                     # block_id -> 引用计数

    def alloc(self, n=1):
        """分配 n 个物理块，引用计数置 1；不够时整批失败，不会半分配泄漏。"""
        if len(self.free) < n:
            raise RuntimeError("out of KV blocks")
        out = [self.free.pop() for _ in range(n)]
        for b in out:
            self.ref[b] = 1
        return out

    def fork(self, block_ids):
        """前缀共享：子序列与父序列指向同一批物理块，引用计数 +1。"""
        for b in block_ids:
            if b not in self.ref:
                raise KeyError("fork 了未分配的块: %d" % b)
            self.ref[b] += 1
        return list(block_ids)

    def free_blocks(self, block_ids):
        """释放一批块；只有引用计数归零才真正回到 free list。"""
        for b in block_ids:
            self.ref[b] -= 1
            if self.ref[b] == 0:
                del self.ref[b]
                self.free.append(b)

    def writable(self, block_ids, pos):
        """写第 pos 个块之前调用：被共享（ref>1）就先复制一份（copy-on-write），返回可写块 id。"""
        b = block_ids[pos]
        if self.ref[b] == 1:
            return b
        nb = self.alloc(1)[0]
        self.ref[b] -= 1
        block_ids[pos] = nb
        return nb


if __name__ == "__main__":
    a = BlockAllocator(4)
    p = a.alloc(3)
    assert p == [0, 1, 2] and len(a.free) == 1 and len(a.ref) == 3
    c = a.fork(p)                                     # 前缀共享：两个序列共用这 3 个块
    assert all(a.ref[b] == 2 for b in p)
    nb = a.writable(c, 2)                             # 子序列要改第 3 个块 -> 触发 copy-on-write
    assert nb == 3 and c == [0, 1, 3] and a.ref[2] == 1 and a.ref[3] == 1
    a.free_blocks(p)                                  # 父序列结束：共享块计数 2 -> 1，不回收
    assert set(a.ref) == {0, 1, 3} and len(a.free) == 1
    a.free_blocks(c)                                  # 子序列结束：全部归零
    assert len(a.ref) == 0 and len(a.free) == 4
    try:
        a.alloc(5)
        raise AssertionError("应当抛出 OOM")
    except RuntimeError:
        pass
    print("block_allocator ok")
```

易错点：分配前要先检查剩余块数，否则半分配会泄漏；fork 之后写共享块必须先复制再改（copy-on-write），否则会污染其他请求的 KV。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么不用连续显存分配？**  
**答：** 生成长度事先未知，按最大长度预留会浪费 60%–80% 显存；分页后按需分配、块可不连续，显存利用率接近 100%。

**复杂度与测试：** alloc / free 均摊 $O(1)$，fork $O(n)$；自测覆盖分配、共享、写时复制、引用归零回收与 OOM 异常。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q103"></a>

### Q103. 【进阶】手写 LRU 前缀缓存（prefix cache）。

**答：** 用哈希表加双向链表（Python 里 OrderedDict 就够），get 时把节点移到队尾，put 超过容量时淘汰队头。

**`prefix_cache.py`**

```python
"""手写 LRU 前缀缓存（prefix cache）：哈希表 + 双向链表，Python 里 OrderedDict 就够。"""
from collections import OrderedDict


class PrefixCache:
    def __init__(self, capacity):
        self.cap = capacity
        self.od = OrderedDict()                         # key(块哈希) -> kv

    def get(self, key):
        if key not in self.od:
            return None
        self.od.move_to_end(key)                        # 命中后移到队尾 = 最近使用
        return self.od[key]

    def put(self, key, kv):
        if key in self.od:
            self.od.move_to_end(key)                    # 更新已有 key，不增加占用
        self.od[key] = kv
        if len(self.od) > self.cap:
            self.od.popitem(last=False)                 # 淘汰队头 = 最久未使用

    def __len__(self):
        return len(self.od)


if __name__ == "__main__":
    c = PrefixCache(2)
    c.put("a", 1)
    c.put("b", 2)
    assert c.get("a") == 1                              # a 变成最近使用
    c.put("c", 3)                                       # 淘汰最久未使用的 b
    assert c.get("b") is None and c.get("a") == 1 and c.get("c") == 3
    c.put("a", 10)                                      # 更新已有 key 不增加容量
    assert len(c) == 2 and c.get("a") == 10
    print("prefix_cache ok")
```

易错点：key 要用链式哈希（父块哈希 + 当前块 token），否则不同上下文里相同的块会误命中；正在被请求引用的块不能被淘汰，要加引用计数。

<sub>![追问](assets/badges/follow.svg)</sub> **LRU 的局限是什么？**  
**答：** 大前缀块被反复驱逐重建、或低频但很长的前缀被短请求挤出；可改成按「重算成本 × 命中概率」加权淘汰，或分层（热块常驻、冷块落盘）。

**复杂度与测试：** get / put 均摊 $O(1)$；自测覆盖命中后提升优先级、超容淘汰最久未使用、更新已有 key 不增加占用。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q104"></a>

### Q104. 【高频】手写 CUDA reduction（warp shuffle 版）。

**答：** 先 grid-stride 循环做线程内累加，再用 __shfl_down_sync 做 warp 内归约，block 内规约到 shared memory，最后跨 block 用 atomicAdd。

**`reduce_sum.cu`**

```cpp
#include <cuda_runtime.h>

// grid-stride 累加 + warp shuffle 归约 + 共享内存跨 warp 归约
// 调用方需先 cudaMemset(out, 0, sizeof(float))；grid 取 min(32, SM 数 * 4) 左右即可
__global__ void reduce_sum(const float* __restrict__ x, float* out, int n) {
    float sum = 0.0f;
    // 1) 线程内累加（grid-stride 循环，适应任意 n）
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        sum += x[i];
    // 2) warp 内归约：offset 从 16 折半到 1，lane 0 得到整个 warp 的和
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    // 3) 每个 warp 的 lane 0 写入共享内存，再由 warp 0 做第二级归约
    __shared__ float smem[32];                       // 一个 block 最多 1024 线程 = 32 warp
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        sum = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        if (lane == 0) atomicAdd(out, sum);          // 多 block 之间用原子加合并
    }
}
```

易错点：__shfl_down_sync 的 mask 要写 0xffffffff 且所有线程都参与；grid-stride 循环让 block 数不随 n 增长；atomicAdd 有竞争，结果不保证确定性顺序（浮点加法不结合）。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么用 shuffle 而不是 shared memory 做 warp 内归约？**  
**答：** shuffle 是寄存器级通信，延迟低且没有 bank conflict；shared memory 版本要多一次写读和 __syncthreads，慢一截。

**复杂度与测试：** $O(n)$ 读 $+ O(\log n)$ 归约；调用前 out 必须清零，blockDim 不超过 1024（shared 只有 32 个槽）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q105"></a>

### Q105. 【高频】手写 CUDA softmax（one warp per row 版）。

**答：** 一个 warp 负责一行，分两趟：先求行最大值（warp reduce max），再求 exp 和并写回，最后归一化；用 __shfl_xor_sync 做全 warp 归约。

**`softmax_warp.cu`**

```cpp
#include <cuda_runtime.h>
#include <math.h>

// warp 内 max / sum 归约：用 shfl_xor 让 32 个 lane 都拿到结果
__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}
__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

// one warp per row：每个 warp 处理一行，n <= 1024 时无需 shared memory
// grid = (rows + warps_per_block - 1) / warps_per_block, block = 32 * warps_per_block
__global__ void softmax_warp(const float* __restrict__ x, float* __restrict__ y,
                             int rows, int n) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= rows) return;                     // 整 warp 一起退出，不会破坏 __shfl 的参与性
    const float* xr = x + (size_t)warp_id * n;
    float* yr = y + (size_t)warp_id * n;

    // 第一趟：行最大值（数值稳定，防 exp 上溢）
    float m = -INFINITY;
    for (int i = lane; i < n; i += 32) m = fmaxf(m, xr[i]);
    m = warp_reduce_max(m);

    // 第二趟：exp 与求和，顺手把 e 写回 y，避免第三趟重算 exp
    float s = 0.0f;
    for (int i = lane; i < n; i += 32) {
        float e = __expf(xr[i] - m);
        yr[i] = e;
        s += e;
    }
    s = warp_reduce_sum(s);

    // 第三趟：归一化
    const float inv = 1.0f / s;
    for (int i = lane; i < n; i += 32) yr[i] *= inv;
}
```

易错点：n 很大时要改成 shared memory 缓存整行或 online softmax（两趟变一趟）；__expf 精度低于 expf，对精度敏感的任务要换；行号可能越界，要加 row 边界判断。

<sub>![追问](assets/badges/follow.svg)</sub> **online softmax 为什么能一趟做完？**  
**答：** 维护 running max 与 running sum，遇到更大的最大值时把已累加的 sum 乘以 $\exp(m_{\text{old}} - m_{\text{new}})$ 重新缩放，最后再除以总和，和 FlashAttention 的思路一致。

**复杂度与测试：** 每行 $O(n)$ 读 $+ O(n)$ 写，无 shared memory；要求 n 不超过 1024（warp 每 lane 最多 32 个元素），更大要改 online softmax。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q106"></a>

### Q106. 【高频】手写 C++ 无锁 SPSC ring buffer。

**答：** 单生产者单消费者，head/tail 两个原子变量加 acquire-release 内存序，牺牲一格区分空满。

**`spsc_ring_buffer.hpp`**

```cpp
// 单生产者单消费者无锁环形队列：acquire-release 内存序 + 牺牲一格区分空满
#include <atomic>
#include <cstddef>

template <typename T, size_t N>
class SpscRingBuffer {
    static_assert(N >= 2, "capacity must be at least 2");

public:
    static constexpr size_t capacity() { return N - 1; }   // 实际可用容量是 N-1

    // 仅生产者线程调用
    bool push(const T& v) {
        const size_t tail = tail_.load(std::memory_order_relaxed);   // 只有生产者写 tail
        const size_t next = (tail + 1) % N;
        if (next == head_.load(std::memory_order_acquire)) return false;  // 满
        buf_[tail] = v;                                              // 先写数据
        tail_.store(next, std::memory_order_release);                // 再发布 tail
        return true;
    }

    // 仅消费者线程调用
    bool pop(T& v) {
        const size_t head = head_.load(std::memory_order_relaxed);   // 只有消费者写 head
        if (head == tail_.load(std::memory_order_acquire)) return false;  // 空
        v = buf_[head];                                              // 先读数据
        head_.store((head + 1) % N, std::memory_order_release);      // 再释放槽位
        return true;
    }

private:
    alignas(64) std::atomic<size_t> head_{0};    // 分开缓存行，避免伪共享
    alignas(64) std::atomic<size_t> tail_{0};
    alignas(64) T buf_[N];
};
```

易错点：内存序不能全用 relaxed，写数据后发布 tail 必须是 release，读 tail 必须是 acquire；容量是 N−1；伪共享会把 head/tail 放同一缓存行导致性能下降，可 alignas(64) 分开。

<sub>![追问](assets/badges/follow.svg)</sub> **多生产者怎么办？**  
**答：** 用 CAS 循环抢 tail，或直接加锁；工程里也可以用 MPSC 队列（如 folly 的 MPMC 或 moodycamel 的 concurrentqueue）。

**复杂度与测试：** push / pop 都是 $O(1)$ 无锁；可用容量是 N−1，head 与 tail 分属不同缓存行避免伪共享。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q107"></a>

### Q107. 【高频】手写 LoRA 层（含合并到基座权重）。

**答：** 冻结基座，只训练低秩 $A$（ $r \times d_{\text{in}}$，高斯小值初始化）与 $B$（ $d_{\text{out}} \times r$，零初始化，保证初始 $\Delta W = 0$），缩放系数为 $\alpha / r$；推理时把 $B \cdot A$ 加回基座即可零开销。

**`lora.py`**

```python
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
```

易错点：B 必须零初始化，否则训练开始时输出偏离基座；merge 后要把 A、B 清零，否则重复加；多 adapter 共享基座时不能 merge。

<sub>![追问](assets/badges/follow.svg)</sub> **r 和 alpha 怎么选？**  
**答：** r 常用 8–64，alpha 常取 2r（或与 r 成比例保持缩放稳定）；任务越复杂、数据越多可适当增大 r，也可对 q/k/v/o 或全部线性层都加 adapter。

**复杂度与测试：** 前向 $O(B \cdot S \cdot (d \cdot r + r \cdot k))$，merge 一次性 $O(d \cdot k)$；自测验证初始输出等于基座、只有 A/B 需要梯度、merge 前后输出一致。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="s12"></a>

## 十二、系统设计（Q108–Q115）

<a id="q108"></a>

### Q108. 【必考】设计一个支持多租户的在线推理服务。

**答：** <sub>![需求与容量估算](assets/badges/sec-req-cap.svg)</sub> 200 租户、总 300 QPS、平均输入 2K / 输出 300 token；SLO：TTFT P99 不超过 1.5s、TPOT P99 不超过 80ms（约 12.5 token/s）。折算需求：prefill $300 \times 2\text{K} = 600\text{K}$ token/s，decode $300 \times 300 = 90\text{K}$ token/s。按 70B、TP=2、H800 估：prefill 每 token 约 $2N = 140\ \text{GFLOPs}$，单卡有效算力 400 TFLOPS → 约 2850 token/s，600K 需要约 210 卡；decode 受带宽限制，单卡 batch 128 时约 2.5K token/s，90K 需要约 36 卡。合计约 250 卡，prefill 占七成，所以优化重点是缓存命中与分块 prefill。  
<sub>![架构](assets/badges/sec-arch.svg)</sub> 接入网关（鉴权、租户配额、限流、按模型与长度路由）→ 调度层（全局队列、按租户权重公平排队、SLO 感知优先级、长请求 chunked prefill 可被打断）→ 推理池（按 模型×精度 分池；PD 分离时 prefill 池与 decode 池独立扩缩）→ KV 与前缀缓存（按租户命名空间隔离，块级 LRU）→ 存储（权重与 LoRA 放本地 NVMe 或共享存储）→ 观测（TTFT/TPOT/排队时长/显存水位/缓存命中率，按租户打标）。  
<sub>![关键取舍](assets/badges/sec-tradeoff.svg)</sub> ①隔离 vs 利用率：物理分池隔离最好但利用率低，共享实例加令牌桶限流、KV 配额与命名空间隔离利用率高，按租户等级混合。②PD 分离 vs 混部：长输入多时分离能保护 TPOT，代价是 KV 传输与两套池的弹性复杂度。③批大小 vs 延迟：连续 batching 的批上限由 SLO 反推，SLO 宽松的租户进低优先级大 batch 池填谷。④扩缩容粒度：整副本加载权重是分钟级，必须预留缓冲池。  

<sub>![追问 1](assets/badges/follow-1.svg)</sub> **多租户怎么防 noisy neighbor？**  
**答：** 三层：准入控制（按租户 token 速率限流、并发上限）、调度隔离（权重公平排队，超配额降级到低优先级池，长请求分块让短请求可插入）、资源隔离（KV 缓存按租户配额与 LRU 隔离、显存水位保护，必要时物理分池）。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么 KV 缓存不能跨租户复用？**  
**答：** 前缀命中等于把别的租户 prompt 的 KV 暴露给当前请求，可被侧信道推断内容，必须按租户或会话做命名空间隔离；只有公共 system prompt 可以放共享命名空间。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q109"></a>

### Q109. 【高频】设计 PD 分离的推理集群。

**答：** <sub>![需求与容量估算](assets/badges/sec-req-cap.svg)</sub> 输入 4K、输出 500、100 QPS：prefill 400K token/s、decode 50K token/s。prefill 卡数 $= 400\text{K} / 2850 \approx 140$ 卡（70B、H800、400 TFLOPS 有效算力）。decode 按带宽算：每 token 的 KV $= 2 \times 80 \times 8 \times 128 \times 2\ \text{B} \approx 0.33\ \text{MB}$，4K 上下文单序列 1.34GB；每卡 3.35TB/s 带宽下约 2500 token/s → 50K 需要 20 卡。卡数比约 7:1，且随输入输出比动态变化。  
<sub>![架构](assets/badges/sec-arch.svg)</sub> Router（按长度、缓存命中分派）→ Prefill 池（大 TP、chunked prefill、追求算力利用率）→ KV 传输层（NIXL / Mooncake，RDMA 多网卡聚合，逐层或逐块发送，先发首层让 decode 尽早开跑）→ Decode 池（大 batch、小 TP、多 DP 副本、CUDA Graph）→ KV 存储（前缀缓存，可选 CPU/NVMe 分层）→ 观测（TTFT 拆成排队 + prefill + 传输三段，TPOT 单列）。  
<sub>![关键取舍](assets/badges/sec-tradeoff.svg)</sub> ①分离收益：prefill 吃算力、decode 吃带宽，最优并行与批处理完全不同，分离后互不干扰；代价是 KV 传输与两套池的弹性调度。②传输 vs 重算：2.68GB（8K 输入）以 20GB/s 要 130ms，输入越长传输越贵，需要多网卡并发与分层传输掩盖。③池配比：按 1:2 到 1:4 动态调，负载突变时靠预留与 spillover 兜底。④前缀缓存放 prefill 侧收益最大（省的是 prefill），decode 侧只省不了多少。  

<sub>![追问 1](assets/badges/follow-1.svg)</sub> **PD 分离什么时候反而更差？**  
**答：** 输入短、QPS 低时 KV 传输与调度开销占比高，且两池容易负载不均（prefill 空闲而 decode 排队），利用率低于混部；小模型 KV 小、算力需求低，分离收益也不明显。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **decode 池为什么倾向大 batch 加小 TP？**  
**答：** decode 是访存受限，吞吐正比于 batch、反比于 KV 读取量，增大 batch 摊薄权重读取；TP 增大能降单步延迟但每层多 2 次 all-reduce，跨机 TP 更差，所以用 TP=2/4 加多 DP 副本再加 CUDA Graph。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q110"></a>

### Q110. 【高频】设计前缀缓存感知的路由与调度。

**答：** <sub>![需求与收益估算](assets/badges/sec-req-benefit.svg)</sub> 目标是在不造成热点实例的前提下最大化前缀缓存命中率，省掉重复 prefill。收益估算：70B TP2 的 prefill 约 2850 token/s（单实例约 5700 token/s），8K 系统提示词命中一次省约 1.4s TTFT；命中率从 20% 提到 70%，TTFT P50 可降一半以上。  
<sub>![架构](assets/badges/sec-arch.svg)</sub> ①块级索引：按 64 token 一块做链式哈希（父块哈希加本块 token），全局路由表记录「块哈希 → 实例列表」，本地缓存用 LRU 加引用计数；②路由打分：请求进来先算前缀块哈希序列，查表得候选实例，按 $\text{score} = \alpha \times \text{hit blocks} - \beta \times \text{queue length} - \gamma \times \text{memory level}$ 选实例，全部不命中时回退到最少连接；③亲和维持：会话粘性，同一会话固定实例；④扩缩容联动：热门前缀多副本预热（cache warming），缩容先 drain；⑤失效：权重版本号进哈希 key，旧条目惰性过期。  
<sub>![关键取舍](assets/badges/sec-tradeoff.svg)</sub> ①命中率 vs 均衡：纯亲和会让共享同一 system prompt 的流量全打到少数实例造成雪崩，所以热门前缀要多副本预热并按命中收益与排队成本加权。②索引规模：百万级块哈希的全局表内存与更新延迟高，可退化为本地 LRU 加全局布隆过滤器近似。③一致性 vs 时效：路由表异步更新会漏命中，强一致代价高。  

<sub>![追问 1](assets/badges/follow-1.svg)</sub> **为什么用链式哈希而不是整段哈希？**  
**答：** 前缀是逐块增长的，链式哈希让「前 k 块」的哈希只依赖前缀本身，可任意长度截断匹配，也天然支持树状分支（多轮对话共享历史），整段哈希做不到增量匹配。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **多副本部署下怎么保证路由不抖动？**  
**答：** 用带权重的稳定映射（同一前缀加同一租户哈希到固定副本组）加滑动窗口负载统计；抖动会让缓存反复失效，比不做亲和更糟。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q111"></a>

### Q111. 【高频】设计 RLHF 与 GRPO 训练系统。

**答：** <sub>![需求与容量估算](assets/badges/sec-req-cap.svg)</sub> 以 7B 策略、GRPO 为例：每步 512 prompt × 8 条采样 × 平均 2K token = 8.2M token 生成。7B 在单卡上 rollout 约 3–5K token/s，8.2M / 4K ≈ 2050 卡·秒，8 卡要跑约 256s；训练侧 8 卡 FSDP， $6ND = 6 \times 7 \times 10^9 \times 8.2 \times 10^6 \approx 3.4 \times 10^{17}\ \text{FLOPs}$，按 8×400 TFLOPS 有效算约 107s。rollout 占七成以上，是主要瓶颈。  
<sub>![架构](assets/badges/sec-arch.svg)</sub> Prompt 队列 → Rollout 引擎（vLLM/SGLang，n 采样，返回 token id、logprob、reward 特征）→ 奖励与验证（规则 verifier、reward model、代码沙箱执行）→ 训练引擎（FSDP/Megatron，算 ratio、clip、KL、熵后更新）→ 权重同步（训练完把权重 reshard 并广播到推理引擎，同时让旧 KV 失效）→ 监控（reward、KL、clip ratio、长度分布、熵、通过率）。  
<sub>![关键取舍](assets/badges/sec-tradeoff.svg)</sub> ①colocate（训练与推理共用 GPU，省卡但每步要切权重与卸载显存，切换 10–60s）vs 分离部署（吞吐高但卡多）；②同步 on-policy（等全部采样完再更新，稳定）vs 异步 off-policy（流水化但策略滞后，需重要性采样或 clip 修正）；③采样温度与长度控制影响稳定性；④长尾：单条超长生成拖慢整批，需要 max_len 截断、长度分桶与动态 batching。  

<sub>![追问 1](assets/badges/follow-1.svg)</sub> **权重同步为什么是瓶颈？**  
**答：** 训练侧权重是 FSDP 或 Megatron 分片（如 8 卡各 1/8），推理引擎要按 TP 布局加载，需 all-gather、重切分、序列化传输；7B BF16 约 14GB，跨节点 200Gb/s 约 1s，再加重新加载与 CUDA Graph 重捕获，每步 10–30s。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **GRPO 为什么常取 n=8 以上？**  
**答：** 优势是组内归一化 $(r - \text{mean}) / \text{std}$，n 太小方差大、梯度噪声大；n 大则均值方差估计稳，但显存与采样时间线性增长，实践 8–16。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q112"></a>

### Q112. 【高频】设计千卡训练任务的容错与断点续训。

**答：** <sub>![需求与目标](assets/badges/sec-req-goal.svg)</sub> 1024 卡训 70B，每步约 10s，千卡规模按每天 1–3 次故障估；目标：单次恢复小于 10 分钟，有效训练时间占比大于 95%。70B 的优化器状态加权重约 1.1TB，是 checkpoint 成本的主要来源。  
<sub>![架构](assets/badges/sec-arch.svg)</sub> ①健康检查：DCGM 周期诊断、NCCL watchdog、每 rank 每步上报 step 与时间戳的心跳；②故障检测与定位：超时后收集各 rank 最后完成的 step、日志、Xid、dmesg，判定是掉卡、网络、存储还是代码 hang，坏节点进隔离池；③checkpoint：异步分层（GPU→pinned CPU 内存→共享存储如 3FS/NFS），每 200 步约 33 分钟一次，各 rank 并行写自己的 shard，保存优化器、调度器、RNG 与数据状态；④恢复：从最近 checkpoint 拉起，按新拓扑重排 rank（弹性训练允许卡数变化），重建并行组与数据分片；⑤容错：热备节点替换、同节点进程重启、任务级重调度；⑥一致性：按「全局 step 加样本 id」确定性采样，避免重复或漏样本。  
<sub>![关键取舍](assets/badges/sec-tradeoff.svg)</sub> ①checkpoint 频率 vs 开销：1.1TB 写 10GB/s 要近 2 分钟，异步 checkpoint 可把开销压到 5% 左右，但要额外 CPU 内存。②热备（分钟级恢复、常驻成本）vs 重调度（省钱、慢）。③弹性 vs 确定性：卡数变化要重新缩放 batch 与学习率，收敛需要验证。  

<sub>![追问 1](assets/badges/follow-1.svg)</sub> **为什么 checkpoint 要分片并行写？**  
**答：** 单机写 1.1TB 受 NFS 单流带宽限制要十几分钟；每 rank 写自己的 shard 并行可达数十 GB/s，且与 FSDP/ZeRO 分片天然对齐，恢复时也并行读。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **异步 checkpoint 有什么坑？**  
**答：** 先把 GPU 张量拷到 pinned CPU 内存再后台落盘，期间显存与内存要留双份；若落盘中途再故障会拿到半写的文件，需要写临时目录、原子 rename 加校验和。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q113"></a>

### Q113. 【高频】设计一个 Agent 推理服务。

**答：** <sub>![需求与容量估算](assets/badges/sec-req-cap.svg)</sub> 多轮会话平均 8 轮、每轮平均 3 次工具调用、上下文 8K–32K，前缀高度重复（system prompt、工具 schema、历史），要求首 token 小于 1s、轮间间隔小于 3s。估算：工具调用等待通常 1–5s，若期间占着 batch 槽位，有效 GPU 利用率会掉一半，所以必须支持挂起。  
<sub>![架构](assets/badges/sec-arch.svg)</sub> ①会话层：会话状态存储（消息历史、工具结果）加会话亲和路由（同会话固定实例以复用 KV）；②推理池：continuous batching + prefix caching + chunked prefill，模型输出 JSON 或函数名 → 解析 → 调工具 → 结果拼回上下文进下一轮；③工具执行层：沙箱（代码执行）、HTTP 工具、RAG 检索，带超时、重试与并发限制；④上下文管理：历史摘要、滑窗、KV 驱逐、工具结果截断；⑤缓存：system 与工具 schema 全局共享，历史按会话链式哈希，KV 可 offload 到 CPU；⑥观测：轮次延迟分解、工具错误率、token 消耗。  
<sub>![关键取舍](assets/badges/sec-tradeoff.svg)</sub> ①会话亲和 vs 负载均衡：亲和提高命中但会形成热点，需要会话迁移（KV 重算或 offload 搬迁）。②工具等待阻塞：不挂起就浪费算力与显存，挂起要管理 KV 换出与重新入队。③长上下文 vs 成本：每轮重放全历史，必须靠前缀缓存加增量 KV。④结构化输出约束保证可解析但拖慢 decode。  

<sub>![追问 1](assets/badges/follow-1.svg)</sub> **工具调用期间 GPU 在干什么？**  
**答：** 不做挂起时该请求仍占 batch 槽位与 KV 显存却不产生 token；正确做法是移出运行队列、KV 标记换出或保留，工具返回后重新入队，prefill 只需增量 token。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么 Agent 场景前缀缓存收益特别大？**  
**答：** system prompt、工具定义、few-shot 示例每次请求都相同且常占 2K–8K token，命中即跳过 prefill；多轮历史逐轮追加，天然适合链式哈希的块级复用。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q114"></a>

### Q114. 【加分】设计一个支持 100 万 token 上下文的推理服务。

**答：** <sub>![容量估算](assets/badges/sec-cap.svg)</sub> 1M token 的 KV（80 层、GQA 8 头×128 维、BF16） $= 2 \times 80 \times 8 \times 128 \times 10^6 \times 2\ \text{B} \approx 327\ \text{GB}$，单机 8×80GB 都放不下，必须 CP 切分（8 卡各约 41GB）或稀疏化 / FP8 量化减半。算力上：线性投影约 $2 \times L \times d_{\text{model}}^2 \times \text{layers}$ 量级，而全注意力是 $2 \times L^2 \times d_{\text{model}} \times \text{layers}$，1M 时约 1.3e18 FLOPs，是线性投影的几十倍，所以 attention 才是瓶颈。  
<sub>![架构](assets/badges/sec-arch.svg)</sub> ①接入层：长度校验、租户配额，路由到长上下文专用池与普通请求隔离；②引擎层：CP（Ulysses/Ring）把单请求摊到 8 卡，chunked prefill 把 1M 切成 8K–32K 的块分批 prefill 并流式返回首 token；③KV 管理：分层缓存 HBM→CPU→NVMe，块级 LRU 加前缀哈希复用，稀疏或滑窗加 sink 控制增长；④调度：长请求独立队列加配额，防饿死短请求；⑤观测：TTFT 按首 chunk 计、TPOT 随长度劣化曲线、显存与换出带宽。  
<sub>![关键取舍](assets/badges/sec-tradeoff.svg)</sub> ①全注意力质量最好但 1M 下不可承受，稀疏（块稀疏、滑窗加 sink）省一个量级但要求训练侧对齐；②CP 让单请求吃满 8 卡但 batch 变小、吞吐下降，只适合少量超长请求；③1M 的 prefill 算力是 8K 的 125 倍，必须靠前缀缓存命中摊薄，必要时提供离线批处理档位。  

<sub>![追问 1](assets/badges/follow-1.svg)</sub> **为什么说 1M 上下文 attention 是瓶颈？**  
**答：** attention 计算量随 $L^2$ 增长，decode 每步还要读 327GB KV，远超单卡 3.35TB/s 的带宽，必须靠 CP 切分加稀疏或分层，否则单步就要百毫秒级。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **1M 上下文怎么评测？**  
**答：** 大海捞针测召回随位置与长度的曲线、多跳推理与长文档摘要、lost in the middle 测中段衰减，再加 TTFT/TPOT 与每百万 token 成本。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q115"></a>

### Q115. 【进阶】设计一个跨集群的推理容量调度与弹性伸缩系统。

**答：** <sub>![容量模型](assets/badges/sec-cap-model.svg)</sub> 把请求换算成 token 吞吐：单卡 prefill 约 $\text{effective FLOPs} / (2N)$，70B 在 H800 上约 2850 token/s；单卡 decode 约 2.5K token/s（batch 128）。于是卡数需求 $\approx \text{QPS} \times (\text{input tokens} / 2850 + \text{output tokens} / 2500)$，按模型、精度、长度档位建容量表，再留 15% 余量。  
<sub>![架构](assets/badges/sec-arch.svg)</sub> ①指标采集：每实例 QPS、排队时长、KV 命中率、GPU 利用率、显存水位，10s 粒度；②预测：历史周期加实时排队，做 5–15 分钟需求预测；③决策：按副本粒度扩缩（扩容要镜像与权重预热，缩容先 drain 等在途结束），路由按版本、前缀亲和、负载与成本加权；④多集群：按地域、成本、容量做 spillover，注意合规与跨域延迟；⑤兜底：限流、缩短 max_tokens、关投机解码、切小模型、429 降级。  
<sub>![关键取舍](assets/badges/sec-tradeoff.svg)</sub> ①预测式扩容（提前 10 分钟，抗冷启动）vs 反应式（省资源但滞后）；②70B TP8 一扩就是 8 卡，粒度大易震荡，需要预留池缓冲；③跨集群 spillover 增加延迟与合规成本；④成本 vs SLA：低优先级批处理填谷，高峰让位在线请求。  

<sub>![追问 1](assets/badges/follow-1.svg)</sub> **为什么不能像普通服务那样按利用率做 HPA？**  
**答：** 推理副本启动是分钟级（加载权重、捕获 CUDA Graph、warmup），按利用率反应必然滞后并震荡；应按排队时长与预测 token 需求提前扩，缩容用 drain。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **怎么避免扩容后吞吐不升反降？**  
**答：** 新副本缓存为空、还可能争抢权重下载带宽；要做镜像与权重预热、热门前缀预热、分批放量，并确认瓶颈不在共享存储或调度器。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="s13"></a>

## 十三、排查 Case（Q116–Q126）

<a id="q116"></a>

### Q116. 【必考】训练吞吐突然掉了 30%，怎么排查？

**答：** 先分层定位，从「是不是所有 rank 一起慢」开始：①看监控：各 rank 的 step time、GPU 利用率、显存、NCCL 时间、数据加载时间，判断是计算慢、通信慢还是等数据；②如果只有单个 rank 或单个节点慢，查 straggler：nvidia-smi 看降频（温度、功耗墙）、Xid 与 ECC、NVLink 错误、CPU steal、磁盘 IO，用 nccl-tests 复测；③如果全局都慢，查是否有人改了 batch 或序列长度、是否开了重计算、数据分布是否变长、是否换了并行配置或节点；④看通信：NCCL 是否走了慢路径（跨 rail、绕 PCIe）、是否网络拥塞或丢包；⑤最后查代码与配置：dataloader worker 数、pin_memory、checkpoint 频率、评估任务抢占。

<sub>![追问](assets/badges/follow.svg)</sub> **怎么快速判断是不是数据侧变慢？**  
**答：** 看 dataloader 等待时间（step 时间减计算时间）、队列深度、以及 GPU 利用率是否周期性掉到 0；用 nsys 或 torch profiler 看 H2D 拷贝与 CPU 线程，把预取关掉再打开做对比，或用固定假数据跑一轮基线。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q117"></a>

### Q117. 【必考】线上 TTFT 抖动、P99 飙升怎么查？

**答：** 先分「请求侧」与「系统侧」：①请求侧：输入长度分布是否变长（长 prompt 增多）、前缀缓存命中率是否下降（模板变了或请求变随机）、是否有突发流量；②系统侧：看队列等待时间、batch 内 token 数、抢占次数、prefill 是否被 decode 拖住（chunked prefill 是否生效）、KV 池是否接近满、CPU 是否瓶颈（overlap 与 CUDA Graph 是否生效）；③看是否与某次发布相关（新模型、新量化、新调度参数）。常用手段：按长度分桶看 P99、按实例看是否单实例异常、nsys 看单步时间线。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么扩容之后 P99 反而更差？**  
**答：** 可能是路由把长请求集中到了少数实例、前缀缓存命中率因扩容被打散（请求分到没缓存的实例），或新实例没预热（CUDA Graph、编译、权重加载）。所以扩容要配合前缀感知路由与预热。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q118"></a>

### Q118. 【必考】推理服务 OOM 怎么定位？

**答：** 先看 OOM 发生在哪：启动时 OOM（权重加运行时超了 gpu_memory_utilization）、运行中 OOM（KV 池耗尽、并发过高、超长请求、CUDA Graph 捕获占显存、碎片），还是某类请求触发（超长输入、多模态、大 batch）。手段：nvidia-smi 或 DCGM 看显存曲线、引擎日志看 KV 池使用率与抢占次数、torch.cuda.memory_summary 看分配与碎片、限制 max_model_len 与 max_num_seqs 复现。修复：调低 gpu_memory_utilization 留余量、限制最大上下文与并发、开 KV 量化或 offload、减少 CUDA Graph 分桶、排查泄漏（请求结束未释放 block）。

<sub>![追问](assets/badges/follow.svg)</sub> **KV 池没满但还 OOM 是什么原因？**  
**答：** 常见是显存碎片（非 KV 的大块临时分配失败）、激活峰值（大 batch prefill）、CUDA Graph 预留，或某次异常请求的超长 KV 把池吃满后没释放；看引擎的 allocated 与 reserved、以及 block 使用率的差异。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q119"></a>

### Q119. 【必考】NCCL hang 或超时怎么查？

**答：** ①先确认是 hang（卡住不返回）还是慢（超时）：看日志里的 rank、超时时间与最后一条 collective；②查节点与网络：dmesg 与 Xid、NVLink 状态、ibstat/iblinkinfo、交换机端口错误与丢包、GPUDirect 是否生效；③查是否「所有 rank 都到了集合通信点」：常见是某个 rank 在数据加载、保存 checkpoint 或异常分支没进入 collective，导致其他 rank 干等；④设 NCCL_DEBUG=INFO、NCCL_DEBUG_SUBSYS=COLL,NET 复现，看阻塞在哪个 rank；⑤常见坑：NCCL 超时时间太长（默认 1800s，训练可调到几分钟快速失败）、不同 rank 的 tensor 形状不一致、CUDA 流顺序错乱、P2P 与 SHM 配置问题。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 NCCL hang 往往是一个 rank 的问题？**  
**答：** 集合通信要求所有 rank 参与同一顺序的 collective；若某个 rank 提前退出、抛异常、或卡在别的 kernel 与 IO 上，其他 rank 就在原地等。所以排查要按 rank 逐个看它在做什么（py-spy、日志、GPU kernel 时间线）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q120"></a>

### Q120. 【必考】loss spike 或 NaN 的排查流程？

**答：** ①先看现象：是 spike 后恢复（常见于数据或学习率）还是持续 NaN（数值溢出、算子 bug）；②定位 step：记录每个 step 的 loss、grad norm、各层激活与梯度范数，找第一次异常；③回看那一步的数据：是否有异常样本（超长、乱码、重复、标签错误）、是否某个 batch 的序列长度分布突变；④查数值：grad norm 是否爆炸、是否 FP16 溢出（BF16 一般不溢出）、是否 attention logits 过大（无 mask 或 softmax 数值问题）、是否 loss scaling 异常；⑤查配置：学习率与 warmup、weight decay、初始化、是否新加了算子或改了并行；⑥止损：回滚到上一个 checkpoint、跳过坏数据、降学习率、加 grad clip、切 BF16、开激活重计算重算对比。

<sub>![追问](assets/badges/follow.svg)</sub> **spike 后恢复了还要管吗？**  
**答：** 要：反复的 spike 会浪费算力、影响最终质量，且可能是数据质量或优化器状态的慢性问题；应记录 spike 的频率与幅度，定位到具体数据源或超参，而不是只等它自己恢复。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q121"></a>

### Q121. 【高频】量化上线后精度掉点怎么定位？

**答：** ①先看掉点范围：是所有任务都掉，还是特定任务、长上下文、代码、数学掉；用固定评测集做 A/B，控制采样参数与 prompt 一致；②分层排查：权重还是激活量化（W4A16 只压权重，W8A8 压激活更容易掉）、group size 是否太小、scale 是否 per-tensor 导致 outlier 被截断、是否有层需要保留高精度（首末层、lm_head、部分投影）；③看推理侧：KV 量化是否叠加导致长上下文掉点、量化后输出是否变长或重复；④对比工具：逐层输出误差（余弦、相对误差）、困惑度、任务指标；⑤修复：换 AWQ/GPTQ 方法、调 group size、混合精度（敏感层保 BF16）、SmoothQuant 调 $\alpha$、用贴近线上分布的校准数据、必要时 QAT 微调。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么离线困惑度正常但线上任务掉点？**  
**答：** 线上输入分布（长上下文、系统提示、工具返回、多语言）与校准集不同，量化误差在分布外更容易放大；另外线上有采样、温度、结构化输出等约束，量化会改变概率分布尾部。所以校准集要覆盖线上场景，评测要按业务指标而不是只看困惑度。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q122"></a>

### Q122. 【高频】扩容后吞吐不升反降怎么查？

**答：** ①路由与负载：是否按前缀缓存感知路由、是否有热点实例或长请求集中；②缓存：扩容后缓存被打散，命中率下降导致 prefill 增加（加实例反而多算 prefill）；③并行与通信：TP/EP 组是否跨了机、是否引入跨机通信；④实例本身：新实例是否预热（权重加载、CUDA Graph、编译）、配置是否一致（max_num_seqs、量化、并行度）；⑤下游：网关、tokenizer、存储、监控成为新瓶颈；⑥PD 分离下 prefill 与 decode 配比失衡。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么前缀缓存会让「加机器」变慢？**  
**答：** 缓存是按实例本地的；加机器后同一前缀的请求被分散到不同实例，命中率下降，prefill 重算变多，吞吐反而降。解决要靠「前缀感知路由」（按前缀哈希路由到同一实例或共享缓存池）或全局 KV 池（Mooncake、LMCache）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q123"></a>

### Q123. 【高频】GPU 利用率低但请求在排队，怎么查？

**答：** 排队说明调度器认为不能塞更多（token 预算、显存、KV 不足），利用率低说明 GPU 在等：①CPU 瓶颈：调度循环、Python 开销、tokenizer 与 detokenizer、采样在 CPU 上；用 nsys 看 GPU 空泡与 CPU 线程；②同步点：每步 .item() 或 cuda sync、日志与指标采集同步；③KV 不足：调度器为保安全把 batch 压小、或频繁抢占重算；看 KV 池使用率与 preempted 计数；④负载不均：长请求占满某些实例、短请求排队；⑤PD 分离下 prefill 池空转等 decode 或反之；⑥kernel 太小或太多：小模型 decode 的 launch 开销占比高（上 CUDA Graph、融合）。

<sub>![追问](assets/badges/follow.svg)</sub> **怎么区分「CPU 瓶颈」和「KV 不足」？**  
**答：** 看指标：KV 池使用率接近 100%、preempted 计数上涨，是 KV 不足；GPU 空泡大、CPU 单核打满、nsys 里 CPU 线程在跑，是 CPU 瓶颈。也可以临时调大 max_num_seqs 或关掉 CUDA Graph 做对比实验。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q124"></a>

### Q124. 【高频】投机解码上线后反而变慢怎么查？

**答：** ①看接受率：草稿模型与目标模型分布差异大、温度高、任务类型不匹配（长 CoT 自我纠错、开放式创作）都会让接受率低；②看 batch：大 batch 下目标模型已接近算力受限，验证 $k+1$ 个位置的额外计算变贵，收益消失；③看草稿开销：草稿模型太大或太慢、草稿与目标没共享 KV 与前缀导致重复计算；④看实现：验证的 tree attention 与 mask 是否有额外拷贝、是否破坏了 CUDA Graph、是否引入了额外同步；⑤看端到端：投机改变了输出分布，若输出变长则总耗时反而增加。修复：调小 $k$、按任务与温度自适应开关、换同源 MTP 或 EAGLE 草稿、限制在小 batch 使用。

<sub>![追问](assets/badges/follow.svg)</sub> **投机解码在什么 batch 下最划算？**  
**答：** 小 batch、低并发时 decode 是纯带宽受限，验证多 token 几乎不增加权重读取，收益最大；batch 大到算力受限后收益递减甚至为负，所以要按 batch 动态开关或调 $k$。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q125"></a>

### Q125. 【高频】GPU 掉卡、Xid 报错、ECC 错误怎么排查与止损？

**答：** ①看日志：dmesg 里的 NVRM 与 Xid 号、nvidia-smi -q 的 ECC 与 row remap、DCGM 的 GPU 健康字段；②常见 Xid：13/31 多为非法访问或应用 bug，48/63/64 与 ECC 或行重映射相关，74 是 NVLink 错误，79 是 GPU 掉总线，94/95 是 ECC 错误，119/120 与 GSP 固件相关；③止损：把节点置为不可调度、迁移或重启任务、必要时重启节点；④确认硬件：dcgmi diag 跑诊断、ECC 计数是否增长、NVLink 错误是否持续，持续增长就报修换卡；⑤预防：定期健康检查、checkpoint 与自动续训、故障节点隔离与重调度、冗余与热备。

<sub>![追问](assets/badges/follow.svg)</sub> **ECC 错误一定要换卡吗？**  
**答：** 单次可纠正错误（corrected）可以观察；持续增长或出现不可纠正错误（uncorrectable、DBE）通常要隔离该卡并报修，因为会静默污染训练结果。看 row remap 是否耗尽也是判断依据。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q126"></a>

### Q126. 【高频】训练 loss 正常但评测指标明显掉点，怎么排查是不是数据或流程问题？

**答：** ①先确认评测本身：评测脚本与模板版本是否变了、few-shot 示例是否一致、tokenizer 与 chat template 是否匹配、评测集是否泄漏或被改动、解码参数（温度、top_p、max_len）是否一致；②数据：训练集与评测集泄漏或分布偏移、去重与 n-gram 重叠检查、标签与模板格式错（SFT loss mask 错位、chat template 不一致、EOS 位置错）、多轮数据 role 顺序；③流程：数据配比与采样权重、课程学习与退火阶段、checkpoint 选点（是否选了 loss 最低但泛化差的）、混合精度与量化、并行配置改变导致的有效 batch 与学习率变化；④模型侧：是否过拟合、是否灾难性遗忘（混入通用数据）、是否评测任务能力被 RL 或微调挤掉。

<sub>![追问](assets/badges/follow.svg)</sub> **怎么快速判断是数据问题还是训练问题？**  
**答：** 用同一评测脚本对「旧 checkpoint、新 checkpoint、旧数据训的模型、新数据训的模型」做对照；再看训练 loss 与验证集曲线是否分叉；抽查训练样本与评测样本的重叠与格式；若 loss 正常但所有任务普降，优先怀疑评测流程或数据模板。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="s14"></a>

## 十四、数据与训练工程（Q127–Q135）

<a id="q127"></a>

### Q127. 【高频】sequence packing 怎么做？attention mask 与 position id 怎么处理？

**答：** 把多条短样本拼成一条长序列（用 EOS 或分隔符），减少 padding 浪费、提高 token 利用率（短样本多时利用率可从 50% 提到 90% 以上）。关键：①attention mask 要阻止跨样本注意力（block-diagonal mask，或用 varlen 接口传 cu_seqlens）；②position id 每条样本从 0 重新计数（否则 RoPE 位置错乱）；③loss mask 要排除 padding 与分隔符；④按长度排序或装箱（best-fit decreasing）减少碎片，但要打散顺序避免偏差；⑤SFT 与预训练都可做，长上下文训练注意别把超长样本截断。实现上用 FlashAttention 的 varlen 接口（cu_seqlens）最省显存，比构造 $s \times s$ mask 快得多。

<sub>![追问](assets/badges/follow.svg)</sub> **变长序列还要分桶吗？**  
**答：** 要：packing 解决「一条序列内塞多个样本」，分桶（按长度分组、动态 batch）解决「一个 batch 内样本长度差异大导致 padding 浪费」；两者常一起用：先按长度分桶，再在桶内 packing，并配合动态 batch 让每批 token 数接近。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q128"></a>

### Q128. 【高频】DataLoader 成为瓶颈怎么定位与优化？

**答：** 现象：GPU 利用率周期性掉、每步在等数据。定位：把读取、解码、tokenize、collate、H2D 拷贝分别计时，看是 IO 慢还是 CPU 慢；看 dataloader 队列是否空、worker 是否被 GIL 或进程数限制。优化：多 worker 加 prefetch 加 pin_memory、预处理离线化（提前 tokenize 成 memmap 或 webdataset）、顺序读大文件而非随机小文件、减少 Python 对象开销、用 DALI 或 torchdata 流式加载、本地 NVMe 缓存，以及让读取与训练重叠。

<sub>![追问](assets/badges/follow.svg)</sub> **worker 越多越好吗？**  
**答：** 不是：worker 太多会抢 CPU 与内存带宽、上下文切换开销大，还可能 OOM（每个 worker 一份数据副本）；一般按 CPU 核数、IO 类型与样本大小调，观察 GPU 是否还有等待。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q129"></a>

### Q129. 【高频】SFT 的 loss mask 与多轮对话数据怎么组织？

**答：** SFT 只对 assistant 的回复算 loss：把 system、user、tool 的 token mask 掉（label 置为 -100），assistant 的 token 才计入交叉熵；多轮对话要把整段历史拼成一条序列，每轮 assistant 回复都算 loss（或只算最后一轮，视目标而定），并用 chat template 严格对齐推理时的格式。要点：①template 与推理一致（角色标记、分隔符、EOS）；②EOS 必须作为可学习的终止符；③多轮中工具返回与系统提示也要 mask；④序列超长时截断策略要保留关键轮次；⑤注意 padding 与 packing 时的 loss mask 对齐。

<sub>![追问](assets/badges/follow.svg)</sub> **loss mask 错位会有什么现象？**  
**答：** 模型学会生成 user 的话或复读 prompt、输出格式不稳、评测掉点但 loss 看起来正常（因为算的是错位置的 loss）；排查时打印一条样本的 token 与 label 对照即可发现。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q130"></a>

### Q130. 【高频】数据配比、去重与质量过滤对训练有什么影响？

**答：** 配比决定能力分布：代码、数学、多语言、通用按目标能力加权，常用「主阶段加退火阶段」调比例，避免小数据域被大域淹没；去重（MinHash/SimHash，文档级与段落级）能减少记忆与重复计算、提升多样性，重复数据过多会让模型复读、评测掉点；质量过滤（分类器打分、规则如长度、符号比例、语言识别、去噪）直接决定上限。工程上要：可复现的采样权重、去重索引、数据版本与血缘，以及避免评测集泄漏（decontamination）。

<sub>![追问](assets/badges/follow.svg)</sub> **数据重复为什么会让模型变差？**  
**答：** 重复样本被多次看到，等于给这部分数据加权、挤占其他数据的学习机会；还会让模型倾向记忆而非泛化，长尾与重复同时出现时评测明显掉点。去重后同样 token 预算能覆盖更多内容。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q131"></a>

### Q131. 【进阶】训练数据加载与 checkpoint 恢复如何保持一致？

**答：** 恢复时要保证「数据顺序、随机状态、优化器状态」三者一致：①保存 dataloader 与 sampler 的进度（epoch、已消费样本数、shuffle 种子与状态），恢复时跳过已消费部分或从断点续采；②保存 RNG 状态（torch、cuda、numpy、python）；③保存优化器、学习率调度器、梯度缩放器的状态；④数据版本与 tokenizer 版本要记录（否则恢复后数据不同）；⑤分布式下每个 rank 的数据分片与全局顺序要一致。测试方法：中断后恢复跑若干步，与不中断的对照组比较 loss 与数据顺序是否一致。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么恢复后 loss 会突然跳一下？**  
**答：** 常见原因：数据顺序没恢复（看到了不同分布）、RNG 没恢复（dropout 与采样不同）、优化器状态缺失（动量与二阶矩归零）、学习率调度器从错误位置恢复，或梯度累积的中间状态丢失。逐项对照即可定位。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q132"></a>

### Q132. 【高频】长上下文训练的数据组织有什么特殊处理？

**答：** ①长度上采样：长样本天然稀少，要按长度分桶并提高长样本采样比例；②packing：长文本按文档边界拼接，避免跨文档 attention，position id 重置；③课程与阶段式训练：先短后长（如 4K → 32K → 128K），配合 RoPE base 调整与继续训练；④数据构造：长文档、书籍、代码仓库、多轮对话、needle-in-haystack 合成数据；⑤显存与并行：长序列要 CP 或 SP、激活重计算、序列并行、变长 kernel；⑥评测要覆盖不同位置与长度的召回（lost in the middle）。

<sub>![追问](assets/badges/follow.svg)</sub> **长上下文训练最贵的部分是什么？**  
**答：** attention 的 $O(s^2)$ 计算与激活显存；所以长上下文训练要用 FlashAttention、CP 或序列并行、激活重计算，以及稀疏或混合注意力来压成本，数据上则要保证长样本的密度与质量。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q133"></a>

### Q133. 【进阶】多模态训练的数据与 infra 有什么特点？

**答：** ①数据：图文对与视频-文本对，需解码、缩放、切 patch、tokenize，视觉编码（ViT）本身很重，IO 与 CPU 解码是瓶颈；②变长：图像与视频的 token 数差异大（分辨率、时长），要按 token 预算分桶、动态 batch；③模型：视觉编码器加 projector 加 LLM，常分阶段训练（先对齐再联合），视觉塔可冻结或低学习率；④并行：图像 token 多导致序列长，需要序列并行或 CP，视觉塔与 LLM 可分别并行；⑤数据质量与去重更难（感知哈希、跨模态去重）；⑥推理：图像预处理、视觉编码与 prefill 解耦，多模态 KV 与缓存策略。

<sub>![追问](assets/badges/follow.svg)</sub> **视频数据为什么特别贵？**  
**答：** 解码与抽帧是 CPU 与 IO 密集，视频 token 数随时长线性增长（甚至需要 3D patch），存储与带宽成本高；常用抽帧、降分辨率、关键帧策略与离线预处理来平衡质量与成本。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q134"></a>

### Q134. 【高频】RL 训练（GRPO/PPO）的数据组织与 rollout 管理有哪些坑？

**答：** ①prompt 集要难度分层与去重，避免全对或全错（组内奖励无方差则优势为 0、白算）；②每个 prompt 采一组 $G$ 条，长度差异大导致长尾拖慢整组，需要长度分桶、partial rollout、超时截断与丢弃策略；③rollout 与训练的数据交接：token、logprob、mask、reward 要严格对齐，off-policy 程度要用重要性采样（TIS/MIS）或限制陈旧度；④长 CoT 的截断处理（超长样本如何算 loss 与优势）；⑤工具与环境返回要可复现；⑥数据要防止评测集泄漏与 reward hacking；⑦吞吐：rollout 占大头，要异步、分池、动态 batch，并监控每步的生成 token 数、接受率、截断率。

<sub>![追问](assets/badges/follow.svg)</sub> **组内全对或全错为什么是问题？**  
**答：** GRPO 的优势是组内相对值，若一组回答奖励全相同， $r_i - \text{mean} = 0$，梯度为 0，这条 prompt 白采；所以要做难度过滤与动态采样（丢弃方差为 0 的组、补采），把算力花在有区分度的样本上。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q135"></a>

### Q135. 【进阶】合成数据与数据清洗 pipeline 如何工程化？怎么防止模型塌缩？

**答：** pipeline：生成（教师模型、规则、程序化构造）→ 验证（执行结果、规则校验、模型打分、交叉一致性）→ 去重与多样性控制（去重、去模板化、按主题与难度分层）→ 配比与版本化（与真实数据混合、记录血缘）→ 回归评测（防能力退化与评测污染）。防塌缩：①合成数据不能完全替代真实数据，保持真实数据比例；②多源、多模型、多温度采样增加多样性；③严格过滤，只保留可验证的正确样本；④避免「模型生成→模型训练」的闭环自噬，定期引入新的人类与真实数据；⑤监控输出熵、重复率、长度分布与评测指标。

<sub>![追问](assets/badges/follow.svg)</sub> **怎么判断合成数据把模型训坏了？**  
**答：** 看多样性指标（输出熵、n-gram 重复率、长度分布）、看真实评测集（不是合成分布）上的表现、看生成样本是否模板化与同质化；若模型输出越来越单一、遇到分布外问题崩掉，就是塌缩信号。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="code"></a>

## 代码清单

`code/` 下 12 段手撕代码，Python 文件均带自测（直接 `python code/xxx.py` 可跑，9 个已验证通过；CUDA / C++ 文件需自行用 nvcc / g++ 编译）：

| 文件 | 说明 |
|---|---|
| `code/mha.py` | 带因果 mask 的 Multi-Head Attention（对照 torch SDPA 自测） |
| `code/softmax.py` | 数值稳定的 softmax（验证不减最大值会 nan） |
| `code/gqa.py` | GQA 分组 KV 共享 attention（含 KV 头到 Q 头的映射） |
| `code/rope.py` | RoPE 旋转位置编码（验证保范数与相对位置性质） |
| `code/rmsnorm.py` | RMSNorm |
| `code/sampling.py` | top-k / top-p 采样（含温度 0 退化） |
| `code/block_allocator.py` | PagedAttention 物理块分配器：引用计数 + fork + copy-on-write |
| `code/prefix_cache.py` | LRU 前缀缓存（OrderedDict） |
| `code/reduce_sum.cu` | CUDA reduction：grid-stride + warp shuffle + 原子加 |
| `code/softmax_warp.cu` | CUDA softmax：one warp per row |
| `code/spsc_ring_buffer.hpp` | C++ 无锁 SPSC 环形队列（acquire-release） |
| `code/lora.py` | LoRA 层与 merge（验证初始 ΔW=0、merge 前后一致） |

---

<a id="layout"></a>

## 仓库结构

```
ai-infra-interview-guide/
├── README.md          # 135 题正文 + 知识地图 + 目录（本文件）
├── assets/            # 字标（logo-dark/light.svg）+ 知识地图 + 标签小图（badges/*.svg），均浅色/深色自适应
├── code/              # 12 段手撕代码 + 自测（9 段 Python 可直接跑）
├── CONTRIBUTING.md    # 题目格式与 PR 约定
├── CHANGELOG.md       # 版本记录
└── LICENSE            # MIT
```

<a id="contribute"></a>

## 参与贡献

发现错误、想补题或改答案，欢迎提 Issue / PR，规则见 [CONTRIBUTING.md](CONTRIBUTING.md)。新题请按统一格式（一题一个 `###` 标题，题与题之间用 `---` 分隔）：

```markdown
### Qxxx. 【必考|高频|进阶|加分】题干

**答：** 答案要点（含关键数字与公式）

<sub>![追问](assets/badges/follow.svg)</sub> **追问的问题**  
**答：** 追问的回答
```

<a id="changelog"></a>

## 更新日志

见 [CHANGELOG.md](CHANGELOG.md)。

<a id="license"></a>

## 协议与声明

- 本仓库内容以 [MIT License](LICENSE) 发布；欢迎转载与二次整理，注明出处即可。  
- 题目与答案来自公开资料与作者整理，关键数字（显存、算力、带宽、延迟）为常见硬件规格下的量级估算，具体以官方文档与实测为准。  
- 发现错误请提 Issue，会持续修正。
