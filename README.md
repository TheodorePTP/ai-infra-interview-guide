<br>

<p align="center">
  <a href="assets/logo-light.svg#gh-light-mode-only"><img src="assets/logo-light.svg#gh-light-mode-only" alt="AI Infra Interview Guide" width="400"></a>
  <a href="assets/logo-dark.svg#gh-dark-mode-only"><img src="assets/logo-dark.svg#gh-dark-mode-only" alt="AI Infra Interview Guide" width="400"></a>
</p>

<br>

# AI Infra 面试指南 · 152 问（2027 版）

![questions](https://img.shields.io/badge/questions-152-blue) ![topics](https://img.shields.io/badge/topics-14-green) ![tags](https://img.shields.io/badge/必考-43-red) ![tags](https://img.shields.io/badge/高频-77-orange) ![tags](https://img.shields.io/badge/进阶-22-yellow) ![tags](https://img.shields.io/badge/加分-10-purple) ![python](https://img.shields.io/badge/python-3.9%2B-blue) ![license](https://img.shields.io/badge/license-MIT-green)

<a id="map"></a>

## 知识地图

四层自上而下，逐层递进：**算得清 → 跑得动 → 撑得住 → 拉开差距**。

<a href="#toc"><img src="assets/knowledge-map.svg" alt="面试知识地图：152 题 / 14 专题 / 四层结构" width="100%"></a>

<p><b>① 算得清</b> <a href="#s1">显存与计算量估算</a> · <a href="#s2">并行与分布式训练</a><br>
<b>② 跑得动</b> <a href="#s3">推理基础与指标</a> · <a href="#s4">KV Cache 优化</a> · <a href="#s5">推理引擎与调度</a> · <a href="#s6">量化与低精度</a><br>
<b>③ 撑得住</b> <a href="#s7">MoE 与长上下文</a> · <a href="#s8">通信、网络与集群</a> · <a href="#s9">Kernel 性能调优</a><br>
<b>④ 拉开差距</b> <a href="#s10">前沿热点</a> · <a href="#s11">手撕代码</a> · <a href="#s12">系统设计</a> · <a href="#s13">排查 Case</a> · <a href="#s14">数据与训练工程</a></p>

<a id="toc"></a>

## 目录

- [一、显存与计算量估算](#s1)
    - [Q1. 【必考】70B 模型全参数训练需要多少显存？ZeRO-1/2/3 各能省到多少？](#q1)
    - [Q2. 【必考】KV Cache 显存怎么算？70B、GQA 8 组、128 维、80 层、BF16，32K 上下文占多少？](#q2)
    - [Q3. 【高频】推理时显存都被什么占了？为什么 vLLM 一启动 nvidia-smi 就显示 90%？](#q3)
    - [Q4. 【高频】激活显存怎么估？为什么它随 batch 和序列长度增长得这么快？](#q4)
    - [Q5. 【必考】训练 70B 模型、1T token 需要多少 FLOPs？用 1000 张 H100 要多久？](#q5)
    - [Q6. 【必考】batch=1、seq=2048 时，prefill 和 decode 各自慢在哪？用 roofline 解释。](#q6)
    - [Q7. 【必考】MFU 怎么算？为什么常见只有 35%–50%？](#q7)
    - [Q8. 【进阶】一个 8 卡节点、每卡 80GB，用 ZeRO-3 加激活重计算最多能训多大 dense 模型？](#q8)
- [二、并行策略与分布式训练](#s2)
    - [Q9. 【必考】DP、TP、PP、ZeRO 各切什么、通信什么、适合什么规模？](#q9)
    - [Q10. 【必考】TP 的列并行与行并行怎么切？为什么每层需要 2 次 all-reduce？](#q10)
    - [Q11. 【必考】PP 的气泡怎么算？1F1B 为什么能省显存？](#q11)
    - [Q12. 【必考】ZeRO-1/2/3 的显存与通信如何权衡？为什么 ZeRO-3 常更慢？](#q12)
    - [Q13. 【高频】混合精度训练为什么需要 FP32 主权重？loss scaling 怎么工作？](#q13)
    - [Q14. 【高频】梯度累积与 PP 的 micro-batch 有什么区别？全局 batch 怎么换算？](#q14)
    - [Q15. 【高频】FSDP / FSDP2 的 wrap 策略、DTensor 与 prefetch 怎么调？](#q15)
    - [Q16. 【高频】激活重计算（activation checkpointing）怎么选？selective recompute、offload 的收益和代价怎么算？](#q16)
    - [Q17. 【进阶】SP（序列并行）与 CP（上下文并行）有什么区别？Megatron 的 SP 到底省了什么？](#q17)
    - [Q18. 【高频】MoE 训练的并行怎么组织？为什么需要 EP 加 all-to-all？](#q18)
    - [Q19. 【进阶】3D 并行的 rank 排布原则？给一个 1024 卡训 400B 模型的方案。](#q19)
    - [Q20. 【加分】DualPipe、zero-bubble 这些新流水线调度解决了什么？为什么 2025 年后又火了？](#q20)
- [三、推理基础与指标](#s3)
    - [Q21. 【必考】prefill 与 decode 的计算特性差异？为什么一个 compute-bound、一个 memory-bound？](#q21)
    - [Q22. 【必考】TTFT、TPOT、ITL、throughput、goodput 的定义与关系？](#q22)
    - [Q23. 【高频】推理吞吐与延迟怎么权衡？给定 SLO 怎么选 batch？](#q23)
    - [Q24. 【必考】PagedAttention 解决什么问题？block table 怎么工作？](#q24)
    - [Q25. 【必考】prefix caching / prompt caching 的原理与收益边界？](#q25)
    - [Q26. 【高频】vLLM、SGLang、TensorRT-LLM 的核心差异是什么？](#q26)
    - [Q27. 【高频】推理引擎的调度器做什么？chunked prefill 解决什么问题？](#q27)
    - [Q28. 【必考】投机解码的原理？加速比公式与失效场景？](#q28)
    - [Q29. 【高频】MTP、EAGLE、Medusa 这些「自投机」方法有什么区别？工程落地有哪些坑？](#q29)
    - [Q30. 【进阶】如何给推理服务做压测与容量规划？](#q30)
- [四、KV Cache 与注意力优化](#s4)
    - [Q31. 【必考】MHA、MQA、GQA、MLA 的区别？各自 KV Cache 大小怎么比？](#q31)
    - [Q32. 【必考】FlashAttention 为什么快？online softmax 怎么推导？](#q32)
    - [Q33. 【高频】FlashAttention-2、FlashAttention-3 与 FlashAttention-4 的演进与改进点？](#q33)
    - [Q34. 【加分】FlashMLA 是什么？MLA 的 KV 压缩在 kernel 层面怎么落地？](#q34)
    - [Q35. 【高频】RoPE 是什么？长度外推有哪些方法？](#q35)
    - [Q36. 【进阶】KV Cache 量化为什么 K 比 V 难？有哪些方法？](#q36)
    - [Q37. 【高频】滑动窗口注意力（SWA）与选择性 KV 加载（DuoAttention / Quest）怎么做？混合注意力架构的 KV 管理有哪些坑？](#q37)
    - [Q38. 【进阶】KV Cache 的 offload 与分层缓存（GPU→CPU→SSD）怎么做？LMCache 这类方案解决什么问题？](#q38)
    - [Q39. 【加分】Attention sink 是什么？为什么长上下文里 KV 驱逐（eviction）会掉点，StreamingLLM 怎么解决？](#q39)
    - [Q40. 【进阶】长上下文训练中 Ring Attention、Ulysses、CP 怎么选？](#q40)
- [五、推理引擎与调度](#s5)
    - [Q41. 【必考】vLLM 由哪些模块组成？一个请求从进入到返回经历什么？](#q41)
    - [Q42. 【必考】continuous batching 在引擎里如何实现？调度每一步做什么？](#q42)
    - [Q43. 【高频】SGLang 的 RadixAttention 与 vLLM 的前缀缓存有什么区别？基数树怎么实现复用与淘汰？](#q43)
    - [Q44. 【高频】preemption（抢占）是什么？recompute 与 swap 怎么选？](#q44)
    - [Q45. 【高频】CUDA Graph 在推理中怎么用？piecewise CUDA Graph 是什么？](#q45)
    - [Q46. 【高频】推理的 CPU 瓶颈体现在哪？怎么优化？](#q46)
    - [Q47. 【加分】推理引擎里的 overlap scheduling（计算与调度重叠）是什么？为什么 vLLM V1 和 SGLang 都强调它？](#q47)
    - [Q48. 【高频】结构化输出（JSON、正则）如何实现？如何不拖慢 decode？](#q48)
    - [Q49. 【高频】确定性推理（Batch-Invariance / Determinism）为什么难？为什么 temperature=0 换个 batch 结果也会变，如何解决？](#q49)
    - [Q50. 【进阶】多 LoRA 与多模型服务怎么做？](#q50)
    - [Q51. 【进阶】PD 分离里 KV 怎么从 Prefill 节点传到 Decode 节点？带宽怎么估？](#q51)
- [六、量化与低精度](#s6)
    - [Q52. 【必考】量化有哪些路线？PTQ 与 QAT 的区别？](#q52)
    - [Q53. 【必考】GPTQ 与 AWQ 的原理区别？](#q53)
    - [Q54. 【必考】SmoothQuant 解决什么问题？](#q54)
    - [Q55. 【必考】FP8 的 E4M3 与 E5M2 怎么选？per-tensor 与 per-block scaling 差别？](#q55)
    - [Q56. 【高频】INT4 与 FP4 量化的难点与缓解手段？](#q56)
    - [Q57. 【高频】量化模型为什么有时比 BF16 更慢？](#q57)
    - [Q58. 【加分】量化 kernel 为什么对 group size、打包格式这么敏感？Marlin、CUTLASS、Triton 怎么选？](#q58)
    - [Q59. 【进阶】低精度训练怎么从 FP8 走到 FP4？MXFP8 / NVFP4 与 Blackwell 的低精度训练栈是什么？](#q59)
- [七、MoE、稀疏与长上下文](#s7)
    - [Q60. 【必考】MoE 的基本结构？总参数量与激活参数量的关系？](#q60)
    - [Q61. 【必考】MoE 的负载均衡怎么做？aux loss 与 aux-loss-free 的区别？](#q61)
    - [Q62. 【高频】MoE 的 all-to-all 通信量怎么算？如何优化？](#q62)
    - [Q63. 【必考】DeepSeek-V3 的 MLA 是什么？为什么能压缩 KV Cache？](#q63)
    - [Q64. 【高频】DeepSeek-V3 的 FP8 训练是怎么做的？](#q64)
    - [Q65. 【高频】DeepEP 是什么？解决什么问题？](#q65)
    - [Q66. 【高频】稀疏注意力 DSA 与 NSA 是什么？为什么成为热点？](#q66)
    - [Q67. 【进阶】线性注意力、SSM、Mamba 与混合架构对推理 infra 的影响？](#q67)
    - [Q68. 【高频】长上下文推理的工程优化组合拳是什么？](#q68)
    - [Q69. 【进阶】MoE 推理在 EP 大组（EP64、EP320）下有哪些系统问题？](#q69)
    - [Q70. 【进阶】推理侧的 MoE 负载均衡怎么做？EPLB 与冗余专家是什么？](#q70)
    - [Q71. 【加分】MoE 推理的 grouped GEMM、token permute / unpermute 是怎么做的？为什么它决定 MoE 推理性能？](#q71)
- [八、通信、网络与集群](#s8)
    - [Q72. 【必考】All-Reduce、All-Gather、Reduce-Scatter、All-to-All 分别用在哪？](#q72)
    - [Q73. 【必考】Ring 与 Tree All-Reduce 的差异？NCCL 怎么选？](#q73)
    - [Q74. 【高频】NVLink、NVSwitch、InfiniBand、RoCE 的区别与定位？](#q74)
    - [Q75. 【高频】RDMA 与 GPUDirect RDMA 是什么？](#q75)
    - [Q76. 【进阶】为什么大规模集群采用 rail-optimized 拓扑？](#q76)
    - [Q77. 【进阶】超节点（GB200 NVL72 这类）是什么？scale-up 域变大对并行策略和推理架构有什么影响？](#q77)
    - [Q78. 【高频】集合通信的 bus bandwidth 怎么算？怎么判断是否打满链路？](#q78)
    - [Q79. 【高频】一次 all-reduce 的通信量是多少？TP=8、hidden=8192、batch×seq=8192、BF16 时每层多少？](#q79)
    - [Q80. 【高频】通信与计算如何重叠？有哪些坑？](#q80)
    - [Q81. 【高频】checkpoint 保存与恢复如何优化？](#q81)
    - [Q82. 【高频】AI 分布式存储（3FS / Lustre / 对象存储 + 本地 NVMe 缓存）怎么设计？如何撑住万卡数据读取与 TB 级 Checkpoint 写入？](#q82)
    - [Q83. 【高频】千卡训练的常见故障与容错机制？](#q83)
    - [Q84. 【高频】GPU 集群调度（Slurm vs Kubernetes）有什么区别？Gang Scheduling 与拓扑感知调度怎么做？](#q84)
- [九、Kernel 与 GPU 性能调优](#s9)
    - [Q85. 【必考】GPU 硬件架构（SM、SRAM、L2、HBM）怎么影响 LLM 性能？H100、H200、B200 的算力与带宽拐点怎么算？](#q85)
    - [Q86. 【必考】一个 CUDA kernel 的优化流程是什么？](#q86)
    - [Q87. 【高频】如何用 nsys 与 Nsight Compute 定位推理慢的原因？](#q87)
    - [Q88. 【必考】warp divergence、bank conflict、register spill 是什么？怎么解决？](#q88)
    - [Q89. 【高频】为什么 GEMM 要用 tensor core？MMA 的 tile 与 warp 怎么组织？](#q89)
    - [Q90. 【必考】FlashAttention 在 kernel 层面的优化点有哪些？](#q90)
    - [Q91. 【高频】推理中 attention kernel 的优化点有哪些？](#q91)
    - [Q92. 【高频】算子融合的收益如何估算？举一个 LLM 中的例子。](#q92)
    - [Q93. 【高频】torch.compile 与 Triton 在 LLM 中怎么用？有哪些坑？](#q93)
    - [Q94. 【进阶】persistent kernel 与 warp specialization 是什么？](#q94)
    - [Q95. 【加分】Hopper/Blackwell 的 TMA、wgmma/tcgen05、cluster 是什么？写 kernel 时怎么用？](#q95)
- [十、前沿热点与工程实践](#s10)
    - [Q96. 【必考】PD 分离是什么？为什么火？有哪些实现？](#q96)
    - [Q97. 【高频】RLHF 与 GRPO 的 infra 架构是什么？](#q97)
    - [Q98. 【高频】Agentic RL 与工具调用训练对 infra 有什么要求？](#q98)
    - [Q99. 【高频】推理时扩展（test-time scaling、长 CoT）对系统提出什么挑战？](#q99)
    - [Q100. 【必考】DeepSeek-V3 与 R1 在 infra 上有哪些关键创新？](#q100)
    - [Q101. 【高频】推理成本如何优化？从哪些维度降本？](#q101)
    - [Q102. 【高频】2026–2027 年大模型 infra 的热点方向有哪些？](#q102)
    - [Q103. 【高频】国产算力与异构卡（昇腾 NPU / AMD ROCm / 跨厂商混训）适配大模型训推有哪些核心挑战与工程实践？](#q103)
    - [Q104. 【加分】视频生成 / DiT 模型的训练与推理 infra 有什么特点？和 LLM 的差别在哪？](#q104)
    - [Q105. 【加分】Agent 沙箱与代码执行环境（Firecracker、gVisor、E2B）在 infra 上怎么设计？为什么 Agentic RL 需要它？](#q105)
    - [Q106. 【高频】Agent 长时程任务的上下文与状态管理，对推理 infra 提出什么要求？](#q106)
- [十一、手撕代码](#s11)
    - [Q107. 【必考】手写数值稳定的 softmax，并解释为什么要减最大值。](#q107)
    - [Q108. 【高频】手写 RMSNorm，并说明它比 LayerNorm 省在哪。](#q108)
    - [Q109. 【高频】手写 RoPE（旋转位置编码）。](#q109)
    - [Q110. 【高频】手写 top-k 与 top-p（nucleus）采样。](#q110)
    - [Q111. 【必考】手写带因果 mask 的 Multi-Head Attention。](#q111)
    - [Q112. 【高频】手写 GQA（分组 KV 共享）的 attention，KV 头如何映射到 Q 头。](#q112)
    - [Q113. 【必考】手写 FlashAttention 前向（分块 Tiling + Online Softmax）。](#q113)
    - [Q114. 【高频】手写 MoE Router（Top-K 路由、稀疏分发与负载均衡损失）。](#q114)
    - [Q115. 【高频】手写 LoRA 层（含合并到基座权重）。](#q115)
    - [Q116. 【进阶】手写 PagedAttention 的 block allocator（含引用计数与 fork）。](#q116)
    - [Q117. 【进阶】手写 LRU 前缀缓存（prefix cache）。](#q117)
    - [Q118. 【高频】手写投机解码的拒绝采样与残差修正（Speculative Decoding Rejection Sampling）。](#q118)
    - [Q119. 【高频】手写 CUDA reduction（warp shuffle 版）。](#q119)
    - [Q120. 【高频】手写 CUDA softmax（one warp per row 版）。](#q120)
    - [Q121. 【进阶】手写 Triton 融合 RMSNorm Kernel（含访存分析与 mask 处理）。](#q121)
    - [Q122. 【高频】手写 C++ 无锁 SPSC ring buffer。](#q122)
- [十二、系统设计](#s12)
    - [Q123. 【必考】设计一个支持多租户的在线推理服务。](#q123)
    - [Q124. 【高频】设计 PD 分离的推理集群。](#q124)
    - [Q125. 【必考】设计一个超大规模 MoE 模型（如 671B DeepSeek-V3）的线上推理部署架构。](#q125)
    - [Q126. 【高频】设计前缀缓存感知的路由与调度。](#q126)
    - [Q127. 【高频】设计一个 Agent 推理服务。](#q127)
    - [Q128. 【加分】设计一个支持 100 万 token 上下文的推理服务。](#q128)
    - [Q129. 【高频】设计 RLHF 与 GRPO 训练系统。](#q129)
    - [Q130. 【高频】设计千卡训练任务的容错与断点续训。](#q130)
    - [Q131. 【进阶】设计一个跨集群的推理容量调度与弹性伸缩系统。](#q131)
- [十三、排查 Case](#s13)
    - [Q132. 【必考】训练吞吐突然掉了 30%，怎么排查？](#q132)
    - [Q133. 【必考】NCCL hang 或超时怎么查？](#q133)
    - [Q134. 【必考】loss spike 或 NaN 的排查流程？](#q134)
    - [Q135. 【高频】GPU 掉卡、Xid 报错、ECC 错误怎么排查与止损？](#q135)
    - [Q136. 【高频】训练 loss 正常但评测指标明显掉点，怎么排查是不是数据或流程问题？](#q136)
    - [Q137. 【高频】MoE 训练/推理出现负载不均、专家热点、all-to-all 变慢，怎么排查？](#q137)
    - [Q138. 【高频】RL / GRPO 训练不收敛、reward 塌缩、KL 爆炸或 rollout 吞吐暴跌怎么排查？](#q138)
    - [Q139. 【必考】线上 TTFT 抖动、P99 飙升怎么查？](#q139)
    - [Q140. 【必考】推理服务 OOM 怎么定位？](#q140)
    - [Q141. 【高频】GPU 利用率低但请求在排队，怎么查？](#q141)
    - [Q142. 【高频】扩容后吞吐不升反降怎么查？](#q142)
    - [Q143. 【高频】投机解码上线后反而变慢怎么查？](#q143)
    - [Q144. 【高频】量化上线后精度掉点怎么定位？](#q144)
- [十四、数据与训练工程](#s14)
    - [Q145. 【高频】sequence packing 怎么做？attention mask 与 position id 怎么处理？](#q145)
    - [Q146. 【高频】DataLoader 成为瓶颈怎么定位与优化？](#q146)
    - [Q147. 【高频】SFT 的 loss mask 与多轮对话数据怎么组织？](#q147)
    - [Q148. 【高频】大规模预训练与合成数据流水线（去重、配比、过滤、去污染与防模型塌缩）如何工程化？](#q148)
    - [Q149. 【进阶】训练数据加载与 checkpoint 恢复如何保持一致？](#q149)
    - [Q150. 【高频】长上下文训练的数据组织有什么特殊处理？](#q150)
    - [Q151. 【进阶】多模态训练的数据与 infra 有什么特点？](#q151)
    - [Q152. 【高频】RL 训练（GRPO/PPO）的数据组织与 rollout 管理有哪些坑？](#q152)
---

<a id="s1"></a>

## 一、显存与计算量估算（Q1–Q8）

<a id="q1"></a>

### Q1. 【必考】70B 模型全参数训练需要多少显存？ZeRO-1/2/3 各能省到多少？

**答：** 先建立一个画面：训练时显存里装的不只是「模型权重」，而是四样东西。以最常用的 Adam + BF16 混合精度为例，每个参数要占 16 字节：①BF16 权重 2 字节，做前向和反向的矩阵乘；②BF16 梯度 2 字节，反向算出来、准备用来更新权重的方向；③FP32 主权重 4 字节，一份高精度「母本」，因为 BF16 只有 7 位尾数，直接做 $w - lr \times g$ 这种很小的更新会被精度吃掉；④Adam 的一阶动量与二阶动量各 4 字节，分别记录梯度的滑动平均和梯度平方的滑动平均，让更新更平滑。四样加起来 $2 + 2 + 4 + 4 + 4 = 16\ \text{B}$/参数。70B 参数就是 $70 \times 10^{9} \times 16\ \text{B} \approx 1120\ \text{GB}$，单卡 80GB 光放静态状态就要 14 张卡，留出激活与通信余量至少 16 张，实际常备 32–64 张。ZeRO 的思路很朴素：这四样东西没必要每张卡都存一份。ZeRO-1 只把优化器状态（12 字节）按数据并行度 $N$ 切开，每卡 $4 + 12/N$；ZeRO-2 再把梯度（2 字节）切开，每卡 $2 + 12/N$；ZeRO-3 连权重也切，每卡 $16/N$。代入 $N=8$：ZeRO-1 约 5.5 字节/参数（70B 约 385GB）、ZeRO-2 约 3.5 字节（约 245GB）、ZeRO-3 约 2 字节（约 140GB）。

<p align="center"><img src="assets/diagrams/q01-memory.svg" alt="图：训练显存四份状态与 ZeRO-1/2/3 切分" width="720"></p>

<sub>![追问](assets/badges/follow.svg)</sub> **只做推理不训练，70B 要多少显存？**  
**答：** 推理没有梯度、优化器状态和主权重，只剩权重本身：BF16 70B 约 140GB。但还要额外装 KV Cache（每个 token 在每一层存 K、V 两份，32K 上下文就要 10.7GB/请求，见 Q2）与运行时开销（CUDA Graph、通信缓冲、临时 workspace）。所以单卡 80GB 放不下 70B，至少 TP=2；而 TP=2 时每卡 70GB 权重，只剩 5–8GB 留给 KV，能开的并发很小，生产上常用 TP=4/8 或 FP8 量化。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **8 张 80GB 卡能用 ZeRO-3 训 70B 吗？**  
**答：** 不能。ZeRO-3 下静态状态是 $1120 / 8 = 140\ \text{GB}$/卡，已经超过 80GB，还没算激活。至少要 16 张卡（每卡 70GB）才勉强放下静态状态、只剩 10GB 余量，所以 70B 全参数训练通常 32 张卡起步，这也是为什么「8 卡训 70B」在面试里是个陷阱题。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q2"></a>

### Q2. 【必考】KV Cache 显存怎么算？70B、GQA 8 组、128 维、80 层、BF16，32K 上下文占多少？

**答：** 先说为什么需要 KV Cache：模型逐 token 生成时，每一步都要拿当前 token 的 Q 去和「前面所有 token 的 K、V」做注意力。如果每步都把前面所有 token 的 K、V 重算一遍，生成第 $s$ 个 token 就要重算前 $s-1$ 个，总计算量是平方级；所以工程上把算过的 K、V 存下来复用，这就是 KV Cache。它的大小只和「缓存多少 token」有关，所以是线性的：每个 token、每一层、每个 KV 头、每一维都要存 K 和 V 各一个数，于是 $\text{KV memory} = 2 \times \text{layers} \times H_{\text{kv}} \times d_{\text{head}} \times \text{seq} \times \text{batch} \times \text{bytes}$。逐项代入 70B（80 层、GQA 8 个 KV 头、每头 128 维、BF16 2 字节、32K 序列、1 条请求）： $2 \times 80 \times 8 \times 128 \times 32768 \times 2\ \text{B} \approx 10.7\ \text{GB}$/请求，折合每 token 约 $0.33\ \text{MB}$、每 1K token 约 0.33GB。记住两个直觉：上下文翻倍 KV 翻倍，并发翻倍 KV 也翻倍——长上下文最贵的就是这块，而且它在 decode 阶段每步都要被完整读一遍，既是容量瓶颈也是带宽瓶颈。

<p align="center"><img src="assets/diagrams/q02-kv.svg" alt="图：KV Cache 公式与 MHA/GQA/MQA 对比" width="720"></p>

<sub>![追问](assets/badges/follow.svg)</sub> **换成 MLA（latent 512 + RoPE 64）能省多少？**  
**答：** MLA 不存每个头的 K、V，而是把整层压成一个 512 维的 latent 再加一个 64 维的 RoPE 键，共 576 个数： $576 \times 80 \times 2\ \text{B} \approx 90\ \text{KB}$/token，32K 约 3.0GB，只有 GQA 8 组（10.7GB）的 $1/3.6$。如果和同尺寸 MHA 比（64 个 Q 头、每头 128 维，每 token 每层 16384 个数），约是它的 $1/28$；DeepSeek 按 128 头算的 MHA 基线是 32768 个数，对应约 $1/57$。口径不同不要混用，面试时说清楚「和谁比」。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么 KV 随序列线性涨，而 attention 计算是平方涨？**  
**答：** KV 是「存」：每个 token 存一份， $s$ 个 token 就是 $s$ 份，所以线性；计算是「算」：每个 query 要和每个 key 做点积， $s$ 个 query 乘 $s$ 个 key 就是 $s^2$ 对。所以长上下文里 prefill 受 $s^2$ 计算拖累（要稀疏注意力、FlashAttention），decode 受 $s$ 的 KV 读取拖累（要 GQA/MLA、KV 量化、offload）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q3"></a>

### Q3. 【高频】推理时显存都被什么占了？为什么 vLLM 一启动 nvidia-smi 就显示 90%？

**答：** 推理显存分四块：①模型权重（BF16 70B 就是 140GB，按 TP 摊到各卡）；②KV Cache 池（随并发和上下文涨，通常是大头）；③激活与临时 workspace（前向中间结果、大 batch 的临时缓冲）；④CUDA Graph、通信缓冲、CUDA context 等固定开销。vLLM 启动时先加载权重、跑一次 profiling 估出激活峰值，然后把「总显存 × gpu_memory_utilization（默认 0.9）再扣掉权重与运行时开销」剩下的部分一次性预分配成 KV block pool（一大块连续显存切成固定大小的 block）。所以 nvidia-smi 里看到的 90% 是「权重 + 提前占好的池子」，空闲 block 也算占用，属于设计行为而不是泄漏：好处是运行期不再向系统申请显存，避免碎片与 OOM；坏处是看着吓人，调 gpu_memory_utilization 就是在调这块池子留多少余量。

<sub>![追问](assets/badges/follow.svg)</sub> **怎么估算能开多大并发？**  
**答：** 三步：可用 KV 显存 $M_{\text{kv}} = M_{\text{total}} \times \text{utilization} - M_{\text{weights}} - M_{\text{runtime}}$；单请求 KV = 每 token KV × 上下文长度；并发数 = $M_{\text{kv}} / \text{per-request KV}$。例：8B 模型 BF16 权重 16GB，80GB 卡按 0.9 算有 72GB，减权重和约 4GB 运行时，剩约 52GB；每 token KV 约 $2 \times 32 \times 8 \times 128 \times 2\ \text{B} = 128\ \text{KB}$，4K 上下文每请求 512MB，可驻留约 100 条请求。上下文变 8K，并发直接腰斩——这就是长上下文要配 KV 量化、offload、前缀复用的原因。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么 70B 推理至少 2 张 80GB 卡？TP=2 后每卡还剩多少？**  
**答：** BF16 权重 140GB，单卡 80GB 直接放不下，所以至少 TP=2。TP=2 后每卡权重 70GB，KV 头按头切（GQA 8 组能被 2 整除），只剩约 5–8GB 留给 KV、激活与 CUDA Graph：按 32K 上下文、每请求 KV 切半后 5.4GB 算，连 1–2 条请求都紧张，所以实际生产会用 TP=4/8 或 FP8 把权重压到 70GB/2。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q4"></a>

### Q4. 【高频】激活显存怎么估？为什么它随 batch 和序列长度增长得这么快？

**答：** 激活就是前向计算时每一层产生的中间结果，反向传播算梯度时要用到它们，所以要留在显存里。每层激活的经验公式约 $34 \cdot s \cdot b \cdot h + 5 \cdot a \cdot s^2 \cdot b$ 字节，拆开看很好懂：第一项是「逐 token 的中间量」（LayerNorm、QKV 投影、MLP 中间层等），每个 token 每个隐藏维要存几十个字节，所以随 $s \cdot b \cdot h$ 线性长；第二项是注意力里的分数矩阵，形状是 $a \times s \times s$（ $a$ 是头数），所以随序列长度平方长。以 70B、 $h=8192$、 $s=4096$、 $b=1$ 粗估，每层线性项约 1.14GB，80 层合计约 91GB；平方项每层还要 $5 \times 64 \times 4096^2 \approx 5.4\text{GB}$，80 层更夸张。所以长序列训练必须上 activation checkpointing：只存每层的输入，反向时重算该层的中间结果，用计算换显存。（激活太大时用重计算换显存，见 Q16）

<sub>![追问](assets/badges/follow.svg)</sub> **activation checkpointing 到底省多少、贵多少？**  
**答：** 省的是「每层激活」这一整块：原本 80 层都要存，现在只存每层的边界（约 1/层数的量级）；贵的是重算：反向时把前向再算一遍，约多 1/3 的计算量（多一次 $2ND$，相对 $6ND$ 约 33%），所以吞吐会掉一些，是典型的「拿算力换显存」。选择性重计算（selective recompute）只对最占显存的那几层重算，性价比更高。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **logits 为什么也会 OOM？**  
**答：** logits 形状是 batch × seq × vocab，BF16 下 $1 \times 8192 \times 128\text{K} \times 2\ \text{B} \approx 2\ \text{GB}$，后面还有 softmax 和交叉熵的中间量，加起来更可观；长序列、大词表时用 chunked cross-entropy 把序列分块算 loss，或 fused linear cross-entropy 把投影和 loss 融在一个 kernel 里，避免物化完整 logits。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q5"></a>

### Q5. 【必考】训练 70B 模型、1T token 需要多少 FLOPs？用 1000 张 H100 要多久？

**答：** 先把「算力账」的计量单位说清楚：一次乘加（a×b 再累加）算 2 次浮点运算（FLOPs），所以「一个参数处理一个 token」约 2 FLOPs。训练一轮的算力约 $6ND$：前向每个参数每个 token 一次乘加，是 $2ND$；反向要做两件事——把梯度沿网络反传算对输入的梯度（约 $2ND$），以及算每个权重的梯度（约 $2ND$），合计 $4ND$。 $N$ 是参数量、 $D$ 是训练 token 数。代入 70B、1T token： $6 \times 70 \times 10^{9} \times 10^{12} = 4.2 \times 10^{23}\ \text{FLOPs}$。再算时间：H100 的 BF16 稠密算力约 990 TFLOPS（每秒 $9.9 \times 10^{14}$ 次），现实里能用到 45% 左右，即 445 TFLOPS；单卡需要 $4.2 \times 10^{23} / (4.45 \times 10^{14}) \approx 9.4 \times 10^{8}\ \text{s}$，约 30 年；1000 张卡约 11 天，2000 张卡约 5.5 天。通用公式： $T = \dfrac{6ND}{N_{\text{GPU}} \times F_{\text{peak}} \times \text{MFU}}$。

<sub>![追问](assets/badges/follow.svg)</sub> **估算和实测能差多少？**  
**答：** 差在 MFU（硬件实际利用率）。11 天是按 45% 算的：MFU 只有 30% 时要约 16 天，50% 时约 10 天。每差 10 个百分点，工期差 20%–30%，所以大集群的调度、通信重叠与 kernel 优化直接值钱，这也是 Q12、Q20、Q90 那些优化存在的理由。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **1T token 这个量级是怎么来的？**  
**答：** 经验上「每个参数训练 20 个 token 左右」是算力与效果的甜点（Chinchilla 之后主流走向更大 token 预算，Llama-3 70B 用了 15T token），70B × 20 ≈ 1.4T，所以 1T 是一个量级合理的训练规模；token 越多，算力与时间按线性涨，效果在早期涨得快、后期收益递减。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q6"></a>

### Q6. 【必考】batch=1、seq=2048 时，prefill 和 decode 各自慢在哪？用 roofline 解释。

**答：** roofline 模型只有一句话：一个算子能跑多快，取决于「算力」和「带宽」谁先到顶。把计算量除以访存量叫算术强度（FLOPs/Byte），硬件的拐点 = 峰值算力 / 峰值带宽：H100（Dense BF16 精确 989 TFLOPS，常约 990）是 $989\ \text{TFLOPS} / 3.35\ \text{TB/s} \approx 295\ \text{FLOPs/Byte}$；强度低于拐点就是带宽受限，高于拐点就是算力受限。prefill 一次把 2048 个 token 一起算：每个权重被 2048 个 token 复用，算术强度约等于序列长度（量级 $10^3$），远高于 295，所以是算力受限，慢在算力够不够、kernel 效率高不高、以及 attention 的 $s^2$ 部分；decode 每步只算 1 个 token：每读一个 BF16 权重（2 字节）只做 2 次 FLOP，强度约 1，远低于 295，所以是带宽受限——70B 权重 140GB 在 3.35TB/s 下理论就要 42ms/token，单请求上限约 24 tok/s，GPU 绝大部分算力在空转。

<p align="center"><img src="assets/diagrams/q06-roofline.svg" alt="图：Roofline 视角下的 prefill 与 decode" width="720"></p>

<sub>![追问](assets/badges/follow.svg)</sub> **decode 要 batch 多大才能把算力用起来？**  
**答：** 把强度从 1 拉到拐点 295，batch 要到约 300（还没算读 KV 的流量，计入后阈值更大）。单请求永远到不了，所以在线服务靠 continuous batching 把几十上百个请求拼成一批：权重只读一次、摊给所有请求，强度随 batch 线性上升；但 batch 越大单步计算越久、TPOT 越差，这就是吞吐与延迟的拉扯。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么 prefill 也要用 FlashAttention？**  
**答：** prefill 里 attention 那一段仍然是 $s^2$ 的分数矩阵，朴素实现要把它写回显存再读出来做 softmax，访存量随 $s^2$ 涨，很快就会从「算力受限」掉回「带宽受限」；FlashAttention 分块流式算、不物化矩阵，让 attention 也能贴着算力上限跑（见 Q32）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q7"></a>

### Q7. 【必考】MFU 怎么算？为什么常见只有 35%–50%？

**答：** MFU（Model FLOPs Utilization）是「实际每秒做的有效训练 FLOPs」占硬件峰值的比例： $\text{MFU} = \text{throughput} \times 6N / \text{peak FLOPs}$，其中 throughput 是每秒处理的 token 数， $6N$ 是每个 token 的理论计算量。举例：1000 张 H100 训 70B、11 天完成 1T token，平均每卡有效算力约 $4.2 \times 10^{23} / (1000 \times 9.4 \times 10^{5}\ \text{s}) \approx 447\ \text{TFLOPS}$，除以 989 TFLOPS 的 Dense 峰值就是约 45%。为什么到不了 80%–90%？因为峰值是「纯 GEMM 跑满 tensor core」的理想值，而真实训练里：PP 有气泡、DP/TP/EP 的通信要等、显存与调度让 occupancy 上不去、LayerNorm/softmax/激活这些非 GEMM 算子算力用不满、激活重计算会多算一遍、还有 kernel 效率与数值开销。把这些逐项优化掉一部分，MFU 就能从 35% 提到 50% 以上。

<sub>![追问](assets/badges/follow.svg)</sub> **MFU 和 HFU 有什么区别？**  
**答：** MFU 的分子是「理论必需的 $6ND$」，HFU（Hardware FLOPs Utilization）的分子是「硬件实际执行的 FLOPs」，把激活重计算等额外计算也算进去，所以 HFU 总大于等于 MFU。重计算越多两者差得越大。面试里报「MFU 40%」时最好补一句是否含重计算，否则两个团队的数没法比。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **想提升 MFU，最有效的手段有哪些？**  
**答：** 按收益排序：①把通信藏到计算后面（DP 梯度分桶重叠、PP 的 1F1B/DualPipe、EP 的 all-to-all 重叠）；②减少气泡（增大 micro-batch、interleaved PP、zero-bubble 调度）；③kernel 与算子效率（FlashAttention、融合算子、GEMM 调优）；④减少不必要的重算（选择性重计算）；⑤合理的并行排布（TP 留机内、跨机用 PP/DP），别让 TP 跨机。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q8"></a>

### Q8. 【进阶】一个 8 卡节点、每卡 80GB，用 ZeRO-3 加激活重计算最多能训多大 dense 模型？

**答：** 这是一道「预算题」，关键是把口径统一成「全局字节」：ZeRO-3 把权重、梯度、优化器状态全切到 8 张卡上，每个参数在全局仍然要占 16 字节（BF16 权重 2 + BF16 梯度 2 + FP32 主权重 4 + Adam 一阶 4 + 二阶 4），只是平摊到 8 张卡，每卡 $16 / 8 = 2$ 字节/参数。①总显存： $8 \times 80\text{GB} = 640\text{GB}$；②扣掉每卡约 8GB 的 CUDA context、通信缓冲等运行时开销，按 $8 \times 72\text{GB} = 576\text{GB}$ 可用估；③如果一点激活都不留，参数上限是 $576\text{GB} / 16\text{B} \approx 36\text{B}$。但激活重计算只是把激活压到「每层只存边界」，并不能归零，还要给通信缓冲、碎片留余量；实际按总显存的一半到三分之二留给静态状态，可训规模约 $20\text{B}$ 到 $24\text{B}$，极限压到小 batch、短序列可以摸到 $30\text{B}$ 左右。反过来验算：70B 的静态状态要 $70\text{B} \times 16\text{B} = 1120\text{GB}$，是 8 卡总显存 640GB 的 1.75 倍，所以 8 卡无论如何都训不了 70B。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 8 卡 ZeRO-3 训大模型常卡在通信？**  
**答：** ZeRO-3 每层前向要 all-gather 全部参数、反向再 all-gather 一次并 reduce-scatter 梯度，通信量约参数量的 3 倍；8 卡虽然在 NVLink 域内，但小 batch 时每层计算很短，通信占比高又位于关键路径，MFU 明显下降。缓解：增大 batch 把计算时间撑长、用 FSDP 的 prefetch 提前拉下一层参数、或改 HSDP 把分片限制在机内。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **如果换成 ZeRO-2 能训多大？**  
**答：** ZeRO-2 只切梯度和优化器状态，每卡每参数占 $2 + 12/8 = 3.5\text{B}$，8 张卡合计每个参数仍要 $8 \times 3.5 = 28\text{B}$，576GB 可用显存最多放 $576 / 28 \approx 20.6\text{B}$ 参数（且激活还没算），留出激活余量后实际约 10B–15B。对比 ZeRO-3 的 36B 理论上限，能看出「切参数」大约换来 2 倍容量，但代价是每层多一次 all-gather 的通信。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="s2"></a>

## 二、并行策略与分布式训练（Q9–Q20）

<a id="q9"></a>

### Q9. 【必考】DP、TP、PP、ZeRO 各切什么、通信什么、适合什么规模？

**答：** 把训练想成「一群人一起算同一道大题」，四种并行就是四种分工方式。DP（数据并行）是「每个人拿整本书、做不同的题」：每张卡都有完整模型，各自吃不同 batch，反向算出梯度后 all-reduce 求平均，保证大家更新后还是一样的模型；通信量等于梯度大小，适合模型放得下的情况。TP（张量并行）是「把一道题里的矩阵拆开，几个人各算一块」：每层 MLP/Attention 的权重按列或按行切，算完要拼结果，所以每层 2 次 all-reduce，通信最频繁、延迟敏感，只适合放在机内 NVLink 域（≤8 卡）。PP（流水线并行）是「工厂流水线」：模型按层切成几段，每张卡负责一段，数据像零件一样从第一段流到最后一段，卡间只传激活（点对点），通信量小，适合跨机。ZeRO 不是新的切法，而是「DP 的省显存版」：把优化器状态、梯度、参数切到各卡，用 all-gather/reduce-scatter 换显存。规模上：单机 8 卡内 TP+DP，跨机 PP/EP/DP，超大模型三者叠成 3D 并行（TP×PP×DP）。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 TP 不跨机、PP 可以跨机？**  
**答：** 看通信的「频率 × 消息大小 × 是否在关键路径」：TP 每层 2 次 all-reduce，消息只有 $b \cdot s \cdot h$ 级别、但每层都要等它，跨机 IB 的带宽（约 50GB/s）和延迟（高一个量级）都扛不住；PP 只在 stage 边界传一次激活，频率低、还能和计算重叠，跨机完全可接受。所以有「机内 TP、机间 PP/DP」这条经验法则。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **DP 和 ZeRO 到底是什么关系？**  
**答：** ZeRO 是 DP 的「省显存实现」：DP 的每张卡都存完整的 16 字节/参数，ZeRO 把其中一部分（优化器状态→梯度→参数）切成 $1/N$，需要时再用集合通信取回来。对模型代码来说它还是数据并行（每卡算不同 batch、梯度求平均），只是显存账本变了；所以 ZeRO 的通信量随阶段上升（ZeRO-3 最多），本质是「拿通信换显存」。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q10"></a>

### Q10. 【必考】TP 的列并行与行并行怎么切？为什么每层需要 2 次 all-reduce？

**答：** 先看一个两层 MLP： $Y = \text{act}(X W_1) W_2$。列并行（Column Parallel）把 $W_1$ 按列切给各卡：每卡算 $X$ 的一部分输出通道，得到「部分激活」，这一步各卡输入相同、输出不同，不需要通信。行并行（Row Parallel）把 $W_2$ 按行切：每卡拿自己那段激活乘自己那段权重，得到的是「部分和」，必须把所有卡的部分和加起来才是完整输出——这就是一次 all-reduce。Attention 的结构完全一样：QKV 投影按头列切（每个头独立），输出投影按输入维行切，所以再要一次 all-reduce。于是一个 Transformer block（MLP 一次 + Attention 一次）共 2 次 all-reduce。直觉记法：「列切不通信、行切要汇总」。

<p align="center"><img src="assets/diagrams/q10-tp.svg" alt="图：张量并行的列并行与行并行" width="720"></p>

<sub>![追问](assets/badges/follow.svg)</sub> **TP 为什么通常限制在单机 8 卡内？**  
**答：** 每层 2 次 all-reduce 都在关键路径上，对延迟和带宽极其敏感：机内 NVLink 单向约 450GB/s、延迟微秒级，跨机 IB 400G 单向只有约 50GB/s、延迟高一个量级，TP 跨机后通信很快压过计算、MFU 断崖下跌。所以 TP 一般不超过 8 卡（正好一个 NVLink 域），跨机扩展交给 DP、PP 或 CP。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **TP 把权重切了，KV Cache 也切吗？**  
**答：** 切。attention 头被分到各卡，每个 KV 头只属于一张卡，所以 KV Cache 也按头分摊（GQA 8 组、TP=4 时每卡 2 组）。这也是 TP 的一个好处：权重和 KV 一起摊薄。但要注意 KV 头数必须能被 TP 整除，否则得复制 KV；GQA 8 组最多配 TP=8，想用 TP=16 就要 KV 复制或换 MLA。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q11"></a>

### Q11. 【必考】PP 的气泡怎么算？1F1B 为什么能省显存？

**答：** 把 PP 想成流水线工厂：模型切成 $p$ 段（stage），一个 batch 切成 $m$ 个 micro-batch 依次流过。第 1 段在算第一个 micro-batch 时，后面 $p-1$ 段在干等；流水线排满后，开头和结尾的空闲时间就是「气泡」。标准 1F1B 调度的气泡比例是 $\dfrac{p-1}{m+p-1}$： $p$ 越大、 $m$ 越少，气泡越大；经验上 $m$ 取 $4p$ 左右气泡约 20%，要到 10% 以内需要 $m \approx 10p$（气泡比例随 $m/p$ 增大而下降）。再说 1F1B（One-Forward-One-Backward）：warmup 阶段先连着做几个前向把流水线填满，之后每做一个前向就紧接着做一个反向。为什么省显存？GPipe 那种「先把所有 micro-batch 的前向做完再统一反向」要同时存 $m$ 份在途激活；1F1B 每个 stage 同时在途的 micro-batch 不超过 $p$ 个，激活显存从 $O(m)$ 降到 $O(p)$，气泡却没变多。

<p align="center"><img src="assets/diagrams/q11-pipeline.svg" alt="图：GPipe 与 1F1B 流水线调度对比" width="720"></p>

<sub>![追问](assets/badges/follow.svg)</sub> **zero-bubble 怎么做到近乎零气泡？**  
**答：** 把反向拆成两半：B 是「算输入梯度」（依赖后一层，必须按顺序做），W 是「算权重梯度」（只依赖本层输入和输出，可以延后）。调度时把 W 塞进原本要干等的气泡里，气泡就被填满了。代价是要额外存一点激活、调度复杂；DeepSeek 的 DualPipe 走了另一条路：双向流水线从两端同时喂 micro-batch，并把前反向计算与 MoE 的 all-to-all 通信重叠。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **interleaved 1F1B 是什么？**  
**答：** 普通 PP 每个 stage 是一段连续的层；interleaved（虚拟流水线）把每张卡拆成多个小段（virtual stage），一个 micro-batch 在卡上会多次往返，气泡进一步按虚拟段数缩小，但点对点通信次数变多。代价是调度与实现更复杂，属于「气泡与通信的再平衡」。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q12"></a>

### Q12. 【必考】ZeRO-1/2/3 的显存与通信如何权衡？为什么 ZeRO-3 常更慢？

**答：** 先把 16 字节/参数拆开看：权重 2、梯度 2、优化器状态 12（FP32 主权重 4 + 动量 4 + 二阶动量 4）。ZeRO-1 只切优化器状态，每卡 $4 + 12/N$；ZeRO-2 再切梯度，每卡 $2 + 12/N$；ZeRO-3 连参数也切，每卡 $16/N$。通信上：ZeRO-1 和普通 DP 一样用 all-reduce 归约梯度（通信量相同）；ZeRO-2 改用 reduce-scatter，通信量约减半；两者都与 DP 同量级。ZeRO-3 因为参数不在本地，每次前向都要 all-gather 当前层参数、用完释放，反向再 all-gather 一次并 reduce-scatter 梯度，总通信量约 3 倍参数量，而且在前向的关键路径上，小 batch 时计算很短、通信暴露，所以常更慢。实践：显存放得下就用 ZeRO-1/2；放不下才用 ZeRO-3/FSDP，并靠增大 batch 与 prefetch 把通信藏起来。

<sub>![追问](assets/badges/follow.svg)</sub> **ZeRO-3 和 FSDP 是什么关系？**  
**答：** 思路相同（参数、梯度、优化器状态全分片，用前 all-gather、用完释放），FSDP 是 PyTorch 原生实现，做成了「按 module 包装、逐层拉取与释放」的工程版，还支持混合分片（HSDP）与 CPU offload；FSDP2 进一步改成按参数分片（DTensor），更灵活、通信更省。选型看生态：Megatron 系用 ZeRO，PyTorch 系用 FSDP。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **ZeRO-3 慢，那还有必要用吗？**  
**答：** 有：当模型大到 ZeRO-1/2 放不下时，ZeRO-3 是唯一能「不换硬件也能训」的选择，而且它的慢是可以缓解的（大 batch、prefetch、通信重叠、把参数分片限制在机内做 HSDP）。面试里正确的说法是「ZeRO-3 用通信换容量，能不能用取决于模型大小与网络」，而不是「ZeRO-3 一定慢」。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q13"></a>

### Q13. 【高频】混合精度训练为什么需要 FP32 主权重？loss scaling 怎么工作？

**答：** 先看浮点数的结构：一个数由「符号 + 指数 + 尾数」组成，指数决定能表示多大/多小，尾数决定精度。FP16 尾数 10 位、BF16 只有 7 位，而一次参数更新往往是 $w + \Delta w$， $\Delta w$ 可能只有 $10^{-5}$ 量级：如果 $w$ 是 1 左右，FP16 的精度约 $10^{-3}$、BF16 约 $10^{-2}$，这个更新直接就被「舍」没了（ $1 + 10^{-5} = 1$）。所以要用 FP32 存一份主权重：前向反向用低精度副本做矩阵乘（快、省显存），更新时把梯度加回 FP32 母本（精度够），再转回低精度给下一步用。loss scaling 解决的是 FP16 的另一个毛病——指数范围窄：FP16 能表示的最小正规数约 $6 \times 10^{-5}$，很小的梯度会下溢成 0。做法是先把 loss 乘一个大数 $S$（如 $2^{16}$），反向梯度同比例放大，更新前再除以 $S$；若某步出现 inf/nan，就跳过这步并把 $S$ 调小。BF16 指数位和 FP32 一样多（8 位），范围够大，一般不需要 loss scaling。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么现在 BF16 比 FP16 更常用？**  
**答：** BF16 指数位和 FP32 一样多（8 位），动态范围大、不容易上溢下溢，不需要 loss scaling；代价是尾数只有 7 位，精度略低，但训练足够。FP16 精度更高却要小心 loss scaling，工程上更麻烦；所以大模型训练默认 BF16，FP16 更多出现在推理与老硬件上。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **FP8 训练为什么还要单独设计一套？**  
**答：** FP8 有 E4M3（4 位指数、3 位尾数）和 E5M2（5 位指数、2 位尾数）两种，范围与精度都比 BF16 窄：权重和激活要用 per-block 缩放（如 $128 \times 128$ 一个 scale）贴合局部数值，累加器必须 FP32，softmax、LayerNorm、loss、router 这些敏感算子要留在 BF16/FP32，梯度通信用 BF16。做对了能省一半算力与带宽，做错了就掉点，详见 Q64。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q14"></a>

### Q14. 【高频】梯度累积与 PP 的 micro-batch 有什么区别？全局 batch 怎么换算？

**答：** 两者都靠「把大 batch 拆小」省显存，但拆的目的不同。梯度累积（gradient accumulation）：模型不切，把 $K$ 个小 batch 依次做前向反向，梯度累加起来，等 $K$ 次做完才更新一次优化器——效果等价于一个大 batch，但不增加激活峰值。PP 的 micro-batch：模型切成了 $p$ 段，为了让流水线填满，把一个大 batch 切成 $m$ 个 micro-batch 依次流过各 stage，它本身不改变每张卡看到的 batch，只是流水线的调度单位。换算时最容易错的是「重复乘」：全局 batch $B_{\text{global}} = \text{micro-batch} \times \text{DP} \times \text{grad accum}$。PP 不改变这个式子，只是要求每轮的 micro-batch 数能被 PP 整除（流水线要填满）；流水线里的 $m$ 就是「每轮过流水线的 micro-batch 数」，它等于 grad accum 步数时别再乘一遍。记法是「只数真正让梯度累加的次数，PP 只切层不切 batch」。

<sub>![追问](assets/badges/follow.svg)</sub> **梯度累积会影响训练效果吗？**  
**答：** 数学上等价于大 batch，但要注意三点：①学习率要按等效 batch 调（线性缩放或 sqrt 缩放）；②累积期间不能更新优化器（否则就不是大 batch 了）；③和 BatchNorm 一起用时统计量会不同（LLM 用 LayerNorm/RMSNorm 没这个问题）。另外梯度累积叠加 activation checkpointing 更省显存，但重算开销也叠加。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么大 batch 训大模型常要配学习率 warmup？**  
**答：** 大 batch 下梯度方差小、方向更「自信」，一开始就用大学习率容易把模型推飞；warmup 用几千步把学习率从很小线性升上去，给优化器时间适应。经验上 batch 越大、warmup 越长，配合 Adam 的 $(\beta_1, \beta_2)$ 与梯度裁剪更稳。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q15"></a>

### Q15. 【高频】FSDP / FSDP2 的 wrap 策略、DTensor 与 prefetch 怎么调？

**答：** 先区分两代架构：**FSDP1** 把一个 unit 里的多个参数拍平成一个大 `FlatParameter` 做通信；**FSDP2（`fully_shard`，2025–2026 PyTorch 主流）** 改成**逐参数（per-parameter）DTensor 分片**，每个参数按 dim-0 切成 DTensor，不再需要 `FlatParameter` 拍平，彻底消除了与 `torch.compile`、混合冻结（LoRA）、FP8 all-gather、多并行组合（TP+CP+FSDP）之间的各种冲突。
无论哪一代，每个 FSDP unit 都在前向开始前 all-gather 出完整参数、算完按需释放（`reshard_after_forward`），所以 unit 的粒度直接决定显存与通信的平衡：wrap 太细（每个 Linear 一个 unit）通信次数爆炸、kernel 小、效率低；太粗（整个模型一个 unit）峰值显存又下不来。常见做法是按 Transformer block 包一层，首尾 embedding 与 lm_head 单独包。**prefetch** 是让「下一个 unit 的 all-gather」提前到「当前 unit 的计算」旁边做，用计算时间掩盖通信；FSDP2 通过 `set_modules_to_forward_prefetch` / `set_modules_to_backward_prefetch` 显式配置（反向按逆序预取）。调参原则：wrap 到 block 级、打开前反向 prefetch、单卡 micro-batch 别太小（否则计算太短藏不住通信），机间带宽紧时用 **HSDP**（机内分片、机间复制）把 all-gather 限制在 NVLink 内，还可以对大权重开 **FP8 all-gather** 把通信量砍半。

<sub>![追问](assets/badges/follow.svg)</sub> **FSDP2 相比 FSDP1 核心解决了哪些痛点？**  
**答：** 四大痛点：① **不再拍平参数**：FSDP1 的 `FlatParameter` 导致参数名和 shape 变形、与 LoRA 局部冻结和 `torch.compile` 冲突；FSDP2 保持原参数对象为 DTensor，天然兼容冻结与编译；② **更低显存碎片**：去掉 recordStream 机制，用显式异步释放，峰值显存更稳；③ **原生支持 2D/3D/5D 并行组合**：与 DeviceMesh + TP/CP/EP 组合（TorchTitan 架构）更干净；④ **支持低精度 all-gather**：前向只传 FP8 参数、梯度用 BF16/FP32 reduce-scatter，直接省一半通信带宽。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **FSDP 和 Megatron-Core（TP/PP）怎么选？checkpoint 怎么存？**  
**答：** 选型上：TP 切层内矩阵适合机内（8 卡 NVLink），FSDP2 切参数与状态适合跨机扩展且对 PyTorch 生态/新模型结构最友好；超大模型常规做法是「机内 TP + 机间 FSDP2/HSDP + PP」（TorchTitan 或 Megatron-Core）。checkpoint 推荐用 **PyTorch DCP（Distributed Checkpoint）**：每个 rank 并行写自己的 DTensor shard，支持恢复时按新并行度自动 reshard，发布时再离线合并成 safetensors。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q16"></a>

### Q16. 【高频】激活重计算（activation checkpointing）怎么选？selective recompute、offload 的收益和代价怎么算？

**答：** 先看激活为什么会成为大头。训练显存分两块：**静态状态**（权重、梯度、优化器状态，按参数量算，见 Q1）和**激活**（前向算出来、反向要用到的中间结果）。激活的量级正比于 batch × 序列长度 × hidden × 层数，和参数量无关——所以模型大不一定激活大，但**序列越长、batch 越大、层数越多，激活涨得越快**，长上下文训练里它经常超过静态状态成为第一大头。

**激活重计算（activation checkpointing，也叫 gradient checkpointing）** 的思路是「时间换空间」：前向时只保存每层（或每几层）的**输入边界**，中间激活全部丢掉；反向传播到这一层时，用保存的输入把这一层的前向**重新算一遍**，重建出中间激活，再算梯度。于是激活显存从「存所有层的中间结果」降到「只存层边界」，大约从 $O(L)$ 降到 $O(L / k)$（ $k$ 为每段包含的层数）；若取 $k \approx \sqrt{L}$ 就是经典的 **sqrt checkpointing**，显存 $O(\sqrt{L})$。

代价要算清楚：训练一步的 FLOPs 约为 $6N$（前向 $2N$、反向 $4N$），全量重计算多跑一遍前向，变成约 $8N$，**理论慢约 33%**；实际因为省下的显存可以换更大的 batch、更少的 PP 气泡、更少的重算通信，端到端常常持平甚至更快。

举个例子：hidden 8192、80 层、BF16、TP=8 的视角下（每层激活再除以 8），batch=1、seq=4096 时，若每层每 token 要存约 12 个 hidden 向量，则每层激活约 $1 \times 4096 \times 8192 \times 2 \times 12 \approx 805\text{MB}$，80 层合计约 64GB，TP=8 后每卡也要约 8GB；batch 拉到 32 或 seq 拉到 32K 就是几百 GB，**不重计算根本放不下**。开启重计算后只存层边界（每层 1 个 hidden 向量），80 层合计约 $80 \times 4096 \times 8192 \times 2 \approx 5.4\text{GB}$，每卡不到 1GB。

三种做法按「省显存 / 增计算」排序：① **全量重计算**：每层都重算，省得最多、重算也最多（+33% FLOPs）；② **选择性重计算（selective recompute）**：只重算「显存大但计算便宜」的算子，比如 attention 里的 softmax/dropout、LayerNorm、激活函数，而 GEMM 的输出保留不重算——GEMM 占了绝大部分 FLOPs、重算它太贵，elementwise 算子重算几乎免费。Megatron-LM 的选择性重计算能省下 30%–50% 的激活，时间开销从约 30% 降到几个百分点；③ **激活 offload**：把激活换到 CPU 内存（甚至 NVMe），反向时再拷回来。PCIe 4.0 x16 单向有效带宽只有约 25GB/s（Q75），比 HBM 的 3.35TB/s 低两个数量级，只有「GPU 显存极紧、计算不紧、且能接受额外延迟」时才划算，通常要和计算重叠才可用。

工程建议：先开 **FlashAttention**（把 attention 的 $s \times s$ 激活降到 $O(s)$），再开**选择性重计算**，最后才考虑 offload；配合 ZeRO-3/FSDP 时注意重计算会**再触发一次参数的 AllGather**，通信量翻倍，所以 FSDP 下更倾向选择性重计算、并把 wrap 粒度调粗。

<sub>![追问](assets/badges/follow.svg)</sub> **重计算和 ZeRO-3 / FSDP 一起用有什么坑？**  
**答：** 两者不冲突、作用在不同对象上：ZeRO-3/FSDP 切的是**静态状态**（参数、梯度、优化器状态），重计算省的是**激活**。坑在于 ZeRO-3 前向时每层要用 AllGather 把参数收集回来、用完就丢；反向重算这一层前向时又要再 AllGather 一次，**通信量翻倍**，而且这层参数刚丢、马上又要收集，流水很难重叠。实践做法：① 优先选择性重计算（只重算不需要 GEMM 的部分，避免重复收集权重）；② FSDP 的 wrap 粒度别太细（比如按 transformer block 而不是按单个 Linear 包），让一次 AllGather 覆盖整块、重算整块时复用同一份参数；③ 把重计算段和 FSDP 的 prefetch 对齐；④ 用 profile 看 step 里是计算慢还是通信慢，再决定要不要开。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么说选择性重计算比全量重计算划算？怎么选重算哪些算子？**  
**答：** 因为不同算子的「显存占用 / 计算量」比值差别巨大：GEMM（QKV 投影、输出投影、MLP 的 up/down）计算量最大、但只需要保存输入输出，重算它相当于把最贵的 FLOPs 再算一遍；而 softmax、LayerNorm、dropout、SiLU/GELU 这些 elementwise 或 reduction 算子，中间结果（如 attention 的分数矩阵）很大、计算却很便宜，重算它们几乎不花时间。选择性重计算就是按这个比值挑：**重算 elementwise / reduction，保留 GEMM 的输出**。工程上框架通常提供按模块名的开关（如 Megatron 的 `--recompute-modules`、`--recompute-granularity selective`），或者只重算 attention 内部的 dropout/softmax。配合 FlashAttention 之后 attention 的激活本身已经很小，重点就转到 MLP 中间激活（宽 $4h$ 或 $8h$）和长序列的 LayerNorm 输出上。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q17"></a>

### Q17. 【进阶】SP（序列并行）与 CP（上下文并行）有什么区别？Megatron 的 SP 到底省了什么？

**答：** 先分清两者要解决的问题。TP 把每个 token 的 hidden 维切开，但 LayerNorm、Dropout 这类「逐 token 算子」在每张卡上都要对完整序列算一遍，于是每张卡都存着一份完整的 $s \times h$ 激活——TP 省了权重，却没省这块激活。Megatron 的 SP（Sequence Parallelism）就是把序列维也切到 TP 组内：LayerNorm/Dropout 的输入按序列分片，每卡只算 $s/\text{TP}$ 个 token，激活显存再降 TP 倍；同时把 TP 的 AllReduce 拆成 AllGather + ReduceScatter（在「序列分片」与「hidden 分片」之间来回转换），通信总量不变但峰值显存明显下降。CP（Context Parallelism，如 Ring Attention、Ulysses）是另一层意思：把长序列按 token 切给不同卡，每张卡只算一部分 query 的 attention，再通过交换 KV 得到完整结果——它解决的是「单卡放不下超长序列」，属于 attention 内部的并行。

<sub>![追问](assets/badges/follow.svg)</sub> **SP 为什么要把 AllReduce 改成 AllGather + ReduceScatter？**  
**答：** 因为 SP 下激活是按序列分片的：前向进入列并行前要 AllGather 把序列收齐、行并行后用 ReduceScatter 把输出切回序列分片；反向做对称的 AllGather / ReduceScatter。一前一后合起来的通信量与一次 AllReduce 相当，但每个 rank 在中间不再需要持有完整激活，所以省显存不涨通信。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **CP 和 TP 能同时用吗？**  
**答：** 能，而且长上下文常必须一起用：TP 切 hidden、CP 切序列，两者正交，例如 TP=8（机内）× CP=8（跨机）× DP。代价是 CP 的通信发生在 attention 内部（每层 KV 的 ring 传递或 all-to-all），与 TP 的 all-reduce 叠加后可能超过计算，需要把通信与 softmax 计算重叠起来（Ring 传块与分块 attention 交错做）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q18"></a>

### Q18. 【高频】MoE 训练的并行怎么组织？为什么需要 EP 加 all-to-all？

**答：** 稠密模型只有一套 FFN，TP 把这一套矩阵切开就行；MoE 有几百个专家（比如 DeepSeek-V3 有 256 个路由专家 + 1 个共享专家），每个 token 只选其中 top-8 个，如果还把每个专家都做 TP，切得太碎、通信太多。所以 MoE 用 EP（Expert Parallel）：把专家分到不同卡上，每张卡只放一部分专家；token 先经 router 打分，然后需要把 token 发到它被选中的专家所在的卡上，算完再收回来——这个「按需、多对多」的通信就是 all-to-all（dispatch 发出、combine 收回）。为什么不能用 all-reduce？因为每个 token 要去的专家不同，通信模式是稀疏的「每人给每人发不同内容」，all-to-all 正好匹配；all-reduce 是「所有人汇总成同一份」，不适用。于是 MoE 的常见组合是：attention 部分用 TP（或 DP），专家部分用 EP，外面再套 DP 做数据并行。

<sub>![追问](assets/badges/follow.svg)</sub> **EP 的通信瓶颈在哪？**  
**答：** all-to-all 的量和「token 数 × top-k × hidden」成正比，且是「小消息、多对多」，跨机走 IB 时带宽有限、延迟敏感；再加上专家负载不均（热门专家所在卡排队），会让部分 rank 变成 straggler。优化：DeepEP 这类专门库（机内走 NVLink、跨机走 RDMA，支持 FP8 发送）、把 all-to-all 与计算重叠（DualPipe）、EPLB 动态重排专家、以及控制 top-k 与专家粒度。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么 MoE 专家要「细粒度 + 共享专家」？**  
**答：** 细粒度是把专家做小、做多（如 256 个窄专家、top-8），同样激活参数下组合更灵活、负载更平滑；共享专家（所有 token 都过）负责存通用知识，减少路由专家的冗余。代价是专家多 → EP 通信多、路由与调度更复杂，所以训练侧要靠 all-to-all 库与负载均衡来兜底。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q19"></a>

### Q19. 【进阶】3D 并行的 rank 排布原则？给一个 1024 卡训 400B 模型的方案。

**答：** 排布原则只有一条：把通信最频繁的并行放在最快的链路上。TP 每层多次 all-reduce，放机内 NVLink（≤8）；PP 只传激活、频率低，跨机；DP/EP 的 all-reduce/all-to-all 走跨机 IB。所以 rank 的排列顺序是「TP 在最内、PP 次之、DP/EP 在最外」，这样同一个 TP 组的卡在物理上相邻（同节点），NCCL 建 ring 也最短。给一个 1024 卡（128 节点 × 8 卡）训 400B 的方案：TP=8（机内）× PP=8（跨机）× DP=16（跨机）= 1024。算显存要先分清 DP 不切权重：TP=8 × PP=8 后每卡持有 $400\text{B} / 64 = 6.25\text{B}$ 参数，如果只是纯 DP 复制，每卡静态状态是 $6.25\text{B} \times 16\text{B} = 100\text{GB}$，80GB 卡根本放不下；所以 DP=16 这一维必须配合 ZeRO/FSDP 分片——用 ZeRO-1 切优化器状态时每卡 $6.25\text{B} \times (4 + 12/16)\text{B} \approx 29.7\text{GB}$，用 ZeRO-3 全切时每卡仅 $6.25\text{B} \times 1\text{B} = 6.25\text{GB}$，再留出激活与通信缓冲余量；算力上 1024 张卡按 MFU 40% 计约 $1024 \times 990 \times 0.4 \approx 405\ \text{PFLOPS}$。真正的瓶颈是 PP 气泡（8 段）与跨机通信，要靠大 micro-batch、DualPipe 类调度、EP/PP 通信重叠来压。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么不让 DP 最大、PP 最小？**  
**答：** DP 通信是 all-reduce（梯度全量），虽然能分桶重叠，但跨机压力大；PP 只传激活、量小得多，更适合跨机。所以跨机优先扩 PP（和 EP），机内优先扩 TP，DP 放最外层且受全局 batch 约束（DP 太小则有效 batch 不够，影响收敛）。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **rank 排布错了会怎样？**  
**答：** 如果 TP 组跨了机，每层 all-reduce 要走 IB，延迟和带宽都差一个量级，MFU 会掉一大截；如果同一个 EP 组跨了太多 rail，all-to-all 会绕路、拥塞。排查时用 nvidia-smi topo -m 看拓扑、用 nccl-tests 看 busbw 是否接近链路峰值，再对照并行配置检查 rank 映射。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q20"></a>

### Q20. 【加分】DualPipe、zero-bubble 这些新流水线调度解决了什么？为什么 2025 年后又火了？

**答：** 它们解决两个老问题：PP 的气泡，以及「计算和通信不能重叠」。**zero-bubble（ZB-H1/H2/V）**把反向拆成 B（算输入梯度，必须按序传给上一级）和 W（算权重梯度，只依赖本级激活、可以延后），把 W 填进原本干等的气泡里，理论上气泡趋近于零。**DualPipe（DeepSeek-V3 提出）**换了个更契合 MoE 的思路：**双向流水线**——从流水线两端同时喂 micro-batch，把一个正向 chunk 和一个反向 chunk 配对执行，把层内细拆成 `Attention → All-to-All Dispatch → MLP → All-to-All Combine` 四个组件，让正向的计算与反向的 All-to-All 通信（以及反向计算与正向通信）**完全重叠**，同时将流水线气泡压到 1F1B 的一半左右。为什么 2025 年后又火？因为超大规模模型普遍走向 **MoE + 跨机大 EP**：All-to-All 通信成了关键路径，而 PP 又是多机切模型最省跨机带宽的方式，DualPipe 这类「计算/通信联合编排」直接决定千卡集群 MFU 是 35% 还是 45%+。

<sub>![追问](assets/badges/follow.svg)</sub> **DualPipe 的代价是什么？**  
**答：** 最硬的代价是**模型权重显存翻倍**（因为双向流水线两端要同时跑正向与反向，每张卡要持有一对对称 stage 的两份参数副本，不过 MoE 用大 EP 把专家摊薄后可以承受，后续社区也提出 DualPipeV 的 V 型变体缓解权重翻倍）；此外在途 micro-batch 更多、激活显存压力更大，且强依赖 DeepEP 的 SM 分区与高优先级通信流。所以它是「给超大规模 MoE 榨干 MFU 的进阶武器」，中小稠密模型用普通 1F1B 或 interleaved 1F1B 就够。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **气泡和通信重叠是一回事吗？**  
**答：** 不是。气泡是「流水线没填满导致的算力空闲」，靠调度（1F1B、interleaved、zero-bubble、DualPipe）解决；通信重叠是「通信时能不能顺便算点别的」，靠分桶、多流、hook 与调度配合。两者常常一起做，但评估时要分开看：气泡看 PP 的利用率，通信看计算 kernel 与通信 kernel 在时间线上是否并排。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="s3"></a>

## 三、推理基础与指标（Q21–Q30）

<a id="q21"></a>

### Q21. 【必考】prefill 与 decode 的计算特性差异？为什么一个 compute-bound、一个 memory-bound？

**答：** 大模型推理的一次请求天生分成两个计算形态截然相反的阶段：
① **prefill（预填充）**：把整段 prompt（比如 2000 个 token）一次性并行送进模型，矩阵乘是「大 M 维」的 GEMM（形状 `[seq, hidden]`），权重只读一次却被全部 token 复用，算术强度远高于硬件拐点（定量推导见 Q6），属于典型的 **compute-bound（算力受限）**。瓶颈在于 Tensor Core 吞吐和长序列下 $O(s^2)$ 的 attention 计算，直接决定 **TTFT**。
② **decode（解码）**：逐 token 自回归生成，每步每个请求只算 1 个 token，线性层退化成 GEMV（小 M 维），且每步还要把整份模型权重 + 历史 KV Cache 从 HBM 完整扫一遍，属于典型的 **memory-bound（带宽受限）**，直接决定 **TPOT**。
更深一层看，两者不仅单步瓶颈不同，**随并发与长度的扩展规律也完全相反**：prefill 单请求就能打满算力，不需要大 batch，反而怕长请求独占整拍卡死别人；decode 单请求严重吃不满算力，必须靠 continuous batching 凑大 batch 摊薄权重读取，但 batch 增大到一定程度后，KV Cache 的容量与读取带宽会取代权重成为第二道墙（KV-bound）。正是这种「算力型 vs 带宽型、小批 vs 大批、低 TP vs 高 TP」的根本冲突，催生了现代推理引擎的四大核心架构：**chunked prefill、PagedAttention、投机解码与 PD 分离**（见 Q27、Q28、Q96）。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 decode 的 batch 越大越划算？**  
**答：** decode 每步读一遍权重是「固定成本」，batch 里所有请求共享这一次读取。batch 从 1 到 32，计算量涨 32 倍，但权重还是读一遍，算术强度从 1 涨到约 32，GPU 利用率明显上升，单 token 均摊成本下降。继续加大 batch，KV Cache 的读取量（每个请求都要读自己的历史 KV）开始追上来，算术强度增长变慢；直到 batch 大到计算本身成为瓶颈，再加大 batch 就只会拉长每一步的时间、让 TPOT 变差。所以在线服务既想把 batch 填满（continuous batching），又不能无限填，这就是吞吐与延迟的拉扯。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么长 prompt 的 TTFT 会涨得比线性还快？**  
**答：** 两部分叠加：一是 prefill 的矩阵乘部分随 $s$ 线性涨；二是 attention 部分是 $s^2$——2000 token 的注意力分数矩阵是 $2000 \times 2000$，到 8000 就变成 16 倍。虽然 FlashAttention 不物化这个矩阵，但计算量仍是 $s^2$ 量级。再加上排队（大 prefill 要独占一大块 token 预算），TTFT 在长 prompt 场景里涨得很快，这正是 chunked prefill 和前缀缓存要解决的问题。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q22"></a>

### Q22. 【必考】TTFT、TPOT、ITL、throughput、goodput 的定义与关系？

**答：** 想象你问模型一个问题，它一个字一个字往外蹦。把这整个过程画成时间轴，就能理解这几个指标：
① **TTFT（Time To First Token，首 token 延迟）**：从请求发出到收到第一个字的时间。它包含排队 + prefill + 首步 decode，主要受 prompt 长度和排队影响。用户体感是「等了多久才开始有反应」。 ② **TPOT（Time Per Output Token，每输出 token 时间）**：拿到第一个字之后，平均每个字要等多久， $\text{TPOT} = \dfrac{\text{total latency} - \text{TTFT}}{\text{output tokens} - 1}$。用户体感是「蹦字的速度」。 ③ **ITL（Inter-Token Latency，token 间隔）**：相邻两个字之间的时间，是 TPOT 的细粒度版本。TPOT 是平均值，ITL 看的是每一次间隔，用来抓「偶尔卡一下」的抖动。 ④ **throughput（吞吐）**：整个系统每秒产出多少 token（或每秒完成多少请求），衡量「一台机器能服务多少人」。 ⑤ **goodput（有效吞吐）**：只统计**满足 SLO** 的请求——比如 TTFT 超过 2 秒、或 TPOT 超过 50ms 的请求即使完成了也不算。它比吞吐更接近真实业务价值。 它们的关系像跷跷板：throughput 靠「把 batch 做大」换来，但 batch 一大，排队和每步计算变长，TTFT/TPOT 就变差；SLO 是那条不能越过的红线。面试里说「吞吐高」而不提延迟，等于没说。

<p align="center"><img src="assets/diagrams/q21-metrics.svg" alt="图：TTFT、TPOT、ITL、throughput、goodput 的关系" width="720"></p>

<sub>![追问](assets/badges/follow.svg)</sub> **P99 的 TPOT 为什么会突然飙升？**  
**答：** 平均 TPOT 很稳、P99 却很高，通常是少数请求被「特殊对待」了：①别的请求做 prefill 时插进同一拍，这一拍的计算量突然变大（chunked prefill 把大 prefill 切小块就是为了缓解）；②长请求把 KV Cache 占满，调度器被迫抢占某些请求、把它的 KV 换出，之后重算，TPOT 出现尖峰；③batch 内序列长度差异大，长序列的 attention 拖慢整拍；④显存紧张触发 offload，数据要过 PCIe。排查时要把「每拍 token 数、抢占次数、batch 内最长序列」三条曲线和 TPOT 对齐看。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么线上通常按 SLO 的 P99 而不是平均值来定容量？**  
**答：** 用户感知的是最差的那几次体验，平均值会被大量快请求稀释。比如 100 个请求里 95 个 20ms、5 个 500ms，平均才 44ms 看着很好，但 5% 的用户在骂。容量规划要保证「P99 不超 SLO」，所以需要为尾延迟留出余量（见 Q23、Q30）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q23"></a>

### Q23. 【高频】推理吞吐与延迟怎么权衡？给定 SLO 怎么选 batch？

**答：** 把推理服务想成一个窗口：窗口越大（batch 越大），一次能同时处理的人越多、单位时间总产出（throughput）越高；但每个人等的时间也越长（排队 + 每步计算变多），所以 TTFT 和 TPOT 都会变差。SLO 就是「每个人最多等多久」的红线（比如 TTFT ≤ 2s、TPOT ≤ 50ms）。目标不是「吞吐最大」，而是「**在 SLO 不被突破的前提下，吞吐尽量大**」。
实操步骤：① 固定模型、并行配置、输入输出长度分布，扫 batch（或并发数），测出 TPOT 随 batch 上升的曲线；② 找到 TPOT 刚好等于 SLO 的那个 batch，作为**单实例的最大安全 batch**；③ 考虑请求到达的随机性，用排队论（如 M/D/1 或 M/M/1）留 20%–30% 余量，因为突发流量会让瞬时排队超过平均；④ 线上按这个安全并发设置 `max_num_seqs` / 并发上限，并监控 P99。长短请求混跑时，用 chunked prefill 切长 prefill、按长度分桶，避免一个长请求把整批 TPOT 拉爆。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么不能只看平均延迟？**  
**答：** 用户感知的是尾延迟。排队和抢占会让少数请求的延迟远高于平均，比如 99 个请求 20ms、1 个 2s，平均 40ms 看起来很好，但 P99 是 2s。线上投诉、SLO 违约都发生在尾部，所以压测和监控都要看 P95/P99，并主动注入长尾请求、突发流量、长 prompt 来检验。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么 batch 越大，TPOT 变差得越来越快？**  
**答：** 早期 batch 增大时，权重读取被摊薄，单步时间增长很慢，TPOT 几乎不变；但当 batch 大到 attention 的 KV 读取和矩阵计算成为主要耗时，单步时间开始随 batch 明显上升；再叠加 KV 显存逼近上限、调度器开始抢占和换出，TPOT 会出现非线性恶化。所以曲线通常有个「拐点」，超过拐点继续加 batch，吞吐涨得慢而延迟掉得快，不划算。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q24"></a>

### Q24. 【必考】PagedAttention 解决什么问题？block table 怎么工作？

**答：** 先看问题。早期推理引擎给每个请求按「最大可能长度」预留一整块**连续**显存存 KV Cache。例如模型支持 4K 上下文、实际请求平均只用 500 个 token，那 3500 个 token 的位置就空着——论文实测这部分浪费（内部碎片 + 预留）能吃掉 60%–80% 的显存，导致能同时服务的请求数很少。
PagedAttention 借鉴操作系统虚拟内存分页的思想：把 KV Cache 切成固定大小的 **block**（vLLM 默认 16 个 token 一块），按需分配，物理上不要求连续。每个序列维护一张 **block table（块表）**，记录「第 i 个逻辑块 → 哪个物理块」，attention kernel 计算时按表去 gather 对应的 K、V。于是：
① 显存只按实际用到的 token 分配，浪费降到 4% 以下，同样显存能多放几倍的并发；
② 因为按块管理，多个请求可以**共享**相同的物理块（比如同一个 system prompt），写时复制（copy-on-write），这就是前缀缓存的基础；
③ 块可以离散分布，显存分配不再需要找大块连续空间，碎片问题消失。
代价是多了一次「查表」的间接寻址，kernel 写法更复杂（vLLM 专门写了 paged attention kernel 和 reshape-and-broadcast 的访存方式），但换来的显存利用率提升远远值得。

<p align="center"><img src="assets/diagrams/q23-paged.svg" alt="图：PagedAttention 的 block table 与物理块映射" width="720"></p>

<sub>![追问](assets/badges/follow.svg)</sub> **block 大小怎么选？**  
**答：** 这是个权衡：block 太小（如 4 token），块表变长、查表开销和元数据内存上升，kernel 每次要 gather 更多碎块；block 太大（如 128 token），按需分配的粒度变粗、内部碎片变多，前缀共享的粒度也变粗（只共享到整块）。16 是 vLLM 常用的折中；长上下文或 MLA 场景会按 kernel 的 tile 大小调（如 64），最终要实测显存浪费与吞吐。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **PagedAttention 的间接寻址（查表）为什么不会拖慢 decode？**  
**答：** 因为 decode 阶段是极度带宽受限的，每步读整个 KV block（几 KB 到几十 KB）的 HBM 延迟远大于在 SRAM/L1 里查一次几字节的 `block_table[logical_idx]`；而且每个 block 内部是连续存储的，kernel 仍能做 128-bit 向量化合并访存，再配合 FlashInfer / FlashAttention Paged KV 接口，额外开销通常不到 2%–5%，远小于省下 60%+ 显存换来的更大 batch 吞吐收益。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q25"></a>

### Q25. 【必考】prefix caching / prompt caching 的原理与收益边界？

**答：** 很多请求的开头一模一样：同一个 system prompt、同一批 few-shot 示例、多轮对话的历史、Agent 里重复的工具定义。这些 token 的 KV Cache 算过一次就固定不变，**prefix caching（前缀缓存）** 就是把算过的 KV 按块存下来，下次请求如果前缀相同，直接命中复用、跳过这部分 prefill——相当于「别人已经帮你看过的页，你直接翻到第 50 页接着看」。
实现上通常按块做**链式哈希**：第 i 块的哈希 = hash(第 i-1 块的哈希, 第 i 块的 token)，这样只有前面全部相同、当前块也相同才算命中，不会把「中间一样但开头不同」误判为同一前缀。命中块要加引用计数（可能有多个请求共享同一物理块），淘汰时按 LRU，写入时用写时复制。
收益边界由「**重复率 × 前缀长度**」决定：前缀占 prompt 的 80% 且高频重复，收益巨大（TTFT 从秒级降到百毫秒级）；请求彼此无关、前缀各不相同，则没有收益，还多了一点哈希与块管理的开销。注意它只省 **prefill 的算力**（TTFT），不减少 decode 阶段读 KV 的带宽，所以对 TPOT 没帮助。

<sub>![追问](assets/badges/follow.svg)</sub> **多轮对话里前缀缓存为什么容易命中不了？**  
**答：** 三个常见原因：① 缓存按「整段 prompt」存的话，第二轮在末尾追加了新内容，整段哈希就变了——所以必须按块/前缀树粒度匹配，而不是整段；② system prompt 里带了**时间戳、请求 ID、随机数**，或工具列表顺序每次不同，从那一处开始后面所有块的哈希都变了，全部失效；③ 不同轮次的模板不一致（比如第一轮没有 assistant 角色标记，第二轮多了）。工程做法：模板固定、把可变内容（时间等）放到 prompt 最后、按 token 前缀树管理。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **前缀缓存和 KV offload 是一回事吗？**  
**答：** 不是，但经常配合。前缀缓存是「GPU 显存里缓存热点前缀的 KV」；KV offload 是把冷门或暂时不用的 KV 换到 CPU 内存/SSD，等需要时再换回来（见 Q38）。前者省的是「重复算」，后者省的是「显存装不下」，两个方向互补：GPU 里的前缀缓存负责高频命中，offload 负责把更多历史留在便宜的存储层。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q26"></a>

### Q26. 【高频】vLLM、SGLang、TensorRT-LLM 的核心差异是什么？

**答：** 三个主流推理引擎，定位像「通用轿车 / 赛车 / 原厂改装车」：
① **vLLM**：开源生态最广、社区最大。核心贡献是 PagedAttention + continuous batching，**V1 架构**把调度器与执行器彻底解耦、统一 token 预算、默认开启 **overlap scheduling**（CPU 调度与 GPU 计算重叠）、**piecewise CUDA Graph** 与 `torch.compile` 融合，同时通过 llm-d / NIXL 扩展 PD 分离与 KV 路由。优点是新模型 Day-0 支持最快、改造成本低、插件丰富（多 LoRA、量化、投机解码、多模态），适合绝大多数团队作为默认底座。
② **SGLang**：从 **RadixAttention（基数树前缀缓存）** 起家，工程迭代极激进：最早大规模落地 **zero-overhead / overlap 调度**、**DP Attention + 大 EP（DeepSeek-V3/R1）**、**PD 分离（Mooncake/NIXL）**、**jump-forward 结构化输出**与 **EAGLE/MTP 投机解码**。在多轮对话、Agent、大规模 MoE 部署和 RL rollout 后端（verl 等）优势明显。
③ **TensorRT-LLM**：NVIDIA 官方的推理栈。早期偏编译式（构建 TensorRT engine，改配置要重编），2025–2026 年补齐了 **PyTorch 后端（eager + CUDA Graph）** 降低开发门槛，同时在 **Blackwell FP4（NVFP4）/ FP8**、**FlashMLA**、**宽 EP** 与 **NVIDIA Dynamo** 编排协同上跟进最快，单卡极限性能通常最好；代价是强绑定 NVIDIA 硬件、二次开发门槛仍高于纯开源社区引擎。
选型一句话：要生态稳与模型全选 vLLM，要极致前缀复用/MoE/Agent/RL rollout 选 SGLang，要压榨 Hopper/Blackwell 极限且团队有专人维护选 TensorRT-LLM。

<sub>![追问](assets/badges/follow.svg)</sub> **前缀缓存上 vLLM 和 SGLang 有什么不同？**  
**答：** vLLM 以 **固定 block 为粒度**做链式哈希匹配（父块哈希 + 本块 token 算哈希），整块对齐才命中；SGLang 用 **radix tree（基数树）**管理 token 序列前缀，支持任意长度匹配、树状分支共享与最长前缀优先调度（详见 Q43）。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **这三个引擎在生产集群里怎么和上层编排配合？**  
**答：** 单实例引擎只管单机/单并行组，跨实例需要上层路由与 KV 协同：vLLM 社区主推 **llm-d**（Kubernetes 原生 + 前缀感知路由 + NIXL PD 分离），SGLang 配套 **SGLang Router（缓存感知路由 + PD 编排）**，NVIDIA 则推出 **Dynamo**（统一编排 vLLM/SGLang/TRT-LLM，内置 NIXL 传输、KV 路由与动态 PD 配比）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q27"></a>

### Q27. 【高频】推理引擎的调度器做什么？chunked prefill 解决什么问题？

**答：** 推理引擎不是「来一个请求就从头算到尾」，而是每一步（step / iteration）由**调度器**决定这一拍 GPU 要算什么：把哪些请求的哪些 token 拼成一个 batch。它要处理四类活：① **排队与选批**：新请求的 prefill、已在跑的请求的 decode（每步各 1 个 token）、被抢占后需要重算的请求，都要在「token 预算」（一拍最多算多少 token，受显存与算力限制）内挑出来；② **KV 显存管理**：给请求分配 block、命中前缀缓存、不够时决定抢占谁（把谁的 KV 换出或丢弃，之后重算）；③ **优先级与公平**：防止长请求或大批请求饿死小请求；④ **配合 CUDA Graph 与 overlap**：让 CPU 调度和 GPU 计算尽量重叠。
**chunked prefill** 解决的是「大 prefill 独占整拍」的问题：如果一个 32K 的长 prompt 一次性 prefill，这一拍会特别长，正在 decode 的其他请求全被卡住，TPOT 出现尖峰（P99 抖动）。chunked prefill 把长 prompt 切成若干小块（如每块 512 token），每一拍只算一块，和 decode 请求混在一起算。好处：① 长 prefill 的算力需求被摊平，TPOT 稳定；② GPU 每一拍既有 prefill（算力型）又有 decode（带宽型），算力利用更充分。代价是长请求自己的 TTFT 略微变长，且实现上要处理分块之间的状态（attention 的 online softmax 累加、KV 写入偏移）。

<sub>![追问](assets/badges/follow.svg)</sub> **调度里的 token budget 怎么定？**  
**答：** 一拍的总 token 数（prefill token + decode token）决定这一拍的计算量。预算太大，单拍时间变长，TPOT 抖动甚至超 SLO；太小，GPU 每拍吃不饱，吞吐上不去。不同引擎叫法不同（vLLM V1 的 `max_num_batched_tokens`、SGLang 的 `max_num_batched_tokens`），常见取值几百到几千，需要按模型大小、硬件和 SLO 实测调。经验上 decode 阶段每请求每拍 1 token，所以 batch=64 时 decode 只占 64 个 token，剩下的预算都可以给 prefill。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **chunked prefill 下，长 prompt 的每个 chunk 怎么算 attention？会不会丢前面块的信息？**  
**答：** 不会。处理第 $k$ 个 chunk 时，前 $k-1$ 个 chunk 的 K、V 已经写入 KV Cache，当前 chunk 的 query 会同时对「历史 KV Cache + 当前 chunk 内的因果 KV」做 varlen attention（FlashAttention/FlashInfer 支持 `kv_len > q_len` 的因果偏移）。唯一多出的代价是每次切块都要把历史 KV 从 HBM 多读一遍——所以 chunk 不能切太小（如 64），否则长上下文下重读历史 KV 的带宽开销会反噬 prefill 吞吐，工程上常取 512–4096。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q28"></a>

### Q28. 【必考】投机解码的原理？加速比公式与失效场景？

**答：** 先理解为什么能加速：decode 阶段 GPU 大部分时间在等权重从显存搬过来，算 1 个 token 和算 5 个 token 的耗时差别不大（都是带宽受限）。投机解码（speculative decoding）就利用这一点：找一个**便宜的小模型**（草稿模型，draft model）先快速猜出后面 $k$ 个 token，然后让**目标大模型**一次前向把这 $k$ 个猜测连同最后应得的位置一起验证（一次并行算 $k+1$ 个位置）。验证时逐个比对：从前往后，草稿 token 和目标模型在该位置的分布一致就接受，遇到第一个不一致的位置就拒绝它、并用目标模型在该位置的分布重新采样一个 token，之后的位置全部丢弃。数学上可以证明这个「猜—验—拒—重采样」的过程**采样分布与直接用大模型生成完全等价**，所以是无损加速。
设单个草稿 token 被接受的概率为 $\alpha$，草稿长度 $k$，每次验证平均能产出 $\dfrac{1 - \alpha^{k+1}}{1 - \alpha}$ 个 token（几何级数求和）。比如 $\alpha = 0.8$、 $k = 4$，平均每次验证产出约 3.36 个 token；如果验证 $k+1$ 个位置的时间和生成 1 个 token 差不多，理论上就能快 3 倍左右，实际还要扣掉草稿模型本身的开销，常见加速 1.5–2.5 倍。
失效场景：① 目标模型本身很小（decode 已不算带宽受限，验证多算就亏）；② batch 很大（GPU 已经算力紧张，多验证 $k$ 个位置直接变成算力浪费）；③ 草稿与目标分布差太多（ $\alpha$ 低，猜了白猜）；④ 采样温度高、输出多样（更难猜对）；⑤ 草稿模型本身开销太大（小模型不够小或结构不匹配）。（MTP、EAGLE、Medusa 三类自投机/草稿头的区别与工程落地见 Q29）

<p align="center"><img src="assets/diagrams/q27-spec.gif" alt="图：投机解码：草稿猜测 + 目标模型并行验证" width="700"></p>

<sub>![追问](assets/badges/follow.svg)</sub> **2025 年后投机解码有哪些新做法？**  
**答：** 三条主线：① **自投机 / MTP**：DeepSeek-V3 在训练时就加了「多 token 预测」模块（MTP），推理时直接拿它当草稿头，不需要单独部署一个小模型（只多一个很轻的 MTP 模块，额外显存很小）；② **特征级草稿头**：EAGLE / EAGLE-2 / EAGLE-3 不用独立小模型，而是用目标模型最后一层的隐层特征接一个轻量预测头，接受率显著高于独立小模型（因为拿到了目标模型的「思考结果」），EAGLE-3 进一步做多特征层融合；③ **树状验证**：Medusa 用多个预测头并行出多个候选，组成一棵候选树，一次验证多条路径（tree attention），取最长接受路径。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **投机解码为什么严格无损？拒绝时为什么不能直接从目标分布 $p$ 重新采样？**  
**答：** 如果拒绝时直接从 $p$ 采样，原本概率高的 token 既可能被直接接受，又会在被拒时再次被抽到，最终分布会偏离 $p$。严格无偏的做法是：以 $\min(1, p(x)/q(x))$ 接受草稿 $x$；若拒绝，则从归一化的**残差分布** $\text{norm}(\max(0, p - q))$ 采样——这样每个 token 的总产出概率恰好等于 $q(x)\min(1, p(x)/q(x)) + (1 - \beta)\frac{\max(0, p(x)-q(x))}{\sum \max(0, p-q)} = p(x)$，数学上与目标模型完全等价（代码实现见 Q118）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q29"></a>

### Q29. 【高频】MTP、EAGLE、Medusa 这些「自投机」方法有什么区别？工程落地有哪些坑？

**答：** 投机解码（Q28）能不能加速，关键看两点：**草稿要够准**（接受率 $\alpha$ 高）和**草稿要够便宜**。最早的方案是单独训练/部署一个小草稿模型，但它和目标任务分布有差距、还要多占一份显存和一份权重读取。后来的方法都在解决「草稿与目标不一致、草稿成本高」这件事，大致分三类：

① **多 token 预测（MTP，Multi-Token Prediction）**：在训练目标模型时**顺手**多训一个（或几个）轻量预测模块，让它在第 $t$ 个位置同时预测第 $t+2$ 和第 $t+3$ 个 token。DeepSeek-V3 的做法是加一个共享 embedding 和输出头的 MTP 模块（多一层 transformer block），训练 loss 加权联合优化，推理时可以直接丢掉（不影响正常推理），也可以保留下来当**草稿头**：它和主模型同源、接受率高，不需要单独部署一个小模型。代价是训练时多一点开销和显存、要改训练代码。

② **特征级草稿（EAGLE 系列）**：不用独立小模型，而是拿目标模型最后一层的 **hidden state**（以及 token embedding）喂给一个很轻的草稿头，让它在**特征空间**里自回归地生成草稿 token。因为草稿头看到了目标模型的「思考结果」，分布更贴近目标模型，接受率明显高于独立小模型；EAGLE-2 用动态树状草稿（按置信度扩展候选），EAGLE-3 做多层特征融合。代价是要为目标模型单独训草稿头，且推理时要多跑几层小网络。

③ **多解码头 + 树验证（Medusa 等）**：在目标模型顶部接 $K$ 个解码头，第 $i$ 个头直接预测未来第 $i$ 个 token，各头并行给出候选，拼成一棵**候选树**，再用 **tree attention**（自定义 attention mask，把树打包成一次前向）一次验证多条路径，取最长可接受路径。它不需要草稿模型、也不需要额外训练一整个草稿头，只需训练解码头；缺点是各头之间独立预测、缺少自回归依赖，候选树大了验证成本上升。类似思路还有 Lookahead decoding（Jacobi 迭代并行猜）。

三者的核心区别可以记成一句话：**独立小模型**靠「便宜」但不够准；**MTP** 靠「训练时内建、与主模型同源」；**EAGLE** 靠「用目标模型特征做草稿」；**Medusa** 靠「多解码头 + 树验证」把一次前向的并行度用满。

工程落地的坑：① **树 / 多候选的 mask 与打包**：候选不是简单的一条序列，要构造树形 mask、把不同深度的候选 padding 到同一长度，额外开销会吃掉一部分收益；② **CUDA Graph 兼容性**：候选树形状随请求变化，动态 shape 容易触发重捕获或回退 eager（Q45），通常要按候选数分桶 + padding；③ **KV 管理与回滚**：被接受的 token 的 KV 直接保留，被拒的要回滚；草稿阶段用草稿模型自己的 KV，不能污染目标模型的 KV 池，和 prefix cache（Q25）交互时要小心；④ **batch 大时收益变负**：batch 大时目标模型已经算力受限，验证 $k$ 个位置就是多算 $k$ 倍（Q143），投机只适合小 batch / 低并发；⑤ **草稿与目标版本漂移**：目标模型微调或换量化版本后，草稿头/草稿模型没同步更新，接受率会掉；⑥ **温度与任务**：高温度、开放式创作接受率低，代码/结构化/低温度任务收益最大；⑦ **无偏性**：拒绝采样那一步必须按 $\min(1, p/q)$ 接受、拒绝时从归一化的残差分布重采样，才能保证输出分布与目标模型严格一致。

<sub>![追问](assets/badges/follow.svg)</sub> **MTP 在 DeepSeek-V3 里具体怎么训练、怎么用于推理？**  
**答：** 训练侧：DeepSeek-V3 在主模型之外按顺序接了 MTP 模块（论文里 $D$ 个顺序模块，V3 用 1 个，预测额外 1 个 token），每个模块把「上一层表示 + 下一 token 的 embedding」拼起来，过一层 transformer block 后接共享的输出头，算一个交叉熵 loss，再以权重 $\lambda$ 加到主 loss 上（V3 取 0.3）。这样做的好处是训练时每个 token 都能提供额外的监督信号、让表示更适合预测未来，推理时又可以把 MTP 模块直接去掉，不增加正常推理成本。推理侧：保留 MTP 模块当草稿头，它自回归地多猜 1 个（或展开多步）token，交给主模型验证——因为和主模型共享 embedding、输出头和绝大部分参数，分布一致性好，论文里接受率明显高于独立小模型草稿。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **EAGLE 和 Medusa 比，应该怎么选？**  
**答：** 看三点：① **接受率**：EAGLE 用目标模型特征做自回归草稿，草稿之间有条件依赖，通常接受率最高（EAGLE-2/3 进一步提升），适合对延迟敏感、batch 小的场景；Medusa 各头并行预测、没有自回归依赖，接受率略低但实现简单、不用自回归地跑草稿网络。② **改造成本**：Medusa 只需在模型上加解码头并微调头，训练成本低；EAGLE 要训练一个草稿头（且目标模型换代要重训）；MTP 要在预训练阶段就改结构。③ **工程复杂度**：Medusa 的树验证需要 tree attention + 打包，EAGLE 需要维护草稿头的 KV 和树/链式扩展，MTP 最省部署但要模型本身支持。实际选型常常是「已有 MTP 模块就用 MTP；拿现成开源模型加速选 EAGLE；想快速试验、模型不好改选 Medusa」。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q30"></a>

### Q30. 【进阶】如何给推理服务做压测与容量规划？

**答：** 容量规划的本质是回答「要买多少张卡、怎么切分，才能让业务在高峰期也不违约」。标准的工程流程分四步：
① **还原真实负载画像**：统计输入长度分布（P50/P90/P99）、输出长度分布、前缀重复率（决定 prefix cache 命中率）、到达模式（泊松到达 vs 突发脉冲、早晚峰倍比）以及多轮/Agent 比例。切忌用固定 1024/1024 假数据，最好从线上日志脱敏抽样回放。
② **测单实例 Goodput 曲线（找拐点）**：固定模型、精度与并行配置（TP/EP/PD），从低到高扫描请求速率（QPS）或并发数，记录 **TTFT P99、TPOT P99、总吞吐、KV 使用率、抢占次数**。延迟随 QPS 增长会有一个陡峭的「饱和拐点（knee）」——拐点前排队很短，拐点后队列指数级堆积、P99 飙升。满足 SLO（如 TTFT P99 ≤ 1.5s、TPOT P99 ≤ 50ms）的最大 QPS 就是单实例**有效容量（Goodput 上限）**。
③ **反推集群卡数与冗余**：所需实例数 $= \lceil \text{peak QPS} / \text{safe QPS} \rceil$（峰值 QPS 除以单实例安全 QPS），再乘 **1.25–1.35 冗余系数**（抗单机故障、滚动升级、突发流量和扩容冷启动）。若采用 PD 分离，则分别按输入 token 速率与 TTFT 算 Prefill 池卡数、按输出 token 速率与 TPOT 算 Decode 池卡数，并留出动态配比余量（见 Q124）。
④ **工具与全链路验证**：引擎级压测用 `vllm bench serve`、SGLang `bench_serving`、NVIDIA **GenAI-Perf / AIPerf**；端到端压测用 Locust/k6 穿过网关、鉴权、路由、流式 SSE 与 tokenizer 一起测，确保瓶颈不在接入层。

<sub>![追问](assets/badges/follow.svg)</sub> **压测里最常见的坑是什么？**  
**答：** ① 用固定长度假负载，掩盖了长尾 prompt 对排队和 KV 池的冲击；② 忽略 **warmup**：CUDA Graph 捕获、JIT 编译、权重分页和前缀缓存预热都要时间，直接测会严重拉高首段延迟；③ 只看平均吞吐不看 P99 和 goodput；④ 没区分「闭环压测（固定并发数，等上一个返回再发下一个，会掩盖排队雪崩）」与「开环压测（按泊松过程固定到达率发请求，才能测出真实 P99 拐点）」；⑤ 没把网关、tokenizer、网络和故障切换算进去。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **闭环压测和开环压测有什么区别？为什么线上容量规划必须做开环压测？**  
**答：** 闭环压测（固定并发 $C$，一个请求返回才发下一个）在系统变慢时会自动降速，永远不会出现无限排队，测出来的延迟偏乐观（只能用来测最大吞吐上限）；真实线上用户不会因为你的服务变慢就停止发请求，流量是**开环（按固定 QPS/泊松到达率持续涌入）**的。一旦到达率超过处理能力，队列就会雪崩、TTFT P99 飙升，所以容量规划必须用开环压测定位真实的 SLO 拐点。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="s4"></a>

## 四、KV Cache 与注意力优化（Q31–Q40）

<a id="q31"></a>

### Q31. 【必考】MHA、MQA、GQA、MLA 的区别？各自 KV Cache 大小怎么比？

**答：** 先建立注意力的基本画面：一个 token 的隐藏状态被投影成三样东西——**Q（Query，我要找什么）**、**K（Key，我有什么标签）**、**V（Value，我实际的内容）**。每个 Q 头去和所有历史 token 的 K 头做点积算权重，再对 V 头加权求和。**头（head）**就是把隐藏维切成若干份、各自独立算一份注意力，比如 64 个 Q 头、每头 128 维。
① **MHA（Multi-Head Attention）**：每个 Q 头都配一个独立的 K 头和 V 头，64 个 Q 头就要存 64 份 K 和 64 份 V，表达能力最强，但 KV Cache 最大。 ② **MQA（Multi-Query Attention）**：所有 64 个 Q 头**共享 1 组** K/V。KV Cache 直接降到 $1/64$，decode 时读 KV 的带宽也降到 $1/64$，速度很快，但表达能力损失明显，长上下文或难任务容易掉点。 ③ **GQA（Grouped-Query Attention）**：折中——把 64 个 Q 头分成 $g$ 组（比如 8 组），每组共享一组 K/V。KV Cache 降到 $g/n_h = 8/64 = 1/8$，质量接近 MHA，是 Llama-3、Qwen 等主流模型的选择。 ④ **MLA（Multi-head Latent Attention，DeepSeek 提出）**：更彻底——不存每个头的 K、V，而是把整层的 K、V 联合压缩成一个低维 **latent 向量（512 维）**，再加一个解耦的 **RoPE 键（64 维）**，每 token 每层只存 576 个数。算 attention 时把上投影矩阵「吸收」进 Q 投影里，直接用 latent 算分数，所以显存极省而质量不降反升。 定量对比（128 个 Q 头 × 128 维的 MHA 基线，每 token 每层存的元素数）：MHA $= 2 \times 128 \times 128 = 32768$；GQA 8 组 $= 2 \times 8 \times 128 = 2048$；MLA $= 512 + 64 = 576$。所以 MLA 约为 MHA 的 $1/57$、GQA 8 组的 $1/3.6$。注意面试时一定要说清「和谁比」，口径不同倍数差很多。

<p align="center"><img src="assets/diagrams/q29-attention.svg" alt="图：MHA、GQA、MQA、MLA 的 KV 共享方式对比" width="720"></p>

<sub>![追问](assets/badges/follow.svg)</sub> **MLA 为什么能压这么小还不掉点？**  
**答：** 关键在于它不是「训练完再压缩」，而是**从训练起就按低秩结构学**。K、V 本来就是从同一个隐藏状态线性投影出来的，信息高度相关、低秩；MLA 让模型直接学一个低维 latent，再用上投影还原 K、V。推理时利用矩阵乘法结合律，把上投影矩阵 $W_{\text{UK}}$ 吸收进 $W_Q$（算 Q 时直接乘好），把 $W_{\text{UV}}$ 吸收进输出投影 $W_O$，于是显存里只存 latent，计算时也不需要真正把 K、V 展开成大头——这就是「weight absorption（权重吸收）」。只有 RoPE 那 64 维因为旋转不可交换，需要单独保留并在 kernel 里拼回。质量上，DeepSeek-V2/V3 的实验显示 MLA 甚至优于同规模 MHA。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **GQA 的分组数怎么选？**  
**答：** 组数越少（越接近 MQA）KV 越省、速度越快、质量越差；组数越多越接近 MHA。经验是让 KV 头数能被 TP 卡数整除（否则按头切分会负载不均或要复制 KV），常见 8 组或 4 组。Llama-3 70B 用 8 组、Llama-3 8B 也是 8 组；7B 级别模型常从 MHA 改成 GQA 8 组，效果几乎无损而 KV 省 8 倍。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q32"></a>

### Q32. 【必考】FlashAttention 为什么快？online softmax 怎么推导？

**答：** 先说慢在哪。GPU 有两级存储：**HBM（显存，大但慢，H100 约 3.35TB/s）** 和 **SRAM（片上共享内存/寄存器，小但极快，A100 约 19TB/s、H100 聚合约 33TB/s）**。朴素 attention 的流程是：算 $s \times s$ 的分数矩阵 $S = QK^T$ 写回 HBM → 再读出来做 softmax 得到 $P$ 写回 HBM → 再读 $P$ 和 $V$ 相乘。序列长 8K 时，这个 $s \times s$ 矩阵有约 6700 万个元素，在 HBM 里来回读写好几遍，时间全花在搬数据上，而真正的乘加算力没用上多少。
FlashAttention 的思路是**分块 + 不物化**：把 Q 切成小块放进 SRAM，沿着 K、V 也一块一块地读进来，在 SRAM 里算完这一块的部分注意力结果，直接累加到输出里，从不把完整的 $s \times s$ 矩阵写回 HBM。难点在于 softmax 需要「整行的最大值和归一化分母」，但分块时只能看到一部分——于是用 **online softmax（在线 softmax）**：
维护三个量：当前行最大值 $m$、归一化分母的累加 $l$、输出累加 $O$。新来一个 K/V 块时：
① 算这块的最大值 $m_{\text{blk}}$，更新全局最大值 $m_{\text{new}} = \max(m, m_{\text{blk}})$；
② 把旧的累加按 $\exp(m - m_{\text{new}})$ 缩放（因为分母的基准变了，要重新对齐）；
③ 算新块里每个分数的 $\exp(s_{ij} - m_{\text{new}})$，累加到 $l$ 和 $O$；
④ 最后用 $O / l$ 得到结果。
举个具体数字走一遍：第一块算完得到 $m = 2$、 $l = 3$、 $O = 6$；第二块的行最大值是 $5$，于是 $m_{\text{new}} = 5$，修正因子 $\alpha = \exp(2 - 5) \approx 0.05$：旧的 $l$、 $O$ 都乘 $0.05$（变成 $0.15$ 和 $0.3$），再把第二块的 $\exp(s_{ij} - 5)$ 累加进去，最后 $O / l$ 就是包含两块在内的完整结果。
这样分块结果和一次性算完在数学上完全等价。反向传播时也不存 $P$ 矩阵，只存 $m$ 和 $l$（每行各一个数），需要时重算，显存从 $O(s^2)$ 降到 $O(s)$。再叠加 causal mask 跳过上三角块，实际计算量还能减半。

<p align="center"><img src="assets/diagrams/q30-flash.svg" alt="图：FlashAttention 的分块与 online softmax 更新流程" width="720"></p>

<sub>![追问](assets/badges/follow.svg)</sub> **FlashAttention 的 FLOPs 没变少，为什么还快？**  
**答：** 因为它把瓶颈从「访存」换成了「算力」：省掉的是 HBM 里 $s^2$ 矩阵的写和读，增加的是少量 rescale 的乘加与重算。GPU 算力（H100 约 990 TFLOPS）远大于带宽（3.35TB/s），算术强度拐点约 295；朴素 attention 的算术强度很低、卡在带宽上，FlashAttention 把算术强度拉高到能接近算力上限，所以总时间大幅下降。本质是「用一点额外计算换掉大量数据搬运」，典型的访存优化思路。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **online softmax 的 rescale 为什么是乘 $\exp(m - m_{\text{new}})$ 而不是别的？**  
**答：** 因为 softmax 的分子是 $\exp(s - m)$，分母是 $\sum \exp(s - m)$，两者都减去了最大值 $m$。当最大值从 $m$ 变成 $m_{\text{new}}$，原来算好的每一项都要变成 $\exp(s - m_{\text{new}}) = \exp(s - m) \cdot \exp(m - m_{\text{new}})$，所以旧的累加和 $l$、 $O$ 都统一乘这个因子即可，不用回去重算。这也是它「增量更新」的数学依据。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q33"></a>

### Q33. 【高频】FlashAttention-2、FlashAttention-3 与 FlashAttention-4 的演进与改进点？

**答：** 三代演进对应三代 NVIDIA GPU 架构（Ampere → Hopper → Blackwell），算法核心不变（分块 + online softmax + 减少 HBM 往返），变的是**如何把数据搬运、Tensor Core 矩阵乘、非矩阵乘（softmax）三者重叠到新硬件的物理极限**：
① **FA2（Ampere / A100）** 主要改**并行与工作划分**：把并行维从 FA1 的「batch × head」扩展到**序列维（行）**，小 batch 也能打满 SM；优化 warp 间切分减少 shared memory 通信；把 rescale 等非矩阵乘开销尽量摊薄。A100 上达到峰值算力约 60%–70%，比 FA1 快约 2 倍。
② **FA3（Hopper / H100）** 吃透 Hopper 异步硬件：用 **TMA** 异步搬运、**WGMMA** 做 warpgroup 级矩阵乘、**warp specialization**（生产者 warp 专职搬运、消费者 warp 专职计算）；把 softmax 的指数/归一化与下一块的 WGMMA **乒乓交错重叠**；并加入 **FP8 支持与块级不相关处理（incoherent processing，Hadamard 旋转）** 压低 FP8 量化误差。H100 上 BF16 可达 700+ TFLOPS（~75% 峰值），FP8 超 1.2 PFLOPS。
③ **FA4（Blackwell / B200）** 面向 Blackwell 新瓶口：Blackwell 的 Tensor Core（`tcgen05`）算力翻倍，但特殊函数单元（`exp2`）和 shared memory 带宽没等比翻倍，**softmax 成了最大瓶颈**。FA4 借助 **TMEM（Tensor Memory）** 存放累加器、用 **2-CTA 协同异步 MMA** 提高计算密度、在软件层用多项式近似/交错调度缓解 `exp2` 拥堵，并改用 **CuTe-DSL（Python 编写底层模板）** 大幅缩短编译与迭代周期，在 B200 上把 BF16/FP8 注意力推向 1.6+ PFLOPS。

<sub>![追问](assets/badges/follow.svg)</sub> **FA3 为什么只能在 Hopper 上用？FA4 为什么只能在 Blackwell 上用？**  
**答：** 因为它们直接依赖对应架构独有的硬件单元与 PTX 指令：FA3 依赖 Hopper 的 TMA、WGMMA 和异步 mbarrier；FA4 依赖 Blackwell 的 `tcgen05`、TMEM 与 2-CTA MMA。旧卡上根本没有这些硬件单元，指令无法编译执行，只能回退到对应代际的 kernel。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么到了 Blackwell（FA4）时代，softmax 反而成了 attention 的主要瓶颈？**  
**答：** 因为矩阵乘（Tensor Core）的算力跨代翻倍增长，而算 `exp2` 的特殊函数单元（SFU / MUFU）吞吐增长慢得多。当 $QK^T$ 和 $PV$ 两次大矩阵乘耗时砍半后，中间的在线 softmax 归约与 `exp2` 计算如果不能完全隐藏在矩阵乘背后，就会直接暴露在关键路径上，这也是 FA4 重点做异步流水和软硬件协同优化 `exp2` 的原因。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q34"></a>

### Q34. 【加分】FlashMLA 是什么？MLA 的 KV 压缩在 kernel 层面怎么落地？

**答：** FlashMLA 是 DeepSeek 开源的、面向 Hopper（H800/H100）的 MLA 解码 kernel，2025 年 2 月开源。它要解决的麻烦是：MLA 的「头维」是 $512 + 64 = 576$，既不是 2 的幂，也对不上 Hopper tensor core 喜欢的 128 宽 tile，如果直接按普通 attention 写，会浪费大量算力。
做法分几层：① **拆开两段算**：把 512 维的 latent 部分和 64 维的 RoPE 部分分开做 MMA（矩阵乘），各自对齐到合适的 tile，最后把分数相加；② **decode 专用优化**：decode 时 batch 小、序列长，按 KV 维切分（split-KV）到多个线程块并行算，再用专门的 reduction 合并部分结果，避免长序列只有少数线程块在干活；③ **prefill 仍走 FlashAttention 风格的分块 online softmax**（FlashMLA 主要优化 decode，prefill 一般复用 FA2/FA3 类 kernel）；④ 针对 Hopper 用 TMA 异步搬运、wgmma 矩阵乘、双缓冲与 warp 分工。公开数据显示在 H800 上 decode 读取带宽约 3TB/s（接近 HBM 上限 3.35TB/s）、算力约 580 TFLOPS——这说明 MLA 的 decode 已经接近「把 KV 读进来」的物理极限。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 MLA 推理时可以不物化 K/V？**  
**答：** 因为分数 $q \cdot k$ 中， $k = c_{\text{KV}} W_{\text{UK}}$，于是 $q \cdot (c_{\text{KV}} W_{\text{UK}}) = (q W_{\text{UK}}^T) \cdot c_{\text{KV}}$——把上投影矩阵乘进 Q 里，直接用压缩后的 latent $c_{\text{KV}}$ 做点积就行；V 的加权求和同理，可以先把权重乘在 latent 上、最后再乘一次 $W_{\text{UV}}$。所以显存里只存 latent，kernel 内按需把小块解压到寄存器和 shared memory，既不占 HBM 也不影响正确性。唯一不能合并的是 RoPE 那 64 维，因为它带位置旋转，需要单独拼回。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **MLA 在训练时和推理时有什么不同？**  
**答：** 训练时是并行算所有位置，直接按定义算 latent 投影再还原 K/V，用标准 FlashAttention 风格的分块；推理时（尤其 decode）才用权重吸收 + FlashMLA 这种「只存 latent、kernel 里解压」的形态。另外因为 MLA 的 KV Cache 极小，它让 DeepSeek-V3 能在 8 卡 H800 上支撑很长的上下文和大并发，是 DeepSeek 推理成本低的关键之一（见 Q63）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q35"></a>

### Q35. 【高频】RoPE 是什么？长度外推有哪些方法？

**答：** **RoPE（Rotary Position Embedding，旋转位置编码）** 是现在大模型最常用的位置编码。它的做法是：把每个头的 128 维两两配对成 64 对，对第 $i$ 对按位置 $m$ 旋转一个角度 $\theta_i = m / \text{base}^{2i/d}$（base 默认 10000）。为什么这么设计？因为二维旋转是正交变换，两个旋转后的向量做内积，结果只取决于**角度差**，也就是**相对位置 $m - n$**——这正好是注意力最需要的信息（「这个词离我多远」），而且不需要额外参数，可以预计算 cos/sin 表。
但模型训练时见过的最长位置是有限的（比如 4K），推理时想用 32K、128K，超出训练范围的位置编码模型没见过，效果会崩——这就是**长度外推（length extrapolation）**问题。常见方法：
① **位置插值 PI（Position Interpolation）**：把超出范围的位置线性压回训练范围内（比如 32K 的位置除以 8 映射到 4K），相当于「把长文本挤进模型见过的范围」，只需少量微调。 ② **NTK-aware scaling**：不整体线性压缩，而是按频率高低分别缩放——高频（短距离）少动、低频（长距离）多缩，改的是 base 而不是位置。 ③ **YaRN**：在 NTK 基础上按频段分段处理，再加注意力温度的修正（因为缩放后注意力分布会变尖锐），是目前长上下文模型常用方案。 ④ **继续训练 / 长文本续训**：最直接也最有效，用长文本数据继续预训练（常配合上述缩放），Llama-3、Qwen 的长上下文版本都这么做。 工程上最容易踩的坑：模型权重里带了 RoPE 的 base 和 scaling 配置（`rope_theta`、`rope_scaling`），推理引擎必须和训练时一致，否则输出乱码。

<sub>![追问](assets/badges/follow.svg)</sub> **RoPE 的 base 调大有什么用？**  
**答：** base 越大， $\text{base}^{2i/d}$ 越大，各维度的旋转频率整体变慢，同样的位置范围能覆盖更长的相对距离，外推更平滑。Llama-3 把 base 从 10000 提到 500000 来支持 128K 上下文。但 base 改了必须配合长文本继续训练，否则模型没见过这种频率分布，短文本效果也会掉。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么 RoPE 要在 Q 和 K 上做，而不是 V 上？**  
**答：** 因为位置只影响「谁该关注谁」的权重（Q 和 K 的内积），V 只是被加权求和的内容，位置信息通过权重已经体现，不需要再旋转 V。另外对 Q、K 做同样的旋转，才能保证内积只依赖相对位置；只转一个的话就变成绝对位置了。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q36"></a>

### Q36. 【进阶】KV Cache 量化为什么 K 比 V 难？有哪些方法？

**答：** 先看 K 和 V 在 attention 里干什么：分数 $s = Q \cdot K^T$，经过 softmax 得到权重，再加权求和 $O = \sum p_i V_i$。
① **K 的误差会被指数放大**：K 上的量化误差直接改变分数，而 softmax 是 $\exp$，分数差一点点，权重分布可能差很多——尤其长上下文里很多分数很接近，小误差会改变 top-k 的排序，注意力被引到错误的 token 上，所以 K 对量化非常敏感。另外 K 的某些通道经常出现**离群值（outlier）**，per-tensor 量化会被这些大值撑大 scale，导致其他通道精度全丢。 ② **V 的误差是线性的**：V 只做加权平均，量化误差不会经过指数放大，鲁棒得多。 所以方法都围绕「怎么保护 K」：① **分组/分维度量化**：K 按 channel（每个特征维）量化、V 按 token 量化（KIVI 的做法），因为 K 的离群值集中在固定通道上，按 channel 给每个通道独立 scale 就能保住精度；② **离群值处理**：把大值通道保留高精度，或做平滑（类似 SmoothQuant 的思路）；③ **FP8 KV**：E4M3 加 per-head 或 per-token 的 scale，实现简单、kernel 支持好，是现在最常用的方案；④ **混合精度**：K 用高精度（如 FP8/INT8），V 可以更低（如 INT4）。注意：量化会改变 kernel 的读取宽度，还要多一次反量化，收益要实测（见 Q57）。

<sub>![追问](assets/badges/follow.svg)</sub> **KV 量化在什么场景下收益最大？**  
**答：** 长上下文、大 batch、显存吃紧的场景。KV 从 BF16 降到 FP8 直接省一半显存（能多放一倍并发或上下文翻倍），同时 decode 阶段读 KV 的带宽减半，TPOT 也能改善。短上下文、小 batch 时，权重读取占主导，KV 量化收益不明显，甚至反量化开销会让它略慢。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **KV 量化会掉点吗？怎么评估？**  
**答：** FP8 KV 在多数模型上掉点很小（困惑度变化可忽略，长上下文任务上略明显）；INT4 KV 需要更精细的分组（如 per-channel K + per-token V）才能保住效果，掉点风险更高。评估不能只看困惑度，要在长上下文检索（needle-in-a-haystack）、多轮对话、代码生成这些真实任务上对比，并关注「长序列时掉点是否放大」。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q37"></a>

### Q37. 【高频】滑动窗口注意力（SWA）与选择性 KV 加载（DuoAttention / Quest）怎么做？混合注意力架构的 KV 管理有哪些坑？

**答：** 面对 128K–1M 超长上下文，光靠 GQA/MLA 和量化还不够，2025–2026 主流模型（Gemma-3、Llama-4、Mistral、Qwen 系列变体）普遍在架构层引入**局部滑窗 + 稀疏选择**来压低 KV 显存与 decode 读取带宽：
① **滑动窗口注意力（SWA，Sliding Window Attention）与混合架构**：SWA 层只看最近 $W$ 个 token（如 $W=4096$），KV 显存上限被锁死在常数 $O(W)$，不随序列长度增长。为了不丢长距离精确检索能力，模型常采用 **Hybrid SWA + Full Attention**（如每 5 层 SWA 配 1 层 Full Attention，5:1 比例直接把总 KV 压到原来的约 1/5）。引擎底层对 SWA 层使用**环形缓冲（Ring Buffer / 逻辑页回卷）**：超出窗口的旧 KV 槽位直接原地覆写回收，不再增长。
② **DuoAttention（检索头 vs 流式头分工）**：研究者发现并非所有注意力头都需要看全历史——只有少数 **Retrieval Heads（检索头）** 负责长距离精准回忆，其余大量 **Streaming Heads（流式头）** 只看开头几个 Attention Sink（Q39）+ 最近局部窗口。DuoAttention 通过轻量标定把头分成两类：Retrieval Head 保留完整 KV，Streaming Head 只留 Sink + 滑窗，在长上下文下可省 50%–70% 的 KV 显存与 decode 带宽且几乎不掉点。
③ **Quest（页级动态选择性 KV 加载）**：与「直接扔掉 KV」不同，Quest 把全部 KV 仍留在显存里，但给每个 KV Page（比如 16 token 一页）维护一个极轻量的 **min/max 包络向量（每页边界）**；decode 时先拿当前 query 和所有页的 min/max 算上界打分，只把得分最高的 top-k 页从 HBM 加载进来算精确注意力。它不省显存容量（仍存全量 KV），但把 decode 的 HBM 读取量砍掉 70%–90%，非常适合长 CoT 与超长文档问答。

**工程落地的坑**：① **混合架构的 BlockManager 异构管理**：同一条请求里，Full Attention 层需要随长度不断分配新 block，而 SWA 层只需要固定上限的环形 block；vLLM V1 引入 **Hybrid KV Cache Manager** 按层分组统一分配物理页，避免按最大需求分配导致显存浪费；② **Prefix Caching 与 SWA 冲突**：SWA 层的旧块会被滑窗覆盖淘汰，若开启前缀缓存，必须只缓存「窗口末端状态仍完整的块」或给 SWA 层单独建滑窗前缀索引，否则会命中已被覆写的脏块；③ **抢占恢复成本**：滑窗层一旦丢弃历史，若中间触发 recompute，必须从完整 prompt 重算窗口边界；④ **多头异构（DuoAttention）破坏规则张量形状**：同一层不同头 KV 长度不同，需要专门的 varlen/ragged paged attention kernel（FlashInfer 类）才能跑出真实加速。

<sub>![追问](assets/badges/follow.svg)</sub> **Quest 这类「按 query 动态选页」和 H2O / SnapKV 这类「静态驱逐」有什么本质区别？**  
**答：** 静态驱逐（H2O、SnapKV、StreamingLLM）是**永久丢弃**不重要的 KV，既省显存又省带宽，但一旦后续新问题恰好问到被扔掉的细节，信息永久不可恢复（大海捞针容易掉点）；Quest / 索引式稀疏则是**全量存储、按需加载**，每个新 query 都能动态选出对自己重要的页，精度几乎无损，省的是 decode 带宽（TPOT），显存容量问题则靠 offload 到 CPU/SSD 配合解决。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么 Gemma-3 / Llama-4 这类混合 SWA 架构在 vLLM V0 里很难高效支持，直到 V1 才跑顺？**  
**答：** vLLM V0 假设模型所有层的 KV Cache 形状和生命周期完全一致，一张 block table 管所有层；遇到「5 层 SWA（固定 4K 环）+ 1 层 Full Attention（128K 线性增长）」时，V0 只能按最长的 Full Attention 层给 SWA 层也分配 128K 空间，白白浪费 80% 显存。vLLM V1 把 KV 管理器重构成按 **KV Cache Group** 分组管理（每组独立页表和淘汰规则，共享底层物理显存池），才真正把混合架构的显存红利吃下来。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q38"></a>

### Q38. 【进阶】KV Cache 的 offload 与分层缓存（GPU→CPU→SSD）怎么做？LMCache 这类方案解决什么问题？

**答：** 背景：GPU 显存（HBM）容量有限，长上下文或大并发时 KV Cache 装不下；但 CPU 内存便宜得多（TB 级），NVMe SSD 更便宜。**分层 KV 缓存**就是把 KV 按「热度」放在不同层：GPU 放最热的、CPU 放温的、SSD 放冷的，需要时再搬回 GPU——像电脑的 CPU 缓存/L3/内存/硬盘那样。
要点：① **块粒度对齐**：以 PagedAttention 的 block（如 64 token）为单位管理，每块有哈希，能按前缀匹配命中；② **命中优先**：新请求先查 GPU 有没有、再查 CPU/SSD，命中就复用、只对没命中的部分做 prefill；③ **传输路径**：用 pinned memory（锁页内存）+ RDMA 或 GPUDirect 走 PCIe/NVLink，PCIe 4.0 x16 实测约 25GB/s，搬 1GB KV 约 40ms；④ **划算才换**：换入 1GB KV 的时间必须小于「重算这段 prefill」的时间，否则不如重算（短上下文、小模型时重算很快，offload 反而不划算）；⑤ **淘汰策略**：LRU 加热度，防止频繁换入换出（抖动）。典型收益：长 system prompt、多轮对话、重复前缀多的场景，TTFT 从秒级降到百毫秒级，同时用 CPU 内存把有效上下文容量扩大好几倍。

<sub>![追问](assets/badges/follow.svg)</sub> **1TB CPU 内存能存多少 token 的 KV？**  
**答：** 以 80 层、GQA 8 头 × 128 维、BF16 为例，每 token 每层 KV 约 $2 \times 8 \times 128 \times 2\ \text{B} = 4\ \text{KB}$，80 层就是 320KB/token；一块 64 token 约 21MB。1TB 内存约能存 4.8 万块、约 300 万 token 的 KV。再按 PCIe 25GB/s 的换入换出带宽和目标命中率留出余量，通常 CPU 内存按 HBM 的 2–4 倍配置。注意这是「容量」，能不能用起来还看带宽是否成为瓶颈。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **LMCache 是什么？**  
**答：** LMCache 是开源的 KV Cache 分层存储/共享层（最初由 LMCache 社区推出，现与 vLLM 等集成），把 KV 块在 GPU、CPU、本地磁盘、甚至远端存储之间管理，支持跨请求、跨实例复用前缀 KV，并做异步预取。它解决的是「前缀缓存只在单机 GPU 显存里、容量小、实例间不共享」的问题，常用于多轮对话、RAG、Agent 这类前缀重复率高的场景。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q39"></a>

### Q39. 【加分】Attention sink 是什么？为什么长上下文里 KV 驱逐（eviction）会掉点，StreamingLLM 怎么解决？

**答：** 先看现象：研究者发现，在长序列的每一层里，**序列最开头的几个 token（常常就是第一个 token）会吸收掉非常大比例的注意力权重**，哪怕它对语义没什么用。这个位置就像一个「垃圾桶」或「弃权票」——softmax 必须把所有权重加起来等于 1，当模型觉得「当前位置没什么值得看的」，就把多余的权重丢给第一个 token。这就是 **attention sink**。
那问题来了：如果为了省显存，按**滑动窗口**只保留最近 $w$ 个 token 的 KV、把旧的驱逐掉，开头那些 sink token 也被扔了，模型失去「弃权的地方」，注意力被迫全部摊到窗口内的 token 上，分布被扭曲，困惑度会突然崩掉（perplexity spike）。**StreamingLLM** 的解决很简单：保留开头约 4 个 token 的 KV（sink）+ 最近 $w$ 个 token 的窗口，中间的全扔。这样模型永远有 sink 可投、同时能看到最近上下文，就能在流式场景下稳定生成很长文本（几百万 token）而不崩。它的意义是揭示了一个道理：**KV 不是等权重的，开头和最近的 token 特别重要**，后面很多驱逐策略（H2O、SnapKV、重算重要 token）都受此启发。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么会有 sink？**  
**答：** 主流解释是：softmax 要求权重归一化，模型需要一个「不看任何位置」的选项；第一个 token 对所有后续位置都可见，且没有特殊语义，训练中自然承担了这个角色。也有工作从 LayerNorm、位置编码的数值特性解释（第一个 token 缺少前文、表示容易成为「锚点」）。机制仍在讨论，但现象和保留 sink 的工程做法是确定的。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **除了 sink + 窗口，还有哪些 KV 驱逐/压缩思路？**  
**答：** ① 基于注意力的驱逐（H2O、Scissorhands）：保留注意力权重高的 token 的 KV；② 基于窗口重要性（SnapKV、PyramidKV）：用最近窗口的注意力分布挑出历史里重要的 token；③ 层间差异：不同层对 KV 的需求不同，底层留多、高层留少；④ 压缩类：把旧 KV 合并/低秩压缩（如把多个 token 的 KV 求平均或投影），而不是直接丢；⑤ 量化 + 稀疏注意力结合。共同目标都是「用更少 KV 保留更多有效信息」，代价是精度损失和实现复杂度，需在长上下文任务上实测。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q40"></a>

### Q40. 【进阶】长上下文训练中 Ring Attention、Ulysses、CP 怎么选？

**答：** 长上下文训练的核心矛盾：一条 128K 的序列，attention 计算是 $s^2$，单卡显存装不下、单卡算力算不完。**CP（Context Parallel，上下文并行）**就是把序列维切到多张卡上，每张卡负责一部分 Q，一起把 attention 算完。三种主流做法：
① **Ring Attention**：把序列切成块，每张卡持有一块 Q 和一块 K/V；计算时 K/V 块在卡间**环形传递**（第 0 卡算完把自己的 K/V 发给第 1 卡，同时收第 $n-1$ 卡的），每张卡用 online softmax 把自己那块 Q 对所有经过的 K/V 的贡献累加起来。优点：支持任意长度、不要求头数整除、通信与计算可以重叠；缺点：环上有 $p-1$ 轮通信，轮数多、对延迟敏感；每张卡只存自己那块 KV（显存按卡分摊），但计算时要轮流接收并处理完整序列的 KV 块，用 online softmax 累加。 ② **Ulysses**：思路是「把 head 维和序列维互换」——先用 **all-to-all** 把「按序列切」变成「按头切」：每张卡拿到完整的序列长度，但只负责一部分头，算完 attention 再 all-to-all 换回原来的切分。优点：通信次数少（前后各一次 all-to-all），attention 内部不需要环传；缺点：要求头数能被 CP 整除（每卡至少分到一个头）、序列长度要能整除、all-to-all 的显存峰值较高。 ③ **混合方案（USP 等）**：内层用 Ulysses（在节点内 NVLink 上做 all-to-all，带宽高），外层用 Ring（跨节点做环传），兼顾两者。 选择：序列超长、头数充足、节点内通信好 → Ulysses；头数少或不规则长度、要跨很多节点 → Ring；实际大规模训练常混合。

<sub>![追问](assets/badges/follow.svg)</sub> **CP 和 SP 是一回事吗？**  
**答：** 不是。**SP（Sequence Parallel）** 是在 TP 区域内把激活（LayerNorm、Dropout 等逐 token 操作）按序列切分，解决 TP 下激活冗余的问题，**不改变 attention 的计算方式**（attention 仍由 TP 切头）。**CP** 是把 attention 本身沿序列切到多卡、各卡只算部分 Q，用来处理单卡装不下的超长序列。两者可以叠加：SP 在 TP 组内，CP 在外层。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **Ring Attention 的通信能完全隐藏吗？**  
**答：** 理论上可以：每张卡在等下一块 K/V 到达的同时，可以用当前块做 attention 计算，计算时间大于通信时间就能隐藏。实际能否隐藏取决于块大小与计算/通信比：块太小计算不够长，通信暴露；序列很长时每块的 $QK^T$ 计算量大，容易掩盖。实现上要用双缓冲（一边算当前块、一边预取下一块）和异步通信（NVLink 上的 P2P 或 IB）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="s5"></a>

## 五、推理引擎与调度（Q41–Q51）

<a id="q41"></a>

### Q41. 【必考】vLLM 由哪些模块组成？一个请求从进入到返回经历什么？

**答：** 把一个推理引擎想成「餐厅」：前台负责点单（API 层），大堂经理负责排桌和安排上菜顺序（调度器），后厨决定食材放哪（KV 块管理），厨师按单做菜（GPU 执行模型），最后服务员把菜端出去（采样与解码）。
具体到 vLLM 的模块：① **API 前端**：兼容 OpenAI 接口，负责接收请求、鉴权、参数校验；② **Engine / Scheduler**：引擎核心，调度器每一步决定把哪些请求的哪些 token 放进这一拍的 batch；③ **BlockManager（KV 池）**：管理 PagedAttention 的物理 block，分配、释放、前缀缓存、抢占；④ **Worker / Executor**：真正在 GPU 上跑模型的部分，包含模型权重、attention backend（FlashAttention/FlashMLA/PagedAttention kernel）、CUDA Graph 捕获；⑤ **Sampler + Detokenizer**：从 logits 采样出 token，再把 token 还原成文字流式返回。
一个请求的完整生命周期：用户发来请求 → 分词（tokenize）→ 进入**等待队列** → 调度器把它排进来，向 BlockManager 申请 KV block（若前缀命中缓存，直接引用已有块、跳过对应 token 的 prefill）→ 组成 batch 执行 **prefill**，算出首个 token 并写入 KV → 进入**运行队列**，每一步 decode 追加一个新 token、写一块 KV → 直到遇到 EOS、达到最大长度或停止词 → 释放 KV block（若开了前缀缓存，块会留给后续请求复用）→ 流式返回完整结果。V1 架构把调度、KV 管理、模型执行解耦，用统一的 token 预算和 overlap scheduling 把 CPU 与 GPU 的重叠起来。

<sub>![追问](assets/badges/follow.svg)</sub> **prefill 和 decode 在同一个 batch 里怎么共存？**  
**答：** 引擎按 token 预算把两者混在同一拍：prefill 的 token 很多（比如 2000 个），decode 的 token 很少（每个请求 1 个），所以把长 prefill 切成 chunk（chunked prefill），和 decode 请求一起塞进这一拍。执行时用一个 **varlen（变长）attention kernel**：每个请求的 query 长度不同（prefill 是一段、decode 是 1），KV 长度也不同，kernel 按每个请求的实际长度分别计算。这样 GPU 每拍既有算力型的 prefill、又有带宽型的 decode，既填满算力，又不让长 prefill 卡住其他请求的 TPOT。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **请求结束后 KV 为什么要立刻释放，而不是等请求对象销毁？**  
**答：** 因为 KV block 是系统里最稀缺的资源，调度器需要尽快把它还给池子给下一个请求用。如果靠 Python 的垃圾回收来释放，时机会不可控（可能要等很久），显存就会被「已完成但对象还在」的请求占住。所以引擎里 block 的释放是显式的、和请求状态机绑定：请求一结束（或一个块被淘汰）就立刻归还，引用计数减到 0 的块可以回收或保留给前缀缓存。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q42"></a>

### Q42. 【必考】continuous batching 在引擎里如何实现？调度每一步做什么？

**答：** 先说旧做法为什么不行。传统「静态 batch（static batching）」是把一批请求凑齐、一起送进 GPU，**等这一批里最长的那个全部生成完**才换下一批。问题是：一个请求输出 20 个 token、另一个输出 2000 个 token，短的那个早就结束了，但它的位置一直被占着（GPU 上那几行计算空转），新来的请求也进不来——吞吐很低、延迟也很差。
**continuous batching（连续批处理，Orca 论文提出）** 改成**迭代级调度（iteration-level scheduling）**：每执行完一个 decode step（生成一拍 token），调度器就重新决定下一拍跑哪些请求——已结束的立刻踢出、等待中的新请求立刻加入、被抢占的放回队列。这样 GPU 每一拍都被填满，短请求做完就走、不拖累别人，长请求持续跑着，新请求不断插进来。
每一步调度器大致做四件事：① **选请求**：从运行队列和等待队列里挑，按 token 预算决定这一拍放多少 token（prefill 的 token + decode 的 token 不超过预算）；② **管 KV**：为新请求分配 block，不够时触发抢占；③ **组装输入**：准备每个请求的位置编码、block table、注意力长度等元数据；④ **提交执行并更新状态**：调用模型前向，采样新 token，把状态写回（已生成长度、停止条件判断）。由于一步一调度，调度器本身的 CPU 开销就成了关键路径，所以才有了后面的 overlap scheduling（Q47）和 CUDA Graph（Q45）。

<p align="center"><img src="assets/diagrams/q40-batching.gif" alt="图：continuous batching：每一拍重新组 batch" width="700"></p>

<sub>![追问](assets/badges/follow.svg)</sub> **连续批处理下 prefix 缓存命中怎么处理？**  
**答：** 新请求进来先按块哈希查前缀缓存：命中的块直接引用（引用计数 +1）、跳过这些 token 的 prefill，只算剩下的后缀。这会影响这一拍的预算——本来要算 2000 个 prefill token，命中 1500 个后只剩 500 个。被淘汰的块引用计数归零后回收。还要注意：命中块可能正被其他请求使用，写入新 token 时要写时复制，不能改到别人正在读的块。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **continuous batching 和静态 batch 的吞吐差多少？**  
**答：** 取决于输出长度的离散程度：输出长度差异越大，静态 batch 里「等最长请求」浪费越多，连续批处理提升越明显。Orca 论文报告在高变异负载下吞吐提升数倍；如果所有请求输出长度都完全相同，两者差别很小。线上真实流量输出长度是长尾分布，所以连续批处理基本是标配。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q43"></a>

### Q43. 【高频】SGLang 的 RadixAttention 与 vLLM 的前缀缓存有什么区别？基数树怎么实现复用与淘汰？

**答：** 两者的目标完全一样——把多轮对话、Agent、few-shot、并行采样里重复前缀的 KV Cache 存下来复用，省掉重复 prefill——但底层数据结构与调度哲学不同：
① **SGLang RadixAttention（压缩前缀树 / 基数树）**：把所有请求产生过的 token 序列组织成一棵 **Radix Tree**，每条边存一段压缩后的 token 序列和对应的 KV 显存页指针（Page ID 列表），节点维护 `lock_ref`（正在运行的请求锁计数）和 `last_access_time`。新请求进来时从根节点沿 token 匹配：若在某条边的中间分叉，就把该边**分裂（split）**成「公共前缀 + 两个子分支」，支持**任意 token 粒度**的共享（不必等整块填满）。
② **vLLM Automatic Prefix Caching（块级哈希链）**：把 KV 切成固定长度的物理 block（如 16 token），用 `hash(parent_block_hash, block_tokens)` 建哈希表，查表是 $O(1)$；只有**整块填满且完全一致**才能命中，未满尾块不入缓存。实现极简，与 PagedAttention 天然一体、没有节点分裂开销。
③ **淘汰策略（LRU）**：RadixAttention 的妙处在于**树形 LRU**——只有 `lock_ref == 0` 的**叶子节点**才允许被淘汰（避免把中间公共前缀删了导致子节点全废）；每次挑最久未访问的叶子释放其 KV 页，若父节点因此变成新的空闲叶子，再递归进入淘汰候选队列。
④ **缓存感知调度（Cache-Aware Scheduling）**：SGLang 在等待队列里不是简单 FIFO，而是按**最长前缀匹配优先（Longest Prefix Match）**重排请求，让共享同一前缀的请求扎堆连续执行，把 KV 留在热缓存里再释放，进一步拉高命中率（代价是要防长尾饥饿，需配最大等待时间约束）。

<p align="center"><img src="assets/diagrams/q-radix.svg" alt="图：SGLang RadixAttention 基数树与 vLLM 块级哈希链对比" width="720"></p>

<sub>![追问](assets/badges/follow.svg)</sub> **RadixAttention 会不会因为树太深或分裂太频繁导致 CPU 调度变慢？**  
**答：** 不会成为主要瓶颈，因为基数树是**压缩前缀树**（没有分叉的连续几千 token 只占一条边，树高只和「实际分叉次数」有关，而不是 token 总数），查找复杂度是 $O(\text{prompt\_len})$ 的轻操作；且 SGLang 已把树匹配与 overlap scheduling 结合，并支持按 page 大小对齐（如 `page_size=16` 或 `64`）减少细碎分裂，兼顾 FlashInfer/FlashAttention 的 paged kernel 访存效率。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **多实例集群下，RadixAttention 怎么和前缀感知路由配合？**  
**答：** 单机 RadixTree 只管本机显存，集群层（如 SGLang Router / Mooncake / Dynamo）维护一棵轻量近似基数树（Approximate Radix Tree）或定期同步各 worker 的前缀摘要，优先把请求路由到**命中前缀最长且负载未过载**的实例；若本机显存满、冷前缀还可沿 RadixTree 叶子异步 offload 到 CPU/SSD/分布式 KV 池（见 Q38、Q126）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q44"></a>

### Q44. 【高频】preemption（抢占）是什么？recompute 与 swap 怎么选？

**答：** 显存是有限的，KV 池也有上限。当调度器发现「再给新请求分配 block 就会超」时，必须从正在跑的请求里挑一些，把它们占的 KV 释放掉腾地方——这就是 **preemption（抢占）**，类似操作系统内存不够时把进程换出。被抢占的请求不会丢，只是状态回退：回到等待队列，等显存够了再恢复。
两种恢复方式：① **swap（换出）**：把被抢占请求的 KV 块拷到 CPU 内存（pinned memory），之后需要时再拷回 GPU 继续 decode；优点是恢复时不用重算、速度快，缺点是占 CPU 内存、走 PCIe 带宽（约 25GB/s，1GB 的 KV 要 40ms），而且 KV 越大换得越慢。② **recompute（重算）**：直接丢弃 KV，恢复时把这个请求已生成的 token 连同 prompt 重新 prefill 一遍；优点是省内存、实现简单，缺点是浪费一遍 prefill 算力（但若前缀缓存命中，重算其实很便宜，因为大部分 KV 可以直接复用）。
vLLM 默认优先 recompute（因为配合前缀缓存重算代价低），显存特别紧张时才用 swap。减少抢占的办法：按请求长度分桶/隔离、限制最大并发（`max_num_seqs`）、调小 `max_num_batched_tokens`、上 KV 量化省显存、或者加卡。

<sub>![追问](assets/badges/follow.svg)</sub> **抢占多了有什么信号？**  
**答：** 指标上：`preempted sequences`（被抢占请求数）持续上涨、TTFT 和 TPOT 的尾部（P99）明显变差、GPU 利用率反而下降（因为大量算力花在重复 prefill 上）。根因通常是 KV 池不够（并发塞太满、上下文太长）或 batch 参数设得太激进。处理：调 `gpu_memory_utilization`（给 KV 留更多空间）、降 `max_num_seqs`、开 KV 量化/offload，或扩机器。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **抢占会不会影响生成结果？**  
**答：** 不会影响正确性：recompute 时把已有 token 重新算一遍，结果等价（注意采样随机数状态要保存/恢复，否则同一请求前后两次采样序列可能不一致）；swap 则是原样搬回。但如果用了随机采样且随机状态没恢复，可能表现为「恢复后输出风格变了」。工程上要保存每个请求的 RNG 状态。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q45"></a>

### Q45. 【高频】CUDA Graph 在推理中怎么用？piecewise CUDA Graph 是什么？

**答：** 先理解为什么需要它：decode 一步要跑几百个 GPU kernel（每个 Linear、LayerNorm、attention 都是一个小 kernel），每个 kernel 都要由 CPU 发起一次 launch，还要走 Python → C++ → CUDA driver 的调用链。小 batch 时 GPU 算一个 kernel 只要几微秒，但 CPU 发起一次 launch 可能要 5–10 微秒，几百个 kernel 累积下来 CPU 开销达到毫秒级，GPU 上 kernel 之间出现大量「空泡」，利用率上不去。
**CUDA Graph** 的做法：第一次把「一串 kernel 和它们的参数、依赖关系」**录制（capture）**成一张图，之后每次只需要一次 **replay** 把整张图提交给 GPU，由驱动一次性把整串 kernel 排好，彻底省掉逐 kernel 的 launch 开销和 Python 调度开销。
但它的限制很硬：图里的 **shape、显存地址、指针都必须固定**，图内不能有主机同步（`.item()`、`cudaStreamSynchronize`）、不能有动态显存分配、不能有依赖数据的控制流。而推理时 batch 大小每拍都变、KV 长度也变，怎么办？**piecewise CUDA Graph（分段图）**：把模型拆成「静态部分」和「动态部分」——embedding、LayerNorm、QKV 投影、MLP、残差等形状只由 batch 决定的，按几个 batch 档位（如 1、2、4、8…）各录一张图；而 attention 因为 KV 地址和长度动态变化，单独走 eager 执行。一拍里先 replay 静态图，中间调 attention，再 replay 下一段静态图，拼起来就是一拍。vLLM V1、SGLang 都这么做。

<sub>![追问](assets/badges/follow.svg)</sub> **CUDA Graph 捕获失败或变慢的常见原因？**  
**答：** ① 图里有动态 shape（新 batch 大小没录过，只能回退 eager）；② 有主机同步或 `.item()`、`.cpu()` 把 GPU 结果读回 CPU；③ 图内有显存分配（不在 PyTorch caching allocator 的捕获模式里）；④ 用了不支持的通信算子或自定义算子（如某些 NCCL 调用、第三方的量化 kernel）；⑤ 分桶太细导致要录很多张图、占大量显存，太粗则命中率低；⑥ 权重指针固定：热更新权重时图里指向的还是旧地址，必须销毁重建图。排查看日志里有没有「capture failed」「replaying graph」的统计，以及 nsys 里 CPU 提交是否变短。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **piecewise CUDA Graph 和全图 CUDA Graph 怎么取舍？**  
**答：** 纯 decode 批（所有请求都是 1 token、无 prefill 混入）适合**全图 CUDA Graph**（连 attention 一起录进去，只需在 replay 前原地更新固定的 `block_table` 和 `seq_lens` 缓冲区），launch 次数降到 1 次，延迟最低；而开启 chunked prefill（prefill + decode 混批）或变长 attention 时，attention 内部元数据复杂、难以全图捕获，用 **piecewise CUDA Graph** 把线性层/MLP/Norm 录成静态段、只把 attention 留在 eager，既保住了 90% 以上的 launch 收益，又兼容复杂调度。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q46"></a>

### Q46. 【高频】推理的 CPU 瓶颈体现在哪？怎么优化？

**答：** 一个常见的误解是「推理慢就是 GPU 不行」。实际上 decode 每一拍，CPU 要做的事一点也不少：① Python 里的调度循环（选请求、算预算、维护状态）；② 组装 batch 的元数据（input_ids、position_ids、block table、seq_lens 等一堆张量）；③ tokenizer/detokenizer（尤其流式输出时逐 token 解码）；④ 采样（top-p、top-k、温度，通常还有一堆 Python 逻辑）；⑤ 发起几百个 kernel launch。当模型比较小（如 7B）或 batch 不大时，GPU 算一拍只要几毫秒，CPU 却要花十几毫秒——GPU 算完就空等下一拍，表现为 **GPU 利用率低、ITL 抖动大、吞吐上不去**。
优化手段：① **CUDA Graph**：把几百次 launch 压成一次 replay（Q45）；② **overlap scheduling**：让 CPU 准备下一拍和 GPU 算当前拍并行（Q47）；③ **把热路径下沉到 C++/Rust**：vLLM 把采样、调度、block 管理部分移到 C++，SGLang 用 C++/Rust 重写部分热路径与采样/路由组件；④ **torch.compile** 或静态图减少 Python 开销；⑤ **异步 detokenize**：把 token 解码放到独立线程/进程，不阻塞主循环；⑥ 批量采样、减少每步的 Python 对象分配与张量创建（预分配 buffer 复用）。

<sub>![追问](assets/badges/follow.svg)</sub> **怎么判断是不是 CPU 瓶颈？**  
**答：** 几个快速判据：① 用 **nsys** 看时间线：GPU 上 kernel 之间有大段空隙、CPU 线程在跑 Python/C++ 调度函数；② `pidstat` / `top` 看某个 CPU 核打满（单线程调度）；③ 对比实验：同样配置下换成更大的模型，如果吞吐反而没降甚至差不多，说明 GPU 一直在等 CPU；关掉 CUDA Graph 后吞吐明显下降也说明 launch 开销占比高；④ 指标上 GPU 利用率只有 30%–50%，且 ITL 远大于单步理论计算时间。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **CPU 瓶颈和带宽瓶颈怎么区分？**  
**答：** 带宽瓶颈时 GPU 是「忙的」——kernel 在跑，只是受限于读权重/KV 的速度，nsys 里 GPU 时间线是连续的、利用率不低但离峰值算力远；CPU 瓶颈时 GPU 是「闲的」——时间线上一段一段的空洞，等 CPU 提交。另外把 batch 调大：带宽瓶颈下吞吐随 batch 明显上升，CPU 瓶颈下吞吐基本不变（每拍时间被 CPU 固定住了）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q47"></a>

### Q47. 【加分】推理引擎里的 overlap scheduling（计算与调度重叠）是什么？为什么 vLLM V1 和 SGLang 都强调它？

**答：** 前面 Q46 说过，decode 每步的 CPU 工作（选请求、算预算、组装元数据、提交 kernel）可能比 GPU 算这一拍还慢。如果串行执行：CPU 花 8ms 准备第 $i$ 拍 → GPU 花 5ms 算第 $i$ 拍 → CPU 再准备第 $i+1$ 拍……GPU 每 13ms 才干活 5ms，利用率只有 38%。
**overlap scheduling** 就是让两件事并行：**GPU 正在算第 $i$ 拍的同时，CPU 已经在准备第 $i+1$ 拍的元数据**；GPU 一空闲，下一拍的输入已经就绪，立刻提交。这样关键路径从「CPU + GPU」变成「max(CPU, GPU)」，CPU 开销被隐藏掉。vLLM V1 把调度器和执行器解耦成异步流水线（调度器提前一步产出下一批的元数据，执行器在 GPU 上跑当前批，用 future/event 同步），SGLang 有专门的 overlap mode（把采样、调度放到独立 stream 与 GPU 计算重叠）。对小模型、小 batch、CPU 较慢的场景提升特别明显，是「GPU 利用率从 40% 提到 80%」这类优化里的关键一招。

<sub>![追问](assets/badges/follow.svg)</sub> **overlap 会不会破坏正确性？**  
**答：** 会引入数据依赖问题，必须显式处理：下一拍的调度需要知道上一拍的采样结果（生成了什么 token、哪些请求结束了），但此时上一拍还在 GPU 上算。解决办法：① 把「必须等结果」的部分延迟一步——先用占位/上一步的已知信息做调度，等 GPU 完成再补齐；② 用 CUDA event / stream 做细粒度同步，只同步真正有依赖的环节（比如采样结果回传），其余（如 KV 写入、位置更新）在 GPU 上异步完成；③ 请求结束、取消、抢占这些状态变更要等 GPU 侧确认后再回收 block。实现上是一个状态机 + 异步任务图，vLLM V1 和 SGLang 都在这块踩过不少坑（比如 block 提前释放导致的数据竞争）。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **overlap scheduling 和 CUDA Graph 是什么关系？**  
**答：** 互补：CUDA Graph 省的是「GPU 侧的 launch 开销」（把几百个小 kernel 合成一次 replay），overlap scheduling 省的是「CPU 侧的准备开销」（把调度与计算并行）。两者叠加：CPU 在准备下一拍的元数据时，GPU 正在 replay 当前拍的图。但要注意，CUDA Graph replay 本身也是 CPU 提交动作，需要放在合适的 stream 上，避免与 overlap 的同步点互相阻塞。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q48"></a>

### Q48. 【高频】结构化输出（JSON、正则）如何实现？如何不拖慢 decode？

**答：** 需求是让模型输出**严格符合语法**（比如 JSON Schema、正则表达式、某个 DSL），不能多一个逗号、不能缺一个括号。做法不是「让它自己注意」，而是**在采样时强制约束**：把语法编译成一个**状态机**（有限自动机）或**下推自动机**（能处理嵌套括号这类需要栈的结构），当前已生成的内容对应状态机里的一个状态；每步解码前，根据当前状态算出「**哪些 token 是合法的**」（能从这个状态合法转移到下一个状态），把不合法 token 的 logits 全部置为 $-\infty$，再做 softmax 采样；采样出一个 token 后，状态机按它转移，进入下一状态。这样输出的每一步都保证语法合法，最后必然是合法 JSON。
为什么容易拖慢：每步都要算一遍 mask，还要在 CPU 和 GPU 之间传状态。优化手段：① **语法编译缓存**：同一个 schema 只编译一次，状态机编译很贵；② **位掩码在 GPU 上批量 apply**：把每个状态的合法 token 集合预计算成 bitmask 张量，直接在 GPU 上做 logits mask，避免 CPU 逐 token 循环；③ **jump-forward（跳转解码）**：当当前状态只有唯一合法 token（比如刚输出了 `{`，下一个必须是 `"` 或 `}`，如果语法规定必须 `"`），就**直接批量填**这些确定的 token，跳过若干步 decode——既保证正确又变快；④ 用优化过的库：xgrammar、outlines、llguidance、vLLM/SGLang 内置的结构化输出后端；⑤ 提前预编译 + 状态缓存。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么结构化输出有时反而变慢？**  
**答：** ① 状态机每步要查表算 mask，若在 CPU 上同步做、或语法很复杂（嵌套很深、正则回溯爆炸）导致状态数爆炸，CPU 开销超过 GPU 计算；② 强制语法改变了 token 分布：模型本来想输出的 token 被屏蔽，只能选次优的，可能导致输出变长（更多 token）、或者频繁触发「只有一个合法 token」的长链，降低有效信息密度；③ 语法约束下 beam/采样可能生成更冗长的字段。所以要用优化过的库、限制语法复杂度，并实测端到端延迟。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **XGrammar 为什么比早期 Outlines 快一个量级？**  
**答：** 词表通常有 128K–150K 个 token，每步把整个词表都在状态机上跑一遍太慢。XGrammar 把词表分成**上下文无关 token**（只看当前语法状态就能提前算好合法性，离线预计算并压缩成 bitmask）和**上下文相关 token**（极少数需要运行时按栈状态检查的 token），运行时只检查极小比例的动态 token，并把 bitmask 计算和 GPU 采样做成异步重叠，每步 mask 开销压到几十微秒级。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q49"></a>

### Q49. 【高频】确定性推理（Batch-Invariance / Determinism）为什么难？为什么 temperature=0 换个 batch 结果也会变，如何解决？

**答：** 线上评测、金融/医疗合规审计、以及 RLHF/GRPO 的 rollout 一致性排查（Q138）经常遇到一个反直觉现象：**明明把 `temperature=0`（贪婪采样）和随机种子写死了，同一个 prompt 在并发 1 和并发 32 下跑出来的回答居然不一样！**
根因不是 GPU 硬件随机，而是**浮点加法的非结合律** $(a + b) + c \ne a + (b + c)$ 叠加推理引擎的**批大小依赖（Batch-Variance）**：
① **GEMM / Split-K 规约顺序随 batch 变**：cuBLAS / CUTLASS 会根据当前步的 batch token 数 $M$ 自动挑选不同的 tile 大小、指令路径甚至开启 **Split-K**（把 K 维拆给多个 thread block 并行算再累加）。同一个请求在 `batch=1` 走 GEMV kernel，在 `batch=32` 走 Tensor Core tiled GEMM，矩阵乘的累加顺序完全不同，BF16 下引入 $10^{-3}$ 量级差异。
② **Attention 的 Split-KV 与 Paged 归约顺序变**：decode 时 FlashDecoding / FlashInfer 会按当前 batch 和序列长度动态决定 KV 切几段（`num_splits`），chunked prefill 也会把 prompt 切块，导致 online softmax 的归约树形状随并发和调度状态变化。
③ **RMSNorm / Reduce 与并行通信**：跨卡 All-Reduce（Ring/Tree 随消息大小切算法）或不同核数下的并行归约顺序改变，在词表 logits 接近的两个候选 token 之间，微小浮点漂移就会触发 `argmax` 翻转，随后自回归滚雪球彻底分叉！

**如何实现 Batch-Invariant（批无关）确定性推理**（2025–2026 Thinking Machines Lab、vLLM、SGLang 落地实践）：
① **固定规约树（Fixed Reduction Order）**：对 RMSNorm、GEMM、Attention 强制使用**不随 batch 大小改变 K 维/KV 维切分方式**的确定性 kernel——例如 GEMM 禁用动态 Split-K、固定 tile 的 K 维累加顺序；Attention 固定 Split-KV 的块大小（按固定页数切分而非按 SM 剩余数动态均分），确保单个请求无论跟谁拼 batch，其每层算出的位级（bit-exact）数值完全一致。
② **关闭非确定性通信与编译重排**：TP/EP 的 All-Reduce 固定确定性算法（禁用非确定性原子加），对 `torch.compile` / Inductor 禁用改变归约顺序的激进重排。
③ **量化与引擎对齐**：统一训练与推理的算子精度与缩放口径，避免在线动态 scale 受同 batch 其他请求影响（绝不能对跨请求的 batch 维做 per-tensor 统计）。

<sub>![追问](assets/badges/follow.svg)</sub> **开启 Batch-Invariant 确定性推理的性能代价有多大？**  
**答：** 核心代价是**放弃了一部分针对小 batch 的硬件自适应优化**（比如小 M 时不能开 Split-K 吃满 SM、decode 不能按空闲 SM 动态拉满 Split-KV 并行度）。实测在 vLLM / SGLang 里开启全链路 batch-invariant kernel，吞吐通常会下降 **10%–25%**（小 batch 影响略大，大 batch 影响较小）。因此生产上一般按需开启：离线基准评测、强合规租户、以及对 Train-Inference Mismatch 极敏感的 RL rollout 任务开启，普通在线对话保持默认高性能路径。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么确定性推理对 RL（GRPO/PPO）训练特别重要？**  
**答：** 当推理引擎和训练引擎的算子规约顺序一致（甚至实现 bit-exact 一致）时，rollout 算出的 `old_logprob` 与训练引擎重算的 `logprob` 偏差趋近于 0，能够从根源消除 **Train-Inference Mismatch** 导致的 importance ratio 爆炸和策略崩溃，让 on-policy RL 训练曲线显著更稳、不再莫名掉点（见 Q138）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q50"></a>

### Q50. 【进阶】多 LoRA 与多模型服务怎么做？

**答：** 场景：一个基座模型要服务很多租户/任务，每个租户有自己的微调适配器（LoRA adapter），不可能每个租户存一份完整模型。**多 LoRA 服务**的思路：基座权重只存一份、全局共享，每个请求带上自己的 adapter ID；每个 adapter 只包含低秩矩阵 $A$、 $B$（参数量通常只有基座的千分之一量级），可以放进显存池里按需加载。执行时，同一 batch 里不同请求可能用不同 adapter——需要 kernel 支持「**按 token 选 adapter**」：对每个 token 用对应 adapter 做低秩增量计算（ $W x + B A x$），S-LoRA 用统一的分页显存池管理所有 adapter、vLLM 的多 LoRA 支持动态加载/卸载。这样 100 个租户可能只占 1 个基座 + 100 份小 adapter 的显存，比 100 份完整模型省几个数量级。
**多模型服务**：要么按模型分实例/分池（简单、隔离好、但显存利用率低），要么同一实例里多模型分时复用（按模型 ID 路由，配合 LRU 把冷模型卸载、热模型常驻）。注意点：adapter 的 rank 与作用层不同会影响 kernel 选择与 batch 组装（不同 rank 不能简单混在一个 GEMM 里，常按 rank 分组或 pad 到统一 rank）；还要权衡「合并（merge）进基座」和「不 merge」：merge 后推理零额外开销、但不能动态切换，不 merge 可动态切换、但每步多一次低秩计算。

<sub>![追问](assets/badges/follow.svg)</sub> **LoRA 在 batch 里混跑要注意什么？**  
**答：** ① 同一 batch 内 adapter 不同，需要 kernel 支持按 token 选 adapter（否则只能把同 adapter 的请求凑一批，降低 batch 利用率）；② 要算 adapter 的显存占用与加载/卸载开销（adapter 切换要搬权重）；③ 不同 adapter 的 rank 不同时要统一或分组；④ 前缀缓存要与 adapter 绑定：不同 adapter 的相同 prompt 算出的 KV 不同，不能混用缓存；⑤ 采样与停止条件按请求独立维护。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **S-LoRA 的核心贡献是什么？**  
**答：** 它把「大量 LoRA adapter + 动态 batching」做成系统：用统一的显存池（类似 PagedAttention 分页）存所有 adapter 的权重、按需换入换出，用定制的 batched LoRA kernel（把不同 rank 的 adapter pad 到统一尺寸后批量算）支持「一个 batch 里多个 adapter」，并做了请求调度来最大化 batch 内 adapter 的局部性。它让单卡同时服务上千个 adapter 成为可能。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q51"></a>

### Q51. 【进阶】PD 分离里 KV 怎么从 Prefill 节点传到 Decode 节点？带宽怎么估？

**答：** 为什么要把 prefill 和 decode 拆到不同节点（PD 分离）：prefill 是算力受限、decode 是带宽受限，混在一起时两者的最优 batch 大小、并行策略互相打架（比如 prefill 想大批量吃算力，decode 想小 batch 保 TPOT）。拆开后 prefill 池和 decode 池可以各自扩缩，但代价是：**prefill 算出的 KV Cache 必须传给 decode 节点**，因为 decode 每一步都要读历史 KV。
传输方式：① **RDMA 直传**：prefill 节点的 GPU 通过 GPUDirect RDMA 把 KV 块直接写到 decode 节点的 GPU 显存，不经过 CPU，延迟低、带宽高（IB 200Gb/s 或 RoCE）；② **共享池**：先写到共享的 CPU 内存 / NVMe / 分布式存储（如 Mooncake 的 KV 池），decode 节点再拉取，适合 prefill 和 decode 节点不固定配对的场景；③ **库层抽象**：NIXL、Mooncake Transfer Engine、LMCache 这类负责多网卡聚合、RDMA 传输、完成通知、失败重试。
带宽估算（面试常考）：每请求 KV 大小 $= 2 \times \text{layers} \times H_{\text{kv}} \times d_{\text{head}} \times \text{input len} \times \text{bytes}$。以 80 层、GQA 8 头 × 128 维、BF16、输入 8K token 为例：每 token 每层 $2 \times 8 \times 128 \times 2\ \text{B} = 4\ \text{KB}$，80 层就是 320KB/token，8K token 约 **2.68GB**。200Gb/s 网卡理论 25GB/s、实测约 20GB/s，传一个请求约 **130ms**。这笔时间要和 decode 时间比：如果输出 2000 个 token、TPOT 30ms，decode 总共 60 秒，130ms 的传输只占 0.2%，可以忽略；但如果是**长输入短输出**（8K 输入只输出 10 个 token），decode 才 300ms，传输 130ms 就占了快一半——这时要靠多网卡并发、分层传输（先传前面几层让 decode 尽早开跑）、以及与 prefill 计算重叠来掩盖。

<sub>![追问](assets/badges/follow.svg)</sub> **PD 分离为什么能提升吞吐？**  
**答：** 因为两类任务对硬件的需求不同：prefill 要算力（大 batch 矩阵乘），decode 要带宽（读权重和 KV），混在一起时：
① 一个长 prefill 会把正在 decode 的请求的 TPOT 拉爆（互相干扰）；
② 最优并行配置不同：prefill 适合大 TP、decode 适合小 TP + 大 EP 或大 batch；
③ 资源扩缩不能独立：流量里 prompt 长度和输出长度的比例会变，拆开才能各自弹性扩容。
拆开后 TTFT 和 TPOT 都更稳，整体吞吐更高；代价是 KV 传输开销、两套池的调度和故障处理复杂度、以及「prefill 和 decode 的配比要调」。常见做法是按「每请求平均 prefill 时间 / decode 时间」的比值来配池子大小。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **PD 分离下如果 decode 节点挂了怎么办？**  
**答：** 需要容错设计：① prefill 侧保留已算好的 KV 一段时间（或写到共享池），decode 节点失败后由调度器重新分配一个 decode 节点，从共享池拉取 KV 继续，避免重新 prefill；② 请求级重试：检测到连接断开就把请求重新走一遍流程（要幂等、注意重复计费/重复输出）；③ 健康检查与摘除：负载均衡器把故障节点摘掉，正在它上面的请求迁走；④ 超时与背压：传输超时要能中止并回退。这也是为什么很多团队先用「PD 混部 + chunked prefill」作为简单方案，等规模大了再上真正的 PD 分离。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="s6"></a>

## 六、量化与低精度（Q52–Q59）

<a id="q52"></a>

### Q52. 【必考】量化有哪些路线？PTQ 与 QAT 的区别？

**答：** 先讲清楚量化在干什么。模型权重和激活本来是 FP16/BF16 这样的浮点数（2 字节），量化就是**用更少的位数来表示这些数**：比如把权重压成 INT4（0.5 字节）或 FP8（1 字节），用一个缩放因子（scale）把浮点区间映射到整数/低精度浮点区间，计算时再反量化（或直接用低精度算）。好处有两个：**省显存**（放得下更大模型/更多 KV）和**省带宽**（decode 读权重更快），W8A8 这类连激活也压的还能**省算力**（prefill 用低精度 tensor core 更快）。代价是精度损失，要控制在可接受范围。
分类方式有几种。**按压什么**：① **W8A16 / W4A16**：只压权重、激活还是 FP16，decode 带宽受限场景最常用；② **W8A8**（INT8 或 FP8）：权重和激活都压，prefill 算力也受益，是训练和推理的热门方向；③ **W4A8 / W4A4 / FP4**：更激进，精度挑战更大；④ **KV Cache 量化**（见 Q36）。**按什么时候做**：① **PTQ（Post-Training Quantization，训练后量化）**：拿训练好的模型，用一小批校准数据（几百条）统计每层权重的范围/分布，算好 scale 直接量化，成本极低、不需要重训，是工业界主流；② **QAT（Quantization-Aware Training，量化感知训练）**：在训练（或微调）时插入「伪量化」节点，前向时模拟量化误差、反向仍用浮点梯度，让模型在训练中就适应量化误差，精度最好但需要训练资源，常用于 INT4 以下或对精度要求极高的场景。**按粒度**：per-tensor（整个张量一个 scale）、per-channel（每个输出通道一个）、per-group（每 128 或 64 个元素一个，4-bit 常用）、per-block（二维块，FP8 训练常用）；对称（有符号整数以 0 为中心）与非对称（带零点偏移，适合分布偏斜的激活）。工程选型顺序：先看硬件/推理引擎支持哪种 kernel（INT4、FP8、FP4），再看精度回归结果，最后实测是否真的省显存、提吞吐。

<sub>![追问](assets/badges/follow.svg)</sub> **W4A16 为什么能加速 decode？**  
**答：** decode 是带宽受限（见 Q21），每生成一个 token 都要把全部权重从显存读一遍。W4A16 把权重从 2 字节压到 0.5 字节，读取量降到 1/4，理论吞吐上限接近 4 倍（实际受 KV 读取、反量化计算、kernel 效率限制，通常能到 2–3 倍）。而 prefill 是算力受限，权重压缩对算力没帮助，所以 W4A16 的收益主要在 decode 和显存受限的场景。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **PTQ 和 QAT 怎么选？**  
**答：** 绝大多数情况先做 PTQ（GPTQ、AWQ、SmoothQuant 这类），成本低、几天内能出结果，INT8 和多数模型的 W4A16 都能满足要求。只有当 PTQ 掉点明显、或要上极低比特（W3、W2、W4A4）且对精度敏感时，才考虑 QAT（或者「PTQ + 少量蒸馏/微调」这种折中，成本远低于从头 QAT）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q53"></a>

### Q53. 【必考】GPTQ 与 AWQ 的原理区别？

**答：** 两者都是**只量化权重**（W4A16 或 W3A16）的 PTQ 方法，目标都是让 4-bit 权重的模型尽量不掉点，但思路完全不同。
**GPTQ** 走的是「**逐层误差补偿**」路线，来自 OBQ 的高效工程化。它把量化看成优化问题：对一层线性层，希望量化后的输出 $W_q X$ 和原始输出 $W X$ 尽量接近。用校准数据算 Hessian（ $H = 2XX^T$，描述输入的协方差结构），然后按列逐个量化权重：量化某一列时，会引入误差；GPTQ 把这个误差按 Hessian 的逆 $H^{-1}$ 分配到**还没量化的列**上，让它们「提前补偿」这个误差。这样整层输出误差最小。它需要校准数据跑一遍前向，计算量适中，INT4 + group size 128 是常见配置。
**AWQ** 走的是「**激活感知的通道缩放**」路线。它观察到一个关键现象：权重里只有大约 1% 的「**显著通道**」（对应激活值很大的那些通道）决定了模型精度，量化时如果把它们的 scale 和保护做好，其余权重随便量化都不太掉点。于是 AWQ 用校准数据统计激活，找出显著通道，给这些通道的权重乘一个 per-channel 缩放 $s$（把显著权重放大、对应的激活除以 $s$，因为 $W x = (W \cdot s)(x / s)$ 数学上等价，但放大了显著权重后，它们量化时的相对误差就变小了），再量化权重。AWQ 不需要反向传播、不依赖 Hessian 求逆，实现简单、对 kernel 友好。
一句话：**GPTQ 靠二阶误差补偿（把误差摊给后面的列），AWQ 靠激活感知的通道缩放（保护显著通道）**。实践中 AWQ 在指令模型上精度更稳、通用性好；GPTQ 在部分模型上困惑度更低、生态更成熟（AutoGPTQ、GPTQModel）。

<sub>![追问](assets/badges/follow.svg)</sub> **两者怎么选？**  
**答：** 看三点：① 精度：用你的真实任务（不是只看困惑度）做回归对比；② kernel 支持：Marlin 等高效 kernel 对 AWQ 和 GPTQ 的 4-bit 都有优化，vLLM、TensorRT-LLM 对两者都支持；③ 工程成本：AWQ 校准快、超参少，GPTQ 调 group size 和 dampening 需要经验。实际项目里常两个都跑一遍，挑精度和速度综合好的。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **group size 128 是什么意思？为什么不是整个矩阵一个 scale？**  
**答：** group size 128 指「每 128 个权重共用一组量化参数（scale 和零点）」。整个矩阵一个 scale（per-tensor）的问题是：只要有一个离群大权重，scale 就要按它设得很大，其他正常权重的量化步长被拉粗、精度崩掉；per-group 把矩阵分成小组，每组各自定 scale，小范围的数值分布更集中、量化更细，精度明显更好。代价是每组要多存 scale/零点，且 kernel 读取 scale 时开销略增。4-bit 通常用 128（或 64），2–3 bit 要用更小的组。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q54"></a>

### Q54. 【必考】SmoothQuant 解决什么问题？

**答：** 先说 W8A8 的难处。要把**激活**也量化成 INT8（这样矩阵乘就能用 INT8 tensor core，prefill 算力翻倍），最大的障碍是激活里存在**离群值（outlier）**：某些通道的激活值特别大（比别的通道大几十上百倍），如果用一个 per-tensor 的 scale，这个 scale 会被离群值撑大，导致其他正常通道的数值全部被压到很小的范围、量化后精度丢失严重，模型直接崩掉。
**SmoothQuant** 的洞察是：激活难量化，但权重好量化（权重分布比较均匀、没有离群通道）。那能不能把「量化难度」从激活搬到权重上？利用线性层的数学等价性： $Y = X W = (X \cdot \mathrm{diag}(s)^{-1}) (\mathrm{diag}(s) \cdot W)$，也就是给激活的第 $j$ 个通道除以 $s_j$、给权重的对应通道乘以 $s_j$，结果完全不变。取 $s_j = \max(|X_j|)^{\alpha} / \max(|W_j|)^{1-\alpha}$（ $\alpha$ 通常 0.5，可调），意思是：激活大的通道除以一个大的 $s$（把它压小、离群值被削平），对应的权重乘上这个 $s$（权重范围变大一点，但权重本来就好量化，稍微大一点也能承受）。这样激活和权重的动态范围被「拉平」，两者都能用 per-tensor（或 per-channel）INT8 量化，精度损失很小。SmoothQuant 是 **W8A8** 方法，既省显存/带宽又省算力（prefill 用 INT8 算），常用于 INT8 推理（比如 TRT-LLM 的 INT8、vLLM 的 W8A8 方案）。

<sub>![追问](assets/badges/follow.svg)</sub> **SmoothQuant 和 AWQ 的区别？**  
**答：** 目标不同：**SmoothQuant 是 W8A8**（权重和激活都 INT8，为了算力也省、显存也省），要解决的是「激活的离群值导致激活难量化」；**AWQ 是 W4A16**（只量化权重，为了省显存和 decode 带宽），要解决的是「权重里少数显著通道要保护」。两者都用了「per-channel 缩放」这个技巧，但作用对象和目的不同：SmoothQuant 缩放在激活与权重之间转移难度；AWQ 缩放是为了放大显著权重、降低它们的量化相对误差。两者也可以叠加（先 SmoothQuant 再 AWQ）。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **α 取 0.5 是什么意思？调大调小会怎样？**  
**答：** $\alpha$ 控制「把多少难度从激活搬到权重」： $\alpha = 1$ 表示 $s_j = \max(|X_j|)$，把激活完全压平、难度全给权重（权重可能承受不了）； $\alpha = 0$ 表示 $s_j = 1 / \max(|W_j|)$，权重被归一化、量化难度全留在激活上（相当于几乎不搬，激活仍难量化）。0.5 是折中，让激活和权重的动态范围都处于「好量化」的区间。如果激活离群值特别严重，可以调大 $\alpha$；如果权重分布也很陡峭，就调小一点。通常用少量校准数据网格搜索。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q55"></a>

### Q55. 【必考】FP8 的 E4M3 与 E5M2 怎么选？per-tensor 与 per-block scaling 差别？

**答：** 先把 FP8 的两种格式说清楚。浮点数由「符号位 + 指数位 + 尾数位」组成，指数位决定**范围**（能表示多大/多小的数），尾数位决定**精度**（同样范围内能分多细）：
① **E4M3**：4 位指数 + 3 位尾数，最大约 448，精度较高（能表示约 3 位有效数字）、范围较小；② **E5M2**：5 位指数 + 2 位尾数，最大约 57344，范围大、精度低（只有 2 位尾数）。
所以惯例是：**前向的权重与激活用 E4M3**（数值分布相对集中，需要精度），**反向的梯度用 E5M2**（梯度动态范围很大、有小梯度也有大梯度，需要范围）。NVIDIA Transformer Engine 等实现常用这套分工；DeepSeek-V3 则靠更细的 per-block scaling 把所有权重、激活和梯度都压进 E4M3 的高精度范围（精度优先，范围交给缩放处理）。另外 FP8 还支持「延迟缩放（delayed scaling）」：先用上一批的统计量定 scale，每若干步更新一次，省去每步归约的开销。
**scaling 粒度**是 FP8 精度好坏的关键。**per-tensor scaling**：整个张量（一个权重矩阵或一个激活张量）共用一个 scale，简单、开销小，但如果张量里有个别离群值，scale 会被拉大、大部分数值的精度被压缩（FP8 只有 3 位尾数，比 INT8 更敏感）。**per-block scaling**：把张量切成小块（如 $128 \times 128$ 的块，或按 token/通道），每块各自一个 scale，每块的数值分布更均匀，精度明显更好。DeepSeek-V3 的 FP8 训练就用了 **$128 \times 128$ 块缩放**（激活按 token 维 1×128、权重按 128×128），并且把 scale 用高精度存（E8M0/FP32）以减少 scale 自身的误差。代价是 scale 的存储、计算和反量化开销略增，kernel 实现更复杂。

<sub>![追问](assets/badges/follow.svg)</sub> **FP8 训练为什么难？**  
**答：** ① **精度敏感算子**：softmax、LayerNorm、loss、以及矩阵乘的累加器必须保持 FP32/高精度，否则会溢出或下溢（FP8 的指数范围很窄，累加很容易溢出）；② **激活的离群值和梯度下溢**：需要精细的 scaling（per-block、延迟缩放）来避免数值被截断；③ **硬件要求**：需要 FP8 tensor core（Hopper 的 H100 起，A100 不支持 FP8）；④ **数值稳定性**：训练是动态的，数值分布随训练变化，scale 要跟着更新，否则精度漂移。DeepSeek-V3 的经验总结起来就是「**细粒度缩放（per-block）+ 高精度累加 + 敏感算子保高精度 + 延迟缩放**」，在这个前提下 FP8 训练可以做到和 BF16 基本持平的效果，同时算力和显存都省一半。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **FP8 推理和 FP8 训练是一回事吗？**  
**答：** 不是。**FP8 推理**只量化权重和激活（不需要梯度），精度要求相对宽松，通常 per-tensor 或 per-channel 就够，是现在 H100 上高吞吐推理的默认选择（vLLM、TRT-LLM 都支持）；**FP8 训练**还要量化梯度、要处理反向的数值稳定性、要维护主权重和优化器状态的高精度，难度大得多。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q56"></a>

### Q56. 【高频】INT4 与 FP4 量化的难点与缓解手段？

**答：** 4 位意味着只有 16 个可取值（INT4 是 -8 到 7 的整数，FP4 是 16 个浮点编码），信息被压得非常狠，难点集中在四方面：① **表示能力不足**：权重/激活的分布是长尾的，4 位只能覆盖一小段区间，尾部数值要么被截断（clamp）要么步长很粗，误差大；② **误差累积**：一层层的量化误差在深层网络、长序列里会累积放大；③ **outlier 让 per-tensor 完全不可行**：必须做 per-group（INT4 常见 group size 128 或 64）甚至更细的块缩放；④ **kernel 支持少、反量化开销大**：4 位权重在显存里是打包存的（8 个 4-bit 塞进 1 个 32 位字），反量化要拆包、乘 scale，计算量不小。
缓解手段：① **分组缩放**：group size 32/64/128，每组独立 scale（和零点），让量化范围贴合局部数值；② **非对称量化 / 加零点**：适合分布偏斜、不是以 0 为中心的数据；③ **混合精度**：保留部分敏感层/通道为高精度（如第一层、最后一层、embedding、lm_head 用 BF16/FP8），其余用 4-bit；④ **W4A8**：权重 4 位、激活 8 位，算力仍用 8 位 tensor core，比 W4A16 更快；⑤ **误差补偿方法**：GPTQ、AWQ 这类量化算法本身就是在缓解 4 位的误差；⑥ **QAT 微调**：量化后用小规模微调把掉点拉回来；⑦ 在 FP4 上：**NVFP4**（NVIDIA Blackwell 提出）用 E2M1 编码 + 每 16 个元素一个 FP8（E4M3）scale + 每张量一个 FP32 全局 scale，两级缩放让精度比纯 per-tensor 好很多；**MXFP4**（OCP 微缩放标准）用 E2M1 + 每 32 个元素一个 E8M0（2 的幂）共享指数 scale，硬件实现简单、生态通用。两者都比 INT4 更贴合小数值的分布、也更容易做硬件加速。

<sub>![追问](assets/badges/follow.svg)</sub> **FP4 能用于训练吗？**  
**答：** 目前主要用在**推理**（权重与激活）和前沿训练探索。训练对梯度精度非常敏感：梯度分布跨度大、小的梯度很容易被 FP4 的粗尾数吞掉，通常需要 **FP8/FP16 混合**（前向用 FP4 做矩阵乘、反向用 FP8/FP16）、**随机舍入（stochastic rounding）**把舍入误差无偏化、更高的 block scale 精度、以及保留主权重和优化器状态为 FP32。2026–2027 年工程上主流仍是「FP8 训练常态化 + Blackwell NVFP4/MXFP4 推理普及，全 FP4 训练仍在混合精度过渡与前沿落地阶段」。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **INT4 和 FP4 哪个精度更好？**  
**答：** 不能一概而论。FP4 有指数位，能表示不同量级的数（动态范围更均匀），对「数值跨度大」的权重分布更友好；INT4 的取值是等距的，在数值集中的分布上更细。加上 per-group scaling 后两者差距缩小；实际对比要在具体模型和任务上测。Blackwell 之后硬件对 FP4（NVFP4/MXFP4）的矩阵乘支持更好，生态也在往 FP4 推（低精度训练侧的 MXFP8/NVFP4 细节见 Q59）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q57"></a>

### Q57. 【高频】量化模型为什么有时比 BF16 更慢？

**答：** 量化的理论收益是「更少字节、更少算力」，但实际速度取决于 kernel 实现和瓶颈在哪，常见变慢的原因有六类：
① **没有对应的 kernel / 走了慢路径**：权重虽然是 INT4 存的，但引擎没有针对这个形状的 4-bit kernel，只能「先反量化成 FP16 再做普通 GEMM」，多了一次反量化、还丢掉了带宽优势；或者 batch/shape 不匹配触发了 fallback 到通用实现。
② **decode 小 batch 时反量化开销占比高**：小 batch 时单步计算量很小，反量化（拆包、乘 scale、转精度）的指令开销和 kernel launch 开销占了大头，省下来的带宽抵不过这些开销。
③ **group size 太小**：scale 数量变多，每读 128 个权重就要多读一个 scale、多做一次乘法，访存和计算都增加；极端情况（group 32）收益被吃掉不少。
④ **权重打包格式与硬件 tile 不匹配**：tensor core 的 MMA 有固定布局（如 128 位向量加载、K 维对齐 16），如果打包格式没对齐，要用额外指令重排，tensor core 利用率下降。
⑤ **部分层保留高精度**：embedding、lm_head、第一层、最后一层、LayerNorm 等常保留 FP16，它们的耗时没变，整体收益被摊薄；而且 lm_head 的 logits 计算在大词表下本身很耗时。
⑥ **质量下降导致输出变长**：量化后模型可能变得啰嗦、重复（尤其低比特），**端到端生成的 token 数变多**，总时间反而更长——这是容易被忽略的一点。

<sub>![追问](assets/badges/follow.svg)</sub> **怎么判断该不该上量化？**  
**答：** 先看瓶颈：**decode 带宽受限、显存不够**时量化收益大（W4A16 省带宽、FP8/INT4 KV 省显存）；**prefill 算力受限**时 W4A16 基本没收益（要省算力得用 W8A8/FP8）。再测 kernel：固定 batch 和输入输出长度，对比 BF16 与量化版本的 TPOT、吞吐、显存占用，用 nsys 确认是不是走了专用 kernel；最后做精度回归（任务指标，不只看困惑度）和端到端对比（包含输出长度变化）。如果量化后速度没变甚至更慢，就要查上面六条。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **量化后精度掉了怎么救？**  
**答：** ① 换更好的量化算法（AWQ/GPTQ 调 group size、加校准数据多样性）；② 提高敏感层精度（混合精度：第一层、最后一层、attention 的某些投影保持 FP8/FP16）；③ 用 FP8 代替 INT4（精度好很多、加速也不差）；④ QAT 或「PTQ + 小规模微调」把掉点拉回；⑤ 任务层面：对精度敏感的任务（数学、代码）单独评估，必要时对这类流量路由到高精度模型。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q58"></a>

### Q58. 【加分】量化 kernel 为什么对 group size、打包格式这么敏感？Marlin、CUTLASS、Triton 怎么选？

**答：** 先说为什么敏感。4-bit 权重在显存里是**打包存储**的：一个 32 位字里塞 8 个 INT4（或 16 个 4-bit 需要两个 32 位字），因为硬件没有 4-bit 的加载指令，只能按 32/64/128 位批量读。Tensor Core 的 MMA 指令又有严格的**布局要求**：比如要求 K 维对齐到 16、操作数按特定交错顺序排布、从 shared memory 读时要做 swizzle 避免 bank conflict、要能一次加载 128 位。如果权重的打包顺序和 MMA 期望的布局不一致，kernel 就得在寄存器/shared memory 里做重排，多出来的指令直接吃掉量化的收益——这就是「打包格式敏感」。
**group size 敏感**的原因：每个 group 有自己的 scale（可能还有零点），kernel 每处理 group size 个元素就要取一次 scale、做一次乘法（有时还要加零点）。group size 太小（如 32）：scale 数量翻倍、scale 的读取和反量化指令占比高，shared memory 还要放更多 scale，吞吐下降；group size 太大（如 256）：精度变差。128 是常见折中，64 精度更好但更慢。此外 group size 必须和 kernel 的 tile 对齐（比如 128 的 group 刚好对上 K 维 tile），否则边界处理会让 kernel 变复杂。
三个工具的定位：**Marlin** 是业界开源（Neural Magic 推出、vLLM 集成）的高性能 4-bit 权重 kernel（FP16 激活 × INT4 权重），把反量化融合进 MMA 的流水线里、用异步拷贝和双缓冲隐藏延迟，大 batch 下利用率很高，被 vLLM 等广泛使用（还有 Marlin-MXFP4、Machete 等衍生）；**CUTLASS** 是 NVIDIA 的模板库，提供 FP8/INT4/FP4 的通用 GEMM 模板、grouped GEMM、epilogue 融合等，性能接近手写 kernel，适合需要定制（比如混合精度、特殊 epilogue）的团队；**Triton** 用 Python 写 kernel、自动调优，开发快、易改，但极致性能通常比 CUTLASS/Marlin 差 10%–30%，适合快速验证、自定义算子、非标准 shape。

<sub>![追问](assets/badges/follow.svg)</sub> **group size 128 和 64 怎么选？**  
**答：** 64 精度更好（每组的数值范围更集中），但 scale 数量翻倍、kernel 更慢、显存里 scale 占用也翻倍；128 是精度与速度的常见折中，也是 AWQ/GPTQ 的默认；低于 32 基本不划算（开销大于收益）。选择时看模型权重的分布：有强离群通道的模型可能需要 64 甚至按通道（per-channel），分布均匀的用 128 足够。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么量化 kernel 要用异步拷贝和双缓冲？**  
**答：** 因为 4-bit 计算本身很快，瓶颈又回到「读权重和 scale」。Hopper/Ampere 有 cp.async / TMA 这类异步拷贝指令，可以在算当前 tile 的同时把下一个 tile 从 HBM 搬到 shared memory（双缓冲），让搬运和计算重叠。如果同步搬运，每算一块都要等一次 HBM 延迟，GPU 利用率上不去。这也是 Marlin/CUTLASS 这类手写 kernel 比「反量化 + 普通 GEMM」快的原因之一。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q59"></a>

### Q59. 【进阶】低精度训练怎么从 FP8 走到 FP4？MXFP8 / NVFP4 与 Blackwell 的低精度训练栈是什么？

**答：** 先把「低精度训练」的目标说清楚：训练一步的算力和显存主要花在矩阵乘和激活上，如果把前向/反向的矩阵乘从 BF16（2 字节）压到 FP8（1 字节）甚至 FP4（0.5 字节），tensor core 吞吐能翻倍甚至再翻倍，权重、激活、梯度占的显存也跟着降，**同样卡数能训更大的模型或更大的 batch**。难点在于：训练比推理多了**反向梯度**和**参数更新**，数值分布动态变化，精度不够就会不收敛或掉点。

**FP8 训练（当前主流）**：两种格式分工——前向的权重和激活用 **E4M3**（4 位指数、3 位尾数，精度优先），反向的梯度用 **E5M2**（5 位指数、2 位尾数，范围优先），累加、LayerNorm、softmax、loss 等敏感算子保持 FP32，主权重和优化器状态保持 FP32/BF16。缩放粒度从 per-tensor 走到 **per-block**（DeepSeek-V3 用 $128 \times 128$ 块缩放 + 高精度累加，见 Q64/Q55），再用延迟缩放省去每步统计的开销。这一套已经在大规模训练上验证可行。

**再往下走到 FP4**：FP4 的常用编码是 **E2M1**（1 符号 + 2 指数 + 1 尾数），正数只能表示 0、0.5、1、1.5、2、3、4、6 这 8 个档位，动态范围和精度都比 FP8 小得多，**单靠 per-tensor 缩放完全不可行**，必须靠「微缩放（microscaling）」：把张量切成很小的块（16 或 32 个元素），每块共享一个高精度 scale，块内元素用 FP4 表示。两个主流标准：① **MXFP8 / MXFP4（OCP Microscaling 标准）**：每 **32** 个元素一块，共享一个 **E8M0** 的 scale（2 的幂次，硬件实现简单、只存指数），配合 FP8/FP4 数据格式，生态通用、被多家硬件支持；② **NVFP4（NVIDIA Blackwell）**：每 **16** 个元素一块，每块一个 **FP8（E4M3）** 的 scale，再加一个 per-tensor 的 FP32 全局 scale——块更小、scale 精度更高，量化误差比 MXFP4 更小，是 Blackwell 上 FP4 tensor core 的原生路径。

为什么块要小、scale 要更精？因为 E2M1 只有 8 个正数档位，一个 outlier 就会把整块的 scale 拉大、其余元素全被压成 0 或 0.5；块越小，块内数值越均匀，scale 越贴合。再配合 **Hadamard 变换 / 随机旋转**（把 outlier 摊平）、**随机舍入**（让舍入误差无偏）、**敏感层保留 BF16/FP8**，才能把 4-bit 的误差控制在可训练范围。

训练栈的现状与工程判断：① **推理先行**：FP4 权重/激活推理在 Blackwell 上已经有原生 kernel（CUTLASS、TensorRT-LLM、vLLM 等陆续支持 NVFP4/MXFP4），decode 是带宽受限，权重从 FP8 再砍一半直接省带宽；② **训练在过渡期**：常见的混合方案是「前向矩阵乘 FP4/FP8 + 反向梯度 FP8/BF16 + 主权重/优化器 FP32」，全 FP4 训练还在研究和早期落地；③ **不是所有层都能压**：embedding、lm_head、第一层/最后一层、LayerNorm、softmax、attention 里的累加必须高精度，实际是「大部分 GEMM 低精度 + 少量敏感算子高精度」；④ **评估要看 loss 曲线和下游指标**，不能只看单步误差；⑤ 硬件绑定强：NVFP4 依赖 Blackwell 的 tensor core 与 kernel 生态，换到 Hopper（只有 FP8）就得回退。

<sub>![追问](assets/badges/follow.svg)</sub> **MXFP8 和普通的 per-tensor FP8 比，好在哪？**  
**答：** per-tensor FP8 是整个张量共用一个 scale，只要有一个离群值，scale 就被拉大，其余数值的精度被牺牲；MXFP8 把张量切成 32 元素一块、每块一个 E8M0 scale（2 的幂），块内数值分布更均匀，scale 更贴合局部范围，而且 E8M0 只存指数、计算 scale 只要移位，硬件开销很小。代价是 scale 的存储和读取变多（每 32 个元素多 1 字节，约 3% 的额外开销）、kernel 要做块级反量化。对 FP4 来说，块级缩放不是可选项而是必需品。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么说 4-bit 训练比 4-bit 推理难得多？**  
**答：** 推理只需要权重和激活的前向精度，量化误差不累积、还可以用校准数据离线调好 scale；训练要同时处理三件事：① **梯度**的数值跨度比激活大得多，小梯度用 FP4 会被直接舍入成 0，必须让梯度保持 FP8/BF16 或做更细的缩放；② **误差累积**：每一步的量化误差会通过参数更新传到下一步，几千步后可能发散，需要随机舍入、更高的主权重精度（FP32 master weights）、以及 loss 监控；③ **动态范围**：激活和梯度的分布随训练进行不断变化，scale 要在线更新（延迟缩放/在线统计），而推理的 scale 可以离线定死。所以现在的工程实践是「前向/权重先压到 FP4，反向和优化器保持高精度」，而不是一步到位全 FP4。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="s7"></a>

## 七、MoE、稀疏与长上下文（Q60–Q71）

<a id="q60"></a>

### Q60. 【必考】MoE 的基本结构？总参数量与激活参数量的关系？

**答：** 先看稠密 Transformer 的一个 FFN（前馈层）：每个 token 都要经过**同一套**权重（比如一个 8192→28672→8192 的 MLP），所以参数量全部都会被用到。**MoE（Mixture of Experts，混合专家）** 把这个 FFN 换成「**很多个小专家 + 一个路由器（router）**」：每个专家本身也是一个小 FFN（通常比原来的 FFN 窄，比如 8 倍窄），router 对每个 token 算一个打分（对每个专家的亲和度），只挑 **top-k** 个专家来处理这个 token，最后把它们的输出按路由权重加权求和；通常还加一个**共享专家（shared expert）**，所有 token 都过它，负责存通用知识。
举个具体例子（DeepSeek-V3）：61 层、每层 1 个共享专家 + 256 个路由专家，top-8，隐藏维 7168、每个专家很窄；总参数 **671B**，但每个 token 只激活 top-8 个专家 + 共享专家 + 注意力，所以激活参数约 **37B**。关系可以写成：**激活参数 ≈ 注意力参数 + 共享专家 + top-k × 单个专家参数**；**总参数 ≈ 注意力参数 + 全部专家参数之和**。这就得到 MoE 的本质：**推理时显存要按总参数装（所有专家都得放得下），但算力只按激活参数算**——「省算力不省显存」。和稠密模型对比：同样 37B 激活算力，MoE 用 671B 参数存了更多知识，效果好得多；代价是显存占用大、训练/推理要处理专家间通信（all-to-all）、负载均衡难做。

<p align="center"><img src="assets/diagrams/q55-moe.svg" alt="图：MoE 的路由、专家并行与 all-to-all" width="720"></p>

<sub>![追问](assets/badges/follow.svg)</sub> **MoE 为什么比同等激活量的稠密模型强？**  
**答：** 因为参数量就是「容量」：更多参数能记住更多事实、模式、语言知识，而路由让每个 token 只取用其中一小部分，算力不变。可以类比「一个 37B 的全科医生」和「一个 671B 的医院、每次只挂 8 个专科医生」——后者知识总量大得多，而每次看病的成本差不多。代价是：显存要装下整个医院、训练时专家容易负载不均、推理时 token 要跨卡发给不同专家（见 Q62）。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **细粒度专家（专家多、每个小）有什么好处？**  
**答：** 同样总参数和激活参数下，把专家切得更细（数量更多、每个更窄）能让路由组合更灵活：top-k 选出的组合数从 $C(n, k)$ 变大很多，模型的「专业化」更细、效果更好；同时每个专家小，负载更平滑、热点专家不那么极端，all-to-all 的每份消息也更小。DeepSeek-V3 的 256 个专家、top-8 就是细粒度路线（相比早期 Mixtral 的 8 专家 top-2）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q61"></a>

### Q61. 【必考】MoE 的负载均衡怎么做？aux loss 与 aux-loss-free 的区别？

**答：** 为什么需要均衡：router 是可学习的，它很容易出现「**富者愈富**」——某个专家一开始稍微受欢迎，就会拿到更多 token、得到更多梯度、变得更强，然后吸引更多 token，最后大部分 token 都涌向少数几个专家。后果是：大部分专家闲置（参数白存）、热点专家所在的 GPU/rank 过载排队、整个 batch 变慢（要等最慢的 rank），训练还可能崩溃（塌缩到只用 1 个专家）。
两类做法：
① **aux loss（辅助损失，Switch Transformer 提出）**：在训练目标里加一项惩罚不均衡的损失。典型形式是用「每个专家的路由概率之和」和「实际分到该专家的 token 比例」算一个均衡度，理想情况两者相等（均匀）；偏离越多惩罚越大，系数 $\alpha$ 控制它和主 loss 的权衡。问题：这个辅助损失和语言建模目标是冲突的， $\alpha$ 太大会影响模型效果（专家被强行拉平，专业化变差），太小又起不到均衡作用，需要精细调参。
② **aux-loss-free（DeepSeek-V3 提出）**：不加辅助损失，而是给每个专家维护一个**偏置（bias） $b_i$**，只加在「选 top-k」的打分上（即用 $s_i + b_i$ 来排序选专家），**但最终加权求和用的权重仍用原始打分 $s_i$**（不受 bias 影响）。训练中每个 step 统计各专家分到的 token 数：过载的专家把 bias 调小一点，空闲的调大一点，像自动调平的天平。这样负载被拉平，同时完全不干扰主目标（不加额外 loss），模型效果更好。DeepSeek-V3 用这种方法把负载不均衡控制在很小范围。
除此之外还有：**容量因子（capacity factor）与 token dropping**（每个专家最多收多少 token，超了就丢或改道）、**负载感知路由**（推理时把热点专家复制、见 Q70）、更细粒度专家等。

<sub>![追问](assets/badges/follow.svg)</sub> **除了 loss，还有哪些均衡手段？**  
**答：** ① 容量因子：给每个专家设 token 上限（如平均值的 1.25 倍），超出的 token 被丢弃（残差连接直接跳过 FFN）或重路由，保证每个 rank 的计算量有上界，但丢 token 会损失信息；② 专家并行时的负载感知路由（把 token 优先发给空闲 rank）；③ 推理侧的 **EPLB 动态重排 + 冗余专家**（Q70），把热点专家复制到多个 rank；④ 更细粒度的专家（专家多、每个小，负载天然更平滑）；⑤ 训练时的专家丢弃/噪声路由等正则。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么 aux-loss-free 的 bias 只影响选择、不影响权重？**  
**答：** 因为均衡是「调度层面」的需求，不应该改变模型学到的「该给哪个专家多大权重」的语义。如果 bias 也进入加权求和，相当于人为扭曲了输出；只在 top-k 选择时加 bias，相当于「为了负载均衡，把一些 token 临时分给空闲专家」，但真正计算输出时仍按模型的原始亲和度加权，这样既均衡又不伤效果。而且 bias 是动态调整的（负载高就降、低就升），类似一个反馈控制回路。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q62"></a>

### Q62. 【高频】MoE 的 all-to-all 通信量怎么算？如何优化？

**答：** 先理解为什么 MoE 需要 all-to-all。专家并行（EP）把不同专家放到不同 GPU 上：GPU 0 上有专家 1–8，GPU 1 上有专家 9–16……一个 token 被路由到专家 5（在 GPU 0）和专家 12（在 GPU 1），那么 GPU 1 上算出来的这个 token 的隐藏状态就要发给 GPU 0。所以每个 MoE 层要做两次 all-to-all：**dispatch（分发）**把每个 token 发给它被选中的专家所在的卡；专家算完 FFN 后，**combine（聚合）**把结果发回原来的卡并按路由权重求和。
通信量怎么算：设一个 batch 有 $T$ 个 token、top-k 为 $k$、隐藏维 $h$、精度字节数 $b$、EP 组大小 $EP$。每个 token 要发给 $k$ 个专家，所以**总共**要发送 $T \cdot k$ 份 token 数据，平均到每张卡是 $\dfrac{T \cdot k}{EP}$ 份，每份 $h \cdot b$ 字节；一层 dispatch 的每卡发送量约 $\dfrac{T \cdot k}{EP} \cdot h \cdot b$，加上 combine 再乘 2，再乘层数。举例： $T = 4096$、 $k = 8$、 $h = 7168$、BF16（2 字节）、 $EP = 64$，一层 dispatch 每卡约 $4096 \times 8 / 64 \times 7168 \times 2\ \text{B} \approx 7.3\ \text{MB}$，dispatch + combine 约 14.7MB/层，61 层约 900MB——注意这是「每卡发送量」，还要看时间：64 卡之间两两通信，总流量是它的 64 倍。
优化：① **EP 尽量放机内**：NVLink 带宽远高于跨机 IB（见 Q74），机内 EP 8 卡最好，跨机部分用分层；② **低延迟/高吞吐两套 kernel**：DeepEP 提供高吞吐 kernel（训练、prefill）和低延迟 kernel（decode，消息小、同步少）；③ **FP8 发送**：DeepEP 支持把 dispatch 的数据量化成 FP8，通信量减半；④ **与计算重叠**：把 all-to-all 拆成多块，和 GEMM 在不同 stream 上并行（DeepEP 的 hook 机制、DualPipe）；⑤ **减少 token 数**：增大 micro-batch 效率、避免重复路由、用更大的 batch 摊薄延迟；⑥ 限制 top-k、合并小专家。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 MoE 推理比训练更怕 all-to-all？**  
**答：** 训练和 prefill 时一个 batch 有几千上万个 token，all-to-all 的消息大、带宽能打满，通信时间可以被计算掩盖；而 decode 每步每个请求只产生 1 个 token，batch 即使有几十个请求，总 token 数也很少，每个专家可能只分到几个 token，消息又小又碎，**延迟和同步开销占比极高**，而计算时间又很短，通信直接暴露在关键路径上。所以推理侧要用低延迟 kernel、把 EP 限制在机内 NVLink 域、并采用「attention 用 DP（每卡独立处理请求）、expert 用 EP」的分离式并行。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么说 MoE 的 all-to-all 是「稀疏」的？**  
**答：** 因为每个 token 只发给 top-k 个专家，而不是发给所有专家。如果所有 token 都发给所有专家，通信量是 $T \cdot EP$ 份；现在只有 $T \cdot k$ 份（ $k \ll EP$），所以每个 rank 收到的 token 数平均是 $T \cdot k / EP$，这就是「稀疏」的含义——它也让通信量随 EP 增大而下降（每卡发送量 $\propto 1/EP$），但延迟随跨机跳数上升。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q63"></a>

### Q63. 【必考】DeepSeek-V3 的 MLA 是什么？为什么能压缩 KV Cache？

**答：** MLA（Multi-head Latent Attention）是 DeepSeek-V2 提出、V3 沿用的注意力结构，核心是**把 K、V 联合压缩成一个低维 latent 向量**。普通 MHA 每层要为每个 token 存 128 个头的 K 和 V（每头 128 维，共 32768 个数）；GQA 8 组能压到 2048 个数；MLA 更进一步：用一个下投影矩阵把 K、V 联合压成一个 $d_c = 512$ 维的 **latent 向量 $c_{\text{KV}}$**，再加一个解耦的 **RoPE 键 $k_{\text{pe}}$**（64 维）专门存位置信息（因为 RoPE 的旋转不可交换，不能和低秩压缩合并）。所以每 token 每层只存 $512 + 64 = 576$ 个数。
为什么推理时不用还原 K、V：利用矩阵乘的结合律做「**权重吸收**」。分数的计算 $q \cdot k$ 中， $k = c_{\text{KV}} W_{\text{UK}}$（上投影），所以 $q \cdot k = (q W_{\text{UK}}^T) \cdot c_{\text{KV}}$——把 $W_{\text{UK}}$ 吸收进 Q 的投影里，直接用 $c_{\text{KV}}$ 做点积；V 的加权求和同理，先对 latent 加权、最后再乘一次 $W_{\text{UV}}$。这样显存里只存 576 个数，计算时也不需要把 K、V 展开成大矩阵，KV Cache 相比 MHA 降到约 $1/57$（ $576 / 32768$）、相比 GQA 8 组降到约 $1/3.6$（ $576 / 2048$），而效果接近甚至超过 MHA。

<p align="center"><img src="assets/diagrams/q58-mla.svg" alt="图：MLA 的低秩 KV 压缩与权重吸收" width="720"></p>

<sub>![追问](assets/badges/follow.svg)</sub> **MLA 的代价是什么？**  
**答：** ① **计算更复杂**：decode 时要么做「吸收后的额外矩阵乘」（把 $q$ 乘上 $W_{\text{UK}}$），要么把 latent 展开，计算量比 GQA 多；② **kernel 不适配**：头维 576 不是 2 的幂，标准 PagedAttention/FlashAttention 的 tile 对不上，需要 FlashMLA 这种专门 kernel（见 Q34）；③ **并行麻烦**：TP 时 latent 要么复制（每张卡都存全量 latent，省显存的意义打折扣），要么按维度切（要额外通信），所以 DeepSeek 推理里 attention 常用 DP（每卡独立处理请求、不切 latent），只对 expert 做 EP；④ 训练时要学额外的投影矩阵，实现比 GQA 复杂。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **MLA 和 GQA 怎么选？**  
**答：** 看权重规模和上下文长度：GQA 实现简单、kernel 生态成熟（vLLM/SGLang/TRT-LLM 都原生支持）、TP 切分自然，适合大多数场景；MLA 在超长上下文、大并发、显存极度紧张时优势巨大（KV 小 3.6 倍以上，还能减少 decode 读 KV 的带宽），但需要配套 kernel 和更复杂的并行设计。DeepSeek-V3/R1 选择 MLA 是因为它要支撑 128K 上下文和低成本大并发推理。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q64"></a>

### Q64. 【高频】DeepSeek-V3 的 FP8 训练是怎么做的？

**答：** 背景：FP8 的算力是 BF16 的 2 倍（H800 上 FP8 约 1979 TFLOPS vs BF16 约 990 TFLOPS），显存和带宽也省一半，所以 FP8 训练能大幅降低训练成本。但 FP8 只有 3 位（E4M3）或 2 位（E5M2）尾数，数值范围窄、精度低，直接训练很容易溢出或掉点。DeepSeek-V3 的做法可以概括为「**细粒度缩放 + 高精度累加 + 敏感算子保高精度 + 延迟缩放**」：
① **主体 GEMM 用 FP8（E4M3）**：权重和激活都量化到 FP8，但**不用 per-tensor scaling，而是 per-block scaling**——激活按 $1 \times 128$ 的块（每 128 个连续元素一个 scale），权重按 $128 \times 128$ 的块（每块一个 scale），每块独立 scale 让局部数值范围更贴合、误差更小；② **累加用 FP32**：FP8 tensor core 乘完后在 FP32 累加器里累加（Hopper 硬件支持），避免累加溢出和精度损失；③ **保留高精度算子**：embedding、输出头（lm_head）、MoE 的 router/gating、LayerNorm、softmax、以及部分 attention 计算（如 QK^T 的某些部分）保持 BF16/FP32，因为这些地方对精度极其敏感；④ **缩放因子的计算**：按块在线取该块的最大绝对值算 scale（每块独立，不需要全局同步）；也有框架用「延迟缩放」（拿上一步统计量估当前 scale）来省每步归约的开销；⑤ **梯度通信用 BF16**（不用 FP8），保证训练稳定。
效果：DeepSeek-V3 在 14.8T token 上做 FP8 训练，几乎没有精度损失，训练成本大幅下降（论文里总训练成本约 557.6 万美元、2048 张 H800 约 2 个月），是「FP8 大规模训练」的标志性工作。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么用 per-block 而不是 per-tensor？**  
**答：** 激活里常有 outlier（某些通道或某些 token 的激活特别大），per-tensor 一个 scale 会被这些极端值拉大，导致其余正常数值的量化步长变粗、精度崩掉。per-block（如 $128 \times 128$）让每个块有自己的 scale，块内的数值分布更集中、量化更精细，误差显著更小；代价是 scale 的存储、计算和反量化开销略增，kernel 也更复杂。对 FP8 这种只有 3 位尾数的格式，per-block 几乎是必需。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **FP8 训练的 loss 会不稳吗？怎么监控？**  
**答：** 会有风险，主要来自溢出（激活/梯度超过 FP8 范围变成 inf/NaN）和下溢（很小的值被量化为 0）。监控手段：① 统计每层、每个块的 scale 分布和溢出比例（有多少元素被 clamp），异常放大说明数值发散；② 监控 loss 和梯度范数，出现 NaN 立即回滚；③ 对敏感层（attention、router、embedding）保留高精度；④ 用延迟缩放时注意历史窗口长度，太短会被噪声带偏。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q65"></a>

### Q65. 【高频】DeepEP 是什么？解决什么问题？

**答：** DeepEP 是 DeepSeek 开源的 MoE 专家并行通信库（2025 年 2 月开源），专门做 MoE 里的 **dispatch / combine all-to-all**。它解决的是「MoE 训练和推理里 all-to-all 延迟高、带宽利用率低、难以和计算重叠」的问题，提供了两套 kernel：
① **普通 kernel（高吞吐）**：面向训练和 prefill——token 多、消息大，目标是打满带宽。走 NVLink（机内）+ RDMA（跨机），支持按专家分组、支持把发送数据量化成 FP8 以减半流量，内部用 NVLink 的 P2P 传输和 IB 的 RDMA 传输，并做了分组缓冲与流水线。
② **低延迟 kernel**：面向 decode——token 少、消息小，瓶颈是延迟而不是带宽。专门优化了小消息的路径、减少 kernel 步数和同步等待，用 hook 机制（在计算前后插入通信、让通信与 GEMM 重叠）。
另外它还提供 **计算-通信重叠** 的支持：通过 hook 把 all-to-all 拆成多段，与专家 GEMM 在不同 stream 上并行执行；以及一些工具（如用于测试/调度的 SM 数控制，把一部分 GPU SM 让给通信 kernel 以免通信占用全部算力）。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 MoE 通信库要分「高吞吐」和「低延迟」两套 kernel？**  
**答：** 因为训练/prefill 和 decode 的通信特征完全相反：训练与 prefill 的 token 多（几千到几万），每次 all-to-all 是大消息、带宽受限，目标是「单位时间搬得最多」，可以用大 buffer、少同步、多流水线；decode 的 token 少（几十到几百），每次消息很小、延迟和同步开销占主导，目标是「尽快完成一次往返、少几个 kernel launch、少等几次同步」，要用专门的低延迟路径（甚至把 kernel 常驻、减少 CPU 参与）。两套实现的最优设计互相冲突，所以分开做。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **DeepEP 和 NCCL 是什么关系？**  
**答：** NCCL 是通用的集合通信库（all-reduce、all-gather、all-to-all 等），面向稠密通信模式；DeepEP 是针对 MoE 稀疏、动态路由的 all-to-all 专门优化，可以理解成「在 NCCL/NVLink/RDMA 之上针对 MoE 场景的专用实现」。它并不完全替代 NCCL，训练里的 DP/TP 梯度同步仍用 NCCL，MoE 的 dispatch/combine 用 DeepEP。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q66"></a>

### Q66. 【高频】稀疏注意力 DSA 与 NSA 是什么？为什么成为热点？

**答：** 先说为什么需要：长上下文下全注意力（full attention）的计算是 $O(s^2)$、KV 读取是 $O(s)$，128K 甚至 1M 上下文时算力和显存都不可承受。但注意力权重其实是高度稀疏的：大部分历史 token 对当前 token 没用，真正重要的只有一小部分。**稀疏注意力**就是想「只算重要的那部分」，把复杂度降到近似线性。
① **NSA（Native Sparse Attention，DeepSeek 2025 年 2 月）**：从训练起就设计成稀疏的（native = 原生，不是训练完再剪枝），用三条并行的分支：① **压缩分支**：把历史 token 按块压缩成粗粒度表示（类似块级摘要），快速扫一遍全局；② **选择分支**：按块选择 top-k 个最重要的块，只在这些块上做细粒度 token 级注意力；③ **滑动窗口分支**：保留最近的窗口，保证局部信息。三条分支的输出用可学习的门控（gate）加权融合。它专门为硬件设计：块状访问、可并行、不产生不规则访存，所以在 GPU 上真能跑快，而不只是理论 FLOPs 少。
② **DSA（DeepSeek Sparse Attention，V3.2 引入）**：用一个轻量的「**闪电索引器（lightning indexer）**」给每个 query 对历史 token 打分，选出 top-k（如 2048 个）个历史 token，然后**只在这 k 个 token 上算注意力**（而不是块）。训练时先按稠密注意力训练，再通过「**索引器蒸馏（indexer distillation）**」让索引器学会挑出重要 token，最后切到稀疏模式微调。因为每个 query 只看 2048 个 token，长上下文的计算量大幅下降。
为什么成为热点：① 推理成本随上下文长度近似线性化，能支撑 128K–1M 上下文的低成本服务；② 稀疏结构对硬件友好（块状/top-k 固定），工程上可落地；③ 2025–2026 年长上下文与 Agent、长思维链需求爆发，稀疏注意力是核心手段之一。

<sub>![追问](assets/badges/follow.svg)</sub> **稀疏注意力为什么难训练？**  
**答：** 核心难点是「选 top-k」是**离散、不可导**的操作，梯度没法通过「选了哪些 token」传回给索引器/门控。常见做法：① 先稠密训练，再稀疏化（继续训练/微调），让模型适应；② 用蒸馏把稠密注意力的分布教给索引器（DSA 的 indexer distillation）；③ 把选择做成可微的软门控（NSA 的可学习 gate、Gumbel/straight-through）；④ 设计上保证选块稳定、块大小固定，否则 kernel 利用率低、精度波动大。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **稀疏注意力对 KV Cache 有影响吗？**  
**答：** 有，但分两种：如果只是「计算时只看部分 token」（DSA 的 top-k），KV 仍然要存全部（因为不同 query 选的历史不同），省的是计算和读带宽；如果是「永久丢弃不重要 token 的 KV」（驱逐类、压缩类），则同时省显存，但会损失信息、需要小心（attention sink 等，见 Q39）。所以长上下文的显存问题还要靠 MLA/GQA、KV 量化、offload 一起解决。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q67"></a>

### Q67. 【进阶】线性注意力、SSM、Mamba 与混合架构对推理 infra 的影响？

**答：** 先看标准 attention 的痛点：每个新 token 都要和所有历史 token 算注意力，还要存所有历史 token 的 KV Cache，复杂度 $O(s^2)$ 计算、 $O(s)$ 显存，长上下文很贵。**线性注意力 / SSM（状态空间模型）** 换了一个思路：维护一个**固定大小的状态**（线性注意力里是一个矩阵 $S_t = \sum_i \phi(k_i) v_i^T$，Mamba-2 的 SSM 里是一个固定维度的隐状态），每来一个新 token 只做一次**状态更新**（ $S_t = A_t S_{t-1} + B_t x_t$ 之类的线性递推）和一次查询，复杂度对序列长度是**线性**（prefill 甚至可以用 chunked parallel scan 并行化），而且 **decode 时不需要 KV Cache**——每层只存一个固定大小的状态（比如 128×128 的矩阵），不随上下文增长。
代表工作：线性注意力（Gated DeltaNet 等，带门控的 delta 规则更新）、SSM（Mamba / Mamba-2，用结构化矩阵和并行扫描）、以及**混合架构**（如 Qwen3-Next 用 3:1 的 Gated DeltaNet 与标准 Attention 交替、Kimi Linear 等），因为纯线性/SSM 在精确检索、长距离回忆上不如全注意力，混合架构保留少量全注意力层来补短板。
对推理 infra 的影响：① **显存**：长上下文下 KV Cache 大幅下降（线性层只有常数状态），能撑更长的上下文和更大并发；② **没有可共享的 KV**：状态是对整段历史递归算出来的，不能像 KV 那样按块共享给不同请求，前缀缓存只能对全注意力层做，线性层要按请求独立维护状态，且状态更新必须严格按顺序（不能像 prefill 那样任意切分后合并，除非用可结合的 scan）；③ **kernel 是新的**：chunked scan、状态更新、门控融合都需要专门 kernel（Flash Linear Attention、Mamba 的 CUDA kernel），生态不如 attention 成熟；④ **调度更复杂**：混合架构里一个请求同时有 KV 块（attention 层）和状态（线性层），抢占/恢复时要分别保存恢复。

<sub>![追问](assets/badges/follow.svg)</sub> **混合架构的缓存怎么管？**  
**答：** 按层类型分别管理：attention 层照常走 PagedAttention（存 KV 块、可前缀共享、可量化/offload），线性/SSM 层为每个序列保存一份固定大小的状态（随序列独立、不可跨请求共享），调度器要同时分配两类资源；prefill 时线性层用 chunked scan 并行算、attention 层走 FlashAttention；decode 时线性层每步更新状态、attention 层读 KV。抢占时 attention 的 KV 可丢弃重算，线性层的状态也可重算（要重放历史）但更贵，所以通常要保留。整体上长上下文显存显著下降，但状态更新的正确性（多请求并发、抢占恢复、前缀缓存）更麻烦。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **SSM 的 decode 为什么是「常数」复杂度？**  
**答：** 因为 SSM 的递推形式是 $h_t = A h_{t-1} + B x_t$、 $y_t = C h_t$，每一步只依赖上一步的固定大小状态 $h$，不依赖历史所有 token；所以每步计算量是常数，显存也是常数。代价是「状态是压缩过的」，要精确回忆很久以前的某个具体 token 会力不从心——这就是为什么混合架构还要保留全注意力层。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q68"></a>

### Q68. 【高频】长上下文推理的工程优化组合拳是什么？

**答：** 长上下文（32K–1M）的推理瓶颈是双重的：prefill 的 $O(s^2)$ 计算（TTFT 爆炸）和 decode 的 $O(s)$ KV 读取（显存和带宽爆炸）。所以没有单一银弹，要分五层打组合拳：
① **模型层**：用 MLA/GQA 把 KV 压小（Q31）；用稀疏注意力（DSA/NSA）把 $s^2$ 计算降到近似线性（Q66）；用线性注意力/SSM/混合架构把长上下文的状态压成常数（Q67）。
② **缓存层**：前缀缓存（prefix caching）复用重复前缀、省 prefill（Q25）；KV 量化（FP8 减半）；KV offload（GPU→CPU→SSD 分层缓存，Q38）；分层缓存把冷热 KV 分开。
③ **调度层**：chunked prefill 把长 prefill 切块，避免卡住 decode 的 TPOT（Q27）；按长度分桶/隔离，长短请求不互相拖累；长请求优先或单独排队；抢占策略（recompute/swap，Q44）；PD 分离把 prefill 和 decode 拆池（Q51）。
④ **并行层**：单卡放不下长序列时用 CP/序列并行（Q40）；attention DP（每卡独立处理请求）减少 KV 复制；TP 切分。
⑤ **解码层**：投机解码降低每 token 延迟（Q28）；长 CoT 场景的并行采样、树状验证。
核心目标一句话：把 $O(s^2)$ 的计算和 $O(s)$ 的 KV 读取压到 SLO 可接受的范围内，同时用「分层存储 + 量化 + 复用」把显存账算平。

<sub>![追问](assets/badges/follow.svg)</sub> **1M 上下文的单请求要多少显存？**  
**答：** 按 80 层、GQA 8 头 × 128 维、BF16 算：每 token 每层 $2 \times 8 \times 128 \times 2\ \text{B} = 4\ \text{KB}$，80 层是 320KB/token，1M token 就是 $320\ \text{KB} \times 10^6 \approx 320\ \text{GB}$（约 327GB）。单机 8×80GB=640GB 放不下权重+KV，必须 CP 切分（8 卡各约 40GB）或稀疏化、FP8 量化减半（约 160GB），或者用 MLA（每 token 每层 576 个元素，约 90KB/token，1M 约 90GB，配合 FP8 约 45GB）。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **长上下文为什么 decode 也会变慢？**  
**答：** 因为每生成一个 token 都要把历史所有 KV 读一遍（ $O(s)$），上下文从 4K 到 128K，KV 读取量涨 32 倍；当 batch 大时，KV 读取可能超过权重读取成为 decode 的主要带宽消耗，TPOT 明显变差。缓解：KV 量化（读的字节减半）、MLA/GQA（KV 本身小）、稀疏注意力（只读被选中的 KV）、prefix cache（不重复算）、offload（但 PCIe 慢）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q69"></a>

### Q69. 【进阶】MoE 推理在 EP 大组（EP64、EP320）下有哪些系统问题？

**答：** 当模型非常大（DeepSeek-V3 671B，FP8 下约 700GB）时，必须用很多卡做专家并行（EP64 甚至 EP320 跨多机），这时系统问题会集中爆发：
① **all-to-all 跨机、跳数多**：decode 每步的 token 很少，消息小，但要在几十张卡、多台机器之间往返，延迟和同步开销被放大；跨机走 IB/RoCE 带宽也低于 NVLink，通信容易成为关键路径。
② **显存账算不过来**：专家权重按 EP 分摊（每卡只放少量专家，省显存），但 **attention 的 KV 要复制**——如果 attention 用 DP（每卡独立处理请求），每张卡都要存全量 KV，长上下文时 KV 占大头；如果 attention 用 TP 切分，又引入额外通信。
③ **负载不均**：不同请求的路由分布不同，热点专家所在 rank 要处理的 token 多、排队，整个 batch 被最慢的 rank 拖住（木桶效应）。
④ **故障域大**：EP 组有 64 甚至 320 张卡，任何一张挂掉整组都受影响，故障概率和恢复成本都上升。
⑤ **通信与计算重叠难**：小消息难以掩盖延迟，需要 DeepEP 低延迟 kernel、双流、微批、以及把 attention 与 expert 的通信分开。
⑥ **EPLB 重排成本高**：热点专家复制、专家迁移权重时，搬的是几十 GB 的权重，重排期间吞吐受影响。
缓解：机内 NVLink 优先（机内 EP 8 卡 + 机间分层 EP）、用低延迟 kernel、冗余专家与 EPLB、PD 分离下 decode 用较小的 EP 组、FP8 权重降带宽、按负载动态扩缩 decode 实例。

<sub>![追问](assets/badges/follow.svg)</sub> **EP 和 DP 的取舍？**  
**答：** DP（数据并行）是每张卡复制一份完整模型、处理不同的请求，显存贵（每卡都要装全模型），但通信少、实现简单；EP（专家并行）是把专家分散到不同卡、省显存，但每次计算都要 all-to-all 通信。实践中常用**混合**：attention 部分用 DP（每卡独立处理请求，KV 不切分、不需要通信）或 TP（切头，适合单卡放不下时），expert 部分用 EP（大组，跨机）。DeepSeek 推理里常见「attention DP + expert EP」的组合，让 all-to-all 只发生在 expert 上，且 attention 的 KV 不用跨卡复制通信。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **EP320 这种超大 EP 组是怎么做到的？**  
**答：** 靠多机 + 高带宽网络：比如 40 台 8 卡 H800 组成 320 卡 EP 组，机内用 NVLink、跨机用 IB/RoCE；配合 DeepEP 的 RDMA 传输和分组优化、FP8 通信、层级 all-to-all（先机内归并再跨机）。同时要把 attention 与 expert 解耦（attention 用 DP，不参与 EP 通信），并做 EPLB 负载均衡和冗余专家，否则热点专家会拖垮整组。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q70"></a>

### Q70. 【进阶】推理侧的 MoE 负载均衡怎么做？EPLB 与冗余专家是什么？

**答：** 训练时的负载均衡（aux loss / bias，Q61）是让**路由**尽量均匀；但推理时还有第二个层面的不均衡：**请求分布随时间变化**，某些专家在某段时间就是特别热（比如某类问题的 token 都涌向几个专家），静态的专家放置（哪个专家在哪张卡）很快失衡，热点专家所在 rank 排队，其他 rank 空闲。**推理侧负载均衡**就是动态调整专家放置。
**EPLB（Expert Parallel Load Balancer，DeepSeek 开源）**：周期性统计各专家的负载（收到的 token 数），用启发式算法重新分配专家到 rank：把高负载专家尽量分散、把低负载的打包在一起，并**复制热点专家**成多个副本放到不同 rank，生成新的放置计划（expert placement plan），然后把需要移动的专家权重复制过去，切换路由表。DeepSeek-V3 的技术报告里给出了 EPLB 的算法（分层均衡：先按节点分、再节点内分），配合冗余专家使用。
**冗余专家（redundant experts）**：把最热的专家复制多份（每份是完整的专家权重）放到不同 rank，路由时可以把 token 发往任一副本，相当于给热点专家「扩容」；副本数受显存限制（每多一份副本就多占一份专家显存），所以只复制最热的那些。配合 EPLB，可以显著降低长尾延迟（P99）。（MoE 负载不均、热点专家、all-to-all 变慢的排查步骤见 Q137）

<sub>![追问](assets/badges/follow.svg)</sub> **EPLB 的重排开销怎么控制？**  
**答：** ① **按需触发**：只在负载偏差超过阈值时重排，不要频繁搬；② **局部重排**：按层或按组局部调整，而不是全量迁移；③ **低峰期做**：在流量低谷时重排，或分批迁移；④ **与推理重叠**：先加载新副本（双缓冲）再切流，旧副本延迟释放；⑤ **副本数受显存约束**：只复制最热的少数专家；⑥ 用异步方式搬运权重（走 NVLink/RDMA），避免阻塞计算。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **推理侧和训练侧的负载均衡有什么不同？**  
**答：** 训练侧是「改路由」——通过 aux loss 或 bias 让 token 分配均匀，因为所有专家都要更新梯度、且训练数据分布相对稳定；推理侧是「改放置」——路由由训练好的模型决定不能改（改了影响效果），只能通过调整专家在哪张卡、复制热点专家、动态扩缩来适配负载，而且推理负载随时间变化、有突发性，需要在线统计与快速重排。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q71"></a>

### Q71. 【加分】MoE 推理的 grouped GEMM、token permute / unpermute 是怎么做的？为什么它决定 MoE 推理性能？

**答：** 先说 MoE 一层里发生了什么：一个 batch 的 $T$ 个 token 经过 router 后，每个 token 被分到 top-k 个专家，不同 token 去的专家不同。接下来要对每个专家做一次矩阵乘（它的 FFN 权重）。如果**逐个专家调用 GEMM**，一个 batch 里可能涉及几十上百个专家，每个专家分到的 token 数不一样（有的 1 个、有的 50 个），结果是：调用几十次 kernel（launch 开销大）、每个 GEMM 的 M 维很小（tensor core 利用率低，尤其 decode 时一个专家可能只有几个 token）。
**grouped GEMM** 把所有专家的 GEMM 合成**一次 kernel 调用**：kernel 内部按专家分组，每组用自己的权重指针和 M（token 数），把不同大小的 GEMM 拼在一个 grid 里并行调度（CUTLASS 的 grouped GEMM、Triton 的 grouped matmul、以及专门的低延迟 MoE kernel）。这样 kernel launch 只有一次，不同专家的计算可以在不同 SM 上同时进行，小 M 的 GEMM 也能凑出足够的并行度。
配套的 **permute / unpermute**：在 all-to-all 和 GEMM 之前，要把 token 按「目标专家」**重排（permute）**到连续内存（这样每个专家的 token 在内存里是一段连续的，GEMM 能直接吃）；算完后再 **unpermute** 按原来的 token 顺序还原，并按路由权重加权求和。permute 的代价是一次数据搬移，所以很多实现把 permute 融进 all-to-all 的 dispatch（DeepEP 的 dispatch 直接产出按专家排好的 token，省一次搬移）。
为什么它决定性能：MoE 的 FFN 计算全是这些小而多的 GEMM，如果调度和内存布局不好，GPU 的 tensor core 用不上、带宽也浪费，MoE 的理论算力优势就变成了「算得慢、通信还多」。decode 时尤其明显：每个专家只有几个 token，必须靠 grouped GEMM + 低延迟 kernel + FP8 权重才能把利用率拉起来。

<sub>![追问](assets/badges/follow.svg)</sub> **decode 时每个专家只有几个 token，怎么优化？**  
**答：** ① 用低延迟的 grouped GEMM kernel（按专家分组、小 M 的 tile、persistent kernel 减少 launch）；② 把路由与 permute 融进通信（DeepEP dispatch 直接产出按专家排好的 token）；③ FP8/FP4 权重降带宽；④ 把多个专家的 GEMM 合并成一次 launch；⑤ 增大 batch（更多请求一起 decode，每个专家分到的 token 更多）；⑥ 对特别大的专家用 TP 切分（把单个专家的矩阵乘分到多卡、提高并行度，代价是额外通信）；⑦ 用 CUDA Graph 固定形状减少 launch 开销。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么 MoE 的 decode 比 dense 模型更难优化？**  
**答：** dense 模型每步是一两个大 GEMM（形状规则、tensor core 好利用），MoE 每步是「很多小 GEMM + 路由 + permute + all-to-all + unpermute」，形状不规则、通信多、kernel 多；而且每个 token 的激活参数虽然只有 37B，但要读的专家权重是按路由稀疏分布的（不同请求可能激活不同专家），显存访问不连续、缓存不友好。所以 MoE 推理的优化是「通信 + 小 GEMM + 内存布局」的系统工程。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="s8"></a>

## 八、通信、网络与集群（Q72–Q84）

<a id="q72"></a>

### Q72. 【必考】All-Reduce、All-Gather、Reduce-Scatter、All-to-All 分别用在哪？

**答：** 先记住一个前提：分布式训练里每张卡都有自己的数据和计算，但模型要「一起更新」，所以卡之间必须交换信息。**集合通信（collective communication）** 就是一组卡一起参与的通信操作，最常用的四种可以这样理解（以 $n$ 张卡、每卡有一块数据 $S$ 为例）：
① **All-Reduce（全归约）**：每张卡都拿到「所有卡数据之和（或平均）」。典型用途：**数据并行（DP）的梯度同步**（各卡算的梯度求和/平均后大家一致）；**张量并行（TP）** 里行并行层的输出 all-reduce（每层 2 次）。通信量约 $\dfrac{2(n-1)}{n} \cdot S$（每卡）。
② **All-Gather（全收集）**：每张卡把自己那块发给别人、同时收齐所有卡的数据（拼成完整一份）。典型用途：**ZeRO-3 / FSDP 前向时取回完整参数**；TP 列并行时把输入（或输出）收集齐；CP 里收 KV。
③ **Reduce-Scatter（归约散播）**：先对所有卡的数据求和，但结果**按卡分片**——第 $i$ 张卡只拿到归约和的第 $i$ 份。典型用途：**ZeRO-1/2 的梯度分片**（每卡只需要自己负责那片参数的梯度归约结果）；SP 反向时与 all-gather 配对。
④ **All-to-All（全交换）**：每张卡给每张卡发**不同**的数据（像转置一个 $n \times n$ 的矩阵）。典型用途：**MoE 专家并行的 dispatch/combine**（把 token 发给目标专家所在的卡）；**Ulysses 的 CP**（头维与序列维互换）。
两个好记的关系：**All-Reduce = Reduce-Scatter + All-Gather**（ring 算法就是这么做的）；通信量上 All-Reduce 约 $2(n-1)/n \cdot S$，All-Gather / Reduce-Scatter 各约 $(n-1)/n \cdot S$。面试时能说出「哪个操作对应训练里的哪一步」就过关了。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 ZeRO 用 Reduce-Scatter 而不是 All-Reduce？**  
**答：** 因为 ZeRO-2/3（以及 FSDP）的目标是把梯度/优化器状态**分片**到各卡，每张卡只需要自己负责的那 $1/N$ 份梯度归约结果，并不需要完整的归约和。All-Reduce 会让每张卡都得到完整结果（多传了 $(N-1)/N$ 的数据，拿到后还要丢掉大部分）；Reduce-Scatter 一步到位，只把每卡需要的那份送过去，通信量约省一半，也省显存（ZeRO-1 只切优化器状态，梯度仍走 all-reduce）。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **All-to-All 和 All-Gather 有什么区别？**  
**答：** All-Gather 是「每张卡把自己的一份发出去，同时收齐所有人的」——每个接收者都拿到**完整的所有分片**，数据量是 $S$ 的 $n$ 倍总流量；All-to-All 是「每张卡把不同的数据发给不同的卡」——每个接收者只拿到别人**专门发给它**的那份，总量还是 $S$，相当于一次分布式转置。MoE 里每个 token 只发给 top-k 个专家，属于典型的 all-to-all 模式。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q73"></a>

### Q73. 【必考】Ring 与 Tree All-Reduce 的差异？NCCL 怎么选？

**答：** All-Reduce 是「每张卡都得到所有卡数据之和」，怎么把这个和算出来并让所有人都知道，有两种经典拓扑：
① **Ring（环形）**：把所有卡排成一个环，把每卡的数据切成 $n$ 份。分两个阶段：**reduce-scatter** 阶段，每张卡把自己的某一份发给下一张卡、同时收上一张卡的并累加，绕环 $n-1$ 步后每张卡手里有一份完整的「所有卡之和的某一段」；**all-gather** 阶段，再绕环 $n-1$ 步把各自手里的那段传给别人。总共 $2(n-1)$ 步，每步每张卡只和左右邻居各传一份数据（大小 $S/n$），所以每张卡的总发送量是 $\dfrac{2(n-1)}{n} \cdot S$，链路利用率高、实现简单、在大规模下很稳定。缺点：步数随 $n$ 线性增长，**延迟**随卡数增加；环上任何一条链路慢，整个环都慢。
② **Tree（树形）**：把卡组织成树，先在树里做 reduce（子节点把数据发给父节点归约），再沿树 broadcast 回去。步数只有 $O(\log n)$，**延迟低**，适合小消息；但上层链路（树根附近）要承担更多流量，容易成为瓶颈，带宽利用率不如 ring，而且对拓扑变化更敏感。
**NCCL 怎么选**：NCCL 会根据 GPU 拓扑（NVLink/NVSwitch/PCIe/IB）、消息大小、卡数自动选算法：大消息（几 MB 以上、带宽受限）用 **Ring** 或 **Tree 混合**（NVSwitch 系统上会用 **NVLS** 在交换机内做归约，减少 GPU 间流量）；小消息（延迟受限）用 **Tree** 或低延迟算法；跨机时按 rail 和网络拓扑构建环/树，尽量让同机通信走 NVLink、跨机走 IB。用户可以调 `NCCL_ALGO` 强制，但通常不建议乱调。

<p align="center"><img src="assets/diagrams/q68-ring.svg" alt="图：Ring AllReduce 的两阶段与各卡数据状态" width="720"></p>

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 NCCL 的 ring 在大规模下带宽会掉？**  
**答：** ① 环的带宽受**最慢的那条链路**限制：跨机时不同 rail、不同交换机路径的拥塞与跳数不一样，一条慢链路拖慢整个环；② 步数随 $n$ 增长，每步的启动延迟和同步开销累积；③ 算法带宽 $\text{algbw} = S/t$，总线带宽 $\text{busbw} = \text{algbw} \cdot \dfrac{2(n-1)}{n}$，所以 busbw 要接近 $1\times$ 链路峰值才算打满（此时 algbw 约为链路峰值的一半），跨机很难做到（通常 70%–85% 就不错了）；④ 大规模下同时有很多流争抢交换机 buffer，容易拥塞。所以大集群要用 rail-optimized 拓扑、多网卡、合适的 NCCL 参数（channel 数、QPS、GDR level）。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **NVLS 是什么？**  
**答：** NVLS（NVLink SHARP）是在 NVSwitch 交换机内部直接做归约（reduce）的技术：数据从 GPU 发到交换机，在交换机里就完成累加，再把结果发回，减少了 GPU 之间的往返流量、降低了延迟和 GPU 侧开销，适合节点内（NVLink 域）的大规模 all-reduce。它是 Hopper/Blackwell 平台 NCCL 的重要优化。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q74"></a>

### Q74. 【高频】NVLink、NVSwitch、InfiniBand、RoCE 的区别与定位？

**答：** 可以把集群网络分成**节点内（scale-up）**和**节点间（scale-out）**两层：
① **NVLink / NVSwitch（节点内 GPU 互联）**：NVLink 是 NVIDIA 的 GPU 高速直连链路，H100 双向带宽约 900GB/s（单向 450GB/s），远高于 PCIe（PCIe 5.0 x16 约 64GB/s 单向）；NVSwitch 是一颗交换芯片，把节点内 8 张 GPU 全互联（任意两张卡之间都能高带宽通信），承载 **TP、EP 机内部分** 这类高频、延迟敏感的通信。GB200 NVL72 更进一步，把 NVLink 域扩展到 72 张 GPU（跨 18 个节点）、聚合带宽约 130TB/s，让整个机柜像一个「大 GPU」。
② **InfiniBand（专用 RDMA 网络，节点间）**：为 HPC/AI 设计的专用网络，400G 单向约 50GB/s，延迟微秒级，支持 RDMA、SHARP 网内归约、自适应路由，性能最稳、最适合大规模训练，成本高。
③ **RoCEv2（在以太网上跑 RDMA，节点间）**：把 IB 的 RDMA 语义搬到以太网上，成本低、生态通用、可与现有数据中心网络融合；但需要 **无损网络**配置（PFC 优先级流控、ECN 显式拥塞通知、DCQCN 拥塞控制算法），运维门槛高，配置不好容易丢包、吞吐抖动。
定位一句话：**机内用 NVLink，机间用 IB 或 RoCE**。TP 的通信频次最高、消息最小，必须放在 NVLink 域内；PP、DP 的通信相对低频或可大批量，跨机用 IB/RoCE；EP 的 all-to-all 可以跨机（消息大、可重叠），但跨机带宽仍然重要。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 TP 不跨机而 EP 可以？**  
**答：** TP 每层要做多次 all-reduce，消息小、对延迟极其敏感，而且位于计算的关键路径上（下一层要等它），跨机的带宽（IB 50GB/s vs NVLink 450GB/s）和延迟（微秒 vs 亚微秒）都差一个量级，跨机 TP 会把 GPU 拖死；EP 的 all-to-all 消息大（token × hidden 维）、可以批量发送、并且能与专家计算重叠（DeepEP hook），跨机代价可以通过带宽和重叠吸收。所以实践里 TP 一般在 8 卡机内，EP 可以跨多机到 64/320 卡。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **PCIe 在训练里起什么作用？**  
**答：** PCIe 是 GPU 与 CPU、网卡、SSD 之间的通路，带宽远低于 NVLink。训练里要尽量避免让数据走 PCIe：比如 NCCL 的跨机通信要走网卡，如果没开 GPUDirect RDMA，数据要从 GPU→CPU→网卡，多两次 PCIe 拷贝，带宽和延迟都变差；另外 CPU 侧的优化器（如 CPU offload）、数据加载、checkpoint 写盘也走 PCIe。所以「GPU 和网卡在同一 PCIe switch 下」「开启 GDR」是集群调优的常见要求。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q75"></a>

### Q75. 【高频】RDMA 与 GPUDirect RDMA 是什么？

**答：** 先看普通网络通信的问题：发送方要经过「用户态 buffer → 内核 socket buffer → 网卡」的拷贝和系统调用，接收方还要中断 CPU、拷贝到用户态——CPU 参与多、延迟高（几十微秒）、占内存带宽。**RDMA（Remote Direct Memory Access，远程直接内存访问）** 的核心是「**绕过内核、绕过 CPU、零拷贝**」：网卡（RNIC）直接读写对端机器的内存，应用程序把内存区域「注册」给网卡后，就可以用「发送/接收队列」直接发起读写，CPU 只需下指令、不需要参与数据搬运。延迟降到微秒级、CPU 占用极低，是 IB 和 RoCE 的基础。
**GPUDirect RDMA** 更进一步：既然数据本来就在 GPU 显存里，为什么还要经过 CPU 内存？GPUDirect RDMA 让网卡通过 PCIe BAR 直接读写 **GPU 显存**，数据从一张卡的显存直接到另一张卡的显存，不经过 CPU 内存、不做额外拷贝。用途：跨机传梯度（DP/ZeRO 的 all-reduce 跨机段）、传参数、传 KV Cache（PD 分离，Q51）。配套的还有 **GPUDirect Storage**（存储设备直连 GPU 显存，checkpoint 读写绕过 CPU）。要跑好需要：网卡与 GPU 在同一个 PCIe switch 下（拓扑近）、显存注册（memory registration）、合适的 MTU 与拥塞控制、以及 NCCL 的 `NCCL_NET_GDR_LEVEL` 等参数打开。

<sub>![追问](assets/badges/follow.svg)</sub> **没有 GPUDirect RDMA 会怎样？**  
**答：** 数据路径变成「GPU 显存 → CPU 内存（PCIe 拷贝）→ 网卡 → 对端 CPU 内存 → 对端 GPU 显存」，多两次 PCIe 拷贝、CPU 还要参与搬运与同步。PCIe 4.0 x16 单向理论约 32GB/s、实测有效约 25GB/s，而 IB 400G 单向就有 50GB/s、NVLink 450GB/s，所以瓶颈立刻卡在 PCIe 上；同时 CPU 占用上升、延迟增加。在大规模训练和推理（传 KV、传梯度）里这会成为明显瓶颈，所以集群部署时要求 GPU 与网卡同 switch、开 GDR。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **RDMA 的「内存注册」为什么贵？**  
**答：** 注册（memory registration）是把一段内存的物理页锁住（pinned，不能被换出）、并把地址映射表写入网卡，这样网卡才能直接 DMA 访问。这个操作涉及内核/驱动，开销不小（毫秒级），所以高性能通信库会**预注册大块内存池**并复用，而不是每次通信都注册新内存；注册的内存也不能随便释放或移动。这也是为什么通信库通常用固定 buffer 和显存池。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q76"></a>

### Q76. 【进阶】为什么大规模集群采用 rail-optimized 拓扑？

**答：** 先理解问题：一个节点有 8 张 GPU，如果只有 2 张网卡，8 张卡的跨机流量都要挤过这 2 张网卡，带宽被严重限制（每卡只能分到 1/4 网卡带宽），而且所有 GPU 抢同一批链路容易拥塞。**rail-optimized（轨道优化）** 拓扑的做法是：**每张 GPU 配一张独立的网卡**（8 卡节点配 8 张 400G 网卡），并且**把不同节点上编号相同的 GPU 连到同一个 rail（轨道）的交换机**——例如所有节点的 GPU0 都接到 rail0 的交换机、GPU1 接到 rail1……每个 rail 是一个独立的非阻塞子网。
好处：① **带宽匹配**：每张 GPU 有自己的网卡，跨机通信不会互相挤占，单卡可用的跨机带宽 = 一张网卡带宽（400G 约 50GB/s）；② **通信模式友好**：DP/PP/EP 组里同号 GPU 的跨机通信（比如各节点的 GPU0 之间）只需经过同一条 rail，跳数少、路径短、拥塞低；③ **天然多网卡聚合**：跨 rail 的通信（如 DP 的 all-reduce）可以用多条 rail 并行，带宽叠加；④ **故障隔离**：单条 rail 或单张网卡故障只影响部分 GPU，不会全集群瘫痪；⑤ **与 NCCL 配合**：NCCL 能感知拓扑，构建 ring/tree 时优先走同 rail 的链路。
代价：网卡、交换机数量是普通拓扑的数倍，布线和成本高。所以 rail-optimized 是「训练/推理性能优先」的大集群（如 NVIDIA DGX SuperPOD、各大云厂商的 AI 集群）的标准设计。（超节点把 scale-up 域从 8 卡扩到机柜级，对并行摆放的影响见 Q77）

<sub>![追问](assets/badges/follow.svg)</sub> **rail 拓扑下 NCCL 怎么配？**  
**答：** ① 让 NCCL 感知拓扑：一般会自动探测，也可用 `NCCL_TOPO_FILE` 显式指定；② 用 `NCCL_IB_HCA` 指定可用的网卡（过滤掉不用的），确保每张 GPU 用就近的网卡；③ 开 GPUDirect RDMA：`NCCL_NET_GDR_LEVEL`（比如设为 PCIE 或 SYS，按拓扑远近）、`NCCL_IB_GID_INDEX` 选 RoCE 的 GID；④ 调并发：`NCCL_IB_QPS_PER_CONNECTION`、`NCCL_NCHANNELS_PER_NET_PEER`（每对卡用几个 QP/通道，多通道能更好利用多 rail）；⑤ 同一 TP/EP 组尽量放在同 rail，跨 rail 的 DP 用多 rail 并行；⑥ 用 nccl-tests 验证 busbw 是否接近链路峰值。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么说「同号 GPU 通信走同一条 rail」？**  
**答：** 因为 rail 是按 GPU 编号连的：节点 A 的 GPU0 和节点 B 的 GPU0 都在 rail0 的交换机下，它们之间通信只经过 rail0 的一跳交换机，路径最短、不跨 rail；如果 GPU0 要和 GPU1 通信（不同 rail），就要绕经更高层的交换机或跨 rail 转发，跳数多、带宽可能受限。而 DP/PP/EP 组往往就是「同号 GPU 之间」通信（TP=8 一般留在机内，跨机的是 DP/PP/EP），所以 rail 拓扑正好匹配。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q77"></a>

### Q77. 【进阶】超节点（GB200 NVL72 这类）是什么？scale-up 域变大对并行策略和推理架构有什么影响？

**答：** 先分清两个词：**scale-up（纵向扩展）** 是在一个高速互联域内加 GPU——传统节点是 8 张卡通过 NVLink/NVSwitch 全互联，H100 单向 NVLink 约 450GB/s；**scale-out（横向扩展）** 是加节点/机柜，通过 InfiniBand 或 RoCE 互联，400G 网卡单向约 50GB/s，比 NVLink 低一个数量级、延迟也高一个量级（Q74/Q76）。**超节点**就是把 scale-up 域从 8 卡扩到几十甚至上百卡：典型代表是 NVIDIA GB200 NVL72——一个机柜里 72 张 GPU（配 Grace CPU）通过 NVLink 5 + NVSwitch 全互联，72 卡同处一个 NVLink 域，卡间带宽 1.8TB/s 级别（双向），机柜之间再走 IB/以太；类似的还有各家自研的超节点/机柜级互联，以及 UALink、Ultra Ethernet 这类开放标准。

为什么这件事重要？因为它改变了「哪些通信可以放在机内」的假设：① **MoE 的 EP 组可以放进一个机柜**：以前 EP64 必须跨 8 台 8 卡机，all-to-all 走 IB 且要经过多层交换；NVL72 里 EP64/EP72 可以整组在 NVLink 域内做 all-to-all，延迟和带宽都改善一个量级（Q62/Q69），这是「大 EP 推理」和「DeepEP 类通信库」能落地的前提。② **TP 可以跨更多卡，但未必值得**：NVLink 域大了，TP=16/32 在带宽上可行；但 TP 的 all-reduce 每层都要做、延迟敏感，且切太细会让每卡计算量太小、通信占比升高，所以 TP 通常仍留在 8 卡以内，把 NVLink 域留给 EP 和 PD 传输。③ **PD 分离的 KV 传输可以走 NVLink 域**：prefill 池和 decode 池如果放在同一机柜，KV 传输不用绕 IB，延迟低、带宽高（Q51/Q96）；KV 池化、跨实例共享 KV 也更现实。④ **显存总量大，单柜能放超大模型**：72 卡 × 192GB 级别的 HBM，一个机柜的显存就是十几 TB 量级，FP4/FP8 下 671B 级 MoE 的权重可以整柜放下，减少了跨柜的专家通信。⑤ **推理架构**：超节点让「单柜内大 EP + 大 batch + PD 同柜」成为可能，配合 FP8/FP4、KV 池化，单柜就能扛很高的吞吐；机柜之间则做路由、负载均衡和跨柜扩容。

代价和新问题：① **故障域变大**：一个 NVSwitch/机柜的供电、液冷、互联问题会影响 72 卡，必须做机柜级健康检查、降级和更细的容错（Q83）；② **拓扑感知调度**：调度器要感知「哪 72 卡在同一个 NVLink 域」，把通信密集的 rank（TP 组、EP 组、PD 对）放在同柜，不能像以前那样随机分配；③ **功耗与散热**：机柜功率上百 kW 级，必须液冷，机房改造和部署成本高；④ **不是所有通信都变快**：跨柜仍然走 IB/RoCE，所以 PP、DP 这类跨柜通信要尽量和计算重叠；⑤ **成本与利用率**：超节点单位算力更贵，如果任务用不满 NVLink 域（比如小模型推理），反而不如普通 8 卡节点划算。

<sub>![追问](assets/badges/follow.svg)</sub> **在超节点里，TP / EP / DP / PP 应该怎么摆？**  
**答：** 原则是「通信越密集、越延迟敏感的并行，放得越靠内」。① **TP** 放最内层（同一个 NVLink 域内、通常不超过 8 卡），因为每层都要 all-reduce；② **EP** 尽量整组放进同一个机柜（比如 EP64 放 NVL72 内），让 all-to-all 不跨柜；③ **PP** 的通信量小（只传边界激活）、但要求低延迟的相邻 stage 尽量同柜，stage 可以跨柜；④ **DP** 通信量最大但可以做大 batch/梯度累积来摊薄，放跨柜最外层；⑤ **PD 分离**的 prefill 和 decode 尽量同柜（KV 传输走 NVLink），跨柜时再用 IB + 传输引擎；⑥ 调度上要按拓扑（机柜/NVLink 域）分配 rank，和 rail-optimized 的「同号卡同 rail」思路类似（Q76）。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **scale-up 和 scale-out 为什么不能只选一个？**  
**答：** 因为两者的物理边界不同：scale-up 靠电信号在机柜内短距高速互联，带宽高、延迟低，但距离和功耗限制它只能做到一个机柜（几十卡）；scale-out 靠光模块/网卡跨机柜，可以扩到几万卡，但带宽低一个量级、延迟高、拓扑更复杂。大模型训练和推理同时需要两者：通信最密集的并行（TP、EP、PD 的 KV 传输）放 scale-up 域，通信稀疏或可大批量摊薄的（DP、PP、跨柜 EP）放 scale-out 域；只堆 scale-up 会被机柜物理限制卡死，只堆 scale-out 则会被跨机带宽拖垮（Q76 的 rail-optimized 就是在 scale-out 层做优化）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q78"></a>

### Q78. 【高频】集合通信的 bus bandwidth 怎么算？怎么判断是否打满链路？

**答：** 先分清两个概念。**算法带宽（algbw）** = 数据量 $S$ ÷ 通信时间 $t$，即「用户看到的数据传输速度」；**总线带宽（busbw）** 是把算法在链路上实际产生的收发流量都算进去的等效带宽。以 ring all-reduce 为例，每张卡实际发送了 $\dfrac{2(n-1)}{n} \cdot S$ 的数据，所以 $\text{busbw} = \text{algbw} \times \dfrac{2(n-1)}{n}$（ $n$ 是卡数）。为什么要乘这个系数？因为算法带宽看起来永远达不到链路峰值（比如 ring all-reduce 的 algbw 上限只有链路峰值的一半），乘上系数后就能和「单卡链路峰值」直接对比。
怎么判断是否打满：把 busbw 和**单卡链路峰值**比——机内 NVLink 单向约 450GB/s（H100），跨机 IB 400G 单向约 50GB/s（200G 约 25GB/s）。达到峰值的 **80% 以上**说明基本打满；只有 30%–50% 就要排查：① 拓扑是否绕路（走 PCIe、跨 rail、跨交换机）；② 协议与参数（NCCL 算法、channel 数、QPS、GDR 是否开启、RoCE 是否无损）；③ 消息大小（太小则延迟主导，busbw 上不去）；④ 是否有其他通信争抢带宽。工具：**nccl-tests** 的 `all_reduce_perf` 直接输出 algbw 和 busbw 两列，扫一遍 message size 就能画出带宽曲线。

<sub>![追问](assets/badges/follow.svg)</sub> **小消息为什么 busbw 上不去？**  
**答：** 小消息时通信时间主要由**延迟和启动开销**决定（kernel 启动、同步、网络往返延迟、协议开销），数据量太小，传输时间几乎可以忽略，所以算出来的带宽很低。解决办法：增大消息（增大 batch、增大 bucket/分桶大小、梯度累积）、把多个小通信合并成一次、用延迟更低的算法（Tree）、减少同步点；或者在系统层面把能重叠的通信与计算重叠掉。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **bus bandwidth 和显存带宽是什么关系？**  
**答：** 完全是两个东西：bus bandwidth 是**通信链路**（NVLink/IB）的带宽；显存带宽是 GPU 访问 HBM 的带宽（H100 约 3.35TB/s）。计算「通信是否打满」看的是链路带宽，计算「kernel 是否带宽受限」看的是显存带宽（见 Q6、Q86）。面试时别把「GPU 显存带宽」和「集合通信总线带宽」混为一谈。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q79"></a>

### Q79. 【高频】一次 all-reduce 的通信量是多少？TP=8、hidden=8192、batch×seq=8192、BF16 时每层多少？

**答：** 推导分两步。第一步，**一次 all-reduce 的通信量**：用 ring 算法时，每张卡实际收发的数据量是 $\dfrac{2(n-1)}{n} \cdot S$（ $S$ 是参与归约的张量大小、 $n$ 是卡数），整个系统的总流量是 $2(n-1) \cdot S$。当 $n$ 较大时 $\dfrac{n-1}{n} \approx 1$，所以常说「每卡约 $2S$」。第二步，**TP 每层有几次、每次多大**：Megatron 的 TP 在每层的 attention 输出投影和 MLP 输出投影后各做一次 all-reduce，所以每层 **2 次**；每次的张量大小 $S = b \cdot s \cdot h \cdot \text{bytes}$（batch × 序列长度 × 隐藏维 × 精度字节）。
代入题设： $b \cdot s = 8192$、 $h = 8192$、BF16 是 2 字节， $S = 8192 \times 8192 \times 2\ \text{B} = 128\ \text{MiB}$（约 134MB）。TP=8 时每卡每次 all-reduce 的通信量约 $\dfrac{2 \times 7}{8} \times 128\ \text{MiB} = 224\ \text{MiB}$，两次共 448MiB/层；80 层约 35GiB（每卡每 micro-batch）。注意很多人只算「两次 × 128MiB = 256MiB/层」这是算法数据量（algbw 口径），换成每卡实际链路流量要乘 $\dfrac{2(n-1)}{n}$，两种口径面试时要说明。

<sub>![追问](assets/badges/follow.svg)</sub> **这个通信量在训练里意味着什么？**  
**答：** 换算成时间看是否盖得住：NVLink 单向 450GB/s，448MiB 理论约 $448 / 450 \approx 1\ \text{ms}$/层（实际按 70% 效率约 1.4ms）。如果这一层的前向+反向计算时间比 1ms 还短（小 batch、小模型），TP 的 all-reduce 就成了瓶颈——这就是为什么 TP 必须留在 NVLink 域、并且要用大 batch（或梯度累积、micro-batch）把计算时间撑长来掩盖通信。跨机时链路只有 50GB/s，时间变成约 9ms，完全不可接受，所以跨机 TP 不划算。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么 TP 的 all-reduce 是 2 次而不是 1 次？**  
**答：** 因为 Transformer 一层里有两个子层：attention（QKV 投影 → 注意力 → 输出投影）和 FFN（上投影 → 激活 → 下投影），每个子层的输出投影/下投影是行并行（需要一次 all-reduce 把各卡的部分和加起来）。所以标准 Megatron TP 每层 2 次 all-reduce（如果算上 SP 的 all-gather/reduce-scatter 则是另一组通信，见 Q17）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q80"></a>

### Q80. 【高频】通信与计算如何重叠？有哪些坑？

**答：** 核心思想：GPU 算的时候，网络/链路可以同时传数据；只要「传的这段时间」被「算的时间」盖住，通信就免费了。具体做法分几种场景：
① **DP/ZeRO 的梯度通信**：反向传播是从后往前一层层算梯度的，不用等所有梯度都算完才 all-reduce。把参数按层分成若干 **bucket**（桶），反向算出哪个 bucket 的梯度，就立刻发起这个 bucket 的 all-reduce/reduce-scatter（异步），后面的层继续算，通信和计算并行。FSDP/ZeRO-3 还做 **prefetch**：前向算第 $i$ 层时，提前把第 $i+1$ 层的参数 all-gather 拉过来；反向同理提前拉下一层的梯度通信。DeepSeek 的 DualPipe 也是把前反向与通信交错排布。
② **PP 的点对点通信**：1F1B 调度让不同 micro-batch 的前向、反向交错，第 $k$ 个 micro-batch 的 send/recv 与别的 micro-batch 的计算重叠（见 Q11、Q20）。
③ **EP 的 all-to-all**：用双流/多流（一个 stream 跑通信 kernel，一个跑 GEMM），DeepEP 的 hook 机制在计算前后插入通信；把 all-to-all 拆成多段与专家 GEMM 交错。
④ **TP 的 all-reduce**：尽量在下一个依赖它的算子之前发起，让它和 LayerNorm/残差等小计算重叠；用 NCCL 的 stream 与计算 stream 分开。
**坑**：① **SM 与带宽争抢**：通信 kernel 也会占用 GPU 的 SM 和显存带宽，和计算抢资源，重叠后两者都变慢；② **关键路径上的通信盖不住**：比如 TP 的 all-reduce 在每层末尾、下一层马上依赖它，没有「不相干的计算」可以重叠；③ **bucket 太小**：消息小、延迟主导，通信碎片化反而更慢；④ **显存压力**：为了重叠要提前分配 buffer，显存不够时 bucket 变小；⑤ **同步点**：有些算子（LayerNorm、归约）必须等通信结果，无法重叠。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么重叠了吞吐还是不涨？**  
**答：** 常见原因：① 通信不在可重叠的位置——它在关键路径上（下一层依赖它），重叠了也没用；② 计算与通信抢同一份 SM/显存带宽，重叠后两者都变慢，净收益为零；③ 消息太小，重叠收益被延迟吃掉；④ bucket 划分不合理，通信太碎；⑤ 实际上没重叠——比如 NCCL 的通信 stream 和计算 stream 没有真正并发（被同步点挡住）。排查方法：用 nsys 看时间线，通信 kernel（NCCL）和计算 kernel 是不是真的并排；再看通信前后的同步点在哪里。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **梯度分桶（bucket）大小怎么选？**  
**答：** 太大：要等整个 bucket 的梯度都算完才能发通信，开始得晚、重叠窗口小，还可能显存占用高；太小：消息小、延迟占比高，NCCL 的启动开销和同步次数变多，带宽利用率低。经验上按层或几层一个 bucket（几 MB 到几十 MB），或者按「反向计算时间 ≈ 通信时间」来定；PyTorch DDP 默认按 25MB 分桶，FSDP 按 wrap 的层组（Q15）。实际要结合模型大小、链路带宽和 batch 调。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q81"></a>

### Q81. 【高频】checkpoint 保存与恢复如何优化？

**答：** 大模型训练的 checkpoint 是一个「大块头」：70B 模型 + 优化器状态约 1TB 以上（FP32 权重 + Adam 一二阶动量 + 主权重），每次保存要写这么多数据，如果同步写盘，训练就要停很久。优化方向：
① **异步保存**：先把状态从 GPU 拷到 pinned CPU 内存（快），再由后台线程/进程慢慢写到存储，训练继续跑（但要注意：保存期间参数在更新，要保证拷出来的是同一个一致的快照，通常在 step 边界暂停极短时间做快照）；② **分片并行写**：每个 rank 只写自己负责的 shard（和 FSDP/ZeRO 的分片对齐），多个 rank 并行写不同文件，避免单流写 NFS/对象存储的瓶颈；③ **本地 NVMe 暂存再异步上传**：先快速写到本地盘，再由后台传到远端，缩短训练停顿；④ **增量/精简状态**：只存必要状态（比如优化器状态可以重建就省略，但要权衡恢复后的精度和训练一致性；或者只存最近几个 step 的 delta）；⑤ **格式与兼容**：用 safetensors、PyTorch DCP（分布式 checkpoint）等支持分片重切的格式，记录并行度、分片元数据，恢复时能从不同并行配置重切分（比如从 64 卡切到 128 卡）；⑥ **频率优化**：间隔太密会拖慢有效算力，太疏则故障时重算多。理论最优间隔可用 Young/Daly 公式估算： $T^* \approx \sqrt{2 \times \text{save time} \times \text{MTTF}}$（MTTF 是平均无故障时间）。

<sub>![追问](assets/badges/follow.svg)</sub> **checkpoint 为什么不能存太频繁？**  
**答：** 保存本身占用 IO 和时间（即使异步也要抢显存带宽、PCIe、存储带宽），太频繁会拉低有效算力；而且故障间隔是随机的，存得太密收益递减（多存一份只减少一点点重算时间）。最优间隔和保存耗时、MTTF 的平方根关系：保存越慢、MTTF 越大（越不容易坏），间隔可以越大；故障越频繁（MTTF 越小），间隔应越小。实际还要考虑存储容量与带宽。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **恢复时并行度变了怎么办？**  
**答：** 用支持「重切分」的分布式 checkpoint 格式（PyTorch DCP、safetensors 分片 + 元数据）：保存时记录每份 shard 对应哪些参数、按什么并行度切的（TP/PP/DP/ZeRO 各几路），恢复时先按逻辑张量加载再按新的并行度重新切分。如果不支持重切分，就只能用相同并行度恢复（或者用合并/重分片的离线脚本转换），这在大规模训练里是常见痛点。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q82"></a>

### Q82. 【高频】AI 分布式存储（3FS / Lustre / 对象存储 + 本地 NVMe 缓存）怎么设计？如何撑住万卡数据读取与 TB 级 Checkpoint 写入？

**答：** 万卡集群里 GPU 算力再快，如果存储扛不住，就会出现两种灾难：**训练数据喂不饱 GPU（IO 锯齿）**，或者 **每小时写一次 1TB–10TB 的 Checkpoint 把几千张卡卡停几分钟**。AI 训练与推理对存储有四类截然不同的读写画像：
① **预训练数据读**：海量顺序/随机小块读（聚合吞吐要几百 GB/s 到数 TB/s），强要求低元数据开销；
② **Checkpoint 写/读**：几千个 rank 在同一秒同时突发写几 TB 状态（写洪峰，要求极高聚合写带宽与原子语义），故障恢复时又同时全量读；
③ **KV Cache 分层卸载 / 推理权重加载**：低延迟随机读写、高并发冷启动拉取几百 GB 权重；
④ **多模态原始媒体**：海量小文件（图片/视频），最怕元数据服务器（MDS）被打爆。

**业界三大主流架构与代表**：
- **HPC 并行文件系统（Lustre / GPFS / WEKA）**：经典方案，支持 POSIX 与 RDMA，聚合带宽高，但传统架构里集中式元数据节点（MDS）在百万级小文件与高并发随机读下易成瓶颈，且商业方案昂贵。
- **现代全闪存 RDMA 分布式文件系统（以 DeepSeek **3FS** 为代表）**：彻底面向 AI 负载重构——**无客户端读缓存**（避免缓存一致性开销，直接靠 RDMA + NVMe SSD 阵列拉满随机读带宽）、**CRAQ 强一致链式复制**（写走链式复制、读可打任意副本把读吞吐拉满）、**无状态元数据服务 + 分布式 KV（FoundationDB）** 扛住高并发元数据操作，并用 `io_uring` + RDMA 打满 NVMe 硬件极限。公开数据在 180 节点集群上聚合读吞吐达 **6.6 TB/s**，既能直接扛训练数据读取与 TB 级 checkpoint 突发写入，也能做 **KVCache 外部共享池（3FS + Mooncake/Smallpond）**。
- **云原生分层架构（对象存储 S3/OSS + 分布式缓存层 JuiceFS/Alluxio + 计算节点本地 NVMe）**：冷数据放廉价对象存储，热数据集与权重由本地 NVMe / 内存缓存层预热加速，Checkpoint 先异步落本地 NVMe 或高吞吐暂存层再后台上传对象存储，性价比最高，是云上集群标配。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 DeepSeek 3FS 故意不做客户端读缓存（Read Cache）？**  
**答：** 传统文件系统做客户端读缓存是为了加速「热点文件重复读」，代价是复杂的分布式缓存一致性协议、内存占用和锁竞争。而大模型预训练数据是**全局随机打散遍历（每个 epoch 基本只读一次）**，客户端缓存命中率极低、反而白占内存拖慢链路；3FS 干脆去掉读缓存，把所有精力砸在「RDMA + `io_uring` + CRAQ 任意副本读」上，直接把底层成千上万块 NVMe SSD 的聚合随机读带宽（TB/s 级）暴露给计算节点。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **万卡集群写 Checkpoint 怎么避免把存储打挂（写洪峰 / Incast）？**  
**答：** 四招组合：① **异步分层落盘**：先 GPU→Pinned CPU 内存（秒级拷贝，训练立刻恢复跑），再后台流式写盘（Q81）；② **分片并行 + 合并小文件**：每个 rank 只写自己的大 shard 文件（PyTorch DCP），绝不让万卡同时创建百万小文件打爆元数据；③ **错峰与限速（Throttling）**：后台上传对象存储或共享文件系统时做带宽限流与分批提交，不与正常数据读取抢网络；④ **本地 NVMe 优先 + 跨节点副本**：先写本机 NVMe 再做点对点冗余备份，把单次保存对训练的停顿压到 1% 以内。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q83"></a>

### Q83. 【高频】千卡训练的常见故障与容错机制？

**答：** 先建立一个数量级概念：一张 GPU 的故障率虽然低（比如年故障率百分之几），但一千张卡、训练几周，**平均几天就会出一次问题**——千卡规模下「故障是常态，不是异常」。常见故障：
① **GPU 硬件**：掉卡（GPU 从总线上消失）、Xid 错误（驱动报告的 GPU 错误码，如 Xid 79 掉卡、Xid 48 双比特 ECC）、ECC 错误、NVLink 错误、GPU 温度/功耗异常；
② **网络**：网卡/交换机端口抖动、链路闪断、RDMA 重传、NCCL 超时（某个 rank 卡住导致集合通信超时）；
③ **节点**：节点 OOM、磁盘满、系统重启、CPU/内存故障；
④ **慢节点（straggler）**：某个节点或某张卡变慢（降频、带宽下降、内存故障），拖慢整个同步步骤；
⑤ **软件**：数据加载卡住、checkpoint 写失败、依赖版本不一致。
容错机制：① **周期性 checkpoint + 自动重启**：故障后从最近的 checkpoint 恢复，用 torchrun elastic / Kubernetes 的 Job 重启策略 / 自研的调度器拉起；② **故障检测**：DCGM 健康检查（Xid、ECC、温度）、NCCL watchdog（超时检测）、心跳与进程监控、训练日志监控（NaN、卡住）；③ **隔离坏节点**：检测到问题节点后 drain（停止调度新任务）、从集群里剔除，等维修；④ **热备节点**：预留一些备用节点，故障后立即替换，缩短恢复时间；⑤ **弹性训练**：卡数变化时自动调整 batch size、学习率、并行度（torchrun elastic、DeepSpeed elastic）；⑥ **慢节点检测**：对比各 rank 每步耗时（Oobleck 类的冗余计算/动态数据并行）；⑦ **容错通信**：NCCL 的异步错误处理、checkpoint 原子写（写完临时文件再 rename，避免损坏）。
目标是把「平均无故障时间（MTTF）」和「平均恢复时间（MTTR）」一起压下来，让有效训练时间占比（good time）尽量高。

<sub>![追问](assets/badges/follow.svg)</sub> **怎么快速定位是哪个节点坏了？**  
**答：** ① **看 NCCL 日志**：NCCL 超时日志会打印超时的 rank、对应的 hostname 和通信操作，通常能直接指向可疑节点；② **看 DCGM 指标**：Xid 错误码、ECC 计数、GPU 是否掉线、温度/功耗是否异常（`dcgmi dmon`、`nvidia-smi -q`）；③ **看各 rank 的 step 时间分布**：谁一直慢，谁就是 straggler（可能是硬件降频、网络带宽低）；④ **看网络**：`ibstat`、`perfquery` 查端口错误计数、链路速率是否降级（比如从 400G 降到 200G）；⑤ 对可疑节点跑 **dcgmi diag** 做 GPU 自检、跑 **nccl-tests** 验证通信带宽；⑥ 确认后隔离（drain）并记录，让运维更换硬件。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么 NCCL 超时后整个训练就卡住不退出？**  
**答：** NCCL 默认行为是在某个 rank 通信超时后**等待其他 rank**（为了不破坏整个通信组），如果某个 rank 已经挂了、其他 rank 还在等它，就会出现「假死」——所有 GPU 都停在某个集合通信调用上，进程不退出、日志不再更新。这时要靠 **NCCL watchdog**（PyTorch 的 `TORCH_NCCL_ASYNC_ERROR_HANDLING` 或 `NCCL_ASYNC_ERROR_HANDLING`）在超时后主动 abort 进程、触发训练框架重启；也可以设置较短的 `NCCL_OP_TIMEOUT` 让超时更快暴露。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q84"></a>

### Q84. 【高频】GPU 集群调度（Slurm vs Kubernetes）有什么区别？Gang Scheduling 与拓扑感知调度怎么做？

**答：** 买了几千张 H100/B200 后，谁来决定「哪个任务跑在哪几台机器的哪几张卡上、挂了怎么拉起」？这就是集群调度器。业界两条主流路线：
① **Slurm（HPC 出身）**：轻量、吞吐极高、天生支持**整组分配（Gang）**、原生拓扑感知（`topology.conf` 直接写交换机树层级）、裸金属开销极低，几千节点调度延迟毫秒级。缺点是生态偏传统（容器化、微服务、弹性扩缩、在线推理服务编排弱），多租户配额和监控体系不如云原生完善。很多大模型预训练实验室仍偏爱 Slurm 跑超大规模训练。
② **Kubernetes + AI 调度扩展（Volcano / Kueue / KAI Scheduler / Ray）**：云原生统一底座，**训练与在线推理混部**、容器镜像、自动弹性、服务发现、可观测性（Prometheus/DCGM）生态无敌。但原生 K8s 调度器是**逐 Pod 调度**的，直接跑分布式训练会出大问题（比如 A 任务抢到 4 台、B 任务抢到 4 台，各自要 8 台，谁都跑不起来——资源死锁），所以必须叠加 **Gang Scheduling** 和 **Topology-Aware Scheduling**。

**Gang Scheduling（成组调度 / All-or-Nothing）**：把一个分布式训练任务的所有 Pod 封装成一个 PodGroup，设置 `minAvailable`（如 64 个节点）；调度器要么一次性给齐 64 个节点并同时绑定，要么一个都不给，彻底消除多任务互抢导致的死锁与空占 GPU。配合 **队列优先级 + 抢占（Preemption）+ 公平共享（Fair-share）**（如 Kueue/Volcano），保证高优预训练任务不被低优实验阻塞，又能把闲置卡填给离线评测或推理。

**拓扑感知调度（Topology-Aware Scheduling，TAS）**：分布式训练对网络层级极度敏感——同机 NVLink（900–1800GB/s） > 同机柜 NVL72 > 同叶交换机（Leaf/ToR Switch，1 跳 IB） > 跨脊交换机（Spine，多跳）。调度器必须读取节点拓扑标签（机柜、NVLink 域、IB Leaf 交换机），把一个任务的节点**尽量紧凑地塞进同一个 NVLink 域和同一个 Leaf 交换机下**，并按拓扑顺序分配 rank（见 Q19、Q76、Q77），否则跨脊流量冲突会把千卡 MFU 直接打掉 15%–30%。K8s 侧通过 **DRA（Dynamic Resource Allocation）** 精细描述 GPU/NVLink/NIC 亲和性，配合 **NVIDIA GPU Operator / Network Operator** 暴露设备拓扑。

<sub>![追问](assets/badges/follow.svg)</sub> **大规模集群里「训练 + 推理」混部（潮汐调度）怎么做才不互相影响？**  
**答：** 核心是**分时错峰 + 强隔离 + 快切换**：白天高峰期把弹性节点池划给在线推理（高优先级），夜间流量低谷把空闲推理节点缩容并归还给训练/离线批处理/RL rollout 池。关键难点在切换耗时：推理镜像与模型权重动辄几百 GB，需要用 **本地 NVMe 镜像/权重预热 + 分布式缓存（3FS/JuiceFS/P2P 分发）** 把切换时间压到分钟级，并用独立网络隔离或 QoS 防止训练的 RDMA 洪峰打爆在线推理的尾延迟。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **Ray 在 AI 集群里和 K8s/Slurm 是替代关系还是互补关系？**  
**答：** 互补，分层不同。K8s/Slurm 是**基础设施层的资源调度器**（管物理机、GPU 分配、队列、故障隔离、多租户）；Ray 是**应用/作业层的分布式执行引擎**（跑在 K8s/Slurm 分配好的节点之上），擅长异构、细粒度、动态任务编排——例如 RLHF/GRPO（verl/OpenRLHF）里把 rollout 引擎、reward 模型、沙箱和训练 worker 编排在同一个集群里做异步流水，或者做大规模数据清洗 pipeline。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="s9"></a>

## 九、Kernel 与 GPU 性能调优（Q85–Q95）

<a id="q85"></a>

### Q85. 【必考】GPU 硬件架构（SM、SRAM、L2、HBM）怎么影响 LLM 性能？H100、H200、B200 的算力与带宽拐点怎么算？

**答：** 写 kernel 和做容量/性能建模之前，脑子里必须有两张图：**计算单元**和**存储金字塔**。
① **计算架构**：一张 GPU 由上百个 **SM（Streaming Multiprocessor）** 组成（H100 SXM 有 132 个 SM），每个 SM 里包含普通的 **CUDA Core（标量/向量 ALU）**、做指数/倒数平方根的 **SFU（特殊函数单元）**，以及扛起 LLM 95% 以上算力的 **Tensor Core（矩阵乘加速单元）**。调度最小单位是 **Warp（32 线程，SIMT 锁步执行）**，Hopper 上 4 个 warp 组成一个 **Warpgroup（128 线程）** 驱动 WGMMA。
② **存储金字塔（从快到慢、从小到大）**：
- **Register / Blackwell TMEM**：约 256KB/SM，延迟 1 周期，速度最快；寄存器超用会 **spill 到本地内存（HBM）** 导致性能崩盘（Q88）。
- **Shared Memory / L1 Cache（片上 SRAM）**：H100 每 SM 可配置高达 228KB，全卡聚合带宽约 **33TB/s**（比 HBM 快 ~10 倍）——FlashAttention 和 GEMM tiling 的本质就是把反复读写的数据锁在 SRAM 里，少碰 HBM。
- **L2 Cache**：全卡共享（H100 50MB、B200 128MB），带宽约 12TB/s，常用于 L2 persistence 缓存小权重或做切块复用。
- **HBM（显存）**：容量大（80–192GB）但带宽相对算力极稀缺（3.35–8.0TB/s），是 decode 阶段和逐点算子的头号瓶颈。
- **卡间互联**：NVLink 4（900GB/s 双向）/ NVLink 5（1800GB/s 双向）负责机内/超节点 TP 与 EP，IB/RoCE（50–100GB/s 单口）负责跨机通信。

③ **H100 / H200 / B200 核心规格与 Roofline 拐点（SXM Dense 无稀疏）**：
- **H100 SXM**：80GB HBM3、**3.35TB/s** 带宽、BF16 **989 TFLOPS**、FP8 **1979 TFLOPS**、NVLink 900GB/s → BF16 拐点 $= 989 / 3.35 \approx 295\ \text{FLOP/Byte}$，FP8 拐点 $\approx 590$。
- **H200 SXM**：**141GB HBM3e**、**4.8TB/s** 带宽，算力与 H100 相同 → BF16 拐点降到 $989 / 4.8 \approx 206$（更省卡、decode 单步快约 43%）。
- **B200 SXM**：**192GB HBM3e**、**8.0TB/s** 带宽、BF16 约 **2250 TFLOPS**、FP8 **4500 TFLOPS**、FP4 **9000 TFLOPS**、NVLink 5 **1800GB/s** → BF16 拐点 $\approx 281$，FP8 拐点 $\approx 562$，FP4 拐点 $\approx 1125$。

<p align="center"><img src="assets/diagrams/q-gpu-hw.svg" alt="图：GPU 显存层次与 H100 / H200 / B200 规格及拐点对比" width="720"></p>

<sub>![追问](assets/badges/follow.svg)</sub> **算术强度拐点（Ridge Point）在面试估算里怎么直接用？**  
**答：** 记住一个万能推论：对线性层 $Y = X W$（BF16 权重每个占 2 字节，每个权重做 1 次乘加 = 2 FLOPs），处理 $B$ 个 token 时总计算量约 $2 B \cdot N$、读权重访存约 $2 N$ 字节，**算术强度正好约等于 $B$（batch token 数）**！因此 H100 BF16 拐点 295 意味着：decode 阶段 batch 至少要凑到约 **295 个 token**，线性层才从 memory-bound 变成 compute-bound；换成 FP8 权重（1 字节）后，算术强度变 $2B$，而 FP8 拐点是 590，仍需约 295 个 token 才能打满 FP8 算力。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么官方宣传 H100 BF16 是 1979 TFLOPS，而工程计算都按 989 TFLOPS 算？**  
**答：** 官方宣传的 1979 TFLOPS 是开启 **2:4 结构化稀疏（Structured Sparsity）** 后的理论峰值；目前主流大模型（Dense 和 MoE）的权重矩阵几乎都是稠密的，不满足 2:4 稀疏约束，所以工程算 MFU、算力上限和 Roofline 拐点一律按 **Dense 算力（989 TFLOPS）** 计算，写错口径会在面试里直接扣分（见 Q7）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q86"></a>

### Q86. 【必考】一个 CUDA kernel 的优化流程是什么？

**答：** 先把 GPU 的一个基本事实记住：GPU 是「很多个简单的计算单元（SM）+ 一套分层的存储（寄存器、shared memory、L2、HBM）」，性能要么卡在「算得不够快」（算力受限），要么卡在「数据搬得不够快」（带宽受限），要么卡在「线程不够多、延迟藏不住」。所以优化流程就是**先判断卡在哪，再对症下药**：
① **先算 roofline**：估算这个 kernel 的计算量（FLOPs）和访存量（Bytes），算算术强度 = FLOPs / Bytes，和硬件的拐点（峰值算力 / 峰值带宽，H100 约 $990\ \text{TFLOPS} / 3.35\ \text{TB/s} \approx 295$）比。低于拐点 → 带宽受限，优化方向是少读少写；高于拐点 → 算力受限，优化方向是用 tensor core、减少多余计算。
② **profile（先测量再动手）**：用 **nsys** 看整个程序的时间线（哪个 kernel 最耗时、kernel 之间有没有空泡、CPU 是否卡住）；用 **ncu（Nsight Compute）** 看单个 kernel 的指标：SOL（Speed Of Light，SM 算力利用率和 DRAM 带宽利用率各占峰值的百分比）、achieved occupancy、warp stall 原因（long scoreboard 等内存、barrier、math pipe、not selected）。
③ **对症优化**：带宽受限 → 合并访存（coalesced access，相邻线程读相邻地址）、向量化加载（float4/128 位）、减少读写次数（算子融合、用 shared memory 复用）、避免 register spill；算力受限 → 用 tensor core（把标量乘加换成 MMA 指令）、减少冗余计算、用更快的数学指令（exp2 近似、乘倒数代替除法）、提高 ILP；延迟受限 → 提高 occupancy（更多活跃 warp 隐藏延迟）、减少依赖链、软件流水（prefetch）。
④ **调参**：block 大小（128/256/512）、grid 大小、寄存器上限（`launch_bounds`）、循环展开（unroll）、shared memory 大小与 swizzle，很多框架用 autotune 自动搜。
⑤ **再 profile 验证**：确认改的确实是瓶颈（避免优化了一个只占 2% 时间的 kernel），然后迭代。
经验顺序：**先算法与数据布局，再访存，再指令级，最后微调参数**——数据布局改对了，往往比后面所有微调加起来收益都大。

<sub>![追问](assets/badges/follow.svg)</sub> **occupancy 越高越好吗？**  
**答：** 不一定。occupancy 是「SM 上实际活跃 warp 数 ÷ 最大可容纳 warp 数」，高 occupancy 的好处是能藏住内存延迟（一个 warp 等数据时切到另一个 warp 算）。但寄存器、shared memory 是 SM 上所有 warp 共享的：occupancy 越高，每个线程能分到的寄存器越少、每块能用的 shared memory 越小，可能导致 register spill 或没法用大 tile。有些高性能 kernel（大 tile GEMM、FlashAttention）故意用较低的 occupancy（比如 1–2 个 block/SM），把寄存器和 shared memory 都留给一个「大 tile」，换来更高的数据复用和更少的访存。所以要看 ncu 的 achieved occupancy 和 stall 原因一起判断，而不是盲目追高。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **ncu 的 SOL 指标怎么看？**  
**答：** SOL 有两个主要维度：**SM %**（算力管线利用率，包括 FMA、tensor、ALU 等）和 **DRAM %**（显存带宽利用率），都以峰值为 100%。如果 DRAM% 接近 80%–90% 而 SM% 低 → 带宽受限，去优化访存；如果 SM% 高而 DRAM% 低 → 算力受限，去优化指令（用 tensor core、减少非必要运算）；如果两个都低 → 有 stall（延迟没藏住）或者并行度不够（grid 太小、occupancy 低），看 stall 原因和 occupancy 分析。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q87"></a>

### Q87. 【高频】如何用 nsys 与 Nsight Compute 定位推理慢的原因？

**答：** 两个工具分工不同：**nsys（Nsight Systems）看「整体时间线」，ncu（Nsight Compute）看「单个 kernel 内部」**。
**nsys** 给出整个运行过程的时间线：CPU 线程在做什么、GPU 上每个 kernel 什么时候开始/结束、耗时多少、CUDA API 调用、NCCL 通信、内存拷贝、CPU-GPU 同步点。分析推理性能时：① 先看「GPU 时间线有没有空洞（gap）」——如果有大段空白，说明 GPU 在等 CPU（调度、Python、tokenizer、同步），是 CPU 瓶颈（Q46）；② 看「哪个 kernel 最耗时」——排序后找最大的几块（通常是大 GEMM、attention、norm）；③ 看「kernel 之间有没有同步点」、有没有意外的小 kernel 很多（launch 开销）；④ 看 NCCL 通信时间占比（PD 分离传 KV、EP all-to-all）；⑤ 看「一个 decode step 里 kernel 数」和总时长，和理论值对比。常用参数：`nsys profile -t cuda,nvtx,osrt --stats=true`。
**ncu** 给出单个 kernel 的详细指标：**SOL**（SM 算力利用率、DRAM 带宽利用率各占峰值多少）、**occupancy**（实际活跃 warp 比例）、**warp stall 原因**（long scoreboard 等内存、short scoreboard、barrier、math pipe throttle、not selected 等）、内存访问模式（合并度、bank conflict、L1/L2 命中率）、指令统计（tensor core 指令占比）、**roofline** 位置。分析单个 kernel：如果 DRAM 高 → 带宽受限，去优化访存；如果 SM 高 → 算力受限；如果都低 → 看 stall 原因和 occupancy。注意 ncu 采集开销大（会重放 kernel），通常用 `--kernel-name` 过滤、`--set full` 或 `--section` 选需要的部分，不要在完整长跑上全量采集。

<sub>![追问](assets/badges/follow.svg)</sub> **推理慢但 GPU 利用率看起来不低，怎么查？**  
**答：** 利用率是平均值，会掩盖很多问题：① 看每一步的时间构成，是不是被某个非 GEMM kernel 拖住（attention、norm、采样、tokenizer）；② 看 batch 内序列长度差异导致的 **padding 浪费**（很多 kernel 按最长序列算，短序列的算力白费）；③ 看是否频繁**抢占/重算**（Q44）；④ 看是否 CPU 与 GPU 的并行度不够（nsys 里 CPU 线程和 GPU 是否在重叠）；⑤ 看是否「算了很多没用的」——比如 MoE 的 padding、投机解码验证被拒绝、结构化输出 mask 的开销；⑥ 看是否被显存带宽限制但 SM 利用率看着不低（SOL 的 SM% 和 DRAM% 要一起看）。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **nsys 和 ncu 在推理场景怎么配合用？**  
**答：** 先用 nsys 找到「最值得优化的那 2–3 个 kernel」或「CPU 空泡」，再用 ncu 针对这些 kernel 做深入分析（SOL、stall、访存），改完再回到 nsys 看整体时间有没有下降。不要一上来就对所有 kernel 跑 ncu（慢且抓不住重点）；也不要只看单个 kernel 而忽略整体（一个 kernel 快 2 倍，但只占总时间 3%，没意义）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q88"></a>

### Q88. 【必考】warp divergence、bank conflict、register spill 是什么？怎么解决？

**答：** 这三个是 CUDA 编程里最经典的三个「性能杀手」，分别对应控制流、shared memory 和寄存器。
① **warp divergence（线程束分化）**：GPU 以 **warp（32 个线程）**为单位调度执行，同一个 warp 里的 32 个线程执行同一条指令。如果代码里有 `if (threadIdx.x < 16) { A } else { B }`，那么一半线程走 A、一半走 B，硬件没法同时执行两个分支，只能**先执行 A（B 的线程屏蔽）、再执行 B（A 的线程屏蔽）**，总时间是两条路径之和，算力浪费一半。解决办法：① 让分支按 warp 对齐（调整数据布局，让同一个 warp 的线程走同一分支，比如按 warp 而不是按线程分任务）；② 用**谓词执行或无分支写法**（`cond ? a : b` 编译成选择指令，两边都算但选结果，有时比分支快）；③ 把条件提到循环外或 kernel 外；④ 让任务划分时尽量让同 warp 的线程处理相似数据（如按长度排序后再分组）。
② **bank conflict（shared memory 存储体冲突）**：shared memory 被切成 **32 个 bank**（每个 bank 4 字节宽），同一个 warp 的 32 个线程如果同时访问**同一个 bank 的不同地址**，硬件只能串行处理（冲突的线程要排队），带宽成倍下降；访问同一地址则是广播、没问题。典型场景：按列访问一个二维数组（`smem[threadIdx.x][j]`，stride 是 32 的倍数时所有线程落到同一个 bank）。解决办法：① **加 padding**（把列数从 32 改成 33，`smem[32][33]`，让每行的 bank 偏移错开）；② **改变访问顺序**（让相邻线程访问相邻地址）；③ **swizzle**（按异或规则重排地址，GEMM/FlashAttention 里常用）；④ 用 `float4` 等宽向量访问提高效率。
③ **register spill（寄存器溢出）**：每个线程能用的寄存器有上限（通常 255 个），如果 kernel 里同时活跃的变量太多、或用了**动态索引的数组**（`arr[i]`，编译器无法把它放寄存器，只能放 local memory），寄存器不够就会**溢出到 local memory**——local memory 在 HBM/L1 里，延迟高、带宽低，性能骤降。解决办法：① 减少同时活跃的变量、缩小循环展开、拆成多个 kernel；② 用 `__launch_bounds__(threads, minBlocks)` 告诉编译器寄存器预算，让它重新分配；③ 大数组放 shared memory 而不是寄存器；④ 避免用运行期变量索引局部数组（用常量索引或展开）。

<sub>![追问](assets/badges/follow.svg)</sub> **怎么发现 register spill？**  
**答：** 编译时加 `--ptxas-options=-v`（nvcc）或 `-Xptxas -v`，会打印每个 kernel 的寄存器用量、spill stores / spill loads 字节数——只要看到非零的 spill，就说明寄存器不够。ncu 里可以看 local memory 的流量、以及 warp stall 原因里「long scoreboard」占比。另外 `cuobjdump`/`nvdisasm` 反汇编也能看到 local memory 的 load/store 指令。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **warp divergence 和 branch 是一回事吗？**  
**答：** 不是：有分支不一定分化（如果同一个 warp 的所有线程都走同一分支，就没有分化，只有一次执行）；只有**同一个 warp 内线程走向不同分支**时才分化。另外现代 GPU 有「独立线程调度（ITS）」，可以部分缓解分化，但最坏情况（32 个线程 32 条路）仍然串行。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q89"></a>

### Q89. 【高频】为什么 GEMM 要用 tensor core？MMA 的 tile 与 warp 怎么组织？

**答：** 先看普通 CUDA core 做矩阵乘：一个线程一次做一次 FMA（乘加），算力有限。**Tensor Core** 是 GPU 里专门做小矩阵乘加的硬件单元：一条 **MMA（Matrix Multiply-Accumulate）** 指令让一个 warp（或 warpgroup）一次算一个小矩阵块，比如 Ampere 上 FP16 的 `m16n8k16`（16×8 的输出、K=16，一次算 16×8×16 个乘加）、Hopper 上 `wgmma` 的 `m64nNk16`（warpgroup 级、直接从 shared memory 读描述符）、Blackwell 上 `tcgen05` 的更大异步 MMA。tensor core 的吞吐是 CUDA core 的**数倍到数十倍**（H100 BF16 稠密约 990 TFLOPS，FP32 CUDA core 只有约 67 TFLOPS），而 GEMM 的计算密度（FLOPs/Byte）很高，正好喂得饱 tensor core——所以大模型的矩阵乘（Linear、attention 的 QK^T 和 PV）都用 tensor core。
**组织方式**（以经典 GEMM 为例）：① 把输出矩阵 C 切成 **block tile**（如 $128 \times 128$），每个 block 负责一块，分给一个 thread block；② block 内再把 tile 切成 **warp tile**（如 $64 \times 64$），每个 warp 负责一块，用 MMA 指令算自己那一小片（warp 内 32 个线程按 MMA 规定的布局分工）；③ 数据搬运：A、B 从全局内存分块读入 **shared memory**（沿 K 维分块，每块 $K_{\text{tile}}$），用 **double buffer + 异步拷贝（cp.async / TMA）** 把下一块的加载和当前块的计算重叠；④ shared memory 用 **swizzle** 避免 bank conflict；⑤ 累加结果放在**寄存器**里（MMA 的累加器），最后 **epilogue** 写回全局内存，epilogue 里可以顺便融合 bias、激活函数、量化缩放。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 GEMM 的 K 维要分块？**  
**答：** 因为 shared memory 容量有限（比如 228KB/SM），装不下完整 K 维的 A、B 块；所以沿 K 维切成小块（如 K_tile=64），每块搬进 shared memory 算完 MMA 就把结果累加到寄存器，再搬下一块，流式累加出最终结果。分块大小的权衡：太小 → 每次搬的数据少、带宽与指令开销占比高、流水不饱；太大 → shared memory 放不下、occupancy 降低（甚至放不下两个 buffer 做双缓冲）。配合双缓冲（一边算当前块、一边预取下一块），才能把 HBM 的延迟藏起来。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么 tensor core 要求数据布局和维度对齐？**  
**答：** 因为 MMA 指令是硬件定死的：它期望 A、B 的操作数在寄存器/shared memory 里按特定顺序排列，维度是特定值的倍数（如 K 是 16 的倍数、M/N 对齐 8/16）。如果矩阵维度不满足，就要 padding 到对齐（浪费算力）；如果布局不对，就要在 shared memory/寄存器里重排（额外指令）。这也是为什么「形状不规则」的算子（小 batch、变长序列、MoE 的小 GEMM）很难打满 tensor core，以及为什么 4-bit 量化 kernel 对打包格式那么敏感（Q58）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q90"></a>

### Q90. 【必考】FlashAttention 在 kernel 层面的优化点有哪些？

**答：** FlashAttention 的算法思想（分块 + online softmax，见 Q32）落到 kernel 实现上，有一整套工程优化：
① **分块（tiling）与存储层级利用**：把 Q 的一小块（如 64 或 128 行）常驻在寄存器/SRAM，沿着 K、V 分块流式读入 shared memory，在片上算完部分结果直接累加到输出，**从不把 $s \times s$ 的分数矩阵写回 HBM**——这是它快的根本原因（省掉 $O(s^2)$ 的访存）。
② **online softmax**：维护每行的 running max $m$、running sum $l$ 和输出累加 $O$，来新块时用 $\exp(m - m_{\text{new}})$ 缩放旧累加，保证数值稳定（不会 exp 溢出）且只做一趟。
③ **反向不存中间矩阵**：只保存每行的 $m$ 和 $l$（ $O(s)$ 大小），反向时用 Q、K 重算块内的 $P$，用少量重算换掉 $O(s^2)$ 的显存和访存。
④ **causal mask 跳过上三角块**：因果注意力里，位置 $i$ 只看 $j \le i$，所以块级上三角（整块都在对角线右上方）直接跳过不算，计算量省一半，而且跳过的块连读都不用读。
⑤ **访存优化**：shared memory 用 **swizzle** 避免 bank conflict、**128 位向量化加载**、用 **async copy（cp.async）/ TMA** 异步搬运、double buffer 流水。
⑥ **warp 分工与流水（Hopper）**：warp specialization——一部分 warp 当生产者做 TMA 搬运、一部分当消费者做 WGMMA 矩阵乘、softmax 与 MMA 交错重叠，让搬运、计算、softmax 三者并行（Q94）。
⑦ **指令级优化**：用 `exp2`（乘以 $\log_2 e$ 后算 2 的幂）代替 `exp`（硬件有快速 exp2 指令）、把除法改成乘倒数、减少非矩阵乘的指令数、用 fp32 累加保证精度。

<sub>![追问](assets/badges/follow.svg)</sub> **FlashAttention 的反向为什么重算而不存 P？**  
**答：** $P$ 是 $s \times s$ 的注意力概率矩阵，存下来显存是 $O(s^2)$（8K 序列就是约 6700 万个元素），而且写回 HBM、再读出来都要大量带宽。而重算只需要用保存的 $m$、 $l$ 和 Q、K 在块内重新算一遍 $\exp(QK^T - m)$，多花的 FLOPs 远小于省下的显存和 HBM 访存——GPU 算力远比带宽充裕，所以重算反而更快。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **FlashAttention 的 kernel 里为什么用 exp2 而不是 exp？**  
**答：** 因为 softmax 里是 $\exp(x) = 2^{x \log_2 e}$，把 $\log_2 e$ 乘进 Q 的缩放里（或直接对分数乘），就可以用硬件的 `exp2` 指令（一条快速特殊函数指令，吞吐比 exp 高、延迟低），这是很典型的「用数学等价变换换硬件指令」的优化。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q91"></a>

### Q91. 【高频】推理中 attention kernel 的优化点有哪些？

**答：** 先分清 prefill 和 decode：prefill 的 attention 是大矩阵、可以用 FlashAttention 那套（算力受限，Q32、Q90）；**decode 的 attention 是「每个 query 读全部 KV」**，一个 query（或一个 batch 的 query）要和长度为 $s$ 的所有历史 KV 做点积，**访存量正比于 $s$、计算量也正比于 $s$，但每读一个 KV 元素只做很少的计算**，是典型的**带宽受限**算子。所以 decode attention 的优化围绕「**少读、快读、并行度**」：
① **GQA / MQA / MLA**：让多个 Q 头共享 KV（读一次 KV 给多个 Q 头用），或把 KV 压成 latent（MLA），从源头减少要读的数据量（Q31）。
② **split-KV（FlashDecoding / FlashInfer 的 decode 方案）**：decode 时 batch 小、序列长，如果只按 batch 和头并行，GPU 的 SM 根本用不满（比如 batch=1、32 个头，只有 32 个并行单位）。split-KV 把长序列的 KV 切成多段，分给多个 thread block 并行算各自的部分注意力（online softmax 的局部 $m$、 $l$、 $O$），最后再做一个 reduction 合并。这样并行度从「batch × 头数」放大到「batch × 头数 × KV 段数」，能把 GPU 填满。
③ **Paged KV 的按块 gather**：KV 存在不连续的 block 里，kernel 内按 block table 解析地址、逐块读入（vLLM 的 paged attention kernel、FlashInfer 的 page attention）。
④ **KV 量化**：FP8/INT4 让读取字节减半/减四分之三，带宽受限下直接提速。
⑤ **MLA 专用 kernel**：FlashMLA 用权重吸收后的 Q 直接和 576 维 latent 算，不需要展开 K、V（Q34）。
⑥ **warp 级优化**：每个 warp 负责一段 KV，寄存器里累加，用 exp2、向量化加载、shared memory 缓存；对 GQA 让一个 KV 块服务多个 Q 头。
⑦ **与其他 kernel 融合/减少 launch**：decode 一步里 attention 只是其中一环，减少 launch 与 CPU 开销同样重要（CUDA Graph、算子融合）。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 decode attention 的 batch 大了反而好优化？**  
**答：** batch 大时，同一个 KV 块可以被 batch 里多个 query（尤其是 GQA 下多个头）复用，KV 读取量被摊薄，算术强度上升，从带宽受限逐渐转向算力受限，这时 tensor core 和分块就能发挥效率；batch 小时只能靠 split-KV 把并行度做上去，但 KV 读取的带宽上限还在，所以小 batch 的 decode 本质上是「读 KV 的带宽决定速度」。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **split-KV 的 reduction 怎么做？**  
**答：** 每个 split 算出自己那段的局部最大值 $m_i$、局部归一化分母 $l_i$ 和局部输出 $O_i$；合并时先取全局最大值 $m = \max_i m_i$，然后 $l = \sum_i l_i \cdot \exp(m_i - m)$， $O = \sum_i O_i \cdot \exp(m_i - m) / l$。这和 online softmax 合并两个块的公式一样，是结合律的体现。实现上可以用一个轻量 reduction kernel，或让最后一个完成的 block 顺手做（atomic 计数）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q92"></a>

### Q92. 【高频】算子融合的收益如何估算？举一个 LLM 中的例子。

**答：** 先理解为什么融合能加速：很多 LLM 里的逐点（element-wise）算子，比如 LayerNorm、SiLU、残差加、dropout，**计算量很小但访存量很大**——每个算子都要把张量从 HBM 读进来、算一下、写回去，下一个算子再读一遍、写一遍。这些算子都是**带宽受限**的，时间几乎全花在搬运上。**算子融合**就是把多个逐点算子合成一个 kernel：读一次输入、在寄存器/shared memory 里连续做完所有计算、写一次输出，把中间结果留在寄存器里不落 HBM。收益估算很直接：如果融合前的访存是 $M_{\text{before}}$ 字节、融合后是 $M_{\text{after}}$ 字节，带宽是 $B$，那么省下的时间约 $t_{\text{save}} \approx (M_{\text{before}} - M_{\text{after}}) / B$，新耗时 $t_{\text{after}} = t_{\text{before}} - t_{\text{save}}$。举个 LLM 的例子：**RMSNorm + 残差加 + 量化** 三个操作原本各读一次写一次，融合后一次读、一次写，访存减少 2/3；**SwiGLU**（`silu(gate) * up`）把 silu 和 mul 融合成一个 kernel，省掉中间激活的读写；**GEMM + bias + 激活** 在 GEMM 的 epilogue 里直接做完，不额外读写输出；**decode 的 QKV 投影融合**减少 kernel launch 次数（decode 小 batch 时 launch 开销占比高）。

<sub>![追问](assets/badges/follow.svg)</sub> **融合的风险是什么？**  
**答：** ① **资源占用上升**：融合后单 kernel 要用的寄存器、shared memory 变多，occupancy 可能下降，反而变慢；② **tile 不匹配**：不同算子对线程布局、tile 大小的要求不同（比如 GEMM 用 tensor core 的 tile 布局，逐点算子用线性布局），强行融合可能需要重排数据或降低 tensor core 利用率；③ **实现复杂、难维护**：融合 kernel 写起来复杂，改一个算子要动整个 kernel；④ **精度/数值**：融合后的累加顺序、中间精度可能和分开算不同，要验证；⑤ **收益不匹配**：如果某个算子本身是算力受限（不是带宽受限），融合省访存对它没用。所以每个融合都要实测收益，不是融得越多越好。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **torch.compile 是怎么自动做融合的？**  
**答：** 它的流程是：Dynamo 抓取 Python 层的计算图 → 在图上做优化（常量折叠、死代码消除、算子分解）→ Inductor 后端把逐点算子**融合**成 Triton kernel（把一串 element-wise 操作合成一个 kernel 的循环）、把矩阵乘交给 cuBLAS/CUTLASS → 生成代码并缓存。所以 torch.compile 对「一串逐点算子」的融合效果很好（比如 norm + 激活 + 残差），但对需要精细 warp 分工的复杂算子（attention）通常还是调用现成的手写 kernel。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q93"></a>

### Q93. 【高频】torch.compile 与 Triton 在 LLM 中怎么用？有哪些坑？

**答：** **torch.compile** 是 PyTorch 的图编译工具：用 TorchDynamo 在 Python 执行时**抓取计算图**（把一系列 PyTorch 操作记录成图），后端 TorchInductor 把图编译成高效的 Triton kernel（自动做算子融合、内存规划）或调用 cuBLAS/CUTLASS。在 LLM 里常用于：训练时加速（融合 norm/激活/残差、减少 launch）、prefill 阶段的逐点算子融合、以及减少 Python 开销。**Triton** 是 OpenAI 出的 GPU kernel 编程语言（Python DSL）：用「块（block）编程」的思维写 kernel（比如 `tl.load`、`tl.dot`、`tl.store`，按 tile 处理），不用写 CUDA C++，支持自动调优（autotune），开发效率高、跨 NVIDIA/AMD 后端。在 LLM 里常用于：自定义 fused 算子（RMSNorm、SwiGLU、RoPE、量化反量化）、attention kernel（FlashAttention 的 Triton 实现、vLLM 的 paged attention）、MoE 的 grouped GEMM、以及快速实验新算法。
**坑**：① **graph break（图断裂）**：遇到数据依赖的控制流（`if tensor.item() > 0`）、`.item()`、`print`、不支持的算子、某些 Python 副作用，Dynamo 就会在这里断开图，变成分段编译，融合效果大打折扣；② **动态 shape 重编译**：输入长度/batch 变化会触发重新编译（编译很慢，几秒到几十秒），要用 `dynamic=True`、`mark_dynamic` 或限制 shape 范围（vLLM 用 shape 分桶）；③ **编译时间长**：首次调用延迟高，服务冷启动慢；④ **精度**：融合后 fp32 累加、数学等价性、`fast_math` 可能改变结果，要验证；⑤ **分布式兼容**：FSDP/TP 的自定义通信算子、量化算子需要注册 fake/meta 实现（让 Dynamo 知道输出 shape/dtype），否则图断；⑥ **decode 小 kernel 收益有限**：decode 每步 kernel 已经很小，torch.compile 的融合收益不如 CUDA Graph 明显，要配合使用。

<sub>![追问](assets/badges/follow.svg)</sub> **Triton 和手写 CUDA 差多少？**  
**答：** 多数算子 Triton 能达到手写 CUDA 的 80%–95%：简单算子（逐点、reduction、norm）接近；复杂算子（需要精细 warp 分工、TMA、WGMMA、persistent kernel、复杂 shared memory 布局的）差距明显，可能只有 50%–70% 甚至更低。所以生产里常见分工：**Triton 做快速迭代、中低复杂度算子、以及需要跨平台（NVIDIA + AMD）的算子；CUTLASS/CuTe 或手写 CUDA 做核心 GEMM、FlashAttention 这类极致性能算子**。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **torch.compile 和 CUDA Graph 能一起用吗？**  
**答：** 可以，而且常见：torch.compile 负责「把图里的算子融合成更少、更快的 kernel」，CUDA Graph 负责「把这些 kernel 的 launch 合成一次 replay」。一般先 compile 再捕获 CUDA Graph（顺序反了不行）；注意捕获时 shape 必须固定（按 batch 分桶），且图里不能有动态分配。vLLM V1 就是 compile + piecewise CUDA Graph 的组合。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q94"></a>

### Q94. 【进阶】persistent kernel 与 warp specialization 是什么？

**答：** 这两个都是 Hopper/Blackwell 时代「把 GPU 榨干」的关键写法，核心是**减少开销、让不同类型的硬件单元同时干活**。
**persistent kernel（常驻 kernel）**：普通 kernel 是「一个 grid 里有很多 block，每个 block 干一小块活，干完就退出」，如果任务有很多小 tile，就要启动很多次 kernel（launch 开销），而且 block 之间的调度、tile 之间的数据复用都不好做。persistent kernel 让**固定数量（通常等于 SM 数 × 每 SM 的 block 数）的 block 常驻在 SM 上**，每个 block 用循环不断领取下一个 tile 来做（类似线程池里的 worker 不断领任务），直到所有 tile 做完才退出。好处：① 一次 launch 搞定所有 tile，省掉 launch 开销；② 可以在 tile 之间做流水线（算当前 tile 时预取下一个 tile 的数据）和跨 tile 同步（grid 级 barrier，比如 split-K 的 reduction）；③ 更好地控制 SM 上的资源分配。典型例子：CUTLASS 的 persistent GEMM、DeepGEMM、FlashAttention-3 的调度、decode 小 kernel 的合并（把多步小 kernel 合成一个常驻 kernel，减少 launch）。
**warp specialization（线程束分工）**：一个 thread block 里的 warp 分成不同**角色**：**生产者（producer）** 专门用 TMA 异步把数据从 HBM 搬到 shared memory；**消费者（consumer）** 专门用 WGMMA（或 tcgen05）做矩阵乘；**epilogue warp** 专门做写回或归约。各角色之间用 **mbarrier（异步屏障）** 做流水同步（生产者填好一块 buffer 就通知消费者，消费者算完就通知生产者可以复用）。这样搬运、计算、写回三条流水线**真正并行**，硬件单元（TMA 引擎、Tensor Core、CUDA core）各干各的，而不是像传统 kernel 那样所有 warp 同步地「搬完再算、算完再搬」。

<sub>![追问](assets/badges/follow.svg)</sub> **persistent kernel 的缺点？**  
**答：** ① 实现复杂：要自己管理任务分配（原子计数器/静态划分）、跨 tile 的流水与同步，容易写出死锁或竞争；② 负载均衡敏感：如果每个 block 分到的 tile 计算量不均匀（比如变长序列、稀疏专家），会出现有的 block 干完空等、有的还在忙；③ 绑死 SM 数量与资源预算，换 GPU 型号要重新调参；④ 调试困难。所以一般用 CUTLASS/CuTe 这类封装好的库，而不是手写。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **mbarrier 是什么？为什么不用普通的 __syncthreads()？**  
**答：** `__syncthreads()` 是整个 block 所有线程的同步屏障，它要求**所有**线程都到达才能继续，而且不能区分「谁在等谁」；而在 warp specialization 里，生产者 warp 和消费者 warp 是**异步流水**的：消费者只需要等「这一块数据搬好了」就可以开始算，不需要等生产者把后面所有块都搬完；生产者只需要等「这一块 buffer 被消费者用完了」就可以复用。**mbarrier** 是 Hopper 引入的异步事务屏障：可以指定「等多少个线程到达」或「等多少个异步事务（比如 TMA 的字节数）完成」，支持 arrive/wait 分离、支持多阶段流水，正好适合这种生产者-消费者的细粒度同步，比全局 `__syncthreads()` 灵活得多、开销也小。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q95"></a>

### Q95. 【加分】Hopper/Blackwell 的 TMA、wgmma/tcgen05、cluster 是什么？写 kernel 时怎么用？

**答：** 这四个是新一代 GPU 上写高性能 kernel 的核心硬件特性：
① **TMA（Tensor Memory Accelerator，Hopper 引入）**：一个专门的**异步批量拷贝引擎**。传统做法是用线程算地址、用 `cp.async` 一块块把数据从 HBM 搬到 shared memory，既占线程又占寄存器；TMA 只要**一条指令**就能把全局内存里的一个 1D–5D 张量块（带 stride、带 swizzle）搬到 shared memory，由硬件在后台完成，完成后用 mbarrier 通知。省掉了地址计算和线程搬运的开销，还能自动做 swizzle（避免 bank conflict）。
② **wgmma（Hopper）**：warpgroup 级的异步矩阵乘指令（一个 warpgroup = 4 个 warp = 128 线程），形状如 `m64nNk16`，操作数可以直接从 shared memory 用描述符读取（不需要先 load 到寄存器），异步执行、用 mbarrier 等待完成。比 Ampere 的 `mma` 指令粒度更大、更省寄存器、吞吐更高。
③ **tcgen05（Blackwell）**：第五代 Tensor Core 的指令集，配合新增的 **TMEM（Tensor Memory，张量内存）** 做更大的异步 MMA（比如 128×256 的 tile），吞吐约为 Hopper 的两倍，还支持微缩放的 FP4/FP6/FP8。写法和 wgmma 类似，但操作数/累加器在 TMEM 里，需要管理 TMEM 的分配与生命周期。
④ **cluster（thread block cluster，Hopper 引入）**：多个 thread block 组成一个 cluster（比如 2/4/8 个 block），cluster 内的 block 可以**互相访问对方的 shared memory**（DSMEM，distributed shared memory）、做 cluster 级同步（`cluster.sync()`）、协作完成一个大的 tile（比如一个 128×256 的 GEMM tile 拆给 2 个 block，各算一半、共享 A 或 B 的加载）。这能把一个「大 tile」的并行度做得更大、数据复用更好。
写法：典型结构就是 **warp specialization 的流水线**——TMA 做生产者（异步搬数据到 shared memory）、wgmma/tcgen05 做消费者（异步矩阵乘）、mbarrier 做流水同步、cluster 用来做跨 block 的 tile 协作。这套东西封装在 **CUTLASS / CuTe** 里，实际写 kernel 多半是用 CUTLASS 的模板或 CuTe 的 DSL，而不是从零手写 PTX。

<sub>![追问](assets/badges/follow.svg)</sub> **这些特性为什么让写 kernel 更难？**  
**答：** ① **异步与多角色**：要自己管理 mbarrier、流水深度（几级缓冲）、各角色之间的依赖，写错了就是数据竞争或挂死（deadlock）；② **内存布局复杂**：shared memory 的 swizzle、TMA 的描述符、TMEM 的分配都要精确配置，一个 stride 错就结果全错；③ **生命周期管理**：TMEM、cluster 的 DSMEM、mbarrier 都要按硬件规则分配/释放；④ **调试困难**：异步 kernel 出问题往往表现为「偶尔结果不对」或「卡住」，printf 和普通调试器不好用，要靠 compute-sanitizer、cuda-gdb、以及最小复现；⑤ **强绑定架构**：Hopper 的代码不能在 Ampere 上跑，Blackwell 又换了一套。所以生产上大多用 CUTLASS/CuTe/DeepGEMM 这类封装好的库，自己只在必要时改。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **cluster 和普通 block 有什么区别？**  
**答：** 普通 block 之间**不能**互相访问 shared memory，只能通过全局内存通信（慢）；cluster 里的 block 在同一个 GPC 上，可以用 DSMEM 直接读写彼此的 shared memory、用 cluster 级 barrier 同步，所以可以把一个大的计算 tile 拆给多个 block 协作（比如共同加载一份数据、各自算一部分），提高数据复用和并行度。代价是 cluster 大小受硬件限制（最多 8 或 16 个 block），且需要按 cluster 的维度来分配 grid。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="s10"></a>

## 十、前沿热点与工程实践（Q96–Q106）

<a id="q96"></a>

### Q96. 【必考】PD 分离是什么？为什么火？有哪些实现？

**答：** 先回顾 Q21 的结论：prefill 是**算力受限**（一次处理整段 prompt，矩阵乘大、算术强度高），decode 是**带宽受限**（每步只生成 1 个 token，要把全部权重和 KV 读一遍）。在传统部署里，两类请求混在同一个池子里、同一批 GPU 上跑，会出现三个问题：① 一个长 prompt 的 prefill 会占满这一拍的计算，让正在 decode 的请求 TPOT 突然拉高（尾延迟抖动）；② 两类任务的最优并行配置不同（prefill 适合大 batch、TP 吃算力，decode 适合大 batch 摊薄权重读取、对小延迟敏感）；③ 流量里 prompt 长度和输出长度的比例会变，混在一起没法分别扩缩容。
**PD 分离（Prefill-Decode Disaggregation）** 就是把推理拆成两个独立的池子：**prefill 池**专门做 prefill，算完把 KV Cache 通过 RDMA/NVLink 传给 **decode 池**，decode 池专门做逐 token 生成。为什么火：① 两者资源需求相反，拆开后互不干扰，TTFT 和 TPOT 都更稳；② 可以各自独立扩缩（prompt 长就扩 prefill 池，输出长就扩 decode 池）；③ 适合负载差异大的场景（长输入短输出、长输出短输入）；④ 大模型下 KV 很大、prefill 和 decode 的显存/算力需求差异更明显，收益更大。
实现：vLLM V1 通过 **NIXL / llm-d** 落地生产级 PD 分离、SGLang 的 PD 分离（原生支持 Mooncake / NIXL 传输后端）、TensorRT-LLM 的 disaggregated serving、NVIDIA **Dynamo**（统一编排框架，含 PD 分离、KV 路由、动态配比与 KV 池化）、以及 Kimi 的 **Mooncake**（以 KV 为中心的架构：把 KV 做成可共享的池、用传输引擎搬、按缓存命中做路由）。

<p align="center"><img src="assets/diagrams/q87-pd.svg" alt="图：PD 分离架构" width="720"></p>

<sub>![追问](assets/badges/follow.svg)</sub> **PD 分离的代价是什么？**  
**答：** ① **KV 传输开销**：每请求的 KV 要从 prefill 传到 decode，带宽和延迟要算清楚（Q51 的例子：8K 输入约 2.68GB、200Gb/s 下约 130ms）；长输入短输出时传输时间占比高，可能得不偿失；② **两套池的调度与配比**：prefill 池和 decode 池的大小比例要按负载动态调，配比不对会一边排队一边空闲；③ **故障域变大**：任一池故障或网络抖动都影响全链路，需要容错与重试；④ **额外显存与网络资源**：需要 KV 中转缓冲、多网卡；⑤ 短请求多时传输开销占比高，PD 分离不一定划算。所以很多团队先上「混部 + chunked prefill + 前缀缓存」，等规模大了、长上下文多了再上 PD 分离。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **PD 分离和 chunked prefill 是什么关系？**  
**答：** 两者都解决「长 prefill 拖累 decode」的问题，但思路不同：chunked prefill 是在**同一个池子、同一批 GPU** 上把长 prefill 切成小块和 decode 混着算，缓解干扰但两者仍共享资源；PD 分离是**物理上拆到不同 GPU/节点**，彻底隔离，代价是 KV 传输。实践中可以组合：prefill 池内部用 chunked prefill 提高吞吐，decode 池专注 decode，两个池之间传 KV。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q97"></a>

### Q97. 【高频】RLHF 与 GRPO 的 infra 架构是什么？

**答：** 先理解 RL 训练在做什么：我们有一个**策略模型（actor）**，让它对每个 prompt 生成回答（**rollout，采样**），然后用**奖励（reward）**给回答打分，再根据分数调整策略参数——「好的回答多做、差的少做」。和普通预训练（固定数据、只算 loss 反传）不同，RL 是「**采样 → 打分 → 更新 → 再采样**」的闭环，对 infra 的要求高得多。
典型闭环：① **rollout（采样）**：actor 在推理引擎上对每个 prompt 生成回答（可能每个 prompt 采多条）；② **打分**：用奖励模型（reward model）或规则/验证器（如数学题答案对错、代码是否通过测试）打分；③ **算优势（advantage）**：衡量这个回答比「平均」好多少；④ **训练更新**：在训练引擎上算策略梯度、更新参数（PPO 还要 critic 模型估价值、KL 惩罚约束不要偏离太远、clip 限制更新幅度）；⑤ **同步权重**：把新参数同步回 rollout 引擎，开始下一轮。
**GRPO（Group Relative Policy Optimization，DeepSeek 提出）** 的改进：**去掉 critic 模型**。做法是同一个 prompt 采一组 $G$ 个回答（如 8–16 条），用**组内相对奖励**当优势： $A_i = (r_i - \text{mean}) / \text{std}$（这个回答比组内平均好多少、按标准差归一化），不需要 critic 去估计「这个状态值多少」。好处：省掉 critic 的显存和计算（critic 通常和 actor 一样大），训练更省、更稳定，是 DeepSeek-R1 等推理模型的主流算法。
**工程形态**：① **colocate（同机复用）**：训练引擎和 rollout 引擎共用同一批 GPU，分时切换（一段时间采样、一段时间训练），权重同步走 NVLink 或 CPU 内存，省 GPU 但切换有开销；② **分离部署**：rollout 池和训练池各自独立，权重经 RDMA 广播给 rollout 池，吞吐高但通信多、GPU 多；③ **编排框架**：verl（字节）、OpenRLHF、TRL、NeMo-RL 等负责把采样、打分、训练、权重同步编排成流水线，并做 off-policy 容忍（用稍旧的策略采样数据训练，提高吞吐）。

<p align="center"><img src="assets/diagrams/q88-grpo.svg" alt="图：GRPO 的强化学习训练闭环" width="720"></p>

<sub>![追问](assets/badges/follow.svg)</sub> **GRPO 的 rollout 为什么是瓶颈？**  
**答：** ① **生成量巨大**：每个 prompt 要采 $G$ 条（8–16 条）回答，而且推理模型的回答（长思维链 CoT）越来越长，可达几万 token，rollout 的总 token 量远大于训练阶段要处理的 token 量；② **长尾**：一组里只要有一条超长回答，整组都要等它生成完才能算优势，长尾样本严重拖慢；③ **自回归生成本质慢**：decode 是带宽受限的逐 token 生成，采样吞吐有限。经验上 rollout 可能占 RL 总时间的 70% 以上。工程手段：partial rollout（不等待整组完成，边生成边进入训练）、长度分桶、动态采样（先采短的、难的再补采）、把 rollout 和训练并行（异步 off-policy）、用推理优化（前缀缓存、chunked prefill、投机解码）加速采样。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么 RL 训练需要「权重同步」？**  
**答：** 因为 rollout 用的策略模型必须和正在训练的策略模型一致（或至少不能差太多，否则 off-policy 太严重、训练不稳定）。训练更新完参数后，要把新权重从训练引擎（可能是 FSDP/ZeRO 分片的）转换成推理引擎能加载的格式（TP/EP 切分的、量化或 FP8 的），再广播到所有 rollout 实例。这一步涉及格式转换、跨卡/跨机传输、以及切换时机（要等在跑的 rollout 完成或中途打断），是 RL infra 里很麻烦的一环。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q98"></a>

### Q98. 【高频】Agentic RL 与工具调用训练对 infra 有什么要求？

**答：** 先理解 Agentic RL：普通 RL 是「一个 prompt → 一段回答 → 打分」，Agentic RL 是「一个任务 → 模型在多轮环境里**调用工具**（搜索、代码执行、数据库查询、API）、读结果、再决策 → 最后完成任务 → 打分」。轨迹长（几十到几百步）、环境异构（每个工具是一个外部服务）、状态复杂（环境有状态、工具返回不确定）。
对 infra 的要求：① **高并发环境**：每个 rollout 要跑几十到几百次工具调用，环境服务（沙箱、工具 API）必须能横向扩展、低延迟，否则 GPU 在等工具；② **沙箱隔离**：执行模型生成的代码必须有强隔离（微虚拟机/用户态内核，见 Q105）、快速快照恢复、资源配额（CPU/内存/磁盘/网络）；③ **长轨迹与部分回滚**：多轮交互中途失败（超时、工具报错、沙箱挂了）要能续跑或丢弃部分轨迹，不能整条重来；④ **信用分配**：一条轨迹几百步，哪一步做对了/做错了？常见做法是只在关键轮次算 loss、或用 turn-level 优势、或给最终结果一个统一奖励再分摊；⑤ **环境确定性**：工具返回的内容会变（搜索结果、时间），要记录环境状态、支持复现（固定种子、录制回放）；⑥ **调度解耦**：rollout worker（跑模型）和训练 worker 解耦，环境慢时不阻塞训练（异步、off-policy 容忍陈旧度）；⑦ **成本**：沙箱和工具调用本身要花钱（搜索 API、代码执行），需要预算控制。框架上 verl、rLLM、Agent-R1、AWorld 等都在做这类编排。

<sub>![追问](assets/badges/follow.svg)</sub> **工具调用的延迟怎么藏？**  
**答：** ① **异步并发**：同时跑很多个 rollout 的环境调用（不是等一个完成再下一个），把环境的等待时间用其他 rollout 的计算填满；② **与模型生成重叠**：模型在生成下一步时，别的 rollout 的工具调用在后台跑；③ **按环境延迟分池调度**：慢环境（如代码编译、网页访问）单独分池，避免拖慢快环境；④ **沙箱快照复用**：预热镜像 + 内存快照，把冷启动压到毫秒级；⑤ **训练侧容忍陈旧**：off-policy 训练允许用稍旧策略采的数据，避免等最慢的环境。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么 Agentic RL 比普通 RL 难这么多？**  
**答：** 普通 RL 的「环境」只是「模型生成文本 + 奖励模型打分」，全部在 GPU 内部完成、可控可复现；Agentic RL 把环境搬到了外部（沙箱、工具服务、网络），引入了**延迟、不确定性、状态、故障**四个新维度，而且轨迹更长（几百步）、信用分配更难、采样成本更高。本质是从「GPU 计算问题」变成了「分布式系统 + 环境编排问题」。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q99"></a>

### Q99. 【高频】推理时扩展（test-time scaling、长 CoT）对系统提出什么挑战？

**答：** 推理时扩展（test-time scaling）是指**不在训练时加参数，而是在推理时花更多算力**来提升效果：让模型写更长的思维链（long CoT，输出几万 token）、或者采多条答案做 best-of-N / 多数投票、或者做树搜索（MCTS / beam search）、或者自我验证反复修改。代表是 OpenAI o1/o3、DeepSeek-R1 这类推理模型。
对系统的挑战：① **decode 占比压倒 prefill**：输出从几百 token 涨到几万，decode 时间线性增长，KV 也线性增长，单请求成本与显存都大幅上升，优化重点从 prefill 转向 decode 的带宽、KV 读取和投机解码；② **长输出下 TPOT SLO 难保**：几万 token 的生成要几十秒到几分钟，需要更细的调度、抢占策略、以及流式输出和超时取消；③ **并行采样要共享前缀**：best-of-N、多数投票要同时采 N 条，它们共享同一个 prompt 的 KV，需要前缀缓存 + 并行采样（parallel sampling）、树状注意力（tree attention）把共享前缀只算一次；④ **显存压力**：长 KV 要量化（FP8）、offload、稀疏注意力（DSA/NSA）、或线性注意力混合架构；⑤ **计费与限流**：按 token 计费，要支持中途取消、超时、预算上限；⑥ **验证与打分也要算力**：自我验证、奖励模型打分、代码执行都需要额外资源。本质是把「一次生成」变成「多次采样 + 验证」的吞吐问题。

<sub>![追问](assets/badges/follow.svg)</sub> **长 CoT 为什么对投机解码不友好？**  
**答：** 投机解码依赖草稿模型能猜中目标模型的下一个 token（接受率 $\alpha$）。长 CoT 里模型经常在推理链上自我纠错、回溯、换思路（「等等，我再检查一下…」），这些转折很难被草稿模型预测，接受率下降、加速比打折。改进：用同源的 MTP 草稿头或 EAGLE 特征级草稿（更懂目标模型），或者在确定性高的片段（代码、格式化输出、数学计算）开投机，在自由推理片段关掉。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **并行采样（parallel sampling）怎么共享前缀？**  
**答：** N 条采样共享同一个 prompt，可以先算一遍 prompt 的 KV，然后让 N 条序列**引用同一批 KV 块**（引用计数 +1，写时复制），各自只追加自己生成的 token 的 KV；attention kernel 支持「多个 query 共享同一段前缀 KV」（tree attention 的典型用法），这样前缀只算一次、只存一份，显存和算力都省 N 倍。vLLM 的 `n` 参数、SGLang 的 parallel sampling 都是这个思路。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q100"></a>

### Q100. 【必考】DeepSeek-V3 与 R1 在 infra 上有哪些关键创新？

**答：** DeepSeek-V3（2024 年底发布，671B MoE、37B 激活）和 R1（2025 年初的推理模型）在 infra 上有一批被行业广泛借鉴的创新，可以按「模型结构 / 训练系统 / 推理系统 / RL」来记：
**V3 的模型结构**：① **MLA**（Multi-head Latent Attention）：把 KV 压成 576 维 latent，KV Cache 极小（Q63）；② **DeepSeekMoE**：细粒度专家（256 个路由专家 + 1 个共享专家、top-8）+ **aux-loss-free 负载均衡**（用 bias 调负载，不加辅助损失，Q61）；③ **MTP（Multi-Token Prediction，多 token 预测）**：训练时让模型额外预测后面多个 token，推理时可当投机解码的草稿头（Q28）。
**V3 的训练系统**：④ **FP8 混合精度训练**：per-block（ $128 \times 128$）缩放 + 高精度累加 + 敏感算子保高精度（Q64），在 2048 张 H800 上训了 14.8T token，训练成本约 557.6 万美元；⑤ **DualPipe**：双向流水线并行，让前向和反向的通信与计算更好地重叠、减少流水线气泡（Q20）；⑥ **DeepEP**：MoE 的 all-to-all 通信库，分高吞吐和低延迟两套 kernel、支持 FP8 发送和计算通信重叠（Q65）；⑦ **EPLB**：专家并行负载均衡器 + 冗余专家（Q70）；⑧ **3FS（Fire-Flyer File System）**：分布式文件系统，支撑海量训练数据读取与 checkpoint 高吞吐读写。
**R1 的 RL 流水线**：把 RL 训练推理能力做成可复现的流程——**R1-Zero**（纯 RL，不做 SFT 冷启动，直接 GRPO 训练，效果强但可读性差）、**冷启动 SFT**（用少量高质量长 CoT 数据打底，解决格式和可读性）、**面向推理的 RL**（GRPO，大规模 rollout，规则奖励为主）、**拒绝采样 + SFT**（用 RL 模型生成高质量数据再蒸馏）、**全场景 RL 对齐**（兼顾有用性与安全性）；再用这些数据**蒸馏到小稠密模型**（Qwen/Llama 系列）。V3.2 又引入了 **DSA 稀疏注意力**（Q66）。
这些让「MoE + FP8 + 长上下文 + RL」的组合在工程上跑通，成为 2025 年后的行业参考架构。

<sub>![追问](assets/badges/follow.svg)</sub> **R1 的 RL 流水线为什么分多阶段？**  
**答：** 纯 RL（R1-Zero）虽然能自发学会长思维链，但会出现可读性差、中英混杂、格式不稳、偶尔陷入死循环等问题；所以流程改成：① 先用**冷启动 SFT**（少量高质量的长 CoT 数据）给模型一个基本格式和可读性的底子；② 再做**推理导向的 RL**（GRPO + 规则奖励）大幅提升推理能力；③ 然后用 RL 模型做**拒绝采样**，筛选出高质量样本，做一轮 SFT 再蒸馏到小模型；④ 最后做**全场景 RL** 对齐有用性和安全性。分阶段是为了兼顾「能力（纯 RL 最强）」「可读性/格式（SFT 打底）」「安全与通用性（最后对齐）」。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么 R1 能用纯 RL（R1-Zero）训出推理能力？**  
**答：** 关键在**奖励可验证**：数学题、代码题有确定答案，规则奖励（答案对不对、格式对不对）不需要训练奖励模型、不容易被 reward hacking；GRPO 用组内相对奖励，不需要 critic；再加上足够大的模型和足够的 RL 步数，模型会自发涌现出「先想一想、检查一下、换方法」的长思维链。这也是为什么 R1-Zero 在数学/代码这类可验证任务上特别有效，而在开放式写作上需要 SFT 辅助。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q101"></a>

### Q101. 【高频】推理成本如何优化？从哪些维度降本？

**答：** 先明确成本的度量：推理成本主要来自**GPU 租用/折旧**，摊到业务上通常看「**每百万 token 成本**」（或每千请求成本），同时要满足 SLO（延迟/可用性），不能为了省钱把体验做崩。降本可以分五个维度系统性地看：
① **模型层**：蒸馏（大模型教小模型）、换更小的模型、量化（FP8/INT4/FP4，省显存和带宽）、MoE 稀疏（省算力）、投机解码（用小模型加速大模型）、模型路由（简单请求给小模型、难请求给大模型）。
② **缓存层**：前缀缓存（system prompt、few-shot、多轮历史复用，收益大改动小）、KV 复用/分层缓存/offload、结果缓存（相同请求直接返回）、语义缓存（相似请求复用）。
③ **调度层**：continuous batching（填满 GPU）、chunked prefill（减少抖动）、按长度或 SLO 分池、PD 分离（各自扩缩）、优先级与抢占策略、合理的并发与 token 预算。
④ **并行与硬件层**：TP/EP 选型（别过度并行）、GPU 利用率（CUDA Graph、overlap scheduling、CPU 优化）、kernel 融合、选更划算的硬件（比如 decode 带宽受限的用显存带宽高的卡）。
⑤ **产品层**：压缩 prompt（去冗余、精简 system prompt）、限制 max_tokens、流式输出（改善体感）、批处理接口（异步、可等）、缓存与去重、限流与配额。
核心指标：**每百万 token 成本**、**每卡有效吞吐（goodput）**，要把 SLO 一起算——不能只看吞吐不看延迟。

<sub>![追问](assets/badges/follow.svg)</sub> **成本优化的第一优先级是什么？**  
**答：** 先**测量瓶颈**，再动手：① GPU 利用率低（CPU 瓶颈、调度差、batch 没填满）→ 先修调度与 CPU 开销（CUDA Graph、overlap、continuous batching），这类改动收益最大、成本最低；② decode 带宽受限 → 量化、投机解码、GQA/MLA；③ 前缀重复率高 → 上前缀缓存，往往一改就见效；④ 显存不够导致并发上不去 → KV 量化、offload、换 MLA 模型；⑤ 模型本身太大、业务不需要那么强 → 蒸馏或路由到小模型。最忌讳「不测就换模型/换硬件」，往往花了大钱没解决真瓶颈。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么「每百万 token 成本」比「每卡吞吐」更接近业务指标？**  
**答：** 因为成本取决于「要花多少张卡才能支撑业务的 token 量」，而每卡吞吐只有在延迟满足 SLO 时才有意义——为了追求吞吐把 batch 开到很大、TPOT 超标，用户会流失。每百万 token 成本 = GPU 小时成本 ÷ 每小时有效产出的 token 数（goodput），把价格、利用率、延迟约束都算进去了。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q102"></a>

### Q102. 【高频】2026–2027 年大模型 infra 的热点方向有哪些？

**答：** 可以按「推理 / 训练 / 硬件互联 / 系统软件 / 模型架构」五个方向梳理（截至 2026 年底）：
① **推理侧**：**PD 分离与 KV 池化**（Mooncake、LMCache、NVIDIA Dynamo、llm-d 等，把 KV 做成可共享、可迁移的池）、**前缀缓存感知路由**、**稀疏注意力**（DSA/NSA）与 **1M 上下文**、**投机解码与 MTP/EAGLE**（Q29）、**大规模 MoE 推理**（EP 大组、EPLB、DeepEP、grouped GEMM）、**Agent 上下文与状态管理**（Q106）。
② **训练侧**：**MoE 大 EP**（EP64–EP320）、**FP8 训练常态化 + FP4/MXFP 低精度探索**（Q59）、**DualPipe 类流水线**、**RL 训练基础设施**（GRPO、Agentic RL、verl/rLLM、沙箱）、**长上下文训练**（CP/Ring/Ulysses、稀疏注意力）、**超大规模容错与弹性训练**。
③ **硬件与互联**：**超节点与 scale-up 域扩张**（GB200 NVL72、NVLink 5、机柜级 scale-up，Q77）、**Blackwell tcgen05 / TMEM**、**CPO 与光互联**、**RDMA 与高性能存储**（3FS）、**国产算力与异构适配**。
④ **系统软件**：vLLM V1、SGLang、TensorRT-LLM、NVIDIA Dynamo 的竞争与融合；**CUDA Graph 与编译**（torch.compile、Inductor、Triton）；**Agent 沙箱**（Firecracker、gVisor、E2B）；**可观测性与 SLO 调度**。
⑤ **模型架构对 infra 的反作用**：**线性注意力 / SSM / 混合架构**（省 KV，Q67）、**稀疏 MoE**（细粒度专家）、**多模态与视频生成**（DiT，Q104）、**扩散语言模型**（并行解码）。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么「KV Cache 管理」反复成为热点？**  
**答：** 因为推理成本结构里，**KV 的显存占用和读取量都随上下文线性增长**：长上下文（128K–1M）和 Agent 场景（几万 token 的历史）让 KV 成为第一瓶颈。谁能把 KV 处理得好，谁就能把单位 token 成本打下来：**存得省**（MLA、GQA、KV 量化、稀疏注意力）、**放得对**（分层缓存、offload、KV 池化）、**复用得好**（前缀缓存、缓存感知路由、会话亲和）、**传得快**（PD 分离、GPUDirect RDMA、NIXL/Mooncake 传输引擎）。所以 2025 年后的推理优化，很大程度上是「KV Cache 的生命周期管理」。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么 2025 年后「推理基础设施」比「训练基础设施」更受关注？**  
**答：** 因为训练是少数大厂的资本开支，而推理是每个 AI 应用的日常成本：模型能力趋同后，谁能把推理做得便宜、稳定、低延迟，谁就能在应用层赚钱。加上推理模型的「长思维链」和 Agent 的「长轨迹」让每个请求的 token 量涨了几十倍，推理成本成了业务能否盈利的关键，所以 PD 分离、KV 池化、稀疏注意力、投机解码这些推理优化在 2026–2027 年仍是绝对热点。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q103"></a>

### Q103. 【高频】国产算力与异构卡（昇腾 NPU / AMD ROCm / 跨厂商混训）适配大模型训推有哪些核心挑战与工程实践？

**答：** 2026–2027 年国内大模型团队几乎都会面对「非 NVIDIA 卡迁移」或「NVIDIA + 国产卡/AMD 混合集群」的真实工程考题。难点从来不只是换个驱动，而是**从底层硬件微架构、通信栈、编译器到上层算子精度的一整套生态差异**：

① **硬件架构与算子适配差异**：
- **昇腾 NPU（Ascend 910B / 910C 等）**：采用达芬奇架构，内部显式分为 **Cube 单元（矩阵乘）**、**Vector 单元（逐点/规约）** 和 **Scalar 单元**，片上 UB（Unified Buffer）需显式管理搬运；写定制算子用 **Ascend C / CANN / Triton-Ascend**，比 CUDA 更强依赖**算子融合与图下沉（ACLGraph / GE 图模式）**来隐藏 Cube/Vector 切换与 host 下发开销。
- **AMD GPU（MI300X / MI325X / MI350）**：Wavefront 为 **64 线程**（NVIDIA Warp 是 32），直接使用 CUDA 移植（HIPify）时，凡是写死 `32` 的 warp shuffle、shared memory bank 布局与 occupancy 参数都要重写；算子生态靠 **ROCm / AITER / Composable Kernel / Triton** 补齐。

② **通信库与互联拓扑差异**：昇腾用 **HCCL**（机内 HCCS 互联，超节点如 CloudMatrix 384 扩展大 scale-up 域），AMD 用 **RCCL**（Infinity Fabric）。迁移坑集中在：集合通信算法（Ring/Tree/HD）与大 EP All-to-All 的调优参数完全不同，且小消息延迟和通信-计算重叠能力往往弱于成熟 CUDA+NCCL/DeepEP 栈，常需要更大的微批或专门的融合通信算子（如 MC2 通算融合）。

③ **精度对齐与训练稳定性（最折磨人的坑）**：同样的 PyTorch 代码跑在异构卡上，经常出现 **loss 曲线缓慢偏离、grad norm 尖峰或推理输出漂移**。根因是底层 MMA 累加精度、FP8/BF16 舍入模式、确定性归约顺序、以及自定义融合算子（RoPE、FlashAttention、RMSNorm）的边界实现不一致。工程上必须建立**逐层精度比对流水线**（固定输入与权重，对比每层输出的余弦相似度、最大绝对误差、以及反向梯度范数，二分定位到具体算子）。

④ **跨厂商异构混训 / 混推架构**：
- **异构混推（落地最快）**：按算力与带宽特性**异构 PD 分离**——例如用算力强的卡跑 Prefill 池、用大显存高带宽或高性价比国产卡跑 Decode 池（通过标准 RDMA/以太网传 KV，彻底屏蔽卡间芯片差异），或者按模型尺寸/SLA 分池路由。
- **异构混训（难度高）**：不同卡算力、显存、通信栈（NCCL vs HCCL）完全不同，不能直接塞进同一个 TP/EP 组；可行方案是**按同构子集群切分 DP 或 PP 阶段**（例如 NVIDIA 集群跑部分 PP/DP，国产卡集群跑另一部分，跨群通过标准以太网/RDMA 走 Gloo 或定制跨栈通信桥做梯度/激活同步，并按算力比例**非均匀切分 micro-batch 或层数**避免快卡等慢卡）。

<sub>![追问](assets/badges/follow.svg)</sub> **把一个 vLLM / SGLang 推理模型迁移到国产 NPU 上，为什么常常刚跑通时吞吐只有理论值的 30%？**  
**答：** 四个常见元凶：① **Host 下发瓶颈**：eager 模式下 Python 逐算子下发给 NPU 的调度延迟比 CUDA 更高，必须开 **ACLGraph / 图模式**把小算子打包下发；② **关键融合算子缺失**：PagedAttention、RMSNorm+Add、SwiGLU、Quantized Matmul、MoE Grouped GEMM 没走到 NPU 原生融合算子（回退到碎小 Vector 算子，反复读写 HBM）；③ **Cube/Vector 流水未打满**：张量对齐（如 16/32 字节对齐）或格式转换（ND vs NZ 分形格式）引入隐式转置拷贝；④ **通信未重叠**：TP/EP 的 HCCL 通信没开通算融合（MC2），卡在同步等待上。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **异构卡上做精度对齐，标准的排查流程是什么？**  
**答：** 五步二分法：① **锁死确定性**：关掉 dropout、固定输入与权重，在 CUDA 与目标卡上跑同一单步前向；② **逐层 hook 比对**：记录每个 Transformer block 输出的 `cos_sim` 与 `max_abs_err`（健康要求 `cos_sim > 0.9999`）；③ **定位首发漂移层**：找到误差开始放大的第一层，拆开 Attention、Norm、MLP、Router 逐算子与 FP32 参考实现对照；④ **查反向梯度**：前向对齐后比对各参数梯度（常见坑是低精度累加器精度不够或 loss scaling 溢出）；⑤ **拉长跑 500–1000 步小模型**：确认 loss 曲线与基线误差在噪声带内再上千卡全量训练。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q104"></a>

### Q104. 【加分】视频生成 / DiT 模型的训练与推理 infra 有什么特点？和 LLM 的差别在哪？

**答：** DiT（Diffusion Transformer）是当前图像/视频生成的主流架构（Sora 类模型）：把图像或视频先编码成**潜空间的 patch 序列**（latent patches，相当于 token），然后用 Transformer 做**去噪**——从纯噪声开始，每一步预测噪声并去掉一点，迭代几十步后得到干净的 latent，再解码回图像/视频。和 LLM 的差别：
① **没有 KV Cache**：LLM 是自回归逐 token 生成、历史 KV 可以缓存复用；DiT 每一步都是对**整个序列**做一次完整前向（所有 patch 一起更新），没有「历史」可缓存，所以推理是「**多次全量前向**」，延迟 = 步数 × 单步时间。
② **计算是 compute-bound**：序列长度等于时空 patch 数，视频的 patch 数很大（时长 × 帧率 × 分辨率），attention 是 $O(n^2)$，计算量巨大，常需要 3D 并行、序列并行、CP、或者用稀疏/窗口注意力。
③ **加速手段不同**：**CFG（Classifier-Free Guidance）** 会把 batch 翻倍（条件和不条件各算一遍）；**step 缓存**（缓存相邻步的特征复用）、**少步蒸馏**（把 50 步蒸馏到 4–8 步）、**量化**、**并行采样**。
④ **训练**：激活非常大（长序列 + 大 batch），必须 activation checkpointing、序列并行；变长分辨率与时长（不同尺寸的视频）导致 shape 不固定；数据是视频解码，IO 很重、预处理复杂。
⑤ **推理服务**：延迟以「秒」计，调度以**请求级**为主（一个请求占满 GPU 若干秒），而不是 LLM 的 token 级连续批处理；并发低、显存峰值高、要处理超时和取消。

<sub>![追问](assets/badges/follow.svg)</sub> **DiT 为什么不适合直接套 LLM 的推理引擎？**  
**答：** LLM 引擎的核心是 **KV Cache 管理和逐 token 调度**（continuous batching、prefix cache、PagedAttention），而 DiT 每步重算全序列、没有 KV 可复用，批处理方式是「一个请求跑完所有步再下一个」或「多请求共享一个 batch 跑固定步数」，显存管理（激活、latent、CFG 的 batch 翻倍）和调度逻辑完全不同。不过它的底层 kernel（attention、GEMM）、并行策略（TP/SP/CP）、量化与编译优化可以复用，所以 vLLM、SGLang、TensorRT 等也在向多模态与 diffusion 扩展（如 vLLM 的 diffusion 支持、SGLang 的视频生成）。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么视频生成的推理优化重点是「减少步数」？**  
**答：** 因为每一步都是全序列的前向计算，总时间 ≈ 步数 × 单步时间，而单步时间受序列长度（分辨率 × 帧数）限制很难大幅压缩；把 50 步蒸馏到 4–8 步（一致性模型、对抗蒸馏、DMD 等）能直接省 5–10 倍时间，是最有效的加速。其次是减少 CFG 的开销（如 CFG 蒸馏、共享部分计算）、step 缓存、量化与并行。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q105"></a>

### Q105. 【加分】Agent 沙箱与代码执行环境（Firecracker、gVisor、E2B）在 infra 上怎么设计？为什么 Agentic RL 需要它？

**答：** 场景：Agent 要执行模型生成的代码和命令（跑 Python、装包、读写文件、访问网络），这些代码可能是错的、恶意的、或者有 bug 死循环。**绝不能让它在宿主机上直接跑**，必须隔离。隔离方案按强度从高到低：
① **微虚拟机（Firecracker 等）**：基于 KVM 的轻量虚拟机，有自己的内核，硬件级隔离（逃逸几乎不可能），启动约 125ms、单实例内存开销约 5MB（比传统虚拟机轻得多），是 AWS Lambda/Fargate 的底层。隔离最强、开销适中，是 Agent 沙箱的主流选择。
② **用户态内核（gVisor）**：在用户态实现一个内核来拦截系统调用（syscall），隔离弱于虚拟机（共享宿主内核但经过拦截层），但密度高、启动快，适合对隔离要求稍低的场景。
③ **普通容器（Docker/OCI）**：共享宿主内核，只是命名空间/资源隔离，**逃逸风险大**（内核漏洞可直接逃逸），不适合执行不可信的模型代码，除非再加 seccomp/AppArmor 等加固。
工程要点：① **快照与恢复**：预热镜像 + 内存快照（snapshot/restore），把冷启动从秒级压到毫秒级，这是大规模并发的关键；② **资源配额**：CPU、内存、磁盘、进程数、网络带宽，防止 fork 炸弹、内存耗尽、挖矿；③ **文件系统与网络策略**：只读根文件系统、可写临时层、出网白名单/代理、限制访问内网；④ **会话状态持久化**：多轮 Agent 复用同一个沙箱（保留文件、进程、已装的包）；⑤ **调度与回收**：沙箱池化、按需分配、超时回收、空闲驱逐；⑥ **安全**：定期销毁、不信任任何输入、日志审计。
**为什么 Agentic RL 需要它**：Agentic RL 里每个 rollout 要跑几十到几百次工具调用（代码执行、搜索、API），环境（沙箱）的**吞吐直接决定采样吞吐**——如果每次启动沙箱要 5 秒，GPU 就在空等。所以需要沙箱池 + 快照 + 本地化部署 + 异步调度，让环境吞吐跟上模型生成速度；同时 RL 训练要跑几万条轨迹、每条几百步，没有隔离和配额控制，安全和稳定性都无法保证。

<sub>![追问](assets/badges/follow.svg)</sub> **沙箱冷启动为什么是关键指标？**  
**答：** 因为每次 rollout 都可能需要新建环境（或为并行采样新建多个环境），冷启动时间直接乘在环境吞吐上：假设一条轨迹要 30 秒生成、但启动沙箱要 5 秒，加上几百次工具调用，环境的准备和等待时间可能占大头，GPU 大量时间在等环境。用**预热池 + snapshot/restore** 把冷启动压到毫秒级，才能让环境吞吐跟上模型采样，这也是 Firecracker（125ms 启动、5MB 内存）和 E2B 这类「沙箱即服务」的核心卖点。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么普通容器不够安全？**  
**答：** 容器共享宿主机的内核，隔离靠 Linux 的 namespace（资源视图）和 cgroup（资源限制），但**系统调用直接打到宿主内核**：如果模型生成的代码利用内核漏洞（提权、逃逸），或者通过 `/proc`、设备文件、内核模块等路径，就可能逃逸到宿主机、影响其他租户。加上 Agent 执行的代码来源不可信（模型可能被 prompt injection 诱导执行恶意命令），所以需要微虚拟机（独立内核、硬件虚拟化）或 gVisor（用户态内核拦截 syscall）这种更强的隔离。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q106"></a>

### Q106. 【高频】Agent 长时程任务的上下文与状态管理，对推理 infra 提出什么要求？

**答：** 普通对话一轮几 K token，但 Agent（多轮工具调用、代码执行、搜索、长任务）的上下文是**持续增长**的：系统提示 + 工具定义（几 K）+ 多轮历史 + 每次工具返回（可能几 K 到几十 K）+ 检索到的记忆，单请求轻松到 100K–1M token，而且**每轮之间绝大部分前缀是不变的**（只在尾部追加工具结果和模型输出）。这个访问模式决定了 infra 的重点：

① **前缀复用是生命线**：多轮 Agent 每轮只新增尾部 token，prefix cache（Q25）能命中前面 90% 以上的 KV，只 prefill 增量部分，TTFT 和算力都省一个量级；一旦做**上下文压缩/裁剪/摘要**（删旧消息、替换成摘要），前缀在修改点之后全部失效，缓存命中率暴跌、要重新 prefill 整段（Q25/Q43 的坑）。所以工程上要「**追加为主、压缩为辅**」：稳定内容（system prompt、工具 schema、长期记忆）放最前面且不改；压缩尽量在尾部做、或把摘要作为独立分段缓存。

② **KV 显存与分层**：上下文越长 KV 越大（Q2/Q31），多并发下 KV 池很快打满，需要 GQA/MLA 压 KV、KV 量化（Q36）、分层 offload（GPU→CPU→SSD，Q38）、以及**跨实例的 KV 池化/共享**（Q96）；Agent 等工具返回的「空闲」时间可以把 KV 换出/卸载，别让 GPU 被等待中的请求占着显存（Q44 的 swap/recompute 思路）。

③ **调度与隔离**：长上下文请求的 prefill 很贵（attention 是 $s^2$），如果和短请求混在一个 batch，会把 decode 的 TPOT 拖爆（Q27）。需要 chunked prefill 限制每步 prefill 预算、长上下文请求单独分池/排队、按前缀相似度路由到同一实例提高缓存命中（Q126）、对超长请求限流和设置配额。

④ **工具/环境延迟与异步**：Agent 大量时间在等沙箱执行、工具 API、网络返回（Q98/Q105），推理引擎要支持请求让出/恢复、长连接超时、按 token 预算调度，别让「等工具」的空转占满并发槽位；工具返回后的增量 prefill 要能快速插队。

⑤ **记忆与外部存储**：长期记忆、向量检索、会话状态存外部存储（向量库/对象存储/Redis），要处理 IO 延迟、缓存命中率、多租户隔离和一致性；检索结果注入上下文时要考虑 token 预算和位置（lost in the middle，Q150）。

⑥ **可观测性与成本**：按请求统计上下文长度分布、缓存命中率、压缩率、工具等待时间、每请求 token 成本；长上下文 Agent 的单请求成本可能是普通对话的几十倍，必须有预算控制和降级策略（截断、换小模型、减少检索）。

一句话：Agent 的 infra 问题，本质上是「**如何在不断增长的上下文上，把 KV 的复用、存储、调度和成本管好**」，和长上下文推理是同一套武器，只是访问模式更偏「追加 + 等待」。

<sub>![追问](assets/badges/follow.svg)</sub> **上下文压缩为什么会让 prefix cache 失效？怎么缓解？**  
**答：** prefix cache 通常按**块（如 16 token 一块）做哈希链**：第 $i$ 块的 key 由「前面所有块的哈希 + 本块 token」算出（Q25），所以只要中间改动了任何 token，从改动点开始后面所有块的哈希都变了，只能命中改动点之前的部分。压缩（删旧消息、改写历史、插入摘要）往往发生在上下文中段或开头，于是后面的缓存全部失效。缓解办法：① 把**不变的内容前置**（system prompt、工具定义、长期记忆放最前且固定顺序）；② 压缩尽量只动**尾部**或把旧历史整体替换成「固定前缀 + 摘要」，让摘要本身成为可缓存的新前缀；③ 保留「旧摘要 + 新摘要」的追加式摘要，避免重写；④ 对「压缩后的上下文」单独建缓存键，并监控命中率；⑤ 用分层存储把被压缩掉的旧 KV 留在 CPU/SSD，需要时再换回（Q38）。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **长上下文 Agent 请求怎么调度才不拖垮 decode？**  
**答：** 核心是「隔离 + 切块 + 路由」：① **分池隔离**：长上下文请求单独一个池（或单独实例），和短对话/在线请求分开，避免一个 128K 的 prefill 把整个 batch 的 TPOT 拉高；② **chunked prefill**（Q27）：把长 prompt 切成固定 token 预算的块，和 decode 交错调度，保证每步的 decode 延迟稳定；③ **前缀感知路由**（Q126）：按请求前缀的哈希把同前缀的请求路由到同一实例，提高 prefix cache 命中、减少重复 prefill；④ **KV 水位与抢占**：给长请求预留 KV 配额、设置水位线，显存不够时优先 swap/offload 长请求的 KV 而不是拖慢别人；⑤ **PD 分离**（Q96）：把长 prompt 的重 prefill 放到 prefill 池，decode 池只做稳定的逐 token 生成；⑥ **限流与超时**：对超长上下文请求单独限流、设置首 token 超时，避免队头阻塞。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="s11"></a>

## 十一、手撕代码（Q107–Q122）

<a id="q107"></a>

### Q107. 【必考】手写数值稳定的 softmax，并解释为什么要减最大值。

**一句话讲清：** 把一组数变成「加起来等于 1 的权重」：先取指数放大差距，再除以总和；减最大值是为了防止 exp 溢出。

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

<a id="q108"></a>

### Q108. 【高频】手写 RMSNorm，并说明它比 LayerNorm 省在哪。

**一句话讲清：** LayerNorm 的简化版：不减均值、只除以均方根，少一次归约和减法，效果差不多、速度更快。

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

<a id="q109"></a>

### Q109. 【高频】手写 RoPE（旋转位置编码）。

**一句话讲清：** 把向量两两配对当成二维向量、旋转一个与位置成正比的角度；两个位置旋转后的点积只和它们的距离有关，这就是相对位置。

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

<a id="q110"></a>

### Q110. 【高频】手写 top-k 与 top-p（nucleus）采样。

**一句话讲清：** 从模型输出的概率分布里挑 token：top-k 只留概率最大的 k 个，top-p 留累计概率刚好达到 p 的最小集合，然后重新归一化再采样。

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

<a id="q111"></a>

### Q111. 【必考】手写带因果 mask 的 Multi-Head Attention。

**一句话讲清：** 把「每个词去问其他词该看多少」这件事用矩阵一次算完：拆头 → 缩放点积 → 因果 mask → softmax → 加权求和再合并头。

**答：** 四步：（输入若是 hidden states，先做 QKV 线性投影）拆头 → 缩放点积 → 加因果 mask → softmax 加权求和再合并头；下面代码假设 q/k/v 已经投影好。注意缩放因子是 $1/\sqrt{d}$、mask 用负无穷、合并头前要 contiguous。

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

<a id="q112"></a>

### Q112. 【高频】手写 GQA（分组 KV 共享）的 attention，KV 头如何映射到 Q 头。

**一句话讲清：** MHA 每个 Q 头配一份 KV 太贵，GQA 让几个 Q 头共用一份 KV：代码上只要把 KV 的头数按组映射（repeat）到 Q 头即可。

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

<a id="q113"></a>

### Q113. 【必考】手写 FlashAttention 前向（分块 Tiling + Online Softmax）。

**一句话讲清：** 把 Q、K、V 切成小块，外层遍历 Q 块、内层遍历 K/V 块，用 online softmax 增量维护每行的最大值 $m$、分母 $l$ 与累加输出 $O$，全程不物化 $N \times N$ 矩阵。

**答：** 核心是 online softmax 的修正因子 $\alpha = \exp(m_{\text{old}} - m_{\text{new}})$：每遇到一个新的 KV 块，先求块内最大值并与历史最大值合并，把旧的 $l$ 和累加输出乘以 $\alpha$ 对齐到新基准，再加上当前块的贡献；外循环结束再一次性除以 $l$，因果 mask 时整块上三角直接跳过。

**`flash_attention.py`**

```python
"""手写 FlashAttention 前向（分块 Tiling + Online Softmax + 因果 mask）。"""

import math
import torch
import torch.nn.functional as F


def flash_attention_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_q: int = 32,
    block_kv: int = 32,
    causal: bool = True,
) -> torch.Tensor:
    B, H, N, D = q.shape
    scale = 1.0 / math.sqrt(D)
    out = torch.zeros_like(q, dtype=torch.float32)

    for qs in range(0, N, block_q):
        qe = min(qs + block_q, N)
        qi = q[:, :, qs:qe, :].float()
        bq = qe - qs

        m = torch.full((B, H, bq, 1), float("-inf"), device=q.device, dtype=torch.float32)
        l = torch.zeros((B, H, bq, 1), device=q.device, dtype=torch.float32)
        acc = torch.zeros((B, H, bq, D), device=q.device, dtype=torch.float32)

        kv_limit = qe if causal else N                       # 上三角块直接跳过
        for ks in range(0, kv_limit, block_kv):
            ke = min(ks + block_kv, N)
            kj = k[:, :, ks:ke, :].float()
            vj = v[:, :, ks:ke, :].float()

            s_ij = torch.matmul(qi, kj.transpose(-2, -1)) * scale
            if causal and ke > qs:                           # 对角块做元素级因果 mask
                q_idx = torch.arange(qs, qe, device=q.device)[:, None]
                k_idx = torch.arange(ks, ke, device=q.device)[None, :]
                s_ij = s_ij.masked_fill(k_idx > q_idx, float("-inf"))

            m_ij = s_ij.max(dim=-1, keepdim=True).values
            m_new = torch.maximum(m, m_ij)
            alpha = torch.exp(m - m_new)                     # 旧累加的缩放修正系数
            p_ij = torch.exp(s_ij - m_new)

            l = l * alpha + p_ij.sum(dim=-1, keepdim=True)
            acc = acc * alpha + torch.matmul(p_ij, vj)
            m = m_new

        out[:, :, qs:qe, :] = acc / l

    return out.to(q.dtype)


if __name__ == "__main__":
    torch.manual_seed(0)
    q, k, v = torch.randn(2, 4, 73, 32), torch.randn(2, 4, 73, 32), torch.randn(2, 4, 73, 32)
    y = flash_attention_forward(q, k, v, block_q=16, block_kv=24, causal=True)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.allclose(y, ref, atol=1e-5)
    print("flash_attention ok")
```

易错点：① 必须用 `float32` 累加 $m, l, \text{acc}$，否则 BF16 下反复 rescale 精度会漂；② 因果 mask 时 `m` 初始化为 `-inf`，若整行都被 mask 会出现 `-inf - (-inf) = NaN`（所以 `kv_limit = qe` 确保每行至少看到自己）；③ FlashAttention-2 把除以 $l$ 推迟到内循环结束，比 FA1 每块都除以 $l$ 少大量除法。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 FlashAttention-2 要把 Q 放外循环、K/V 放内循环（FA1 是反过来的）？**  
**答：** Q 放外循环时，每个 Q 块的累加输出 `acc` 一直留在**寄存器/SRAM** 里，整趟内循环结束才写回一次 HBM；而 FA1 把 KV 放外循环，每遍历一个 KV 块都要把 `O` 从 HBM 读出来更新再写回去，多了大量 HBM 读写，且外循环按 Q 切分后不同 thread block 之间完全无写冲突，并行度更高。

**复杂度与测试：** 计算量仍为 $O(B H N^2 D)$，中间显存从 $O(B H N^2)$ 降到 $O(B H B_q B_{kv})$；自测用非整除长度 $N=73$ 与 `F.scaled_dot_product_attention` 逐元素比对（含 causal 与非 causal）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q114"></a>

### Q114. 【高频】手写 MoE Router（Top-K 路由、稀疏分发与负载均衡损失）。

**一句话讲清：** 用门控线性层给每个 token 选出得分最高的 $K$ 个专家，只把 token 发给被选中的专家算 FFN 再加权汇总，并算出防止路由坍塌的负载均衡损失。

**答：** 对展平后的 token 算 `softmax(gate(x))` → `topk` 选 $K$ 个专家并把选中权重重新归一化 → 按专家索引稀疏分发计算并用 `index_add_` 写回 → 计算 Switch 负载均衡损失 $L_{\text{aux}} = E \sum_{i=1}^{E} f_i P_i$（完全均匀时达到下界 1.0）。

**`moe_layer.py`**

```python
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
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(d_model, num_experts, bias=False)
        self.experts = nn.ModuleList([ExpertFFN(d_model, d_ff) for _ in range(num_experts)])

    def forward(self, x: torch.Tensor):
        B, S, D = x.shape
        tokens = x.reshape(-1, D)                                  # [T, D]
        probs = F.softmax(self.gate(tokens), dim=-1)               # [T, E]

        topk_w, topk_idx = torch.topk(probs, self.top_k, dim=-1)   # [T, K]
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)         # 选中权重重归一化

        # Switch aux loss: E * sum_i (f_i * P_i)，均匀路由时下界 = 1.0
        one_hot = F.one_hot(topk_idx, num_classes=self.num_experts).float()
        f = one_hot.mean(dim=(0, 1))                               # 各专家实际命中比例
        P = probs.mean(dim=0)                                      # 各专家平均路由概率
        aux_loss = self.num_experts * torch.sum(f * P)

        out = torch.zeros_like(tokens)
        for e_id, expert in enumerate(self.experts):
            tok_pos, k_pos = torch.where(topk_idx == e_id)
            if tok_pos.numel() == 0:
                continue
            y_e = expert(tokens[tok_pos])
            out.index_add_(0, tok_pos, y_e * topk_w[tok_pos, k_pos].unsqueeze(-1))

        return out.reshape(B, S, D), aux_loss


if __name__ == "__main__":
    torch.manual_seed(0)
    moe = MoELayer(d_model=16, d_ff=32, num_experts=4, top_k=2)
    x = torch.randn(2, 10, 16, requires_grad=True)
    y, aux_loss = moe(x)
    assert y.shape == x.shape and aux_loss.item() >= 0.99
    (y.sum() + 0.01 * aux_loss).backward()
    assert x.grad is not None and moe.gate.weight.grad is not None
    print("moe_layer ok")
```

易错点：① 路由计算 `gate(tokens)` 在低精度训练里通常要保持 FP32，防止 softmax 溢出或路由抖动；② `f` 是离散计数不可导，梯度完全靠可导的 `P` 传回门控权重；③ 生产里不会用 Python `for` 循环逐专家调用小 GEMM，而是先把 token 按专家 ID **permute 重排**后一次调 **Grouped GEMM**，再 unpermute 还原（见 Q71）。

<sub>![追问](assets/badges/follow.svg)</sub> **DeepSeek-V3 的 aux-loss-free 路由在这段代码里怎么改？**  
**答：** 给每个专家加一个不参与反向传播的缓冲偏置 `bias`（shape `[E]`）：选 `topk` 时用 `probs + bias` 决定路由给谁，但实际加权汇总 `topk_w` 仍用原始 `probs`（不加 bias）；每步结束后统计各专家负载，过载的 `bias -= gamma`、欠载的 `bias += gamma`，去掉 `aux_loss` 即可（见 Q61）。

**复杂度与测试：** 计算量 $O(T \cdot K \cdot D \cdot d_{\text{ff}})$，只与激活专家数 $K$ 成正比、与总专家数 $E$ 无关；自测校验输出 shape、`aux_loss >= 1.0` 下界与梯度反传。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q115"></a>

### Q115. 【高频】手写 LoRA 层（含合并到基座权重）。

**一句话讲清：** 冻结基座权重，旁路加一个低秩矩阵 $B A$，只训练这两个小矩阵；推理时可以合并回基座权重，零额外延迟。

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

<a id="q116"></a>

### Q116. 【进阶】手写 PagedAttention 的 block allocator（含引用计数与 fork）。

**一句话讲清：** 像操作系统给进程分页一样给请求分 KV 块：分配、释放、引用计数、fork（共享前缀，写时复制）。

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
**答：** 生成长度事先未知，按最大长度预留会浪费 60%–80% 显存；分页后按需分配、块可不连续，浪费降到 4% 以下（显存利用率 96% 以上）。

**复杂度与测试：** alloc / free 均摊 $O(1)$，fork $O(n)$；自测覆盖分配、共享、写时复制、引用归零回收与 OOM 异常。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q117"></a>

### Q117. 【进阶】手写 LRU 前缀缓存（prefix cache）。

**一句话讲清：** 用哈希表存「前缀 → KV」，容量满了就淘汰最久没用的那个；命中就跳过对应 prefill。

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

<a id="q118"></a>

### Q118. 【高频】手写投机解码的拒绝采样与残差修正（Speculative Decoding Rejection Sampling）。

**一句话讲清：** 逐个验证草稿模型猜出的 $K$ 个 token：按 $\min(1, p/q)$ 决定接受还是拒绝，一旦拒绝就从残差分布 $\text{norm}(\max(0, p - q))$ 重采 1 个并终止；全接受则免费多采 1 个 bonus token。

**答：** 投机解码无损加速的核心就是这 30 行验证逻辑：先让目标模型一次并行算出 $K+1$ 个位置的分布 $p$，再顺序比对草稿分布 $q$；拒绝时用残差分布补回被低估的概率质量，数学上严格保证输出分布与直接从目标模型采样完全等价。

**`speculative_sampling.py`**

```python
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
            # 拒绝：从归一化残差分布 norm(max(0, p - q)) 重新采样 1 个 token 并结束
            residual = torch.clamp(p_probs[i] - q_probs[i], min=0.0)
            residual_sum = residual.sum()
            residual = residual / residual_sum if residual_sum > 0 else p_probs[i]
            new_tok = int(torch.multinomial(residual, num_samples=1).item())
            accepted.append(new_tok)
            return torch.tensor(accepted, dtype=torch.long, device=p_probs.device)

    # 全部 K 个草稿都被接受：免费再从第 K+1 个位置采 1 个 bonus token
    bonus_tok = int(torch.multinomial(p_probs[K], num_samples=1).item())
    accepted.append(bonus_tok)
    return torch.tensor(accepted, dtype=torch.long, device=p_probs.device)


if __name__ == "__main__":
    torch.manual_seed(42)
    p = torch.tensor([0.10, 0.25, 0.45, 0.20])
    q = torch.tensor([0.40, 0.10, 0.15, 0.35])
    counts = torch.zeros(4)
    for _ in range(40000):
        draft = torch.multinomial(q, num_samples=1)
        out = speculative_verify(draft, torch.stack([p, p]), q.unsqueeze(0))
        counts[out[0]] += 1
    assert torch.allclose(counts / 40000, p, atol=0.015)
    print("speculative_sampling ok")
```

易错点：① `p_probs` 和 `q_probs` 必须是经过相同温度 / top-p / top-k 处理后的概率分布，不能直接拿未处理的 logits；② 遇到第一个拒绝后必须**立刻返回**，并把被拒绝位置之后对应的草稿 KV Cache 全部截断回滚；③ 即使全部被拒，每次验证也至少推进 1 个有效 token（最坏退化为普通 decode，不会死循环）。

<sub>![追问](assets/badges/follow.svg)</sub> **贪婪解码（temperature = 0）时这段逻辑怎么简化？**  
**答：** 温度为 0 时分布退化为独热分布，直接逐位比对 `draft_tokens[i] == argmax(p_probs[i])` 即可：相等就接受，第一个不相等的位置替换成 `argmax(p_probs[i])` 并终止，全相等则追加 `argmax(p_probs[K])`，无需随机数与残差计算。

**复杂度与测试：** 验证循环 $O(K \cdot V)$（生产里用 GPU 向量化 kernel 做批量验证避免 CPU 同步）；自测用 4 万次蒙特卡洛抽样验证在草稿 $q$ 严重偏离 $p$ 时，经验输出分布仍与 $p$ 在 0.015 误差内一致。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q119"></a>

### Q119. 【高频】手写 CUDA reduction（warp shuffle 版）。

**一句话讲清：** 把一个数组求和分给很多线程并行算，再用 warp shuffle 在寄存器里归约，不用 shared memory 来回倒。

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

<a id="q120"></a>

### Q120. 【高频】手写 CUDA softmax（one warp per row 版）。

**一句话讲清：** 一行交给一个 warp：先在寄存器里求最大值，再求 exp 的和，最后归一化，整行在寄存器里算完不落显存。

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

<a id="q121"></a>

### Q121. 【进阶】手写 Triton 融合 RMSNorm Kernel（含访存分析与 mask 处理）。

**一句话讲清：** 在 Triton 里按「每行一个 program」组织并行，一次 `tl.load` 把整行搬进片上寄存器，FP32 算完平方和与 `rsqrt` 再乘缩放权重，一次 `tl.store` 写回 HBM，把多次读写压成一次。

**答：** 朴素 PyTorch 实现 RMSNorm 会拆成 `x.pow(2)` → `mean` → `rsqrt` → `mul` → `mul weight` 多个小 kernel，每次都要读写 HBM；用 Triton 融合成单个 kernel 后，每行输入 $x$ 只读 1 次、输出 $y$ 只写 1 次，HBM 访存量从约 $6 N$ 元素降到 $2 N$ 元素（理论提速约 3 倍）。

**`triton_rmsnorm.py`**

```python
"""手写 Triton 融合 RMSNorm Kernel（每行一个 program，一次读入、FP32 归约、一次写回）。"""

import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


if HAS_TRITON:
    @triton.jit
    def rmsnorm_fwd_kernel(
        X_ptr, W_ptr, Y_ptr,
        stride_x_row, stride_y_row,
        N, eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < N

        x_ptrs = X_ptr + row * stride_x_row + cols
        y_ptrs = Y_ptr + row * stride_y_row + cols

        # 越界位置补 0，防止污染平方和；归约全程用 fp32 保精度
        x = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)

        mean_sq = tl.sum(x * x, axis=0) / N
        rstd = tl.rsqrt(mean_sq + eps)

        y = (x * rstd) * w
        tl.store(y_ptrs, y.to(Y_ptr.dtype.element_ty), mask=mask)


def triton_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    assert HAS_TRITON and x.is_cuda
    orig_shape = x.shape
    N = orig_shape[-1]
    x_2d = x.reshape(-1, N).contiguous()
    y_2d = torch.empty_like(x_2d)
    BLOCK_SIZE = triton.next_power_of_2(N)
    rmsnorm_fwd_kernel[(x_2d.shape[0],)](
        x_2d, weight, y_2d, x_2d.stride(0), y_2d.stride(0), N, eps, BLOCK_SIZE=BLOCK_SIZE
    )
    return y_2d.reshape(orig_shape)
```

易错点：① `BLOCK_SIZE` 必须是 2 的幂（`triton.next_power_of_2(N)`），因为 `tl.arange` 要求长度是 2 的幂；② `tl.load` 的 `other=0.0` 绝不能漏，否则越界垃圾值会污染 `tl.sum(x * x)`，且分母必须除以真实 `N` 而不是 `BLOCK_SIZE`；③ `N` 特别大（如词表级 128K）无法塞进单块寄存器时，要改成循环分块（loop over `cols`）做两趟或持久化缓存。

<sub>![追问](assets/badges/follow.svg)</sub> **如果在 RMSNorm 前顺手融合 Residual Add（`x = x + residual`），还能省多少访存？**  
**答：** 不融合时：Residual Add 读 $x$、读 `residual`、写回 `h`（3 趟），RMSNorm 再读 `h`、写 `y`（2 趟），共 5 趟 HBM 访存；融合成一个 Fused Add-RMSNorm kernel 后：读 $x$、读 `residual`，片上相加后同时写回更新后的 `residual`（供下一层残差用）和归一化后的 `y`，共 4 趟变少 1 趟且省掉一次 kernel launch，在 decode 小 batch 下收益尤其明显（见 Q92）。

**复杂度与测试：** 访存每行读 $x, w$、写 $y$，共 $O(M \cdot N)$ 带宽受限；有 CUDA + Triton 环境时直接与 PyTorch FP32 参考实现比对（BF16 下误差在 `1e-2` 内）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q122"></a>

### Q122. 【高频】手写 C++ 无锁 SPSC ring buffer。

**一句话讲清：** 单生产者单消费者的无锁队列：读指针和写指针各自推进，靠原子操作和内存序保证不冲突。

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

<a id="s12"></a>

## 十二、系统设计（Q123–Q131）

<a id="q123"></a>

### Q123. 【必考】设计一个支持多租户的在线推理服务。

**一句话讲清：** 把「一个模型服务很多客户」拆成接入层、调度层、推理层、隔离与配额几个部分来设计。

**答：** <sub>![需求与容量估算](assets/badges/sec-req-cap.svg)</sub> 200 租户、总 300 QPS、平均输入 2K / 输出 300 token；SLO：TTFT P99 不超过 1.5s、TPOT P99 不超过 80ms（约 12.5 token/s）。折算需求：prefill $300 \times 2\text{K} = 600\text{K}$ token/s，decode $300 \times 300 = 90\text{K}$ token/s。按 70B、H800 估：prefill 每 token 约 $2N = 140\ \text{GFLOPs}$，单卡有效算力 400 TFLOPS → 约 2850 token/s，600K 需要约 210 卡；decode 受带宽限制，按 TP=8、batch 128、2K 上下文估单卡约 1.5–2K token/s，90K 需要约 45–60 卡。合计约 260 卡，prefill 占八成以上，所以优化重点是缓存命中与分块 prefill。  
<sub>![架构](assets/badges/sec-arch.svg)</sub> 接入网关（鉴权、租户配额、限流、按模型与长度路由）→ 调度层（全局队列、按租户权重公平排队、SLO 感知优先级、长请求 chunked prefill 可被打断）→ 推理池（按 模型×精度 分池；PD 分离时 prefill 池与 decode 池独立扩缩）→ KV 与前缀缓存（按租户命名空间隔离，块级 LRU）→ 存储（权重与 LoRA 放本地 NVMe 或共享存储）→ 观测（TTFT/TPOT/排队时长/显存水位/缓存命中率，按租户打标）。  
<sub>![关键取舍](assets/badges/sec-tradeoff.svg)</sub> ①隔离 vs 利用率：物理分池隔离最好但利用率低，共享实例加令牌桶限流、KV 配额与命名空间隔离利用率高，按租户等级混合。②PD 分离 vs 混部：长输入多时分离能保护 TPOT，代价是 KV 传输与两套池的弹性复杂度。③批大小 vs 延迟：连续 batching 的批上限由 SLO 反推，SLO 宽松的租户进低优先级大 batch 池填谷。④扩缩容粒度：整副本加载权重是分钟级，必须预留缓冲池。  

<sub>![追问 1](assets/badges/follow-1.svg)</sub> **多租户怎么防 noisy neighbor？**  
**答：** 三层：准入控制（按租户 token 速率限流、并发上限）、调度隔离（权重公平排队，超配额降级到低优先级池，长请求分块让短请求可插入）、资源隔离（KV 缓存按租户配额与 LRU 隔离、显存水位保护，必要时物理分池）。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么 KV 缓存不能跨租户复用？**  
**答：** 前缀命中等于把别的租户 prompt 的 KV 暴露给当前请求，可被侧信道推断内容，必须按租户或会话做命名空间隔离；只有公共 system prompt 可以放共享命名空间。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q124"></a>

### Q124. 【高频】设计 PD 分离的推理集群。

**一句话讲清：** prefill 和 decode 拆成两个池子，中间用 RDMA 传 KV，按负载比例分别扩缩容。

**答：** <sub>![需求与容量估算](assets/badges/sec-req-cap.svg)</sub> 输入 4K、输出 500、100 QPS：prefill 400K token/s、decode 50K token/s。prefill 卡数 $= 400\text{K} / 2850 \approx 140$ 卡（70B、H800、400 TFLOPS 有效算力）。decode 按带宽算：每 token 的 KV $= 2 \times 80 \times 8 \times 128 \times 2\ \text{B} \approx 0.33\ \text{MB}$，4K 上下文单序列 1.34GB；按 TP=8（KV 按头切、每卡约 1/8）、batch 128 估，单卡约 1.4–1.6K token/s → 50K 需要约 35 卡。prefill 与 decode 卡数比约 4:1，且随输入输出比动态变化。  
<sub>![架构](assets/badges/sec-arch.svg)</sub> Router（按长度、缓存命中分派）→ Prefill 池（大 TP、chunked prefill、追求算力利用率）→ KV 传输层（NIXL / Mooncake，RDMA 多网卡聚合，逐层或逐块发送，先发首层让 decode 尽早开跑）→ Decode 池（大 batch、小 TP、多 DP 副本、CUDA Graph）→ KV 存储（前缀缓存，可选 CPU/NVMe 分层）→ 观测（TTFT 拆成排队 + prefill + 传输三段，TPOT 单列）。  
<sub>![关键取舍](assets/badges/sec-tradeoff.svg)</sub> ①分离收益：prefill 吃算力、decode 吃带宽，最优并行与批处理完全不同，分离后互不干扰；代价是 KV 传输与两套池的弹性调度。②传输 vs 重算：2.68GB（8K 输入）以 20GB/s 要 130ms，输入越长传输越贵，需要多网卡并发与分层传输掩盖。③池配比：prefill 与 decode 的卡数比由输入/输出 token 比决定（本例约 4:1），负载突变时靠预留与 spillover 兜底。④前缀缓存放 prefill 侧收益最大（省的是 prefill），decode 侧只省不了多少。  

<sub>![追问 1](assets/badges/follow-1.svg)</sub> **PD 分离什么时候反而更差？**  
**答：** 输入短、QPS 低时 KV 传输与调度开销占比高，且两池容易负载不均（prefill 空闲而 decode 排队），利用率低于混部；小模型 KV 小、算力需求低，分离收益也不明显。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **decode 池为什么倾向大 batch 加小 TP？**  
**答：** decode 是访存受限，吞吐正比于 batch、反比于 KV 读取量，增大 batch 摊薄权重读取；TP 增大能降单步延迟但每层多 2 次 all-reduce，跨机 TP 更差，所以用 TP=2/4 加多 DP 副本再加 CUDA Graph。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q125"></a>

### Q125. 【必考】设计一个超大规模 MoE 模型（如 671B DeepSeek-V3）的线上推理部署架构。

**一句话讲清：** 超大 MoE 推理不能靠硬拉大 TP，而是用「PD 分离 + DP Attention + 大 EP + DeepEP + EPLB + MTP」把显存、通信、负载和延迟同时压下来。

**答：** <sub>![需求与容量估算](assets/badges/sec-req-cap.svg)</sub> 模型为 671B 总参 / 37B 激活、256 路由专家 + 1 共享专家（top-8）、61 层、MLA（每 token 每层 576 维）。FP8 权重约 **671GB**（单机 8×H800 共 640GB 放不下，至少 2 机 16 卡才能装权重；但为了留足大 batch 的 KV Cache 并把每卡专家数压到极少以降低 decode 访存，生产通常按 **PD 分离** 组织）。KV 账：MLA BF16 每 token 仅 $61 \times 576 \times 2\ \text{B} \approx 70\ \text{KB}$，FP8 仅 35KB，32K 上下文单请求只要 ~1.1–2.2GB，单机就能扛几百并发！目标 SLO：TTFT P99 ≤ 2s、TPOT ≤ 30–50ms（20–33 token/s/请求），同时追求单卡高吞吐降本。  
<sub>![架构](assets/badges/sec-arch.svg)</sub> ①**全局路由层**：前缀缓存感知路由 + 长短请求分流 + 租户配额；②**Prefill 池（例：4 节点 32 卡为 1 个实例）**：Attention 走 **DP32（不切 TP）** 避免 MLA KV 在 TP 间重复存储，FFN 走 **EP32 + 冗余专家**（每卡 8–9 个专家），配合 chunked prefill 与 DeepEP Normal 高吞吐 kernel；③**KV 传输层**：算完 prefill 后经 RDMA/NIXL 传输 576 维 MLA latent KV 给 Decode 池（传输量比 GQA 小近 4 倍，几乎无痛）；④**Decode 池（例：18 节点 144 卡或 40 节点 320 卡大 EP 实例）**：Attention 走 **DP + FlashMLA（权重吸收）**，FFN 走 **EP144/EP320 + DeepEP Low-Latency（IBGDA 零 CPU 介入）**，把 256 个专家摊到每卡只剩 1–2 个，每步 decode 读专家权重极快，并凑出大全局 batch 让 Grouped GEMM 打满 Tensor Core；⑤**双微批重叠（Two-Batch Overlap）**：把 batch 拆成两半交替跑，一半算 Attention/MoE 时另一半跑 All-to-All，彻底隐藏跨机通信；⑥**EPLB + MTP + FP8**：后台定期统计专家热点、动态调整冗余副本分布（EPLB，Q70），开启 MTP 投机解码把单请求速度再拉高 1.4–1.8×。  
<sub>![关键取舍](assets/badges/sec-tradeoff.svg)</sub> ①**DP Attention vs TP Attention**：MLA 的 KV 只有 1 份 latent，若用 TP8 切 Attention 会导致 8 张卡重复存 8 份相同的 KV（浪费 8 倍显存）；改用 DP Attention 让每卡独立服务不同请求，KV 零冗余、并发翻倍，只是进入 MoE 前要把各 DP rank 的 token 通过 All-to-All 发往对应专家。②**大 EP（EP144/320）的收益与代价**：每卡专家极少、Grouped GEMM 变大、吞吐最高，但故障域扩大到几十台机器（单卡挂整组重建），且极依赖 IB/NVLink 带宽与低延迟通信库；中小规模团队可用 **H200/B200 单机 8 卡或双机 16 卡（EP16）** 换取运维简单与高可用。③**纯吞吐 vs 极低 TPOT**：追求高吞吐开大 batch + 大 EP，追求极致单用户速度（低并发）可配超节点 NVL72 + MTP。

<p align="center"><img src="assets/diagrams/q-moe-serving.svg" alt="图：671B 超大规模 MoE 线上推理架构" width="720"></p>

<sub>![追问 1](assets/badges/follow-1.svg)</sub> **为什么 DeepSeek-V3 推理里 Attention 要用 DP 而不是 TP？**  
**答：** 两个硬原因：① MLA 把所有头的 KV 压成了共享的一份 576 维 latent，TP 按头切分 Q 时无法切分这份共享 latent，每张 TP 卡都得存完整一份 KV，TP8 直接浪费 8 倍 KV 显存；② Decode 阶段 DP 让不同卡跑不同请求，总并发和总 batch 更大，进入 MoE 层时每个专家能分到更多 token，Grouped GEMM 算术强度更高，吞吐显著优于 TP。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **320 卡组成一个大 EP 实例，其中 1 张卡挂了怎么办？**  
**答：** 这是大 EP 最大的运维痛点：单卡故障会导致整个 EP 通信组（All-to-All）中断。生产解法：① 用多个独立的 EP 实例（如按 32/64/144 卡为单位部署多组），故障只影响 1 个实例，网关毫秒级摘流；② 配合热备节点与**快速权重恢复**（从本地 NVMe / 3FS 并行加载 FP8 权重 + 预热 CUDA Graph），把单实例恢复压到分钟级；③ 弹性降级：极端情况下用冗余专家副本顶替掉线卡上的专家（容错 EP）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q126"></a>

### Q126. 【高频】设计前缀缓存感知的路由与调度。

**一句话讲清：** 让相同前缀的请求落到同一实例（或共享 KV 池），避免扩容把缓存命中率打散。

**答：** <sub>![需求与收益估算](assets/badges/sec-req-benefit.svg)</sub> 目标是在不造成热点实例的前提下最大化前缀缓存命中率，省掉重复 prefill。收益估算：70B TP2 的 prefill 约 2850 token/s（单实例约 5700 token/s），8K 系统提示词命中一次省约 1.4s TTFT；命中率从 20% 提到 70%，TTFT P50 可降一半以上。  
<sub>![架构](assets/badges/sec-arch.svg)</sub> ①块级索引：按 64 token 一块做链式哈希（父块哈希加本块 token），全局路由表记录「块哈希 → 实例列表」，本地缓存用 LRU 加引用计数；②路由打分：请求进来先算前缀块哈希序列，查表得候选实例，按 $\text{score} = \alpha \times \text{hit blocks} - \beta \times \text{queue length} - \gamma \times \text{memory level}$ 选实例，全部不命中时回退到最少连接；③亲和维持：会话粘性，同一会话固定实例；④扩缩容联动：热门前缀多副本预热（cache warming），缩容先 drain；⑤失效：权重版本号进哈希 key，旧条目惰性过期。  
<sub>![关键取舍](assets/badges/sec-tradeoff.svg)</sub> ①命中率 vs 均衡：纯亲和会让共享同一 system prompt 的流量全打到少数实例造成雪崩，所以热门前缀要多副本预热并按命中收益与排队成本加权。②索引规模：百万级块哈希的全局表内存与更新延迟高，可退化为本地 LRU 加全局布隆过滤器近似。③一致性 vs 时效：路由表异步更新会漏命中，强一致代价高。  

<sub>![追问 1](assets/badges/follow-1.svg)</sub> **为什么用链式哈希而不是整段哈希？**  
**答：** 前缀是逐块增长的，链式哈希让「前 k 块」的哈希只依赖前缀本身，可任意长度截断匹配，也天然支持树状分支（多轮对话共享历史），整段哈希做不到增量匹配。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **多副本部署下怎么保证路由不抖动？**  
**答：** 用带权重的稳定映射（同一前缀加同一租户哈希到固定副本组）加滑动窗口负载统计；抖动会让缓存反复失效，比不做亲和更糟。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q127"></a>

### Q127. 【高频】设计一个 Agent 推理服务。

**一句话讲清：** 模型 + 工具 + 沙箱 + 多轮状态管理，核心是长轨迹的调度、缓存与隔离。

**答：** <sub>![需求与容量估算](assets/badges/sec-req-cap.svg)</sub> 多轮会话平均 8 轮、每轮平均 3 次工具调用、上下文 8K–32K，前缀高度重复（system prompt、工具 schema、历史），要求首 token 小于 1s、轮间间隔小于 3s。估算：工具调用等待通常 1–5s，若期间占着 batch 槽位，有效 GPU 利用率会掉一半，所以必须支持挂起。  
<sub>![架构](assets/badges/sec-arch.svg)</sub> ①会话层：会话状态存储（消息历史、工具结果）加会话亲和路由（同会话固定实例以复用 KV）；②推理池：continuous batching + prefix caching + chunked prefill，模型输出 JSON 或函数名 → 解析 → 调工具 → 结果拼回上下文进下一轮；③工具执行层：沙箱（代码执行）、HTTP 工具、RAG 检索，带超时、重试与并发限制；④上下文管理：历史摘要、滑窗、KV 驱逐、工具结果截断；⑤缓存：system 与工具 schema 全局共享，历史按会话链式哈希，KV 可 offload 到 CPU；⑥观测：轮次延迟分解、工具错误率、token 消耗。  
<sub>![关键取舍](assets/badges/sec-tradeoff.svg)</sub> ①会话亲和 vs 负载均衡：亲和提高命中但会形成热点，需要会话迁移（KV 重算或 offload 搬迁）。②工具等待阻塞：不挂起就浪费算力与显存，挂起要管理 KV 换出与重新入队。③长上下文 vs 成本：每轮重放全历史，必须靠前缀缓存加增量 KV。④结构化输出约束保证可解析但拖慢 decode。  

<sub>![追问 1](assets/badges/follow-1.svg)</sub> **工具调用期间 GPU 在干什么？**  
**答：** 不做挂起时该请求仍占 batch 槽位与 KV 显存却不产生 token；正确做法是移出运行队列、KV 标记换出或保留，工具返回后重新入队，prefill 只需增量 token。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么 Agent 场景前缀缓存收益特别大？**  
**答：** system prompt、工具定义、few-shot 示例每次请求都相同且常占 2K–8K token，命中即跳过 prefill；多轮历史逐轮追加，天然适合链式哈希的块级复用。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q128"></a>

### Q128. 【加分】设计一个支持 100 万 token 上下文的推理服务。

**一句话讲清：** 显存和计算都随长度爆炸，要靠稀疏注意力、MLA、KV 量化/offload、CP 并行一起扛。

**答：** <sub>![容量估算](assets/badges/sec-cap.svg)</sub> 1M token 的 KV（80 层、GQA 8 头×128 维、BF16） $= 2 \times 80 \times 8 \times 128 \times 10^6 \times 2\ \text{B} \approx 327\ \text{GB}$，单机 8×80GB 都放不下，必须 CP 切分（8 卡各约 41GB）或稀疏化 / FP8 量化减半。算力上：线性投影约 $2 \times L \times d_{\text{model}}^2 \times \text{layers}$ 量级，而全注意力是 $2 \times L^2 \times d_{\text{model}} \times \text{layers}$，1M 时约 1.3e18 FLOPs，是线性投影（约 1e16 FLOPs）的百倍以上，所以 attention 才是瓶颈。  
<sub>![架构](assets/badges/sec-arch.svg)</sub> ①接入层：长度校验、租户配额，路由到长上下文专用池与普通请求隔离；②引擎层：CP（Ulysses/Ring）把单请求摊到 8 卡，chunked prefill 把 1M 切成 8K–32K 的块分批 prefill 并流式返回首 token；③KV 管理：分层缓存 HBM→CPU→NVMe，块级 LRU 加前缀哈希复用，稀疏或滑窗加 sink 控制增长；④调度：长请求独立队列加配额，防饿死短请求；⑤观测：TTFT 按首 chunk 计、TPOT 随长度劣化曲线、显存与换出带宽。  
<sub>![关键取舍](assets/badges/sec-tradeoff.svg)</sub> ①全注意力质量最好但 1M 下不可承受，稀疏（块稀疏、滑窗加 sink）省一个量级但要求训练侧对齐；②CP 让单请求吃满 8 卡但 batch 变小、吞吐下降，只适合少量超长请求；③1M 的 prefill 算力是 8K 的 125 倍，必须靠前缀缓存命中摊薄，必要时提供离线批处理档位。  

<sub>![追问 1](assets/badges/follow-1.svg)</sub> **为什么说 1M 上下文 attention 是瓶颈？**  
**答：** attention 计算量随 $L^2$ 增长，decode 每步还要读 327GB KV，远超单卡 3.35TB/s 的带宽，必须靠 CP 切分加稀疏或分层，否则单步就要百毫秒级。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **1M 上下文怎么评测？**  
**答：** 大海捞针测召回随位置与长度的曲线、多跳推理与长文档摘要、lost in the middle 测中段衰减，再加 TTFT/TPOT 与每百万 token 成本。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q129"></a>

### Q129. 【高频】设计 RLHF 与 GRPO 训练系统。

**一句话讲清：** 采样 → 打分 → 训练 → 同步权重 的闭环，关键是让 rollout 和训练高效衔接、不互相等。

**答：** <sub>![需求与容量估算](assets/badges/sec-req-cap.svg)</sub> 以 7B 策略、GRPO 为例：每步 512 prompt × 8 条采样 × 平均 2K token = 8.2M token 生成。7B 在单卡上 rollout 约 3–5K token/s，8.2M / 4K ≈ 2050 卡·秒，8 卡要跑约 256s；训练侧 8 卡 FSDP， $6ND = 6 \times 7 \times 10^9 \times 8.2 \times 10^6 \approx 3.4 \times 10^{17}\ \text{FLOPs}$，按 8×400 TFLOPS 有效算约 107s。rollout 占七成以上，是主要瓶颈。  
<sub>![架构](assets/badges/sec-arch.svg)</sub> Prompt 队列 → Rollout 引擎（vLLM/SGLang，n 采样，返回 token id、logprob、reward 特征）→ 奖励与验证（规则 verifier、reward model、代码沙箱执行）→ 训练引擎（FSDP/Megatron，算 ratio、clip、KL、熵后更新）→ 权重同步（训练完把权重 reshard 并广播到推理引擎，同时让旧 KV 失效）→ 监控（reward、KL、clip ratio、长度分布、熵、通过率）。  
<sub>![关键取舍](assets/badges/sec-tradeoff.svg)</sub> ①colocate（训练与推理共用 GPU，省卡但每步要切权重与卸载显存，切换 10–60s）vs 分离部署（吞吐高但卡多）；②同步 on-policy（等全部采样完再更新，稳定）vs 异步 off-policy（流水化但策略滞后，需重要性采样或 clip 修正）；③采样温度与长度控制影响稳定性；④长尾：单条超长生成拖慢整批，需要 max_len 截断、长度分桶与动态 batching。  

<sub>![追问 1](assets/badges/follow-1.svg)</sub> **权重同步为什么是瓶颈？**  
**答：** 训练侧权重是 FSDP 或 Megatron 分片（如 8 卡各 1/8），推理引擎要按 TP 布局加载，需 all-gather、重切分、序列化传输；7B BF16 约 14GB，跨节点 200Gb/s 约 1s，再加重新加载与 CUDA Graph 重捕获，每步 10–30s。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **GRPO 为什么常取 n=8 以上？**  
**答：** 优势是组内归一化 $(r - \text{mean}) / \text{std}$，n 太小方差大、梯度噪声大；n 大则均值方差估计稳，但显存与采样时间线性增长，实践 8–16。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q130"></a>

### Q130. 【高频】设计千卡训练任务的容错与断点续训。

**一句话讲清：** 故障是常态：检测（DCGM/心跳/NCCL）→ 隔离 → 从 checkpoint 恢复 → 弹性续训。

**答：** <sub>![需求与目标](assets/badges/sec-req-goal.svg)</sub> 1024 卡训 70B，每步约 10s，千卡规模按每天 1–3 次故障估；目标：单次恢复小于 10 分钟，有效训练时间占比大于 95%。70B 的优化器状态加权重约 1.1TB，是 checkpoint 成本的主要来源。  
<sub>![架构](assets/badges/sec-arch.svg)</sub> ①健康检查：DCGM 周期诊断、NCCL watchdog、每 rank 每步上报 step 与时间戳的心跳；②故障检测与定位：超时后收集各 rank 最后完成的 step、日志、Xid、dmesg，判定是掉卡、网络、存储还是代码 hang，坏节点进隔离池；③checkpoint：异步分层（GPU→pinned CPU 内存→共享存储如 3FS/NFS），每 200 步约 33 分钟一次，各 rank 并行写自己的 shard，保存优化器、调度器、RNG 与数据状态；④恢复：从最近 checkpoint 拉起，按新拓扑重排 rank（弹性训练允许卡数变化），重建并行组与数据分片；⑤容错：热备节点替换、同节点进程重启、任务级重调度；⑥一致性：按「全局 step 加样本 id」确定性采样，避免重复或漏样本。  
<sub>![关键取舍](assets/badges/sec-tradeoff.svg)</sub> ①checkpoint 频率 vs 开销：1.1TB 写 10GB/s 要近 2 分钟，异步 checkpoint 可把开销压到 5% 左右，但要额外 CPU 内存。②热备（分钟级恢复、常驻成本）vs 重调度（省钱、慢）。③弹性 vs 确定性：卡数变化要重新缩放 batch 与学习率，收敛需要验证。  

<sub>![追问 1](assets/badges/follow-1.svg)</sub> **为什么 checkpoint 要分片并行写？**  
**答：** 单机写 1.1TB 受 NFS 单流带宽限制要十几分钟；每 rank 写自己的 shard 并行可达数十 GB/s，且与 FSDP/ZeRO 分片天然对齐，恢复时也并行读。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **异步 checkpoint 有什么坑？**  
**答：** 先把 GPU 张量拷到 pinned CPU 内存再后台落盘，期间显存与内存要留双份；若落盘中途再故障会拿到半写的文件，需要写临时目录、原子 rename 加校验和。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q131"></a>

### Q131. 【进阶】设计一个跨集群的推理容量调度与弹性伸缩系统。

**一句话讲清：** 按 SLO 和成本把请求分到不同集群/池子，配合弹性伸缩和故障迁移。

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

## 十三、排查 Case（Q132–Q144）

<a id="q132"></a>

### Q132. 【必考】训练吞吐突然掉了 30%，怎么排查？

**答：** 先别急着改代码，**先分层定位**：是大规模集群里「某一个节点/某一张卡」慢，还是「所有卡一起慢」？这两条路完全不同。
第一步，**看监控，切分时间**：每个 step 的时间可以拆成「数据等待 + 前向计算 + 反向计算 + 通信 + 优化器更新 + checkpoint/评估」。看各 rank 的 step time、GPU 利用率、显存占用、NCCL 通信时间、dataloader 等待时间，哪一块涨了，问题就在哪一块。
第二步，**如果是单个 rank 或单个节点慢（straggler）**：因为训练是同步的，**最慢的那个 rank 决定整个 step 的时间**。查：`nvidia-smi` 看是否降频（温度过高、功耗墙、时钟被压）、Xid 与 ECC 错误、NVLink 错误、CPU 是否被别的进程抢（steal）、磁盘 IO 是否慢；对可疑节点跑 `dcgmi diag`、`nccl-tests` 复测带宽。
第三步，**如果所有 rank 一起慢**：查是不是有人改了配置——batch size 或序列长度变大了、开了 activation checkpointing（多算一遍前向）、并行配置变了（TP/PP/DP 变了）、换了节点导致拓扑变了（跨机通信变多）；数据分布是否变了（样本变长，attention 计算量涨）；有没有其他任务抢占 GPU。
第四步，**看通信**：NCCL 是否走了慢路径（跨 rail、绕 PCIe、没开 GPUDirect）、网络是否拥塞或丢包（`ibstat`、交换机端口错误计数）、是否有慢节点拖累整个 ring。
第五步，**查代码与配置**：dataloader worker 数、pin_memory、checkpoint 频率（是不是存得太频繁或异步保存把 IO 打满）、评估任务是否和训练抢资源、新加的日志/调试代码是否引入了同步（`.item()`、`torch.cuda.synchronize()`）。

<sub>![追问](assets/badges/follow.svg)</sub> **怎么快速判断是不是数据侧变慢？**  
**答：** 看三个信号：① **dataloader 等待时间**（step 时间减去纯计算时间）是否变长；② **队列深度**（prefetch 队列是否经常空）、GPU 利用率是否周期性掉到 0（说明 GPU 在等数据）；③ 用 nsys 或 torch profiler 看 H2D 拷贝和 CPU 线程（是不是卡在 Python 预处理、解码、tokenize）。验证方法：把数据换成固定假数据（跳过读盘和预处理）跑一轮，如果 step time 恢复正常，就确定是数据侧问题。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么「同步训练里最慢的 rank 决定一切」？**  
**答：** 因为数据并行/张量并行/流水线并行的每一步都有集合通信（all-reduce、all-gather 等），所有 rank 必须都到达同步点才能继续。只要有一个 rank 慢（比如某张卡降频、某节点网络慢），其他 rank 都在同步点等它，整个 step 的时间就被它拉长。所以千卡训练里要专门做「慢节点检测」（对比各 rank 的 step time，谁一直偏慢就隔离）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q133"></a>

### Q133. 【必考】NCCL hang 或超时怎么查？

**答：** 先分清是 **hang（卡住永远不返回）** 还是 **慢（超时）**：看日志里的超时信息——NCCL 超时日志会打印哪个 rank、哪个 collective、超时时间，这通常直接指向问题。
① **看日志**：训练框架日志里最后一条输出停在哪、NCCL 的 warning/error、`dmesg` 里的 NVRM/Xid、容器是否 OOM kill。
② **查节点与网络**：`nvidia-smi -q` 看 GPU 是否掉线、Xid/ECC；`nvidia-smi topo -m` 看 NVLink 拓扑；`ibstat` / `iblinkinfo` 看 IB 端口状态、链路速率是否降级；交换机端口错误/丢包计数；GPUDirect 是否生效（`NCCL_NET_GDR_LEVEL`）。
③ **查是否所有 rank 都到了集合通信点**：这是最常见的原因——某个 rank 在数据加载、保存 checkpoint、抛异常、或者走了不同的分支，**没有进入 collective**，其他 rank 就在原地等它。用 `py-spy dump` 看每个 rank 的 Python 栈，或用 nsys 看 GPU kernel 时间线，就能发现「谁没到」。
④ **设置 NCCL 调试**：`NCCL_DEBUG=INFO`、`NCCL_DEBUG_SUBSYS=COLL,NET` 复现，看阻塞在哪个 rank、哪个操作。
⑤ **常见坑**：NCCL 超时默认很长（`NCCL_OP_TIMEOUT` 1800s），训练时可以调到几分钟快速失败（配合 watchdog 自动重启）；不同 rank 的 tensor 形状不一致（比如最后一个 batch 长度不同）导致 all-reduce 卡住；CUDA 流顺序错乱（通信在错误的 stream 上）；P2P/SHM 配置问题；节点间时钟不同步；某些节点网卡驱动问题。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 NCCL hang 往往是一个 rank 的问题？**  
**答：** 集合通信要求**所有 rank 以相同的顺序参与同一个 collective**。如果某个 rank 提前退出、抛异常、卡在数据加载/IO/别的 kernel 上，其他 rank 就会在集合通信点原地等待（它们不知道那个 rank 已经不会来了），表现为「所有卡都卡住」。所以排查时要**按 rank 逐个看它在做什么**（py-spy、日志、GPU kernel 时间线），找到那个「没到集合通信点」的 rank，而不是只盯着报错的 rank。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **怎么让 NCCL 故障尽快暴露而不是干等？**  
**答：** ① 设置合理的超时：`NCCL_OP_TIMEOUT`（如 60–300 秒）、`TORCH_NCCL_ASYNC_ERROR_HANDLING=1`（超时后主动 abort 进程，而不是无限等）；② 用 watchdog/心跳：训练框架定期检查各 rank 是否还活着；③ 打开 NCCL 异步错误处理，让进程在通信出错时立刻报错退出，由调度器重启；④ 记录每个 rank 最后到达的 step，方便定位。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q134"></a>

### Q134. 【必考】loss spike 或 NaN 的排查流程？

**答：** 先分清现象：**spike 后恢复**（loss 突然升高又降回来，常见于数据问题、学习率、数值不稳定）还是**持续 NaN**（一直 NaN，通常是数值溢出、算子 bug、初始化问题）。
① **定位 step**：记录每个 step 的 loss、grad norm、各层激活/梯度范数、学习率，找到**第一次**异常的那一步（之后的都是污染）。
② **回看那一步的数据**：是否有异常样本（超长、乱码、重复、标签错误、格式异常）、是否某个 batch 的序列长度分布突变（长序列导致 attention logits 过大）、数据加载是否出错。
③ **查数值**：grad norm 是否爆炸（超过阈值）、是否 FP16 溢出（FP16 最大 65504，BF16 范围大一般不溢出，但 BF16 精度低也可能出问题）、attention logits 是否过大（没有 mask 或 softmax 数值不稳定）、loss scaling 是否异常（FP16 动态 loss scaling 失败）、是否新加了算子/改了并行（all-reduce 的数值误差）。
④ **查配置**：学习率是否过大、warmup 是否不够、weight decay、初始化、梯度累积的 scaling、是否开了 FP8（scale 溢出）、是否换了优化器。
⑤ **止损与验证**：回滚到上一个好的 checkpoint；跳过可疑数据重新跑；降学习率、加 gradient clipping（如 clip 1.0）；切 BF16；用激活重计算对比（看是不是某层数值问题）；打印各层梯度范数定位是哪一层爆了。
⑥ **事后**：记录 spike 的频率与幅度，定位到具体数据源或超参，而不是「等它自己恢复」。

<sub>![追问](assets/badges/follow.svg)</sub> **spike 后恢复了还要管吗？**  
**答：** 要管：① 反复 spike 会浪费算力（需要回滚重跑）、影响最终质量；② 可能是数据质量或优化器状态的慢性问题（比如某个数据源持续有噪声、Adam 二阶矩被异常梯度污染）；③ 如果 spike 后没有回滚，模型可能已经「记住」了坏的那一步。应该记录每次 spike 的 step、grad norm 峰值、数据来源，定位根因（是数据还是数值还是超参），而不是只看 loss 曲线恢复就放过。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **BF16 比 FP16 稳定，为什么还会 NaN？**  
**答：** BF16 的**范围**和 FP32 一样大（8 位指数），所以不容易像 FP16 那样溢出到 inf；但 BF16 的**精度**只有 7 位尾数（FP16 是 10 位），某些运算（累加、softmax、LayerNorm）在精度不足时会放大误差，或者出现除零、log(0)、sqrt(负数) 这类数学异常；另外 NaN 也可能来自数据本身（坏样本、标签越界）、学习率过大导致参数发散、或者 FP8 训练的 scale 溢出。所以「BF16 不溢出」不等于「不会 NaN」，还是要看数值计算和输入。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q135"></a>

### Q135. 【高频】GPU 掉卡、Xid 报错、ECC 错误怎么排查与止损？

**答：** 先认识几个现象：**掉卡**是 GPU 从总线上消失（`nvidia-smi` 看不到卡、或显示 ERR）；**Xid** 是 NVIDIA 驱动报告的错误码（在 `dmesg` 里能看到 `NVRM: Xid (PCI:...): 79` 这样的日志）；**ECC** 是显存纠错码错误（分 corrected 可纠正 / uncorrectable 不可纠正）。
排查步骤：① **看日志**：`dmesg | grep -i xid`、`nvidia-smi -q` 看 ECC 计数、row remap（行重映射）状态、GPU 是否掉线、温度/功耗；DCGM 的 GPU 健康指标（`dcgmi dmon`、`dcgmi health`）。② **认 Xid 号**：Xid 13/31 常与非法内存访问、应用 bug 有关；Xid 48/63/64 与 ECC 或行重映射相关；Xid 74 是 NVLink 错误；Xid 79 是 GPU 掉总线（掉卡）；Xid 94/95 是 ECC 错误；Xid 119/120 与 GSP 固件相关。③ **止损**：把节点标记为不可调度（drain）、把任务迁走或重启、必要时重启节点；如果是训练任务，从最近 checkpoint 恢复。④ **确认硬件**：对可疑节点跑 `dcgmi diag` 做 GPU 诊断、看 ECC 计数是否持续增长、NVLink 错误是否持续（`nvidia-smi nvlink -e`），持续异常就报修换卡。⑤ **预防**：定期健康检查（上线前 diag）、checkpoint + 自动续训、故障节点隔离与重调度、热备节点。

<sub>![追问](assets/badges/follow.svg)</sub> **ECC 错误一定要换卡吗？**  
**答：** 不一定：**单次、可纠正（corrected）**的 ECC 错误（单比特错误）可以观察，看计数是否持续增长；**不可纠正（uncorrectable / DBE，双比特错误）**会直接导致数据损坏或进程崩溃，通常要隔离该卡并报修。另外看 **row remap**（行重映射）是否耗尽：显存有坏行时硬件会重映射到备用行，重映射次数用完了再出错就危险了。判断标准：错误计数是否持续增长、是否出现不可纠正错误、row remap 是否接近上限。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **掉卡后训练任务怎么恢复？**  
**答：** 训练框架通常有自动重启（torchrun elastic、K8s 重启策略、自研调度器）：检测到进程退出/超时 → 把故障节点隔离 → 在剩余节点（或替换的热备节点）上重新拉起任务 → 从最近的 checkpoint 加载 → 继续训练。如果卡数变了（少了一张卡），需要弹性训练支持（调整 batch、学习率、并行度）或者用相同卡数替换节点。恢复时间 = 检测 + 调度 + 加载 checkpoint + 重算从 checkpoint 到故障点的步数，所以 checkpoint 频率和热备节点很关键。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q136"></a>

### Q136. 【高频】训练 loss 正常但评测指标明显掉点，怎么排查是不是数据或流程问题？

**答：** 「训练 loss 正常」只说明模型在**训练集分布**上拟合得不错，但评测掉点可能是**评测流程、数据、训练配置**里的任意一环。按顺序排查：
① **先确认评测本身有没有问题**（最常见、最容易被忽略）：评测脚本/版本是否变了？few-shot 示例是否一致？prompt 模板、chat template 是否和训练时匹配？tokenizer 版本是否一致？评测集是否被改动或泄漏进训练集？解码参数（温度、top_p、max_len、stop token）是否一致？——**两个模型的评测必须用完全相同的评测流程**才有可比性。
② **数据问题**：训练集与评测集**泄漏**（评测题出现在训练数据里，会导致评测虚高，反过来也可能是去重/过滤误删了评测相关的能力）；训练数据**分布偏移**（新数据配比变了，某类能力被挤掉）；**模板/格式错**：SFT 的 loss mask 错位（把 user 的话也算进 loss，模型学会复读 prompt）、chat template 和推理时不一致、EOS 位置错、多轮 role 顺序错；**去重过度**（把有用的重复模式删了）或**质量过滤太狠**（把难样本/长尾删了）。
③ **流程/配置问题**：数据配比与采样权重变了；课程学习/退火阶段的数据没按计划切换；**checkpoint 选点**（选了训练 loss 最低但泛化差的点，过拟合）；混合精度/量化改变；并行配置改变导致有效 batch size、学习率 schedule 变了；训练步数/学习率不对。
④ **模型侧**：过拟合（训练集 loss 一直降但验证集/评测升）；**灾难性遗忘**（只训某个领域，通用能力被挤掉——混入通用数据缓解）；RL/微调把某些能力挤掉（对齐税）。

<sub>![追问](assets/badges/follow.svg)</sub> **怎么快速判断是数据问题还是训练问题？**  
**答：** 做对照实验：用**同一评测脚本**分别评测「旧 checkpoint、新 checkpoint、旧数据训的模型、新数据训的模型」四个组合，看掉点跟谁走：跟数据走就是数据问题，跟 checkpoint 走就是训练过程问题。同时：① 看训练 loss 和**验证集**曲线是否分叉（分叉=过拟合）；② 抽查训练样本与评测样本的重叠（n-gram 匹配查泄漏）和格式；③ 如果 loss 正常但**所有任务普降**，优先怀疑评测流程/模板/数据模板问题，而不是模型能力问题。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么 loss 正常也可能模型变差？**  
**答：** 因为 loss 是「平均的交叉熵」，它对**简单的高频 token** 很敏感（模型把常见句式学好，loss 就降得很好），但对**评测真正考的能力**（长推理、代码、指令遵循、事实性）不一定敏感。比如 SFT loss mask 错位时，模型学会了复读 prompt，loss 反而可能更低，但评测全崩；再比如训练数据里简单样本占比高，loss 降得很好，但难任务能力没提升甚至退化。所以评测一定要按能力维度看，不能只看 loss。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q137"></a>

### Q137. 【高频】MoE 训练/推理出现负载不均、专家热点、all-to-all 变慢，怎么排查？

**答：** MoE 的性能问题经常不是「算得慢」，而是「**忙闲不均 + 通信等待**」：一部分专家被塞爆、其余专家空转，所有 rank 都要等最慢的那个，GPU 利用率看着不高、吞吐就是上不去。排查要先把问题分成「计算不均」和「通信慢」两类，再看是训练侧还是推理侧。

**先看哪些指标**（训练和推理通用）：① **每层每专家的 token 数分布**：看最大值/均值比、空专家比例、容量因子溢出（token dropping）比例——健康情况下 max/mean 在 1.5 以内，超过 2–3 说明热点严重；② **路由概率与偏置**：aux loss 值、aux-loss-free 的 bias $b_i$ 分布、路由熵（熵太低说明路由坍塌到少数专家）；③ **all-to-all 耗时占比**：dispatch 和 combine 各占 step 多少（DeepEP/NCCL 计时、nsys 时间线）；④ **各 rank 的耗时方差**：每个 rank 的 GEMM 时间、token 数、显存占用，看是不是某几张卡特别慢；⑤ **EPLB 重排记录**：重排频率、迁移的专家数、迁移耗时；⑥ **慢节点/网络**：某 rank 的 all-to-all 等待、NVLink/IB 错误计数（Q83）。

**常见原因**：训练侧——① 路由坍塌：aux loss 权重太小、学习率太大或初始化不好，少数专家吸走大部分 token；② 数据分布偏移：某个领域的数据突然变多，对应专家过载；③ bias 更新太快/太慢（aux-loss-free 的 bias 用固定步长更新，步长不合适会震荡或跟不上）；④ EP 组跨机：EP 组超过单机 8 卡，all-to-all 走 IB，消息小、跳数多，延迟放大（Q62/Q69）；⑤ grouped GEMM 的 M 维碎片：每个专家分到的 token 数差异大，GEMM 形状零碎、tensor core 利用率低（Q71）。推理侧——⑥ 请求分布突变：某类 prompt（代码/数学/某语言）集中，热点专家副本不够；⑦ EPLB 更新不及时或副本放置不均；⑧ 大 batch 下 all-to-all 消息大、跨机拥塞；⑨ 某个 EP rank 的慢节点或显存压力（热点专家所在卡 KV/激活更重）。

**排查顺序**：① 用监控和 nsys 定位是计算慢还是通信等——如果各 rank 计算时间接近但大量时间在等 all-to-all，是通信/负载问题；如果个别 rank 计算时间明显长，是负载或慢节点；② 打印专家负载直方图（按层），看是全局性偏斜还是个别层；③ 看 EP 组是否跨机、是否走了 NVLink、网络有没有拥塞/丢包；④ 训练侧查 loss、aux loss、bias 曲线、数据配比和学习率；⑤ 推理侧查请求分布、EPLB 是否生效、冗余专家副本是否均衡；⑥ 看是否和最近变更相关（改并行配置、换数据、升级 kernel）。

**修复手段**：训练侧——调 aux loss 系数或 bias 更新速率（步长）、加 capacity factor（允许丢弃/改道）、把 EP 放机内、做负载感知的专家放置（类似 EPLB 的在线重排）、检查数据采样是否偏斜、必要时给热点专家加冗余副本（Q70）。推理侧——EPLB 周期重排 + 冗余专家、EP 组缩到机内、DeepEP 低延迟 kernel + 双流 overlap（Q65）、PD 分离下 decode 用较小 EP（Q69）、按负载动态扩缩、限制单请求的路由突发。最后注意：**负载均衡和吞吐/精度是三方权衡**——强均衡（大 aux loss / 丢 token）会伤精度，完全不均衡会伤性能，要按业务调。

<sub>![追问](assets/badges/follow.svg)</sub> **训练时专家负载不均，为什么不能只靠加大 aux loss？**  
**答：** 因为 aux loss 是「用精度换均衡」：加大系数会把路由强行拉平，但模型本来需要某些专家专门处理特定模式（比如代码、数学），强行均衡会削弱专家的专业化，效果掉点；而且 aux loss 和主 loss 的梯度会互相拉扯，系数太大训练不稳定。aux-loss-free 的思路（Q61）是给每个专家一个只加在「选 top-k」打分上的 bias $b_i$，按负载动态调（过载专家降 bias、空闲专家升 bias），不进入主 loss 的梯度，避免干扰模型质量；DeepSeek-V3 用这个方法把负载均衡和精度解耦。实际还会配合容量因子、丢弃策略、EP 放机内等工程手段。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **推理侧 EPLB 和冗余专家是怎么缓解热点专家的？**  
**答：** EPLB（Expert Parallel Load Balancer，Q70）周期性统计每个专家的实际负载（收到的 token 数），用启发式算法重新分配专家到各 rank：把高负载专家尽量分散到不同卡、把冷门专家打包放一起，必要时把热点专家的权重复制多份（冗余专家）放到不同 rank，路由时把 token 发往任一副本，相当于给热点专家「扩容」。代价是：① 重排要迁移几十 GB 的专家权重，迁移期间吞吐受影响，所以更新频率不能太高（几分钟级或按负载变化触发）；② 冗余副本占显存，副本数受显存限制；③ 副本之间的负载统计要准，否则会出现「副本不均」；④ 推理请求分布变化快时，EPLB 有滞后，需要配合 prefix/路由层的负载均衡（Q126/Q131）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q138"></a>

### Q138. 【高频】RL / GRPO 训练不收敛、reward 塌缩、KL 爆炸或 rollout 吞吐暴跌怎么排查？

**答：** RL（GRPO / PPO / Agentic RL）把「推理引擎 + 奖励验证器 + 训练引擎 + 权重同步」串成一个闭环，任何一个环节出 subtle bug，表现出来的都是 **reward 不涨或突然掉零、输出乱码/变短/无限复读、KL 散度飙升、或者每步耗时暴涨**。排查必须按「**指标诊断 → 数值一致性 → 算法与数据 → 系统吞吐**」四步走：

① **先盯六条核心曲线**：`reward mean/std`、`response length`（平均与 P99 长度）、`KL divergence`、`policy entropy`（策略熵）、`clip ratio`（被 PPO/GRPO clip 截断的比例）、以及 `rollout / weight_sync / train` 三段耗时占比。
- **熵掉到接近 0 + reward 停滞**：策略过早坍塌，不再探索（温度太低、KL 系数太大或 lr 太大）；
- **KL 突然指数飙升 + 输出乱码/中英混杂**：学习率过大、梯度没裁、或训练与推理精度/算子不一致导致 importance ratio 爆炸；
- **response length 暴涨到 `max_tokens`**：模型在刷长度骗分（reward hacking）或陷入死循环复读；
- **组内 `reward std == 0` 比例极高**：题目太简单（全对）或太难（全错），GRPO 优势 $A_i = (r_i - \text{mean})/\text{std}$ 全为 0，白算了一堆无效 rollout。

② **最隐蔽的头号 infra 坑——训练侧与推理侧 logprob 不一致（Train-Inference Mismatch）**：
rollout 用 vLLM/SGLang（FP8 权重、PagedAttention、不同 RoPE/chat template），训练用 FSDP/Megatron（BF16、FlashAttention）。哪怕两者在同一个 token 序列上算出的 `old_logprob` 差了 0.05，经过 `exp(new_logprob - old_logprob)` 放大后，importance ratio 就会剧烈抖动，导致 clip ratio 飙升、训练直接崩盘！
**必查项**：用同一批 rollout 样本，在权重未更新前分别用推理引擎和训练引擎算一次 logprob，看 `max |logp_train - logp_infer|`——健康应极小，若明显偏大，立刻查：① 权重同步/reshard 是否转错了矩阵转置、QKV 顺序、MoE 专家顺序或 FP8 scale；② chat template、BOS/EOS、padding mask、position_id 是否对齐；③ 是否忘了在权重同步后清空推理引擎的 **prefix cache / KV Cache**（旧权重算的 KV 残留是极常见的致命 bug！）。

③ **排查 Reward 与 Verifier**：抽样打印 20 条高分和低分样本！看是不是规则验证器解析格式有 bug（比如 LaTeX 答案没提取出来全判 0 分）、沙箱超时全判失败、或模型找到了 reward hacking 捷径（输出空串/特定模板骗高分）。

④ **排查 Rollout 吞吐暴跌**：看 `rollout` 阶段是否被少数超长尾部样本卡死（straggler：512 条里 511 条 10 秒结束，1 条生成 32K 卡 3 分钟）；看 KV 池是否频繁抢占重算；看权重同步是否每次都触发了 CUDA Graph 重捕获或全量 CPU 中转（Q97、Q129、Q152）。

<sub>![追问](assets/badges/follow.svg)</sub> **权重同步后忘了清 Prefix Cache 会出现什么诡异现象？**  
**答：** 推理引擎会拿着「旧策略权重算出来的历史 KV」去拼接「新策略权重算出来的后缀」，导致生成结果与训练侧重算的 logprob 出现系统性偏差：前期看似正常，跑几十步后 KL 莫名其妙越漂越大、clip ratio 飙高、最后策略崩溃。所以每次 `update_weights` 完成后，必须显式调用推理引擎的 `reset_prefix_cache` 清空残留 KV。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **GRPO 里「全对或全错的组（std=0）」怎么解决？**  
**答：** 用 **Dynamic Sampling（动态采样，如 DAPO 的做法）** 或**在线难度过滤**：rollout 时如果一个 prompt 采出的 $G$ 条回答奖励方差为 0（全 1 或全 0，没有梯度信号），就丢弃该组并继续采样补足有效 batch，同时维护 prompt 难度分桶，把长期全对/全错的题降权，把算力集中在「模型半会半不会」的高信息量区间。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q139"></a>

### Q139. 【必考】线上 TTFT 抖动、P99 飙升怎么查？

**答：** TTFT 抖动、P99 飙升意味着「少数请求等了很久」，先分**请求侧**和**系统侧**两条线查：
**请求侧**：① 输入长度分布是否变长（长 prompt 的请求变多了？prefill 是 $s^2$ 的 attention，长 prompt 的 TTFT 涨得很快）；② 前缀缓存命中率是否下降（system prompt 模板变了、带了时间戳/随机 ID、或者流量变得随机导致前缀不再重复）；③ 是否有突发流量（QPS 突然翻倍，排队变长）；④ 是否有超长输出请求占用资源。
**系统侧**：① **队列等待时间**（请求在等待队列里排了多久）是否变长——这通常是最主要的来源；② batch 内 token 数、**抢占次数**是否上涨（KV 池不够时抢占、重算，TTFT 和 TPOT 都变差）；③ prefill 是否被 decode 拖住（chunked prefill 是否生效、token budget 是否合理）；④ **KV 池使用率**是否接近满；⑤ **CPU 是否瓶颈**（overlap scheduling 与 CUDA Graph 是否生效，CPU 调度慢会让 GPU 空泡、每拍变长）；⑥ 是否与某次发布相关（新模型、新量化、新调度参数、新并行配置）。
排查手段：按输入长度分桶看 P99（是长请求拖累还是所有请求都变差）；按实例看是否只有个别实例异常（负载不均、热点实例）；用 nsys 看单步时间线（CPU 空泡、抢占、kernel 变慢）；看引擎日志里的调度统计（每拍 token 数、preempted 数、cache hit rate）。

<sub>![追问](assets/badges/follow.svg)</sub> **如何区分 TTFT 抖动是「队列排队慢」还是「Prefill 本身算得慢」？指标怎么拆？**  
**答：** 必须把端到端 TTFT 拆成四段打点：`TTFT = 网关与分词耗时 + 引擎队列等待时间（queue_time） + KV 拉取/换入时间（PD/offload 场景） + 纯 Prefill 计算时间（prefill_exec_time）`。如果 `queue_time` 占大头，说明是并发超载、chunked prefill 预算太小或被长请求堵队头；如果 `prefill_exec_time` 异常拉长，说明是前缀缓存命中率暴跌、输入长度分布变长、发生了抢占重算或 GPU 降频/慢卡；扩容导致 P99 变差则重点排查前缀缓存被打散与新实例冷启动（见 Q142）。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **TTFT 和 TPOT 哪个更容易受抖动影响？**  
**答：** TTFT 更容易受排队和 prefill 影响：新请求要排队、长 prompt 要算很久、前缀缓存不命中就要完整 prefill，所以 TTFT 的方差很大；TPOT 主要受每拍计算量（batch 大小、prefill 插入、抢占）影响，相对稳定但也会因为长 prefill 插入而抖动。用户对 TTFT 的容忍度通常更低（等很久没反应），所以线上更关注 TTFT 的 P99。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q140"></a>

### Q140. 【必考】推理服务 OOM 怎么定位？

**答：** 先分清 OOM 发生在**什么时候**：① **启动时 OOM**：权重 + 运行时开销 + 配置的 `gpu_memory_utilization` 超过了显存（比如 70B BF16 140GB 想单卡 80GB 跑，或者 utilization 设 0.95 但运行时还需要更多）；② **运行中 OOM**：KV 池耗尽（并发太高、上下文太长、请求数超过预期）、某类超长请求把池吃满、CUDA Graph 捕获占显存、torch.compile 编译缓存、内存碎片；③ **某类请求触发**：超长输入、多模态（图像 token 多）、大 batch prefill 的激活峰值、多 LoRA 加载。
排查手段：`nvidia-smi` 或 DCGM 看显存曲线（是缓慢上涨还是瞬间打满）；引擎日志看 **KV 池使用率、block 分配、抢占次数**；`torch.cuda.memory_summary()` 看 allocated vs reserved（是否碎片）；对比正常与异常请求的特征；限制 `max_model_len`、`max_num_seqs` 看能否复现。
修复方向：调低 `gpu_memory_utilization` 给运行时留余量（比如 0.9）；限制最大上下文长度和并发；开 KV 量化（FP8）或 offload；减少 CUDA Graph 分桶数（省显存）；排查泄漏（请求结束后 block 没释放、异常路径没清理）；排查是否有超大 batch 的 prefill（chunked prefill 限制每拍 token 数）。

<sub>![追问](assets/badges/follow.svg)</sub> **KV 池没满但还 OOM 是什么原因？**  
**答：** 因为显存不只有 KV 池：还有权重、激活、CUDA Graph、临时 workspace、通信 buffer、torch 的 caching allocator 碎片。常见情况：① **显存碎片**：KV 池是预分配的大块，但非 KV 的大块临时分配（大 batch prefill 的激活、logits）找不到连续空间；② **激活峰值**：prefill 时 batch 内 token 数很大，中间激活（MLP 中间层、logits）瞬间占用大量显存；③ **CUDA Graph 预留**：每个 batch 分桶的图都要占显存；④ 某次异常请求的超长 KV 把池吃满后没释放（泄漏）。看引擎的 allocated 与 reserved 差异、以及 block 使用率就能区分。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **`torch.cuda.memory_summary()` 里 allocated 远小于 reserved 却 OOM，怎么判断和解决显存碎片？**  
**答：** 这说明 PyTorch Caching Allocator 占住了大量显存块，但被切得支离破碎，无法凑出一块**连续虚拟地址**来满足当前大张量（如大 batch prefill 激活或大词表 logits）的申请。排查与解决：① 在环境变量开启 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`（利用 CUDA 虚拟内存管理把离散物理页拼成连续虚拟段，极大缓解碎片）；② 限制 `max_num_batched_tokens` 削平瞬时大块激活峰值；③ 避免在推理热路径频繁创建/释放变长临时大张量（改为预分配 buffer 复用）；④ 若开启了过多 CUDA Graph 分桶，适当精简分桶档位以释放固定预留池。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q141"></a>

### Q141. 【高频】GPU 利用率低但请求在排队，怎么查？

**答：** 这个现象很矛盾：「有请求在排队」说明系统还有活干，「GPU 利用率低」说明 GPU 在空转——说明**调度器认为不能把更多请求塞进 GPU**，或者**GPU 在等某些东西**。按下面几条查：
① **CPU 瓶颈**：调度循环、Python 开销、tokenizer/detokenizer、采样在 CPU 上跑，GPU 每拍算完要等 CPU 准备下一拍。用 nsys 看 GPU 时间线的空泡、CPU 线程在干什么；用 `pidstat` 看是不是单核打满。优化：CUDA Graph、overlap scheduling、把热路径下沉到 C++、异步 detokenize（Q46）。
② **同步点**：每步里的 `.item()`、`torch.cuda.synchronize()`、日志/指标采集同步、把 GPU 结果读回 CPU 做判断，都会让 CPU 和 GPU 串行化。
③ **KV 不足**：调度器为了安全把 batch 压小（`max_num_seqs` 太大但 KV 池不够），或者频繁抢占/重算。看 **KV 池使用率**是否接近 100%、**preempted 计数**是否上涨（Q44）。
④ **负载不均**：长请求占满某些实例，短请求在其他实例排队；或者某些实例被热点前缀/热点用户压住。
⑤ **PD 分离配比失衡**：prefill 池空转等 decode，或 decode 池空转等 prefill。
⑥ **kernel 太小/太多**：小模型 decode 的 kernel launch 开销占比高（每拍要 launch 几百个 kernel），上 CUDA Graph、算子融合、persistent kernel（Q45、Q94）。
⑦ **batch 内长度差异**：长序列的 attention 拖慢整拍，短请求被拖累；padding 浪费算力。

<sub>![追问](assets/badges/follow.svg)</sub> **怎么区分「CPU 瓶颈」和「KV 不足」？**  
**答：** 看指标：① **KV 池使用率**接近 100%、`preempted` 计数持续上涨、TTFT/TPOT 尾部变差 → KV 不足；② GPU 时间线有大段空泡、CPU 单核打满、nsys 里 CPU 线程在跑调度/采样、ITL 远大于单步计算时间 → CPU 瓶颈。也可以做对照实验：临时调大 `max_num_seqs`（如果 KV 够，batch 会变大、吞吐上升，说明之前是被配置限制）或关掉 CUDA Graph（如果吞吐明显下降，说明之前 CPU launch 开销占比高）。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **排队指标看哪个？**  
**答：** 看「等待队列长度」和「排队等待时间」（从请求进入到开始 prefill 的时间），以及「每实例并发数」和「batch 内 token 数」。如果等待队列长但 GPU 利用率低，基本可以确定是上面某个「调度器不敢塞」或「CPU 喂不饱」的问题；如果等待队列长且 GPU 利用率高，那才是真的容量不够，需要扩容或优化。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q142"></a>

### Q142. 【高频】扩容后吞吐不升反降怎么查？

**答：** 扩容（加实例/加卡）后吞吐反而下降，通常是「新增的资源没有和原有系统协同好」，按下面几条查：
① **路由与负载均衡**：是不是按前缀缓存感知路由的？如果没有，请求被随机分散，导致缓存命中率下降（见下）；是否有热点实例（某些实例分到大部分长请求）或长请求集中；负载均衡器是否把新实例当成了「已预热」的实例。
② **前缀缓存被打散**：缓存是**实例本地**的（GPU 显存里）。加机器后，同一个前缀（system prompt、few-shot）的请求被分到不同实例，每个实例都要重新 prefill 一遍，命中率下降 → prefill 算力变多 → 吞吐下降。这是「加机器反而变慢」最常见的原因。解决：**前缀感知路由**（按前缀哈希把相同前缀的请求路由到同一实例）、共享 KV 池（Mooncake/LMCache）、或者按会话亲和路由。
③ **并行与通信**：如果扩容改动了并行配置（比如 TP 组跨机了、EP 组变大了），跨机通信增加、all-to-all 延迟上升，单实例吞吐下降。
④ **新实例本身**：是否预热（权重加载、CUDA Graph 捕获、torch.compile 编译、前缀缓存为空）？配置是否一致（`max_num_seqs`、量化、并行度、token budget）？
⑤ **下游瓶颈**：网关、tokenizer、存储、监控、日志、负载均衡器本身成为新瓶颈（连接数、带宽、CPU）。
⑥ **PD 分离下配比失衡**：prefill 池扩了但 decode 池没扩（或反之），瓶颈没被解决。
⑦ **资源争抢**：新实例和旧实例共享网络/存储/CPU，互相抢带宽。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么前缀缓存会让「加机器」变慢？**  
**答：** 前缀缓存存在每个实例自己的 GPU 显存里（或本地分层缓存里）。原来 2 个实例，每个实例都能命中同一批高频前缀；加到 8 个实例后，同一个前缀的请求被分散到 8 个实例，每个实例都要各自算一遍这个前缀的 prefill，总 prefill 算力变多、GPU 有效吞吐下降。解决办法：**前缀感知路由**（按请求前缀的哈希路由到固定实例，保证相同前缀落到同一实例）、**共享 KV 池**（Mooncake、LMCache 把 KV 放到共享存储，任何实例都能取）、或会话亲和（同一会话/用户路由到同一实例）。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **怎么验证是缓存问题？**  
**答：** 看监控里的 **prefix cache hit rate**（命中率）扩容前后是否明显下降；对比「扩容前 2 实例」和「扩容后 8 实例」在相同流量下的「每实例 prefill token 数」和「平均 TTFT」；做一个实验：把路由改成按前缀哈希（或把流量只打到一个实例）看吞吐是否恢复。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q143"></a>

### Q143. 【高频】投机解码上线后反而变慢怎么查？

**答：** 投机解码的理论加速依赖三个条件：**接受率高、验证成本低、batch 不大**。任何一个不满足，就可能变慢。逐条查：
① **看接受率 $\alpha$**：草稿模型和目标模型分布差异大（比如草稿太小、不是同源）、温度高（采样随机性大、更难猜）、任务类型不匹配（长 CoT 自我纠错、开放式创作、数学推理的转折），都会让接受率低、猜了白猜。监控指标：每步平均接受的 token 数、拒绝率、每请求实际加速比。
② **看 batch**：batch 很大时目标模型已经接近算力受限，验证 $k+1$ 个位置要多做 $k$ 倍的计算，草稿省下的带宽优势消失，甚至变慢。投机解码在小 batch、低并发时收益最大（Q28）。
③ **看草稿开销**：草稿模型太大/太慢（比如草稿是 7B、目标是 70B，草稿开销占比高）；草稿与目标没有共享 KV 或前缀，导致草稿要重复算前缀；草稿的 kernel 没有优化（没用 CUDA Graph、没融合）。
④ **看实现**：验证用的 tree attention / mask 是否有额外拷贝和内存开销；投机是否破坏了 CUDA Graph（导致每步重新 capture 或回退 eager）；是否引入了额外的 CPU-GPU 同步（比如每步要把接受结果读回 CPU 决定下一步）。
⑤ **看端到端**：投机改变了输出分布（虽然数学上等价，但采样实现细节可能让输出变长/变短），如果输出变长则总耗时反而增加。
修复：调小草稿长度 $k$（比如从 5 降到 2–3）；按任务和温度自适应开关（确定性高的任务开、创造性任务关）；换同源 MTP 草稿头或 EAGLE 特征级草稿（接受率更高）；限制在小 batch 使用；优化草稿 kernel 与 CUDA Graph 兼容。

<sub>![追问](assets/badges/follow.svg)</sub> **投机解码在什么 batch 下最划算？**  
**答：** 小 batch、低并发时最划算：这时 decode 是**纯带宽受限**（每步主要时间是把权重读一遍），验证 $k+1$ 个位置几乎不增加权重读取（权重只读一次、复用给 $k+1$ 个位置），所以只要接受率不太低，就能接近线性加速。batch 大到 GPU 接近算力受限后，验证多 token 的计算变成额外负担，收益递减甚至为负，所以要按 batch 动态开关或调小 $k$。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **怎么评估投机解码的真实收益？**  
**答：** 要端到端对比：同一批请求、同样的输出长度分布、同样 SLO，对比「开/关投机」的 **TPOT、吞吐、GPU 利用率、每请求平均接受 token 数**，并且看 **P99**（接受率差的请求可能反而变慢）。不能只看「平均接受率」或「理论加速比」。另外要确认输出质量没变（采样等价性）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q144"></a>

### Q144. 【高频】量化上线后精度掉点怎么定位？

**答：** 先控制变量：**用同一套评测脚本、同样的采样参数（温度、top_p、max_len）、同样的 prompt 模板**，对比 BF16 原模型和量化模型，确认掉点是真的、且掉在哪些任务上（通用对话、数学、代码、长上下文、多语言，还是特定能力）。
① **看掉点范围**：是所有任务都掉一点，还是某个任务明显掉（比如长上下文、代码）？长上下文掉点常是 **KV 量化**叠加导致；数学/代码掉点常是 **权重或激活量化**导致。
② **分层排查**：是只压权重（W4A16/W8A16）还是权重+激活都压（W8A8）？激活量化更容易掉点（outlier 问题，见 Q54）；group size 是否太小（精度差）还是太大（kernel 慢）？scale 是否 per-tensor 导致 outlier 被截断？是否有敏感层（第一层、最后一层、lm_head、attention 的某些投影）应该保留高精度？
③ **看推理侧**：KV 量化是否和权重量化叠加；量化后模型输出是否变长、重复、格式不稳（质量下降的间接表现）。
④ **对比工具**：逐层输出误差（余弦相似度、相对误差）、困惑度（perplexity）、任务指标；用校准数据分布 vs 线上分布分别测。
⑤ **修复**：换量化算法（AWQ/GPTQ 调参、SmoothQuant 调 $\alpha$）；调 group size（128 → 64）；混合精度（敏感层保 BF16/FP8）；用更贴近线上分布的校准数据；上 FP8 替代 INT4；必要时 QAT 微调。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么离线困惑度正常但线上任务掉点？**  
**答：** 因为**分布不一致**：线上输入是长上下文、带系统提示、带工具返回、多语言、结构化格式，而校准集通常是通用语料；量化误差在分布外的输入上更容易放大（离群激活、长序列累积误差）。另外线上还有采样（温度、top_p）、结构化输出约束、多轮对话，量化会改变概率分布的尾部（低概率 token 的排序变了，采样结果就不同）。所以校准集要覆盖线上场景，评测要按业务指标（不是只看困惑度），并且要做线上 A/B。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **怎么判断是量化的问题还是 prompt/版本的问题？**  
**答：** 做 A/B 对照：同一份评测集、同一个 prompt 模板、同一个采样参数，只切换「BF16 vs 量化」这一个变量；如果掉点只出现在量化版本，就是量化问题；如果两个版本都掉，就是 prompt 模板、评测集、或模型版本变了。最好保留上一个版本的模型和评测基线，每次上线都跑回归。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="s14"></a>

## 十四、数据与训练工程（Q145–Q152）

<a id="q145"></a>

### Q145. 【高频】sequence packing 怎么做？attention mask 与 position id 怎么处理？

**答：** 先说为什么需要 packing。训练时一个 batch 里的样本长度参差不齐：如果按 batch 内最长的那条来 padding（把短的补到一样长），短样本后面的 padding 位置虽然不参与 loss，但**计算照样要做**（矩阵乘的 M 维是总长度），算力白白浪费。样本越短、长度差异越大，浪费越严重——短样本为主的 SFT 数据集，padding 浪费可能高达 30%–50%。
**sequence packing** 就是把多条短样本**首尾拼成一条长序列**（用 EOS 或专门的分隔符隔开），让一条序列里塞满多个样本，padding 比例大幅下降，token 利用率能从 50% 提到 90% 以上。具体做法：① 把样本按长度排序，用装箱算法（如 best-fit decreasing）把短样本拼到接近目标长度；② 在每条样本末尾加 EOS/分隔符；③ 训练时对这条长序列做一次前向。
关键是**三个「不能串」**：
① **attention mask**：拼在一起的样本之间**不能互相看到**，否则前一条样本的内容会「泄漏」给后一条，模型会学到跨样本的错误依赖。做法是构造**块对角（block-diagonal）的 mask**——每个样本只对自己之前的 token 可见，不同样本之间完全隔离。如果直接构造 $s \times s$ 的 mask 矩阵，显存和计算都贵，实际用 FlashAttention 的 **varlen 接口**：传一个 `cu_seqlens`（累积序列长度，比如 `[0, 100, 250, 500]` 表示 3 条样本长度分别 100、150、250），kernel 内部按段计算 attention，不需要显式 mask，又快又省显存。
② **position id**：每条样本的 position id 必须**从 0 重新开始计数**。如果整条拼起来的序列用连续的 0,1,2,...,500，那么第二条样本的位置就是 100,101,...，RoPE 会以为它离前面的 token 很远、位置编码全错。做法是按 `cu_seqlens` 给每条样本生成 0 开始的 position id。
③ **loss mask**：padding、分隔符、以及不需要学的部分（SFT 里的 user/system token）都要 mask 掉（label 设为 -100），只对 assistant 的回答算 loss。
另外注意：按长度排序后要**打散顺序**（shuffle 或按 batch 内随机），避免训练时总看到相同长度分布的样本造成偏差；长上下文训练时不要把超长样本截断得太狠。

<sub>![追问](assets/badges/follow.svg)</sub> **变长序列还要分桶吗？**  
**答：** 要，两者解决不同层面的浪费：**packing** 解决「一条序列内塞多个样本」，减少 padding；**分桶（bucketing）** 解决「一个 batch 内样本长度差异大」——把长度相近的样本分到同一个 batch，batch 内最长的那个不会比其他的长太多，padding 少、计算均衡。两者通常一起用：先按长度分桶，再在桶内做 packing，并配合**动态 batch**（每批的 token 总数接近固定预算，长度长的样本少放几条、短的样本多放几条），让每步的计算量稳定、GPU 利用率高。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **sequence packing 会不会改变有效 batch size 和梯度缩放？**  
**答：** 会，这是 SFT 里极易踩的坑！如果用「每条打包序列算一次平均 loss，再对 batch 取平均」，那么塞了 10 条短样本的序列里每条短样本的权重只有单独 1 条长样本的 $1/10$；更严重的，分布式梯度累积时不同 micro-batch 里的有效（非 mask）token 数不同，直接平均会引入长度偏差。正确做法是**按全局有效 token 总数归一化 loss**（`sum(token_loss) / total_valid_tokens_across_global_batch`），确保每个有效预测 token 权重一致。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q146"></a>

### Q146. 【高频】DataLoader 成为瓶颈怎么定位与优化？

**答：** 现象很好认：训练时 GPU 利用率**周期性掉到很低**（锯齿状），每个 step 有固定一段时间 GPU 在等；用 profiler 看，`dataloader` 的等待时间（step 时间减纯计算时间）占比很高。本质是**数据准备（读盘、解码、tokenize、collate、拷贝到 GPU）比 GPU 计算慢**，GPU 在等数据。
怎么定位：把数据链路拆开分别计时——**读盘 IO**（文件系统/对象存储读数据）、**解码**（图片/视频解码、文本解码）、**tokenize**（CPU 上跑分词）、**collate**（拼 batch、padding、packing）、**H2D 拷贝**（CPU→GPU），看哪一段最慢；同时看 dataloader 的 **prefetch 队列是否经常空**、worker 进程是否 CPU 打满、是否受 GIL 限制（Python 单进程瓶颈）。
优化手段：① **多 worker + prefetch**：`num_workers` 开多个进程并行读和预处理，`prefetch_factor` 提前准备下一批；② **pin_memory + 异步拷贝**：用锁页内存，让 H2D 拷贝和计算重叠；③ **预处理离线化**：这是收益最大的一招——把 tokenize、packing、图像 resize 等重活**提前离线做完**，训练时只读已经处理好的二进制文件（memmap、WebDataset、parquet、arrow 格式），训练阶段几乎只做「读 + H2D」；④ **顺序读大文件而不是随机读小文件**：把样本打包成大的 shard 顺序读，避免海量小文件随机 IO 的元数据开销（对象存储尤其怕小文件）；⑤ **减少 Python 开销**：用 numpy/torch 向量化 collate，避免每条样本构造大量 Python 对象；⑥ **用专用库**：NVIDIA DALI（GPU 解码/增强）、torchdata 流式加载、ffrecord/WebDataset；⑦ **本地 NVMe 缓存**：把热数据放本地盘；⑧ **让读取与训练重叠**：异步预取、双缓冲。

<sub>![追问](assets/badges/follow.svg)</sub> **worker 越多越好吗？**  
**答：** 不是。worker 是独立进程，每个都要占内存（可能复制一份数据缓存）、抢 CPU 核和内存带宽、上下文切换开销也随进程数增加；worker 太多反而会互相拖慢，甚至把内存吃爆 OOM。一般按 **CPU 核数、IO 类型（本地盘/网络盘）、样本大小、预处理重不重** 来调：IO 密集（读远程存储）可以多开，CPU 密集（解码/分词）按核数开，然后看监控——如果 GPU 已经不等数据了，再多开就是浪费。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么 tokenize 会成为瓶颈？**  
**答：** 因为 tokenize 是**纯 CPU 的串行文本处理**（BPE/Unigram 的分词算法、正则、字符串操作），速度大概是每核每秒几十万到几百万字符，一条几 KB 的样本可能要毫秒级。如果训练时在线 tokenize，每个 step 要处理几千条样本、几百万 token，CPU 根本来不及，GPU 就在等。解决办法就是**离线 tokenize**（把 token id 直接存进训练文件），训练时只读 token id 数组——这是大模型训练的标准做法。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q147"></a>

### Q147. 【高频】SFT 的 loss mask 与多轮对话数据怎么组织？

**答：** 先说 SFT（监督微调）在学什么：给定一段对话，让模型学会「看到前面的内容，应该生成 assistant 的回复」。所以**只对 assistant 的回复算 loss**——如果把 system、user、tool 的内容也算进 loss，模型就会学会「生成用户的话」和「复读 prompt」，而不是「回答问题」。
**loss mask 的做法**：把输入 token 序列送进模型，得到每个位置的 logits 和 label；label 里 **system、user、tool 的 token 以及 padding 都设为 -100**（PyTorch CrossEntropyLoss 的 `ignore_index`，不计入 loss 也不产生梯度），只有 **assistant 的 token** 保留真实 token id 算交叉熵。注意 label 是「右移一位」的：位置 $t$ 的 logits 预测位置 $t+1$ 的 token，所以 mask 要对齐这个偏移。
**多轮对话的组织**：把整段对话按 chat template 拼成一条序列，比如 `<|system|>...<|user|>...<|assistant|>回复<|end|><|user|>...<|assistant|>回复2<|end|>`；通常**每一轮 assistant 的回复都算 loss**（让模型学会每一轮的回答），也可以只算最后一轮（视训练目标而定，比如有些场景只想学最终回答）。要点：① **chat template 必须和推理时完全一致**（角色标记、分隔符、空格、换行都要一样），否则训练和推理分布不匹配，模型输出格式乱；② **EOS（结束符）必须作为可学习的 token**，否则模型学不会什么时候停，会一直生成；③ 工具返回、系统提示也要 mask 掉（模型不需要学「生成工具返回」）；④ 序列超长时截断策略要保留**关键轮次**（比如保留最近的对话、或保留第一轮和最后一轮），不能简单从尾部截断把答案截掉；⑤ padding 和 packing 时 loss mask 要对齐（packing 的每条样本边界都要处理）。

<sub>![追问](assets/badges/follow.svg)</sub> **loss mask 错位会有什么现象？**  
**答：** 典型现象：① 模型**学会生成 user 的话或复读 prompt**（因为 user 的 token 也被算进 loss 了）；② 输出格式不稳（学会了不该学的角色标记位置）；③ **评测明显掉点但训练 loss 看起来正常甚至更低**（因为 loss 算的是错位置的、更容易预测的 token）；④ 多轮对话里模型抢着说下一轮用户的话。排查方法很简单：打印一条样本的「token 序列」和「label 序列」逐位对照，看哪些位置该是 -100、哪些位置该是真实 token，偏移一位都能看出来。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么 chat template 必须和推理一致？**  
**答：** 因为模型学的是「这种格式下的下一个 token 分布」。训练时用 `<|user|>\n问题<|assistant|>\n回答`，推理时如果模板变成 `User: 问题\nAssistant: 回答`，模型看到的输入分布和训练时不同，就会输出奇怪的东西（继续写 user、重复问题、格式错乱）。这也是很多「模型微调后效果不好」的隐蔽原因——不是模型不行，是模板对不上。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q148"></a>

### Q148. 【高频】大规模预训练与合成数据流水线（去重、配比、过滤、去污染与防模型塌缩）如何工程化？

**答：** 大模型数据工程不是一次性脚本，而是一套处理 **PB 级原始语料 + 亿级合成样本**的分布式流水线，核心围绕五个工程环节：
① **大规模去重（Dedup）**：海量网页与合成语料里重复内容极多，重复样本会偷偷拉高局部权重、诱发模型记忆而非泛化并浪费 token 预算。工程上用 Spark / Ray / Rust 分布式管线做**精确哈希去重 + MinHash/LSH 近似去重**（文档级与段落级结合），并对评测集做严格的 **n-gram（如 13-gram）与语义去污染（Decontamination）**，防止评测泄漏导致指标虚高。
② **质量过滤与打分**：粗筛靠确定性规则（长度、乱码、重复行、语言识别、PII 脱敏），精筛用轻量分类器/奖励模型批量打分（GPU 批处理推理），按领域（代码、数学、论文、网页）分别设定阈值，避免用单一规则把代码/数学长尾误杀。
③ **数据配比与分阶段退火**：用小模型做配比消融，主训练阶段均衡覆盖多域，**退火（Annealing）阶段**大幅拉高高质量数学、代码、推理与长文比例；所有配比权重、随机种子与数据血缘必须版本化（Data Lineage），保证任意 checkpoint 可追溯复现。
④ **合成数据闭环与验证过滤**：高质量数学、代码、长 CoT 稀缺，工程上通过「多教师模型 + 多温度/多模板生成 → **可验证过滤（代码跑单测、数学验算答案、多模型交叉一致性）** → MinHash 去重与去模板化」批量生产。没有验证器的纯合成数据噪声大，几乎不可直接入库。
⑤ **防止模型塌缩（Model Collapse）**：纯合成数据递归自训会让输出分布越收越窄、句式高度模板化。工程红线：① **强保留真实人类数据底仓比例**；② **多源多模型混合生成**，打破「A 生成 → 训 B → B 生成 → 训 A」的自噬闭环；③ 上线前跑固定回归评测并持续监控**输出熵（多样性）、n-gram 重复率与分布外泛化指标**。

<sub>![追问](assets/badges/follow.svg)</sub> **怎么在工程上把 PB 级 MinHash 去重的内存和 Shuffle 开销扛下来？**  
**答：** 朴素全量 LSH Shuffle 会把集群内存打爆。标准做法：① 把 MinHash 签名切分成 $b$ 个 band，按 band 哈希分区做分桶归并，避免全量两两比对；② 用 **Rust/C++ 编写核心哈希与并查集（Union-Find）组件**（如 DataTrove / NeMo Curator 架构）替代纯 Python，把内存占用压降 5–10 倍；③ 对超大规模语料采用**分层去重**（先按域名/时间片桶内去重，再做跨桶全局去重），并在本地 NVMe 落盘中间结果减少网络 Shuffle。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **怎么判断合成数据把模型训坏了，或者发生了评测污染？**  
**答：** 塌缩信号：① 输出熵下降、n-gram 重复率升高、长度与句式高度模板化；② 合成分布上指标虚高，但人类编写的分布外评测集掉点。防污染则要求：① 生成 prompt 严格隔离评测集；② 合成数据入库前必须与全部评测集跑 n-gram + 向量相似度去重；③ 定期用**未公开的新鲜动态评测集（LiveBench 类）**校验真实泛化能力。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q149"></a>

### Q149. 【进阶】训练数据加载与 checkpoint 恢复如何保持一致？

**答：** 想象训练跑到第 10000 步时机器挂了，从第 9000 步的 checkpoint 恢复，理论上应该和「没挂、一直跑下去」的训练轨迹完全一样（至少是统计上一致）。要做到这一点，必须让**四类状态**一起恢复：
① **数据进度**：dataloader 和 sampler 的进度——当前 epoch、已经消费了多少样本/多少条、shuffle 的种子与状态、数据分片的顺序。恢复时要**跳过已消费的样本**或从断点续采，否则会把同一批数据再学一遍（loss 会突然变低，因为重复了）。
② **随机数状态**：Python `random`、NumPy、PyTorch CPU、CUDA 的 RNG 状态都要保存恢复，否则 dropout、数据增强、采样顺序都变了。
③ **优化器与训练状态**：优化器的一阶/二阶动量（Adam 的 m、v）、学习率调度器的当前步数、梯度缩放器（GradScaler）的状态、EMA 权重、以及梯度累积的中间状态。
④ **元数据**：数据版本（哪个数据集版本、配比、过滤规则）、tokenizer 版本、代码版本（git commit）、并行配置——否则恢复后数据或处理逻辑不同。
分布式下还要保证**每个 rank 的数据分片与全局顺序一致**（rank 的 sampler 种子、shard 划分都要可复现）。
**测试方法**：故意在某个 step 中断，从 checkpoint 恢复后跑若干步，和一个「不中断的对照组」比较 loss 曲线、数据顺序、参数是否一致。如果有偏差，就逐项排查是哪个状态没恢复。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么恢复后 loss 会突然跳一下？**  
**答：** 常见原因：① **数据顺序没恢复**——看到了和之前不同的数据分布，loss 跳变；② **RNG 没恢复**——dropout 模式、数据增强、采样变了；③ **优化器状态缺失**（比如只保存了模型权重，没保存 Adam 的 m、v，恢复后动量归零，前几步更新方向和大小都变了）；④ **学习率调度器从错误的位置恢复**（比如从 step 0 重新 warmup）；⑤ **梯度累积的中间状态丢失**（累积了一半的梯度没保存）；⑥ 并行配置变了（有效 batch size 变了）。逐项对照 checkpoint 里存了什么就能定位。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么分布式训练恢复比单卡麻烦？**  
**答：** 因为每个 rank 都有自己的数据分片、RNG 状态、以及分片后的优化器状态（ZeRO/FSDP 下每个 rank 只存一部分参数和优化器状态）。恢复时：① 所有 rank 的进度要同步一致（不能有的从第 9000 步恢复、有的从第 8999 步）；② 分片后的状态要能正确重组成完整模型，再按新的并行度重新切分（并行度变了的话）；③ 数据分片的顺序要和全局 sampler 一致；④ 通信组的初始化状态（NCCL 的 rank 映射）要一致。所以分布式 checkpoint 要用支持分片/重切分的格式（PyTorch DCP、safetensors + 元数据），并把「每个 rank 的进度与 RNG」一起保存。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q150"></a>

### Q150. 【高频】长上下文训练的数据组织有什么特殊处理？

**答：** 长上下文（32K、128K、甚至 1M）训练和普通训练最大的不同是：**长样本天然稀少、计算成本随长度平方增长**。所以数据和系统都要特殊处理：
① **长度上采样**：真实语料里长文档（书、代码仓库、长论文）很少，如果不加处理，模型很少见到长序列，长上下文能力学不好。做法是按长度分桶、**提高长样本的采样比例**（把长文档多采几次），或者用长文档拼接构造长序列。
② **packing 与边界**：长文本按**文档边界**拼接（不能把两篇无关文章拼成一条然后让它们互相注意），用 varlen 的 `cu_seqlens` 隔离不同文档、position id 每条重置；长上下文时 packing 要谨慎，别把一条 100K 的文档和别的拼在一起超过长度上限。
③ **课程学习 / 阶段式训练**：先短后长——先在 4K 上训练打好基础，再逐步扩到 32K、128K（继续训练）。扩长度时要配合 **RoPE base 调整 / 位置插值 / YaRN**（Q35），否则模型没见过那么远的位置编码。长上下文阶段通常数据量不需要那么大（几 B 到几十 B token 就够），但要高质量。
④ **数据构造**：长文档、书籍、代码仓库（跨文件依赖）、多轮长对话、以及合成的 **needle-in-a-haystack（大海捞针）**、长文摘要/问答数据，专门训练长距离检索和推理能力。
⑤ **显存与并行**：长序列的 attention 是 $O(s^2)$、激活显存也大，需要 FlashAttention、**CP/序列并行**（Q40）、激活重计算、变长 kernel；数据加载上长样本的 IO 也更重。
⑥ **评测**：要覆盖不同位置（开头、中间、结尾）和不同长度的召回（lost in the middle 现象：模型对中间位置的信息记得差），以及长文推理、代码跨文件理解。

<sub>![追问](assets/badges/follow.svg)</sub> **长上下文训练最贵的部分是什么？**  
**答：** 是 **attention 的 $O(s^2)$ 计算和激活显存**：序列翻倍，attention 计算量涨 4 倍，激活里的分数矩阵（如果物化）也涨 4 倍。所以长上下文训练必须用 FlashAttention（不物化矩阵）、CP/序列并行（把序列切到多卡）、激活重计算（省激活显存）、以及稀疏注意力或线性/混合注意力（降低复杂度）来压成本；数据上要保证长样本的密度和质量，别让算力花在低质量的长文本上。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么长上下文训练常常分阶段（先短后长）？**  
**答：** 因为短序列训练便宜（attention 是 $s^2$，短序列成本低得多），可以先用大量数据把基础能力学好；长序列训练贵、长样本少，只需要在后期用较少的 token 做「长上下文适应」。如果一上来就全程用 128K 训练，成本高几十倍但基础能力未必更好。分阶段还能配合 RoPE 的 base/缩放逐步调整，让模型平滑适应更长的位置范围。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q151"></a>

### Q151. 【进阶】多模态训练的数据与 infra 有什么特点？

**答：** 多模态（图文、视频、音频）训练和纯文本相比，多了一整套「感知数据的处理链路」和「变长 token」的问题：
① **数据**：图文对（image-caption）、交错图文（文档、网页）、视频-文本对。原始数据是图片/视频文件，训练时要**解码（JPEG/视频解码）、缩放/裁剪、切 patch、视觉编码（ViT）**、再把视觉 token 和文本 token 拼在一起。**IO 与 CPU 解码是瓶颈**：视频解码尤其重，一个视频可能几百 MB、解码出几百帧，比读文本慢几个数量级。
② **变长**：图像/视频的 token 数差异巨大（分辨率、时长、帧率不同，从几十个 token 到几千上万个），必须按 **token 预算分桶、动态 batch**，否则 batch 内长度差异大、padding 浪费严重；packing 时要注意图像 token 不能被拆开。
③ **模型结构**：视觉编码器（ViT）→ projector（把视觉特征映射到 LLM 的隐藏维）→ LLM。常分阶段训练：先**对齐**（冻结 LLM，只训 projector，让视觉特征和文本空间对齐），再**联合训练**（视觉塔 + LLM 一起训，视觉塔常用较小学习率或部分冻结），最后可能做指令微调。
④ **并行**：图像 token 多导致序列很长（一张高分辨率图可能上千 token，视频更多），需要**序列并行 / CP**；视觉塔和 LLM 可以分别用不同的并行策略（视觉塔小、LLM 大），要处理两部分的通信与负载均衡。
⑤ **数据质量与去重**：图文对质量参差（alt-text 噪声大），要用 CLIP 分数/分类器过滤；去重更难——要用**感知哈希（pHash）**做图像去重、跨模态去重（同一张图配不同文本）。
⑥ **推理**：图像预处理 + 视觉编码可以和 LLM 的 prefill 解耦（图像编码是算力型、LLM prefill 是算力型但可以并行）；多模态 KV 缓存（视觉 token 的 KV 可以按图像缓存复用）、以及多模态场景的显存管理（图像 token 多、KV 大）。

<sub>![追问](assets/badges/follow.svg)</sub> **视频数据为什么特别贵？**  
**答：** ① **解码贵**：视频要抽帧/解码，CPU 和 IO 密集，比读文本慢几个数量级；② **token 多**：token 数随时长线性增长（甚至需要 3D patch，时空联合），几秒钟的视频就是几千到几万 token，存储、传输、计算都贵；③ **存储与带宽**：原始视频文件大，数据中心存储和网络带宽成本高；④ **预处理复杂**：抽帧率、分辨率、关键帧策略都要权衡质量与成本。所以实践中常用**离线预处理**（提前解码、抽帧、缩放、存成训练友好的格式）、关键帧采样、降分辨率，以及把视频当图像序列处理来平衡质量与成本。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **多模态训练为什么常分阶段（先对齐再联合）？**  
**答：** 因为视觉编码器和 LLM 是两个「预训练好的不同模态的模型」，一开始它们的表示空间完全不对齐：直接把视觉特征喂给 LLM，LLM 看不懂。所以先用**对齐阶段**：冻结 LLM 和视觉塔，只训练中间的 projector（通常是个 MLP 或 Q-Former），用大量图文对让 projector 学会「把视觉特征翻译成 LLM 能理解的 token」；对齐之后再**联合训练**，让视觉塔和 LLM 一起适应彼此（视觉塔用小学习率，避免破坏预训练好的视觉能力）。这样训练稳定、收敛快，也省算力。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q152"></a>

### Q152. 【高频】RL 训练（GRPO/PPO）的数据组织与 rollout 管理有哪些坑？

**答：** RL 训练的数据不是「固定数据集」，而是**每一轮由模型自己采样出来的 rollout**，所以数据组织和管理和 SFT 完全不同，坑也特别多：
① **prompt 集的设计**：prompt 要**难度分层**（太简单全对、太难全错都不行），并且去重（重复的 prompt 会浪费采样预算）；prompt 的分布要覆盖目标任务（数学、代码、指令遵循、多轮）。
② **组内奖励要有区分度**：GRPO 的优势是**组内相对奖励** $A_i = (r_i - \text{mean}) / \text{std}$。如果一组 $G$ 条回答**全对或全错**， $r_i - \text{mean} = 0$，优势全为 0、梯度为 0，这条 prompt 白采了。所以要**难度过滤 + 动态采样**：丢弃方差为 0 的组、补采新 prompt，把算力花在有区分度的样本上。
③ **长度长尾**：每个 prompt 采 $G$ 条（8–16 条），长度差异很大（尤其长 CoT 推理模型，有的几千 token、有的几万），一组要等最长的那条生成完才能算优势 → 长尾拖慢整组。工程上要：长度分桶、**partial rollout**（不等整组完成，边生成边进入训练）、超时截断与丢弃策略、动态 batch。
④ **rollout 与训练的数据对齐**：交给训练的每条样本要带齐 **token ids、每个 token 的 logprob（行为策略的概率，用于重要性采样）、loss mask、reward、advantage、以及是否截断**。这些必须严格对齐（错位一位就全错），并且要能追溯「这条数据是哪轮策略、哪个环境、哪个采样参数产生的」。
⑤ **off-policy 程度控制**：rollout 用的策略和训练时的策略可能已经差了几步（异步、分离部署），off-policy 太严重会导致训练不稳定、reward hacking。要用**重要性采样（TIS/MIS）**修正、限制陈旧度（策略版本差距）、或者用 clip 限制更新幅度。
⑥ **截断处理**：超长被截断的样本怎么算 loss 和优势（截断部分的奖励怎么算？是否丢弃？）需要明确规则，否则模型会学会「拖长度」或「被截断就摆烂」。
⑦ **环境可复现**：工具调用、沙箱执行的结果要能复现（固定种子、录制回放），否则同一批数据没法复查。
⑧ **防泄漏与防 reward hacking**：prompt/评测集不能泄漏进训练；奖励函数要防钻空子（比如格式奖励被刷、答案靠猜）。
⑨ **吞吐**：rollout 占 RL 总时间的大头（可能 70% 以上），要异步、分池、动态 batch，并监控每步的生成 token 数、接受率、截断率、组内奖励方差。

<sub>![追问](assets/badges/follow.svg)</sub> **组内全对或全错为什么是问题？**  
**答：** GRPO 用组内相对奖励当优势： $A_i = (r_i - \text{mean}) / \text{std}$。如果一组回答奖励全相同（全对都是 1，或全错都是 0），那么 $r_i - \text{mean} = 0$、优势为 0，这条 prompt 的梯度贡献为 0——**采了但白采**，浪费 rollout 算力。所以要做难度过滤（保留「有对有错」的 prompt）和动态采样（发现方差为 0 就丢弃补采），把算力集中到有学习信号的样本上。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么 RL 的 rollout 数据要带 logprob？**  
**答：** 因为训练时要算**重要性采样比率** $\dfrac{\pi_{\text{new}}(y|x)}{\pi_{\text{old}}(y|x)}$（PPO/GRPO 的目标函数里都有这个比率，用来约束新策略不要偏离采样时的旧策略太远）。 $\pi_{\text{old}}(y|x)$ 就是 rollout 时模型对每个 token 的 logprob，必须由采样引擎记录并传给训练侧；如果没有或者算错（比如用了训练时的策略重新算，那就不是旧策略了），比率就错了，训练会不稳定。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="code"></a>

## 代码清单

`code/` 下 16 段手撕代码，Python 文件均带自测（直接 `python code/xxx.py` 可跑；Triton / CUDA / C++ 文件需在对应 GPU / 编译器环境下运行）：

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
| `code/flash_attention.py` | FlashAttention 前向（分块 Tiling + Online Softmax + 因果 mask，对照 SDPA 自测） |
| `code/moe_layer.py` | MoE Top-K 路由、稀疏分发与 Switch 负载均衡辅助损失 |
| `code/speculative_sampling.py` | 投机解码拒绝采样与残差修正（蒙特卡洛验证分布无偏等价） |
| `code/triton_rmsnorm.py` | Triton 融合 RMSNorm Kernel（每行一个 program、FP32 归约、一次读写） |
| `code/lora.py` | LoRA 层与 merge（验证初始 ΔW=0、merge 前后一致） |

---

<a id="layout"></a>

## 仓库结构

```
ai-infra-interview-guide/
├── README.md          # 152 题正文 + 知识地图 + 目录（本文件）
├── assets/            # 字标（logo-dark/light.svg）+ 知识地图 + 标签小图（badges/*.svg），均浅色/深色自适应
├── code/              # 16 段手撕代码 + 自测（Python / Triton / CUDA / C++）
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