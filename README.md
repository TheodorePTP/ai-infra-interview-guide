<br>

<p align="center">
  <a href="assets/logo-light.svg#gh-light-mode-only"><img src="assets/logo-light.svg#gh-light-mode-only" alt="AI Infra Interview Guide" width="400"></a>
  <a href="assets/logo-dark.svg#gh-dark-mode-only"><img src="assets/logo-dark.svg#gh-dark-mode-only" alt="AI Infra Interview Guide" width="400"></a>
</p>

<br>

# AI Infra 面试指南 · 150 问（2027 版）

![questions](https://img.shields.io/badge/questions-150-blue) ![topics](https://img.shields.io/badge/topics-14-green) ![tags](https://img.shields.io/badge/必考-40-red) ![tags](https://img.shields.io/badge/高频-73-orange) ![tags](https://img.shields.io/badge/进阶-27-yellow) ![tags](https://img.shields.io/badge/加分-10-purple) ![python](https://img.shields.io/badge/python-3.9%2B-blue) ![license](https://img.shields.io/badge/license-MIT-green)

<a id="map"></a>

## 知识地图

四层自上而下，逐层递进：**算得清 → 跑得动 → 撑得住 → 拉开差距**。

<a href="#toc"><img src="assets/knowledge-map.svg" alt="面试知识地图：150 题 / 14 专题 / 四层结构" width="100%"></a>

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
    - [Q6. 【高频】为什么 70B 模型推理至少 2 张 80GB 卡？TP=2 后每卡还剩多少显存？](#q6)
    - [Q7. 【高频】激活显存怎么估？为什么它随 batch 和序列长度增长得这么快？](#q7)
    - [Q8. 【进阶】一个 8 卡节点、每卡 80GB，用 ZeRO-3 加激活重计算最多能训多大 dense 模型？](#q8)
    - [Q9. 【必考】MFU 怎么算？为什么常见只有 35%–50%？](#q9)
- [二、并行策略与分布式训练](#s2)
    - [Q10. 【必考】DP、TP、PP、ZeRO 各切什么、通信什么、适合什么规模？](#q10)
    - [Q11. 【必考】TP 的列并行与行并行怎么切？为什么每层需要 2 次 all-reduce？](#q11)
    - [Q12. 【进阶】SP（序列并行）与 CP（上下文并行）有什么区别？Megatron 的 SP 到底省了什么？](#q12)
    - [Q13. 【必考】PP 的气泡怎么算？1F1B 为什么能省显存？](#q13)
    - [Q14. 【必考】ZeRO-1/2/3 的显存与通信如何权衡？为什么 ZeRO-3 常更慢？](#q14)
    - [Q15. 【高频】FSDP 的 wrap 策略与 prefetch 怎么调？](#q15)
    - [Q16. 【高频】梯度累积与 PP 的 micro-batch 有什么区别？全局 batch 怎么换算？](#q16)
    - [Q17. 【高频】混合精度训练为什么需要 FP32 主权重？loss scaling 怎么工作？](#q17)
    - [Q18. 【高频】MoE 训练的并行怎么组织？为什么需要 EP 加 all-to-all？](#q18)
    - [Q19. 【进阶】3D 并行的 rank 排布原则？给一个 1024 卡训 400B 模型的方案。](#q19)
    - [Q20. 【加分】DualPipe、zero-bubble 这些新流水线调度解决了什么？为什么 2025 年后又火了？](#q20)
- [三、推理基础与指标](#s3)
    - [Q21. 【必考】prefill 与 decode 的计算特性差异？为什么一个 compute-bound、一个 memory-bound？](#q21)
    - [Q22. 【必考】TTFT、TPOT、ITL、throughput、goodput 的定义与关系？](#q22)
    - [Q23. 【必考】PagedAttention 解决什么问题？block table 怎么工作？](#q23)
    - [Q24. 【高频】vLLM、SGLang、TensorRT-LLM 的核心差异是什么？](#q24)
    - [Q25. 【必考】投机解码的原理？加速比公式与失效场景？](#q25)
    - [Q26. 【必考】prefix caching / prompt caching 的原理与收益边界？](#q26)
    - [Q27. 【高频】推理吞吐与延迟怎么权衡？给定 SLO 怎么选 batch？](#q27)
    - [Q28. 【高频】推理引擎的调度器做什么？chunked prefill 解决什么问题？](#q28)
    - [Q29. 【进阶】如何给推理服务做压测与容量规划？](#q29)
- [四、KV Cache 与注意力优化](#s4)
    - [Q30. 【必考】MHA、MQA、GQA、MLA 的区别？各自 KV Cache 大小怎么比？](#q30)
    - [Q31. 【必考】FlashAttention 为什么快？online softmax 怎么推导？](#q31)
    - [Q32. 【高频】FlashAttention-2 与 FlashAttention-3 的改进点？](#q32)
    - [Q33. 【加分】FlashMLA 是什么？MLA 的 KV 压缩在 kernel 层面怎么落地？](#q33)
    - [Q34. 【高频】RoPE 是什么？长度外推有哪些方法？](#q34)
    - [Q35. 【进阶】KV Cache 量化为什么 K 比 V 难？有哪些方法？](#q35)
    - [Q36. 【高频】多轮对话与 Agent 场景 KV Cache 如何复用？有哪些坑？](#q36)
    - [Q37. 【进阶】GQA 的 KV 头数如何选择？与 TP 有什么关系？](#q37)
    - [Q38. 【进阶】长上下文训练中 Ring Attention、Ulysses、CP 怎么选？](#q38)
    - [Q39. 【进阶】KV Cache 的 offload 与分层缓存（GPU→CPU→SSD）怎么做？LMCache 这类方案解决什么问题？](#q39)
    - [Q40. 【加分】Attention sink 是什么？为什么长上下文里 KV 驱逐（eviction）会掉点，StreamingLLM 怎么解决？](#q40)
- [五、推理引擎与调度](#s5)
    - [Q41. 【必考】vLLM 由哪些模块组成？一个请求从进入到返回经历什么？](#q41)
    - [Q42. 【必考】continuous batching 在引擎里如何实现？调度每一步做什么？](#q42)
    - [Q43. 【高频】preemption（抢占）是什么？recompute 与 swap 怎么选？](#q43)
    - [Q44. 【高频】CUDA Graph 在推理中怎么用？piecewise CUDA Graph 是什么？](#q44)
    - [Q45. 【高频】推理的 CPU 瓶颈体现在哪？怎么优化？](#q45)
    - [Q46. 【高频】结构化输出（JSON、正则）如何实现？如何不拖慢 decode？](#q46)
    - [Q47. 【进阶】多 LoRA 与多模型服务怎么做？](#q47)
    - [Q48. 【进阶】推理服务如何做负载均衡与路由？](#q48)
    - [Q49. 【高频】推理中的显存碎片与 OOM 怎么排查？](#q49)
    - [Q50. 【进阶】如何评估推理引擎性能？有哪些坑？](#q50)
    - [Q51. 【进阶】PD 分离里 KV 怎么从 Prefill 节点传到 Decode 节点？带宽怎么估？](#q51)
    - [Q52. 【加分】推理引擎里的 overlap scheduling（计算与调度重叠）是什么？为什么 vLLM V1 和 SGLang 都强调它？](#q52)
- [六、量化与低精度](#s6)
    - [Q53. 【必考】量化有哪些路线？PTQ 与 QAT 的区别？](#q53)
    - [Q54. 【必考】GPTQ 与 AWQ 的原理区别？](#q54)
    - [Q55. 【必考】SmoothQuant 解决什么问题？](#q55)
    - [Q56. 【必考】FP8 的 E4M3 与 E5M2 怎么选？per-tensor 与 per-block scaling 差别？](#q56)
    - [Q57. 【高频】INT4 与 FP4 量化的难点与缓解手段？](#q57)
    - [Q58. 【高频】量化模型为什么有时比 BF16 更慢？](#q58)
    - [Q59. 【进阶】量化与投机解码、PD 分离能否叠加？有什么相互影响？](#q59)
    - [Q60. 【进阶】蒸馏与量化是什么关系？能否叠加？](#q60)
    - [Q61. 【高频】如何做量化模型的精度回归评测？](#q61)
    - [Q62. 【加分】量化 kernel 为什么对 group size、打包格式这么敏感？Marlin、CUTLASS、Triton 怎么选？](#q62)
- [七、MoE、稀疏与长上下文](#s7)
    - [Q63. 【必考】MoE 的基本结构？总参数量与激活参数量的关系？](#q63)
    - [Q64. 【必考】MoE 的负载均衡怎么做？aux loss 与 aux-loss-free 的区别？](#q64)
    - [Q65. 【高频】MoE 的 all-to-all 通信量怎么算？如何优化？](#q65)
    - [Q66. 【必考】DeepSeek-V3 的 MLA 是什么？为什么能压缩 KV Cache？](#q66)
    - [Q67. 【高频】DeepSeek-V3 的 FP8 训练是怎么做的？](#q67)
    - [Q68. 【高频】DeepEP 是什么？解决什么问题？](#q68)
    - [Q69. 【高频】稀疏注意力 DSA 与 NSA 是什么？为什么成为热点？](#q69)
    - [Q70. 【进阶】线性注意力、SSM、Mamba 与混合架构对推理 infra 的影响？](#q70)
    - [Q71. 【进阶】MoE 推理在 EP 大组（EP64、EP320）下有哪些系统问题？](#q71)
    - [Q72. 【高频】长上下文推理的工程优化组合拳是什么？](#q72)
    - [Q73. 【进阶】推理侧的 MoE 负载均衡怎么做？EPLB 与冗余专家是什么？](#q73)
    - [Q74. 【加分】MoE 推理的 grouped GEMM、token permute / unpermute 是怎么做的？为什么它决定 MoE 推理性能？](#q74)
- [八、通信、网络与集群](#s8)
    - [Q75. 【必考】All-Reduce、All-Gather、Reduce-Scatter、All-to-All 分别用在哪？](#q75)
    - [Q76. 【必考】Ring 与 Tree All-Reduce 的差异？NCCL 怎么选？](#q76)
    - [Q77. 【高频】NVLink、NVSwitch、InfiniBand、RoCE 的区别与定位？](#q77)
    - [Q78. 【高频】RDMA 与 GPUDirect RDMA 是什么？](#q78)
    - [Q79. 【进阶】为什么大规模集群采用 rail-optimized 拓扑？](#q79)
    - [Q80. 【高频】集合通信的 bus bandwidth 怎么算？怎么判断是否打满链路？](#q80)
    - [Q81. 【高频】一次 all-reduce 的通信量是多少？TP=8、hidden=8192、batch×seq=8192、BF16 时每层多少？](#q81)
    - [Q82. 【高频】通信与计算如何重叠？有哪些坑？](#q82)
    - [Q83. 【高频】多机训练变慢怎么排查（straggler、网络、存储）？](#q83)
    - [Q84. 【高频】checkpoint 保存与恢复如何优化？](#q84)
    - [Q85. 【高频】千卡训练的常见故障与容错机制？](#q85)
- [九、Kernel 与 GPU 性能调优](#s9)
    - [Q86. 【必考】一个 CUDA kernel 的优化流程是什么？](#q86)
    - [Q87. 【必考】warp divergence、bank conflict、register spill 是什么？怎么解决？](#q87)
    - [Q88. 【高频】为什么 GEMM 要用 tensor core？MMA 的 tile 与 warp 怎么组织？](#q88)
    - [Q89. 【必考】FlashAttention 在 kernel 层面的优化点有哪些？](#q89)
    - [Q90. 【高频】算子融合的收益如何估算？举一个 LLM 中的例子。](#q90)
    - [Q91. 【高频】CUDA Graph 的原理与限制？](#q91)
    - [Q92. 【高频】如何用 nsys 与 Nsight Compute 定位推理慢的原因？](#q92)
    - [Q93. 【高频】推理中 attention kernel 的优化点有哪些？](#q93)
    - [Q94. 【进阶】persistent kernel 与 warp specialization 是什么？](#q94)
    - [Q95. 【高频】torch.compile 与 Triton 在 LLM 中怎么用？有哪些坑？](#q95)
    - [Q96. 【加分】Hopper/Blackwell 的 TMA、wgmma/tcgen05、cluster 是什么？写 kernel 时怎么用？](#q96)
- [十、前沿热点与工程实践](#s10)
    - [Q97. 【必考】PD 分离是什么？为什么火？有哪些实现？](#q97)
    - [Q98. 【高频】RLHF 与 GRPO 的 infra 架构是什么？](#q98)
    - [Q99. 【高频】GRPO 与 PPO 训练中的系统难点？](#q99)
    - [Q100. 【高频】Agentic RL 与工具调用训练对 infra 有什么要求？](#q100)
    - [Q101. 【高频】推理时扩展（test-time scaling、长 CoT）对系统提出什么挑战？](#q101)
    - [Q102. 【必考】DeepSeek-V3 与 R1 在 infra 上有哪些关键创新？](#q102)
    - [Q103. 【高频】推理成本如何优化？从哪些维度降本？](#q103)
    - [Q104. 【高频】2025–2026 年大模型 infra 的热点方向有哪些？](#q104)
    - [Q105. 【高频】如何系统准备 AI Infra 面试？推荐的学习路径与资料？](#q105)
    - [Q106. 【加分】视频生成 / DiT 模型的训练与推理 infra 有什么特点？和 LLM 的差别在哪？](#q106)
    - [Q107. 【加分】Agent 沙箱与代码执行环境（Firecracker、gVisor、E2B）在 infra 上怎么设计？为什么 Agentic RL 需要它？](#q107)
- [十一、手撕代码](#s11)
    - [Q108. 【必考】手写带因果 mask 的 Multi-Head Attention。](#q108)
    - [Q109. 【必考】手写数值稳定的 softmax，并解释为什么要减最大值。](#q109)
    - [Q110. 【高频】手写 GQA（分组 KV 共享）的 attention，KV 头如何映射到 Q 头。](#q110)
    - [Q111. 【高频】手写 RoPE（旋转位置编码）。](#q111)
    - [Q112. 【高频】手写 RMSNorm，并说明它比 LayerNorm 省在哪。](#q112)
    - [Q113. 【高频】手写 top-k 与 top-p（nucleus）采样。](#q113)
    - [Q114. 【进阶】手写 PagedAttention 的 block allocator（含引用计数与 fork）。](#q114)
    - [Q115. 【进阶】手写 LRU 前缀缓存（prefix cache）。](#q115)
    - [Q116. 【高频】手写 CUDA reduction（warp shuffle 版）。](#q116)
    - [Q117. 【高频】手写 CUDA softmax（one warp per row 版）。](#q117)
    - [Q118. 【高频】手写 C++ 无锁 SPSC ring buffer。](#q118)
    - [Q119. 【高频】手写 LoRA 层（含合并到基座权重）。](#q119)
- [十二、系统设计](#s12)
    - [Q120. 【必考】设计一个支持多租户的在线推理服务。](#q120)
    - [Q121. 【高频】设计 PD 分离的推理集群。](#q121)
    - [Q122. 【高频】设计前缀缓存感知的路由与调度。](#q122)
    - [Q123. 【进阶】设计模型版本的灰度发布与回滚。](#q123)
    - [Q124. 【高频】设计 RLHF 与 GRPO 训练系统。](#q124)
    - [Q125. 【高频】设计千卡训练任务的容错与断点续训。](#q125)
    - [Q126. 【高频】设计一个 Agent 推理服务。](#q126)
    - [Q127. 【加分】设计一个支持 100 万 token 上下文的推理服务。](#q127)
    - [Q128. 【进阶】设计一个跨集群的推理容量调度与弹性伸缩系统。](#q128)
- [十三、排查 Case](#s13)
    - [Q129. 【必考】训练吞吐突然掉了 30%，怎么排查？](#q129)
    - [Q130. 【必考】线上 TTFT 抖动、P99 飙升怎么查？](#q130)
    - [Q131. 【必考】推理服务 OOM 怎么定位？](#q131)
    - [Q132. 【必考】NCCL hang 或超时怎么查？](#q132)
    - [Q133. 【必考】loss spike 或 NaN 的排查流程？](#q133)
    - [Q134. 【高频】量化上线后精度掉点怎么定位？](#q134)
    - [Q135. 【高频】扩容后吞吐不升反降怎么查？](#q135)
    - [Q136. 【高频】GPU 利用率低但请求在排队，怎么查？](#q136)
    - [Q137. 【高频】投机解码上线后反而变慢怎么查？](#q137)
    - [Q138. 【高频】GPU 掉卡、Xid 报错、ECC 错误怎么排查与止损？](#q138)
    - [Q139. 【高频】训练 loss 正常但评测指标明显掉点，怎么排查是不是数据或流程问题？](#q139)
- [十四、数据与训练工程](#s14)
    - [Q140. 【高频】sequence packing 怎么做？attention mask 与 position id 怎么处理？](#q140)
    - [Q141. 【高频】DataLoader 成为瓶颈怎么定位与优化？](#q141)
    - [Q142. 【高频】SFT 的 loss mask 与多轮对话数据怎么组织？](#q142)
    - [Q143. 【高频】变长序列如何分桶与动态 batch？](#q143)
    - [Q144. 【高频】数据配比、去重与质量过滤对训练有什么影响？](#q144)
    - [Q145. 【进阶】tokenizer 对训练与推理的影响？](#q145)
    - [Q146. 【进阶】训练数据加载与 checkpoint 恢复如何保持一致？](#q146)
    - [Q147. 【高频】长上下文训练的数据组织有什么特殊处理？](#q147)
    - [Q148. 【进阶】多模态训练的数据与 infra 有什么特点？](#q148)
    - [Q149. 【高频】RL 训练（GRPO/PPO）的数据组织与 rollout 管理有哪些坑？](#q149)
    - [Q150. 【进阶】合成数据与数据清洗 pipeline 如何工程化？怎么防止模型塌缩？](#q150)
---

<a id="s1"></a>

## 一、显存与计算量估算（Q1–Q9）

<a id="q1"></a>

### Q1. 【必考】70B 模型全参数训练需要多少显存？ZeRO-1/2/3 各能省到多少？

**答：** Adam + BF16 混合精度每参数约 $16\ \text{B}$：权重 $2\ \text{B}$、梯度 $2\ \text{B}$、FP32 主权重 $4\ \text{B}$、一阶与二阶动量各 $4\ \text{B}$。70B 仅静态状态就要约 1120GB，单卡 80GB 至少要 16 张卡才放得下，实际还要加激活、通信缓冲与碎片，常用 32–64 卡。切分后每参数显存：ZeRO-1 约 $4 + 12/N$（切优化器状态），ZeRO-2 约 $2 + 12/N$（再切梯度），ZeRO-3 约 $16/N$（再切参数）。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 ZeRO-3 不总比 ZeRO-1 快？**  
**答：** ZeRO-3 把参数的 all-gather 放进了前向与反向的关键路径，每层都要先收齐参数才能计算，通信量约为参数量的 3 倍且难以完全隐藏；ZeRO-1 只有一次 reduce-scatter，可以和大半段反向计算重叠。所以模型放得下、带宽又紧张时 ZeRO-1/2 往往更快，只有显存不够才用 ZeRO-3。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q2"></a>

### Q2. 【必考】训练 70B 模型、1T token 需要多少 FLOPs？用 1000 张 H100 要多久？

**答：** 训练 $\text{FLOPs} \approx 6ND = 6 \times 70 \times 10^{9} \times 10^{12} = 4.2 \times 10^{23}$。H100 BF16 稠密约 990 TFLOPS，按 MFU 45% 有效约 445 TFLOPS，单卡需约 9.4e8 秒（约 30 年），1000 卡约 11 天，2000 卡约 5.5 天。通用公式： $T = \dfrac{6ND}{N_{\text{GPU}} \times F_{\text{peak}} \times \text{MFU}}$。

<sub>![追问](assets/badges/follow.svg)</sub> **MoE 模型的 FLOPs 和卡数怎么算？**  
**答：** FLOPs 按激活参数量算： $6 \times N_{\text{active}} \times D$，因为每个 token 只经过 top-k 个专家；但显存要装总参数，卡数由总参数量与 EP 切分决定，另外还要算 all-to-all 通信。例如 DeepSeek-V3 总参数 671B、激活 37B，算力按 37B 估，显存按 671B 估。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q3"></a>

### Q3. 【必考】KV Cache 显存怎么算？70B、GQA 8 组、128 维、80 层、BF16，32K 上下文占多少？

**答：** KV 显存 $= 2 \times \text{layers} \times H_{\text{kv}} \times d_{\text{head}} \times \text{seq} \times \text{batch} \times \text{bytes}$（前导 2 为 K 和 V）。代入： $2 \times 80 \times 8 \times 128 \times 32768 \times 2\ \text{B} \approx 10.7\ \text{GB}$/请求，每 token 约 $0.31\ \text{MB}$。

<sub>![追问](assets/badges/follow.svg)</sub> **换成 MLA（latent 512 + RoPE 64）是多少？**  
**答：** MLA 每 token 每层只存 512 维 latent 加 64 维 RoPE 键，共 576 个元素： $576 \times 80 \times 2\ \text{B} \approx 90\ \text{KB}$/token，32K 约 3.0GB，约为 GQA 8 组（10.7GB）的 $1/3.6$、MHA（32768 元素/token/层）的 $1/57$。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q4"></a>

### Q4. 【高频】推理时显存都被什么占了？为什么 vLLM 一启动 nvidia-smi 就显示 90%？

**答：** 权重、KV Cache 池、激活与临时 workspace、CUDA Graph、通信缓冲。vLLM 会按 gpu_memory_utilization（默认 0.9）把剩余显存几乎全部预分配为 KV block pool，避免运行时碎片与 OOM；空闲块仍计入显存占用，属于正常现象。

<sub>![追问](assets/badges/follow.svg)</sub> **怎么估算能开多大并发？**  
**答：** 可用 KV 字节 $= M_{\text{total}} \times \text{utilization} - M_{\text{weights}} - M_{\text{runtime}}$；并发 $\approx \dfrac{\text{KV bytes}}{\text{bytes/token} \times \text{avg context}}$。例如 KV 池 40GB、每 token 0.31MB、平均 4K 上下文，约 33 个并发请求。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q5"></a>

### Q5. 【必考】batch=1、seq=2048 时，prefill 和 decode 各自慢在哪？用 roofline 解释。

**答：** prefill 一次算 s 个 token，矩阵乘 M 维大，算术强度高，是算力受限；decode 每步只算 1 个 token，每 token 要把 70B 的 BF16 权重（约 140GB）读一遍，3.35TB/s 下理论约 42ms/token，即单请求约 24 tok/s 的上限，是带宽受限。decode 算术强度约 1 FLOP/Byte，远低于 H100 的拐点约 295 FLOPs/Byte。

<sub>![追问](assets/badges/follow.svg)</sub> **batch 到多大才转为算力受限？**  
**答：** 拐点算术强度 $= \text{peak compute} / \text{bandwidth} \approx 990\ \text{TFLOPS} / 3.35\ \text{TB/s} \approx 295\ \text{FLOPs/Byte}$；decode 每 token 每权重约 $2\ \text{FLOPs}$ 读 $2\ \text{bytes}$，强度约 $1$，所以 batch 要到约 $300$ 才进入算力受限区，计入 KV 读取后阈值还要更大。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q6"></a>

### Q6. 【高频】为什么 70B 模型推理至少 2 张 80GB 卡？TP=2 后每卡还剩多少显存？

**答：** BF16 权重 140GB 超过单卡 80GB，加 KV 与激活单卡放不下。TP=2 后权重每卡 70GB，KV 头按头切分（GQA 8 组可被 2 整除），只剩约 5–8GB 给 KV、激活与 CUDA Graph，只能支持较小 batch 与上下文，生产常选 TP=4 或 TP=8。

<sub>![追问](assets/badges/follow.svg)</sub> **TP 切分时哪些参数不切？**  
**答：** LayerNorm/RMSNorm 的权重与 bias 通常每卡复制；embedding 与 LM head 可按词表维切分（vocab 并行）；KV 头数必须能被 TP 整除，否则要复制 KV。这些复制的参数会让每卡显存略高于 $W / \text{TP}$。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q7"></a>

### Q7. 【高频】激活显存怎么估？为什么它随 batch 和序列长度增长得这么快？

**答：** 每层激活约 $34 \cdot s \cdot b \cdot h + 5 \cdot a \cdot s^2 \cdot b$ 字节：前者线性于序列长度，后者是注意力中间量、二次于序列长度（FA 可大幅降低）。以 70B、 $h=8192$、 $s=4096$、 $b=1$、80 层粗估，仅线性项就约 91GB，所以必须用 activation checkpointing 或 selective recompute。

<sub>![追问](assets/badges/follow.svg)</sub> **logits 为什么也会 OOM？**  
**答：** logits 形状是 batch × seq × vocab，BF16 下 $1 \times 8192 \times 128\text{K} \times 2\ \text{B} \approx 2\ \text{GB}$，再加 softmax 与交叉熵的中间量更大；长序列或大词表时用 chunked cross-entropy 分块计算 loss，或 fused linear cross-entropy，避免物化完整 logits。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q8"></a>

### Q8. 【进阶】一个 8 卡节点、每卡 80GB，用 ZeRO-3 加激活重计算最多能训多大 dense 模型？

**答：** ZeRO-3 下每参数静态状态 $16\ \text{B} \div 8 = 2\ \text{B}$；每卡 80GB 先扣掉约 8GB 的 CUDA context、通信缓冲等运行时开销，按 72GB 可用估， $8 \times 72\ \text{GB} \approx 576\ \text{GB}$，再扣除激活与碎片后按 400GB 算，理论约 200B 参数，实际 70B–130B 更现实。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 8 卡 ZeRO-3 训大模型常卡在通信？**  
**答：** ZeRO-3 每层前向要 all-gather 全部参数、反向再 all-gather 一次并 reduce-scatter 梯度，通信量约 3 倍参数量；8 卡虽在 NVLink 域内，但小 batch 时每层计算时间很短，通信占比高且位于关键路径无法隐藏，MFU 明显下降，通常要靠增大 batch 或 HSDP 缓解。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q9"></a>

### Q9. 【必考】MFU 怎么算？为什么常见只有 35%–50%？

**答：** $\text{MFU} = \text{throughput} \times 6N / \text{peak FLOPs}$（dense 模型）。损耗来自通信等待、流水线气泡、重计算带来的额外计算、小 kernel 与 launch 开销、带宽受限算子（softmax、LayerNorm）、负载不均与 straggler。LLaMA-3 405B 训练报告 MFU 约 38%–43%。

<sub>![追问](assets/badges/follow.svg)</sub> **MFU 与 HFU 的区别？**  
**答：** MFU 的分子只算模型本身的 FLOPs（即 $6ND$），HFU 把激活重计算、通信辅助计算等额外 FLOPs 也算进去，所以 HFU 通常高于 MFU；两者差距反映重计算与实现开销占比，MFU 低而 HFU 高说明大量时间花在重算上。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="s2"></a>

## 二、并行策略与分布式训练（Q10–Q20）

<a id="q10"></a>

### Q10. 【必考】DP、TP、PP、ZeRO 各切什么、通信什么、适合什么规模？

**答：** DP 切数据、复制模型，all-reduce 梯度，适合单卡放得下模型；TP 切层内矩阵，每层 2 次 all-reduce，通信频繁必须放 NVLink 域；PP 切层，只在边界传激活，通信量小但有气泡，适合跨机；ZeRO 切优化器状态/梯度/参数，用通信换显存。组合通常是 TP（机内）× PP（机间）× DP（最外层）。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 TP 一般不超过 8？**  
**答：** TP 每层 2 次 all-reduce，通信量随 hidden 与 batch 增大且随层数累积；跨机带宽比 NVLink 低约 9 倍、延迟更高，跨机 TP 的通信时间会超过计算时间。因此 TP 组限制在一个 NVLink 域（8 卡）内，更大规模靠 PP、DP、EP 扩展。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q11"></a>

### Q11. 【必考】TP 的列并行与行并行怎么切？为什么每层需要 2 次 all-reduce？

**答：** MLP 第一层按输出维列切，各卡得到部分激活；第二层按输入维行切，各卡得到部分和，需要一次 all-reduce 求和。Attention 的 QKV 投影按头列切，输出投影行切，同样一次 all-reduce。因此每个 Transformer block 共 2 次 all-reduce。

<sub>![追问](assets/badges/follow.svg)</sub> **TP 为什么通常限制在单机 8 卡内？**  
**答：** 每层 2 次 all-reduce 都在关键路径上，对延迟与带宽极其敏感；机内 NVLink 单向约 450GB/s、延迟微秒级，跨机 IB 400G 单向只有约 50GB/s 且延迟高一个量级，TP 跨机后通信很快压过计算、MFU 断崖下跌。所以 TP 一般不超过 8 卡（正好一个 NVLink 域），跨机扩展交给 DP、PP 或 CP。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q12"></a>

### Q12. 【进阶】SP（序列并行）与 CP（上下文并行）有什么区别？Megatron 的 SP 到底省了什么？

**答：** TP 把每个 token 的 hidden 切到组内各卡，但 LayerNorm、Dropout 这类逐 token 算子在 TP 下会重复计算，激活仍是完整序列；SP 把序列维也切到 TP 组内，LayerNorm 前后激活按序列切分，同时把 TP 的 AllReduce 换成 AllGather + ReduceScatter，激活显存再降 tp 倍、通信与计算切分更匹配。CP（Ring Attention / Ulysses）是把长序列按 token 切到不同卡、各自算局部 attention 再交换 KV，属于序列维并行，用于序列长到单卡放不下的场景（如 128K 以上），通信是点对点 ring 或 all-to-all。一句话：SP 解决 TP 的激活冗余，CP 解决超长序列的显存与算力扩展。

<sub>![追问](assets/badges/follow.svg)</sub> **SP 为什么要把 AllReduce 改成 AllGather + ReduceScatter？**  
**答：** SP 下输入已按序列切分，前向用 AllGather 收齐、反向用 ReduceScatter 汇总梯度，通信总量与 AllReduce 相当，但避免了每个 rank 持有完整激活，且与 TP 的列并行、行并行正好衔接，省显存的同时不增加通信量。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **CP 和 TP 能同时用吗？**  
**答：** 能，而且常常必须同时用：TP 切 hidden 维、CP 切序列维，两者正交，例如 128K 训练用 TP=8（机内）× CP=8（跨机）× DP。代价是 CP 的通信发生在 attention 内部（每层 KV 的 all-gather 或 ring 传递），与 TP 的 all-reduce 叠加后通信量可能超过计算，需要用 Ring/Ulysses 融合的 attention 把通信与 softmax 计算重叠。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q13"></a>

### Q13. 【必考】PP 的气泡怎么算？1F1B 为什么能省显存？

**答：** 气泡比例约 $\dfrac{p-1}{m+p-1}$， $p$ 为阶段数、 $m$ 为微批数。1F1B 在 warmup 后每做一个前向就做一个反向，使在途激活从 $O(m)$ 降到 $O(p)$，气泡不变；interleaved 1F1B 把每卡拆成多个虚拟 stage，气泡进一步下降但通信次数增加。

<sub>![追问](assets/badges/follow.svg)</sub> **zero-bubble 怎么做到近乎零气泡？**  
**答：** 把反向拆成计算输入梯度的 B 与计算权重梯度的 W，W 不依赖前一层的梯度，可以延后填充到流水线气泡里，用气泡时间做 W；配合重排调度与权重梯度累积，理想情况下气泡趋近于零，代价是显存略增与实现复杂。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q14"></a>

### Q14. 【必考】ZeRO-1/2/3 的显存与通信如何权衡？为什么 ZeRO-3 常更慢？

**答：** 每参数显存 $16\ \text{B} \to$ ZeRO-1 约 $4+12/N \to$ ZeRO-2 约 $2+12/N \to$ ZeRO-3 约 $16/N$。通信量约为参数量的 $1\times/2\times/3\times$：ZeRO-1 只需 reduce-scatter 梯度，ZeRO-2 加一次 all-gather，ZeRO-3 前向 all-gather、反向 all-gather、反向 reduce-scatter。ZeRO-3 把 all-gather 放进前向关键路径，无法隐藏时吞吐下降，需配合 prefetch、增大 batch 或 HSDP。

<sub>![追问](assets/badges/follow.svg)</sub> **ZeRO-Offload 的代价？**  
**答：** 把优化器状态、梯度甚至参数卸载到 CPU 或 NVMe，数据要走 PCIe（约 64GB/s）而不是 NVLink（450GB/s），每次更新都要跨 PCIe 传输，带宽成为瓶颈，吞吐通常明显下降；适合显存受限的单机微调，不适合大规模预训练。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q15"></a>

### Q15. 【高频】FSDP 的 wrap 策略与 prefetch 怎么调？

**答：** 按 Transformer block 为单位 wrap，forward prefetch 提前 gather 下一层参数，backward prefetch 反向提前 gather；limit_all_gathers 限制并发 all-gather 防止显存峰值；sharding strategy 可选 FULL_SHARD、SHARD_GRAD_OP（等价 ZeRO-2）、HYBRID_SHARD（节点内分片、节点间复制）。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 FSDP 下 batch 小反而更慢？**  
**答：** FSDP 每层都要 all-gather 参数，通信量固定；batch 小时每层计算时间变短，通信无法被计算掩盖，通信占比上升，小消息的固定延迟占比也更高，MFU 下降。增大 batch 或改用 HSDP 可缓解。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q16"></a>

### Q16. 【高频】梯度累积与 PP 的 micro-batch 有什么区别？全局 batch 怎么换算？

**答：** 梯度累积是同一 stage 顺序跑多个 micro-batch 再更新一次；PP 的 micro-batch 是流水线调度单位，跨 stage 并行执行。全局 batch $B_{\text{global}} = \text{micro-batch} \times \text{DP} \times \text{grad accum}$，PP 不改变全局 batch 只改变调度粒度。注意 loss 要按 token 数加权并除以累积步数。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么梯度累积时 loss 要除以累积步数？**  
**答：** 梯度累积等价于把多个 micro-batch 拼成一个大 batch，如果每个 micro-batch 都按原始 loss 反传，梯度会被放大 K 倍、等效学习率变大；除以累积步数（或按有效 token 数加权平均）才能保持与真实大 batch 一致的平均梯度。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q17"></a>

### Q17. 【高频】混合精度训练为什么需要 FP32 主权重？loss scaling 怎么工作？

**答：** FP16 最小正规数约 6e-5，小梯度会下溢；BF16 范围够但尾数仅 7 位，约 1e-4 量级的参数更新会被舍入吞掉，所以要用 FP32 维护主权重：前向反向用低精度计算，更新在 FP32 上做。loss scaling 把 loss 乘 S 放大梯度防下溢，更新前再除回，遇 inf/nan 动态减半。

<sub>![追问](assets/badges/follow.svg)</sub> **BF16 需要 loss scaling 吗？**  
**答：** 不需要。BF16 有 8 位指数、范围与 FP32 相同（最小正规数约 1e-38），小梯度不会下溢；但尾数只有 7 位，小更新会被舍入吞掉，所以仍然需要 FP32 主权重与 FP32 优化器状态来补偿。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q18"></a>

### Q18. 【高频】MoE 训练的并行怎么组织？为什么需要 EP 加 all-to-all？

**答：** 专家数远超单卡容量时按 EP 把专家分布到多卡；token 经 gating 选 top-k 专家后通过 all-to-all 发到目标专家所在 rank，计算后再 all-to-all 收回，每层通信量约 $2 \times \text{top-}k \times s \times b \times h \times \text{bytes}$。Attention 通常走 DP/TP，MoE 走 EP，形成 attention DP 加 MoE EP 的混合并行。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 MoE 倾向 dropless？**  
**答：** capacity factor 超限就丢 token，会丢失训练信号、让部分 token 拿不到梯度；dropless 不设硬上限，用变长 all-to-all 缓冲与 grouped GEMM 处理变长段，再靠负载均衡控制显存峰值，效果更好但实现更复杂。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q19"></a>

### Q19. 【进阶】3D 并行的 rank 排布原则？给一个 1024 卡训 400B 模型的方案。

**答：** 原则是把通信最密集的维度放在带宽最高的域内。示例：单机 TP=8（或 TP=4 加 SP=2），跨机 PP=8（64 卡一组），最外层 DP=16，共 $8 \times 8 \times 16 = 1024$ 卡；MoE 模型再加 EP=64（跨 8 机）并让 attention 用 DP。要保证 TP 组在 NVLink 域内、EP 组同 rail、PP 组尽量在同一 leaf 下。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 PP 阶段数不能太大？**  
**答：** 气泡比例 $\dfrac{p-1}{m+p-1}$ 随阶段数 $p$ 增长，需要更多 micro-batch 才能摊薄；同时每 stage 层数变少，计算通信比下降，embedding 与 LM head 的分摊也变差，所以 PP 通常取 4–16 个 stage。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q20"></a>

### Q20. 【加分】DualPipe、zero-bubble 这些新流水线调度解决了什么？为什么 2025 年后又火了？

**答：** 传统 1F1B 有两个气泡来源：流水线的 warmup/cooldown 阶段，以及反向传播里输入梯度 B 与权重梯度 W 的依赖顺序——W 要等前一层 B 回来，导致 GPU 空闲。DualPipe（DeepSeek-V3）把前向与反向切成更细的块，从两头同时喂 micro-batch（双向流水），让 F 与 B 交错排布，气泡率约减半，代价是需要双份参数与激活缓冲、显存压力大。zero-bubble（ZB1/ZB2/ZB-V）则把 B 拆成 B 与 W 分别调度，用可提前计算的 W 填满空隙。核心思想一致：把等待依赖的时间用可提前做的计算填满，micro-batch 数 m 不大时收益最明显，这正是大模型训练（显存紧、m 小）的典型场景。

<sub>![追问](assets/badges/follow.svg)</sub> **气泡率怎么算？**  
**答：** 1F1B 稳态气泡占比约 $\dfrac{p-1}{m+p-1}$， $p$ 为流水线级数、 $m$ 为 micro-batch 数；m 越大越接近 0，所以实践里常增大 m（梯度累积）或减小 p，DualPipe 则是在不增大 m 的前提下把系数再砍一半。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么 DualPipe 只在超大规模才划算？**  
**答：** 它要同时维护两个方向的流水，参数与激活各存约两份，显存开销接近 1.5–2 倍；只有模型能用 EP/ZeRO 把单卡状态压得很小、且流水线级数 p 较大（气泡占比高）时才划算。小规模下省下的气泡时间抵不过显存换来的更小 micro-batch。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="s3"></a>

## 三、推理基础与指标（Q21–Q29）

<a id="q21"></a>

### Q21. 【必考】prefill 与 decode 的计算特性差异？为什么一个 compute-bound、一个 memory-bound？

**答：** prefill 一次处理 s 个 token，矩阵乘 M 维大、算术强度高，算力受限，决定 TTFT；decode 每步 $M=1$（或 batch 大小），是 GEMV 或小 GEMM，算术强度约 1，受 HBM 带宽限制，决定 TPOT。因此 prefill 优化靠 FA、大 TP、chunked prefill；decode 优化靠大 batch、低精度权重、GQA/MLA、投机解码。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 PD 分离能把两者都优化好？**  
**答：** prefill 需要大 TP、高算力利用率，decode 需要小 TP、大 batch、大显存容量；混在一起时同一套并行配置无法同时最优，还会互相抢占。分离后各自选硬件、并行与 batch 策略，KV 经 RDMA 传输，尾延迟和整体成本都改善。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q22"></a>

### Q22. 【必考】TTFT、TPOT、ITL、throughput、goodput 的定义与关系？

**答：** TTFT 是首 token 延迟（含排队与 prefill）； $\text{TPOT} = \dfrac{\text{total latency} - \text{TTFT}}{\text{output tokens} - 1}$；ITL 是相邻 token 间隔，决定流式体验；throughput 是总 tokens/s（输入加输出）；goodput 是满足 SLO（如 TTFT 小于 1s、TPOT 小于 50ms）的有效吞吐。吞吐与延迟通常此消彼长，要在 SLO 下取最大 goodput。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 tokens/s 高不代表体验好？**  
**答：** tokens/s 是聚合吞吐，可能靠极大 batch 换来，此时 TPOT 很长、排队很久；流式体验取决于 ITL 的稳定性与 P99 尾延迟，而不是平均值。所以要看 goodput（满足 SLO 的吞吐）以及 TTFT、TPOT 的 P99。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q23"></a>

### Q23. 【必考】PagedAttention 解决什么问题？block table 怎么工作？

**答：** 按最大长度连续预分配 KV 会因未知生成长度造成严重碎片（vLLM 论文指出浪费可达 60%–80%）。PagedAttention 把 KV 切成固定大小 block（默认 16 token），逻辑块经 block table 映射到非连续物理块，按需分配，显存利用率接近 100%，并支持 copy-on-write 共享（beam search、前缀复用）。

<sub>![追问](assets/badges/follow.svg)</sub> **block 太大或太小有什么问题？**  
**答：** block 大（如 128）时请求最后一块平均浪费一半，内部碎片多；block 小（如 1）时 block table 与元数据开销大、kernel gather 更碎、访存效率低。16 是常见的折中。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q24"></a>

### Q24. 【高频】vLLM、SGLang、TensorRT-LLM 的核心差异是什么？

**答：** vLLM 以 PagedAttention、continuous batching 与 V1 架构（piecewise CUDA Graph、统一调度）为核心，模型与生态支持最广；SGLang 以 RadixAttention 前缀树复用、结构化输出（compressed FSM）和高性能调度见长，多轮与共享前缀场景吞吐高；TensorRT-LLM 走编译式路线（预编译 engine、kernel 融合、in-flight batching、FP8/FP4），单卡性能极致但适配与编译成本高。

<sub>![追问](assets/badges/follow.svg)</sub> **什么时候优先选 SGLang？**  
**答：** 多轮对话、固定长系统提示、few-shot 模板、结构化输出（JSON、正则）、Agent 工具调用这类前缀重复率高又需要约束解码的场景，RadixAttention 加前缀感知调度的收益最大。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q25"></a>

### Q25. 【必考】投机解码的原理？加速比公式与失效场景？

**答：** draft 模型或预测头先猜 k 个 token，target 模型并行验证并接受匹配前缀。接受率为 $\alpha$ 时每轮期望产出 $\dfrac{1-\alpha^{k+1}}{1-\alpha}$ 个 token，加速比约为 $\dfrac{\text{expected tokens}}{1 + k \cdot c}$， $c$ 是 draft 相对成本。失效场景：α 低、batch 很大（target 已 compute-bound，验证不省时间）、draft 成本高、高温采样导致分布偏移。

<sub>![追问](assets/badges/follow.svg)</sub> **EAGLE 与 Medusa 的区别？**  
**答：** Medusa 在 target 模型上加多个预测头并行预测后续多个位置，结构简单但各头相互独立；EAGLE 用 target 的 hidden state 自回归地预测下一 token 的特征，再经 LM head 得到分布，接受率更高（常 0.7 以上），EAGLE-3 改为多层特征融合。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q26"></a>

### Q26. 【必考】prefix caching / prompt caching 的原理与收益边界？

**答：** 对完全相同的前缀复用已算好的 KV，跳过 prefill。收益 $\approx \text{prefix length} \times \text{prefill cost per token}$，对长系统提示、few-shot 模板、多轮对话收益大，TTFT 可降数倍。边界：前缀必须 token 级完全一致；命中率受路由影响，需要 cache-aware 路由；缓存占显存需 LRU 淘汰；多租户要隔离配额。

<sub>![追问](assets/badges/follow.svg)</sub> **SGLang 的 RadixAttention 怎么组织？**  
**答：** 把所有请求的前缀 KV 组织成 radix tree，节点对应一段 token 序列，相同前缀共享节点与 KV；新请求按最长前缀匹配复用，节点带引用计数并做 LRU 淘汰；调度器据此做 cache-aware 排序以提高命中率。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q27"></a>

### Q27. 【高频】推理吞吐与延迟怎么权衡？给定 SLO 怎么选 batch？

**答：** batch 增大时吞吐上升（摊薄权重读取），但 TPOT 也上升（每步计算与通信时间增加），进入算力受限区后吞吐饱和。做法是压测不同并发下的 TTFT/TPOT/吞吐曲线，取满足 SLO（如 TPOT P99 小于 50ms）的最大 batch，并用 chunked prefill 限制每步 token 预算避免 prefill 抖动。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 decode 的 batch 不能无限大？**  
**答：** 一是 KV 显存容量有限（并发 $\approx \text{KV pool} / \text{KV per request}$）；二是 batch 增大后每步要读更多 KV、计算与通信时间增加，TPOT 线性上升；进入算力受限区后吞吐也不再增长，所以存在最优点。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q28"></a>

### Q28. 【高频】推理引擎的调度器做什么？chunked prefill 解决什么问题？

**答：** 调度器维护 waiting/running 队列，决定每步哪些请求进入 batch、分配与回收 KV block、处理抢占（recompute 或 swap）、按优先级与 SLO 排序。chunked prefill 把长 prompt 的 prefill 切成多个 chunk 与 decode 混批，避免长 prefill 独占 GPU 造成其他请求 TPOT 抖动，同时保持算力利用率。

<sub>![追问](assets/badges/follow.svg)</sub> **抢占时 recompute 与 swap 怎么选？**  
**答：** recompute 丢弃 KV，恢复时重新 prefill，省显存与 PCIe 但浪费算力，适合短序列或算力富余；swap 把 KV 换到主机内存，恢复快但占 PCIe 带宽与主机内存，适合长序列且 PCIe 空闲的场景。vLLM 默认用 recompute。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q29"></a>

### Q29. 【进阶】如何给推理服务做压测与容量规划？

**答：** 先明确负载模型（输入/输出长度分布、并发、到达率），用 vLLM 的 benchmark_serving、SGLang bench 或压测工具，固定硬件、精度、TP 与引擎版本，报告 TTFT/TPOT/吞吐的 P50/P99 与 goodput；容量 $= \text{QPS} \times \text{avg latency} / \text{effective throughput}$，并留约 30% 余量应对突发与故障。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么离线最大吞吐不能直接用于线上？**  
**答：** 离线压测通常固定最大 batch、没有到达过程、没有 SLO 约束，只测总 tokens/s；线上有突发到达、排队、长尾请求和 TTFT/TPOT 约束，prefix 命中率与请求长度分布也不同，实际 goodput 往往低很多。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="s4"></a>

## 四、KV Cache 与注意力优化（Q30–Q40）

<a id="q30"></a>

### Q30. 【必考】MHA、MQA、GQA、MLA 的区别？各自 KV Cache 大小怎么比？

**答：** MHA 每个头独立 KV；MQA 所有头共享 1 组 KV（KV 降为 $1/n_h$，质量略降）；GQA 分 g 组共享（KV 降为 $g/n_h$，是当前主流折中，常见 8 组）；MLA 把 KV 联合低秩压缩为 latent（512 维）加 RoPE 键（64 维），每 token 每层 576 元素，约为 GQA 8 组的 $1/3.6$、MHA 的 $1/57$，效果接近 MHA。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 GQA 能减少 decode 访存？**  
**答：** decode 每步要读全部 KV，读取量 $= 2 \times \text{layers} \times H_{\text{kv}} \times d_{\text{head}} \times \text{seq} \times \text{bytes}$；GQA 把 KV 头从 $n_h$ 降到 $g$ 组，KV 体积与读取量按 $g/n_h$ 缩小（例如 64 头降到 8 组就是 $1/8$），直接缓解带宽瓶颈。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q31"></a>

### Q31. 【必考】FlashAttention 为什么快？online softmax 怎么推导？

**答：** 标准 attention 要把 s×s 分数矩阵写回 HBM，显存与访存都是 $O(s^2)$；FA 把 Q/K/V 分块载入 SRAM，用 online softmax 维护 running max m、running sum l 与累加输出 $O$： $m_{\text{new}} = \max(m, \max(S_{\text{block}}))$， $l_{\text{new}} = l \cdot \exp(m - m_{\text{new}}) + \sum \exp(S_{\text{block}} - m_{\text{new}})$， $O_{\text{new}} = (O \cdot \exp(m - m_{\text{new}}) + \exp(S_{\text{block}} - m_{\text{new}}) \cdot V) / l_{\text{new}}$。不物化 $s \times s$ 矩阵，显存降到 $O(s)$，访存大幅减少，反向用重计算。

<sub>![追问](assets/badges/follow.svg)</sub> **FA 在 decode 阶段有用吗？**  
**答：** decode 时 query 只有 1 个 token，attention 是 GEMV 型、受 KV 读取带宽限制，普通 FA 的分块收益有限；实践中用 FlashDecoding 或 split-KV 把 KV 沿长度切分到多个 block 并行计算再规约，提升长上下文与小 batch 下的并行度。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q32"></a>

### Q32. 【高频】FlashAttention-2 与 FlashAttention-3 的改进点？

**答：** FA2 增加序列维并行、调整循环顺序减少 rescale、优化 warp 间分工，A100 上可达峰值 50%–70%；FA3 针对 Hopper 做 warp specialization（TMA 加载、wgmma、softmax 分工）、pingpong 调度让 GEMM 与 softmax 重叠、支持 FP8，可达峰值 75% 以上，比 FA2 快 1.5–2 倍。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 FA 的反向需要重计算？**  
**答：** 前向只保存输出 $O$ 与 softmax 的统计量 $m$、 $l$，不保存 $s \times s$ 的注意力矩阵 $P$；反向计算 $dS$ 需要 $P$，于是用保存的 Q/K/V 与 m、l 重新计算 P。用约一次前向级别的计算换掉 $O(s^2)$ 的显存。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q33"></a>

### Q33. 【加分】FlashMLA 是什么？MLA 的 KV 压缩在 kernel 层面怎么落地？

**答：** MLA 把每层 KV 压成低秩潜向量 $c_{\text{KV}}$（512 维）加解耦的 RoPE 分量（64 维），推理时把 K 的吸收矩阵并进 Q 的投影（weight absorption），直接对 576 维 latent 做 attention，KV Cache 比 MHA 小一个数量级。难点是头维 576 不是 2 的幂、无法直接套 128 宽的 tensor core tile：FlashMLA 的做法是把 512 与 64 两段分开做 MMA，decode 用 split-KV 并行加专门 reduction，prefill 用 FlashAttention 风格分块 online softmax，并针对 Hopper 的 TMA、wgmma 做双缓冲与 warp 分工，在 H800 上把 decode 的 KV 读取带宽打到数 TB/s 级。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 MLA 推理时可以不物化 K/V？**  
**答：** 分数 $q \cdot k$ 可写成含 $W_{\text{UK}}$ 的形式，把 $W_{\text{UK}}$ 吸收进 $W_Q$ 后直接用 $q' \cdot c_{\text{KV}}$ 计算，V 同理；只有 RoPE 那 64 维要单独拼回，所以显存里只存 latent，kernel 内按需解压到寄存器与 shared memory。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **MLA 和 GQA 怎么选？**  
**答：** GQA 实现简单、kernel 成熟、头数可任意调，但压缩比有限（按 128 头算，8 组约为 MHA 的 $1/16$）；MLA 把 KV 压到每 token 每层 576 维（约为 GQA 8 组的 $1/3.6$），效果接近甚至超过 MHA，但要求训练时就采用低秩结构，推理还要配套 weight absorption 与专用 kernel。长上下文与大规模推理更偏 MLA，中小模型与生态兼容优先选 GQA。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q34"></a>

### Q34. 【高频】RoPE 是什么？长度外推有哪些方法？

**答：** RoPE 对 Q/K 施加与位置相关的旋转矩阵，使内积只依赖相对位置 $m - n$。外推方法：PI 位置插值（线性压缩位置索引）、NTK-aware（提高 base theta，按频率非均匀缩放）、YaRN（分频段 ramp 加注意力温度缩放）、LongRoPE（多阶段渐进扩展）。评测看长上下文检索与困惑度。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么直接外推会崩？**  
**答：** RoPE 每个维度对应不同频率，训练时只见过有限位置范围内的相位；直接外推到更长位置时高频维度出现训练中未见过的角度，注意力分数分布失真、困惑度爆炸。所以要用 PI、NTK、YaRN 调整频率或位置映射，并配合少量长文本继续训练。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q35"></a>

### Q35. 【进阶】KV Cache 量化为什么 K 比 V 难？有哪些方法？

**答：** K 在通道维存在持续 outlier，per-tensor 量化会被少数通道主导，需要 per-channel 量化；且 K 的误差经 $QK^\top$ 放大直接影响注意力分布，检索类任务最敏感。V 分布较平滑，per-token 量化即可。方法有 FP8 KV（E4M3 加 per-head scale）、INT8/INT4（KIVI：K per-channel、V per-token）、Hadamard 旋转平滑 outlier，以及 token 驱逐（H2O、StreamingLLM）。

<sub>![追问](assets/badges/follow.svg)</sub> **KV 量化的吞吐收益来自哪？**  
**答：** decode 是带宽受限，KV 量化（如 FP16 到 FP8）使每步 KV 读取字节减半，直接降低 TPOT；同时同样显存能放更多 KV，可支持更大 batch 或更长上下文。prefill 是算力受限，收益小。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q36"></a>

### Q36. 【高频】多轮对话与 Agent 场景 KV Cache 如何复用？有哪些坑？

**答：** 保留历史轮 KV，新轮只 prefill 新增 token；系统提示与工具返回的固定前缀可命中缓存。坑：上下文超长需要截断或摘要，丢弃中间轮会破坏前缀链导致后续全部失效；缓存跨实例不共享需要会话亲和；工具返回内容变化使前缀失效；长会话 KV 显存持续增长需要淘汰策略。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 Agent 场景 TTFT 优化收益特别大？**  
**答：** Agent 多轮调用、系统提示与工具定义很长且固定、每轮只追加少量 token，前缀重复率极高；prefix caching 命中后只需 prefill 新增部分，TTFT 可降数倍，配合会话亲和还能进一步提高命中率。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q37"></a>

### Q37. 【进阶】GQA 的 KV 头数如何选择？与 TP 有什么关系？

**答：** KV 头越少，KV Cache 与 decode 带宽压力越小，但精度略降，常见 8 组。TP 切分时 KV 头数要能被 TP 整除，否则需要复制 KV；GQA 8 组时 TP 最大为 8，若要用 TP=16 需要 KV 复制或改用 MLA（latent 可切分，或按 Q 头切）。

<sub>![追问](assets/badges/follow.svg)</sub> **MLA 在 TP 下怎么处理？**  
**答：** MLA 的 KV 是共享的 latent，不能按头切分，TP 时通常复制 latent（体积很小可接受）或按 latent 维度切分做 all-reduce；decode 更常用 attention DP（每卡处理不同请求）来避免复制，并配合 FlashMLA 的 split-KV。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q38"></a>

### Q38. 【进阶】长上下文训练中 Ring Attention、Ulysses、CP 怎么选？

**答：** Ulysses 用 all-to-all 在序列维与头维间互换，每层通信量约 $2 \cdot s \cdot h \cdot b / \text{cp}$，要求头数不小于 cp，适合头多、序列中等的场景；Ring 沿环传递 KV 块，通信量约 $2 \cdot (s/\text{cp}) \cdot h_{\text{kv}} \cdot b$，可与注意力计算完全重叠，扩展性最好但实现复杂、需 zigzag 均衡负载；工程上常用 2D CP（组内 Ulysses、组间 Ring）。

<sub>![追问](assets/badges/follow.svg)</sub> **CP 与 TP 同时用要注意什么？**  
**答：** Ulysses 要求头数能被 $\text{TP} \times \text{CP}$ 整除；Ring 的 KV 传递与 TP 的 all-reduce 可能争抢同一网络，需要把 TP 放 NVLink 域、CP 跨机并做通信重叠；序列切分要负载均衡（zigzag），激活与 logits 也要分块计算 loss。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q39"></a>

### Q39. 【进阶】KV Cache 的 offload 与分层缓存（GPU→CPU→SSD）怎么做？LMCache 这类方案解决什么问题？

**答：** 把不活跃请求的 KV 按块换出到 CPU 内存甚至 NVMe，需要时再换回。工程要点：①以块（如 64 token）为单位，与 PagedAttention 的 block table 对齐；②命中优先，用前缀哈希建索引，命中直接复用、免重算 prefill；③传输走 pinned memory 加 RDMA/GPUDirect，PCIe 4.0 x16 约 25GB/s，搬 1GB KV 约 40ms，只有比重算 prefill 便宜才划算；④淘汰按 LRU 与热度，避免抖动。典型收益是把「长 system prompt 加多轮」场景的 TTFT 从秒级降到百毫秒级，代价是 CPU 内存容量与带宽成为新瓶颈。

<sub>![追问](assets/badges/follow.svg)</sub> **什么情况下 offload 反而更慢？**  
**答：** 当 KV 传输时间大于重算 prefill 时间时（短上下文、大 batch、PCIe 带宽紧张），或换入换出引发 thrash；此时不如直接 recompute 或丢弃。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **offload 容量怎么规划？**  
**答：** 按「可换出块数 = CPU 内存 / 每块 KV 字节」估：每块 64 token、80 层、GQA 8 头×128 维、BF16，每块约 $64 \times 0.33\ \text{MB} \approx 21\ \text{MB}$，1TB 内存约 4.8 万块、约 300 万 token；再按 PCIe 25GB/s 的换入换出带宽与目标命中率定预留，通常 CPU 内存按 HBM 的 2–4 倍配置。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q40"></a>

### Q40. 【加分】Attention sink 是什么？为什么长上下文里 KV 驱逐（eviction）会掉点，StreamingLLM 怎么解决？

**答：** 观察发现 softmax 的分母里，开头几个 token（尤其第一个）会吸收大量注意力权重，即使语义无关，它们就是 sink。按最近窗口滑动、把开头 token 丢掉会让模型输出崩掉（困惑度爆炸）；StreamingLLM 的做法是永远保留最初 4 个 token 的 KV 当 sink，再拼最近窗口的 KV，并配合 RoPE 位置重定位，就能在固定 KV 预算下稳定流式生成百万 token。后续 H2O、SnapKV、Quest 等按注意力权重或重要性挑选保留块，思路同源：预算有限时先保 sink、再保高权重块。

<sub>![追问](assets/badges/follow.svg)</sub> **这和 prefix caching 的区别？**  
**答：** prefix caching 复用相同前缀的精确 KV，不丢信息；eviction 是容量不足时主动丢 KV 换长度，有损，必须做精度回归评估。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **驱逐策略会不会伤害「需要回忆中段」的任务？**  
**答：** 会。滑窗加 sink 对「开头给指令、结尾提问题」很有效，但长文档 QA、代码库理解需要精确引用中段细节时会丢信息；这类场景要靠 RAG 检索、分层摘要，或者用可训练的稀疏注意力（NSA/DSA）让模型自己学会选块。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="s5"></a>

## 五、推理引擎与调度（Q41–Q52）

<a id="q41"></a>

### Q41. 【必考】vLLM 由哪些模块组成？一个请求从进入到返回经历什么？

**答：** 入口（API/Engine）→ tokenizer → scheduler（waiting/running 队列、chunked prefill、抢占）→ KV cache manager（block pool、block table、prefix cache）→ model runner（输入准备、CUDA Graph/piecewise graph、attention backend 如 FlashAttention、FlashInfer、FlashMLA）→ sampler → detokenizer → 流式返回。V1 架构把调度与执行解耦，异步调度降低 CPU 开销。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么启动后 nvidia-smi 显示显存几乎被占满？**  
**答：** vLLM 按 gpu_memory_utilization（默认 0.9）把权重之外的大部分显存一次性预分配为 KV block pool，避免运行时碎片与 OOM；空闲块也显示为已用，这是设计行为，可通过参数调整比例。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q42"></a>

### Q42. 【必考】continuous batching 在引擎里如何实现？调度每一步做什么？

**答：** 每个 iteration：① 处理已完成请求，释放 KV 块；② 从 waiting 取新请求（受 max_num_seqs、max_num_batched_tokens 与 KV 可用块数约束），分配 KV 块，prefill 可切块；③ 组装 running batch（decode 加可能的 prefill chunk）；④ 执行 forward 并采样；⑤ 更新状态。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么限制 max_num_batched_tokens？**  
**答：** 它控制单步处理的 token 总数（prefill chunk 加 decode），限制后单步耗时可控，避免长 prefill 阻塞 decode 造成 TPOT 抖动，同时也控制激活峰值；设得太小会降低吞吐，要按负载调优。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q43"></a>

### Q43. 【高频】preemption（抢占）是什么？recompute 与 swap 怎么选？

**答：** KV 显存不足时调度器驱逐部分 running 请求：recompute 丢弃 KV，恢复时重新 prefill，浪费算力但省显存与 PCIe；swap 把 KV 换到主机内存，保留进度但占 PCIe 带宽与主机内存。vLLM 默认用 recompute，高优先级新请求或长请求常触发抢占。

<sub>![追问](assets/badges/follow.svg)</sub> **抢占频繁说明什么？**  
**答：** 说明并发请求的 KV 需求超过了池容量：max_num_seqs 过大、max_model_len 过长、prefix 缓存占用过多或长请求突增。应降低并发上限、开启 chunked prefill 与 prefix 共享，或增加 KV 空间。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q44"></a>

### Q44. 【高频】CUDA Graph 在推理中怎么用？piecewise CUDA Graph 是什么？

**答：** 把固定 shape 的 kernel 序列录成图、一次提交重复回放，消除 CPU launch 开销（decode 小 kernel 多，launch 可能占 30% 以上）。限制是静态地址与 shape，动态 batch 需分桶或 padding。vLLM V1 的 piecewise CUDA Graph 把模型切成若干段，attention 等依赖动态 KV 长度的部分留在图外，其余静态子图入图，兼顾动态性与低开销。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 attention 难以入图？**  
**答：** attention 的 KV 地址由 block table 动态决定、序列长度每步变化、还要读取刚写入的 KV，地址与 shape 都不固定；CUDA Graph 要求静态地址与 shape，所以只能把 attention 留在图外，其余静态子图入图。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q45"></a>

### Q45. 【高频】推理的 CPU 瓶颈体现在哪？怎么优化？

**答：** tokenize 与 detokenize、采样（top-p/top-k 排序）、调度循环、Python 开销、KV 管理、HTTP 框架。高 QPS 小模型或小 batch 时 CPU 成为瓶颈，GPU 利用率低。优化：Rust/C++ 前端、异步流水、批量采样、CUDA Graph、async scheduling 减少每步同步。

<sub>![追问](assets/badges/follow.svg)</sub> **怎么判断是 CPU 瓶颈？**  
**答：** nsys 时间线里 GPU 出现规律性空隙、CPU 上 launch 与 tokenize、调度占比高；GPU 利用率低但 waiting 队列有请求；CPU 火焰图集中在 Python 调度或采样。此时优化前端与调度比优化 kernel 更有效。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q46"></a>

### Q46. 【高频】结构化输出（JSON、正则）如何实现？如何不拖慢 decode？

**答：** 把语法编译成 FSM 或自动机，每步按当前状态生成允许 token 的位图，采样前 mask logits（不允许的置为负无穷）。高效实现要把状态转移与掩码计算放到 GPU 或 C++ 侧，预计算状态到位图的缓存；确定性强制的片段可用 jump-forward 直接填入。代表实现是 SGLang 的 compressed FSM、xgrammar、Outlines。

<sub>![追问](assets/badges/follow.svg)</sub> **约束解码会不会降低质量？**  
**答：** 会。强制只能输出合法 token 相当于改变了采样分布，模型原本想输出的内容被剪掉后，可能生成格式合法但语义变差的结果；应让 schema 尽量宽松、避免过度约束，并评测约束下的任务准确率而不只看格式合法率。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q47"></a>

### Q47. 【进阶】多 LoRA 与多模型服务怎么做？

**答：** 多 LoRA 让基座权重常驻，按请求加载 adapter（低秩 A/B 矩阵），batch 内不同 adapter 用 grouped GEMM 或逐请求切换，S-LoRA 用统一分页管理 adapter 权重与 KV，vLLM 支持 multi-LoRA；多模型用实例池化、按流量路由或 MIG 切分。注意 batch 内异构 adapter 的 kernel 效率与显存开销。

<sub>![追问](assets/badges/follow.svg)</sub> **LoRA 推理时能合并吗？**  
**答：** 单个 adapter 时可以把 B·A 加回基座权重（ $W + BA$ ），推理零额外开销；多个 adapter 共享同一基座时不能合并，需要在 batch 内按请求切换，或用 grouped GEMM 计算 adapter 增量。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q48"></a>

### Q48. 【进阶】推理服务如何做负载均衡与路由？

**答：** 依据队列长度、KV 余量、prefix 命中、会话亲和与副本健康度路由；前缀场景优先路由到持有该前缀 KV 的实例；PD 分离下 prefill 与 decode 分别路由并计入 KV 传输成本；长请求与短请求分级。网关层做限流、鉴权、超时与重试，注意重试的幂等与 KV 浪费。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么简单轮询不好？**  
**答：** 轮询忽略实例的队列长度、KV 余量与前缀命中，会把请求发到已满载或没有缓存前缀的实例，导致 TTFT 抖动与缓存失效；应做负载感知加前缀感知路由，并考虑会话亲和。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q49"></a>

### Q49. 【高频】推理中的显存碎片与 OOM 怎么排查？

**答：** 看 torch.cuda.memory_summary 或 vLLM 的 KV 块使用率与碎片率。常见原因：KV 池太小、prefix 缓存占用、长请求突增、CUDA Graph 桶过多、prefill 临时激活峰值。缓解：调低 max_num_seqs 或 max_num_batched_tokens、限制 max_model_len、开启 chunked prefill、调整 gpu_memory_utilization、清理缓存。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么启动时够、跑一会就 OOM？**  
**答：** KV 随上下文增长持续分配、prefix 缓存不释放、碎片累积，加上长 prefill 或大 batch 的临时激活峰值；当可用块不足且抢占失败时就会 OOM。要限制 max_model_len、及时释放完成请求的块、预留余量并监控块使用率。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q50"></a>

### Q50. 【进阶】如何评估推理引擎性能？有哪些坑？

**答：** 固定硬件、精度、并行配置与版本，明确输入输出长度分布、并发与到达模式，分别测 TTFT、TPOT、吞吐、goodput 及其 P99；区分离线最大吞吐与在线服务；用真实数据集（ShareGPT、随机长度、生产采样）；warmup 并排除首次 CUDA Graph 捕获与编译；注意 prefix 命中、投机解码等开关对结果影响很大。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 benchmark 数字与线上差距大？**  
**答：** 压测的输入输出长度分布、并发模型（闭环还是开环到达）、prefix 命中率、SLO 约束与线上不同；线上还有突发、长尾请求、取消与重试。要用生产采样回放并看 P99 与 goodput，而不是只看离线吞吐。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q51"></a>

### Q51. 【进阶】PD 分离里 KV 怎么从 Prefill 节点传到 Decode 节点？带宽怎么估？

**答：** 主流是 RDMA（InfiniBand/RoCE）直传，借 GPUDirect RDMA 从显存直接写到对端显存，NIXL、Mooncake Transfer Engine 这类库负责后端抽象、多网卡聚合、显存注册与完成通知。带宽估算：每请求 KV 大小 $= 2 \times \text{layers} \times H_{\text{kv}} \times d_{\text{head}} \times \text{input len} \times \text{bytes}$。例：80 层、GQA 8 头 × 128 维、BF16、8K 输入 $\to 2 \times 80 \times 8 \times 128 \times 8192 \times 2 \approx 2.68\ \text{GB}$；200Gb/s 网卡理论 25GB/s、实测约 20GB/s，单请求约 130ms。收益取决于「传输时间 / decode 时间」的比值：输出越长摊得越薄，长输入短输出时占比高，要靠多网卡并发、分层传输（先传首层让 decode 尽快开跑）与计算重叠来掩盖。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么用 NIXL / Mooncake 而不是直接写 RDMA？**  
**答：** 要统一多种后端（IB、RoCE、NVLink、CXL）、做多网卡聚合与显存注册、异步完成与容错，自研成本高且难以适配异构集群。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么 PD 分离常和大 EP 的 MoE 推理一起出现？**  
**答：** MoE 的 prefill 是算力密集（大 GEMM），decode 是访存加 all-to-all 通信密集，两者资源画像完全不同；分离后 prefill 池可以少用 EP、decode 池用大 EP，各自选最优并行与批处理，比混在一张卡上互相迁就效率更高。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q52"></a>

### Q52. 【加分】推理引擎里的 overlap scheduling（计算与调度重叠）是什么？为什么 vLLM V1 和 SGLang 都强调它？

**答：** decode 每一步都要走「调度 → 组 batch → launch kernel → 等 GPU → 处理输出」。GPU 执行可能只有几十微秒，CPU 侧 Python 开销同量级，串行就会让 GPU 空转（CPU-bound）。overlap scheduling 的做法：第 t 步 GPU 还在算时，CPU 就提前用「预期输出」准备第 t+1 步的调度与输入，把 CPU 开销藏进 GPU 时间；SGLang 的 zero-overhead scheduler 与 vLLM V1 的 async scheduling 都是这个思路。配套手段：CUDA Graph 捕获固定 shape 的 decode、把采样与调度下沉到 C++/CUDA、批量维护请求状态。

<sub>![追问](assets/badges/follow.svg)</sub> **overlap 有什么风险？**  
**答：** 预测的输出可能与真实不一致（结构化输出约束、拒绝采样），需要回退或重放；状态管理复杂、出 bug 难查；请求很少时收益变小。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **overlap 和 CUDA Graph 会冲突吗？**  
**答：** 会。CUDA Graph 要求捕获时 shape 与地址固定，而 overlap 下每步 batch 组成都在变（新请求插入、完成请求退出）；实践中用「固定 token 预算的统一 batch 布局」加分桶的多个 Graph（piecewise graph），或者只把 attention、MLP 等子图捕获，调度本身留在 Graph 外。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="s6"></a>

## 六、量化与低精度（Q53–Q62）

<a id="q53"></a>

### Q53. 【必考】量化有哪些路线？PTQ 与 QAT 的区别？

**答：** PTQ（训练后）包括 GPTQ、AWQ、SmoothQuant、FP8 动态量化，成本低、精度略损；QAT（量化感知训练）在训练中模拟量化，精度更好但成本高。按对象分 weight-only（W4A16、W8A16）与 weight 加 activation（W8A8、W4A8、W4A4）；按粒度分 per-tensor、per-channel、per-group。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 W4A16 在 decode 收益最大？**  
**答：** decode 是带宽受限、权重读取占主导，W4A16 把权重从 2 字节压到 0.5 字节，读取量降到 1/4，理论上限吞吐接近 4 倍（实际受 KV 与激活读取限制）；prefill 是算力受限，权重压缩收益小。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q54"></a>

### Q54. 【必考】GPTQ 与 AWQ 的原理区别？

**答：** GPTQ 逐层量化，用 Hessian 近似（OBD）逐列量化权重并把当前列误差补偿到剩余列，最小化层输出重构误差；AWQ 根据激活分布找显著通道（约 1%），用 per-channel 缩放保护显著权重，不需要反向传播，更快且泛化好。

<sub>![追问](assets/badges/follow.svg)</sub> **group size 128 的作用？**  
**答：** 每 128 个权重共享一个 scale，组越小越贴合局部数值范围、量化误差越小，但 scale 存储与反量化开销增加；128 是精度与开销的常见折中，配合 act-order 可进一步降低误差。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q55"></a>

### Q55. 【必考】SmoothQuant 解决什么问题？

**答：** 激活存在 outlier 导致 per-tensor INT8 精度差；SmoothQuant 做数学等价变换，把量化难度从激活迁移到权重： $Y = (X \cdot \mathrm{diag}(s)^{-1})(\mathrm{diag}(s) \cdot W)$，按通道选 s 平衡两侧动态范围，使 W8A8 可行且精度接近 FP16。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么只量化权重不够？**  
**答：** 激活同样有 outlier 且动态范围大，per-tensor INT8 会因少数大值让大部分数值精度损失；只量化权重（W8A16）用不到 INT8 tensor core 的算力，只有 W8A8 才能同时降带宽、提算力，所以需要 SmoothQuant 这类激活平滑方法。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q56"></a>

### Q56. 【必考】FP8 的 E4M3 与 E5M2 怎么选？per-tensor 与 per-block scaling 差别？

**答：** E4M3 精度高、范围小（最大 448），用于前向权重与激活；E5M2 范围大、精度低（最大 57344），用于反向梯度。per-tensor 只有一个 scale，简单但受 outlier 影响；per-block（如激活 1×128、权重 128×128）更贴近局部范围、精度更好，但要求 kernel 在 FP32 累加阶段按块应用 scale（DeepGEMM、DeepSeek-V3 的做法）。

<sub>![追问](assets/badges/follow.svg)</sub> **FP8 训练为什么必须保留 FP32 主权重与高精度归约？**  
**答：** FP8 尾数只有 2–3 位，约 1e-4 相对量级的参数更新在 FP8 下会被完全舍入掉，必须用 FP32 主权重累积更新；all-reduce、LayerNorm、softmax 等归约累加大量数值时低精度会累积误差，需要 FP32 累加后再转换。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q57"></a>

### Q57. 【高频】INT4 与 FP4 量化的难点与缓解手段？

**答：** 4-bit 动态范围极小，激活 outlier 会让 W4A4 精度崩塌；缓解靠 Hadamard 旋转（QuaRot、SpinQuant）、per-group scale、敏感层保留 8-bit 的混合精度、以及 QAT 微调。NVFP4 用 E2M1 加每 16 元素 E4M3 scale 再加 per-tensor FP32 scale；MXFP4 每 32 元素共享 E8M0 幂次 scale；Blackwell 原生支持 FP4。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 FP4 推理必须硬件支持？**  
**答：** FP4 动态范围极小，若硬件没有原生 FP4 tensor core，只能先反量化到 FP16/BF16 再计算，多出反量化 kernel 与访存，带宽与算力都没有收益，反而更慢；Blackwell 才原生支持 FP4 矩阵乘。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q58"></a>

### Q58. 【高频】量化模型为什么有时比 BF16 更慢？

**答：** 硬件没有对应指令时退化为反量化加 FP16 计算，多出 kernel；量化 kernel 未融合导致额外访存；小 batch 下带宽收益不明显；权重排布不匹配导致 GEMM tile 效率低。需确认硬件支持（INT8/FP8/FP4 tensor core）与 kernel 质量（如 marlin 交错布局）。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 W4A16 在 prefill 阶段收益小？**  
**答：** prefill 是大矩阵乘、算力受限，瓶颈在 tensor core 吞吐而不是权重读取；W4A16 还要反量化，可能降低 GEMM 效率，所以 prefill 更适合能用上低精度算力的 W8A8 或 FP8。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q59"></a>

### Q59. 【进阶】量化与投机解码、PD 分离能否叠加？有什么相互影响？

**答：** 可以叠加但要一致：draft 与 target 的 tokenizer 和分布要匹配，draft 过度量化会降低接受率；PD 分离下 prefill 与 decode 若精度不同，KV 格式需统一或在线转换；常见组合是 prefill 高精度、decode 低精度；量化加投机解码在低 batch 下收益叠加最明显。

<sub>![追问](assets/badges/follow.svg)</sub> **量化对 TTFT 与 TPOT 的影响有何不同？**  
**答：** TTFT 主要由 prefill 决定，prefill 计算密集、量化收益有限（FP8 可提算力），改善幅度小；TPOT 由 decode 决定，decode 带宽受限，权重量化与 KV 量化直接减少每步访存，TPOT 改善明显。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q60"></a>

### Q60. 【进阶】蒸馏与量化是什么关系？能否叠加？

**答：** 蒸馏改变模型本身，让小模型学大模型；量化是降低已有模型的数值精度，两者可叠加（先蒸馏再量化）。蒸馏需要训练资源与教师数据，可能损失能力上限；量化是推理侧后处理，可能损失长尾精度。

<sub>![追问](assets/badges/follow.svg)</sub> **LoRA 与量化能一起用吗？**  
**答：** 可以。QLoRA 把基座量化为 4-bit（NF4）并冻结，只训练 LoRA 适配器，大幅降低微调显存；推理时可以把 LoRA 合并回基座再量化，或保持基座量化加 adapter 增量计算。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q61"></a>

### Q61. 【高频】如何做量化模型的精度回归评测？

**答：** 分层评测：困惑度（WikiText）、通用能力（MMLU、GSM8K）、长上下文（RULER、needle）、代码与数学（HumanEval、MATH）、以及业务集；对比 BF16 基线，重点看退化最大的任务；同时记录延迟、吞吐与显存；对 group size、校准集、算法做消融。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么困惑度接近但任务掉点？**  
**答：** 困惑度是平均的下一 token 预测损失，对高频模式敏感；量化误差主要损伤长尾知识与多步推理链，这部分在困惑度里占比小，却在 MMLU、GSM8K、长上下文检索上被放大，所以要分任务评测。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q62"></a>

### Q62. 【加分】量化 kernel 为什么对 group size、打包格式这么敏感？Marlin、CUTLASS、Triton 怎么选？

**答：** INT4/FP4 权重是打包存的（8 个 INT4 打成一个 int32），计算时要在寄存器里解包，反量化指令（lop3、prmt 等）与 scale 读取（每 group 一个 fp16 scale，group 常见 128）决定了能否打满 tensor core。group 越小精度越好，但 scale 读取与反量化开销越大、访存越不连续；打包布局还必须和 kernel 的 ldmatrix 排布对齐，否则只能退化成 SIMT。Marlin 是专为 weights-only 量化写的高性能 kernel，靠异步拷贝、双缓冲把反量化藏进 MMA 间隙，A100/H100 上常比通用路径快数倍；CUTLASS 适合自定义 tile 与 FP8/NVFP4 官方路径；Triton 开发快但常差 10–30%。选型看硬件代际（Hopper 用 wgmma、Blackwell 用 tcgen05）、是否 MoE（要 grouped GEMM）、是否要支持投机解码的树形验证。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么量化模型不一定更快？**  
**答：** 反量化与 scale 读取增加指令与访存：小 batch 省的是带宽所以更快，大 batch 变成 compute-bound 时反而更慢；另外很多 kernel 只对特定 shape 与对齐（K 为 64 的倍数）最优。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **group size 128 是怎么定下来的？**  
**答：** 精度与速度的折中：group 越小，离群值影响越局部、误差越小（group 32 的困惑度通常优于 128），但 scale 数量与反量化开销翻倍、访存还要按 group 对齐；128 恰好匹配常见 tile 与 cache line，成为 INT4/FP8 权重量化的工业默认，激活侧常用 per-token 或 128×128 的 per-block。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="s7"></a>

## 七、MoE、稀疏与长上下文（Q63–Q74）

<a id="q63"></a>

### Q63. 【必考】MoE 的基本结构？总参数量与激活参数量的关系？

**答：** MoE 用多个 FFN 专家加路由器（top-k gating）替代单个 FFN。总参数量等于专家数乘单专家参数，但每个 token 只激活 top-k 个专家，计算量按激活参数算，例如 DeepSeek-V3 总参数 671B、激活 37B、top-8 加共享专家。显存按总参数（或 EP 分摊），FLOPs 按激活参数。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 MoE 训练显存大但计算便宜？**  
**答：** 显存要装全部专家参数（总参数量），EP 切分后每卡仍要存自己那份专家、优化器状态与激活；但每个 token 只激活 top-k 个专家，FLOPs 按激活参数算，所以计算量远小于同总参数的稠密模型。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q64"></a>

### Q64. 【必考】MoE 的负载均衡怎么做？aux loss 与 aux-loss-free 的区别？

**答：** aux loss（Switch Transformer）直接惩罚负载不均，但会干扰收敛、需要调系数；aux-loss-free（DeepSeek-V3）为每个专家维护 bias，只用于 top-k 选择、不改变门控权重，按负载偏差动态更新（过载减小、欠载增大），另保留极小权重的序列级平衡损失。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么会出现专家塌缩？**  
**答：** 路由是正反馈：某专家被选中得多，梯度更新就多、表征更好，于是更容易被选中，最终少数专家承担大部分 token，其余专家几乎不训练。aux loss 或 bias 调节就是用来打破这个正反馈的。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q65"></a>

### Q65. 【高频】MoE 的 all-to-all 通信量怎么算？如何优化？

**答：** 每层 dispatch 加 combine 两次，通信量约 $2 \times \text{top-}k \times s \times b \times h \times \text{bytes}$。以 $s=4096$、 $h=7168$、top-8、BF16 计，单层约 0.94GB。优化：DeepEP 低延迟 kernel、通信计算重叠（DualPipe）、FP8 分发、NVLink 与 RDMA 混合传输、拓扑感知放置（同 rail）、减少 top-k 或专家数。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 decode 时 all-to-all 延迟是瓶颈？**  
**答：** decode 每步每层都要 dispatch 与 combine，通信量小但固定延迟高（每层两次跨机往返），batch 内 token 路由不均还会产生长尾；GPU 计算时间短，通信延迟无法被计算掩盖，直接成为 TPOT 的下限。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q66"></a>

### Q66. 【必考】DeepSeek-V3 的 MLA 是什么？为什么能压缩 KV Cache？

**答：** MLA 把 K、V 联合低秩压缩为 latent $c$（512 维）加 RoPE 键 $k_{\text{pe}}$（64 维）。推理时只缓存 $c$ 与 $k_{\text{pe}}$，通过矩阵吸收把 $W_{\text{UK}}$ 并入 $W_Q$、 $W_{\text{UV}}$ 并入输出投影，无需还原 K/V。KV Cache 从 MHA 的 $2 \cdot n_h \cdot d_h$ 降到每 token 每层 576 个元素：按 128 头 × 128 维算，MHA 为 32768、GQA 8 组为 2048，MLA 约为它们的 $1/57$ 与 $1/3.6$，效果接近 MHA。

<sub>![追问](assets/badges/follow.svg)</sub> **MLA 的代价是什么？**  
**答：** decode 需要先做 latent 上投影或矩阵吸收后的额外矩阵乘，计算比 GQA 复杂；latent 布局不适配标准 paged attention，需要 FlashMLA 这类专门 kernel；TP 时 latent 需复制或按维度切分，工程复杂度更高。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q67"></a>

### Q67. 【高频】DeepSeek-V3 的 FP8 训练是怎么做的？

**答：** 激活按 1×128 tile 量化、权重按 128×128 block 量化，scale 用 FP32；GEMM 用 FP8 tensor core，在 FP32 累加阶段按块应用 scale；LayerNorm、softmax、归约、优化器状态等敏感部分保持高精度；配合 FP32 主权重与动态 scale。收益是训练速度提升、显存与通信下降。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么不能直接用 per-tensor FP8？**  
**答：** 激活与权重都存在 outlier，per-tensor 只有一个 scale 时 outlier 决定了量程，其余数值被压到很少的有效位，精度崩塌；per-block 让每个小块有自己的 scale，outlier 只影响所在块，精度可接近 BF16。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q68"></a>

### Q68. 【高频】DeepEP 是什么？解决什么问题？

**答：** DeepEP 是面向 MoE 的通信库，提供 normal（高吞吐，训练与 prefill）和 low-latency（decode）两套 all-to-all kernel，支持 FP8 分发、NVLink 与 RDMA 混合传输、基于 hook 的计算通信重叠，以及变长 token 的 dispatch/combine。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 MoE 需要专门的 all-to-all 库？**  
**答：** 通用 NCCL all-to-all 假设等长消息，而 MoE 每个专家收到的 token 数不同（变长）、需要按路由做 permute/unpermute、还要支持 FP8 分发与和 GEMM 的重叠；DeepEP 针对这些做了低延迟 kernel 与 hook 式通信计算重叠。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q69"></a>

### Q69. 【高频】稀疏注意力 DSA 与 NSA 是什么？为什么成为热点？

**答：** 长上下文注意力是 $O(s^2)$。DSA（DeepSeek Sparse Attention）用轻量 lightning indexer 为每个 query 选 top-k 相关 token，只对选中 token 做注意力，把成本降到近线性；NSA 是可端到端训练的原生稀疏注意力，用压缩、选择、滑窗三个分支并行。infra 上需要索引器与主注意力的融合 kernel、稀疏 gather 的高效实现与负载均衡。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么稀疏注意力不一定更快？**  
**答：** 稀疏模式不规则，gather 访存不连续、负载不均、GPU 利用率低；还要为对齐做 padding，索引器本身也有开销；小 batch 下并行度不足。只有稀疏比例高、模式可块化、kernel 融合好时才有净收益。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q70"></a>

### Q70. 【进阶】线性注意力、SSM、Mamba 与混合架构对推理 infra 的影响？

**答：** 用固定大小状态替代线性增长的 KV Cache，推理显存与上下文长度无关、decode 每步计算恒定；但状态更新是序列依赖，训练需要 chunked parallel scan 等 kernel。混合架构（少量全注意力层加多数线性层，如 Qwen3-Next 的 Gated DeltaNet、Mamba-2）兼顾召回与成本，infra 需处理异构层 kernel、状态 FP32 精度与并行切分差异。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么混合架构 decode 吞吐高？**  
**答：** 线性注意力与 SSM 层每步只需读写固定大小的状态（与序列长度无关），不需要像全注意力那样读取 $O(s)$ 的 KV，decode 访存大幅下降；少量全注意力层保证召回能力，整体在长上下文下吞吐更高、显存更省。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q71"></a>

### Q71. 【进阶】MoE 推理在 EP 大组（EP64、EP320）下有哪些系统问题？

**答：** 跨机 all-to-all 的延迟与 incast、专家负载不均造成长尾、每卡专家少使 grouped GEMM 的 M 维过小、故障域扩大（任一节点故障影响整个 EP 组）。应对：冗余专家、动态路由偏置、EP 组与 rail 对齐、DeepEP 重叠通信、EP 组快速重建与容错。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 MoE decode 常用 EP 而非 TP？**  
**答：** EP 把专家分摊到多卡，每卡只算、只读自己那部分专家权重，权重读取量随 EP 下降，通信只发生在路由时；TP 则每层都要 all-reduce 全部激活且不减少专家总权重，通信更重。所以 MoE 用 EP，attention 用 DP。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q72"></a>

### Q72. 【高频】长上下文推理的工程优化组合拳是什么？

**答：** 模型侧 GQA/MLA、滑窗加全局混合、稀疏或线性注意力；系统侧 chunked prefill、CP 并行、KV 量化与分层卸载（CPU/SSD）、prefix 缓存、split-KV attention kernel、PD 分离；调度侧长请求单独池或限流、设置 max_model_len 预算。评估看 TTFT/TPOT 随长度的变化与长上下文准确率。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么长上下文请求要单独调度？**  
**答：** 长请求的 prefill 占用大量计算与 KV，decode 每步要读大量 KV，会拖慢同 batch 的短请求、造成 TPOT 抖动；单独池化或限流能隔离尾延迟，并给长请求配更合适的并行与缓存策略。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q73"></a>

### Q73. 【进阶】推理侧的 MoE 负载均衡怎么做？EPLB 与冗余专家是什么？

**答：** 训练有 aux loss 或无辅助损失路由，但推理时不同请求的专家分布高度不均（热门领域 token 全挤到少数专家），导致 EP 组内部分 rank 过载、其它 rank 空转，整步被最慢的卡拖住。EPLB（DeepSeek-V3 提出）的做法：①统计一段时间内各专家负载；②把热点专家复制成多个冗余副本放到不同 rank；③按负载贪心装箱重新分配专家，使每卡负载接近均值；④路由时把同一专家的 token 按副本数均分。再配合分层 all-to-all（节点内 NVLink、节点间 IB）减少跨节点流量。推理框架里对应 expert placement 与重排，重排要搬运专家权重（数百 MB 到 GB 级），应放在低峰期。

<sub>![追问](assets/badges/follow.svg)</sub> **冗余专家会增加显存吗？**  
**答：** 会，每多一个副本就多一份专家权重（FP8 下一个专家可达数 GB），所以只对最热的少数专家做冗余，并受总显存约束。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **EPLB 重排时怎么避免打断在线服务？**  
**答：** 重排只搬专家权重（每个专家几十到几百 MB），可在低峰或请求少时做：先准备目标 buffer，异步拷贝后切换路由表指针（双缓冲），拷贝期间旧副本继续服务；也有框架按层分批迁移，把单次停顿压到毫秒级。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q74"></a>

### Q74. 【加分】MoE 推理的 grouped GEMM、token permute / unpermute 是怎么做的？为什么它决定 MoE 推理性能？

**答：** 一个 MoE 层要算「每个 token × 其路由到的 top-k 专家」，本质是 E 个形状各异的小 GEMM。朴素做法循环 E 次调小 GEMM，launch 开销与 tile 利用率都差；grouped GEMM 把所有专家的 token 拼成一个大矩阵，用「每组起始偏移」的元数据在单个 kernel 里对各段套不同权重（CUTLASS GroupedGEMM、Triton grouped_gemm、DeepGEMM）。配套三步：permute 按专家 id 重排 token 使同专家 token 连续 → grouped GEMM → unpermute 还原顺序并按 top-k 权重加权求和，再叠加 all-to-all 的 dispatch 与 combine。瓶颈常在 permute/unpermute 的随机访存与 all-to-all，而非 GEMM 本身；DeepEP 把 SM 分给 NVLink 与 RDMA 两个 kernel 来 overlap 通信与计算。

<sub>![追问](assets/badges/follow.svg)</sub> **DeepGEMM 为什么要 JIT 编译？**  
**答：** 不同 shape、专家数、block 配置差异极大，JIT 能在运行时按 (M,N,K) 生成最优调度与 tile 划分，并为 Hopper/Blackwell 生成不同指令序列，避免为所有形状手写模板。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么 MoE 推理在小 batch 下效率特别差？**  
**答：** 小 batch 时每个专家只分到几个 token，GEMM 的 M 维太小打不满 tensor core，而每 token 仍要读 top-k 个专家的权重；带宽被浪费，算术强度上不去。所以 MoE 推理更依赖大 batch、专家并行，以及把多请求的 token 合并路由来凑够 M。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="s8"></a>

## 八、通信、网络与集群（Q75–Q85）

<a id="q75"></a>

### Q75. 【必考】All-Reduce、All-Gather、Reduce-Scatter、All-to-All 分别用在哪？

**答：** All-Reduce 用于 DP 梯度同步、TP 每层输出求和；All-Gather 用于 ZeRO-3/FSDP 取参数、序列并行收集序列；Reduce-Scatter 用于 ZeRO/FSDP 梯度归约分片；All-to-All 用于 MoE token 分发与收回、Ulysses 的头与序列重排。

<sub>![追问](assets/badges/follow.svg)</sub> **All-to-All 在 MoE 与 Ulysses 中的通信量有何不同？**  
**答：** MoE 是按路由把不同数量的 token 发往不同专家，通信量约 $2 \times \text{top-}k \times s \times b \times h \times \text{bytes}$，且各卡收发不均衡、易产生 incast；Ulysses 是规整的等量置换，每层通信量约 $2 \cdot s \cdot h \cdot b / \text{cp}$，每卡收发相等，更容易打满带宽。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q76"></a>

### Q76. 【必考】Ring 与 Tree All-Reduce 的差异？NCCL 怎么选？

**答：** Ring 分 reduce-scatter 与 all-gather 两阶段，带宽最优、通信量与卡数无关，但延迟随卡数线性增长，适合大消息；Tree 延迟 $O(\log n)$，带宽利用率略低，适合小消息（如 decode 的 TP all-reduce）。NCCL 按消息大小、拓扑与卡数自动选择，也可用 NCCL_ALGO 与 NCCL_PROTO 覆盖。

<sub>![追问](assets/badges/follow.svg)</sub> **LL、LL128、Simple 协议的区别？**  
**答：** LL 用 4B flag 加 8B data 的紧凑格式，延迟最低但有效带宽低，适合小消息（decode 的 all-reduce）；LL128 以 128B 行为单位内嵌 flag，兼顾带宽与延迟，适合中等消息；Simple 用普通缓冲，适合大消息高带宽。NCCL 会按消息大小自动选。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q77"></a>

### Q77. 【高频】NVLink、NVSwitch、InfiniBand、RoCE 的区别与定位？

**答：** NVLink/NVSwitch 是节点内 GPU 互联，H100 双向 900GB/s，承载 TP 这类高频通信；GB200 NVL72 把域扩到 72 卡、聚合约 130TB/s。IB 是专用 RDMA 网络，400G 单向约 50GB/s，承载 PP、DP、EP 跨机流量；RoCEv2 在以太网上承载 RDMA，需要 PFC/ECN 无损配置与 DCQCN 拥塞控制。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 TP 不能跨机？**  
**答：** TP 每层 2 次 all-reduce 且随层数累积，跨机带宽比 NVLink 低约 9 倍、延迟更高，通信时间会超过计算时间；因此 TP 必须留在 NVLink 域内，跨机扩展靠 PP、DP、EP。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q78"></a>

### Q78. 【高频】RDMA 与 GPUDirect RDMA 是什么？

**答：** RDMA 绕过 CPU 与内核直接读写远端内存，低延迟、低 CPU 占用；GPUDirect RDMA 让网卡直接读写 GPU 显存，省掉 GPU 到主机内存再到网卡的拷贝，是 NCCL 跨机通信的基础能力。

<sub>![追问](assets/badges/follow.svg)</sub> **RoCE 的 PFC 死锁是什么？**  
**答：** PFC 用 pause 帧保证无损，但多交换机形成环形依赖时，pause 会互相传播形成风暴甚至死锁；配合 ECN 标记与 DCQCN 降速可以从源头减少 pause 触发，同时要合理配置 buffer 与 headroom，否则会出现吞吐塌陷。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q79"></a>

### Q79. 【进阶】为什么大规模集群采用 rail-optimized 拓扑？

**答：** 每张 GPU 固定对应一张网卡，同号 GPU 接同一 rail 的 leaf，使同一 TP/EP 组跨机通信不跨 spine、不经过收敛比瓶颈；跨 rail 要多跳一层 spine 并争抢上行，延迟与抖动大，EP all-to-all 随机跨 rail 吞吐可能下降 30% 以上。

<sub>![追问](assets/badges/follow.svg)</sub> **如何验证拓扑放置正确？**  
**答：** NCCL_DEBUG=INFO 看 ring/tree 拓扑与使用的网卡、channel 分布；nccl-tests 测各规模 busbw 是否接近链路峰值；nvidia-smi topo -m 核对 GPU 与网卡亲和性；作业侧检查 rank 映射与 rail 是否对齐。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q80"></a>

### Q80. 【高频】集合通信的 bus bandwidth 怎么算？怎么判断是否打满链路？

**答：** 以 all-reduce 为例， $\text{busbw} = \text{algbw} \times 2(n-1)/n$，与单卡链路峰值（NVLink 450GB/s、IB 50GB/s）对比，接近 80% 以上说明基本打满。远低于峰值时检查拓扑、协议、消息大小以及是否绕行 PCIe 或跨 rail。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么小消息的 algbw 很低？**  
**答：** 小消息的传输时间由固定延迟（协议握手、flag 同步、跳数）主导，带宽项占比很小，所以 algbw 显得很低；此时应看延迟而不是带宽，或者通过 bucket 化合并消息来增大有效消息长度。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q81"></a>

### Q81. 【高频】一次 all-reduce 的通信量是多少？TP=8、hidden=8192、batch×seq=8192、BF16 时每层多少？

**答：** TP 每层 2 次 all-reduce，每次消息量为 $b \cdot s \cdot h \cdot \text{bytes} = 8192 \times 8192 \times 2\ \text{B} = 128\ \text{MiB}$，每层 256MiB，80 层约 20GiB（每个 micro-batch）。NVLink 单向 450GB/s 下理论约 45ms，实际还受协议与延迟效率影响。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 ring all-reduce 通信量与卡数无关？**  
**答：** ring 把 all-reduce 拆成 reduce-scatter 与 all-gather 两阶段，各 n−1 步，每步每卡只收发消息量的 1/n，总通信量约 $2(n-1)/n \times \text{message size}$，近似 2 倍消息量，与卡数无关；代价是步数随卡数增长，延迟线性增加。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q82"></a>

### Q82. 【高频】通信与计算如何重叠？有哪些坑？

**答：** 手段包括 bucket 化梯度同步（DDP）、把 all-reduce 拆成 reduce-scatter 与 all-gather 分块流水、通信流与计算流分离加 event 同步、MoE 的 dispatch/combine 与 GEMM 分块重叠、TP 的 async all-reduce、DualPipe 双向流水。坑：通信 kernel 抢占 SM 与带宽使计算变慢、假重叠（依赖没解开）、buffer 复用冲突、显存峰值上升。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么重叠不一定带来加速？**  
**答：** 计算与通信共享 SM、显存带宽、L2 与网络接口，重叠时通信 kernel 会抢占计算资源使计算变慢；如果通信本来不在关键路径上，或有依赖没解开形成假重叠，收益也很有限。要实测对比重叠前后的总时间。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q83"></a>

### Q83. 【高频】多机训练变慢怎么排查（straggler、网络、存储）？

**答：** 对比各 rank 每步耗时与通信等待（P50 与 P99）、看 DCGM 的 XID、温度、功耗、ECC、IB 链路速率与误码、NCCL_DEBUG=INFO 输出，以及数据加载 IO。常见原因：慢节点、链路降级、跨 rail、数据分片不均、checkpoint 写入阻塞、CPU 绑核问题。

<sub>![追问](assets/badges/follow.svg)</sub> **怎么快速定位慢节点？**  
**答：** 对比各 rank 的每步计算时间与通信等待时间，找出持续偏离的 rank；再用隔离复测（换节点或换卡）、DCGM 指标与 IB 计数器确认是硬件降级还是软件问题；对数据加载慢的 rank 检查 IO 与 CPU 绑核。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q84"></a>

### Q84. 【高频】checkpoint 保存与恢复如何优化？

**答：** 各 rank 并行写本地 NVMe，后台线程再上传对象存储；异步 checkpoint 与训练重叠；用分布式 checkpoint（DCP）保存分片元数据以支持任意并行度恢复；GPUDirect Storage 让存储直接 DMA 到 GPU；恢复时跳过初始化、复用拓扑与编译缓存。

<sub>![追问](assets/badges/follow.svg)</sub> **checkpoint 间隔怎么定？**  
**答：** 按 Young/Daly 近似 $T^* \approx \sqrt{2 \times \text{save time} \times \text{MTTF}}$：保存越慢或故障越频繁，间隔要相应调整，使保存开销与故障重算损失之和最小；实际还要看存储带宽与恢复时间，常见为 30 分钟到数小时。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q85"></a>

### Q85. 【高频】千卡训练的常见故障与容错机制？

**答：** 故障包括 GPU 掉卡与 ECC/XID 错误、IB 链路降级、节点宕机、慢节点、NCCL 超时、存储抖动。机制：心跳与 watchdog、自动重启与断点续训、弹性扩缩容、慢节点检测与隔离、拓扑感知重调度、定期故障演练。有效算力 $= \text{peak} \times \text{utilization} \times (1 - \text{recovery}/\text{interval})$。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 NCCL 超时要设合理值？**  
**答：** 太短会把慢节点或瞬时拥塞误判为故障，触发不必要的重启；太长则真实故障时任务长时间挂起、浪费算力。通常按最大单步耗时的数倍设置，并配合 watchdog 与心跳检测。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="s9"></a>

## 九、Kernel 与 GPU 性能调优（Q86–Q96）

<a id="q86"></a>

### Q86. 【必考】一个 CUDA kernel 的优化流程是什么？

**答：** ① 用 roofline 判断是 memory-bound 还是 compute-bound；② nsys 看时间线与 launch 开销；③ Nsight Compute 看 SOL、occupancy、warp stall、bank conflict、register spill；④ 优化访存合并与向量化（float4）、shared memory 复用与 swizzle、减少分支与同步；⑤ 调整 tile、block、warp 配置与 occupancy；⑥ 必要时上 TMA、async copy、warp specialization、persistent kernel。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 memory-bound kernel 要优先做访存合并？**  
**答：** GPU 以 32 线程的 warp 为单位发起访存，地址连续时可以合并成少量 128B 事务；不合并则一个 warp 产生多次事务，有效带宽成倍下降。memory-bound kernel 的耗时几乎等于 $\text{bytes accessed} / \text{effective bandwidth}$，所以合并直接带来提速。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q87"></a>

### Q87. 【必考】warp divergence、bank conflict、register spill 是什么？怎么解决？

**答：** warp divergence 是同一 warp 内线程走不同分支而串行执行，靠重排数据、predication、避免数据相关分支解决；bank conflict 是 shared memory 32 个 bank 的访问冲突，靠 padding、swizzle、调整 stride 解决；register spill 是寄存器不足落到 local memory（实际走 L1/L2/HBM），靠减小 tile、减少 live 变量、限制 maxrregcount 或降低 occupancy 解决。

<sub>![追问](assets/badges/follow.svg)</sub> **在 Nsight Compute 里看哪些指标？**  
**答：** 看 local memory traffic（spill 量）、registers per thread、shared memory bank conflict 次数、occupancy，以及 warp stall 分布（long scoreboard、MIO throttle、barrier）。这些指标分别对应 spill、bank 冲突与延迟隐藏不足。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q88"></a>

### Q88. 【高频】为什么 GEMM 要用 tensor core？MMA 的 tile 与 warp 怎么组织？

**答：** tensor core 一条指令完成小矩阵乘加（如 m16n8k16），吞吐远高于 CUDA core。GEMM 把输出分块，warp 负责 tile，用 shared memory 多级流水加载 A/B，寄存器累加 C，epilogue 写回。Hopper 上 wgmma 异步执行、操作数来自 SMEM；Blackwell 的 tcgen05 用 TMEM 累加并支持 2-SM MMA。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 tile 不是越大越好？**  
**答：** tile 越大，寄存器与 shared memory 占用越高，occupancy 下降、可能 spill；边缘 tile 的浪费也增加；当 M、N、K 较小时大 tile 还会导致并行度不足。要在复用率、寄存器预算与并行度之间取平衡。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q89"></a>

### Q89. 【必考】FlashAttention 在 kernel 层面的优化点有哪些？

**答：** tiling 把 Q/K/V 分块载入 SMEM，用 online softmax 维护 m、l、O，避免物化 $s \times s$ 矩阵；FA2 优化 warp 分工与循环顺序；FA3 用 warp specialization、TMA、wgmma 与 pingpong 调度实现 GEMM 与 softmax 重叠；decode 用 FlashDecoding 或 split-KV 沿 KV 维切分并行。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 FA 的反向要重计算？**  
**答：** 前向只保存输出 O 与 softmax 统计量 m、l，不保存 $s \times s$ 的 $P$ 矩阵；反向计算 $dS$ 需要 $P$，于是用 Q/K/V 与 $m$、 $l$ 重算 $P$。这样显存从 $O(s^2)$ 降到 $O(s)$，代价是多一次前向量级的计算。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q90"></a>

### Q90. 【高频】算子融合的收益如何估算？举一个 LLM 中的例子。

**答：** 访存受限时，融合的收益约等于减少的访存量除以有效带宽： $t_{\text{save}} \approx (\text{mem before} - \text{mem after}) / \text{bandwidth}$，新耗时 $t_{\text{after}} = t_{\text{before}} - t_{\text{save}}$。例：RMSNorm 加残差加量化融合，原本多次读 x、多次写中间结果，融合后读一次写一次；SwiGLU 融合减少中间激活读写；decode 的 QKV 投影融合减少 kernel launch。

<sub>![追问](assets/badges/follow.svg)</sub> **融合的风险是什么？**  
**答：** 融合后单 kernel 的寄存器与 shared memory 需求上升，occupancy 可能下降；不同算子对 tile 与线程布局的要求不同，强行融合可能降低 tensor core 利用率；还会降低代码复用与可维护性，需要逐个实测收益。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q91"></a>

### Q91. 【高频】CUDA Graph 的原理与限制？

**答：** 把 kernel 序列录制成图，一次提交、重复回放，消除 CPU launch 开销与调度抖动；要求固定地址与 shape、图内无主机同步与动态分配。推理中主要用于 decode（小 kernel 多、batch 固定），动态部分靠分桶或 piecewise graph 处理。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 CUDA Graph 对 decode 的收益比对 prefill 大？**  
**答：** decode 每步是大量小 kernel，CPU launch 开销可能占单步时间的 20%–30%，图回放把多次 launch 降为一次；prefill 的 GEMM kernel 大、计算时间长，launch 占比很低，所以收益小。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q92"></a>

### Q92. 【高频】如何用 nsys 与 Nsight Compute 定位推理慢的原因？

**答：** nsys 看时间线：CPU launch 间隙、GPU 空闲、通信等待、CUDA Graph 是否生效、kernel 时间分布；Nsight Compute 看单 kernel 的 SOL、stall 原因、occupancy 与访存效率。推理常见三类：launch-bound（小 kernel 多，用 CUDA Graph 或融合）、memory-bound（decode，用量化与大 batch）、同步等待（调度与采样，用异步流水）。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 GPU 利用率高但吞吐低？**  
**答：** 可能在算无效工作：padding 到固定桶的浪费、被抢占请求的重复计算、batch 很大但有效 token 少、或者 kernel 效率低（SOL 低）。要看有效吞吐与 SOL，而不是只看利用率数字。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q93"></a>

### Q93. 【高频】推理中 attention kernel 的优化点有哪些？

**答：** prefill 用 FA2/FA3、变长序列打包、paged KV 读取、GQA 共享 KV 减少读取；decode 用 split-KV 提升并行度、FlashDecoding、paged attention 的 block table gather、FP8 KV，以及 MLA 的专用 kernel（FlashMLA）；同时要减少 attention 与前后 GEMM 之间的中间写回。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 decode attention 是 memory-bound？**  
**答：** decode 每步只有 1 个 query token，要对全部 KV 做点积，计算量约 $2 \times s \times d$（每头），但要读取 $2 \times s \times d$ 的 KV，算术强度约 $1\ \text{FLOP/Byte}$，远低于硬件拐点，因此受 KV 读取带宽限制。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q94"></a>

### Q94. 【进阶】persistent kernel 与 warp specialization 是什么？

**答：** persistent kernel 让固定数量的 block 常驻 SM、循环领取任务，减少 launch 与调度开销，并让寄存器与 L2 数据跨任务复用；warp specialization 让不同 warp 组分工做加载、MMA、softmax、epilogue，用 mbarrier 同步，形成生产者-消费者异步流水。Hopper/Blackwell 上的 FA3 与 DeepGEMM 都采用这套模式。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 decode 特别适合 persistent kernel？**  
**答：** decode 的 kernel 很小、任务数少，常规 launch 的调度开销与启动延迟占比高；persistent kernel 让 block 常驻并循环处理，减少 launch、保持流水线不断流，还能让权重与 KV 指针常驻寄存器或 L2。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q95"></a>

### Q95. 【高频】torch.compile 与 Triton 在 LLM 中怎么用？有哪些坑？

**答：** torch.compile 用 Dynamo 抓图、Inductor 生成融合 kernel，减少 Python 与 launch 开销；Triton 用 block 级编程写融合算子（RMSNorm、SwiGLU、RoPE、量化），容易 autotune。坑包括动态 shape 反复重编译（MoE、变长序列）、graph break（数据相关控制流、自定义算子）、编译时间长，以及分布式通信与自定义 kernel 需要注册 custom op。

<sub>![追问](assets/badges/follow.svg)</sub> **什么时候必须手写 CUDA？**  
**答：** 需要 warp specialization、TMA 与 mbarrier 细粒度异步、cluster 与 DSMEM、TMEM 管理、特定 PTX 指令，或极致寄存器控制时，Triton 与 torch.compile 表达不了或效率不够，只能手写 CUDA 或用 CUTLASS。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q96"></a>

### Q96. 【加分】Hopper/Blackwell 的 TMA、wgmma/tcgen05、cluster 是什么？写 kernel 时怎么用？

**答：** Hopper 引入 TMA：一条指令异步把全局内存的多维 tile 搬进 shared memory，自带边界检查与 swizzle，省掉地址计算与寄存器，配 mbarrier 做异步等待；wgmma 是 warpgroup（128 线程）级异步 MMA，直接读 shared memory 的 A/B、结果落寄存器；thread block cluster 允许跨 SM 访问分布式 shared memory 并做 multicast。Blackwell 更进一步：tcgen05 MMA 异步执行、结果写 TMEM 而不是寄存器，支持 2-CTA 协同 MMA 与更大 tile，并原生支持 FP4/FP6。写法变成：TMA 预取 → mbarrier 等待 → wgmma/tcgen05 计算 → epilogue（TMEM/寄存器 → shared → TMA store），再用 warp specialization 让不同 warp 分别负责发 TMA、发 MMA、做 epilogue，形成软件流水。

<sub>![追问](assets/badges/follow.svg)</sub> **不用 TMA 会慢多少？**  
**答：** 朴素 cp.async 加手算地址往往只能到峰值的 60–80%，TMA 主要省指令与寄存器并让编译器更易排流水；小 tile 或非对齐场景收益小。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **cluster 的 multicast 怎么提升带宽利用率？**  
**答：** 同一份权重 tile 要发给 cluster 内多个 CTA 时，TMA multicast 只从 L2/HBM 读一次，再经分布式 shared memory 广播给多个 SM，等于把权重读取带宽放大了 cluster 大小倍；对 decode 这种权重带宽受限的场景收益明显，前提是数据排布与 CTA 分工能对齐。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="s10"></a>

## 十、前沿热点与工程实践（Q97–Q107）

<a id="q97"></a>

### Q97. 【必考】PD 分离是什么？为什么火？有哪些实现？

**答：** 把 prefill 与 decode 拆到不同实例或集群，各自按计算密集与带宽密集优化，通过 RDMA 传输 KV。好处是互不干扰（长 prefill 不再拖累 TPOT）、可独立扩缩容、各自选并行策略与硬件；挑战是 KV 传输（70B 32K 约 10GB，400G 网络约 0.2 秒）与调度配比。代表实现有 Mooncake、NVIDIA Dynamo，以及 vLLM/SGLang 的 disaggregated prefill。

<sub>![追问](assets/badges/follow.svg)</sub> **什么场景不值得做 PD 分离？**  
**答：** 模型小（单卡放得下且算力富余）、请求短（prefill 与 decode 时间接近）、流量平稳、或者 KV 传输量大而链路慢的场景；这时传输与调度复杂度会超过收益，不如单池加 chunked prefill。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q98"></a>

### Q98. 【高频】RLHF 与 GRPO 的 infra 架构是什么？

**答：** 四个阶段：rollout（推理引擎生成，vLLM/SGLang）→ reward 与 advantage（奖励模型或规则 verifier）→ 训练更新（FSDP/Megatron，PPO/GRPO/DPO）→ 权重同步回推理引擎。colocate 让训练与推理分时复用同一批 GPU（vLLM sleep/wake 释放显存）；disaggregated 用独立推理集群。GRPO 对同一 prompt 采样多条做组内比较，rollout batch 大、输出长。

<sub>![追问](assets/badges/follow.svg)</sub> **权重同步怎么做？**  
**答：** 两条路：训练进程用 NCCL broadcast 把更新后的参数直接推到推理引擎（延迟低，要求同机或高速互联，需暂停推理）；或训练侧写 checkpoint 后推理侧热加载（通用但有秒级到分钟级延迟）。colocate 常用前者加 sleep/wake。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q99"></a>

### Q99. 【高频】GRPO 与 PPO 训练中的系统难点？

**答：** 长尾样本（同组回答长度差异大，rollout 被最长样本拖住，需要长度分桶、超时截断、动态 batch）、off-policy 与 staleness（异步流水导致策略偏差，需限制异步步数或用重要性采样修正）、长输出让 KV 显存与 decode 时间成为瓶颈、奖励计算要分布式化并保证可复现。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 GRPO 比 PPO 省资源？**  
**答：** PPO 需要训练一个与策略同规模的 critic 模型来估计 value，显存与计算几乎翻倍；GRPO 用同一 prompt 一组回答的组内相对奖励作为 baseline，不需要 critic，省掉一份模型与对应前向计算。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q100"></a>

### Q100. 【高频】Agentic RL 与工具调用训练对 infra 有什么要求？

**答：** 轨迹长、多轮环境交互、工具调用有外部延迟，rollout 变成异步长任务：需要高并发且隔离的沙箱、部分轨迹的断点续跑、工具返回计入上下文、verifier 分布式执行；训练侧要支持变长轨迹与多轮 loss mask（只对 assistant token 计 loss）；系统侧把生成、执行、反馈流水线化避免 GPU 空转。

<sub>![追问](assets/badges/follow.svg)</sub> **Agent 推理服务的关键优化是什么？**  
**答：** 前缀缓存（系统提示与工具定义复用）、会话亲和路由（同一会话固定实例以保持 KV）、低 TTFT（chunked prefill、投机解码）、流式工具调用与并行工具执行，以及长上下文的 KV 管理。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q101"></a>

### Q101. 【高频】推理时扩展（test-time scaling、长 CoT）对系统提出什么挑战？

**答：** 输出 token 数大幅增加，decode 成为绝对主导：需要极致的 decode 吞吐（大 batch、KV 压缩、投机解码）、长输出的 KV 容量与带宽管理、多分支采样的前缀共享（tree/beam 的 KV 复用）、调度细化到 token 或步级（预算控制、提前终止、分支剪枝）。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么长 CoT 让 KV Cache 压力更大？**  
**答：** KV 长度等于输入加输出，长思维链让输出 token 数大幅增加，KV 显存与每步读取量随之增长；decode 时间与 KV 读取成正比，所以长 CoT 既增加显存也拉长 TPOT，需要压缩与分层缓存。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q102"></a>

### Q102. 【必考】DeepSeek-V3 与 R1 在 infra 上有哪些关键创新？

**答：** MLA 压缩 KV、细粒度 MoE（256 个路由专家加 1 个共享专家，top-8）与 aux-loss-free 负载均衡、FP8 训练与 DeepGEMM、DualPipe 通信计算重叠、DeepEP 低延迟 all-to-all、MTP 多 token 预测，以及 R1 的大规模 RL 训练与推理实践。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么这些创新对社区影响大？**  
**答：** MLA 把 KV 压到 GQA 的约 1/3.6 且质量不降，FP8 训练与 DeepGEMM 开源可复现，DeepEP 与 DualPipe 解决了 MoE 的通信与流水线气泡，整套方案把 MoE 的训练与推理成本大幅拉低，且论文与代码公开，社区可直接复现与二次开发。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q103"></a>

### Q103. 【高频】推理成本如何优化？从哪些维度降本？

**答：** 模型侧蒸馏与量化（FP8/FP4/INT4）、MLA/GQA、稀疏或线性注意力；系统侧大 batch、continuous batching、prefix 缓存、PD 分离、投机解码、KV 量化与卸载、CUDA Graph；资源侧提升利用率、弹性扩缩、混部、冷启动优化。最终看每百万 token 成本与每美元吞吐。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 decode 成本主要由带宽决定？**  
**答：** decode 每 token 要读全部权重与全部 KV，计算量仅约 2N FLOPs，算术强度约 1，远低于硬件拐点，时间由带宽决定；所以降本核心是减少读取字节（量化、KV 压缩）与摊薄读取（大 batch、prefix 复用）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q104"></a>

### Q104. 【高频】2025–2026 年大模型 infra 的热点方向有哪些？

**答：** ① 超大规模 EP 与 scale-up 域扩大（NVL72、EP320）；② 稀疏注意力（DSA、NSA）与线性注意力/SSM 混合架构；③ FP4/NVFP4 与低精度训练；④ PD 分离与以 KV 为中心的内存分层（Mooncake、LMCache）；⑤ 推理时扩展与 Agent/RL infra；⑥ 超节点与光互联、推理专用加速；⑦ 推理引擎编译化与图优化；⑧ 超大规模集群的可观测性、弹性与自动故障恢复。

<sub>![追问](assets/badges/follow.svg)</sub> **这些方向对应哪些开源仓库？**  
**答：** 推理引擎 vLLM、SGLang、TensorRT-LLM、llama.cpp；训练 Megatron-LM、DeepSpeed；注意力与通信 FlashAttention、FlashMLA、DeepEP、DeepGEMM；KV 缓存 LMCache、Mooncake；PD 分离与传输 NIXL、Dynamo 等。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q105"></a>

### Q105. 【高频】如何系统准备 AI Infra 面试？推荐的学习路径与资料？

**答：** 先掌握显存与计算量估算、并行原理，再按「训练主线（数据→forward→backward→通信→optimizer→checkpoint）」与「推理主线（tokenize→调度→prefill→KV→decode→采样）」各过一遍；配合手写 attention 与 GQA、CUDA reduction 与 softmax、PagedAttention 的 block allocator；再读 vLLM、SGLang、Megatron-LM、DeepSpeed、FlashAttention 的源码与论文；最后用真实压测与 profiling（nsys、Nsight Compute、NCCL 日志）做项目。

<sub>![追问](assets/badges/follow.svg)</sub> **面试最常考的 5 个计算题？**  
**答：** KV Cache 显存 $= 2 \times \text{layers} \times H_{\text{kv}} \times d_{\text{head}} \times \text{seq} \times \text{bytes}$、训练显存与卡数（ $16\ \text{B}$/参数加激活）、FLOPs 与 MFU（ $6ND$ ）、all-reduce 通信量 $= 2 \times b \cdot s \cdot h \times \text{bytes}$/层、roofline 拐点 $= \text{peak compute} / \text{bandwidth}$与对应 batch 换算。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q106"></a>

### Q106. 【加分】视频生成 / DiT 模型的训练与推理 infra 有什么特点？和 LLM 的差别在哪？

**答：** DiT（Diffusion Transformer）把图像或视频切成 patch token，一段 5 秒 720p 视频可达十几万 token，序列极长且是全注意力（无因果 mask）：①训练要靠序列并行、激活重计算、FSDP/ZeRO，长序列下 CP/Ulysses 与 Ring Attention 是必需；②推理是多步去噪，每步一次完整 forward，步数 20–50，算力开销远大于同长度 LLM 的单次 decode，优化重点是步数蒸馏（4 步/1 步）、量化、VAE 与 DiT 分离部署、跨步特征复用（DeepCache 等）；③显存里激活与 latent 张量大，需要 tiled VAE 分块解码；④服务侧要调度「同一请求多步迭代」，常把 batch 内不同请求的不同去噪步打包、做异步流水。整体更像计算密集的批处理，而不是 LLM 那种访存密集的 decode。

<sub>![追问](assets/badges/follow.svg)</sub> **视频生成为什么难做 PD 分离？**  
**答：** 每一步都要全序列参与，没有 prefill 与 decode 的天然切分，各步的计算访存比相似，分离收益小、通信代价大。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **DiT 的序列并行和 LLM 的 TP 有什么不同？**  
**答：** DiT 没有 KV Cache，序列并行是切 token（更像 LLM 的 SP/CP），attention 要在序列维做 all-to-all（Ulysses）或 ring 传递；LLM 的 TP 切的是 hidden 维。DiT 推理每步 shape 固定、无变长请求，更容易做静态批处理与 CUDA Graph，这是它比 LLM 服务简单的地方。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q107"></a>

### Q107. 【加分】Agent 沙箱与代码执行环境（Firecracker、gVisor、E2B）在 infra 上怎么设计？为什么 Agentic RL 需要它？

**答：** Agent 要执行模型生成的代码与命令，必须强隔离：Firecracker 这类微虚拟机提供硬件级隔离、启动 150ms 以内、单实例内存开销约 5MB；gVisor 用用户态内核拦 syscall，隔离弱一些但密度高；普通容器共享内核，逃逸风险大。工程要点：①快照与恢复（预热镜像加内存快照，做到毫秒级冷启动）；②资源配额（CPU、内存、磁盘、网络，防 fork 炸弹与挖矿）；③文件系统与网络策略（只读根、出网白名单、代理）；④会话状态持久化（多轮 Agent 复用同一沙箱）；⑤大规模并发下的调度与回收。Agentic RL 里每个 rollout 要跑几十到几百次工具调用，沙箱吞吐直接决定采样吞吐，所以需要沙箱池加快照加本地化部署。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么不直接用 Docker？**  
**答：** 容器共享宿主内核、逃逸面大，镜像拉取与启动也慢，无法满足多租户强隔离与毫秒级冷启动。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **沙箱冷启动怎么做到毫秒级？**  
**答：** 靠快照恢复：把预热好的沙箱（依赖已装、常用库已 import）的内存与设备状态整体快照，恢复时直接映射内存页并重建少量元数据，微虚拟机恢复可到 10ms 级；再叠加沙箱池预热，冷启动就退化成取池操作。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="s11"></a>

## 十一、手撕代码（Q108–Q119）

<a id="q108"></a>

### Q108. 【必考】手写带因果 mask 的 Multi-Head Attention。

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

<a id="q109"></a>

### Q109. 【必考】手写数值稳定的 softmax，并解释为什么要减最大值。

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

<a id="q110"></a>

### Q110. 【高频】手写 GQA（分组 KV 共享）的 attention，KV 头如何映射到 Q 头。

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

<a id="q111"></a>

### Q111. 【高频】手写 RoPE（旋转位置编码）。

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

<a id="q112"></a>

### Q112. 【高频】手写 RMSNorm，并说明它比 LayerNorm 省在哪。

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

<a id="q113"></a>

### Q113. 【高频】手写 top-k 与 top-p（nucleus）采样。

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

<a id="q114"></a>

### Q114. 【进阶】手写 PagedAttention 的 block allocator（含引用计数与 fork）。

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

<a id="q115"></a>

### Q115. 【进阶】手写 LRU 前缀缓存（prefix cache）。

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

<a id="q116"></a>

### Q116. 【高频】手写 CUDA reduction（warp shuffle 版）。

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

<a id="q117"></a>

### Q117. 【高频】手写 CUDA softmax（one warp per row 版）。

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

<a id="q118"></a>

### Q118. 【高频】手写 C++ 无锁 SPSC ring buffer。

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

<a id="q119"></a>

### Q119. 【高频】手写 LoRA 层（含合并到基座权重）。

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

## 十二、系统设计（Q120–Q128）

<a id="q120"></a>

### Q120. 【必考】设计一个支持多租户的在线推理服务。

**答：** <sub>![需求与容量估算](assets/badges/sec-req-cap.svg)</sub> 200 租户、总 300 QPS、平均输入 2K / 输出 300 token；SLO：TTFT P99 不超过 1.5s、TPOT P99 不超过 80ms（约 12.5 token/s）。折算需求：prefill $300 \times 2\text{K} = 600\text{K}$ token/s，decode $300 \times 300 = 90\text{K}$ token/s。按 70B、TP=2、H800 估：prefill 每 token 约 $2N = 140\ \text{GFLOPs}$，单卡有效算力 400 TFLOPS → 约 2850 token/s，600K 需要约 210 卡；decode 受带宽限制，单卡 batch 128 时约 2.5K token/s，90K 需要约 36 卡。合计约 250 卡，prefill 占七成，所以优化重点是缓存命中与分块 prefill。  
<sub>![架构](assets/badges/sec-arch.svg)</sub> 接入网关（鉴权、租户配额、限流、按模型与长度路由）→ 调度层（全局队列、按租户权重公平排队、SLO 感知优先级、长请求 chunked prefill 可被打断）→ 推理池（按 模型×精度 分池；PD 分离时 prefill 池与 decode 池独立扩缩）→ KV 与前缀缓存（按租户命名空间隔离，块级 LRU）→ 存储（权重与 LoRA 放本地 NVMe 或共享存储）→ 观测（TTFT/TPOT/排队时长/显存水位/缓存命中率，按租户打标）。  
<sub>![关键取舍](assets/badges/sec-tradeoff.svg)</sub> ①隔离 vs 利用率：物理分池隔离最好但利用率低，共享实例加令牌桶限流、KV 配额与命名空间隔离利用率高，按租户等级混合。②PD 分离 vs 混部：长输入多时分离能保护 TPOT，代价是 KV 传输与两套池的弹性复杂度。③批大小 vs 延迟：连续 batching 的批上限由 SLO 反推，SLO 宽松的租户进低优先级大 batch 池填谷。④扩缩容粒度：整副本加载权重是分钟级，必须预留缓冲池。

<sub>![追问 1](assets/badges/follow-1.svg)</sub> **多租户怎么防 noisy neighbor？**  
**答：** 三层：准入控制（按租户 token 速率限流、并发上限）、调度隔离（权重公平排队，超配额降级到低优先级池，长请求分块让短请求可插入）、资源隔离（KV 缓存按租户配额与 LRU 隔离、显存水位保护，必要时物理分池）。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么 KV 缓存不能跨租户复用？**  
**答：** 前缀命中等于把别的租户 prompt 的 KV 暴露给当前请求，可被侧信道推断内容，必须按租户或会话做命名空间隔离；只有公共 system prompt 可以放共享命名空间。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q121"></a>

### Q121. 【高频】设计 PD 分离的推理集群。

**答：** <sub>![需求与容量估算](assets/badges/sec-req-cap.svg)</sub> 输入 4K、输出 500、100 QPS：prefill 400K token/s、decode 50K token/s。prefill 卡数 $= 400\text{K} / 2850 \approx 140$ 卡（70B、H800、400 TFLOPS 有效算力）。decode 按带宽算：每 token 的 KV $= 2 \times 80 \times 8 \times 128 \times 2\ \text{B} \approx 0.33\ \text{MB}$，4K 上下文单序列 1.34GB；每卡 3.35TB/s 带宽下约 2500 token/s → 50K 需要 20 卡。卡数比约 7:1，且随输入输出比动态变化。  
<sub>![架构](assets/badges/sec-arch.svg)</sub> Router（按长度、缓存命中分派）→ Prefill 池（大 TP、chunked prefill、追求算力利用率）→ KV 传输层（NIXL / Mooncake，RDMA 多网卡聚合，逐层或逐块发送，先发首层让 decode 尽早开跑）→ Decode 池（大 batch、小 TP、多 DP 副本、CUDA Graph）→ KV 存储（前缀缓存，可选 CPU/NVMe 分层）→ 观测（TTFT 拆成排队 + prefill + 传输三段，TPOT 单列）。  
<sub>![关键取舍](assets/badges/sec-tradeoff.svg)</sub> ①分离收益：prefill 吃算力、decode 吃带宽，最优并行与批处理完全不同，分离后互不干扰；代价是 KV 传输与两套池的弹性调度。②传输 vs 重算：2.68GB（8K 输入）以 20GB/s 要 130ms，输入越长传输越贵，需要多网卡并发与分层传输掩盖。③池配比：按 1:2 到 1:4 动态调，负载突变时靠预留与 spillover 兜底。④前缀缓存放 prefill 侧收益最大（省的是 prefill），decode 侧只省不了多少。

<sub>![追问 1](assets/badges/follow-1.svg)</sub> **PD 分离什么时候反而更差？**  
**答：** 输入短、QPS 低时 KV 传输与调度开销占比高，且两池容易负载不均（prefill 空闲而 decode 排队），利用率低于混部；小模型 KV 小、算力需求低，分离收益也不明显。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **decode 池为什么倾向大 batch 加小 TP？**  
**答：** decode 是访存受限，吞吐正比于 batch、反比于 KV 读取量，增大 batch 摊薄权重读取；TP 增大能降单步延迟但每层多 2 次 all-reduce，跨机 TP 更差，所以用 TP=2/4 加多 DP 副本再加 CUDA Graph。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q122"></a>

### Q122. 【高频】设计前缀缓存感知的路由与调度。

**答：** <sub>![需求与收益估算](assets/badges/sec-req-benefit.svg)</sub> 目标是在不造成热点实例的前提下最大化前缀缓存命中率，省掉重复 prefill。收益估算：70B TP2 的 prefill 约 2850 token/s（单实例约 5700 token/s），8K 系统提示词命中一次省约 1.4s TTFT；命中率从 20% 提到 70%，TTFT P50 可降一半以上。  
<sub>![架构](assets/badges/sec-arch.svg)</sub> ①块级索引：按 64 token 一块做链式哈希（父块哈希加本块 token），全局路由表记录「块哈希 → 实例列表」，本地缓存用 LRU 加引用计数；②路由打分：请求进来先算前缀块哈希序列，查表得候选实例，按 $\text{score} = \alpha \times \text{hit blocks} - \beta \times \text{queue length} - \gamma \times \text{memory level}$ 选实例，全部不命中时回退到最少连接；③亲和维持：会话粘性，同一会话固定实例；④扩缩容联动：热门前缀多副本预热（cache warming），缩容先 drain；⑤失效：权重版本号进哈希 key，旧条目惰性过期。  
<sub>![关键取舍](assets/badges/sec-tradeoff.svg)</sub> ①命中率 vs 均衡：纯亲和会让共享同一 system prompt 的流量全打到少数实例造成雪崩，所以热门前缀要多副本预热并按命中收益与排队成本加权。②索引规模：百万级块哈希的全局表内存与更新延迟高，可退化为本地 LRU 加全局布隆过滤器近似。③一致性 vs 时效：路由表异步更新会漏命中，强一致代价高。

<sub>![追问 1](assets/badges/follow-1.svg)</sub> **为什么用链式哈希而不是整段哈希？**  
**答：** 前缀是逐块增长的，链式哈希让「前 k 块」的哈希只依赖前缀本身，可任意长度截断匹配，也天然支持树状分支（多轮对话共享历史），整段哈希做不到增量匹配。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **多副本部署下怎么保证路由不抖动？**  
**答：** 用带权重的稳定映射（同一前缀加同一租户哈希到固定副本组）加滑动窗口负载统计；抖动会让缓存反复失效，比不做亲和更糟。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q123"></a>

### Q123. 【进阶】设计模型版本的灰度发布与回滚。

**答：** <sub>![需求与指标](assets/badges/sec-req-metric.svg)</sub> 升级对象包括权重、tokenizer、推理框架、量化格式；要求按租户或流量比例灰度，指标不达标自动回滚，RTO 小于 5 分钟且不丢请求。关键约束：tokenizer 或权重变化会让前缀缓存与 KV 全部失效，必须版本化隔离。  
<sub>![架构](assets/badges/sec-arch.svg)</sub> ①版本对象：权重 + tokenizer + 引擎配置（并行度、量化、CUDA Graph）+ 前缀缓存命名空间 + 灰度规则，整体打版本号；②流量调度：网关按租户白名单、百分比、请求特征分流；影子流量复制请求到新版本只记录不返回；③发布流程：1% → 5% → 20% → 100%，每步同时看业务指标（评测集、采纳率）、系统指标（TTFT/TPOT P99、错误率、OOM、显存）、成本；④自动回滚：错误率或 TPOT P99 劣化超过阈值、评测分下降即自动切回；⑤状态处理：蓝绿部署，旧版本保留到观察期结束，在途请求 drain；⑥观测：所有指标与日志按版本打标。  
<sub>![关键取舍](assets/badges/sec-tradeoff.svg)</sub> ①蓝绿（两倍资源、回滚秒级）vs 滚动（省资源、回滚慢且新旧混跑）；②影子流量能验证性能与稳定性，但验证不了生成质量，需要离线评测加人工抽检；③量化或精度变更必须带精度回归；④缓存命名空间按版本隔离，切换时要预热新版本的热门前缀。

<sub>![追问 1](assets/badges/follow-1.svg)</sub> **回滚为什么不能只切流量？**  
**答：** 新旧版本可能共享前缀缓存、KV offload 与 LoRA 存储，tokenizer 或权重变了而缓存没变会返回错乱结果；回滚必须同时切权重、tokenizer 与缓存命名空间，并隔离旧缓存。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **怎么验证新版本质量而不影响线上？**  
**答：** 三层递进：离线评测集（回归加对抗样本）→ 影子流量离线打分（reward model 或 LLM judge）→ 小流量 A/B 看业务指标（采纳率、会话时长、投诉率）。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q124"></a>

### Q124. 【高频】设计 RLHF 与 GRPO 训练系统。

**答：** <sub>![需求与容量估算](assets/badges/sec-req-cap.svg)</sub> 以 7B 策略、GRPO 为例：每步 512 prompt × 8 条采样 × 平均 2K token = 8.2M token 生成。7B 在单卡上 rollout 约 3–5K token/s，8.2M / 4K ≈ 2050 卡·秒，8 卡要跑约 256s；训练侧 8 卡 FSDP， $6ND = 6 \times 7 \times 10^9 \times 8.2 \times 10^6 \approx 3.4 \times 10^{17}\ \text{FLOPs}$，按 8×400 TFLOPS 有效算约 107s。rollout 占七成以上，是主要瓶颈。  
<sub>![架构](assets/badges/sec-arch.svg)</sub> Prompt 队列 → Rollout 引擎（vLLM/SGLang，n 采样，返回 token id、logprob、reward 特征）→ 奖励与验证（规则 verifier、reward model、代码沙箱执行）→ 训练引擎（FSDP/Megatron，算 ratio、clip、KL、熵后更新）→ 权重同步（训练完把权重 reshard 并广播到推理引擎，同时让旧 KV 失效）→ 监控（reward、KL、clip ratio、长度分布、熵、通过率）。  
<sub>![关键取舍](assets/badges/sec-tradeoff.svg)</sub> ①colocate（训练与推理共用 GPU，省卡但每步要切权重与卸载显存，切换 10–60s）vs 分离部署（吞吐高但卡多）；②同步 on-policy（等全部采样完再更新，稳定）vs 异步 off-policy（流水化但策略滞后，需重要性采样或 clip 修正）；③采样温度与长度控制影响稳定性；④长尾：单条超长生成拖慢整批，需要 max_len 截断、长度分桶与动态 batching。

<sub>![追问 1](assets/badges/follow-1.svg)</sub> **权重同步为什么是瓶颈？**  
**答：** 训练侧权重是 FSDP 或 Megatron 分片（如 8 卡各 1/8），推理引擎要按 TP 布局加载，需 all-gather、重切分、序列化传输；7B BF16 约 14GB，跨节点 200Gb/s 约 1s，再加重新加载与 CUDA Graph 重捕获，每步 10–30s。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **GRPO 为什么常取 n=8 以上？**  
**答：** 优势是组内归一化 $(r - \text{mean}) / \text{std}$，n 太小方差大、梯度噪声大；n 大则均值方差估计稳，但显存与采样时间线性增长，实践 8–16。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q125"></a>

### Q125. 【高频】设计千卡训练任务的容错与断点续训。

**答：** <sub>![需求与目标](assets/badges/sec-req-goal.svg)</sub> 1024 卡训 70B，每步约 10s，千卡规模按每天 1–3 次故障估；目标：单次恢复小于 10 分钟，有效训练时间占比大于 95%。70B 的优化器状态加权重约 1.1TB，是 checkpoint 成本的主要来源。  
<sub>![架构](assets/badges/sec-arch.svg)</sub> ①健康检查：DCGM 周期诊断、NCCL watchdog、每 rank 每步上报 step 与时间戳的心跳；②故障检测与定位：超时后收集各 rank 最后完成的 step、日志、Xid、dmesg，判定是掉卡、网络、存储还是代码 hang，坏节点进隔离池；③checkpoint：异步分层（GPU→pinned CPU 内存→共享存储如 3FS/NFS），每 200 步约 33 分钟一次，各 rank 并行写自己的 shard，保存优化器、调度器、RNG 与数据状态；④恢复：从最近 checkpoint 拉起，按新拓扑重排 rank（弹性训练允许卡数变化），重建并行组与数据分片；⑤容错：热备节点替换、同节点进程重启、任务级重调度；⑥一致性：按「全局 step 加样本 id」确定性采样，避免重复或漏样本。  
<sub>![关键取舍](assets/badges/sec-tradeoff.svg)</sub> ①checkpoint 频率 vs 开销：1.1TB 写 10GB/s 要近 2 分钟，异步 checkpoint 可把开销压到 5% 左右，但要额外 CPU 内存。②热备（分钟级恢复、常驻成本）vs 重调度（省钱、慢）。③弹性 vs 确定性：卡数变化要重新缩放 batch 与学习率，收敛需要验证。

<sub>![追问 1](assets/badges/follow-1.svg)</sub> **为什么 checkpoint 要分片并行写？**  
**答：** 单机写 1.1TB 受 NFS 单流带宽限制要十几分钟；每 rank 写自己的 shard 并行可达数十 GB/s，且与 FSDP/ZeRO 分片天然对齐，恢复时也并行读。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **异步 checkpoint 有什么坑？**  
**答：** 先把 GPU 张量拷到 pinned CPU 内存再后台落盘，期间显存与内存要留双份；若落盘中途再故障会拿到半写的文件，需要写临时目录、原子 rename 加校验和。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q126"></a>

### Q126. 【高频】设计一个 Agent 推理服务。

**答：** <sub>![需求与容量估算](assets/badges/sec-req-cap.svg)</sub> 多轮会话平均 8 轮、每轮平均 3 次工具调用、上下文 8K–32K，前缀高度重复（system prompt、工具 schema、历史），要求首 token 小于 1s、轮间间隔小于 3s。估算：工具调用等待通常 1–5s，若期间占着 batch 槽位，有效 GPU 利用率会掉一半，所以必须支持挂起。  
<sub>![架构](assets/badges/sec-arch.svg)</sub> ①会话层：会话状态存储（消息历史、工具结果）加会话亲和路由（同会话固定实例以复用 KV）；②推理池：continuous batching + prefix caching + chunked prefill，模型输出 JSON 或函数名 → 解析 → 调工具 → 结果拼回上下文进下一轮；③工具执行层：沙箱（代码执行）、HTTP 工具、RAG 检索，带超时、重试与并发限制；④上下文管理：历史摘要、滑窗、KV 驱逐、工具结果截断；⑤缓存：system 与工具 schema 全局共享，历史按会话链式哈希，KV 可 offload 到 CPU；⑥观测：轮次延迟分解、工具错误率、token 消耗。  
<sub>![关键取舍](assets/badges/sec-tradeoff.svg)</sub> ①会话亲和 vs 负载均衡：亲和提高命中但会形成热点，需要会话迁移（KV 重算或 offload 搬迁）。②工具等待阻塞：不挂起就浪费算力与显存，挂起要管理 KV 换出与重新入队。③长上下文 vs 成本：每轮重放全历史，必须靠前缀缓存加增量 KV。④结构化输出约束保证可解析但拖慢 decode。

<sub>![追问 1](assets/badges/follow-1.svg)</sub> **工具调用期间 GPU 在干什么？**  
**答：** 不做挂起时该请求仍占 batch 槽位与 KV 显存却不产生 token；正确做法是移出运行队列、KV 标记换出或保留，工具返回后重新入队，prefill 只需增量 token。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么 Agent 场景前缀缓存收益特别大？**  
**答：** system prompt、工具定义、few-shot 示例每次请求都相同且常占 2K–8K token，命中即跳过 prefill；多轮历史逐轮追加，天然适合链式哈希的块级复用。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q127"></a>

### Q127. 【加分】设计一个支持 100 万 token 上下文的推理服务。

**答：** <sub>![容量估算](assets/badges/sec-cap.svg)</sub> 1M token 的 KV（80 层、GQA 8 头×128 维、BF16） $= 2 \times 80 \times 8 \times 128 \times 10^6 \times 2\ \text{B} \approx 327\ \text{GB}$，单机 8×80GB 都放不下，必须 CP 切分（8 卡各约 41GB）或稀疏化 / FP8 量化减半。算力上：线性投影约 $2 \times L \times d_{\text{model}}^2 \times \text{layers}$ 量级，而全注意力是 $2 \times L^2 \times d_{\text{model}} \times \text{layers}$，1M 时约 1.3e18 FLOPs，是线性投影的几十倍，所以 attention 才是瓶颈。  
<sub>![架构](assets/badges/sec-arch.svg)</sub> ①接入层：长度校验、租户配额，路由到长上下文专用池与普通请求隔离；②引擎层：CP（Ulysses/Ring）把单请求摊到 8 卡，chunked prefill 把 1M 切成 8K–32K 的块分批 prefill 并流式返回首 token；③KV 管理：分层缓存 HBM→CPU→NVMe，块级 LRU 加前缀哈希复用，稀疏或滑窗加 sink 控制增长；④调度：长请求独立队列加配额，防饿死短请求；⑤观测：TTFT 按首 chunk 计、TPOT 随长度劣化曲线、显存与换出带宽。  
<sub>![关键取舍](assets/badges/sec-tradeoff.svg)</sub> ①全注意力质量最好但 1M 下不可承受，稀疏（块稀疏、滑窗加 sink）省一个量级但要求训练侧对齐；②CP 让单请求吃满 8 卡但 batch 变小、吞吐下降，只适合少量超长请求；③1M 的 prefill 算力是 8K 的 125 倍，必须靠前缀缓存命中摊薄，必要时提供离线批处理档位。

<sub>![追问 1](assets/badges/follow-1.svg)</sub> **为什么说 1M 上下文 attention 是瓶颈？**  
**答：** attention 计算量随 $L^2$ 增长，decode 每步还要读 327GB KV，远超单卡 3.35TB/s 的带宽，必须靠 CP 切分加稀疏或分层，否则单步就要百毫秒级。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **1M 上下文怎么评测？**  
**答：** 大海捞针测召回随位置与长度的曲线、多跳推理与长文档摘要、lost in the middle 测中段衰减，再加 TTFT/TPOT 与每百万 token 成本。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q128"></a>

### Q128. 【进阶】设计一个跨集群的推理容量调度与弹性伸缩系统。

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

## 十三、排查 Case（Q129–Q139）

<a id="q129"></a>

### Q129. 【必考】训练吞吐突然掉了 30%，怎么排查？

**答：** 分层排查。① 先看曲线变化的时间点，是否与某次配置改动、重启、扩缩容或数据切换对齐——先排除外部变更最快。② 系统层：GPU 时钟、功耗、温度是否降频，DCGM 有无 XID、ECC 错误。③ 通信层：NCCL 带宽是否下降、是否跨 rail、各 rank 步耗时的 P50 与 P99 是否分化出慢节点。④ 数据层：dataloader 等待时间、IO 是否变慢、样本长度分布是否变长。⑤ 框架层：是否触发重编译、是否有同步 checkpoint、显存碎片是否导致重计算策略变化。⑥ 任务层：loss spike 后是否在跳过数据、梯度裁剪是否频繁触发。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么第一步要看「变化时间点」？**  
**答：** 性能突变几乎总能对应某个事件（发布、重启、换节点、换数据），对齐时间点能立刻把范围从「所有可能」缩到「最近改了什么」，比逐层 profiling 快得多。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q130"></a>

### Q130. 【必考】线上 TTFT 抖动、P99 飙升怎么查？

**答：** 先把 TTFT 拆成排队、tokenize、prefill、调度等待四段，看是哪一段涨。排队涨说明流量突增或实例不足；prefill 变长说明输入变长、prefix 命中率下降、或长请求挤占了 chunked prefill 的预算；调度等待涨看是否频繁抢占、KV 池接近满。再看 CPU 侧 tokenize 与调度是否成瓶颈、是否有重试风暴。最后用 trace 按请求还原时间线，定位到具体实例或具体请求类型。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 P99 涨而均值不涨？**  
**答：** 均值被大量正常请求稀释，P99 反映的是少量长请求或某个异常实例，尾延迟往往先暴露问题。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q131"></a>

### Q131. 【必考】推理服务 OOM 怎么定位？

**答：** 先分启动阶段还是运行阶段。启动 OOM：gpu_memory_utilization 过高、TP 不足、CUDA Graph 桶太多、权重加 KV 池超出显存。运行 OOM：KV 池耗尽且抢占失败、prefix 缓存不释放、max_model_len 设得过大、长请求突增、prefill 临时激活峰值。查 memory_summary、KV 块使用率与碎片率、请求长度分布。缓解：降 max_num_seqs 与 max_num_batched_tokens、限制 max_model_len、开 chunked prefill、调低 gpu_memory_utilization 留余量。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么总显存还有空却 OOM？**  
**答：** 碎片导致没有满足大小的连续块，或预留的 KV 池已按比例划走，实际可用不足；需要看块级使用率而不是只看 nvidia-smi 的总量。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q132"></a>

### Q132. 【必考】NCCL hang 或超时怎么查？

**答：** ① 看各 rank 日志最后一行，确认是卡在计算、数据加载还是集合通信。② 用 NCCL_DEBUG=INFO 看卡在哪个集合通信与哪个 channel。③ 查链路：IB 速率与误码计数、是否跨 rail、网卡是否掉线。④ 查 GPU：ECC、XID、掉卡。⑤ 查重叠逻辑：通信与计算重叠引入的 event 顺序、stream 依赖死锁。⑥ 看超时设置是否过短。定位后隔离复测，不要直接盲目重启掩盖根因。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么超时后重启往往又好了？**  
**答：** 多数是瞬时链路抖动或慢节点导致的假超时；但要查 IB 误码与 PFC 计数，确认不是硬件在劣化，否则会反复发生。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q133"></a>

### Q133. 【必考】loss spike 或 NaN 的排查流程？

**答：** ① 定性：固定同一份数据子集重跑，仍复现是数值或系统问题，换数据消失是数据问题；再换 seed、换分片对照。② 看 grad norm、逐层梯度、attention logits 范围。③ 看数值路径：loss scale 是否频繁回退、FP8 scale 是否异常、是否有溢出。④ 看数据：脏样本、超长序列、重复样本。⑤ 看系统：checkpoint 恢复后 optimizer state 与 step 是否一致、某 rank 数据是否错位、扩缩容后 batch 是否变化。⑥ 缓解：grad clip、z-loss、QK-norm、跳过坏数据、回滚到 spike 前。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么回滚后又能继续训？**  
**答：** 多由单个坏 batch 或一次溢出触发的发散，回滚并跳过该数据后训练可恢复；若反复出现，说明是数值方案或数据管线有系统性问题。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q134"></a>

### Q134. 【高频】量化上线后精度掉点怎么定位？

**答：** ① 确认范围：是所有任务都掉，还是长上下文、代码、数学、多语言特定任务掉。② 对比评测：困惑度、通用能力、业务集、长上下文检索，注意采样参数与 prompt 模板要和基线一致。③ 定位敏感模块：逐层或逐模块做量化消融，看哪些层保留高精度可以恢复。④ 查 kernel：是否走了回退路径、scale 计算是否正确、group size 是否合理。⑤ 方案：混合精度、换算法（AWQ/GPTQ/FP8）、QAT 微调。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么长上下文最先掉？**  
**答：** KV 量化误差会在长序列上累积，且注意力 logits 的误差经 softmax 放大，检索类任务对 key 的区分度最敏感。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q135"></a>

### Q135. 【高频】扩容后吞吐不升反降怎么查？

**答：** ① 是否扩了通信密集维度（TP 跨机、EP 跨 rail），导致通信占比上升。② 每卡 batch 是否变小导致 kernel 效率下降。③ 数据分片是否均衡、是否新增了跨机 all-to-all。④ 路由是否把请求打散导致 prefix 命中率下降。⑤ 网络是否收敛（新节点跨 rail 或跨 spine）。⑥ 对比扩缩前后的通信等待时间与 GPU 利用率。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 DP 扩容一般安全，TP 扩容危险？**  
**答：** DP 只在最外层做梯度同步，通信可被反向计算重叠；TP 每层都有 2 次 all-reduce，跨机后延迟与带宽都会直接暴露在关键路径上。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q136"></a>

### Q136. 【高频】GPU 利用率低但请求在排队，怎么查？

**答：** 先区分「没活干」还是「干活效率低」。① CPU 侧：tokenize、调度循环、采样、Python 开销是否成为瓶颈，nsys 里 GPU 是否出现规律性空隙。② batch 是否太小（并发不足或 max_num_seqs 限制）。③ 是否频繁抢占与换出。④ kernel 效率：SOL 是否低、是否走回退路径、padding 浪费是否严重。⑤ 是否有每步的同步点（.item()、打印日志、NCCL 同步）。⑥ 用时间线定位空隙来源。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么加了几行日志吞吐就下降？**  
**答：** 日志打印或 .item() 会强制 CPU 与 GPU 同步，破坏异步流水，让 GPU 在等待 CPU 时空转。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q137"></a>

### Q137. 【高频】投机解码上线后反而变慢怎么查？

**答：** ① 统计接受率 α（按任务、按输出长度分桶），α 低说明 draft 白猜。② 看 batch：大 batch 下 target 已进入 compute-bound，验证不省时间。③ 看 draft 成本：draft 模型大小、是否引入额外调度与 kernel launch。④ 看实现：是否破坏 CUDA Graph、是否与 PD 分离或 chunked prefill 冲突。⑤ 看输出长度分布：短输出投机收益本来就小。⑥ 处理：调小 k、换 EAGLE/Medusa、只在低 batch 或长输出场景开启。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么高温采样会降低接受率？**  
**答：** 温度高时分布更平坦，draft 与 target 的 top token 更容易不一致，匹配前缀变短，接受率下降。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q138"></a>

### Q138. 【高频】GPU 掉卡、Xid 报错、ECC 错误怎么排查与止损？

**答：** 现象是训练 hang 或 NCCL 超时、nvidia-smi 少卡、dmesg 出现 Xid。步骤：①看 Xid 号，13/31 多为非法访问或应用 bug，48/63/64/74/79/94/95 多为硬件、ECC 或 NVLink 问题；②查 nvidia-smi -q 的 ECC 计数、Retired Pages、温度与功耗；③用 nvidia-smi nvlink -s 看链路状态与拓扑；④dmesg 里过滤 nvrm 看驱动日志；⑤确认是否单卡故障：从任务里摘掉该卡（CUDA_VISIBLE_DEVICES 排除或换节点）复现验证；⑥止损：隔离节点并报修，从最近 checkpoint 恢复，记录故障卡序列号与 Xid 给厂商。预防靠 DCGM 定期健康检查、ECC 行重映射监控、拓扑感知调度，以及让 checkpoint 间隔与恢复时间匹配。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么掉卡后 NCCL 表现为 hang 而不是报错？**  
**答：** 集合通信是同步的，一张卡挂掉后其它 rank 在 all-reduce 里永远等不到数据，要到超时（如 600s）才报 watchdog timeout，所以遇到 NCCL 超时先怀疑硬件与网络。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **怎么判断是硬件问题还是软件问题？**  
**答：** 同节点重跑同一任务：换节点不复现、原节点复现就是硬件；任意节点都复现就是软件（kernel 越界、驱动版本、NCCL 配置）。再结合 Xid 号、ECC 计数、DCGM 诊断与 nvidia-smi 的 retired pages 交叉验证；拿不准先隔离节点，别让坏卡继续污染训练。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q139"></a>

### Q139. 【高频】训练 loss 正常但评测指标明显掉点，怎么排查是不是数据或流程问题？

**答：** 按数据、流程、评估三层查。①数据：训练集与评测集泄漏或分布偏移（去重、n-gram 重叠检查）、标签或模板格式错（SFT loss mask 错位、chat template 不一致、EOS 位置错）、多轮数据 role 顺序错；②流程：checkpoint 保存加载错位、学习率调度或 warmup 配错、eval 时误开 dropout、tokenizer 版本不一致、max_len 截断把答案截掉；③评估：评测 prompt 模板与训练不一致、解码参数（temperature、top_p、max_tokens）、few-shot 示例、指标实现 bug。定位手段：先拿训练集子集做 eval（应接近满分，否则是流程或标签问题），再对比不同 checkpoint 的曲线，逐项二分（换 tokenizer、换模板、关 dropout）。

<sub>![追问](assets/badges/follow.svg)</sub> **怎么快速区分欠拟合与数据 bug？**  
**答：** 在训练集小样本上 eval：训练集都答不对是流程或标签 bug；训练集对而测试集差，才是过拟合或分布问题。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **怎么确认不是学习率或数据顺序的问题？**  
**答：** 看 loss 与梯度范数：学习率过大表现为 loss 震荡或突增不降、grad norm 尖峰；数据问题表现为 loss 正常但按领域分桶评测时特定领域掉点；流程问题（模板、mask）则连训练集 eval 都差。三者可以交叉定位。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="s14"></a>

## 十四、数据与训练工程（Q140–Q150）

<a id="q140"></a>

### Q140. 【高频】sequence packing 怎么做？attention mask 与 position id 怎么处理？

**答：** 把多条短样本拼进一条定长序列（如 4K 或 8K），消除 padding。mask 用「文档 id 相同且满足因果」的块对角掩码：同文档内下三角可见，跨文档全屏蔽；position id 在每条样本内从 0 重新计数，否则 RoPE 位置错位。loss 仍按各样本自己的 token 计。

<sub>![追问](assets/badges/follow.svg)</sub> **packing 会不会影响效果？**  
**答：** 只要 mask 与 position 处理正确，效果基本无损且 token 利用率大幅提升；错误实现（跨文档可见或位置不重置）会明显掉点。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q141"></a>

### Q141. 【高频】DataLoader 成为瓶颈怎么定位与优化？

**答：** 现象是 GPU 利用率周期性掉、每步在等数据。定位时把读取、解码、tokenize、collate、H2D 拷贝分别计时，看是 IO 慢还是 CPU 慢。优化：多 worker 加 prefetch、pin_memory 加 non_blocking 拷贝、离线预 tokenize 后落盘（parquet、npy、memory-mapped）、按长度分桶减少 padding、用本地 NVMe 替代 NFS、减少 Python 对象与逐条转换。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 worker 不是越多越好？**  
**答：** CPU 核数与内存带宽有限，worker 过多会互相争抢、上下文切换变多，反而让单步延迟抖动；通常按 CPU 核数的一半到一倍调，并实测。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q142"></a>

### Q142. 【高频】SFT 的 loss mask 与多轮对话数据怎么组织？

**答：** 把多轮对话按 chat template 拼成一条序列，角色标记分隔；只对 assistant 回复的 token 计 loss，user、system 与 padding 位置置为 -100；训练时错位一位（logits[t] 预测 token[t+1]）；多轮可以每轮都计 loss，也可以只对最后一轮计，取决于训练目标；训练与推理必须用同一个 template。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么 template 不一致会掉点？**  
**答：** 训练与推理的 token 序列分布不匹配，模型见到的是没学过的格式，生成质量与指令遵循都会下降。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q143"></a>

### Q143. 【高频】变长序列如何分桶与动态 batch？

**答：** 按长度排序或分桶（按 2 的幂、分位数），同桶内组批减少 padding；更彻底的是按 token 总数组批（每批最多 N 个 token），使每步计算量与显存可预测；再叠加 packing 进一步消除 padding；训练与评测都要检查长度分布不被扭曲。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么按样本数固定 batch 不好？**  
**答：** 长度差异大时每步 token 数波动很大，显存峰值不可控、耗时抖动，长样本批次容易 OOM 而短样本批次算力吃不满。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q144"></a>

### Q144. 【高频】数据配比、去重与质量过滤对训练有什么影响？

**答：** 配比决定能力分布（代码、数学、多语言、领域数据的比例）；去重减少记忆与过拟合（文档级 MinHash/LSH、段落级去重）；质量过滤（困惑度过滤、规则清洗、分类器打分）提升单位 token 的价值；小模型尤其怕重复数据导致过拟合；要记录数据版本与采样权重以便复现与回溯。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么重复数据有害？**  
**答：** 模型会记忆而非泛化，重复样本等效于放大其权重，还会造成评测集泄漏、训练后期 loss 异常下降但泛化变差。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q145"></a>

### Q145. 【进阶】tokenizer 对训练与推理的影响？

**答：** 词表大小影响 embedding 与 LM head 的参数量（大词表 logits 更大、softmax 更贵）和序列压缩率；压缩率低则同样文本的 token 数更多，训练与推理成本都上升；推理侧 tokenize 是 CPU 开销，长 prompt 时直接影响 TTFT；多语言与代码需要合适的词表；词表变化会让 prefix cache 与 token 计数全部失效。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么中文场景常要单独检查 tokenizer 效率？**  
**答：** 部分以英文为主的词表对中文压缩率差，同样内容 token 数可能多出 1.5 倍以上，训练与推理成本同步放大。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q146"></a>

### Q146. 【进阶】训练数据加载与 checkpoint 恢复如何保持一致？

**答：** 保存数据加载器的全局状态：sampler 状态、epoch、step、数据分片映射、RNG 状态；恢复时按 step 精确续接，避免样本重复或遗漏；分布式下按 rank 重新分片要保证划分规则一致（如按全局索引取模）；packing 的随机性固定种子；验证方式是比对恢复前后若干步的样本 ID 序列。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么只保存模型权重不够？**  
**答：** 数据顺序与优化器状态不一致会让训练曲线跳变，等于换了一份数据继续训，严重时表现为恢复后 loss 突然升高。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q147"></a>

### Q147. 【高频】长上下文训练的数据组织有什么特殊处理？

**答：** 长文本直接 packed 到目标长度，跨文档 mask，position id 按文档重置；超长文档分段并处理跨段衔接；数据长度分布要覆盖目标上下文，否则长上下文能力上不去；配合 CP 时序列切分要均衡；按 token 数动态组批，避免超长样本造成显存尖峰。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么长上下文训练常用「长度课程」？**  
**答：** 从短序列逐步扩展到长序列收敛更稳、前期算力更省，直接在最大长度上训练前期效率低且容易不稳定。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q148"></a>

### Q148. 【进阶】多模态训练的数据与 infra 有什么特点？

**答：** 数据侧：图文对清洗、分辨率与长宽比处理、变长 patch 序列、图像 token 数差异大导致样本长度极不均衡；infra 侧：视觉编码器可单独并行或与 LLM 分离（离线提特征省算力但灵活性差），变长序列 packing 要处理图像 token 块，模态间 batch 要平衡，显存峰值主要来自图像 token；推理侧多模态 prefill 更长、KV 更大，需要前缀缓存与分块 prefill。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么多模态训练常把视觉编码器冻结或分离？**  
**答：** ViT 计算占比高且特征可离线预计算，解耦后 LLM 训练更简单高效，还能复用已提取的特征。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q149"></a>

### Q149. 【高频】RL 训练（GRPO/PPO）的数据组织与 rollout 管理有哪些坑？

**答：** ①rollout 数据量大：每个 prompt 采 G 条（GRPO 常 8–16 条）、序列长，一轮可达 GB 到 TB 级，需要「生成 → 存盘或队列 → 训练消费」的流水，存 token id、logprob、reward 而不是文本；②长度偏差：长回答更容易拿高分，模型会越训越长，需要长度惩罚或裁剪、按长度分桶；③off-policy 程度：生成策略与训练策略差太多会崩，PPO 用 clip、GRPO 用 ratio 加 KL，要监控 clip ratio、KL 与熵；④一致性与去重：同一 prompt 多次采样要可复现（固定种子或记录采样参数），重复 prompt 要打散；⑤配比：RL 与 SFT 数据混训比例、prompt 难度分布（全 0 或全 1 的奖励没有梯度）；⑥工程：rollout 与训练分离部署（rollout 用 TP/DP 推理引擎，训练用 FSDP/Megatron），权重同步是瓶颈，常用 colocate 加权重广播或 reshard。

<sub>![追问](assets/badges/follow.svg)</sub> **GRPO 为什么不需要 critic？**  
**答：** 用同一 prompt 的 $G$ 条采样做组内归一化（ $(r - \text{mean}) / \text{std}$ ）作为优势估计，省掉与策略同规模的价值网络，显存与工程复杂度大降，代价是组内方差大时需要更多采样。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **为什么 RL 训练容易「reward 涨但能力降」？**  
**答：** 奖励黑客：模型学会钻 verifier 或长度偏好的空子，通用能力（指令遵循、格式、多语言）退化；对策是 KL 惩罚、定期更新 reward model、混入 SFT 数据、监控通用评测集与长度分布。

<p align="right"><a href="#map"><img src="assets/badges/top.svg" alt="回顶" height="18"></a></p>

---

<a id="q150"></a>

### Q150. 【进阶】合成数据与数据清洗 pipeline 如何工程化？怎么防止模型塌缩？

**答：** pipeline 分四段：①生成与采集（多模型、多模板、带种子与溯源 id）；②清洗（规则：长度、语言、MinHash/SimHash 去重、有害内容、格式合法性；模型：reward model 或分类器打分、LLM-as-judge 抽样复核）；③配比与采样（按领域、难度、来源分层，控制合成占比，按 token 预算混合）；④版本化与可复现（数据集快照加处理代码版本加各阶段统计报表，能回溯到某次训练用的精确数据）。防塌缩要点：保留真实数据锚点、控制合成比例、监控多样性（n-gram 熵、embedding 覆盖度）、避免用上一代模型输出递归生成、用 reward 过滤低质与重复样本、定期在真实基准上 eval。

<sub>![追问](assets/badges/follow.svg)</sub> **为什么数据版本化在 infra 上很重要？**  
**答：** loss 异常或效果回退时唯一能定位的就是数据，需要按 step 反查「这条样本来自哪个快照、哪次清洗」；实践上用内容哈希做样本 id、用 manifest 记录分片与统计。

<sub>![追问 2](assets/badges/follow-2.svg)</sub> **合成数据为什么必须去重和难度分层？**  
**答：** 合成数据重复率高（同一 prompt 多次采样、模板化），不去重会让模型背模板、评测虚高；难度分层用于配比，太易没有梯度、太难学不动，也能支持课程学习逐步加难。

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
├── README.md          # 150 题正文 + 知识地图 + 目录（本文件）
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
