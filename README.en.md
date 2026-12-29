# AI Infra Interview Guide · 150 Questions (2026)

[简体中文](README.md) · **English**

![questions](https://img.shields.io/badge/questions-150-blue) ![topics](https://img.shields.io/badge/topics-14-green) ![mustknow](https://img.shields.io/badge/must--know-40-red) ![highfreq](https://img.shields.io/badge/high--frequency-73-orange) ![advanced](https://img.shields.io/badge/advanced-27-yellow) ![bonus](https://img.shields.io/badge/bonus-10-purple) ![python](https://img.shields.io/badge/python-3.9%2B-blue) ![license](https://img.shields.io/badge/license-MIT-green)

> **About this page.** The full question bank (150 questions with answers, follow-ups and code) is written in **Chinese** — see [README.md](README.md). This page is an English overview so the repo is understandable and searchable for English readers. Every question has a stable anchor: `README.md#q1` … `README.md#q150`.

## What is this

An interview prep guide dedicated to **large-model infrastructure** roles — training, inference, kernels, clusters, data engineering. **150 questions / 14 topics**, with question counts allocated by *interview frequency × 2025–2026 technical relevance* rather than evenly.

Each question follows the same structure:

**importance tag → one-line memory hook (must-know only) → key points → interview follow-up → answer**

- **System design (9 Q)** — always four parts: *capacity estimation → architecture → key trade-offs → 2 follow-ups*, with numbers you can verify by hand (e.g. 70B on H800 needs how many GPUs; 1M-token KV cache = 327 GB; PD-disaggregated KV transfer ≈ 130 ms).
- **Coding (12 Q)** — runnable code + self-test + complexity notes.
- **Debugging cases (11 Q)** — the part most question banks are missing.

## What else is in the README (Chinese)

Beyond the 150 Q&A, the top of [README.md](README.md) carries a set of study aids:

| Section | What it gives you | Anchor |
|---|---|---|
| Knowledge map | 4-layer mermaid map of the 14 topics + a diagram of one question's structure | `README.md#map` |
| How to use / by role | Three study routes (1-day sprint → 3-week deep dive) and which topics to drill per role | `README.md#howto` · `#role` |
| 40 must-know quick list | The 40 must-know questions as a jump list | `README.md#mustknow` |
| 40 memory hooks | One-line takeaway per must-know question — the 1-hour-before-interview cram sheet | `README.md#memo40` |
| Answer templates | Skeletons for the four question types: estimation / comparison / debugging / system design | `README.md#template` |
| Formula cheat sheet | 18 formulas and numbers (16 B/param, 6ND, KV cache, roofline 295 FLOPs/Byte, MLA 576 dims, …) with links to the source question | `README.md#formula` |

**Question format:** each question is a `###` heading, then `**记忆点：**` (memory hook, must-know only), then `**答：**` (answer), then one or two follow-ups written as `<kbd>追问</kbd> **question**` with the answer right below it.

## Topics

| # | Topic | Questions | Must-know |
|---|---|---|---|
| 1 | [Memory & FLOPs estimation](README.md#s1) | Q1–Q9 (9) | 5 |
| 2 | [Parallelism & distributed training](README.md#s2) | Q10–Q20 (11) | 4 |
| 3 | [Inference basics & metrics](README.md#s3) | Q21–Q29 (9) | 5 |
| 4 | [KV cache & attention optimization](README.md#s4) | Q30–Q40 (11) | 2 |
| 5 | [Inference engines & scheduling](README.md#s5) | Q41–Q52 (12) | 2 |
| 6 | [Quantization & low precision](README.md#s6) | Q53–Q62 (10) | 4 |
| 7 | [MoE, sparsity & long context](README.md#s7) | Q63–Q74 (12) | 3 |
| 8 | [Communication, network & cluster](README.md#s8) | Q75–Q85 (11) | 2 |
| 9 | [Kernels & GPU performance tuning](README.md#s9) | Q86–Q96 (11) | 3 |
| 10 | [Frontier topics & engineering practice](README.md#s10) | Q97–Q107 (11) | 2 |
| 11 | [Hand-written code](README.md#s11) | Q108–Q119 (12) | 2 |
| 12 | [System design](README.md#s12) | Q120–Q128 (9) | 1 |
| 13 | [Debugging cases](README.md#s13) | Q129–Q139 (11) | 5 |
| 14 | [Data & training engineering](README.md#s14) | Q140–Q150 (11) | 0 |

**Tags:** 【必考】Must-know 40 · 【高频】High-frequency 73 · 【进阶】Advanced 27 · 【加分】Bonus 10.

## Why this repo

- **Pure AI Infra, no algorithm trivia.** Memory estimation, parallelism, KV cache, serving schedulers, quantization, MoE, collectives, CUDA kernels, failure triage, system design, data pipelines.
- **Prioritized.** A curated [40 must-know quick list](README.md#必考-40-题速查) with a one-line memory hook per question — enough for a 1–2 day sprint.
- **Quantitative.** Every estimate can be recomputed from first principles (roofline ridge point 295 FLOPs/Byte on H100, KV cache formula, pipeline bubble formula, 6ND training FLOPs).
- **Runnable.** 9 of 12 coding answers ship a `__main__` self-test that passes on CPU-only PyTorch; the 3 CUDA/C++ files are static-reviewed and come with compile instructions.
- **Real-world.** 11 debugging cases (loss spikes, NCCL hangs, Xid errors, throughput drops, eval regressions) + 9 system designs + 11 data/training engineering questions.

## Code

```bash
git clone https://github.com/TheodorePTP/ai-infra-interview-guide.git
cd ai-infra-interview-guide
python code/mha.py        # runs the self-test, prints "mha ok"
```

| File | What it implements |
|---|---|
| `code/mha.py` | Causal multi-head attention (checked against `torch.nn.functional.scaled_dot_product_attention`) |
| `code/gqa.py` | Grouped-query attention with KV-head → Q-head mapping |
| `code/rope.py` | Rotary position embedding (norm preservation + relative-position property) |
| `code/rmsnorm.py` | RMSNorm |
| `code/softmax.py` | Numerically stable softmax (shows the naive version overflows to NaN) |
| `code/sampling.py` | Top-k / top-p sampling, incl. temperature-0 degeneration |
| `code/lora.py` | LoRA layer + merge (verifies ΔW = 0 at init and merge equivalence) |
| `code/block_allocator.py` | PagedAttention block allocator: ref-count, fork, copy-on-write |
| `code/prefix_cache.py` | LRU prefix cache (`OrderedDict`) |
| `code/reduce_sum.cu` | CUDA reduction: grid-stride + warp shuffle + atomic add |
| `code/softmax_warp.cu` | CUDA softmax: one warp per row |
| `code/spsc_ring_buffer.hpp` | Lock-free single-producer/single-consumer ring buffer (acquire-release) |

## How to use it

1. **Sprint (1–2 days):** the 40 must-know questions + the 40 memory hooks.
2. **Full pass (1–2 weeks):** go topic by topic — cover the key points, answer the follow-up yourself, then read the answer.
3. **Deep dive (3–4 weeks):** write your own capacity estimation for the 9 system-design questions, run all 12 coding files, memorise the debugging trees.
4. **One hour before the interview:** read only the 40 memory hooks and the formula cheat sheet.

## Contributing & License

Issues and PRs are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) (question format, required numbers/formulas, code conventions). Content is released under the [MIT License](LICENSE); attribution appreciated. See [CHANGELOG.md](CHANGELOG.md) for release notes.
