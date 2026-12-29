---
note_type: navigation
created: "2026-04-28"
title: "LLM Wiki Index"
tags: [index, meta]
tldr: "All papers, grouped by theme, with a concept glossary and a paragraph on how everything connects."
---

# LLM Wiki Index

> Every note in one place. Start here if you want the big picture.

---

## Theme I — Foundations

The papers that started everything. Everything else in this wiki is either built on them or reacting to them.

| Note | Paper | Year | TL;DR |
|---|---|---|---|
| [[Transformer]] | Attention Is All You Need | 2017 | Self-attention replaces recurrence; any two tokens connect in one step, enabling parallel training and O(1) path length between positions. |
| [[LLaMA 2]] | Llama 2: Open Foundation and Fine-Tuned Chat Models | 2023 | 7B–70B open models with full RLHF pipeline details. Introduces GQA for efficient KV cache. First open model competitive with ChatGPT on helpfulness; became the base for thousands of community finetunes. |
| [[Attention Residuals]] | Attention Residuals | 2026 | Replace PreNorm's fixed-weight residual sum with softmax attention over preceding layer outputs; Block AttnRes makes it practical at scale, integrated into a 48B/3B Kimi Linear model pretrained on 1.4T tokens. |

**Tags:** `foundational` `attention` `architecture` `parallelism` `rlhf` `open-source` `gqa` `residual-connections`

---

## Theme II — Efficient Sequence Modeling

The O(n²) attention cost is fine for short sequences. For long ones it breaks. These papers replace attention with something cheaper, or generalize it.

| Note | Paper | Year | TL;DR |
|---|---|---|---|
| [[S4]] | Efficiently Modeling Long Sequences with Structured State Spaces | 2022 | First SSM to solve long-range benchmark tasks. Low-rank + normal A matrix → Cauchy kernel → O(L log L) convolution at training, O(1) recurrence at inference. Solves Path-X (16K steps) where all prior models fail. |
| [[RWKV]] | RWKV: Reinventing RNNs for the Transformer Era | 2023 | Linear attention with exponential decay, formulated as either Transformer (parallel training) or RNN (O(1) inference). Scales to 14B parameters — largest dense RNN ever. |
| [[RetNet]] | Retentive Network: A Successor to Transformer for Large Language Models | 2023 | Retention mechanism with 3 computation modes: parallel (train), recurrent (O(1) decode), chunkwise (long seq). 3.4× lower memory, 15.6× higher throughput than Transformer at 8K. |
| [[Mamba]] | Mamba: Linear-Time Sequence Modeling with Selective State Spaces | 2024 | Make SSM parameters input-dependent so the model selectively compresses context. Hardware-aware kernel fusion makes it practical. 5× inference throughput over Transformers. |
| [[Transformers Are SSMs]] | Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality | 2024 | Attention and selective SSMs are two faces of the same structured semiseparable matrix. The SSD framework unlocks Mamba-2: 2–8× faster than Mamba, matmul-friendly, TP-friendly. |
| [[xLSTM]] | xLSTM: Extended Long Short-Term Memory | 2024 | Modernize the 1997 LSTM with exponential gating + matrix memory + no hidden-to-hidden recurrence. Matches Transformer/Mamba quality at 1B+ scale, keeps O(1)-per-step inference. |
| [[Griffin]] | Griffin: Mixing Gated Linear Recurrences with Local Attention for Efficient Language Models | 2024 | Google DeepMind's RG-LRU + local attention hybrid. Griffin-14B matches LLaMA-2 on 7× fewer training tokens. Hawk (pure recurrence) beats Mamba at 3B. |
| [[Mamba3\|Mamba-3]] | Mamba-3: Improved Sequence Modeling using State Space Principles | 2026 | Three principled SSM improvements — exponential-trapezoidal discretization, complex-valued states, MIMO formulation — +1.9pp over Mamba-2 at 1.5B params; matches Mamba-2 perplexity at half the state size. |
| [[Gated-DeltaNet-2\|Gated DeltaNet-2]] | Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention | 2026 | Separate channel-wise erase and write gates replace the tied scalar gate in Gated DeltaNet/KDA; strongest among Mamba-2/3 and DeltaNet-family variants, especially on long-context retrieval. |
| [[Native Sparse DeltaNet]] | Native Sparse DeltaNet: Scaling Recurrent State via Hardware-Aligned Paging | 2026 | 4 KiB-paged sparse recurrent memory with residual-gated session writes: 53.0% 64K RULER accuracy, 5.9× sparse-training speedup, up to 85% less GPU memory. |
| [[DiffuMamba-H-8B]] | DiffuMamba-H-8B: Efficient Diffusion Language Modeling with a Hybrid State-Space Backbone | 2026 | 26 bidirectional Mamba-2 layers + 6 attention layers with exact blockwise caching: 4.8× faster GSM8K than LLaDA-8B at higher accuracy. |
| [[HyLin]] | HyLin: Modality-Aware Hybrid Attention for Efficient Long-Context Vision-Language Models | 2026 | Visual queries use linear attention while text keeps exact softmax retrieval; 2.1× prefill, 3.6× decode, 3.4× memory reduction at 64K. ICLR 2027. |
| [[LinRNN-Negative-Eigenvalues\|Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues]] | Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues | 2024 | Proves linear RNNs (Mamba, DeltaNet, RWKV) with non-negative eigenvalue constraints can't solve parity; allowing negative eigenvalues provably fixes it. ICLR 2025 Oral. |
| [[LinOSS]] | Oscillatory State-Space Models | 2024 | SSM built on discretized harmonic oscillators with complex eigenvalues by construction; universality theorem proves it approximates any continuous-time dynamical system. ICLR 2025 Oral. |
| [[Attention to Mamba]] | Attention to Mamba: A Recipe for Cross-Architecture Distillation | 2026 | Two-stage distillation (Transformer → linearized attention → Mamba) gives Mamba a principled initialization; distilled 1B student nearly matches Pythia-1B teacher (14.11 vs. 13.86 perplexity) with no Attention blocks left. |
| [[Priming]] | Priming: Hybrid State Space Models From Pre-trained Transformers | 2026 | Initializes a hybrid Transformer/SSM model from a pretrained Transformer, recovering quality with <0.5% of the source's pretraining tokens. First controlled comparison of SSM types at scale: GKA > GDN > Mamba-2. Hybrid GKA 32B: +3.8 reasoning points over Qwen3-32B, 2.3× faster decode. |
| [[Titans]] | Titans: Learning to Memorize at Test Time | 2025 | Deep neural long-term memory written at test time via surprise + momentum + forget gate, plus short-term attention and persistent task vectors. Beats Transformers and linear RNNs; scales past 2M context. |
| [[MegaByte]] | MegaByte: Predicting Million-byte Sequences with Multiscale Transformers | 2023 | Global Transformer over byte patches + small local model inside each patch. Sub-quadratic attention, fat per-patch FFNs, parallel patch decode. Tokenization-free and competitive with BPE on long text; SOTA ImageNet density; million-byte images in one pass. |
| [[Byte Latent Transformer]] | Byte Latent Transformer: Patches Scale Better Than Tokens | 2024 | Entropy-based dynamic byte patches + latent global Transformer + local encoder/decoder. Matches Llama 3 train-FLOP parity to 8B/4T; up to 50% fewer inference FLOPs when co-scaling patch size. Better noise/orthography than BPE. |
| [[LLaDA]] | Large Language Diffusion Models | 2025 | Masked-diffusion Transformer trained with pretrain+SFT. 8B competitive with LLaMA3-8B ICL; SFT chat; beats GPT-4o on reversal poems. Capability is not AR-only. |
| [[Hybrid-Linear-Attention-Analysis\|A Systematic Analysis of Hybrid Linear Attention]] | A Systematic Analysis of Hybrid Linear Attention | 2025 | Trains 72 models (6 linear-attention variants × 5 hybridization ratios) to test whether standalone linear-attention strength predicts hybrid strength. It doesn't — selective gating, hierarchical recurrence, and controlled forgetting do. Recommends HGRN-2 or Gated DeltaNet at a 3:1–6:1 linear-to-full ratio. |

**Tags:** `ssm` `efficiency` `linear-time` `recurrence` `selectivity` `lstm` `gating` `mamba-2` `ssd` `rnn` `linear-attention` `retention` `distillation` `cross-architecture` `hybrid-architecture` `knowledge-transfer` `empirical-study`

---

## Theme III — Scaling / Parameter Efficiency

Parameters and compute don't have to scale together. These papers decouple them.

| Note | Paper | Year | TL;DR |
|---|---|---|---|
| [[Mixture-of-Experts]] | Switch Transformers / Mixtral of Experts | 2022 | Route each token to a sparse subset of expert FFNs; parameters scale cheaply while per-token compute stays constant. More parameters, same FLOPs. |
| [[LatentMoE]] | Nemotron 3 Technical Report | 2025 | Project tokens $d \rightarrow \ell$ before routing; cuts all-to-all communication by $d/\ell$ and enables 4× more experts at the same inference cost. |
| [[State-Space-Models\|State-Space Models]] | (Concept note) | — | Linear recurrence over a fixed-size hidden state; linear-time in sequence length, O(1) inference memory. Foundation for S4, Mamba, and all hybrid SSM architectures. |
| [[TokenFormer]] | TokenFormer: Rethinking Transformer Scaling with Tokenized Model Parameters | 2024 | Replaces linear projections with token-parameter attention; grows a model by adding parameter tokens rather than retraining a larger matrix from scratch. ICLR 2025 Spotlight. |
| [[MoE-Evolution-Survey\|The Evolution of Mixture-of-Experts Architectures]] | The Evolution of Mixture-of-Experts Architectures in LLMs: Routing, Topology, Load Balancing, and Expert Parallelism | 2026 | Organizes MoE history as a dependency graph of 8 milestones (not a timeline), analyzed via 4 control planes — Expert Topology, Routing, Balance, Expert Parallelism — that jointly optimize capacity, quality, and system efficiency. |
| [[Routing-Free-MoE\|Routing-Free Mixture-of-Experts]] | Routing-Free Mixture-of-Experts | 2026 | Eliminates the centralized router, Softmax, and Top-K entirely; each expert decides its own activation via a gradient-flow-trained gate. Unifies Expert-Choice/Token-Choice balancing via a configurable interpolation; beats standard MoE, AoE, and ReMoE. |
| [[Mixture-of-Depths]] | Mixture-of-Depths: Dynamically allocating compute in transformer-based language models | 2024 | Top-k tokens per block (static k, dynamic who) — adaptive FLOPs along depth. Matches dense quality; up to 50% faster sampling steps. |

**Tags:** `scaling` `moe` `routing` `efficiency` `sparse` `load-balancing` `expert-parallelism` `survey`

---

## Theme IV — Modern Synthesis

What happens when you combine the three themes above into a single production system.

| Note | Paper | Year | TL;DR |
|---|---|---|---|
| [[Nemotron-3]] | Nemotron 3: Efficient and Open Intelligence | 2025 | Hybrid Mamba-2 + sparse attention + LatentMoE, trained at NVFP4. 120B/12B active. 7.5× throughput over Qwen3.5-122B at 1M context with competitive accuracy. |
| [[DeepSeek_V4]] | DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence | 2026 | CSA + HCA compressed attention yields 10× KV cache reduction at 1M tokens. mHC residual connections + Muon optimizer. 1.6T/49B active. SOTA open model. |

**Tags:** `hybrid` `moe` `mamba` `production` `inference` `quantization` `rl` `agentic`

---

## Hardware & Systems

The silicon and memory systems the algorithms have to run on. Knowing the hardware constraints explains *why* every other paper in this wiki looks the way it does.

| Note | Paper | Year | TL;DR |
|---|---|---|---|
| [[Flash Attention]] | FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness | 2022 | IO-aware exact attention: tiles into SRAM, never writes T×T matrix to HBM. 2–4× wall-clock speedup, zero approximation. The template every serious attention kernel copies. |
| [[FlashAttention-2]] | FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning | 2023 | Fixes v1's warp scheduling to push GPU utilization from 25–40% to 50–73% of peak FLOPS. Reaches 225 TFLOPS/s per A100 training GPT models. |
| [[FlashAttention-3]] | FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision | 2024 | Hopper rewrite of FA2: warp-specialized producer/consumer + pingpong GEMM↔softmax + FP8 with block quantization and incoherent processing. 1.5–2.0× FP16 (up to 740 TFLOPS, ~75% H100 util), ~1.2 PFLOPS FP8, 2.6× lower FP8 error than naive quantization. |
| [[BitNet b1.58]] | The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits | 2024 | Train ternary weights {−1,0,1} from scratch (1.58-bit) + 8-bit acts. Matches FP16 from 3B: 2.7× faster / 3.6× less memory at 3B; 4.1× faster and 8.9× throughput at 70B; ~71× matmul energy on 7nm. |
| [[Hardware Acceleration for Neural Networks]] | Xu, Banerjee & Gupta — A Comprehensive Survey | 2025 | Survey of every chip family running NNs (GPU, TPU, NPU, FPGA, ASIC, LPU, in/near-memory, neuromorphic). The recurring theme: peak FLOPS doesn't matter — memory bandwidth and KV-cache I/O dominate end-to-end performance. |
| [[Kimi Delta Attention AMX CPU Inference]] | Architecture-aware Kimi Delta Attention Inference on AMX CPUs | 2026 | Whole-head private-L2 locality and fused sequential decode for KDA on 64 Xeon AMX cores: 2.66–3.21× prefill-kernel and 1.17–1.59× decode-kernel speedups over GPU-flow CPU baselines. |

**Tags:** `hardware` `gpu` `tpu` `npu` `fpga` `asic` `lpu` `in-memory` `kv-cache` `io-awareness` `kernel-fusion`

---

## Inference Optimization

Once a model is trained, the cost is moving bytes. These papers attack inference latency, throughput, and KV-cache memory directly.

| Note | Paper | Year | TL;DR |
|---|---|---|---|
| [[Speculative-Decoding-Leviathan\|Speculative Decoding (Leviathan 2023)]] | Fast Inference from Transformers via Speculative Decoding | 2023 | Named and formalized speculative decoding — draft-then-verify with modified rejection sampling, proven identical output distribution to the target model. 2–3× speedup. ICML 2023 Oral. |
| [[Speculative-Sampling-Chen\|Speculative Sampling (Chen 2023)]] | Accelerating Large Language Model Decoding with Speculative Sampling | 2023 | DeepMind's independent, concurrent discovery of the same technique — demonstrated at Chinchilla 70B scale with a 4B draft model, ~2.6× speedup. |
| [[Medusa]] | MEDUSA: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads | 2024 | K extra decoding heads on the frozen LLM predict K future tokens in parallel. Tree attention verifies all candidate continuations in one forward pass. No separate draft model needed. 2.2–2.8× speedup. |
| [[EAGLE]] | EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty | 2024 | Draft at the hidden-state (feature) level, not token level. One lightweight autoregressive head predicts features given the actual next token. 3–3.5× lossless speedup on LLaMA-2-Chat 70B. |
| [[Speculative Decoding]] | (Concept note) | — | Fast draft model proposes K tokens; large model verifies all K in one parallel pass. Expected accepted tokens per call = K × acceptance-rate. With MTP heads as drafts, ~2× throughput. |
| [[KV Cache Optimization]] | Xu, Khaira & Singh — KV Cache Optimization Strategies for Scalable and Efficient LLM Inference | 2026 | Five families of KV-cache optimization (eviction, compression, hybrid memory, novel attention, combination), mapped to seven production scenarios. No single technique dominates — choose by workload. |
| [[Quantization]] | (Concept note) | — | Reduce weight/activation precision (FP8, NVFP4) to shrink memory and increase throughput; requires component-specific handling for SSM states and attention layers. |
| [[MagicDec]] | MagicDec: Breaking the Latency-Throughput Tradeoff for Long Context Generation with Speculative Decoding | 2024 | Speculative decoding's advantage GROWS with batch size/context length past a critical point, via a compressed-KV draft that avoids the KV-bandwidth bottleneck. ICLR 2025. |
| [[KVQuant]] | KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization | 2024 | Asymmetric per-channel (keys) / per-token (values) quantization calibrated to heavy-tailed KV activations; under 3-bit KV cache, ~10M token context on one GPU. NeurIPS 2024. |
| [[QuantSpec]] | QuantSpec: Self-Speculative Decoding with Hierarchical Quantized KV Cache | 2025 | Self-speculative decoding — the draft shares the target's weights but runs a 4-bit quantized KV cache/weights. >90% acceptance rate, ~2.5× speedup, no separate draft model. ICML 2025. |
| [[SnapKV]] | SnapKV: LLM Knows What You Are Looking for Before Generation | 2024 | Pools cross-head attention over an observation window to vote on globally important KV positions; fixed-size snapshot keeps decoding speed constant as context grows. NeurIPS 2024. |
| [[Lookahead Decoding]] | Break the Sequential Dependency of LLM Inference Using Lookahead Decoding | 2024 | Jacobi-iteration decoding: maintain multiple parallel lookahead branches, accept self-consistent n-grams. No draft model or fine-tuning needed. 1.3–1.8× speedup. |
| [[EAGLE-2]] | EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees | 2024 | Replaces EAGLE's static draft tree with a context-aware dynamic tree, built from the draft model's own well-calibrated confidence scores. 3.05–4.26× speedup, 20–40% faster than EAGLE-1. |
| [[EAGLE-3]] | EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test | 2025 | Drops feature prediction for direct token prediction + multi-layer feature fusion, fixing the scaling wall in EAGLE-1/2. Up to 6.5× speedup, ~1.4× over EAGLE-2. |
| [[HYDRA]] | Hydra: Sequentially-Dependent Draft Heads for Medusa Decoding | 2024 | Makes Medusa's draft heads sequentially dependent (condition on earlier speculated tokens) instead of independent. Drop-in replacement; Hydra++ reaches 1.31× over Medusa, 2.70× over autoregressive decoding. |
| [[LayerSkip]] | LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding | 2024 | Progressive layer dropout + shared early-exit loss, then self-speculate (draft at early layers, verify with the rest). No second draft model; up to 2.16× / 1.82× / 2.0× speedups. ACL 2024. |
| [[VeriCache]] | VeriCache: Turning Lossy KV Cache into Lossless LLM Inference | 2026 | Drafts with a cheap compressed KV cache, verifies against the full cache kept off-GPU; the two operations bottleneck on different resources (HBM vs. PCIe) so they run in parallel. Byte-identical output to full-KV decoding at up to 4× the throughput. |
| [[SpecAttn\|Vegas: Self-Speculative Decoding with Verification-Guided Sparse Attention]] | Vegas (orig. SpecAttn): Self-Speculative Decoding with Verification-Guided Sparse Attention | 2026 | Verification's full-attention pass already computes the exact criticality of every KV entry as a byproduct — reuse those scores to build the next draft phase's sparse-attention mask instead of running a separate KV-selection algorithm. 1.25–2.81× faster than vLLM. |
| [[Native Sparse Attention\|Native Sparse Attention (NSA)]] | Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention | 2025 | Three gated branches (compressed blocks, top-n selected blocks, sliding window) trained from scratch with GQA-grouped Triton kernels. On 27B/3B-active MoE, beats full attention on general + LongBench avg; up to 9.0× forward, 6.0× backward, 11.6× decode at 64k on A100. |
| [[MiniMax-Sparse-Attention\|MiniMax Sparse Attention]] | MiniMax Sparse Attention | 2026 | Blockwise sparse attention on a GQA backbone: a lightweight Index Branch picks Top-k KV blocks independently per GQA group, then exact attention runs over only those. Matches GQA quality on a 109B multimodal MoE while cutting attention compute 28.4× at 1M context; co-designed kernel gives 14.2× prefill / 7.6× decode speedups on H800. |
| [[YOCO]] | You Only Cache Once: Decoder-Decoder Architectures for Language Models | 2024 | Self-decoder writes one global KV cache; cross-decoder reuses it. ~L× less KV (≈80× on 65B), prefill early-exit (512K: 180s → <6s), 1M needles near-perfect at 3B. |
| [[Mooncake]] | Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving | 2024 | Kimi production serving: split prefill/decode clusters, tier KV across HBM/DRAM/SSD, schedule on cache reuse + SLOs with early reject. Up to 525% throughput under long-context load; +75% real Kimi requests. |
| [[LMCache]] | LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference | 2025 | Open-source KV layer for vLLM/SGLang: offload, cross-engine share, PD disaggregation. Up to 15× throughput; warn: slow remote / truncation hurt TTFT & hit rate. |
| [[Sluice]] | Sluice: Scheduling Host Memory for KV-Cache Reloads on Multi-GPU Nodes | 2026 | NUMA-local pinned-cache placement, peer-GPU relays, and reload-priority scheduling reach 428 GB/s and 4.3–4.4× lower median reload TTFT. |
| [[AttuneKV]] | AttuneKV: Receiver-Aware KV-Cache Handoff for Efficient Multi-Agent Inference | 2026 | One receiver-suffix token selects transferred KV for recomputation and retention: 2.92× faster TTFT and half the handoff memory. ICLR 2027. |
| [[FuseSpec]] | FuseSpec: Draft and Verify in Parallel with a Unified Model | 2026 | Row-gated LoRA plus a micro-verifier drafts likely next-round prefixes during exact verification: 30–51% faster than DSpark with target-distribution preservation. |
| [[Nested-MoE]] | Nested-MoE: Learning a Model Family Across Memory Budgets from One Pretrained MoE | 2026 | Recalibrated expert ordering + verifier-protected distillation exports nested intact-expert models; 97.1% teacher accuracy at half capacity with 45.9% less memory. |
| [[Beyond Token Balance]] | Beyond Token Balance: Chasing the Drifting Optimum of Expert Placement in MoE Serving | 2026 | Platform-aware placement optimization tracks drifting workloads: 18.0% lower latency on 8×A100 and 43.4% on 8×RTX 3090 versus token balance. |
| [[LinTree]] | LinTree: Hierarchical Tree Compression and Phase-Synchronized Prefixing | 2026 | Query-guided tree adapter compresses long inputs into 256 tokens for a frozen trunk: 3.6–15.1× faster 128K inference across three model families. |
| [[The 2KB Token]] | The 2KB Token: Attending Directly to a Shared Cross-Layer KV Cache | 2026 | Shared 2 KB int4 codes with code-space attention retain 98.8–99.3% bf16 accuracy and enable 21–32× larger batches. |
| [[DASH]] | DASH: Drafting from Activations and State of Hybrids | 2026 | Reads recurrent GDN state alongside hidden activations: 7.07 accepted tokens per verify round versus DFlash2's 4.37 across 14 benchmarks. |
| [[PlateauTree]] | PlateauTree: Hardware-Tile-Aligned Draft-Tree Speculative Decoding on Ascend NPUs | 2026 | Tile-aware trees and on-chip recurrent verification cut replay HBM by up to 63.8× and raise throughput by up to 15.7%. |

**Tags:** `inference` `kv-cache` `throughput` `eviction` `compression` `paged-attention` `speculative-decoding` `medusa` `eagle` `draft-model` `jacobi-decoding` `lossless` `sparse-attention`

---

## High-Impact Papers (1000+ Citations)

Ranked by approximate citation count as of 2025. These are the most-referenced papers in the ecosystem covered by this wiki.

| Rank | Note | Year | ~Citations | One-Line Impact |
|---|---|---|---|---|
| 1 | [[Transformer]] | 2017 | ~100,000 | Invented self-attention; made every LLM possible |
| 2 | [[LLaMA 2]] | 2023 | ~10,000 | First open RLHF-aligned model competitive with ChatGPT; democratized finetuning |
| 3 | [[Flash Attention]] | 2022 | ~8,000 | IO-aware exact attention; enabled 32K+ context training in practice |
| 4 | [[FlashAttention-2]] | 2023 | ~4,000 | Pushed attention to 50–73% of GPU peak FLOPS; the default attention kernel today |
| 5 | [[S4]] | 2022 | ~3,000 | First SSM to solve 16K-step tasks; theoretical foundation for Mamba |
| 6 | [[RWKV]] | 2023 | ~2,000 | Proved linear RNNs scale to 14B; parallel training + O(1) inference |
| 7 | [[Medusa]] | 2024 | ~1,500 | Speculative decoding without a draft model; 2.2× speedup from extra heads |
| 8 | [[EAGLE]] | 2024 | ~1,200 | Feature-level drafting; 3–3.5× lossless speedup on 70B models |
| 9 | [[RetNet]] | 2023 | ~1,000 | Three computation modes; 15.6× higher inference throughput than Transformer |
| 10 | [[Griffin]] | 2024 | ~1,000 | Google DeepMind hybrid; matches LLaMA-2 at 7× fewer training tokens |

---

## Concept Glossary

Grouped by theme. Each entry links to its own wiki note with full explanation.

### Attention & Transformers

- [[Multi-head attention]] — Run h independent attention heads in parallel; each learns different relationship types between tokens.
- [[Flash Attention]] — IO-aware exact attention: tile into SRAM, never write the T×T matrix to HBM; 2–4× speedup with zero approximation.
- [[FlashAttention-2]] — Fixes v1's warp scheduling to push GPU utilization from ~25% to 50–73% of peak FLOPS.
- [[Online softmax]] — Numerically stable tile-by-tile softmax that never materializes the full attention matrix.
- [[IO-awareness]] — Design algorithms around HBM↔SRAM data movement cost, not raw FLOPs.
- [[Tiling]] — Partition a matrix computation into SRAM-sized blocks to control memory residency.
- [[Recomputation]] — Recompute attention scores in the backward pass instead of storing the T×T matrix; trades FLOPs for memory.
- [[Warp]] — 32-thread lockstep execution unit inside a GPU; inter-warp scheduling is the bottleneck FlashAttention-2 fixes.
- [[Occupancy]] — Fraction of a GPU's warps actively executing; the metric FlashAttention-2 optimizes.
- [[Thread block]] — Group of warps sharing on-chip SRAM; the work unit assigned to one streaming multiprocessor.
- [[GQA]] — Group query heads to share fewer KV heads; 16× KV cache reduction at near-zero quality cost.
- [[MQA]] — Multi-Query Attention: all query heads share one KV head; extreme cache reduction with some quality loss.
- [[Linear attention]] — Replace softmax with a kernel so Q(KᵀV) = Q(Kᵀ)V; O(Td²) instead of O(T²d).
- [[Local attention]] — Attend only to the last W tokens; O(W·T) cost, bounded memory for very long sequences.
- [[Sliding window attention]] — Keep the last W tokens in the KV cache; oldest fall off the window.
- [[Attention sinks]] — First tokens accumulate disproportionate attention weight and cannot safely be evicted.
- [[Spike-Sparse-Sink]] — Massive activations and attention sinks co-occur due to pre-norm architecture, not functional necessity; removing pre-norm decouples them (Sun, Canziani, LeCun, Zhu 2026).
- [[Compressed Sparse Attention]] — Compress m tokens → 1 KV entry via learned weighted sum, then sparse top-k block selection.
- [[Heavily Compressed Attention]] — Compress m' >> m tokens → 1 KV entry; coarser than CSA, cheaper, for very distant context.
- [[RoPE]] — Encodes position by rotating Q and K vectors in 2D planes by an angle proportional to position.
- [[XPOS]] — RetNet's relative position embedding: multiply Q and K by exponentially decaying position-dependent scalars.

### State Space Models

- [[State Space Model]] — Continuous-time linear dynamical system discretized for sequences: h_t = Āh_{t-1} + B̄x_t.
- [[S4]] — First SSM to solve long-range benchmarks; HiPPO matrix + Cauchy kernel gives O(L log L) training.
- [[Mamba]] — Selective SSM: B, C, Δ are input-dependent so the model compresses context by content, not position.
- [[RWKV]] — Linear attention with WKV exponential decay; parallel training like a Transformer, O(1) inference like an RNN.
- [[RetNet]] — Three computation modes (parallel/recurrent/chunkwise); 15.6× higher throughput vs Transformer at 8K length.
- [[Griffin]] — RG-LRU + local attention hybrid; matches LLaMA-2 at 7× fewer training tokens.
- [[xLSTM]] — LSTM modernized with exponential gating + matrix memory; competitive with Transformer at 1B+ scale.
- [[Transformers Are SSMs]] — Proves attention and selective SSMs are both structured semiseparable matrices; gives Mamba-2.
- [[HIPPO]] — Mathematical framework deriving optimal SSM state matrix A via polynomial projection of input history.
- [[HiPPO matrix]] — The specific matrix A derived from HiPPO; gives S4 principled long-range memory from initialization.
- [[Cauchy kernel]] — K_{ij} = 1/(ω_i - ζ_j) structured matrix arising from diagonalized SSM; enables O(L log²L) computation.
- [[Low-rank correction]] — A = diagonal + rank-1 decomposition enabling the DPLR structure computable via Cauchy kernel.
- [[Discretization]] — Convert ODE x' = Ax + Bu into discrete recurrence; ZOH gives Ā = exp(ΔA).
- [[Convolutional view]] — SSMs during training are a global convolution y = K̄ * u; fully parallelizable via FFT.
- [[Selective State Space Model]] — SSM whose B, C, Δ depend on the current input; the S6 cell at the heart of Mamba.
- [[Semiseparable matrix]] — Matrix whose every off-diagonal block has rank ≤ N; the unifying structure behind SSMs and attention.
- [[Multi-head SSM]] — Multiple parallel SSM heads by analogy with multi-head attention; used in Mamba-2.
- [[Retention mechanism]] — RetNet's decayed causal attention substitute supporting parallel/recurrent/chunkwise computation.
- [[Multi-scale retention]] — Multiple retention heads with different γ decay values; like multi-head attention with different time scales.
- [[Chunkwise recurrent]] — Intra-chunk parallel + inter-chunk recurrent; linear-complexity long-sequence processing.
- [[Positional decay]] — Attention weight between positions decays as γ^(i-j); RetNet and RWKV's implicit position encoding.
- [[Recurrent state]] — Fixed-size hidden state h_t that summarizes all past context for RNN-style models.
- [[Diagonal recurrence]] — Linear recurrence h_t = a_t ⊙ h_{t-1} + b_t with diagonal transition; efficient on parallel hardware.
- [[RG-LRU]] — Griffin's Real-Gated Linear Recurrent Unit: diagonal recurrence with input-dependent scalar decay gate.
- [[LRU]] — Complex-valued diagonal linear recurrence with eigenvalue initialization; theoretical precursor to RG-LRU.
- [[Exponential decay]] — Linear RNNs discount older tokens via a multiplicative scalar < 1 at each recurrent step.
- [[Time-mixing]] — RWKV sublayer for cross-time interaction via the WKV exponential decay recurrence.
- [[Channel-mixing]] — RWKV pointwise FFN-like sublayer for within-position transformation.
- [[Time shift]] — RWKV's blend of current token embedding with previous token's embedding; cheap temporal context.
- [[Receptance]] — RWKV's output gate r_t = sigmoid(W_r x̂_t) that controls how much the WKV signal contributes.
- [[LSTM]] — 1997 Hochreiter–Schmidhuber recurrent network with cell state constant-error carousel.
- [[Constant error carousel]] — Identity path through LSTM cell state; the original solution to vanishing gradients.
- [[Exponential gating]] — Replace sigmoid gates with exp(·) + running max-stabilizer; a single token can reset memory.
- [[Matrix memory]] — Replace LSTM's scalar cell with a d×d matrix updated by outer product; a learned key-value store.
- [[Covariance update rule]] — C_t = f_t C_{t-1} + i_t v_t k_tᵀ; the outer-product update at the heart of mLSTM.
- [[sLSTM]] — xLSTM scalar-memory cell with exponential gating + cross-cell memory mixing.
- [[mLSTM]] — xLSTM matrix-memory cell; fully parallelizable during training.
- [[Long Range Arena]] — 6-task benchmark suite testing long-range dependencies up to 16K steps; S4 first solved Path-X.

### Inference Optimization

- [[Speculative Decoding]] — Draft model proposes K tokens; target model verifies all K in one parallel pass; ~2× throughput.
- [[Medusa]] — K extra frozen-backbone MLP heads predict K future tokens; tree attention verifies; 2.2–2.8× lossless speedup.
- [[EAGLE]] — Feature-level autoregressive draft model; 3–3.5× lossless speedup on LLaMA-2-Chat 70B.
- [[KV Cache]] — Cached key-value tensors from past attention steps; grows linearly with sequence length.
- [[KV Cache Optimization]] — Five families of techniques (eviction, compression, hybrid memory, novel attention, combination) for bounded cache.
- [[Cache eviction]] — Drop KV-cache entries to keep memory bounded; the simplest optimization family.
- [[Cache compression]] — Keep all KV entries but shrink each via INT8/INT4/NVFP4 quantization or low-rank approximation.
- [[Hybrid memory]] — Tier KV cache across HBM / host DRAM / NVMe; page hot blocks back for decoding.
- [[Novel attention mechanisms]] — Architectural changes that structurally shrink the KV cache (GQA, MQA, CSA, HCA).
- [[Combination strategies]] — Stack two or more optimization families; the production reality for large-scale serving.
- [[Eviction policy]] — Rule deciding which KV-cache entries to drop (LRU, attention-score, attention-sinks-aware).
- [[Token budget]] — Hard cap on KV-cache size the eviction policy works within.
- [[H2O eviction]] — Drop tokens with lowest accumulated attention scores; heavy hitter oracle eviction.
- [[Paged attention]] — Store KV cache in 16-token pages like OS virtual memory; foundation of vLLM.
- [[KV offloading]] — Page cold KV blocks from HBM to host DRAM or NVMe SSD.
- [[Prefill]] — Initial parallel pass that processes the prompt and populates the KV cache.
- [[Decode phase]] — Autoregressive token-by-token generation; memory bandwidth-bound.
- [[Draft model]] — Small fast model in speculative decoding that proposes K candidate tokens.
- [[Verification step]] — Single parallel target-model pass that accepts/rejects all K draft tokens simultaneously.
- [[Draft model-free speculative decoding]] — Speculative decoding without a separate model; Medusa is the canonical example.
- [[Lookahead Decoding]] — Jacobi-iteration-based method that speculatively drafts multiple candidate continuations simultaneously.
- [[Tree attention]] — Modified attention mask encoding a tree of candidates; verifies all paths in one forward pass.
- [[Tree-based decoding]] — Organizing speculative candidates as a tree to verify exponentially more paths per pass.
- [[Medusa heads]] — K extra 2-layer MLP heads on a frozen LLM; each predicts one token further into the future.
- [[Medusa-1]] — Medusa variant where only the extra heads are fine-tuned; plug-and-play with any frozen LLM.
- [[Medusa-2]] — Medusa variant where both extra heads and backbone are jointly fine-tuned for higher quality.
- [[Typical acceptance scheme]] — Medusa's acceptance criterion based on typical set filtering instead of full speculative rejection.
- [[Lossless speedup]] — Acceleration method that produces samples from the exact target distribution.
- [[Feature-level drafting]] — Draft at the second-to-last hidden state rather than token logits; smoother prediction surface.
- [[Feature uncertainty]] — Next hidden state depends on sampled token; EAGLE resolves via one-step token advance.
- [[One-step token advance]] — EAGLE's trick: shift the actual next token into the draft input, collapsing feature uncertainty.
- [[Inference optimization]] — The family of post-training techniques reducing wall-clock time, memory, and cost of serving.
- [[Multi-Token Prediction]] — Predict 2, 3… tokens ahead simultaneously; richer training signal + free speculative drafts.

### Hardware & Systems

- [[GPU]] — Massively parallel SIMT processor; dominant DL accelerator with tensor cores + HBM.
- [[TPU]] — Google ASIC built around large systolic arrays; high matmul density per watt.
- [[NPU]] — Inference-focused accelerator for mobile/edge devices; INT8-optimized, low-power.
- [[FPGA]] — Reconfigurable silicon; compile a circuit, not a program; flexible but less dense than ASIC.
- [[ASIC]] — Fixed-function silicon for one workload; best perf/W; expensive to design.
- [[LPU]] — Language Processing Unit: ASIC engineered for low-latency LLM token generation (Groq, SambaNova).
- [[Systolic array]] — 2D MAC grid that pipelines operands across rows and columns; TPU's core compute unit.
- [[Tensor Cores]] — Specialized matmul engines inside modern NVIDIA GPUs; execute a dense matmul per clock cycle.
- [[HBM]] — Stacked DRAM next to the accelerator die; ~3–8 TB/s bandwidth; the dominant GPU memory tier.
- [[SRAM]] — On-chip cache (KB–MB); 10–100× faster than HBM; where hot data must live for peak throughput.
- [[Memory hierarchy]] — Registers → SRAM → HBM → host RAM → SSD; performance set by where data lives.
- [[Kernel fusion]] — Combine consecutive ops into one GPU kernel so intermediates stay in SRAM instead of round-tripping HBM.
- [[Operator fusion]] — Compiler-level kernel fusion (XLA, Inductor, TVM); automatic version of kernel fusion.
- [[Hardware-aware algorithms]] — Algorithms designed around the memory hierarchy and parallelism of the target chip.
- [[Hardware-Aware Scan]] — Kernel fusion keeping Mamba's SSM recurrence entirely in SRAM; avoids HBM reads for intermediates.
- [[NVFP4]] — NVIDIA 4-bit float (E2M1 + 16-element micro-block scaling); 3× peak throughput vs BF16.
- [[Pallas kernel]] — Google's JAX-based language for custom GPU/TPU kernels; analogous to Triton.
- [[Quantization-aware datapath]] — Silicon paths natively executing INT8/FP8/NVFP4 without padding to FP32.
- [[In-memory computing]] — Perform multiply-accumulate inside analog memory crossbars; research stage.
- [[Near-memory computing]] — Place compute logic next to memory (HBM-PIM, UPMEM) to reduce data movement.
- [[Neuromorphic computing]] — Spiking-neuron-inspired chips (Loihi, TrueNorth); niche, not yet competitive for LLMs.

### Training & Optimization

- [[RLHF]] — Reinforcement Learning from Human Feedback: reward model on preference pairs, then PPO to align the LLM.
- [[RLVR]] — RL with verifiable rewards (math, code, tool-use); eliminates subjective human ratings, harder to game.
- [[GRPO]] — PPO variant without a value function; normalizes advantages within a group of rollouts per prompt.
- [[Ghost Attention]] — Training trick for persistent instruction following: append system message to every turn, mask in loss.
- [[Load Balancing Loss]] — Auxiliary loss penalizing unequal token distribution across MoE experts.
- [[On-Policy Distillation]] — Student generates own rollouts and minimizes reverse KL vs. ensemble of specialist teachers.
- [[Muon Optimizer]] — Orthogonalize gradient matrix via Newton-Schulz iterations before applying; isotropic update, faster convergence.
- [[Tensor parallelism]] — Shard layer weights across GPUs on the same node; each GPU holds a column slice of each matrix.
- [[Sequence parallelism]] — Shard the sequence dimension across GPUs; pass recurrent state at chunk boundaries for SSMs.

### Architecture Components

- [[Transformer]] — Self-attention encoder-decoder; the universal backbone of modern NLP since 2017.
- [[LLaMA 2]] — Meta's 7B–70B open models with RLHF pipeline and GQA; the community finetuning base.
- [[Mixture-of-Experts]] — Sparse routing: each token activates K of N expert FFNs; decouples parameters from FLOPs.
- [[Mixtral]] — Mistral's 8-expert top-2 MoE Transformer; outperforms LLaMA-2 70B at 5× fewer active parameters.
- [[Nemotron-3]] — Mamba-2 + sparse attention + LatentMoE + NVFP4; 7.5× inference throughput at 1M context.
- [[DeepSeek_V4]] — CSA + HCA attention compression + mHC residual + Muon; 1M-token context at 27% of V3 FLOPs.
- [[LatentMoE]] — Project tokens d → ℓ before routing; cuts all-to-all communication by d/ℓ and enables more experts.
- [[Manifold-Constrained Hyper-Connections]] — Expand residual stream to n_hc × d; doubly-stochastic mixing matrix guarantees spectral norm ≤ 1.
- [[Selective State Spaces]] — Synonym for Selective State Space Model; the S6 parameterization in Mamba.
- [[LLM evaluation]] — Measuring LLM capability across standardized benchmarks (MMLU, MATH, HumanEval, RULER, SWE-bench).
- [[LLM Benchmarks]] — 2025 comparison across frontier models on knowledge, reasoning, code, long-context, and agentic tasks.

---

## Citation Intelligence

Downstream impact of the six core papers in this wiki — total citations plus the ten most-cited works they spawned. Full breakdown in [[Citation Map]].

| Paper | Total Citations | Field Impact |
|---|---|---|
| [[Mamba]] | ~4,841 | Transformative — spawned entire SSM ecosystem |
| [[Transformers Are SSMs]] | ~1,200 | High — unified theory of SSM+Transformer |
| [[xLSTM]] | ~800 | High — revived LSTM research direction |
| [[Speculative Decoding]] | ~600 | Growing — standard inference technique |
| [[KV Cache Optimization]] | ~200 | Emerging — practical inference impact |
| [[Hardware Acceleration for Neural Networks]] | ~120 | Specialized — hardware co-design |

→ [[Citation Map]] — full per-paper citation tables with top 10 citing works ranked by citation count

---

## How These Papers Connect

The **Transformer** (Vaswani et al., 2017) solved sequential training by replacing recurrence with self-attention, giving every token direct access to every other in O(1) path length — but at O(n²) compute and a [[KV Cache]] that grows without bound. That constraint became the organizing force behind the next decade of research. Three enabling technologies arrived in 2022–2023 to make the Transformer actually usable at scale: [[Flash Attention]] showed that the O(n²) computation was never necessary — tile attention into [[SRAM]] and avoid the HBM round-trips entirely for 2–4× wall-clock speedup with zero approximation, enabling 32K+ context training in practice. [[S4]] showed that continuous-time state space models, initialized via the [[HIPPO|HiPPO]] polynomial projection framework, could solve long-range benchmarks (including 16K-step Path-X) where all prior architectures failed — laying the theoretical foundation for every recurrent model that followed. And [[LLaMA 2]] gave the open community the RLHF training blueprint: 7B–70B pretrained-and-chat-tuned models with full GQA scaling details and Ghost Attention for multi-turn instruction consistency, democratizing fine-tuning for thousands of downstream models.

The **linear-RNN revival** of 2023–2024 proved that recurrence, done correctly, can match Transformer quality with O(1)-per-step inference. [[RWKV]] formulated exponential time-decay attention as a pure recurrence, scaling to 14B parameters — the first linear RNN to match Transformer quality at that scale. [[RetNet]] gave the retention mechanism three equivalent computation modes (parallel for training, recurrent for O(1) decode, chunkwise for long sequences), achieving 15.6× higher throughput than Transformer at 8K context. [[Griffin]] showed that RG-LRU plus local sliding-window attention matches LLaMA-2 at 7× fewer training tokens — proving the hybrid is more data-efficient than pure attention. [[Mamba]] closed the remaining quality gap by making SSM parameters input-dependent, so the model selectively compresses context by *content* rather than position alone, paired with a hardware-aware kernel fusion pass. [[Transformers Are SSMs]] unified everything: selective SSMs and attention are both parameterizations of structured semiseparable matrices, giving Mamba-2 which is 2–8× faster than Mamba-1 while inheriting FlashAttention IO-awareness, tensor parallelism, and sequence parallelism from the Transformer toolbox. [[xLSTM]] took the third path — neither SSM nor attention but a modernized 1997 LSTM, fixed with exponential gating (a single token can override stored memory) and d×d matrix memory (cell becomes a learned key-value store) — closing the quality gap at billion-parameter scale. [[Titans]] pushes the memory thesis further: a *deep* neural long-term memory whose weights are written at test time via surprise, momentum, and a forget gate, while attention only handles the short term — beating both Transformers and modern linear RNNs and scaling past 2M context.

A parallel line attacked **what the model is even fed**. [[BPE_Tokenization|BPE]] and [[SentencePiece]] are frozen heuristics that hide bytes from the network and spend the same global compute on every token. [[MegaByte]] showed tokenization-free AR is viable at million-byte scale with a global Transformer over fixed byte patches and a small local model inside each patch (and the same recipe on image and audio files). [[Byte Latent Transformer]] finished the argument: *entropy-dynamic* patches plus a latent global model match Llama 3 training-FLOP parity up to 8B/4T bytes, with up to 50% fewer inference FLOPs when you grow patch size and model size together — a second scaling axis tokens do not have.

**Mixture-of-Experts** (Switch Transformers / [[Mixtral]]) attacked a different axis: decouple parameter count from compute by routing each token to K of N expert FFNs — more knowledge without more FLOPs. [[Nemotron-3]] (NVIDIA, 2025) synthesizes the architecture themes: Mamba-2 recurrence, sparse attention, LatentMoE (routes in a compressed latent space to cut all-to-all communication by d/ℓ), NVFP4 training (3× hardware throughput over BF16), multi-token prediction (denser training signal + free speculative drafts at inference), and 21-environment simultaneous RL — into a production system delivering 7.5× throughput over comparably-sized Transformer MoEs at 1M context. [[DeepSeek_V4]] (2026) attacks the O(n²) problem from the Transformer side rather than replacing it: Compressed Sparse Attention squeezes m tokens into one KV entry then sparse-selects the top-k relevant blocks; Heavily Compressed Attention goes coarser for distant context; together they cut the KV cache 10× at 1M tokens. [[Native Sparse Attention|NSA]] is the trainable sibling of that idea: hierarchical compressed + selected + sliding-window branches, gated per query, with GQA-grouped Triton kernels so sparsity becomes 9–11× wall-clock at 64k *without* giving up full-attention quality. [[YOCO]] changes how many caches exist at all — one shared global KV reused by every cross-decoder layer (~L× less cache; 71.8× faster 1M prefill). Manifold-Constrained Hyper-Connections and the Muon optimizer stabilize and speed the residual/training stack; post-training distills specialists via on-policy rollouts.

The **inference and silicon layer** runs orthogonally to every architecture choice. [[FlashAttention-2]] pushed attention to 50–73% of A100 peak FLOPS; [[FlashAttention-3]] rewrote that schedule for Hopper asynchrony and FP8 (~75% H100 util, 1.5–2× FA2, 2.6× safer FP8). [[BitNet b1.58]] then attacks the multiplies themselves: train every weight in {−1,0,1} and match FP16 quality from 3B while cutting latency, memory, and matmul energy (~71× on 7nm) — a new computation paradigm that wants 1-bit-native hardware. On top of dense kernels, [[Medusa]] and [[EAGLE]] add lossless speculative drafts; [[KV Cache Optimization]] maps eviction/compression/hybrid-memory strategies to workload. The [[Hardware Acceleration for Neural Networks]] survey states the binding constraint: LLM inference is memory-bandwidth-bound, not compute-bound. Every paper in this wiki — from FlashAttention's tiling to Mamba's hardware-aware scan to BitNet's ternary matmuls to YOCO's single shared cache — is answering the same question: *how do you move fewer bytes (and cheaper multiplies) between silicon and memory per token of intelligence produced?*

---

## Benchmarks & Evaluation

Quantitative comparisons across frontier models on knowledge, long context, and agentic tasks.

| Note | Coverage | Year | TL;DR |
|---|---|---|---|
| [[LLM Benchmarks]] | DS-V4-Pro, DS-V4-Flash, K2.6, GLM-5.1, Opus-4.6, GPT-5.4, Gemini-3.1-Pro — 22 benchmarks | 2025 | Gemini leads knowledge, Opus-4.6 leads long context, agentic tasks split across GPT-5.4 / Opus-4.6 / K2.6; DS-V4-Pro is strongest open model. |
| [[Opus 4.8 Benchmarks]] | Opus 4.8 vs Opus 4.7, GPT-5.5, Gemini 3.1 Pro — 7 benchmarks | 2026 | Opus 4.8 leads SWE-bench Pro (69.2%), OSWorld (83.4%), GDPval-AA (1890 Elo); GPT-5.5 wins Terminal-Bench 2.1. |
| [[SWE-bench]] | Real GitHub issue resolution across 300 repos | 2023 | 12.3% resolved by best model at release; now exceeded 80%+ by frontier models. |
| [[SWE-bench Pro]] | Harder enterprise coding tasks, less contamination | 2025 | More realistic multi-file tasks; Opus 4.8 scores 69.2% Pass@1. |
| [[OSWorld]] | GUI agent on real desktop OS (Ubuntu/Windows/macOS) | 2024 | 369 computer tasks; frontier models reach 80%+ on verified subset. |
| [[Humanity's Last Exam]] | 2,500 expert PhD-level questions | 2025 | Designed to resist saturation; GPT-4o scored <10% at launch. Later published in Nature. |
| [[MCP-Atlas]] | LLM tool use via real MCP servers | 2026 | Tests actual MCP protocol tool invocations across diverse server types. |
| [[OSWorld-MCP]] | MCP tools integrated into computer-use agents | 2025 | Extends OSWorld with structured MCP tool access. |
| [[ToolLLM]] | 16,464 real-world APIs from RapidAPI | 2023 | Evaluates tool planning, selection, and chained API calls. |
| [[Illusion-of-Thinking\|Illusion of Thinking]] | Reasoning models on controllable puzzles (Hanoi, River Crossing, Blocks World) | 2025 | Apple technical report: LRMs collapse beyond a complexity threshold, and reasoning effort declines on the hardest problems. No arXiv record. |
| [[TRACE]] | Reference-free trajectory evaluation of tool-augmented agents | 2025 | Scores efficiency, hallucination, and adaptivity of the full trajectory, not just the final answer (arXiv:2510.02837, ICML 2026). |
| [[Skill-Entropy\|Skill²-Bench]] | Cross-skill long-horizon reasoning (558 skills, 9 domains) | 2026 | Skill Entropy measures how hard it is to switch between reasoning skills in one chain; accuracy falls as it rises, and using it as an RL reward lifts Qwen3-4B-Instruct 34.4% → 68.4% on the benchmark (arXiv:2608.05139). |

**Tags:** `benchmarks` `evaluation` `llm-comparison`

---

## 🔧 Tool Use & Agentic Benchmarks

Evaluates LLM ability to use external tools, APIs, and computer interfaces.

| Paper | Year | What it measures |
|-------|------|-----------------|
| [[Gorilla]] | 2023 | APIBench — finetuned + retrieval-aware API-call correctness across HuggingFace/TorchHub/TensorHub |
| [[ToolLLM]] | 2023 | 16,464 real-world APIs — tool planning and chaining |
| [[OSWorld]] | 2024 | GUI desktop control via mouse/keyboard on real OS |
| [[SWE-bench Pro]] | 2025 | Enterprise agentic coding across multi-file repos |
| [[OSWorld-MCP]] | 2025 | MCP tool invocation within computer-use agents |
| [[MCP-Atlas]] | 2026 | Real MCP server tool use across diverse task types |

---

## 🧠 Reasoning & RL

Papers on reasoning, reinforcement learning from human feedback, chain-of-thought, and alignment.

| Paper | Year | Citations | arXiv |
|-------|------|-----------|-------|
| [[Chain-of-Thought Prompting Elicits Reasoning in Large Language Models\|Chain of Thought]] | 2022 | ~9,000 | [2201.11903](https://arxiv.org/abs/2201.11903) |
| [[RLHF\|InstructGPT / RLHF]] | 2022 | ~8,500 | [2203.02155](https://arxiv.org/abs/2203.02155) |
| [[ReAct Synergizing Reasoning and Acting in Language Models\|ReAct]] | 2022 | ~3,500 | [2210.03629](https://arxiv.org/abs/2210.03629) |
| [[Toolformer]] | 2023 | — | [2302.04761](https://arxiv.org/abs/2302.04761) |
| [[Direct Preference Optimization Your Language Model is Secretly a Reward Model\|DPO]] | 2023 | ~4,500 | [2305.18290](https://arxiv.org/abs/2305.18290) |
| [[SimPO]] | SimPO: Simple Preference Optimization with a Reference-Free Reward | 2024 | Average log-prob as reference-free reward + target margin; beats DPO up to 6.4 AlpacaEval 2 / 7.5 Arena-Hard. NeurIPS 2024. |
| [[ORPO and KTO\|ORPO & KTO]] | Preference optimization without a reference model (or without pairs) | 2024 | ORPO: odds-ratio in monolithic SFT. KTO: prospect-theory utility from binary good/bad labels (1B–30B). Post-DPO HALO family. |
| [[DeepSeek-R1 Incentivizing Reasoning Capability in LLMs via Reinforcement Learning\|DeepSeek-R1]] | 2025 | ~8,000 | [2501.12948](https://arxiv.org/abs/2501.12948) |
| [[Multi-Environment_RLVR_Training|Multi-Environment RLVR Training]] | 2025 | — | Technical report ([2512.20856](https://arxiv.org/abs/2512.20856)) |
| [[VinePPO]] | 2024 | — | [2410.01679](https://arxiv.org/abs/2410.01679) |
| [[EAPO]] | 2026 | — | [2606.30420](https://arxiv.org/abs/2606.30420) |
| [[Speculative Chain-of-Thought\|Speculative Chain-of-Thought (SCoT)]] | 2025 | — | [2504.19095](https://arxiv.org/abs/2504.19095) |
| [[Sparrow]] | 2026 | — | [2606.08446](https://arxiv.org/abs/2606.08446) |
| [[On the Direction of RLVR Updates]] | 2026 | — | [2603.22117](https://arxiv.org/abs/2603.22117) |
| [[ConSPO]] | 2026 | — | [2605.12969](https://arxiv.org/abs/2605.12969) |
| [[s1-Simple-Test-Time-Scaling\|s1]] | 2025 | — | [2501.19393](https://arxiv.org/abs/2501.19393) |
| [[Kimi-k1.5\|Kimi k1.5]] | 2025 | — | [2501.12599](https://arxiv.org/abs/2501.12599) |
| [[Absolute-Zero\|Absolute Zero]] | 2025 | — | [2505.03335](https://arxiv.org/abs/2505.03335) |
| [[Long-Horizon-Tasks\|Long-Horizon Tasks]] | 2026 | — | [2605.02572](https://arxiv.org/abs/2605.02572) |
| [[Nabla-Reasoner\|∇-Reasoner]] | 2026 | — | [2603.04948](https://arxiv.org/abs/2603.04948) |
| [[Deep-Thinking-Tokens\|Think Deep, Not Just Long]] | 2026 | — | [2602.13517](https://arxiv.org/abs/2602.13517) |
| [[Skill-Entropy\|Skill Entropy / Skill²-Bench]] | 2026 | — | [2608.05139](https://arxiv.org/abs/2608.05139) |

**Tags:** `reasoning` `rlhf` `alignment` `chain-of-thought` `credit-assignment` `rlvr` `experience-replay` `speculative-decoding` `sparse-attention` `tool-use` `contrastive-learning`

---

## 🔁 Looped Transformers & Recurrent Depth

Reuse a shared block of layers across multiple iterations instead of stacking more unique layers — depth becomes a dial (turned at training time or, better, at inference time) rather than a fixed architectural choice. An emerging 2025–2026 cluster asking whether "loop the layers" beats "add more of them" for both reasoning quality and compute efficiency.

| Note | Paper | Year | TL;DR |
|---|---|---|---|
| [[Recurrent-Depth-Reasoning\|Scaling up Test-Time Compute with Latent Reasoning (Huginn)]] | Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach | 2025 | Loops a recurrent Transformer core to arbitrary depth at *inference time* — a reasoning dial with no CoT training data required. 3.5B model improves reasoning benchmarks up to the compute equivalent of 50B params; gets adaptive compute, self-speculative decoding, and KV-cache sharing for free. NeurIPS 2025. |
| [[LOTUS]] | Bridging the Gap Between Latent and Explicit Reasoning with Looped Transformers | 2026 | Latent CoT falls further behind explicit CoT past 1B params — LOTUS fixes this by looping Transformer blocks and supervising K parallel latent positions against gold CoT-step tokens. First latent-CoT method to match explicit CoT at 3B scale, with 2.5–6.9× lower thought-phase latency. |
| [[SMELT]] | SMELT: Scaling Laws for Compute-Matched MoE Looped Transformers | 2026 | Prior looped-Transformer comparisons secretly gave the looped model extra FLOPs. SMELT loops the middle half of an MoE Transformer's layers twice under exact FLOPs/params/KV-cache parity with an unlooped baseline, still saving 6.8–18.0% of training FLOPs on the compute-optimal frontier — by reducing attention-sink waste. |
| [[STARS-Stable-Looped-LMs\|STARS]] | Stabilizing Recurrent Dynamics for Test-Time Scalable Latent Reasoning in Looped Language Models | 2026 | Looped LMs often peak at some iteration depth then collapse. STARS regularizes the loop's Jacobian spectral radius (plus random loop sampling) so latent states converge to stable fixed points, giving reliable test-time scaling and milder degradation on math reasoning. ICML 2026. |

**Tags:** `looped-transformer` `recurrent-depth` `latent-reasoning` `test-time-compute` `mixture-of-experts` `scaling-laws` `attention-sinks`

---

## 🌍 World Models & World-Action Models

Models that learn a predictive representation of an environment, used either to plan or to train a policy "in imagination":

| Paper | Year | Citations | arXiv |
|-------|------|-----------|-------|
| [[World Models]] | 2018 | — | [1803.10122](https://arxiv.org/abs/1803.10122) |
| [[IRIS]] | 2022 | — | [2209.00588](https://arxiv.org/abs/2209.00588) |
| [[DreamerV3]] | 2023 | — | [2301.04104](https://arxiv.org/abs/2301.04104) |
| [[GAIA-1]] | 2023 | — | [2309.17080](https://arxiv.org/abs/2309.17080) |
| [[DIAMOND]] | 2024 | — | [2405.12399](https://arxiv.org/abs/2405.12399) |
| [[V-JEPA 1]] | 2024 | — | [2404.08471](https://arxiv.org/abs/2404.08471) |
| [[GameNGen]] | 2024 | — | [2408.14837](https://arxiv.org/abs/2408.14837) |
| [[GAIA-2]] | 2025 | — | [2503.20523](https://arxiv.org/abs/2503.20523) |
| [[V-JEPA 2]] | 2025 | — | [2506.09985](https://arxiv.org/abs/2506.09985) |
| [[Dreamer 4]] | 2025 | — | [2509.24527](https://arxiv.org/abs/2509.24527) |
| [[World-Model-Landscape\|The World Model Landscape (2019-2026)]] | 2026 | — | Industry report (BVP) |

*(More entries to be added as DreamerV3, IRIS, DIAMOND, and Loop-OWM are verified and added.)*

**Tags:** `world-models` `reinforcement-learning` `generative-models` `planning`

---

## 📚 Retrieval-Augmented Generation

Grounding LLMs in external, updatable, citable text instead of relying purely on facts baked into weights.

| Note | Paper | Year | TL;DR |
|---|---|---|---|
| [[RAG]] | Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks | 2020 | Combines a pretrained generator (parametric memory) with a dense Wikipedia vector index (non-parametric memory) retrieved at inference; set SOTA on open-domain QA and produced more factual text than a parametric-only baseline. |
| [[RETRO]] | Improving Language Models by Retrieving from Trillions of Tokens | 2021 | Retrieves nearest-neighbor chunks from a frozen 2T-token database via BERT embeddings + ScaNN, integrated through Chunked Cross-Attention; 7.5B RETRO matches GPT-3 (175B) on the Pile with 25x fewer parameters. |
| [[Lost-in-the-Middle\|Lost in the Middle]] | Lost in the Middle: How Language Models Use Long Contexts | 2023 | U-shaped accuracy curve — LMs use info best at the start/end of context, worst in the middle, even for long-context-specialized models. A key practical constraint on RAG system design. |
| [[Self-RAG]] | Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection | 2023 | Trains one LM to decide on its own when to retrieve and to critique its own retrieved passages and generated output via learned reflection tokens — outperforms ChatGPT/retrieval-augmented Llama2-chat with only 7B/13B params. |
| [[RAPTOR]] | RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval | 2024 | Recursively clusters and summarizes text chunks into a multi-level tree, retrieving from all abstraction levels at once; +20pp QuALITY accuracy with GPT-4 retrieval. |
| [[GraphRAG]] | From Local to Global: A Graph RAG Approach to Query-Focused Summarization | 2024 | Entity KG + community summaries + map-reduce answers global corpus questions that chunk RAG cannot. Better comprehensiveness/diversity on ~1M-token sets. |
| [[HippoRAG]] | HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models | 2024 | KG + Personalized PageRank for one-step multi-hop RAG. Up to +20% over SOTA; IRCoT-level quality 10–30× cheaper. NeurIPS 2024. |
| [[Agentic-RAG-Survey\|Agentic Retrieval-Augmented Generation]] | Agentic Retrieval-Augmented Generation: A Survey on Agentic RAG | 2025 | Classic RAG retrieves once, generates once — a static workflow. Agentic RAG embeds autonomous agents (reflection, planning, tool use, multi-agent collaboration) into the pipeline so retrieval strategy is decided dynamically; proposes a taxonomy along agent cardinality, control structure, autonomy, and knowledge representation. |

**Tags:** `retrieval` `rag` `long-context` `hierarchical-summarization` `self-reflection` `non-parametric-memory` `agents` `agentic-workflows`

---

## 🤖 LLM Agents

Architectures that give an LLM memory, self-critique, or a persistent role across many steps or a simulated environment.

| Note | Paper | Year | TL;DR |
|---|---|---|---|
| [[Generative-Agents\|Generative Agents]] | Generative Agents: Interactive Simulacra of Human Behavior | 2023 | 25 LLM agents with a memory stream, retrieval (recency+importance+relevance), reflection, and planning produce emergent believable social behavior (e.g. a spontaneous, word-of-mouth Valentine's Day party). |
| [[Reflexion]] | Reflexion: Language Agents with Verbal Reinforcement Learning | 2023 | Agent improves within a task via natural-language self-critique stored in memory (no gradient updates) — 91% HumanEval pass@1 vs. 80% GPT-4 baseline, 97% vs. 75% AlfWorld success rate. |
| [[LLM-Agent-Memory-Survey\|Memory for Autonomous LLM Agents]] | Memory for Autonomous LLM Agents: Mechanisms, Evaluation, and Emerging Frontiers | 2026 | Formalizes agent memory as a write-manage-read loop with a taxonomy (temporal scope, representational substrate, control policy) and five mechanism families — context-resident compression, retrieval-augmented stores, reflective self-improvement, hierarchical virtual context, policy-learned management. |
| [[Agentic-Memory-AgeMem\|Agentic Memory (AgeMem)]] | Agentic Memory: Learning Unified Long-Term and Short-Term Memory Management for LLM Agents | 2026 | Exposes memory operations as tool-based actions inside the agent's own action space instead of an external heuristic controller; trains the unified LTM/STM policy with a three-stage progressive GRPO curriculum to handle sparse, delayed memory-action rewards. |

**Tags:** `agents` `memory` `reflection` `simulation` `verbal-reinforcement-learning` `survey` `reinforcement-learning` `grpo`

---

## 🔧 Fine-tuning & Alignment

Parameter-efficient fine-tuning and alignment techniques.

| Paper | Year | Citations | arXiv |
|-------|------|-----------|-------|
| [[LoRA Low-Rank Adaptation of Large Language Models\|LoRA]] | 2021 | ~12,000 | [2106.09685](https://arxiv.org/abs/2106.09685) |
| [[FLAN]] | 2021 | — | [2109.01652](https://arxiv.org/abs/2109.01652) |
| [[RLHF\|InstructGPT / RLHF]] | 2022 | ~8,500 | [2203.02155](https://arxiv.org/abs/2203.02155) |
| [[Self-Instruct]] | 2022 | — | [2212.10560](https://arxiv.org/abs/2212.10560) |
| [[Direct Preference Optimization Your Language Model is Secretly a Reward Model\|DPO]] | 2023 | ~4,500 | [2305.18290](https://arxiv.org/abs/2305.18290) |
| [[Ministral 3]] | 2026 | — | [2601.08584](https://arxiv.org/abs/2601.08584) |
| [[LoRA-X]] | 2025 | — | [2501.16559](https://arxiv.org/abs/2501.16559) |
| [[Cross-LoRA]] | 2025 | — | [2508.05232](https://arxiv.org/abs/2508.05232) |
| [[OLoRA]] | 2024 | — | [2406.01775](https://arxiv.org/abs/2406.01775) |
| [[Adapters Selector]] | 2025 | — | [COLING 2025](https://aclanthology.org/2025.coling-main.40) |
| [[Time-Varying LoRA]] | 2024 | — | [NeurIPS 2024](https://openreview.net/forum?id=SgODU2mx9T) |

**Tags:** `fine-tuning` `alignment` `parameter-efficient` `rlhf` `distillation` `instruction-tuning` `zero-shot` `bootstrapping`

---

## 🌐 Frontier Model Families

Technical reports of major model families (2024–2025).

| Paper | Year | Citations | arXiv |
|-------|------|-----------|-------|
| [[The Llama 3 Herd of Models\|LLaMA 3]] | 2024 | ~15,000 | [2407.21783](https://arxiv.org/abs/2407.21783) |
| [[DeepSeek-V3 Technical Report\|DeepSeek-V3]] | 2024 | ~3,000 | [2412.19437](https://arxiv.org/abs/2412.19437) |
| [[DeepSeek-R1 Incentivizing Reasoning Capability in LLMs via Reinforcement Learning\|DeepSeek-R1]] | 2025 | ~8,000 | [2501.12948](https://arxiv.org/abs/2501.12948) |
| [[Qwen3 Technical Report\|Qwen3]] | 2025 | ~500 | [2505.09388](https://arxiv.org/abs/2505.09388) |
| [[Kimi K2]] | 2025 | — | [2507.20534](https://arxiv.org/abs/2507.20534) |
| [[Kimi-K3\|Kimi K3]] | 2026 | — | [2607.24653](https://arxiv.org/abs/2607.24653) |
| [[Nemotron-3]] | 2025 | 14 | [2512.20856](https://arxiv.org/abs/2512.20856) |
| [[Nemotron_3_Super]] | 2026 | — | [2604.12374](https://arxiv.org/abs/2604.12374) |
| [[Nemotron_3_Ultra]] | 2026 | — | Technical report (no arXiv) |
| [[MAI-Thinking-1]] | 2026 | Microsoft | Technical report (no arXiv) |
| [[GLM-5]] | 2026 | — | [2602.15763](https://arxiv.org/abs/2602.15763) |
| [[OLMoE]] | 2024 | — | [2409.02060](https://arxiv.org/abs/2409.02060) |
| [[Step 3.5 Flash]] | 2026 | — | [2602.10604](https://arxiv.org/abs/2602.10604) |

**Tags:** `llm` `foundational` `scaling` `open-source` `agentic` `moe` `sliding-window-attention` `multi-token-prediction`

---

## 👁️ Vision-Language Models

Models and techniques connecting vision encoders to large language models.

| Paper | Year | Citations | arXiv |
|-------|------|-----------|-------|
| [[MiniGPT-4]] | 2023 | — | [2304.10592](https://arxiv.org/abs/2304.10592) |
| [[LLaVA-1.5]] | 2023 | — | [2310.03744](https://arxiv.org/abs/2310.03744) |
| [[VL-JEPA]] | 2025 | — | [2512.10942](https://arxiv.org/abs/2512.10942) |

**Tags:** `vision-language` `multimodal` `instruction-tuning` `jepa` `self-supervised` `embeddings`

---

## Reading Order

**If you're new:** [[Transformer]] → [[LLaMA 2]] → [[Mixture-of-Experts]] → [[Mamba]] → [[Nemotron-3]]

**If you care about efficiency:** [[S4]] → [[Mamba]] → [[Transformers Are SSMs]] → [[xLSTM]] → [[RWKV]] → [[RetNet]] → [[Griffin]]

**If you're deploying:** [[Flash Attention]] → [[FlashAttention-2]] → [[FlashAttention-3]] → [[KV Cache Optimization]] → [[Medusa]] → [[EAGLE]] → [[Speculative Decoding]]

**If you want the math:** [[Transformer]] (attention) → [[S4]] (SSM, HiPPO, Cauchy kernel) → [[Mamba]] (selectivity) → [[Transformers Are SSMs]] (semiseparable matrices, SSD) → [[xLSTM]] (exponential gating + matrix memory)

**If you care about alignment:** [[RLHF]] → [[Direct Preference Optimization Your Language Model is Secretly a Reward Model|DPO]] → [[DeepSeek-R1 Incentivizing Reasoning Capability in LLMs via Reinforcement Learning|DeepSeek-R1]]

**If you care about fine-tuning:** [[LoRA Low-Rank Adaptation of Large Language Models|LoRA]] → [[RLHF]] → [[Direct Preference Optimization Your Language Model is Secretly a Reward Model|DPO]]

**If you care about bytes (no tokenizer):** [[MegaByte]] → [[Byte Latent Transformer]] → [[BPE_Tokenization]] (what you are leaving behind)

**If you care about memory at test time:** [[Mamba]] → [[xLSTM]] → [[Titans]]

**If you care about silicon:** [[Hardware Acceleration for Neural Networks]] → [[Flash Attention]] → [[FlashAttention-2]] → [[FlashAttention-3]] → [[KV Cache Optimization]] → [[Hardware-Aware Scan]]

**If you want to understand the linear-RNN family:** [[S4]] → [[RWKV]] → [[RetNet]] → [[Griffin]] → [[Mamba]] → [[Transformers Are SSMs]]
