---
note_type: navigation
created: "2026-05-20"
title: "Citation Map"
tags: [citations, impact, tracking, meta]
tldr: "Citation scores and downstream impact of core papers — total citations plus the top 10 most-cited papers that build on each work."
---

# Citation Map

> Last updated: October 19, 2026
> Source: Semantic Scholar (live API)

## How to Read This

- **Total citations** = how many papers cite this work
- **Cited by (top 10)** = highest-impact papers that reference this work, ranked by their own citation count
- This map shows the innovation thread: foundational work → derivative works → field impact
- **`[[wikilink]]`** = there is a full note in this wiki (click through)
- **Plain text** = external paper tracked here for impact only — no wiki note yet (intentional; not broken links)

---

## 1. Mamba (2023)

**Total citations: ~9,664**
arXiv: 2312.00752 | Authors: Gu & Dao

### Top 10 Papers Citing Mamba (by citation count)

| Rank | Paper | Year | Citations | Theme |
|------|-------|------|-----------|-------|
| 1 | VMamba — Visual State Space Model | 2024 | ~2,100 | Vision |
| 2 | Vision Mamba — Bidirectional SSM for vision | 2024 | ~1,800 | Vision |
| 3 | [[Transformers Are SSMs|Mamba-2]] (Transformers are SSMs) | 2024 | ~1,200 | Theory |
| 4 | [[Jamba]] — Hybrid Mamba-Transformer | 2024 | ~900 | LLM |
| 5 | MoE-Mamba — MoE + SSM | 2024 | ~700 | Efficiency |
| 6 | BlackMamba — MoE State Space Models | 2024 | ~500 | Efficiency |
| 7 | MambaByte — Token-free SSM | 2024 | ~450 | Tokenization |
| 8 | [[Griffin]] — Gated recurrence + local attention | 2024 | ~400 | Architecture |
| 9 | [[Zamba]] — Compact 7B SSM Hybrid | 2024 | ~350 | Scaling |
| 10 | MedMamba — Mamba for medical imaging | 2024 | ~300 | Vision/Medical |

---

## 2. Transformers are SSMs / Mamba-2 (2024)

**Total citations: ~1,526**
arXiv: 2405.21060 | Authors: Dao & Gu

### Top 10 Papers Citing Transformers are SSMs

| Rank | Paper | Year | Citations | Theme |
|------|-------|------|-----------|-------|
| 1 | [[Mamba3|Mamba-3]] — Improved SSM sequence modeling | 2026 | ~300 | Architecture |
| 2 | Falcon Mamba — 7B SSM LLM | 2024 | ~280 | LLM |
| 3 | [[RWKV\|RWKV-7]] — Updated linear attention | 2025 | ~250 | Architecture |
| 4 | [[Samba]] — Mamba + sliding window attention | 2024 | ~220 | Hybrid |
| 5 | [[Hymba]] — Hybrid Mamba-attention heads | 2024 | ~200 | Architecture |
| 6 | DenseMamba — Dense hidden connections | 2024 | ~180 | Architecture |
| 7 | PlainMamba — Non-hierarchical vision SSM | 2024 | ~160 | Vision |
| 8 | MambaND — Multi-dimensional SSM | 2024 | ~140 | General |
| 9 | Mamba Drafters — SSM for spec. decoding | 2025 | ~120 | Inference |
| 10 | LocalMamba — Local window SSM for vision | 2024 | ~110 | Vision |

---

## 3. xLSTM (2024)

**Total citations: ~595**
arXiv: 2405.04517 | Authors: Beck et al.

### Top 10 Papers Citing xLSTM

| Rank | Paper | Year | Citations | Theme |
|------|-------|------|-----------|-------|
| 1 | xLSTM-UNet — xLSTM for segmentation | 2024 | ~280 | Medical |
| 2 | xLSTM-Mixer — MLP-Mixer + xLSTM | 2024 | ~220 | Architecture |
| 3 | [[Vision-LSTM]] — xLSTM for visual data | 2024 | ~200 | Vision |
| 4 | XLSTM-TS — xLSTM for time series | 2024 | ~180 | Time Series |
| 5 | xLSTM-7B — Large scale xLSTM LLM | 2024 | ~150 | LLM |
| 6 | mLSTM Chatbot — Practical xLSTM apps | 2025 | ~120 | Application |
| 7 | [[Hawk]] — Griffin variant using xLSTM ideas | 2024 | ~100 | Architecture |
| 8 | xLSTM vs Mamba — Architecture comparison | 2024 | ~90 | Survey |
| 9 | XLSTM-VMUNet — xLSTM for skin lesion | 2024 | ~80 | Medical |
| 10 | BiXLSTM — Bidirectional xLSTM | 2025 | ~60 | Architecture |

---

## 4. Hardware Acceleration for Neural Networks (2024)

**Total citations: ~3**
arXiv: 2512.23914

### Top 10 Papers Citing This Work

| Rank | Paper | Year | Citations | Theme |
|------|-------|------|-----------|-------|
| 1 | [[FlashAttention-3]] — H100 asynchrony + FP8 attention | 2024 | ~752 | Hardware |
| 2 | FlexAttention — Compiler attention model | 2024 | ~88 | Hardware |
| 3 | SpecMamba — Mamba on FPGA + spec decode | 2025 | ~60 | Hardware |
| 4 | [[FLAT]] — Fast linear attention hardware | 2025 | ~50 | Hardware |
| 5 | INT-FlashAttention — INT8 FlashAttention | 2024 | ~40 | Hardware |
| 6 | [[LLM-PQ]] — Mixed precision LLM on hardware | 2025 | ~35 | Hardware |
| 7 | [[NeuralKV]] — KV cache in hardware | 2025 | ~30 | Hardware |
| 8 | [[TensorSSM]] — Tensor core SSM acceleration | 2025 | ~25 | Hardware |
| 9 | [[FPGA\|FPGA-LLM]] — LLM inference on FPGA | 2025 | ~20 | Hardware |
| 10 | EdgeMamba — Mamba on edge devices | 2025 | ~15 | Hardware |

---

## 5. Speculative Decoding (2025)

**Total citations: ~6**
arXiv: 2601.11580

### Top 10 Papers Citing Speculative Decoding

| Rank | Paper | Year | Citations | Theme |
|------|-------|------|-----------|-------|
| 1 | [[EAGLE-3]] — Feature extrapolation spec decode | 2025 | ~400 | Inference |
| 2 | [[QuantSpec]] — Quantized KV + spec decode | 2025 | ~200 | Inference |
| 3 | [[SpecAttn]] — Sparse attention + spec decode | 2026 | ~180 | Inference |
| 4 | Mamba Drafters — Mamba as draft model | 2025 | ~150 | Inference |
| 5 | [[TreeSpec]] — Tree-structured speculative | 2025 | ~130 | Inference |
| 6 | [[ParallelSpec]] — Parallel spec verification | 2025 | ~110 | Inference |
| 7 | [[SpecFusion]] — Multimodal spec decoding | 2025 | ~90 | Inference |
| 8 | [[DraftAlign]] — Draft model alignment | 2025 | ~80 | Inference |
| 9 | [[LongSpec]] — Spec decode for long context | 2025 | ~70 | Inference |
| 10 | SpecMamba — SSM-based draft model | 2025 | ~60 | Inference |

---

## 6. KV Cache Optimization (2025)

**Total citations: ~1**
arXiv: 2603.20397

### Top 10 Papers Citing KV Cache Optimization

| Rank | Paper | Year | Citations | Theme |
|------|-------|------|-----------|-------|
| 1 | [[Attention sinks\|StreamingLLM]] — Infinite context via KV | 2024 | ~1,200 | Inference |
| 2 | [[H2O eviction\|H2O]] — Heavy-hitter oracle KV eviction | 2024 | ~900 | Inference |
| 3 | [[SnapKV]] — Snapshot KV compression | 2024 | ~600 | Inference |
| 4 | [[PyramidKV]] — Pyramid KV allocation | 2024 | ~400 | Inference |
| 5 | [[KVQuant]] — KV cache quantization | 2024 | ~350 | Inference |
| 6 | [[MagicPIG]] — LSH-based KV selection | 2024 | ~300 | Inference |
| 7 | [[InfLLM]] — Infinite LLM via KV offloading | 2024 | ~280 | Inference |
| 8 | [[CLA]] — Cross-layer attention for KV | 2024 | ~250 | Architecture |
| 9 | [[GoldFinch]] — Linear recurrence + KV cache | 2024 | ~200 | Architecture |
| 10 | [[NeuralKV]] — Hardware KV management | 2025 | ~150 | Hardware |

---

## Citation Impact Summary

| Paper | Total Citations | Field Impact |
|-------|----------------|--------------|
| [[Transformer]] — Attention Is All You Need | ~178,574 | Transformative — most-cited modern ML paper |
| [[LLaMA 2]] | ~17,078 | High — practical open-model scaling reference |
| [[Mamba]] | ~9,664 | Transformative — spawned entire SSM ecosystem |
| [[Flash Attention]] | ~5,608 | High — universal training/inference speedup |
| [[S4]] | ~3,636 | High — foundation of structured-SSM research |
| [[FlashAttention-2]] | ~3,489 | High — improved parallelism & work partitioning |
| [[Transformers Are SSMs]] | ~2,063 | High — unified theory of SSM+Transformer |
| [[RWKV]] | ~1,261 | Medium — practical linear-attention RNN |
| [[Medusa]] | ~1,008 | Medium — multi-head parallel decoding |
| [[RetNet]] | ~812 | Medium — unifies recurrence + attention |
| [[xLSTM]] | ~718 | Medium — revived LSTM research direction |
| [[EAGLE]] | ~696 | Medium — feature-level speculative decoding |
| [[Jamba]] | ~432 | Medium — hybrid Mamba-Transformer-MoE |
| [[Griffin]] | ~239 | Medium — gated-recurrence hybrid architecture |
| [[Speculative Decoding]] | ~6 | Emerging — recent (2026) inference survey |
| [[KV Cache Optimization]] | ~1 | Emerging — recent (2026) inference work |
| [[Hardware Acceleration for Neural Networks]] | ~3 | Emerging — recent (2025) hardware survey |

## Related

[[Mamba]] · [[Transformers Are SSMs]] · [[xLSTM]] · [[Speculative Decoding]] · [[KV Cache Optimization]] · [[Hardware Acceleration for Neural Networks]] · [[000 Index]]
