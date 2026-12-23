---
note_type: paper
created: "2026-12-23"
title: "Native Sparse DeltaNet: Scaling Recurrent State via Hardware-Aligned Paging"
authors: "Lele Yang, Muxi Diao, Zhonghao Yan, Jiankang Chen, Bin Wen, Tingting Gao, Wentao Zhang, Kongming Liang, Zhanyu Ma, Weiran Xu"
year: 2026
arxiv: "2612.30355"
citation_count: 0
tags: [linear-attention, deltanet, long-context, sparse-memory, hardware, inference]
tldr: "Native Sparse DeltaNet pages recurrent memory in 4 KiB blocks, improving 64K RULER accuracy from 20.9% to 53.0%, accelerating block-sparse training 5.9×, and cutting GPU memory by up to 85%."
aliases: [Native Sparse DeltaNet, NSD]
theme: ssm
---

# Native Sparse DeltaNet

> Lele Yang, Muxi Diao, et al., 2026 (arXiv:2612.30355)

## The Problem

[[DeltaNet]] and its gated descendants compress the entire prefix into a fixed-size recurrent state. That makes decoding linear-time with bounded state memory, but the dense state has limited associative capacity: facts written long ago can be overwritten or interfere with newer associations.

Sparse recurrent memory expands capacity by addressing only a subset of state rows per token. The algorithm avoids proportional per-token computation, but independently addressed rows produce scattered memory accesses. A theoretically sparse update can therefore remain hostile to GPUs and host-memory transfers.

## The Idea

Make the **memory page**, rather than the individual row, the unit of sparse recurrence. Native Sparse DeltaNet (NSD) groups contiguous state rows into **4 KiB matrix pages** aligned with operating-system pages. One address selects a page, while a learned within-page direction determines how its rows contribute to the readout and share the same residual update.

NSD places one sparse layer after every three local KDA layers and divides memory into two tables:

- **Pretrained memory** is read-only at inference and shared across sessions.
- **Session memory** starts empty, has zero decay, and uses copy-on-write pages for request-specific updates.

This separates durable pretrained associations from information acquired during one conversation.

## How It Works

### Residual-gated writes

The local KDA branch first predicts a value from its dense state. Its prediction residual controls whether the sparse branch writes: information the local model cannot predict is worth storing. A separate session residual determines the correction applied to selected pages. If the session memory already predicts the value, its update is small.

The default training setup targets writes on **20% of tokens**. The paper's analysis predicts that, at fixed mean write strength, doubling memory rows or halving the write rate doubles the effective memory horizon.

### Exact sparse training and paged inference

Selected pages jointly predict a value before any page changes, then receive weighted copies of one residual. This makes the result independent of page-update order. An exact block-sparse WY formulation exposes parallel chunkwise training while preserving the recurrence.

At inference, page alignment avoids transferring fragments across many unrelated operating-system pages. Static pretrained pages remain shared on the GPU, while private session pages can reside on the host and be read directly by the GPU.

## Key Results

| Setting | Reported result |
|---|---:|
| 64K RULER, 1.3B model pretrained at 4K | Mean answer-token accuracy **20.9% → 53.0%** over 3:1 KDA + Full GQA |
| PG19 at 64K | Perplexity **44.99 → 40.52** |
| Block-sparse WY training | **5.9×** faster from 4 KiB-aligned paging |
| Single-needle retrieval, 128K → 10M tokens | Peak GPU memory stays at **10.56 GiB** |
| Host-resident session decoding | Up to **85%** less GPU memory with over **96%** of GPU throughput |
| 0.13B and 0.4B evaluations | Highest mean zero-shot accuracy across ten benchmarks |

## Limitations

- The largest reported model is **1.3B**, so frontier-scale quality and systems behavior remain unverified.
- The 64K result tests extrapolation from 4K-token pretraining; it should not be read as equivalent to native long-context training.
- Host-resident decoding depends on sustained host-to-device bandwidth and sparse write rates; dense attention may still be preferable when exact full-context access is required.
- Write admission balances memory horizon against how much new information is stored, so its threshold is part of the quality-performance trade-off.

## Why It Matters

NSD connects two usually separate design problems: expanding associative recall and making sparse memory physically efficient. It gives the wiki a concrete example where paging, residual-gated writes, and session disaggregation matter as much as the recurrent update equation. It also links long-context architecture to the same host-memory constraints found in [[KV offloading]].

## See Also

[[DeltaNet]] · [[Gated-DeltaNet-2]] · [[Kimi Delta Attention AMX CPU Inference]] · [[Linear attention]] · [[Long-Horizon-Tasks]] · [[Memory hierarchy]] · [[Paged attention]] · [[KV offloading]] · [[GPU]]
