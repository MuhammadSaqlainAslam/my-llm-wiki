---
created: "2026-12-29"
title: "The 2KB Token: Attending Directly to a Shared Cross-Layer KV Cache"
note_type: paper
authors: "Lucian Bicsi"
year: 2026
arxiv: "2612.40502"
citation_count: 0
tags: [kv-cache, compression, inference, long-context, quantization, triton]
tldr: "KVBits compresses all layers of a token into one shared 2 KB int4 code, retaining 98.8–99.3% of bf16 LongBench accuracy while enabling 21–32× larger batches and 2.0–5.25× higher peak throughput on one L4."
aliases: [The 2KB Token, KVBits]
theme: inference
---

# The 2KB Token

> Lucian Bicsi, 2026 (arXiv:2612.40502)

## The Problem

Long-context decoding is limited by [[KV Cache]] capacity and bandwidth. Qwen3-4B stores roughly **147 KB of keys and values per token** in bf16, so a 24 GB GPU fits only four concurrent 32K sequences. Per-layer quantization leaves cross-layer redundancy untouched, while eviction loses information that later queries may need.

Cross-layer compression alone is insufficient: reconstructing every layer's K/V before attention adds latency and can make a smaller cache slower to read.

## The Idea

Store every older token as one **2,048-byte int4 code shared across all layers**, then attend directly in code space without reconstructing bf16 keys or values.

KVBits combines:

- A shared global code block plus depth-local cyclic sectors, so each layer reads only part of the code.
- Folded linear projections that evaluate scores and values directly from codes in a fused Triton kernel.
- Offline **KL healing**, training only the encoder and decoder while model weights remain frozen.
- Four exact sink tokens and a 128-token exact recent window alongside the coded cache.

## How It Works

Dense code-space attention would scan the 2 KB code twice per layer, eliminating the bandwidth advantage. KVBits instead gives each layer a small shared block and a depth-local ring-buffer sector, reducing per-layer traffic to **1.5 KB/token**, **2.67× below bf16**.

For scores, the query is projected into code space once and evaluated against coded tokens. For values, attention weights average the codes before one output projection. No full K/V tensors are materialized.

KL healing uses repeated passages and long-range position jumps to preserve free-running copy behavior, rather than optimizing reconstruction error alone.

## Key Results

- Retains **98.8–99.3%** of exact bf16 accuracy on eight LongBench tasks across Qwen3-4B and Llama-3.1-8B-Instruct.
- Matches bf16 on 32K RULER needle retrieval; combining with SnapKV reaches **1 KB/token (144×)** without an additional measured accuracy drop.
- On one 24 GB L4, serves **64 concurrent 32K Qwen3-4B sequences** or **32 Llama-3.1-8B sequences**, over one million cached tokens in each case.
- Delivers **2.0–5.25×** peak serving throughput and **7.9–9.0×** faster attention than reconstructing K/V at the same cache footprint.

## Limitations

- The codec adds fixed parameters: **453.8 MB on Qwen3-4B** and **403.4 MB on Llama-3.1-8B**, repaid after roughly 3,100 cached tokens.
- Accuracy is scoped to the healed position horizon; new horizons require offline adaptation.
- Reported systems results center on 0.6B–8B GQA models and one L4 GPU. Testing larger models and reasoning traces remains future work.
- Prefill still performs exact attention, so the principal decode-time advantage appears during long-context generation and batched serving.

## Why It Matters

KVBits shows that extreme compression and decode speed can coexist when the kernel consumes the compressed representation directly. It complements [[KVQuant]], [[SnapKV]], and [[CLA]] by sharing information across depth and making memory layout part of the attention algorithm.

## See Also

[[KV Cache]] · [[KV Cache Optimization]] · [[KVQuant]] · [[SnapKV]] · [[CLA]] · [[Cache compression]] · [[GQA]] · [[HBM]] · [[Flash Attention]]
