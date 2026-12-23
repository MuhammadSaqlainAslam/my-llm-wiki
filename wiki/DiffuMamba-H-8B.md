---
note_type: paper
created: "2026-12-23"
title: "DiffuMamba-H-8B: Efficient Diffusion Language Modeling with a Hybrid State-Space Backbone"
authors: "Vaibhav Singh, Pierre-André Noël, Torsten Scholak, Eugene Belilovsky, Oleksiy Ostapenko"
year: 2026
arxiv: "2612.36106"
citation_count: 0
tags: [diffusion, mamba, ssm, hybrid, inference, long-context]
tldr: "DiffuMamba-H-8B combines 26 bidirectional Mamba-2 layers with six attention layers, answering GSM8K 4.8× faster than LLaDA-8B and 2.5× faster than LLaDA with Fast-dLLM while retaining accuracy."
aliases: [DiffuMamba-H-8B, DiffuMamba Hybrid]
theme: ssm
---

# DiffuMamba-H-8B

> Vaibhav Singh, Pierre-André Noël, Torsten Scholak, Eugene Belilovsky, Oleksiy Ostapenko, 2026 (arXiv:2612.36106)

## The Problem

Masked diffusion language models can predict many tokens in parallel, but vanilla models such as [[LLaDA]] denoise the whole sequence at every step. That prevents an exact incremental [[KV Cache]] and makes generation increasingly expensive.

Block diffusion restores caching by completing one block at a time. With full attention, however, the cache still grows with generated length. Diffusion therefore needs both a blockwise training objective and a backbone whose state does not grow everywhere.

## The Idea

Replace most attention layers with bidirectional [[Mamba]]-2 layers while retaining a few attention layers for exact retrieval. DiffuMamba-H-8B has **32 layers: 26 recurrent layers and six attention layers**. Finished blocks remain fixed, so the recurrent layers keep only a fixed-size convolution and selective-scan state, while the six attention layers maintain the growing KV cache.

The model is trained from scratch on **1.03T tokens** with an all-blocks, three-stream block-diffusion objective that supervises every block in one forward pass.

## How It Works

### Block-causal recurrence

When block $k$ is denoised, its tokens can see clean earlier blocks and every token in block $k$, but nothing later. Attention implements this visibility with a block-causal mask.

A bidirectional Mamba-2 layer uses two scans:

- The forward scan continues from the clean prefix state into the noisy block.
- The reverse scan starts at the block boundary and stays inside that block, preventing information from future blocks leaking backward.

Restricting the reverse scan to the current block is what makes the recurrent representation cacheable.

### Inference state

Once a block is complete, it never changes. The attention layers store its keys and values; recurrent layers store only their endpoint states. Thus only **6/32 layers** carry a growing KV cache, combining exact-cache diffusion with mostly fixed-size sequence state.

## Key Results

- Outperforms LLaDA-8B-Base on most benchmarks under the authors' common protocol, using fewer than half as many training tokens.
- After supervised fine-tuning, surpasses LLaDA-8B-Instruct on all reported instruction-following, math, and code benchmarks.
- At the same confidence threshold, answers GSM8K **4.8× faster than LLaDA-8B** and **2.5× faster than LLaDA + Fast-dLLM**, with higher accuracy than both.
- From 1K to 128K generated tokens, sustains high throughput while full-attention diffusion baselines slow substantially or exhaust memory.

Throughput measurements use one H100 at batch 1; the long-generation analysis also reports batch sweeps.

## Limitations

- The instruction-tuned model uses supervised fine-tuning only, without preference optimization or reinforcement learning.
- The LLaDA comparison changes data, objective, context length, and exact parameter count together, so it does not isolate the hybrid backbone's contribution.
- The three-stream objective costs about **2.7× the FLOPs per token** of a single-stream model; the authors do not claim matched-FLOPs superiority.
- The objective, hybrid layout, and data mix were not ablated independently at 8B, and some benchmark subsets and code evaluations are noisy.

## Why It Matters

DiffuMamba-H-8B connects the wiki's diffusion and state-space threads: parallel denoising supplies generation flexibility, block causality supplies exact caching, and recurrent layers bound most of the decoding state. It is a concrete alternative to solving diffusion serving solely with larger attention caches.

## See Also

[[LLaDA]] · [[Mamba]] · [[Transformers Are SSMs]] · [[State Space Model]] · [[GQA]] · [[KV Cache]] · [[Decode phase]] · [[Long-Horizon-Tasks]]
