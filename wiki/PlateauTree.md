---
created: "2026-12-29"
title: "PlateauTree: Hardware-Tile-Aligned Draft-Tree Speculative Decoding on Ascend NPUs"
note_type: paper
authors: "Ahmet Emin Yetkin, Huang Zijun, Li Jinxi"
year: 2026
arxiv: "2612.40521"
citation_count: 0
tags: [speculative-decoding, npu, hardware, inference, tree-decoding, gated-deltanet]
tldr: "PlateauTree aligns draft-tree budgets with Ascend NPU tile plateaus and recurrent-state constraints, cutting replay HBM by up to 63.8× and improving end-to-end throughput by up to 15.7% over strong linear baselines."
aliases: [PlateauTree]
theme: hardware
---

# PlateauTree

> Ahmet Emin Yetkin, Huang Zijun, Li Jinxi, 2026 (arXiv:2612.40521)

## The Problem

Draft trees can recover candidates that linear chains reject, but production accelerator graphs make those gains difficult to realize. Uniform tree expansion crosses matrix-tile performance cliffs, increases MoE expert fanout, conflicts with paged-KV and recurrent-state updates, and can require tens of gigabytes for state snapshots.

A larger tree is therefore not automatically a faster tree. The useful budget depends on hardware tiles, model architecture, batch, and verification state.

## The Idea

Build trees only up to calibrated hardware plateaus and keep verification graph-safe. PlateauTree is a training-free runtime in `vllm-ascend` that combines:

- Confidence-gated **Comb trees** aligned to matrix-tile boundaries.
- Read-only Split-KV FAV3 attention and a single-launch KV commit that avoids rejected-cache writes.
- Ragged GDN tree verification entirely inside on-chip Unified Buffer.
- One fused Triton kernel for dynamic Markov tree construction.
- Greedy and lossless stochastic verification, plus an automatic gate that disables trees outside the winning regime.

## How It Works

The runtime chooses a tree shape that fits static accelerator graphs and hardware tile widths, rather than maximizing candidates indiscriminately. Attention branches remain read-only until accepted KV is committed.

For recurrent models, each branch's GDN state is handled on chip, avoiding full snapshots and replaying large states through HBM. Dynamic tree selection runs on device without host synchronization.

An automatic `TREE_MODE=auto` gate falls back to the strong linear baseline when tree overhead would exceed its acceptance benefit.

## Key Results

- Cuts GDN replay HBM by up to **63.8×** compared with state snapshots.
- Runs **1.16–1.31× faster** than concurrent RecoverSSM-Tree.
- Adds up to **15.7% end-to-end throughput** across concurrency 1–16 on GDN-free Muse Glimmer 1.5 30B, including **14.9%** at concurrency 16.
- Adds up to **6.0%** on the 75%-GDN Qwen3.8-27B target.
- Evaluates dense, MoE, and sliding-window hybrid VLMs on **Ascend 950DT** without changing the vLLM scheduler.

## Limitations

- Gains are tied to Ascend tile behavior, static graphs, and the evaluated models and concurrency ranges; they do not transfer directly to GPUs.
- Tree benefits are workload-dependent, which is why the automatic fallback is necessary.
- The runtime requires specialized attention, GDN, cache-commit, and tree-builder kernels, making portability substantial engineering work.
- MoE expert fanout can eliminate the tree advantage even at batch 1.

## Why It Matters

PlateauTree turns draft-tree selection into a hardware-capacity decision. It complements [[DASH]]'s drafting objective with the serving reality that accepted tokens only matter when tree shape, state management, and kernel tile widths cooperate.

## See Also

[[Speculative Decoding]] · [[DASH]] · [[Tree attention]] · [[Gated-DeltaNet-2]] · [[NPU]] · [[HBM]] · [[Kernel fusion]] · [[vLLM]] · [[Mixture-of-Experts]]
