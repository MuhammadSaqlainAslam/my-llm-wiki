---
note_type: paper
created: "2026-12-23"
title: "Architecture-aware Kimi Delta Attention Inference on AMX CPUs"
authors: "Yukun Zhou, Yiming Qiao, Guangxin He"
year: 2026
arxiv: "2612.12960"
citation_count: 0
tags: [hardware, cpu, inference, linear-attention, prefill, decode-phase, kernel-fusion]
tldr: "Redesigning Kimi Delta Attention kernels around whole-head locality in private CPU L2 caches delivers 2.66–3.21× prefill-kernel and 1.17–1.59× decode-kernel speedups over GPU-flow CPU baselines on 64 Xeon AMX cores."
aliases: [KDA on AMX CPUs, Kimi Delta Attention CPU Inference]
theme: hardware
---

# Architecture-aware Kimi Delta Attention Inference on AMX CPUs

> Yukun Zhou, Yiming Qiao, Guangxin He, 2026 (arXiv:2612.12960)

## The Problem

Kimi Delta Attention (KDA) is a delta-rule linear-attention mechanism whose existing inference kernels target GPUs. Porting those GPU-oriented designs directly to CPUs with Intel Advanced Matrix Extensions (AMX) produces severe latency overhead in both [[Prefill]] and [[Decode phase|decode]].

The paper identifies three architectural mismatches:

1. **Prefill compute tax:** explicit matrix inversion adds work that the CPU implementation should avoid.
2. **Prefill memory tax:** staging intermediate chunks off-chip wastes memory bandwidth instead of preserving locality.
3. **Decode barrier tax:** slicing work inside a head introduces synchronization that obstructs sequential whole-head execution.

The central lesson matches the wiki's broader hardware theme: an efficient kernel must follow the target processor's [[Memory hierarchy]], rather than assume that a schedule optimized for a GPU will transfer cleanly.

## The Idea

Assign an entire attention head to a CPU core and keep its active working state in that core's private L2 cache. This makes **whole-head locality** the organizing principle for both phases:

- During prefill, use head-owned chunk-serial recurrence and synchronize-free parallelism across the value dimension.
- During decode, fuse the sequential whole-head computation so one core can proceed without the barriers caused by intra-head slicing.

AMX supplies matrix compute, while the revised schedule determines whether that compute is fed efficiently from on-chip memory.

## How It Works

### Prefill

The GPU-flow baseline distributes work in a way that requires explicit matrix inversion and off-chip inter-chunk staging. The CPU design instead gives each core ownership of a head, processes that head's chunks serially, and parallelizes across the value dimension without synchronization. This trades the baseline's extra work and memory traffic for cache-local recurrence.

### Decode

Decode is inherently sequential along the recurrent state. The implementation therefore fuses the whole-head sequence instead of splitting a head across workers. This removes the decode barrier tax and keeps state accesses local to the core processing that head.

The approach is an example of hardware-aware [[Kernel fusion]]: the important optimization is not merely using AMX instructions, but choosing a decomposition that matches CPU cache ownership and synchronization costs.

## Key Results

On **Kimi Linear 48B-A3B**, using **64 Xeon AMX cores**, the authors report:

| Phase | Speedup over GPU-flow CPU baseline |
|---|---:|
| Prefill kernel | **2.66–3.21×** |
| Decode kernel | **1.17–1.59×** |

These are kernel-level measurements against CPU baselines derived from GPU execution flows, not claims of end-to-end speedup over GPU serving.

## Limitations

- The reported evaluation focuses on one model and one CPU configuration, so results on other KDA models and AMX systems remain to be established.
- The larger gain applies to prefill; decode improves less because its sequential recurrent dependency remains.
- The abstract reports kernel speedups rather than full request throughput, latency under serving load, or energy consumption.

## Why It Matters

Efficient attention research is often presented as a GPU-only problem. This paper shows that deploying linear attention on CPUs requires its own co-design: remove inversion work, keep recurrent state near the core, and avoid parallel decompositions whose synchronization costs overwhelm their benefits. It extends the same principle behind [[Flash Attention]] and [[Hardware-Aware Scan]] to AMX CPUs and delta-rule attention.

## See Also

[[DeltaNet]] · [[Prefill]] · [[Decode phase]] · [[Kernel fusion]] · [[SRAM]] · [[Memory hierarchy]] · [[Hardware-Aware Scan]] · [[Flash Attention]] · [[Hardware Acceleration for Neural Networks]]
