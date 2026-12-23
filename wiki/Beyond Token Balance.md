---
note_type: paper
created: "2026-12-23"
title: "Beyond Token Balance: Chasing the Drifting Optimum of Expert Placement in MoE Serving"
authors: "Yicheng Xing, Xiayi Wang, Dahu Feng, Jianan Zhang, Yuping Zhao, Rong Zhao"
year: 2026
arxiv: "2612.37069"
citation_count: 0
tags: [moe, serving, inference, expert-parallelism, scheduling, systems]
tldr: "Platform-aware expert-placement optimization and online drift tracking reduce end-to-end MoE latency by 18.0% on 8×A100, 43.4% on 8×RTX 3090, and 22.2% on a waferscale chip versus token-balanced placements."
aliases: [Beyond Token Balance, MoEving]
theme: moe
---

# Beyond Token Balance

> Yicheng Xing, Xiayi Wang, Dahu Feng, Jianan Zhang, Yuping Zhao, Rong Zhao, 2026 (arXiv:2612.37069)

## The Problem

Expert-parallel [[Mixture-of-Experts|MoE]] serving assigns experts to accelerator ranks. Production systems commonly move or replicate experts to balance token counts, assuming that balanced assignments imply balanced execution time.

Measurements in this paper reject that assumption. The fastest placement has **5.8×** the assignment imbalance of the most balanced candidate on 8×A100 and **88×** on 8×RTX 3090. Equal token totals do not imply equal compute time, equal communication traffic, or useful overlap between computation and communication.

The optimum also moves as workloads change at three timescales: adjacent decoding steps, request arrivals/completions, and longer semantic shifts in task mix.

## The Idea

Optimize **induced latency**, not token balance, and keep tracking that objective as the workload drifts. The system combines:

- An evaluator that models expert compute, Dispatch/Combine communication, and their temporal interaction.
- An optimizer that searches expert placements and replicas under rank-memory constraints.
- A runtime that decides when to optimize, which workload to target, when to install a placement, and how queued requests fit available placements.

The model's routing decisions and kernels remain unchanged; placement and scheduling change around them.

## How It Works

The evaluator reconstructs per-rank expert batches and pairwise traffic from a routing trace. It advances each rank's ready time through computation and communication, exposing stragglers, shared-link contention, and opportunities to overlap early communication with late computation.

The optimizer uses a linear-programming lower bound, incremental candidate pricing, and bottleneck-guided search. Cached assignment and traffic state makes a candidate update roughly **50× faster** than reevaluating the entire step.

Platform profiles separate workload-independent structure from hardware behavior. SM counts, topology, and bandwidth are explicit, while kernel and weight-loading behavior is calibrated through targeted microbenchmarks.

## Key Results

Relative to token-balanced placements:

| Platform | End-to-end latency reduction |
|---|---:|
| 8×A100 SXM | **18.0%** |
| 8×RTX 3090 | **43.4%** |
| Waferscale chip | **22.2%** |

The approach is implemented in [[vLLM]], and the evaluator, optimizer, and runtime are released with the paper.

## Limitations

- Placement quality depends on representative routing traces and calibrated platform profiles; new hardware or kernel behavior requires recalibration.
- Online optimization and expert migration introduce control-plane work, so they are most useful when execution gains exceed adaptation cost.
- Evaluation spans three platforms rather than every MoE serving topology, and semantic drift is inherently deployment-specific.
- The approach optimizes serving placement; it does not reduce model weights or change routing quality.

## Why It Matters

This paper turns expert placement into an online performance-tracking problem. Its key lesson is that load balancing is not a scalar token-count objective: co-activation, rank readiness, traffic routes, and platform topology jointly determine the slowest path. It complements [[Nested-MoE]], which reduces model memory, by improving how the remaining experts are placed and migrated.

## See Also

[[Mixture-of-Experts]] · [[Nested-MoE]] · [[Load Balancing Loss]] · [[vLLM]] · [[GPU]] · [[Memory hierarchy]] · [[Nemotron-3]]
