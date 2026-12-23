---
note_type: paper
created: "2026-12-23"
title: "Nested-MoE: Learning a Model Family Across Memory Budgets from One Pretrained MoE"
authors: "Chongjun Tu, Wei Cheng, Peng Ye, Yicheng Rong, Gang Yu, Difan Zou, Tao Chen"
year: 2026
arxiv: "2612.37744"
citation_count: 0
tags: [moe, compression, distillation, memory, efficiency, multimodal]
tldr: "Nested-MoE exports intact-expert sub-models from one checkpoint, retaining 97.1% of teacher accuracy at half capacity with 45.9% less BF16 weight memory on Qwen3.5-35B-A3B."
aliases: [Nested-MoE, Nested Mixture of Experts]
theme: moe
---

# Nested-MoE

> Chongjun Tu, Wei Cheng, Peng Ye, et al., 2026 (arXiv:2612.37744)

## The Problem

Sparse [[Mixture-of-Experts|MoE]] activation reduces per-token compute, but every routed expert still occupies memory. One checkpoint therefore cannot fit edge, desktop, server, and cloud tiers without compression or separate exports.

Width slicing preserves weight sharing but changes pretrained projection shapes. Whole-expert pruning preserves shapes, yet scores computed against the full model become stale after earlier experts are removed. Jointly distilling every capacity can also damage predictions that a smaller model already gets right.

## The Idea

Create a **strictly nested family of intact-expert sub-models** in two stages:

1. **Recalibrated backward expert ordering** chooses which complete experts to remove at each memory boundary.
2. **Verifier-protected joint distillation** recovers accuracy across capacities without disturbing already-correct small-model behavior on shared experts.

The result is one weight-sharing checkpoint from which standalone models can be exported for different memory budgets.

## How It Works

### Stage 1: order and remove complete experts

The ordering uses signed cross-expert interactions rather than treating every deletion's effect as independently harmful. It refreshes layer inputs after removals so deeper-layer scores reflect the pruned model, and preserves ending-position predictions to avoid broken reasoning termination.

Every smaller capacity is a prefix of the same expert order, ensuring true nesting rather than unrelated pruned variants.

### Stage 2: protect correct small-model predictions

Pairs of sub-models train on the same offline teacher responses. When the smaller model passes a deterministic verifier on a prompt, direct weight gradients from the larger model are blocked on their overlapping routed experts for that prompt. Recovery therefore does not pull shared weights away from an already-correct small-model answer.

## Key Results

The evaluation covers **seven multimodal MoE backbones** from Qwen, GLM, and DeepSeek across **nine benchmarks**.

- Outperforms static pruning before recovery and width-sliced supernets by **10–36 points** after recovery.
- At half capacity, Qwen3.5-35B-A3B retains **97.1% of teacher accuracy** with **45.9% less BF16 weight memory**.
- At quarter capacity, it retains **82.9%** with **68.8% less memory**.
- DeepSeek-V4.1-Flash retains **98.4%** with **134.5 GiB (28.8%)** less memory.
- One 65.4 GiB Qwen checkpoint replaces eight per-budget checkpoints totaling 238 GiB, a **73% storage reduction**.

## Limitations

- Stage 2 relies on deterministic verification; open-ended prompts fall back to ordinary joint distillation.
- Probe generation adds training overhead, and lighter learned verifiers remain future work.
- Aggressive compression still loses quality: the quarter-capacity example retains 82.9%, not near-full teacher accuracy.
- Evaluation focuses on multimodal MoE families and nine benchmarks, so gains on unrelated dense or text-only architectures are not established.

## Why It Matters

Nested-MoE treats expert deletion as an ordered model-family construction problem rather than independent pruning jobs. It complements serving-side MoE optimization by reducing the resident weight footprint before deployment, while preserving a single source checkpoint for many hardware tiers.

## See Also

[[Mixture-of-Experts]] · [[Mixtral]] · [[Qwen3 Technical Report]] · [[Load Balancing Loss]] · [[Supervised-Fine-Tuning]] · [[GPU]] · [[Memory hierarchy]]
