---
note_type: paper
created: "2026-12-23"
title: "FuseSpec: Draft and Verify in Parallel with a Unified Model for Efficient Self-Speculative Decoding"
authors: "Marianne Arriola, Yonggan Fu, Nicolai Oswald, Jindong Jiang, Nima Fathi, Shih-Yang Liu, Qi Cheng, Ali Taghibakhshi, Rui Pan, Xin Li, Volodymyr Kuleshov, Pavlo Molchanov"
year: 2026
arxiv: "2612.37709"
citation_count: 0
tags: [speculative-decoding, inference, self-speculative, lora, throughput, long-context]
tldr: "FuseSpec verifies the current proposal and drafts the next round in one target-model pass, delivering 30–51% faster decoding than DSpark on 8B–27B models while preserving the target distribution."
aliases: [FuseSpec, fused self-speculative decoding]
theme: inference-optimization
---

# FuseSpec

> Marianne Arriola, Yonggan Fu, Nicolai Oswald, et al., 2026 (arXiv:2612.37709)

## The Problem

[[Speculative Decoding]] trades extra parallel computation for fewer serial target-model calls. A lightweight [[Draft model]] proposes tokens, and exact target verification decides which tokens to commit. Small drafters are cheap but can produce weak proposals; using the target itself improves quality but normally requires another full-model pass for drafting.

Preparing a next-round draft for every possible accepted prefix also scales poorly. Covering all prefixes of a length-$B$ proposal requires $O(B^2)$ provisional positions, although only one branch survives verification.

## The Idea

Use draft features to predict which prefixes are likely to survive, then prepare next-round drafts only for those prefixes **during the same target-model forward pass that performs exact verification**.

FuseSpec combines three trained components while keeping the target backbone frozen:

- A row-gated [[LoRA Low-Rank Adaptation of Large Language Models|LoRA]] adapter enables parallel drafting on draft rows and is disabled on verification rows.
- A lightweight **micro-verifier** predicts token acceptance probabilities and selects provisional prefixes.
- A **bigram correction head** refines draft logits using the previously selected token.

Exact target verification, rather than the micro-verifier, still determines committed tokens.

## How It Works

Given a current proposal, the micro-verifier estimates likely accepted lengths from signals such as draft confidence. The shared backbone then processes two row types under a structured attention mask:

- **Verification rows** retain ordinary causal attention with the LoRA residual disabled.
- **Drafting rows** enable LoRA and perform blockwise parallel multi-token prediction from selected prefixes.

Preparing length-$B$ drafts from $M$ selected prefixes costs $O(MB)$ provisional positions instead of $O(B^2)$ exhaustive coverage. After exact verification, FuseSpec reuses the prepared draft rooted at the longest selected prefix compatible with the verified context. A mispredicted provisional branch affects reuse and efficiency, not the target distribution.

## Key Results

On the throughput split of SPEED-Bench:

- Mean accepted tokens per target-model forward pass increase **14–43%** over the strongest evaluated baseline for each target.
- Across **8B–27B** target models, decoding is **30–51% faster than DSpark** on average.
- At **16K context**, decoding is **46–79% faster**.
- The method uses **34–64% fewer additional parameters**.

The throughput evaluation reports FP8 execution on a single GB200 GPU across input lengths and entropy levels.

## Limitations

- FuseSpec is not training-free: the LoRA adapter, micro-verifier, and correction head require training for each target family.
- Fused execution adds provisional positions and structured masking overhead; its advantage depends on acceptance prediction and implementation efficiency.
- Reported throughput uses FP8 on a single GB200, so results on other precisions and serving stacks may differ.
- Exact verification preserves the target distribution, but provisional acceptance errors can still reduce the amount of useful next-round work.

## Why It Matters

FuseSpec attacks both sides of speculative decoding: proposal quality from a shared target backbone and round latency from fused execution. Its selective prefix preparation is the key systems idea — predict where future work will be useful without allowing that prediction to change the committed output. It extends the wiki's [[EAGLE]], [[Medusa]], and self-speculative threads from better drafters to better scheduling of the next decoding round.

## See Also

[[Speculative Decoding]] · [[Speculative-Sampling-Chen]] · [[EAGLE]] · [[EAGLE-3]] · [[Medusa]] · [[Draft model]] · [[Verification step]] · [[Lossless speedup]] · [[Multi-Token Prediction]] · [[LoRA Low-Rank Adaptation of Large Language Models|LoRA]]
