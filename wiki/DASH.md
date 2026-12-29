---
created: "2026-12-29"
title: "DASH: Drafting from Activations and State of Hybrids"
note_type: paper
authors: "Wentao Lu, Li Wan, Jesse Clark"
year: 2026
arxiv: "2612.38234"
citation_count: 0
tags: [speculative-decoding, hybrid, gated-deltanet, inference, draft-model]
tldr: "DASH reads a hybrid target's recurrent GDN state alongside hidden activations, accepting 7.07 tokens per verify round versus 4.37 for DFlash2 across 14 benchmarks while preserving greedy outputs."
aliases: [DASH, Drafting from Activations and State of Hybrids]
theme: inference-optimization
---

# DASH

> Wentao Lu, Li Wan, Jesse Clark, 2026 (arXiv:2612.38234)

## The Problem

Block drafters condition on target hidden states, which works for attention-only Transformers. Hybrid targets carry much of their context in recurrent Gated DeltaNet (GDN) state that those drafters never read.

On Qwen3.8-27B, **48 of 64 layers are GDN layers**. A hidden-state-only drafter therefore misses most of the target's context representation. Tree verification also needs state copies per branch because recurrent state cannot simply be cropped like a [[KV Cache]].

## The Idea

Let the drafter read the target's GDN recurrent state directly at four depths, alongside its usual hidden-state features. DASH adds four components:

1. **State reads** from target GDN layers at depths 9, 25, 41, and 57.
2. A **weight-shared second drafting pass** conditioned on the first pass's best tokens.
3. A **low-rank logit refiner** using drafted prefixes.
4. A **rejected-position carry** that reuses target hidden states already computed during verification.

A learned selector ranks candidates into a tree verified in one target forward.

## How It Works

Each state read applies a GDN-style linear read to the target's state using a query from the drafter. Its cost is independent of context length. New projections start at zero, so each addition initially leaves the previous drafter unchanged.

The second pass shares the same backbone and context computation, while the refiner adjusts logits causally along the drafted block. After verification, hidden states at rejected positions join the next round's attention context.

The final drafter has about **2.12B parameters** and was trained on **2.6M rows and 5.85B tokens** from target greedy continuations, with thinking both enabled and disabled.

## Key Results

- Across 14 math, code, tool-use, and chat benchmarks, accepts **7.07 tokens per verify round**, versus **4.37 for DFlash2** — **1.62×**.
- Leads on every reported benchmark; MATH-500 reaches **9.28**, HumanEval **9.23**, and GSM8K **8.97** accepted tokens.
- With thinking enabled, accepts **4.58 versus 3.03** tokens per round across eight public benchmarks.
- Same-loop ablations show the complete recipe adds value beyond the tree loop and target-specific training.
- Serving throughput improves **3.6% in vLLM** and **9.3% in SGLang** at batch 1 on one H200, a smaller gain than acceptance alone suggests.
- Outputs are checked token by token against target greedy decoding; observed divergences are bf16 near-ties.

## Limitations

- The drafter is large and target-specific, requiring substantial training: the final run used **8 H200 GPUs**.
- Acceptance gains are much larger than end-to-end serving gains because the drafter and tree verification add work.
- Results center on one target, Qwen3.8-27B; transfer to other hybrid families is not established.
- Recurrent tree state management increases implementation complexity and memory traffic relative to attention-only verification.

## Why It Matters

DASH treats recurrent state as first-class drafting context rather than forcing hybrid models into attention-only drafters. It connects [[DeltaNet]] architectures with speculative serving and demonstrates why acceptance metrics must be paired with real engine throughput.

## See Also

[[Speculative Decoding]] · [[FuseSpec]] · [[EAGLE-3]] · [[Draft model]] · [[Tree attention]] · [[Gated-DeltaNet-2]] · [[DeltaNet]] · [[Lossless speedup]] · [[vLLM]]
