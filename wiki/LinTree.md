---
note_type: paper
created: "2026-12-23"
title: "LinTree: Hierarchical Tree Compression and Phase-Synchronized Prefixing for Constant-Cost Long-Context Inference"
authors: "Elisabeth Fink"
year: 2026
arxiv: "2612.34279"
citation_count: 0
tags: [long-context, compression, inference, transformers, retrieval, split-compute]
tldr: "LinTree trains a query-guided tree adapter that compresses long inputs into a fixed 256-token prefix for a frozen backbone, reporting 3.6–15.1× faster 128K inference across Gemma, Mistral, and Qwen variants."
aliases: [LinTree, hierarchical tree compression]
theme: inference
---

# LinTree

> Elisabeth Fink, 2026 (arXiv:2612.34279)

## The Problem

Full-attention [[Transformer]] prefill scales quadratically in compute and linearly in [[KV Cache]] memory. Recurrent replacements usually require pretraining a new model, while attention distillation or aggressive pruning can require substantial fine-tuning or lose verbatim recall.

A practical retrofit must reduce the frozen backbone's work without discarding the positional and lexical information needed for exact extraction.

## The Idea

Insert a trainable, query-guided hierarchical tree after the first layer of a frozen model. The tree compresses the input into **256 prefix slots**, so the remaining backbone always processes a fixed-length prefix regardless of input length. Phase-synchronized positional indexing preserves order, and a local copy-pointer retrieves verbatim spans.

Adapting a frozen 27B model takes about **2.5 hours and 1,000 steps on one 80GB GPU** with 8K-token training sequences.

The constant cost applies to the **downstream trunk**, not necessarily to the entire system: the query-guided compression tree still has to process the long input.

## How It Works

1. The first backbone layer produces token representations.
2. A query-conditioned tree routes and pools them into a fixed set of server-side prefix slots.
3. The frozen trunk processes that short prefix with positional phases aligned to the original input.
4. A local copy-pointer can retrieve raw text when an answer requires exact strings rather than a pooled summary.

This boundary also supports split compute: compression can run on a client while the frozen trunk runs on a server. Optional hybrid raw spans improve difficult retrieval at the cost of additional trunk input.

## Key Results

- Across Gemma-3-27B-IT, Mistral-7B, and Qwen3-14B variants, reports **3.6–15.1× faster** long-context inference and 128K retrieval in under two seconds on the main setup.
- Gemma-3-27B LinTree reports **100%** long needle retrieval at 128K on 16 samples, where the dense teacher exhausts memory.
- Mistral-7B retains **98.0%** of the teacher's multi-task LongBench F1 at 32× compression.
- Two-hop HashHop remains at **46–50%** exact-match accuracy from 4K to 32K while the teacher falls from 40% to 0%.
- Qwen3-14B hybrid raw spans raise 128K ten-distractor retrieval to **100%** token F1 in the reported 20-sample setting.

## Limitations

- Compression does not expand the frozen model's reasoning capacity and can lose information needed for exhaustive whole-document synthesis or unguided multi-document reasoning.
- Comparative tables use different backbones and protocols across prior methods, so they are not a single controlled leaderboard.
- Several retrieval evaluations use small samples, including 16 long-context needles and 20 Qwen samples per task.
- Copying and abstractive fluency can conflict: ablations show aggressive copy-pointer behavior can hurt some LongBench and HellaSwag results.
- The constant trunk budget hides the separate cost of tree compression and optional raw-span retrieval.

## Why It Matters

LinTree offers a third point between full-context attention and training a new recurrent model: a lightweight adapter around an existing checkpoint. Its useful distinction is architectural — fixed trunk cost through learned compression — rather than a claim that every part of long-context inference is constant-cost.

## See Also

[[Transformer]] · [[Flash Attention]] · [[Attention to Mamba]] · [[Native Sparse DeltaNet]] · [[KV Cache Optimization]] · [[RAG]] · [[Lost in the Middle]] · [[Memory hierarchy]] · [[Long-Horizon-Tasks]]
