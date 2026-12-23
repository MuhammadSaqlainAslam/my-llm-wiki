---
note_type: paper
created: "2026-12-23"
title: "AttuneKV: Receiver-Aware KV-Cache Handoff for Efficient Multi-Agent Inference"
authors: "Hung-Chun Lin, Ching-Lun Tai, Cheng-Yeh Chen, Yuan-Hsiang Lu, Raghupathy Sivakumar"
year: 2026
arxiv: "2612.37607"
citation_count: 0
tags: [kv-cache, inference, multi-agent, cache-reuse, prefill, memory]
tldr: "AttuneKV uses one receiver-suffix token to choose which transferred KV entries to recompute and retain, delivering 2.92× faster TTFT and 2× lower handoff memory than dense prefill at 12,288 incoming tokens."
aliases: [AttuneKV, receiver-aware KV handoff]
theme: inference
---

# AttuneKV

> Hung-Chun Lin, Ching-Lun Tai, Cheng-Yeh Chen, Yuan-Hsiang Lu, Raghupathy Sivakumar, 2026 (arXiv:2612.37607; ICLR 2027)

## The Problem

When one agent sends a message to another agent using the same model, the sender has already computed that message's [[KV Cache]]. Reusing it should avoid a second [[Prefill]], but KV states are context-dependent: the receiver's role instructions and history differ from the sender's, so directly imported KV need not match dense receiver prefill.

Existing handoff methods face two costs:

- **Selection cost:** finding which message positions to recompute can itself require forwarding many or all message positions.
- **Retention cost:** keeping the entire transferred message consumes memory, while persistent correction pools add still more state.

The receiver therefore needs to decide both **where to spend recomputation** and **which entries deserve memory**.

## The Idea

Use one receiver-owned token after the transferred message as a probe. That token already exists in the formatted prompt and produces one query per layer that attends across the receiver context and imported message KV.

The resulting observation answers both questions before recomputation:

- **Receiver attention** ranks positions whose imported representations are worth recomputing.
- **Removal sensitivity** ranks entries by how much deleting them changes the probe's attention output.

No message-wide selection pass or persistent KV reference pool is required.

## How It Works

For one attention head, the probe's output is a weighted sum of value rows. Removing an entry changes that output through its attention weight, the difference between its value and the current output, and attention renormalization. These quantities are already available from the probe and transferred cache.

AttuneKV aggregates scores across layers and heads, then:

1. Recomputes a selected subset while the complete message cache remains visible, preserving context during correction.
2. Retains a selected fraction of the transferred message KV for subsequent decoding.
3. Rebuilds the original receiver suffix and begins generation.

The default operating point retains **50% of message KV**, chosen from controlled measurements of output divergence on 512 GSM8K receiver events.

## Key Results

At **12,288 incoming tokens**:

| Baseline | TTFT speedup |
|---|---:|
| Dense prefill | **2.92×** |
| RelayCaching | **1.45×** |
| CacheBlend | **1.12×** |

Additional results:

- Message KV memory is **0.75 GiB versus 1.50 GiB** for dense prefill, CacheBlend, and RelayCaching — a **2× reduction**.
- The method avoids KVCOMM's approximately **24 GiB** persistent anchor pool in the reported comparison.
- On a roughly 10K-token long-message workload, accuracy is **76.95% versus 77.10%** for dense prefill.
- Across math, broad-domain knowledge, and code workflows, the largest reported drop from dense prefill is **3.56 percentage points**.

## Limitations

- Handoff assumes sender and receiver share the same model and compatible cache layout.
- Retention creates a quality-memory trade-off: the largest benchmark drop is small but not zero, and the default 50% ratio may not fit every workload.
- One suffix token provides a cheap receiver-sensitive signal, but it need not represent every query produced during a long generation.
- Evaluation covers three benchmarks, three communication workflows, and a long-message workload; broader serving behavior remains to be tested.

## Why It Matters

AttuneKV turns multi-agent communication into a receiver-resource allocation problem. Instead of treating transferred KV as either fully reusable or unusable, it uses the receiver's own attention to spend compute and memory selectively. It complements [[LMCache]]'s cross-engine cache layer with a method for deciding whether particular imported entries are worth keeping.

## See Also

[[KV Cache]] · [[KV Cache Optimization]] · [[Cache eviction]] · [[Prefill]] · [[Decode phase]] · [[Attention]] · [[LMCache]] · [[Mooncake]] · [[Memory hierarchy]]
