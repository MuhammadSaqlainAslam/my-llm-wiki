---
note_type: paper
created: "2026-12-23"
title: "Sluice: Scheduling Host Memory for KV-Cache Reloads on Multi-GPU Nodes"
authors: "Achref Rebai, Marco Canini"
year: 2026
arxiv: "2612.36934"
citation_count: 0
tags: [kv-cache, inference, serving, long-context, systems, offloading, multi-gpu]
tldr: "Sluice schedules KV-cache movement around NUMA-local host memory and reload priority, reaching 428 GB/s and reducing median reload TTFT by 4.3–4.4× on an eight-GPU Blackwell B300 node."
aliases: [Sluice, Sluice KV cache]
theme: inference
---

# Sluice

> Achref Rebai, Marco Canini, 2026 (arXiv:2612.36934)

## The Problem

Long-context serving systems keep inactive sessions' [[KV Cache|KV caches]] in pinned host DRAM, then reload them when a session resumes. The reload blocks [[Prefill]], so it sits directly on the time-to-first-token critical path.

On the paper's eight-GPU Blackwell B300 node, reload accounts for **64–95% of TTFT**. Using idle peer GPUs and their PCIe links should aggregate bandwidth, but existing multipath transfers plateau at **245 GB/s out of 442 GB/s** available across eight links.

The missing bottleneck is host-memory placement. If the pinned pool lives on one CPU socket, that socket's DRAM limits the entire transfer. Background GPU-to-host offloads also compete with urgent host-to-GPU reloads for the same memory system.

## The Idea

Treat **host memory as a scheduled resource**, not as an anonymous source of bytes. Sluice coordinates three decisions inside the KV management layer:

1. Split the pinned KV pool across CPU sockets in proportion to the PCIe paths each socket drives.
2. Route every slice through a GPU with a socket-local PCIe path, relaying through NVLink when the destination GPU differs.
3. Pause background offloads for in-flight reloads, subject to a bounded pause budget.

The KV manager is the natural control point because it allocates the memory and knows which transfer a user is waiting for.

## How It Works

A multi-socket inference node has several distinct bandwidths: per-GPU PCIe, per-socket DRAM, inter-socket fabric, and GPU-to-GPU NVLink. A placement-blind relay can saturate one socket or cross the inter-socket fabric even when every PCIe link appears busy.

Sluice assigns each cache slice a socket-local route, allowing both sockets' memory controllers to serve the aggregate transfer. It preserves [[LMCache]]'s chunking, naming, and engine interface while changing how chunks move. Chunks are copied directly into paged GPU memory at layer-chunk granularity.

Direction-aware arbitration distinguishes latency-critical reloads from background [[KV offloading]]. Offloads pause only up to a bounded budget, preventing reload priority from indefinitely delaying cache evacuation.

## Key Results

| Setting | Reported result |
|---|---:|
| Aggregate eight-GPU transfer rate | **428 GB/s**, 97% of the eight-link ideal |
| Median reload TTFT vs direct transfer | **4.3–4.4×** lower |
| Median reload TTFT vs NUMA-oblivious relay | **1.48–1.86×** lower |
| p90 improvement over NUMA-oblivious relay | **1.58–1.99×** |
| On-demand model loading | **6.2–6.7×** lower cold-start TTFT |

The serving evaluation uses eight engines replaying multi-turn sessions at production-trace arrival times.

## Limitations

- The central evaluation targets a specific **eight-GPU B300**, two-socket, PCIe/NVLink platform; gains depend on the host topology.
- NUMA-aware pinning and relay routing add placement and scheduling complexity to the cache layer.
- Prioritizing reloads can delay offloads; the bounded pause budget limits but does not remove that contention.
- The largest benefit applies when cache reload or model loading dominates request latency, not when model computation is the primary bottleneck.

## Why It Matters

Sluice shows that aggregating interconnect bandwidth is insufficient when a single DRAM socket or competing transfer direction is the real limit. It extends the wiki's [[Mooncake]] and [[LMCache]] thread down to NUMA placement and host-memory arbitration: cache reuse only improves TTFT when the system can restore the cache quickly.

## See Also

[[KV Cache]] · [[KV Cache Optimization]] · [[KV offloading]] · [[LMCache]] · [[Mooncake]] · [[Paged attention]] · [[vLLM]] · [[Prefill]] · [[Memory hierarchy]] · [[HBM]] · [[GPU]]
