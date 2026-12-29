---
created: "2026-12-29"
title: "HyLin: Modality-Aware Hybrid Attention for Efficient Long-Context Vision-Language Models"
note_type: paper
authors: "Xuerui Qiu, FangZhi Zhong, Shaowei Gu, Jianing Liu, JiaKui Hu, Jiabo Tong, Anjie Hu, Yitong Duan, Bo XU, Guoqi Li"
year: 2026
arxiv: "2612.41283"
citation_count: 0
tags: [linear-attention, multimodal, long-context, vlm, video-generation, inference]
tldr: "HyLin routes visual queries through linear attention and text through exact softmax attention, delivering 2.1× prefill, 3.6× decode, and 3.4× memory reduction at 64K while retaining 25% full-attention layers."
aliases: [HyLin, HLWA]
theme: attention
---

# HyLin

> Xuerui Qiu, FangZhi Zhong, Shaowei Gu, et al., 2026 (arXiv:2612.41283; ICLR 2027)

## The Problem

Vision-language models can produce thousands of visual tokens alongside text. Replacing every softmax layer with linear attention ignores differences between modalities, heads, and depth. Visual rows are often diffuse and compressible, while text rows frequently need exact token-level retrieval.

Inter-layer hybrids still pay for full-attention layers, and uniform intra-layer hybrids treat every query as though it had the same retrieval requirements.

## The Idea

Route attention by modality inside the layer. HyLin's Hybrid Linear Window Attention (HLWA) uses:

- A **constant-state global linear-attention stream** for visual queries.
- **Causal softmax attention over the full text prefix** for exact textual retrieval.
- Restoration of the original multimodal row order after the two streams execute.

Sensitive layers remain full attention. Theory-guided calibration and downstream sensitivity identify high-risk layers, with **25% retained** rather than forcing universal replacement.

## How It Works

HyLin adapts pretrained models through a four-stage curriculum:

1. Operator alignment.
2. Layer selection.
3. Vision-language distillation.
4. Supervised fine-tuning.

This preserves the pretrained teacher's behavior while changing only replaceable layers. Video diffusion Transformers receive a separate bidirectional operator based on the same principle: global compression where possible, exact retrieval where needed.

## Key Results

- HyLin-7B closely tracks its full-attention teacher across the reported VLM benchmarks.
- At **64K tokens**, delivers **2.1× prefill speedup**, **3.6× decode speedup**, and **3.4× memory reduction**.
- The video-DiT variant accelerates **HunyuanVideo-13B by 1.94×** with competitive VBench quality.
- Accepted at **ICLR 2027**.

## Limitations

- Current VLM experiments adapt **3B and 7B models**, leaving larger-scale behavior unverified.
- The method requires calibration and a multi-stage distillation/fine-tuning curriculum rather than being a drop-in kernel swap.
- One quarter of layers remain full attention, so their quadratic prefill cost and growing KV cache remain.
- Modality routing is specialized for vision-language workloads and needs separate treatment for bidirectional video generation.

## Why It Matters

HyLin shows that the right sparse unit is not always a layer or a token block: it can be the modality-specific query. It complements [[Native Sparse Attention]] and [[DiffuMamba-H-8B]] by preserving exact text retrieval while compressing the visual stream.

## See Also

[[Linear attention]] · [[Native Sparse Attention]] · [[DiffuMamba-H-8B]] · [[Attention]] · [[KV Cache]] · [[Long-Horizon-Tasks]] · [[LLaVA-1.5]] · [[MiniGPT-4]]
