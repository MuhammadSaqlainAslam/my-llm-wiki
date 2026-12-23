---
note_type: concept
created: "2026-06-11"
title: "Samba"
aliases: ["Samba"]
year: 2024
tags: [ssm, hybrid, sliding-window, architecture, stub]
tldr: "Hybrid Mamba + sliding window attention: SSM handles long-range recurrence, local SWA handles short-range precision."
---

## TL;DR
Samba combines Mamba's selective SSM for linear-time long-range modeling with sliding window attention layers for precise local context — getting sub-quadratic scaling with better quality than pure SSMs.

## See Also
[[Mamba]] · [[Sliding window attention]] · [[State Space Models]] · [[Jamba]]
