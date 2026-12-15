# quantization -- fp16 → int4, group-wise

> **▶ [Open this demo](index.html)** · [all demos →](../index.html) · needs an http server (ES modules): `python3 -m http.server 8099`

Interactive page: **group-wise affine weight quantization** -- how fp16 weights
become low-bit integers (int4, even int3/int2) so a large model fits in a small
amount of memory, and what error that costs. **Anchor**: G (quantization /
deployment); Family G.

## What it shows

Weights are chopped into **groups** of `G`. Per group:

```
s = (max − min) / (2^bits − 1) scale
z = round(−min / s) integer zero-point
q = clamp(round(x/s) + z, 0, 2^bits−1) the stored code
x′ = (q − z) · s dequantized value
```

`z` is an integer, so `x′ = (q − z)·s` is not the same reconstruction as
`min + s·q` on a group where `−min/s` is not already an integer. The bars, the readout, and the level lines all use `(q − z)·s`.

The weights panel draws, per weight, the **dequantized bar** `x′` with a **black
tick** at the **original** `x` -- the gap between them is the quantization error.
Faint horizontal lines mark each group's `2^bits` reconstruction **levels**,
`(k − z)·s` for every code `k`, so you can see the weights snapping onto them. Two knobs trade off:

- **bits** -- more bits = more levels = finer steps = **less error** (but a bigger
 file). The **RMSE-vs-bits curve** (bottom-right) plots this, with the current
 bit-width marked.
- **group size `G`** -- smaller groups adapt `s` to the **local** range, so an
 outlier only coarsens its own small group (**less error**); but the per-group
 `scale + zero-point` overhead grows, **lowering the compression ratio**
 (shown as effective bits/weight and `×` vs fp16).

Pick the **outlier** preset (or **drag** any weight to an extreme) and watch its
group's scale stretch and every neighbour in that group get coarser -- exactly why
small groups and outlier-aware methods (AWQ/GPTQ) exist.

**Drag** a weight ↕ to change it; sliders for **bits** and **seed**; selects for
the weight distribution and **group size**; the group scan animates; hover a
weight to see its `x / q / x′ / err`.

The **levels** select swaps the evenly spaced affine levels for a fixed 4-bit
**code book**: 16 values, scaled per group, crowded near zero where most
weights sit. Code books store one scale per group and no zero point. The
fourth choice, **K-quant**, keeps evenly spaced levels but stores each group's
scale and offset as 6-bit codes against one shared pair.

| Levels | Per-group scale | Stored per group | Table | Source |
|---|---|---|---|---|
| affine | `s = (max − min)/(2^bits − 1)` plus zero point `z` | 16-bit scale + 8-bit zero point | evenly spaced | GPTQ/AWQ-style int4 |
| NF4 | `s = max(abs(x))` | fp32 absmax (QLoRA uses blocks of 64: 4.50 bits per weight; its double quantization cuts that to about 4.13) | 16 quantiles of a normal distribution in [−1, 1] | QLoRA (Dettmers et al. 2023), bitsandbytes |
| IQ4_NL | `s` = largest-magnitude weight / −127 | fp16 scale (llama.cpp uses blocks of 32: 4.50 bits per weight) | int8 table −127 … 113 | llama.cpp |
| K-quant (Q4_K-style) | `s = (max + m)/15`, offset `m = −min(0, min x)`, then `s′ = ds·sc`, `m′ = dm·mc` | two 6-bit codes `sc`, `mc`, plus one fp16 `ds`, `dm` per super-block | evenly spaced, `x′ = q·s′ − m′` | llama.cpp (GGUF k-quants) |

The page prints the storage for the group size you pick; it does not model
NF4's double quantization. Its K-quant super-block is the whole 64-weight
row, so a group is a sub-block; Q4_K uses 256 weights in 8 sub-blocks of 32
(4 + 12/32 + 32/256 = 4.5 bits per weight). Because the page's fp16 pair is
shared by fewer sub-blocks, its K-quant costs more storage than 4-bit affine
at G = 32 and 64 (the readout says which way it goes). llama.cpp searches each
sub-block's scale and min (and, with an importance matrix, the 6-bit codes
themselves); the page uses min and max and rounds.

For IQ4_NL the page uses the scale largest-magnitude weight / −127. That is
the starting scale of llama.cpp's reference quantizer and one of the 15
candidates its main quantizer tries; the main one starts from max / +127,
keeps the best candidate and refits it by least squares, so llama.cpp's error
is lower than the page's. The readout prints the 4-bit RMSE of all four
schemes on the current weights (the **heavy-tailed** preset is a normal whose
spread itself varies). Which wins depends on the group size: with small groups
affine's zero point usually beats both code books, and the K-quant's
unrounded offset usually beats affine's integer zero point. At G = 64 affine,
NF4 and IQ4_NL are close and the winner changes from seed to
seed; on a large normal sample (the tests use 4096 weights) IQ4_NL edges
ahead of affine and NF4. QLoRA's NF4 gain was measured against symmetric absmax
int4, not against zero-pointed affine. The **A/B compare** puts affine (at the
bits slider) beside NF4 on the same weights. Among GGUF's k-quants, Q2_K,
Q4_K and Q5_K are affine (a scale and a minimum per sub-block), as the
K-quant mode draws, while Q3_K and Q6_K store a scale only; in all of them the
per-sub-block values are quantized inside a 256-weight super-block.

## Render tier

T1 (Canvas2D: the weights bar panel with level lines + the RMSE-vs-bits curve).

## Wiring

`layout.mount` + controls (`preset`, `scheme`, `bits`, `G`, `seed`) + `animate`
(the group scan) + `onPointer` drag-the-weight + hover; the A/B compare switches
`scheme` (affine vs NF4). `?preset` / `?scheme` / `?bits` / `?G` / `?seed` /
`?drag` / `?hover` hooks. Source: [`page.js`](page.js).
