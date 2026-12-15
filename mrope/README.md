# M-RoPE — position on three axes, and partial rotary

> **▶ [Open this demo](index.html)** · [all demos →](../index.html)

[RoPE](../rope/README.md) gives every token one position and rotates each dimension pair by `position · θᵢ`. An image laid out in reading order then puts a patch's neighbour below a whole row of patches away, so attention treats it as distant.

M-RoPE (Qwen2-VL) gives each token three positions. Text tokens get the same running index on all three, so on text it is exactly RoPE. An image of `rows × cols` patches starting at index `s` gets time `s`, height `s + r` and width `s + c`, and the text after it resumes one past the widest axis. The rotary pairs are split between the axes, and the page scores every patch against a chosen query patch to show what each scheme encodes.

How the pairs are split matters. Qwen2-VL hands each axis a contiguous block, so time takes the fastest pairs and width the slowest; across a small image the slow pairs barely turn, and the spatial map comes out almost flat. Qwen3-VL interleaves the axes (time, height, width, repeating), so each axis gets fast and slow pairs alike, and the falloff with distance is much sharper.

Partial rotary rotates only the first fraction of the pairs and leaves the rest without any position. Qwen3.5-and-later text models rotate a quarter of each head (`partial_rotary_factor` 0.25). Unrotated pairs score the same at every distance, so they dilute the positional signal and leave more of the head for content. The score shown is the attention between two tokens with the same content vector, `mean over pairs of cos(θᵢ · Δposition)`, which is 1 at distance 0.

Public sources: the Qwen2-VL paper (M-RoPE); the Qwen3-VL release notes (interleaved M-RoPE); Su et al. 2021, "RoFormer" (RoPE).
