# transducer — CTC, RNN-T and TDT decoding

> **▶ [Open this demo](index.html)** · [all demos →](../index.html)

A speech recogniser maps `T` audio frames to `U` text tokens, with `T` much larger than `U` and no given alignment between them. This page puts three answers on one alignment.

| Decoder | Output per step | Dependency | Steps to decode |
|---|---|---|---|
| CTC | a label for one frame, from that frame alone, or blank | none: all frames in one parallel pass | `T` frame outputs |
| RNN-T | a token (move up one row, stay on the frame) or blank (move one frame on), from the frame and the text so far | each step waits on the last | `T + U` greedy |
| TDT | a token or blank plus a duration: how many frames to skip | each step waits on the last | far fewer than `T + U` |

CTC's collapse rule merges repeated labels and then drops blanks, so a doubled letter needs a blank between its two copies. Its frames are conditionally independent given the audio, which is why it cannot use the text already written. RNN-T removes that limit with a prediction network over the previous tokens and a joint network over (frame, tokens so far); training sums the probability of every lattice path that yields the target, `C(T+U−1, U)` of them (every order of `T` blanks and `U` tokens that ends on a blank), with a dynamic program rather than by enumeration.

TDT keeps the RNN-T lattice and adds a duration head. A step that emits a token, or a blank, also says how many frames to advance, so stretches of silence and long sounds are crossed in one step. With the maximum duration set to 1 the only saving left is the blank after each token frame. The page's alignment is synthetic: tokens spread evenly across the clip with small jitter.

Public sources: Graves et al. 2006, "Connectionist Temporal Classification"; Graves 2012, "Sequence Transduction with Recurrent Neural Networks"; Xu et al. 2023, "Efficient Sequence Transduction by Jointly Predicting Tokens and Durations" (TDT).
