# contrastive-encoder — CLIP and SigLIP

> **▶ [Open this demo](index.html)** · [all demos →](../index.html)

Two towers, one for images and one for text, each map their input to a unit vector. Training shows them a batch of `B` matching image-caption pairs and pulls each image toward its own caption and away from the other `B − 1`. The whole objective lives in the `B × B` grid of cosine similarities, multiplied by a learned logit scale `t`: rows are images, columns are captions, and the diagonal holds the matching pairs.

| Loss | Each cell becomes | What one cell depends on | Formula |
|---|---|---|---|
| CLIP (softmax) | a probability within its row (and, for the caption side, its column) | its whole row and column | `½·(mean −log softmax_row[diag] + mean −log softmax_col[diag])` |
| SigLIP (sigmoid) | an independent yes/no, `σ(t·cos + b)` | itself | `−(1/B)·Σ over all B² cells of log σ(z·(t·cos + b))`, `z = +1` on the diagonal, `−1` elsewhere |

That coupling is the practical difference. CLIP's softmax needs every score in a row before it can normalise, so a batch split across chips must gather all embeddings in one place first; SigLIP's cells can be computed in chunks. SigLIP also starts its bias at `b = −10`, because in a batch of `B` only `B` of the `B²` cells are matches. CLIP starts the scale at `t = 1/0.07 ≈ 14.3` and caps it at 100; SigLIP starts it at 10.

After training the same grid gives a classifier with no extra training (zero-shot): write one caption per class ("a photo of a dog"), embed them, and read an image's row of scaled similarities the way the loss reads it: a softmax over the classes for CLIP, an independent `σ(t·cos + b)` per class for SigLIP (those need not sum to 1; the top class is the same either way). Click a row to pick the image; the bars on the right are those probabilities, and the readout counts how many images in the batch pick their own caption.

**Training progress** is a stand-in for real training: at 0 each image vector is unrelated to its caption, at 1 it lands exactly on it, and in between it is a mix of the two. Embeddings are 16-dimensional and seeded. Hover a cell to see its cosine, its probability and what else its loss reads (the dimmed cells are the ones it does not).

Public sources: Radford et al. 2021, "Learning Transferable Visual Models From Natural Language Supervision" (CLIP); Zhai et al. 2023, "Sigmoid Loss for Language Image Pre-Training" (SigLIP).

## Render tier

Canvas2D only: a grid of at most 8 × 8 cells and a bar chart.

## Wiring

- [`math.js`](math.js): `makeBatch`, `similarity`, `clipLoss`, `siglipLoss`, `zeroShot`, `accuracy`. Pure functions, tested in `math.test.mjs` (`node contrastive-encoder/math.test.mjs`).
- [`page.js`](page.js): controls `mode`, `train`, `B`, `scale`, `bias`, `seed`, restored from the URL by the framework.
