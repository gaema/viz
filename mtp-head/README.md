# MTP head — a draft layer built into the model

> **▶ [Open this demo](index.html)** · [all demos →](../index.html)

A multi-token-prediction (MTP) head is one extra transformer block trained with the model. At each position it combines the model's last hidden state with the embedding of the next token, runs one block, and predicts the token after that through the model's own output head. DeepSeek-V3 trains its model this way, and several current open models ship one such layer inside the checkpoint.

At inference the head is a draft: chained `k` times it proposes `k` tokens, and the full model verifies them in one pass, exactly as in [speculative decoding](../speculative-decoding/README.md). Two things make it a better draft than a separate small model. It starts from the model's own hidden state, so it agrees with the model often (DeepSeek-V3 reports 85-90% acceptance for its second token). And it is one block out of `L`. A drafted token still pays the full output head, so it costs `(1 − h)/L + h` of a forward, where `h` is the head's share of one. In a very large model `h` is a few percent and drafting is nearly free; in a small model with a large vocabulary the head can be a quarter of a forward, and depth gets expensive fast. The page's `output head share` slider sets `h`.

Depth `j` is accepted at `a1 · decay^(j-1)`, and it only counts when every earlier draft survived, so the expected tokens per verify pass are `1 + Σ_j Π_{i≤j} a_i`. Each extra depth adds less, which gives a best depth for every setting. The bars compare the MTP head with a separate draft model of the same acceptance and a chosen cost per token. Both are priced at batch 1, where verifying `k+1` positions costs no more than one plain step; with many sequences per step the verify pass itself gets expensive, as [speculative decoding](../speculative-decoding/README.md) shows with its batch and ridge controls. [windowed MTP](../windowed-mtp/README.md) then asks what context such a draft needs to read.

Public sources: the DeepSeek-V3 technical report (MTP modules and their acceptance rate); Gloeckle et al. 2024, "Better & Faster Large Language Models via Multi-token Prediction".
