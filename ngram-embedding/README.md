# n-gram embedding — a lookup table for short phrases

> **▶ [Open this demo](index.html)** · [all demos →](../index.html)

An ordinary [embedding](../embedding/README.md) has one row per token id. An n-gram embedding also looks up the last `n` tokens together (two or three), so a short phrase gets a vector of its own, which is added to the hidden state early in the stack. Qwen4-35B-A3B and Qwen3.8-Flash-Next ship one, injected at the second layer, and in both it holds a large share of all parameters.

There are far more phrases than any table can hold, so the phrase's ids are hashed: the full ids, in order, are mixed into a 32-bit value and taken `mod rows`. Several heads hash the same phrase, each with its own seed and into its own slice of the table, and their rows are joined into one vector of the model's width. Two phrases that land on the same row in one head share that head's slice; they are fully confused only when they collide in every head. With `V` phrases in use and `R` rows, one head shares a row about `1 − e^{−V/R}` of the time, while all `H` heads collide together about `V / R^H` of the time.

The cost is unusual. The table has `rows × width` numbers, which can be billions, yet a token reads one row per head, `width` numbers in all, and multiplies nothing. So the table adds memory and almost no compute, and it can sit in slower memory with only the rows in use fetched. The page's hash and seeds are illustrative, not any model's.

Public sources: Svenstrup et al. 2017, "Hash Embeddings for Efficient Word Representations"; the Qwen4-35B-A3B and Qwen3.8-Flash-Next model cards and configs.
