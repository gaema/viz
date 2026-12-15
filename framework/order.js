// Curriculum order -- mirrors the family/slug order in ../index.html. The
// shared mount() framework (layout.js) imports this to build the in-demo
// prev/next navigation strip. KEEP IN SYNC with index.html when pages are
// added or reordered (the catalogue is the source of truth for the card grid;
// this is the flat ordered list the per-page nav walks).
export const ORDER = [
  // A -- Foundational primitives
  { slug: 'matmul', family: 'A' },
  { slug: 'dot-product', family: 'A' },
  { slug: 'dtype-bits', family: 'A' },
  { slug: 'softmax', family: 'A' },
  // B -- Attention
  { slug: 'qkv-projection', family: 'B' },
  { slug: 'scaled-dot-attention', family: 'B' },
  { slug: 'qk-norm', family: 'B' },
  { slug: 'multi-head', family: 'B' },
  { slug: 'gqa-mqa', family: 'B' },
  { slug: 'cross-layer-kv', family: 'B' },
  { slug: 'causal-mask', family: 'B' },
  { slug: 'fill-in-the-middle', family: 'B' },
  { slug: 'attention-patterns', family: 'B' },
  { slug: 'kv-cache', family: 'B' },
  { slug: 'rope', family: 'B' },
  { slug: 'mrope', family: 'B' },
  { slug: 'flash-attention', family: 'B' },
  { slug: 'sparse-attention-select', family: 'B' },
  { slug: 'attention-sinks', family: 'B' },
  { slug: 'sage-attention', family: 'B' },
  // C -- Transformer block
  { slug: 'tokenization', family: 'C' },
  { slug: 'embedding', family: 'C' },
  { slug: 'ngram-embedding', family: 'C' },
  { slug: 'mlp-gated', family: 'C' },
  { slug: 'activations', family: 'C' },
  { slug: 'normalization', family: 'C' },
  { slug: 'residual-stream', family: 'C' },
  { slug: 'lm-head', family: 'C' },
  { slug: 'transformer-block', family: 'C' },
  { slug: 'prefill-vs-decode', family: 'C' },
  { slug: 'sampling', family: 'C' },
  { slug: 'hyper-connections', family: 'C' },
  { slug: 'sequence-packing', family: 'C' },
  // D -- Mixture of Experts
  { slug: 'moe-routing', family: 'D' },
  { slug: 'moe-balance', family: 'D' },
  { slug: 'per-token-compute', family: 'D' },
  { slug: 'expert-placement', family: 'D' },
  // E -- Non-transformer sequence (SSM)
  { slug: 'ssm-scan', family: 'E' },
  { slug: 'mamba-block', family: 'E' },
  { slug: 'gated-deltanet', family: 'E' },
  { slug: 'delta-rule-gates', family: 'E' },
  { slug: 'hybrid-by-layer', family: 'E' },
  // F -- CNN / vision
  { slug: 'convolution', family: 'F' },
  { slug: 'receptive-field', family: 'F' },
  { slug: 'pooling', family: 'F' },
  { slug: 'feature-maps', family: 'F' },
  { slug: 'batchnorm', family: 'F' },
  { slug: 'residual-block', family: 'F' },
  { slug: 'depthwise-separable', family: 'F' },
  { slug: 'patch-embedding', family: 'F' },
  // G -- Quantization / multimodal
  { slug: 'quantization', family: 'G' },
  { slug: 'ternary-weights', family: 'G' },
  { slug: 'structured-sparsity', family: 'G' },
  { slug: 'vram-budget', family: 'G' },
  { slug: 'multimodal-inject', family: 'G' },
  { slug: 'contrastive-encoder', family: 'G' },
  { slug: 'vlm-connector', family: 'G' },
  { slug: 'log-mel', family: 'G' },
  { slug: 'transducer', family: 'G' },
  { slug: 'rotation-quant', family: 'G' },
  // H -- End-to-end (capstone) + training
  { slug: 'forward-pass', family: 'H' },
  { slug: 'backprop', family: 'H' },
  { slug: 'lora', family: 'H' },
  { slug: 'muon', family: 'H' },
  { slug: 'activation-recompute', family: 'H' },
  { slug: 'training-numerics', family: 'H' },
  { slug: 'quantization-aware-training', family: 'H' },
  { slug: 'distillation', family: 'H' },
  // I -- Real-model grounding: real weights, fetched at runtime
  { slug: 'real-embeddings', family: 'I' },
  { slug: 'real-attention', family: 'I' },
  { slug: 'real-logits', family: 'I' },
  { slug: 'logit-lens', family: 'I' },
  { slug: 'real-neurons', family: 'I' },
  { slug: 'real-quant', family: 'I' },
  { slug: 'real-kv-cache', family: 'I' },
  { slug: 'real-generate', family: 'I' },
  { slug: 'real-vision', family: 'I' },
  // J -- Serving-time mechanisms
  { slug: 'paged-attention', family: 'J' },
  { slug: 'radix-attention', family: 'J' },
  { slug: 'kv-fusion', family: 'J' },
  { slug: 'rope-splice', family: 'J' },
  { slug: 'unified-radix', family: 'J' },
  { slug: 'kv-fabric', family: 'J' },
  { slug: 'continuous-batching', family: 'J' },
  { slug: 'chunked-prefill', family: 'J' },
  { slug: 'speculative-decoding', family: 'J' },
  { slug: 'mtp-head', family: 'J' },
  { slug: 'windowed-mtp', family: 'J' },
  { slug: 'block-diffusion', family: 'J' },
  { slug: 'kv-eviction', family: 'J' },
  { slug: 'disaggregation', family: 'J' },
  { slug: 'attn-expert-split', family: 'J' },
  { slug: 'kv-quant', family: 'J' },
  { slug: 'mla', family: 'J' },
  { slug: 'ring-attention', family: 'J' },
  { slug: 'context-extension', family: 'J' },
  { slug: 'constrained-decoding', family: 'J' },
  { slug: 'parallelism', family: 'J' },
  { slug: 'context-editing', family: 'J' },
  { slug: 'prefix-routing', family: 'J' },
  { slug: 'hybrid-cache-allocator', family: 'J' },
  { slug: 'batch-invariance', family: 'J' },
  { slug: 'kv-tiering', family: 'J' },
  { slug: 'suffix-decoding', family: 'J' },
  { slug: 'context-parallelism', family: 'J' },
  { slug: 'ulysses', family: 'J' },
  { slug: 'dual-batch-overlap', family: 'J' },
  // K — Diffusion & generative
  { slug: 'diffusion-noise', family: 'K' },
  { slug: 'diffusion-sampler', family: 'K' },
  { slug: 'guidance', family: 'K' },
  { slug: 'dit', family: 'K' },
  { slug: 'latent-space', family: 'K' },
  { slug: 'few-step-distillation', family: 'K' },
  { slug: 'self-forcing', family: 'K' },
  { slug: 'teacache', family: 'K' },
  { slug: 'video-time', family: 'K' },
  { slug: 'audio-tokens', family: 'K' },
  { slug: 'ar-vs-diffusion-images', family: 'K' },
  { slug: 'diffusion-lm', family: 'K' },
  // L — Reasoning
  { slug: 'thinking-tokens', family: 'L' },
  { slug: 'pass-at-k', family: 'L' },
  { slug: 'grpo-advantage', family: 'L' },
  { slug: 'verifier-selection', family: 'L' },
];

// Family letter -> display name. Used for the in-demo picker's <optgroup>
// labels, and kept beside ORDER so adding a family is one edit rather than two
// (the letters were previously only in the section COMMENTS above, which no
// code could read).
export const FAMILIES = {
  A: 'Foundational primitives',
  B: 'Attention',
  C: 'Transformer block',
  D: 'Mixture of Experts',
  E: 'Non-transformer sequence (SSM)',
  F: 'CNN / vision',
  G: 'Quantization / multimodal',
  H: 'End-to-end (capstone) + training',
  I: 'Real-model grounding',
  J: 'Serving-time mechanisms',
  K: 'Diffusion & generative',
  L: 'Reasoning',
};

// Resolve the current page's slug from an explicit override or the URL path
// (…/<slug>/index.html or …/<slug>/). Returns '' when not on a demo page.
export function currentSlug(override) {
  if (override) return override;
  if (typeof location === 'undefined') return '';
  const parts = location.pathname.split('/').filter(Boolean);
  if (!parts.length) return '';
  const last = parts[parts.length - 1];
  return /\.html?$/.test(last) ? (parts[parts.length - 2] || '') : last;
}

// neighbours for the nav strip: { index, total, prev, next, family }
export function neighbours(slug) {
  const i = ORDER.findIndex((e) => e.slug === slug);
  if (i < 0) return { index: -1, total: ORDER.length, prev: null, next: null, family: '' };
  return { index: i, total: ORDER.length, prev: ORDER[i - 1] || null, next: ORDER[i + 1] || null, family: ORDER[i].family };
}
