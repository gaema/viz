// A multi-token-prediction (MTP) head is one extra transformer block trained
// with the model. It reads the main model's last hidden state h_i together
// with the embedding of the next token, and predicts the token after it.
// Chained, it drafts k tokens; the full model then verifies them in one pass.
//
// Acceptance at depth j is a1 * decay^(j-1): the first drafted token is
// accepted at a1, and each later one a little less often, because it is
// conditioned on drafts rather than on the model's own hidden state.
// A depth is only reached when every depth before it was accepted, so the
// expected accepted count is a sum of running products.

export function depthAcceptance(k, a1, decay) {
  const K = Math.max(1, Math.min(8, k | 0));
  const a = Math.min(1, Math.max(0, +a1));
  const d = Math.min(1, Math.max(0, +decay));
  const out = [];
  for (let j = 0; j < K; j++) out.push(a * d ** j);
  return out;
}

// Expected tokens per verify pass: the accepted drafts plus one token the
// verify pass always yields (the correction at the first rejection, or a
// bonus token when every draft survives).
export function expectedTokens(acc) {
  let run = 1, sum = 0;
  const reach = [];
  for (const a of acc) { run *= a; reach.push(run); sum += run; }
  return { reach, accepted: sum, tokens: 1 + sum };
}

// Cost of drafting, in full forward passes. A forward is the layers plus the
// output head, and `headShare` is the head's fraction of it. Each drafted
// token runs the MTP block once, one layer's worth of the non-head part, and
// then the full output head again:  (1 - headShare) / layers + headShare.
// In a very large model the head is a few percent of a forward; in a small
// model with a big vocabulary it can be a quarter, and then drafting is not
// nearly free. A separate draft model instead costs `sepCost` of a full
// forward per drafted token.
export function mtpPlan(k, a1, decay, layers, sepCost, headShare = 0) {
  const acc = depthAcceptance(k, a1, decay);
  const e = expectedTokens(acc);
  const L = Math.max(1, layers | 0);
  const hs = Math.min(0.9, Math.max(0, +headShare || 0));
  const perDraft = (1 - hs) / L + hs;
  const draftCost = acc.length * perDraft;
  const sep = Math.max(0, +sepCost) * acc.length;
  return {
    k: acc.length,
    acc,
    reach: e.reach,
    accepted: e.accepted,
    tokens: e.tokens,
    layers: L,
    headShare: hs,
    perDraft,
    draftCost,
    speedup: e.tokens / (1 + draftCost),
    sepDraftCost: sep,
    sepSpeedup: e.tokens / (1 + sep),
  };
}

// The best depth for these settings, searching 1..maxK.
export function bestDepth(a1, decay, layers, maxK = 8, headShare = 0) {
  let best = null;
  for (let k = 1; k <= maxK; k++) {
    const p = mtpPlan(k, a1, decay, layers, 0, headShare);
    if (!best || p.speedup > best.speedup + 1e-12) best = p;
  }
  return best;
}

// The printed numbers of one plan. Every printed figure is exact arithmetic
// on the printed figures before it, so a reader can redo each sum: the
// block share is rounded to 4 places, the head share is a 2-place slider
// value, k is an integer, and each net percent divides the PRINTED tokens
// by 1 + the PRINTED draft cost. (The bars use the unrounded values; the
// two never differ by more than a point.)
export function printed(p) {
  const block = Math.round(((1 - p.headShare) / p.layers) * 1e4);
  const head = Math.round(p.headShare * 1e4);
  const f4 = (n) => (n / 1e4).toFixed(4);
  const tokens = p.tokens.toFixed(2);
  const total = f4(p.k * (block + head));
  const sepCost = p.sepDraftCost.toFixed(2);
  const pctOf = (cost) => (100 * Number(tokens) / (1 + Number(cost))).toFixed(0) + '%';
  return {
    block: f4(block), head: f4(head), perDraft: f4(block + head),
    tokens, total, net: pctOf(total), sepCost, sepNet: pctOf(sepCost),
  };
}

// The best depth AS PRINTED: highest printed net percent, ties broken by
// the unrounded speedup. bestDepth() can pick a depth whose printed percent
// is a point below another depth's (rounding the tokens to 2 places), and a
// readout must never star a depth that prints lower than the one selected.
export function bestShown(a1, decay, layers, maxK = 8, headShare = 0) {
  let best = null, bestPct = -1;
  for (let k = 1; k <= maxK; k++) {
    const p = mtpPlan(k, a1, decay, layers, 0, headShare);
    const pct = parseInt(printed(p).net, 10);
    if (pct > bestPct || (pct === bestPct && p.speedup > best.speedup + 1e-12)) { best = p; bestPct = pct; }
  }
  return best;
}

export function readSentence(p) {
  const s = printed(p);
  return `depth ${p.k}: accepted ${p.accepted.toFixed(2)} of ${p.k} drafts on average, so ${s.tokens} tokens per verify pass; `
    + `each draft costs one block, ${(1 - p.headShare).toFixed(2)}/${p.layers} = ${s.block}`
    + (p.headShare > 0 ? `, + the output head, ${s.head}, = ${s.perDraft}` : '')
    + ` of a forward, × ${p.k} = ${s.total}; net ${s.net} of plain decode at batch 1, where the verify pass costs no more than a plain step`;
}

export function sepSentence(p) {
  const s = printed(p);
  return `A separate draft model with the same acceptance would cost ${s.sepCost} of a forward and net ${s.sepNet}`;
}
