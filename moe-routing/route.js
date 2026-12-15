// Switch-style aux loss. f is the fraction of routed assignments, and a
// capacity drop is still a routed assignment: leaving it out shrinks the
// loss exactly when the router is overloaded. With no drops and a uniform
// dispatch, E · Σ f·P is 1.

import { softmax } from '../framework/tensor.js';

const M = (r, c) => ({ data: new Float32Array(r * c), rows: r, cols: c });

export function route(logits, N, E, k, cap, upto) {
  const g = M(N, E);
  for (let i = 0; i < N; i++) g.data.set(softmax(logits.data.subarray(i * E, (i + 1) * E)), i * E);
  const sel = [];
  for (let i = 0; i < N; i++) {
    sel.push(Array.from({ length: E }, (_, e) => e).sort((a, b) => g.data[i * E + b] - g.data[i * E + a]).slice(0, k));
  }
  const load = new Int32Array(E), drop = new Int32Array(E);
  let drops = 0, assigned = 0;
  // kept[j]: whether the last routed token's j-th chosen expert had room.
  let kept = [];
  for (let i = 0; i <= upto && i < N; i++) {
    kept = [];
    for (const e of sel[i]) {
      if (load[e] < cap) { load[e]++; assigned++; kept.push(true); }
      else { drop[e]++; drops++; kept.push(false); }
    }
  }
  const seen = Math.min(upto, N - 1) + 1;
  const P = new Float32Array(E);
  for (let i = 0; i < seen; i++) for (let e = 0; e < E; e++) P[e] += g.data[i * E + e] / seen;
  const dispatched = assigned + drops;
  const f = new Float32Array(E);
  for (let e = 0; e < E; e++) f[e] = dispatched > 0 ? (load[e] + drop[e]) / dispatched : 0;
  let aux = 0;
  for (let e = 0; e < E; e++) aux += f[e] * P[e];
  aux *= E;
  return { g, sel, load, drop, drops, P, aux, assigned, f, kept };
}

// How one token's chosen experts are mixed. The raw softmax gates of the k
// chosen experts sum to less than 1. With `renorm` they are divided by their
// sum, so they sum to 1 (Mixtral, Qwen3-MoE; DeepSeek-V3 does the same to
// sigmoid scores rather than softmax gates); either way they are
// then multiplied by `scale` (DeepSeek-V3's routed_scaling_factor is 2.5).
// Neither step changes WHICH experts are chosen. The text prints each weight
// to 3 places and a total that is the sum of the printed weights.
// `kept` marks which chosen experts had capacity; a dropped expert computes
// nothing, so it gets weight 0 and renormalization runs over the kept ones.
export function combine(gRow, chosen, renorm, scale, kept = chosen.map(() => true)) {
  const raw = chosen.map((e, i) => (kept[i] ? gRow[e] : 0));
  const sum = raw.reduce((s, x) => s + x, 0);
  const m = Math.max(0, +scale || 0);
  const w = raw.map((x) => (renorm && sum > 0 ? x / sum : x) * m);
  const milli = w.map((x) => Math.round(x * 1000));
  const f3 = (n) => (n / 1000).toFixed(3);
  const text = chosen.map((e, i) => (kept[i] ? `${f3(milli[i])}·e${e}` : `0·e${e} (dropped)`)).join(' + ')
    + `  (weights sum to ${f3(milli.reduce((s, x) => s + x, 0))})`;
  return { weights: w, rawSum: sum, text };
}
