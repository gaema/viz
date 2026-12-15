// Group-wise affine quant. The zero-point is part of the reconstruction:
// x' = (q - z) * s, with z = round(-min / s). Storing min and adding s*q
// disagrees with that whenever -min/s is not an integer.

export function qGroup(vals, bits) {
  let lo = Infinity, hi = -Infinity;
  for (const v of vals) { if (v < lo) lo = v; if (v > hi) hi = v; }
  const levels = (1 << bits) - 1;
  const s = (hi - lo) / levels || 1e-9;
  const z = Math.round(-lo / s);
  const q = vals.map((v) => Math.max(0, Math.min(levels, Math.round(v / s) + z)));
  const deq = q.map((c) => (c - z) * s);
  return { s, lo, hi, z, levels, q, deq };
}

// One reconstruction level per code. The same (k - z) * s the bars draw,
// not min + s*k. Those two grids differ when -min/s is not an integer.
// The printed ratio is 16 divided by the bits string on the page, not a
// second rounding of the true ratio. Those two strings differ.
// `overhead` is the per-group bits: a 16-bit scale + 8-bit zero point for
// affine; a scale alone for the code books (fp32 for NF4, fp16 for IQ4_NL);
// for a K-quant sub-block of G in a super-block of N, two 6-bit codes plus
// its share of the fp16 pair, 12 + 32·G/N.
export function compressionLabel(bits, group, overhead = 24) {
  const eff = bits + overhead / group;
  const shown = eff.toFixed(2);
  const times = (16 / Number(shown)).toFixed(2);
  return { shown, times, text: `16 / ${shown} = ${times}×` };
}

// The hover equation multiplies the scale it prints. Rounding the true
// reconstruction is a different digit once that scale has been shortened.
export function weightTip(x, group, index, levels) {
  if (group.kind === 'k') return kTip(x, group, index, levels);
  const z = group.z;
  const q = group.q[index];
  // Affine: the multiplier of s is (q − z). Code book: it is the table entry.
  // The printed product uses the PRINTED multiplier: a code-book entry is
  // shown at 4 places, widened only if no printed scale reproduces the bar.
  const xs = Number(x).toFixed(3);
  const barXp = ((group.table ? group.table[q] : q - z) * group.s).toFixed(3);
  let multS = group.table ? group.tableText(q) : String(q - z), s = group.s.toFixed(3);
  search: for (let e = 4; e <= (group.kind === 'nf4' ? 10 : 4); e++) {
    if (e > 4) multS = group.table[q].toFixed(e);
    for (let d = 3; d <= 12; d++) {
      const shown = group.s.toFixed(d);
      if ((Number(multS) * Number(shown)).toFixed(3) === barXp) { s = shown; break search; }
    }
  }
  const xp = (Number(multS) * Number(s)).toFixed(3);
  const err = (Number(xs) - Number(xp)).toFixed(4);
  const text = group.table
    ? `x = ${xs} fp16\nq = ${q} (of 0..${levels})  →  x′ = table[q]·s = ${multS}·${s} = ${xp}\nerr = ${err}`
    : `x = ${xs} fp16\nq = ${q} (of 0..${levels})  →  x′ = (q − z)·s = ${xp}\nerr = ${err}   [s=${s} z=${z}]`;
  return { s, z, q, x: xs, xp, err, text };
}

// Non-uniform 4-bit code books: 16 fixed values, scaled per group, so the
// levels crowd near zero where most weights sit. NF4 (QLoRA,
// bitsandbytes) places them at quantiles of a normal distribution in
// [−1, 1], scaled by the group's absolute maximum. IQ4_NL (llama.cpp) is an
// int8 table, 8 levels each side, whose range reaches further on the
// negative side (−127 vs +113); this page sets the scale so the group's
// largest-magnitude weight lands on −127, whichever its sign. That is the
// starting scale of llama.cpp's reference quantizer and one of the 15
// candidates its main quantizer tries (that one starts from max/+127, picks
// the best candidate and refits by least squares), so llama.cpp's error is
// lower than the page's.
export const NF4 = [
  -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
  -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
  0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
  0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
];
export const IQ4_NL = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

export function qCodebook(vals, kind) {
  const table = kind === 'nf4' ? NF4 : IQ4_NL;
  let m = 0;
  for (const v of vals) if (Math.abs(v) > Math.abs(m)) m = v;
  const s = (kind === 'nf4' ? Math.abs(m) : m / -127) || 1e-9;
  const q = vals.map((v) => {
    let best = 0;
    for (let k = 1; k < table.length; k++) if (Math.abs(table[k] * s - v) < Math.abs(table[best] * s - v)) best = k;
    return best;
  });
  const deq = q.map((k) => table[k] * s);
  const tableText = (k) => (kind === 'nf4' ? table[k].toFixed(4) : String(table[k]));
  return { s, z: null, levels: table.length - 1, table, tableText, q, deq, kind };
}

// K-quant super-block (the shape of GGUF's Q4_K): each sub-block (one group
// here) is 4-bit affine, x′ = q·s − m with m = −min(0, smallest x) ≥ 0, and
// the sub-blocks' own s and m are then quantized to 6 bits against one
// super-block pair (ds, dm), stored in fp16. Here the super-block is the
// whole 64-weight row; Q4_K uses 256 weights in 8 sub-blocks of 32, which
// comes to 4.5 bits per weight.
export function kSuper(row, G) {
  const S = [], Mn = [];
  for (let g0 = 0; g0 < row.length; g0 += G) {
    const grp = row.slice(g0, g0 + G);
    const lo = Math.min(0, ...grp), hi = Math.max(...grp);
    S.push((hi - lo) / 15 || 1e-9); Mn.push(-lo);
  }
  const ds = Math.max(...S) / 63 || 1e-9, dm = Math.max(...Mn) / 63 || 1e-9;
  return { ds, dm, sc: S.map((s) => Math.max(1, Math.round(s / ds))), mc: Mn.map((m) => Math.round(m / dm)) };
}

// One sub-block, given its super-block. sc/mc are the 6-bit codes (0..63).
export function qKGroup(vals, sup, gi) {
  const s = sup.ds * sup.sc[gi], m = sup.dm * sup.mc[gi];
  const q = vals.map((v) => Math.max(0, Math.min(15, Math.round((v + m) / s))));
  const deq = q.map((k) => k * s - m);
  return { s, m, sc: sup.sc[gi], mc: sup.mc[gi], ds: sup.ds, dm: sup.dm, z: null, levels: 15, q, deq, kind: 'k' };
}

// Bits per weight: 4 + two 6-bit codes per sub-block + two fp16 per super-block.
export const kBits = (G, superSize) => 4 + 12 / G + 32 / superSize;

// The hover prints s′ = ds·sc and m′ = dm·mc with enough digits that
// q·s′ − m′ reproduces the bar to 3 places.
function kTip(x, group, index, levels) {
  const q = group.q[index];
  const xs = Number(x).toFixed(3);
  const barXp = (q * group.s - group.m).toFixed(3);
  let sS = group.s.toFixed(3), mS = group.m.toFixed(3);
  for (let d = 3; d <= 12; d++) {
    const a = group.s.toFixed(d), b = group.m.toFixed(d);
    if ((q * Number(a) - Number(b)).toFixed(3) === barXp) { sS = a; mS = b; break; }
  }
  const xp = (q * Number(sS) - Number(mS)).toFixed(3);
  const err = (Number(xs) - Number(xp)).toFixed(4);
  const text = `x = ${xs} fp16\nq = ${q} (of 0..${levels})  →  x′ = q·s′ − m′ = ${q}·${sS} − ${mS} = ${xp}\nerr = ${err}   [s′ = ds·${group.sc}, m′ = dm·${group.mc}: 6-bit codes]`;
  return { s: sS, z: null, q, x: xs, xp, err, text };
}

export function reconLevels(group) {
  if (group.kind === 'k') return Array.from({ length: 16 }, (_, k) => k * group.s - group.m);
  if (group.table) return group.table.map((t) => t * group.s);
  const { s, z, levels } = group;
  const out = [];
  for (let k = 0; k <= levels; k++) out.push((k - z) * s);
  return out;
}
