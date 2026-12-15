// Multi-axis RoPE (M-RoPE) and partial rotary.
//
// Plain RoPE gives each token one position and rotates every dimension pair
// by position * theta_i. Images are 2-D, so laying patches out in raster order
// puts a patch's vertical neighbour `cols` positions away. M-RoPE gives each
// token three positions -- time, height, width -- and splits the rotary pairs
// into three sections, each rotated by one axis. Text tokens get the same
// value on all three axes, which makes M-RoPE identical to RoPE on text.
//
// Partial rotary rotates only a fraction of the pairs; the rest carry no
// position at all.

// Lay out a sequence of text runs and images. Text: t = h = w = the running
// index. An image of rows x cols starting at s: t = s, h = s + r, w = s + c.
// The next token starts one past the largest index the image used.
export function layout(segments) {
  const toks = [];
  let s = 0, raster = 0;
  for (const seg of segments) {
    if (seg.type === 'text') {
      for (let i = 0; i < seg.n; i++) { toks.push({ kind: 'text', t: s, h: s, w: s, raster }); s++; raster++; }
    } else {
      const R = Math.max(1, seg.rows | 0), C = Math.max(1, seg.cols | 0);
      for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) {
        toks.push({ kind: 'image', r, c, t: s, h: s + r, w: s + c, raster });
        raster++;
      }
      s += Math.max(R, C);
    }
  }
  return toks;
}

// How many of `pairs` rotary pairs each axis gets. With 32 pairs the split is
// 8 / 12 / 12 (time / height / width), the same proportions as Qwen2-VL's
// 16 / 24 / 24 of 64. `fraction` < 1 rotates only the first pairs.
export function sections(pairs, fraction) {
  const P = Math.max(0, pairs | 0);
  const rot = Math.max(0, Math.min(P, Math.round(P * Math.max(0, Math.min(1, +fraction)))));
  const t = Math.round(rot / 4);
  const h = Math.round((rot - t) / 2);
  const w = rot - t - h;
  return { pairs: P, rotated: rot, plain: P - rot, t, h, w };
}

// Which axis a rotated pair follows. Pair 0 spins fastest and the last
// rotated pair slowest.
//   'rope'    -- one position, the raster index, for every pair
//   'mrope'   -- contiguous blocks (Qwen2-VL): time takes the fastest pairs,
//                height the middle block, width the slowest block
//   'mrope-i' -- interleaved (Qwen3-VL): t, h, w, t, h, w, ... so every
//                axis gets fast and slow pairs alike
export function axisOf(pair, sec, mode) {
  if (mode === 'mrope-i') return ['t', 'h', 'w'][pair % 3];
  if (mode !== 'mrope') return 'raster';
  if (pair < sec.t) return 't';
  if (pair < sec.t + sec.h) return 'h';
  return 'w';
}

// Rotated pairs per axis under a scheme.
export function axisCounts(sec, mode) {
  const n = { raster: 0, t: 0, h: 0, w: 0 };
  for (let i = 0; i < sec.rotated; i++) n[axisOf(i, sec, mode)]++;
  return n;
}

function axisPos(tok, pair, sec, mode) {
  return tok[axisOf(pair, sec, mode)];
}

// Attention score between two tokens carrying the SAME content vector, each
// pair of unit length: rotation leaves sum(|pair|^2 cos(angle_q - angle_k)),
// so the score is the mean over pairs of cos(theta_i * (pos_q - pos_k)), and
// every unrotated pair contributes cos(0) = 1. It is 1 at distance 0 and
// falls with distance; its shape is what the positions encode.
export function score(q, k, sec, mode, base) {
  const b = base > 1 ? base : 10000;
  let s = 0;
  for (let i = 0; i < sec.pairs; i++) {
    if (i >= sec.rotated) { s += 1; continue; }
    const theta = Math.pow(b, -i / sec.rotated);
    s += Math.cos(theta * (axisPos(q, i, sec, mode) - axisPos(k, i, sec, mode)));
  }
  return s / sec.pairs;
}

// Offsets between two tokens in each mode, as the sentence prints them.
export function offsets(q, k) {
  return { raster: k.raster - q.raster, t: k.t - q.t, h: k.h - q.h, w: k.w - q.w };
}

export function idText(tok) {
  return `(t ${tok.t}, h ${tok.h}, w ${tok.w})`;
}
