// Three ways an ASR decoder turns T audio frames into U text tokens.
//
// CTC: one output per frame, from the frame alone, including a "blank".
//   Collapse repeats, drop blanks, and what is left is the text. Every frame
//   is decided independently, so it runs in one parallel pass, but no output
//   can depend on the text already written.
// RNN-T: a joint network scores (frame t, tokens so far u). Emitting a token
//   moves up a row and stays on the frame; emitting blank moves to the next
//   frame. Each step depends on the last, and a full decode takes T + U steps.
// TDT: the same lattice, but every step also predicts a DURATION, how many
//   frames to skip. Long stretches of silence or of one token are jumped,
//   so a decode takes far fewer steps.

export const BLANK = '_';

// CTC collapse: merge runs of the same symbol, then remove blanks.
export function ctcCollapse(frames) {
  const out = [];
  let prev = null;
  for (const s of frames) {
    if (s !== prev && s !== BLANK) out.push(s);
    prev = s;
  }
  return out;
}

// Frame-level CTC labels for tokens aligned to frames: a token occupies its
// frame and every other frame is blank. CTC emits at most one label per
// frame, so `at` must be strictly increasing (align() guarantees it). The
// page's tokens are distinct letters; a token repeated on adjacent frames
// would need a blank frame between the copies or the collapse merges them.
export function ctcFrames(T, tokens, at) {
  const f = new Array(T).fill(BLANK);
  tokens.forEach((tok, i) => { f[at[i]] = tok; });
  return f;
}

// Paths through the RNN-T lattice that produce exactly U tokens over T
// frames: every arrangement of T blanks and U emits that ends in a blank,
// which is C(T + U - 1, U).
export function rnntPathCount(T, U) {
  let c = 1;
  for (let i = 1; i <= U; i++) c = (c * (T - 1 + i)) / i;
  return Math.round(c);
}

// Place U tokens on T frames (U <= T): spread across the clip with small,
// deterministic jitter, one token per frame at most, strictly increasing.
// Returns the frame of each token.
export function align(T, U) {
  const n = Math.max(0, Math.min(U | 0, T | 0));
  const at = [];
  for (let i = 0; i < n; i++) {
    const base = ((i + 0.5) * T) / n;
    const jitter = ((i * 7919) % 5) - 2;
    at.push(Math.round(base + jitter * 0.3 * (T / n) / 2));
  }
  // Clamp so token i has room for the i tokens before it and the n-1-i after.
  for (let i = 0; i < n; i++) at[i] = Math.max(i, Math.min(T - n + i, at[i]));
  for (let i = 1; i < n; i++) if (at[i] <= at[i - 1]) at[i] = at[i - 1] + 1;
  return at;
}

// Greedy RNN-T steps along an alignment: at each frame, emit that frame's
// tokens (one step each), then one blank to leave the frame.
export function rnntSteps(T, at) {
  const steps = [];
  let u = 0;
  for (let t = 0; t < T; t++) {
    while (u < at.length && at[u] === t) { steps.push({ t, u, kind: 'emit' }); u++; }
    steps.push({ t, u, kind: 'blank' });
  }
  return steps;
}

// Greedy TDT steps: emit each token with a duration that jumps to the next
// token's frame (0 if it is on the same frame), capped at maxDur; cross any
// remaining gap with blanks of up to maxDur frames each.
export function tdtSteps(T, at, maxDur) {
  const D = Math.max(1, maxDur | 0);
  const steps = [];
  let t = 0, u = 0;
  while (t < T) {
    if (u < at.length && at[u] === t) {
      const next = u + 1 < at.length ? at[u + 1] : T;
      const d = Math.min(D, next - t);
      steps.push({ t, u, kind: 'emit', d });
      u++; t += d;
    } else {
      const target = u < at.length ? at[u] : T;
      const d = Math.min(D, target - t);
      steps.push({ t, u, kind: 'blank', d });
      t += d;
    }
  }
  return steps;
}

export function plan(T, U, maxDur) {
  const at = align(T, U);
  const toks = Array.from({ length: U }, (_, i) => String.fromCharCode(97 + (i % 26)));
  const frames = ctcFrames(T, toks, at);
  const rn = rnntSteps(T, at);
  const td = tdtSteps(T, at, maxDur);
  return {
    T, U, maxDur, at, toks, frames,
    ctcText: ctcCollapse(frames).join(''),
    ctcSteps: T,
    rnnt: rn,
    tdt: td,
    rnntCount: rn.length,
    tdtCount: td.length,
    paths: rnntPathCount(T, U),
  };
}
