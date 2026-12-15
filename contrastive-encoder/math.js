// Contrastive image-text training on one batch, and zero-shot use after it.
// Two towers embed B images and their B captions as unit vectors; the B x B
// grid of cosine similarities is the whole story. CLIP turns each row (and
// each column) into a softmax over the batch and asks for the diagonal.
// SigLIP scores every cell on its own with a sigmoid: diagonal cells should
// say yes, every other cell no.

// Small seeded generator, so a seed always draws the same batch.
function rng(seed) {
  let a = (seed >>> 0) || 1;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function unit(v) {
  const n = Math.hypot(...v) || 1;
  return v.map((x) => x / n);
}

function randUnit(r, d) {
  const v = [];
  for (let k = 0; k < d; k++) {
    // Box-Muller: a direction drawn uniformly on the sphere.
    const u = Math.max(1e-12, r()), w = r();
    v.push(Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * w));
  }
  return unit(v);
}

// `align` stands for training progress: 0 = the two towers are unrelated,
// 1 = each image lands exactly on its caption.
export function makeBatch(B, d, align, seed) {
  const r = rng(seed * 7919 + 13);
  const a = Math.max(0, Math.min(1, align));
  const texts = [], images = [];
  for (let k = 0; k < B; k++) {
    const t = randUnit(r, d), n = randUnit(r, d);
    texts.push(t);
    images.push(unit(t.map((x, j) => a * x + (1 - a) * n[j])));
  }
  return { images, texts };
}

const dot = (u, v) => u.reduce((s, x, j) => s + x * v[j], 0);

// S[a][b] = cosine of image a with caption b (both are unit vectors).
export function similarity(images, texts) {
  return images.map((u) => texts.map((v) => dot(u, v)));
}

function softmax(row) {
  const m = Math.max(...row);
  const e = row.map((x) => Math.exp(x - m));
  const s = e.reduce((p, x) => p + x, 0);
  return e.map((x) => x / s);
}

export const sigmoid = (x) => 1 / (1 + Math.exp(-x));

// CLIP: logits = scale * S. Loss = mean over images of -log p(own caption |
// image), averaged with the same over captions. Every probability depends on
// its whole row (or column), so the batch has to be gathered in one place.
export function clipLoss(S, scale) {
  const B = S.length;
  const rowP = S.map((row) => softmax(row.map((s) => scale * s)));
  const colP = S[0].map((_, b) => softmax(S.map((row) => scale * row[b])));
  let li = 0, lt = 0;
  for (let k = 0; k < B; k++) { li -= Math.log(rowP[k][k]); lt -= Math.log(colP[k][k]); }
  return { loss: (li / B + lt / B) / 2, imageLoss: li / B, textLoss: lt / B, rowP, colP };
}

// SigLIP: each cell is its own yes/no question. z = +1 on the diagonal and
// -1 elsewhere; loss = -(1/B) * sum over all B*B cells of log sigmoid(z *
// (scale * s + bias)). The bias starts very negative (-10 in the paper)
// because almost every cell is a "no".
export function siglipLoss(S, scale, bias) {
  const B = S.length;
  const P = S.map((row) => row.map((s) => sigmoid(scale * s + bias)));
  let sum = 0;
  for (let a = 0; a < B; a++) for (let b = 0; b < B; b++) {
    const z = a === b ? 1 : -1;
    // log sigmoid(x) computed stably as -log(1 + e^-x).
    const x = z * (scale * S[a][b] + bias);
    sum += x >= 0 ? -Math.log1p(Math.exp(-x)) : x - Math.log1p(Math.exp(x));
  }
  return { loss: -sum / B, P };
}

// Zero-shot: each caption is a class name ("a photo of a dog"); an image's
// row of scaled similarities is the classifier, read as a softmax.
export function zeroShot(row, scale) {
  const p = softmax(row.map((s) => scale * s));
  let best = 0;
  for (let k = 1; k < p.length; k++) if (p[k] > p[best]) best = k;
  return { p, best };
}

// Top-1 accuracy of zero-shot over the batch: how many images pick their
// own caption.
export function accuracy(S) {
  let n = 0;
  S.forEach((row, a) => { if (row.indexOf(Math.max(...row)) === a) n++; });
  return n;
}
