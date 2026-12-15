// Contrastive image-text encoder: CLIP's softmax loss against SigLIP's
// sigmoid loss on one batch, then zero-shot classification with the same
// similarity grid.
import { mount } from '../framework/layout.js';
import { T, alphaOf } from '../framework/theme.js';
import { accuracy, clipLoss, makeBatch, sigmoid, siglipLoss, similarity, zeroShot } from './math.js';

const CLASSES = ['cat', 'dog', 'car', 'tree', 'boat', 'bird', 'cup', 'shoe'];
const DIM = 16;
let grid = null;     // {x, y, cell, B} of the similarity grid, for hit tests
let picked = 0;      // the image row read as a zero-shot classifier

function compute(st) {
  const B = st.B | 0;
  const { images, texts } = makeBatch(B, DIM, st.train, st.seed | 0);
  const S = similarity(images, texts);
  const sig = st.mode === 'SigLIP (sigmoid)';
  const L = sig ? siglipLoss(S, st.scale, st.bias) : clipLoss(S, st.scale);
  return { B, S, sig, L, P: sig ? L.P : L.rowP };
}

function cellAt(x, y) {
  if (!grid) return null;
  const c = Math.floor((x - grid.x) / grid.cell), r = Math.floor((y - grid.y) / grid.cell);
  return r >= 0 && r < grid.B && c >= 0 && c < grid.B ? { r, c } : null;
}

mount({
  mount: 'body',
  title: 'contrastive-encoder — CLIP and SigLIP',
  blurb: 'An image tower and a text tower each turn their input into a unit vector, and training pulls each image toward its own caption and away from every other caption in the batch. The grid is the batch: row = image, column = caption, and each cell starts from the cosine similarity × a learned scale t; the grid prints what the loss turns that into. CLIP reads each row (and each column) as a softmax over the batch, so every cell depends on its whole row and the batch must be gathered in one place. SigLIP asks each cell its own yes/no question through a sigmoid, so cells are independent and the batch can be split across chips. Slide training progress to align the towers. After training, any list of captions is a classifier: the picked image\'s row is a zero-shot prediction, read as a softmax under CLIP and as separate yes/no probabilities under SigLIP. Click a row to pick an image; hover a cell to see what its loss depends on.',
  prefer: 'canvas2d',
  aspect: '16 / 9',
  controls: (c) => {
    c.select('mode', { label: 'loss', options: ['CLIP (softmax)', 'SigLIP (sigmoid)'], value: 'CLIP (softmax)' });
    c.slider('train', { label: 'training progress', min: 0, max: 1, step: 0.05, value: 0.25 });
    c.stepper('B', { label: 'batch size', min: 2, max: 8, value: 6 });
    c.slider('scale', { label: 'logit scale t', min: 1, max: 100, step: 0.1, value: 14.3 });
    c.slider('bias', { label: 'bias b (SigLIP only)', min: -15, max: 0, step: 0.5, value: -10 });
    c.slider('seed', { label: 'seed', min: 0, max: 99, step: 1, value: 3 });
  },
  onPointer: (page, ev) => {
    if (ev.type !== 'down') return;
    const hit = cellAt(ev.x, ev.y);
    if (hit) { picked = hit.r; page.redraw(); }
  },
  draw: (page) => {
    const ctx = page.ctx, W = page.W, H = page.H, st = page.state;
    const { B, S, sig, L, P } = compute(st);
    if (picked >= B) picked = B - 1;
    ctx.fillStyle = T.n0;
    ctx.fillRect(0, 0, W, H);
    const fs = Math.max(9, Math.min(13, H * 0.03));
    const font = (px, bold) => `${bold ? 'bold ' : ''}${px}px ui-monospace, monospace`;

    // ---- the similarity grid ----
    const labW = fs * 7, top = fs * 5;
    const cell = Math.max(14, Math.min((W * 0.5 - labW - 20) / B, (H - top - fs * 4) / B));
    const gx = 16 + labW, gy = top;
    grid = { x: gx, y: gy, cell, B };
    const hover = page.pointer.over ? cellAt(page.pointer.x, page.pointer.y) : null;

    ctx.fillStyle = T.n14; ctx.font = font(fs, true); ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic';
    ctx.fillText(sig ? 'σ(t·cos + b) per cell' : 'softmax(t·cos) along each row', gx, gy - fs * 3);
    ctx.font = font(fs * 0.85); ctx.fillStyle = T.n11;
    ctx.fillText('captions →', gx, gy - fs * 1.6);
    ctx.save(); ctx.textAlign = 'center';
    for (let b = 0; b < B; b++) ctx.fillText(CLASSES[b], gx + b * cell + cell / 2, gy - fs * 0.4);
    ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
    for (let a = 0; a < B; a++) {
      ctx.fillStyle = a === picked ? T.accent : T.n11;
      ctx.font = font(fs * 0.85, a === picked);
      ctx.fillText(`img ${CLASSES[a]}`, gx - 6, gy + a * cell + cell / 2);
    }
    ctx.restore();

    for (let a = 0; a < B; a++) for (let b = 0; b < B; b++) {
      const x = gx + b * cell, y = gy + a * cell;
      // A hovered cell's loss depends on its row and column under CLIP, on
      // itself alone under SigLIP; everything else dims.
      const dep = !hover || (sig ? (a === hover.r && b === hover.c) : (a === hover.r || b === hover.c));
      ctx.fillStyle = T.n2; ctx.fillRect(x, y, cell - 2, cell - 2);
      ctx.fillStyle = alphaOf(a === b ? T.ok : T.bad, (0.12 + 0.88 * P[a][b]) * (dep ? 1 : 0.25));
      ctx.fillRect(x, y, cell - 2, cell - 2);
      if (a === b) { ctx.strokeStyle = T.n14; ctx.lineWidth = 1.5; ctx.strokeRect(x + 0.75, y + 0.75, cell - 3.5, cell - 3.5); }
      if (cell >= fs * 3) {
        ctx.fillStyle = T.n14; ctx.font = font(fs * 0.8); ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
        ctx.fillText(P[a][b].toFixed(2), x + cell / 2 - 1, y + cell / 2 - 1);
      }
    }
    ctx.strokeStyle = T.accent; ctx.lineWidth = 2;
    ctx.strokeRect(gx - 1, gy + picked * cell - 1, B * cell, cell);
    ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic';
    ctx.fillStyle = T.n11; ctx.font = font(fs * 0.8);
    ctx.fillText('diagonal = matching pairs (want high) · elsewhere = mismatches (want low)', 16, gy + B * cell + fs * 1.4);

    // ---- right side: the loss, then zero-shot for the picked image ----
    const rx = W * 0.55, rw = W - rx - 16;
    let y = top - fs * 3;
    ctx.fillStyle = T.n14; ctx.font = font(fs, true);
    ctx.fillText(sig ? 'SigLIP loss' : 'CLIP loss', rx, y); y += fs * 1.5;
    ctx.font = font(fs * 0.85); ctx.fillStyle = T.n12;
    // CLIP's total is computed from the two printed side losses, and the
    // readout repeats that same string, so canvas and readout never differ.
    const lossShown = sig ? L.loss.toFixed(3)
      : (((+L.imageLoss.toFixed(3)) + (+L.textLoss.toFixed(3))) / 2).toFixed(4);
    const lines = sig
      ? ['−(1/B)·Σ over all B² cells of log σ(z·(t·cos + b))', 'z = +1 on the diagonal, −1 elsewhere', `= ${L.loss.toFixed(3)}  (B = ${B}, t = ${(+st.scale).toFixed(1)}, b = ${(+st.bias).toFixed(1)})`]
      : ['½·(mean −log p(own caption | image)', '   + mean −log p(own image | caption))', `= ½·(${L.imageLoss.toFixed(3)} + ${L.textLoss.toFixed(3)}) = ${lossShown}`, `(chance level: log ${B} = ${Math.log(B).toFixed(3)})`];
    for (const ln of lines) { ctx.fillText(ln, rx, y); y += fs * 1.35; }
    y += fs * 0.6;

    // Zero-shot reads the picked row the way the loss does: a softmax over
    // the captions for CLIP, an independent σ(t·cos + b) per caption for
    // SigLIP (those need not sum to 1). The pick is the largest cosine
    // either way: σ saturates to 1.0 at large t, so ties are broken there.
    const z = sig ? (() => {
      const row = S[picked], p = row.map((c) => sigmoid(st.scale * c + st.bias));
      return { p, best: row.indexOf(Math.max(...row)) };
    })() : zeroShot(S[picked], st.scale);
    ctx.fillStyle = T.n14; ctx.font = font(fs, true);
    ctx.fillText(`zero-shot: img ${CLASSES[picked]} vs "a photo of a …"`, rx, y); y += fs * 1.2;
    ctx.fillStyle = T.n11; ctx.font = font(fs * 0.8);
    ctx.fillText(sig ? 'σ(t·cos + b) per caption: need not sum to 100%' : 'softmax(t·cos) over captions: sums to 100%', rx, y); y += fs * 1.2;
    const barH = Math.max(8, Math.min(fs * 1.4, (H - y - fs * 3) / B - 4));
    const lab = fs * 5;
    for (let b = 0; b < B; b++) {
      const yy = y + b * (barH + 4);
      ctx.fillStyle = b === z.best ? T.n14 : T.n11; ctx.font = font(fs * 0.85, b === z.best);
      ctx.textBaseline = 'middle';
      ctx.fillText(CLASSES[b], rx, yy + barH / 2);
      ctx.fillStyle = T.n2; ctx.fillRect(rx + lab, yy, rw - lab - fs * 4, barH);
      ctx.fillStyle = b === picked ? T.ok : T.accent;
      ctx.fillRect(rx + lab, yy, (rw - lab - fs * 4) * z.p[b], barH);
      ctx.fillStyle = T.n12;
      ctx.fillText(`${(100 * z.p[b]).toFixed(1)}%`, rx + rw - fs * 3.6, yy + barH / 2);
    }
    ctx.textBaseline = 'alphabetic';
    const verdict = z.best === picked ? 'right' : `wrong (true: ${CLASSES[picked]})`;
    ctx.fillStyle = z.best === picked ? T.ok : T.bad; ctx.font = font(fs * 0.85, true);
    ctx.fillText(`prediction: ${CLASSES[z.best]} — ${verdict}`, rx, y + B * (barH + 4) + fs);

    if (hover) {
      const { r: a, c: b } = hover;
      page.setTip(sig
        ? `img ${CLASSES[a]} × "${CLASSES[b]}"\ncos = ${S[a][b].toFixed(3)}, t·cos = ${(st.scale * S[a][b]).toFixed(2)}\nσ(t·cos + b) = ${P[a][b].toFixed(3)}  (${a === b ? 'want 1' : 'want 0'})\ndepends on this cell only`
        : `img ${CLASSES[a]} × "${CLASSES[b]}"\ncos = ${S[a][b].toFixed(3)}, t·cos = ${(st.scale * S[a][b]).toFixed(2)}\nrow softmax = ${P[a][b].toFixed(3)}  (${a === b ? 'want 1' : 'want 0'})\ndepends on every cell in its row (and its column, for the caption side)`);
    }

    const acc = accuracy(S);
    page.probe = { loss: L.loss, acc, B, picked, best: z.best };
    let o = `${sig ? 'SigLIP' : 'CLIP'} loss ${lossShown} on a batch of ${B}; zero-shot top-1: ${acc} of ${B} images pick their own caption.\n`;
    o += sig
      ? 'Each cell is an independent yes/no, so the batch can be split across chips with no all-gather of the softmax; the bias starts at −10 because almost every cell is a "no".'
      : `Each row is a softmax over the whole batch: raising one wrong caption's score lowers every other probability in that row. CLIP starts t at 1/0.07 ≈ 14.3 and caps it at 100.`;
    page.setReadout(o);
  },
});
