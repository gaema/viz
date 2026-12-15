// Hashed n-gram embedding: the last n token ids hash into a row of a big
// table, one row per head, and the rows are added to the hidden state early
// in the stack. Huge in parameters, nearly free per token.
import { mount } from '../framework/layout.js';
import { T, alphaOf } from '../framework/theme.js';
import { collisions, cost, fmtBytes, fmtCount, MAX_HEADS, ngramAt, pct, rowsFor } from './math.js';

const WORDS = ['the', 'cat', 'sat', 'on', 'the', 'mat', 'and', 'the', 'cat', 'ran'];
const VOCAB = {};
const IDS = WORDS.map((w) => (VOCAB[w] ??= 1000 + 7919 * Object.keys(VOCAB).length));
const BYTES = 2; // a 16-bit table

function box(ctx, x, y, w, h, fill, stroke) {
  ctx.fillStyle = fill;
  ctx.fillRect(x, y, w, h);
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1.5; ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1); }
}

mount({
  mount: 'body',
  title: 'n-gram embedding — a lookup table for short phrases',
  blurb: 'An ordinary embedding has one row per token. An n-gram embedding also looks up the last two or three tokens together, so a phrase gets a vector of its own, added to the hidden state near the bottom of the stack (at the second layer in the models that ship one). There are far too many phrases for one row each, so the phrase is hashed into a large table, by several heads with different hashes. Two phrases that land on the same row in one head share that head\'s vector; they are only truly confused when they collide in every head. A lookup reads a few rows and multiplies nothing, so the table can hold billions of numbers, even in slower memory, while each token reads a few kilobytes.',
  prefer: 'canvas2d',
  aspect: '16 / 10',
  controls: (c) => {
    c.select('rows', { label: 'rows per head', options: ['1000', '100000', '1000000', '10000000'], value: '1000000' });
    c.select('heads', { label: 'hash heads', options: ['1', '2', '4', '8'], value: '4' });
    c.select('distinct', { label: 'distinct n-grams in use', options: ['10000', '1000000', '10000000', '100000000'], value: '1000000' });
    c.select('n', { label: 'n (tokens per n-gram)', options: ['2', '3'], value: '3' });
    c.select('width', { label: 'model width', options: ['1024', '2048', '4096'], value: '2048' });
    c.stepper('pos', { label: 'token position', min: 0, max: WORDS.length - 1, step: 1, value: 8 });
  },
  draw: (page) => {
    const ctx = page.ctx, W = page.W, H = page.H, st = page.state;
    const rows = +st.rows, heads = st.heads | 0, n = +st.n, width = +st.width, distinct = +st.distinct;
    const pos = Math.max(0, Math.min(WORDS.length - 1, st.pos | 0));
    const gram = ngramAt(IDS, pos, n);
    const hit = rowsFor(gram, heads, rows);
    const co = collisions(distinct, rows, heads);
    const cs = cost(rows, width, heads, BYTES);
    const words = WORDS.slice(pos - gram.length + 1, pos + 1).join(' ');

    ctx.fillStyle = T.n0;
    ctx.fillRect(0, 0, W, H);
    const fs = Math.max(11, Math.min(14, H * 0.03));
    ctx.font = `${fs}px sans-serif`;
    ctx.textBaseline = 'middle';
    const pad = W * 0.04;

    // ---- the token tape with the n-gram bracketed ------------------------
    const tapeY = H * 0.06, tapeH = H * 0.08;
    const cw = (W - pad * 2) / WORDS.length;
    WORDS.forEach((w, i) => {
      const inGram = i <= pos && i > pos - gram.length;
      box(ctx, pad + i * cw + 2, tapeY, cw - 4, tapeH, inGram ? alphaOf(T.teal, 0.55) : T.n3, i === pos ? T.teal : null);
      ctx.fillStyle = T.n12; ctx.textAlign = 'center';
      ctx.fillText(w, pad + i * cw + cw / 2, tapeY + tapeH / 2);
    });

    // ---- one table slice per head, the hit row marked ---------------------
    const colTop = tapeY + tapeH + H * 0.07, colH = H * 0.3;
    const colGap = (W - pad * 2) / MAX_HEADS;
    const colW = colGap * 0.5;
    for (let h = 0; h < MAX_HEADS; h++) {
      const x = pad + h * colGap + (colGap - colW) / 2;
      const on = h < heads;
      box(ctx, x, colTop, colW, colH, on ? alphaOf(T.accent, 0.18) : T.n3);
      if (on) {
        const y = colTop + colH * (hit[h] / rows);
        box(ctx, x - 3, y - 3, colW + 6, 6, T.gold);
        ctx.strokeStyle = alphaOf(T.teal, 0.6); ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(pad + pos * cw + cw / 2, tapeY + tapeH); ctx.lineTo(x + colW / 2, y); ctx.stroke();
      }
      ctx.fillStyle = on ? T.n12 : T.n6; ctx.textAlign = 'center';
      ctx.fillText(on ? `head ${h + 1}` : 'off', x + colW / 2, colTop + colH + fs);
      if (on) ctx.fillText(`row ${fmtCount(hit[h])}`, x + colW / 2, colTop + colH + fs * 2.2);
    }

    // ---- collision odds by head count --------------------------------------
    const gy = H * 0.7, gh = H * 0.22, gw = W - pad * 2;
    box(ctx, pad, gy, gw, gh, T.n3);
    const bw = gw / MAX_HEADS;
    for (let h = 1; h <= MAX_HEADS; h++) {
      const c = collisions(distinct, rows, h);
      const x = pad + (h - 1) * bw + bw * 0.12, w = bw * 0.36;
      const sel = h === heads;
      box(ctx, x, gy + gh * (1 - c.shared), w, gh * c.shared, sel ? T.warn : alphaOf(T.warn, 0.4));
      box(ctx, x + w + 2, gy + gh * (1 - c.blurred), w, Math.max(1, gh * c.blurred), sel ? T.accent : alphaOf(T.accent, 0.45));
      ctx.fillStyle = T.n12; ctx.textAlign = 'center';
      ctx.fillText(`${h}`, x + w, gy + gh + fs);
      if (sel) {
        // Above the bar when there is room; inside its top when the bar
        // reaches the legend row.
        const above = gy + gh * (1 - c.blurred) - fs * 0.8;
        const ty = above < gy + fs * 0.4 ? gy + fs * 0.9 : above;
        const label = pct(c.blurred), tw = ctx.measureText(label).width;
        ctx.fillStyle = alphaOf(T.n0, 0.9);
        ctx.fillRect(x + w * 1.5 - tw / 2 - 3, ty - fs * 0.65, tw + 6, fs * 1.3);
        ctx.fillStyle = T.n12;
        ctx.fillText(label, x + w * 1.5, ty);
      }
    }
    ctx.textAlign = 'left';
    ctx.fillStyle = T.warn;
    ctx.fillText('■ shares its row in one head', pad + 4, gy - fs * 0.8);
    ctx.fillStyle = T.accent;
    ctx.fillText('■ shares it in every head (indistinguishable)', pad + gw * 0.36, gy - fs * 0.8);

    page.setReadout(
      `"${words}" hashes to rows ${hit.map(fmtCount).join(', ')} of ${fmtCount(rows)} in ${heads} head(s). `
      + `With ${fmtCount(distinct)} distinct n-grams in use, it shares its row in a head ${pct(co.shared)} of the time `
      + `and is indistinguishable from another n-gram ${pct(co.blurred)} of the time. `
      + `The table holds ${fmtCount(cs.params)} numbers (${fmtBytes(cs.tableBytes)} at 16 bits); `
      + `a token reads ${heads} row(s) of ${cs.headWidth} = ${cs.headWidth * heads} numbers (${fmtBytes(cs.readBytes)}), `
      + `${pct(cs.readShare)} of the table, with no matrix multiply.`,
    );
    page.probe = { hit, co, cs, words };
  },
});
