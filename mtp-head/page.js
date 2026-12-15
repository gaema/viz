// MTP head: one extra block, trained with the model, reads the model's own
// last hidden state plus the next token's embedding and predicts the token
// after it. Chained k times it drafts k tokens, each paying one block plus
// the output head.
import { mount } from '../framework/layout.js';
import { T, alphaOf } from '../framework/theme.js';
import { bestShown, mtpPlan, printed, readSentence, sepSentence } from './math.js';

const MAX_K = 6;

function box(ctx, x, y, w, h, fill, stroke) {
  ctx.fillStyle = fill;
  ctx.fillRect(x, y, w, h);
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1.5; ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1); }
}

function arrow(ctx, x0, y0, x1, y1, color) {
  ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
  const a = Math.atan2(y1 - y0, x1 - x0), s = 6;
  ctx.beginPath(); ctx.moveTo(x1, y1);
  ctx.lineTo(x1 - s * Math.cos(a - 0.45), y1 - s * Math.sin(a - 0.45));
  ctx.lineTo(x1 - s * Math.cos(a + 0.45), y1 - s * Math.sin(a + 0.45));
  ctx.closePath(); ctx.fill();
}

mount({
  mount: 'body',
  title: 'MTP head — a draft layer built into the model',
  blurb: 'A multi-token-prediction head is one extra transformer block trained alongside the model. It takes the model\'s own last hidden state and the embedding of the next token, and predicts the token after that, through the model\'s own output head. Chained, it drafts several tokens; the full model checks them all in one pass, as in speculative decoding. Because the draft starts from the model\'s own hidden state it agrees with the model often, and because it is one block rather than a second model it costs little: one layer plus the output head, which every drafted token still pays in full. In a very large model that head is a few percent of a forward; in a small model with a big vocabulary it can be a quarter, and drafting gets expensive. Each extra depth is accepted less often, since it builds on drafts instead of on the model\'s state, so there is a best depth.',
  prefer: 'canvas2d',
  aspect: '16 / 10',
  controls: (c) => {
    c.stepper('k', { label: 'draft depth k', min: 1, max: MAX_K, step: 1, value: 2 });
    c.slider('a1', { label: 'first-draft acceptance', min: 0.3, max: 0.95, step: 0.01, value: 0.85 });
    c.slider('decay', { label: 'acceptance kept per extra depth', min: 0.5, max: 1, step: 0.01, value: 0.75 });
    c.stepper('layers', { label: 'model layers L', min: 4, max: 96, step: 4, value: 48 });
    c.slider('head', { label: 'output head share of a forward', min: 0, max: 0.3, step: 0.01, value: 0.03 });
    c.slider('sep', { label: 'separate draft model cost (forwards)', min: 0, max: 0.3, step: 0.01, value: 0.1 });
  },
  draw: (page) => {
    const ctx = page.ctx, W = page.W, H = page.H, st = page.state;
    const p = mtpPlan(st.k, st.a1, st.decay, st.layers, st.sep, st.head);
    const best = bestShown(st.a1, st.decay, st.layers, MAX_K, st.head);
    ctx.fillStyle = T.n0;
    ctx.fillRect(0, 0, W, H);
    const fs = Math.max(11, Math.min(14, H * 0.03));
    ctx.font = `${fs}px sans-serif`;
    ctx.textBaseline = 'middle';

    // ---- top: the model stack, its hidden state, and the MTP chain --------
    const pad = W * 0.04;
    const topY = H * 0.08, topH = H * 0.42;
    const stackW = W * 0.16;
    const nBars = Math.min(12, p.layers);
    const barH = topH / (nBars * 1.35);
    for (let i = 0; i < nBars; i++) {
      const y = topY + topH - (i + 1) * barH * 1.35;
      box(ctx, pad, y, stackW, barH, T.n3);
    }
    ctx.fillStyle = T.n12; ctx.textAlign = 'center';
    ctx.fillText(`main model, ${p.layers} layers`, pad + stackW / 2, topY + topH + fs);
    const hx = pad + stackW, hy = topY + barH * 0.6;
    const chainX = hx + W * 0.06;
    const slotW = (W - pad - chainX) / MAX_K;
    const bw = slotW * 0.78, bh = topH * 0.3;
    const by = topY + topH * 0.18;
    arrow(ctx, hx + 2, hy, chainX - 4, by + bh / 2, T.accent);
    ctx.fillStyle = T.accent; ctx.textAlign = 'left';
    ctx.fillText('h (last hidden state)', hx + 4, hy - fs);
    for (let j = 0; j < MAX_K; j++) {
      const x = chainX + j * slotW;
      const on = j < p.k;
      const reach = on ? p.reach[j] : 0;
      box(ctx, x, by, bw, bh, on ? alphaOf(T.teal, 0.25 + 0.6 * reach) : T.n3, on ? T.teal : null);
      ctx.fillStyle = on ? T.n12 : T.n6; ctx.textAlign = 'center';
      ctx.fillText('MTP', x + bw / 2, by + bh * 0.35);
      ctx.fillText(`block ${j + 1}`, x + bw / 2, by + bh * 0.7);
      // input: the embedding of the token this depth conditions on
      ctx.fillStyle = on ? T.n12 : T.n6;
      ctx.fillText(`emb(t+${j + 1})`, x + bw / 2, by - fs * 0.9);
      // output chip: the drafted token, shaded by the chance it is reached and kept
      const cy = by + bh + topH * 0.12, ch = topH * 0.16;
      box(ctx, x, cy, bw, ch, on ? alphaOf(T.gold, 0.15 + 0.75 * reach) : T.n3);
      ctx.fillStyle = on ? T.n12 : T.n6;
      ctx.fillText(on ? `t+${j + 2}  ${(100 * reach).toFixed(0)}%` : '—', x + bw / 2, cy + ch / 2);
      if (on) arrow(ctx, x + bw / 2, by + bh + 1, x + bw / 2, cy - 2, T.n6);
      if (on && j + 1 < p.k) arrow(ctx, x + bw + 1, by + bh / 2, x + slotW - 2, by + bh / 2, T.teal);
    }
    ctx.fillStyle = T.n12; ctx.textAlign = 'left';
    ctx.fillText('kept with this chance (all earlier drafts must survive)', chainX, by + bh + topH * 0.38);

    // ---- bottom: net speedup by depth, MTP vs a separate draft model -------
    const gx = pad, gy = H * 0.62, gw = W - pad * 2, gh = H * 0.3;
    const plans = [];
    for (let k = 1; k <= MAX_K; k++) plans.push(mtpPlan(k, st.a1, st.decay, st.layers, st.sep, st.head));
    // Both series share the scale, so both set its top.
    const vmax = Math.max(2, ...plans.map((q) => Math.max(q.speedup, q.sepSpeedup))) * 1.05;
    const colW = gw / MAX_K;
    box(ctx, gx, gy, gw, gh, T.n3);
    const yOf = (v) => gy + gh - gh * (v / vmax);
    plans.forEach((q, i) => {
      const x = gx + i * colW + colW * 0.12;
      const w = colW * 0.36;
      const sel = q.k === p.k;
      box(ctx, x, yOf(q.speedup), w, gy + gh - yOf(q.speedup), sel ? T.accent : alphaOf(T.accent, 0.45));
      box(ctx, x + w + 2, yOf(q.sepSpeedup), w, gy + gh - yOf(q.sepSpeedup), sel ? T.warn : alphaOf(T.warn, 0.4));
      ctx.fillStyle = T.n12; ctx.textAlign = 'center';
      ctx.fillText(`k=${q.k}${q.k === best.k ? ' ★' : ''}`, x + w, gy + gh + fs);
    });
    const y1 = yOf(1);
    ctx.fillStyle = T.n12; ctx.fillRect(gx, y1, gw, 1.5);
    ctx.textAlign = 'left';
    ctx.fillText('plain decode = 1.00', gx + 4, y1 - fs * 0.7);
    ctx.fillStyle = T.accent;
    ctx.fillText('■ MTP head', gx + 4, gy - fs * 0.8);
    ctx.fillStyle = T.warn;
    ctx.fillText(`■ separate draft at ${(+st.sep).toFixed(2)} of a forward per token, same acceptance`, gx + W * 0.16, gy - fs * 0.8);

    page.setReadout(
      `${readSentence(p)}. `
      + `${sepSentence(p)}. `
      + `Best depth here: ${best.k} (net ${printed(best).net}).`,
    );
    page.probe = { ...p, best: best.k };
  },
});
