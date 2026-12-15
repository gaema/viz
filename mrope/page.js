// M-RoPE: every token gets a (time, height, width) position and the rotary
// pairs are split between the three axes. On an image grid, plain RoPE puts
// the patch below `cols` positions away; M-RoPE puts it one away on height.
// Partial rotary leaves some pairs unrotated, carrying no position.
import { mount } from '../framework/layout.js';
import { T, alphaOf } from '../framework/theme.js';
import { axisCounts, axisOf, idText, layout, offsets, score, sections } from './math.js';

const PAIRS = 32;
const SHADE_LO = 0.5; // scores at or below this get the lightest shade
const MODES = [
  { value: 'rope', label: 'RoPE: raster order, one position' },
  { value: 'mrope', label: 'M-RoPE, contiguous blocks (Qwen2-VL)' },
  { value: 'mrope-i', label: 'M-RoPE, interleaved (Qwen3-VL)' },
];
const AXIS_HUE = { raster: 'n9', t: 'violet', h: 'teal', w: 'gold' };

function box(ctx, x, y, w, h, fill, stroke) {
  ctx.fillStyle = fill;
  ctx.fillRect(x, y, w, h);
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 2; ctx.strokeRect(x + 1, y + 1, w - 2, h - 2); }
}

mount({
  mount: 'body',
  title: 'M-RoPE — position on three axes, and partial rotary',
  blurb: 'Plain RoPE gives every token one position. An image laid out in reading order then puts each patch\'s neighbour below a whole row away, so the model sees it as far. M-RoPE gives each token three positions — time, height and width — and splits the rotary pairs between them; on text all three are equal, so nothing changes there. How the pairs are split matters: handing each axis a contiguous block gives height and width only the slow pairs, which barely move across a small image, while interleaving gives every axis fast pairs too. Partial rotary rotates only some of the pairs and leaves the rest without any position. Pick a query patch and compare how each scheme scores the others.',
  prefer: 'canvas2d',
  aspect: '16 / 10',
  controls: (c) => {
    c.select('mode', { label: 'position scheme', options: MODES, value: 'mrope-i' });
    c.select('frac', { label: 'rotary fraction', options: ['1', '0.5', '0.25'], value: '1' });
    c.slider('base', { label: 'rotary base', min: 20, max: 10000, step: 10, value: 100 });
    c.stepper('rows', { label: 'image rows', min: 2, max: 6, step: 1, value: 4 });
    c.stepper('cols', { label: 'image cols', min: 2, max: 8, step: 1, value: 6 });
    c.stepper('qr', { label: 'query row', min: 0, max: 5, step: 1, value: 1 });
    c.stepper('qc', { label: 'query col', min: 0, max: 7, step: 1, value: 1 });
  },
  draw: (page) => {
    const ctx = page.ctx, W = page.W, H = page.H, st = page.state;
    const rows = st.rows | 0, cols = st.cols | 0;
    const qr = Math.min(rows - 1, st.qr | 0), qc = Math.min(cols - 1, st.qc | 0);
    if ((st.qr | 0) !== qr) page.controls.set('qr', qr, { silent: true });
    if ((st.qc | 0) !== qc) page.controls.set('qc', qc, { silent: true });
    const seq = layout([{ type: 'text', n: 2 }, { type: 'image', rows, cols }, { type: 'text', n: 2 }]);
    const sec = sections(PAIRS, +st.frac);
    const mode = st.mode;
    const patch = (r, c) => seq[2 + r * cols + c];
    const q = patch(qr, qc);
    const scores = [];
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) scores.push(score(q, patch(r, c), sec, mode, st.base));
    const others = scores.filter((_, i) => i !== qr * cols + qc);
    // One fixed shading scale for every mode, so a flat map LOOKS flat: a
    // per-mode min-max stretch would paint any spread, however small, as a
    // full gradient.
    const lo = SHADE_LO, hi = 1, low = Math.min(...others);

    ctx.fillStyle = T.n0;
    ctx.fillRect(0, 0, W, H);
    const fs = Math.max(11, Math.min(14, H * 0.03));
    ctx.font = `${fs}px sans-serif`;
    ctx.textBaseline = 'middle';
    const pad = W * 0.04;

    // ---- the image grid, coloured by score against the query --------------
    const gx = pad, gy = Math.max(H * 0.1, fs * 3), gw = W * 0.55, gh = H * 0.62;
    const cw = gw / cols, ch = gh / rows;
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
      const s = scores[r * cols + c];
      const t = Math.max(0, Math.min(1, (s - lo) / (hi - lo)));
      const isQ = r === qr && c === qc;
      box(ctx, gx + c * cw + 2, gy + r * ch + 2, cw - 4, ch - 4, alphaOf(T.accent, 0.08 + 0.85 * t), isQ ? T.gold : null);
      ctx.fillStyle = t > 0.6 ? T.n0 : T.n12; ctx.textAlign = 'center';
      ctx.fillText(isQ ? 'query' : s.toFixed(3), gx + c * cw + cw / 2, gy + r * ch + ch / 2);
    }
    ctx.fillStyle = T.n12; ctx.textAlign = 'left';
    ctx.fillText('score against the query patch', gx, gy - fs * 2);
    ctx.fillStyle = T.n9;
    ctx.fillText(`shade ${lo} → 1, the same in every mode; lowest here ${low.toFixed(3)}`, gx, gy - fs * 0.8);

    // ---- the rotary pairs, coloured by the axis each follows --------------
    const px = W * 0.64, pw = W - pad - px, py = gy, ph = gh;
    const rowH = ph / PAIRS;
    for (let i = 0; i < PAIRS; i++) {
      const rotated = i < sec.rotated;
      const ax = rotated ? axisOf(i, sec, mode) : null;
      box(ctx, px, py + i * rowH + 0.5, pw * 0.55, Math.max(1, rowH - 1), rotated ? alphaOf(T[AXIS_HUE[ax]], 0.75) : T.n3);
    }
    ctx.fillStyle = T.n12; ctx.textAlign = 'left';
    ctx.fillText('rotary pairs', px, py - fs);
    ctx.fillText('fast', px + pw * 0.6, py + rowH);
    ctx.fillText('slow', px + pw * 0.6, py + sec.rotated * rowH - rowH);
    if (sec.plain) ctx.fillText('no position', px + pw * 0.6, py + (sec.rotated + sec.plain / 2) * rowH);
    const legend = mode === 'rope' ? [['raster', 'raster index']] : [['t', 'time'], ['h', 'height'], ['w', 'width']];
    legend.forEach(([k, name], i) => {
      ctx.fillStyle = T[AXIS_HUE[k]];
      ctx.fillText(`■ ${name}`, px, py + ph + fs * (1.2 + i * 1.3));
    });

    // ---- readout -------------------------------------------------------------
    const below = qr + 1 < rows ? patch(qr + 1, qc) : patch(qr - 1, qc);
    const right = qc + 1 < cols ? patch(qr, qc + 1) : patch(qr, qc - 1);
    const ob = offsets(q, below);
    const sb = score(q, below, sec, mode, st.base), sr = score(q, right, sec, mode, st.base);
    const counts = axisCounts(sec, mode);
    page.setReadout(
      `query patch ${idText(q)}, raster index ${q.raster}. `
      + `Its vertical neighbour is ${Math.abs(ob.raster)} away in raster order and ${Math.abs(ob.h)} away on the height axis. `
      + `Under ${MODES.find((m) => m.value === mode).label}: vertical neighbour ${sb.toFixed(3)}, horizontal neighbour ${sr.toFixed(3)}. `
      + `${sec.rotated} of ${PAIRS} pairs rotate${mode === 'rope' ? '' : ` (time ${counts.t}, height ${counts.h}, width ${counts.w})`}; `
      + `${sec.plain} carry no position. Text after the image resumes at index ${seq[2 + rows * cols].t}.`,
    );
    page.probe = { q, sb, sr, sec, low };
  },
});
