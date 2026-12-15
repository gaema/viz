// CTC vs RNN-T vs TDT on one alignment: frames along x, tokens written so
// far along y. RNN-T climbs one row per token and steps one frame per blank;
// TDT predicts a duration with every step and jumps.
import { mount } from '../framework/layout.js';
import { T, alphaOf } from '../framework/theme.js';
import { BLANK, plan } from './math.js';

function box(ctx, x, y, w, h, fill) { ctx.fillStyle = fill; ctx.fillRect(x, y, w, h); }

mount({
  mount: 'body',
  title: 'transducer — CTC, RNN-T and TDT decoding',
  blurb: 'A speech recogniser turns many audio frames into a few text tokens. CTC labels every frame on its own, with a "blank" for no new token, and then merges repeats and drops blanks: one parallel pass, but no output can see the text already written. RNN-T walks a lattice of (frame, tokens so far): a token moves up a row and stays on the frame, a blank moves on one frame, and each step depends on the last, so decoding takes one step per frame plus one per token. TDT adds a predicted duration to every step and jumps over silence and long sounds, reaching the same text in far fewer steps.',
  prefer: 'canvas2d',
  aspect: '16 / 10',
  controls: (c) => {
    c.stepper('T', { label: 'audio frames T', min: 8, max: 60, step: 2, value: 32 });
    c.stepper('U', { label: 'text tokens U', min: 1, max: 12, step: 1, value: 6 });
    c.stepper('D', { label: 'TDT max duration', min: 1, max: 8, step: 1, value: 4 });
  },
  draw: (page) => {
    const ctx = page.ctx, W = page.W, H = page.H, st = page.state;
    const U = Math.min(st.U | 0, st.T | 0);
    if ((st.U | 0) !== U) page.controls.set('U', U, { silent: true });
    const p = plan(st.T | 0, U, st.D | 0);
    box(ctx, 0, 0, W, H, T.n0);
    const fs = Math.max(8, Math.min(14, H * 0.045));
    ctx.font = `${fs}px sans-serif`;
    ctx.textBaseline = 'middle';
    const pad = Math.max(W * 0.07, fs * 4.5);

    // ---- CTC frame labels --------------------------------------------------
    // T + 1 columns: frames 0 .. T-1 plus the lattice's end node at T.
    const gw = W - pad - W * 0.03, cw = gw / (p.T + 1);
    const yC = H * 0.06, hC = H * 0.06;
    p.frames.forEach((s, t) => {
      box(ctx, pad + t * cw + 1, yC, Math.max(1, cw - 2), hC, s === BLANK ? T.n3 : alphaOf(T.violet, 0.7));
      if (s !== BLANK && cw > 9) { ctx.fillStyle = T.n0; ctx.textAlign = 'center'; ctx.fillText(s, pad + t * cw + cw / 2, yC + hC / 2); }
    });
    ctx.fillStyle = T.n12; ctx.textAlign = 'right';
    ctx.fillText('CTC', pad - 6, yC + hC / 2);

    // ---- the lattice ---------------------------------------------------------
    const yL = yC + hC + Math.max(H * 0.06, fs * 3.2), hL = H * 0.48;
    const rh = hL / (p.U + 1);
    const cx = (t) => pad + t * cw + cw / 2;
    const cy = (u) => yL + hL - (u + 0.5) * rh;
    for (let u = 0; u <= p.U; u++) for (let t = 0; t <= p.T; t++) box(ctx, cx(t) - 1.5, cy(u) - 1.5, 3, 3, t === p.T ? T.n9 : T.n6);
    // RNN-T path: a blank moves one frame on, a token one row up; the last
    // blank leaves frame T-1 for the end node at T.
    ctx.strokeStyle = alphaOf(T.warn, 0.85); ctx.lineWidth = 3;
    ctx.beginPath();
    let pt = { t: 0, u: 0 };
    ctx.moveTo(cx(0), cy(0));
    for (const s of p.rnnt) {
      const nt = s.kind === 'blank' ? s.t + 1 : s.t;
      const nu = s.kind === 'emit' ? s.u + 1 : s.u;
      ctx.lineTo(cx(nt), cy(nu));
      pt = { t: nt, u: nu };
    }
    ctx.stroke();
    // TDT jumps, each drawn its full duration (the last ones end at T)
    ctx.strokeStyle = T.teal; ctx.lineWidth = 2.5;
    for (const s of p.tdt) {
      const nt = s.t + s.d;
      const nu = s.kind === 'emit' ? s.u + 1 : s.u;
      const x0 = cx(s.t), y0 = cy(s.u), x1 = cx(nt), y1 = cy(nu);
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.quadraticCurveTo((x0 + x1) / 2, Math.min(y0, y1) - rh * 0.35, x1, y1);
      ctx.stroke();
      box(ctx, x0 - 3.5, y0 - 3.5, 7, 7, s.kind === 'emit' ? T.gold : T.teal);
    }
    ctx.fillStyle = T.n12; ctx.textAlign = 'right';
    ctx.fillText('tokens', pad - 6, yL + fs * 0.5);
    ctx.fillText('0', pad - 6, cy(0));
    ctx.textAlign = 'center';
    ctx.fillText('frames →', pad + gw / 2, yL + hL + fs * 0.8);
    ctx.textAlign = 'left';
    ctx.fillStyle = T.warn; ctx.fillText('— RNN-T: blank = one frame right, token = one row up', pad, yL - fs * 1.9);
    ctx.fillStyle = T.teal; ctx.fillText(`⌒ TDT: each step jumps up to ${p.maxDur} frames`, pad, yL - fs * 0.7);

    // ---- step counts -----------------------------------------------------
    const yB = yL + hL + H * 0.08, hB = H - yB - H * 0.04;
    const max = Math.max(p.rnntCount, p.ctcSteps);
    const bars = [
      ['CTC: frame outputs, all in one parallel pass', p.ctcSteps, T.violet],
      ['RNN-T: dependent steps', p.rnntCount, T.warn],
      ['TDT: dependent steps', p.tdtCount, T.teal],
    ];
    const bh = hB / bars.length;
    bars.forEach(([label, v, col], i) => {
      const y = yB + i * bh;
      box(ctx, pad, y + 2, gw, bh - 4, T.n3);
      box(ctx, pad, y + 2, gw * (v / max), bh - 4, alphaOf(col, 0.7));
      ctx.fillStyle = T.n12; ctx.textAlign = 'left';
      // On a canvas too short for a label the counts are still in the readout.
      if (bh - 4 >= fs) ctx.fillText(`${label}: ${v}`, pad + 6, y + bh / 2);
    });

    page.setReadout(
      `${p.T} frames, ${p.U} tokens "${p.toks.join('')}". CTC labels all ${p.ctcSteps} frames independently and collapses them to "${p.ctcText}". `
      + `Greedy RNN-T takes ${p.T} blanks + ${p.U} tokens = ${p.rnntCount} steps, each waiting on the last; `
      + `${p.paths.toLocaleString('en-US')} lattice paths produce exactly these ${p.U} tokens, and training sums over all of them. `
      + `TDT with durations up to ${p.maxDur} reaches the same text in ${p.tdtCount} steps (${(100 * p.tdtCount / p.rnntCount).toFixed(0)}% of RNN-T).`,
    );
    page.probe = { ...p, rnnt: undefined, tdt: undefined, last: pt };
  },
});
