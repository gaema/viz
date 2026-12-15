// Log-mel front end: windows -> spectrum -> triangular mel filters -> log.
// The window length trades time detail for frequency detail; the hop sets
// the frame rate a speech model reads.
import { mount } from '../framework/layout.js';
import { T, alphaOf } from '../framework/theme.js';
import { logMel, melFilters, power, signal, summary } from './math.js';

const RATE = 8000, SECONDS = 1;
const X = signal(RATE, SECONDS);
// The spectrum depends only on window and hop; the filters on window and
// filter count. Cache them apart so a filter-count click skips the DFT.
let powCache = { sig: '', pow: null };
let melCache = { sig: '', filt: null, lm: null };

function compute(st) {
  const s = summary(RATE, SECONDS, st.winMs, st.hopMs, st.nMel | 0);
  const ps = `${s.win}|${s.hop}`;
  if (ps !== powCache.sig) powCache = { sig: ps, pow: power(X, s.win, s.hop) };
  const ms = `${ps}|${s.nMel}`;
  if (ms !== melCache.sig) {
    const filt = melFilters(s.nMel, s.win, RATE);
    melCache = { sig: ms, filt, lm: logMel(powCache.pow, filt) };
  }
  return { s, pow: powCache.pow, filt: melCache.filt, lm: melCache.lm };
}

// Heat map of rows (time) x cols (frequency, low at the bottom), each value
// mapped between the map's own min and max on a log scale.
function heat(ctx, rows, x, y, w, h, logScale) {
  if (!rows.length) return;
  const nT = rows.length, nF = rows[0].length;
  let lo = Infinity, hi = -Infinity;
  const v = rows.map((r) => Array.from(r, (a) => (logScale ? Math.log10(Math.max(1e-10, a)) : a)));
  for (const r of v) for (const a of r) { if (a < lo) lo = a; if (a > hi) hi = a; }
  lo = Math.max(lo, hi - 6);
  const cw = w / nT, ch = h / nF;
  for (let t = 0; t < nT; t++) for (let f = 0; f < nF; f++) {
    const z = hi > lo ? Math.max(0, (v[t][f] - lo) / (hi - lo)) : 0;
    if (z < 0.04) continue;
    ctx.fillStyle = alphaOf(T.accent, Math.min(1, z));
    ctx.fillRect(x + t * cw, y + h - (f + 1) * ch, Math.ceil(cw), Math.ceil(ch));
  }
}

mount({
  mount: 'body',
  title: 'log-mel — what a speech model hears',
  blurb: 'Most speech recognisers do not read the raw waveform (some self-supervised models and audio codecs do). They cut it into short overlapping windows, take the spectrum of each, pool that spectrum through triangular filters spaced like human pitch perception — narrow at low frequencies, wide at high ones — and take the log. The window length is the trade: a long window tells close pitches apart but blurs when things happen; a short one catches the click and smears the tone. The hop decides how many frames per second the model receives. The test sound is a steady tone, a rising sweep and a short click.',
  prefer: 'canvas2d',
  aspect: '16 / 11',
  controls: (c) => {
    c.slider('winMs', { label: 'window (ms)', min: 8, max: 64, step: 2, value: 32 });
    c.slider('hopMs', { label: 'hop (ms)', min: 4, max: 32, step: 1, value: 10 });
    c.stepper('nMel', { label: 'mel filters', min: 8, max: 64, step: 4, value: 32 });
  },
  draw: (page) => {
    const ctx = page.ctx, W = page.W, H = page.H, st = page.state;
    const { s, pow, lm, filt } = compute(st);
    ctx.fillStyle = T.n0;
    ctx.fillRect(0, 0, W, H);
    const fs = Math.max(11, Math.min(14, H * 0.028));
    ctx.font = `${fs}px sans-serif`;
    ctx.textBaseline = 'middle';
    const pad = Math.max(W * 0.07, fs * 4), w = W - pad - W * 0.03;

    // ---- linear-frequency spectrogram -----------------------------------
    const y1 = H * 0.06, h1 = H * 0.3;
    ctx.fillStyle = T.n3; ctx.fillRect(pad, y1, w, h1);
    heat(ctx, pow, pad, y1, w, h1, true);
    ctx.fillStyle = T.n12; ctx.textAlign = 'left';
    ctx.fillText(`spectrum: ${s.bins} bins of ${s.binHz.toFixed(1)} Hz, ${s.frames} frames`, pad, y1 - fs * 0.5);
    ctx.textAlign = 'right';
    ctx.fillText(`${RATE / 2000} kHz`, pad - 4, y1 + fs * 0.5);
    ctx.fillText('0', pad - 4, y1 + h1 - fs * 0.5);

    // ---- the mel filters, frequency across (the spectrum above has it up) ---
    const y2 = y1 + h1 + H * 0.06, h2 = H * 0.16;
    ctx.fillStyle = T.n3; ctx.fillRect(pad, y2, w, h2);
    const xOfHz = (hz) => pad + (w * hz) / (RATE / 2);
    filt.forEach((f, m) => {
      ctx.fillStyle = alphaOf(m % 2 ? T.teal : T.gold, 0.55);
      ctx.beginPath();
      ctx.moveTo(xOfHz(f.lo), y2 + h2);
      ctx.lineTo(xOfHz(f.mid), y2 + 4);
      ctx.lineTo(xOfHz(f.hi), y2 + h2);
      ctx.closePath(); ctx.fill();
    });
    ctx.fillStyle = T.n12; ctx.textAlign = 'left';
    ctx.fillText(`${s.nMel} mel filters across 0–${RATE / 2} Hz (lowest ${s.lowWidth.toFixed(0)} Hz wide, highest ${s.highWidth.toFixed(0)} Hz)`, pad, y2 - fs * 0.5);

    // ---- log-mel ---------------------------------------------------------
    const y3 = y2 + h2 + H * 0.07, h3 = H - y3 - H * 0.05;
    ctx.fillStyle = T.n3; ctx.fillRect(pad, y3, w, h3);
    heat(ctx, lm, pad, y3, w, h3, false);
    ctx.fillStyle = T.n12; ctx.textAlign = 'left';
    ctx.fillText(`log-mel: ${s.frames} frames × ${s.nMel} = ${s.numbersOut} numbers (from ${s.numbersIn} samples)`, pad, y3 - fs * 0.5);
    ctx.textAlign = 'center';
    ctx.fillText('time →', pad + w / 2, H - fs * 0.6);

    page.setReadout(
      `window ${s.win} samples (${(+st.winMs).toFixed(0)} ms at ${RATE} Hz), hop ${s.hop} samples: ${s.framesPerSec.toFixed(1)} frames per second, `
      + `${s.bins} spectrum bins of ${s.binHz.toFixed(1)} Hz each. `
      + `${s.nMel} mel filters: the lowest spans ${s.lowWidth.toFixed(0)} Hz, the highest ${s.highWidth.toFixed(0)} Hz`
      + (s.empty ? `; ${s.empty} of them fall between the ${s.binHz.toFixed(0)} Hz bins and catch nothing (their rows stay blank). ` : '. ')
      + `1 s of audio (${s.numbersIn} samples) becomes ${s.frames} × ${s.nMel} = ${s.numbersOut} numbers.`,
    );
    page.probe = s;
  },
});
