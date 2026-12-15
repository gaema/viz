// Log-mel spectrogram: the front end most speech models read instead of the
// waveform. Cut the signal into overlapping windows, take each window's
// spectrum, pool the spectrum through triangular filters spaced on the mel
// scale (dense at low frequencies, sparse at high ones), and take the log.
//
// The window length sets the trade: a long window resolves close
// frequencies but smears events in time; a short one does the opposite.
// The hop sets how many frames per second the model receives.

export const melOf = (hz) => 2595 * Math.log10(1 + hz / 700);
export const hzOf = (mel) => 700 * (10 ** (mel / 2595) - 1);

// A test signal: a steady tone, a rising chirp, and a short click.
export function signal(rate, seconds) {
  const n = Math.max(1, Math.round(rate * seconds));
  const x = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / rate;
    const chirpHz = 300 + 2700 * (t / seconds);
    const phase = 2 * Math.PI * (300 * t + 0.5 * (2700 / seconds) * t * t);
    x[i] = 0.5 * Math.sin(2 * Math.PI * 440 * t) + 0.4 * Math.sin(phase) * (chirpHz > 0 ? 1 : 0);
    const dt = t - 0.6 * seconds;
    if (dt >= 0 && dt < 0.004) x[i] += 1.5 * Math.sin(2 * Math.PI * 2500 * dt);
  }
  return x;
}

// Frames from a signal of n samples with window `win` and hop `hop` samples.
export function frameCount(n, win, hop) {
  if (n < win) return 0;
  return 1 + Math.floor((n - win) / hop);
}

// Magnitude-squared spectrum of every frame (Hann window, plain DFT over
// bins 0 .. win/2). Small sizes only: this is a teaching page.
export function power(x, win, hop) {
  const F = frameCount(x.length, win, hop);
  const bins = Math.floor(win / 2) + 1;
  const hann = new Float64Array(win);
  for (let i = 0; i < win; i++) hann[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / win);
  const cos = new Float64Array(win), sin = new Float64Array(win);
  for (let i = 0; i < win; i++) { cos[i] = Math.cos((2 * Math.PI * i) / win); sin[i] = Math.sin((2 * Math.PI * i) / win); }
  const out = [];
  for (let f = 0; f < F; f++) {
    const off = f * hop;
    const row = new Float64Array(bins);
    for (let k = 0; k < bins; k++) {
      let re = 0, im = 0;
      for (let i = 0; i < win; i++) {
        const v = x[off + i] * hann[i];
        const j = (k * i) % win;
        re += v * cos[j]; im -= v * sin[j];
      }
      row[k] = re * re + im * im;
    }
    out.push(row);
  }
  return out;
}

// Triangular mel filters: `nMel` filters whose centres are evenly spaced in
// mel between 0 and rate/2, each rising from the previous centre and falling
// to the next. Returns per filter its weight over the spectrum bins.
export function melFilters(nMel, win, rate) {
  const bins = Math.floor(win / 2) + 1;
  const top = melOf(rate / 2);
  const edges = [];
  for (let m = 0; m < nMel + 2; m++) edges.push(hzOf((top * m) / (nMel + 1)));
  const binHz = rate / win;
  const filters = [];
  for (let m = 0; m < nMel; m++) {
    const lo = edges[m], mid = edges[m + 1], hi = edges[m + 2];
    const w = new Float64Array(bins);
    for (let k = 0; k < bins; k++) {
      const hz = k * binHz;
      if (hz > lo && hz < mid) w[k] = (hz - lo) / (mid - lo);
      else if (hz >= mid && hz < hi) w[k] = (hi - hz) / (hi - mid);
    }
    filters.push({ lo, mid, hi, w });
  }
  return filters;
}

// Pool each frame through the filters and take log10 (floored, as speech
// front ends do, so silence does not go to minus infinity).
export function logMel(pow, filters, floor = 1e-10) {
  return pow.map((row) => filters.map(({ w }) => {
    let s = 0;
    for (let k = 0; k < row.length; k++) s += w[k] * row[k];
    return Math.log10(Math.max(floor, s));
  }));
}

// The numbers the page prints.
export function summary(rate, seconds, winMs, hopMs, nMel) {
  const win = Math.max(2, Math.round((rate * winMs) / 1000));
  const hop = Math.max(1, Math.round((rate * hopMs) / 1000));
  const n = Math.round(rate * seconds);
  const frames = frameCount(n, win, hop);
  const filters = melFilters(nMel, win, rate);
  const widths = filters.map((f) => f.hi - f.lo);
  // A filter narrower than the bin spacing can fall between bins and catch
  // nothing; its log-mel row then sits at the floor.
  const empty = filters.filter((f) => f.w.every((v) => v === 0)).length;
  return {
    empty,
    win, hop, n, frames,
    framesPerSec: rate / hop,
    binHz: rate / win,
    bins: Math.floor(win / 2) + 1,
    nMel,
    lowWidth: widths[0],
    highWidth: widths[widths.length - 1],
    numbersIn: n,
    numbersOut: frames * nMel,
  };
}
