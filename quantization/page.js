// quantization concept page -- group-wise affine quantization of fp16 weights to
// low-bit integers (the int4/int3 weight-quant used by GPTQ/AWQ and GGUF's affine k-quants).
// Split the weights into groups of G; per group find [min,max], pick a scale
// s=(max-min)/(2^bits-1) and an integer zero-point z = round(-min/s), store each
// weight as a code q=clamp(round(x/s)+z, 0, 2^bits-1). Dequantize x'=(q-z)*s.
// That is not min+s*q when -min/s is not an integer. The gap x-x' is the
// quantization error: more bits -> finer levels -> less error;
// smaller groups adapt to the local range (less error) but cost more scale/zp
// overhead (less compression). Drag a weight into an outlier and watch its
// group's scale blow up, coarsening every other weight in that group.
import { mount } from '../framework/layout.js';
import { compressionLabel, kSuper, qCodebook, qGroup, qKGroup, reconLevels, weightTip } from './quant.js';
import { seededRandn } from '../framework/tensor.js';
import { T, alphaOf } from '../framework/theme.js';

// The levels select: affine (any bit width) or a fixed 4-bit code book.
const CODEBOOK = { NF4: 'nf4', IQ4_NL: 'iq4nl' };
const KQ = 'K-quant (Q4_K-style)';
// A K-quant sub-block needs its super-block (the whole row here): `row`
// and `g0` locate it.
const quantize = (grp, scheme, bits, row, G, g0) => (
  CODEBOOK[scheme] ? qCodebook(grp, CODEBOOK[scheme])
    : scheme === KQ ? qKGroup(grp, kSuper(Array.from(row), G), g0 / G)
      : qGroup(grp, bits));


const GCOL = () => [T.accent, T.warn, T.ok, T.violet, T.tealDeep, T.warn, T.bad, T.violetDeep];
const VMAX = 2.5;

let cur = null, bsig = '', barRects = null, dragI = -1;

function build(preset, seed, N) {
  const r = seededRandn(seed, N, { std: 1 }), x = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    if (preset === 'uniform') x[i] = r[i] * 0.9;
    else if (preset === 'outlier') { x[i] = r[i] * 0.45; if (i % 17 === 5) x[i] = (r[i] > 0 ? 1 : -1) * (1.8 + 0.4 * Math.abs(r[i])); }
    // heavy-tailed: a normal whose spread itself varies (a scale mixture),
    // so most weights sit near 0 and a few reach far out.
    else if (preset === 'heavy-tailed') x[i] = r[i] * 0.3 * Math.exp(0.7 * r[(i * 7 + 3) % N]);
    else x[i] = r[i] * 0.5;  // gaussian
    x[i] = Math.max(-VMAX, Math.min(VMAX, x[i]));
  }
  return { x };
}

function rmseAt(x, N, G, bits, scheme = 'affine') {
  let se = 0; for (let g0 = 0; g0 < N; g0 += G) { const grp = Array.from(x.slice(g0, g0 + G)), { deq } = quantize(grp, scheme, bits, x, G, g0); for (let i = 0; i < grp.length; i++) se += (grp[i] - deq[i]) ** 2; }
  return Math.sqrt(se / N);
}

mount({
  mount: 'body',
  title: 'quantization — fp16 → int4, group-wise',
  blurb: 'Large-model weights ship as low-bit integers (int4, even int3/int2) instead of fp16 — that is how a 70B model fits in 24 GB. The scheme is group-wise affine quantization: chop the weights into groups of G, and per group store a scale s and an integer zero-point z = round(−min/s) so each weight becomes a code q = clamp(round(x/s) + z, 0, 2^bits−1). To use a weight you DEQUANTIZE: x′ = (q − z)·s. The error is the gap x − x′. Two knobs trade off: more BITS = more levels = finer steps = less error (but bigger files); smaller GROUPS adapt s to the local range so outliers hurt fewer weights (less error) but the per-group scale/zp overhead grows, lowering the compression ratio. Drag a weight to an outlier and watch its whole group’s scale stretch and every neighbour get coarser. The error-vs-bits curve plots RMSE as you’d add bits; the level lines show each group snapping to its 2^bits reconstruction levels. The levels select swaps the evenly spaced levels for a fixed 4-bit code book whose 16 levels crowd near zero, where most weights sit: NF4 (QLoRA) or IQ4_NL (llama.cpp). Code books store one scale per group (fp32 for NF4, fp16 for IQ4_NL) and no zero point. Which wins depends on the weights and the group size, so try several: with small groups affine\'s zero point often beats both code books. The K-quant choice is GGUF\'s Q4_K idea: evenly spaced levels, but each group\'s scale and offset stored as 6-bit codes against one shared pair. The readout prints all four.',
  prefer: 'canvas2d',
  aspect: '2 / 1',
  animate: true,
  // A/B compares the two kinds of levels on the same weights and group size
  // (a bits compare would show two identical panes while a code book is on).
  compare: { key: 'scheme', a: 'affine', b: 'NF4', labelA: 'affine (even levels, bits slider)', labelB: 'NF4 (4-bit code book)' },
  challenges: [
    { goal: 'Quantize accurately: get the reconstruction RMSE below 0.03.', hint: 'more bits = finer levels; a smaller group adapts to the local range.', check: (api) => ({ solved: (api.probe.rmse ?? 1) < 0.03, detail: `RMSE = ${(api.probe.rmse ?? 1).toFixed(4)} (need < 0.03)` }) },
    { goal: 'Compress hard: reach ≥ 4× smaller than fp16 while keeping RMSE < 0.1.', hint: 'fewer bits + larger groups shrink the size — watch the error climb.', check: (api) => ({ solved: (api.probe.ratio ?? 0) >= 4 && (api.probe.rmse ?? 1) < 0.1, detail: `${(api.probe.ratio ?? 0).toFixed(1)}×, RMSE ${(api.probe.rmse ?? 1).toFixed(3)}` }) },
  ],
  controls: (c, page) => {
    c.select('preset', { label: 'weights', options: ['gaussian', 'heavy-tailed', 'outlier', 'uniform'], value: 'gaussian', rebuild: true });
    c.select('scheme', { label: 'levels', options: ['affine', 'NF4', 'IQ4_NL', KQ], value: 'affine' });
    c.slider('bits', { label: 'bits (affine only)', min: 2, max: 8, step: 1, value: 4 });
    c.select('G', { label: 'group size', options: ['8', '16', '32', '64'], value: '16' });
    c.slider('seed', { label: 'seed', min: 0, max: 99, step: 1, value: 5, rebuild: true });
  },
  onPointer: (page, ev) => {
    if (!cur || !barRects) return;
    const N = cur.x.length, bw = barRects.w / N;
    const at = (x) => { const i = Math.floor((x - barRects.x) / bw); return (i >= 0 && i < N) ? i : -1; };
    const setv = (y) => Math.max(-VMAX, Math.min(VMAX, VMAX - (y - barRects.y) / barRects.h * (2 * VMAX)));
    if (ev.type === 'down') { dragI = (ev.y >= barRects.y - 6 && ev.y <= barRects.y + barRects.h + 6) ? at(ev.x) : -1; if (dragI >= 0) { cur.x[dragI] = setv(ev.y); page.redraw(); } }
    else if (ev.type === 'up' || ev.type === 'leave') dragI = -1;
    else if (ev.type === 'move' && dragI >= 0 && page.pointer.down) { cur.x[dragI] = setv(ev.y); page.redraw(); }
  },
  draw: (page) => {
    const r = page.renderer, ctx = page.ctx, st = page.state, W = page.W, H = page.H, N = 64;
    if (`${st.preset}|${st.seed}` !== bsig) { cur = build(st.preset, st.seed | 0, N); bsig = `${st.preset}|${st.seed}`; }
    page.ctx.fillStyle = T.n3;
    page.ctx.fillRect(0, 0, page.W, page.H);
    // isCB: a fixed 4-bit scheme (code book or K-quant); isK: the K-quant.
    const scheme = CODEBOOK[st.scheme] || st.scheme === KQ ? st.scheme : 'affine', isCB = scheme !== 'affine', isK = scheme === KQ;
    const bits = isCB ? 4 : st.bits | 0, G = st.G | 0, levels = (1 << bits) - 1, nG = N / G, x = cur.x;

    // ===== weights panel: original tick + dequant bar, per group =====
    const bx = 20, by = 52, bw = W - 40, bh = 132, barW = bw / N, zy = by + bh / 2, Y = (v) => zy - v / VMAX * (bh / 2);
    barRects = { x: bx, y: by, w: bw, h: bh };
    r.label('weights — bar = dequantized x′,  black tick = original fp16 x,  gap = error   (drag a weight ↕)', bx, by - 8, { color: T.n14, font: '11px ui-monospace, monospace' });
    ctx.save(); ctx.strokeStyle = T.n4; ctx.strokeRect(bx, by, bw, bh); ctx.strokeStyle = T.n6; ctx.beginPath(); ctx.moveTo(bx, zy); ctx.lineTo(bx + bw, zy); ctx.stroke(); ctx.restore();
    const swG = Math.floor((page.t || 0) / 0.6) % nG;  // animated group scan
    let totSE = 0, maxE = 0;
    for (let g = 0; g < nG; g++) {
      const g0 = g * G, grp = Array.from(x.slice(g0, g0 + G)), Q = quantize(grp, scheme, bits, x, G, g0), col = GCOL()[g % GCOL().length];
      // group bg + scan highlight
      const gx0 = bx + g0 * barW, gxw = G * barW;
      if (g === swG) { ctx.save(); ctx.fillStyle = alphaOf(T.gold, 0.10); ctx.fillRect(gx0, by, gxw, bh); ctx.restore(); }
      // reconstruction level lines (only when few enough to read)
      if (levels <= 31) { ctx.save(); ctx.strokeStyle = alphaOf(T.violet, isCB ? 0.4 : 0.18); ctx.lineWidth = isCB ? 0.8 : 0.5; for (const lv of reconLevels(Q)) { const yv = Y(lv); ctx.beginPath(); ctx.moveTo(gx0, yv); ctx.lineTo(gx0 + gxw, yv); ctx.stroke(); } ctx.restore(); }
      for (let i = 0; i < grp.length; i++) {
        const xi = bx + (g0 + i) * barW, e = Math.abs(grp[i] - Q.deq[i]); totSE += (grp[i] - Q.deq[i]) ** 2; if (e > maxE) maxE = e;
        ctx.fillStyle = (g0 + i) === dragI ? T.bad : col; ctx.globalAlpha = 0.85;
        const dq = Q.deq[i]; ctx.fillRect(xi + 1, dq >= 0 ? Y(dq) : zy, Math.max(1, barW - 1.5), Math.abs(Y(dq) - zy)); ctx.globalAlpha = 1;
        ctx.strokeStyle = T.n14; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(xi + 1, Y(grp[i])); ctx.lineTo(xi + barW - 0.5, Y(grp[i])); ctx.stroke();  // original tick
      }
      // group divider + s/z label
      ctx.save(); ctx.strokeStyle = T.n8; ctx.setLineDash([2, 2]); ctx.beginPath(); ctx.moveTo(gx0, by); ctx.lineTo(gx0, by + bh); ctx.stroke(); ctx.setLineDash([]); ctx.restore();
      r.label(isK ? `sc=${Q.sc} mc=${Q.mc}` : isCB ? `s=${Q.s.toFixed(scheme === 'IQ4_NL' ? 4 : 3)}` : `s=${Q.s.toFixed(3)} z=${Q.z}`, gx0 + 2, by + bh + 12, { color: col, font: '9px ui-monospace, monospace' });
    }
    const rmse = Math.sqrt(totSE / N);
    r.label(isK
      ? `${nG} sub-blocks of ${G}  ·  super-block ${N}  ·  s, m as 6-bit codes`
      : isCB
      ? `${nG} groups of ${G}  ·  ${scheme}: 16 fixed levels × scale  ·  q ∈ [0, 15]`
      : `${nG} groups of ${G}  ·  ${bits}-bit → ${levels + 1} evenly spaced levels per group  ·  codes q ∈ [0, ${levels}]`, bx, by + bh + 28, { color: T.n11, font: '10px ui-monospace, monospace' });

    // ===== metrics (bottom-left) =====
    const my = by + bh + 48;
    // Per-group overhead: affine 16-bit scale + 8-bit zp; NF4 an fp32 absmax
    // (QLoRA, before its double quantization); IQ4_NL an fp16 scale.
    // K-quant: two 6-bit codes per sub-block + two fp16 per super-block,
    // i.e. 12 + 32·G/N bits per group (4 + 12/G + 32/N per weight).
    const scaleBits = scheme === 'NF4' ? 32 : 16;
    const comp = compressionLabel(bits, G, isK ? 12 + 32 * G / N : isCB ? scaleBits : 24);
    const affineAt4 = compressionLabel(4, G, 24);  // the K-quant's storage baseline
    page.probe = { rmse, ratio: Number(comp.times), scheme };
    r.label(`reconstruction error   RMSE = ${rmse.toFixed(4)}   max|err| = ${maxE.toFixed(4)}`, bx, my, { color: T.n14, font: '11px ui-monospace, monospace' });
    r.label(isK
      ? `storage: 4 + 2×6/${G} + 2×16/${N} = ${comp.shown} eff. bits/weight`
      : isCB
      ? `storage: 4 bits/weight + ${scaleBits}-bit scale/${G} = ${comp.shown} eff. bits/weight (no zero point)`
      : `storage: ${bits} bits/weight + (16-bit scale + 8-bit zp)/${G} = ${comp.shown} eff. bits/weight`, bx, my + 16, { color: T.n11, font: '10px ui-monospace, monospace' });
    r.label(`compression vs fp16:  ${comp.text}   ${st.preset === 'outlier' ? '(note: outliers stretch s → coarser neighbours; smaller G limits the damage)' : ''}`, bx, my + 32, { color: T.ok, font: '10px ui-monospace, monospace' });

    // ===== error-vs-bits curve (bottom-right) =====
    const cwW = 250, chx = W - cwW - 24, chy = my - 10, chh = 84;
    r.label(isCB ? 'RMSE vs bits (line: affine)' : 'RMSE vs bits (this G)', chx, chy - 6, { color: T.n14, font: '10px ui-monospace, monospace' });
    const eLo = -3, eHi = 0, EX = (b) => chx + (b - 2) / 6 * cwW, EY = (e) => chy + chh - (Math.max(eLo, Math.min(eHi, Math.log10(e + 1e-9)) ) - eLo) / (eHi - eLo) * chh;
    ctx.save(); ctx.strokeStyle = T.n3; ctx.strokeRect(chx, chy, cwW, chh);
    ctx.strokeStyle = T.warn; ctx.lineWidth = 2; ctx.beginPath();
    for (let b = 2; b <= 8; b++) { const e = rmseAt(x, N, G, b), px = EX(b), py = EY(e); if (b === 2) ctx.moveTo(px, py); else ctx.lineTo(px, py); }
    ctx.stroke();
    for (let b = 2; b <= 8; b++) { const e = rmseAt(x, N, G, b); ctx.fillStyle = b === bits && !isCB ? T.bad : T.warn; ctx.beginPath(); ctx.arc(EX(b), EY(e), b === bits && !isCB ? 4 : 2.2, 0, 7); ctx.fill(); }
    // The code book is one point at 4 bits, beside the affine curve.
    if (isCB) { ctx.fillStyle = T.bad; ctx.beginPath(); ctx.arc(EX(4), EY(rmse), 4, 0, 7); ctx.fill(); }
    ctx.restore();
    if (isCB) r.label(`● ${isK ? 'K-quant' : scheme}`, EX(4) + 7, EY(rmse) + 3, { color: T.bad, font: '9px ui-monospace, monospace' });
    r.label('2', chx - 2, chy + chh + 11, { color: T.n10, font: '8px ui-monospace, monospace' }); r.label('8 bits', chx + cwW - 26, chy + chh + 11, { color: T.n10, font: '8px ui-monospace, monospace' });
    r.label(`now: ${isK ? 'K-quant' : isCB ? scheme : `${bits}-bit`} → ${rmse.toFixed(4)}`, chx, chy + chh + 24, { color: T.bad, font: '10px ui-monospace, monospace' });

    // hover
    if (page.pointer.over && dragI < 0) {
      const p = page.pointer;
      if (p.x >= bx && p.x <= bx + bw && p.y >= by && p.y <= by + bh) {
        const i = Math.floor((p.x - bx) / barW); if (i >= 0 && i < N) { const g = (i / G) | 0, Q = quantize(Array.from(x.slice(g * G, g * G + G)), scheme, bits, x, G, g * G), li = i - g * G; page.setTip(`weight ${i} (group ${g})\n${weightTip(x[i], Q, li, levels).text}\ndrag ↕`); }
      }
    }

    let o = isK
      ? `K-quant (Q4_K-style): fp16 → 4-bit, sub-blocks of ${G} in a super-block of ${N}.  per sub-block: m = −min(0, min x), s = (max + m)/15, q = clamp(round((x + m)/s), 0, 15), x′ = q·s′ − m′, where s′ = ds·sc and m′ = dm·mc with 6-bit codes sc, mc and one fp16 ds, dm for the super-block.   tier:${r.name}\n`
      : isCB
      ? `${scheme} code book: fp16 → 4-bit, group size ${G}.  per group: ${scheme === 'NF4' ? 's = max|x|, levels = 16 normal quantiles in [−1, 1]' : 's = (largest-magnitude x)/−127, levels = int8 table −127..113'}; q = nearest level, x′ = table[q]·s.   tier:${r.name}\n`
      : `group-wise affine quant: fp16 → ${bits}-bit, group size ${G}.  per group: s=(max−min)/${levels}, z=round(−min/s), q=clamp(round(x/s)+z,0,${levels}), x′=(q−z)·s.   tier:${r.name}\n`;
    const r4 = (sc) => rmseAt(x, N, G, 4, sc).toFixed(4);
    o += `4-bit RMSE at G=${G} on these weights: affine ${r4('affine')} · NF4 ${r4('NF4')} · IQ4_NL ${r4('IQ4_NL')} · K-quant ${r4(KQ)}.\n`;
    o += `RMSE=${rmse.toFixed(4)}, max|err|=${maxE.toFixed(4)} at ${bits} bits / G=${G}. Effective ${comp.shown} bits/weight → ${comp.times}× vs fp16. ${isK ? `${Number(comp.shown) < Number(affineAt4.shown) ? `Storing each sub-block's scale and offset as 6-bit codes instead of 16 + 8 bits saves storage here (${comp.shown} vs affine's ${affineAt4.shown} bits/weight at G=${G})` : `The 6-bit codes plus their fp16 pair take more storage here than affine (${comp.shown} vs ${affineAt4.shown} bits/weight at G=${G}): the fp16 pair is shared by only ${nG} sub-block${nG > 1 ? 's' : ''} of this ${N}-weight row, where Q4_K shares it across 8 sub-blocks of 32 (4.5 bits/weight)`}; rounding the scales to codes costs error. Against affine the offset also differs (a stored offset vs an integer zero point that is itself rounded), so either can come out ahead in error.` : isCB ? 'The code book is fixed at 4 bits; only the group size moves it (smaller G → each scale fits its group better, but costs more scale bits).' : st.preset === 'outlier' ? 'Outlier preset: a few large weights stretch their group scale, coarsening the rest — exactly why small groups (or outlier-aware methods) help.' : 'More bits → finer levels → lower error; smaller G → lower error but more scale/zp overhead.'}`;
    page.setReadout(o);
  },
}).then((page) => {
  window.__qPage = page;
  const q = new URLSearchParams(location.search);
  for (const key of ['preset', 'G']) if (q.has(key)) page.controls.set(key, q.get(key));
  if (q.has('bits')) page.controls.set('bits', +q.get('bits'));
  if (q.has('seed')) page.controls.set('seed', +q.get('seed'));
  if (q.has('hover')) { const [hx, hy] = q.get('hover').split(',').map(Number); page.pointer.x = hx; page.pointer.y = hy; page.pointer.over = true; }
  page.redraw();
  // ?drag=i,v;... writes weights directly (headless stand-in for a pointer drag).
  // It needs `cur`, and `cur` is built by the FIRST draw() -- but this handler runs
  // as a microtask off mount()'s promise, before any frame has painted, and
  // page.redraw() is rAF-coalesced rather than synchronous. So `cur` was still null
  // here and the guard dropped the whole hook without a word. Apply it after the
  // first paint instead (two frames, so a page whose first paint is the ambient
  // animation tick is covered too), then repaint.
  if (q.has('drag')) requestAnimationFrame(() => requestAnimationFrame(() => {
    if (!cur) return;
    for (const pr of q.get('drag').split(';')) { const [i, v] = pr.split(',').map(Number); if (i >= 0 && i < cur.x.length) cur.x[i] = v; }
    page.redraw();
  }));
});
