import { readFileSync } from 'node:fs';
import { seededRandn } from '../framework/tensor.js';
import { IQ4_NL, NF4, compressionLabel, kBits, kSuper, qCodebook, qGroup, qKGroup, reconLevels, weightTip } from './quant.js';

let fail = 0;
const ok = (c, m) => { if (c) console.log('ok ' + m); else { fail++; console.error('FAIL ' + m); } };

const vals = [-1.25, -0.4, 0.1, 0.8, 2.2];
const Q = qGroup(vals, 4);
ok(Math.abs(-Q.lo / Q.s - Q.z) > 1e-6, '-min/s is not an integer, so the zero-point rounding matters');
let gap = 0;
for (let i = 0; i < vals.length; i++) gap = Math.max(gap, Math.abs(Q.deq[i] - (Q.q[i] - Q.z) * Q.s));
ok(gap === 0, 'displayed dequant matches (q - z) * s');
const old = Q.lo + Q.s * Q.q[0];
ok(Math.abs(old - Q.deq[0]) > 1e-6, 'min + s*q is a different reconstruction on this group');
const lines = reconLevels(Q);
ok(lines.length === Q.levels + 1, 'one level line per code');
ok(lines.every((lv, k) => Math.abs(lv - (Q.lo + Q.s * k)) > 1e-6), 'level lines differ from min+s*k on this group');
ok(lines[0] === (0 - Q.z) * Q.s, 'code 0 sits at (0-z)*s');
ok(Q.deq.every((d) => lines.includes(d)), 'every dequantized value sits on a level line');
for (const bits of [2, 3, 4, 5]) {
  const eff = bits + 24 / 64;
  const shown = eff.toFixed(2);
  const trueRounded = (16 / eff).toFixed(2);
  const fromShown = (16 / Number(shown)).toFixed(2);
  const line = compressionLabel(bits, 64);
  ok(line.text === `16 / ${shown} = ${fromShown}×`, 'compression label ' + line.text);
  if (trueRounded !== fromShown) ok(!line.text.includes(`16 / ${shown} = ${trueRounded}×`), 'old compression string at ' + bits + ' bits');
}

const VMAX = 2.5;
const x = seededRandn(0, 64, { std: 1 });
for (let i = 0; i < x.length; i++) x[i] = Math.max(-VMAX, Math.min(VMAX, x[i] * 0.5));
let oldTip = null;
const bits = 2, G = 8, levels = (1 << bits) - 1;
for (let g0 = 0; g0 < x.length && !oldTip; g0 += G) {
  const grp = Array.from(x.slice(g0, g0 + G));
  const Q = qGroup(grp, bits);
  for (let i = 0; i < grp.length; i++) {
    const tip = weightTip(grp[i], Q, i, levels);
    const fromPrinted = ((tip.q - tip.z) * Number(tip.s)).toFixed(3);
    const trueShown = Q.deq[i].toFixed(3);
    const fromThree = ((Q.q[i] - Q.z) * Number(Q.s.toFixed(3))).toFixed(3);
    ok(tip.xp === fromPrinted && tip.xp === trueShown && tip.err === (Number(tip.x) - Number(tip.xp)).toFixed(4), 'hover reconstruction matches the bar and the printed scale (' + tip.text.replace(/\n/g, ' | ') + ')');
    if (fromThree !== trueShown && !oldTip) oldTip = { tip, trueShown, fromThree, three: Q.s.toFixed(3) };
  }
}
ok(oldTip && oldTip.tip.s !== oldTip.three && oldTip.tip.xp === oldTip.trueShown && oldTip.tip.xp !== oldTip.fromThree, 'the hover prints extra scale digits when 3 decimals miss the bar (' + (oldTip ? oldTip.tip.s : '?') + ')');
const pageSrc = readFileSync(new URL('./page.js', import.meta.url), 'utf8');
ok(pageSrc.includes('weightTip('), 'the hover calls weightTip');
ok(!pageSrc.includes('Q.deq[li].toFixed'), 'the hover does not round the true reconstruction on its own');

// ---- non-uniform code books ----
ok(NF4.length === 16 && NF4[0] === -1 && NF4[15] === 1 && NF4[7] === 0, 'NF4 has 16 levels from −1 to 1 with an exact 0');
ok(IQ4_NL.length === 16 && IQ4_NL[0] === -127 && IQ4_NL[15] === 113, 'IQ4_NL is the 16-entry int8 table −127..113');
let sorted = true;
for (let k = 1; k < 16; k++) if (!(NF4[k] > NF4[k - 1]) || !(IQ4_NL[k] > IQ4_NL[k - 1])) sorted = false;
ok(sorted, 'both tables are strictly increasing');
// Steps are narrowest near zero (non-uniform), unlike affine.
ok(NF4[8] - NF4[7] < NF4[15] - NF4[14] && IQ4_NL[8] - IQ4_NL[7] < IQ4_NL[1] - IQ4_NL[0], 'code-book steps are finer near 0 than at the ends');
for (const kind of ['nf4', 'iq4nl']) {
  for (const sign of [1, -1]) {
    const row = [0.1, -0.3, 0.05, sign * 1.7, 0.2, -0.12, 0.4, 0.0];
    const C = qCodebook(row, kind);
    ok(Math.abs(C.deq[3] - row[3]) < 1e-12, `${kind}: the largest-magnitude weight (sign ${sign}) is reconstructed exactly`);
    let nearest = true;
    for (let i = 0; i < row.length; i++) for (const lv of reconLevels(C)) if (Math.abs(lv - row[i]) < Math.abs(C.deq[i] - row[i]) - 1e-12) nearest = false;
    ok(nearest, `${kind}: every weight takes its nearest level`);
    const tip = weightTip(row[1], C, 1, 15);
    ok(tip.xp === (C.table[C.q[1]] * Number(tip.s)).toFixed(3) && tip.xp === C.deq[1].toFixed(3), `${kind}: the hover multiplies the printed table entry and scale (${tip.text.replace(/\n/g, ' | ')})`);
  }
  // Sweep: the hover's PRINTED operands multiply to its printed result,
  // which is the bar, over many rows and group sizes.
  let bad = 0, n = 0;
  for (let seed = 0; seed < 60; seed++) {
    const r = Array.from(seededRandn(seed, 64, { std: 0.5 }));
    for (const G of [8, 16, 32, 64]) for (let g0 = 0; g0 < 64; g0 += G) {
      const C = qCodebook(r.slice(g0, g0 + G), kind);
      for (let i = 0; i < G; i++) {
        const t = weightTip(r[g0 + i], C, i, 15), m = t.text.match(/= ([-\d.]+)·([-\d.]+) = ([-\d.]+)/);
        n++; if (!m || (Number(m[1]) * Number(m[2])).toFixed(3) !== m[3] || m[3] !== C.deq[i].toFixed(3)) bad++;
      }
    }
  }
  ok(bad === 0, `${kind}: in ${n} hovers the printed table entry × printed scale = printed x′ = bar (${bad} mismatches)`);
}
// On normally distributed weights IQ4_NL beats 4-bit affine, and NF4 (no
// zero point stored) lands within 5% of it. QLoRA's NF4 gain was measured
// against symmetric absmax int4, which this checks too.
const big = Array.from(seededRandn(11, 4096, { std: 1 }));
const rms = (fn) => { let se = 0; for (let g = 0; g < big.length; g += 64) { const grp = big.slice(g, g + 64), d = fn(grp).deq; for (let i = 0; i < 64; i++) se += (grp[i] - d[i]) ** 2; } return Math.sqrt(se / big.length); };
const eAff = rms((g) => qGroup(g, 4)), eNf4 = rms((g) => qCodebook(g, 'nf4')), eIq = rms((g) => qCodebook(g, 'iq4nl'));
const absmaxInt4 = (g) => { const a = Math.max(...g.map(Math.abs)) / 7 || 1e-9; return { deq: g.map((v) => Math.max(-8, Math.min(7, Math.round(v / a))) * a) }; };
const eSym = rms(absmaxInt4);
ok(eIq < eAff, `normal weights, G=64: IQ4_NL ${eIq.toFixed(4)} below affine ${eAff.toFixed(4)}`);
ok(Math.abs(eNf4 - eAff) / eAff < 0.05, `normal weights, G=64: NF4 ${eNf4.toFixed(4)} within 5% of affine ${eAff.toFixed(4)}`);
ok(eNf4 < eSym, `normal weights, G=64: NF4 ${eNf4.toFixed(4)} below symmetric absmax int4 ${eSym.toFixed(4)}`);
const cb = compressionLabel(4, 32, 16);
ok(cb.shown === '4.50' && cb.text === '16 / 4.50 = 3.56×', 'a code book at G=32 stores 4 + 16/32 = 4.50 bits (IQ4_NL\'s 4.5 bpw)');

// ---- K-quant super-block ----
ok(kBits(32, 256) === 4.5, 'Q4_K: 4 + 12/32 + 32/256 = 4.5 bits per weight');
ok(compressionLabel(4, 16, 12 + 32 * 16 / 64).shown === kBits(16, 64).toFixed(2), 'the page\'s per-group overhead 12 + 32·G/N gives kBits(G, N)');
const row64 = Array.from(seededRandn(5, 64, { std: 0.5 }));
for (const G of [8, 16, 32, 64]) {
  const sup = kSuper(row64, G);
  ok(sup.sc.every((c) => c >= 1 && c <= 63 && Number.isInteger(c)) && sup.mc.every((c) => c >= 0 && c <= 63 && Number.isInteger(c)), `G=${G}: every sub-block scale and offset is a 6-bit code`);
  let worst = 0, levelsOk = true, tipOk = true;
  for (let g0 = 0; g0 < 64; g0 += G) {
    const grp = row64.slice(g0, g0 + G), K = qKGroup(grp, sup, g0 / G);
    const lv = reconLevels(K);
    for (let i = 0; i < grp.length; i++) {
      worst = Math.max(worst, Math.abs(grp[i] - K.deq[i]));
      if (!lv.some((v) => Math.abs(v - K.deq[i]) < 1e-12)) levelsOk = false;
      const tip = weightTip(grp[i], K, i, 15);
      if (tip.xp !== K.deq[i].toFixed(3) && tip.xp !== (K.deq[i] + 1e-12).toFixed(3)) tipOk = false;
    }
  }
  ok(levelsOk, `G=${G}: every reconstruction is one of the sub-block's 16 levels q·s′ − m′`);
  ok(tipOk, `G=${G}: the hover's q·s′ − m′ reproduces the bar to 3 places`);
  ok(worst < 0.25, `G=${G}: worst error ${worst.toFixed(4)} stays within a coarse step`);
}
// Quantizing s and m to 6 bits costs error compared with keeping them exact.
const sup16 = kSuper(row64, 16);
let eK = 0, eA = 0;
for (let g0 = 0; g0 < 64; g0 += 16) {
  const grp = row64.slice(g0, g0 + 16), K = qKGroup(grp, sup16, g0 / 16);
  const lo = Math.min(0, ...grp), s = (Math.max(...grp) - lo) / 15;
  for (let i = 0; i < 16; i++) { eK += (grp[i] - K.deq[i]) ** 2; const q = Math.max(0, Math.min(15, Math.round((grp[i] - lo) / s))); eA += (grp[i] - (q * s + lo)) ** 2; }
}
ok(eK >= eA - 1e-12, `6-bit scale codes never beat exact scales on this row (${Math.sqrt(eK / 64).toFixed(4)} vs ${Math.sqrt(eA / 64).toFixed(4)})`);

if (fail) { console.error(fail + ' failed'); process.exit(1); }
console.log('PASS quant');
