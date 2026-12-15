import { readFileSync } from 'node:fs';
import { acceptCaption, distributionAt, buildRun, netLabel, ratioLabel, verifyCost } from './sample.js';

let fail = 0;
const ok = (c, m) => { if (c) console.log('ok ' + m); else { fail++; console.error('FAIL ' + m); } };

const empty = distributionAt(1, 0, 1, []);
const kept = distributionAt(1, 0, 1, [2]);
ok(empty.some((v, i) => v !== kept[i]), 'the next distribution changes when a kept token changes');

const run = buildRun({ k: 4, rounds: 1, quality: 1, seed: 1 });
const round = run.rounds[0];
ok(round.slots.every((s) => s.acc), 'agreement 1 accepts the whole draft');
const expect = distributionAt(1, 0, 1, [round.slots[0].x]);
ok(round.slots[1].p.every((v, i) => v === expect[i]), 'slot 1 is conditioned on the token kept at slot 0');
const accepted = run.rounds.reduce((s, x) => s + x.nAcc, 0);
ok(run.tokens === accepted + run.R, 'each round adds one correction or bonus (' + run.tokens + ' = ' + accepted + ' + ' + run.R + ')');
const low = buildRun({ k: 4, rounds: 2, quality: 0, seed: 3 });
const keptLow = low.rounds.reduce((s, rd) => s + rd.nAcc, 0);
const tailOnly = low.rounds.reduce((s, rd) => s + (rd.firstRej < 0 ? 0 : low.K - rd.firstRej - 1), 0);
const rejected = low.rounds.filter((rd) => rd.firstRej >= 0).length;
ok(low.wasted === low.K * low.R - keptLow, 'discarded drafts are every proposal that was not accepted');
ok(low.wasted === tailOnly + rejected, 'wasted drafts are the rejected proposal plus the untested tail (' + low.wasted + ' = ' + tailOnly + ' + ' + rejected + ')');

const spec = buildRun({ k: 4, rounds: 6, quality: 0.7, seed: 7 });
let split2 = null;
let split3 = null;
for (const rd of spec.rounds) {
  for (const sl of rd.slots) {
    for (const digits of [2, 3]) {
      const shown = ratioLabel(sl.p[sl.x], sl.q[sl.x], digits);
      const fromPrinted = (Number(shown.p) / Number(shown.q)).toFixed(digits);
      const fromTrue = (sl.p[sl.x] / sl.q[sl.x]).toFixed(digits);
      ok(shown.ratio === fromPrinted && shown.text === 'p/q = ' + fromPrinted, 'printed p/q divides the printed probabilities (' + shown.p + '/' + shown.q + ' = ' + shown.ratio + ')');
      if (shown.ratio !== fromTrue) {
        ok(shown.text !== 'p/q = ' + fromTrue, 'rejects rounding the true ratio to p/q = ' + fromTrue);
        if (digits === 2 && !split2) split2 = { shown, fromTrue };
        if (digits === 3 && !split3) split3 = { shown, fromTrue, sl };
      }
    }
  }
}
ok(split2 && split2.shown.p === '0.31' && split2.shown.q === '0.34', 'default seed prints p 0.31 and q 0.34');
ok(split2 && split2.fromTrue === '0.90' && split2.shown.ratio === '0.91', 'rejects p/q = 0.90; 0.31/0.34 prints 0.91');
let flipped = null;
for (const rd of spec.rounds) {
  for (const sl of rd.slots) {
    const shown = ratioLabel(sl.p[sl.x], sl.q[sl.x], 2);
    const gate = Math.min(1, Number(shown.ratio));
    const printedLe = Number(sl.u.toFixed(2)) <= gate;
    const trueLe = sl.u <= Math.min(1, sl.ratio);
    if (printedLe !== trueLe && !flipped) flipped = { sl, shown, cap: acceptCaption(sl.u, sl.p[sl.x], sl.q[sl.x], sl.ratio, 2) };
  }
}
ok(flipped && flipped.shown.text === 'p/q = 0.67' && flipped.cap === 'draw 0.60 > 0.57', 'rejects draw 0.60 > min(1, p/q) beside p/q = 0.67 (' + (flipped ? flipped.cap : 'missing') + ')');
ok(flipped && !flipped.cap.includes('min(1, p/q)'), 'a flipped comparison does not call the printed p/q the threshold');
ok(split3 && split3.shown.text !== 'p/q = ' + split3.fromTrue, 'the 3-decimal tip rejects p/q = ' + (split3 ? split3.fromTrue : '?'));
const cap = acceptCaption(split3.sl.u, split3.sl.p[split3.sl.x], split3.sl.q[split3.sl.x], split3.sl.ratio, 3);
ok(cap.includes('min(1, p/q) = ' + split3.shown.ratio) && !cap.includes(split3.fromTrue), 'the tip threshold is the printed p/q (' + cap + '), not ' + split3.fromTrue);
const pageSrc = readFileSync(new URL('./page.js', import.meta.url), 'utf8');
ok(pageSrc.includes('ratioLabel(') && pageSrc.includes('acceptCaption('), 'the page calls the printed-ratio functions');
ok(!pageSrc.includes('.ratio.toFixed'), 'the page does not round the true ratio into a label');

let zeroQ = null;
for (let seed = 0; seed < 80 && !zeroQ; seed++) {
  const run = buildRun({ k: 8, rounds: 3, quality: 0.05, seed });
  for (const rd of run.rounds) for (const sl of rd.slots) {
    const shown = ratioLabel(sl.p[sl.x], sl.q[sl.x], 2);
    if (shown.q === '0.00') zeroQ = { shown, trueRatio: (sl.p[sl.x] / sl.q[sl.x]).toFixed(2) };
  }
}
ok(zeroQ && zeroQ.shown.ratio !== zeroQ.trueRatio && (zeroQ.shown.ratio === '∞' || zeroQ.shown.ratio === '—'), 'a printed q of 0.00 is not the true ratio rounded (' + (zeroQ ? zeroQ.shown.text : 'missing') + ')');

const econ = buildRun({ k: 1, rounds: 3, quality: 0, seed: 0 });
const priced = netLabel(econ.tokens / econ.R, econ.K, 0.02);
const denom = 1 + econ.K * Number(priced.cost);
const fromPrinted = (100 * Number(priced.rate) / denom).toFixed(0);
const fromTrue = (100 * (econ.tokens / econ.R) / (1 + econ.K * 0.02)).toFixed(0);
ok(priced.pct === fromPrinted && priced.gauge.includes(priced.pct + '%') && priced.charge.includes(priced.cost) && priced.charge.includes(priced.pct + '%'), 'the net percent divides the printed rate and cost (' + priced.rate + ' / (1+' + econ.K + '·' + priced.cost + ') = ' + priced.pct + '%)');
ok(fromPrinted !== fromTrue && !priced.charge.includes(fromTrue + '%') && !priced.gauge.includes(fromTrue + '%'), 'rejects ' + priced.rate + ' with cost ' + priced.cost + ' = ' + fromTrue + '%');
ok(pageSrc.includes('netLabel('), 'the gauge and the readout call netLabel');

// Verify cost: free while batch*(k+1) rows stay under the ridge, paid past it.
ok(verifyCost(1, 4, 128).cost === 1 && verifyCost(1, 4, 128).free, 'at batch 1 the k+1 verify positions are free');
ok(verifyCost(16, 4, 128).cost === 1, 'batch 16 with k=4 is 80 rows, still under a ridge of 128');
const big = verifyCost(64, 4, 128);
ok(big.rows === 320 && big.cost === 320 / 128 && !big.free, 'batch 64 with k=4 is 320 rows: the verify pass costs 2.5 plain steps (' + big.cost + ')');
const sat = verifyCost(512, 4, 128);
ok(sat.cost === 5, 'once plain decode is compute-bound too, a verify pass costs k+1 plain steps');
ok(verifyCost(64, 2, 128).cost < verifyCost(64, 6, 128).cost, 'a longer draft costs more to verify at batch 64');
const bp = netLabel(2, 4, 0.05, big.cost);
ok(bp.ver === '2.50' && bp.pct === (100 * 2 / (2.5 + 4 * 0.05)).toFixed(0) && bp.charge.includes('2.50 plain steps'), 'the net percent divides by the printed verify cost (' + bp.pct + '%)');
ok(!netLabel(2, 4, 0.05).charge.includes('plain steps'), 'at a verify cost of 1 the charge sentence is unchanged');
// Near 100% the printed sum can cross the line the true rate does not:
// 10/7 tokens per forward with k=1 at cost 0.43 prints 1.43 / 1.43 = 100%,
// but the true net is 0.999, a loss.
const edge = netLabel(10 / 7, 1, 0.43);
ok(!edge.worth && edge.pct === '99.9' && edge.gauge.includes('SLOWER'), 'a true 99.9% is a loss and prints as 99.9%, not 100% (' + edge.pct + ')');
// The opposite crossing (a cost off the page's 0.01 step, so the function's
// contract rather than a page state): 1.091 / (1 + 6·0.0151) = 1.0004 is a
// win, but the printed 1.09 / (1 + 6·0.02) is 97%.
const edgeUp = netLabel(1.091, 6, 0.0151);
ok(edgeUp.worth && edgeUp.pct === '100.0' && edgeUp.gauge.includes('worth it') && Number((100 * 1.09 / 1.12).toFixed(0)) < 100, 'a true win whose printed sum rounds below 100% prints the true 100.0%, not 97% (' + edgeUp.pct + ')');
let flips = 0;
for (let tp = 1; tp <= 3; tp += 0.0137) for (let kk = 1; kk <= 6; kk++) for (let cc = 0; cc <= 0.5; cc += 0.01) {
  const lab = netLabel(tp, kk, cc);
  if ((Number(lab.pct) >= 100) !== lab.worth || lab.worth !== tp / (1 + kk * cc) >= 1) flips++;
}
ok(flips === 0, 'over a sweep of rates, k and costs the printed percent and the verdict agree with the true rate (' + flips + ' disagreements)');
ok(pageSrc.includes('verifyCost('), 'the page prices the verify pass with verifyCost');

if (fail) { console.error(fail + ' failed'); process.exit(1); }
console.log('PASS sample');
