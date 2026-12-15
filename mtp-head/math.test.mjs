import { readFileSync } from 'node:fs';
import { bestDepth, bestShown, depthAcceptance, expectedTokens, mtpPlan, printed, readSentence, sepSentence } from './math.js';

let fail = 0;
const ok = (c, m) => { if (c) console.log('ok ' + m); else { fail++; console.error('FAIL ' + m); } };
const near = (a, b) => Math.abs(a - b) < 1e-9;

const acc = depthAcceptance(3, 0.8, 0.5);
ok(acc.length === 3 && near(acc[0], 0.8) && near(acc[1], 0.4) && near(acc[2], 0.2), 'depth j is accepted at a1 * decay^(j-1)');

const e = expectedTokens([0.8, 0.4, 0.2]);
ok(near(e.reach[0], 0.8) && near(e.reach[1], 0.32) && near(e.reach[2], 0.064), 'a depth is reached only when every earlier draft survived');
ok(near(e.accepted, 0.8 + 0.32 + 0.064) && near(e.tokens, 1 + e.accepted), 'tokens per verify = accepted drafts + the one token the verify pass always yields');

ok(near(expectedTokens([1, 1, 1]).tokens, 4), 'a perfect draft of depth 3 gives k+1 = 4 tokens');
ok(near(expectedTokens([0, 1, 1]).tokens, 1), 'a first draft that always fails gives exactly the plain-decode token');

const p = mtpPlan(1, 0.85, 1, 61, 0.1);
ok(near(p.tokens, 1.85) && near(p.draftCost, 1 / 61), 'one MTP layer at 85% acceptance: 1.85 tokens per verify for 1/61 of a forward');
ok(p.speedup > p.sepSpeedup, 'the same acceptance from a separate draft costing 0.1 of a forward nets less');
ok(near(p.speedup, 1.85 / (1 + 1 / 61)), 'net = tokens / (1 + draft cost)');

const deep = mtpPlan(4, 0.85, 0.85, 48, 0);
const shallow = mtpPlan(1, 0.85, 0.85, 48, 0);
ok(deep.tokens > shallow.tokens, 'a deeper chain yields more tokens per verify');
const accD = depthAcceptance(4, 0.85, 0.85), accFlat = depthAcceptance(4, 0.85, 1);
ok(accD.every((a, j) => j === 0 || a < accD[j - 1]) && accFlat.every((a) => a === 0.85), 'with decay < 1 each extra depth is accepted less often; with decay 1 every depth is accepted at a1');
ok(near(accD[3], 0.85 * 0.85 ** 3), 'depth 4 is accepted at a1 · decay^3');

const h0 = mtpPlan(2, 0.85, 0.85, 48, 0), h25 = mtpPlan(2, 0.85, 0.85, 48, 0, 0.25);
ok(near(h25.draftCost, 2 * (0.75 / 48 + 0.25)) && near(h0.draftCost, 2 / 48), 'each draft pays one block of the non-head part plus the full output head');
ok(h25.speedup < h0.speedup && h25.tokens === h0.tokens, 'a head at a quarter of a forward costs speed, not acceptance');
ok(bestDepth(0.85, 0.85, 48, 8, 0.25).k <= bestDepth(0.85, 0.85, 48, 8, 0).k, 'a costlier head never makes a deeper chain best');

const b = bestDepth(0.85, 0.85, 48);
ok(b.k > 1, 'with cheap blocks and slow decay the best depth is past 1 (' + b.k + ')');
const harsh = bestDepth(0.5, 0.3, 4);
ok(harsh.k === 1, 'with a 4-layer model and steep decay depth 1 is best');

const s = readSentence(mtpPlan(2, 0.8, 0.5, 40, 0));
ok(s.startsWith('depth 2: accepted 1.12 of 2 drafts') && s.includes('2.12 tokens per verify') && s.includes('each draft costs one block, 1.00/40 = 0.0250 of a forward, × 2 = 0.0500'), 'the sentence prints the computed numbers: ' + s);

// The printed sum must give the printed total: block share + head = per draft.
const sh = readSentence(mtpPlan(1, 0.85, 0.85, 4, 0, 0.3));
ok(sh.includes('one block, 0.70/4 = 0.1750, + the output head, 0.3000, = 0.4750 of a forward, × 1 = 0.4750'), 'with a 30% head on 4 layers the printed parts add to the printed total: ' + sh);
// Across every page setting: printed block + head = printed per-draft, and
// k × per-draft = printed total, exactly; and the total stays within 0.0003
// of the unrounded draft cost.
let sumBad = 0;
for (let k = 1; k <= 6; k++) for (let L = 4; L <= 96; L += 4) for (let hh = 0; hh <= 30; hh++) {
  const q = mtpPlan(k, 0.85, 0.85, L, 0.1, hh / 100);
  const txt = readSentence(q);
  const num = (re) => { const m = txt.match(re); return m ? Math.round(parseFloat(m[1]) * 1e4) : NaN; };
  const b = num(/= (\d\.\d{4})(?:,| of)/), per = hh ? num(/, = (\d\.\d{4}) of/) : b, tot = num(/× \d+ = (\d+\.\d{4})/);
  const hd = hh ? num(/output head, (\d\.\d{4})/) : 0;
  if (b + hd !== per || k * per !== tot || Math.abs(tot / 1e4 - q.draftCost) > 3e-4 + 1e-9) sumBad++;
}
// Net percents divide the printed tokens by 1 + the printed cost, for the
// MTP head and for the separate draft. The review's example: k=3, a1 0.80,
// decay 0.70, L=48, head 0.03 prints 2.42 tokens and cost 0.1506, so 210%.
const ex = printed(mtpPlan(3, 0.8, 0.7, 48, 0.1, 0.03));
ok(ex.tokens === '2.42' && ex.total === '0.1506' && ex.net === '210%', 'net is the printed quotient: ' + ex.tokens + ' / (1 + ' + ex.total + ') = ' + ex.net);
let netBad = 0;
for (let k = 1; k <= 6; k++) for (let a = 30; a <= 95; a += 5) for (let d = 50; d <= 100; d += 10) for (const sep of [0, 0.1, 0.3]) {
  const q = mtpPlan(k, a / 100, d / 100, 48, sep, 0.03), s = printed(q);
  if (s.net !== (100 * Number(s.tokens) / (1 + Number(s.total))).toFixed(0) + '%') netBad++;
  if (s.sepNet !== (100 * Number(s.tokens) / (1 + Number(s.sepCost))).toFixed(0) + '%') netBad++;
  if (!readSentence(q).includes('net ' + s.net) || !sepSentence(q).includes('net ' + s.sepNet)) netBad++;
}
ok(netBad === 0, 'every printed net percent is the quotient of the printed operands (' + netBad + ' mismatches)');
// The starred best never prints a lower net than any other depth. The
// review's case: a1 0.30, decay 0.50, L 28, head 0 -- bestDepth picks 2
// (printed 125%) while depth 1 prints 126%.
const shown = bestShown(0.3, 0.5, 28, 6, 0);
ok(printed(shown).net === '126%' && printed(mtpPlan(1, 0.3, 0.5, 28, 0, 0)).net === '126%', 'the printed best for a1 0.30, decay 0.50, L 28 is depth ' + shown.k + ' at ' + printed(shown).net);
let starBad = 0;
for (let a = 30; a <= 95; a += 5) for (let d = 50; d <= 100; d += 5) for (let L = 4; L <= 96; L += 8) for (const hh of [0, 0.03, 0.1, 0.3]) {
  const b = parseInt(printed(bestShown(a / 100, d / 100, L, 6, hh)).net, 10);
  for (let k = 1; k <= 6; k++) if (parseInt(printed(mtpPlan(k, a / 100, d / 100, L, 0, hh)).net, 10) > b) starBad++;
}
ok(starBad === 0, 'no depth prints a higher net than the starred best (' + starBad + ' cases)');
ok(sumBad === 0, 'for every k, L and head share the printed sum and product are exact (' + sumBad + ' mismatches)');

const pageSrc = readFileSync(new URL('./page.js', import.meta.url), 'utf8');
ok(pageSrc.includes('mtpPlan(') && pageSrc.includes('readSentence('), 'the page draws mtpPlan and prints readSentence');

if (fail) { console.error(fail + ' failed'); process.exit(1); }
console.log('PASS mtp-head');
