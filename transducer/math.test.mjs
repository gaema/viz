import { readFileSync } from 'node:fs';
import { BLANK, align, ctcCollapse, ctcFrames, plan, rnntPathCount, rnntSteps, tdtSteps } from './math.js';

let fail = 0;
const ok = (c, m) => { if (c) console.log('ok ' + m); else { fail++; console.error('FAIL ' + m); } };

const _ = BLANK;
ok(ctcCollapse(['h', 'h', _, 'e', 'l', 'l', _, 'l', 'o']).join('') === 'hello', 'CTC: merge repeats, drop blanks; a blank keeps the double l');
ok(ctcCollapse(['l', 'l', 'l']).join('') === 'l', 'without a blank, repeats merge into one');
ok(ctcCollapse([_, _, _]).length === 0, 'all blanks is empty text');

const fr = ctcFrames(6, ['a', 'b'], [1, 4]);
ok(fr.join('') === '_a__b_' && ctcCollapse(fr).join('') === 'ab', 'tokens on their frames, blank elsewhere, collapses back to the text');

ok(rnntPathCount(2, 1) === 2, 'T=2, U=1: emit then two blanks, or blank, emit, blank');
ok(rnntPathCount(3, 2) === 6, 'T=3, U=2: C(4,2) = 6 paths');
ok(rnntPathCount(5, 0) === 1, 'no tokens: one path of all blanks');

const at = align(20, 5);
ok(at.length === 5 && at.every((v, i) => v >= 0 && v < 20 && (i === 0 || v >= at[i - 1])), 'aligned frames are in range and never go backwards');

const rn = rnntSteps(20, at);
ok(rn.length === 20 + 5, 'greedy RNN-T takes T + U steps');
ok(rn.filter((s) => s.kind === 'blank').length === 20, 'one blank per frame');

const td = tdtSteps(20, at, 4);
const covered = td.reduce((s, x) => s + x.d, 0);
ok(covered === 20, 'TDT durations cover every frame exactly once (' + covered + ')');
ok(td.filter((s) => s.kind === 'emit').length === 5, 'TDT still emits every token');
ok(td.length < rn.length, 'TDT takes fewer steps than RNN-T (' + td.length + ' vs ' + rn.length + ')');
// With max duration 1 the only saving is the blank after a frame's last token:
// that token's duration of 1 leaves the frame itself. Steps = U + empty frames.
const td1 = tdtSteps(20, at, 1);
ok(td1.length === 5 + (20 - new Set(at).size), 'max duration 1: U + frames with no token = ' + td1.length);
ok(td1.length >= td.length, 'a max duration of 1 is never faster than 4');
ok(td.every((s) => s.d >= 0 && s.d <= 4), 'no step jumps more than the max duration');

const p = plan(30, 6, 4);
ok(p.ctcText === p.toks.join(''), 'the CTC frames collapse to the tokens');
// Every setting the page can reach (and odd T from a URL): one token per
// frame, so CTC reaches the same text as RNN-T and TDT.
let bad = [];
for (let TT = 1; TT <= 60; TT++) for (let UU = 1; UU <= Math.min(12, TT); UU++) {
  const q = plan(TT, UU, 4);
  const strict = q.at.every((v, i) => v >= 0 && v < TT && (i === 0 || v > q.at[i - 1]));
  if (!strict || q.ctcText !== q.toks.join('')) bad.push(TT + '/' + UU);
}
ok(bad.length === 0, 'for every T <= 60 and U <= min(12, T), tokens sit on distinct frames and CTC collapses to the full text' + (bad.length ? ' (fails: ' + bad.slice(0, 5) + ')' : ''));
ok(p.ctcSteps === 30 && p.rnntCount === 36 && p.tdtCount < 36, 'steps: CTC 30 parallel frame outputs, RNN-T 36, TDT fewer');

const pageSrc = readFileSync(new URL('./page.js', import.meta.url), 'utf8');
ok(pageSrc.includes('plan('), 'the page draws plan()');

if (fail) { console.error(fail + ' failed'); process.exit(1); }
console.log('PASS transducer');
