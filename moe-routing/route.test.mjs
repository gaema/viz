import { combine, route } from './route.js';

let fail = 0;
const ok = (c, m) => { if (c) console.log('ok ' + m); else { fail++; console.error('FAIL ' + m); } };

function logits(rows) {
  const N = rows.length, E = rows[0].length;
  const data = new Float32Array(N * E);
  rows.forEach((row, i) => row.forEach((v, e) => { data[i * E + e] = v; }));
  return { data, rows: N, cols: E };
}

const even = route(logits([[8, 0, 0, 0], [0, 8, 0, 0], [0, 0, 8, 0], [0, 0, 0, 8]]), 4, 4, 1, 4, 3);
ok(Math.abs(even.aux - 1) < 1e-6, 'uniform dispatch with no drops has aux 1 (' + even.aux + ')');
ok(even.drops === 0, 'the uniform case drops nothing');

const hot = route(logits([[8, 0], [8, 0], [8, 0], [0, 8]]), 4, 2, 1, 1, 3);
ok(hot.drop[0] === 2, 'expert 0 drops two of its three assignments');
ok(Math.abs(hot.f[0] - 3 / 4) < 1e-9, 'f counts the dropped assignments (' + hot.f[0] + ')');
ok(Math.abs(hot.f[0] - hot.load[0] / hot.assigned) > 1e-9, 'kept-only f would hide the drops');

const mix = route(logits([[2, 0, 0]]), 1, 3, 2, 4, 0);
let selSum = 0;
for (const e of mix.sel[0]) selSum += mix.g.data[e];
ok(Math.abs(selSum - 1) > 1e-3, 'top-k does not renormalize the softmax (' + selSum + ')');

// combine(): raw gates sum to less than 1; renormalized ones to exactly 1;
// the routed scale multiplies either; the chosen experts never change.
const row = mix.g.data.subarray(0, 3);
const rawMix = combine(row, mix.sel[0], false, 1);
const renMix = combine(row, mix.sel[0], true, 1);
const scaled = combine(row, mix.sel[0], true, 2.5);
ok(Math.abs(rawMix.weights.reduce((s, x) => s + x, 0) - selSum) < 1e-6, 'raw weights are the chosen softmax gates');
ok(Math.abs(renMix.weights.reduce((s, x) => s + x, 0) - 1) < 1e-6, 'renormalized weights sum to 1');
ok(Math.abs(scaled.weights.reduce((s, x) => s + x, 0) - 2.5) < 1e-6 && Math.abs(scaled.weights[0] / scaled.weights[1] - rawMix.weights[0] / rawMix.weights[1]) < 1e-6, 'a routed scale of 2.5 makes them sum to 2.5 and keeps their ratio');
const parts = renMix.text.match(/(\d\.\d{3})·e\d/g).map((p) => Math.round(parseFloat(p) * 1000));
const shownSum = Math.round(parseFloat(renMix.text.match(/sum to (\d\.\d{3})/)[1]) * 1000);
ok(parts.reduce((s, x) => s + x, 0) === shownSum, 'the printed total is the sum of the printed weights: ' + renMix.text);

// A dropped expert computes nothing: weight 0, renormalize over the rest.
const full = route(logits(Array.from({ length: 8 }, () => [3, 2, 0, 0])), 8, 4, 2, 4, 4);
ok(full.kept.length === 2 && !full.kept[0] && !full.kept[1], 'token 4 finds both of its experts full (capacity 4): kept ' + JSON.stringify(full.kept));
const gone = combine(full.g.data.subarray(4 * 4, 5 * 4), full.sel[4], true, 1, full.kept);
ok(gone.weights.every((w) => w === 0) && /dropped/.test(gone.text), 'both dropped: every weight is 0 (' + gone.text + ')');
const half = route(logits([[3, 2, 0, 0], [3, 2, 0, 0], [3, 0, 2, 0]]), 3, 4, 2, 2, 2);
const hm = combine(half.g.data.subarray(2 * 4, 3 * 4), half.sel[2], true, 1, half.kept);
ok(JSON.stringify(half.kept) === '[false,true]' && hm.weights[0] === 0 && Math.abs(hm.weights[1] - 1) < 1e-9, 'one dropped: the kept expert takes the whole renormalized weight (' + hm.text + ')');

if (fail) { console.error(fail + ' failed'); process.exit(1); }
console.log('PASS route');
