import { readFileSync } from 'node:fs';
import { axisCounts, axisOf, idText, layout, offsets, score, sections } from './math.js';

let fail = 0;
const ok = (c, m) => { if (c) console.log('ok ' + m); else { fail++; console.error('FAIL ' + m); } };
const near = (a, b, e = 1e-12) => Math.abs(a - b) < e;

const seq = layout([{ type: 'text', n: 2 }, { type: 'image', rows: 3, cols: 4 }, { type: 'text', n: 2 }]);
ok(seq.length === 2 + 12 + 2, 'two text tokens, twelve patches, two text tokens');
ok(seq[0].t === 0 && seq[1].t === 1 && seq[1].h === 1 && seq[1].w === 1, 'text tokens carry the same index on all three axes');
const p00 = seq[2], p12 = seq[2 + 1 * 4 + 2];
ok(p00.t === 2 && p00.h === 2 && p00.w === 2, 'the first patch starts at the next index');
ok(p12.t === 2 && p12.h === 3 && p12.w === 4, 'patch (row 1, col 2): same time, height +1, width +2');
const after = seq[14];
ok(after.t === 2 + 4 && after.h === after.t && after.w === after.t, 'text after a 3x4 image resumes one past the widest axis (2 + 4)');
ok(after.raster === 14, 'raster order counts every patch');

const s = sections(32, 1);
ok(s.t === 8 && s.h === 12 && s.w === 12 && s.rotated === 32 && s.plain === 0, '32 pairs split 8 / 12 / 12');
const q = sections(32, 0.25);
ok(q.rotated === 8 && q.plain === 24 && q.t + q.h + q.w === 8, 'partial rotary 0.25 rotates 8 of 32 pairs');

const a = seq[2 + 1 * 4 + 1], below = seq[2 + 2 * 4 + 1], right = seq[2 + 1 * 4 + 2];
const o = offsets(a, below);
ok(o.raster === 4 && o.h === 1 && o.w === 0 && o.t === 0, 'the patch below is 4 away in raster order but 1 away on the height axis');
ok(score(a, below, s, 'mrope', 10000) > score(a, below, s, 'rope', 10000), 'M-RoPE rates the vertical neighbour closer than raster RoPE does');
ok(Math.abs(score(a, below, s, 'mrope', 10000) - score(a, right, s, 'mrope', 10000)) < 0.15, 'under M-RoPE the vertical and horizontal neighbours score alike');
ok(near(score(a, a, s, 'mrope', 10000), 1) && near(score(a, a, s, 'rope', 10000), 1), 'a token with itself scores 1 in both modes');

// Contiguous blocks hand height and width only the slow pairs; interleaving
// gives every axis fast pairs too, so the spatial falloff is steeper.
const corner = seq[2 + 2 * 4 + 3];
const spread = (mode) => 1 - score(a, corner, s, mode, 100);
ok(spread('mrope-i') > 3 * spread('mrope'), 'interleaved M-RoPE separates distant patches far more than contiguous blocks (' + spread('mrope-i').toFixed(4) + ' vs ' + spread('mrope').toFixed(4) + ')');
const ci = axisCounts(s, 'mrope-i'), cc = axisCounts(s, 'mrope');
ok(ci.t === 11 && ci.h === 11 && ci.w === 10 && cc.t === 8 && cc.h === 12 && cc.w === 12, 'per-axis pair counts: interleaved 11/11/10, contiguous 8/12/12');
ok(axisOf(0, s, 'mrope') === 't' && axisOf(31, s, 'mrope') === 'w' && axisOf(4, s, 'mrope-i') === 'h', 'contiguous: time takes the fastest pairs; interleaved: t, h, w repeating');

const t0 = seq[0], t1 = seq[1];
ok(near(score(t0, t1, s, 'mrope', 10000), score(t0, t1, s, 'rope', 10000)), 'on text, M-RoPE and RoPE give the same score');

const far = seq[15];
ok(score(t0, far, q, 'rope', 10000) > score(t0, far, s, 'rope', 10000), 'partial rotary: unrotated pairs pull every score toward 1, so distance matters less');
ok(near(score(t0, far, sections(32, 0), 'rope', 10000), 1), 'with nothing rotated there is no position at all');

ok(idText(p12) === '(t 2, h 3, w 4)', 'ids print as (t, h, w)');

const pageSrc = readFileSync(new URL('./page.js', import.meta.url), 'utf8');
ok(pageSrc.includes('layout(') && pageSrc.includes('score(') && pageSrc.includes('sections('), 'the page draws the computed layout, sections and scores');

if (fail) { console.error(fail + ' failed'); process.exit(1); }
console.log('PASS mrope');
