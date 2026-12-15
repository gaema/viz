import { readFileSync } from 'node:fs';
import { accuracy, clipLoss, makeBatch, siglipLoss, sigmoid, similarity, zeroShot } from './math.js';

let fail = 0;
const ok = (c, m) => { if (c) console.log('ok ' + m); else { fail++; console.error('FAIL ' + m); } };
const near = (a, b, e = 1e-9) => Math.abs(a - b) < e;

const b1 = makeBatch(6, 8, 0.6, 3), b2 = makeBatch(6, 8, 0.6, 3);
ok(JSON.stringify(b1) === JSON.stringify(b2), 'a seed always draws the same batch');
ok(b1.images.every((v) => near(Math.hypot(...v), 1)) && b1.texts.every((v) => near(Math.hypot(...v), 1)), 'every embedding is a unit vector');
const done = makeBatch(6, 8, 1, 3);
ok(similarity(done.images, done.texts).every((row, a) => near(row[a], 1)), 'fully trained, each image lands on its caption (cosine 1)');

// All-equal scores: CLIP's loss is log B, the cost of a uniform guess.
for (const B of [2, 4, 8]) {
  const S = Array.from({ length: B }, () => new Array(B).fill(0));
  ok(near(clipLoss(S, 10).loss, Math.log(B)), `CLIP loss on equal scores is log ${B} = ${Math.log(B).toFixed(4)}`);
  // SigLIP with t = 10, b = -10 on zero scores: each diagonal cell costs
  // -log sigmoid(-10), each other cell -log sigmoid(10); divided by B.
  const want = (B * -Math.log(sigmoid(-10)) + (B * B - B) * -Math.log(sigmoid(10))) / B;
  ok(near(siglipLoss(S, 10, -10).loss, want), `SigLIP loss on zero scores at t=10, b=-10 is ${want.toFixed(4)} (B=${B})`);
}

// Training lowers both losses.
let mono = true, prevC = Infinity, prevS = Infinity;
for (let a = 0; a <= 1.0001; a += 0.1) {
  const { images, texts } = makeBatch(8, 16, a, 5);
  const S = similarity(images, texts);
  const c = clipLoss(S, 14.3).loss, s = siglipLoss(S, 10, -10).loss;
  // CLIP's loss bottoms out near 3e-4 once every diagonal wins, where the
  // random off-diagonal cosines move it by less than 1e-4.
  if (c > prevC + 1e-4 || s > prevS + 1e-4) mono = false;
  prevC = c; prevS = s;
}
ok(mono, 'both losses fall as the towers align (seed 5, B=8, d=16, slack 1e-4)');
ok(prevC < 0.01 && prevS < 1, `fully aligned, CLIP ${prevC.toFixed(4)} and SigLIP ${prevS.toFixed(4)} are far below their starts`);

// The defining difference: a softmax couples its row, a sigmoid does not.
const { images, texts } = makeBatch(5, 8, 0.5, 9);
const S = similarity(images, texts);
const S2 = S.map((r) => r.slice());
S2[0][3] += 0.4;
const c1 = clipLoss(S, 10), c2 = clipLoss(S2, 10), s1 = siglipLoss(S, 10, -10), s2 = siglipLoss(S2, 10, -10);
ok(!near(c1.rowP[0][1], c2.rowP[0][1], 1e-6), 'CLIP: raising one score in a row changes every other probability in that row');
ok(near(s1.P[0][1], s2.P[0][1]) && !near(s1.P[0][3], s2.P[0][3], 1e-6), 'SigLIP: raising one score changes only that cell');
ok(c1.rowP.every((r) => near(r.reduce((p, x) => p + x, 0), 1)) && c1.colP.every((c) => near(c.reduce((p, x) => p + x, 0), 1)), 'CLIP rows and columns each sum to 1');
ok(near(c1.loss, (c1.imageLoss + c1.textLoss) / 2), 'CLIP loss is the mean of the image-side and caption-side losses');

const z = zeroShot(S[2], 14.3);
ok(near(z.p.reduce((p, x) => p + x, 0), 1) && z.best === S[2].indexOf(Math.max(...S[2])), 'zero-shot picks the caption with the highest score');
const z10 = zeroShot(S[2], 10);
ok(z10.p.every((p, b) => near(p, c1.rowP[2][b])), 'zero-shot on an image is its CLIP row at the same scale');
ok(accuracy(similarity(done.images, done.texts)) === 6, 'fully trained, all 6 images pick their own caption');

const pageSrc = readFileSync(new URL('./page.js', import.meta.url), 'utf8');
ok(pageSrc.includes('clipLoss(') && pageSrc.includes('siglipLoss(') && pageSrc.includes('zeroShot('), 'the page draws from the tested functions');

if (fail) { console.error(fail + ' failed'); process.exit(1); }
console.log('PASS contrastive-encoder');
