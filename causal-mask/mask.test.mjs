import { readFileSync } from 'node:fs';
import { allowed, extraCells, imageBlock, inImage } from './mask.js';

let fail = 0;
const ok = (c, m) => { if (c) console.log('ok ' + m); else { fail++; console.error('FAIL ' + m); } };

// Plain causal: exactly the lower triangle.
let tri = true;
for (let i = 0; i < 8; i++) for (let j = 0; j < 8; j++) if (allowed(i, j, null) !== (j <= i)) tri = false;
ok(tri, 'with no image the mask is the lower triangle');
ok(extraCells(8, null) === 0, 'no cell above the diagonal is open without an image');

const img = imageBlock(6, true);
ok(img.start === 1 && img.len === 3, 'the image occupies positions 1..3');
ok(allowed(1, 3, img) && allowed(2, 3, img) && allowed(1, 2, img), 'image tokens read later image tokens');
ok(!allowed(0, 1, img), 'text before the image cannot see it');
ok(!allowed(3, 4, img) && !allowed(1, 4, img), 'image tokens cannot read the text after the image');
ok(allowed(4, 2, img) && allowed(5, 1, img), 'text after the image reads every image token');
ok(extraCells(6, img) === 3, 'a 3-token image opens 3·2/2 = 3 cells above the diagonal');
ok(imageBlock(4, true).len === 2 && extraCells(4, imageBlock(4, true)) === 1, 'at N=4 the image is 2 tokens and opens 1 cell');
ok(imageBlock(6, false) === null && !inImage(null, 2), 'the toggle off means no image');

const pageSrc = readFileSync(new URL('./page.js', import.meta.url), 'utf8');
ok(pageSrc.includes('allowed(') && pageSrc.includes('imageBlock('), 'the page draws the mask from allowed()');

if (fail) { console.error(fail + ' failed'); process.exit(1); }
console.log('PASS mask');
