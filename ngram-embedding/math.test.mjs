import { readFileSync } from 'node:fs';
import { collisions, cost, fmtBytes, fmtCount, hashRow, MAX_HEADS, ngramAt, pct, rowsFor } from './math.js';

let fail = 0;
const ok = (c, m) => { if (c) console.log('ok ' + m); else { fail++; console.error('FAIL ' + m); } };
const near = (a, b, e = 1e-9) => Math.abs(a - b) < e;

ok(hashRow([5, 7, 9], 0, 1000) === hashRow([5, 7, 9], 0, 1000), 'the hash is deterministic');
ok(hashRow([5, 7, 9], 0, 1000) !== hashRow([9, 7, 5], 0, 1000), 'order matters: "a b c" and "c b a" are different n-grams');
const r = hashRow([123456, 654321, 42], 3, 10000000);
ok(Number.isInteger(r) && r >= 0 && r < 10000000, 'a row index stays inside the table');
ok(rowsFor([1, 2, 3], 4, 997).length === 4 && new Set(rowsFor([1, 2, 3], 4, 997)).size > 1, 'each head hashes the same n-gram to its own row');
ok(rowsFor([1, 2, 3], 99, 997).length === MAX_HEADS, 'the head count is capped');
const a = rowsFor([5, 1007], 4, 1000), b = rowsFor([5, 7], 4, 1000);
ok(a.some((v, i) => v !== b[i]), 'ids that differ by the row count do not collide in every head: ' + a + ' vs ' + b);
// Empirical spread: 20000 random bigrams into 1000 rows should fill rows
// close to the uniform-hash expectation 1 - e^-20 (all of them) and give a
// per-head collision rate near 1 - (1 - 1/1000)^19999.
const counts = new Map();
for (let i = 0; i < 20000; i++) { const row = hashRow([i * 3 + 1, i * 7 + 2], 0, 1000); counts.set(row, (counts.get(row) || 0) + 1); }
ok(counts.size === 1000 && Math.max(...counts.values()) < 45, 'rows fill evenly: ' + counts.size + ' used, max load ' + Math.max(...counts.values()) + ' (mean 20)');

ok(JSON.stringify(ngramAt([1, 2, 3, 4], 3, 3)) === '[2,3,4]', 'the n-gram ending at i is the last n ids');
ok(JSON.stringify(ngramAt([1, 2, 3, 4], 0, 3)) === '[1]', 'at the start the n-gram is shorter');

const one = collisions(1e6, 1e6, 1);
ok(near(one.shared, 1 - Math.exp(-1), 1e-6) && near(one.blurred, one.shared), 'one head, as many rows as n-grams: about 63% share a row, and sharing is blurring');
const four = collisions(1e6, 1e6, 4);
ok(near(four.shared, one.shared) && four.blurred < 1e-12, 'four heads: each head still collides as often, but all four together almost never do');
ok(collisions(1e7, 1e6, 1).shared > 0.99, 'ten times more n-grams than rows: almost every n-gram shares its row');
ok(collisions(1, 100, 1).shared === 0, 'a lone n-gram collides with nothing');

const c = cost(1e7, 2048, 16, 2);
ok(c.params === 2.048e10 && c.headWidth === 128 && c.readBytes === 4096, '10M rows x 2048 wide is 20.5B numbers, and a token reads one 128-wide row per head');
ok(c.matmulMacs === 0 && c.readShare < 1e-6, 'a lookup does no multiply and touches a millionth of the table');
ok(cost(1e7, 2048, 4, 2).params === c.params, 'the head count splits the width; it does not change the table size');
ok(Number.isInteger(cost(1e6, 2048, 3, 2).headWidth) && cost(1e6, 2048, 3, 2).headWidth * 3 === 2046, 'a head count that does not divide the width gets whole slices (682 each)');

ok(fmtCount(2.048e10) === '20B' && fmtCount(1.5e6) === '1.5M' && fmtCount(999) === '999', 'counts print compactly');
ok(fmtBytes(4096) === '4.0 KiB' && fmtBytes(2 ** 31) === '2.0 GiB', 'bytes print in binary units');
ok(pct(0.5) === '50.0%' && pct(0.005) === '0.50%' && pct(1e-9) === '<0.01%', 'percents print the computed value');

const pageSrc = readFileSync(new URL('./page.js', import.meta.url), 'utf8');
ok(pageSrc.includes('collisions(') && pageSrc.includes('rowsFor(') && pageSrc.includes('cost('), 'the page draws the computed rows, collisions and cost');

if (fail) { console.error(fail + ' failed'); process.exit(1); }
console.log('PASS ngram-embedding');
