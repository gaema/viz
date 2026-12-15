// Hashed n-gram embedding: the last n token ids are hashed into a row of a
// large table, and that row is added to the hidden state early in the stack.
// There are too many possible n-grams to give each its own row, so several
// heads hash the same n-gram with different seeds, each into its own
// table slice; two n-grams are confused only where every head collides.
// A lookup reads a few rows and does no matrix multiply, so the table can be
// huge (and live in slower memory) while costing almost nothing per token.

// One seed per head. Any distinct constants work; these are illustrative,
// not any model's.
const SEEDS = [0x9e3779b1, 0x85ebca77, 0xc2b2ae3d, 0x27d4eb2f, 0x165667b1, 0xd3a2646d, 0xfd7046c5, 0xb55a4f09];
export const MAX_HEADS = SEEDS.length;

// Row index for one head: mix the full token ids, in order, into a 32-bit
// value seeded per head, then take it mod rows. The ids are never reduced
// mod rows first, so two ids that differ by a multiple of the row count do
// not collide in every head at once.
export function hashRow(ids, head, rows) {
  const R = Math.max(1, rows | 0);
  let h = SEEDS[Math.max(0, Math.min(MAX_HEADS - 1, head | 0))] | 0;
  for (const id of ids) {
    h = Math.imul(h ^ (id | 0), 0x01000193);
    h ^= h >>> 15; h = Math.imul(h, 0x2c1b3c6d); h ^= h >>> 12;
  }
  h ^= h >>> 16; h = Math.imul(h, 0x297a2d39); h ^= h >>> 15;
  return (h >>> 0) % R;
}

export function rowsFor(ids, heads, rows) {
  const out = [];
  for (let h = 0; h < Math.max(1, Math.min(MAX_HEADS, heads | 0)); h++) out.push(hashRow(ids, h, rows));
  return out;
}

// The n-gram ending at position i: ids i-n+1 .. i (shorter at the start).
export function ngramAt(ids, i, n) {
  const end = Math.max(0, Math.min(ids.length - 1, i | 0));
  return ids.slice(Math.max(0, end - (n | 0) + 1), end + 1);
}

// Collision odds for one n-gram among `distinct` others in use, each head
// an independent uniform hash into `rows` rows:
//   shared  = at least one other n-gram lands on its row in a given head
//   blurred = at least one other n-gram lands on its rows in EVERY head,
//             so the model cannot tell the two apart at all.
export function collisions(distinct, rows, heads) {
  const R = Math.max(1, +rows), H = Math.max(1, heads | 0), V = Math.max(1, +distinct);
  const others = V - 1;
  const shared = -Math.expm1(others * Math.log1p(-1 / R));
  const pAll = R ** -H;
  const blurred = pAll >= 1 ? 1 : -Math.expm1(others * Math.log1p(-pAll));
  return { shared, blurred };
}

// Size and per-token cost. The table holds `rows` rows per head, each head
// `width / heads` wide, so the table has rows * width numbers whatever the
// head count. A token reads one row per head: `width` numbers in total.
export function cost(rows, width, heads, bytesPer) {
  const R = Math.max(1, rows | 0), D = Math.max(1, width | 0), H = Math.max(1, heads | 0);
  const headWidth = Math.floor(D / H);
  const params = R * headWidth * H;
  const readPerToken = headWidth * H;
  return {
    params,
    tableBytes: params * bytesPer,
    readBytes: readPerToken * bytesPer,
    readShare: readPerToken / params,
    headWidth,
    matmulMacs: 0,
  };
}

export function fmtCount(x) {
  if (x >= 1e9) return (x / 1e9).toFixed(x >= 1e10 ? 0 : 1) + 'B';
  if (x >= 1e6) return (x / 1e6).toFixed(x >= 1e7 ? 0 : 1) + 'M';
  if (x >= 1e3) return (x / 1e3).toFixed(x >= 1e4 ? 0 : 1) + 'K';
  return String(Math.round(x));
}

export function fmtBytes(b) {
  if (b >= 2 ** 30) return (b / 2 ** 30).toFixed(1) + ' GiB';
  if (b >= 2 ** 20) return (b / 2 ** 20).toFixed(1) + ' MiB';
  if (b >= 2 ** 10) return (b / 2 ** 10).toFixed(1) + ' KiB';
  return b + ' B';
}

export function pct(x) {
  if (x === 0) return '0%';
  if (x < 1e-4) return '<0.01%';
  return (100 * x).toFixed(x < 0.01 ? 2 : 1) + '%';
}
