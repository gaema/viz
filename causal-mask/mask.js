// The attention mask as a rule. Plain causal: query i may read key j only if
// j <= i. With an image block (Gemma 3 style), the tokens of ONE image may
// also read each other in both directions, because the whole picture is
// given at once and nothing in it is being predicted; text stays causal, and
// text before the image still cannot see it.

// The image block, if any: positions start .. start+len-1.
export function imageBlock(N, on) {
  if (!on || N < 4) return null;
  return { start: 1, len: Math.min(3, N - 2) };
}

export const inImage = (img, p) => !!img && p >= img.start && p < img.start + img.len;

export function allowed(i, j, img) {
  return j <= i || (inImage(img, i) && inImage(img, j));
}

// Cells the image block opens above the diagonal: len·(len−1)/2.
export function extraCells(N, img) {
  let n = 0;
  for (let i = 0; i < N; i++) for (let j = i + 1; j < N; j++) if (allowed(i, j, img)) n++;
  return n;
}
