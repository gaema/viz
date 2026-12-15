import { readFileSync } from 'node:fs';
import { frameCount, hzOf, logMel, melFilters, melOf, power, signal, summary } from './math.js';

let fail = 0;
const ok = (c, m) => { if (c) console.log('ok ' + m); else { fail++; console.error('FAIL ' + m); } };
const near = (a, b, e = 1e-6) => Math.abs(a - b) < e;

ok(near(melOf(700), 2595 * Math.log10(2)) && near(hzOf(melOf(1234)), 1234), 'mel and Hz invert each other');
ok(melOf(2000) - melOf(1000) < melOf(1000) - melOf(0), 'a kilohertz spans fewer mels higher up');

ok(frameCount(16000, 400, 160) === 98 && frameCount(399, 400, 160) === 0, '1 s at 16 kHz, 25 ms window, 10 ms hop: 98 full frames');

// A pure tone peaks in the bin nearest its frequency.
const rate = 8000, win = 256;
const tone = new Float64Array(win * 2);
for (let i = 0; i < tone.length; i++) tone[i] = Math.sin(2 * Math.PI * 1000 * i / rate);
const p = power(tone, win, win);
const peak = p[0].indexOf(Math.max(...p[0]));
ok(peak === Math.round(1000 / (rate / win)), 'a 1 kHz tone peaks in bin ' + peak + ' (bin width ' + rate / win + ' Hz)');

const f = melFilters(20, 256, 8000);
ok(f.length === 20 && f.every((x) => x.lo < x.mid && x.mid < x.hi), 'every filter rises to its centre and falls after it');
ok(f[19].hi - f[19].lo > 4 * (f[0].hi - f[0].lo), 'the top filter is far wider than the bottom one');
ok(near(f[0].hi, f[1].mid, 1e-9) && near(f[1].lo, f[0].mid, 1e-9), 'neighbouring filters overlap edge to centre');

const lm = logMel(p, f);
ok(lm.length === p.length && lm[0].length === 20, 'one value per frame per filter');
const loudest = lm[0].indexOf(Math.max(...lm[0]));
ok(f[loudest].lo < 1000 && f[loudest].hi > 1000, 'the loudest mel filter covers the tone');
ok(logMel([new Float64Array(129)], f)[0].every((v) => v === -10), 'silence is floored at log10(1e-10) = -10');

const s = summary(16000, 1, 25, 10, 80);
ok(s.win === 400 && s.hop === 160 && s.framesPerSec === 100 && s.frames === 98, 'Whisper-style settings: 400-sample window, 160 hop, 100 frames/s');
ok(s.numbersOut === 98 * 80 && s.numbersIn === 16000, '16000 samples become 98 x 80 = 7840 numbers');
ok(summary(16000, 1, 50, 10, 80).binHz < s.binHz, 'a longer window gives finer frequency bins');
const short = summary(8000, 1, 8, 10, 64);
ok(short.empty > 0 && short.lowWidth < short.binHz, 'an 8 ms window with 64 filters: ' + short.empty + ' low filters fall between the ' + short.binHz + ' Hz bins and catch nothing');
ok(summary(8000, 1, 32, 10, 32).empty === 0, 'the default settings leave no filter empty');

const sig = signal(8000, 1);
ok(sig.length === 8000 && sig.some((v) => Math.abs(v) > 1), 'the test signal has its click');

const pageSrc = readFileSync(new URL('./page.js', import.meta.url), 'utf8');
ok(pageSrc.includes('summary(') && pageSrc.includes('logMel(') && pageSrc.includes('melFilters('), 'the page draws the computed filters, spectrogram and summary');

if (fail) { console.error(fail + ' failed'); process.exit(1); }
console.log('PASS log-mel');
