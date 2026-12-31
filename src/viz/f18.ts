import { C, arrow, box, circle, clamp, f, g, lerp, line, memo, mix, path, rect, text, type State } from './kit';
import { along, cap, cell, comet, film, flat, hump, lin, n2, on, seg, stage, tex, trail, vec, type P, type Scene } from './motion';
import { read, translate, wordsOf, STOP } from '../lib/tiny';
import { pe } from '../lib/attend';
import { range, sum, type Mat, type Vec } from '../lib/math';

const SENT: [string, string][] = ['main kal ghar gaya', 'tum kal ghar jaoge', 'woh kal bazaar aaya', 'main kal school jaunga', 'woh school aayega'].map((x) => [x, x]);
const pickS = { k: 'x', type: 'select' as const, label: 'Hindi sentence', v: SENT[0][0], opts: SENT };
const run = memo((x: string) => translate(read(x)), 6);
const HC = [C.q, C.k];
const chip = (x: number, y: number, s: string, c: string = C.ink, op = 1, hi = false) => g({ opacity: +op.toFixed(2) }, rect(n2(x - 38), n2(y - 15), 76, 30, mix(c, hi ? 0.35 : 0.1), { rx: 5, stroke: c, 'stroke-width': hi ? 2.5 : 1.3 }) + text(n2(x), n2(y + 5), s, { sz: 14.5 }));
/** 16 numbers as a 4 x 4 fingerprint */
const print = (v: Vec, x: number, y: number, s: number, c: string = C.q, mx = 2, op = 1) => tex(range(4).map((i) => v.slice(i * 4, i * 4 + 4)), flat(n2(x - s / 2), n2(y - s / 2), s), { c, max: mx, op });
const strip = (v: Vec, x: number, y: number, c: string, o: { w?: number; h?: number; mx?: number; op?: number } = {}) => { const w = o.w ?? 9, h = o.h ?? 16; return g({ opacity: +(o.op ?? 1).toFixed(2) }, v.map((q, i) => rect(n2(x + (i - v.length / 2) * w), n2(y - h / 2), w - 1, h, mix(q < 0 ? C.ink : c, 0.1 + 0.85 * clamp(Math.abs(q) / (o.mx ?? 2)), C.bg))).join('') + rect(n2(x - (v.length / 2) * w - 1.5), n2(y - h / 2 - 1.5), v.length * w + 2, h + 3, 'none', { stroke: c, 'stroke-width': 1.2, rx: 2 })); };

/* ---- one word asks, the others answer ---- */
const QC = C.q, KC = C.k, VC = C.v;
const selfDraw = (s: State, k: number, t: number) => {
  const R = run(s.x), w = (s.x as string).split(' '), n = w.length, A = R.E.att, h = 1, i = w.includes('kal') ? w.indexOf('kal') : 0, X = (j: number) => 100 + j * 180 * (4 / Math.max(4, n)), Y = { w: 470, e: 425, qkv: 340, s: 215, a: 150, z: 60 };
  const a0 = on(k, 0, t), a1 = on(k, 1, t), a2 = on(k, 2, t), a3 = on(k, 3, t), a4 = on(k, 4, t); let o = '', focus = X(i);
  w.forEach((q, j) => {
    const x = X(j); o += chip(x, Y.w, q, C.ink, 1, j === i && k > 0 && k < 5) + g({ opacity: seg(a0, 0.05 + j * 0.05, 0.25 + j * 0.05) }, print(R.E.x0[j], x, Y.e, 34, C.ink));
    [[A.q, QC, 'q', -50], [A.k, KC, 'k', 0], [A.v, VC, 'v', 50]].forEach(([M, c, nm, dx], m) => { const u = seg(a0, 0.35 + m * 0.12, 0.6 + m * 0.12); if (u <= 0) return; const lift = m === 0 && j === i && k >= 1 && k < 5 ? 0.3 : 1; o += line(n2(x), Y.e - 20, n2(x + (dx as number) * u), n2(lerp(Y.e - 20, Y.qkv + 12, u)), c as string, { 'stroke-width': 1, opacity: 0.4 }) + strip((M as Mat[])[h][j], x + (dx as number) * u, lerp(Y.e, Y.qkv, u), c as string, { w: 5.2, op: k === 5 ? 0.5 : lift }) + (u > 0.9 ? text(n2(x + (dx as number)), Y.qkv + 27, nm as string, { sz: 13, c: c as string, b: 1 }) : ''); });
  });
  if (k >= 1 && k < 5) w.forEach((_, j) => { const u = seg(a1, 0.05 + 0.03 * Math.abs(i - j), 0.45 + 0.03 * Math.abs(i - j)), x = X(j); if (u > 0 && k < 3) { const qx = lerp(X(i) - 50, x, u), qy = lerp(Y.qkv, Y.s + 48, u) - 26 * Math.sin(Math.PI * u) * +(j !== i); o += strip(A.q[h][i], qx, qy, QC, { w: 5.2 }) + (u > 0.9 ? strip(A.k[h][j], x, lerp(Y.qkv, Y.s + 68, seg(a1, 0.5, 0.7)), KC, { w: 5.2 }) : ''); }
    const sc = seg(a1, 0.72, 0.9), sm = seg(a2, 0.1, 0.8), S = A.s[h][i][j], p = A.a[h][i][j]; if (sc > 0) o += text(x, Y.s + 22, `q·k/√8 = ${f(S, 1)}`, { sz: 13, m: 1, opacity: +sc.toFixed(2) });
    if (sm > 0) { const H = 78 * p * sm; o += rect(n2(x - 17), n2(Y.s - H), 34, n2(H), C.a, { rx: 2, opacity: 0.85 }) + line(x - 24, Y.s, x + 24, Y.s, C.mut) + text(x, n2(Y.s - H - 7), f(p * sm), { sz: 14, m: 1, b: 1, c: C.a }); }
    const v = seg(a3, 0.05, 0.4), m = seg(a3, 0.45, 0.95); if (v > 0 && k < 5) { const vx = lerp(X(j) + 50, X(j) + 50, v), vy = lerp(Y.qkv, 262, v); o += strip(A.v[h][j], lerp(vx, focus, m), lerp(vy, Y.z, m), VC, { w: 5.2, op: lerp(1, 0.1 + 0.9 * p, v) * (m >= 1 ? 0 : 1) }) + comet([[vx, 262], [focus, Y.z]], m, VC, 1 + 7 * p, 0.2); } });
  if (k >= 3 && k < 5) { const z = seg(a3, 0.85, 1); o += strip(A.z[h][i], focus, Y.z, VC, { w: 11, h: 24, op: z }) + text(n2(focus), Y.z - 20, `new vector for “${w[i]}”`, { sz: 13.5, opacity: z }); }
  if (k === 5) { const N = n * n, u = lin(t, 0, 0.8) * N; const cs = 34, x0 = 200, y0 = 66; o += rect(x0 - 100, y0 - 44, 440, n * cs + 76, C.bg, { stroke: C.line, rx: 6 }) + w.map((q, j) => text(x0 - 10, y0 + j * cs + 22, q, { sz: 13, an: 'end' }) + text(x0 + j * 66 + 33, y0 - 10, q, { sz: 13 })).join('') + range(N).map((c) => { const r = Math.floor(c / n), j = c % n, p = A.a[h][r][j], e = seg(t, 0.03 + j * 0.05, 0.3 + j * 0.05); return rect(x0 + j * 66, y0 + r * cs, 64, cs - 2, mix(C.a, p * e, C.soft)) + text(x0 + j * 66 + 32, y0 + r * cs + 21, f(p * e), { sz: 13, m: 1, c: p * e > 0.55 ? C.bg : C.ink }); }).join('') + text(x0 + 116, y0 + n * cs + 20, 'every row at the same moment', { sz: 13, c: C.mut }); void u; }
  if (k === 4) o += path(`M${focus} ${Y.z + 14}V${Y.z + 30}`, C.v) + g({ opacity: seg(a4, 0, 0.3) }, text(focus, Y.z + 48, `= ${w.map((q, j) => `${f(A.a[h][i][j])}·v(${q})`).join(' + ')}`, { sz: 12, c: C.mut }));
  return stage(s, 740, 492, o, k === 1 ? lerp(focus, X(n - 1) - 60, seg(t, 0.3, 0.9)) : k === 3 ? focus + 40 : focus + 60, 'Self-attention: the query of one word is compared with the key of every word, and the values are mixed');
};

/* ---- both heads as arcs ---- */
const headDraw = (s: State, k: number, t: number) => {
  const w = (s.x as string).split(' '), n = w.length, A = run(s.x).E.att.a, X = (j: number) => 90 + j * 170 * (3 / Math.max(3, n - 1)) * (n < 4 ? 1.1 : 1), y = 205, i = Math.min(k, n - 1); let o = '';
  [0, 1].forEach((h) => { const d = h ? 1 : -1; w.forEach((_, j) => { const p = A[h][i][j], u = seg(t, 0.05 + j * 0.04, 0.45 + j * 0.04), a = X(i), b = X(j), hh = 36 + Math.abs(b - a) * 0.21, pts: P[] = i === j ? range(13).map((q) => { const e = (q / 12) * 2 * Math.PI; return [a + 20 * Math.sin(e), y + d * (18 + 20 * (1 - Math.cos(e)))]; }) : range(17).map((q) => { const e = q / 16; return [lerp(a, b, e), y + d * (18 + hh * 4 * e * (1 - e))]; }); const cut = pts.slice(0, Math.max(1, Math.round(u * pts.length))); o += g({ opacity: +(0.15 + 0.85 * p).toFixed(2) }, trail(cut, HC[h], 0.8 + 11 * p)) + comet(pts, lin(t, 0.45 + j * 0.03, 0.85 + j * 0.03), HC[h], 2 + 5 * p, 0.14); const m = pts[Math.floor(pts.length / 2)]; if (u > 0.95) o += text(n2(m[0]), n2(m[1] + (d > 0 ? 19 : -9)), f(p), { sz: 12.5 + 3 * p, m: 1, c: HC[h] }); }); o += text(12, y + d * 158 + (h ? 0 : 6), `head ${h + 1}`, { sz: 15, b: 1, c: HC[h], an: 'start' }); });
  w.forEach((q, j) => { o += chip(X(j), y, q, C.ink, 1, j === i); });
  return stage(s, 700, 400, o, X(i) + (i < n / 2 ? 90 : -60), 'Attention of two heads drawn as arcs: thick arcs are large weights');
};

/* ---- the whole model ---- */
const EX = (j: number, n: number) => 250 + (j - (n - 1) / 2) * 74, DX = (j: number, n: number) => 612 + (j - (n - 1) / 2) * Math.min(74, 320 / Math.max(1, n));
const LY = { tok: 540, emb: 500, att: 410, n1: 362, ff: 308, n2: 260 }, DYL = { tok: 540, emb: 500, self: 438, n1: 398, cross: 336, n2: 296, ff: 246, n3: 206, soft: 136 };
const fullScenes = (s: State): Scene[] => { const R = run(s.x), w = (s.x as string).split(' '), out = wordsOf(R.y); return [
  [3, 'Every Hindi word becomes a vector of 16 numbers, drawn as a small square. All words enter at the same time.'],
  [2.5, 'Attention doesn’t know the order of the words. So each place adds its own wave pattern to the vector.'],
  [5, w.includes('kal') ? `Encoder, self-attention: every word looks at all words. “kal” means yesterday or tomorrow, and only the verb tells which. Head 2 gives the verb a weight of ${f(R.E.att.a[1][1].at(-1)!)}.` : 'Encoder, self-attention: every word looks at all words, with two heads at once.'],
  [4, 'Add the old vector (the shortcut), normalise, then a small network works on each word alone. The encoder is done.'],
  [3.5, 'The finished encoder vectors wait at the side of the decoder as keys and values.'],
  [4, 'The decoder starts with “<start>”. Masked self-attention: a word may look back, never ahead.'],
  [4.5, 'Cross-attention: the decoder asks, the Hindi words answer. This is where the two halves meet.'],
  [4.5, `The small network, then a softmax over all 16 words. The most likely one is “${out[1]}”.`],
  ...R.steps.slice(1).map((_, i): Scene => [5, i + 2 === out.length - 1 ? 'The most likely word is “<stop>”. The sentence is finished.' : `“${out[i + 1]}” goes back in at the bottom, and the decoder runs again. The next word is “${out[i + 2]}”.`])]; };
const plate = (x: number, y: number, w: number, s: string, c: string, lit: number) => rect(x, y - 15, w, 30, mix(c, 0.12 + 0.4 * lit), { rx: 5, stroke: c, 'stroke-width': n2(1.2 + 1.6 * lit) }) + text(x + 8, y + 4.5, s, { sz: 12.5, an: 'start' });
const fullDraw = (s: State, k: number, t: number) => {
  const R = run(s.x), w = (s.x as string).split(' '), n = w.length, E = R.E, D0 = 5, di = k < D0 ? -1 : k < 8 ? 0 : k - 7, enc = k < D0; let o = '';
  const lit = (a: number, b: number) => hump(t, a, a + 0.08, b, b + 0.08);
  o += rect(102, 236, 296, 208, mix(C.q, 0.05), { rx: 10, stroke: C.q, 'stroke-width': 1.2 }) + rect(440, 182, 344, 290, mix(C.v, 0.05), { rx: 10, stroke: C.v, 'stroke-width': 1.2 }) + text(94, 232, 'Encoder', { sz: 15, b: 1, c: C.q, an: 'end' }) + text(796, 176, 'Decoder', { sz: 15, b: 1, c: C.v, an: 'start' });
  const eL = (y: number, m: string, i: number) => plate(110, y, 280, '', C.q, i) + text(94, y + 5, m, { sz: 13.5, c: i > 0.3 ? C.ink : C.mut, an: 'end' }), dL = (y: number, m: string, i: number) => plate(448, y, 328, '', C.v, i) + text(794, y + 5, m, { sz: 13.5, c: i > 0.3 ? C.ink : C.mut, an: 'start' });
  const s2 = k === 2 ? t : 0, s3 = k === 3 ? t : 0;
  o += eL(LY.att, 'self-attention', k === 2 ? lit(0.1, 0.85) : 0) + eL(LY.n1, 'add & norm', k === 3 ? lit(0, 0.25) : 0) + eL(LY.ff, 'network', k === 3 ? lit(0.35, 0.6) : 0) + eL(LY.n2, 'add & norm', k === 3 ? lit(0.7, 0.9) : 0);
  const p1 = k === 5 ? lin(t, 0, 1) * 0.34 : k === 6 ? 0.34 + 0.33 * t : k === 7 ? 0.67 + 0.33 * t : di > 0 ? clamp((t - 0.12) / 0.88) : 0; // progress through the decoder
  const near = (a: number, b: number) => (di < 0 ? 0 : hump(p1, a, a + 0.04, b, b + 0.04));
  o += dL(DYL.self, 'masked self-att.', near(0.12, 0.28)) + dL(DYL.n1, 'add & norm', near(0.3, 0.36)) + dL(DYL.cross, 'cross-attention', near(0.42, 0.6)) + dL(DYL.n2, 'add & norm', near(0.62, 0.67)) + dL(DYL.ff, 'network', near(0.7, 0.75)) + dL(DYL.n3, 'add & norm', near(0.77, 0.81));
  // the encoder's vectors rise
  const eStops: [number, Mat][] = [[LY.tok, E.emb], [LY.emb, E.emb], [LY.att, E.x0], [LY.n1, E.a], [LY.ff, E.a], [LY.n2, E.out]];
  const up = k === 0 ? seg(t, 0.3, 0.95) : k === 1 ? 1 : k === 2 ? 1 + seg(s2, 0, 0.14) : k === 3 ? 2 + seg(s3, 0, 0.2) + seg(s3, 0.3, 0.5) + seg(s3, 0.65, 0.85) : 5;
  w.forEach((q, j) => { const x = EX(j, n), a = Math.min(4, Math.floor(up)), u = up - a, y = lerp(eStops[a][0], eStops[a + 1][0], u), v = k === 1 ? E.emb[j].map((e, c) => e + E.pos[j][c] * seg(t, 0.35, 0.75)) : eStops[u > 0.6 ? a + 1 : a][1][j]; o += chip(x, LY.tok + 6, q, C.ink, 1) + (k > 0 || t > 0.25 ? print(v, x, y, 30, C.q, 2) : '');
    if (k === 1) { const W = range(23).map((c): P => [x - 24 + c * 2.1, LY.emb + 33 - 7 * Math.sin((c / 22) * (2 + j * 2.6) + j)]); o += g({ opacity: hump(t, 0.05, 0.2, 0.6, 0.8), transform: `translate(0 ${n2(-26 * seg(t, 0.25, 0.7))})` }, trail(W, C.k, 2)); } });
  if (k === 2) [0, 1].forEach((h) => w.forEach((_, i) => w.forEach((_, j) => { const p = E.att.a[h][i][j]; if (p < 0.08) return; const a = EX(j, n), b = EX(i, n), d = h ? 1 : -1, pts: P[] = i === j ? range(9).map((q) => { const e = (q / 8) * 2 * Math.PI; return [a + 13 * Math.sin(e), LY.att + d * (15 + 9 * (1 - Math.cos(e)))]; }) : range(13).map((q) => { const e = q / 12; return [lerp(a, b, e), LY.att + d * (15 + (12 + Math.abs(a - b) * 0.12) * 4 * e * (1 - e))]; }); o += g({ opacity: +(hump(t, 0.16, 0.25, 0.88, 1) * (0.15 + 0.7 * p)).toFixed(2) }, trail(pts, HC[h], 0.6 + 4.5 * p)) + comet(pts, lin(t, 0.24 + i * 0.05, 0.6 + i * 0.05), HC[h], 1.6 + 3.4 * p, 0.16); })));
  // bridge
  const br = k === 4 ? seg(t, 0.1, 0.9) : k > 4 ? 1 : 0; if (br > 0) { const rt: P[] = [[398, LY.n2], [420, LY.n2], [420, DYL.cross], [448, DYL.cross]]; const c = range(25).map((q) => along(rt, (q / 24) * br)); o += trail(c, C.q, 3) + (k === 4 ? w.map((_, j) => comet(rt, lin(t, 0.1 + j * 0.1, 0.6 + j * 0.1), C.q, 5.5, 0.18)).join('') : '') + (k < 6 ? text(420, LY.n2 - 12, 'k, v', { sz: 13, c: C.q }) : ''); }
  if (di >= 0) {
    const d = R.steps[di], m = di + 1, words = wordsOf(R.y), dS: [number, number, Mat][] = [[0, DYL.emb, d.emb], [0.1, DYL.self, d.x0], [0.3, DYL.self, d.x0], [0.35, DYL.n1, d.a], [0.42, DYL.cross, d.a], [0.6, DYL.cross, d.a], [0.66, DYL.n2, d.b], [0.72, DYL.ff, d.b], [0.8, DYL.n3, d.c], [1, DYL.n3, d.c]]; let a = 0; while (a < dS.length - 2 && p1 >= dS[a + 1][0]) a++; const u = seg(p1, dS[a][0], dS[a + 1][0]), y = lerp(dS[a][1], dS[a + 1][1], u);
    range(m).forEach((j) => { const x = DX(j, m), x0 = j < m - 1 ? DX(j, m - 1) : 612, mv = di > 0 ? seg(t, 0, 0.1) : 1, X = j < m - 1 ? lerp(x0, x, mv) : x, ty = DYL.tok + 6 + (m > 4 ? 34 * (j % 2) : 0); if (j === m - 1 && di > 0 && t < 0.1) { const z = seg(t, 0, 0.1); o += chip(lerp(612, x, z), lerp(60, ty, z), words[j], C.v, 1, true); } else o += chip(X, ty, words[j].replace('<start>', 'start'), C.ink, 1, j === m - 1); if (p1 > 0 || di === 0) o += print(dS[u > 0.6 ? a + 1 : a][2][j], X, y, 30, C.v, 2, j === m - 1 ? 1 : 0.6); });
    const L = m - 1, x = DX(L, m);
    [0, 1].forEach((h) => { range(m).forEach((j) => { const p = d.self.a[h][L][j], e = hump(p1, 0.13, 0.16, 0.27, 0.3), b = DX(j, m); if (e > 0.02 && p > 0.05 && j < L) { const pts: P[] = range(11).map((q) => { const z = q / 10; return [lerp(b, x, z), DYL.self + (h ? 1 : -1) * (15 + 16 * 4 * z * (1 - z))]; }); o += g({ opacity: +(e * (0.2 + 0.7 * p)).toFixed(2) }, trail(pts, HC[h], 0.6 + 5 * p)) + comet(pts, lin(p1, 0.15, 0.26), HC[h], 2 + 3 * p, 0.2); } });
      w.forEach((_, j) => { const p = d.cross.a[h][L][j], e = hump(p1, 0.43, 0.47, 0.6, 0.64); if (e > 0.02 && p > 0.05) { const pts: P[] = [[EX(j, n), LY.n2 - 15], [EX(j, n) + 12, 196 - h * 8], [412 + h * 9, 196 - h * 8], [412 + h * 9, DYL.cross - 27 + h * 8], [x + (h ? 6 : -6), DYL.cross - 15]]; o += g({ opacity: +(e * (0.2 + 0.8 * p)).toFixed(2) }, trail(pts, HC[h], 0.8 + 5 * p)) + comet(pts, lin(p1, 0.46, 0.6), HC[h], 2 + 4 * p, 0.12) + (p > 0.3 ? text(EX(j, n) - 8, LY.n2 - 26 - h * 15, f(p), { sz: 13, m: 1, b: 1, c: HC[h], an: 'end' }) : ''); } }); });
    const so = seg(p1, 0.8, 0.9), P0 = d.p[L], best = P0.indexOf(Math.max(...P0)), all = wordsOf(range(16)); if (so > 0) { o += range(16).map((q) => { const X = 446 + q * 21, H = 58 * P0[q] * so; return rect(n2(X), n2(DYL.soft - H), 16, n2(H + 1), q === best ? C.v : C.mut, { rx: 1 }) + text(X + 12, DYL.soft + 8, all[q].replace(/[<>]/g, ''), { sz: 11, an: 'end', c: q === best ? C.ink : C.mut, transform: `rotate(-32 ${X + 12} ${DYL.soft + 8})` }); }).join(''); const pop = seg(p1, 0.92, 1); o += pop > 0 ? chip(612, lerp(DYL.soft - 60, 58, pop), words[m], C.v, pop, true) : ''; }
    o += text(612, 24, words.slice(1, m).concat(p1 > 0.95 ? [words[m]] : []).filter((q) => q !== '<stop>').join(' ') || ' ', { sz: 19, b: 1 });
  }
  void enc; void STOP; void cell; void sum; void arrow; void box; void circle; void cap; void vec;
  return stage(s, 900, 602, o, enc ? (k === 4 ? lerp(210, 470, t) : 210) : di === 0 && k === 6 ? lerp(420, 590, seg(t, 0.4, 0.8)) : 640, 'A complete transformer translates a short sentence word by word');
};

/* ---- position encoding as clocks ---- */
const posDraw = (s: State, k: number, t: number) => {
  const d = 16, N = 12, u = k === 0 ? t * 3 : k === 1 ? 3 + t * (N - 3) : N, W = 740; let o = '';
  range(8).forEach((i) => { const x = 52 + i * 91, w = 1 / 10000 ** ((2 * i) / d), a = u * w, r = 32, y = 70; o += circle(x, y, r, C.soft, { stroke: C.line }) + line(x, y, n2(x + r * Math.cos(a)), n2(y - r * Math.sin(a)), C.q, { 'stroke-width': 3, 'stroke-linecap': 'round' }) + circle(n2(x + r * Math.cos(a)), n2(y - r * Math.sin(a)), 4.5, C.q) + line(n2(x + r * Math.cos(a)), y, n2(x + r * Math.cos(a)), n2(y - r * Math.sin(a)), C.k, { 'stroke-width': 2 }) + text(x, y + 52, `${i * 2}, ${i * 2 + 1}`, { sz: 12, m: 1, c: C.mut }); });
  const cw = 44, ch = 13, x0 = 120, y0 = 160; range(N).forEach((p) => { if (p > u) return; const v = pe(p, d), e = clamp((u - p) * 3); o += g({ opacity: e }, v.map((q, i) => rect(x0 + p * cw, y0 + i * ch, cw - 2, ch - 1, mix(q < 0 ? C.k : C.q, Math.abs(q) * 0.9, C.bg))).join('')) + text(x0 + p * cw + 21, y0 + d * ch + 16, p, { sz: 12, m: 1, c: C.mut }); });
  o += text(x0 - 10, y0 + 12, 'feature 0', { sz: 12, an: 'end', c: C.mut }) + text(x0 - 10, y0 + d * ch - 3, 'feature 15', { sz: 12, an: 'end', c: C.mut }) + text(x0 + (N * cw) / 2, y0 + d * ch + 36, 'position of the word', { sz: 13, c: C.mut }) + (u < N ? rect(n2(x0 + Math.floor(u) * cw - 2), y0 - 3, cw + 2, d * ch + 5, 'none', { stroke: C.ink, 'stroke-width': 2 }) : '');
  if (k === 2) { const c = 2 + Math.round(6 * seg(t, 0.1, 0.9)); const dd = range(N).map((p) => Math.sqrt(sum(pe(p, d).map((v, i) => (v - pe(c, d)[i]) ** 2)))); o += range(N).map((p) => rect(x0 + p * cw - 1, y0, cw, d * ch, C.bg, { opacity: +clamp(dd[p] / 4.6, 0, 0.88).toFixed(2) })).join('') + rect(x0 + c * cw - 2, y0 - 3, cw + 2, d * ch + 5, 'none', { stroke: C.ink, 'stroke-width': 3 }); }
  return stage(s, W, 408, o, k === 2 ? 300 : x0 + u * cw, 'Eight clock hands turn at different speeds; their heights and widths are the position encoding');
};

export default {
  'f18-model': film({ title: 'A whole transformer translates a sentence', src: 'Week 11, part 2, slides 17 to 19, 51, 57 to 59 and 76. The model is a tiny one, trained for this page (not from the slides)', controls: [pickS], scenes: fullScenes, draw: fullDraw }),
  'f18-self': film({ title: 'Self-attention: one word asks, all words answer', src: 'Week 11, part 2, slides 28 to 35', controls: [pickS], scenes: (s) => { const w = (s.x as string).split(' '), i = w.includes('kal') ? w.indexOf('kal') : 0; return [[4.5, 'Three matrices turn every word vector into three smaller ones: a query q, a key k and a value v.'], [5, `“${w[i]}” sends its query to every word. There it meets the key. The dot product says how well they fit.`], [3.5, 'Softmax turns the scores into weights that add up to 1.'], [4.5, 'Each value is multiplied by its weight, and all of them flow together.'], [3, w[i] === 'kal' && run(s.x).E.att.a[1][i].at(-1)! > 0.5 ? 'The result is a new vector for “kal”. It is now mostly about the verb, which decides between yesterday and tomorrow.' : `The result is a new vector for “${w[i]}” that knows its surroundings.`], [4, 'In truth no word waits for another. All rows are one matrix product, computed at once.']]; }, draw: selfDraw }),
  'f18-heads': film({ title: 'Two heads look at different things', src: 'Week 11, part 2, slides 37 to 44', controls: [pickS], scenes: (s) => { const w = (s.x as string).split(' '), A = run(s.x).E.att.a; return w.map((q, i): Scene => [3.6, `“${q}”: head 1 looks mostly at “${w[A[0][i].indexOf(Math.max(...A[0][i]))]}”, head 2 mostly at “${w[A[1][i].indexOf(Math.max(...A[1][i]))]}”. These are the learned weights.`]); }, draw: headDraw }),
  'f18-position': film({ title: 'Position encoding: a row of clocks', src: 'Week 11, part 2, slides 61 to 67', scenes: [[4, 'Each pair of features is a clock hand. The first turns fast, the next ones slower and slower. The width is the cosine, the height the sine.'], [7, 'At each position we read all the clocks and write them down as one column.'], [5, 'Columns that are close look alike, and columns far apart look different. Faded means far away. So the model can sense distance.']], draw: posDraw }),
};
