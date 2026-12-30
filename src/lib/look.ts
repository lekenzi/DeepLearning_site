/** A small CNN that is really trained, and the tools of chapter 14 to look inside it. No drawing code. */
import { range, softmax, sum, type Mat, type Vec } from './math';
import { rng } from './rand';
export const N = 10, F1 = 6, F2 = 8, CLASSES = ['horizontal line', 'vertical line', 'cross', 'square'];
export interface Cnn { K1: Mat[]; b1: Vec; K2: Mat[][]; b2: Vec; W: Mat; c: Vec }
export type Mode = 'plain' | 'guided' | 'deconv';
type T3 = Mat[];
const zeros = (n: number, m: number): Mat => range(n).map(() => Array(m).fill(0));
const into = (O: Mat, X: Mat, K: Mat) => { for (let i = 0; i < O.length; i++) for (let j = 0; j < O[0].length; j++) { let v = 0; for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) v += X[i + a][j + b] * K[a][b]; O[i][j] += v; } };
const relu = (A: T3): T3 => A.map((M) => M.map((r) => r.map((v) => Math.max(0, v))));
export function forward(n: Cnn, x: Mat) {
  const a1 = n.K1.map((K, k) => { const O = range(N - 2).map(() => Array(N - 2).fill(n.b1[k])); into(O, x, K); return O; }), h1 = relu(a1);
  const a2 = n.K2.map((Ks, k) => { const O = range(N - 4).map(() => Array(N - 4).fill(n.b2[k])); Ks.forEach((K, c) => into(O, h1[c], K)); return O; }), h2 = relu(a2), q = (N - 4) / 2, v: Vec = [], at: [number, number, number][] = [];
  h2.forEach((M, k) => { for (let i = 0; i < q; i++) for (let j = 0; j < q; j++) { let m = -1, p: [number, number, number] = [k, 0, 0]; for (let a = 0; a < 2; a++) for (let b = 0; b < 2; b++) if (M[2 * i + a][2 * j + b] > m) { m = M[2 * i + a][2 * j + b]; p = [k, 2 * i + a, 2 * j + b]; } v.push(m); at.push(p); } });
  const z = n.W.map((w, i) => { let s = n.c[i]; for (let j = 0; j < v.length; j++) s += w[j] * v[j]; return s; });
  return { a1, h1, a2, h2, v, at, z, p: softmax(z) };
}
const gate = (d: number, a: number, m: Mode) => (m === 'deconv' ? Math.max(0, d) : a > 0 ? (m === 'guided' ? Math.max(0, d) : d) : 0);
/** Send dz (one number per class score) back. Returns gradients of the parameters and of the image. `h2` starts from a unit of layer 2 instead. */
export function backward(n: Cnn, x: Mat, f: ReturnType<typeof forward>, dz: Vec | null, mode: Mode = 'plain', start?: T3) {
  const D2 = start ?? f.h2.map((M) => zeros(M.length, M.length)), dv = Array(f.v.length).fill(0), W = n.W.map((w, i) => w.map((_, j) => (dz ? dz[i] * f.v[j] : 0)));
  if (dz) { n.W.forEach((w, i) => w.forEach((q, j) => { dv[j] += q * dz[i]; })); f.at.forEach(([k, i, j], t) => { D2[k][i][j] += dv[t]; }); }
  const d2 = D2.map((M, k) => M.map((r, i) => r.map((v, j) => gate(v, f.a2[k][i][j], mode)))), D1 = f.h1.map((M) => zeros(M.length, M.length)), K2 = n.K2.map((Ks) => Ks.map(() => zeros(3, 3))), b2 = d2.map((M) => sum(M.map(sum)));
  const back = (d: Mat, X: Mat, K: Mat, gK: Mat, gX: Mat) => { for (let i = 0; i < d.length; i++) for (let j = 0; j < d.length; j++) { const e = d[i][j]; if (e) for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) { gK[a][b] += e * X[i + a][j + b]; gX[i + a][j + b] += e * K[a][b]; } } };
  d2.forEach((d, k) => n.K2[k].forEach((K, c) => back(d, f.h1[c], K, K2[k][c], D1[c])));
  const d1 = D1.map((M, k) => M.map((r, i) => r.map((v, j) => gate(v, f.a1[k][i][j], mode)))), K1 = n.K1.map(() => zeros(3, 3)), dx = zeros(N, N); d1.forEach((d, k) => back(d, x, n.K1[k], K1[k], dx));
  return { x: dx, g: { K1, b1: d1.map((M) => sum(M.map(sum))), K2, b2, W, c: dz ? [...dz] : Array(CLASSES.length).fill(0) } as Cnn };
}
/** One noisy picture of class c. */
export function picture(c: number, r: ReturnType<typeof rng>, noise = 0.08): Mat {
  const X = zeros(N, N), v = 0.75 + 0.25 * r.u(), len = 6 + r.int(3), a = r.int(N - len + 1), p = 2 + r.int(N - 4), q = 2 + r.int(N - 4);
  if (c === 0) for (let j = 0; j < len; j++) X[p][a + j] = v; else if (c === 1) for (let i = 0; i < len; i++) X[a + i][p] = v; else if (c === 2) { const m = 2 + r.int(2), y = m + r.int(N - 2 * m), x = m + r.int(N - 2 * m); for (let t = -m; t <= m; t++) { X[y][x + t] = v; X[y + t][x] = v; } } else { const k = 4 + r.int(3), y = r.int(N - k), x = r.int(N - k); for (let t = 0; t <= k; t++) { X[y][x + t] = v; X[y + k][x + t] = v; X[y + t][x] = v; X[y + t][x + k] = v; } }
  void q; return X.map((w) => w.map((u) => Math.max(0, Math.min(1, u + noise * r.n()))));
}
export const dataset = (n: number, seed: number) => { const r = rng(seed); return range(n).map((i) => ({ x: picture(i % 4, r), y: i % 4 })); };
export const initCnn = (seed = 2): Cnn => { const r = rng(seed), k = (s: number) => range(3).map(() => range(3).map(() => s * r.n())); return { K1: range(F1).map(() => k(Math.sqrt(2 / 9))), b1: Array(F1).fill(0), K2: range(F2).map(() => range(F1).map(() => k(Math.sqrt(2 / 54)))), b2: Array(F2).fill(0), W: range(4).map(() => range(F2 * 9).map(() => 0.05 * r.n())), c: Array(4).fill(0) }; };
const walk = (a: any, b: any, f: (x: number, y: number) => number): any => (Array.isArray(a) ? a.map((v, i) => walk(v, b[i], f)) : typeof a === 'number' ? f(a, b) : Object.fromEntries(Object.keys(a).map((k) => [k, walk(a[k], b[k], f)])));
export const accuracy = (n: Cnn, D: { x: Mat; y: number }[]) => D.filter((d) => { const z = forward(n, d.x).z; return z.indexOf(Math.max(...z)) === d.y; }).length / D.length;
/** Mini-batch Adam with a little weight decay. */
export function trainCnn(steps: number, eta = 0.01, batch = 16, seed = 2) { const D = dataset(400, 7), r = rng(9); let n = initCnn(seed), m = walk(n, n, () => 0), v = walk(n, n, () => 0); for (let t = 1; t <= steps; t++) { let G = walk(n, n, (a) => 2e-4 * a * 2); for (let b = 0; b < batch; b++) { const d = D[r.int(D.length)], f = forward(n, d.x), g = backward(n, d.x, f, f.p.map((p, i) => (p - +(i === d.y)) / batch)).g; G = walk(G, g, (a, c) => a + c); } m = walk(m, G, (a, g) => 0.9 * a + 0.1 * g); v = walk(v, G, (a, g) => 0.999 * a + 0.001 * g * g); const s = walk(m, v, (a, b) => (eta * a) / (1 - 0.9 ** t) / (Math.sqrt(b / (1 - 0.999 ** t)) + 1e-8)); n = walk(n, s, (a, b) => a - b); } return n; }
/** Probability of class c with a grey patch placed at every position. */
export const occlude = (n: Cnn, x: Mat, c: number, k: number, grey = 0.5): Mat => range(N - k + 1).map((i) => range(N - k + 1).map((j) => forward(n, x.map((r, a) => r.map((v, b) => (a >= i && a < i + k && b >= j && b < j + k ? grey : v)))).p[c]));
export const saliency = (n: Cnn, x: Mat, c: number, mode: Mode) => backward(n, x, forward(n, x), range(4).map((i) => +(i === c)), mode).x;
/** Gradient ascent on the image: raise the score of class c, minus lambda times the squared distance from `from`. Pixels stay in 0..1. */
export function dream(n: Cnn, x0: Mat, c: number, lam: number, eta: number, steps: number, from?: Mat) { let x = x0; const out = [{ x, f: forward(n, x).p }]; for (let t = 0; t < steps; t++) { const g = saliency(n, x, c, 'plain'); x = x.map((r, i) => r.map((v, j) => Math.max(0, Math.min(1, v + eta * (g[i][j] - 2 * lam * (v - (from?.[i][j] ?? 0))))))); out.push({ x, f: forward(n, x).p }); } return out; }
/** Patches of the data set that excite filter k of layer 1 or 2 the most. */
export function topPatches(n: Cnn, layer: 1 | 2, k: number, D: { x: Mat }[], m = 6) { const s = layer === 1 ? 3 : 5; return D.map((d, id) => { const M = (layer === 1 ? forward(n, d.x).a1 : forward(n, d.x).a2)[k]; let b = { v: -Infinity, i: 0, j: 0, id }; M.forEach((r, i) => r.forEach((v, j) => { if (v > b.v) b = { v, i, j, id }; })); return b; }).sort((a, b) => b.v - a.v).slice(0, m).map((b) => ({ ...b, patch: range(s).map((i) => D[b.id].x[b.i + i].slice(b.j, b.j + s)) })); }
/* Style: feature maps, Gram matrices, and an image optimised to match them. */
export const FILT: Mat[] = [[[-1, -1, -1], [2, 2, 2], [-1, -1, -1]], [[-1, 2, -1], [-1, 2, -1], [-1, 2, -1]], [[2, -1, -1], [-1, 2, -1], [-1, -1, 2]], [[-1, -1, 2], [-1, 2, -1], [2, -1, -1]], [[1, 1, 1], [1, 1, 1], [1, 1, 1]]].map((K) => K.map((r) => r.map((v) => v / 6)));
export const FNAME = ['—', '|', '\\', '/', 'bright'];
const M = 16, wrap = (v: number) => (v + M) % M;
/** Feature maps with wrap-around borders, one row per position, one column per filter. */
export const feats = (x: Mat): Mat => { const o: Mat = []; for (let i = 0; i < M; i++) for (let j = 0; j < M; j++) o.push(FILT.map((K) => { let v = 0; for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) v += x[wrap(i + a - 1)][wrap(j + b - 1)] * K[a][b]; return Math.max(0, v); })); return o; };
export const gram = (V: Mat): Mat => V[0].map((_, a) => V[0].map((_, b) => { let s = 0; for (const r of V) s += r[a] * r[b]; return s / V.length; }));
export const STYLES: Record<string, { name: string; x: Mat }> = Object.fromEntries((Object.entries({ h: ['Horizontal stripes', (i, j) => +(i % 4 < 1)], v: ['Vertical stripes', (i, j) => +(j % 4 < 1)], d: ['Diagonal stripes', (i, j) => +((i + j) % 4 < 1)], c: ['Checks', (i, j) => +((i >> 1) % 2 === (j >> 1) % 2)] }) as [string, [string, (i: number, j: number) => number]][]).map(([k, [name, f]]) => [k, { name, x: range(M).map((i) => range(M).map((j) => f(i, j))) }]));
export const CONTENT: Mat = range(M).map((i) => range(M).map((j) => ((i - 7.5) ** 2 + (j - 7.5) ** 2 < 28 ? 0.8 : 0.15)));
export function styleLoss(x: Mat, style: Mat, alpha: number, beta: number, content = CONTENT) {
  const V = feats(x), G = gram(V), A = gram(feats(style)), P = feats(content), n = V.length, E = G.map((r, a) => r.map((v, b) => v - A[a][b])), Lc = sum(V.map((r, t) => (r[4] - P[t][4]) ** 2)) / n, Ls = sum(E.map((r) => sum(r.map((v) => v * v)))), g = zeros(M, M);
  V.forEach((r, t) => { const i = Math.floor(t / M), j = t % M; r.forEach((v, a) => { if (v <= 0) return; let d = (beta * 4 * sum(E[a].map((e, b) => e * r[b]))) / n; if (a === 4) d += (alpha * 2 * (v - P[t][4])) / n; for (let p = 0; p < 3; p++) for (let q = 0; q < 3; q++) g[wrap(i + p - 1)][wrap(j + q - 1)] += d * FILT[a][p][q]; }); });
  return { L: alpha * Lc + beta * Ls, Lc, Ls, G, A, g };
}
/** Adam on the pixels, starting from noise around the content picture. */
export function transfer(style: Mat, alpha: number, beta: number, steps = 120, eta = 0.04, seed = 3) { const r = rng(seed); let x = CONTENT.map((w) => w.map(() => 0.3 + 0.3 * r.u())), m = zeros(M, M), v = zeros(M, M); const out: { x: Mat; Lc: number; Ls: number; G: Mat }[] = []; for (let t = 1; t <= steps + 1; t++) { const s = styleLoss(x, style, alpha, beta); out.push({ x, Lc: s.Lc, Ls: s.Ls, G: s.G }); m = m.map((w, i) => w.map((q, j) => 0.9 * q + 0.1 * s.g[i][j])); v = v.map((w, i) => w.map((q, j) => 0.999 * q + 0.001 * s.g[i][j] ** 2)); x = x.map((w, i) => w.map((q, j) => Math.max(0, Math.min(1, q - (eta * m[i][j]) / (1 - 0.9 ** t) / (Math.sqrt(v[i][j] / (1 - 0.999 ** t)) + 1e-8))))); } return out; }
