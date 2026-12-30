/** Convolution, pooling, network sizes and residual blocks (chapter 12). No drawing code. */
import { dot, range, sum, type Mat, type Vec } from './math';
import { rng } from './rand';
import { sig } from './neuron';
import { RING } from './deep';
export const outSize = (w: number, f: number, p: number, s: number) => Math.floor((w - f + 2 * p) / s) + 1;
export const pad = (I: Mat, p: number): Mat => range(I.length + 2 * p).map((i) => range(I[0].length + 2 * p).map((j) => I[i - p]?.[j - p] ?? 0));
/** What every library calls convolution: slide the kernel without flipping it. */
export function conv2d(I: Mat, K: Mat, p = 0, s = 1): Mat { const X = pad(I, p), h = outSize(I.length, K.length, p, s), w = outSize(I[0].length, K[0].length, p, s); return range(Math.max(0, h)).map((i) => range(Math.max(0, w)).map((j) => { let v = 0; for (let a = 0; a < K.length; a++) for (let b = 0; b < K[0].length; b++) v += X[i * s + a][j * s + b] * K[a][b]; return v; })); }
export const conv1d = (x: Vec, w: Vec) => range(x.length - w.length + 1).map((t) => dot(w, x.slice(t, t + w.length)));
export const pool2d = (I: Mat, f: number, s: number, avg = false): Mat => range(outSize(I.length, f, 0, s)).map((i) => range(outSize(I[0].length, f, 0, s)).map((j) => { const v = range(f * f).map((q) => I[i * s + Math.floor(q / f)][j * s + (q % f)]); return avg ? sum(v) / v.length : Math.max(...v); }));
const art = (r: string[]) => r.map((l) => [...l].map((c) => ({ '.': 0, '-': 0.5, '#': 1 })[c]!));
export const PICS: Record<string, { name: string; I: Mat }> = {
  a: { name: 'Letter A', I: art(['............', '.....##.....', '.....##.....', '....#..#....', '....#..#....', '...#....#...', '...######...', '..#......#..', '..#......#..', '.#........#.', '.#........#.', '............']) },
  house: { name: 'House', I: art(['............', '.....##.....', '....####....', '...######...', '..########..', '.##########.', '..--------..', '..-##-##--..', '..-##-##--..', '..----##--..', '..----##--..', '............']) },
  disc: { name: 'Disc', I: range(12).map((i) => range(12).map((j) => ((i - 5.5) ** 2 + (j - 5.5) ** 2 < 17 ? 1 : 0))) },
  ramp: { name: 'Smooth ramp', I: range(12).map(() => range(12).map((j) => j / 11)) },
};
export const KERNELS: Record<string, { name: string; K: Mat }> = {
  blur: { name: 'Blur (all 1/9)', K: range(3).map(() => Array(3).fill(1 / 9)) },
  sharp: { name: 'Sharpen', K: [[0, -1, 0], [-1, 5, -1], [0, -1, 0]] },
  edge: { name: 'All edges', K: [[1, 1, 1], [1, -8, 1], [1, 1, 1]] },
  vert: { name: 'Vertical edges', K: [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]] },
  horz: { name: 'Horizontal edges', K: [[-1, -1, -1], [0, 0, 0], [1, 1, 1]] },
  id: { name: 'Copy', K: [[0, 0, 0], [0, 1, 0], [0, 0, 0]] },
};
/** Architectures: c = convolution, p = pooling, f = fully connected, g = global average pooling. */
export type Spec = { t: 'c' | 'p' | 'f' | 'g'; f?: number; k?: number; s?: number; p?: number };
export interface Row { name: string; h: number; d: number; weights: number; biases: number; mult: number; bad?: boolean }
/** "c5x6 s1 p0, m2 s2, f120" -> specs; null when something is not understood. */
export function parseArch(t: string): Spec[] | null {
  const out: Spec[] = []; for (const part of t.toLowerCase().split(',').map((x) => x.trim()).filter(Boolean)) { const m = part.match(/^(?:c(\d+)x(\d+)|m(\d+)|f(\d+)|(gap))((?:\s+[sp]\d+)*)$/); if (!m) return null; const s = Number(m[6].match(/s(\d+)/)?.[1] ?? (m[3] ?? 1)), p = Number(m[6].match(/p(\d+)/)?.[1] ?? 0); if (s < 1) return null; out.push(m[1] ? { t: 'c', f: +m[1], k: +m[2], s, p } : m[3] ? { t: 'p', f: +m[3], s, p } : m[4] ? { t: 'f', k: +m[4] } : { t: 'g' }); }
  return out.length ? out : null;
}
export function sizes(h: number, d: number, L: Spec[]): Row[] {
  const R: Row[] = [{ name: 'Input', h, d, weights: 0, biases: 0, mult: 0 }];
  for (const l of L) { const q = R.at(-1)!; if (l.t === 'f') { const n = q.h * q.h * q.d; R.push({ name: `Dense ${l.k}`, h: 1, d: l.k!, weights: n * l.k!, biases: l.k!, mult: n * l.k! }); } else if (l.t === 'g') R.push({ name: 'Average over all positions', h: 1, d: q.d, weights: 0, biases: 0, mult: 0 }); else { const o = outSize(q.h, l.f!, l.p!, l.s!), k = l.t === 'c' ? l.k! : q.d, w = l.t === 'c' ? l.f! * l.f! * q.d * k : 0; R.push({ name: l.t === 'c' ? `Conv ${l.f}×${l.f}, ${k} filters` : `Max pool ${l.f}×${l.f}`, h: o, d: k, weights: w, biases: l.t === 'c' ? k : 0, mult: w * o * o, bad: o < 1 }); if (o < 1) break; } }
  return R;
}
const rep = (n: number, s: string) => Array(n).fill(s).join(', ');
export const ARCH: Record<string, { name: string; h: number; d: number; t: string }> = {
  lenet: { name: 'LeNet-5', h: 32, d: 1, t: 'c5x6, m2 s2, c5x16, m2 s2, f120, f84, f10' },
  alex: { name: 'AlexNet (sizes of the lecture)', h: 227, d: 3, t: 'c11x96 s4, m3 s2, c5x256, m3 s2, c3x384, c3x384, c3x256, m3 s2, f4096, f4096, f1000' },
  alexp: { name: 'AlexNet with padding', h: 227, d: 3, t: 'c11x96 s4, m3 s2, c5x256 p2, m3 s2, c3x384 p1, c3x384 p1, c3x256 p1, m3 s2, f4096, f4096, f1000' },
  vgg: { name: 'VGG-16', h: 224, d: 3, t: [rep(2, 'c3x64 p1'), rep(2, 'c3x128 p1'), rep(3, 'c3x256 p1'), rep(3, 'c3x512 p1'), rep(3, 'c3x512 p1')].join(', m2 s2, ') + ', m2 s2, f4096, f4096, f1000' },
};
/** A stack of blocks of two layers, with or without the identity connection. ReLU, width k, logistic output on RING. */
export interface Stack { A: Mat; W1: Mat[]; b1: Mat; W2: Mat[]; b2: Mat; out: Vec; c: number }
export const initStack = (n: number, k: number, seed = 4): Stack => { const r = rng(seed), M = (a: number, b: number) => range(a).map(() => range(b).map(() => r.n() * Math.sqrt(1 / b))); return { A: M(k, 2), W1: range(n).map(() => M(k, k)), b1: range(n).map(() => Array(k).fill(0)), W2: range(n).map(() => M(k, k)), b2: range(n).map(() => Array(k).fill(0)), out: range(k).map(() => r.n() / Math.sqrt(k)), c: 0 }; };
const mv = (W: Mat, h: Vec) => { const o = new Array(W.length); for (let i = 0; i < W.length; i++) { let v = 0; const w = W[i]; for (let j = 0; j < h.length; j++) v += w[j] * h[j]; o[i] = v; } return o as Vec; };
export function stackLoss(p: Stack, res: boolean, X = RING.X, y = RING.y) {
  const n = p.W1.length, k = p.A.length, z = (a: Mat) => a.map((r) => r.map(() => 0)), G: Stack = { A: z(p.A), W1: p.W1.map(z), b1: z(p.b1), W2: p.W2.map(z), b2: z(p.b2), out: Array(k).fill(0), c: 0 }, gn = Array(n).fill(0); let J = 0, ok = 0; const m = X.length;
  X.forEach((x, t) => { const h: Mat = [mv(p.A, x)], u: Mat = [], a2: Mat = []; for (let l = 0; l < n; l++) { const a = mv(p.W1[l], h[l]).map((v, i) => Math.max(0, v + p.b1[l][i])); u.push(a); const f = mv(p.W2[l], a).map((v, i) => v + p.b2[l][i] + (res ? h[l][i] : 0)); a2.push(f); h.push(f.map((v) => Math.max(0, v))); }
    const q = sig(dot(p.out, h[n]) + p.c); J -= Math.log(Math.max(1e-12, y[t] ? q : 1 - q)) / m; ok += +(q > 0.5 === !!y[t]); const e = (q - y[t]) / m; G.c += e; for (let i = 0; i < k; i++) G.out[i] += e * h[n][i]; let d = p.out.map((w) => w * e);
    for (let l = n - 1; l >= 0; l--) { gn[l] += sum(d.map((v) => v * v)); const da = d.map((v, i) => (a2[l][i] > 0 ? v : 0)), du = Array(k).fill(0), dh = Array(k).fill(0); for (let i = 0; i < k; i++) if (da[i]) { G.b2[l][i] += da[i]; for (let j = 0; j < k; j++) { G.W2[l][i][j] += da[i] * u[l][j]; du[j] += p.W2[l][i][j] * da[i]; } } for (let i = 0; i < k; i++) if (u[l][i] > 0) { G.b1[l][i] += du[i]; for (let j = 0; j < k; j++) { G.W1[l][i][j] += du[i] * h[l][j]; dh[j] += p.W1[l][i][j] * du[i]; } } d = dh.map((v, i) => v + (res ? da[i] : 0)); }
    for (let i = 0; i < k; i++) for (let j = 0; j < 2; j++) G.A[i][j] += d[i] * x[j]; });
  return { J, acc: ok / m, G, grad: gn.map(Math.sqrt) };
}
export function trainStack(res: boolean, blocks: number, eta: number, steps: number, k = 8) { let p = initStack(blocks, k); if (res) p = { ...p, W2: p.W2.map((W) => W.map((r) => r.map((v) => v * 0.1))) }; const out: { J: number; acc: number; grad: Vec }[] = [], st = (a: Mat, g: Mat) => a.map((r, i) => r.map((v, j) => v - eta * g[i][j])); for (let t = 0; t <= steps; t++) { const { J, acc, G, grad } = stackLoss(p, res); out.push({ J, acc, grad }); p = { A: st(p.A, G.A), W1: p.W1.map((w, l) => st(w, G.W1[l])), b1: st(p.b1, G.b1), W2: p.W2.map((w, l) => st(w, G.W2[l])), b2: st(p.b2, G.b2), out: p.out.map((v, i) => v - eta * G.out[i]), c: p.c - eta * G.c }; } return out; }
