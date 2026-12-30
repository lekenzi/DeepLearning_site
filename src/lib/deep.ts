/** Activation functions, weight initialisation and batch normalisation (chapter 10). No drawing code. */
import { dot, range, sum, type Mat, type Vec } from './math';
import { rng } from './rand';
import { sig } from './neuron';
const phi = (x: number) => Math.exp(-0.5 * x * x) / Math.sqrt(2 * Math.PI);
/** Standard normal distribution function, by the power series (small x) or its tail bound (large x). */
export function Phi(x: number) { if (Math.abs(x) > 7) return +(x > 0); let t = x, s = x; for (let k = 1; k < 120; k++) { t *= (x * x) / (2 * k + 1); s += t; } return 0.5 + phi(x) * s; }
export const SELU = { l: 1.0507009873554805, a: 1.6732632423543772 };
export interface Fn { f: (x: number, a: number) => number; d: (x: number, a: number) => number; name: string; par?: string }
export const FN: Record<string, Fn> = {
  sigmoid: { name: 'Sigmoid', f: sig, d: (x) => sig(x) * (1 - sig(x)) },
  tanh: { name: 'Tanh', f: Math.tanh, d: (x) => 1 - Math.tanh(x) ** 2 },
  relu: { name: 'ReLU', f: (x) => Math.max(0, x), d: (x) => +(x > 0) },
  leaky: { name: 'Leaky / parametric ReLU', par: 'α', f: (x, a) => (x > 0 ? x : a * x), d: (x, a) => (x > 0 ? 1 : a) },
  elu: { name: 'ELU', par: 'α', f: (x, a) => (x > 0 ? x : a * (Math.exp(x) - 1)), d: (x, a) => (x > 0 ? 1 : a * Math.exp(x)) },
  selu: { name: 'SELU', f: (x) => SELU.l * (x > 0 ? x : SELU.a * (Math.exp(x) - 1)), d: (x) => SELU.l * (x > 0 ? 1 : SELU.a * Math.exp(x)) },
  gelu: { name: 'GELU', f: (x) => x * Phi(x), d: (x) => Phi(x) + x * phi(x) },
  swish: { name: 'Swish (β = 1: SiLU)', par: 'β', f: (x, b) => x * sig(b * x), d: (x, b) => sig(b * x) + b * x * sig(b * x) * (1 - sig(b * x)) },
  maxout: { name: 'Maxout of αx and −αx', par: 'α', f: (x, a) => Math.max(a * x, -a * x), d: (x, a) => (x > 0 ? a : -a) },
};
export type Act = 'tanh' | 'sigmoid' | 'relu';
const sd = (v: number[]) => { const m = sum(v) / v.length; return Math.sqrt(sum(v.map((x) => (x - m) ** 2)) / v.length); };
/** Send random inputs through L layers of n units, then a random signal back. `s` is the standard deviation of the weights. */
export function signal(act: Act, s: number, L = 10, n = 80, m = 50, seed = 5) {
  const r = rng(seed), F = FN[act], W = range(L).map(() => range(n).map(() => range(n).map(() => s * r.n()))); let H: Mat = range(m).map(() => range(n).map(() => r.n()));
  const hs = [H], as: Mat[] = []; for (const w of W) { const A = H.map((h) => w.map((q) => dot(q, h))); as.push(A); H = A.map((a) => a.map((v) => F.f(v, 0))); hs.push(H); }
  let D: Mat = as[L - 1].map((a) => a.map((v) => r.n() * F.d(v, 0))); const g = Array(L).fill(0); g[L - 1] = sd(D.flat());
  for (let l = L - 2; l >= 0; l--) { const w = W[l + 1]; D = D.map((d, i) => { const o = Array(n).fill(0); for (let k = 0; k < n; k++) if (d[k]) for (let j = 0; j < n; j++) o[j] += w[k][j] * d[k]; return o.map((v, j) => v * F.d(as[l][i][j], 0)); }); g[l] = sd(D.flat()); }
  return { h: hs.map((x) => x.flat()), std: hs.map((x) => sd(x.flat())), grad: g };
}
export const hist = (v: number[], lo: number, hi: number, k: number) => { const o = Array(k).fill(0); for (const x of v) o[Math.max(0, Math.min(k - 1, Math.floor(((x - lo) / (hi - lo)) * k)))]++; return o.map((c) => c / v.length); };
/** Batch normalisation of one unit over a mini-batch. */
export function batchNorm(x: Vec, gamma: number, beta: number, eps = 1e-5) { const mu = sum(x) / x.length, v = sum(x.map((q) => (q - mu) ** 2)) / x.length, z = x.map((q) => (q - mu) / Math.sqrt(v + eps)); return { mu, v, z, y: z.map((q) => gamma * q + beta) }; }
export const bnBack = (g: Vec, z: Vec, v: number, gamma: number, eps = 1e-5) => { const a = sum(g) / g.length, b = sum(g.map((q, i) => q * z[i])) / g.length; return g.map((q, i) => (gamma / Math.sqrt(v + eps)) * (q - a - z[i] * b)); };
/** Points in a disc and in a ring around it: not linearly separable. */
export const RING = (() => { const r = rng(12), X: Mat = [], y: Vec = []; for (let i = 0; i < 80; i++) { const c = i % 2, q = c ? 1.3 + 0.5 * r.u() : 0.8 * Math.sqrt(r.u()), t = 2 * Math.PI * r.u(); X.push([q * Math.cos(t), q * Math.sin(t)]); y.push(c); } return { X, y }; })();
export interface Net { W: Mat[]; b: Mat; g: Mat; out: Vec; c: number }
export const initNet = (depth: number, k: number, s: number, seed = 3): Net => { const r = rng(seed); return { W: range(depth).map((l) => range(k).map(() => range(l ? k : 2).map(() => (s * r.n()) / Math.sqrt(l ? k : 2)))), b: range(depth).map(() => Array(k).fill(0)), g: range(depth).map(() => Array(k).fill(1)), out: range(k).map(() => r.n() / Math.sqrt(k)), c: 0 }; };
/** Logistic loss of a tanh network on RING, with gradients, with or without batch normalisation. */
export function netLoss(p: Net, bn: boolean, X = RING.X, y = RING.y) {
  const m = X.length, L = p.W.length, hs = [X], st: { z: Mat; v: Vec }[] = []; let H = X;
  for (let l = 0; l < L; l++) { let A = H.map((h) => p.W[l].map((w, j) => dot(w, h) + (bn ? 0 : p.b[l][j]))); if (bn) { const cols = p.W[l].map((_, j) => batchNorm(A.map((a) => a[j]), p.g[l][j], p.b[l][j])); st.push({ z: cols.map((c) => c.z), v: cols.map((c) => c.v) }); A = A.map((_, i) => cols.map((c) => c.y[i])); } H = A.map((a) => a.map(Math.tanh)); hs.push(H); }
  const q = H.map((h) => sig(dot(p.out, h) + p.c)), J = -sum(q.map((v, i) => Math.log(Math.max(1e-12, y[i] ? v : 1 - v)))) / m, e = q.map((v, i) => (v - y[i]) / m), G: Net = { W: [], b: [], g: [], out: p.out.map((_, j) => sum(e.map((v, i) => v * H[i][j]))), c: sum(e) };
  let D: Mat = e.map((v) => p.out.map((w) => v * w));
  for (let l = L - 1; l >= 0; l--) { let d = D.map((r, i) => r.map((v, j) => v * (1 - hs[l + 1][i][j] ** 2))); G.b[l] = p.b[l].map((_, j) => sum(d.map((r) => r[j]))); G.g[l] = p.g[l].map((_, j) => (bn ? sum(d.map((r, i) => r[j] * st[l].z[j][i])) : 0)); if (bn) { const c = p.W[l].map((_, j) => bnBack(d.map((r) => r[j]), st[l].z[j], st[l].v[j], p.g[l][j])); d = d.map((_, i) => c.map((v) => v[i])); } G.W[l] = p.W[l].map((w, j) => w.map((_, i) => sum(d.map((r, t) => r[j] * hs[l][t][i])))); D = d.map((r) => range(hs[l][0].length).map((i) => sum(p.W[l].map((w, j) => w[i] * r[j])))); }
  return { J, G, acc: sum(q.map((v, i) => +(v > 0.5 === !!y[i]))) / m };
}
export function trainNet(bn: boolean, s: number, eta: number, steps: number, depth = 5, k = 10) { let p = initNet(depth, k, s); const out: { J: number; acc: number }[] = [], st = (a: Mat, g: Mat): Mat => a.map((r, i) => r.map((v, j) => v - eta * g[i][j])); for (let t = 0; t <= steps; t++) { const { J, G, acc } = netLoss(p, bn); out.push({ J, acc }); p = { W: p.W.map((w, l) => st(w, G.W[l])), b: st(p.b, G.b), g: st(p.g, G.g), out: p.out.map((v, j) => v - eta * G.out[j]), c: p.c - eta * G.c }; } return out; }
