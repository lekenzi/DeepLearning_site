/** Restricted Boltzmann machines and Markov chains (chapters 21 and 22). W has one row for each visible unit. No drawing code. */
import { dot, range, sum, transpose, type Mat, type Vec } from './math';
import { sig } from './neuron';
import { rng } from './rand';
export interface Rbm { W: Mat; b: Vec; c: Vec }
export const bits = (n: number) => range(2 ** n).map((k) => range(n).map((i) => (k >> (n - 1 - i)) & 1));
export const energy = (r: Rbm, v: Vec, h: Vec) => -sum(v.map((x, i) => x * dot(r.W[i], h))) - dot(r.b, v) - dot(r.c, h);
export const pH = (r: Rbm, v: Vec) => r.c.map((c, j) => sig(c + sum(v.map((x, i) => x * r.W[i][j]))));
export const pV = (r: Rbm, h: Vec) => r.b.map((b, i) => sig(b + dot(r.W[i], h)));
/** ln of the sum over all h of exp(-E(v, h)): the hidden units can be summed one by one. */
export const logFree = (r: Rbm, v: Vec) => dot(r.b, v) + sum(r.c.map((c, j) => Math.log1p(Math.exp(c + sum(v.map((x, i) => x * r.W[i][j]))))));
export function exact(r: Rbm) { const V = bits(r.b.length), f = V.map((v) => logFree(r, v)), m = Math.max(...f), w = f.map((x) => Math.exp(x - m)), z = sum(w); return { V, p: w.map((x) => x / z), logZ: m + Math.log(z) }; }
export const loglik = (r: Rbm, data: Vec[], logZ = exact(r).logZ) => sum(data.map((v) => logFree(r, v))) / data.length - logZ;
export interface Stat { W: Mat; b: Vec; c: Vec }
/** Mean of v h^T, v and p(h|v) over weighted visible vectors. */
export function stats(r: Rbm, V: Vec[], w = V.map(() => 1 / V.length)): Stat { const S: Stat = { W: r.W.map((q) => q.map(() => 0)), b: r.b.map(() => 0), c: r.c.map(() => 0) }; V.forEach((v, k) => { const h = pH(r, v); v.forEach((x, i) => { S.b[i] += w[k] * x; h.forEach((y, j) => (S.W[i][j] += w[k] * x * y)); }); h.forEach((y, j) => (S.c[j] += w[k] * y)); }); return S; }
export const step = (r: Rbm, P: Stat, N: Stat, eta: number): Rbm => ({ W: r.W.map((q, i) => q.map((x, j) => x + eta * (P.W[i][j] - N.W[i][j]))), b: r.b.map((x, i) => x + eta * (P.b[i] - N.b[i])), c: r.c.map((x, j) => x + eta * (P.c[j] - N.c[j])) });
type R = ReturnType<typeof rng>;
export const flip = (p: Vec, r: R) => p.map((x) => +(r.u() < x));
export const gibbs = (m: Rbm, v: Vec, r: R) => { const h = flip(pH(m, v), r); return { h, v: flip(pV(m, h), r) }; };
export const initRbm = (m: number, n: number, seed = 2, s = 0.1): Rbm => { const r = rng(seed); return { W: range(m).map(() => range(n).map(() => s * r.n())), b: Array(m).fill(0), c: Array(n).fill(0) }; };
/** Tiny pictures, 2 x 3 pixels: the two rows and the three columns. */
export const PATCH: Vec[] = [[1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1], [1, 0, 0, 1, 0, 0], [0, 1, 0, 0, 1, 0], [0, 0, 1, 0, 0, 1]];
/** k = 0: exact gradient. k > 0: contrastive divergence, with 4 chains from every example. */
export function train(data: Vec[], hid: number, k: number, steps: number, eta = 0.4, seed = 2, every = 1) { let m = initRbm(data[0].length, hid, seed); const r = rng(seed + 50), out: { m: Rbm; L: number }[] = [{ m, L: loglik(m, data) }]; for (let t = 1; t <= steps; t++) { const P = stats(m, data); let N: Stat; if (k === 0) { const e = exact(m); N = stats(m, e.V, e.p); } else { const S = data.flatMap((v) => range(4).map(() => { let x = v; for (let j = 0; j < k; j++) x = gibbs(m, x, r).v; return x; })); N = stats(m, S); } m = step(m, P, N, eta); if (t % every === 0) out.push({ m, L: loglik(m, data) }); } return out; }
export const mulT = (mu: Vec, T: Mat) => transpose(T).map((c) => dot(mu, c));
export const chain = (mu: Vec, T: Mat, n: number) => { const o = [mu]; for (let i = 0; i < n; i++) o.push(mulT(o.at(-1)!, T)); return o; };
export const walkChain = (start: number, T: Mat, n: number, seed: number) => { const r = rng(seed), o = [start]; for (let i = 0; i < n; i++) { let u = r.u(), k = 0; while (k < T.length - 1 && u >= T[o.at(-1)!][k]) u -= T[o.at(-1)!][k++]; o.push(k); } return o; };
/* Word model that counts pairs of words */
export function pairs(txt: string) { const N = new Map<string, Map<string, number>>(), add = (a: string, b: string) => { const m = N.get(a) ?? new Map(); m.set(b, (m.get(b) ?? 0) + 1); N.set(a, m); }; for (const s of txt.toLowerCase().split(/[.!?\n]/)) { const w = s.match(/[a-z']+/g) ?? []; if (!w.length) continue; ['<go>', ...w].forEach((a, i) => add(a, w[i] ?? '■')); } return N; }
export function nextWord(N: Map<string, Map<string, number>>, a: string, u: number | null) { const e = [...(N.get(a) ?? new Map([['■', 1]]))].sort((x, y) => y[1] - x[1]), z = sum(e.map((x) => x[1])); const p = e.map(([w, c]) => [w, c / z] as [string, number]); if (u === null) return { w: p[0][0], p }; let k = 0; while (k < p.length - 1 && u >= p[k][1]) u -= p[k++][1]; return { w: p[k][0], p }; }
