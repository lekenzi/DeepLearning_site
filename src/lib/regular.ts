/** Bias, variance and regularisation (chapter 9). No drawing code. */
import { dot, range, sum, type Mat, type Vec } from './math';
import { solve } from './linalg';
import { rng } from './rand';
import { sig } from './neuron';
export const truth = (x: number) => Math.sin(Math.PI * x);
/** Legendre polynomials on [-1, 1]: the same models as powers of x, but numerically safe. */
export const basis = (x: number, d: number): Vec => { const p = [1, x]; for (let k = 1; k < d; k++) p.push(((2 * k + 1) * x * p[k] - k * p[k - 1]) / (k + 1)); return p.slice(0, d + 1); };
export function fitPoly(X: Vec, Y: Vec, d: number, ridge = 0): Vec { const P = X.map((x) => basis(x, d)); return solve(range(d + 1).map((i) => range(d + 1).map((j) => sum(P.map((r) => r[i] * r[j])) + (i === j ? ridge : 0))), range(d + 1).map((i) => sum(P.map((r, m) => r[i] * Y[m])))); }
export const evalPoly = (c: Vec, x: number) => dot(c, basis(x, c.length - 1));
export const dataset = (seed: number, n: number, noise: number) => { const r = rng(1000 + seed), X = range(n).map((i) => -1 + (2 * (i + r.u())) / n); return { X, Y: X.map((x) => truth(x) + noise * r.n()) }; };
export const GRID = range(41).map((i) => -0.95 + (1.9 * i) / 40);
/** Fit `sets` datasets; average bias squared, variance, and train and test error over them. */
export function biasVariance(d: number, n: number, noise: number, sets = 60, ridge = 0) { const fits = range(sets).map((s) => { const D = dataset(s, n, noise); return { D, c: fitPoly(D.X, D.Y, d, ridge) }; }), P = GRID.map((x) => fits.map((f) => evalPoly(f.c, x))), mean = P.map((p) => sum(p) / sets), bias2 = sum(mean.map((m, i) => (m - truth(GRID[i])) ** 2)) / GRID.length, variance = sum(P.map((p, i) => sum(p.map((v) => (v - mean[i]) ** 2)) / sets)) / GRID.length, train = sum(fits.map((f) => sum(f.D.X.map((x, i) => (evalPoly(f.c, x) - f.D.Y[i]) ** 2)) / n)) / sets; return { fits, mean, bias2, variance, train, test: bias2 + variance + noise * noise }; }
/** Quadratic loss with optimum w* and eigenvalues l along axes turned by `deg`. */
export function quad(l: Vec, deg: number, star: Vec) { const t = (deg * Math.PI) / 180, Q: Mat = [[Math.cos(t), Math.sin(t)], [-Math.sin(t), Math.cos(t)]], z = Q.map((q) => dot(q, star)), back = (y: Vec): Vec => [0, 1].map((j) => Q[0][j] * y[0] + Q[1][j] * y[1]); return { f: (w: Vec) => { const y = Q.map((q) => dot(q, w)); return 0.5 * sum(y.map((v, i) => l[i] * (v - z[i]) ** 2)); }, l2: (a: number) => back(z.map((v, i) => (l[i] / (l[i] + a)) * v)), early: (eta: number, T: number) => back(z.map((v, i) => (1 - (1 - eta * l[i]) ** T) * v)), H: [0, 1].map((i) => [0, 1].map((j) => Q[0][i] * l[0] * Q[0][j] + Q[1][i] * l[1] * Q[1][j])) }; }
export const effective = (l: Vec, a: number) => sum(l.map((v) => v / (v + a)));
export const bagMse = (k: number, V: number, C: number) => V / k + ((k - 1) / k) * C;
/** Errors of k models with variance V and covariance C: average squared error of one model and of the mean of k. */
export function bagSim(k: number, V: number, C: number, trials = 4000) { const r = rng(8); let one = 0, all = 0; for (let t = 0; t < trials; t++) { const s = Math.sqrt(C) * r.n(); let m = 0, e0 = 0; for (let i = 0; i < k; i++) { const e = s + Math.sqrt(V - C) * r.n(); if (!i) e0 = e; m += e; } one += e0 * e0; all += (m / k) ** 2; } return { one: one / trials, all: all / trials }; }
/** One hidden layer with four units; used to compare all 2^4 thinned networks with the scaled network. */
export const DROP = { W: [[1.2, -0.7], [-0.6, 1.4], [0.8, 0.9], [-1.1, 0.5]], b: [0.1, -0.2, 0, 0.3], v: [1.5, -1, 0.8, 1.2], c: -0.6 };
export const dropHidden = (x: Vec) => DROP.W.map((w, i) => Math.max(0, dot(w, x) + DROP.b[i]));
export const thinned = (h: Vec, mask: Vec) => sig(sum(h.map((v, i) => v * mask[i] * DROP.v[i])) + DROP.c);
export function dropExact(h: Vec, p: number) { let mean = 0, lg = 0; for (let m = 0; m < 2 ** h.length; m++) { const mask = h.map((_, i) => (m >> i) & 1), q = mask.reduce((a, b) => a * (b ? p : 1 - p), 1), y = thinned(h, mask); mean += q * y; lg += q * Math.log(y / (1 - y)); } return { mean, geo: sig(lg), scaled: thinned(h.map((v) => v * p), h.map(() => 1)) }; }
