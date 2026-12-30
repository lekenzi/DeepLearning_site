/** Optimisers, learning-rate schedules and test surfaces (chapters 5 and 6). No drawing code. */
import { range, sum, type Vec } from './math';
import { sse, sseGrad, type Pt } from './neuron';
import { rng, shuffle } from './rand';
export interface Surface { f: (p: Vec) => number; g: (p: Vec) => Vec }
const STEEP: Pt[] = [{ x: 2, y: 0.2 }, { x: 5, y: 0.9 }];
export const SURF: Record<string, Surface & { start: Vec; min: Vec }> = {
  toy: { f: ([w, b]) => sse(w, b), g: ([w, b]) => sseGrad(w, b), start: [-2, -2], min: [1.792, -2.282] },
  steep: { f: ([w, b]) => sse(w, b, STEEP), g: ([w, b]) => sseGrad(w, b, STEEP), start: [2, 4], min: [1.1945, -3.7753] },
  valley: { f: ([w, b]) => 0.5 * (0.04 * w * w + b * b), g: ([w, b]) => [0.04 * w, b], start: [-5, 2], min: [0, 0] },
};
export interface Hyper { eta: number; beta?: number; b1?: number; b2?: number; eps?: number; wd?: number; lr?: (t: number) => number }
export interface Step { p: Vec; L: number; rate: Vec; m?: Vec; v?: Vec }
export const ETAS = [0.1, 0.5, 1, 5, 10];
/** One run. `rate` is the number that multiplies the gradient (or its average) for each parameter. */
export function run(name: string, S: { f: (p: Vec) => number; g: (p: Vec, t: number) => Vec }, p0: Vec, h: Hyper, n: number): Step[] {
  const { beta = 0.9, b1 = 0.9, b2 = 0.999, eps = 1e-8, wd = 0 } = h, z = p0.map(() => 0); let p = p0, m = z, v = z, u = z;
  const out: Step[] = [{ p, L: S.f(p), rate: z.map(() => h.eta) }];
  for (let t = 1; t <= n; t++) {
    const eta = h.lr ? h.lr(t - 1) : h.eta, look = name === 'nag' ? p.map((x, i) => x - eta * beta * m[i]) : p; let g = S.g(look, t), rate = z.map(() => eta), d: Vec;
    if (name === 'adaml2') g = g.map((x, i) => x + wd * p[i]);
    if (name === 'gd') d = g.map((x) => eta * x);
    else if (name === 'line') { const best = ETAS.map((e) => [S.f(p.map((x, i) => x - e * g[i])), e]).sort((a, b) => a[0] - b[0])[0][1]; rate = z.map(() => best); d = g.map((x) => best * x); }
    else if (name === 'momentum' || name === 'nag') { m = m.map((x, i) => beta * x + g[i]); d = m.map((x) => eta * x); }
    else if (name === 'adagrad') { v = v.map((x, i) => x + g[i] ** 2); rate = v.map((x) => eta / (Math.sqrt(x) + eps)); d = g.map((x, i) => rate[i] * x); }
    else if (name === 'rmsprop') { v = v.map((x, i) => beta * x + (1 - beta) * g[i] ** 2); rate = v.map((x) => eta / (Math.sqrt(x) + eps)); d = g.map((x, i) => rate[i] * x); }
    else if (name === 'adadelta') { const e = 1e-6; v = v.map((x, i) => beta * x + (1 - beta) * g[i] ** 2); rate = v.map((x, i) => Math.sqrt(u[i] + e) / Math.sqrt(x + e)); d = g.map((x, i) => rate[i] * x); u = u.map((x, i) => beta * x + (1 - beta) * d[i] ** 2); }
    else {
      m = m.map((x, i) => b1 * x + (1 - b1) * g[i]);
      const mh = m.map((x) => (name === 'adamraw' ? x : x / (1 - b1 ** t)));
      if (name === 'adamax') { v = v.map((x, i) => Math.max(b2 * x, Math.abs(g[i]))); rate = v.map((x) => eta / (x + eps)); }
      else { v = v.map((x, i) => b2 * x + (1 - b2) * g[i] ** 2); rate = v.map((x) => eta / (Math.sqrt(name === 'adamraw' ? x : x / (1 - b2 ** t)) + eps)); }
      d = name === 'nadam' ? rate.map((r, i) => r * (b1 * mh[i] + ((1 - b1) * g[i]) / (1 - b1 ** t))) : rate.map((r, i) => r * mh[i]);
      if (name === 'adamw') d = d.map((x, i) => x + eta * wd * p[i]);
    }
    p = p.map((x, i) => x - d[i]); out.push({ p, L: S.f(p), rate, m, v });
  }
  return out;
}
/** Schedules: learning rate at step t (from 0). */
export const SCHED: Record<string, (e0: number, k: number, T: number) => (t: number) => number> = {
  constant: (e0) => () => e0,
  step: (e0, _, T) => (t) => e0 * 0.5 ** Math.floor(t / T),
  exp: (e0, k) => (t) => e0 * Math.exp(-k * t),
  inv: (e0, k) => (t) => e0 / (1 + k * t),
};
export const triangular = (t: number, mu: number, lo: number, hi: number) => { const c = Math.floor(1 + t / (2 * mu)), x = Math.abs(t / mu - 2 * c + 1); return lo + (hi - lo) * Math.max(0, 1 - x); };
export const cosine = (t: number, T: number, lo: number, hi: number) => lo + ((hi - lo) / 2) * (1 + Math.cos((Math.PI * (t % (T + 1))) / T));
export const warmup = (t: number, W: number, hi: number) => hi * Math.min((t + 1) / W, Math.sqrt(W / (t + 1)));
export const betaT = (t: number, max = 0.999) => Math.min(1 - 2 ** (-1 - Math.log2(Math.floor(t / 250) + 1)), max);

/** Noisy points near y = 1.2 x - 0.5, fitted by a straight line with mean squared error (halved). */
export const LINE: Pt[] = (() => { const r = rng(7); return range(24).map(() => { const x = r.u() * 4 - 2; return { x, y: 1.2 * x - 0.5 + 0.8 * r.n() }; }); })();
export const mse = (p: Vec, D = LINE) => sum(D.map((d) => (p[0] * d.x + p[1] - d.y) ** 2)) / (2 * D.length);
export const mseGrad = (p: Vec, D = LINE): Vec => [sum(D.map((d) => (p[0] * d.x + p[1] - d.y) * d.x)) / D.length, sum(D.map((d) => p[0] * d.x + p[1] - d.y)) / D.length];
/** Least-squares answer, for comparison. */
export function lsq(D: Pt[]): Vec { const n = D.length, mx = sum(D.map((d) => d.x)) / n, my = sum(D.map((d) => d.y)) / n, w = sum(D.map((d) => (d.x - mx) * (d.y - my))) / (sum(D.map((d) => (d.x - mx) ** 2)) || 1); return [w, my - w * mx]; }
export interface Batch { p: Vec; L: number; seen: number; eta: number }
/** Mini-batch gradient descent, reshuffled every epoch. The last batch of an epoch may be smaller. */
export function batches(D: Pt[], B: number, eta: (t: number) => number, epochs: number, p0: Vec, seed = 3): Batch[] { const r = rng(seed); let p = p0, t = 0, seen = 0; const out = [{ p, L: mse(p, D), seen, eta: eta(0) }]; for (let e = 0; e < epochs; e++) { const o = shuffle(D, r.u); for (let i = 0; i < o.length; i += B) { const b = o.slice(i, i + B), g = mseGrad(p, b), h = eta(t++); p = p.map((x, k) => x - h * g[k]); seen += b.length; out.push({ p, L: mse(p, D), seen, eta: h }); } } return out; }
/** Points near y = 2x + 1 where a share of the x values is set to 0. */
export function sparse(share: number, n = 100): Pt[] { const r = rng(11); return range(n).map(() => { const x = r.u() * 4 - 2, off = r.u() < share, e = 0.1 * r.n(); return { x: off ? 0 : x, y: 2 * (off ? 0 : x) + 1 + e }; }); }
/** Running average with and without bias correction. */
export function ema(x: Vec, b: number) { let m = 0; return x.map((v, i) => { m = b * m + (1 - b) * v; return { raw: m, fixed: m / (1 - b ** (i + 1)) }; }); }
/** A saddle at (0, 0) with minima at b = -1 and b = 1. */
export const SADDLE: Surface = { f: ([w, b]) => 0.5 * w * w - 0.5 * b * b + 0.25 * b ** 4 + 0.25, g: ([w, b]) => [w, b ** 3 - b] };
