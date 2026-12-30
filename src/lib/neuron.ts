/** Threshold neurons, the perceptron and one sigmoid neuron (chapters 2 and 3). No drawing code. */
import { dot, range, sum, type Vec } from './math';
export const bits = (n: number): Vec[] => range(2 ** n).map((i) => range(n).map((k) => (i >> (n - 1 - k)) & 1));
/** McCulloch–Pitts unit: any active inhibitory input forces 0, otherwise fire when the sum reaches theta. */
export const mp = (x: Vec, inhibit: boolean[], theta: number) => (x.some((v, i) => v && inhibit[i]) ? 0 : +(sum(x) >= theta));
/** w includes the bias weight first; x does not include the leading 1. */
export const fires = (w: Vec, x: Vec) => +(dot(w, [1, ...x]) >= 0);
export const errors = (w: Vec, X: Vec[], y: Vec) => sum(X.map((x, i) => +(fires(w, x) !== y[i])));
export interface PStep { x: Vec; y: number; before: Vec; after: Vec; z: number; fixed: boolean }
/** Perceptron learning, visiting the points in order until a full clean pass or `max` checks. */
export function perceptron(X: Vec[], y: Vec, w0: Vec, max = 60): { log: PStep[]; done: boolean } {
  let w = w0, clean = 0; const log: PStep[] = [];
  for (let t = 0; t < max && clean < X.length; t++) { const i = t % X.length, x = [1, ...X[i]], z = dot(w, x), bad = y[i] ? z < 0 : z >= 0, after = bad ? w.map((v, k) => v + (y[i] ? 1 : -1) * x[k]) : w; log.push({ x: X[i], y: y[i], before: w, after, z, fixed: bad }); clean = bad ? 0 : clean + 1; w = after; }
  return { log, done: clean >= X.length };
}
/** One hidden perceptron per input pattern (inputs are -1/+1, bias -n), then one output perceptron. */
export function tableNet(table: Vec, x: Vec) { const n = x.length, W = bits(n).map((b) => b.map((v) => (v ? 1 : -1))), z = W.map((w) => dot(w, x)), h = z.map((v) => +(v >= n)), w2 = table.map((v) => (v ? 1 : -1)), out = dot(w2, h); return { W, z, h, w2, out, y: +(out >= 0) }; }
/** How many of the 2^(2^n) tables one threshold unit can represent. Exact for n <= 3 by searching small integer weights. */
export function countSeparable(n: number) { const X = bits(n), lim = n + 1, seen = new Set<string>(), go = (w: Vec) => { if (w.length === n) { for (let b = -lim * n - 1; b <= lim * n + 1; b++) seen.add(X.map((x) => +(dot(w, x) + b - 0.5 >= 0)).join('')); return; } for (let v = -lim; v <= lim; v++) go([...w, v]); }; go([]); return seen.size; }

export const sig = (z: number) => 1 / (1 + Math.exp(-z));
export interface Pt { x: number; y: number }
export const TOY: Pt[] = [{ x: 0.5, y: 0.2 }, { x: 2.5, y: 0.9 }];
export const sse = (w: number, b: number, P: Pt[] = TOY) => 0.5 * sum(P.map((p) => (sig(w * p.x + b) - p.y) ** 2));
export function sseGrad(w: number, b: number, P: Pt[] = TOY): [number, number] { let gw = 0, gb = 0; for (const p of P) { const f = sig(w * p.x + b), d = (f - p.y) * f * (1 - f); gw += d * p.x; gb += d; } return [gw, gb]; }
export function descend(w: number, b: number, eta: number, n: number, P: Pt[] = TOY) { const out = [{ w, b, L: sse(w, b, P), g: sseGrad(w, b, P) }]; for (let i = 0; i < n; i++) { const c = out[i], W = c.w - eta * c.g[0], B = c.b - eta * c.g[1]; out.push({ w: W, b: B, L: sse(W, B, P), g: sseGrad(W, B, P) }); } return out; }
export const fact = (n: number): number => (n < 2 ? 1 : n * fact(n - 1));
/** Functions with all their derivatives, for the Taylor animation. */
export const FN: Record<string, { f: (x: number) => number; d: (x: number, k: number) => number }> = {
  sin: { f: Math.sin, d: (x, k) => Math.sin(x + (k * Math.PI) / 2) },
  exp: { f: Math.exp, d: (x) => Math.exp(x) },
  poly: { f: (x) => 0.25 * x ** 4 - x ** 2 + 0.3 * x + 1, d: (x, k) => [0.25 * x ** 4 - x ** 2 + 0.3 * x + 1, x ** 3 - 2 * x + 0.3, 3 * x * x - 2, 6 * x, 6][k] ?? 0 },
};
export const taylor = (name: string, x0: number, order: number, x: number) => sum(range(order + 1).map((k) => (FN[name].d(x0, k) / fact(k)) * (x - x0) ** k));
/** A tower of height 1 on [l, r]: the difference of two steep sigmoids. */
export const tower = (x: number, l: number, r: number, w: number) => sig(w * (x - l)) - sig(w * (x - r));
export const towers = (f: (x: number) => number, n: number, w: number, a = 0, b = 1) => { const d = (b - a) / n, H = range(n).map((i) => f(a + (i + 0.5) * d)); return (x: number) => sum(H.map((h, i) => h * tower(x, a + i * d, a + (i + 1) * d, w))); };
