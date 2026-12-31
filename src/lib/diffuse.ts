/** Diffusion on a small 2-D mixture. The score is known exactly here, so no network is needed. */
import { rng } from './rand.ts';
import { range, sum, type Vec } from './math.ts';
export const CEN: Vec[] = [[-1.4, -0.9], [1.4, -0.9], [0, 1.5]], SD = 0.18;
/** t in 0..1. x_t = a·x0 + s·ε with a² + s² = 1. */
export const sched = (t: number) => { const a = Math.cos((t * Math.PI) / 2 * 0.995); return { a, s: Math.sqrt(1 - a * a) }; };
export const logp = (x: Vec, t: number) => { const { a, s } = sched(t), v = (a * SD) ** 2 + s * s; return Math.log(sum(CEN.map((c) => Math.exp(-((x[0] - a * c[0]) ** 2 + (x[1] - a * c[1]) ** 2) / (2 * v)) / (2 * Math.PI * v) / 3)) + 1e-300); };
/** Gradient of ln p_t(x). */
export function score(x: Vec, t: number): Vec { const { a, s } = sched(t), v = (a * SD) ** 2 + s * s, l = CEN.map((c) => -((x[0] - a * c[0]) ** 2 + (x[1] - a * c[1]) ** 2) / (2 * v)), mx = Math.max(...l), w = l.map((q) => Math.exp(q - mx)), W = sum(w); return [0, 1].map((d) => sum(CEN.map((c, k) => (w[k] / W) * (a * c[d] - x[d]))) / v); }
/** Walk back from pure noise without adding new noise (the DDIM rule). Returns the path, noise first. */
export function denoise(x: Vec, steps = 60): Vec[] { const o = [x]; for (let i = steps; i > 0; i--) { const t = i / steps, { a, s } = sched(t), n = sched((i - 1) / steps), e = score(x, t).map((v) => -s * v), x0 = x.map((v, d) => (v - s * e[d]) / a); x = x0.map((v, d) => n.a * v + n.s * e[d]); o.push(x); } return o; }
export const start = (n: number, seed = 9) => { const r = rng(seed); return range(n).map(() => [r.n(), r.n()]); };
export const data = (n: number, seed = 10) => { const r = rng(seed); return range(n).map((i) => ({ k: i % 3, x: [CEN[i % 3][0] + SD * r.n(), CEN[i % 3][1] + SD * r.n()] })); };
/** Transposed convolution of a square map with a square filter. */
export function upconv(X: number[][], K: number[][], stride = 2) { const n = (X.length - 1) * stride + K.length, O = range(n).map(() => Array(n).fill(0)); X.forEach((r, i) => r.forEach((v, j) => K.forEach((q, a) => q.forEach((w, b) => { O[i * stride + a][j * stride + b] += v * w; })))); return O; }
