/** Autoencoders small enough to train in the page (chapter 8). No drawing code. */
import { dot, range, sum, type Mat, type Vec } from './math';
import { rng } from './rand';
import { sig } from './neuron';
export interface LinStep { e: Vec; d: Vec; L: number }
/** Linear autoencoder, 2 inputs and 1 hidden unit: h = e.x, x^ = d h. Full-batch gradient descent on the mean squared error. */
export function linearAE(X: Mat, eta: number, n: number, e: Vec = [0.1, -0.35], d: Vec = [0.3, 0.1]): LinStep[] {
  const L = (e: Vec, d: Vec) => sum(X.map((x) => { const h = dot(e, x); return (d[0] * h - x[0]) ** 2 + (d[1] * h - x[1]) ** 2; })) / X.length, out = [{ e, d, L: L(e, d) }];
  for (let t = 0; t < n; t++) { const ge = [0, 0], gd = [0, 0]; for (const x of X) { const h = dot(e, x), r = [d[0] * h - x[0], d[1] * h - x[1]], b = 2 * dot(r, d); for (const j of [0, 1]) { gd[j] += (2 * r[j] * h) / X.length; ge[j] += (b * x[j]) / X.length; } } e = e.map((v, j) => v - eta * ge[j]); d = d.map((v, j) => v - eta * gd[j]); out.push({ e, d, L: L(e, d) }); }
  return out;
}
/** 4x4 pictures made of one or two full rows or columns. */
export const BARS: Mat = (() => { const line = (k: number) => range(16).map((i) => +(k < 4 ? Math.floor(i / 4) === k : i % 4 === k - 4)), o: Mat = []; for (let a = 0; a < 8; a++) { o.push(line(a)); for (let b = a + 1; b < 8; b++) o.push(line(a).map((v, i) => v | line(b)[i])); } return o; })();
export type Pen = 'none' | 'l2' | 'denoise' | 'sparse' | 'contract';
export interface AE { W: Mat; b: Vec; V: Mat; c: Vec }
export const RHO = 0.1, STRENGTH: Record<Pen, number> = { none: 0, l2: 0.003, denoise: 0.25, sparse: 0.5, contract: 0.3 };
export const encode = (m: AE, x: Vec) => m.W.map((w, l) => sig(dot(w, x) + m.b[l]));
export const decode = (m: AE, h: Vec) => m.V.map((v, j) => sig(dot(v, h) + m.c[j]));
export const kl = (r: number, q: number) => r * Math.log(r / q) + (1 - r) * Math.log((1 - r) / (1 - q));
const ce = (x: Vec, y: Vec) => -sum(x.map((v, j) => v * Math.log(y[j] + 1e-12) + (1 - v) * Math.log(1 - y[j] + 1e-12)));
/** Loss and gradients. `In` is what the encoder sees, `X` what it must rebuild (they differ when denoising). */
export function aeLoss(m: AE, X: Mat, In: Mat, pen: Pen, s = STRENGTH[pen]) {
  const M = X.length, k = m.W.length, n = X[0].length, H = In.map((x) => encode(m, x)), Y = H.map((h) => decode(m, h)), g: AE = { W: m.W.map((r) => r.map(() => 0)), b: m.b.map(() => 0), V: m.V.map((r) => r.map(() => 0)), c: m.c.map(() => 0) };
  const rec = sum(X.map((x, i) => ce(x, Y[i]))) / M, rho = range(k).map((l) => sum(H.map((h) => h[l])) / M), w2 = m.W.map((w) => dot(w, w)); let omega = 0;
  if (pen === 'sparse') omega = s * sum(rho.map((q) => kl(RHO, q)));
  if (pen === 'l2') omega = s * (sum(w2) + sum(m.V.map((v) => dot(v, v))));
  if (pen === 'contract') omega = (s * sum(H.map((h) => sum(h.map((v, l) => (v * (1 - v)) ** 2 * w2[l]))))) / M;
  for (let i = 0; i < M; i++) { const h = H[i], dy = Y[i].map((v, j) => (v - X[i][j]) / M); for (let j = 0; j < n; j++) { g.c[j] += dy[j]; for (let l = 0; l < k; l++) g.V[j][l] += dy[j] * h[l]; }
    for (let l = 0; l < k; l++) { const u = h[l] * (1 - h[l]); let q = 0; for (let j = 0; j < n; j++) q += m.V[j][l] * dy[j]; if (pen === 'sparse') q += (s / M) * (-RHO / rho[l] + (1 - RHO) / (1 - rho[l])); let da = q * u; if (pen === 'contract') da += (s / M) * 2 * u * u * (1 - 2 * h[l]) * w2[l]; g.b[l] += da; for (let j = 0; j < n; j++) g.W[l][j] += da * In[i][j] + (pen === 'contract' ? (s / M) * 2 * u * u * m.W[l][j] : 0); } }
  if (pen === 'l2') { m.W.forEach((r, l) => r.forEach((v, j) => (g.W[l][j] += 2 * s * v))); m.V.forEach((r, j) => r.forEach((v, l) => (g.V[j][l] += 2 * s * v))); }
  return { rec, omega, rho, g };
}
export const initAE = (n: number, k: number, seed: number): AE => { const r = rng(seed), q = (a: number, b: number) => range(a).map(() => range(b).map(() => 0.4 * r.n())); return { W: q(k, n), b: Array(k).fill(0), V: q(n, k), c: Array(n).fill(0) }; };
/** Adam on the full set of pictures. Returns a snapshot every `every` steps. */
export function trainAE(pen: Pen, k = 20, steps = 400, every = 20, seed = 1) {
  let m = initAE(16, k, seed); const flat = (a: AE) => [...a.W.flat(), ...a.b, ...a.V.flat(), ...a.c], back = (f: Vec): AE => { let p = 0; const t = (n: number) => f.slice(p, (p += n)); return { W: range(k).map(() => t(16)), b: t(k), V: range(16).map(() => t(k)), c: t(16) }; }, r = rng(seed + 50);
  let p = flat(m), a = p.map(() => 0), v = a; const out = [m];
  for (let t = 1; t <= steps; t++) { const In = pen === 'denoise' ? BARS.map((x) => x.map((q) => (r.u() < STRENGTH.denoise ? 0 : q))) : BARS, g = flat(aeLoss(m, BARS, In, pen).g); a = a.map((q, i) => 0.9 * q + 0.1 * g[i]); v = v.map((q, i) => 0.999 * q + 0.001 * g[i] ** 2); p = p.map((q, i) => q - (0.03 * (a[i] / (1 - 0.9 ** t))) / (Math.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)); m = back(p); if (t % every === 0) out.push(m); }
  return out;
}
/** Numbers for comparing autoencoders: error per picture on clean and on damaged input, activity, and sensitivity. */
export function judge(m: AE) { const r = rng(99), Bad = BARS.map((x) => x.map((q) => (r.u() < 0.25 ? 0 : q))), sq = (x: Vec, y: Vec) => sum(x.map((v, j) => (v - y[j]) ** 2)), H = BARS.map((x) => encode(m, x)), av = (a: Vec) => sum(a) / a.length; return { clean: av(BARS.map((x, i) => sq(x, decode(m, H[i])))), damaged: av(BARS.map((x, i) => sq(x, decode(m, encode(m, Bad[i]))))), active: av(H.map(av)), jac: av(H.map((h) => sum(h.map((v, l) => (v * (1 - v)) ** 2 * dot(m.W[l], m.W[l]))))) }; }
