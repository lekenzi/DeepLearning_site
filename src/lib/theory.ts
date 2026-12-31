/** Maths behind the "Going deeper" animations. No drawing here; see tests/theory.test.ts. */
import { rng } from './rand';
import { dot, matvec, range, softmax, sum, type Mat, type Vec } from './math';
import { cov, eigSym, solve } from './linalg';
export type P2 = [number, number];
export const normal = (x: number, m = 0, s = 1) => Math.exp(-((x - m) ** 2) / (2 * s * s)) / (s * Math.sqrt(2 * Math.PI));

/* 1 Hopfield */
export const LETTERS: Mat = ['0111110000100001000001111', '1000110001111111000110001', '1000101010001000010000100', '1111100100001000010000100', '1000101010001000101010001'].map((s) => [...s].map((c) => (c === '1' ? 1 : -1)));   // C H Y T X
export const hopW = (X: Mat): Mat => { const n = X[0].length; return range(n).map((i) => range(n).map((j) => (i === j ? 0 : sum(X.map((x) => x[i] * x[j])) / n))); };
export const hopE = (W: Mat, s: Vec) => -0.5 * dot(s, matvec(W, s));
/** One frame per unit visited, in random order, until a whole sweep changes nothing. */
export function hopfield(X: Mat, start: number, flip: number, seed: number, sweeps = 3) {
  const W = hopW(X), r = rng(seed), n = X[0].length, order = range(n).map((i) => [r.u(), i]).sort((a, b) => a[0] - b[0]).map((x) => x[1]);
  let s = [...X[start]]; order.slice(0, flip).forEach((i) => (s[i] *= -1));
  const out = [{ s, i: -1, E: hopE(W, s), flipped: false }];
  for (let k = 0; k < sweeps; k++) for (const i of range(n).map((i) => [r.u(), i]).sort((a, b) => a[0] - b[0]).map((x) => x[1])) { const h = dot(W[i], s), v = h > 0 ? 1 : h < 0 ? -1 : s[i], fl = v !== s[i]; if (fl) { s = [...s]; s[i] = v; } out.push({ s, i, E: hopE(W, s), flipped: fl }); }
  return out;
}

/* 2 Cover */
export const cover = (N: number, d: number) => { let c = 1, t = 0; for (let k = 0; k < d; k++) { t += c; c = (c * (N - 1 - k)) / (k + 1); if (c <= 0) break; } return Math.min(1, t * 2 ** (1 - N)); };
/** Is there a line through the plane that separates the labels? Exact: tries every direction at which the order of the points changes. */
export function separable(X: Mat, y: Vec) { const A: Vec = []; for (let i = 0; i < X.length; i++) for (let j = 0; j < i; j++) { const a = Math.atan2(X[i][1] - X[j][1], X[i][0] - X[j][0]) + Math.PI / 2; A.push(a, a + Math.PI); } A.push(0); const B = A.map((a) => ((a % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI)).sort((a, b) => a - b); for (let i = 0; i < B.length; i++) { const a = (B[i] + (B[i + 1] ?? B[0] + 2 * Math.PI)) / 2, c = Math.cos(a), s = Math.sin(a), p = X.map((x) => x[0] * c + x[1] * s), lo = Math.max(-Infinity, ...p.filter((_, k) => y[k] < 0)), hi = Math.min(Infinity, ...p.filter((_, k) => y[k] > 0)); if (lo < hi) return { c, s, b: lo === -Infinity ? hi - 0.3 : hi === Infinity ? lo + 0.3 : (lo + hi) / 2 }; } return null; }
export function coverTry(N: number, seed: number) { const r = rng(seed * 977 + N), X = range(N).map(() => [r.u() * 1.8 - 0.9, r.u() * 1.8 - 0.9]), y = range(N).map(() => (r.u() < 0.5 ? -1 : 1)); return { X, y, line: separable(X, y) }; }

/* 3 and 5: quadratic bowls */
export const gdErr = (lam: Vec, eta: number, T: number) => range(T + 1).map((t) => sum(lam.map((l) => 0.5 * l * (1 - eta * l) ** (2 * t))));
export function heavy(lam: number, eta: number, beta: number, T: number) { let z = 1, u = 0; const o = [1]; for (let t = 0; t < T; t++) { u = beta * u + lam * z; z -= eta * u; o.push(z); } return o; }
export const heavyRate = (lam: number, eta: number, beta: number) => { const p = 1 + beta - eta * lam, D = p * p - 4 * beta; return D < 0 ? Math.sqrt(beta) : Math.max(Math.abs(p + Math.sqrt(D)), Math.abs(p - Math.sqrt(D))) / 2; };
export const bestHeavy = (k: number) => { const r = Math.sqrt(k); return { beta: ((r - 1) / (r + 1)) ** 2, eta: 4 / (1 + 1 / r) ** 2 }; };   // curvatures from 1/k to 1

/* 4 checkpoints: which activations are in memory after each action */
export function checkpoint(L: number, k: number) {
  const size = Math.ceil(L / k), starts = range(k).map((b) => b * size).filter((x) => x < L), keepAll = k >= L; let mem = new Set<number>(), work = 0; const out: { mem: number[]; at: number; dir: 'f' | 'r' | 'b'; work: number }[] = [];
  const push = (at: number, dir: 'f' | 'r' | 'b') => out.push({ mem: [...mem], at, dir, work });
  for (let i = 0; i < L; i++) { work++; if (keepAll || starts.includes(i)) mem.add(i); push(i, 'f'); }
  for (const s of [...starts].reverse()) { const e = Math.min(L, s + size); if (!keepAll) for (let i = s + 1; i < e; i++) { work++; mem.add(i); push(i, 'r'); } for (let i = e - 1; i >= s; i--) { push(i, 'b'); mem = new Set([...mem].filter((x) => x !== i)); } }
  return out;
}

/* 6 Adam and AMSGrad on the periodic example */
export function amsgrad(C: number, b2: number, eta: number, T: number) { return [false, true].map((ams) => { let w = 0, v = 0, top = 0; const o = [{ w, step: 0 }]; for (let t = 1; t <= T; t++) { const g = t % 3 === 1 ? C : -1; v = b2 * v + (1 - b2) * g * g; top = ams ? Math.max(top, v) : v; const step = (-eta / Math.sqrt(t)) * (g / Math.sqrt(top)); w = Math.max(-1, Math.min(1, w + step)); o.push({ w, step }); } return o; }); }

/* 7 noise eigenvalues */
export const mp = (g: number) => ({ lo: (1 - Math.sqrt(g)) ** 2, hi: (1 + Math.sqrt(g)) ** 2, rho: (x: number) => { const a = (1 - Math.sqrt(g)) ** 2, b = (1 + Math.sqrt(g)) ** 2; return x <= a || x >= b ? 0 : Math.sqrt((b - x) * (x - a)) / (2 * Math.PI * g * x); } });
export function noiseEig(n: number, m: number, theta: number, seed: number) { const r = rng(seed), X = range(m).map(() => range(n).map((j) => r.n() * (j ? 1 : Math.sqrt(1 + theta)))), e = eigSym(cov(X)); return { values: e.values, cos2: e.vectors[0][0] ** 2 }; }

/* 8 score of a noisy density around a curve */
export const RINGPTS: P2[] = range(48).map((i) => { const a = (2 * Math.PI * i) / 48; return [Math.cos(a) * (1 + 0.25 * Math.cos(3 * a)), Math.sin(a) * (1 + 0.25 * Math.cos(3 * a))]; });
export const denoise = (D: P2[], x: P2, s: number): P2 => { const w = softmax(D.map((d) => -((x[0] - d[0]) ** 2 + (x[1] - d[1]) ** 2) / (2 * s * s))); return [dot(w, D.map((d) => d[0])), dot(w, D.map((d) => d[1]))]; };
export const logBlur = (D: P2[], x: P2, s: number) => { const e = D.map((d) => -((x[0] - d[0]) ** 2 + (x[1] - d[1]) ** 2) / (2 * s * s)), m = Math.max(...e); return m + Math.log(sum(e.map((v) => Math.exp(v - m)))) - Math.log(2 * Math.PI * s * s * D.length); };

/* 9 double descent, exact expectation for least squares with p of D features; ridge is simulated */
export const doubleD = (p: number, N: number, D: number, s2: number, sig = 1) => { const n = s2 + (sig * (D - p)) / D; return p < N - 1 ? n * (1 + p / (N - p - 1)) : p > N + 1 ? n * (1 + N / (p - N - 1)) + ((sig * p) / D) * (1 - N / p) : Infinity; };

/** Shortest weights that fit ten noisy points with p waves. Slow waves are cheaper than fast ones. */
export const TEN: P2[] = (() => { const r = rng(5); return range(10).map((i) => { const x = -0.92 + (1.84 * i) / 9 + 0.05 * r.n(); return [x, Math.sin(2.6 * x) + 0.22 * r.n()] as P2; }); })();
const wave = (k: number, x: number) => { const m = Math.ceil(k / 2); return k === 0 ? 1 : (k % 2 ? Math.sin(m * 1.5 * x) : Math.cos(m * 1.5 * x)) / m; };
export function waveFit(p: number) { const X = TEN.map((q) => range(p).map((k) => wave(k, q[0]))), y = TEN.map((q) => q[1]), n = TEN.length; const w = p <= n ? solve(range(p).map((i) => range(p).map((j) => sum(X.map((r) => r[i] * r[j])) + (i === j ? 1e-9 : 0))), range(p).map((i) => sum(X.map((r, k) => r[i] * y[k])))) : (() => { const a = solve(X.map((r, i) => X.map((q, j) => dot(r, q) + (i === j ? 1e-9 : 0))), y); return range(p).map((k) => sum(X.map((r, i) => a[i] * r[k]))); })(); return { f: (x: number) => sum(w.map((v, k) => v * wave(k, x))), norm: Math.sqrt(dot(w, w)) }; }

/* 10 mean field for tanh. Averages over a normal by the midpoint rule */
const Z = range(161).map((i) => -6 + (i * 12) / 160), WZ = (() => { const w = Z.map((z) => normal(z)), s = sum(w); return w.map((x) => x / s); })();
export const meanZ = (fn: (z: number) => number) => { let o = 0; for (let i = 0; i < Z.length; i++) o += WZ[i] * fn(Z[i]); return o; };
export const qMap = (q: number, w2: number, b2: number) => w2 * meanZ((z) => Math.tanh(Math.sqrt(q) * z) ** 2) + b2;
export const qStar = (w2: number, b2: number) => { let q = 1; for (let i = 0; i < 300; i++) q = qMap(q, w2, b2); return q; };
export const chi = (w2: number, b2: number, q = qStar(w2, b2)) => w2 * meanZ((z) => (1 - Math.tanh(Math.sqrt(q) * z) ** 2) ** 2);
export const cMap = (c: number, q: number, w2: number, b2: number) => { const s = Math.sqrt(q), r = Math.sqrt(Math.max(0, 1 - c * c)); let o = 0; for (let i = 0; i < Z.length; i += 2) { const a = Math.tanh(s * Z[i]); let u = 0, n = 0; for (let j = 0; j < Z.length; j += 2) { u += WZ[j] * Math.tanh(s * (c * Z[i] + r * Z[j])); n += WZ[j]; } o += (2 * WZ[i] * a * u) / (2 * n) * 2; } return (w2 * o * 1 + b2) / q; };

/* 11 pull of real pairs, push of random ones */
export function sgns(A: number, B: number, x0: number, eta: number, T: number) { const s = (x: number) => 1 / (1 + Math.exp(-x)); let x = x0; const o = [x0]; for (let t = 0; t < T; t++) { x += (eta * (A * s(-x) - B * s(x))) / (A + B); o.push(x); } return o; }

/* 12 paths through a stack of filters */
export function field(k: number, n: number) { let f = [1]; for (let l = 0; l < n; l++) { const o = Array(f.length + k - 1).fill(0); f.forEach((v, i) => { for (let j = 0; j < k; j++) o[i + j] += v / k; }); f = o; } return f; }

/* 13 */
export const focal = (p: number, g: number) => -((1 - p) ** g) * Math.log(p);

/* 14 a small score on two inputs, saturating in both */
export const igF = (x: P2) => 1.2 * Math.tanh(1.4 * x[0]) + 0.5 * x[1] + 0.5 * Math.tanh(x[0] * x[1]);
export const igG = (x: P2): P2 => { const a = 1 - Math.tanh(1.4 * x[0]) ** 2, b = 1 - Math.tanh(x[0] * x[1]) ** 2; return [1.68 * a + 0.5 * b * x[1], 0.5 + 0.5 * b * x[0]]; };
export const integrated = (x: P2, base: P2, upto = 1, n = 400): P2 => { let a = 0, b = 0; for (let i = 0; i < n; i++) { const s = ((i + 0.5) / n) * upto, g = igG([base[0] + s * (x[0] - base[0]), base[1] + s * (x[1] - base[1])]); a += g[0]; b += g[1]; } return [((x[0] - base[0]) * a * upto) / n, ((x[1] - base[1]) * b * upto) / n]; };

/* 15 two copies of a random tanh network, started almost at the same place */
export function twins(g: number, d: number, T: number, seed: number, eps = 1e-4) { const r = rng(seed), W = range(d).map(() => range(d).map(() => (g * r.n()) / Math.sqrt(d))), st = (s: Vec) => matvec(W, s).map(Math.tanh); let a = range(d).map(() => r.n() * 0.5); for (let i = 0; i < 40; i++) a = st(a); if (Math.max(...a.map(Math.abs)) < 0.05) a = range(d).map(() => r.n() * 0.5); const v = range(d).map(() => r.n()), nv = Math.sqrt(dot(v, v)); let b = a.map((x, i) => x + (eps * v[i]) / nv); const o = [{ a, b, dist: eps }]; for (let t = 0; t < T; t++) { a = st(a); b = st(b); o.push({ a, b, dist: Math.sqrt(sum(a.map((x, i) => (x - b[i]) ** 2))) }); } return o; }

/* 16 clocks: share kept after k steps */
export const kept = (k: number, tau: number) => Math.exp(-k / tau);
export const manyClocks = (k: number, T: number, n = 400) => sum(range(n).map((i) => kept(k, T ** ((i + 0.5) / n)))) / n;

/* 17 kernel regression */
export const REG: P2[] = (() => { const r = rng(6); return range(14).map((i) => { const x = -3 + (6 * (i + 0.5)) / 14 + 0.12 * r.n(); return [x, Math.sin(1.4 * x) + 0.3 * x + 0.18 * r.n()] as P2; }); })();
export const kernelW = (q: number, tau: number) => softmax(REG.map((p) => -((q - p[0]) ** 2) / (2 * tau)));

/* 18 attention only, with or without a shortcut */
export function collapse(T: number, L: number, beta: number, skip: number, seed: number) { const r = rng(seed); let X: P2[] = range(T).map((i) => { const a = (2 * Math.PI * (i + 0.6 * r.u())) / T, q = 0.75 + 0.25 * r.u(); return [q * Math.cos(a), q * Math.sin(a)]; }); const o = [X]; for (let l = 0; l < L; l++) { const A = X.map((x) => softmax(X.map((y) => beta * (x[0] * y[0] + x[1] * y[1])))); X = X.map((x, i) => { const m: P2 = [dot(A[i], X.map((y) => y[0])), dot(A[i], X.map((y) => y[1]))]; return [skip * x[0] + (1 - skip) * m[0], skip * x[1] + (1 - skip) * m[1]] as P2; }); o.push(X); } return o; }
export const osc = (X: P2[]) => Math.max(...[0, 1].map((k) => Math.max(...X.map((x) => x[k as 0 | 1])) - Math.min(...X.map((x) => x[k as 0 | 1]))));
export const rot = (v: P2, a: number): P2 => [v[0] * Math.cos(a) - v[1] * Math.sin(a), v[0] * Math.sin(a) + v[1] * Math.cos(a)];

/* 19 kidney stones: seeing and doing. a = share of the small stones that get surgery, b = of the large ones */
export const STONES = { small: { n: 357, A: 81 / 87, B: 234 / 270, share: 87 / 357 }, large: { n: 343, A: 192 / 263, B: 55 / 80, share: 263 / 343 } };
export const seeDo = (a: number, b: number) => { const { small: s, large: l } = STONES, see = (x: number, y: number, ps: number, pl: number) => (s.n * x * ps + l.n * y * pl) / (s.n * x + l.n * y); return { seeA: see(a, b, s.A, l.A), seeB: see(1 - a, 1 - b, s.B, l.B), doA: (s.n * s.A + l.n * l.A) / 700, doB: (s.n * s.B + l.n * l.B) / 700 }; };

/* 20 Ising by Gibbs sampling, one sweep per frame */
export function ising(J: number, n: number, sweeps: number, seed: number) { const r = rng(seed), g = new Int8Array(n * n).map(() => (r.u() < 0.5 ? -1 : 1)), o = [Array.from(g)]; for (let k = 0; k < sweeps; k++) { for (let q = 0; q < n * n; q++) { const i = r.int(n), j = r.int(n), h = g[((i + 1) % n) * n + j] + g[((i + n - 1) % n) * n + j] + g[i * n + ((j + 1) % n)] + g[i * n + ((j + n - 1) % n)]; g[i * n + j] = r.u() < 1 / (1 + Math.exp(-2 * J * h)) ? 1 : -1; } o.push(Array.from(g)); } return o; }
export const JC = Math.log(1 + Math.SQRT2) / 2;

/* 21 EM for two bells of width 1: the likelihood along mu1 = -mu2 = m, and its lower bounds */
export const TWO: Vec = (() => { const r = rng(9); return range(60).map((i) => (i % 2 ? 1.6 : -1.6) + 0.8 * r.n()); })();
export const llik = (m: number, X = TWO) => sum(X.map((x) => Math.log(0.5 * normal(x, m) + 0.5 * normal(x, -m)))) / X.length;
export const resp = (m: number, x: number) => 1 / (1 + Math.exp(-2 * m * x));
export const elboEM = (m: number, old: number, X = TWO) => sum(X.map((x) => { const r = resp(old, x), h = (p: number) => (p > 0 ? p * Math.log(p) : 0); return r * Math.log(0.5 * normal(x, m)) + (1 - r) * Math.log(0.5 * normal(x, -m)) - h(r) - h(1 - r); })) / X.length;
export const emStep = (m: number, X = TWO) => sum(X.map((x) => (2 * resp(m, x) - 1) * x)) / X.length;

/* 22 a ring of states with two valleys */
export const ENERGY = (d: number, n = 24) => range(n).map((i) => d * Math.sin((2 * Math.PI * i) / n) ** 2);
export function ringChain(E: Vec, T: number, start = 0) { const n = E.length, Zs = sum(E.map((e) => Math.exp(-e))), pi = E.map((e) => Math.exp(-e) / Zs), P = range(n).map((i) => { const r = Array(n).fill(0); for (const j of [(i + 1) % n, (i + n - 1) % n]) r[j] = 0.25 * Math.min(1, Math.exp(E[i] - E[j])); r[i] = 1 - sum(r); return r; }); let p = range(n).map((i) => +(i === start)); const o = [p]; for (let t = 0; t < T; t++) { p = range(n).map((j) => { const a = (j + n - 1) % n, b = (j + 1) % n; return p[a] * P[a][j] + p[b] * P[b][j] + p[j] * P[j][j]; }); o.push(p); } const S = range(n).map((i) => range(n).map((j) => (Math.sqrt(pi[i]) * P[i][j]) / Math.sqrt(pi[j]))).map((r, i, A) => r.map((v, j) => (v + A[j][i]) / 2)), ev = eigSym(S).values.sort((a, b) => b - a); return { pi, P, dist: o, tv: o.map((q) => 0.5 * sum(q.map((v, i) => Math.abs(v - pi[i])))), gap: 1 - ev[1] }; }

/* 23 two gradient estimators for E[z²] */
export function estimators(mu: number, s: number, n: number, seed: number) { const r = rng(seed); return range(n).map(() => { const e = r.n(), z = mu + s * e; return { rep: 2 * z, score: (z * z * e) / s }; }); }
export const varScore = (mu: number, s: number) => mu ** 4 / s ** 2 + 14 * mu ** 2 + 15 * s ** 2;

/* 24 a two-step autoregressive flow, noise -> banana. u from 0 (noise) to 1 (data) */
export const flowMu = (x: number, c: number) => c * (x * x - 1), flowS = (x: number, a: number) => Math.exp(a * x);
export const flow = (z: P2, c: number, a: number, u = 1): P2 => [z[0], u * flowMu(z[0], c) + flowS(z[0], a * u) * z[1]];
export const flowLogp = (x: P2, c: number, a: number) => { const s = flowS(x[0], a), z = (x[1] - flowMu(x[0], c)) / s; return -0.5 * (x[0] ** 2 + z * z) - Math.log(2 * Math.PI) - Math.log(s); };

/* 25 fits to a two-peaked density, and the circle game */
export const peaks = (x: number, d: number) => 0.5 * normal(x, -d, 0.6) + 0.5 * normal(x, d, 0.6);
const GX = range(601).map((i) => -9 + (i * 18) / 600), DX = 18 / 600;
export function klFit(d: number, dir: 'fwd' | 'rev', m: number, ls: number) { const s = Math.exp(ls); let o = 0; for (const x of GX) { const p = peaks(x, d) + 1e-300, q = normal(x, m, s) + 1e-300; o += (dir === 'fwd' ? p * Math.log(p / q) : q * Math.log(q / p)) * DX; } return o; }
export function fitPath(d: number, dir: 'fwd' | 'rev', m0: number, T: number) { let m = m0, ls = 0; const o = [{ m, s: 1, kl: klFit(d, dir, m, 0) }], h = 1e-4; for (let t = 0; t < T; t++) { const gm = (klFit(d, dir, m + h, ls) - klFit(d, dir, m - h, ls)) / (2 * h), gs = (klFit(d, dir, m, ls + h) - klFit(d, dir, m, ls - h)) / (2 * h), c = (x: number) => Math.max(-0.4, Math.min(0.4, x)); m -= c(0.25 * gm); ls -= c(0.25 * gs); o.push({ m, s: Math.exp(ls), kl: klFit(d, dir, m, ls) }); } return o; }
export function dirac(eta: number, gamma: number, T: number, alt = false) { let a = 1, b = 0; const o: P2[] = [[a, b]]; for (let t = 0; t < T; t++) { const na = a + eta * b, nb = b - eta * ((alt ? na : a) + gamma * b); a = na; b = nb; o.push([a, b]); } return o; }
