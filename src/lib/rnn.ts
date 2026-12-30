/** Recurrent networks, backpropagation through time, LSTM and GRU (chapters 15 and 16). No drawing code. */
import { dot, matvec, outer, range, softmax, sum, transpose, type Mat, type Vec } from './math';
import { rng } from './rand';
import { sig } from './neuron';
import { svd } from './linalg';
export const CH = ['d', 'e', 'p', 'stop'];
export interface Rnn { U: Mat; W: Mat; V: Mat; b: Vec; c: Vec }
const hot = (i: number, n = 4) => range(n).map((j) => +(i === j));
export const code = (w: string) => { const x = [...w].map((c) => CH.indexOf(c)); return x.length && x.every((i) => i >= 0 && i < 3) ? { x, y: [...x.slice(1), 3] } : null; };
export const initRnn = (d = 5, seed = 4): Rnn => { const r = rng(seed), M = (a: number, b: number, s: number) => range(a).map(() => range(b).map(() => s * r.n())); return { U: M(d, 4, 0.5), W: M(d, d, 0.4), V: M(4, d, 0.5), b: Array(d).fill(0), c: Array(4).fill(0) }; };
/** s[0] is the start state, s[t] the state after input t. */
export function rnnRun(p: Rnn, x: number[], y: number[]) { const s: Vec[] = [p.b.map(() => 0)], q: Vec[] = []; for (const i of x) { const S = matvec(p.W, s.at(-1)!).map((v, j) => Math.tanh(v + p.U[j][i] + p.b[j])); s.push(S); q.push(softmax(matvec(p.V, S).map((v, j) => v + p.c[j]))); } return { s, q, loss: q.map((v, t) => -Math.log(v[y[t]])) }; }
/** The parts of dL_t/dW: one matrix for each earlier step k = 1..t. Index 0 of the result is k = 1. */
export function parts(p: Rnn, x: number[], y: number[], t: number, r = rnnRun(p, x, y)) { let d = matvec(transpose(p.V), r.q[t - 1].map((v, j) => v - +(j === y[t - 1]))); const out: { W: Mat; U: Mat; b: Vec; ds: Vec }[] = []; for (let k = t; k >= 1; k--) { const e = d.map((v, j) => v * (1 - r.s[k][j] ** 2)); out.unshift({ W: outer(e, r.s[k - 1]), U: outer(e, hot(x[k - 1])), b: e, ds: d }); d = matvec(transpose(p.W), e); } return out; }
const add = (A: Mat, B: Mat) => A.map((r, i) => r.map((v, j) => v + B[i][j]));
/** Full gradient of the summed loss. tau limits how many steps back it goes (truncated BPTT). */
export function bptt(p: Rnn, x: number[], y: number[], tau = Infinity) { const r = rnnRun(p, x, y); let G: Rnn = { U: p.U.map((q) => q.map(() => 0)), W: p.W.map((q) => q.map(() => 0)), V: p.V.map((q) => q.map(() => 0)), b: p.b.map(() => 0), c: p.c.map(() => 0) }; for (let t = 1; t <= x.length; t++) { const e = r.q[t - 1].map((v, j) => v - +(j === y[t - 1])); G = { ...G, V: add(G.V, outer(e, r.s[t])), c: G.c.map((v, j) => v + e[j]) }; parts(p, x, y, t, r).forEach((q, i) => { if (t - 1 - i < tau) G = { ...G, W: add(G.W, q.W), U: add(G.U, q.U), b: G.b.map((v, j) => v + q.b[j]) }; }); } return { G, loss: sum(r.loss) }; }
export function trainRnn(w: string, steps: number, eta: number, recur = true, tau = Infinity) { const c = code(w)!; let p = initRnn(); if (!recur) p = { ...p, W: p.W.map((r) => r.map(() => 0)) }; const out = [{ p, J: sum(rnnRun(p, c.x, c.y).loss) }]; const st = (a: Mat, g: Mat) => a.map((r, i) => r.map((v, j) => v - eta * g[i][j])); for (let t = 0; t < steps; t++) { const { G } = bptt(p, c.x, c.y, tau); p = { U: st(p.U, G.U), W: recur ? st(p.W, G.W) : p.W, V: st(p.V, G.V), b: p.b.map((v, i) => v - eta * G.b[i]), c: p.c.map((v, i) => v - eta * G.c[i]) }; out.push({ p, J: sum(rnnRun(p, c.x, c.y).loss) }); } return out; }
export const fro = (M: Mat) => Math.sqrt(sum(M.map((r) => dot(r, r))));
export const spec = (M: Mat) => svd(M).s[0];
const mm = (A: Mat, B: Mat) => { const T = transpose(B); return A.map((r) => T.map((c) => dot(r, c))); };
/** Size of ds_t/ds_k for a random RNN whose W has the largest singular value lam. Also the bound (gamma lam)^(t-k). */
export function gradSize(act: 'tanh' | 'logistic' | 'linear', lam: number, T = 30, d = 8, seed = 3) { const r = rng(seed); let W = range(d).map(() => range(d).map(() => r.n())); const m = spec(W); W = W.map((q) => q.map((v) => (v * lam) / m)); const g = act === 'logistic' ? 0.25 : 1; let s = range(d).map(() => 0.1 * r.n()), J: Mat = range(d).map((i) => range(d).map((j) => +(i === j))); const size = [1], bound = [1]; for (let t = 1; t <= T; t++) { const a = matvec(W, s).map((v) => v + 0.3 * r.n()); s = act === 'tanh' ? a.map(Math.tanh) : act === 'logistic' ? a.map(sig) : a; const e = act === 'tanh' ? s.map((v) => 1 - v * v) : act === 'logistic' ? s.map((v) => v * (1 - v)) : s.map(() => 1); J = mm(W.map((q, i) => q.map((v) => v * e[i])), J); size.push(spec(J)); bound.push((g * lam) ** t); } return { size, bound }; }
/* One LSTM cell with weights set by hand. It reads a review word by word. Input: feeling (-1..1), does the word carry a feeling, is it a turning word. */
export const FEEL: Record<string, number> = { dry: -0.8, boring: -0.9, bad: -0.8, awful: -1, slow: -0.6, weak: -0.6, long: -0.4, good: 0.7, great: 0.9, amazing: 1, pace: 0.4, fun: 0.8, wonderful: 1, brilliant: 1, best: 0.9 };
export const TURN = ['but', 'however', 'yet'];
export const words = (t: string) => t.toLowerCase().match(/[a-z']+/g) ?? [];
export const feat = (w: string) => [FEEL[w] ?? 0, +(w in FEEL), +TURN.includes(w)];
export interface Cell { bf: number; bi: number; bo: number }
export function reviewLstm(W: string[], c: Cell) { let s = 0, h = 0; return W.map((w) => { const [v, m, t] = feat(w), o = sig(c.bo), i = sig(c.bi + 6 * m), f = sig(c.bf - 7 * t), z = Math.tanh(1.5 * v + 0.2 * h), s0 = s; s = f * s0 + i * z; h = o * Math.tanh(s); return { w, x: [v, m, t], o, i, f, z, s0, s, h }; }); }
/** A plain recurrent unit on the same input: every word writes over the state. */
export const reviewRnn = (W: string[], w = 0.8) => { let s = 0; return W.map((q) => (s = Math.tanh(w * s + 1.5 * feat(q)[0]))); };
/* Random LSTM, GRU and RNN: exact size of d state_T / d state_k. */
export interface Gated { W: Mat[]; U: Mat[]; b: Vec[] }
const D = 6, inputs = (T: number, r: ReturnType<typeof rng>) => range(T).map(() => range(D).map(() => r.n()));
export const initGated = (n: number, bias: number[], s = 0.5, seed = 8): Gated => { const r = rng(seed), M = () => range(D).map(() => range(D).map(() => (s * r.n()) / Math.sqrt(D))); return { W: range(n).map(M), U: range(n).map(M), b: bias.map((v) => Array(D).fill(v)) }; };
const lin = (p: Gated, k: number, h: Vec, x: Vec) => p.W[k].map((w, i) => dot(w, h) + dot(p.U[k][i], x) + p.b[k][i]);
/** Gates 0 forget, 1 input, 2 output, 3 candidate. */
export function lstmStep(p: Gated, s: Vec, h: Vec, x: Vec) { const f = lin(p, 0, h, x).map(sig), i = lin(p, 1, h, x).map(sig), o = lin(p, 2, h, x).map(sig), z = lin(p, 3, h, x).map(Math.tanh), S = s.map((v, j) => f[j] * v + i[j] * z[j]); return { f, i, o, z, s: S, h: S.map((v, j) => o[j] * Math.tanh(v)) }; }
/** Gates 0 reset (o in the lecture), 1 update (i), 2 candidate. */
export function gruStep(p: Gated, s: Vec, x: Vec) { const o = lin(p, 0, s, x).map(sig), i = lin(p, 1, s, x).map(sig), z = lin(p, 2, s.map((v, j) => v * o[j]), x).map(Math.tanh); return { o, i, z, s: s.map((v, j) => (1 - i[j]) * v + i[j] * z[j]) }; }
/** Sizes for lags 0..T. path is the product of the forget gates alone (for GRU: of 1 - i). Derivatives by forward differentiation. */
export function flow(kind: 'lstm' | 'gru' | 'rnn', bias: number, T = 30, seed = 8) {
  const r = rng(seed + 1), X = inputs(T + 5, r), I = range(D).map((i) => range(D).map((j) => +(i === j))), size = [1], path = [1];
  if (kind === 'lstm') { const p = initGated(4, [bias, 0, 0, 0], 0.5, seed); let s = Array(D).fill(0), h = Array(D).fill(0), A: Mat = I, B: Mat = I, F = Array(D).fill(1); X.forEach((x, t) => { const q = lstmStep(p, s, h, x); if (t === 4) { A = I; B = I.map((e, i) => e.map((v) => v * q.o[i] * (1 - Math.tanh(q.s[i]) ** 2))); } if (t > 4) { const g = (k: number, d: Vec) => mm(p.W[k], B).map((row, i) => row.map((v) => v * d[i])), dF = g(0, q.f.map((v) => v * (1 - v))), dI = g(1, q.i.map((v) => v * (1 - v))), dO = g(2, q.o.map((v) => v * (1 - v))), dZ = g(3, q.z.map((v) => 1 - v * v)); A = A.map((row, i) => row.map((v, j) => q.f[i] * v + s[i] * dF[i][j] + q.z[i] * dI[i][j] + q.i[i] * dZ[i][j])); B = A.map((row, i) => row.map((v, j) => q.o[i] * (1 - Math.tanh(q.s[i]) ** 2) * v + Math.tanh(q.s[i]) * dO[i][j])); F = F.map((v, i) => v * q.f[i]); size.push(spec(A)); path.push(Math.max(...F)); } s = q.s; h = q.h; }); }
  else if (kind === 'gru') { const p = initGated(3, [0, -bias, 0], 0.5, seed); let s = Array(D).fill(0), A: Mat = I, F = Array(D).fill(1); X.forEach((x, t) => { const q = gruStep(p, s, x); if (t > 4) { const g = (k: number, d: Vec, M: Mat) => mm(p.W[k], M).map((row, i) => row.map((v) => v * d[i])), dO = g(0, q.o.map((v) => v * (1 - v)), A), dI = g(1, q.i.map((v) => v * (1 - v)), A), dr = A.map((row, i) => row.map((v, j) => q.o[i] * v + s[i] * dO[i][j])), dZ = g(2, q.z.map((v) => 1 - v * v), dr); A = A.map((row, i) => row.map((v, j) => (1 - q.i[i]) * v + (q.z[i] - s[i]) * dI[i][j] + q.i[i] * dZ[i][j])); F = F.map((v, i) => v * (1 - q.i[i])); size.push(spec(A)); path.push(Math.max(...F)); } s = q.s; }); }
  else { const p = initGated(1, [0], 0.5, seed); let s = Array(D).fill(0), A: Mat = I; X.forEach((x, t) => { s = lin(p, 0, s, x).map(Math.tanh); if (t > 4) { A = mm(p.W[0], A).map((row, i) => row.map((v) => v * (1 - s[i] ** 2))); size.push(spec(A)); } }); }
  return { size, path };
}
export const paramsRnn = (n: number, d: number) => { const g = d * d + d * n + d; return { rnn: g, gru: 3 * g, lstm: 4 * g }; };
