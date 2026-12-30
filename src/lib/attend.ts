/** Decoding, attention and transformers (chapters 17 and 18). No drawing code. */
import { dot, matvec, range, softmax, sum, transpose, type Mat, type Vec } from './math';
import { rng } from './rand';
/** A toy decoder: made-up probabilities of the next word, given the last one. */
export const NEXT: Record<string, Record<string, number>> = { '<go>': { I: 0.55, "I'm": 0.45 }, I: { am: 0.5, go: 0.3, will: 0.2 }, "I'm": { going: 0.9, at: 0.1 }, am: { going: 0.6, at: 0.4 }, go: { home: 1 }, will: { go: 1 }, going: { home: 0.9, to: 0.1 }, to: { school: 1 }, at: { home: 1 }, home: { stop: 1 }, school: { stop: 1 } };
export interface Hyp { w: string[]; lp: number; done: boolean }
const nextOf = (h: Hyp) => NEXT[h.w.length ? h.w.at(-1)! : '<go>'];
export const score = (h: Hyp, a = 0) => h.lp / h.w.length ** a;
/** Beam search. rounds[i] lists everything that was looked at in round i, best first, and how many were kept. */
export function beam(k: number, a = 0, max = 7) { let B: Hyp[] = [{ w: [], lp: 0, done: false }]; const rounds: { all: Hyp[]; keep: Hyp[] }[] = []; while (B.some((h) => !h.done) && rounds.length < max) { const all = B.flatMap((h) => (h.done ? [h] : Object.entries(nextOf(h)).map(([w, p]) => ({ w: [...h.w, w], lp: h.lp + Math.log(p), done: w === 'stop' })))).sort((x, y) => score(y, a) - score(x, a)); B = all.slice(0, k); rounds.push({ all, keep: B }); } return { best: B[0], rounds }; }
/** Every complete sentence with its probability. */
export const allSentences = (h: Hyp = { w: [], lp: 0, done: false }): Hyp[] => (h.done ? [h] : Object.entries(nextOf(h)).flatMap(([w, p]) => allSentences({ w: [...h.w, w], lp: h.lp + Math.log(p), done: w === 'stop' })));
/** BLEU for one reference. */
export function bleu(c: string[], r: string[], n = 4) { const grams = (s: string[], k: number) => range(Math.max(0, s.length - k + 1)).map((i) => s.slice(i, i + k).join(' ')), p = range(n).map((i) => { const C = grams(c, i + 1), R = grams(r, i + 1), left = new Map<string, number>(); R.forEach((g) => left.set(g, (left.get(g) ?? 0) + 1)); let hit = 0; C.forEach((g) => { const l = left.get(g) ?? 0; if (l > 0) { hit++; left.set(g, l - 1); } }); return C.length ? hit / C.length : 0; }), bp = c.length >= r.length ? 1 : Math.exp(1 - r.length / c.length); return { p, bp, bleu: p.some((v) => v === 0) ? 0 : bp * Math.exp(sum(p.map(Math.log)) / n) }; }
/* A small model that learns to translate three-word sentences. Word order of the source: subject, object, verb. Only the right words are given, never the alignment. */
export const SRC = ['main', 'tum', 'hum', 'ghar', 'school', 'bazaar', 'dekhta', 'chahta', 'jaanta'], TGT = ['I', 'you', 'we', 'house', 'school', 'market', 'see', 'want', 'know'];
export interface Att { E: Mat; P: Mat; D: Mat; U: Mat; W: Mat; v: Vec; O: Mat }
export const PAIRS = range(27).map((i) => { const x = [Math.floor(i / 9), 3 + (Math.floor(i / 3) % 3), 6 + (i % 3)]; return { x, y: [x[0], x[2], x[1]] }; });
export const initAtt = (d = 8, seed = 5): Att => { const r = rng(seed), M = (a: number, b: number, s = 0.4) => range(a).map(() => range(b).map(() => s * r.n())); return { E: M(9, d), P: M(3, d), D: M(3, d), U: M(d, d), W: M(d, d), v: M(1, d)[0], O: M(9, d) }; };
export function attStep(m: Att, x: number[], t: number) { const h = x.map((w, j) => m.E[w].map((v, k) => v + m.P[j][k])), us = matvec(m.U, m.D[t]), T = h.map((q) => matvec(m.W, q).map((v, k) => Math.tanh(v + us[k]))), e = T.map((q) => dot(m.v, q)), a = softmax(e), c = m.D[t].map((_, k) => sum(a.map((v, j) => v * h[j][k]))), p = softmax(matvec(m.O, c)); return { h, T, e, a, c, p }; }
const walk = (a: any, b: any, f: (x: number, y: number) => number): any => (Array.isArray(a) ? a.map((v, i) => walk(v, b[i], f)) : typeof a === 'number' ? f(a, b) : Object.fromEntries(Object.keys(a).map((k) => [k, walk(a[k], b[k], f)])));
export function attLoss(m: Att, data = PAIRS) {
  const G: Att = walk(m, m, () => 0); let J = 0; const n = data.length * 3, d = m.v.length;
  for (const { x, y } of data) for (let t = 0; t < 3; t++) { const f = attStep(m, x, t); J -= Math.log(f.p[y[t]]) / n; const dz = f.p.map((v, i) => (v - +(i === y[t])) / n), dc = Array(d).fill(0); dz.forEach((q, i) => { for (let k = 0; k < d; k++) { G.O[i][k] += q * f.c[k]; dc[k] += q * m.O[i][k]; } }); const da = f.h.map((h) => dot(dc, h)), mean = dot(f.a, da), de = f.a.map((v, j) => v * (da[j] - mean)); f.h.forEach((h, j) => { const g = f.T[j].map((v, k) => (1 - v * v) * m.v[k] * de[j]); for (let k = 0; k < d; k++) { G.v[k] += de[j] * f.T[j][k]; let dh = f.a[j] * dc[k], dD = 0; for (let l = 0; l < d; l++) { dh += m.W[l][k] * g[l]; dD += m.U[l][k] * g[l]; G.W[k][l] += g[k] * h[l]; G.U[k][l] += g[k] * m.D[t][l]; } G.E[x[j]][k] += dh; G.P[j][k] += dh; G.D[t][k] += dD; } }); }
  return { J, G };
}
export function trainAtt(steps: number, eta = 0.05, seed = 5) { let m = initAtt(8, seed), a = walk(m, m, () => 0), b = a; const out = [{ m, J: attLoss(m).J }]; for (let t = 1; t <= steps; t++) { const { G } = attLoss(m); a = walk(a, G, (x, g) => 0.9 * x + 0.1 * g); b = walk(b, G, (x, g) => 0.99 * x + 0.01 * g * g); const s = walk(a, b, (x, y) => (eta * x) / (1 - 0.9 ** t) / (Math.sqrt(y / (1 - 0.99 ** t)) + 1e-8)); m = walk(m, s, (x, y) => x - y); out.push({ m, J: attLoss(m).J }); } return out; }
/** Two levels of attention: over the words of each sentence, then over the sentences. Importance and feeling come from a small word list. */
export function hier(doc: string[][], imp: (w: string) => number, feel: (w: string) => number, k: number) { const S = doc.map((s) => { const a = softmax(s.map((w) => k * imp(w))); return { a, v: sum(a.map((q, i) => q * feel(s[i]))), u: sum(a.map((q, i) => q * imp(s[i]))) }; }), b = softmax(S.map((s) => k * s.u)); const v = sum(b.map((q, i) => q * S[i].v)); return { S, b, v, p: 1 / (1 + Math.exp(-4 * v)) }; }
/* Transformer pieces. Rows are tokens. */
const mm = (A: Mat, B: Mat) => { const T = transpose(B); return A.map((r) => T.map((c) => dot(r, c))); };
export function selfAttention(X: Mat, WQ: Mat, WK: Mat, WV: Mat, o: { scale?: boolean; causal?: boolean; pad?: number } = {}) { const Q = mm(X, WQ), K = mm(X, WK), V = mm(X, WV), S = mm(Q, transpose(K)), dk = WK[0].length, E = S.map((r, i) => r.map((v, j) => ((o.causal && j > i) || (o.pad !== undefined && j >= o.pad) ? -Infinity : v / (o.scale === false ? 1 : Math.sqrt(dk))))), A = E.map((r) => softmax(r)); return { Q, K, V, S, E, A, Z: mm(A, V) }; }
/** Sinusoidal position encoding; feature 2i is a sine, 2i+1 the cosine with the same frequency. */
export const pe = (pos: number, d: number): Vec => range(d).map((k) => { const w = 1 / 10000 ** ((2 * Math.floor(k / 2)) / d); return k % 2 ? Math.cos(pos * w) : Math.sin(pos * w); });
export const dist = (a: Vec, b: Vec) => Math.sqrt(sum(a.map((v, i) => (v - b[i]) ** 2)));
/** Parameters as in the original paper: no biases in attention, biases in the feed-forward part, gain and bias in layer norm, one shared embedding. */
export function paramsT(d: number, ff: number, N: number, V: number) { const mha = 4 * d * d, ffn = 2 * d * ff + ff + d, ln = 2 * d, enc = mha + ffn + 2 * ln, dec = 2 * mha + ffn + 3 * ln; return { mha, ffn, ln, enc, dec, emb: V * d, total: N * (enc + dec) + V * d }; }
export const warm = (step: number, d: number, w: number) => d ** -0.5 * Math.min(step ** -0.5, step * w ** -1.5);
/** Normalise a batch x position x feature block. batch: over sentences and positions, per feature. layer: over the features of one token. */
export function normalise(X: Mat[], kind: 'batch' | 'layer') { const st = (v: Vec) => { const m = sum(v) / v.length; return [m, Math.sqrt(sum(v.map((q) => (q - m) ** 2)) / v.length + 1e-9)]; }; if (kind === 'layer') return X.map((s) => s.map((t) => { const [m, q] = st(t); return t.map((v) => (v - m) / q); })); const P = X[0][0].map((_, k) => st(X.flatMap((s) => s.map((t) => t[k])))); return X.map((s) => s.map((t) => t.map((v, k) => (v - P[k][0]) / P[k][1]))); }
