import { C, circle, clamp, f, g, lerp, line, memo, plot, rect, text, type State } from './kit';
import { cell, column, comet, film, flat, lin, mid, n2, seg, stage, tex, wires, type P, type Scene } from './motion';
import { FN, SELU, batchNorm, hist, signal, type Act } from '../lib/deep';
import { BARS, aeLoss, initAE, type AE } from '../lib/ae';
import { sig } from '../lib/neuron';
import { rng } from '../lib/rand';
import { dot, range, sum, type Mat, type Vec } from '../lib/math';

/* ---- the parade ---- */
type Item = { id: string; a: number; say: string; alt?: string };
const STEP = { name: 'Step (perceptron)', f: (x: number) => +(x >= 0), d: () => 0 };
const PARADE: Item[] = [
  { id: 'step', a: 0, say: 'The step function of the perceptron: 0 or 1, nothing in between. Its slope is 0 everywhere, so gradient descent has nothing to follow.' },
  { id: 'sigmoid', a: 0, say: 'Sigmoid: smooth, from 0 to 1. The slope is at most 0.25, and at both ends it dies. That is saturation.' },
  { id: 'tanh', a: 0, say: 'Tanh: centred on 0, and its slope reaches 1. But it still saturates at both ends.' },
  { id: 'relu', a: 0, say: 'ReLU: the slope is exactly 1 for every positive input, so gradients pass unchanged. For negative inputs it is 0: a unit stuck there is dead.' },
  { id: 'leaky', a: 0.1, say: 'Leaky ReLU: a small slope on the negative side (0.1 here, so that you can see it). The unit can come back to life.' },
  { id: 'elu', a: 1, say: 'ELU: like ReLU on the right, and a smooth curve down to −1 on the left. Outputs are closer to zero mean.' },
  { id: 'selu', a: 0, say: `SELU: a scaled ELU. The slope on the right is ${SELU.l.toFixed(3)}. The numbers are chosen so that signals keep their size through many layers.` },
  { id: 'gelu', a: 0, say: 'GELU: the input times the chance that a normal random number is smaller. It dips a little below 0. Transformers often use it.' },
  { id: 'swish', a: 1, say: 'Swish, or SiLU: the input times its own sigmoid. It has the same small dip and is smooth everywhere.' },
  { id: 'maxout', a: 0.6, say: 'Maxout keeps the larger of several straight lines. Here there are two, and the network learns their slopes.' },
];
const parade = (s: State, k: number, t: number) => {
  const it = PARADE[k], F = it.id === 'step' ? STEP : FN[it.id], x0 = 44, W = s.nw ? 310 : 330, top = plot(x0, 40, W, 200, [-4, 4], [-1.6, 3.4], { yt: [[-1, '−1'], [0, '0'], [1, '1'], [2, '2'], [3, '3']], xt: [[-4, '−4'], [-2, '−2'], [0, '0'], [2, '2'], [4, '4']] }), bx = s.nw ? 44 : 430, by = s.nw ? 300 : 40, bot = plot(bx, by, W, s.nw ? 130 : 200, [-4, 4], [-0.8, 1.9], { yt: [[-0.5, '−0.5'], [0, '0'], [0.5, '0.5'], [1, '1'], [1.5, '1.5']], xt: [[-4, '−4'], [0, '0'], [4, '4']] });
  const X = (u: number) => (u < 0.55 ? lerp(-4, 4, u / 0.55) : 4 * Math.cos(((u - 0.55) / 0.45) * 2 * Math.PI)), u = lin(t, 0.04, 0.98), x = X(u), y = F.f(x, it.a), d = F.d(x, it.a), show = u < 0.55 ? x : 4, C1 = (fn: (q: number) => number, lim: [number, number]) => range(161).map((i) => -4 + i / 20).filter((q) => q <= show && fn(q) <= lim[1] && fn(q) >= lim[0]).map((q) => [q, fn(q)] as P);
  const prev = k ? PARADE[k - 1] : null, pf = prev ? (prev.id === 'step' ? STEP : FN[prev.id]) : null, fade = 1 - seg(t, 0, 0.12); let o = top.axes + bot.axes + line(top.X(0), 40, top.X(0), 240, C.line);
  if (pf && fade > 0.02) o += g({ opacity: n2(fade * 0.5) }, top.curve(range(81).map((i) => -4 + i / 10).filter((q) => pf.f(q, prev!.a) <= 3.4).map((q) => [q, pf.f(q, prev!.a)] as P), C.mut));
  o += top.curve(C1((q) => F.f(q, it.a), [-1.6, 3.4]), C.q, { 'stroke-width': 3.5 }) + bot.curve(C1((q) => F.d(q, it.a), [-0.8, 1.9]), C.k, { 'stroke-width': 3.5 });
  const cy = clamp(y, -1.6, 3.4), r = 0.9 / Math.hypot(1, d); if (y <= 3.4) o += line(n2(top.X(x - r)), n2(top.Y(y - r * d)), n2(top.X(x + r)), n2(top.Y(y + r * d)), C.k, { 'stroke-width': 3 }) + circle(n2(top.X(x)), n2(top.Y(cy)), 8, C.q, { stroke: C.bg, 'stroke-width': 2 }); o += circle(n2(bot.X(x)), n2(bot.Y(clamp(d, -0.8, 1.9))), 7, C.k, { stroke: C.bg, 'stroke-width': 2 }) + line(n2(top.X(x)), 240, n2(top.X(x)), n2(top.Y(cy)), C.mut, { 'stroke-dasharray': '3 4', opacity: 0.6 });
  o += text(x0, 24, F.name, { sz: 17, b: 1, an: 'start', c: C.q }) + text(bx, by - 16, 'its slope (derivative)', { sz: 15, b: 1, an: 'start', c: C.k }) + text(x0 + 12, 62, `x = ${f(x, 1)}   f = ${f(y)}`, { sz: 14, m: 1, an: 'start' }) + text(bx + W, by - 16, f(d), { sz: 15, m: 1, an: 'end', c: C.k });
  const yy = s.nw ? 484 : 290; o += PARADE.map((q, i) => circle(x0 + 6 + i * 20, yy, i === k ? 7 : 5, i <= k ? C.q : C.soft, { stroke: C.q })).join('');
  return stage(s, s.nw ? 380 : 800, s.nw ? 504 : 310, o, 0, `${F.name}: a dot runs along the function and its slope is drawn beside it`);
};

/* ---- gradients on their way back ---- */
const SIG = memo((a: Act, w: number) => signal(a, w, 10, 80, 50), 9), HOW: [Act, number, string][] = [['sigmoid', 1 / Math.sqrt(80), 'sigmoid'], ['tanh', 1 / Math.sqrt(80), 'tanh'], ['relu', Math.sqrt(2 / 80), 'ReLU'], ['tanh', 0.45, 'tanh, weights too large']];
const back = (s: State, k: number, t: number) => {
  const D = SIG(HOW[k][0], HOW[k][1]), X = (l: number) => 60 + l * 74, y = 90, fw = lin(t, 0.02, 0.42), bw = lin(t, 0.48, 0.92), G = D.grad, g0 = G[9], lg = (v: number) => clamp(1 + Math.log10(Math.max(1e-9, v)) / 5, 0.02, 1.25); let o = '';
  range(11).forEach((l) => { const seen = fw * 10 >= l - 0.15; if (l < 10) o += line(X(l) + 24, y, X(l + 1) - 24, y, C.line, { 'stroke-width': 3 }); const H = hist(D.h[l], -1.5, 1.5, 11), mx = Math.max(...H); o += rect(X(l) - 24, y - 40, 48, 80, C.soft, { stroke: C.mut, rx: 5 }) + (seen ? H.map((h, i) => rect(n2(X(l) - 21 + i * 3.9), n2(y + 36 - (h / mx) * 66), 3.4, n2((h / mx) * 66), C.q)).join('') : '') + text(X(l), y + 58, l ? `layer ${l}` : 'input', { sz: 12, c: C.mut }); });
  if (fw > 0 && fw < 1) o += comet([[X(0), y - 52], [X(10), y - 52]], fw, C.q, 7, 0.1);
  if (bw > 0) { const at = 9 - bw * 9, r = 3 + 11 * lg(mid(G, clamp(at, 0, 9)) / g0); if (bw < 1) o += comet([[X(10), y - 52], [X(1), y - 52]], bw, C.bad, n2(r * 0.7), 0.08); }
  const B = 300; o += text(60, 176, 'size of the gradient in each layer (log scale, last layer = 1)', { sz: 13.5, c: C.mut, an: 'start' }) + [0, -2, -4].map((e) => line(60, n2(B - 100 * lg(10 ** e)), 820, n2(B - 100 * lg(10 ** e)), C.line) + text(52, n2(B - 100 * lg(10 ** e) + 4), e ? `10${e === -2 ? '⁻²' : '⁻⁴'}` : '1', { sz: 12, m: 1, an: 'end', c: C.mut })).join('');
  G.forEach((v, l) => { const on = bw ? seg(bw * 9, 9 - l - 0.6, 9 - l) : 0, h = 100 * lg(v / g0) * on, q = v / g0; o += rect(X(l + 1) - 17, n2(B - h), 34, n2(h), q < 0.02 ? C.bad : C.k, { rx: 2 }) + (on > 0.8 ? text(X(l + 1), B + 18, q < 0.001 ? q.toExponential(0).replace('e-', '·10⁻').replace(/10⁻(\d)/, (_, e) => '10⁻' + '⁰¹²³⁴⁵⁶⁷⁸⁹'[+e]) : f(q, q < 0.095 ? 3 : 1), { sz: 12.5, m: 1 }) : ''); });
  return stage(s, 850, 336, o, bw > 0 ? lerp(X(9), X(1.5), bw) : lerp(X(1), X(9), fw), 'Activations run forward through ten layers and the gradient runs back');
};
const gsay = (i: number) => { const D = SIG(HOW[i][0], HOW[i][1]); return D.grad[0] / D.grad[9]; };

/* ---- batch normalisation ---- */
const BX = (() => { const r = rng(9); return range(28).map(() => 3.1 + 1.15 * r.n()); })();
const bn = (s: State, k: number, t: number) => {
  const B = batchNorm(BX, s.g, s.b), sd = Math.sqrt(B.v), a = k > 1 ? 1 : k === 1 ? seg(t, 0.1, 0.8) : 0, b = k > 2 ? 1 : k === 2 ? seg(t, 0.1, 0.8) : 0, c = k > 3 ? 1 : k === 3 ? seg(t, 0.1, 0.8) : 0, val = BX.map((x) => { const u = x - B.mu * a, v = lerp(u, u / sd, b); return lerp(v, s.g * v + s.b, c); }), W = 640, x0 = s.nw ? 20 : 60, w = s.nw ? 340 : W, X = (v: number) => x0 + ((v + 4) / 10.5) * w, y = 170; let o = line(x0, y, x0 + w, y, C.mut, { 'stroke-width': 2 }) + range(6).map((i) => { const v = -4 + 2 * i; return line(n2(X(v)), y, n2(X(v)), y + 6, C.mut) + text(n2(X(v)), y + 22, String(v).replace('-', '−'), { sz: 13, m: 1, c: C.mut }); }).join('');
  const m = sum(val) / val.length, q = Math.sqrt(sum(val.map((v) => (v - m) ** 2)) / val.length), dens = range(81).map((i): P => { const v = -4 + (10.5 * i) / 80; return [n2(X(v)), n2(y - (62 / Math.max(0.35, q)) * Math.exp(-0.5 * ((v - m) / q) ** 2))]; }); o += `<path d="M${n2(X(-4))} ${y}L${dens.map((p) => p.join(' ')).join('L')}L${n2(X(6.5))} ${y}Z" fill="${C.a}" opacity=".16"/>`;
  val.forEach((v, i) => { const drop = k === 0 ? seg(t, i / 40, i / 40 + 0.25) : 1, col = i % 4; o += circle(n2(X(v)), n2(lerp(20, y - 10 - col * 11, drop)), 5, C.q, { opacity: n2(0.85 * drop) }); }); const md = k === 0 ? seg(t, 0.85, 1) : 1; o += g({ opacity: n2(md) }, line(n2(X(m)), y - 80, n2(X(m)), y + 2, C.k, { 'stroke-width': 3 }) + line(n2(X(m - q)), y - 70, n2(X(m + q)), y - 70, C.k, { 'stroke-width': 4 }));
  o += text(x0, y + 62, `mean ${f(m)}`, { sz: 16, m: 1, an: 'start', c: C.k }) + text(x0 + 130, y + 62, `standard deviation ${f(q)}`, { sz: 16, m: 1, an: 'start', c: C.k }) + text(x0, y + 90, ['x', 'x − μ', '(x − μ) / σ', 'γ · x̂ + β', 'γ · x̂ + β'][k], { sz: 18, b: 1, an: 'start' });
  return stage(s, s.nw ? 380 : 760, 280, o, 0, 'The values of one neuron over a batch are centred, scaled, then scaled and shifted by learned numbers');
};

/* ---- one layer at a time ---- */
const pre = memo(() => {
  const go = (X: Mat, k: number, n: number, seed: number) => { let m = initAE(X[0].length, k, seed); const o = [{ m, L: aeLoss(m, X, X, 'none').rec }], z = (a: AE): AE => ({ W: a.W.map((r) => r.map(() => 0)), b: a.b.map(() => 0), V: a.V.map((r) => r.map(() => 0)), c: a.c.map(() => 0) }), map = (a: AE, b: AE, h: (x: number, y: number) => number): AE => { const M = (p: Mat, q: Mat) => p.map((r, i) => r.map((v, j) => h(v, q[i][j]))), V = (p: Vec, q: Vec) => p.map((v, i) => h(v, q[i])); return { W: M(a.W, b.W), b: V(a.b, b.b), V: M(a.V, b.V), c: V(a.c, b.c) }; }; let u = z(m), v = z(m); for (let t = 1; t <= n; t++) { const G = aeLoss(m, X, X, 'none').g; u = map(u, G, (x, y) => 0.9 * x + 0.1 * y); v = map(v, G, (x, y) => 0.99 * x + 0.01 * y * y); const st = map(u, v, (x, y) => (0.03 * x) / (1 - 0.9 ** t) / (Math.sqrt(y / (1 - 0.99 ** t)) + 1e-8)); m = map(m, st, (x, y) => x - y); if (t % 10 === 0) o.push({ m, L: aeLoss(m, X, X, 'none').rec }); } return o; };
  const A = go(BARS, 9, 300, 3), e = (m: AE, x: Vec) => m.W.map((w, i) => sig(dot(w, x) + m.b[i])), H1 = BARS.map((x) => e(A.at(-1)!.m, x)), B = go(H1, 6, 300, 4); return { A, B, H1, H2: H1.map((x) => e(B.at(-1)!.m, x)) };
});
const PX = 5, XC = [column(110, 180, 16, 19), column(290, 180, 9, 32), column(470, 180, 6, 44), column(640, 180, 2, 90)];
const stack = (s: State, k: number, t: number) => {
  const D = pre(), ex = 5 + Math.floor((t * 5.99) % 6) * 5, id = k === 0 || k === 1 ? ex : PX, x = BARS[id], h1 = D.H1[id], h2 = D.H2[id]; let o = '';
  const S = k === 0 ? D.A : D.B, i = Math.min(S.length - 1, Math.floor(lin(t, 0.12, 0.95) * (S.length - 1))), R = S[i], one = k === 0 ? R.m : D.A.at(-1)!.m, two = k === 1 ? R.m : D.B.at(-1)!.m, p = (t * 5) % 1, enc = (m: AE, v: Vec) => m.W.map((w, j) => sig(dot(w, v) + m.b[j])), dec = (m: AE, v: Vec) => m.V.map((w, j) => sig(dot(w, v) + m.c[j]));
  const out = (inX: Vec, m: AE, from: P[], ghost: P[], c: string) => { const h = enc(m, inX), y = dec(m, h), hl = from; return wires(hl, ghost, m.V, { max: 5, u: lin(p, 0.5, 0.95), op: 0.6, r: 2.4, amp: (j, q) => h[q] * clamp(Math.abs(m.V[j][q]) / 3), keep: (j, q) => Math.abs(m.V[j][q]) > 0.4 }) + ghost.map((q, j) => cell(q, 7.5, y[j], { c, ring: Math.abs(y[j] - inX[j]) > 0.25 ? C.bad : undefined })).join(''); };
  o += tex(range(4).map((r) => x.slice(r * 4, r * 4 + 4)), flat(14, 144, 72), { max: 1, c: C.q }) + XC[0].map((q, j) => cell(q, 7.5, x[j])).join('');
  o += wires(XC[0], XC[1], one.W, { max: 5, u: k === 0 ? lin(p, 0, 0.45) : k > 1 ? lin(t, 0.05, 0.3) : lin(p, 0, 0.25), op: 0.65, r: 2.4, amp: (j, q) => x[q] * clamp(Math.abs(one.W[j][q]) / 3), keep: (j, q) => Math.abs(one.W[j][q]) > 0.4 }); const h1n = enc(one, x); o += XC[1].map((q, j) => cell(q, 10, h1n[j], { c: C.a })).join('');
  if (k === 0) o += out(x, one, XC[1], column(430, 180, 16, 19), C.q) + text(430, 352, 'rebuilt input', { sz: 13, c: C.mut });
  if (k >= 1) { o += wires(XC[1], XC[2], two.W, { max: 5, u: k === 1 ? lin(p, 0.25, 0.5) : lin(t, 0.32, 0.6), op: 0.65, r: 2.4, amp: (j, q) => h1n[q] * clamp(Math.abs(two.W[j][q]) / 3), keep: (j, q) => Math.abs(two.W[j][q]) > 0.4 }) + XC[2].map((q, j) => cell(q, 11, enc(two, h1)[j], { c: C.v })).join(''); }
  if (k === 1) o += out(h1, two, XC[2], column(620, 180, 9, 32), C.a) + text(620, 352, 'rebuilt layer 1', { sz: 13, c: C.mut }) + g({}, rect(250, 24, 74, 310, 'none', { stroke: C.a, 'stroke-dasharray': '5 5', rx: 8 }) + text(286, 18, 'frozen', { sz: 13, c: C.a }));
  if (k === 2) { const W = range(2).map((j) => range(6).map((q) => Math.sin(3 * j + 1.7 * q + 0.6))); o += g({ opacity: n2(seg(t, 0, 0.2)) }, wires(XC[2], XC[3], W, { max: 3, u: lin(t, 0.62, 0.85), r: 2.6 }) + XC[3].map((q) => cell(q, 15, 0.4, { c: C.k })).join('') + text(640, 352, 'new output layer', { sz: 13, c: C.mut })); void h2; }
  if (k < 2) o += text(700, 60, 'error', { sz: 13, c: C.mut }) + text(700, 84, f(R.L), { sz: 19, m: 1, b: 1, c: C.bad }) + text(700, 112, `step ${i * 10}`, { sz: 13, c: C.mut });
  o += ['input', 'layer 1', 'layer 2'].slice(0, k ? 3 : 2).map((q, j) => text([110, 290, 470][j], 352, q, { sz: 13, c: C.mut })).join('');
  return stage(s, 760, 368, o, k === 0 ? 260 : k === 1 ? 440 : lerp(190, 560, t), 'Layers are trained one after another, each one rebuilding the layer below');
};
export default {
  'f10-activations': film({ title: 'All activation functions in motion', src: 'Lecture 9, slides 30, 37, 38 and 43 to 45, and Week-7 BetterActivationFunctions, slides 49 to 71', scenes: PARADE.map((q): Scene => [7.5, q.say]), draw: parade }),
  'f10-gradient': film({ title: 'Does the gradient survive ten layers?', src: 'Lecture 9, slides 31 to 36 and 50 to 60', scenes: [[7, () => `Sigmoid: blue shows the outputs of each layer. On the way back every layer multiplies by a slope of at most 0.25. The first layer gets about ${gsay(0).toExponential(0).replace(/e-(\d)/, (_, e) => ' × 10⁻' + '⁰¹²³⁴⁵⁶⁷⁸⁹'[+e])} of the gradient.`], [7, () => `Tanh with weights of size 1/√n: the signal shrinks slowly, and the first layer still gets ${f(gsay(1), 2)} of the gradient.`], [7, () => `ReLU with weights of size √(2/n): forward and backward signals keep their size. The first layer gets ${f(gsay(2), 2)}.`], [7, () => `Tanh with weights that are too large: most units sit at −1 or 1. In this random network the first layer gets ${gsay(3) > 1.5 || gsay(3) < 0.67 ? `${f(gsay(3), 2)} times the gradient of the last` : 'about the same gradient'}, but nearly every unit is saturated.`]] as Scene[], draw: back }),
  'f10-batchnorm': film({ title: 'Batch normalisation: slide, squeeze, set free', src: 'Lecture 9, slides 62 to 66', controls: [{ k: 'g', type: 'range', label: 'Learned scale γ', min: 0.3, max: 2, step: 0.1, v: 1.4 }, { k: 'b', type: 'range', label: 'Learned shift β', min: -1.5, max: 3, step: 0.1, v: 0.8 }], scenes: [[3, 'One neuron, one mini-batch of 28 examples. Each dot is the value of the neuron for one example. The batch sits far from zero.'], [3, 'Subtract the mean of the batch: the whole group slides to zero.'], [3, 'Divide by the standard deviation: now the spread is 1.'], [3, 'Then the network may choose its own scale γ and shift β. Both are learned, so it can even undo the step before.'], [1.5, 'All steps are smooth, so gradients flow through them.']], draw: bn }),
  'f10-pretraining': film({ title: 'Pre-training: build the network layer by layer', src: 'Lecture 9, slides 10 to 13', scenes: [[7, 'First train only layer 1. It must keep enough information to rebuild the input, so no labels are needed.'], [7, 'Freeze layer 1. Its outputs become the input for layer 2, which must rebuild layer 1.'], [4, 'Then put an output layer on top (random at first) and train the whole network with labels. It starts from a good place.']], draw: stack }),
};
