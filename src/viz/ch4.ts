import { C, CAT, arrow, circle, clamp, esc, f, lerp, line, mix, nums, plot, rect, stats, svg, text, type Control, type State, type Viz } from './kit';
import { EX, backward, descendScores, forward, loss, numGrad, range, relErr, sum, update, type Act, type Net, type ScoreLoss, type Vec } from '../lib/math';

const show = (m: number[][]) => m.map((r) => r.join(' ')).join(', ');
const netControls: Control[] = [
  { k: 'x', type: 'text', label: 'Input x (2)', v: EX.x.join(' ') },
  { k: 'W1', type: 'text', label: 'W₁, 2 rows of 2', v: show(EX.net.W[0]) },
  { k: 'W2', type: 'text', label: 'W₂, 2 rows of 2', v: show(EX.net.W[1]) },
  { k: 'W3', type: 'text', label: 'W₃, 2 rows of 2', v: show(EX.net.W[2]) },
  { k: 'b', type: 'text', label: 'b₁, b₂, b₃', v: show(EX.net.b) },
  { k: 'g', type: 'select', label: 'Hidden activation', v: 'sigmoid', opts: [['sigmoid', 'Sigmoid'], ['tanh', 'Tanh'], ['relu', 'ReLU']] },
  { k: 'c', type: 'select', label: 'True class', v: '0', opts: [['0', 'Class 1'], ['1', 'Class 2']] },
];
const BAD = '<p>Check the boxes above: x needs 2 numbers, each W needs 4, and b needs 6, all between −20 and 20.</p>';
function read(s: State): { n: Net; x: Vec; y: Vec } | null {
  const x = nums(s.x), W = [s.W1, s.W2, s.W3].map(nums), b = nums(s.b);
  if (x.length !== 2 || W.some((w) => w.length !== 4) || b.length !== 6 || [...x, ...W.flat(), ...b].some((v) => Math.abs(v) > 20)) return null;
  return { n: { g: s.g as Act, W: W.map((w) => [w.slice(0, 2), w.slice(2)]), b: range(3).map((i) => b.slice(2 * i, 2 * i + 2)) }, x, y: s.c === '0' ? [1, 0] : [0, 1] };
}
const F = (v: number) => f(v, 3), V = (v: Vec) => `[${v.map(F).join(', ')}]`, P = (v: number) => (v < 0 ? `(${F(v)})` : F(v));
const calc = (rows: string[]) => `<div class="calc">${rows.map((r) => `<div>${esc(r)}</div>`).join('')}</div>`;
const SUB = ['₁', '₂', '₃'];
/** s.nw is set by the player when the figure is on a narrow screen. */
const geo = (nw?: boolean) => (nw ? { NX: [30, 130, 230, 330], NY: [70, 218], R: 27, w: 360, h: 278, lw: 42, sz: 11 } : { NX: [48, 222, 396, 570], NY: [78, 212], R: 33, w: 620, h: 270, lw: 46, sz: 12 });
type Cell = { top?: string; bot?: string; on?: boolean; hot?: boolean };
/** The 2-2-2-2 network. cell() fills a neuron, edge() labels a weight, flow moves dots along one layer of edges. */
function diagram(cell: (l: number, i: number) => Cell, edge: (l: number, j: number, k: number) => { s: string; hot?: boolean; on?: boolean }, color: string, flow: { l: number; back?: boolean; t: number } | null, under = '', label = '', nw = false) {
  const { NX, NY, R, w, h, lw, sz } = geo(nw);
  let e = '', tags = '', dots = '', o = '';
  for (let l = 0; l < 3; l++) for (let j = 0; j < 2; j++) for (let k = 0; k < 2; k++) {
    const q = edge(l, j, k), x1 = NX[l] + R, x2 = NX[l + 1] - R, y1 = NY[k], y2 = NY[j], p = nw ? (j === k ? 0.5 : 0.36) : 0.27, X = lerp(x1, x2, p), Y = lerp(y1, y2, p) + (nw && j === k ? (k ? 13 : -13) : 0);
    e += line(x1, y1, x2, y2, q.hot ? color : q.on ? C.mut : C.line, { 'stroke-width': q.hot ? 2.5 : 1.5 });
    tags += rect(X - lw / 2, Y - 10, lw, 19, C.bg, { rx: 3 }) + text(X, Y + 4, q.s, { m: 1, sz, c: q.hot ? color : C.mut, b: q.hot ? 1 : undefined });
    if (flow && flow.l === l && flow.t > 0 && flow.t < 1) { const u = flow.back ? 1 - flow.t : flow.t; dots += circle(lerp(x1, x2, u), lerp(y1, y2, u), 5, color); }
  }
  for (let l = 0; l < 4; l++) for (let i = 0; i < 2; i++) {
    const c = cell(l, i), x = NX[l], y = NY[i];
    o += circle(x, y, R, mix(color, c.hot ? 0.24 : c.on ? 0.08 : 0, C.bg), { stroke: c.hot ? color : c.on ? C.mut : C.line, 'stroke-width': c.hot ? 2.5 : 1.5 });
    if (l) o += line(x - R, y, x + R, y, c.hot ? color : C.line, { 'stroke-width': 1 });
    o += text(x, l ? y - 7 : y + 5, c.top ?? '', { m: 1, sz: sz + 1 }) + (l ? text(x, y + 17, c.bot ?? '', { m: 1, sz: sz + 1 }) : '');
  }
  const names = ['input x', 'layer 1', 'layer 2', 'output'].map((s, l) => text(NX[l], 20, s, { sz: 13, c: C.mut })).join('');
  return svg(w, h, names + e + dots + tags + o + text(w - 4, h - 8, under, { sz: 13, c: C.mut, an: 'end' }), label);
}

const FWD = ['Start with the input. Nothing has been computed yet.', 'Layer 1, lower half of each circle: multiply by W₁ and add b₁.', 'Layer 1, upper half: pass each a through the activation.', 'Layer 2 treats h₁ exactly the way layer 1 treated x.', 'The activation again.', 'The output layer gives two raw scores. They can be any real numbers.', 'Softmax turns the scores into probabilities that add up to 1.', ''];
const forwardViz: Viz = {
  title: 'Forward pass: from input to loss', ms: 1300, controls: netControls, steps: () => 8,
  draw: (s, k, t) => {
    const r = read(s); if (!r) return BAD; const { n, x, y } = r, p = forward(n, x), L = loss(n, x, y), l = Math.ceil(k / 2) - 1, isA = k % 2 === 1 && k < 7;
    const d = diagram((c, i) => (!c ? { top: F(x[i]), on: true, hot: k === 0 } : { bot: k >= 2 * c - 1 ? F(p.a[c - 1][i]) : '', top: k >= 2 * c ? F(p.h[c][i]) : '', on: k >= 2 * c - 1, hot: k < 7 && l === c - 1 }),
      (e, j, c) => ({ s: f(n.W[e][j][c], 2), on: k >= 2 * e + 1, hot: isA && e === l }), C.q, isA ? { l, t } : null,
      k > 5 ? `true: class ${+s.c + 1}` : '', 'Forward pass through a small network', s.nw);
    const a = (q: number) => range(2).map((i) => `a${SUB[q]}[${i + 1}] = ${n.W[q][i].map((w, j) => `${P(w)}·${P(p.h[q][j])}`).join(' + ')} + ${P(n.b[q][i])} = ${F(p.a[q][i])}`);
    const h = (q: number) => range(2).map((i) => `h${SUB[q]}[${i + 1}] = ${{ sigmoid: 'σ', tanh: 'tanh', relu: 'ReLU', linear: '' }[n.g]}(${F(p.a[q][i])}) = ${F(p.h[q + 1][i])}`);
    const rows = [() => [`x = ${V(x)}`], () => a(0), () => h(0), () => a(1), () => h(1), () => a(2), () => { const e = p.a[2].map((v) => Math.exp(v - Math.max(...p.a[2]))); return Math.max(...p.a[2].map(Math.abs)) < 8 ? range(2).map((i) => `ŷ[${i + 1}] = e^${P(p.a[2][i])} / (${p.a[2].map((v) => F(Math.exp(v))).join(' + ')}) = ${F(p.yhat[i])}`) : [`ŷ = softmax(${V(p.a[2])}) = ${V(e.map((v) => v / sum(e)))}`]; }, () => [`loss = −log ŷ[${+s.c + 1}] = −log ${F(p.yhat[+s.c])} = ${F(L)}`]][k]();
    return d + calc(rows);
  },
  say: (s, k) => { if (k < 7) return FWD[k]; const r = read(s); if (!r) return ''; const v = forward(r.n, r.x).yhat[+s.c]; return `The network gives the true class a probability of ${f(v)}. ${v < 0.5 ? 'It is wrong, so the loss is high.' : 'It is right, so the loss is low.'}`; },
};

const BWD = ['The forward pass is done and every a and h is stored. From here the numbers in the circles are gradients.', 'Start at the loss. For softmax with cross-entropy the gradient of the scores is just ŷ − y.', 'A weight’s gradient is the δ it feeds times the h it carries.', 'Send blame back along the same weights. Each hidden unit adds up the blame from every unit it feeds.', 'Multiply by the slope of the activation. A flat activation lets little blame through.', 'Same rule as before: δ times the incoming h.', 'Back one more layer, through W₂.', 'Slope again. The gradients are usually shrinking by now.', 'The last weights use the input x itself.', ''];
const backwardViz: Viz = {
  title: 'Backward pass: from loss to every weight', ms: 1500, steps: () => 10,
  controls: [...netControls, { k: 'eta', type: 'range', label: 'Learning rate η for the last step', min: 0, max: 5, step: 0.1, v: 1 }],
  draw: (s, k, t) => {
    const r = read(s); if (!r) return BAD; const { n, x, y } = r, G = backward(n, x, y), p = G.pass, N = update(n, G, s.eta), end = k === 9;
    const dAt = [7, 4, 1], hAt = [6, 3, 99], wAt = [8, 5, 2], wl = wAt.indexOf(k), hl = hAt.indexOf(k);
    const d = diagram((l, i) => {
      if (!l) return { top: F(x[i]), on: true, hot: k === 8 }; const q = l - 1;
      if (k === 0 || end) return { top: F(p.h[l][i]), bot: F(p.a[q][i]), on: true };
      return { top: q < 2 && k >= hAt[q] ? F(G.dh[q][i]) : '', bot: k >= dAt[q] ? F(G.d[q][i]) : '', on: k >= Math.min(dAt[q], hAt[q]), hot: dAt[q] === k || hAt[q] === k || wAt[q] === k };
    }, (l, j, c) => ({ s: end ? f(N.W[l][j][c], 2) : k >= wAt[l] ? F(G.W[l][j][c]) : f(n.W[l][j][c], 2), on: true, hot: end || wl === l || (hl >= 0 && hl === l - 1) }), end ? C.ok : C.a, hl >= 0 ? { l: hl + 1, back: true, t } : null,
      `true: class ${+s.c + 1}`, 'Backward pass through the same network', s.nw);
    const W = (q: number) => [`∇W${SUB[q]} = δ${SUB[q]} · ${q ? 'h' + SUB[q - 1] : 'x'}ᵀ`, ...range(2).map((j) => `row ${j + 1} = ${P(G.d[q][j])} · ${V(p.h[q])} = ${V(G.W[q][j])}`), `∇b${SUB[q]} = δ${SUB[q]} = ${V(G.b[q])}`];
    const H = (q: number) => range(2).map((i) => `∇h${SUB[q]}[${i + 1}] = ${range(2).map((j) => `${P(n.W[q + 1][j][i])}·${P(G.d[q + 1][j])}`).join(' + ')} = ${F(G.dh[q][i])}`);
    const D = (q: number) => range(2).map((i) => { const a = p.a[q][i], h = p.h[q + 1][i], sl = n.g === 'sigmoid' ? `${P(h)}·(1 − ${P(h)})` : n.g === 'tanh' ? `(1 − ${P(h)}²)` : a > 0 ? '1' : '0'; return `δ${SUB[q]}[${i + 1}] = ${P(G.dh[q][i])} · ${sl} = ${F(G.d[q][i])}`; });
    const rows = [() => [`ŷ = ${V(p.yhat)}, y = ${V(y)}, loss = ${F(loss(n, x, y))}`], () => [`δ₃ = ŷ − y = ${V(p.yhat)} − ${V(y)} = ${V(G.d[2])}`], () => W(2), () => H(1), () => D(1), () => W(1), () => H(0), () => D(0), () => W(0), () => [`every weight: w ← w − ${f(s.eta, 1)} · gradient`, `loss before = ${F(loss(n, x, y))}`, `loss after  = ${F(loss(N, x, y))}`]][k]();
    return d + calc(rows);
  },
  say: (s, k) => { if (k < 9) return BWD[k]; const r = read(s); if (!r) return ''; const a = loss(r.n, r.x, r.y), b = loss(update(r.n, backward(r.n, r.x, r.y), s.eta), r.x, r.y); return s.eta === 0 ? 'With η = 0 nothing moves.' : b < a ? 'The lines now show the updated weights. One step lowered the loss on this example.' : 'The loss did not go down. The gradient is only right close to the start, and this step was too long.'; },
};

const softViz: Viz = {
  title: 'Softmax and loss: push the right score up', ms: 420, steps: () => 31,
  controls: [...range(3).map((i) => ({ k: 'z' + i, type: 'range' as const, label: `Score a[${i + 1}]`, min: -6, max: 6, step: 0.1, v: [4, 1, -2][i], f: (v: number) => f(v, 1) })), { k: 'c', type: 'select', label: 'True class', v: '2', opts: [['0', 'Class 1'], ['1', 'Class 2'], ['2', 'Class 3']] }, { k: 'l', type: 'select', label: 'Loss', v: 'ce', opts: [['ce', 'Cross-entropy'], ['se', 'Squared error']] }, { k: 'eta', type: 'range', label: 'Learning rate η', min: 0.1, max: 3, step: 0.1, v: 1, f: (v) => f(v, 1) }],
  draw: (s, k, t) => {
    const y = range(3).map((i) => +(i === +s.c)), run = descendScores([s.z0, s.z1, s.z2], y, s.l as ScoreLoss, s.eta, 30), c = run[k], b = run[Math.max(0, k - 1)], mx = Math.max(...run.map((r) => r.loss), 0.1);
    const pl = plot(...((s.nw ? [40, 270, 300, 130] : [390, 40, 210, 170]) as [number, number, number, number]), [0, 30], [0, mx], { xl: 'updates', yl: 'loss', xt: [[0, '0'], [15, '15'], [30, '30']], yt: [[0, '0'], [mx, f(mx, 1)]] });
    const rows = range(3).map((i) => { const Y = 52 + i * 62, p = lerp(b.p[i], c.p[i], t), g = c.g[i], x0 = 292; return text(8, Y + 2, `class ${i + 1}${y[i] ? ' ✓' : ''}`, { an: 'start', sz: 13, b: y[i] ? 1 : undefined, c: y[i] ? C.ok : C.ink }) + text(8, Y + 20, `a ${f(c.z[i])}`, { an: 'start', sz: 12, m: 1, c: C.mut }) + rect(76, Y - 12, 120, 24, C.soft, { rx: 3 }) + rect(76, Y - 12, 120 * p, 24, CAT[i], { rx: 3 }) + text(76, Y + 28, `ŷ ${F(p)}`, { an: 'start', sz: 12, m: 1 }) + line(x0, Y - 14, x0, Y + 14, C.mut) + (Math.abs(g) > 0.004 ? arrow(x0, Y, x0 - g * 62, Y, C.a, 1, 3) : circle(x0, Y, 3, C.a)) + text(x0, Y + 28, `grad ${F(g)}`, { sz: 12, m: 1, c: C.a }); }).join('');
    return svg(s.nw ? 370 : 620, s.nw ? 445 : 262, text(76, 20, 'probability', { an: 'start', sz: 13, c: C.mut }) + text(292, 20, 'push on score', { sz: 13, c: C.mut }) + rows + pl.axes + pl.curve(run.map((r, i) => [i, r.loss]), C.line) + pl.curve(run.slice(0, k + 1).map((r, i) => [i, r.loss]), C.q) + circle(pl.X(k), pl.Y(c.loss), 5, C.q), 'Softmax probabilities, score gradients and loss over updates') + stats([['Loss', F(c.loss)], ['ŷ of the true class', F(c.p[+s.c])], ['Gradients add up to', F(sum(c.g))]]);
  },
  say: (s, k) => { const y = range(3).map((i) => +(i === +s.c)), c = descendScores([s.z0, s.z1, s.z2], y, s.l as ScoreLoss, s.eta, k)[k], g = Math.max(...c.g.map(Math.abs)), p = c.p[+s.c]; return p > 0.9 ? 'The true class is winning, so the push is fading. That is what we want.' : s.l === 'se' && g < 0.06 ? 'Badly wrong, yet hardly any push. Squared error behind a softmax goes flat on confident mistakes.' : s.l === 'ce' && g > 0.6 ? 'Very wrong, so the push is strong. With cross-entropy the gradient is exactly ŷ − y, and the push is its opposite.' : 'Arrows show which way gradient descent moves each score. Press Play to follow them.'; },
};

const WN = range(3).flatMap((l) => range(2).flatMap((j) => range(2).map((k) => [`${l}${j}${k}`, `W${SUB[l]}[${j + 1},${k + 1}]`] as [string, string])));
const checkData = (s: State) => { const [l, j, k] = [...s.w].map(Number), n: Net = { ...EX.net, g: s.g as Act }, an = backward(n, EX.x, EX.y, 'class', s.bug).W[l][j][k], T = range(13).map((e) => { const v = numGrad(n, EX.x, EX.y, l, j, k, 10 ** -e, s.m === 'c'); return { v, r: relErr(an, v) }; }); return { l, j, k, n, an, T }; };
const checkViz: Viz = {
  title: 'Gradient check: is the backward pass right?', ms: 800, steps: () => 13, start: 5,
  controls: [{ k: 'w', type: 'select', label: 'Weight to test', v: '000', opts: WN }, { k: 'g', type: 'select', label: 'Hidden activation', v: 'sigmoid', opts: [['sigmoid', 'Sigmoid'], ['tanh', 'Tanh'], ['relu', 'ReLU']] }, { k: 'm', type: 'select', label: 'Difference', v: 'c', opts: [['c', 'Centred'], ['f', 'Forward']] }, { k: 'bug', type: 'check', label: 'Add a bug: forget g′(a)', v: false }],
  draw: (s, k, t) => {
    const { l, j, k: c, n, an, T } = checkData(s), w0 = n.W[l][j][c], eps = 10 ** -k, Lw = (w: number) => loss({ ...n, W: n.W.map((W, a) => W.map((r, b) => r.map((v, d) => (a === l && b === j && d === c ? w : v)))) }, EX.x, EX.y);
    const pts = range(61).map((i) => { const w = w0 - 1.5 + i * 0.05; return [w, Lw(w)] as [number, number]; }), lo = Math.min(...pts.map((q) => q[1])), hi = Math.max(...pts.map((q) => q[1])), pad = (hi - lo) * 0.12 || 0.1;
    const A = plot(44, 34, s.nw ? 300 : 230, 176, [w0 - 1.5, w0 + 1.5], [lo - pad, hi + pad], { xl: `${WN.find((q) => q[0] === s.w)![1]}`, yl: 'loss', xt: [[w0, f(w0, 1)]] }), a = s.m === 'c' ? w0 - eps : w0, b = w0 + eps, L0 = Lw(w0), m = T[k].v;
    const lg = (r: number) => clamp(Math.log10(Math.max(r, 1e-12)), -12, 0), B = plot(s.nw ? 52 : 362, s.nw ? 296 : 34, s.nw ? 290 : 236, 176, [0, 12], [-12, 0], { xl: 'ε', yl: 'relative error', xt: [[0, '1'], [4, '1e−4'], [8, '1e−8'], [12, '1e−12']], yt: [[0, '1'], [-4, '1e−4'], [-8, '1e−8'], [-12, '1e−12']] });
    return svg(s.nw ? 360 : 620, s.nw ? 524 : 262, A.axes + A.curve(pts, C.mut) + A.curve([[w0 - 1.2, L0 - 1.2 * m], [w0 + 1.2, L0 + 1.2 * m]], C.a, { 'stroke-dasharray': '6 4' }) + circle(A.X(a), A.Y(Lw(a)), 5, C.a) + circle(A.X(b), A.Y(Lw(b)), 5, C.a) + B.axes + B.curve(T.map((q, i) => [i, lg(q.r)]), C.line) + B.curve(T.slice(0, k + 1).map((q, i) => [i, lg(q.r)]), C.q) + range(k + 1).map((i) => circle(B.X(i), B.Y(lg(T[i].r)), i === k ? 3 + 3 * t : 3, C.q)).join(''), 'Loss against one weight, and relative error against epsilon') + stats([['ε', k ? `1e−${k}` : '1'], ['Backprop says', f(an, 6)], ['Measured slope', f(m, 6)], ['Relative error', T[k].r ? T[k].r.toExponential(1).replace('-', '−') : '0']]);
  },
  say: (s, k) => { const { T, an, l } = checkData(s), r = T[k].r; return an === 0 && r === 0 ? 'Both are exactly 0. This ReLU unit is off, so the weight has no effect here.' : s.bug && l < 2 ? 'No choice of ε brings the error down. That is how a bug looks: the two numbers simply disagree.' : s.bug ? 'W₃ sits after the last hidden activation, so this bug does not touch it. Test every layer.' : k < 3 ? 'ε is too big: the line through the two points is not yet the tangent.' : k > 8 ? 'ε is too small: the two losses are almost equal, and rounding error takes over.' : `${r < 1e-6 ? 'Agreement to many digits. The backward pass is right for this weight.' : 'Close, but forward differences or rounding limit how well they can agree.'}`; },
};
export default { '4-forward': forwardViz, '4-backward': backwardViz, '4-softmax': softViz, '4-check': checkViz } satisfies Record<string, Viz>;
