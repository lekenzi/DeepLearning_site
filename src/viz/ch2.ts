import { C, arrow, calc, circle, clipLine, f, heat, line, mix, panels, plot, pts, stats, table, text, type State, type Viz } from './kit';
import { bits, errors, fires, mp, perceptron, tableNet } from '../lib/neuron';
import { dot, range } from '../lib/math';
const GATES: Record<string, string> = { '0001': 'AND', '0111': 'OR', '1000': 'NOR', '1110': 'NAND', '0110': 'XOR', '1001': 'XNOR', '1111': 'always on', '0000': 'always off', '0010': 'x₁ AND NOT x₂', '0100': 'x₂ AND NOT x₁', '1100': 'NOT x₁', '1010': 'NOT x₂', '0011': 'x₁', '0101': 'x₂', '1011': 'x₁ OR NOT x₂', '1101': 'x₂ OR NOT x₁' };
const U = [C.q, C.k]; // class 1, class 0
const sq = (Xr: [number, number]) => plot(34, 24, 246, 206, Xr, Xr, { xl: 'x₁', yl: 'x₂' });
const dotc = (x: number, y: number, on: boolean, hot = false) => circle(x, y, hot ? 12 : 8, on ? U[0] : C.bg, { stroke: on ? U[0] : U[1], 'stroke-width': hot ? 4 : 2.5 });
const OUT: Record<string, number[]> = { or: [0, 1, 1, 1], and: [0, 0, 0, 1], xor: [0, 1, 1, 0], nand: [1, 1, 1, 0] };
const learnData = (s: State) => { if (s.d !== 'own') { const y = OUT[s.d]; return { X: bits(2), y }; } const P = pts(s.P, 2, 5), N = pts(s.N, 2, 5); return P && N && P.length + N.length <= 12 ? { X: [...P, ...N], y: [...P.map(() => 1), ...N.map(() => 0)] } : null; };
export default {
  '2-gates': {
    title: 'Build a logic gate from one McCulloch–Pitts neuron', ms: 1100, steps: () => 4,
    controls: [{ k: 'th', type: 'range', label: 'Threshold θ', min: 0, max: 3, v: 1 }, { k: 'i1', type: 'check', label: 'x₁ is inhibitory', v: false }, { k: 'i2', type: 'check', label: 'x₂ is inhibitory', v: false }],
    draw: (s, k) => {
      const X = bits(2), inh = [s.i1, s.i2], y = X.map((x) => mp(x, inh, s.th)), x = X[k], blocked = x.some((v, i) => v && inh[i]), P = sq([-0.4, 1.5]);
      const L = !s.i1 && !s.i2 ? clipLine(-s.th, 1, 1, [-0.4, 1.5], [-0.4, 1.5]) : null;
      const unit = [0, 1].map((i) => arrow(70, 70 + i * 110, 148, 118 + i * 14, inh[i] ? C.bad : x[i] ? C.q : C.mut, 1, x[i] ? 3 : 1.5) + circle(50, 70 + i * 110, 21, x[i] ? mix(C.q, 0.25) : C.bg, { stroke: C.mut }) + text(50, 75 + i * 110, x[i], { m: 1 }) + text(50, 40 + i * 172, i ? 'x₂' : 'x₁', { sz: 13, c: C.mut })).join('') + circle(180, 125, 33, y[k] ? mix(C.q, 0.3) : C.bg, { stroke: y[k] ? C.q : C.mut, 'stroke-width': 2 }) + text(180, 130, `≥ ${s.th}`, { m: 1 }) + arrow(213, 125, 256, 125, y[k] ? C.q : C.mut) + text(272, 131, y[k], { m: 1, sz: 20, b: 1 }) + text(180, 182, blocked ? 'blocked' : `sum = ${x[0] + x[1]}`, { sz: 13, c: blocked ? C.bad : C.mut });
      return panels(s, [unit, P.axes + (L ? line(P.X(L[0]), P.Y(L[1]), P.X(L[2]), P.Y(L[3]), C.ink, { 'stroke-width': 2, 'stroke-dasharray': '6 4' }) : '') + X.map((q, i) => dotc(P.X(q[0]), P.Y(q[1]), !!y[i], i === k) + text(P.X(q[0]) + 14, P.Y(q[1]) - 14, `${q[0]},${q[1]}`, { sz: 12, c: C.mut, an: 'start' })).join('')], 300, 272, 'A threshold neuron and its four inputs') + table(['x₁', 'x₂', 'Output'], X.map((q, i) => [q[0], q[1], y[i]]), k);
    },
    say: (s) => { const t = bits(2).map((x) => mp(x, [s.i1, s.i2], s.th)).join(''); return `This neuron computes ${GATES[t]}. ${s.i1 || s.i2 ? 'An inhibitory input vetoes the output whenever it is 1.' : 'The dashed line is x₁ + x₂ = θ. Points on it or above it fire.'}`; },
  },
  '2-surface': {
    title: 'How many of the four inputs does a line get wrong?', ms: 1100, steps: () => 4,
    controls: [{ k: 'd', type: 'select', label: 'Target function', v: 'or', opts: [['or', 'OR'], ['and', 'AND'], ['nand', 'NAND'], ['xor', 'XOR']] }, { k: 'w0', type: 'range', label: 'Bias w₀', min: -3, max: 3, step: 0.1, v: -1, f: (v) => f(v, 1) }, { k: 'w1', type: 'range', label: 'w₁', min: -4, max: 4, step: 0.05, v: -1, f: (v) => f(v) }, { k: 'w2', type: 'range', label: 'w₂', min: -4, max: 4, step: 0.05, v: -1, f: (v) => f(v) }],
    draw: (s, k) => {
      const X = bits(2), y = OUT[s.d], w = [s.w0, s.w1, s.w2], P = sq([-0.6, 1.6]), L = clipLine(s.w0, s.w1, s.w2, [-0.6, 1.6], [-0.6, 1.6]), H = plot(34, 24, 246, 206, [-4, 4], [-4, 4], { xl: 'w₁', yl: 'errors for every w₁, w₂ at this bias', xt: [[-4, '−4'], [0, '0'], [4, '4']], yt: [[-4, '−4'], [0, '0'], [4, '4']] });
      const z = dot(w, [1, ...X[k]]), bad = fires(w, X[k]) !== y[k];
      return panels(s, [heat(34, 24, 246, 206, 32, [-0.6, 1.6], [-0.6, 1.6], (a, b) => ({ p: fires(w, [a, b]) ? 0.16 : 0, c: U[0] })) + P.axes + (L ? line(P.X(L[0]), P.Y(L[1]), P.X(L[2]), P.Y(L[3]), C.ink, { 'stroke-width': 2 }) : '') + X.map((q, i) => dotc(P.X(q[0]), P.Y(q[1]), !!y[i], i === k) + (fires(w, q) !== y[i] ? text(P.X(q[0]), P.Y(q[1]) - 16, 'wrong', { sz: 12, c: C.bad }) : '')).join(''),
        heat(34, 24, 246, 206, 40, [-4, 4], [-4, 4], (a, b) => ({ p: errors([s.w0, a, b], X, y) / 4, c: C.bad })) + H.axes + circle(H.X(s.w1), H.Y(s.w2), 7, C.q, { stroke: C.bg, 'stroke-width': 2 })], 300, 272, 'Decision line and error surface') + calc([`input (${X[k].join(', ')}): ${f(w[0], 1)} + ${f(w[1])}·${X[k][0]} + ${f(w[2])}·${X[k][1]} = ${f(z)} → ${z >= 0 ? 1 : 0}, target ${y[k]} ${bad ? '✗' : '✓'}`, `errors = ${errors(w, X, y)} of 4`]);
    },
    say: (s) => (s.d === 'xor' ? 'For XOR no part of the map is white. At least one input is always wrong.' : 'White areas have no errors. The surface is made of flat steps, so it has no slope to follow.'),
  },
  '2-learn': {
    title: 'The perceptron learning algorithm', ms: 1100,
    controls: [{ k: 'd', type: 'select', label: 'Data', v: 'own', opts: [['own', 'Points typed below'], ['or', 'OR'], ['and', 'AND'], ['xor', 'XOR (not separable)']] }, { k: 'P', type: 'text', label: 'Positive points', v: '1 3, 2 2, 3 3' }, { k: 'N', type: 'text', label: 'Negative points', v: '-1 -1, 1 -2, -2 1' }, { k: 'w', type: 'text', label: 'Starting w₀, w₁, w₂', v: '1 -1 -0.5' }],
    steps: (s) => { const D = learnData(s), w = pts(s.w, 3, 20); return D && w ? perceptron(D.X, D.y, w[0]).log.length + 1 : 1; },
    draw: (s, k) => {
      const D = learnData(s), W = pts(s.w, 3, 20); if (!D || !W) return '<p>Type points as pairs, such as “1 3, 2 2”, with values between −5 and 5 and at most 12 points. The start needs 3 numbers.</p>';
      const R = perceptron(D.X, D.y, W[0]), q = k ? R.log[k - 1] : null, w = q ? q.after : W[0], m = Math.max(1.6, ...D.X.flat().map((v) => Math.abs(v) + 0.7)), r: [number, number] = [-m, m], P = sq(r), ln = (v: number[], c: string, d?: string) => { const L = clipLine(v[0], v[1], v[2], r, r); return L ? line(P.X(L[0]), P.Y(L[1]), P.X(L[2]), P.Y(L[3]), c, { 'stroke-width': 2.2, 'stroke-dasharray': d }) : ''; };
      const n = Math.hypot(w[1], w[2]) || 1, sc = (m * 0.4) / n, left = heat(34, 24, 246, 206, 30, r, r, (a, b) => ({ p: fires(w, [a, b]) ? 0.14 : 0 })) + P.axes + (q?.fixed ? ln(q.before, C.mut, '5 5') : '') + ln(w, C.ink) + arrow(P.X(0), P.Y(0), P.X(w[1] * sc), P.Y(w[2] * sc), C.a, 1, 2.5) + D.X.map((x, i) => dotc(P.X(x[0]), P.Y(x[1]), !!D.y[i], q ? x === q.x : false)).join('');
      const E = [W[0], ...R.log.map((l) => l.after)].map((v) => errors(v, D.X, D.y)), H = plot(34, 24, 246, 206, [0, Math.max(1, E.length - 1)], [0, Math.max(...E, 1)], { xl: 'checks made', yl: 'points on the wrong side', yt: [[0, '0'], [Math.max(...E, 1), String(Math.max(...E, 1))]] });
      const fix = R.log.slice(0, k).filter((l) => l.fixed).length, v = (a: number[]) => `[${a.map((x) => f(x, 1)).join(', ')}]`;
      return panels(s, [left, H.axes + H.curve(E.slice(0, k + 1).map((e, i) => [i, e]), C.q) + circle(H.X(k), H.Y(E[k]), 5, C.q)], 300, 272, 'Perceptron learning') + calc(q ? [`check (${q.x.map((x) => f(x, 1)).join(', ')}), label ${q.y}: w·x = ${f(q.z, 1)}, so it says ${q.z >= 0 ? 1 : 0}`, q.fixed ? `wrong, so w = w ${q.y ? '+' : '−'} x = ${v(q.before)} ${q.y ? '+' : '−'} ${v([1, ...q.x])} = ${v(w)}` : 'right, so w stays the same', `corrections so far: ${fix}`] : [`start with w = ${v(w)}`]);
    },
    say: (s, k) => { const D = learnData(s), W = pts(s.w, 3, 20); if (!D || !W) return ''; const R = perceptron(D.X, D.y, W[0]); return k === R.log.length && k ? (R.done ? 'A full pass with no mistakes. The algorithm has converged.' : 'Stopped after 60 checks. These points can’t be separated by a line, so it would go on for ever.') : 'The purple arrow is w. It is perpendicular to the line and points to the side that fires.'; },
  },
  '2-net': {
    title: 'One hidden layer can copy any truth table', ms: 1100,
    controls: [{ k: 'n', type: 'select', label: 'Inputs', v: '2', opts: [['2', '2 inputs'], ['3', '3 inputs']] }, { k: 't', type: 'text', label: 'Output column (0s and 1s, top row first)', v: '0110' }],
    steps: (s) => 2 ** +s.n,
    draw: (s, k) => {
      const n = +s.n, N = 2 ** n, T = (String(s.t).match(/[01]/g) ?? []).map(Number); while (T.length < N) T.push(0); T.length = N;
      const X = bits(n), x = X[k].map((v) => (v ? 1 : -1)), R = tableNet(T, x), w = s.nw ? 340 : 620, hx = (i: number) => (w * (i + 0.5)) / N, ix = (i: number) => (w * (i + 1)) / (n + 1), r = s.nw ? (n === 3 ? 16 : 26) : 26;
      const b = range(N).map((i) => range(n).map((j) => line(ix(j), 222, hx(i), 140, R.W[i][j] > 0 ? C.q : C.bad, { 'stroke-width': R.h[i] ? 3 : 1, opacity: R.h[i] ? 1 : 0.35 })).join('') + line(hx(i), 118, w / 2, 48, R.h[i] ? C.ink : C.line, { 'stroke-width': R.h[i] ? 3 : 1 })).join('');
      const o = range(N).map((i) => circle(hx(i), 130, r, R.h[i] ? mix(C.q, 0.3) : C.bg, { stroke: R.h[i] ? C.q : C.mut, 'stroke-width': 2 }) + text(hx(i), 135, f(R.z[i], 0), { m: 1, sz: 13 }) + text(hx(i), 130 + r + 14, X[i].join(''), { m: 1, sz: 11, c: C.mut }) + text(hx(i), 130 - r - 6, R.w2[i] > 0 ? '+1' : '−1', { m: 1, sz: 12, c: R.w2[i] > 0 ? C.q : C.bad })).join('') + range(n).map((i) => circle(ix(i), 236, 18, mix(C.k, 0.15), { stroke: C.k }) + text(ix(i), 241, x[i] > 0 ? '+1' : '−1', { m: 1, sz: 13 })).join('') + circle(w / 2, 36, 22, R.y ? mix(C.ok, 0.3) : C.bg, { stroke: R.y ? C.ok : C.mut, 'stroke-width': 2 }) + text(w / 2, 42, R.y, { m: 1, sz: 17 });
      return `<svg viewBox="0 0 ${w} 262" style="--w:${w}" role="img" aria-label="A network with one hidden neuron per input pattern">${b}${o}</svg>` + stats([['Input', X[k].join(' ')], ['Hidden neuron that fires', String(R.h.indexOf(1) + 1)], ['Its output weight', R.w2[k] > 0 ? '+1' : '−1'], ['Output', String(R.y)]]);
    },
    say: (s) => `Each hidden neuron fires only when its sum reaches ${s.n}, which happens for exactly one input. Its output weight then sets the answer.`,
  },
} satisfies Record<string, Viz>;
