import { C, CAT, arrow, calc, circle, clamp, f, heat, line, panels, plot, rect, stats, table, type Viz } from './kit';
import { FN, TOY, descend, sig, sse, taylor, towers, tower } from '../lib/neuron';
import { range, sum } from '../lib/math';
const xs = (a: number, b: number, n = 90) => range(n + 1).map((i) => a + ((b - a) * i) / n);
const GUESS: [number, number][] = [[0.5, 0], [-0.1, 0], [0.94, -0.94], [1.42, -1.73], [1.65, -2.08], [1.78, -2.27]];
const fitPlot = () => plot(38, 24, 242, 200, [-2, 5], [0, 1], { xl: 'x', yl: 'ŷ = σ(wx + b)', xt: [[-2, '−2'], [0, '0'], [2, '2'], [4, '4']], yt: [[0, '0'], [0.5, '0.5'], [1, '1']] });
const curveOf = (P: ReturnType<typeof fitPlot>, w: number, b: number, c: string, o = 1) => P.curve(xs(-2, 5).map((x) => [x, sig(w * x + b)]), c, { opacity: o });
const TOYD = (P: ReturnType<typeof fitPlot>, w: number, b: number) => TOY.map((p) => line(P.X(p.x), P.Y(p.y), P.X(p.x), P.Y(sig(w * p.x + b)), C.bad, { 'stroke-width': 2.5 }) + circle(P.X(p.x), P.Y(p.y), 6, C.k, { stroke: C.bg, 'stroke-width': 1.5 })).join('');
const R: [number, number] = [-6, 6];
const surf = (n = 34) => heat(38, 24, 242, 200, n, R, R, (w, b) => ({ p: Math.sqrt(sse(w, b) / 0.73) * 0.85, c: C.a }));
const surfAx = () => plot(38, 24, 242, 200, R, R, { xl: 'w', yl: 'loss for every w and b (darker is worse)', xt: [[-6, '−6'], [0, '0'], [6, '6']], yt: [[-6, '−6'], [0, '0'], [6, '6']] });
const N = 60, idx = (k: number, m: number) => Math.round((k / N) ** 2 * m);
const target = (x: number) => 0.45 + 0.28 * Math.sin(7 * x) + 0.16 * Math.sin(17 * x + 1);
export default {
  '3-fit': {
    title: 'Fit the curve by guessing', ms: 1300, steps: () => 7,
    controls: [{ k: 'w', type: 'range', label: 'Your w', min: -6, max: 6, step: 0.02, v: 0, f: (v) => f(v) }, { k: 'b', type: 'range', label: 'Your b', min: -6, max: 6, step: 0.02, v: 0, f: (v) => f(v) }],
    draw: (s, k) => { const G: [number, number][] = [[s.w, s.b], ...GUESS], [w, b] = G[k], P = fitPlot(), A = surfAx();
      return panels(s, [P.axes + (k > 1 ? G.slice(1, k).map(([p, q]) => curveOf(P, p, q, C.mut, 0.3)).join('') : '') + curveOf(P, w, b, C.q) + TOYD(P, w, b), surf() + A.axes + (k ? G.slice(1, k + 1) : [G[0]]).map(([p, q], i, a) => circle(A.X(p), A.Y(q), i === a.length - 1 ? 7 : 4, i === a.length - 1 ? C.q : C.mut, { stroke: C.bg, 'stroke-width': 1.5 })).join('')], 300, 270, 'A sigmoid curve and its loss') + table(['', 'w', 'b', 'Loss'], G.slice(0, k + 1).map(([p, q], i) => [i ? `Guess ${i}` : 'Yours', f(p), f(q), f(sse(p, q), 4)]), k); },
    say: (_, k) => (k ? ['', 'A first guess. The curve is too flat.', 'Worse: the curve now slopes the wrong way.', 'Push w and b the other way. Better.', 'Keep going in the same direction.', 'Closer still.', 'Almost no error left. But this took intuition, and it only worked because there are two parameters.'][k] : 'Move the sliders to bring the curve close to both points. Red lines are the errors. Then press Next to see the lecture’s guesses.'),
  },
  '3-descent': {
    title: 'Gradient descent on the same two points', ms: 170, steps: () => N + 1,
    controls: [{ k: 'w', type: 'range', label: 'Starting w', min: -6, max: 6, step: 0.1, v: -2, f: (v) => f(v, 1) }, { k: 'b', type: 'range', label: 'Starting b', min: -6, max: 6, step: 0.1, v: -2, f: (v) => f(v, 1) }, { k: 'eta', type: 'range', label: 'Learning rate η', min: 0.1, max: 10, step: 0.1, v: 1, f: (v) => f(v, 1) }, { k: 'm', type: 'select', label: 'Total steps', v: '1000', opts: [['100', '100'], ['1000', '1,000'], ['5000', '5,000']] }],
    draw: (s, k) => { const M = +s.m, T = descend(s.w, s.b, s.eta, M), i = idx(k, M), c = T[i], P = fitPlot(), A = surfAx(), cl = (v: number) => clamp(v, -6, 6), g = Math.hypot(...c.g) || 1, pth = range(k + 1).map((j) => T[idx(j, M)]).map((q) => [cl(q.w), cl(q.b)] as [number, number]);
      return panels(s, [surf() + A.axes + A.curve(pth, C.q) + (g < 1e-4 ? '' : arrow(A.X(cl(c.w)), A.Y(cl(c.b)), A.X(cl(c.w)) - (c.g[0] / g) * 26, A.Y(cl(c.b)) + (c.g[1] / g) * 26, C.ink, 1, 2)) + circle(A.X(cl(c.w)), A.Y(cl(c.b)), 6, C.q, { stroke: C.bg, 'stroke-width': 1.5 }), P.axes + curveOf(P, c.w, c.b, C.q) + TOYD(P, c.w, c.b)], 300, 270, 'Path of gradient descent on the loss surface') + stats([['Step', String(i)], ['w', f(c.w, 3)], ['b', f(c.b, 3)], ['∂L/∂w', f(c.g[0], 4)], ['∂L/∂b', f(c.g[1], 4)], ['Loss', f(c.L, 5)]]); },
    drag: (s, x, y) => { if (x > 38 && x < 280 && y > 24 && y < 224) { s.w = +(-6 + ((x - 38) / 242) * 12).toFixed(1); s.b = +(6 - ((y - 24) / 200) * 12).toFixed(1); } },
    say: (s, k) => { const T = descend(s.w, s.b, s.eta, +s.m), c = T[idx(k, +s.m)]; return Math.hypot(...c.g) < 0.004 && c.L > 0.01 ? 'The surface is almost flat here, so the gradient is tiny and progress is slow.' : 'The arrow points against the gradient: the steepest way down from here. Drag on the map to choose a new start.'; },
  },
  '3-taylor': {
    title: 'Why small steps are safe: the Taylor approximation', ms: 1300, steps: () => 5, start: 1,
    controls: [{ k: 'fn', type: 'select', label: 'Loss curve', v: 'poly', opts: [['poly', '¼w⁴ − w² + 0.3w + 1'], ['sin', 'sin w'], ['exp', 'eʷ']] }, { k: 'x', type: 'range', label: 'Current w', min: -2.2, max: 2.2, step: 0.05, v: 1.9, f: (v) => f(v) }, { k: 'eta', type: 'range', label: 'Learning rate η', min: 0.01, max: 1, step: 0.01, v: 0.15, f: (v) => f(v) }],
    draw: (s, k) => { const F = FN[s.fn], yr: [number, number] = s.fn === 'exp' ? [0, 12] : [-1.5, 3], P = plot(40, 24, 540, 230, [-3, 3], yr, { xl: 'w', yl: 'L(w)', xt: [-3, -2, -1, 0, 1, 2, 3].map((v) => [v, f(v, 0)]) }), Pn = plot(30, 24, 300, 230, [-3, 3], yr, { xl: 'w', yl: 'L(w)', xt: [-2, 0, 2].map((v) => [v, f(v, 0)]) }), Q = s.nw ? Pn : P, g = F.d(s.x, 1), x1 = s.x - s.eta * g, xc = clamp(x1, -3, 3), pred = F.f(s.x) - s.eta * g * g, real = F.f(x1), w = s.nw ? 345 : 600;
      const T = xs(-3, 3, 120).map((x) => [x, taylor(s.fn, s.x, k, x)] as [number, number]).filter(([, y]) => y > yr[0] && y < yr[1]);
      return `<svg viewBox="0 0 ${w} 300" style="--w:${w}" role="img" aria-label="A loss curve and its Taylor approximation">${Q.axes}${Q.curve(xs(-3, 3, 240).map((x) => [x, F.f(x)] as [number, number]).filter(([, y]) => y < yr[1]), C.mut)}${T.length > 1 ? Q.curve(T, C.a, { 'stroke-dasharray': '6 4' }) : ''}${line(Q.X(xc), Q.Y(clamp(real, ...yr)), Q.X(xc), Q.Y(clamp(pred, ...yr)), C.bad, { 'stroke-width': 3 })}${circle(Q.X(s.x), Q.Y(clamp(F.f(s.x), ...yr)), 7, C.q)}${circle(Q.X(xc), Q.Y(clamp(real, ...yr)), 7, C.k)}</svg>` + stats([['Slope', f(g, 3)], ['New w', f(x1, 3)], ['Loss now', f(F.f(s.x), 3)], ['Straight line promises', f(pred, 3)], ['Loss really becomes', f(real, 3)]]); },
    say: (s, k) => { const F = FN[s.fn], g = F.d(s.x, 1), up = F.f(s.x - s.eta * g) > F.f(s.x) + 1e-12; return (['Order 0: a flat line that only knows the height.', 'Order 1: the tangent. Gradient descent uses only this.', 'Order 2: adds the curvature.', 'Order 3: follows the curve further.', 'Order 4: better again. For the first curve it is exact.'][k]) + (up ? ' The step is too long here, and the loss went up.' : ' Blue is where we are, orange is after the step, red is the error of the straight line.'); },
  },
  '3-towers': {
    title: 'Building any curve out of sigmoids', ms: 1200, steps: (s) => 3 + s.n,
    controls: [{ k: 'n', type: 'range', label: 'Number of towers', min: 2, max: 30, v: 8 }, { k: 'w', type: 'range', label: 'Steepness of each sigmoid', min: 10, max: 600, step: 10, v: 300 }],
    draw: (s, k) => { const n = s.n, d = 1 / n, X = xs(0, 1, 200), P = plot(38, 24, 242, 200, [0, 1], [0, 1], { xl: 'x', yl: k < 3 ? 'making one tower' : 'adding the towers', xt: [[0, '0'], [0.5, '0.5'], [1, '1']], yt: [[0, '0'], [1, '1']] }), i = Math.min(n - 1, Math.floor(n / 2)), l = i * d, r = l + d, h = target(l + d / 2), m = k < 3 ? 0 : k - 2, H = range(n).map((j) => target((j + 0.5) * d));
      const one = k < 3 ? P.curve(X.map((x) => [x, sig(s.w * (x - l))]), C.q) + (k > 0 ? P.curve(X.map((x) => [x, sig(s.w * (x - r))]), C.k) : '') + (k > 1 ? P.curve(X.map((x) => [x, tower(x, l, r, s.w)]), C.a, { 'stroke-width': 4 }) : '') : range(m).map((j) => rect(P.X(j * d), P.Y(H[j]), 242 * d - 1, P.Y(0) - P.Y(H[j]), CAT[j % 2 ? 1 : 0], { opacity: 0.3 })).join('');
      const full = towers(target, n, s.w), part = (x: number) => sum(range(m).map((j) => H[j] * tower(x, j * d, (j + 1) * d, s.w))), err = Math.max(...X.slice(4, -4).map((x) => Math.abs(full(x) - target(x))));
      return panels(s, [P.axes + one, P.axes.replace(/making one tower|adding the towers/, 'target and network output') + P.curve(X.map((x) => [x, target(x)]), C.mut) + (m ? P.curve(X.map((x) => [x, part(x)]), C.q) : '')], 300, 270, 'Towers made from pairs of sigmoids') + stats([['Hidden neurons', String(2 * n)], ['Towers added', `${m} of ${n}`], ['Largest gap when complete', f(err, 3)], ['Example tower', `${f(h)} × (σ₁ − σ₂)`]]); },
    say: (s, k) => ['One steep sigmoid is almost a step.', 'A second one steps up a little later.', 'Subtract them: a tower. Two hidden neurons make one.'][k] ?? (k === 2 + s.n ? 'All the towers together. Use more of them to follow the curve more closely.' : 'Give each tower the height of the target at its centre, and add them up.'),
  },
} satisfies Record<string, Viz>;
