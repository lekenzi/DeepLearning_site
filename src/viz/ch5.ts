import { C, circle, clamp, f, line, memo, panels, plot, stats, table, type Viz } from './kit';
import { key, logLoss, map, type R2 } from './opt';
import { LINE, SCHED, SURF, batches, lsq, mse, run } from '../lib/optim';
import { range } from '../lib/math';
const R: Record<string, [R2, R2]> = { toy: [[-6, 6], [-6, 6]], steep: [[-6, 6], [-6, 6]], valley: [[-6, 6], [-3, 3]] };
const M: [string, string, string][] = [['gd', 'Gradient descent', C.ink], ['momentum', 'Momentum', C.k], ['nag', 'Nesterov', C.q], ['line', 'Line search', C.ok]];
const N = 60;
const races = memo((surf: string, w: number, b: number, eta: number, beta: number, n: number) => M.map(([m]) => run(m, SURF[surf], [w, b], { eta, beta }, n)));
const race = (s: any) => races(s.surf, s.w, s.b, s.eta, s.beta, +s.n);
const EP = 8, FR = 48;
const best = lsq(LINE), base = mse(best);
const scheds = memo((e0: number, k: number) => { const T = 60; return ['constant', 'step', 'exp', 'inv'].map((n) => batches(LINE, 1, SCHED[n](e0, k, T), 10, [-2, 2])); });
const sched = (s: any) => scheds(s.e0, s.k);
const mini = memo((B: number, eta: number, seed: number) => batches(LINE, B, () => eta, EP, [-2, 2], seed));
const SC: [string, string][] = [['Constant', C.ink], ['Step decay', C.k], ['Exponential', C.q], ['1/t', C.ok]];
export default {
  '5-race': {
    title: 'Race: four ways of going downhill', ms: 170, steps: () => N + 1,
    controls: [{ k: 'surf', type: 'select', label: 'Surface', v: 'toy', opts: [['toy', 'Two points, with a plateau'], ['steep', 'Two points, steep valley'], ['valley', 'Long oval valley']] }, { k: 'w', type: 'range', label: 'Starting w', min: -6, max: 6, step: 0.1, v: -2, f: (v) => f(v, 1) }, { k: 'b', type: 'range', label: 'Starting b', min: -6, max: 6, step: 0.1, v: -2, f: (v) => f(v, 1) }, { k: 'eta', type: 'range', label: 'Learning rate η', min: 0.05, max: 3, step: 0.05, v: 1, f: (v) => f(v) }, { k: 'beta', type: 'range', label: 'Momentum β', min: 0, max: 0.98, step: 0.01, v: 0.9, f: (v) => f(v) }, { k: 'n', type: 'select', label: 'Total steps', v: '120', opts: [['60', '60'], ['120', '120'], ['300', '300']] }],
    draw: (s, k) => { const T = race(s), i = Math.round((k / N) * +s.n), [xr, yr] = R[s.surf];
      return key(M.map((m) => [m[1], m[2]])) + panels(s, [map(s.surf, SURF[s.surf].f, xr, yr, T.map((r, j) => ({ p: r.slice(0, i + 1).map((q) => q.p), c: M[j][2] }))), logLoss(T.map((r, j) => ({ y: r.slice(0, i + 1).map((q) => q.L), c: M[j][2] })), +s.n, -6, 1)], 300, 270, 'Paths and losses of four methods') + table(['Method', 'w', 'b', 'Loss'], T.map((r, j) => [M[j][1], ...r[i].p.map((v) => (Math.abs(v) > 999 ? 'very large' : f(v, 3))), r[i].L > 999 ? 'very large' : f(r[i].L, 6)])); },
    drag: (s, x, y) => { if (x > 38 && x < 280 && y > 24 && y < 224) { const [xr, yr] = R[s.surf]; s.w = +(xr[0] + ((x - 38) / 242) * (xr[1] - xr[0])).toFixed(1); s.b = +(yr[1] - ((y - 24) / 200) * (yr[1] - yr[0])).toFixed(1); } },
    say: (s, k) => { const i = Math.round((k / N) * +s.n), T = race(s), L = T.map((r) => r[i].L), j = L.indexOf(Math.min(...L)); return k ? `After ${i} steps, the lowest loss belongs to ${M[j][1].toLowerCase()}.${j === 3 ? ' It also tried five learning rates at every step.' : ''}` : 'All four start at the same place. Press Play, or drag on the map to move the start.'; },
  },
  '5-batch': {
    title: 'How much data for each update?', ms: 220, steps: () => FR + 1,
    controls: [{ k: 'B', type: 'select', label: 'Batch size B', v: '1', opts: [['1', '1 (stochastic)'], ['2', '2'], ['4', '4'], ['8', '8'], ['24', '24 (full batch)']] }, { k: 'eta', type: 'range', label: 'Learning rate η', min: 0.02, max: 0.6, step: 0.02, v: 0.2, f: (v) => f(v) }, { k: 'seed', type: 'range', label: 'Shuffle', min: 1, max: 9, v: 3 }],
    draw: (s, k) => { const T = mini(+s.B, s.eta, s.seed), seen = (k / FR) * EP * LINE.length, U = T.filter((q) => q.seen <= seen + 1e-9), c = U.at(-1)!, P = plot(38, 24, 242, 200, [-2, 2], [-5, 5], { xl: 'x', yl: 'data and current line', xt: [[-2, '−2'], [0, '0'], [2, '2']], yt: [[-5, '−5'], [0, '0'], [5, '5']] });
      const LP = plot(46, 24, 234, 200, [0, EP], [0, 5], { xl: 'epochs', yl: 'loss on all the data', xt: range(EP / 2 + 1).map((i) => [2 * i, String(2 * i)]), yt: [[0, '0'], [2.5, '2.5'], [5, '5']] });
      return panels(s, [map('line', (p) => mse(p), [-3, 3], [-3, 3], [{ p: U.map((q) => q.p), c: C.q }], 26), LP.axes + LP.curve(U.map((q) => [q.seen / LINE.length, q.L]), C.q) + line(LP.X(0), LP.Y(base), LP.X(EP), LP.Y(base), C.ok, { 'stroke-dasharray': '5 4' })], 300, 270, 'Path and loss of mini-batch gradient descent') + `<details><summary>Show the data</summary>${panels({ ...s, nw: true }, [P.axes + LINE.map((d) => circle(P.X(d.x), P.Y(clamp(d.y, -5, 5)), 4, C.k)).join('') + P.curve([[-2, -2 * c.p[0] + c.p[1]], [2, 2 * c.p[0] + c.p[1]]], C.q)], 300, 270, 'Data and line')}</details>` + stats([['Examples read', String(c.seen)], ['Updates made', String(U.length - 1)], ['Updates per epoch', String(Math.ceil(LINE.length / +s.B))], ['Loss', c.L > 999 ? 'very large' : f(c.L, 3)], ['Lowest possible', f(base, 3)]]); },
    say: (s) => (+s.B === 1 ? 'One example per update: 24 noisy updates per epoch. It gets near the answer fast, then keeps jittering.' : +s.B === 24 ? 'The whole dataset per update: a smooth path, but only one step per epoch.' : `${s.B} examples per update: some of the noise averages out.`) + ' The green line is the best possible loss.',
  },
  '5-schedule': {
    title: 'Lowering the learning rate', ms: 170, steps: () => N + 1, start: N,
    controls: [{ k: 'e0', type: 'range', label: 'Initial rate η₀', min: 0.02, max: 0.5, step: 0.02, v: 0.3, f: (v) => f(v) }, { k: 'k', type: 'range', label: 'Decay k', min: 0.002, max: 0.1, step: 0.002, v: 0.02, f: (v) => f(v, 3) }],
    draw: (s, k) => { const T = sched(s), n = 240, i = Math.round((k / N) * n), P = plot(38, 24, 242, 200, [0, n], [0, s.e0], { xl: 'updates', yl: 'learning rate', xt: [[0, '0'], [120, '120'], [240, '240']], yt: [[0, '0'], [s.e0, f(s.e0)]] });
      const avg = (r: any[]) => { const a = r.slice(Math.max(1, i - 47), i + 1); return a.length ? a.reduce((q, v) => q + v.L, 0) / a.length : r[0].L; };
      return key(SC) + panels(s, [P.axes + T.map((r, j) => P.curve(r.slice(1, i + 1).map((q, t) => [t, q.eta]), SC[j][1])).join(''), logLoss(T.map((r, j) => ({ y: r.slice(0, i + 1).map((q) => Math.max(q.L - base, 1e-6)), c: SC[j][1] })), n, -4, 1, 'updates', 'loss above the best possible')], 300, 270, 'Four schedules') + table(['Schedule', 'η now', 'Average gap, last 48 updates'], T.map((r, j) => [SC[j][0], f(r[i].eta, 4), f(avg(r) - base, 4)])); },
    say: () => 'Stochastic gradient descent, one example at a time. A constant rate keeps bouncing around the minimum. Lowering it lets the noise settle, but lower it too fast and progress stops early.',
  },
} satisfies Record<string, Viz>;
