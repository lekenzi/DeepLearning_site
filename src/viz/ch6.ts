import { C, CAT, circle, clamp, f, memo, panels, plot, stats, table, type Viz } from './kit';
import { key, logLoss, map, type R2 } from './opt';
import { SADDLE, SURF, cosine, ema, lsq, mse, mseGrad, run, sparse, triangular, warmup } from '../lib/optim';
import { rng } from '../lib/rand';
import { range, type Vec } from '../lib/math';
const R: Record<string, [R2, R2]> = { toy: [[-6, 6], [-6, 6]], steep: [[-6, 6], [-6, 6]], valley: [[-6, 6], [-3, 3]] };
const M: [string, string, string][] = [['adagrad', 'AdaGrad', CAT[0]], ['rmsprop', 'RMSProp', CAT[1]], ['adadelta', 'AdaDelta', CAT[2]], ['adam', 'Adam', CAT[3]], ['adamax', 'AdaMax', CAT[4]], ['nadam', 'NAdam', CAT[5]]];
const N = 60;
const runs = memo((surf: string, eta: number, beta: number, n: number) => { const S = SURF[surf]; return M.map(([m]) => run(m, S, S.start, { eta, beta, b1: beta }, n)); });
const go = (s: any) => runs(s.surf, s.eta, s.beta, +s.n);
const SP: [string, string, string][] = [['gd', 'Gradient descent', C.ink], ['momentum', 'Momentum', C.k], ['adagrad', 'AdaGrad', CAT[0]], ['rmsprop', 'RMSProp', CAT[2]], ['adam', 'Adam', CAT[3]]];
const thin = memo((share: number, eta: number) => { const D = sparse(share), S = { f: (p: Vec) => mse(p, D), g: (p: Vec) => mseGrad(p, D) }; return { D, S, T: SP.map(([n]) => run(n, S, [-2, -2], { eta }, 120)) }; });
const rate = (t: number, s: any) => (s.kind === 'exp' ? s.hi * Math.exp(-0.1 * t) : s.kind === 'tri' ? triangular(t, s.T, 0.01, s.hi) : s.kind === 'cos' ? cosine(t, s.T, 0.01, s.hi) : s.kind === 'warm' ? warmup(t, s.T, s.hi) : s.hi);
const ridge = memo((kind: string, hi: number, T: number) => run('gd', SADDLE, [-2, 0.0001], { eta: hi, lr: (t) => rate(t, { kind, hi, T }) }, 150));
export default {
  '6-race': {
    title: 'Race: six adaptive methods', ms: 170, steps: () => N + 1,
    controls: [{ k: 'surf', type: 'select', label: 'Surface', v: 'toy', opts: [['toy', 'Two points, with a plateau'], ['steep', 'Two points, steep valley'], ['valley', 'Long oval valley']] }, { k: 'eta', type: 'range', label: 'Learning rate η (AdaDelta has none)', min: 0.01, max: 1, step: 0.01, v: 0.1, f: (v) => f(v) }, { k: 'beta', type: 'range', label: 'β (β₁ for the Adam family)', min: 0, max: 0.98, step: 0.01, v: 0.9, f: (v) => f(v) }, { k: 'n', type: 'select', label: 'Total steps', v: '120', opts: [['60', '60'], ['120', '120'], ['300', '300']] }, { k: 'hi', type: 'select', label: 'Highlight', v: 'all', opts: [['all', 'All'], ...M.map((m) => [m[0], m[1]] as [string, string])] }],
    draw: (s, k) => { const T = go(s), i = Math.round((k / N) * +s.n), [xr, yr] = R[s.surf], o = (j: number) => (s.hi === 'all' || s.hi === M[j][0] ? 1 : 0.15);
      return key(M.map((m) => [m[1], m[2]])) + panels(s, [map(s.surf, SURF[s.surf].f, xr, yr, T.map((r, j) => ({ p: r.slice(0, i + 1).map((q) => q.p), c: M[j][2], o: o(j) }))), logLoss(T.map((r, j) => ({ y: r.slice(0, i + 1).map((q) => q.L), c: M[j][2], o: o(j) })), +s.n, -6, 1)], 300, 270, 'Paths and losses of six adaptive methods') + table(['Method', 'Rate for w', 'Rate for b', 'Loss'], T.map((r, j) => [M[j][1], ...r[i].rate.map((v) => (v > 999 ? 'very large' : f(v, 3))), f(r[i].L, 6)])); },
    say: (_, k) => (k ? 'The rate is the number that multiplies the gradient, or its running average. It differs between w and b, and changes at every step.' : 'Compare the straight paths with those of chapter 5. These methods look at each direction separately.'),
  },
  '6-sparse': {
    title: 'A feature that is usually zero', ms: 170, steps: () => N + 1,
    controls: [{ k: 'share', type: 'range', label: 'Share of x set to 0', min: 0, max: 0.95, step: 0.05, v: 0.8, f: (v) => `${Math.round(v * 100)}%` }, { k: 'eta', type: 'range', label: 'Learning rate η', min: 0.02, max: 0.5, step: 0.02, v: 0.1, f: (v) => f(v) }],
    draw: (s, k) => { const { D, S, T } = thin(s.share, s.eta), i = 2 * k, a = T[2], top = Math.max(...a[1].rate) || 1, P = plot(42, 24, 238, 200, [0, 120], [0, top], { xl: 'steps', yl: 'AdaGrad’s own learning rates', xt: [[0, '0'], [60, '60'], [120, '120']], yt: [[0, '0'], [top, f(top, 3)]] });
      return key(SP.map((m) => [m[1], m[2]])) + panels(s, [map('sparse' + s.share, S.f, [-3, 4], [-3, 4], T.map((r, j) => ({ p: r.slice(0, i + 1).map((q) => q.p), c: SP[j][2] })), 28), P.axes + [0, 1].map((d) => P.curve(a.slice(1, i + 1).map((q, t) => [t + 1, q.rate[d]]), d ? C.k : C.q)).join('')], 300, 270, 'Paths on sparse data and learning rates') + key([['rate for w, the sparse feature', C.q], ['rate for b, always on', C.k]]) + stats([['Points with x ≠ 0', `${D.filter((d) => d.x).length} of 100`], ['Rate for w', f(a[i].rate[0], 4)], ['Rate for b', f(a[i].rate[1], 4)], ['Best answer', lsq(D).map((v) => f(v)).join(', ')]]); },
    say: () => 'Gradient descent moves up along b first, because w rarely gets a gradient. AdaGrad gives w a larger rate, so both move together. But its rates only ever shrink, and it ends up the slowest.',
  },
  '6-bias': {
    title: 'Why Adam corrects its averages', ms: 200, steps: () => 50, start: 20,
    controls: [{ k: 'b', type: 'range', label: 'β', min: 0, max: 0.99, step: 0.01, v: 0.9, f: (v) => f(v) }, { k: 'noise', type: 'range', label: 'Noise', min: 0, max: 1, step: 0.05, v: 0.3, f: (v) => f(v) }, { k: 'sig', type: 'select', label: 'True signal', v: 'const', opts: [['const', 'Constant 2'], ['wave', 'A slow wave']] }],
    draw: (s, k) => { const r = rng(5), T = range(50).map((i) => (s.sig === 'const' ? 2 : 2 + Math.sin(i / 8))), X = T.map((v) => v + s.noise * r.n()), E = ema(X, s.b), w = s.nw ? 345 : 600, P = plot(36, 24, w - 50, 210, [1, 50], [0, 4], { xl: 'step t', yl: 'value', xt: [[1, '1'], [25, '25'], [50, '50']], yt: [[0, '0'], [2, '2'], [4, '4']] }), L = (a: number[]) => a.slice(0, k + 1).map((v, i) => [i + 1, v] as [number, number]);
      return key([['noisy readings', C.mut], ['plain average m', C.k], ['corrected m̂', C.q]]) + `<svg viewBox="0 0 ${w} 280" style="--w:${w}" role="img" aria-label="Running averages with and without correction">${P.axes}${X.slice(0, k + 1).map((v, i) => circle(P.X(i + 1), P.Y(clamp(v, 0, 4)), 3, C.mut)).join('')}${P.curve(L(E.map((e) => e.raw)), C.k)}${P.curve(L(E.map((e) => e.fixed)), C.q)}</svg>` + stats([['t', String(k + 1)], ['m', f(E[k].raw, 3)], ['1 − βᵗ', f(1 - s.b ** (k + 1), 3)], ['m̂ = m / (1 − βᵗ)', f(E[k].fixed, 3)], ['True value', f(T[k], 3)]]); },
    say: (s, k) => (1 - s.b ** (k + 1) < 0.95 ? 'The plain average starts from 0, so it is still too low. Dividing by 1 − βᵗ fixes that.' : 'By now βᵗ is close to 0, so the correction hardly changes anything.'),
  },
  '6-cycle': {
    title: 'Escaping a saddle point with a changing learning rate', ms: 130, steps: () => 76,
    controls: [{ k: 'kind', type: 'select', label: 'Schedule', v: 'exp', opts: [['exp', 'Exponential decay'], ['tri', 'Cyclical (triangular)'], ['cos', 'Cosine with warm restarts'], ['warm', 'Warm-up, then decay'], ['const', 'Constant']] }, { k: 'hi', type: 'range', label: 'Highest rate', min: 0.05, max: 0.9, step: 0.05, v: 0.5, f: (v) => f(v) }, { k: 'T', type: 'range', label: 'Step size, restart interval or warm-up', min: 5, max: 50, step: 5, v: 20 }],
    draw: (s, k) => { const T = ridge(s.kind, s.hi, s.T), i = 2 * k, c = T[i], P = plot(38, 24, 242, 200, [0, 150], [0, s.hi], { xl: 'steps', yl: 'learning rate', xt: [[0, '0'], [75, '75'], [150, '150']], yt: [[0, '0'], [s.hi, f(s.hi)]] });
      return panels(s, [map('saddle', SADDLE.f, [-2.2, 2.2], [-1.6, 1.6], [{ p: T.slice(0, i + 1).map((q) => q.p), c: C.q }], 30), P.axes + P.curve(range(151).map((t) => [t, rate(t, s)]), C.k, { opacity: 0.35 }) + P.curve(range(i + 1).map((t) => [t, rate(t, s)]), C.k) + circle(P.X(i), P.Y(rate(i, s)), 5, C.k)], 300, 270, 'Gradient descent near a saddle point') + stats([['Step', String(i)], ['η', f(rate(i, s), 3)], ['w', f(c.p[0], 3)], ['b', f(c.p[1], 4)], ['Loss', f(c.L, 4)]]); },
    say: (s, k) => { const T = ridge(s.kind, s.hi, s.T), b = Math.abs(T[2 * k].p[1]); return b > 0.95 ? 'Out of the saddle and into a minimum at b = 1.' : b > 0.1 ? 'It is leaving the saddle.' : k < 6 ? 'The start is almost exactly on the ridge, so the path runs straight into the saddle at (0, 0).' : 'Stuck near the saddle, where the gradient is almost 0. Leaving takes a learning rate that is still large enough.'; },
  },
} satisfies Record<string, Viz>;
