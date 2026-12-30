import { C, circle, f, line, mix, rect, svg, text, type State, type Viz } from './kit';
import { forward, gauss, initNet, loss, range, rng, sum, trainStep, type Net } from '../lib/math';
const N = 24, EVERY = 40;
function points(kind: string) { const r = rng(7); return range(48).map((i) => { const c = i % 2, u = r() * 2 * Math.PI, q = i % 4 < 2 ? 1 : -1; const p = kind === 'ring' ? [Math.cos(u) * (c ? 1.45 : 0.45) + gauss(r) * 0.12, Math.sin(u) * (c ? 1.45 : 0.45) + gauss(r) * 0.12] : [q + gauss(r) * 0.28, (c ? -q : q) + gauss(r) * 0.28]; return { p: p.map((v) => Math.max(-1.9, Math.min(1.9, v))), c }; }); }
const cache = new Map<string, { pts: ReturnType<typeof points>; nets: Net[]; L: number[] }>();
function run(s: State) {
  const key = `${s.d}|${s.h}|${s.eta}`; let o = cache.get(key);
  if (!o) { const pts = points(s.d), X = pts.map((q) => q.p), Y = pts.map((q) => (q.c ? [0, 1] : [1, 0])); let n = initNet([2, s.h, 2], 'tanh', 5); const nets = [n]; for (let i = 0; i < N; i++) { for (let e = 0; e < EVERY; e++) n = trainStep(n, X, Y, s.eta); nets.push(n); } o = { pts, nets, L: nets.map((m) => sum(X.map((x, i) => loss(m, x, Y[i]))) / X.length) }; cache.set(key, o); }
  return o;
}
export default {
  'home-learn': {
    title: 'A network learning to separate two groups', ms: 260, start: N, steps: () => N + 1,
    controls: [{ k: 'd', type: 'select', label: 'Data', v: 'xor', opts: [['xor', 'Four corners (XOR)'], ['ring', 'Ring around a centre']] }, { k: 'h', type: 'range', label: 'Hidden neurons', min: 1, max: 8, v: 5 }, { k: 'eta', type: 'range', label: 'Learning rate', min: 0.05, max: 1, step: 0.05, v: 0.3, f: (v) => f(v) }],
    draw: (s, k) => { const { pts, nets, L } = run(s), G = 28, S = 300 / G, X = (v: number) => 10 + ((v + 2) / 4) * 300, Y = (v: number) => 310 - ((v + 2) / 4) * 300, M = Math.max(...L); const ok = pts.filter((q) => +(forward(nets[k], q.p).yhat[1] > 0.5) === q.c).length;
      const x = s.nw ? 10 : 340, cap = (i: number, a: string, b: string | number) => (s.nw ? text(x + i * 105, 336, a, { an: 'start', sz: 13, c: C.mut }) + text(x + i * 105, 362, b, { an: 'start', m: 1, sz: 18 }) : text(x, 40 + i * 60, a, { an: 'start', sz: 13, c: C.mut }) + text(x, 66 + i * 60, b, { an: 'start', m: 1, sz: 22 }));
      return svg(s.nw ? 330 : 560, s.nw ? 372 : 320, range(G * G).map((i) => { const c = i % G, r = Math.floor(i / G), p = forward(nets[k], [-2 + ((c + 0.5) / G) * 4, 2 - ((r + 0.5) / G) * 4]).yhat[1]; return rect(+(10 + c * S).toFixed(1), +(10 + r * S).toFixed(1), S + 0.4, S + 0.4, p > 0.5 ? mix(C.k, (p - 0.5) * 0.9) : mix(C.q, (0.5 - p) * 0.9)); }).join('') + pts.map((q) => circle(+X(q.p[0]).toFixed(1), +Y(q.p[1]).toFixed(1), 5, q.c ? C.k : C.q, { stroke: C.bg, 'stroke-width': 1.5 })).join('') + cap(0, 'training rounds', k * EVERY) + cap(1, 'average loss', f(L[k], 3)) + cap(2, 'points correct', `${ok}/${pts.length}`) + (s.nw ? '' : line(340, 300, 540, 300, C.line) + L.slice(0, k + 1).map((v, i) => rect(340 + i * 8, 300 - (v / M) * 88, 6, (v / M) * 88, i === k ? C.a : mix(C.a, 0.4))).join('')), 'Decision regions of a small network during training'); },
    say: (s, k) => (k === 0 ? 'Random weights: the split is meaningless.' : s.h < 3 && k === N ? 'Too few hidden neurons to bend the boundary around the data.' : 'Backpropagation works out how each weight should change. The colours show what the network currently believes.'),
  },
} satisfies Record<string, Viz>;
