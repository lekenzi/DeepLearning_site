import { C, circle, clamp, f, g, line, memo, plot, text, type State } from './kit';
import { cam3, film, mid, n2, stage, surface, trail, type P, type Scene } from './motion';
import { SURF, run, type Hyper } from '../lib/optim';
import { TOY, descend, sig } from '../lib/neuron';
import { range, type Mat, type Vec } from '../lib/math';
export interface Runner { id: string; name: string; c: string; h: Hyper }
export interface World { f: (p: Vec) => number; xr: [number, number]; yr: [number, number]; start: Vec; z: (L: number) => number; cap: (p: Vec) => Vec }
const world = (k: string, xr: [number, number], yr: [number, number], start: Vec, pow: number): World => { const S = SURF[k]; let hi = 0; for (const a of xr) for (const b of yr) hi = Math.max(hi, S.f([a, b])); return { f: S.f, xr, yr, start, z: (L) => 1.1 * Math.min(1, L / hi) ** pow - 0.55, cap: (p) => [clamp(p[0], ...xr), clamp(p[1], ...yr)] }; };
export const WORLDS: Record<string, World> = { toy: world('toy', [-6, 6], [-6, 6], [-2, -4], 0.8), valley: world('valley', [-6, 6], [-2.4, 2.4], [-5, 2], 0.5) };
const mesh = memo((k: string, n: number): Mat => { const W = WORLDS[k]; return range(n + 1).map((i) => range(n + 1).map((j) => W.z(W.f([W.xr[0] + (j / n) * (W.xr[1] - W.xr[0]), W.yr[0] + (i / n) * (W.yr[1] - W.yr[0])])))); });
const go = memo((k: string, id: string, h: Hyper, n: number) => run(id, SURF[k], WORLDS[k].start, h, n), 40);
/** Balls rolling on a 3D error surface, one per optimiser, with their loss curves. */
export const race = (s: State, wk: string, R: Runner[], show: string[], u: number, N: number, yaw: number) => {
  const W = WORLDS[wk], flatter = wk === 'valley', pr = cam3(flatter ? (yaw + 0.35) * 0.5 : yaw, flatter ? 1.02 : 0.72, s.nw ? 190 : 235, flatter ? 205 : 188, flatter ? 172 : 165), to = (p: Vec) => { const q = W.cap(p); return pr(((q[0] - W.xr[0]) / (W.xr[1] - W.xr[0])) * 2 - 1, ((q[1] - W.yr[0]) / (W.yr[1] - W.yr[0])) * 2 - 1, W.z(W.f(q)) + 0.03); }, at = u * N; let o = surface(mesh(wk, 22), pr);
  const m = SURF[wk].min, q = to(m); o += circle(n2(q[0]), n2(q[1]), 6, 'none', { stroke: C.ink, 'stroke-width': 2 }) + circle(n2(q[0]), n2(q[1]), 2, C.ink);
  const on = R.filter((r) => show.includes(r.id)), runs = on.map((r) => go(wk, r.id, r.h, N));
  on.forEach((r, i) => { const S = runs[i], n = Math.floor(at), P0: P[] = S.slice(0, n + 1).map((x) => to(x.p) as unknown as P), a = S[Math.min(N, n)].p, b = S[Math.min(N, n + 1)].p, now = to(a.map((v, j) => v + (b[j] - v) * (at - n))); P0.push([now[0], now[1]]); o += trail(P0, C.bg, 5) + trail(P0, r.c, 2.8); o += circle(n2(now[0]), n2(now[1]), 8, r.c, { stroke: C.bg, 'stroke-width': 2 }); });
  const all = runs.flatMap((S) => S.map((x) => x.L)), hi = Math.max(...all, 1e-9) * 1.05, x0 = s.nw ? 56 : 535, y0 = s.nw ? 400 : 50, Q = plot(x0, y0, s.nw ? 290 : 235, 150, [0, N], [0, hi], { xl: 'steps', yl: 'loss', xt: [[0, '0'], [N, String(N)]], yt: [[0, '0'], [hi, f(hi, 1)]] });
  o += Q.axes + on.map((r, i) => Q.curve(range(Math.floor(at) + 1).map((j) => [j, Math.min(hi, runs[i][j].L)] as P), r.c, { 'stroke-width': 2.5 }) + circle(n2(Q.X(at)), n2(Q.Y(Math.min(hi, mid(runs[i].map((x) => x.L), at)))), 4.5, r.c)).join('');
  o += R.map((r, i) => g({ opacity: show.includes(r.id) ? 1 : 0.3 }, circle(x0 + 4 + (i % 2) * 138, y0 + 206 + Math.floor(i / 2) * 26, 6, r.c) + text(x0 + 15 + (i % 2) * 138, y0 + 211 + Math.floor(i / 2) * 26, r.name, { sz: 14, an: 'start' }))).join('');
  return stage(s, s.nw ? 380 : 800, s.nw ? 720 : 372, o, 0, 'Optimisers race down a three-dimensional error surface');
};
const R5: Runner[] = [{ id: 'gd', name: 'Gradient descent', c: C.ink, h: { eta: 1 } }, { id: 'momentum', name: 'Momentum', c: C.a, h: { eta: 1, beta: 0.9 } }, { id: 'nag', name: 'Nesterov', c: C.ok, h: { eta: 1, beta: 0.9 } }];
const SH = [['gd'], ['gd', 'momentum'], ['momentum', 'nag'], ['gd', 'momentum', 'nag']];

/* ---- gradient descent and the curve it fits ---- */
const NG = 160, descent = memo((w: number, b: number, eta: number) => descend(w, b, eta, NG), 6);
export const fit = (s: State, k: number, t: number) => {
  const D = descent(s.w, s.b, s.eta), at = k === 0 ? 0 : k === 1 ? 12 * t : k === 2 ? 12 + (NG - 12) * t : NG, wk = 'toy', W = WORLDS.toy, yaw = -0.55 + (k + t) * 0.22, pr = cam3(yaw, 0.72, s.nw ? 190 : 225, 185, 160), to = (w: number, b: number) => { const q = W.cap([w, b]); return pr(q[0] / 6, q[1] / 6, W.z(W.f(q)) + 0.03); }, n = Math.floor(at), a = D[n], z = D[Math.min(NG, n + 1)], w = a.w + (z.w - a.w) * (at - n), b = a.b + (z.b - a.b) * (at - n), now = to(w, b); let o = surface(mesh(wk, 22), pr);
  const tr: P[] = D.slice(0, n + 1).map((q) => { const p = to(q.w, q.b); return [p[0], p[1]]; }); tr.push([now[0], now[1]]); o += trail(tr, C.bg, 5) + trail(tr, C.ink, 2.8) + circle(n2(now[0]), n2(now[1]), 8.5, C.a, { stroke: C.bg, 'stroke-width': 2 });
  const x0 = s.nw ? 60 : 520, y0 = s.nw ? 390 : 40, Q = plot(x0, y0, s.nw ? 280 : 250, 210, [-1, 4], [0, 1], { xl: 'x', yl: 'output', xt: [[-1, '−1'], [0, '0'], [2, '2'], [4, '4']], yt: [[0, '0'], [0.5, '0.5'], [1, '1']] });
  o += Q.axes + Q.curve(range(61).map((i) => { const x = -1 + (5 * i) / 60; return [x, sig(w * x + b)] as P; }), C.a, { 'stroke-width': 3 }) + TOY.map((p) => line(n2(Q.X(p.x)), n2(Q.Y(p.y)), n2(Q.X(p.x)), n2(Q.Y(sig(w * p.x + b))), C.bad, { 'stroke-width': 3 }) + circle(n2(Q.X(p.x)), n2(Q.Y(p.y)), 6.5, C.q, { stroke: C.bg, 'stroke-width': 1.5 })).join('');
  o += text(x0 - 10, y0 + 268, `w = ${f(w)}   b = ${f(b)}   loss = ${f(W.f([w, b]), 3)}`, { sz: 13, m: 1, an: 'start' });
  return stage(s, s.nw ? 380 : 800, s.nw ? 680 : 372, o, 0, 'A ball rolls down the error surface while the sigmoid curve moves onto the points');
};
export default {
  'f5-race': film({ title: 'Gradient descent, momentum and Nesterov on one surface', src: 'Lecture 5, slides 46, 50, 51 and 55', controls: [{ k: 'w', type: 'select', label: 'Surface', v: 'toy', opts: [['toy', 'One sigmoid neuron (lecture)'], ['valley', 'Long narrow valley']] }], scenes: [[7, (s) => (s.w === 'valley' ? 'Gradient descent looks only at the slope under its feet. It drops into the valley at once, then creeps along the floor.' : 'Gradient descent looks only at the slope under its feet. This ground is so flat that it almost stands still.')], [7, 'Momentum remembers earlier steps, so it gets faster and faster. It can also shoot past the goal and must come back.'], [7, 'Nesterov first looks where the momentum would carry it, then corrects. It overshoots less.'], [6, 'All three together. The curves on the side are their true losses.']] as Scene[], draw: (s, k, t) => race(s, s.w, s.w === 'valley' ? R5.map((r) => ({ ...r, h: { ...r.h, eta: r.id === 'gd' ? 0.9 : 0.4 } })) : R5, SH[k], t, 100, -0.75 + (k + t) * 0.2) }),
};
