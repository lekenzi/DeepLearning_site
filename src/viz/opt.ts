/** Shared drawing for the optimiser chapters. */
import { C, circle, clamp, heat, plot, text } from './kit';
import { range, type Vec } from '../lib/math';
export type R2 = [number, number];
const tick = (r: R2): [number, string][] => [r[0], (r[0] + r[1]) / 2, r[1]].map((v) => [v, String(+v.toFixed(1)).replace('-', '−')]);
export const axes = (xr: R2, yr: R2, xl = 'w', yl = 'b up, w across. Darker is worse') => plot(38, 24, 242, 200, xr, yr, { xl, yl, xt: tick(xr), yt: tick(yr) });
/** Loss as a heat map plus one trail per run. */
const heats = new Map<string, string>();
export function map(id: string, f: (p: Vec) => number, xr: R2, yr: R2, trails: { p: Vec[]; c: string; o?: number; dot?: boolean }[], n = 30, yl?: string) {
  const A = axes(xr, yr, 'w', yl); const hk = [id, xr, yr, n].join(); let bg = heats.get(hk);
  if (!bg) { let hi = 0; for (const a of xr) for (const b of yr) hi = Math.max(hi, f([a, b])); bg = heat(38, 24, 242, 200, n, xr, yr, (a, b) => ({ p: Math.sqrt(Math.max(0, f([a, b])) / hi) * 0.7, c: C.mut })); if (heats.size > 30) heats.clear(); heats.set(hk, bg); }
  const cl = (p: Vec): R2 => [clamp(p[0], ...xr), clamp(p[1], ...yr)];
  return bg + A.axes + trails.map((t) => A.curve(t.p.map(cl), t.c, { opacity: t.o ?? 1, 'stroke-width': 2 })).join('') + trails.filter((t) => t.p.length).map((t) => { const q = cl(t.p.at(-1)!); return circle(A.X(q[0]), A.Y(q[1]), 5.5, t.c, { opacity: t.o ?? 1, stroke: C.bg, 'stroke-width': 1.5 }); }).join('');
}
/** Loss curves on a log scale, from 10^lo to 10^hi. */
export function logLoss(L: { y: number[]; c: string; o?: number }[], n: number, lo = -5, hi = 0, xl = 'steps', yl = 'loss (each line is 10 times lower)') {
  const P = plot(46, 24, 234, 200, [0, n], [lo, hi], { xl, yl, xt: [[0, '0'], [n, String(n)]], yt: range(hi - lo + 1).map((i) => [lo + i, pow10(lo + i)] as [number, string]) });
  return P.axes + L.map((l) => P.curve(l.y.map((v, i) => [(i / Math.max(1, l.y.length - 1)) * (l.y.length - 1), Math.log10(Math.max(v, 1e-12))]), l.c, { opacity: l.o ?? 1, 'stroke-width': 2 })).join('');
}
export const pow10 = (e: number) => (e === 0 ? '1' : e === 1 ? '10' : '10' + String(e).replace(/./g, (d) => ({ '-': '⁻' })[d] ?? '⁰¹²³⁴⁵⁶⁷⁸⁹'[+d]));
export const key = (r: [string, string][]) => `<p class="key">${r.map(([l, c]) => `<span><i style="background:${c}"></i>${l}</span>`).join('')}</p>`;
export const note = (x: number, y: number, s: string) => text(x, y, s, { sz: 12, c: C.mut });
