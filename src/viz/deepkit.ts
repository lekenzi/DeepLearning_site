/** Shared by the films of the "Going deeper" sections. */
import { C, circle, clamp, plot, text, type Control, type State } from './kit';
import { film, type Scene } from './motion';
export { key } from './opt';
export type XY = [number, number];
type O = Parameters<typeof plot>[6];
export const pl = (xr: XY, yr: XY, o: O = {}) => plot(44, 26, 234, 194, xr, yr, o);
export const dot = (p: ReturnType<typeof plot>, x: number, y: number, c: string, r = 6) => circle(+p.X(x).toFixed(1), +p.Y(y).toFixed(1), r, c, { stroke: C.bg, 'stroke-width': 1.5 });
export const lab = (x: number, y: number, s: string, c: string = C.mut, an: 'start' | 'middle' | 'end' = 'middle') => text(+x.toFixed(1), +y.toFixed(1), s, { sz: 12, c, an });
export const pow = (e: number) => '10' + String(e).replace(/./g, (d) => ({ '-': '⁻' })[d] ?? '⁰¹²³⁴⁵⁶⁷⁸⁹'[+d]);
/** log axis ticks from 10^a to 10^b */
export const decades = (a: number, b: number, by = 1): [number, string][] => { const o: [number, string][] = []; for (let e = a; e <= b; e += by) o.push([e, e === 0 ? '1' : pow(e)]); return o; };
export const lg = (v: number, lo = -12) => Math.max(lo, Math.log10(Math.max(1e-300, v)));
export const slide = (k: string, label: string, min: number, max: number, step: number, v: number, f?: (v: number) => string): Control => ({ k, type: 'range', label, min, max, step, v, f });
export const deep = (o: { title: string; controls?: Control[]; scenes: Scene[] | ((s: State) => Scene[]); draw: (s: State, k: number, t: number) => string }) => film({ ...o, src: 'Not from the lecture. It belongs to the section “Going deeper”.' });
/** Whole frames of a run of n steps, for t in 0..1, with the last bit of the scene held still */
export const at = (t: number, n: number) => Math.min(n, Math.floor(clamp(t / 0.94) * n + 1e-9));
