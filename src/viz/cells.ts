/** Pictures and signed maps made of square cells, shared by the chapters on images. */
import { C, mix, rect } from './kit';
import type { Mat } from '../lib/math';
/** Grey picture, values 0..1. Bright values are drawn in the ink colour. */
export const pic = (x: number, y: number, size: number, M: Mat) => { const c = size / M[0].length; return rect(x, y, size, c * M.length, C.soft) + M.map((r, i) => r.map((v, j) => (v > 0.02 ? rect(+(x + j * c).toFixed(2), +(y + i * c).toFixed(2), +(c + 0.3).toFixed(2), +(c + 0.3).toFixed(2), mix(C.ink, v, C.soft)) : '')).join('')).join(''); };
/** Signed map: blue above zero, red below, scaled by `m`. */
export const signed = (x: number, y: number, size: number, M: Mat, m?: number, only?: number) => { const c = size / Math.max(M[0].length, M.length), top = m ?? Math.max(1e-9, ...M.flat().map(Math.abs)); let k = 0; return rect(x, y, c * M[0].length, c * M.length, C.soft) + M.map((r, i) => r.map((v, j) => (k++ < (only ?? Infinity) && Math.abs(v) > top * 0.02 ? rect(+(x + j * c).toFixed(2), +(y + i * c).toFixed(2), +(c - 0.6).toFixed(2), +(c - 0.6).toFixed(2), mix(v > 0 ? C.q : C.bad, Math.abs(v) / top, C.soft)) : '')).join('')).join(''); };
export const frame = (x: number, y: number, w: number, h: number, c: string, a = {}) => rect(x, y, w, h, 'none', { stroke: c, 'stroke-width': 2.5, ...a });
