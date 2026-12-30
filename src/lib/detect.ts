/** Boxes: overlap, non-maximum suppression, RoI pooling, anchors, YOLO targets and average precision (chapter 13). */
import { range, sum, type Mat, type Vec } from './math';
/** x, y is the top left corner. */
export type Box = [number, number, number, number];
export const inter = (a: Box, b: Box) => Math.max(0, Math.min(a[0] + a[2], b[0] + b[2]) - Math.max(a[0], b[0])) * Math.max(0, Math.min(a[1] + a[3], b[1] + b[3]) - Math.max(a[1], b[1]));
export const iou = (a: Box, b: Box) => { const i = inter(a, b); return i / (a[2] * a[3] + b[2] * b[3] - i); };
/** Greedy: keep the best box, drop the ones that overlap it too much, repeat. Returns one entry per kept box. */
export function nms(B: Box[], s: Vec, thr: number) { let left = range(B.length).sort((a, b) => s[b] - s[a]); const steps: { keep: number; drop: number[] }[] = []; while (left.length) { const k = left[0], drop = left.slice(1).filter((j) => iou(B[k], B[j]) > thr); steps.push({ keep: k, drop }); left = left.slice(1).filter((j) => !drop.includes(j)); } return steps; }
/** Max-pool a region of a feature map to k x k. Bin edges are rounded outwards, so that every bin has at least one cell. */
export function roiPool(M: Mat, r: Box, k: number) { const cut = (o: number, n: number, i: number): [number, number] => [o + Math.floor((i * n) / k), o + Math.ceil(((i + 1) * n) / k)]; return range(k).map((i) => range(k).map((j) => { const [y0, y1] = cut(r[1], r[3], i), [x0, x1] = cut(r[0], r[2], j); let v = -Infinity; for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) v = Math.max(v, M[y][x]); return { v, bin: [x0, y0, x1 - x0, y1 - y0] as Box }; })); }
/** Area scale^2 and ratio height / width. */
export const anchors = (cx: number, cy: number, scales: Vec, ratios: Vec): Box[] => scales.flatMap((s) => ratios.map((r) => { const w = s / Math.sqrt(r), h = s * Math.sqrt(r); return [cx - w / 2, cy - h / 2, w, h] as Box; }));
/** The four regression targets of R-CNN: shifts in units of the box, and logarithms of the size ratios. */
export const encode = (p: Box, g: Box): Vec => [(g[0] + g[2] / 2 - p[0] - p[2] / 2) / p[2], (g[1] + g[3] / 2 - p[1] - p[3] / 2) / p[3], Math.log(g[2] / p[2]), Math.log(g[3] / p[3])];
export const decode = (p: Box, t: Vec): Box => { const w = p[2] * Math.exp(t[2]), h = p[3] * Math.exp(t[3]); return [p[0] + p[2] / 2 + t[0] * p[2] - w / 2, p[1] + p[3] / 2 + t[1] * p[3] - h / 2, w, h]; };
/** Which cell is responsible, and what it should predict. Box in 0..1 of the image. */
export const yoloTarget = (b: Box, S: number) => { const cx = b[0] + b[2] / 2, cy = b[1] + b[3] / 2, col = Math.min(S - 1, Math.floor(cx * S)), row = Math.min(S - 1, Math.floor(cy * S)); return { row, col, t: [cx * S - col, cy * S - row, b[2], b[3]] as Vec }; };
export const yoloLoss = (t: Vec, p: Vec, c: number) => [(t[0] - p[0]) ** 2, (t[1] - p[1]) ** 2, (Math.sqrt(t[2]) - Math.sqrt(p[2])) ** 2, (Math.sqrt(t[3]) - Math.sqrt(p[3])) ** 2, (1 - c) ** 2];
/** Average precision as the area under the precision-recall curve, with precision made non-increasing. Input: is each detection, best first, correct? */
export function ap(hit: boolean[], total: number) { let tp = 0; const pr = hit.map((h, i) => { tp += +h; return { p: tp / (i + 1), r: tp / total }; }), env = pr.map((_, i) => Math.max(...pr.slice(i).map((q) => q.p))); return { pr, ap: sum(pr.map((q, i) => (q.r - (i ? pr[i - 1].r : 0)) * env[i])) }; }
/** Size of the region that one output unit sees, for layers of (kernel, stride). */
export const receptive = (L: [number, number][]) => { let r = 1, j = 1; return L.map(([f, s]) => { r += (f - 1) * j; j *= s; return r; }); };
