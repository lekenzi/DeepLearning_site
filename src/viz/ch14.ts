import { C, bars, f, g, memo, panels, stats, svg, text, type Viz } from './kit';
import { CLASSES, FNAME, N, STYLES, dataset, dream, forward, gram, feats, occlude, picture, saliency, topPatches, transfer, type Mode } from '../lib/look';
import { NET } from '../lib/look-weights';
import { range, type Mat } from '../lib/math';
import { rng } from '../lib/rand';
import { frame, pic, signed } from './cells';
const shot = memo((c: number, n: number) => { const r = rng(100 + n * 7 + c); return picture(c, r); }, 40), P = (x: Mat) => forward(NET, x).p;
const data = memo(() => dataset(200, 41), 1), tops = memo((l: 1 | 2, k: number) => topPatches(NET, l, k, data(), 8), 20);
const occ = memo((c: number, n: number, k: number, grey: number) => occlude(NET, shot(c, n), c, k, grey), 20);
const start = (s: any): Mat => (s.x === 'zero' ? range(N).map(() => Array(N).fill(0)) : s.x === 'noise' ? (() => { const r = rng(6); return range(N).map(() => range(N).map(() => 0.4 * r.u())); })() : shot(Number(s.x), 1));
const dr = memo((x: string, c: number, lam: number) => dream(NET, start({ x }), c, lam, 0.03, 40, isNaN(Number(x)) ? undefined : start({ x })), 12);
const tr = memo((st: string, a: number, b: number) => transfer(STYLES[st].x, a, b, 120), 10);
const pics = CLASSES.map((c, i) => [String(i), c] as [string, string]);
const pbars = (p: number[], hi: number) => bars(p.map((v, i) => ({ l: CLASSES[i], v, s: f(v, 3), c: i === hi ? C.ok : C.mut })), 1);
export default {
  '14-filters': {
    title: 'What does a filter look for?', ms: 900, steps: (s) => (s.l === '1' ? 6 : 8),
    controls: [{ k: 'l', type: 'select', label: 'Layer', v: '1', opts: [['1', 'First layer (6 filters)'], ['2', 'Second layer (8 filters)']] }],
    draw: (s, k) => { const l = Number(s.l) as 1 | 2, T = tops(l, k), q = s.nw ? 82 : 76, n = s.nw ? 4 : 8; return (l === 1 ? svg(s.nw ? 345 : 608, 170, text(0, 16, `the nine weights of filter ${k + 1}`, { sz: 13, an: 'start', c: C.mut }) + g({ transform: 'translate(0 26)' }, signed(0, 0, 140, NET.K1[k])), 'Weights of the filter') + `<p class="key"><span><i style="background:${C.q}"></i>positive weight</span><span><i style="background:${C.bad}"></i>negative weight</span></p>` : '') + svg(q * n, 24 + q * (8 / n), text(0, 14, 'patches that excite it most, out of 200 pictures', { sz: 13, an: 'start', c: C.mut }) + T.map((t, i) => pic((i % n) * q, 24 + Math.floor(i / n) * q, q - 8, t.patch)).join(''), 'Patches with the highest activation') + stats([['Highest activation', f(T[0].v)], ['Size of the patch', l === 1 ? '3 × 3' : '5 × 5']]); },
    say: (s) => (s.l === '1' ? 'In the first layer, the weights act on pixels, so the filter itself is a picture of what it looks for.' : 'In the second layer the weights act on feature maps, not on pixels. So we look at the patches instead.'),
  },
  '14-occlusion': {
    title: 'Cover a part of the picture', ms: 120, start: 30,
    steps: (s) => (N - s.k + 1) ** 2,
    controls: [{ k: 'c', type: 'select', label: 'Picture', v: '2', opts: pics }, { k: 'n', type: 'range', label: 'Example', min: 1, max: 6, v: 2 }, { k: 'k', type: 'range', label: 'Size of the patch', min: 1, max: 5, v: 3 }, { k: 'g', type: 'range', label: 'Grey level', min: 0, max: 1, step: 0.1, v: 0.5, f: (v) => v.toFixed(1) }],
    draw: (s, k) => { const c = Number(s.c), x = shot(c, s.n), O = occ(c, s.n, s.k, s.g), m = O.length, i = Math.floor(k / m), j = k % m, y = x.map((r, a) => r.map((v, b) => (a >= i && a < i + s.k && b >= j && b < j + s.k ? s.g : v))), z = 200 / N, full = P(x)[c], D = O.map((r) => r.map((v) => v - full)), q = 200 / m;
      return panels(s, [text(0, 16, 'picture with the patch', { sz: 13, an: 'start', c: C.mut }) + pic(0, 26, 200, y) + frame(j * z, 26 + i * z, s.k * z, s.k * z, C.k), text(0, 16, `change of P(${CLASSES[c]})`, { sz: 13, an: 'start', c: C.mut }) + signed(0, 26, 200, D, Math.max(0.05, ...D.flat().map(Math.abs)), k === m * m - 1 ? undefined : k + 1) + frame(j * q, 26 + i * q, q, q, C.k)], 230, 236, 'Occlusion experiment') + stats([['Without the patch', f(full, 3)], ['With the patch here', f(O[i][j], 3)]]); },
    say: () => 'Each cell on the right belongs to one position of the patch. Red: the probability falls when this part is hidden, so the network needs it.',
  },
  '14-gradient': {
    title: 'Three ways to send a score back to the pixels', ms: 1000, steps: () => 4, start: 3,
    controls: [{ k: 'c', type: 'select', label: 'Picture', v: '3', opts: pics }, { k: 'n', type: 'range', label: 'Example', min: 1, max: 6, v: 1 }, { k: 't', type: 'select', label: 'Score of', v: '3', opts: pics }],
    draw: (s, k) => { const x = shot(Number(s.c), s.n), t = Number(s.t), M = (['plain', 'deconv', 'guided'] as Mode[]).map((m) => saliency(NET, x, t, m)), w = s.nw ? 160 : 150, T = ['picture', 'backpropagation', 'deconvolution', 'guided backprop.'], one = (i: number) => text(0, 16, T[i], { sz: 13, an: 'start', c: C.mut }) + (i === 0 ? pic(0, 24, w, x) : signed(0, 24, w, M[i - 1])); const W = s.nw ? 345 : 660;
      return svg(W, s.nw ? 400 : 180, range(k + 1).map((i) => g({ transform: s.nw ? `translate(${(i % 2) * 180} ${Math.floor(i / 2) * 200})` : `translate(${i * 170} 0)` }, one(i))).join(''), 'Picture and three gradient maps') + `<p class="key"><span><i style="background:${C.q}"></i>a stronger pixel raises the score</span><span><i style="background:${C.bad}"></i>a stronger pixel lowers it</span></p>` + pbars(P(x), t); },
    say: (s, k) => ['The picture goes forward through the trained network.', 'The gradient of the score with respect to every pixel. At a ReLU it is blocked where the input was negative.', 'Deconvolution blocks something else: every negative gradient, whatever the input was.', 'Guided backpropagation blocks both. The map is cleaner, but it is no longer the true gradient.'][k],
  },
  '14-dream': {
    title: 'Change the picture, not the weights', ms: 200, steps: () => 41, start: 40,
    controls: [{ k: 'x', type: 'select', label: 'Start with', v: 'zero', opts: [['zero', 'an empty picture'], ['noise', 'noise'], ...pics.map(([k, v]) => [k, `picture: ${v}`] as [string, string])] }, { k: 'c', type: 'select', label: 'Raise the score of', v: '3', opts: pics }, { k: 'l', type: 'range', label: 'Penalty λ for changes', min: 0, max: 3, step: 0.1, v: 0.5, f: (v) => v.toFixed(1) }],
    draw: (s, k) => { const o = dr(s.x, Number(s.c), s.l), x = o[k].x, D = x.map((r, i) => r.map((v, j) => v - o[0].x[i][j])); return panels(s, [text(0, 16, 'picture now', { sz: 13, an: 'start', c: C.mut }) + pic(0, 26, 200, x), text(0, 16, 'all changes so far', { sz: 13, an: 'start', c: C.mut }) + signed(0, 26, 200, D, 1)], 230, 236, 'Picture optimised for a class') + pbars(o[k].f, Number(s.c)) + stats([['Largest change of a pixel', f(Math.max(...D.flat().map(Math.abs)))]]); },
    say: (s, k) => (k === 0 ? 'The weights stay fixed. Every step moves the pixels a little in the direction that raises the score.' : isNaN(Number(s.x)) ? 'The picture shows what the network associates with the class.' : s.x === s.c ? 'The picture becomes an exaggerated version of its class, as in Deep Dream.' : 'The network now sees another class. This is how a network can be fooled.'),
  },
  '14-style': {
    title: 'Content from one picture, style from another', ms: 160, steps: () => 31, start: 30,
    controls: [{ k: 's', type: 'select', label: 'Style', v: 'd', opts: Object.entries(STYLES).map(([k, v]) => [k, v.name] as [string, string]) }, { k: 'a', type: 'range', label: 'Weight of the content α', min: 0, max: 20, step: 0.5, v: 6, f: (v) => v.toFixed(1) }, { k: 'b', type: 'range', label: 'Weight of the style β', min: 0, max: 20, step: 0.5, v: 8, f: (v) => v.toFixed(1) }],
    draw: (s, k) => { const o = tr(s.s, s.a, s.b)[k * 4], A = gram(feats(STYLES[s.s].x)), m = Math.max(...A.flat(), ...o.G.flat()), lab = (x: number) => FNAME.map((t, i) => text(x + i * 18 + 9, 128, t === 'bright' ? '●' : t, { sz: 12, c: C.mut })).join('');
      return panels(s, [text(0, 16, 'style picture and its Gram matrix', { sz: 12, an: 'start', c: C.mut }) + pic(0, 26, 88, STYLES[s.s].x) + signed(104, 26, 90, A, m) + lab(104), text(0, 16, 'new picture', { sz: 13, an: 'start', c: C.mut }) + pic(0, 26, 190, o.x), text(0, 16, 'its Gram matrix', { sz: 13, an: 'start', c: C.mut }) + signed(0, 26, 90, o.G, m) + lab(0)], 205, 226, 'Style transfer in miniature') + stats([['Content loss', f(o.Lc, 4)], ['Style loss', f(o.Ls, 4)]]); },
    say: (s, k) => (k === 0 ? 'We start with noise. The content picture is a bright disc. Its brightness is the content target.' : 'The picture keeps the disc and takes over the pattern. The Gram matrix says how strongly two filters fire at the same places, but not where.'),
  },
} satisfies Record<string, Viz>;
