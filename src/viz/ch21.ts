import { C, bars, calc, circle, f, line, memo, mix, nums, panels, plot, rect, stats, svg, tok, toks, text, type Viz } from './kit';
import { PATCH, bits, energy, exact, nextWord, pH, pV, pairs, stats as moments, train } from '../lib/rbm';
import { rng } from '../lib/rand';
import { range, type Mat } from '../lib/math';
import { signed } from './cells';
const fit = memo((h: number) => train(PATCH, h, 0, 600, 0.4, 2, 20), 8);
const TXT = 'The film was great. The film was slow. The acting was great. The music was a joy. I liked the music. I liked the film a lot. The end was a surprise.';
const gen = (s: any) => { const N = pairs(s.t), r = rng(s.r), w: { w: string; p: [string, number][] }[] = []; let a = '<go>'; for (let i = 0; i < 10; i++) { const q = nextWord(N, a, s.m === 'max' ? null : r.u()); w.push(q); a = q.w; if (a === '■') break; } return w; };
const mat = (s: any): { W: Mat; b: number[]; c: number[] } | null => { const W = String(s.W).split(',').map(nums), b = nums(s.b), c = nums(s.c); return W.length === 3 && W.every((r) => r.length === 2) && b.length === 3 && c.length === 2 && [...W.flat(), ...b, ...c].every((v) => Math.abs(v) <= 20) ? { W, b, c } : null; };
const on = (t: any, n: number) => { const v = String(t).replace(/[^01]/g, '').split('').map(Number); return v.length === n ? v : null; };
export const six = (x: number, y: number, c: number, v: number[], col = C.q) => v.map((p, i) => rect(x + (i % 3) * c, y + Math.floor(i / 3) * c, c - 1.5, c - 1.5, mix(col, p, C.soft), { stroke: C.line })).join('');
export default {
  '21-words': {
    title: 'Write a new review', ms: 900, steps: (s) => gen(s).length, start: 4,
    controls: [{ k: 't', type: 'text', wide: true, label: 'Reviews to learn from', v: TXT }, { k: 'm', type: 'select', label: 'Next word', v: 'roll', opts: [['roll', 'roll the dice'], ['max', 'always the most likely']] }, { k: 'r', type: 'range', label: 'Roll of the dice', min: 1, max: 50, v: 4 }],
    draw: (s, k) => { const G = gen(s), q = G[Math.min(k, G.length - 1)]; return toks(G.slice(0, k + 1).map((x, i) => tok(x.w, C.q, { p: i === k ? 0.4 : 0.08 })).join('')) + bars(q.p.slice(0, 7).map(([w, p]) => ({ l: w, v: p, s: f(p), c: w === q.w ? C.k : C.q })), 1); },
    say: (s, k) => (s.m === 'max' ? 'The most likely word at every step always gives the same review.' : `Each word is drawn with its own probability, like rolling a loaded die. ${k === 0 ? 'Change the roll to get another review.' : 'The bars show how often each word followed the last one.'} (■ is the end.)`),
  },
  '21-rbm': {
    title: 'A small restricted Boltzmann machine',
    controls: [{ k: 'v', type: 'text', label: 'Visible units v (three 0s and 1s)', v: '110' }, { k: 'h', type: 'text', label: 'Hidden units h (two 0s and 1s)', v: '10' }, { k: 'W', type: 'text', wide: true, label: 'W: one row for each visible unit', v: '2 -1, 2 -1, -2 2' }, { k: 'b', type: 'text', label: 'Biases b', v: '-1 -1 0' }, { k: 'c', type: 'text', label: 'Biases c', v: '-1 0' }],
    draw: (s) => { const r = mat(s), v = on(s.v, 3), h = on(s.h, 2); if (!r || !v || !h) return '<p>v needs 3 values of 0 or 1, h needs 2. W needs 3 rows of 2 numbers, b 3 numbers and c 2.</p>'; const E = energy(r, v, h), X = exact(r), V = [50, 150, 250], H = [95, 205], P = Math.exp(-E - X.logZ), m = Math.max(...X.p);
      const net = V.map((x, i) => H.map((y, j) => line(x, 176, y, 56, r.W[i][j] > 0 ? C.ok : C.bad, { 'stroke-width': 0.6 + 1.6 * Math.min(3, Math.abs(r.W[i][j])), opacity: v[i] && h[j] ? 1 : 0.22 })).join('')).join('') + H.map((y, j) => circle(y, 40, 18, h[j] ? mix(C.k, 0.55) : C.soft, { stroke: C.ink }) + text(y, 45, h[j], { sz: 15, m: 1 }) + text(y, 14, `P(h${'₁₂'[j]}=1|v) = ${f(pH(r, v)[j])}`, { sz: 12, c: C.mut })).join('') + V.map((x, i) => circle(x, 192, 18, v[i] ? mix(C.q, 0.45) : C.soft, { stroke: C.ink }) + text(x, 197, v[i], { sz: 15, m: 1 }) + text(x, 230, f(pV(r, h)[i]), { sz: 12, m: 1, c: C.mut })).join('') + text(150, 248, 'P(v = 1 | h)', { sz: 12, c: C.mut });
      return panels(s, [net, text(4, 14, 'P(v), hidden units summed out', { sz: 13, an: 'start', c: C.mut }) + X.V.map((q, i) => text(40, 38 + i * 26, q.join(''), { sz: 13, an: 'end', m: 1 }) + rect(48, 26 + i * 26, (170 * X.p[i]) / m + 0.5, 17, q.join('') === v.join('') ? C.k : C.q) + text(226, 38 + i * 26, f(X.p[i], 3), { sz: 13, an: 'start', m: 1 })).join('')], 300, 254, 'Restricted Boltzmann machine') + calc([`energy  E(v,h) = ${f(E)}`, `P(v,h) = exp(${f(-E)}) / Z = ${f(P, 4)}     Z = ${f(Math.exp(X.logZ), 1)}`]); },
    say: () => 'Low energy means high probability. Only edges between two active units count: green ones lower the energy, red ones raise it.',
  },
  '21-learn': {
    title: 'Learning five tiny pictures', ms: 250, steps: () => 31, start: 30,
    controls: [{ k: 'h', type: 'range', label: 'Hidden units', min: 1, max: 6, v: 4 }],
    draw: (s, k) => { const T = fit(s.h), { m, L } = T[k], X = exact(m), D = moments(m, PATCH).W, N = moments(m, X.V, X.p).W, top = X.p.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]).slice(0, 5), P = plot(44, 26, 240, 150, [0, 600], [-4.6, -1.2], { yl: 'mean ln P(v)', xl: 'training steps', yt: [[-4, '−4'], [-3, '−3'], [-1.609, '−1.61']], xt: [[0, '0'], [300, '300'], [600, '600']] });
      return panels(s, [P.axes + line(P.X(0), P.Y(Math.log(0.2)), P.X(600), P.Y(Math.log(0.2)), C.ok, { 'stroke-dasharray': '5 4' }) + P.curve(T.slice(0, k + 1).map((q, i) => [i * 20, q.L]), C.q), text(4, 14, 'training pictures', { sz: 13, an: 'start', c: C.mut }) + PATCH.map((v, i) => six(4 + i * 58, 22, 16, v)).join('') + text(4, 82, 'most likely under the model', { sz: 13, an: 'start', c: C.mut }) + top.map(([p, i], j) => six(4 + j * 58, 90, 16, X.V[i], C.k) + text(28 + j * 58, 140, f(p), { sz: 12, m: 1 })).join('') + text(4, 166, 'data − model, for each weight', { sz: 13, an: 'start', c: C.mut }) + signed(4, 174, 72, D[0].map((_, j) => D.map((r, i) => r[j] - N[i][j])), 0.3)], 300, 246, 'Training curve and most likely pictures') + stats([['Mean ln P(v)', f(L)], ['Best possible', f(Math.log(0.2))], ['Hidden units', String(s.h)]]); },
    say: (s, k) => (k === 0 ? 'At the start, all 64 pictures are about equally likely.' : s.h < 3 ? 'With so few hidden units, the model can’t give all five pictures a high probability.' : k < 12 ? 'Each step lowers the energy of the training pictures and raises it for what the model likes itself.' : 'Data and model agree more and more, so the gradient gets small.') + ' The network is so small that the sum over all pictures can be computed exactly.',
  },
} satisfies Record<string, Viz>;
