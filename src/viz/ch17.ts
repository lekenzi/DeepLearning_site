import { C, bars, esc, f, memo, mix, panels, plot, rect, stats, table, text, type Viz } from './kit';
import { SRC, TGT, attStep, beam, hier, score, trainAtt } from '../lib/attend';
import { FEEL } from '../lib/rnn';
import { argmax, range } from '../lib/math';
const tr = memo((seed: number) => trainAtt(120, 0.05, seed), 4), bs = memo(beam, 20);
const opt = (a: number, b: number) => range(3).map((i) => [String(a + i), SRC[b + i]] as [string, string]);
const D0 = 'The film starts with a long walk. The actors are amazing. I went on a Tuesday. The ending is boring but the music is great.';
const doc = (t: string) => t.toLowerCase().split(/[.!?]/).map((x) => x.match(/[a-z']+/g) ?? []).filter((x) => x.length).slice(0, 6).map((x) => x.slice(0, 14));
const imp = (w: string) => (w in FEEL ? 0.4 + Math.abs(FEEL[w]) : 0), feel = (w: string) => FEEL[w] ?? 0;
export default {
  '17-beam': {
    title: 'Greedy search and beam search', ms: 1400, start: 1, steps: (s) => bs(s.k, s.a).rounds.length,
    controls: [{ k: 'k', type: 'range', label: 'Beam width k (1 = greedy)', min: 1, max: 4, v: 2 }, { k: 'a', type: 'range', label: 'Length correction α', min: 0, max: 2, step: 0.1, v: 0, f: (v) => v.toFixed(1) }],
    draw: (s, k) => { const B = bs(s.k, s.a), r = B.rounds[Math.min(k, B.rounds.length - 1)], best = r.keep[0]; return table(['Sentence so far', 'Probability', s.a ? 'Score' : 'Log', ''], r.all.slice(0, 8).map((h, i) => [h.w.join(' ').replace(/ ?stop$/, ' ■'), f(Math.exp(h.lp), 4), f(score(h, s.a)), i < s.k ? 'kept' : 'dropped']), 0) + stats([['Best so far', best.w.filter((w) => w !== 'stop').join(' ')], ['Greedy result', bs(1, 0).best.w.slice(0, -1).join(' ')], ['Its probability', f(Math.exp(bs(1, 0).best.lp), 4)]]); },
    say: (s, k) => { const n = bs(s.k, s.a).rounds.length; return k >= n - 1 ? (s.k === 1 ? 'Greedy search took “I”, the most likely first word, and could never go back.' : 'The beam also kept “I’m”, which looked worse at first but led to a more likely sentence.') : 'Extend every kept sentence by every possible next word, and keep the k best. The probabilities of this small decoder are made up.'; },
  },
  '17-attention': {
    title: 'Attention finds the word order by itself', ms: 220, steps: () => 31, start: 30,
    controls: [{ k: 'x', type: 'select', label: 'Subject', v: '0', opts: opt(0, 0) }, { k: 'y', type: 'select', label: 'Object', v: '1', opts: opt(0, 3) }, { k: 'z', type: 'select', label: 'Verb', v: '1', opts: opt(0, 6) }, { k: 's', type: 'select', label: 'Random start', v: '7', opts: [['7', 'A'], ['6', 'B'], ['5', 'C']] }],
    draw: (s, k) => { const T = tr(Number(s.s)), m = T[k * 4].m, x = [+s.x, 3 + +s.y, 6 + +s.z], F = range(3).map((t) => attStep(m, x, t)), true_ = [x[0], x[2], x[1]], c = 66, P = plot(40, 28, 240, 170, [0, 120], [0, 2.4], { yl: 'loss', xl: 'training steps', yt: [[0, '0'], [1, '1'], [2, '2']], xt: [[0, '0'], [60, '60'], [120, '120']] });
      const map = text(190, 16, 'source sentence', { sz: 13, c: C.mut }) + x.map((w, j) => text(92 + j * c + c / 2, 38, SRC[w], { sz: 13 })).join('') + F.map((q, t) => { const w = argmax(q.p); return text(84, 48 + t * c + c / 2 + 1, TGT[w], { sz: 14, an: 'end', b: 1, c: w === true_[t] ? C.ok : C.bad }) + text(84, 48 + t * c + c / 2 + 18, f(q.p[w]), { sz: 12, an: 'end', m: 1, c: C.mut }) + q.a.map((v, j) => rect(92 + j * c, 46 + t * c, c - 2, c - 2, mix(C.a, v, C.soft)) + text(92 + j * c + c / 2 - 1, 46 + t * c + c / 2 + 4, f(v), { sz: 13, m: 1, c: v > 0.55 ? C.bg : C.ink })).join(''); }).join('');
      return panels(s, [map, P.axes + P.curve(T.slice(0, k * 4 + 1).map((q, i) => [i, q.J]), C.q)], 300, 252, 'Attention weights and the loss') + stats([['Translation', F.map((q) => TGT[argmax(q.p)]).join(' ')], ['Correct', true_.map((w) => TGT[w]).join(' ')]]); },
    say: (s, k) => (k < 2 ? 'Before training, attention is spread out and the words are wrong.' : k < 12 ? 'Only the correct words are given in training, never where to look.' : s.s === '7' ? 'For the second word, the model looks at the third source word: Hindi puts the verb at the end.' : 'This start also ends with correct translations, but some weights lie on other words than you would expect. An attention map is a hint, not a proof.'),
  },
  '17-hier': {
    title: 'Attention on two levels', ms: 1300, steps: () => 3, start: 2,
    controls: [{ k: 't', type: 'text', wide: true, label: 'Review (sentences end with a full stop)', v: D0 }, { k: 'k', type: 'range', label: 'Sharpness', min: 0, max: 8, step: 0.5, v: 4, f: (v) => v.toFixed(1) }],
    draw: (s, k) => { const Q = doc(s.t); if (!Q.length) return '<p>Type a sentence.</p>'; const H = hier(Q, imp, feel, s.k); return Q.map((w, i) => `<div class="toks" style="border-left:${k > 0 ? 3 + 22 * H.b[i] : 3}px solid ${k > 0 ? C.k : C.line};padding-left:8px">${w.map((t, j) => `<span class="tok" style="border-color:${C.line};background:${mix(C.a, H.S[i].a[j] * 0.75)}">${esc(t)}</span>`).join('')}</div>`).join('') + (k > 0 ? bars(Q.map((_, i) => ({ l: `sentence ${i + 1}`, v: H.b[i], s: f(H.b[i]), c: C.k })), 1) : '') + (k > 1 ? stats([['P(positive)', f(H.p)], ['Feeling of each sentence', H.S.map((q) => f(q.v, 1)).join(', ')]]) : ''); },
    say: (_, k) => ['Level 1: which words matter in each sentence? Darker means a larger weight.', 'Level 2: which sentences matter in the document? The thicker the bar, the larger the weight.', 'The weighted sum of the sentences is classified. Importance and feeling come from a small word list, not from training.'][k],
  },
} satisfies Record<string, Viz>;
