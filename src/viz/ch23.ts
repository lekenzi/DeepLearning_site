import { C, CAT, arrow, calc, circle, f, line, memo, panels, plot, stats, svg, text, type Viz } from './kit';
import { DATA2, encode, gauss, klStd, out, reparam, trainVae } from '../lib/gen';
import { rng } from '../lib/rand';
import { range } from '../lib/math';
const BETA = [0, 0.3, 1, 4, 20], fit = memo((b: number) => trainVae(b), 6), DATA = DATA2();
const Zs = (() => { const r = rng(9); return range(150).map(() => [r.n(), r.n()]); })();
const ax = (x: number, y: number, c: number, m: number, t: string) => { const P = plot(x, y, c, c, [-m, m], [-m, m], {}); return { ...P, base: P.axes + line(P.X(0), P.Y(-m), P.X(0), P.Y(m), C.line) + line(P.X(-m), P.Y(0), P.X(m), P.Y(0), C.line) + text(x + c / 2, y - 8, t, { sz: 13, b: 1 }) }; };
const clip = (P: any, m: number, p: number[], r: number, c: string, a = {}) => (Math.abs(p[0]) < m && Math.abs(p[1]) < m ? circle(P.X(p[0]), P.Y(p[1]), r, c, a) : '');
export default {
  '23-ring': {
    title: 'A simple function turns a cloud into a ring', ms: 60, steps: () => 21, start: 20,
    controls: [{ k: 'n', type: 'range', label: 'Points', min: 50, max: 600, step: 50, v: 300 }, { k: 'a', type: 'range', label: 'Divide z by', min: 3, max: 30, v: 10 }],
    draw: (s, k) => { const r = rng(4), P = ax(24, 28, 250, 3.2, k === 0 ? 'z, drawn from N(0, I)' : k < 20 ? 'on the way' : 'f(z)'); return svg(300, 292, P.base + range(s.n).map(() => { const z = [r.n(), r.n()], q = Math.hypot(...z), t = k / 20, c = z.map((v) => (1 - t) * v + t * (v / s.a + v / q)); return clip(P, 3.2, c, 2.4, C.q, { opacity: 0.6 }); }).join(''), 'Points of a normal distribution and their images'); },
    say: () => 'f(z) = z/10 + z/‖z‖. The second part puts every point on the unit circle, the first one spreads them a little.',
  },
  '23-kl': {
    title: 'How far is Q from the standard normal?',
    controls: [{ k: 'm', type: 'range', label: 'Mean µ', min: -3, max: 3, step: 0.1, v: 1, f: (v) => v.toFixed(1) }, { k: 's', type: 'range', label: 'Standard deviation σ', min: 0.1, max: 3, step: 0.1, v: 0.5, f: (v) => v.toFixed(1) }],
    draw: (s) => { const w = s.nw ? 345 : 610, P = plot(40, 20, w - 60, 170, [-5, 5], [0, 1.2], { yt: [[0, '0'], [0.5, '0.5'], [1, '1']], xt: [[-4, '−4'], [0, '0'], [4, '4']] }), X = range(201).map((i) => -5 + i * 0.05), v = s.s ** 2; return svg(w, 216, P.axes + P.curve(X.map((x) => [x, gauss(x, 0, 1)]), C.k) + P.curve(X.map((x) => [x, Math.min(1.2, gauss(x, s.m, s.s))]), C.q), 'Two normal densities') + `<p class="key"><span><i style="background:${C.q}"></i>Q = N(µ, σ²)</span><span><i style="background:${C.k}"></i>N(0, 1)</span></p>` + calc([`KL = ½ (σ² + µ² − 1 − ln σ²)`, `   = ½ (${f(v)} + ${f(s.m ** 2)} − 1 − (${f(Math.log(v))})) = ${f(klStd([s.m], [Math.log(v)]), 3)}`]); },
    say: (s) => (Math.abs(s.m) < 0.05 && Math.abs(s.s - 1) < 0.05 ? 'The two are equal, so the divergence is 0.' : 'Moving away costs µ²/2. A very narrow Q is punished by the logarithm, a wide one by σ².'),
  },
  '23-sample': {
    title: 'One point travels through a VAE', ms: 1300, steps: () => 4, start: 3,
    controls: [{ k: 'i', type: 'range', label: 'Training point', min: 1, max: 60, v: 3 }, { k: 'e1', type: 'range', label: 'Noise ε₁', min: -3, max: 3, step: 0.1, v: 1, f: (v) => v.toFixed(1) }, { k: 'e2', type: 'range', label: 'Noise ε₂', min: -3, max: 3, step: 0.1, v: -0.6, f: (v) => v.toFixed(1) }],
    draw: (s, k) => { const { m } = fit(1).at(-1)!, d = DATA[s.i - 1], q = encode(m, d.x), sd = q.lv.map((v) => Math.exp(v / 2)), z = reparam(q.mu, q.lv, [s.e1, s.e2]), y = out(m.d, z), A = ax(24, 28, 250, 2.6, 'data space'), B = ax(24, 28, 250, 3.4, 'latent space'); return panels(s, [A.base + DATA.map((p) => clip(A, 2.6, p.x, 2.2, C.mut, { opacity: 0.4 })).join('') + clip(A, 2.6, d.x, 6, C.q) + (k > 2 ? arrow(A.X(d.x[0]), A.Y(d.x[1]), A.X(y[0]), A.Y(y[1]), C.mut) + clip(A, 2.6, y, 6, C.k) : ''), B.base + circle(B.X(0), B.Y(0), 250 / 6.8, 'none', { stroke: C.mut, 'stroke-dasharray': '4 4' }) + (k > 0 ? `<ellipse cx="${B.X(q.mu[0])}" cy="${B.Y(q.mu[1])}" rx="${(sd[0] * 250) / 6.8}" ry="${(sd[1] * 250) / 6.8}" fill="${C.q}" opacity="0.3"/>` + clip(B, 3.4, q.mu, 4, C.q) : '') + (k > 1 ? clip(B, 3.4, z, 5, C.a) : '')], 300, 292, 'Data space and latent space') + calc(k < 1 ? [`x = [${d.x.map((v) => f(v)).join(', ')}]`] : [`µ = [${q.mu.map((v) => f(v)).join(', ')}]   σ = [${sd.map((v) => f(v)).join(', ')}]`, ...(k > 1 ? [`z = µ + σ ⊙ ε = [${z.map((v) => f(v)).join(', ')}]`] : []), ...(k > 2 ? [`x̂ = [${y.map((v) => f(v)).join(', ')}]   x = [${d.x.map((v) => f(v)).join(', ')}]`] : [])]); },
    say: (_, k) => ['The blue point is the input x.', 'The encoder answers with a distribution: a mean and a standard deviation for each latent value. The dashed circle is the prior N(0, I), one standard deviation wide.', 'Noise from outside picks one z from it (purple).', 'The decoder turns z back into a point in the data space (orange).'][k],
  },
  '23-elbo': {
    title: 'Two forces: rebuild the data, stay close to the prior', ms: 400, steps: () => 11, start: 10,
    controls: [{ k: 'b', type: 'range', label: 'Weight of the KL term', min: 0, max: 4, v: 2, f: (v) => String(BETA[v]) }],
    draw: (s, k) => { const T = fit(BETA[s.b]), { m, rec, kl } = T[k], A = ax(24, 28, 250, 3.4, 'latent space: z of the data'), B = ax(24, 28, 250, 2.6, 'decoded from N(0, I)'), r = rng(12); return panels(s, [A.base + DATA.map((d) => { const q = encode(m, d.x); return clip(A, 3.4, reparam(q.mu, q.lv, [r.n(), r.n()]), 3, CAT[d.k], { opacity: 0.75 }); }).join('') + circle(A.X(0), A.Y(0), 250 / 6.8, 'none', { stroke: C.ink, 'stroke-dasharray': '4 4' }) + circle(A.X(0), A.Y(0), 500 / 6.8, 'none', { stroke: C.mut, 'stroke-dasharray': '4 4' }), B.base + DATA.map((d) => clip(B, 2.6, d.x, 2.2, C.mut, { opacity: 0.4 })).join('') + Zs.map((z) => clip(B, 2.6, out(m.d, z), 3, C.k, { opacity: 0.8 })).join('')], 300, 292, 'Latent space and generated points') + `<p class="key"><span>colours: the three groups</span><span><i style="background:${C.k}"></i>new points</span><span><i style="background:${C.mut}"></i>data</span></p>` + stats([['Training steps', String(k * 60)], ['Reconstruction loss', f(rec)], ['KL term', f(kl)], ['Negative ELBO (up to a constant)', f(rec + kl)]]); },
    say: (s) => (s.b === 0 ? 'Without the KL term, the groups lie far apart and far outside the circles. A z from N(0, I) then often lands where the decoder never trained.' : s.b < 3 ? 'The groups fill the area of the prior without large gaps. So most new points look like data. A few fall between the groups.' : s.b === 3 ? 'The groups are pressed closer together, and the details get lost.' : 'The KL term wins: the latent space says little about the input, and the decoder can hardly tell the groups apart.'),
  },
} satisfies Record<string, Viz>;
