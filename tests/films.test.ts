import test from 'node:test';
import assert from 'node:assert/strict';
import { registerHooks } from 'node:module';
registerHooks({ resolve(s, c, n) { try { return n(s, c); } catch (e) { if (s.startsWith('.')) return n(s + '.ts', c); throw e; } } });
const { trainGan, out } = await import('../src/lib/gen.ts');
const { share } = await import('../src/viz/f23.ts');
const { PAIRS, attStep, trainAtt } = await import('../src/lib/attend.ts');
const { FOUR, four } = await import('../src/lib/graph.ts');
/* Sentences in the films that a change of a seed could make false. */
test('GAN film: at the step shown, the fakes lie right of the data and D pushes them left', () => {
  const q = trainGan('one', 1, false)[7], x = Array.from({ length: 25 }, (_, j) => out(q.G, [-2.4 + j * 0.2])[0]), h = 0.02;
  assert.ok(x.reduce((a, b) => a + b, 0) / 25 > 1.7); let push = 0; x.forEach((v) => (push += out(q.D, [v + h])[0] - out(q.D, [v - h])[0])); assert.ok(push < 0);
});
test('VAE film: without the KL term fewer new points land near the data; far too much KL loses the groups', () => { assert.ok(share(0) < share(1) - 0.2); assert.ok(share(50) < 0.05); });
test('attention film: the model shown translates every sentence', () => { const m = trainAtt(200, 0.05, 7).at(-1)!.m; let ok = 0; PAIRS.forEach((p: any) => { if ([0, 1, 2].every((i) => { const q = attStep(m, p.x, i).p; return q.indexOf(Math.max(...q)) === p.y[i]; })) ok++; }); assert.equal(ok, PAIRS.length); });
test('ring film: weaker factors spread the probability', () => { const a = four(FOUR).p, b = four(FOUR.map((t: number[]) => t.map(Math.sqrt))).p; assert.ok(Math.max(...a) > Math.max(...b)); });
