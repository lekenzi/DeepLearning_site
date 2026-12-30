/** Trains the small CNN of chapter 14 and writes its weights. Run: node scripts/train-cnn.ts > src/lib/look-weights.ts */
import { accuracy, dataset, trainCnn } from '../src/lib/look';
const n = trainCnn(600), r = (a: any): any => (Array.isArray(a) ? a.map(r) : typeof a === 'number' ? +a.toFixed(3) : Object.fromEntries(Object.entries(a).map(([k, v]) => [k, r(v)])));
const w = r(n); console.error('train', accuracy(w, dataset(400, 7)), 'new pictures', accuracy(w, dataset(400, 99)));
console.log(`/** Weights of the small CNN, written by scripts/train-cnn.ts. Do not edit. */\nimport type { Cnn } from './look';\nexport const NET: Cnn = ${JSON.stringify(w)};`);
