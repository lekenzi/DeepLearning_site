import { C, CAT, circle, esc, line, mix, svg, text, type Viz } from './kit';
export const TH: [string, string][] = [['bio', 'Biology'], ['net', 'Neural networks'], ['vision', 'Vision'], ['seq', 'Sequences and language'], ['play', 'Games'], ['gen', 'Generation']];
/** [year, thread, title, why it mattered]. Dates were checked against the original papers linked in the chapter. */
export const EV: [number, string, string, string][] = [
  [1847, 'net', 'Gradient descent', 'Cauchy describes stepping downhill to solve equations from astronomy.'],
  [1873, 'bio', 'Golgi’s stain', 'Nerve tissue can be seen clearly for the first time. Golgi believes it is one continuous web.'],
  [1888, 'bio', 'Neuron doctrine', 'Cajal, using Golgi’s own stain, argues that the brain is made of separate cells.'],
  [1906, 'bio', 'A shared Nobel Prize', 'Golgi and Cajal are honoured together, while still disagreeing.'],
  [1943, 'net', 'McCulloch–Pitts neuron', 'A neuron as a logic gate. Nothing is learned yet.'],
  [1958, 'net', 'Perceptron', 'Rosenblatt gives inputs weights, and a rule for learning them.'],
  [1959, 'vision', 'Cat experiments', 'Hubel and Wiesel find cells that respond only to one small region of the view.'],
  [1969, 'net', '“Perceptrons”', 'Minsky and Papert prove what a single layer can’t do. Interest and funding fade.'],
  [1980, 'vision', 'Neocognitron', 'Fukushima builds a layered network in which each unit sees a small patch.'],
  [1982, 'seq', 'Hopfield network', 'A network that stores patterns and recalls them from partial clues.'],
  [1986, 'net', 'Backpropagation popularised', 'Rumelhart, Hinton and Williams show that hidden layers can learn useful features.'],
  [1989, 'vision', 'Convolutional network', 'LeCun and colleagues train one with backpropagation to read postal codes.'],
  [1989, 'net', 'Universal approximation', 'Cybenko proves that one hidden layer can approximate any continuous function on a closed, bounded region.'],
  [1990, 'seq', 'Elman network', 'The hidden state is fed back in, so the network has a memory.'],
  [1994, 'seq', 'Long-range learning is hard', 'Bengio and colleagues explain why gradients vanish or explode over time.'],
  [1997, 'seq', 'LSTM', 'Hochreiter and Schmidhuber add a memory that can keep information for a long time.'],
  [1998, 'vision', 'LeNet-5 and MNIST', 'The digit reader and dataset that many people still start with.'],
  [2006, 'net', 'Unsupervised pre-training', 'Hinton and Salakhutdinov train deep autoencoders by initialising them layer by layer.'],
  [2010, 'vision', 'Plain backprop on GPUs', 'Cireşan and colleagues set an MNIST record with big networks and fast hardware.'],
  [2012, 'vision', 'AlexNet wins ImageNet', 'A deep convolutional network beats the competition by a wide margin.'],
  [2013, 'gen', 'Variational autoencoder', 'Kingma and Welling make a latent-variable model trainable with backpropagation.'],
  [2014, 'seq', 'Seq2seq and attention', 'Networks translate whole sentences. Attention lets them look back at the source.'],
  [2014, 'gen', 'GAN', 'Goodfellow and colleagues train a forger against a detective.'],
  [2015, 'vision', 'ResNet', 'Shortcut connections make networks with 152 layers trainable.'],
  [2015, 'play', 'Atari from pixels', 'One algorithm reaches human level on many Atari games.'],
  [2016, 'play', 'AlphaGo', 'DeepMind’s program beats Lee Sedol at Go. AlphaGo Zero follows in 2017, without human games.'],
  [2017, 'seq', 'Transformer', 'Attention alone, with no recurrence. It trains in parallel and scales well.'],
  [2018, 'seq', 'BERT', 'Pre-train on plain text, then fine-tune for almost any language task.'],
  [2020, 'seq', 'GPT-3', '175 billion parameters. It can follow a pattern shown in its prompt.'],
  [2020, 'gen', 'Diffusion models', 'Ho and colleagues generate sharp images by learning to remove noise step by step.'],
  [2020, 'vision', 'Vision transformer', 'The language architecture, applied to patches of an image.'],
  [2022, 'gen', 'DALL·E 2', 'Detailed images from a text description.'],
];
const pick = (t: string) => EV.filter((e) => t === 'all' || e[1] === t);
const X = (y: number, w: number) => w * (y < 1940 ? ((y - 1840) / 100) * 0.14 : y < 2005 ? 0.14 + ((y - 1940) / 65) * 0.42 : 0.56 + ((y - 2005) / 18) * 0.44);
export default {
  '1-timeline': {
    title: 'How the ideas followed each other', ms: 2600, steps: (s) => pick(s.t).length,
    controls: [{ k: 't', type: 'select', label: 'Follow one thread', v: 'all', opts: [['all', 'Everything'], ...TH] }],
    draw: (s, k) => {
      const w = s.nw ? 330 : 620, L = pick(s.t), e = L[k], col = (t: string) => CAT[TH.findIndex((q) => q[0] === t)], seen: Record<string, number> = {};
      const px = (y: number) => 14 + X(y, w - 28), dots = L.map((q, i) => { const b = String(Math.round(px(q[0]) / 14)), n = (seen[b] = (seen[b] ?? 0) + 1); return circle(px(q[0]), 118 - n * 15, i === k ? 9 : 5.5, i <= k ? col(q[1]) : mix(col(q[1]), 0.25), i === k ? { stroke: C.ink, 'stroke-width': 2 } : {}); }).join('');
      const winters = ([[1969, 1986, 'winter']] as const).map(([a, b, t]) => `<rect x="${px(a)}" y="20" width="${px(b) - px(a)}" height="98" fill="${mix(C.q, 0.08)}"/>` + text((px(a) + px(b)) / 2, 15, t, { sz: 12, c: C.mut })).join('');
      const ax = line(14, 118, w - 14, 118, C.mut) + (s.nw ? [1850, 1943, 1986, 2005, 2020] : [1850, 1900, 1943, 1958, 1986, 2005, 2012, 2020]).map((y) => line(px(y), 118, px(y), 123, C.mut) + text(px(y), 138, y, { sz: 11.5, c: C.mut })).join('');
      return svg(w, 146, winters + ax + dots, `Timeline, now at ${e[0]}: ${e[2]}`) + `<div class="ev" style="border-color:${col(e[1])}"><b>${e[0]}</b><div><strong>${esc(e[2])}</strong> <small>${esc(TH.find((q) => q[0] === e[1])![1])}</small><p>${esc(e[3])}</p></div></div>`;
    },
    say: (s, k) => { const L = pick(s.t); return k ? `${L[k][0] - L[k - 1][0] || 'Less than one'} year${L[k][0] - L[k - 1][0] > 1 ? 's' : ''} after the previous event. The axis is stretched for recent years.` : 'Press Play, or drag the slider, to move through time.'; },
  },
} satisfies Record<string, Viz>;
