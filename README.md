# Deep learning, animated

Deep learning explained with interactive animations, full derivations, worked examples and interview questions.

Unofficial study material based on the Deep Learning course by Prof. Mitesh M. Khapra (IIT Madras).

```bash
npm install
npm run dev      # http://localhost:4321/DeepLearning_site/
npm test         # the maths, and every animation at every step
npm run build
```

- `src/content/chapters`, `interview`, `cards`, `quiz`: the text, one file per chapter
- `src/viz`: animations. `ch*.ts` are played step by step, `f*.ts` and `d*.ts` run as films (`d*` belong to the "Going deeper" sections). Each is a function of its inputs, the step and the time
- `scripts/train-transformer.py`: trains the small transformer of chapter 18 and writes its weights
- `src/lib/math.ts`, `src/lib/theory.ts` and others in `src/lib`: the maths the animations use, with no drawing code
- `scripts/check_links.py`, `scripts/check_code.py`, `scripts/check_coverage.py`: internal links, Python snippets, and the topics of the lectures
