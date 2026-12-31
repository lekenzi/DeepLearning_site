---
n: 17
title: Encoder–decoder models and attention
blurb: One network reads, another one writes. Attention lets the writer look back at what was read.
part: Sequences
source: Lecture 16 and the first part of the Week 11 slides
---
## The problem

An RNN can predict the next word of a sentence. That is a **language model**: it computes $P(y_t\mid y_1,\dots,y_{t-1})$. But often we want a sentence *about something*: the translation of another sentence, the caption of a picture, the answer to a question. Then the output depends on an input of a completely different form or length.

Two questions have to be answered:
1. How do we make a language model depend on an input?
2. How can the model find the part of the input that matters right now?

## The intuition

:::idea
Split the work. An **encoder** turns the input into numbers. A **decoder** generates the output step by step from these numbers. **Attention** lets the decoder choose, at every step, which part of the input to look at.
:::

:::intuition[Translating with the book closed or open]
Without attention: read the sentence once, close the book, and write down the translation from memory. This works for five words, not for fifty.

With attention: keep the book open. For every word you write, glance at the few words that matter now.

**Where the analogy breaks down**
- You look at one place at a time. (Soft) attention takes a weighted average of all places at once.
- You know why you are looking somewhere. The weights are only numbers that made the loss small. They often look sensible, but they are no proof of a reason.
:::

## Language models

Let $V$ be the vocabulary. An RNN keeps the words so far in its state, and predicts:

$$
\begin{aligned}s_t&=\text{RNN}(s_{t-1},x_t)\\P(y_t=j\mid y_1^{t-1})&=\text{softmax}(Vs_t+c)_j\end{aligned}
$$

Here $y_1^{t-1}$ is short for $y_1,\dots,y_{t-1}$. The input $x_t$ is the previous word $y_{t-1}$, as a one-hot vector or better as a word vector $e(y_{t-1})$. The first input is a special word `<go>`, and the sentence ends when the model predicts `<stop>`. The start state $s_0$ is learnt like the other parameters. The loss is $-\sum_t\log P(y_t=\ell_t\mid y_1^{t-1})$, where $\ell_t$ is the true word.

"RNN" can also stand for a GRU, or for an LSTM with $h_t,s_t=\text{LSTM}(h_{t-1},s_{t-1},x_t)$.

## Encoder and decoder

**Example: captions for pictures.** We want $P(y_t\mid y_1^{t-1},I)$ for a picture $I$. A CNN turns the picture into a vector, for instance the output $\text{fc}_7(I)$ of its last hidden layer. There are two ways to hand it to the decoder:

- **Option 1:** only at the start, $s_0=\text{fc}_7(I)$. All later states depend on it indirectly.
- **Option 2:** at every step, $s_t=\text{RNN}(s_{t-1},[e(y_{t-1}),\text{fc}_7(I)])$. The square brackets join two vectors.

The same plan solves many tasks. Only the parts change:

| Task | Encoder | Decoder |
|---|---|---|
| Image captions | CNN | RNN |
| Translation | RNN over the source words | RNN |
| Transliteration (INDIA → इंडिया) | RNN over letters | RNN over letters |
| Textual entailment ("It is raining" → "The ground is wet") | RNN | RNN |
| Summarising a document | RNN | RNN |
| Dialogue | RNN over the utterance | RNN |
| Questions about a picture | CNN for the picture, RNN for the question, joined | one softmax |
| Video captions | CNN for each frame, then an RNN | RNN |
| Classifying a video | CNN for each frame, then an RNN | one softmax |

For translation, the encoder computes $h_j=\text{RNN}(h_{j-1},x_j)$, and its last state starts the decoder: $s_0=h_T$, where $T$ is the length of the input. Everything is trained together, **end to end**, by gradient descent on the loss of the output words. The encoder never gets a target of its own.

### Teacher forcing

During training we know the correct sentence. So we can feed the decoder the **true** previous word, even if it predicted a wrong one. This is called **teacher forcing**. Without it, one early mistake would spoil the rest of the sentence, and training would be slow.

At test time there is no teacher. The decoder gets its own predictions and has to live with its mistakes.

:::beyond[the gap between training and use]
The decoder never sees its own errors in training, but it does at test time. This is known as **exposure bias** ([Ranzato and colleagues, 2015](https://arxiv.org/abs/1511.06732)). One remedy is to mix in the model's own predictions more and more often during training ([Bengio and colleagues, 2015](https://arxiv.org/abs/1506.03099)).
:::

:::beyond[choosing the words: greedy and beam search]
The most likely word at each step doesn't always lead to the most likely sentence. **Beam search** keeps the $k$ best beginnings instead of one. In every step it extends each of them by every word, and again keeps the $k$ best.

Long sentences multiply more probabilities below 1, so they get smaller scores. To be fair to them, the logarithm is often divided by a power of the length, $|y|^\alpha$. ([Wu and colleagues, 2016](https://arxiv.org/abs/1609.08144) use a slightly different formula.)
:::

::viz{name=17-beam}

This design has a weak point:

::viz{name=f17-bottleneck}

## Attention

An encoder that squeezes a whole sentence into one vector $h_T$ creates a bottleneck. But when translating, we don't need everything at every step.

**Example.** *Main ghar ja raha hoon* → *I am going home*. Suppose somebody told us where to look:

| Output word | main | ghar | ja | raha | hoon |
|---|---|---|---|---|---|
| I | 1 | 0 | 0 | 0 | 0 |
| am | 0 | 0 | 0 | 0 | 1 |
| going | 0 | 0 | 0.5 | 0.5 | 0 |
| home | 0 | 1 | 0 | 0 | 0 |

Each row is a distribution over the input words. We could then feed the decoder the weighted average of the encoder states. For "going", that would be the mean of the states of *ja* and *raha*.

Nobody gives us such a table. So the model has to produce it. A small network with learnt weights scores how well each input word fits the current state of the decoder.

:::formula[Attention]
$$
\begin{aligned}e_{jt}&=v^\top\tanh(U_as_{t-1}+W_ah_j)\\\alpha_{jt}&=\frac{\exp(e_{jt})}{\sum_{m=1}^T\exp(e_{mt})}\\c_t&=\sum_{j=1}^T\alpha_{jt}h_j\\s_t&=\text{RNN}\big(s_{t-1},[e(y_{t-1}),c_t]\big)\end{aligned}
$$
:::

| Symbol | Meaning |
|---|---|
| $h_j$ | encoder state at input word $j$ |
| $s_{t-1}$ | decoder state before producing word $t$ |
| $e_{jt}$ | score: how important is input word $j$ for output word $t$? |
| $\alpha_{jt}$ | the same as a weight between 0 and 1. For each $t$, the weights add up to 1 |
| $c_t$ | context vector: the weighted average |
| $v,U_a,W_a$ | additional parameters, learnt with all the others |
| $e(y_{t-1})$ | word vector of the previous output word (not a score) |

:::note[Which decoder state?]
On page 43, the lecture computes the scores from $s_t$. But $s_t$ is only known after $c_t$. It has to be $s_{t-1}$, as on page 38.
:::

**Why does it work without a table of correct weights?** Every step can be differentiated. If looking at another word would have lowered the loss, the gradient moves the scores in that direction. Attention isn't trained directly. It is simply a better way to model the problem.

::viz{name=17-attention}

This small model was trained on 27 three-word sentences in Hindi word order: subject, object, verb. It works out by itself that the English verb comes from the last word. Now try start C. The translation is still right, but the weights are less tidy.

One whole translation, word by word:

::viz{name=f17-attention}

Attention for translation was introduced by [Bahdanau, Cho and Bengio (2014)](https://arxiv.org/abs/1409.0473). The heat map in the lecture comes from this paper.

:::beyond[other ways to score]
[Luong and colleagues (2015)](https://arxiv.org/abs/1508.04025) compared simpler scores, such as the plain dot product $s^\top h_j$ or $s^\top W_ah_j$. They need no tanh and are quick to compute for many words at once. The transformer in chapter 18 uses a dot product.
:::

### Attention over pictures

A sentence has one encoder state for each word. A picture has only one vector $\text{fc}_7$, without any places. So we go back one step: to the last convolutional layers. In VGG-16 they give a volume of $14\times14\times512$. That is $196$ **places**, each with a vector of 512 numbers. The decoder can pay attention to these places just as it did to words.

[Xu and colleagues (2015)](https://arxiv.org/abs/1502.03044) used this for captions. While the model writes "frisbee", its weights lie mostly on the frisbee.

## Attention on two levels

A dialogue is a sequence of utterances, and each utterance is a sequence of words. A document is a sequence of sentences. For such a **sequence of sequences**, use two encoders:

1. The first reads the words of each sentence and gives one vector $s_i$ per sentence.
2. The second reads these vectors and gives one vector for the whole document.

Not all words matter equally, and not all sentences do. So attention is added on both levels ([Yang and colleagues, 2016](https://aclanthology.org/N16-1174/)):

:::formula[Hierarchical attention]
Words $j$ of sentence $i$:

$$
\begin{aligned}h_{ij}&=\text{RNN}(h_{i,j-1},w_{ij})\\u_{ij}&=\tanh(W_wh_{ij}+b_w)\\\alpha_{ij}&=\text{softmax}_j(u_{ij}^\top u_w)\\s_i&=\textstyle\sum_j\alpha_{ij}h_{ij}\end{aligned}
$$

Sentences:

$$
\begin{aligned}h_i&=\text{RNN}(h_{i-1},s_i)\\u_i&=\tanh(W_sh_i+b_s)\\\alpha_i&=\text{softmax}_i(u_i^\top u_s)\\s&=\textstyle\sum_i\alpha_ih_i\end{aligned}
$$
:::

There is no decoder state here that could ask a question. Instead, $u_w$ and $u_s$ are learnt vectors that stand for the fixed question "Is this informative?" The class follows from $P(y\mid\text{document})=\text{softmax}(Vs+b)$.

::viz{name=17-hier}

:::beyond[measuring translations: BLEU]
There are many correct translations, so comparing word by word is too strict. **BLEU** ([Papineni and colleagues, 2002](https://aclanthology.org/P02-1040/)) counts which share $p_n$ of the runs of $n$ words also appears in a reference translation, for $n=1$ to $4$:

$$
\text{BLEU}=\text{BP}\cdot(p_1p_2p_3p_4)^{1/4}
$$

A run counts at most as often as it appears in the reference. Otherwise "the the the" would score well. BP is the **brevity penalty**: $1$ if the output is at least as long as the reference of length $r$, otherwise $e^{1-r/c}$ for an output of length $c$. BLEU is meant for a whole test set. For a single sentence, one $p_n=0$ already makes it 0.
:::

## Worked example

:::example[One step of attention]
The encoder states of three words are $h_1=(1,0)$, $h_2=(0,1)$, $h_3=(1,1)$. The scores for the current step are $e=(2,\;1,\;0.1)$.

**Softmax:** $e^2=7.389$, $e^1=2.718$, $e^{0.1}=1.105$. The sum is $11.212$.

$$
\alpha=(0.659,\;0.242,\;0.099)
$$

**Context vector:**

$$
\begin{aligned}c&=0.659\,(1,0)+0.242\,(0,1)\\&\quad+0.099\,(1,1)\\&=(0.758,\;0.341)\end{aligned}
$$

**BLEU.** Output: *the cat is on the*. Reference: *the cat is on the mat*. All runs of the output appear in the reference, so $p_1=\dots=p_4=1$. But the output is one word short: $\text{BP}=e^{1-6/5}=0.819$. So BLEU is $0.819$.
:::

## In code

```python
import numpy as np
from collections import Counter

def softmax(e):
    e = np.exp(e - e.max())
    return e / e.sum()

def attend(s, H, v, Ua, Wa):
    e = np.tanh(s @ Ua.T + H @ Wa.T) @ v        # one score per input word
    a = softmax(e)
    return a, a @ H                             # weights and context vector

H = np.array([[1.0, 0], [0, 1], [1, 1]])
a = softmax(np.array([2, 1, 0.1]))
assert np.allclose(a @ H, [0.758, 0.341], atol=1e-3)

rng = np.random.default_rng(0)
a, c = attend(rng.normal(size=2), H, rng.normal(size=4), rng.normal(size=(4, 2)), rng.normal(size=(4, 2)))
assert np.isclose(a.sum(), 1) and c.shape == (2,)

def bleu(out, ref):
    grams = lambda s, n: Counter(tuple(s[i:i + n]) for i in range(len(s) - n + 1))
    p = [sum((grams(out, n) & grams(ref, n)).values()) / max(1, len(out) - n + 1) for n in range(1, 5)]
    bp = min(1, np.exp(1 - len(ref) / len(out)))
    return 0.0 if min(p) == 0 else bp * np.exp(np.mean(np.log(p)))

print(round(bleu("the cat is on the".split(), "the cat is on the mat".split()), 3))   # 0.819
```

## Common mistakes

:::trap[Easy to get wrong]
- **Softmax over the wrong index.** The weights for one output word add up to 1 over the *input* words.
- **Thinking that attention needs labelled alignments.** It learns from the loss of the output words alone.
- **Leaving teacher forcing on in the test.** Then the model sees the solution, and the score is worthless.
- **Using $\text{fc}_7$ for attention over a picture.** It has no places left. Use a convolutional layer.
- **"Beam search finds the best sentence."** It is better than greedy search, but it gives no guarantee.
- **Reading attention weights as an explanation.** They show where the model took information from, not why it decided so.
:::

## How it compares

| | Start state only | Same vector at every step | Attention |
|---|---|---|---|
| What the decoder gets | $s_0=h_T$ | $h_T$ at each step | a new $c_t$ at each step |
| Bottleneck | one vector | one vector | none |
| Long inputs | poor | a little better | good |
| Additional parameters | none | larger input matrix | $v,U_a,W_a$ as well |
| Work per output word | constant | constant | grows with the input length |

## Practice

::::practice[Try these before opening the answers]
1. An input has 30 words, the output 25. How many scores $e_{jt}$ are computed?

:::answer
$30\times25=750$. One for each pair.
:::

2. All scores are equal. What is the context vector?

:::answer
The plain average of all encoder states. All weights are $1/T$.
:::

3. Design a model that answers questions about a short text. What are the encoder, the decoder and the loss?

:::answer
One possibility: an RNN encodes the text, another one the question. The decoder starts from the encoded question and pays attention to the states of the text. The loss is the sum of the negative log-probabilities of the answer words.
:::

4. In greedy search, the first word has probability 0.55 and the best continuation 0.27. A second start has 0.45 and the best continuation 0.81. Which sentence is more likely?

:::answer
$0.55\times0.27=0.149$ against $0.45\times0.81=0.365$. The second one. Greedy search can't find it, but a beam of 2 does.
:::
::::

## In short

:::summary
- An encoder turns the input into vectors, a decoder generates the output word by word. Both are trained together.
- Training uses teacher forcing: the true previous word is the input.
- A single vector for a long input is a bottleneck. Attention gives the decoder a new weighted average of all encoder states at every step.
- The weights come from a learnt score and a softmax. Nobody has to provide correct weights.
- Pictures offer places from a convolutional layer. Documents need two levels of attention.
:::
