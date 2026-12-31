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

:::slow[follow the sizes]
Take 5 input words, encoder states with 4 numbers and decoder states with 3 numbers. The scoring network has 6 hidden units. For **one** output word:

1. $U_as_{t-1}$: a $6\times3$ matrix times 3 numbers gives **6 numbers**.
2. $W_ah_j$: a $6\times4$ matrix times 4 numbers gives **6 numbers**. Both can now be added.
3. $v^\top\tanh(\dots)$ gives **1 number**: the score $e_{jt}$ of input word $j$.
4. Do this for all 5 input words: **5 scores**. The softmax turns them into 5 weights that add up to 1.
5. The weighted average of 5 vectors with 4 numbers is **one vector with 4 numbers**, $c_t$.

Two things follow. The number of parameters is $6\times3+6\times4+6=48$, however long the sentence is. And $c_t$ always has the same size, so the decoder never notices whether the input had 5 words or 50. Only *one* thing has changed compared with a fixed summary: it is computed anew for each output word.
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

## Going deeper

:::beyond[graduate level]
This part goes further than the notes and the lectures. It uses more maths, and you can skip it on a first reading. Each result is proved here, or its source is linked. The code at the end checks the main results with numbers.
:::

Why a softmax, of all functions? What is attention from a statistician's point of view? And why do small errors of a decoder add up so badly?

### Softmax is the best compromise between greed and caution

**The idea.** You must spread one unit of attention over $T$ words with the scores $e_j$. Pure greed puts everything on the best one. Pure caution spreads it evenly. Reward caution with a little entropy, and the best compromise is exactly the softmax.

:::derive[An optimisation problem with softmax as its solution]
Maximise over all distributions $\alpha$

$$
\begin{aligned}&J(\alpha)=\sum_j\alpha_je_j+\tau H(\alpha),\\& H(\alpha)=-\sum_j\alpha_j\ln\alpha_j\end{aligned}
$$

Let $\alpha^*_j=e^{e_j/\tau}/S$ with $S=\sum_me^{e_m/\tau}$. Then $e_j=\tau\ln\alpha^*_j+\tau\ln S$. Insert this:

$$
\begin{aligned}J(\alpha)&=\tau\ln S+\tau\sum_j\alpha_j\ln\frac{\alpha^*_j}{\alpha_j}\\&=\tau\ln S-\tau\,\text{KL}(\alpha\|\alpha^*)\end{aligned}
$$

A KL divergence is never negative, and it is 0 only for $\alpha=\alpha^*$. So the softmax is the unique best solution, and the best value is $\tau\ln S$. $\blacksquare$
:::

The value $\tau\ln\sum_je^{e_j/\tau}$ is a **soft maximum**. It lies between $\max_je_j$ and $\max_je_j+\tau\ln T$. For $\tau\to0$ it becomes the maximum, and attention becomes a hard choice. The same formula rules thermodynamics (chapter 21), and its proof is the proof of the ELBO in chapter 23 in other clothes.

**Its derivative** is $\frac{\partial\alpha_i}{\partial e_j}=\frac1\tau\alpha_i([i=j]-\alpha_j)$. If one weight is close to 1, all entries are close to 0. So attention that is too sharp stops learning. That is the reason for the factor $\sqrt{d_k}$ in chapter 18.

### Attention is kernel regression

**The idea.** You know pairs $(h_j,v_j)$ and want the value at a new place $q$. An old method from 1964 (Nadaraya and Watson): take the average of all values, weighted by how close $h_j$ is to $q$.

$$
\hat v(q)=\frac{\sum_jk(q,h_j)\,v_j}{\sum_mk(q,h_m)}
$$

With the Gaussian kernel $k(q,h)=e^{-\lVert q-h\rVert^2/(2\tau)}$, expand the square: $-\frac1{2\tau}\lVert q-h_j\rVert^2=\frac{q^\top h_j}\tau-\frac{\lVert q\rVert^2}{2\tau}-\frac{\lVert h_j\rVert^2}{2\tau}$. The term with $\lVert q\rVert^2$ cancels in the fraction. If all $h_j$ have the same length, the last one cancels too, and

$$
\hat v(q)=\sum_j\text{softmax}_j\Big(\frac{q^\top h_j}\tau\Big)v_j
$$

That is dot-product attention. **So attention is a smooth look-up in a table.** The only new thing is that the network *learns* where to put the keys and the queries. The temperature plays the role of the bandwidth: too small, and one single neighbour decides; too large, and everything is averaged away.

::viz{name=d17-kernel}

### Hard attention, and how to learn from a random choice

What if the decoder looks at just *one* place, drawn with the probabilities $\alpha$? Then there is nothing to differentiate. The result is a reward $r(j)$ for the place $j$, and we want the gradient of its expected value.

:::derive[The score-function trick, or REINFORCE]
$$
\begin{aligned}\nabla\,\mathbb E_{j\sim\alpha}[r(j)]&=\sum_jr(j)\,\nabla\alpha_j\\&=\sum_j\alpha_j\,r(j)\,\nabla\ln\alpha_j\\&=\mathbb E_{j\sim\alpha}\big[r(j)\,\nabla\ln\alpha_j\big]\end{aligned}
$$

We used $\nabla\alpha=\alpha\nabla\ln\alpha$. Now it is an average, so one draw gives an unbiased estimate: *make the choice more likely in proportion to its reward*.

**Subtract a baseline.** Since $\mathbb E[\nabla\ln\alpha_j]=\sum_j\nabla\alpha_j=\nabla1=0$, any constant $b$ may be subtracted from $r$ without changing the average. A good $b$, such as the mean reward, reduces the noise a great deal.
:::

[Xu and colleagues (2015)](https://arxiv.org/abs/1502.03044) trained both kinds for captions. Hard attention scored slightly better, but the noisy gradient makes it harder to train. Soft attention replaces $\mathbb E[r(h_j)]$ by $r(\mathbb E[h_j])$, which is exact only if $r$ is linear. We'll compare this estimator with a better one in chapter 23.

### Why small mistakes grow

Exposure bias can be put into numbers.

:::derive[Errors add up quadratically]
Suppose the decoder, on inputs like those in training, makes a mistake with probability $\epsilon$ per step. After its first mistake it is in a situation it has never seen. In the worst case, everything after that is wrong as well.

Step $t$ can only be affected if a mistake occurred among the first $t$ steps, which has a probability of at most $t\epsilon$. The expected number of wrong steps is therefore at most

$$
\sum_{t=1}^Tt\epsilon=\epsilon\,\frac{T(T+1)}2
$$

If the model could recover from its mistakes, it would only be about $\epsilon T$.
:::

With $\epsilon=0.02$ and $T=20$, a third of all sentences contains at least one mistake ($1-0.98^{20}=0.332$). The bound grows with the *square* of the length. This argument comes from imitation learning ([Ross and Bagnell, 2010](https://proceedings.mlr.press/v9/ross10a.html)), and so does the remedy: let the model act during training, and show it the right continuation from *its own* states. The good news: large language models recover better than the worst case.

### Is the most likely sentence the best one?

Surprisingly, no. [Stahlberg and Byrne (2019)](https://arxiv.org/abs/1908.10090) searched translations *exactly*. For more than half of the sentences, the most likely output of their model was the **empty sentence**. Every real translation spreads its probability over many similar wordings, but there is only one empty sentence. So a wide beam can make translations worse, and part of the success of beam search is that it searches badly.

A different goal is **minimum Bayes risk**. Draw many candidates, and take the one that is on average most similar to all others:

$$
\hat y=\arg\max_{y}\;\mathbb E_{y'\sim P}\big[\text{similarity}(y,y')\big]
$$

It doesn't ask "which single sentence is the most likely?" It asks "which sentence do most plausible sentences agree with?" That is the difference between the mode and the centre of a distribution.

```python
import numpy as np
rng = np.random.default_rng(0)
softmax = lambda e: np.exp(e - e.max()) / np.exp(e - e.max()).sum()
e, tau = rng.normal(size=5), 0.7
J = lambda a: a @ e - tau * (a @ np.log(a))
a = softmax(e / tau); soft = tau * np.log(np.exp(e / tau).sum())
assert np.isclose(J(a), soft) and all(J(rng.dirichlet(np.ones(5))) <= soft for _ in range(2000))
assert e.max() <= soft <= e.max() + tau * np.log(5)

H = rng.normal(size=(6, 8)); H /= np.linalg.norm(H, axis=1, keepdims=True); q = rng.normal(size=8)
k = np.exp(-((q - H)**2).sum(1) / (2 * tau))               # kernel regression is attention
assert np.allclose(k / k.sum(), softmax(H @ q / tau))

r = np.array([5.0, 5.5, 4.0, 6.0, 5.2]); p = softmax(e)    # REINFORCE, with and without baseline
true = p * r - p * (p @ r)                                 # exact gradient for the scores
j = rng.choice(5, 200000, p=p); G = np.eye(5)[j] - p
plain, base = r[j, None] * G, (r[j] - p @ r)[:, None] * G
assert np.allclose(plain.mean(0), true, atol=0.05) and np.allclose(base.mean(0), true, atol=0.01)
print(plain.var(0).sum().round(2), base.var(0).sum().round(2))          # same mean, far less noise
assert base.var(0).sum() < plain.var(0).sum() / 10
```

:::answer[Prove it yourself: which baseline b gives the least noise?]
For one component write $G=\partial\ln\alpha_j$ and minimise $\mathbb E[(r-b)^2G^2]$ (the mean doesn't depend on $b$). The derivative is $-2\,\mathbb E[(r-b)G^2]=0$, so $b=\frac{\mathbb E[rG^2]}{\mathbb E[G^2]}$: an average of the reward, weighted by $G^2$. The plain mean reward is close to this and much easier to estimate.
:::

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
