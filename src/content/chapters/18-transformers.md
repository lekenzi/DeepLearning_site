---
n: 18
title: Transformers
blurb: If attention works so well, do we still need the recurrent network around it?
part: Sequences
source: Week 11 slides, part 2
---
## The problem

Encoder–decoder models with attention translate well. But they have one great weakness: they are **sequential**. The state $h_5$ needs $h_4$, which needs $h_3$, and so on. A long sentence can't be split over many processors, so training is slow. And over long distances the gradient still has to pass through every step in between.

The attention part has no such problem. As soon as all $h_j$ are known, the scores $e_{1t},\dots,e_{Tt}$ can be computed at the same time.

So the wish is: keep the attention, drop the recurrence. That is the **transformer**, from the paper [Attention is all you need (2017)](https://arxiv.org/abs/1706.03762).

## The intuition

:::idea
Every word looks at all words of the sentence, itself included, and builds a new vector for itself from a weighted average. All words do this at the same time. Repeat it a few times.
:::

Look at *"The animal didn't cross the street because it was too tired."* What does *it* mean? The animal. In *"… because it was congested"*, it is the street. So the vector of *it* should depend on the other words. Attention between the words of the same sentence is called **self-attention**.

:::intuition[A room full of name tags]
Everyone in a room holds three cards. The **query** says what I'm looking for. The **key** says what I have to offer. The **value** is what I tell you if you turn to me. Everyone compares their query with all keys, and then listens most to those that fit best.

**Where the analogy breaks down**
- Nobody writes the cards. All three are computed from the same word vector by learnt matrices, and they have no fixed meaning.
- In a room you talk to one person at a time. Here everybody listens to everybody at once, at different volumes.
:::

## Self-attention

### From scores to dot products

In chapter 17 the score was $v^\top\tanh(U_as_{t-1}+W_ah_j)$. That is two matrix products, a non-linear function and a dot product. A plain **dot product** of two vectors is much cheaper, and all pairs together become one matrix product.

Each score there involved three vectors. Here we only have the word vector $x_i$. So we make three out of one:

$$
q_i=x_iW_Q,\qquad k_i=x_iW_K,\qquad v_i=x_iW_V
$$

| Symbol | Meaning | Size (original) |
|---|---|---|
| $T$ | number of words | |
| $X$ | the word vectors, one **row** per word | $T\times d$, with $d=512$ |
| $W_Q,W_K,W_V$ | learnt matrices, the same for all words | $512\times64$ |
| $Q,K,V$ | all queries, keys and values, one row per word | $T\times64$ |
| $d_k$ | length of a query and a key | $64$ |
| $Z$ | the new vectors | $T\times64$ |

To get the new vector of word 1, compare $q_1$ with all keys, apply a softmax, and average the values with these weights. With matrices, all words are done at once:

:::formula[Scaled dot-product attention]
$$
Z=\text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$
:::

The softmax is applied to each row. $QK^\top$ is $T\times T$: one score for each pair of words. The result is $T\times d_v$, one new vector for each word, where $d_v$ is the length of a value.

::viz{name=18-self}

The same computation inside a trained transformer:

::viz{name=f18-self}

:::derive[Why divide by $\sqrt{d_k}$?]
Suppose the entries of $q$ and $k$ are independent, with mean 0 and variance 1. Each product $q_mk_m$ then has mean 0 and variance 1. Their sum

$$
q\cdot k=\sum_{m=1}^{d_k}q_mk_m
$$

has mean 0 and variance $d_k$. For $d_k=64$, typical scores are around $\pm8$. A softmax over such numbers puts nearly all weight on one word, and its gradient is close to 0. Dividing by $\sqrt{d_k}$ brings the variance back to 1.
:::

### Several heads

A convolutional layer has many filters, because each one finds something different. For the same reason, one attention isn't enough. *It* may need *animal* for its meaning, and *was* for the grammar. So we use $h$ **heads**, each with its own matrices:

:::formula[Multi-head attention]
$$
\begin{aligned}H_i&=\text{Attention}\big(XW_Q^{(i)},\\&\qquad XW_K^{(i)},\,XW_V^{(i)}\big)\\Z&=[H_1,\dots,H_h]\,W_O\end{aligned}
$$
:::

With $h=8$ heads of width $64$, the joined vector has $8\times64=512$ numbers again. $W_O$ ($512\times512$) mixes the heads. Because each head is only an eighth as wide, eight heads cost about as much as a single one of full width.

::viz{name=18-heads}

And two heads of that trained model:

::viz{name=f18-heads}

## The encoder

An encoder layer has two parts:

1. **multi-head self-attention**, where the words exchange information,
2. a **feed-forward network**, applied to each word on its own, with the same weights for all words.

$$
\text{FFN}(z)=\max(0,zW_1+b_1)W_2+b_2
$$

It goes from 512 to 2048 numbers and back to 512. Since input and output have the same size, layers can be stacked. The original has $N=6$. All words of a sentence pass through a layer at the same time, but the layers have to wait for each other. The result of the last one is one vector $e_j$ for each input word.

## The decoder

A decoder layer has three parts.

**1. Masked self-attention.** During training, the whole correct output sentence is the input (teacher forcing), so that all positions can be computed at once. But then position 3 could simply look at word 4, the word it should predict. So all scores to later words are set to $-\infty$ before the softmax. Their weights become exactly 0:

$$
Z=\text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V
$$

$$
M_{ij}=\begin{cases}0&j\le i\\-\infty&j>i\end{cases}
$$

In addition, the output sentence is shifted by one place and starts with `<go>`. So position 1 predicts the first word.

The encoder uses a mask too, but for a different reason: sentences in a batch are filled up to the same length, and nobody should look at the filling.

**2. Cross-attention.** Here the decoder looks at the input sentence. The **queries** come from the decoder, the **keys and values** from the last layer of the encoder. This is the attention of chapter 17 with a dot product.

**3. The feed-forward network,** as in the encoder.

At the end, a linear layer turns each vector into one score per word of the vocabulary, and a softmax makes probabilities. With 37,000 words this matrix has $512\times37{,}000\approx19$ million entries.

At test time there is no correct sentence. The decoder is **autoregressive**: it produces one word, adds it to its input, and goes on.

:::beyond[don't compute everything twice: the KV cache]
When word 50 is generated, the keys and values of words 1 to 49 haven't changed, thanks to the mask. So they are stored, and only the query, key and value of the new word are computed. This is called a **KV cache**. It saves much time and costs memory. See my notes on [large language models](https://lekenzi.github.io/LLM_site/) for more.
:::

### Counting parameters

:::example[Where the 63 million come from]
**Attention:** each head has three matrices of $512\times64$, so 8 heads have $8\times3\times32{,}768=786{,}432$. With $W_O$ it is $786{,}432+262{,}144=1{,}048{,}576$.

**Feed-forward:** $2\times512\times2048+2048+512=2{,}099{,}712$.

| Part | Calculation | Parameters |
|---|---|---|
| Encoder layer | 1 attention + 1 FFN + 2 norms | 3.15 million |
| Decoder layer | 2 attentions + 1 FFN + 3 norms | 4.20 million |
| 6 + 6 layers | | 44.1 million |
| Word vectors | $37{,}000\times512$ | 18.9 million |
| **Total** | | **63.0 million** |

The word vectors are shared by the input, the output and the last linear layer. The paper gives 65 million in its table.
:::

:::wrong["$3\times512\times64=32768$", "about 2.5 and 2.65 million parameters per layer"]
The slides have these numbers. But $3\times512\times64=98{,}304$. The number $32{,}768$ is a single matrix. With the correct product, an encoder layer has about 3.15 million parameters and a decoder layer 4.20 million. The check works out: only then do 6 + 6 layers and the word vectors come close to the 65 million that the slides quote for the whole model.
:::

::viz{name=18-params}

## Where is the word?

Swap two words in the input. What happens to the output of self-attention? The same vectors come out, only swapped in the same way. Attention has no idea of order. *Dog bites man* and *man bites dog* would give each word the same vector.

(Precisely: self-attention is **permutation-equivariant**. The slides say "permutation-invariant", which would mean that the output doesn't change at all.)

So we add a **position vector** $p_j$ to every word vector. What should it look like?
- *A constant $j$ in every entry?* It grows without limit and drowns the word vector.
- *One-hot?* All positions would be equally far apart, always $\sqrt2$. But position 3 should be closer to 4 than to 30.
- *Learnt vectors?* That works, but only up to the longest length seen in training.

:::formula[Sinusoidal position encoding]
$$
\begin{aligned}PE_{j,2i}&=\sin\!\left(\frac{j}{10000^{2i/d}}\right)\\PE_{j,2i+1}&=\cos\!\left(\frac{j}{10000^{2i/d}}\right)\end{aligned}
$$

for $i=0,\dots,\frac d2-1$
:::

Here $j$ is the position. Each pair of entries is a sine and a cosine **with the same frequency**. For position 0, all sines are 0 and all cosines 1, so the vector is $0,1,0,1,\dots$

::viz{name=18-position}

Another way to see it, as a row of clocks:

::viz{name=f18-position}

:::derive[The distance depends only on the gap]
Let $\omega_i=10000^{-2i/d}$. The dot product of the vectors for the positions $j$ and $j+g$ is

$$
\begin{aligned}&\sum_i\sin(\omega_ij)\sin(\omega_i(j+g))\\&\quad+\cos(\omega_ij)\cos(\omega_i(j+g))\\&=\sum_i\cos(\omega_ig)\end{aligned}
$$

because $\sin a\sin b+\cos a\cos b=\cos(b-a)$. The position $j$ has disappeared. Each vector has squared length $\frac d2$, so the squared distance is $d-2\sum_i\cos(\omega_ig)$. It depends only on the gap $g$, and is the same to the left and to the right. This works only because the sine and the cosine of a pair share one frequency.
:::

## Training a deep transformer

With six encoder and six decoder layers the network is deep. Two known ideas keep the gradients alive.

**Residual connections** (chapter 12): around each part, the input is added to the output again.

**Normalisation.** Batch norm (chapter 10) would take the mean of each feature over all sentences in the batch. This has drawbacks here: small batches give poor estimates, a batch of one doesn't work, and sentences have different lengths. In language tasks it was also found to do worse in practice. ([PowerNorm](https://arxiv.org/abs/2003.07845) is an attempt to repair it.)

**Layer norm** ([Ba and colleagues, 2016](https://arxiv.org/abs/1607.06450)) uses the $d$ features of a single word instead:

$$
\begin{aligned}\mu&=\frac1d\sum_{m=1}^dx_m\\\sigma^2&=\frac1d\sum_{m=1}^d(x_m-\mu)^2\\\hat x_m&=\gamma_m\frac{x_m-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta_m\end{aligned}
$$

It doesn't matter what else is in the batch, and training and testing work in the same way.

::viz{name=18-norm}

Each part of a layer is therefore wrapped like this:

$$
\text{output}=\text{LayerNorm}\big(x+\text{Part}(x)\big)
$$

:::beyond[norm first]
Most newer models normalise the input of each part instead: $x+\text{Part}(\text{LayerNorm}(x))$. The residual path then runs through without interruption. [Xiong and colleagues (2020)](https://arxiv.org/abs/2002.04745) show that this **pre-norm** transformer can be trained without a warm-up.
:::

### Warm-up

Usually a learning rate starts high and falls. For the transformer, it first **rises** in a straight line, and then falls like $1/\sqrt{\text{step}}$:

:::formula[Learning rate with warm-up]
$$
\eta=d^{-0.5}\cdot\min\!\big(n^{-0.5},\;n\cdot n_w^{-1.5}\big)
$$
:::

Here $n$ is the number of the step and $n_w=4000$ the number of warm-up steps. Both parts are equal when $n^{-0.5}=n\,n_w^{-1.5}$, that is at $n=n_w$. Before that point the rising part is smaller, afterwards the falling one. So the minimum switches over at the right moment by itself.

::viz{name=18-warmup}

## The whole picture

1. Input words → word vectors + position vectors.
2. Six encoder layers: self-attention, feed-forward. After each part: add and normalise.
3. Shifted output words → word vectors + position vectors.
4. Six decoder layers: masked self-attention, cross-attention to the encoder's result, feed-forward. Again add and normalise.
5. Linear layer and softmax → probabilities of the next word, at each position.

The word vectors are learnt together with the model. No word2vec is needed.

:::beyond[one half is enough: BERT and GPT]
[BERT](https://arxiv.org/abs/1810.04805) uses only the encoder. Each word sees both sides, and the model learns to fill in hidden words. It is good at understanding a text. [GPT](https://arxiv.org/abs/2005.14165) uses only the decoder without cross-attention. Each word sees only what comes before, and the model learns to predict the next word. It is good at writing. My other site, [LLMs, animated](https://lekenzi.github.io/LLM_site/), follows this story.
:::

A complete small transformer, trained for this page, translates a sentence:

::viz{name=f18-model}

## Worked example

:::example[The new vector of one word]
These are the starting values of the animation above. The word *enjoyed* has the query $q=(2,0)$. The keys of the three words are $(1,1)$, $(2,2)$, $(1,1)$, and their values $(1,1)$, $(0,4)$, $(1,2)$.

**Scores:** $q\cdot k=2,\;4,\;2$

**Scaled** by $\sqrt2=1.414$: $\;1.414,\;2.828,\;1.414$

**Softmax:** $e^{1.414}=4.11$ and $e^{2.828}=16.92$, sum $25.14$. The weights are $0.164,\;0.673,\;0.164$.

**Output:**

$$
\begin{aligned}z&=0.164\,(1,1)+0.673\,(0,4)\\&\quad+0.164\,(1,2)\\&=(0.33,\;3.18)\end{aligned}
$$

**Learning rate** at the peak: $512^{-0.5}\times4000^{-0.5}=0.0442\times0.0158=0.0007$.
:::

## In code

```python
import numpy as np

def softmax(E):
    E = np.exp(E - E.max(axis=-1, keepdims=True))
    return E / E.sum(axis=-1, keepdims=True)

def attention(X, WQ, WK, WV, causal=False):
    Q, K, V = X @ WQ, X @ WK, X @ WV
    E = Q @ K.T / np.sqrt(K.shape[1])
    if causal:
        E = np.where(np.tril(np.ones_like(E)) == 1, E, -np.inf)
    A = softmax(E)                              # each row adds up to 1
    return A @ V, A

X = np.array([[1.0, 0, 1], [0, 2, 0], [1, 1, 0]])
WQ = np.array([[1.0, 0], [0, 1], [1, 0]])
WK = np.array([[0.0, 1], [1, 1], [1, 0]])
WV = np.array([[1.0, 0], [0, 2], [0, 1]])
Z, A = attention(X, WQ, WK, WV)
assert np.allclose(Z[0], [0.33, 3.18], atol=0.01)

order = [2, 0, 1]                               # swap the words: the outputs swap with them
assert np.allclose(attention(X[order], WQ, WK, WV)[0], Z[order])

Y = X.copy(); Y[2] = 9                          # with the mask, a later word changes nothing before it
a, b = (attention(M, WQ, WK, WV, causal=True)[0] for M in (X, Y))
assert np.allclose(a[:2], b[:2])

def position(T, d):
    w = 10000.0 ** (-np.arange(0, d, 2) / d)
    P = np.zeros((T, d))
    P[:, 0::2], P[:, 1::2] = np.sin(np.outer(np.arange(T), w)), np.cos(np.outer(np.arange(T), w))
    return P
P = position(50, 64)
assert np.isclose(np.linalg.norm(P[3] - P[8]), np.linalg.norm(P[30] - P[35]))
```

## Common mistakes

:::trap[Easy to get wrong]
- **Dividing by $d_k$ instead of $\sqrt{d_k}$.** The variance is $d_k$, so the typical size is $\sqrt{d_k}$.
- **Masking after the softmax.** Setting weights to 0 afterwards leaves rows that don't add up to 1. Add $-\infty$ before it.
- **Mixing up the sources in cross-attention.** Queries come from the decoder, keys and values from the encoder.
- **"More heads mean more parameters."** Not here, because each head becomes narrower.
- **Forgetting the positions.** Without them, the model sees a bag of words.
- **"Transformers generate all words in parallel."** Only training is parallel. Writing a text still goes word by word.
:::

## How it compares

| | RNN with attention | CNN | Transformer |
|---|---|---|---|
| Steps one after another, for $T$ words | $T$ | 1 per layer | 1 per layer |
| Path between distant words | up to $T$ steps | several layers | 1 step |
| Pairs compared | encoder × decoder | none | all, $T^2$ |
| Knows the order? | yes, by itself | yes, by itself | only with position vectors |

The third row is the price: twice as many words need four times as many scores.

## Practice

::::practice[Try these before opening the answers]
1. A sentence has 10 words. How large is the matrix of attention weights in one head? And how many weights does an encoder with 6 layers and 8 heads compute?

:::answer
$10\times10$. In total $6\times8\times100=4800$.
:::

2. Why does each attention layer have $4d^2$ parameters, whatever the number of heads?

:::answer
All heads together have $h\times3\times d\times\frac dh=3d^2$. $W_O$ adds $d^2$.
:::

3. The first word of a decoder uses masked self-attention. What are its weights?

:::answer
It can only look at itself, so its weight is 1 and all others are 0.
:::

4. How far apart are two different one-hot position vectors?

:::answer
Always $\sqrt{1^2+1^2}=\sqrt2$, no matter how far apart the positions are.
:::

5. The learning rate with $d=512$ and 4000 warm-up steps: how large is it at step 1000, and at step 16,000?

:::answer
Step 1000 is a quarter of the way up: $0.0007/4\approx0.000175$. At step 16,000: $0.0442\times16000^{-0.5}\approx0.00035$, half the peak.
:::
::::

## In short

:::summary
- Self-attention: every word builds a new vector from all words, with weights $\text{softmax}(QK^\top/\sqrt{d_k})$.
- Several heads follow different relations at no additional cost.
- The decoder masks later words and looks at the encoder through cross-attention.
- Position vectors bring back the order of the words.
- Residual connections, layer norm and a warm-up make the deep stack trainable.
- All positions are computed at once in training. The price is $T^2$ scores.
:::
