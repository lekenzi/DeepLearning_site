---
n: 24
title: "Autoregressive models: NADE and MADE"
blurb: Can we compute the exact probability of a picture, without latent variables and without a partition function?
part: Probabilistic and generative models
source: Lecture 22
---
## The problem

RBMs and VAEs explain the data with latent variables. They pay for this with assumptions (given the latent variables, the pixels are independent) and with a $P(x)$ that nobody can compute exactly.

There is a way without any assumption. The chain rule holds for every distribution. For $x\in\{0,1\}^n$:

$$
p(x)=\prod_{k=1}^np(x_k\mid x_{<k})
$$

Here, $x_{<k}$ stands for $x_1,\dots,x_{k-1}$. The trouble is the number of parameters. A table for $p(x_k\mid x_{<k})$ has $2^{k-1}$ rows. Altogether, that makes $2^n-1$ numbers.

**Autoregressive models** keep the chain rule but replace the tables by a neural network. Each variable is predicted from the previous ones. (*Auto* means self: the data serves as its own input.)

## The intuition

:::idea
Predict the first pixel. Then the second from the first, the third from the first two, and so on. Each is a simple yes-or-no question for a network. All questions share the same weights.
:::

:::intuition[Continuing a story in turns]
Several people tell a story. Each one adds a single word and knows everything that was said before. The probability of the whole story is the product of the probabilities of the single words.

**Where the analogy breaks down**
- In a story, there is a natural order. Pixels have none. We simply choose one, such as line by line.
- Each narrator has their own mind. Here, all share most of their parameters.
:::

You already know such a model: the language model in chapter 17 predicts each word from the words before it.

## NADE

A network with $n$ inputs and $n$ outputs, where output $k$ gives $p(x_k=1\mid x_{<k})$. The catch: **output $k$ must not see $x_k$ or any later input.** Otherwise it could simply copy the answer.

The *Neural Autoregressive Distribution Estimator* ([Larochelle and Murray, 2011](https://proceedings.mlr.press/v15/larochelle11a.html)) solves this with a separate hidden vector for each output. It is computed only from the inputs that are allowed:

:::formula[NADE]
$$
\begin{aligned}h_k&=\sigma\big(W_{\cdot,<k}\,x_{<k}+b\big)\\y_k&=p(x_k=1\mid x_{<k})\\&=\sigma\big(V_kh_k+c_k\big)\end{aligned}
$$
:::

| Symbol | Shape | Meaning |
|---|---|---|
| $W_{\cdot,<k}$ | $d\times(k-1)$ | the first $k-1$ columns of $W\in\mathbb R^{d\times n}$ |
| $h_k$ | $d$ | hidden vector for output $k$ |
| $b$ | $d$ | bias, the same for all $k$ |
| $V_k$ | $1\times d$ | weights of output $k$, different for each $k$ |
| $c_k$ | 1 | bias of output $k$ |
| $y_k$ | 1 | probability that $x_k=1$ |

**How many parameters?**

- $W$ and $b$: $nd+d$. They are **shared** by all $k$.
- $V_k$ and $c_k$ for all $k$: $nd+n$.
- $h_1$ has no input. The lecture makes it a learnt vector of its own, with $d$ more.

$$
2nd+n+2d
$$

This is linear in $n$. For $n=784$ pixels and $d=500$, it makes 785,784 numbers instead of $2^{784}-1$.

(If you use the formula for $k=1$ as well, $h_1=\sigma(b)$, and the last $d$ aren't needed. The animation does it this way.)

### Training

For a training example, we know every $x_k$. So each output has a correct answer, and the loss is a sum of cross-entropies:

$$
-\sum_{k=1}^n\big[x_k\log y_k+(1-x_k)\log(1-y_k)\big]
$$

This is exactly $-\log p(x)$. Not a bound and not an approximation. And the gradient comes from ordinary backpropagation.

**Example:** if $x_3=1$ and the network says $q=(0.7,0.3)$ for the values 0 and 1, then this output contributes $-\ln0.3=1.20$.

### Sharing the work

At first sight, each $h_k$ needs a separate matrix product. But the sums only differ by one column:

:::formula[Reusing the sum]
$$
\begin{aligned}a_1&=b\\a_{k+1}&=a_k+W_{\cdot,k}\,x_k\\h_k&=\sigma(a_k)\end{aligned}
$$
:::

Each step costs $d$ instead of $kd$ operations. So all outputs together cost $O(nd)$ instead of $O(n^2d)$, about as much as an ordinary autoencoder.

### Generating

1. Compute $y_1$ and draw $x_1$ from it: 1 with probability $y_1$, otherwise 0.
2. Compute $h_2$ from $x_1$, then $y_2$, and draw $x_2$.
3. Continue to $x_n$.

One pixel at a time. For large pictures, that is slow, and it can't be done in parallel, because each pixel needs the ones before it.

::viz{name=24-nade}

The same process in motion:

::viz{name=f24-nade}

**Is NADE useful for abstraction?** Hardly. It has many hidden vectors, and each one only describes what is needed for the next pixel. Even $h_n$ is trained for nothing but $x_n$. That is different from an autoencoder, whose $h$ must be able to rebuild everything.

## MADE

An autoencoder also has $n$ inputs and $n$ outputs. Can we use it directly for the $n$ conditional probabilities? Not as it is: with full connections, every output sees every input, even its own.

The *Masked Autoencoder for Distribution Estimation* ([Germain and colleagues, 2015](https://arxiv.org/abs/1502.03509)) removes just those connections that would let an output see too much.

**Step 1: give every unit a number.**

- Input $k$ gets the number $k$, and so does output $k$.
- Every hidden unit gets a random number from 1 to $n-1$. The number $m$ means: "I may depend on at most the first $m$ inputs."

**Step 2: keep a connection only if it respects the numbers.**

:::formula[Masks]
$$
\begin{aligned}M_{ji}&=1\text{ if }m_i\le m_j&&\text{(into hidden)}\\M_{ji}&=1\text{ if }m_i<m_j&&\text{(into output)}\end{aligned}
$$

All others are 0. Each layer then uses $W\odot M$ instead of $W$.
:::

| Symbol | Meaning |
|---|---|
| $m_i$ | number of the unit $i$ in the lower layer |
| $m_j$ | number of the unit $j$ in the upper layer |
| $M$ | mask with zeros and ones, same shape as $W$ |
| $\odot$ | multiplication entry by entry |

Mind the difference: **"less than or equal" in the hidden layers, "less than" at the output.** Output 3 has to predict $x_3$, so it may only use units that have seen at most $x_1$ and $x_2$.

:::derive[Output $k$ never sees $x_k$ or anything later]
Suppose there is a path from input $i$ to output $k$, through the hidden units $u_1,\dots,u_L$. Every connection on it passed the mask. So

$$
i\le m_{u_1}\le\dots\le m_{u_L}<k
$$

Therefore $i<k$. No path from $x_i$ with $i\ge k$ exists.
:::

::viz{name=24-made}

The masks at work:

::viz{name=f24-made}

**Training** works as for NADE: a sum of cross-entropies. The gradient only flows through the connections that remain, similar to dropout. But here the mask has a purpose and doesn't change at random with every example.

**Computing** $p(x)$ needs only **one** pass through the network, because all inputs are known. **Generating** still needs $n$ passes: draw $x_1$, feed it in, read off $y_2$, draw $x_2$, and so on.

:::beyond[more tricks, and larger relatives]
The order of the inputs is arbitrary. The authors of MADE also train with several orders and masks, and average the predictions.

The idea scales to real pictures: PixelRNN and PixelCNN ([van den Oord and colleagues, 2016](https://arxiv.org/abs/1601.06759)) use recurrent networks and masked convolutions. The masked self-attention in the decoder of a transformer (chapter 18) follows the same principle, so GPT is an autoregressive model, too.
:::

## Worked example

:::example[The probability of $x=(1,1,0)$ under a small NADE]
$n=3$, $d=2$, $b=(0,-1)$, and all $c_k=0$. The first two columns of $W$ are $(1,0)$ and $(-1,2)$. The third is never used. The outputs have $V_1=(1,1)$, $V_2=(2,-1)$ and $V_3=(-1,2)$.

**Pixel 1:** $a_1=(0,-1)$, so $h_1=(0.500,\,0.269)$.

$$
y_1=\sigma(0.769)=0.683
$$

**Pixel 2:** $x_1=1$, so add column 1. $a_2=(1,-1)$ and $h_2=(0.731,\,0.269)$.

$$
y_2=\sigma(1.462-0.269)=0.767
$$

**Pixel 3:** $x_2=1$, so add column 2. $a_3=(0,1)$ and $h_3=(0.500,\,0.731)$.

$$
y_3=\sigma(-0.5+1.462)=0.724
$$

**All together:** $x_3=0$, so the last factor is $1-y_3$.

$$
p(x)=0.683\cdot0.767\cdot0.276=0.145
$$

The loss is $-\ln0.145=1.93$.
:::

## In code

```python
import numpy as np
from itertools import product

sig = lambda x: 1 / (1 + np.exp(-x))

def nade(x, W, b, V, c):
    a, y = b.copy(), []
    for k in range(len(x)):
        y.append(sig(V[k] @ sig(a) + c[k]))
        a = a + W[:, k] * x[k]                        # reuse the sum
    return np.array(y)

prob = lambda x, y: np.prod(np.where(x == 1, y, 1 - y))
W = np.array([[1, -1, 0], [0, 2, 0.0]])
b, c = np.array([0, -1.0]), np.zeros(3)
V = np.array([[1, 1], [2, -1], [-1, 2.0]])
x = np.array([1, 1, 0])
print(nade(x, W, b, V, c).round(3), prob(x, nade(x, W, b, V, c)).round(3))   # 0.145
total = sum(prob(np.array(v), nade(np.array(v), W, b, V, c)) for v in product((0, 1), repeat=3))
assert np.isclose(total, 1)                           # a real distribution

# MADE: masks from numbers
rng = np.random.default_rng(1)
n = 4
m = [np.arange(1, n + 1), rng.integers(1, n, 8), rng.integers(1, n, 8), np.arange(1, n + 1)]
M = [m[l + 1][:, None] >= m[l][None, :] for l in range(2)] + [m[3][:, None] > m[2][None, :]]
paths = M[2].astype(int) @ M[1].astype(int) @ M[0].astype(int)     # number of ways from input to output
assert np.all(np.triu(paths) == 0)                    # output k sees only inputs before k
print(paths)
```

## Common mistakes

:::trap[Easy to get wrong]
- **"≤" at the output as well.** Then output $k$ sees $x_k$, copies it, and reaches a loss of 0 without learning anything.
- **$W_{\cdot,<k}$ has $k-1$ columns, not $k$.**
- **Believing that the chain rule is an assumption.** It is always true. The network with shared weights is the restriction.
- **"MADE generates in one pass."** Only computing $p(x)$ takes one pass.
- **Taking $h_n$ as a description of the picture.** It only serves the last pixel.
- **Changing the order at test time.** The model was trained for one order (or for a known set of them).
:::

## How it compares

| | Full table | NADE | MADE |
|---|---|---|---|
| Parameters | $2^n-1$ | $2nd+n+2d$ | like an autoencoder |
| Hidden vectors | – | one per output | shared by all outputs |
| How is cheating prevented? | – | only the allowed columns of $W$ | masks |
| Exact $p(x)$ | yes | yes, in $n$ small steps | yes, in one pass |
| Generating | $n$ steps | $n$ steps | $n$ passes |
| Several hidden layers | – | expensive | easy |

## Practice

::::practice[Try these before opening the answers]
1. How many parameters does a NADE with $n=100$ and $d=20$ have by the formula in the lecture?

:::answer
$2\cdot100\cdot20+100+2\cdot20=4140$.
:::

2. In MADE, no hidden unit may have the number $n$. Why?

:::answer
It would depend on $x_n$. No output may use it, because even output $n$ only takes units with a number below $n$. So it would be useless.
:::

3. All hidden units happen to get the number 3, with $n=4$. What does each output see?

:::answer
Outputs 1, 2 and 3 see nothing, only output 4 has connections. The model is much weaker, but it isn't wrong.
:::

4. Does it matter whether you compute $p(x)$ or generate $x$?

:::answer
For the speed, yes. For $p(x)$, all inputs are known and all outputs can be computed at once. When generating, each value has to be drawn before the next can be computed.
:::
::::

## In short

:::summary
- Autoregressive models use the chain rule: $p(x)=\prod_kp(x_k\mid x_{<k})$. No latent variables, no assumption of independence.
- NADE computes a separate hidden vector for each output, with shared weights. The number of parameters is linear in $n$.
- The loss is exactly $-\log p(x)$, and is trained with backpropagation.
- MADE is an autoencoder with masks. Numbers on the units make sure that output $k$ sees only $x_{<k}$.
- Generating is slow, one variable after the other. Neither model is made for abstraction.
:::
