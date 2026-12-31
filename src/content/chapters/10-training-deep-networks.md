---
n: 10
title: Training deep networks
blurb: Backpropagation was known in 1986, yet deep networks hardly trained until 2006. What was missing?
part: Making networks work
source: Lecture 9 and the Week 7 slides
---
## The problem

Backpropagation became popular in 1986. In theory it works for any number of layers. In practice, networks with many layers didn't learn. After many epochs the loss had barely moved.

The gradient of a weight is proportional to the input of that weight, and it is a long product of slopes and weights from all the later layers. If the inputs are nearly zero, or if the product shrinks, the early layers learn nothing.

:::key
Training a deep network is a game of keeping two signals alive: the **activations** on the way forward, and the **gradients** on the way back.
:::

This chapter follows the four ideas that fixed it: pre-training, better activation functions, better starting weights, and batch normalisation.

## The intuition

:::idea
A signal passes through many layers, and each one multiplies it by something. If the factors are below 1, it dies out. If they are above 1, it explodes. Every trick in this chapter keeps the factor close to 1.
:::

:::intuition[A whispered message]
Children stand in a line and pass a message on by whispering. If each one speaks a little more quietly than the last, the message is silent after ten children. If each one speaks a little louder, the last one is shouting. The message only gets through if everyone keeps the volume.

**Where the analogy breaks down**
- In a network the message travels both ways. A choice that keeps the forward signal steady must also suit the gradient on its way back.
- A child passes on one message. A layer mixes many signals, so we can only talk about their typical size.
:::

## Unsupervised pre-training

In 2006, [Hinton and Salakhutdinov](https://doi.org/10.1126/science.1127647) showed a way to train deep networks: don't start from random weights.

1. Train the first layer as an autoencoder: rebuild the input $x$ from $h_1$. (The paper used restricted Boltzmann machines, see chapter 21. The idea is the same.)
2. Freeze it. Train the second layer to rebuild $h_1$ from $h_2$.
3. Go on like this up to the last hidden layer.
4. Add the output layer, and train the whole network on the real task. This last step is called **fine-tuning**.

It is "greedy" because each layer is trained for itself, without a view of the final goal.

**Why does it help?** There are two possible explanations.
- *Better optimisation:* without it, we can't even get the training error down. Experiments show that this happens mainly when the network, and especially its last layer, is small. A large last layer reaches zero training error anyway. ([Larochelle and colleagues, 2009](https://jmlr.org/papers/v10/larochelle09a.html))
- *Better regularisation:* it restricts the weights to regions where the layers describe the input well. In this view the reconstruction error acts as an extra term $\Omega(\theta)$.

Pre-training also makes the result depend less on the random start ([Erhan and colleagues, 2009](https://proceedings.mlr.press/v5/erhan09a.html)). A common reading is that it is simply a good **initialisation**. That raised the question: can we get one more cheaply?

Step by step:

::viz{name=f10-pretraining}

## Activation functions

Without a non-linear function, depth is useless: $W_3W_2W_1x$ is just one matrix times $x$. So we need one. But which?

::viz{name=10-activation}

All of them in motion, each with its slope:

::viz{name=f10-activations}

### Sigmoid: three problems

**1. It saturates.** Its slope is $\sigma(x)(1-\sigma(x))$, at most $0.25$. Far from zero it is almost 0, and then the gradient vanishes.

**2. Its outputs are never negative.** Look at a unit with the inputs $h_1,h_2>0$ and the sum $a=w_1h_1+w_2h_2$. Then

$$
\nabla w_1=\frac{\partial\mathscr L}{\partial a}h_1,\qquad\nabla w_2=\frac{\partial\mathscr L}{\partial a}h_2
$$

Both share the first factor, and $h_1,h_2$ are positive. So for one example, **all gradients of the unit have the same sign**. If the best step is "increase $w_1$, decrease $w_2$", it isn't possible. The path has to zigzag. (Averaging over a mini-batch softens this.)

**3. It needs an exponential function**, which is slower than a comparison.

### Tanh

$\tanh$ runs from $-1$ to $1$, so it is centred on zero. Its slope is $1-\tanh^2(x)$, at most 1. It still saturates.

### ReLU

:::formula[Rectified linear unit]
$$
\text{ReLU}(x)=\max(0,x)
$$
:::

It doesn't saturate for positive inputs, it is very cheap, and in practice networks learn much faster with it. Is it really non-linear? Yes: with two of them we can already build a step with a ramp, $\max(0,x+1)-\max(0,x-1)$, which looks like a sigmoid with corners. The similar function $\min(\max(0,x),6)$ is known as ReLU6.

:::trap[Dead units]
Suppose a large gradient pushes the bias far below zero, so that $w^\top x+b<0$ for **every** training example. Then the output is 0 and the slope is 0. The gradient of all its weights is 0, so they never change again. The unit is dead.

This happens more often with a high learning rate. Remedies: a smaller rate, a small positive bias at the start (such as 0.01), or one of the variants below.
:::

### The relatives of ReLU

| Name | Formula | Idea |
|---|---|---|
| Leaky ReLU | $\max(0.01x,x)$ | a small slope on the left, so units can't die |
| Parametric ReLU | $\max(\alpha x,x)$ | learn $\alpha$ |
| [ELU](https://arxiv.org/abs/1511.07289) | $x$ if $x>0$, else $\alpha(e^x-1)$ | smooth on the left, mean closer to 0 |
| [SELU](https://arxiv.org/abs/1706.02515) | $\lambda\cdot$ELU with $\lambda\approx1.0507$ and $\alpha\approx1.6733$ | mean 0 and variance 1 keep themselves |
| [Maxout](https://arxiv.org/abs/1302.4389) | $\max(w_1^\top x+b_1,\;w_2^\top x+b_2)$ | learn the shape, at twice the parameters |
| [GELU](https://arxiv.org/abs/1606.08415) | $x\,\Phi(x)$ | see below |
| [Swish](https://arxiv.org/abs/1710.05941) | $x\,\sigma(\beta x)$ | found by an automatic search |
| SiLU | $x\,\sigma(x)$ | Swish with $\beta=1$ |

**Maxout and dropout.** Maxout with $k$ lines contains ReLU and leaky ReLU as special cases. The slides explain it through dropout: a unit sees several candidate inputs, and only the one that responds most strongly passes on its value and learns.

:::derive[Where does GELU come from?]
ReLU multiplies $x$ by 1 or 0, depending on its sign. Dropout multiplies $x$ by 1 or 0 at random. Combine the two: multiply $x$ by a random $m$ that is 1 with probability $\Phi(x)$, where $\Phi(x)=P(Z\le x)$ for a standard normal $Z$. Large inputs are nearly always kept, very negative ones nearly always dropped. The expected value is

$$
\begin{aligned}\mathbb E[mx]&=\Phi(x)\cdot1\cdot x\\&\quad+(1-\Phi(x))\cdot0\cdot x\\&=x\,\Phi(x)\end{aligned}
$$

A handy approximation is $x\,\sigma(1.702x)$. That is Swish with $\beta=1.702$.
:::

**In practice:** ReLU is the standard choice for convolutional networks, GELU and SiLU for transformers. Tanh and sigmoid live on inside LSTMs and GRUs, where a value between 0 and 1 is exactly what a gate needs.

What does the choice do to a deep network? Follow the gradient back through ten layers:

::viz{name=f10-gradient}

## Starting weights

### Why not zero?

If all weights of a layer are equal, all its units compute the same output. Then they get the same gradient, make the same step, and stay equal forever. The layer behaves like a single unit. **Random numbers break the symmetry.** (Biases may start at zero.)

### How large?

::viz{name=10-signal}

Try the four settings with tanh, then with ReLU:
- **0.01**: after a few layers all activations are practically 0. The gradients vanish too.
- **1**: nearly all tanh units sit at $-1$ or $1$.
- **$1/\sqrt n$**: the signal survives.
- **$\sqrt{2/n}$** with ReLU: the signal keeps its size.

:::derive[The right variance]
Let $a=\sum_{i=1}^nw_ix_i$, with independent weights and inputs that all have mean 0. For independent variables with mean 0, the variance of a product is the product of the variances:

$$
\begin{aligned}\text{Var}(a)&=\sum_{i=1}^n\text{Var}(w_i)\text{Var}(x_i)\\&=\big(n\,\text{Var}(w)\big)\text{Var}(x)\end{aligned}
$$

So each layer multiplies the variance by $n\,\text{Var}(w)$. After $k$ layers (without activation functions):

$$
\text{Var}(a_k)=\big(n\,\text{Var}(w)\big)^k\,\text{Var}(x)
$$

To avoid both shrinking and exploding, we need $n\,\text{Var}(w)=1$. Draw $z$ from a standard normal distribution and use $w=z/\sqrt n$. Then $\text{Var}(w)=1/n$.
:::

**ReLU needs a factor of 2.** It sets half of the values to 0. For a symmetric $a$ with mean 0, this halves the mean square: $\mathbb E[\text{ReLU}(a)^2]=\frac12\text{Var}(a)$. So the next layer has only half the variance, unless we double the variance of the weights.

:::formula[Two starting rules]
$$
\begin{aligned}\text{tanh (Xavier):}\quad&\text{Var}(w)=\frac1n\\\text{ReLU (He):}\quad&\text{Var}(w)=\frac2n\end{aligned}
$$
:::

Here $n$ is the number of inputs of the unit. [Glorot and Bengio (2010)](https://proceedings.mlr.press/v9/glorot10a.html), after whom "Xavier" is named, also look at the way back, and use $\frac2{n_{\text{in}}+n_{\text{out}}}$. The factor for ReLU comes from [He and colleagues (2015)](https://arxiv.org/abs/1502.01852).

:::wrong["saturated units: all gradients will be close to 0"]
The lecture says this about large starting weights. For each single saturated unit it is true: its slope is close to 0. But the gradient on its way back is also multiplied by the **weights**, and those are large. In the animation (tanh, spread 1) the gradient even grows, from 0.24 in the last layer to about 240 in the first. A few unsaturated units pass on huge values. Either way the start is bad, but it is wrong to expect only vanishing gradients.
:::

## Batch normalisation

Good starting weights only help at the start. During training the weights change, and so do the inputs of every later layer. Each layer has to learn from inputs whose distribution keeps moving.

[Ioffe and Szegedy (2015)](https://arxiv.org/abs/1502.03167) suggested: if we want inputs with mean 0 and variance 1, why not simply **make** them so, in every layer and for every mini-batch?

:::formula[Batch normalisation of one unit]
$$
\begin{aligned}\mu&=\frac1m\sum_{i=1}^ma_i&\sigma^2&=\frac1m\sum_{i=1}^m(a_i-\mu)^2\\\hat a_i&=\frac{a_i-\mu}{\sqrt{\sigma^2+\epsilon}}&y_i&=\gamma\hat a_i+\beta\end{aligned}
$$
:::

| Symbol | Meaning |
|---|---|
| $a_i$ | the input of this unit's activation for example $i$ of the mini-batch |
| $m$ | the size of the mini-batch |
| $\mu,\sigma^2$ | mean and variance of this unit over the mini-batch |
| $\epsilon$ | a tiny number, against division by zero |
| $\gamma,\beta$ | learnt scale and shift, one pair per unit |

::viz{name=10-batchnorm}

The same steps as a film:

::viz{name=f10-batchnorm}

**Why $\gamma$ and $\beta$?** Mean 0 and variance 1 may not be the best for this layer. For tanh, it would keep most values in the nearly linear part. So the network may choose. If it learns $\gamma=\sigma$ and $\beta=\mu$, it gets the original values back.

**Is this legal?** Yes. Every step can be differentiated, so gradients flow through it, also through $\mu$ and $\sigma$.

::viz{name=10-bntrain}

:::beyond[batch norm at test time]
A single test example has no batch. So during training we keep running averages of $\mu$ and $\sigma^2$, and use these fixed numbers at test time. The prediction then no longer depends on which other examples happen to be in the batch. This is also in the [original paper](https://arxiv.org/abs/1502.03167). In PyTorch, `model.eval()` switches over.
:::

:::beyond[why it works is still debated]
The original explanation was that batch norm reduces the "internal covariate shift", the moving input distributions described above. [Santurkar and colleagues (2018)](https://arxiv.org/abs/1805.11604) tested this. They added noise after batch norm to bring the shift back, and the networks still trained well. Their explanation: batch norm makes the loss surface **smoother**, so larger steps are safe.
:::

:::beyond[layer norm and RMSNorm]
Batch norm is awkward for small batches and for sequences. [Layer norm](https://arxiv.org/abs/1607.06450) takes the mean and variance over the units of **one example** instead. [RMSNorm](https://arxiv.org/abs/1910.07467) leaves out the mean, and only divides by the root mean square: $\hat a_j=a_j\big/\sqrt{\frac1n\sum_ka_k^2}$. We'll meet both again in chapter 18.
:::

## Worked example

:::example[Two calculations by hand]
**How fast does a signal die?** A network has $n=100$ units per layer and weights with standard deviation 0.05.

$$
n\,\text{Var}(w)=100\times0.0025=0.25
$$

Each layer halves the standard deviation. After 10 linear layers it is $0.5^{10}\approx0.001$ of the original. The rule $1/\sqrt n$ says: use 0.1.

**Batch norm.** The values are $4,7,5,9,6$, with $\gamma=1.5$ and $\beta=0.5$.

- Mean: $\mu=31/5=6.2$
- Variance: $(4.84+0.64+1.44+7.84+0.04)/5=2.96$, so $\sigma=1.720$
- Normalised: $-1.28,\;0.47,\;-0.70,\;1.63,\;-0.12$
- Scaled and shifted: $-1.42,\;1.20,\;-0.55,\;2.94,\;0.33$
:::

## In code

```python
import numpy as np
rng = np.random.default_rng(0)

def spread(scale, act, layers=10, n=300):
    h = rng.normal(size=(200, n))
    for _ in range(layers):
        h = act(h @ (scale * rng.normal(size=(n, n))))
    return h.std()

relu = lambda a: np.maximum(0, a)
n = 300
print(spread(0.01, np.tanh))                 # practically 0
print(spread(1 / np.sqrt(n), relu))          # small
print(spread(np.sqrt(2 / n), relu))          # healthy
assert spread(0.01, np.tanh) < 1e-6
assert 0.3 < spread(np.sqrt(2 / n), relu) < 3

def batch_norm(a, gamma, beta, eps=1e-5):
    mu, var = a.mean(axis=0), a.var(axis=0)  # one mean per unit, over the batch
    return gamma * (a - mu) / np.sqrt(var + eps) + beta

a = np.array([[4.0], [7], [5], [9], [6]])
y = batch_norm(a, 1.5, 0.5)
assert np.allclose(y.ravel(), [-1.42, 1.20, -0.55, 2.94, 0.33], atol=0.01)
```

## Common mistakes

:::trap[Easy to get wrong]
- **Starting all weights at zero.** Biases, yes. Weights, no.
- **Averaging over the wrong axis.** Batch norm: over the examples, for each unit. Layer norm: over the units, for each example.
- **Forgetting evaluation mode.** Then the test result depends on the other examples in the batch.
- **Using batch norm with tiny batches.** With 2 examples, the mean and variance are mostly noise.
- **Keeping the bias before batch norm.** Subtracting the mean cancels it. $\beta$ does its job.
- **Using the $1/n$ rule with ReLU in a very deep network.** The signal power halves in every layer.
:::

## How it compares

| Activation | Range | Largest slope | Saturates? | Can die? |
|---|---|---|---|---|
| Sigmoid | 0 to 1 | 0.25 | both sides | no, but it stalls |
| Tanh | −1 to 1 | 1 | both sides | no, but it stalls |
| ReLU | from 0 | 1 | left | yes |
| Leaky ReLU | all | 1 | no | no |
| ELU ($\alpha=1$) | from −1 | 1 | left | hardly |
| GELU | from about −0.17 | about 1.13 | left | hardly |

## Practice

::::practice[Try these before opening the answers]
1. A sigmoid network has 8 layers. What is the largest possible product of the slopes?

:::answer
$0.25^8\approx0.000015$. The weights would have to be large to make up for it.
:::

2. A layer has 512 inputs. Which standard deviation do you choose for ReLU, and which for tanh?

:::answer
ReLU: $\sqrt{2/512}=0.0625$. Tanh: $\sqrt{1/512}=0.0442$.
:::

3. How many parameters does batch norm add to a layer with 256 units? How many of its numbers are not learnt?

:::answer
512 learnt parameters: $\gamma$ and $\beta$ for each unit. In addition 512 running averages, which aren't trained by gradient descent.
:::

4. A ReLU unit has the output 0 for the current example. Is it dead?

:::answer
Not necessarily. It is only dead if it gives 0 for all examples. If another one activates it, it can go on learning.
:::
::::

## In short

:::summary
- Deep networks failed because the signals, forward and backward, vanished or exploded.
- Layer-wise pre-training was the first remedy. Today a good random start does the job.
- Sigmoid saturates and isn't centred on zero. ReLU is cheap and doesn't saturate on the right, but units can die.
- Choose $\text{Var}(w)=1/n$ for tanh and $2/n$ for ReLU.
- Batch norm standardises every unit over the mini-batch, then lets the network choose scale and shift.
:::
