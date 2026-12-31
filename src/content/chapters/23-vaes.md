---
n: 23
title: Variational autoencoders
blurb: Can an autoencoder generate new pictures, and not just copy old ones?
part: Probabilistic and generative models
source: Lecture 21
---
## The problem

An autoencoder (chapter 8) learns a good short description $h$ of its input. Can we also use it to *generate*? Remove the encoder, feed some $h$ to the decoder, and look at the result.

In practice this fails. $h$ has many dimensions, and only few of its values belong to real inputs. Between them lies empty space where the decoder never trained. Which $h$ should we choose? The autoencoder can't tell, because it learns a *point* for each input and no distribution.

An RBM (chapters 21 and 22) has a distribution. But it requires long Markov chains or a rough approximation.

The **variational autoencoder** (VAE) combines the two. It has the structure of an autoencoder, is trained by backpropagation, and learns distributions: $Q(z\mid X)$ for abstraction and $P(X\mid z)$ for generation. It was introduced by [Kingma and Welling (2013)](https://arxiv.org/abs/1312.6114).

(From here on, the latent variables are called $z$, as in the literature.)

## The intuition

:::idea
Let the encoder answer with a small cloud instead of a point. Push all clouds together so that they fill a standard normal distribution without gaps. Then every $z$ from that normal distribution means something to the decoder.
:::

:::intuition[A map of music]
You put your songs on a map. If each song is just a dot anywhere you like, a random spot on the map means nothing. Now two rules apply: every song covers a small area, and all songs must share one round table. So similar songs have to lie side by side, and any spot on the table lies in or between songs.

**Where the analogy breaks down**
- You know what "similar" means. The VAE only knows that overlapping areas must be decoded in the same way, so it puts similar inputs there.
- The table has two dimensions. A latent space often has dozens, and hardly any point near its centre.
:::

## First view: a neural network

### Encoder

What does it mean that a network outputs a distribution? It outputs the **parameters** of a distribution. We assume a normal distribution, so these are a mean and a covariance matrix:

$$
Q_\theta(z\mid X)=\mathcal N\big(\mu(X),\Sigma(X)\big)
$$

$\Sigma$ is taken to be diagonal: one variance $\sigma_j^2$ for each latent dimension.

### Decoder

It takes a $z$ and outputs the parameters of a distribution over $X$. For real numbers, we take a normal distribution with variance 1. The network $f_\phi$ predicts its mean:

$$
P_\phi(X\mid z)=\mathcal N\big(f_\phi(z),I\big)
$$

### Loss

Two wishes. The input should be likely again after encoding and decoding. And $Q(z\mid X)$ should stay close to a fixed distribution $P(z)=\mathcal N(0,I)$, the **prior**:

:::formula[Loss of a VAE for one example]
$$
\begin{aligned}l_i(\theta,\phi)&=-\mathbb E_{z\sim Q_\theta(z\mid x_i)}\big[\log P_\phi(x_i\mid z)\big]\\&\quad+\text{KL}\big(Q_\theta(z\mid x_i)\,\|\,P(z)\big)\end{aligned}
$$
:::

| Symbol | Meaning |
|---|---|
| $x_i$ | training example $i$ |
| $z$ | latent vector with $k$ dimensions |
| $\theta$, $\phi$ | parameters of the encoder and of the decoder |
| $\mu(X),\Sigma(X)$ | mean and covariance, outputs of the encoder |
| $P(z)$ | prior: the distribution from which we later draw |
| $\text{KL}(Q\|P)$ | Kullback–Leibler divergence $\mathbb E_Q[\log Q-\log P]\ge0$. It is 0 only for $Q=P$ |

The first term is the **reconstruction loss**. The second is a **regulariser**. Without it, the encoder would cheat: it would make each cloud tiny and place it far from all others. Then we would be back at the ordinary autoencoder. (Compare the noise in the denoising autoencoder of chapter 8.)

::viz{name=23-kl}

### Isn't a normal distribution too simple?

Pictures certainly aren't normally distributed. But $P(z)$ is only the raw material. A function can turn a simple distribution into a complicated one. The lecture shows this with

$$
f(z)=\frac z{10}+\frac z{\|z\|}
$$

::viz{name=23-ring}

The first layers of the decoder can learn such a transformation if it helps.

And how the latent space forms during training:

::viz{name=f23-clouds}

## Second view: a graphical model

Think of $z$ and $X$ as random variables with an arrow $z\to X$. First the causes are drawn (which digit, how large, how slanted), then the picture:

$$
P(X,z)=P(z)\,P(X\mid z)
$$

We want to infer the causes from the picture. By Bayes' rule,

$$
\begin{aligned}P(z\mid X)&=\frac{P(X\mid z)\,P(z)}{P(X)}\\P(X)&=\int P(X\mid z)\,P(z)\,dz\end{aligned}
$$

The integral runs over all dimensions of $z$ and is intractable. An RBM would take samples from a chain. The VAE does something else: it turns the question into an **optimisation problem**. Take a simple family $Q_\theta(z\mid X)$, and adjust $\theta$ until it is as close as possible to the true $P(z\mid X)$. This is called **variational inference**.

:::derive[The ELBO]
Start with the divergence we would like to minimise. All averages are over $z\sim Q_\theta(z\mid X)$:

$$
\begin{aligned}&\text{KL}\big(Q(z\mid X)\,\|\,P(z\mid X)\big)\\&=\mathbb E_Q\big[\log Q(z\mid X)-\log P(z\mid X)\big]\end{aligned}
$$

Insert $\log P(z\mid X)=\log P(X\mid z)+\log P(z)-\log P(X)$. $\log P(X)$ doesn't depend on $z$, so it leaves the average:

$$
\begin{aligned}&=\mathbb E_Q\big[\log Q(z\mid X)-\log P(z)\big]\\&\quad-\mathbb E_Q\big[\log P(X\mid z)\big]+\log P(X)\end{aligned}
$$

The first average is again a divergence. Solve for $\log P(X)$:

$$
\begin{aligned}\log P(X)&=\mathbb E_Q\big[\log P(X\mid z)\big]\\&\quad-\text{KL}\big(Q(z\mid X)\,\|\,P(z)\big)\\&\quad+\text{KL}\big(Q(z\mid X)\,\|\,P(z\mid X)\big)\end{aligned}
$$

The last term can't be computed, but it is never negative. Leave it out, and a lower bound remains.
:::

:::formula[Evidence lower bound (ELBO)]
$$
\begin{aligned}\log P(X)&\ge\mathbb E_Q\big[\log P(X\mid z)\big]\\&\quad-\text{KL}\big(Q(z\mid X)\,\|\,P(z)\big)\end{aligned}
$$
:::

This is exactly the negative loss from the first view. So minimising the loss pushes up a lower bound of the log-likelihood.

:::note[Not quite the same thing]
The lecture says that maximising the bound is the same as maximising $\log P(X)$. It is the same only if $Q$ hits the true $P(z\mid X)$ exactly. Otherwise a gap remains, namely the last divergence.
:::

## Computing the loss

**The KL term** has a closed form for two normal distributions:

$$
\begin{aligned}&\text{KL}\big(\mathcal N(\mu,\Sigma)\,\|\,\mathcal N(0,I)\big)\\&=\tfrac12\big(\text{tr}\,\Sigma+\mu^\top\mu-k-\log\det\Sigma\big)\\&=\tfrac12\sum_{j=1}^k\big(\sigma_j^2+\mu_j^2-1-\log\sigma_j^2\big)\end{aligned}
$$

:::derive[For one dimension]
With $\log\mathcal N(z;\mu,\sigma^2)=-\tfrac12\log(2\pi\sigma^2)-\frac{(z-\mu)^2}{2\sigma^2}$:

$$
\begin{aligned}\text{KL}&=\mathbb E_Q\Big[-\tfrac12\log\sigma^2\\&\qquad-\frac{(z-\mu)^2}{2\sigma^2}+\frac{z^2}2\Big]\end{aligned}
$$

Under $Q$, $\mathbb E[(z-\mu)^2]=\sigma^2$ and $\mathbb E[z^2]=\mu^2+\sigma^2$. So

$$
\text{KL}=\tfrac12\big(-\log\sigma^2-1+\mu^2+\sigma^2\big)
$$

For independent dimensions, the terms add up.
:::

**The reconstruction term** is an average over $z$. It is estimated with a **single** sample. That is rough, but it averages out over many training steps. With variance 1 in the decoder,

$$
\log P(X\mid z)=C-\tfrac12\|X-f_\phi(z)\|^2
$$

So the loss for one example is, up to a constant,

$$
\begin{aligned}&\tfrac12\|x_i-f_\phi(z)\|^2\\&+\tfrac12\sum_j\big(\sigma_j^2+\mu_j^2-1-\log\sigma_j^2\big)\end{aligned}
$$

:::note[A missing one half]
On pages 31 and 34 of the lecture, the factor $\tfrac12$ in front of the squared distance is lost. That isn't harmless: it doubles the weight of the reconstruction compared with the KL term.
:::

### The reparameterisation trick

One problem remains. Between encoder and decoder, a $z$ is *drawn*. You can't take the derivative of rolling dice, so no gradient reaches the encoder.

The solution: move the randomness to an additional input. Draw $\epsilon$ first, and then compute $z$:

:::formula[Reparameterisation]
$$
\epsilon\sim\mathcal N(0,I),\qquad z=\mu+\sigma\odot\epsilon
$$
:::

$z$ has the same distribution as before. But now it is an ordinary function of $\mu$ and $\sigma$, with $\partial z/\partial\mu=1$ and $\partial z/\partial\sigma=\epsilon$. Backpropagation passes through.

(With a full covariance matrix, it would be $z=\mu+\Sigma^{1/2}\epsilon$. The lecture writes $\Sigma$ in one place.)

::viz{name=23-sample}

One point on its way through the whole model:

::viz{name=f23-vae}

## Using it

**Abstraction:** give $X$ to the encoder, compute $\mu$ and $\sigma$, draw $\epsilon\sim\mathcal N(0,I)$ and take $z=\mu+\sigma\odot\epsilon$. Often one simply takes $z=\mu$.

**Generation:** throw away the encoder, draw $z\sim\mathcal N(0,I)$ and compute $f_\phi(z)$. This works because training pushed the clouds of all examples *together* towards $\mathcal N(0,I)$. So the decoder has seen similar $z$ before.

::viz{name=23-elbo}

The animation trains a VAE on points in the plane (with a decoder variance of 0.05, because the data is so small). The weight of the KL term isn't part of the lecture. For a real VAE it is 1. Set it to 0 and to 20 to see what each part of the loss does.

:::beyond[posterior collapse]
If the decoder is very strong, it can ignore $z$ completely. Then $Q(z\mid X)$ becomes equal to the prior, the KL term is 0, and $z$ says nothing about the input. [Bowman and colleagues (2015)](https://arxiv.org/abs/1511.06349) met this with recurrent decoders for text. They slowly raised the weight of the KL term from 0 to 1 during training, and hid some of the words from the decoder.
:::

## Worked example

:::example[One training example with one latent value]
$x=2$. The encoder gives $\mu=1$ and $\sigma=0.5$. The decoder is $f(z)=1.5z$.

**KL:** $\tfrac12(0.25+1-1-\ln0.25)=\tfrac12(0.25+1.386)=0.818$.

**Sample:** $\epsilon=0.4$, so $z=1+0.5\cdot0.4=1.2$ and $\hat x=1.8$.

**Reconstruction:** $\tfrac12(2-1.8)^2=0.02$. **Loss:** $0.838$.

**Gradients:** $\frac{\partial}{\partial z}\tfrac12(x-1.5z)^2=-1.5\cdot0.2=-0.3$. So

$$
\begin{aligned}\frac{\partial l}{\partial\mu}&=-0.3+\mu=0.7\\\frac{\partial l}{\partial\sigma}&=-0.3\cdot0.4+\sigma-\tfrac1\sigma\\&=-0.12+0.5-2=-1.62\end{aligned}
$$

A gradient step lowers $\mu$ and raises $\sigma$. The KL term dominates here: it pulls the cloud towards the centre and makes it wider.
:::

## In code

```python
import numpy as np

def loss(mu, sigma, eps, x=2.0, w=1.5):
    z = mu + sigma * eps
    kl = 0.5 * (sigma**2 + mu**2 - 1 - np.log(sigma**2))
    return 0.5 * (x - w * z) ** 2 + kl

mu, sigma, eps, h = 1.0, 0.5, 0.4, 1e-6
print(round(loss(mu, sigma, eps), 3))                                     # 0.838
assert np.isclose((loss(mu + h, sigma, eps) - loss(mu - h, sigma, eps)) / 2 / h, 0.7)
assert np.isclose((loss(mu, sigma + h, eps) - loss(mu, sigma - h, eps)) / 2 / h, -1.62)

# the ELBO is a lower bound: here ln P(x) is known, because x ~ N(0, 1 + w^2)
x, w = 2.0, 1.5
lnp = -0.5 * np.log(2 * np.pi * (1 + w**2)) - x**2 / 2 / (1 + w**2)

def elbo(mu, s2):
    rec = -0.5 * np.log(2 * np.pi) - 0.5 * ((x - w * mu) ** 2 + w**2 * s2)
    return rec - 0.5 * (s2 + mu**2 - 1 - np.log(s2))

best = elbo(w * x / (1 + w**2), 1 / (1 + w**2))                          # the true posterior
assert np.isclose(best, lnp) and elbo(1.0, 0.25) < lnp
print(round(lnp, 4), round(elbo(1.0, 0.25), 4))
```

The last lines show the gap: with the true posterior the bound is exact, with any other $Q$ it lies below.

## Common mistakes

:::trap[Easy to get wrong]
- **Leaving out the KL term.** Then it is an autoencoder with noise, and generating from $\mathcal N(0,I)$ doesn't work.
- **The wrong direction.** The loss contains $\text{KL}(Q\|P)$. The two directions give different values.
- **Drawing $\epsilon$ from $\mathcal N(\mu,\Sigma)$.** It comes from $\mathcal N(0,I)$. $\mu$ and $\sigma$ are used in the next step.
- **"Every single $Q(z\mid X)$ should equal the prior."** Then $z$ would contain nothing about $X$. The clouds *together* should fill the prior.
- **Mixing up $\sigma$, $\sigma^2$ and $\log\sigma^2$.** Networks usually output $\log\sigma^2$, because it may take any value.
- **Showing $f_\phi(z)$ and calling it a sample.** It is the mean. For a real sample, noise would have to be added.
:::

## How it compares

| | Autoencoder | RBM | VAE |
|---|---|---|---|
| $h$ or $z$ | a point | random, binary | random, normally distributed |
| Graph | – | undirected | directed, $z\to X$ |
| Training | backpropagation | contrastive divergence | backpropagation |
| Objective | reconstruction | log-likelihood (approximated) | lower bound of the log-likelihood |
| Generating | not useful | Markov chain | one pass through the decoder |
| Known weakness | gaps in the latent space | slow chains | blurred pictures |

## Practice

::::practice[Try these before opening the answers]
1. What is the KL term for $\mu=0$, $\sigma=1$, and for $\mu=(1,2)$, $\sigma=(1,1)$?

:::answer
0 for the first. For the second, $\tfrac12(1+4)=2.5$.
:::

2. Which value of $\sigma$ minimises the KL term, for any $\mu$?

:::answer
The derivative with respect to $\sigma$ is $\sigma-1/\sigma$. It is 0 at $\sigma=1$.
:::

3. The KL term of a trained VAE is almost 0 for all inputs. Good news?

:::answer
No. $Q(z\mid X)$ is the same for all $X$, so $z$ contains no information. The decoder ignores it.
:::

4. $x$ consists of pixels with the values 0 and 1. How does the reconstruction loss change?

:::answer
Take a Bernoulli distribution for each pixel. The decoder ends with a sigmoid, and the loss is the cross-entropy.
:::
::::

## In short

:::summary
- An autoencoder can't tell which hidden vectors are reasonable. A VAE learns a distribution over them.
- The encoder outputs $\mu$ and $\sigma$, the decoder the parameters of $P(X\mid z)$.
- The loss is the reconstruction loss plus $\text{KL}(Q(z\mid X)\|\mathcal N(0,I))$. It is the negative ELBO, a lower bound of $\log P(X)$.
- With $z=\mu+\sigma\odot\epsilon$, the randomness becomes an input, and the gradient reaches the encoder.
- To generate, draw $z\sim\mathcal N(0,I)$ and run the decoder once.
:::
