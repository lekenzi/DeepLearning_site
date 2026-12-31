---
n: 25
title: Generative adversarial networks
blurb: What if a second network decides whether the generated pictures are good enough?
part: Probabilistic and generative models
source: Lecture 23
---
## The problem

RBMs, VAEs and autoregressive models all work with a formula for probabilities: $P(X,H)$, $P(X\mid z)$ or $P(X)$. That formula has to be tractable in some way, and it always costs something: Markov chains, a lower bound, or slow generation.

But what if we only want **samples**? New pictures that look like the training pictures. We don't need to know how likely each one is.

A simple approach: draw $z$ from $\mathcal N(0,I)$ and send it through a network, $x=G(z)$. A sufficiently complex network can turn the normal distribution into almost anything (remember the ring in chapter 23). Only one thing is missing: a loss. How do we tell the network whether its picture looks real? There is no target picture for a given $z$.

## The intuition

:::idea
Let a second network judge. The **discriminator** learns to tell real pictures from generated ones. The **generator** learns to fool it. The judge is the loss function, and it improves along with the generator.
:::

:::intuition[A forger and an expert]
A forger paints pictures, and an expert has to recognise them. At first, both are poor. The expert learns to spot clumsy forgeries. The forger learns which mistakes gave them away. In the end, the forgeries are so good that the expert can only guess.

**Where the analogy breaks down**
- The forger only hears "real" or "fake". The generator gets more: the gradient tells it in which direction each pixel should change.
- The forger has seen originals. The generator never sees a real picture. All it knows comes through the discriminator.
:::

## The two players

| Symbol | Meaning |
|---|---|
| $z$ | noise, drawn from $p(z)=\mathcal N(0,I)$ |
| $G_\phi(z)$ | generator with parameters $\phi$. It outputs a picture |
| $D_\theta(x)$ | discriminator with parameters $\theta$. It outputs the probability that $x$ is real |
| $p_{\text{data}}$ | distribution of the real pictures |
| $p_G$ | distribution of the generated pictures |

**The discriminator** is a classifier with two classes. It should give high values to real pictures and low ones to generated pictures:

$$
\begin{aligned}\max_\theta\;&\mathbb E_{x\sim p_{\text{data}}}[\log D_\theta(x)]\\&+\mathbb E_{z\sim p(z)}[\log(1-D_\theta(G_\phi(z)))]\end{aligned}
$$

That is the negative cross-entropy.

**The generator** wants the opposite: $D_\theta(G_\phi(z))$ should be high. It only influences the second term. Together, they play a **minimax game**:

:::formula[Objective of a GAN]
$$
\begin{aligned}\min_\phi\max_\theta\;&\mathbb E_{x\sim p_{\text{data}}}[\log D_\theta(x)]\\&+\mathbb E_{z\sim p(z)}[\log(1-D_\theta(G_\phi(z)))]\end{aligned}
$$
:::

GANs were introduced by [Goodfellow and colleagues (2014)](https://arxiv.org/abs/1406.2661).

### A better loss for the generator

At the start, the generated pictures are poor and $D(G(z))$ is close to 0. This is exactly when the generator needs a strong signal. But $\log(1-D)$ gives almost none. Write $D=\sigma(a)$, where $a$ is the last value before the sigmoid (the **logit**):

$$
\begin{aligned}\frac{\partial}{\partial a}\log(1-\sigma(a))&=-D\\\frac{\partial}{\partial a}\big(-\log\sigma(a)\big)&=-(1-D)\end{aligned}
$$

For $D\approx0$, the first slope is almost 0. The second is almost $-1$. So in practice the generator **maximises $\log D(G(z))$** instead of minimising $\log(1-D(G(z)))$. Both want a large $D(G(z))$, but the second way learns when it matters.

::viz{name=25-loss}

Let a bad fake roll down both curves:

::viz{name=f25-losses}

:::note[Where the slope vanishes]
The lecture says that the curve of $\log(1-D)$ is flat near $D=0$. Its slope with respect to $D$ is $-1$ there, which isn't 0. (For $-\log D$ it is $-1/D$, so very large.) It is the slope with respect to the logit that vanishes, and this is the one that is passed back.
:::

### The algorithm

Repeat:

1. **$k$ times:** draw $m$ noise vectors and $m$ real pictures. Update the discriminator by gradient **ascent** on
$$
\frac1m\sum_{i=1}^m\Big[\log D(x^{(i)})+\log\big(1-D(G(z^{(i)}))\big)\Big]
$$
2. **Once:** draw $m$ new noise vectors. Update the generator by gradient ascent on
$$
\frac1m\sum_{i=1}^m\log D\big(G(z^{(i)})\big)
$$

In step 2, the gradient flows *through* the discriminator into the generator. But the discriminator's parameters stay fixed.

::viz{name=25-gan}

The whole game in slow motion:

::viz{name=f25-gan}

:::beyond[mode collapse]
Try start C with the settings of the animation. For a long time, the generator serves only one of the two hills. This is called **mode collapse**: the generator finds something that fools the discriminator and always produces that. The [tutorial by Goodfellow (2016)](https://arxiv.org/abs/1701.00160) discusses reasons and remedies. [Salimans and colleagues (2016)](https://arxiv.org/abs/1606.03498) let the discriminator look at a whole mini-batch, so that it notices when all samples are alike.
:::

## An architecture that works: DCGAN

For pictures, both players are convolutional networks. The generator starts with $z$ and enlarges it step by step to a picture. The discriminator is an ordinary CNN with one output. The guidelines of [Radford and colleagues (2015)](https://arxiv.org/abs/1511.06434) made the training much more stable:

- No pooling. The discriminator uses convolutions with stride, the generator *fractionally-strided* convolutions (also called transposed convolutions), which enlarge.
- Batch normalisation in both networks.
- No fully connected hidden layers in deeper networks.
- Generator: ReLU in all layers, tanh at the output.
- Discriminator: leaky ReLU in all layers.

::viz{name=f25-dcgan}

## The theory: what does a GAN minimise?

At the end, we would like $p_G=p_{\text{data}}$. Is this really the best solution of the game? Let $V(G,D)$ be the objective and

$$
C(G)=\max_DV(G,D)
$$

its value against the best possible discriminator.

:::key[Theorem]
$C(G)$ reaches its global minimum if and only if $p_G=p_{\text{data}}$. The minimum is $-\log4$.
:::

:::slow[what the discriminator says at one single point]
Before the theory, stand at one picture $x$. Suppose that among the data such pictures appear with density $0.3$, and among the generated ones with $0.1$.

1. **Both sources deliver equally many pictures overall.** So among 400 pictures of this kind, about 300 are real and 100 are fake.
2. **The best guess** is "real with probability $\frac{300}{400}=0.75$". No discriminator can do better, because these pictures look the same.
3. **That is the formula** $\frac p{p+q}=\frac{0.3}{0.3+0.1}$.
4. **What should the generator do?** Produce *more* pictures here, until $q=0.3$. Then the best guess is $0.5$.

So the discriminator measures at every point whether the generator produces too little ($D>0.5$) or too much ($D<0.5$). When it answers $0.5$ everywhere, there is nothing left to correct. Now the same in general.
:::

**Step 1: write everything as an integral over $x$.** Drawing $z$ and computing $x=G(z)$ is the same as drawing $x$ from $p_G$:

$$
\begin{aligned}V(G,D)=\int\big[&p_{\text{data}}(x)\log D(x)\\&+p_G(x)\log(1-D(x))\big]dx\end{aligned}
$$

:::derive[Step 2: the best discriminator]
For each $x$, we can choose $D(x)$ freely. So maximise the expression in the integral at each point. With $p=p_{\text{data}}(x)$ and $q=p_G(x)$:

$$
\begin{aligned}\frac{d}{dD}\big[p\log D+q\log(1-D)\big]&=0\\\frac pD-\frac q{1-D}&=0\\p(1-D)&=qD\\D&=\frac p{p+q}\end{aligned}
$$

The second derivative is negative, so it is a maximum.
:::

:::formula[Best discriminator]
$$
D^*_G(x)=\frac{p_{\text{data}}(x)}{p_{\text{data}}(x)+p_G(x)}
$$
:::

:::derive[Step 3: insert it]
$$
\begin{aligned}C(G)=\int\Big[&p\log\frac p{p+q}\\&+q\log\frac q{p+q}\Big]dx\end{aligned}
$$

We want the mean $\frac{p+q}2$ in the denominator. Write $\log\frac p{p+q}=\log\frac p{(p+q)/2}-\log2$. Both densities integrate to 1, so $-\log2$ appears twice:

$$
\begin{aligned}C(G)&=-\log4+\text{KL}\Big(p\,\Big\|\,\frac{p+q}2\Big)\\&\quad+\text{KL}\Big(q\,\Big\|\,\frac{p+q}2\Big)\end{aligned}
$$
:::

**Step 4: conclude.** KL divergences are never negative, so $C(G)\ge-\log4$.

- **If** $p_G=p_{\text{data}}$, both divergences are 0, and $C(G)=-\log4$. This is the minimum.
- **Only if:** when $C(G)=-\log4$, both divergences must be 0. Then $p=\frac{p+q}2$, so $p=q$.

The two divergences together are twice the **Jensen–Shannon divergence**:

:::formula[What the generator minimises]
$$
C(G)=-\log4+2\,\text{JSD}(p_{\text{data}}\|p_G)
$$

$$
\begin{aligned}\text{JSD}(p\|q)&=\tfrac12\text{KL}\Big(p\,\Big\|\,\frac{p+q}2\Big)\\&\quad+\tfrac12\text{KL}\Big(q\,\Big\|\,\frac{p+q}2\Big)\end{aligned}
$$
:::

At the optimum, $D^*(x)=\tfrac12$ everywhere. The expert can only guess.

::viz{name=25-best}

Two warnings. The theorem assumes a perfect discriminator and a generator that can represent any distribution. Real training has neither, and it may swing back and forth instead of converging. And with the modified loss of the generator, the game is no longer exactly this one.

:::beyond[Wasserstein GAN]
If the real and the generated distribution don't overlap at all, the JSD is always $\log2$, however far apart they are. So it gives no direction. The **Wasserstein distance** measures how far the probability mass has to be moved, and it shrinks steadily as the two approach each other. [Arjovsky and colleagues (2017)](https://arxiv.org/abs/1701.07875) build a GAN on it, the WGAN.
:::

## What GANs can do

- **Walk through the latent space.** Take two vectors $z_1,z_2$ and generate pictures for $\lambda z_1+(1-\lambda)z_2$. The pictures change smoothly from one into the other. So the generator hasn't just memorised pictures.
- **Calculate with pictures.** In the DCGAN paper, *smiling woman − neutral woman + neutral man* gives a smiling man. Each term is the average of three $z$ vectors. This recalls the word vectors in chapter 11.
- **Translate pictures.** With a picture instead of only noise as input, a GAN turns maps into aerial photos, sketches into handbags and day into night ([Isola and colleagues, 2016](https://arxiv.org/abs/1611.07004)).

## All generative models at a glance

The comparison from the lecture:

| | RBM | VAE | NADE, MADE | GAN |
|---|---|---|---|---|
| Abstraction | yes | yes | no | no |
| Generation | yes | yes | yes | yes |
| $P(X)$ | intractable | intractable (bound) | exact | not available |
| Sampling | Markov chain | fast | slow | fast |
| Graph | undirected | directed | directed | directed |
| Objective | KL (likelihood) | KL (bound) | KL (likelihood) | JSD |
| Assumption | $X$ independent given $h$ | $X$ independent given $z$ | none | none |
| Samples (view of the lecture, 2018) | poor | fair | good | best |

"KL" fits because maximising the likelihood is the same as minimising $\text{KL}(p_{\text{data}}\|p_{\text{model}})$.

Another way to sort them, after Goodfellow's tutorial: models with an **explicit** density (exact: NADE, MADE; approximated: VAE, RBM) and with an **implicit** one (GAN). There are also mixtures, such as [adversarial autoencoders](https://arxiv.org/abs/1511.05644), [PixelVAE](https://arxiv.org/abs/1611.05013) and [PixelGAN autoencoders](https://arxiv.org/abs/1706.00531).

:::beyond[what came next: flows and diffusion]
**Normalising flows** turn noise into data with an *invertible* function $x=f(z)$. Then the exact density follows from the change of variables:

$$
\log p(x)=\log p(z)-\log\left|\det\frac{\partial f}{\partial z}\right|
$$

The art lies in choosing functions with a cheap determinant ([Rezende and Mohamed, 2015](https://arxiv.org/abs/1505.05770), [Dinh and colleagues, 2016](https://arxiv.org/abs/1605.08803)).

**Diffusion models** destroy a picture step by step with a little noise. A network learns to undo a single step. To generate, start with pure noise and apply the network many times ([Sohl-Dickstein and colleagues, 2015](https://arxiv.org/abs/1503.03585), [Ho and colleagues, 2020](https://arxiv.org/abs/2006.11239)). Training is a simple regression on the noise, without an opponent. In return, generating takes many steps.
:::

Diffusion on a toy example (not from the notes):

::viz{name=f25-diffusion}

## Worked example

:::example[Three possible values]
Let $x$ take only three values, with $p_{\text{data}}=(0.5,0.3,0.2)$ and $p_G=(0.2,0.3,0.5)$.

**Best discriminator:**

$$
D^*=\Big(\tfrac{0.5}{0.7},\tfrac{0.3}{0.6},\tfrac{0.2}{0.7}\Big)=(0.714,\;0.5,\;0.286)
$$

**Value of the game:**

$$
\begin{aligned}C&=0.5\ln0.714+0.3\ln0.5+0.2\ln0.286\\&\quad+0.2\ln0.286+0.3\ln0.5\\&\quad+0.5\ln0.714\\&=-1.253\end{aligned}
$$

**Compare:** $-\ln4=-1.386$. The difference is $0.133=2\,\text{JSD}$, so $\text{JSD}=0.066$.

**What should the generator do?** Produce the first value more often, because $D^*$ is highest there. With $p_G=p_{\text{data}}$, all three scores would be $0.5$.
:::

## In code

```python
import numpy as np

p, q = np.array([.5, .3, .2]), np.array([.2, .3, .5])
D = p / (p + q)
V = lambda D: (p * np.log(D) + q * np.log(1 - D)).sum()
kl = lambda a, b: (a * np.log(a / b)).sum()
jsd = (kl(p, (p + q) / 2) + kl(q, (p + q) / 2)) / 2
print(D.round(3), V(D).round(3), jsd.round(3))            # -1.253 0.066
assert np.isclose(V(D), -np.log(4) + 2 * jsd)
rng = np.random.default_rng(0)
assert all(V(rng.uniform(.01, .99, 3)) <= V(D) for _ in range(1000))   # no other D is better

# a GAN on the three values: the generator has one score per value
sig = lambda x: 1 / (1 + np.exp(-x))
g, d = np.log(q), np.zeros(3)
for step in range(4000):
    pg = np.exp(g) / np.exp(g).sum()
    for _ in range(5):
        d += 0.5 * (p * (1 - sig(d)) - pg * sig(d))       # ascent on V
    r = np.log(sig(d))                                    # reward: log D
    g += 0.05 * pg * (r - pg @ r)                         # ascent on E[log D]
print(pg.round(2), sig(d).round(2))                       # close to p, and 0.5 everywhere
assert np.allclose(pg, p, atol=0.02)
```

## Going deeper

:::beyond[graduate level]
This part goes further than the notes and the lectures. It uses more maths, and you can skip it on a first reading. Each result is proved here, or its source is linked. The code at the end checks the main results with numbers.
:::

The theorem in this chapter says that the best generator is perfect. Why then is a GAN so hard to train? Three reasons: the distance it measures can be flat, the game can go round in circles, and which mistakes it makes depends on the divergence. The last part explains the family of models that replaced it for images.

### A whole family of GANs from one inequality

**The idea.** A convex curve lies above all of its tangents. Write a divergence as a convex function of the ratio $\frac{p}{q}$, replace the function by its tangents, and an unknown ratio becomes a question that a network can answer.

For a convex $f$ with $f(1)=0$, define $D_f(p\|q)=\int q\,f\big(\frac pq\big)\,dx$. The **conjugate** of $f$ is $f^*(t)=\sup_u\{ut-f(u)\}$. Hence $f(u)\ge ut-f^*(t)$ for all $t$, with equality at $t=f'(u)$.

:::derive[From a divergence to a game]
Choose a function $T(x)$ and insert $u=\frac{p(x)}{q(x)}$, $t=T(x)$:

$$
\begin{aligned}D_f(p\|q)&\ge\int q\Big(\frac pqT-f^*(T)\Big)dx\\&=\mathbb E_p[T(x)]-\mathbb E_q[f^*(T(x))]\end{aligned}
$$

with equality for $T=f'(p/q)$. The right side contains only averages, so samples are enough. Maximise over $T$ (the discriminator), minimise over $q$ (the generator). $\blacksquare$
:::

This is the **f-GAN** ([Nowozin and colleagues, 2016](https://arxiv.org/abs/1606.00709)). With $f(u)=u\ln u-(u+1)\ln\frac{u+1}2$ you get the original GAN. In every case the best discriminator knows the **density ratio**: from $D^*=\frac p{p+q}$ follows $\frac pq=\frac{D^*}{1-D^*}$.

### Which mistakes does each divergence forgive?

Fit one normal distribution $q$ to data $p$ with two separate peaks.

- **Forward,** $\text{KL}(p\|q)=\int p\ln\frac pq$: if $p>0$ but $q\approx0$, the price is infinite. So $q$ must **cover everything**, even if it puts mass in the empty middle. That is maximum likelihood, and the reason for blurred pictures.
- **Reverse,** $\text{KL}(q\|p)=\int q\ln\frac qp$: now it is forbidden to be where $p\approx0$. So $q$ sits on **one peak** and ignores the other. Sharp pictures, little variety.

:::derive[The best normal distribution for the forward KL]
$-\mathbb E_p[\ln q]=\frac12\ln(2\pi s^2)+\frac{\mathbb E_p[(x-m)^2]}{2s^2}$. Set the derivatives with respect to $m$ and $s^2$ to zero: $m=\mathbb E_p[x]$ and $s^2=\text{Var}_p(x)$. It matches mean and variance, and nothing else. For peaks at $\pm3$ with width 0.5, that is $m=0$, $s=\sqrt{9.25}=3.04$, with its highest point where there are no data.
:::

::viz{name=d25-modes}

It is tempting to explain mode collapse by "the JSD is like the reverse KL". But experiments with f-GANs show collapse for other divergences as well. The *dynamics* of the game seem to matter more.

### When the distance is flat: Wasserstein

Pictures fill only a thin surface in the space of all pixels, and so does the output of a generator. Two thin surfaces hardly ever overlap. Then a perfect discriminator exists, the JSD is exactly $\ln2$ however near or far they are, and the slope is 0.

Another distance asks: how much work is it to move the heap of sand $p$ into the shape $q$?

$$
W(p,q)=\inf_{\gamma}\;\mathbb E_{(x,y)\sim\gamma}\lVert x-y\rVert
$$

where $\gamma$ runs over all transport plans with the margins $p$ and $q$. **Example:** for two points at $0$ and $\theta$, $W=\lvert\theta\rvert$, with a slope everywhere, while $\text{JSD}=\ln2$ for all $\theta\ne0$.

:::derive[The dual form (the easy half)]
Let $T$ be a function that never changes faster than distance: $T(x)-T(y)\le\lVert x-y\rVert$. Then for every plan $\gamma$

$$
\begin{aligned}\mathbb E_p[T]-\mathbb E_q[T]&=\mathbb E_\gamma[T(x)-T(y)]\\&\le\mathbb E_\gamma\lVert x-y\rVert\end{aligned}
$$

So the left side is at most $W$, for every such $T$. That equality can be reached is the theorem of **Kantorovich and Rubinstein**:

$$
W(p,q)=\sup_{\lVert T\rVert_{\text{Lip}}\le1}\mathbb E_p[T(x)]-\mathbb E_q[T(x)]
$$
:::

$T$ is the critic of the Wasserstein GAN ([Arjovsky and colleagues, 2017](https://arxiv.org/abs/1701.07875)). How to keep its slope at most 1? Along the lines on which the best plan moves the mass, the best critic has a slope of *exactly* 1. So add the penalty $\lambda\,\mathbb E\big(\lVert\nabla T(\hat x)\rVert-1\big)^2$ at points $\hat x$ between real and generated pictures ([Gulrajani and colleagues, 2017](https://arxiv.org/abs/1704.00028)). Another way is to divide each weight matrix by its largest singular value.

### The game can go round in circles

**The idea.** Gradient descent on *one* function always goes downhill. With two players there is no common hill. Each step changes the other's landscape.

The simplest example ([Mescheder and colleagues, 2018](https://arxiv.org/abs/1801.04406)): the data are a single point at 0, the generator a single point at $\theta$, and the discriminator the linear function $T(x)=\psi x$. In the Wasserstein form the value is $V=-\psi\theta$ (up to a constant). The generator lowers it, the discriminator raises it:

$$
\dot\theta=\psi,\qquad\dot\psi=-\theta
$$

:::derive[A circle in theory, a spiral outwards in practice]
$\frac d{dt}(\theta^2+\psi^2)=2\theta\psi-2\psi\theta=0$. In continuous time the players run in a circle for ever.

With finite steps $\eta$, $\theta'=\theta+\eta\psi$ and $\psi'=\psi-\eta\theta$, so

$$
\theta'^2+\psi'^2=(1+\eta^2)(\theta^2+\psi^2)
$$

They fly **outwards**, for every learning rate.

**The cure.** Punish the slope of the discriminator at the data: subtract $\frac\gamma2\psi^2$. Then $\dot\psi=-\theta-\gamma\psi$, and the matrix $\begin{bmatrix}0&1\\-1&-\gamma\end{bmatrix}$ has the eigenvalues $\frac{-\gamma\pm\sqrt{\gamma^2-4}}2$. Their real parts are negative for every $\gamma>0$: a spiral *inwards*, to the solution. $\blacksquare$
:::

::viz{name=d25-circle}

This is the damped oscillator of chapter 5 again. The gradient penalty is the friction. The cause of the trouble is that the matrix of the game has an *antisymmetric* part, which a gradient of a single function can never have.

### From adversaries to denoising: diffusion models

**The idea.** Adding noise to a picture is easy. If a network learns to undo *one small* step of it, we can walk from pure noise to a picture. No opponent is needed.

**The way out.** With $0<\beta_t<1$ and $\alpha_t=1-\beta_t$, set $x_t=\sqrt{\alpha_t}\,x_{t-1}+\sqrt{\beta_t}\,\varepsilon$.

:::derive[Jump to any time in one step]
Insert the step before: the two noises $\sqrt{\alpha_t\beta_{t-1}}\,\varepsilon'$ and $\sqrt{\beta_t}\,\varepsilon$ add up to one with the variance $\alpha_t(1-\alpha_{t-1})+1-\alpha_t=1-\alpha_t\alpha_{t-1}$. By induction, with $\bar\alpha_t=\prod_{s\le t}\alpha_s$,

$$
x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\varepsilon
$$
:::

:::formula[Training loss of a diffusion model]
$$
\mathscr L=\mathbb E_{x_0,\varepsilon,t}\big\lVert\varepsilon-\varepsilon_\theta(x_t,t)\big\rVert^2
$$
:::

Guess the noise that was added: a denoising autoencoder for all noise levels at once ([Ho and colleagues, 2020](https://arxiv.org/abs/2006.11239)). By Tweedie's formula from chapter 8, the best guess is

$$
\varepsilon_\theta(x_t,t)=-\sqrt{1-\bar\alpha_t}\;\nabla\ln p_t(x_t)
$$

So the network learns the **score** at every noise level. For infinitely many small steps, the way out is a stochastic differential equation $dx=-\frac12\beta x\,dt+\sqrt\beta\,dw$, and a theorem by Anderson (1982) says that it can be run backwards with nothing but the score ([Song and colleagues, 2020](https://arxiv.org/abs/2011.13456)):

$$
dx=\Big[-\tfrac12\beta x-\beta\,\nabla\ln p_t(x)\Big]dt+\sqrt\beta\,d\bar w
$$

There is even a version *without* noise that has the same distributions at each time: use half of the score term and drop $d\bar w$. That is an ordinary differential equation, and so an invertible flow as in chapter 24, with exact likelihoods.

:::key[Four families, one table]
| | Loss | Exact likelihood | Sampling |
|---|---|---|---|
| Autoregressive | likelihood | yes | slow, value by value |
| VAE | bound | no | fast |
| GAN | game | no | fast |
| Diffusion | squared error | through the flow | slow, step by step |

What the diffusion model gives up is speed. What it gains is a plain regression as its training goal: no game, no collapse, no $Z$.
:::

```python
import numpy as np
rng = np.random.default_rng(0)
def play(gamma, eta=0.1, steps=400):
    th, ps = 1.0, 0.0
    for _ in range(steps): th, ps = th + eta * ps, ps - eta * (th + gamma * ps)
    return np.hypot(th, ps)
print(play(0).round(2), play(1.0))                         # outwards, and into the solution
assert np.isclose(play(0), (1 + 0.01)**200) and play(1.0) < 1e-6

x = np.linspace(-20, 20, 40001); dx = x[1] - x[0]
n = lambda m, s: np.exp(-(x - m)**2 / (2 * s * s)) / (s * np.sqrt(2 * np.pi))
p = 0.5 * n(-3, 0.5) + 0.5 * n(3, 0.5)
kl = lambda a, b: np.sum(np.where(a > 1e-300, a * (np.log(a + 1e-300) - np.log(b + 1e-300)), 0)) * dx
assert kl(p, n(0, 9.25**.5)) < min(kl(p, n(0, 2.5)), kl(p, n(0.5, 3.04)), kl(p, n(3, 0.5)))    # covers both
assert kl(n(3, 0.5), p) < kl(n(0, 9.25**.5), p) and np.isclose(kl(n(3, 0.5), p), np.log(2), atol=1e-3)

# diffusion on a line with the exact score of the two peaks: noise becomes data
T = 500; beta = np.linspace(1e-4, 0.03, T); ab = np.cumprod(1 - beta)
def score(y, a):
    v = a * 0.25 + 1 - a; m = 3 * np.sqrt(a)
    r = 1 / (1 + np.exp(-2 * m * y / v)); return (r * (m - y) + (1 - r) * (-m - y)) / v
y = rng.normal(size=20000)
for t in range(T - 1, -1, -1):
    y = (y + beta[t] * score(y, ab[t])) / np.sqrt(1 - beta[t]) + (np.sqrt(beta[t]) * rng.normal(size=y.shape) if t else 0)
print((y > 0).mean().round(2), np.abs(y).mean().round(2), y[y > 0].std().round(2))   # 0.5, 3.0, 0.5
assert abs((y > 0).mean() - 0.5) < 0.02 and abs(np.abs(y).mean() - 3) < 0.05 and abs(y[y > 0].std() - 0.5) < 0.05
```

:::answer[Prove it yourself: show that the JSD between two distributions that don't overlap is ln 2]
Let $m=\frac12(p+q)$. Where $p>0$, $q=0$ and so $m=\frac p2$. Then $\text{KL}(p\|m)=\int p\ln\frac p{p/2}=\ln2$, and the same for $q$. The mean is $\ln2$, wherever the two are. So $V(G,D^*)=-2\ln2+2\ln2=0$, a constant, and the generator gets no hint about the direction in which it should move.
:::

## Common mistakes

:::trap[Easy to get wrong]
- **Updating the discriminator in the generator's step.** The gradient passes through it, but only $\phi$ changes.
- **Reading the loss as a measure of quality.** Both losses depend on the current opponent. A falling loss of the generator doesn't have to mean better pictures.
- **"$D=0.5$ means that the discriminator is bad."** At the optimum, it can't do better. (An untrained one also says 0.5, though.)
- **"The JSD is the sum of the two divergences."** It is half of it. So $C(G)=-\log4+2\,\text{JSD}$.
- **Expecting to get $P(x)$.** A GAN only produces samples.
- **Pretty samples mean that everything was learnt.** After mode collapse, single samples look good, but the variety is missing.
:::

## How it compares

| | VAE | GAN |
|---|---|---|
| Second network | encoder | discriminator |
| Is it needed for generating? | no | no |
| Loss | fixed formula | learnt by the opponent |
| From picture to $z$ | encoder | not possible directly |
| Training | stable | delicate balance |
| Typical flaw | blurred pictures | missing variety |

## Practice

::::practice[Try these before opening the answers]
1. $D(G(z))=0.02$. How large are the slopes of the two generator losses with respect to the logit?

:::answer
$0.02$ for $\log(1-D)$ and $0.98$ for $-\log D$. That is a factor of 49.
:::

2. $p_{\text{data}}$ and $p_G$ don't overlap. What are $D^*$, $C(G)$ and the JSD?

:::answer
$D^*=1$ on real and 0 on generated data. $C(G)=0$. So $\text{JSD}=\tfrac12\log4=\log2$, the largest possible value.
:::

3. Why does the generator not simply produce copies of training pictures?

:::answer
It never sees them, only gradients of the discriminator. It isn't impossible, though. That is why people look at walks through the latent space and compare samples with their closest training pictures.
:::

4. You need the probability of a given picture, to find unusual ones. Which model?

:::answer
An autoregressive one (or a flow), because it gives exact values. A VAE provides a lower bound, a GAN nothing at all.
:::
::::

## In short

:::summary
- A GAN has a generator that turns noise into data, and a discriminator that tells real from generated.
- They play a minimax game. In practice, the generator maximises $\log D(G(z))$, because $\log(1-D)$ gives almost no gradient at the start.
- The best discriminator is $p_{\text{data}}/(p_{\text{data}}+p_G)$. Against it, the generator minimises $-\log4+2\,\text{JSD}$, with the minimum at $p_G=p_{\text{data}}$.
- GANs generate fast, but give no $P(x)$. Training is delicate, and variety can get lost.
- RBMs, VAEs, autoregressive models and GANs each give up something else.
:::
