---
n: 22
title: Markov chains, Gibbs sampling and contrastive divergence
blurb: How do you draw samples from a distribution that you can't even compute?
part: Probabilistic and generative models
source: Lecture 20
---
## The problem

Chapter 21 ended at an obstacle. The gradient of an RBM needs an average over the model:

$$
\mathbb E_{P(V,H)}[v_ih_j]=\sum_{V,H}P(V,H)\,v_ih_j
$$

The sum has $2^{m+n}$ terms. Samples would help, but they have to come from $P$. And for $P$ itself we lack the partition function $Z$.

So there are two goals:

1. Draw samples from a complicated distribution $P(X)$.
2. Estimate averages $\mathbb E_P[f(X)]$.

One tool solves both. It is a random walk that is easy to carry out, and that in the long run visits each state as often as $P$ demands.

## The intuition

:::idea
Don't draw independent samples. Take a walk through the states, where each step is easy. Choose the steps so that the walk spends the right share of its time in every state.
:::

:::intuition[A tourist without a map]
A tourist wanders through a city. At each corner they pick the next street at random, but busy streets attract them more. After an hour nobody can tell where they started. Count over many days how often they were in each square, and you know how popular the squares are.

**Where the analogy breaks down**
- We don't want to find out which squares are popular. We know the popularity up to a constant, and we *design* the rules of the walk to match it.
- A tourist gets tired. The chain has to run until it has forgotten its start, and nobody rings a bell when that has happened.
:::

## Markov chains

A **Markov chain** is a sequence of random variables $X_0,X_1,X_2,\dots$ where the next one only depends on the current one:

$$
P(X_k\mid X_0,\dots,X_{k-1})=P(X_k\mid X_{k-1})
$$

Each $X_k$ takes one of $l$ values, the **states**. If $X$ is a vector of $n$ bits, then $l=2^n$.

The **transition matrix** contains the probabilities of the steps:

$$
T_{ab}=P(X_k=b\mid X_{k-1}=a)
$$

Row $a$ says where we go from state $a$, so every row adds up to 1. We assume that $T$ is the same at every step. Such a chain is called **time-homogeneous**.

Let $\mu^{(k)}$ be the distribution of $X_k$, written as a row vector.

:::derive[One step is a multiplication by $T$]
Sum over all ways to get to $b$:

$$
\begin{aligned}\mu^{(k)}_b&=\sum_aP(X_{k-1}=a)\,T_{ab}\\&=\sum_a\mu^{(k-1)}_a\,T_{ab}\end{aligned}
$$

That is entry $b$ of $\mu^{(k-1)}T$. Repeat it:

$$
\mu^{(k)}=\mu^{(k-1)}T=\dots=\mu^{(0)}T^k
$$
:::

:::key[Stationary distribution]
A distribution $\pi$ is **stationary** if a step doesn't change it:

$$
\pi T=\pi
$$

Once the chain has this distribution, it keeps it forever. The single walker still moves. Only the *probabilities* stay the same.
:::

::viz{name=22-chain}

Instead of probabilities, watch a crowd:

::viz{name=f22-chain}

### When does the chain get there?

Two properties matter:

- **Irreducible:** from every state you can reach every other one, perhaps in several steps.
- **Aperiodic:** the chain isn't trapped in a fixed rhythm. A chain that jumps $1\to2\to1\to2$ is periodic.

:::key[Theorem]
Let the chain be irreducible with stationary distribution $\pi$ (and a finite number of states). Then, wherever it starts,

$$
\frac1t\sum_{k=1}^tf(X_k)\;\longrightarrow\;\mathbb E_\pi[f(X)]
$$

If it is also aperiodic, then $P(X_t=x)\to\pi(x)$ for every state $x$.
:::

The first part gives us averages (goal 2), the second gives us samples (goal 1). So the plan is: **construct a chain whose stationary distribution is our $P$.** Four things have to be shown: the chain is defined, its steps are easy, its stationary distribution is $P$, and it is irreducible and aperiodic.

:::slow[watch a chain forget]
Two states, sun and rain. After sun, it stays sunny with 0.9. After rain, the sun comes with 0.5. Start with sun.

| Day | 0 | 1 | 2 | 3 | 4 | $\infty$ |
|---|---|---|---|---|---|---|
| $P(\text{sun})$ | 1 | 0.9 | 0.86 | 0.844 | 0.8376 | 0.8333 |
| Distance to the limit | 0.1667 | 0.0667 | 0.0267 | 0.0107 | 0.0043 | 0 |

1. **Where does the limit come from?** In balance, as much probability flows from sun to rain as back: $0.1\,p=0.5\,(1-p)$, so $p=\frac56$.
2. **How fast?** Each day the distance is multiplied by $0.4$. That number is $0.9-0.5$: how much tomorrow depends on today. It is also the second eigenvalue of $T$.
3. **Start with rain** instead, and you get $0,\,0.5,\,0.7,\,0.78,\dots$ with the same limit and the same factor.

If the factor were $0.99$ instead of $0.4$, the chain would need about 70 times longer to halve the distance than to do one step. That is the practical problem with all samplers in this chapter.
:::

## Gibbs sampling

Join visible and hidden units into one vector $X=(V,H)$ with $m+n$ bits. One step of the chain:

1. Choose an index $i$ at random, each with probability $q(i)=\frac{1}{m+n}$.
2. Keep all other bits, $X_{-i}$.
3. Draw a new value for $X_i$ from $P(X_i\mid X_{-i})$.

**What is $T$?** A matrix with $2^{m+n}$ rows, but we never write it down. For two states $x$ and $y$ that differ at most in bit $i$, a step that picks $i$ has the probability $q(i)\,P(X_i=y_i\mid X_{-i}=x_{-i})$. If they differ in more than one bit, the probability is 0.

**Is a step easy?** Yes, because $Z$ cancels in the conditional probability. For an RBM, it is only a sigmoid:

$$
\begin{aligned}P(v_i=1\mid H)&=\sigma\Big(\sum_jw_{ij}h_j+b_i\Big)\\P(h_j=1\mid V)&=\sigma\Big(\sum_iw_{ij}v_i+c_j\Big)\end{aligned}
$$

**Is $P$ stationary?** To show this, we use a stronger condition that is easier to check.

:::key[Detailed balance]
If for all pairs of states

$$
\pi(x)\,p_{xy}=\pi(y)\,p_{yx}
$$

then $\pi$ is stationary. ($p_{xy}$ is the probability of a step from $x$ to $y$.)
:::

:::derive[Detailed balance implies stationary]
Sum both sides over $x$:

$$
\sum_x\pi(x)\,p_{xy}=\pi(y)\sum_xp_{yx}=\pi(y)
$$

On the left is entry $y$ of $\pi T$. So $\pi T=\pi$.
:::

:::derive[Gibbs sampling satisfies detailed balance]
Let $\pi=P$. There are three cases.

**1. $x$ and $y$ differ in more than one bit.** Both transition probabilities are 0, and $0=0$.

**2. $x=y$.** Both sides are the same.

**3. They differ in exactly bit $i$.** So $x_{-i}=y_{-i}$. Then

$$
\begin{aligned}\pi(x)\,p_{xy}&=\pi(x)\,q(i)\,\frac{\pi(y)}{\pi(x_{-i})}\\&=\pi(y)\,q(i)\,\frac{\pi(x)}{\pi(y_{-i})}\\&=\pi(y)\,p_{yx}\end{aligned}
$$

In the first line we used $P(X_i=y_i\mid X_{-i}=x_{-i})=\pi(y)/\pi(x_{-i})$.
:::

**Irreducible?** In an RBM, all conditional probabilities lie strictly between 0 and 1. So every bit can be changed, one after the other, and every state can be reached. **Aperiodic?** A step may draw the old value again, so the chain can stay where it is. That breaks any fixed rhythm.

### Block Gibbs sampling

In an RBM, all hidden units are independent given $V$, and all visible units given $H$. So we can draw a whole layer at once:

$$
V^{(0)}\to H^{(0)}\to V^{(1)}\to H^{(1)}\to\dots
$$

::viz{name=22-gibbs}

The first samples still depend on the start. They are thrown away. This time is called **burn-in**. And neighbouring samples resemble each other, so a thousand steps contain less information than a thousand independent samples.

Gibbs sampling was introduced by [Geman and Geman (1984)](https://doi.org/10.1109/TPAMI.1984.4767596) for restoring noisy pictures.

## Training an RBM

From chapter 21 we know the gradient for one weight. Written for all weights at once, with $\sigma$ for each entry:

:::formula[Gradients of the log-likelihood]
$$
\begin{aligned}\nabla_W&=v\,p(v)^\top-\mathbb E_{\tilde v}\big[\tilde v\,p(\tilde v)^\top\big]\\\nabla_b&=v-\mathbb E_{\tilde v}[\tilde v]\\\nabla_c&=p(v)-\mathbb E_{\tilde v}[p(\tilde v)]\end{aligned}
$$

with $p(v)=\sigma(W^\top v+c)$
:::

| Symbol | Meaning |
|---|---|
| $v$ | training example |
| $\tilde v$ | visible vector, drawn from the model |
| $p(v)$ | vector of the probabilities $P(h_j=1\mid v)$ |
| $W$ | $m\times n$, one row for each visible unit |
| $k$ | number of Gibbs steps |

(In this lecture, $W$ is transposed: it writes $\sigma(Wv+c)\,v^\top$. The content is the same.)

**With full Gibbs sampling:** for each training example, start a chain at a random $V^{(0)}$, throw away the first $k$ steps, and average over the next $r$ samples. Then make one gradient step. This is correct, but very slow, because the chain starts anew for every update.

### Contrastive divergence

[Hinton (2002)](https://www.cs.toronto.edu/~hinton/absps/nccd.pdf) made two bold changes:

1. Start the chain **at the training example**, not at random.
2. Run it only for **$k$ steps**, and use the single final sample. Often $k=1$.

:::formula[CD-k]
$V^{(0)}=v$. After $k$ rounds of Gibbs sampling, $\tilde v=V^{(k)}$.

$$
\begin{aligned}W&\leftarrow W+\eta\big(v\,p(v)^\top-\tilde v\,p(\tilde v)^\top\big)\\b&\leftarrow b+\eta\,(v-\tilde v)\\c&\leftarrow c+\eta\,\big(p(v)-p(\tilde v)\big)\end{aligned}
$$
:::

**Why may this work?** If the model is good, then the training examples are already typical samples. The chain starts where it should end. If the model is poor, even a single step moves away from the data, to something the model prefers. The update lowers the probability of that and raises the probability of the data. As soon as $\tilde v$ looks like the data, the two terms cancel and learning stops.

**What does it cost?** $\tilde v$ isn't a true sample from the model. The gradient is **biased**. A larger $k$ reduces the bias and takes longer.

::viz{name=22-cd}

What contrastive divergence compares:

::viz{name=f22-cd}

:::beyond[persistent chains]
A middle way: don't start the chain anew for each update, but let it continue from its last state. The weights change only slightly at each step, so the chain stays close to the current distribution. More on this in the introduction by [Fischer and Igel (2012)](https://doi.org/10.1007/978-3-642-33275-3_2).
:::

## Worked example

:::example[Two steps of a chain, and one CD-1 update]
**A chain.**

$$
\begin{aligned}\mu^{(0)}&=(0.3,\;0.4,\;0.3)\\T&=\begin{pmatrix}0.2&0.5&0.3\\0.3&0.6&0.1\\0.4&0.2&0.4\end{pmatrix}\end{aligned}
$$

First entry of $\mu^{(1)}$: $0.3\cdot0.2+0.4\cdot0.3+0.3\cdot0.4=0.30$. All together: $\mu^{(1)}=(0.30,0.45,0.25)$ and $\mu^{(2)}=(0.295,0.470,0.235)$. In the long run: $\pi=(0.293,0.480,0.227)$.

**CD-1.** Take the RBM from chapter 21 and $v=(1,1,0)$.

1. $p(v)=(0.953,\;0.119)$. The draw gives $h=(1,0)$.
2. $P(v_i=1\mid h)=(0.731,\;0.731,\;0.119)$. The draw gives $\tilde v=(1,0,0)$.
3. $p(\tilde v)=(\sigma(2-1),\,\sigma(-1))=(0.731,\;0.269)$.

$$
v\,p(v)^\top-\tilde v\,p(\tilde v)^\top=\begin{pmatrix}0.222&-0.150\\0.953&0.119\\0&0\end{pmatrix}
$$

The second pixel was lost in the reconstruction, so its weights grow the most. For the biases: $v-\tilde v=(0,1,0)$ and $p(v)-p(\tilde v)=(0.222,\,-0.150)$.
:::

## In code

```python
import numpy as np

T = np.array([[.2, .5, .3], [.3, .6, .1], [.4, .2, .4]])
mu = np.array([.3, .4, .3])
print((mu @ T).round(3), (mu @ np.linalg.matrix_power(T, 50)).round(3))
pi = mu @ np.linalg.matrix_power(T, 50)
assert np.allclose(pi @ T, pi)

sig = lambda x: 1 / (1 + np.exp(-x))
rng = np.random.default_rng(0)
draw = lambda p: (rng.random(p.shape) < p).astype(float)

def cd(v, W, b, c, k=1, eta=0.1):
    """One update for a batch: v has one example per row."""
    ph = sig(v @ W + c)
    u = v
    for _ in range(k):
        h = draw(sig(u @ W + c))
        u = draw(sig(h @ W.T + b))
    qh = sig(u @ W + c)
    n = len(v)
    return W + eta * (v.T @ ph - u.T @ qh) / n, b + eta * (v - u).mean(0), c + eta * (ph - qh).mean(0)

data = np.array([[1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1.0]]).repeat(20, 0)
W, b, c = 0.1 * rng.normal(size=(6, 4)), np.zeros(6), np.zeros(4)
for _ in range(2000):
    W, b, c = cd(data, W, b, c)
print(sig(sig(data[[0, 20]] @ W + c) @ W.T + b).round(2))      # both patterns come back
```

## Going deeper

:::beyond[graduate level]
This part goes further than the notes and the lectures. It uses more maths, and you can skip it on a first reading. Each result is proved here, or its source is linked. The code at the end checks the main results with numbers.
:::

"Run the chain long enough" is no answer until we know how long. This part proves that a chain converges and how fast, builds better chains, and shows what contrastive divergence really optimises.

### Why every chain forgets its start

**The idea.** Start two copies of the chain in different places. Let them move independently until they meet, and from then on together. Once they have met, nobody can tell which one started where. So the distance between the distributions is at most the probability that they haven't met yet.

Measure the distance of two distributions by the **total variation**, $\lVert P-Q\rVert_{TV}=\frac12\sum_x\lvert P(x)-Q(x)\rvert$: the largest difference in probability that any event can have.

:::derive[Convergence by coupling]
Assume that from any state, every state $y$ is reached in one step with probability at least $\epsilon\,\nu(y)$, for some distribution $\nu$ and $\epsilon>0$. Then we can carry out one step like this: with probability $\epsilon$ draw the new state from $\nu$, otherwise from what remains, $\frac{T(x,\cdot)-\epsilon\nu}{1-\epsilon}$.

Run two copies: $X$ starts anywhere, $Y$ starts in the stationary distribution $\pi$ (and stays in it). Let both use the same coin. When it falls on "$\nu$", give both the **same** draw. They have met. The probability that this hasn't happened after $t$ steps is $(1-\epsilon)^t$. So

$$
\begin{aligned}\lVert P(X_t)-\pi\rVert_{TV}&\le P(X_t\ne Y_t)\\&\le(1-\epsilon)^t\quad\blacksquare\end{aligned}
$$
:::

For a finite chain that is irreducible and aperiodic, some power of $T$ has only positive entries, and the argument works for that power. This is the proof behind "converges to a unique stationary distribution".

### How fast? Look at the second eigenvalue

If detailed balance holds, $\pi_xT_{xy}=\pi_yT_{yx}$, then the matrix $\sqrt{\pi_x}\,T_{xy}/\sqrt{\pi_y}$ is symmetric. So $T$ has real eigenvalues $1=\lambda_1>\lambda_2\ge\dots\ge\lambda_N>-1$, and we can expand:

$$
\frac{T^t(x,y)}{\pi_y}=1+\sum_{j\ge2}\lambda_j^t\,f_j(x)\,f_j(y)
$$

:::derive[The mixing time]
Let $\lambda_*=\max(\lambda_2,\lvert\lambda_N\rvert)$. The difference $1-\lambda_*$ is called the **spectral gap**. By the Cauchy–Schwarz inequality and $\sum_jf_j(x)^2=\frac1{\pi_x}$,

$$
\lVert T^t(x,\cdot)-\pi\rVert_{TV}\le\frac{\lambda_*^t}{2\sqrt{\pi_x}}
$$

For an accuracy of $\epsilon$, it's enough to take

$$
t\ge\frac1{1-\lambda_*}\ln\frac1{2\epsilon\sqrt{\pi_{\min}}}
$$
:::

So the time is about **one over the gap**. When is the gap small? When the space has a bottleneck: two regions with little traffic between them. Two states that change with probability $p$ each have $\lambda_2=1-2p$ and the gap $2p$. For two valleys with an energy barrier $\Delta$ between them, the traffic is about $e^{-\Delta}$. **The mixing time grows exponentially with the height of the barrier.** That is why Gibbs sampling gets stuck in a trained RBM.

::viz{name=d22-gap}

**What it costs in samples.** Successive samples resemble each other. If $\rho_k$ is their correlation at distance $k$, then $N$ samples are only worth

$$
N_{\text{eff}}=\frac N{1+2\sum_{k\ge1}\rho_k}
$$

With $\rho_k=\lambda^k$ the denominator is $\frac{1+\lambda}{1-\lambda}$. For $\lambda=0.99$, 199 steps are worth one independent sample.

### Metropolis–Hastings: a chain for any target

**The idea.** Propose a move in any way you like. Then accept or refuse it so that detailed balance comes out right.

:::derive[The acceptance rule]
Let $g(y\mid x)$ be the proposal and $A(x,y)$ the probability of accepting. For $x\ne y$ we need

$$
\pi(x)\,g(y\mid x)\,A(x,y)=\pi(y)\,g(x\mid y)\,A(y,x)
$$

Choose $A$ as large as possible. One of the two directions can then always be accepted:

$$
A(x,y)=\min\Big(1,\;\frac{\pi(y)\,g(x\mid y)}{\pi(x)\,g(y\mid x)}\Big)
$$
:::

Only a *ratio* of $\pi$ appears, so $Z$ cancels. **Gibbs sampling is the special case in which nothing is ever refused**: with $g(y\mid x)=\pi(y_i\mid x_{-i})$ and $y_{-i}=x_{-i}$, the fraction is

$$
\frac{\pi(x_{-i})\,\pi(y_i\mid x_{-i})\,\pi(x_i\mid x_{-i})}{\pi(x_{-i})\,\pi(x_i\mid x_{-i})\,\pi(y_i\mid x_{-i})}=1
$$

### Use the slope: Langevin dynamics

For continuous $x$ we can do better than guess blindly. Walk uphill on $\ln\pi$, and add noise:

:::formula[Langevin step]
$$
\begin{aligned}&x_{t+1}=x_t+\frac\eta2\nabla\ln\pi(x_t)+\sqrt\eta\,\varepsilon_t,\\&\varepsilon_t\sim\mathcal N(0,I)\end{aligned}
$$
:::

:::derive[Why exactly this noise?]
In continuous time, the density $p$ of the points obeys the Fokker–Planck equation (drift moves probability, noise spreads it):

$$
\frac{\partial p}{\partial t}=-\nabla\cdot\Big(\tfrac12p\,\nabla\ln\pi\Big)+\tfrac12\nabla\cdot\nabla p
$$

Insert $p=\pi$. Because $\pi\nabla\ln\pi=\nabla\pi$, both terms cancel. So $\pi$ doesn't change: it is stationary. With less noise the points would gather at the peaks, with more they would spread out too far.
:::

Without the noise it is gradient ascent. With it, it is a sampler: optimising and sampling differ by one term. For finite $\eta$ there is a small error, which an acceptance step can remove. The formula needs only the **score** $\nabla\ln\pi$, which a denoising autoencoder can learn (chapter 8). That combination leads to diffusion models.

### What does CD-k really minimise?

Let $p_0$ be the data, $p_k$ the distribution after $k$ Gibbs steps from the data, and $p_\infty$ the model. Hinton's idea was to lower

$$
\text{CD}_k=\text{KL}(p_0\|p_\infty)-\text{KL}(p_k\|p_\infty)\ge0
$$

A step of the chain can't increase the distance from $p_\infty$, so this is never negative. If it is 0, the data doesn't change under the chain, and the model is perfect.

:::derive[Its gradient, and what is left out]
With the free energy $F$:

$$
\begin{aligned}-\nabla\text{CD}_k={}&-\mathbb E_{p_0}[\nabla F]+\mathbb E_{p_k}[\nabla F]\\&+\sum_x\nabla p_k(x)\,\frac{\partial\text{KL}(p_k\|p_\infty)}{\partial p_k(x)}\end{aligned}
$$

The $\ln Z$ terms have cancelled: that is the point of the difference. The second line exists because $p_k$ depends on the parameters too. It is awkward to compute, and in practice simply **dropped**.
:::

So CD follows neither the likelihood nor exactly CD$_k$. [Sutskever and Tieleman (2010)](https://proceedings.mlr.press/v9/sutskever10a.html) showed that the usual CD update isn't the gradient of *any* function. It still works, because the error shrinks with the mixing: it is bounded by the distance between $p_k$ and $p_\infty$, and so by $\lambda_*^k$. At the start of training the weights are small, the chain mixes at once, and CD-1 is good. Later the barriers grow, and one needs a larger $k$ or persistent chains.

### Measuring Z after all

To compare two models we need $Z$. **Annealed importance sampling** ([Neal, 2001](https://doi.org/10.1023/A:1008923215028)) builds a bridge from an easy distribution $f_0$ (with known $Z_0$) to the difficult one $f_1$:

$$
\begin{aligned}&f_\beta(x)=f_0(x)^{1-\beta}f_1(x)^\beta,\\&0=\beta_0<\beta_1<\dots<\beta_K=1\end{aligned}
$$

Draw $x$ from $f_0$. At each stage multiply a weight by $\frac{f_{\beta_k}(x)}{f_{\beta_{k-1}}(x)}$, then do one step of a chain that leaves $f_{\beta_k}$ unchanged. The average weight is an **unbiased** estimate of $Z_1/Z_0$, even if the chains don't converge. But beware: by Jensen's inequality, $\mathbb E[\ln\hat Z]\le\ln Z$. So $Z$ tends to be estimated too small, and the likelihood of the model looks *too good*.

```python
import numpy as np
rng = np.random.default_rng(0)
def metropolis(E):                                         # a ring of states with energies E, often standing still
    n = len(E); T = np.zeros((n, n))
    for i in range(n):
        for j in ((i - 1) % n, (i + 1) % n): T[i, j] = 0.25 * min(1, np.exp(E[i] - E[j]))
        T[i, i] = 1 - T[i].sum()
    return T
gaps = []
for d in (0, 2, 4, 6):                                     # two valleys, a barrier of height d
    E = d * np.sin(np.pi * np.arange(12) / 6)**2
    T, pi = metropolis(E), np.exp(-E) / np.exp(-E).sum()
    assert np.allclose(pi @ T, pi) and np.allclose(pi[:, None] * T, (pi[:, None] * T).T)
    lam = np.sort(np.abs(np.linalg.eigvals(T)))[-2]; gaps.append(1 - lam)
    for t in (5, 50, 500):
        tv = 0.5 * np.abs(np.linalg.matrix_power(T, t) - pi).sum(1)
        assert np.all(tv <= lam**t / (2 * np.sqrt(pi)) + 1e-12)
print([round(1 / g) for g in gaps])                        # the time grows quickly with the barrier
assert gaps[0] > gaps[1] > gaps[2] > gaps[3]

x, eta = np.zeros(20000), 0.05                             # Langevin for a normal target: mean 1, sd 2
for _ in range(2000): x = x + eta / 2 * (-(x - 1) / 4) + np.sqrt(eta) * rng.normal(size=x.shape)
assert abs(x.mean() - 1) < 0.06 and abs(x.std() - 2) < 0.05

b = np.linspace(0, 1, 101); x = rng.normal(size=20000); lw = np.zeros(20000)   # AIS: exp(-x²/8), Z = sd·√(2π)
f = lambda x, b: -(1 - b) * x**2 / 2 - b * x**2 / 8
for k in range(1, 101):
    lw += f(x, b[k]) - f(x, b[k - 1])
    y = x + rng.normal(size=x.shape); ok = np.log(rng.random(x.shape)) < f(y, b[k]) - f(x, b[k]); x = np.where(ok, y, x)
assert np.isclose(np.exp(lw).mean(), 2, rtol=0.02)         # Z1 / Z0 = 2
```

:::answer[Prove it yourself: show that a step of the chain never increases the KL divergence to π]
Write the joint distribution of two successive states in two ways. For $p(x)T(x,y)$ against $\pi(x)T(x,y)$, the chain rule of the KL divergence gives $\text{KL}(p\|\pi)$ if you start with $x$, since the transitions are the same. Starting with $y$ gives $\text{KL}(pT\|\pi)$ plus a second term that isn't negative. So $\text{KL}(pT\|\pi)\le\text{KL}(p\|\pi)$. It is a "second law": in this sense, information about the start can only be lost.
:::

## Common mistakes

:::trap[Easy to get wrong]
- **"Stationary means that the chain stands still."** The state keeps changing. The distribution doesn't.
- **Rows and columns.** With rows as "from", the distribution is a row vector and stands on the left: $\mu T$.
- **Using the first samples.** They still depend on the start.
- **Starting an RBM with $W=0$.** All hidden units then get the same gradient and stay copies of each other. Use small random weights.
- **Thinking that CD follows the exact gradient.** It is an approximation, even with an unlimited number of examples.
- **"Detailed balance is necessary."** It is sufficient. Some chains have a stationary distribution without it.
:::

## How it compares

| | Exact gradient | Gibbs with burn-in | CD-k |
|---|---|---|---|
| Start of the chain | – | random | training example |
| Steps per update | – (sum over $2^{m+n}$ states) | $k+r$, many | $k$, often 1 |
| Samples used | all states | $r$ | 1 |
| Error | none | small, random | biased |
| Usable for pictures? | no | very slow | yes |

## Practice

::::practice[Try these before opening the answers]
1. A chain has $T=\begin{pmatrix}0&1\\1&0\end{pmatrix}$. What is $\pi$, and does the chain converge to it?

:::answer
$\pi=(0.5,0.5)$. The chain is irreducible, so averages over time converge. But it is periodic. Starting at state 1, the distribution jumps between $(1,0)$ and $(0,1)$ forever.
:::

2. Find $\pi$ for $T=\begin{pmatrix}0.9&0.1\\0.3&0.7\end{pmatrix}$.

:::answer
$\pi_1=0.9\pi_1+0.3\pi_2$ gives $\pi_1=3\pi_2$. With the sum 1: $\pi=(0.75,0.25)$.
:::

3. Why does $Z$ disappear in Gibbs sampling?

:::answer
$P(X_i\mid X_{-i})=P(X)/P(X_{-i})$. Numerator and denominator both contain $1/Z$.
:::

4. What is the CD update if the chain returns exactly the training example?

:::answer
Zero. $v=\tilde v$, so both terms are equal.
:::
::::

## In short

:::summary
- In a Markov chain, the next state depends only on the current one. The distribution changes by $\mu\to\mu T$.
- An irreducible, aperiodic chain ends in its stationary distribution $\pi=\pi T$, wherever it starts.
- Gibbs sampling redraws one variable at a time from its conditional probability. Detailed balance shows that $P$ is stationary.
- In an RBM, a whole layer can be drawn at once, with simple sigmoids.
- Contrastive divergence starts the chain at the training example and stops after $k$ steps. It is fast, but biased.
:::
