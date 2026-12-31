---
n: 21
title: Latent variables and RBMs
blurb: How can a network learn to describe, and to produce, pictures that nobody has labelled?
part: Probabilistic and generative models
source: Lecture 19
---
## The problem

So far, networks answered questions about an input. Now we want a model of the inputs themselves.

**An example with words.** You have read many film reviews and want to write a new one. A simple model assumes that each word depends only on the last two:

$$
P(x_i\mid x_1,\dots,x_{i-1})=P(x_i\mid x_{i-2},x_{i-1})
$$

Count how often each word follows each pair of words, and you have all the probabilities. A sentence gets the product of its factors. In the lecture: $0.20\cdot0.25\cdot0.61\cdot0.50\cdot0.33=0.005$.

What can you do with it?

- **Judge:** which of two reviewers more likely wrote this review?
- **Complete:** which word comes next?
- **Generate:** write a new review, word by word.

For generating, don't always take the most likely word, or you always get the same review. Instead, **draw** each word with its probability, like rolling a loaded die.

::viz{name=21-words}

(To keep it small, this one looks at only one previous word.)

**Now pictures.** A black and white picture of $32\times32$ pixels consists of 1024 random variables. A good model of $P(V_1,\dots,V_{1024})$ could generate new pictures, fill in missing parts, remove noise, or say whether a picture is unusual. Such models are called **generative models**. We learn them from pictures alone, without labels.

But how are the pixels connected? Neighbours are, but so are pixels far apart.

## The intuition

:::idea
Neighbouring pixels are alike because they have a common cause: "here is sky", "it is night". Introduce these causes as additional, hidden variables. Given the causes, the pixels no longer need to know about each other.
:::

Such variables are called **latent**: they aren't in the data. We call them $H$, and the visible ones $V$. Two tasks follow:

- **Abstraction**, $P(H\mid V)$: from a picture to its causes.
- **Generation**, $P(V\mid H)$: from causes to a picture. Set "sunny" to 0, and you get a different sky.

Nobody tells the model what its latent variables should mean. It has to find useful ones by itself.

:::intuition[A police sketch]
A witness doesn't describe pixels. They say: round face, beard, glasses. From these few hidden properties the artist can draw the face, and from a photo you can read them off again.

**Where the analogy breaks down**
- "Beard" is a word that people agreed on. The hidden units of a model rarely have such a clear meaning.
- The artist draws one picture. The model gives a probability for every possible picture.
:::

Compare this with chapters 7 and 8: PCA and autoencoders also find short descriptions. But they give one vector $h$, not a distribution, and they can't tell you which values of $h$ are reasonable.

## The restricted Boltzmann machine

Let $V\in\{0,1\}^m$ and $H\in\{0,1\}^n$ be binary. Every visible unit is connected with every hidden unit. There are **no** connections within a layer. That is the *restriction*. The result is a Markov network (chapter 20), and its maximal cliques are the pairs $(v_i,h_j)$.

As factors we take $\phi_{ij}(v_i,h_j)$ for each edge and, in addition, one for each single unit: $\psi_i(v_i)$ and $\xi_j(h_j)$.

$$
\begin{aligned}P(V,H)&=\frac1Z\prod_{i,j}\phi_{ij}(v_i,h_j)\\&\quad\cdot\prod_i\psi_i(v_i)\prod_j\xi_j(h_j)\end{aligned}
$$

These factors should be learnt. So we give them parameters:

$$
\begin{aligned}\phi_{ij}(v_i,h_j)&=e^{w_{ij}v_ih_j}\\\psi_i(v_i)&=e^{b_iv_i}\\\xi_j(h_j)&=e^{c_jh_j}\end{aligned}
$$

A product of powers of $e$ is $e$ to the power of the sum:

:::formula[Restricted Boltzmann machine]
$$
\begin{aligned}P(V,H)&=\frac1Ze^{-E(V,H)}\\E(V,H)&=-\sum_{i,j}w_{ij}v_ih_j\\&\quad-\sum_ib_iv_i-\sum_jc_jh_j\\Z&=\sum_{V,H}e^{-E(V,H)}\end{aligned}
$$
:::

| Symbol | Meaning |
|---|---|
| $v_i$ | visible unit $i$ of $m$, for example a pixel |
| $h_j$ | hidden unit $j$ of $n$ |
| $w_{ij}$ | weight between $v_i$ and $h_j$. $W$ is $m\times n$ |
| $b_i$, $c_j$ | bias of the visible and of the hidden unit |
| $E$ | **energy**: low energy means high probability |
| $Z$ | partition function, a sum over $2^{m+n}$ states |

The name comes from physics. In a gas, the probability of a state is proportional to $e^{-E/kT}$, the **Boltzmann distribution** (or Gibbs distribution).

Read the energy like this: if $w_{ij}$ is large and positive, the state is more likely when both units are on. If it is negative, they avoid each other.

::viz{name=21-rbm}

Now let the machine run, up and down:

::viz{name=f21-rbm}

### An RBM is a stochastic neural network

Now compute the probability of a single unit.

:::derive[Why the sigmoid appears]
Take the visible unit $v_l$ and call all other visible units $V_{-l}$. Collect everything in the energy that is multiplied by $v_l$:

$$
\begin{aligned}\alpha_l(H)&=-\sum_jw_{lj}h_j-b_l\\E(V,H)&=v_l\,\alpha_l(H)+\beta(V_{-l},H)\end{aligned}
$$

$\beta$ contains the rest and doesn't depend on $v_l$. Then

$$
\begin{aligned}&P(v_l=1\mid V_{-l},H)\\&=\frac{e^{-\alpha_l-\beta}}{e^{-\alpha_l-\beta}+e^{-\beta}}\\&=\frac{1}{1+e^{\alpha_l}}=\sigma(-\alpha_l)\end{aligned}
$$

$V_{-l}$ has disappeared. So given $H$, the visible units are independent of each other.
:::

:::formula[Conditional probabilities]
$$
\begin{aligned}P(v_i=1\mid H)&=\sigma\Big(\sum_jw_{ij}h_j+b_i\Big)\\P(h_j=1\mid V)&=\sigma\Big(\sum_iw_{ij}v_i+c_j\Big)\end{aligned}
$$
:::

That looks exactly like a layer of sigmoid neurons. The difference: the sigmoid gives the **probability** that the neuron is on, and then a coin is tossed. That is why it is called a *stochastic* network. The same weights are used in both directions.

:::note[Order of the indices]
The lecture first writes $w_{ij}$ with $i$ for the visible unit, and later with $i$ for the hidden one. Here, the first index is always the visible unit.
:::

:::slow[summing over all hidden states without listing them]
A fixed $V$ gives two hidden units the inputs $1$ and $0$. We need the sum of $e^{1\cdot h_1+0\cdot h_2}$ over all hidden states.

1. **List them.** $h=00$: $e^0=1$. $h=01$: $e^0=1$. $h=10$: $e^1=2.718$. $h=11$: $e^1=2.718$. The sum is $7.436$.
2. **Or take each unit alone:** $(1+e^1)(1+e^0)=3.718\times2=7.436$. The same.

Why does that work? Multiply out the product, and each of the four terms appears exactly once. It needs that no term contains $h_1h_2$, and an RBM has none: there are no connections inside a layer.

With 500 hidden units, the first way needs $2^{500}$ terms and the second needs 500 factors. So summing over $H$ is easy for a given $V$. The *other* sum, over $V$ **and** $H$ together, doesn't fall apart like this, because the units of the two layers are connected. That sum is $Z$, and it's the problem of the rest of this chapter.
:::

## Learning without labels

We want the training pictures to be likely. So we maximise their log-likelihood:

$$
\max_\theta\sum_{k=1}^N\ln P(V=x_k),\qquad\theta=(W,b,c)
$$

The hidden units are summed out: $P(V)=\sum_HP(V,H)$.

:::derive[The gradient of the log-likelihood]
For one training example $V$:

$$
\begin{aligned}\ln P(V)&=\ln\sum_He^{-E(V,H)}\\&\quad-\ln\sum_{V',H}e^{-E(V',H)}\end{aligned}
$$

**First term.** The derivative of $\ln\sum e^{-E}$ is a weighted average of $-\partial E/\partial\theta$:

$$
-\sum_H\underbrace{\frac{e^{-E(V,H)}}{\sum_{H'}e^{-E(V,H')}}}_{P(H\mid V)}\frac{\partial E(V,H)}{\partial\theta}
$$

**Second term.** The same with a sum over all states. Now the weight is $P(V',H)$:

$$
+\sum_{V',H}P(V',H)\,\frac{\partial E(V',H)}{\partial\theta}
$$

**Insert the energy.** $\partial E/\partial w_{ij}=-v_ih_j$. So the first term becomes $+\sum_HP(H\mid V)\,v_ih_j$, and the second $-\sum_{V',H}P(V',H)\,v'_ih_j$.
:::

:::formula[Gradient for a weight]
$$
\begin{aligned}\frac{\partial\ln P(V)}{\partial w_{ij}}&=\mathbb E_{P(H\mid V)}[v_ih_j]\\&\quad-\mathbb E_{P(V,H)}[v_ih_j]\end{aligned}
$$
:::

In words: **how often are both units on when the data is shown, minus how often are they on when the model dreams.** If both are equal, learning stops.

::viz{name=21-learn}

The first term is easy, because $\mathbb E[v_ih_j]=v_i\,\sigma(\sum_iw_{ij}v_i+c_j)$. The second one is a sum over $2^{m+n}$ states. For six pixels, the animation can do it. For 784 pixels, nobody can.

### Replace the sum with samples?

The average weight of 10 million people can't be measured exactly either. You take 10,000 random people and average those. That works because

$$
\mathbb E[f(X)]=\sum_xP(x)f(x)\approx\frac1n\sum_{k=1}^nf(x_k)
$$

if the $x_k$ are drawn **from $P$**. Everyone in the city is equally likely, so drawing is easy.

Pictures aren't equally likely. If you draw 1024 random pixels, you get noise, practically never a picture with noticeable probability. You would have to draw from $P(V,H)$. But for that we need $Z$, which we can't compute. Chapter 22 shows a way out: a **Markov chain** that only uses the simple conditional probabilities.

:::beyond[the hidden units can be summed out]
Because the hidden units are independent given $V$, the sum over $H$ splits into a product:

$$
\begin{aligned}&\sum_He^{-E(V,H)}\\&=e^{b^\top v}\prod_{j=1}^n\Big(1+e^{\sum_iw_{ij}v_i+c_j}\Big)\end{aligned}
$$

So up to $Z$, $P(V)$ is easy to compute. The animations on this page use this. See [Hinton's practical guide to RBMs](https://www.cs.toronto.edu/~hinton/absps/guideTR.pdf), where the negative logarithm is called the *free energy*.
:::

## Worked example

:::example[A machine with three visible and two hidden units]
$$
W=\begin{pmatrix}2&-1\\2&-1\\-2&2\end{pmatrix}
$$

$b=(-1,-1,0)$ and $c=(-1,0)$. Take $v=(1,1,0)$ and $h=(1,0)$.

**Energy.** Active pairs: $v_1h_1$ and $v_2h_1$, each with weight 2. Biases: $b_1+b_2=-2$ and $c_1=-1$.

$$
E=-(2+2)-(-2)-(-1)=-1
$$

**Hidden units given $v$:**

$$
\begin{aligned}P(h_1=1\mid v)&=\sigma(2+2-1)=0.953\\P(h_2=1\mid v)&=\sigma(-1-1+0)=0.119\end{aligned}
$$

**Visible units given $h$:** $\sigma(2-1)=0.731$ for the first two and $\sigma(-2+0)=0.119$ for the third.

**Joint probability.** The sum over all $2^5=32$ states is $Z=23.3$. So $P(v,h)=e^{1}/23.3=0.117$. This is the example in the animation above.
:::

## In code

```python
import numpy as np
from itertools import product

W = np.array([[2, -1], [2, -1], [-2, 2.0]])
b, c = np.array([-1, -1, 0.0]), np.array([-1, 0.0])
sig = lambda x: 1 / (1 + np.exp(-x))
E = lambda v, h: -(v @ W @ h + b @ v + c @ h)

Vs = [np.array(v) for v in product((0, 1), repeat=3)]
Hs = [np.array(h) for h in product((0, 1), repeat=2)]
Z = sum(np.exp(-E(v, h)) for v in Vs for h in Hs)

v, h = np.array([1, 1, 0]), np.array([1, 0])
print(E(v, h), (np.exp(-E(v, h)) / Z).round(3))         # -1.0 0.117
print(sig(v @ W + c).round(3), sig(W @ h + b).round(3))

# exact gradient of ln P(v) for W, checked against a numerical slope
data = np.outer(v, sig(v @ W + c))
model = sum(np.exp(-E(x, y)) / Z * np.outer(x, y) for x in Vs for y in Hs)

def lnP(W2):
    e = lambda x, y: np.exp(x @ W2 @ y + b @ x + c @ y)
    return np.log(sum(e(v, y) for y in Hs) / sum(e(x, y) for x in Vs for y in Hs))
D = np.zeros_like(W); D[0, 0] = 1e-5
assert np.isclose((lnP(W + D) - lnP(W - D)) / 2e-5, (data - model)[0, 0])
```

## Going deeper

:::beyond[graduate level]
This part goes further than the notes and the lectures. It uses more maths, and you can skip it on a first reading. Each result is proved here, or its source is linked. The code at the end checks the main results with numbers.
:::

An RBM has a hidden layer that nobody observes. That one fact changes the mathematics of learning. This part shows how to learn with hidden variables in general, why an RBM can represent anything, and why its gradient has two halves.

### EM: learning when something is hidden

**The idea.** If we knew the hidden values, learning would be easy. If we knew the parameters, guessing the hidden values would be easy. So take turns.

:::derive[A lower bound that touches]
For any distribution $q(h)$,

$$
\begin{aligned}\ln p_\theta(v)&=\mathcal L(q,\theta)+\text{KL}\big(q(h)\,\|\,p_\theta(h\mid v)\big)\\\mathcal L(q,\theta)&=\sum_hq(h)\ln\frac{p_\theta(v,h)}{q(h)}\end{aligned}
$$

(Insert $p_\theta(v,h)=p_\theta(h\mid v)\,p_\theta(v)$ to check.) Since $\text{KL}\ge0$, $\mathcal L$ is a lower bound.

**E-step.** Set $q(h)=p_\theta(h\mid v)$. The KL term is 0, and the bound touches $\ln p_\theta(v)$.

**M-step.** Keep $q$ and maximise $\mathcal L$ over $\theta$. The bound rises, and $\ln p$ lies above it:

$$
\ln p_{\theta'}(v)\ge\mathcal L(q,\theta')\ge\mathcal L(q,\theta)=\ln p_\theta(v)\quad\blacksquare
$$
:::

So the likelihood **never falls**, without any learning rate. This is the EM algorithm ([Dempster, Laird and Rubin, 1977](https://doi.org/10.1111/j.2517-6161.1977.tb01600.x)). It may still stop at a local maximum.

::viz{name=d21-em}

For the RBM, the E-step is easy, because $p(h\mid v)$ is a product. The M-step isn't: it contains $Z$. That is why we use gradients there. For the VAE of chapter 23 it's the other way round: the E-step is impossible, so a network approximates it.

### The two halves of the gradient, for every energy model

:::derive[One formula for all models with hidden variables]
Let $p(v,h)=e^{-E_\theta(v,h)}/Z$ and define the **free energy** $F(v)=-\ln\sum_he^{-E(v,h)}$. Then $\ln p(v)=-F(v)-\ln Z$, with $Z=\sum_ve^{-F(v)}$. Differentiate:

$$
\begin{aligned}\nabla\ln p(v)&=-\nabla F(v)+\sum_{v'}p(v')\nabla F(v')\\&=-\mathbb E_{p(h\mid v)}[\nabla E]+\mathbb E_{p(v',h)}[\nabla E]\end{aligned}
$$
:::

The first half pulls the energy down at the data. The second pushes it up wherever the model itself likes to be. Learning stops when both cancel. The convex case in chapter 20 had a fixed number on the left. Now $\mathbb E_{p(h\mid v)}$ depends on $\theta$ as well, and $\ln p(v)$ becomes a **difference** of two convex functions (when $E$ is linear in $\theta$). That is where the local maxima come from.

**Why "free energy"?** From the variational principle in chapter 20, for a fixed $v$:

$$
F(v)=\min_q\big\{\mathbb E_q[E(v,h)]-H(q)\big\}
$$

Average energy minus entropy: exactly the free energy of physics at temperature 1. Nature, EM and the VAE all minimise the same expression.

### A product of experts

Sum out the hidden units of an RBM, and each contributes one factor:

$$
p(v)=\frac1Z\,e^{b^\top v}\prod_{j}\big(1+e^{c_j+W_j^\top v}\big)
$$

Here $W_j$ holds the weights of hidden unit $j$. Each factor is an *expert* with a soft veto: it is about 1 for one half of the space and grows on the other half. Compare this with a mixture, which **adds** its members:

| | Mixture (sum) | RBM (product) |
|---|---|---|
| To be likely, a state must please | one member | nearly all experts |
| With more members it can get | only broader than its narrowest member | sharper than every single one |
| Regions told apart by $n$ units | $n$ | up to $2^n$ |
| Normalising | trivial | needs $Z$ |

An RBM with $n$ hidden units is a mixture of $2^n$ product distributions, one for every $h$, but with only $mn+m+n$ parameters. That is the exact meaning of a **distributed representation**.

### An RBM can represent any distribution

:::derive[One hidden unit per state (Le Roux and Bengio, 2008)]
Suppose an RBM represents some $p$. We want to raise the probability of one single state $v^*$ and leave the *ratios* among all others unchanged. Add one hidden unit with weights

$$
w_i=a\,(2v_i^*-1),\qquad c=-a\sum_iv_i^*+\lambda
$$

Then $c+w^\top v=\lambda-a\,m$, where $m$ is the number of positions in which $v$ differs from $v^*$. The new factor $1+e^{c+w^\top v}$ is

- $1+e^\lambda$ for $v=v^*$
- at most $1+e^{\lambda-a}$ for all others, which goes to 1 for $a\to\infty$.

After normalising, only $v^*$ has gained. Start with the uniform distribution and correct the states one after another. To *any* accuracy, $2^m$ hidden units suffice ([the paper](https://doi.org/10.1162/neco.2008.04-07-510)). $\blacksquare$
:::

As with universal approximation in chapter 3, this says what is possible, not what is efficient. Exponentially many units are no use in practice.

### Which parameters can the data determine?

Different parameters can give the same distribution, so learning has no unique goal.

- **Swap** two hidden units with their weights: $n!$ equal solutions.
- **Flip** a hidden unit, $h_j\to1-h_j$. With $W_j\to-W_j$, $c_j\to-c_j$ and $b\to b+W_j$ the distribution stays the same: another factor $2^n$.

:::derive[Check the flip]
$$
1+e^{c_j+W_j^\top v}=e^{c_j+W_j^\top v}\big(1+e^{-c_j-W_j^\top v}\big)
$$

The first factor is a constant times $e^{W_j^\top v}$. The constant disappears in $Z$, and $W_j$ moves into the bias $b$. $\blacksquare$
:::

So never ask "what does hidden unit 7 mean?" as if there were a true answer. Its opposite would do equally well.

```python
import numpy as np
from itertools import product
rng = np.random.default_rng(0)
m, n = 4, 3
V = np.array(list(product([0, 1], repeat=m))); Hh = np.array(list(product([0, 1], repeat=n)))
def p(W, b, c):
    q = np.exp(V @ b) * np.prod(1 + np.exp(c + V @ W), axis=1); return q / q.sum()
W, b, c = rng.normal(size=(m, n)), rng.normal(size=m), rng.normal(size=n)
joint = np.exp(V @ b[:, None] + (Hh @ c)[None] + V @ W @ Hh.T)
assert np.allclose(joint.sum(1) / joint.sum(), p(W, b, c))               # product of experts = sum over h
W2, c2 = W.copy(), c.copy(); W2[:, 0] *= -1; c2[0] *= -1
assert np.allclose(p(W, b, c), p(W2, b + W[:, 0], c2))                   # the flip changes nothing

target = rng.dirichlet(np.ones(2**m)); a = 40.0            # build any distribution, state by state
base = target.min() * 0.999
cols = [(a * (2 * v - 1), -a * v.sum() + np.log(t / base - 1)) for v, t in zip(V, target)]
q = p(np.array([w for w, _ in cols]).T, np.zeros(m), np.array([c for _, c in cols]))
assert np.allclose(q, target, atol=1e-9)

x = np.r_[rng.normal(-2, 1, 200), rng.normal(2, 1, 100)]   # EM for two bells: it never goes down
mu, pi, last = np.array([-0.5, 0.6]), 0.5, -np.inf
for _ in range(40):
    d = np.exp(-(x[:, None] - mu)**2 / 2) / np.sqrt(2 * np.pi) * np.array([1 - pi, pi])
    ll = np.log(d.sum(1)).sum(); assert ll >= last - 1e-9; last = ll
    r = d / d.sum(1, keepdims=True); mu = r.T @ x / r.sum(0); pi = r[:, 1].mean()
print(mu.round(2), round(pi, 2))                           # near -2, 2 and 1/3
```

:::answer[Prove it yourself: why is E-step plus gradient the same as the plain gradient?]
At $q=p_\theta(h\mid v)$ the bound touches $\ln p_\theta(v)$ from below. Two smooth functions that touch without crossing have the same slope there. So $\nabla_\theta\mathcal L(q,\theta)=\nabla_\theta\ln p_\theta(v)$ at this point, for fixed $q$: $\mathbb E_{p(h\mid v)}[\nabla\ln p_\theta(v,h)]$. This is **Fisher's identity**, and it is why the first half of the RBM gradient is an average over $p(h\mid v)$.
:::

## Common mistakes

:::trap[Easy to get wrong]
- **The sign of the energy.** Low energy means high probability, because of the minus in $e^{-E}$.
- **"Restricted" means small.** It means no connections within a layer.
- **"The visible units are independent."** Only given $H$. Without $H$, they depend on each other, and that is the whole point.
- **Taking the most likely value when generating.** Then you always get the same result. Draw instead.
- **Expecting hidden units with a clear meaning.** "Sunny" and "night" are only our picture of them.
- **Uniform random states for the second term.** Almost all of them have a tiny probability. You have to draw from the model.
:::

## How it compares

| | PCA | Autoencoder | RBM |
|---|---|---|---|
| Hidden description | vector | vector | random binary vector |
| $P(H\mid V)$ | – | – | product of sigmoids |
| $P(V)$ | – | – | defined, but $Z$ is intractable |
| New samples | no | no useful way | yes, with a Markov chain |
| Objective | reconstruction | reconstruction | likelihood |
| Weights back | $W^\top$ | own weights or $W^\top$ | the same $W$ |

## Practice

::::practice[Try these before opening the answers]
1. How many parameters does an RBM with 784 visible and 100 hidden units have? How many terms does $Z$ have?

:::answer
$784\cdot100+784+100=79{,}284$ parameters. $Z$ has $2^{884}$ terms.
:::

2. All weights are 0. What is $P(v_i=1)$?

:::answer
$\sigma(b_i)$. All units are independent.
:::

3. Compute the energy of $v=(0,0,1)$, $h=(0,1)$ in the worked example.

:::answer
$E=-w_{32}-b_3-c_2=-2$. This state is more likely than the one in the example, by a factor of $e$.
:::

4. Derive the gradient for the bias $c_j$.

:::answer
$\partial E/\partial c_j=-h_j$. So the gradient is $P(h_j=1\mid V)-\mathbb E_{P(V,H)}[h_j]$, or $\sigma(\sum_iw_{ij}v_i+c_j)$ minus its average over the model.
:::
::::

## In short

:::summary
- A generative model describes the inputs themselves. It can judge, complete and generate.
- Latent variables are hidden causes. $P(H\mid V)$ is abstraction, $P(V\mid H)$ is generation.
- An RBM is a Markov network with two layers and no connections within a layer. $P(V,H)=e^{-E(V,H)}/Z$.
- Given one layer, the units of the other are independent, with sigmoid probabilities.
- The gradient of the log-likelihood is the average of $v_ih_j$ under the data minus the average under the model. The second one needs samples from the model.
:::
