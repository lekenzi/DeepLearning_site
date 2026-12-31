---
n: 8
title: Autoencoders
blurb: Train a network to copy its input, but make copying hard. What it learns on the way is the prize.
part: Making networks work
source: Lecture 7
---
## The problem

Labels are expensive. Someone has to look at each picture and write down what it shows. Pictures without labels are nearly free. Can a network learn something useful from them alone?

PCA can. It finds the directions that hold the most variance, without any labels. But PCA is linear: it can only turn and flatten the data. We want something with the same goal that can also learn **curved** shapes.

## The intuition

:::idea
Squeeze the input through a narrow middle layer, and ask the network to rebuild it on the other side. If that works, the middle layer must hold everything that matters.
:::

:::intuition[Describing a picture over the phone]
You describe a drawing to a friend over the phone, and your friend draws it. If you may only use ten words, you must say what matters: "two circles joined by a line". The ten words are the **code**. You are the encoder, your friend is the decoder.

With unlimited words you could read out every dot. The copy would be perfect, but neither of you would have understood the drawing.

**Where the analogy breaks down**
- You and your friend already share a language. An autoencoder has to invent its own, and nothing makes it readable for us.
- The code is made of real numbers, not words. In principle one real number can hold a great deal, so a narrow layer isn't always a tight limit.
:::

## The basic autoencoder

:::formula[Autoencoder]
$$
\begin{aligned}h&=g(Wx+b)&&\text{encoder}\\\hat x&=f(W^*h+c)&&\text{decoder}\end{aligned}
$$
:::

| Symbol | Meaning |
|---|---|
| $x\in\mathbb R^n$ | the input, which is also the target |
| $h\in\mathbb R^k$ | the hidden representation, or code |
| $W,b$ | encoder weights ($k\times n$) and biases |
| $W^*,c$ | decoder weights ($n\times k$) and biases. The star is just a name here |
| $g,f$ | activation functions of the encoder and the decoder |
| $\hat x$ | the reconstruction |

- **Undercomplete**, $k<n$: the code is smaller than the input. If $\hat x$ is still good, $h$ has captured the important features.
- **Overcomplete**, $k\ge n$: the network can copy $x$ into $h$ and back. The loss is zero and nothing is learnt. Such networks need an extra restriction, which is the subject of the second half of this chapter.

Watch pictures being squeezed and rebuilt. The other kinds in the list are explained further down:

::viz{name=f8-autoencoder}

### Which decoder, and which loss?

| Input | Decoder $f$ | Loss for one example |
|---|---|---|
| real numbers | linear | $\sum_j(\hat x_j-x_j)^2$ |
| 0 or 1 | sigmoid | $-\sum_j\big[x_j\log\hat x_j+(1-x_j)\log(1-\hat x_j)\big]$ |

A sigmoid or tanh decoder can't produce a value such as 3.5, so it doesn't suit real inputs. For binary inputs, the sigmoid output can be read as a probability, and the cross-entropy is smallest exactly when $\hat x_j=x_j$.

Training is ordinary backpropagation. Only the first step is new:

$$
\begin{aligned}\text{squared error:}\quad&\frac{\partial\mathscr L}{\partial\hat x}=2(\hat x-x)\\\text{cross-entropy:}\quad&\frac{\partial\mathscr L}{\partial\hat x_j}=-\frac{x_j}{\hat x_j}+\frac{1-x_j}{1-\hat x_j}\end{aligned}
$$

Multiply the second by the slope of the sigmoid, $\hat x_j(1-\hat x_j)$, and everything cancels to $\hat x_j-x_j$. We saw the same cancellation in chapter 4.

## A linear autoencoder is PCA

Four conditions make the two equal: a **linear encoder**, a **linear decoder**, **squared error**, and inputs that are **centred** (and divided by $\sqrt m$, so that $X^\top X$ is the covariance matrix).

::viz{name=8-linear}

:::derive[Why they agree]
Stack the examples in the rows of $X$, and the codes in the rows of $H$. We minimise

$$
\lVert X-HW^*\rVert_F^2
$$

$HW^*$ has rank at most $k$. From chapter 7 we know the best approximation of rank $k$: the first $k$ terms of the SVD $X=U\Sigma V^\top$. So one solution is

$$
H=U_k\Sigma_k,\qquad W^*=V_k^\top
$$

where the index $k$ means the first $k$ columns. Is this $H$ a linear function of $X$? Multiply the SVD by $V_k$:

$$
XV_k=U\Sigma V^\top V_k=U_k\Sigma_k=H
$$

Yes. The encoder weights are $V_k$, the first $k$ eigenvectors of $X^\top X$. That is the PCA projection.
:::

:::wrong[a step in the lecture's proof]
The lecture reaches the same result through $(XX^\top)^{-1}$. That matrix is $m\times m$ with rank at most $n$. With more examples than features, which is the usual case, it has no inverse. The shorter proof above doesn't need it.
:::

:::note
The solution isn't unique. For any invertible matrix $M$, the pair $HM$ and $M^{-1}W^*$ gives the same reconstruction. So a trained linear autoencoder finds the same **subspace** as PCA, but its hidden units needn't be the principal components themselves. [Baldi and Hornik (1989)](https://doi.org/10.1016/0893-6080%2889%2990014-2) also showed that this loss has no bad local minima.
:::

With non-linear activations and more layers, an autoencoder can go beyond PCA and follow curved shapes.

## Making copying hard

An overcomplete network, and sometimes even an undercomplete one, can cheat by copying. Each method below blocks that in a different way.

::viz{name=8-penalties}

The pictures are $4\times4$ pixels and show one or two full lines. The network has 20 hidden units for 16 pixels, so it *could* copy.

### Weight decay and tied weights

The simplest idea is to add $\lambda\lVert\theta\rVert^2$ to the loss. Its gradient just adds a term proportional to $W$. (With this form the term is $2\lambda W$. The lecture writes $\lambda W$, which takes the factor 2 into $\lambda$.)

Another trick is to **tie** the weights: $W^*=W^\top$. That halves the number of weights.

### Denoising autoencoders

Damage the input, and ask for the **clean** version back ([Vincent and colleagues, 2008](https://doi.org/10.1145/1390156.1390294)). For example, set each input to zero with probability $q$:

$$
\begin{aligned}P(\tilde x_j=0\mid x_j)&=q\\P(\tilde x_j=x_j\mid x_j)&=1-q\end{aligned}
$$

The encoder sees $\tilde x$, but the loss compares $\hat x$ with $x$. Copying no longer works, because it would copy the damage too. To fill in a missing pixel, the network has to learn how pixels depend on each other. For real inputs, adding Gaussian noise is common.

:::key
The noise is only used in training, and the target is always the clean input. If the target were the damaged input, copying would be perfect again.
:::

### What does a hidden unit look for?

Take a unit $h_1=\sigma(w^\top x)$ and ask which input of length 1 excites it most:

$$
\max_x\;w^\top x\quad\text{with}\quad\lVert x\rVert=1
$$

A dot product is largest when both vectors point the same way, so the answer is $x=w/\lVert w\rVert$. **The weights themselves are the picture the unit looks for.** The lecture draws these pictures for handwritten digits. A plain autoencoder's pictures show little structure. With 25% noise, units begin to look like detectors for pen strokes, and with 50% noise the strokes get wider, because a unit must rely on more neighbours. The animation above draws the weights in the same way.

### Sparse autoencoders

Allow many hidden units, but let only a few be active for each input. With sigmoid units, "active" means close to 1. The average activity of unit $l$ over $m$ examples is

$$
\hat\rho_l=\frac1m\sum_{i=1}^mh_l(x_i)
$$

Choose a small target such as $\rho=0.005$, and punish any other average:

:::formula[Sparsity penalty]
$$
\Omega=\sum_{l=1}^k\rho\log\frac{\rho}{\hat\rho_l}+(1-\rho)\log\frac{1-\rho}{1-\hat\rho_l}
$$
:::

This is the KL divergence between two coins: one that lands on heads with probability $\rho$, and one with probability $\hat\rho_l$. It is 0 when they agree, and positive otherwise.

::viz{name=8-kl}

:::derive[The gradient of the sparsity penalty]
Differentiate one term with respect to $\hat\rho_l$:

$$
\frac{\partial\Omega}{\partial\hat\rho_l}=-\frac{\rho}{\hat\rho_l}+\frac{1-\rho}{1-\hat\rho_l}
$$

It is zero at $\hat\rho_l=\rho$. The average activity depends on the weights through every example. With $a_{il}=\sum_jW_{lj}x_{ij}+b_l$,

$$
\frac{\partial\hat\rho_l}{\partial W_{lj}}=\frac1m\sum_{i=1}^mg'(a_{il})\,x_{ij}
$$

The chain rule multiplies the two. This is added to the usual gradient of the loss.
:::

### Contractive autoencoders

Ask directly that the code should not react to small changes of the input ([Rifai and colleagues, 2011](https://icml.cc/2011/papers/455_icmlpaper.pdf)):

:::formula[Contractive penalty]
$$
\Omega=\lVert J_x(h)\rVert_F^2=\sum_{j=1}^n\sum_{l=1}^k\Big(\frac{\partial h_l}{\partial x_j}\Big)^2
$$
:::

$J$ is the **Jacobian**: its entry in row $l$ and column $j$ says how much unit $l$ changes when input $j$ changes a little. For a sigmoid encoder it is cheap to compute, because $\frac{\partial h_l}{\partial x_j}=h_l(1-h_l)W_{lj}$.

Doesn't this fight against reconstruction? Yes, and that is the point:
- the loss says: *notice* the differences between inputs
- the penalty says: *ignore* them

The compromise is to notice only the differences that matter most. If the data lies along a line, the code stays sensitive along the line and becomes insensitive across it. That is close in spirit to PCA.

## Worked example

:::example[One pass through a small autoencoder]
Binary input $x=[1,0]$, one hidden unit, sigmoids everywhere. $W=[1,-1]$, $b=0$, $W^*=[2,-2]^\top$ and $c=[0,0]$.

**Encode.** $h=\sigma(1)=0.731$

**Decode.** $\hat x=[\sigma(1.462),\sigma(-1.462)]=[0.812,0.188]$

**Loss.** $-\log0.812-\log(1-0.188)=0.208+0.208=0.416$

**Gradient at the output.** $\hat x-x=[-0.188,0.188]$

**Decoder gradient.** Multiply by $h$: $[-0.137,0.137]$

**Encoder gradient.** Back to $h$: $2(-0.188)+(-2)(0.188)=-0.752$. Times the slope $0.731\times0.269=0.197$ gives $-0.148$. Times $x$: $[-0.148,0]$.

A step downhill makes $W^*_1$ and $W_1$ larger, so the reconstruction becomes sharper.

**Sparsity penalty** for $\rho=0.1$ and $\hat\rho=0.731$: $0.1\ln\frac{0.1}{0.731}+0.9\ln\frac{0.9}{0.269}=-0.199+1.087=0.888$.

**Contractive penalty:** $0.197^2\times(1^2+1^2)=0.077$.
:::

## In code

```python
import numpy as np
rng = np.random.default_rng(0)
t = rng.normal(size=(200, 1))
X = t @ np.array([[2.0, 1.0]]) + 0.2 * rng.normal(size=(200, 2))
X -= X.mean(axis=0)

W = rng.normal(size=(2, 1)) * 0.1       # encoder, one hidden unit
D = rng.normal(size=(1, 2)) * 0.1       # decoder
for step in range(2000):                # plain gradient descent
    H = X @ W
    R = 2 * (H @ D - X) / len(X)        # gradient at the output
    W, D = W - 0.02 * X.T @ R @ D.T, D - 0.02 * H.T @ R

ae = ((X - X @ W @ D) ** 2).sum(axis=1).mean()
lam, P = np.linalg.eigh(X.T @ X / len(X))
print(round(ae, 4), round(lam[0], 4))   # the same error as PCA
assert np.isclose(ae, lam[0], rtol=1e-3)
direction = D[0] / np.linalg.norm(D)
assert np.isclose(abs(direction @ P[:, 1]), 1, atol=1e-3)
```

## Common mistakes

:::trap[Easy to get wrong]
- **Judging an autoencoder by its training loss.** Zero loss may mean that it only copies.
- **Using a sigmoid decoder for real-valued data.** It can't leave the range from 0 to 1.
- **Comparing with the noisy input.** A denoising autoencoder must be compared with the clean one.
- **Saying that every autoencoder is PCA.** That holds only for the linear one, with squared error and centred data.
- **Expecting to generate new data.** A random code usually decodes to nonsense, because nothing says which codes are used. Chapter 23 fixes that.
:::

## How it compares

| Type | What is restricted | Extra setting |
|---|---|---|
| Undercomplete | the size of the code | $k$ |
| Weight decay | the size of the weights | $\lambda$ |
| Denoising | the input is damaged | $q$ or the noise level |
| Sparse | how many units are active | $\rho$ and the strength |
| Contractive | how strongly the code reacts | the strength |
| Variational (chapter 23) | the code must follow a chosen distribution | the prior |

Once trained, throw the decoder away and use $h$ as the input of a classifier. This was one of the ways of pretraining deep networks in chapters 1 and 10.

## Practice

::::practice[Try these before opening the answers]
1. An autoencoder has 784 inputs and 100 hidden units. How many parameters does it have, with and without tied weights?

:::answer
Encoder: $784\times100+100=78{,}500$. Decoder: $100\times784+784=79{,}184$. Together 157,684. With tied weights we save 78,400, so 79,284.
:::

2. Your inputs are brightness values between 0 and 1. Is a sigmoid decoder allowed?

:::answer
Yes. The values lie in the right range. Squared error and cross-entropy both work. With cross-entropy the smallest possible loss isn't 0 for values strictly between 0 and 1, but it is still reached at $\hat x=x$.
:::

3. What is the sparsity penalty for $\rho=\hat\rho=0.05$? And its slope?

:::answer
Both are 0. The averages agree, so there is nothing to correct.
:::

4. A denoising autoencoder is trained with $q=0$. What is it?

:::answer
A plain autoencoder. Nothing is damaged, so copying works again.
:::
::::

## In short

:::summary
- An autoencoder learns to rebuild its input. The hidden code is what we want.
- Linear, with squared error and centred data, it finds the same subspace as PCA.
- An overcomplete autoencoder can cheat by copying, so it needs a restriction.
- Denoising damages the input, sparse limits the activity, contractive limits the sensitivity.
- The weights of a hidden unit show the input it looks for.
:::
