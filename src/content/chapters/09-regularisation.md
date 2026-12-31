---
n: 9
title: Bias, variance and regularisation
blurb: A network can learn its training data by heart. How do we make it do well on data it has never seen?
part: Making networks work
source: Lecture 8 and the Lecture 6 slides on regularisation
---
## The problem

A deep network may have millions of parameters, and far fewer training examples. It can drive the training error to zero just by memorising. But we don't care about the training data. We care about the **next** example.

So far the only goal was a smaller training loss. This chapter asks two new questions:
1. How do we measure whether a model will do well on new data?
2. How do we stop it from memorising, without making it too simple to learn anything?

## The intuition

:::idea
A model that is too simple is always wrong in the same way. A model that is too flexible is wrong in a different way for each training set. We look for the point in between, and regularisation is how we get there.
:::

:::intuition[Archers]
Two archers shoot at a target.
- **High bias:** all arrows land close together, but far to the left of the centre. The sight is bent.
- **High variance:** the arrows land all around the centre, widely scattered. On average they are right, but no single shot is good.

Each arrow is one model, trained on its own sample of the data. The centre is the truth.

**Where the analogy breaks down**
- An archer shoots many times. In practice you train one model on one dataset, so you see one arrow and can't tell bias from variance by looking at it.
- With archers both faults can be cured separately. With models, curing one often makes the other worse.
:::

## Bias and variance

Suppose the truth is $y=f(x)+\varepsilon$, where the noise $\varepsilon$ has mean 0 and variance $\sigma^2$. We draw a training set, fit a model $\hat f$, and repeat this many times.

:::formula[Bias and variance at a point $x$]
$$
\begin{aligned}\text{Bias}&=\mathbb E[\hat f(x)]-f(x)\\\text{Variance}&=\mathbb E\big[(\hat f(x)-\mathbb E[\hat f(x)])^2\big]\end{aligned}
$$
:::

The expectation is taken over training sets. Bias says how far the **average** model is from the truth. Variance says how much single models differ from their average.

::viz{name=9-bias}

:::derive[Error = bias² + variance + noise]
Take a new point $y=f+\varepsilon$, whose noise is independent of $\hat f$. Write $\bar f=\mathbb E[\hat f]$. Then

$$
y-\hat f=\varepsilon+(f-\bar f)+(\bar f-\hat f)
$$

Square this and take the expectation. All three mixed terms vanish: $\varepsilon$ has mean 0 and is independent of the rest, $f-\bar f$ is a constant, and $\bar f-\hat f$ has mean 0. What remains is

$$
\begin{aligned}\mathbb E[(y-\hat f)^2]={}&\underbrace{\sigma^2}_{\text{noise}}+\underbrace{(f-\bar f)^2}_{\text{bias}^2}\\&+\underbrace{\mathbb E[(\hat f-\bar f)^2]}_{\text{variance}}\end{aligned}
$$
:::

No model can remove the noise term. In the animation, the red curve is the sum of the three. It falls while bias falls, then rises when variance takes over.

## Why the training error flatters us

We would like to know the true error $\mathbb E[(\hat f(x_i)-f(x_i))^2]$, but we don't know $f$. We only see $y_i$ and our prediction $\hat y_i$. Put $y_i=f(x_i)+\varepsilon_i$ into $(\hat y_i-y_i)^2$, expand, and rearrange:

$$
\begin{aligned}\mathbb E[(\hat f-f)^2]={}&\underbrace{\mathbb E[(\hat y_i-y_i)^2]}_{\text{error we can measure}}-\underbrace{\mathbb E[\varepsilon_i^2]}_{\sigma^2}\\&+2\,\underbrace{\mathbb E[\varepsilon_i(\hat f-f)]}_{\text{covariance}}\end{aligned}
$$

- **On test data**, $\varepsilon_i$ played no part in fitting $\hat f$. The two are independent, and the last term is zero. So the test error is the true error plus a constant.
- **On training data**, $\hat f$ was fitted to $y_i$, noise included. The last term is positive, so the training error is **too low**.

How much too low? For Gaussian noise, Stein's lemma gives

$$
\begin{aligned}\frac1n\sum_{i=1}^n&\,\mathbb E[\varepsilon_i(\hat f(x_i)-f(x_i))]\\&=\frac{\sigma^2}n\sum_{i=1}^n\mathbb E\Big[\frac{\partial\hat f(x_i)}{\partial y_i}\Big]\end{aligned}
$$

The derivative asks: if I move one training point, how much does the prediction there move? A flexible model follows every point, so its value is large. A simple model hardly reacts. For least squares with $d$ parameters, the sum is exactly $d$.

:::key
true error = training error + constant + (something that grows with model complexity). So don't minimise the training error alone:

$$
\min_\theta\;\mathscr L_{\text{train}}(\theta)+\Omega(\theta)
$$

Here $\Omega$ is large for complex models. Every method below is a way to supply such an $\Omega$, openly or in disguise.
:::

## L2 regularisation

:::formula[Weight decay]
$$
\begin{aligned}\widetilde{\mathscr L}(w)&=\mathscr L(w)+\frac\alpha2\lVert w\rVert^2\\w_{t+1}&=w_t-\eta\nabla\mathscr L(w_t)-\eta\alpha w_t\end{aligned}
$$
:::

Large weights now cost something. The update pulls every weight towards zero a little in each step.

:::derive[Which weights shrink most?]
Let $w^*$ be the minimum of $\mathscr L$ without the penalty. Near it, the loss is a bowl with Hessian $H$:

$$
\nabla\mathscr L(w)=H(w-w^*)
$$

At the new minimum $\tilde w$, the regularised gradient is zero:

$$
\begin{aligned}H(\tilde w-w^*)+\alpha\tilde w&=0\\\tilde w&=(H+\alpha I)^{-1}Hw^*\end{aligned}
$$

$H$ is symmetric, so $H=Q\Lambda Q^\top$ with orthonormal $Q$. Then

$$
\tilde w=Q(\Lambda+\alpha I)^{-1}\Lambda\,Q^\top w^*
$$

Read it from the right: turn $w^*$ to the axes of the bowl, multiply each coordinate by $\frac{\lambda_i}{\lambda_i+\alpha}$, and turn back.
:::

:::slow[two weights, one penalty]
Two weights both want to be 2. The loss is steep along the first (curvature $\lambda=10$) and flat along the second ($\lambda=0.1$). Choose $\alpha=1$.

1. **Steep:** the factor is $\frac{10}{10+1}=0.91$. The weight becomes $1.82$.
2. **Flat:** the factor is $\frac{0.1}{0.1+1}=0.09$. The weight becomes $0.18$.
3. **What does it cost?** The loss rises by $\frac\lambda2(w-2)^2$. Along the steep axis that is $5\times0.18^2=0.17$, along the flat one $0.05\times1.82^2=0.17$. Nearly the same.

So the penalty asks each weight: *does the data really insist on you?* A flat direction means that the data hardly cares, so this weight was fitted mostly to noise. It is the one that goes.

If you add up the factors, $0.91+0.09=1.0$, you get the **effective number of parameters**. We have two weights, but the model behaves as if it had one.
:::

- Steep direction, $\lambda_i\gg\alpha$: the factor is about 1. The loss cares about it, so it stays.
- Flat direction, $\lambda_i\ll\alpha$: the factor is about 0. The loss hardly notices, so it goes.

The number of parameters that are still "in use" is

$$
\sum_{i=1}^n\frac{\lambda_i}{\lambda_i+\alpha}<n
$$

:::wrong["all of its elements are shrinking"]
The coordinates along the axes of the bowl all shrink. The weights themselves needn't. With eigenvalues 3.8 and 0.2, axes at 45°, $w^*=(1,0)$ and $\alpha=1$, the result is $\tilde w=(0.479,0.313)$. The first weight shrinks, but the second **grows** from 0.
:::

## Early stopping

Watch the error on validation data while training. If it hasn't improved for $p$ steps (the **patience**), stop, and go back to the best model.

It needs no change to the loss, costs almost nothing, and works together with other methods. But why does it regularise? In $t$ steps, with gradients of size at most $\tau$, the weights can't move further than $\eta t\tau$ from their start. So a short training limits how far we can explore.

:::derive[Early stopping behaves like weight decay]
Use the same bowl, and start at $w_0=0$. Gradient descent gives

$$
w_t=(I-\eta H)w_{t-1}+\eta Hw^*
$$

Look at one coordinate along an axis of the bowl, with eigenvalue $\lambda$ and optimum $z^*$. The distance to the optimum shrinks by the same factor every step:

$$
z_t-z^*=(1-\eta\lambda)(z_{t-1}-z^*)
$$

Starting from $z_0=0$, this gives $z_t=\big[1-(1-\eta\lambda)^t\big]z^*$. All coordinates together:

$$
w_t=Q\big[I-(I-\eta\Lambda)^t\big]Q^\top w^*
$$

Weight decay has the same form, with $\frac{\lambda}{\lambda+\alpha}$ in place of $1-(1-\eta\lambda)^t$. For small $\lambda$ the two factors are about $\lambda/\alpha$ and $\eta t\lambda$. They match when

$$
\alpha\approx\frac1{\eta t}
$$

So **few steps act like strong weight decay**.
:::

::viz{name=9-shrink}

:::note
The lecture says that $w_t=\tilde w$ if we choose $\eta$, $t$ and $\alpha$ suitably. With several different eigenvalues, one $\alpha$ can't match all the factors exactly. The two methods are similar, not identical, as the animation shows.
:::

## More data, or noisier data

**Dataset augmentation.** A photo of a 2, turned by 20°, moved a little or slightly blurred, is still a 2. So make new examples from old ones. This works very well for images and speech. For other data it may be hard to find changes that keep the label. And careful: a 6 turned by 180° is a 9.

**Noise on the inputs.** Add Gaussian noise $\varepsilon_i\sim\mathcal N(0,\sigma^2)$ to each input of a linear model $\hat y=\sum_iw_ix_i$. The noisy output is $\tilde y=\hat y+\sum_iw_i\varepsilon_i$, and

$$
\begin{aligned}\mathbb E[(\tilde y-y)^2]&=\mathbb E[(\hat y-y)^2]+\mathbb E\Big[\Big(\sum_iw_i\varepsilon_i\Big)^2\Big]\\&=\mathbb E[(\hat y-y)^2]+\sigma^2\sum_iw_i^2\end{aligned}
$$

The mixed terms vanish, because the noise has mean 0 and its parts are independent. What remains is weight decay! For non-linear networks, small noise acts like a similar penalty ([Bishop, 1995](https://doi.org/10.1162/neco.1995.7.1.108)).

**Noise on the outputs (label smoothing).** Some labels are wrong. So don't ask for certainty. With ten classes, replace the target $[0,0,1,0,\dots]$ by

$$
\Big[\frac\varepsilon9,\frac\varepsilon9,1-\varepsilon,\frac\varepsilon9,\dots\Big]
$$

and minimise the cross-entropy $-\sum_ip_i\log q_i$ as before. ([Szegedy and colleagues, 2015](https://arxiv.org/abs/1512.00567), used a similar form.)

## Sharing and tying parameters

Use the same weights in several places. A convolutional network slides one filter over the whole image (chapter 12). An autoencoder can use $W^\top$ as its decoder (chapter 8). Fewer free parameters mean less room for memorising.

## Ensembles

Train several models and average their predictions. They can be different kinds of model, or the same kind trained with different settings, features or data. **Bagging** trains each one on its own sample, drawn from the training data **with replacement**.

:::derive[When does averaging help?]
Model $i$ makes the error $\varepsilon_i$, with mean 0, variance $V$, and covariance $C$ between any two models. The average of $k$ models has the error $\frac1k\sum_i\varepsilon_i$, and

$$
\begin{aligned}\text{mse}&=\frac1{k^2}\,\mathbb E\Big[\sum_i\varepsilon_i^2+\sum_i\sum_{j\ne i}\varepsilon_i\varepsilon_j\Big]\\&=\frac1{k^2}\big(kV+k(k-1)C\big)\\&=\frac Vk+\frac{k-1}kC\end{aligned}
$$
:::

- Same mistakes everywhere, $C=V$: the error stays $V$. No gain.
- Independent mistakes, $C=0$: the error is $V/k$.

::viz{name=9-bagging}

## Dropout

Ensembles work, but training ten large networks costs ten times as much, and running all of them is slow. **Dropout** gets much of the benefit from one network ([Srivastava and colleagues, 2014](https://jmlr.org/papers/v15/srivastava14a.html)).

For every mini-batch, keep each unit with probability $p$ (often 0.5 for hidden units and 0.8 for inputs), and switch off the others with all their connections. Train the **thinned** network that remains for one step. Then draw a new one.

With $n$ units there are $2^n$ thinned networks. They all share the same weights, so training one also trains many others.

::viz{name=9-dropout}

In a network that is being trained, it looks like this:

::viz{name=f9-dropout}

**At test time** we can't average $2^n$ networks. Instead, use the whole network once, and multiply the output of each unit by $p$, the share of the time it was present. For a single sigmoid or softmax layer on top of the dropped units, this gives exactly the normalised *geometric* mean of all thinned networks. For deeper networks it is an approximation that works well.

**Why it helps.** A unit can't rely on one particular partner, because that partner may be missing. So units can't "co-adapt". If one unit detects noses to find faces, the others must learn to find faces without it.

:::beyond[inverted dropout]
Libraries do the scaling in training instead: they divide the kept units by $p$. Then the expected value is already right, $\mathbb E[\frac mph]=h$ for a mask $m$ that is 1 with probability $p$, and the network needs no change at test time. ([CS231n notes](https://cs231n.github.io/neural-networks-2/)) Beware: in PyTorch, `p` is the probability of **dropping** a unit.
:::

## Does regularisation explain why deep networks work?

The slides end with a surprising experiment. Replace all training labels by random ones. Now there is nothing to learn, so a well-behaved model should fail. Yet deep networks still reach zero training error: they memorise random labels ([Zhang and colleagues, 2016](https://arxiv.org/abs/1611.03530)). The same networks do well on new data when the labels are real, even with explicit regularisation switched off.

So regularisers help, but they aren't the whole reason. Part of the explanation seems to lie in the optimiser: gradient descent itself prefers some solutions over others. This is called **implicit regularisation**. The slides also mention that flat minima of the loss tend to go with better results on new data, and show [pictures of loss surfaces](https://arxiv.org/abs/1712.09913).

:::beyond[double descent]
The U-shaped curve isn't the end of the story. [Belkin and colleagues (2019)](https://doi.org/10.1073/pnas.1903070116) made models larger and larger, past the point where they fit the training data perfectly. The test error first rose, as in the textbook, and then **fell again**, sometimes below the first minimum.
:::

## Worked example

:::example[Weight decay and early stopping with numbers]
A bowl has eigenvalues $\lambda_1=4$ and $\lambda_2=0.25$. Along its axes the optimum is $(1,1)$.

**Weight decay with $\alpha=1$**

$$
\tfrac{4}{4+1}=0.8\qquad\tfrac{0.25}{0.25+1}=0.2
$$

So the solution is $(0.8,0.2)$. Effective parameters: $0.8+0.2=1.0$ instead of 2.

**Early stopping with $\eta=0.1$ and $t=10$**, which matches $\alpha=1/(\eta t)=1$

$$
1-0.6^{10}=0.994\qquad1-0.975^{10}=0.224
$$

Both keep the steep direction and hold back the flat one. For the flat direction they nearly agree. For the steep one, gradient descent has already arrived.

**Bagging.** Ten models with $V=1$ and $C=0.2$: $\frac1{10}+\frac9{10}\times0.2=0.28$. Without correlation it would be 0.1.
:::

## In code

```python
import numpy as np
rng = np.random.default_rng(1)

# Inverted dropout keeps the expected value
def dropout(h, keep, train=True):
    if not train:
        return h
    return h * (rng.random(h.shape) < keep) / keep

h = np.array([2.0, -1.0, 0.5])
mean = np.mean([dropout(h, 0.8) for _ in range(20000)], axis=0)
assert np.allclose(mean, h, atol=0.03)

# Weight decay on a bowl: the formula agrees with gradient descent
H, best, a = np.array([[3.0, 1.0], [1.0, 1.0]]), np.array([1.0, -1.0]), 0.5
w = np.zeros(2)
for _ in range(500):
    w = w - 0.1 * (H @ (w - best) + a * w)
assert np.allclose(w, np.linalg.solve(H + a * np.eye(2), H @ best))

# Bagging: V/k + (k-1)/k * C
k, V, C = 10, 1.0, 0.2
cov = np.full((k, k), C) + (V - C) * np.eye(k)
e = rng.multivariate_normal(np.zeros(k), cov, size=100000).mean(axis=1)
print(round((e ** 2).mean(), 2))          # 0.28
assert abs((e ** 2).mean() - (V / k + (k - 1) / k * C)) < 0.01
```

## Going deeper

:::beyond[graduate level]
This part goes further than the notes and the lectures. It uses more maths, and you can skip it on a first reading. Each result is proved here, or its source is linked. The code at the end checks the main results with numbers.
:::

Can we *prove* that a trained model works on new data? Yes, under conditions. The conditions are instructive, and so is the way in which they fail for deep networks.

### Why training error is honest for one model, but not for the winner

**The idea.** Test one fixed model on $N$ examples, and the result is close to the truth. But if you try a million models and keep the best, its score is partly luck, like the best of a million coin tossers.

:::derive[A bound for finitely many models]
For one fixed model with a loss between 0 and 1, **Hoeffding's inequality** says

$$
P\big(\lvert L-\hat L\rvert>\epsilon\big)\le2e^{-2N\epsilon^2}
$$

Here $L$ is the true error and $\hat L$ the error on $N$ independent examples. For a set $\mathcal H$ of models, the probability that *any* of them deceives us is at most the sum:

$$
P\big(\text{some }h:\lvert L-\hat L\rvert>\epsilon\big)\le2\lvert\mathcal H\rvert e^{-2N\epsilon^2}
$$

Set the right side to $\delta$ and solve for $\epsilon$. With probability $1-\delta$, for **all** models at once:

$$
L\le\hat L+\sqrt{\frac{\ln\lvert\mathcal H\rvert+\ln\frac2\delta}{2N}}
$$
:::

So what counts is the *logarithm* of the number of models: the number of bits needed to name one. Our network from chapter 4 has 89,610 parameters of 32 bits, so $\ln\lvert\mathcal H\rvert\approx2$ million. With the 60,000 examples of MNIST the bound says: the test error is at most the training error plus 4.07. An error can't exceed 1. **The statement is true and worthless.** Such a bound is called *vacuous*.

### Better: measure how well the class fits pure noise

Instead of counting models, ask how well the best of them can follow random signs $s_i=\pm1$:

:::formula[Rademacher complexity]
$$
\mathfrak R_N=\mathbb E_s\Big[\sup_{h\in\mathcal H}\frac1N\sum_{i=1}^Ns_ih(x_i)\Big]
$$
:::

It is 0 for a single model, and 1 for a class that can produce any signs. The gap between true and training error is, on average, at most $2\mathfrak R_N$.

:::derive[Linear models: the norm counts, not the number of weights]
Take $h(x)=w^\top x$ with $\lVert w\rVert\le B$ and $\lVert x_i\rVert\le R$. The best $w$ points along $\sum_is_ix_i$, so

$$
\mathfrak R_N=\frac BN\,\mathbb E\Big\lVert\sum_is_ix_i\Big\rVert\le\frac BN\sqrt{\mathbb E\Big\lVert\sum_is_ix_i\Big\rVert^2}
$$

The signs are independent, so all mixed terms vanish and $\mathbb E\lVert\sum_is_ix_i\rVert^2=\sum_i\lVert x_i\rVert^2\le NR^2$. Therefore

$$
\mathfrak R_N\le\frac{BR}{\sqrt N}
$$
:::

The dimension has disappeared. **This is the theoretical reason for weight decay**: limiting $\lVert w\rVert$ limits the gap, however many weights there are.

And deep networks? The experiment with random labels gives the answer. They fit random signs perfectly, so $\mathfrak R_N\approx1$, and this bound is vacuous, too. Any explanation that only looks at *which functions the network could represent* must fail. We have to ask *which one gradient descent finds*.

### Gradient descent has a taste of its own

**The idea.** With more parameters than examples, infinitely many solutions fit perfectly. Gradient descent doesn't pick one at random. Starting from zero, it goes to the smallest.

:::derive[Implicit regularisation in linear regression]
Minimise $\frac12\lVert Xw-y\rVert^2$ with $N$ examples in the rows of $X$ and $p>N$ weights. The gradient is $X^\top(Xw-y)$: always a combination of the rows of $X$. So if we start at $w=0$, all iterates stay in the row space, $w=X^\top a$ for some $a$. At the end $Xw=y$, so $XX^\top a=y$, and

$$
w_\infty=X^\top(XX^\top)^{-1}y
$$

Any other solution is $w_\infty+u$ with $Xu=0$. Since $w_\infty^\top u=a^\top Xu=0$, its length is $\sqrt{\lVert w_\infty\rVert^2+\lVert u\rVert^2}$. So $w_\infty$ is the **shortest** solution. $\blacksquare$
:::

Nobody asked for a short solution. It is a by-product of the algorithm and its start. For classification with separable data there is a matching result: the weights grow without limit, but their *direction* converges to that of the widest margin, the support vector machine ([Soudry and colleagues, 2017](https://arxiv.org/abs/1710.10345)).

### Double descent, calculated

Now we can compute the strange second descent. The truth is $y=x^\top w^*+\varepsilon$ with $D$ independent standard normal features and noise of variance $\sigma^2$. We only use $p$ of the features. The unused ones act as additional noise, so the total noise is

$$
\sigma_p^2=\sigma^2+\sum_{j\text{ unused}}(w_j^*)^2
$$

Fit with least squares (or, for $p>N$, the shortest solution). The expected squared error on new data is known exactly ([Belkin, Hsu and Xu, 2019](https://arxiv.org/abs/1903.07571)):

$$
\begin{aligned}p<N-1:\;&\sigma_p^2\Big(1+\frac p{N-p-1}\Big)\\p>N+1:\;&\sigma_p^2\Big(1+\frac N{p-N-1}\Big)\\&+\sum_{j\text{ used}}(w_j^*)^2\Big(1-\frac Np\Big)\end{aligned}
$$

:::intuition[Why the peak at p = N?]
With exactly as many weights as examples, there is just one solution. It has to pass through every noisy point, whatever it costs, so the weights become enormous. With more weights there are many solutions, and the shortest is gentle again. The noise is spread over many directions, and each gets only a little.
:::

::viz{name=d9-double}

A little weight decay removes the peak completely. So double descent isn't a law of nature. It shows what happens when nothing holds the weights back at the critical point.

### Regularisers are beliefs

Bayes' rule says $p(w\mid\text{data})\propto p(\text{data}\mid w)\,p(w)$. Take the negative logarithm, and the most probable weights minimise

$$
\underbrace{-\log p(\text{data}\mid w)}_{\text{loss}}\;\underbrace{-\log p(w)}_{\text{regulariser}}
$$

- A normal prior $w_j\sim\mathcal N(0,\tau^2)$ gives $\frac1{2\tau^2}\lVert w\rVert^2$: **L2**. A small $\alpha$ means a wide prior.
- A Laplace prior gives $\alpha\sum\lvert w_j\rvert$: **L1**.

:::derive[Why L1 gives exact zeros]
Along one axis, minimise $\frac12(w-w^*)^2+\alpha\lvert w\rvert$. For $w>0$ the derivative is $w-w^*+\alpha$, zero at $w=w^*-\alpha$, which is only positive if $w^*>\alpha$. The case $w<0$ is the mirror image. If $\lvert w^*\rvert\le\alpha$, neither side has a zero, and the minimum sits in the corner $w=0$:

$$
\tilde w=\text{sign}(w^*)\max(0,\lvert w^*\rvert-\alpha)
$$

L2 *divides* the weight, $\tilde w=\frac{w^*}{1+\alpha}$. L1 *subtracts* from it.
:::

### A bound that sees flat minima

The **PAC-Bayes** theorem replaces a single model by a cloud $Q$ of models, and compares it with a cloud $P$ chosen before seeing the data. With probability $1-\delta$:

$$
\mathbb E_Q[L]\le\mathbb E_Q[\hat L]+\sqrt{\frac{\text{KL}(Q\|P)+\ln\frac{2\sqrt N}\delta}{2N}}
$$

The number of parameters doesn't appear. Suppose the minimum is **flat**. Then we may shake the weights strongly without raising the training error. So $Q$ can be wide, closer to $P$, and the divergence is small. That gives the vague statement "flat minima generalise better" a precise form. [Dziugaite and Roy (2017)](https://arxiv.org/abs/1703.11008) optimised $Q$ and got the first bounds for a real network that were clearly below 1. (Flatness by itself can be misleading: rescaling two ReLU layers changes the curvature, but not the function.)

```python
import numpy as np
rng = np.random.default_rng(0)
N, D, s2 = 30, 120, 0.25
wstar = np.ones(D) / np.sqrt(D)                            # total signal 1
def theory(p):
    noise = s2 + (D - p) / D
    return noise * (1 + p / (N - p - 1)) if p < N - 1 else noise * (1 + N / (p - N - 1)) + p / D * (1 - N / p)
def simulate(p, runs=1500):
    e = []
    for _ in range(runs):
        X = rng.normal(size=(N, D)); y = X @ wstar + np.sqrt(s2) * rng.normal(size=N)
        w = np.zeros(D); w[:p] = np.linalg.pinv(X[:, :p]) @ y
        e.append(np.sum((w - wstar)**2) + s2)
    return np.mean(e)
for p in (10, 20, 50, 120):
    print(p, round(theory(p), 2), round(simulate(p), 2))
    assert np.isclose(theory(p), simulate(p), rtol=0.06)

X, y = rng.normal(size=(5, 12)), rng.normal(size=5)        # gradient descent finds the shortest solution
w = np.zeros(12)
for _ in range(5000): w -= 0.02 * X.T @ (X @ w - y)
assert np.allclose(w, np.linalg.pinv(X) @ y)
```

:::answer[Prove it yourself: what does dropout do to a linear model?]
Use inverted dropout on the inputs: $\tilde x_j=m_jx_j/p$, with $\mathbb E[\tilde x_j]=x_j$ and $\text{Var}(\tilde x_j)=x_j^2\frac{1-p}p$. As with input noise, the mixed terms vanish:

$$
\mathbb E(w^\top\tilde x-y)^2=(w^\top x-y)^2+\frac{1-p}p\sum_jw_j^2x_j^2
$$

So it is an L2 penalty in which each weight is weighted by the size of its feature.
:::

## Common mistakes

:::trap[Easy to get wrong]
- **Calling every bad result overfitting.** If the training error is high too, the model underfits. More regularisation makes it worse.
- **Tuning on the test set.** Then it has become training data. Use separate validation data.
- **Leaving dropout on at test time.** In PyTorch, call `model.eval()`.
- **Mixing up the two meanings of $p$**: the chance to keep, as here, or the chance to drop.
- **Augmenting before splitting the data.** Then copies of one picture can land in both the training and the test set.
- **Decaying the biases.** Usually only the weights are penalised.
:::

## How it compares

| Method | What it changes | Cost |
|---|---|---|
| L2 | the loss | almost none |
| Early stopping | the training time | needs validation data |
| Augmentation | the data | some computing, some knowledge of the task |
| Input noise | the data | almost none |
| Label smoothing | the targets | almost none |
| Ensembles | the number of models | $k$ times the work |
| Dropout | the network, in each step | usually longer training |

**L1 or L2?** L1 adds $\alpha\sum|w_i|$. Its pull towards zero has the same strength however small a weight is, so many weights end at exactly 0. The pull of L2 weakens as the weight shrinks, so weights get small but rarely exactly 0.

## Practice

::::practice[Try these before opening the answers]
1. Training error 1%, validation error 15%. What do you try? And if both are 15%?

:::answer
The first is overfitting: more data, augmentation, dropout, weight decay, early stopping, or a smaller model. The second is underfitting: a larger model, longer or better training, less regularisation. (First check how much error is unavoidable. If humans also make 14%, 15% is excellent.)
:::

2. The eigenvalues of the Hessian are 10, 1 and 0.1. How many effective parameters are left with $\alpha=1$?

:::answer
$10/11+1/2+0.1/1.1=0.909+0.5+0.091=1.5$.
:::

3. Five models, $V=4$ and $C=1$. How large is the squared error of their average? And with infinitely many models?

:::answer
$\frac45+\frac45\times1=1.6$. With infinitely many it approaches $C=1$.
:::

4. In dropout with $p=0.5$, a unit has the output 3 and the weight 2 to the next unit. What does it contribute at test time?

:::answer
$0.5\times3\times2=3$: the average of 6 and 0. With inverted dropout, it contributes 12 or 0 in training and 6 at test time.
:::
::::

## In short

:::summary
- Expected error = bias² + variance + noise.
- The training error is too optimistic, and more so for complex models. Judge with validation data.
- L2 multiplies each direction by $\lambda_i/(\lambda_i+\alpha)$. Flat directions disappear.
- Early stopping does nearly the same, with $\alpha\approx1/(\eta t)$.
- Averaging helps as far as the errors of the models differ.
- Dropout trains many thinned networks with shared weights, and uses one scaled network at test time.
:::
