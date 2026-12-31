---
n: 6
title: Adaptive learning rates, from AdaGrad to Adam
blurb: One learning rate for every parameter is a poor compromise. Let each parameter have its own.
part: Foundations
source: Week 4 notes, Lecture 5 and the Lecture 5 slides
---
## The problem

Look at the gradient of a sigmoid neuron with several inputs:

$$
\nabla w_j=(f-y)\,f(1-f)\,x_j
$$

If the feature $x_j$ is zero for an example, then $w_j$ gets no gradient at all. Some features are **sparse**: they are zero nearly all the time. Think of a rare word in a text, or one actor among thousands. Yet when such a feature is present, it may be very informative.

With one learning rate for everyone, the weight of a rare feature hardly moves, while the bias and the common features race ahead. We want rare features to take **larger** steps when they do get a turn.

The surface has the same problem in another form. If one direction is steep and another is gentle, no single $\eta$ suits both.

## The intuition

:::idea
Give each parameter its own learning rate, based on the gradients it has seen so far. Large or frequent gradients: smaller steps. Small or rare ones: larger steps.
:::

:::intuition[A teacher sharing out attention]
A teacher answers questions in class. Some pupils ask all the time, others hardly ever. If the teacher spends equal time on every question, the quiet ones learn little. So the teacher shortens the answers for those who ask often, and takes more time when a quiet pupil finally speaks.

AdaGrad counts **all** the questions since the start of the year. RMSProp only remembers the last few weeks.

**Where the analogy breaks down**
- The methods count the *size* of the gradients, not only how often they come. One huge gradient has the same effect as many small ones.
- A quiet pupil may have nothing to ask because everything is clear. In the same way, a small gradient may mean that a parameter is already right. The method can't tell the difference.
:::

## AdaGrad

Add up the squared gradients of each parameter, and divide by the square root of that sum. ([Duchi and colleagues, 2011](https://jmlr.org/papers/v12/duchi11a.html))

:::formula[AdaGrad]
$$
\begin{aligned}v_t&=v_{t-1}+(\nabla w_t)^2\\w_{t+1}&=w_t-\frac{\eta}{\sqrt{v_t}+\epsilon}\nabla w_t\end{aligned}
$$
:::

| Symbol | Meaning |
|---|---|
| $v_t$ | the history of squared gradients for this parameter, with $v_0=0$ |
| $\epsilon$ | a tiny number such as $10^{-8}$, which prevents division by zero |
| $\frac{\eta}{\sqrt{v_t}+\epsilon}$ | the **effective learning rate** of this parameter |

The notes put $\epsilon$ inside the root, $\sqrt{v_t+\epsilon}$. Both forms are in use, and the difference rarely matters.

::viz{name=6-sparse}

In this experiment 83 of the 100 values of $x$ are zero. Gradient descent first moves up along $b$, and only then across. AdaGrad gives $w$ about three times the rate of $b$, and moves along both at once.

Now look at the end of the run. **AdaGrad is the slowest.** Its $v_t$ can only grow, so its rates only shrink, even after the gradients have become small.

:::derive[Why the square root?]
The slides leave this as a question. Suppose every gradient equals $g$. With the root, after $t$ steps

$$
\text{step}=\frac{\eta\,g}{\sqrt{t\,g^2}}=\frac{\eta}{\sqrt t}
$$

for $g>0$. The size of $g$ has cancelled. Parameters with large and small gradients make equal progress. Without the root we would get $\frac{\eta g}{tg^2}=\frac{\eta}{tg}$. The step would shrink much faster with $t$, and a parameter with *larger* gradients would take *smaller* steps.
:::

## RMSProp

Forget old gradients. Replace the sum by an exponentially fading average:

:::formula[RMSProp]
$$
\begin{aligned}v_t&=\beta v_{t-1}+(1-\beta)(\nabla w_t)^2\\w_{t+1}&=w_t-\frac{\eta}{\sqrt{v_t}+\epsilon}\nabla w_t\end{aligned}
$$
:::

Expanded, $v_t=(1-\beta)\sum_{\tau\le t}\beta^{t-\tau}(\nabla w_\tau)^2$. With $\beta=0.9$, the latest gradient counts for 0.1, the one before for 0.09, then 0.081, and so on. The effective rate can now fall **or rise**. The method was proposed by Geoffrey Hinton in [a lecture](https://www.cs.toronto.edu/~tijmen/csc321/slides/lecture_slides_lec6.pdf), not in a paper.

**The new trouble.** Near a minimum the gradients are small, so $v_t$ is small, so the effective rate becomes *large*. RMSProp can then jump back and forth around the minimum. In the race below it reaches a tiny loss first, and later jumps away. A smaller $\eta$, or one that decreases, cures it.

It is also sensitive to $\eta$. The slides compare 0.6 and 0.1. On a steep part, with $\sqrt{v_t}=1.25$, the rates are 0.48 and 0.08, and the smaller is better. On a flat part, with $\sqrt{v_t}=0.1$, they are 6 and 1, and the larger is better. So we would like the numerator to adapt as well.

## AdaDelta

Replace $\eta$ by a running average of the **steps** themselves. ([Zeiler, 2012](https://arxiv.org/abs/1212.5701))

:::formula[AdaDelta]
$$
\begin{aligned}v_t&=\beta v_{t-1}+(1-\beta)(\nabla w_t)^2\\\Delta w_t&=-\frac{\sqrt{u_{t-1}+\epsilon}}{\sqrt{v_t+\epsilon}}\,\nabla w_t\\w_{t+1}&=w_t+\Delta w_t\\u_t&=\beta u_{t-1}+(1-\beta)(\Delta w_t)^2\end{aligned}
$$
:::

There is no learning rate to choose. If recent steps were large, the numerator is large, and the next ones may be large too. $u_t$ is one step behind, because $\Delta w_t$ isn't known until we have computed it.

The first steps have a size of about $\sqrt\epsilon$ divided by $\sqrt{1-\beta}$, so $\epsilon$ matters here. With $\epsilon=10^{-6}$, as in the race below, the start is very slow. The slides use $10^{-4}$, and theirs is faster.

## Adam

Combine two ideas: a running average of the **gradients** (as in momentum), and one of their **squares** (as in RMSProp). Then correct both. ([Kingma and Ba, 2014](https://arxiv.org/abs/1412.6980))

:::formula[Adam]
$$
\begin{aligned}m_t&=\beta_1m_{t-1}+(1-\beta_1)\nabla w_t\\v_t&=\beta_2v_{t-1}+(1-\beta_2)(\nabla w_t)^2\\\hat m_t&=\frac{m_t}{1-\beta_1^t}\qquad\hat v_t=\frac{v_t}{1-\beta_2^t}\\w_{t+1}&=w_t-\frac{\eta}{\sqrt{\hat v_t}+\epsilon}\,\hat m_t\end{aligned}
$$
:::

The usual values are $\beta_1=0.9$, $\beta_2=0.999$ and $\epsilon=10^{-8}$. The name stands for *adaptive moments*: $m$ estimates the first moment (mean) and $v$ the second.

::viz{name=6-race}

And as a race on one surface:

::viz{name=f6-race}

### Why the correction is needed

Both averages start at 0, so at first they are too small.

:::derive[Bias correction]
Write $g_i$ for the gradient at step $i$. Expanding the recursion from $m_0=0$:

$$
m_t=(1-\beta)\sum_{i=1}^t\beta^{t-i}g_i
$$

Take the expected value, and assume that all $g_i$ come from the same distribution, so $\mathbb E[g_i]=\mathbb E[g]$:

$$
\begin{aligned}\mathbb E[m_t]&=\mathbb E[g]\,(1-\beta)\sum_{i=1}^t\beta^{t-i}\\&=\mathbb E[g]\,(1-\beta)\,\frac{1-\beta^t}{1-\beta}\\&=\mathbb E[g]\,(1-\beta^t)\end{aligned}
$$

So $m_t$ is too small by exactly the factor $1-\beta^t$. Dividing by it gives $\mathbb E[\hat m_t]=\mathbb E[g]$. The same holds for $v_t$ and $g^2$. $\blacksquare$

The assumption isn't quite true, because gradients change during training. But the correction matters mostly in the first steps.
:::

:::slow[the very first step of Adam]
Let the first gradient be $g=2$, with $\beta_1=0.9$ and $\beta_2=0.999$.

1. $m_1=0.1\times2=0.2$. The true mean is 2, so this is ten times too small.
2. $v_1=0.001\times4=0.004$. The true mean square is 4, so this is a thousand times too small.
3. **Without correction** the step is $\frac{0.2}{\sqrt{0.004}}\eta=3.16\,\eta$: more than three times too long. The two errors don't cancel, because of the square root.
4. **With correction** $\hat m_1=\frac{0.2}{0.1}=2$ and $\hat v_1=\frac{0.004}{0.001}=4$. The step is $\frac2{\sqrt4}\eta=\eta$.

Try $g=2000$. The step is again exactly $\eta$. In its first step Adam only looks at the *sign* of the gradient.
:::

::viz{name=6-bias}

**What if we leave it out?** $v$ is corrected much more than $m$, because $1-\beta_2=0.001$ while $1-\beta_1=0.1$. Without correction, the first step is $\frac{0.1\,g}{\sqrt{0.001}\,|g|}\approx3.16$ times $\eta$. With correction it is exactly $\eta$ in size.

:::wrong[numbers on the bias-correction slide]
For gradients $0.1$ and then $0$, the slide gives $\hat v_1=0.0052$ and a rate of 13.8. It should be $\hat v_1=\frac{9.99\times10^{-6}}{1-0.999^2}=0.0050$, with a rate of $1/\sqrt{0.0050}=14.1$. The point stands: without correction the rate is 316, over 20 times larger.
:::

## AdaMax and NAdam

**AdaMax**, from the same paper as Adam, replaces the average of squares by a fading **maximum**:

:::formula[AdaMax]
$$
\begin{aligned}v_t&=\max(\beta_2v_{t-1},\ |\nabla w_t|)\\w_{t+1}&=w_t-\frac{\eta}{v_t+\epsilon}\hat m_t\end{aligned}
$$
:::

Where does that come from? The norm $L^p=(|x_1|^p+|x_2|^p+\dots)^{1/p}$ approaches $\max|x_i|$ as $p\to\infty$. Adam uses $p=2$, AdaMax $p=\infty$. A maximum isn't pulled towards 0 by its starting value, so $v_t$ needs no correction ($m_t$ still does).

The same swap can be made in RMSProp. The slides call this version **MaxProp**: $v_t=\max(\beta v_{t-1},|\nabla w_t|)$, and then $w_{t+1}=w_t-\frac{\eta}{v_t+\epsilon}\nabla w_t$. AdaMax is MaxProp with momentum.

It behaves more calmly when a sparse feature gives zero gradients for a while. After a gradient of 1 followed by a 0, Adam's rate rises from 1 to 1.41, but AdaMax's only to 1.001.

**NAdam** adds Nesterov's look-ahead to Adam. ([Dozat, 2016](https://cs229.stanford.edu/proj2015/054_report.pdf)) Computing a gradient at a separate look-ahead point is awkward. The trick is to keep the parameters *at* the look-ahead point, by using the updated momentum straight away:

:::formula[NAdam]
$$
\begin{aligned}n_t&=\beta_1\hat m_t+\frac{(1-\beta_1)\nabla w_t}{1-\beta_1^t}\\w_{t+1}&=w_t-\frac{\eta}{\sqrt{\hat v_t}+\epsilon}\,n_t\end{aligned}
$$
:::

Compared with Adam, the current gradient counts a little more. (The original also changes $\beta_1$ over time, and so does PyTorch. This is the simpler form from the slides.)

## Which one should I use?

The lecture calls this the million-dollar question. Its answer still holds up as a starting point:

- **Adam** is a sensible default. For sequence models, try $\eta$ of 0.001 or 0.0001.
- **SGD with momentum** and a decreasing learning rate also works well, and in several studies generalised better. It needs more tuning.
- Adam can fail to converge on specially built problems. [Reddi and colleagues](https://arxiv.org/abs/1904.09237) show one, and propose **AMSGrad**, which uses the largest $\hat v$ so far, so that the effective rate can't rise.

## More schedules

Adaptive methods still have a global $\eta$, and changing it over time still helps. The slides group the schemes by what they react to: the epoch (step, exponential, cyclical, cosine), the validation error (line search), or the gradients (AdaGrad to Adam).

**Cyclical.** ([Smith, 2015](https://arxiv.org/abs/1506.01186)) Let $\eta$ rise and fall between two bounds. The argument is about **saddle points**: places that are a minimum in one direction and a maximum in another. The gradient there is almost zero. If $\eta$ has already decayed, you stay stuck. With $\mu$ as the step size (half a cycle):

:::formula[Triangular and cosine schedules]
$$
\begin{aligned}&\textbf{Triangular}\\&x=\left|\frac t\mu-2\left\lfloor1+\frac t{2\mu}\right\rfloor+1\right|\\&\eta_t=\eta_{\min}+(\eta_{\max}-\eta_{\min})\max(0,1-x)\\[6pt]&\textbf{Cosine}\\&\varphi=\pi\,\frac{t\bmod(T+1)}{T}\\&\eta_t=\eta_{\min}+\tfrac12(\eta_{\max}-\eta_{\min})(1+\cos\varphi)\end{aligned}
$$
:::

**Cosine annealing with warm restarts** ([Loshchilov and Hutter, 2016](https://arxiv.org/abs/1608.03983)) falls smoothly and then jumps back up after $T$ steps. The parameters keep their values, which is why the restart is called warm.

**Warm-up** does the opposite at the beginning: it starts with a small $\eta$ and raises it. Transformers are usually trained this way (chapter 18). The slides call this "warm-start"; "warm-up" is the usual name.

::viz{name=6-cycle}

## A worked example

:::example[Two steps, four methods]
One parameter receives the gradients $g_1=2$ and $g_2=1$. Take $\eta=0.1$, and ignore $\epsilon$.

| | Step 1 | Step 2 |
|---|---|---|
| **Plain** | $0.1\times2=0.200$ | $0.1\times1=0.100$ |
| **AdaGrad** | $v=4$: $\frac{0.1\times2}{2}=0.100$ | $v=5$: $\frac{0.1\times1}{2.236}=0.045$ |
| **RMSProp**, $\beta=0.9$ | $v=0.4$: $\frac{0.1\times2}{0.632}=0.316$ | $v=0.46$: $\frac{0.1\times1}{0.678}=0.147$ |
| **Adam** | $\hat m=2,\ \hat v=4$: $0.100$ | $\hat m=1.474,\ \hat v=2.499$: $0.093$ |

Adam's second step in detail:
- $m_2=0.9\times0.2+0.1\times1=0.28$, so $\hat m_2=0.28/0.19=1.474$.
- $v_2=0.999\times0.004+0.001\times1=0.004996$, so $\hat v_2=0.004996/0.001999=2.499$.
- Step: $0.1\times1.474/1.581=0.093$.

RMSProp's first step is over 3 times $\eta$, because it has no bias correction.
:::

```python
import numpy as np

def adam(grads, eta=0.1, b1=0.9, b2=0.999, eps=1e-8):
    m = v = 0.0
    steps = []
    for t, g in enumerate(grads, start=1):          # t starts at 1, or we divide by zero
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        steps.append(eta * (m / (1 - b1**t)) / (np.sqrt(v / (1 - b2**t)) + eps))
    return np.array(steps)

print(adam([2, 1]).round(3))                        # [0.1   0.093]
print(adam([2000, 1000]).round(3))                  # the same: the scale cancels
assert np.allclose(adam([2, 1]), [0.1, 0.0932], atol=1e-4)
assert np.allclose(adam([2, 1]), adam([2000, 1000]))
```

## Going deeper

:::beyond[graduate level]
This part goes further than the notes and the lectures. It uses more maths, and you can skip it on a first reading. Each result is proved here, or its source is linked. The code at the end checks the main results with numbers.
:::

Why divide by a square root of squares? Is there a proof that it helps? And can Adam fail? Each question has a clean answer.

### A guarantee for AdaGrad

**The idea.** Imagine that an opponent sends you a new loss function every day. You choose $w_t$ first, then see the loss. Nobody can win against such an opponent. But you can promise not to do much worse than the best *fixed* $w^*$, chosen with hindsight. The difference is called **regret**:

$$
R_T=\sum_{t=1}^T\big[\ell_t(w_t)-\ell_t(w^*)\big]
$$

If $R_T/T\to0$, you learn. Mini-batch training is the harmless case, in which the losses come from random batches and not from an enemy.

:::derive[The regret of AdaGrad, for one parameter]
Let the losses be convex and all points lie in an interval of length $D$. Convexity gives $\ell_t(w_t)-\ell_t(w^*)\le g_t(w_t-w^*)$. So it's enough to bound the right side.

**One step.** With $\Delta_t=w_t-w^*$ and the step $\eta_tg_t$,

$$
\Delta_{t+1}^2\le\Delta_t^2-2\eta_tg_t\Delta_t+\eta_t^2g_t^2
$$

(Pushing $w$ back into the interval only brings it closer to $w^*$.) Solve for the middle term:

$$
g_t\Delta_t\le\frac{\Delta_t^2-\Delta_{t+1}^2}{2\eta_t}+\frac{\eta_t}2g_t^2
$$

**Add up all steps**, with $\eta_t=\eta/\sqrt{v_t}$ and $v_t=\sum_{\tau\le t}g_\tau^2$.

*First part.* $1/\eta_t$ only grows and $\Delta_t^2\le D^2$, so the sum is at most $\frac{D^2}{2\eta}\sqrt{v_T}$.

*Second part.* It is $\frac\eta2\sum_t\frac{g_t^2}{\sqrt{v_t}}$. Compare with an integral: $\frac{v_t-v_{t-1}}{\sqrt{v_t}}\le2(\sqrt{v_t}-\sqrt{v_{t-1}})$. So it is at most $\eta\sqrt{v_T}$.

Together, for the best $\eta=D/\sqrt2$:

$$
R_T\le\sqrt2\,D\,\sqrt{\sum_{t=1}^Tg_t^2}
$$

With several parameters, these bounds add up, one for each.
:::

Now compare with a single learning rate. If every gradient has a length of up to $G$, gradient descent gets a regret of order $DG\sqrt T$. AdaGrad gets $\sum_j\sqrt{\sum_tg_{t,j}^2}$. A feature that appears in only 1% of the examples contributes a tenth of a dense one. **On sparse data that sum can be far smaller.** So the square root wasn't a trick. It is what makes the two halves of the proof balance.

### What Adam really does: a sign with a doubt

Ignore the averages for a moment. If a parameter's gradients have mean $\mu$ and standard deviation $s$, then $\hat m\approx\mu$ and $\hat v\approx\mu^2+s^2$. The step is

$$
\eta\,\frac{\mu}{\sqrt{\mu^2+s^2}}=\eta\,\frac{\text{sign}(\mu)}{\sqrt{1+(s/\mu)^2}}
$$

- **Clear signal**, $s\ll\lvert\mu\rvert$: the step is $\pm\eta$. Only the sign counts.
- **Mostly noise**, $s\gg\lvert\mu\rvert$: the step is $\eta\mu/s$, close to 0.

So the learning rate of Adam has a direct meaning: roughly the largest distance that a parameter moves per step. That explains why the same value, about $10^{-3}$, works in so many networks, and why multiplying the loss by 1,000 changes nothing.

### The natural gradient, and what Adam isn't

**The idea.** "Steepest" depends on how you measure distance. A step of 0.01 may be nothing for one weight and a disaster for another. It is more sensible to measure how much the *output distribution* changes.

:::derive[Steepest descent when distance is measured by the predictions]
For a small step $d$, the Kullback–Leibler divergence between the old and the new model is

$$
\begin{aligned}&\text{KL}(p_\theta\,\|\,p_{\theta+d})\approx\tfrac12d^\top Fd,\\& F=\mathbb E\big[\nabla\log p\,\nabla\log p^\top\big]\end{aligned}
$$

$F$ is the **Fisher information**. The term with the first derivative is missing, because $\mathbb E[\nabla\log p]=\nabla\sum p=0$. Now minimise $\nabla\mathscr L^\top d$ under the condition $\frac12d^\top Fd=\epsilon$. With a Lagrange multiplier $\lambda$: $\nabla\mathscr L+\lambda Fd=0$. So

$$
d\propto-F^{-1}\nabla\mathscr L
$$
:::

This is the **natural gradient** ([Amari, 1998](https://doi.org/10.1162/089976698300017746)). It doesn't care how you name or scale the parameters. But $F$ has one row per parameter, so it can only be approximated.

Adam's $v$ looks like the diagonal of $F$: an average of squared gradients. Two things are different. Adam uses gradients at the *true* labels, where $F$ uses labels drawn from the model. And Adam divides by the **square root**. So it is not a natural gradient ([Kunstner and colleagues, 2019](https://arxiv.org/abs/1905.12558), discuss the confusion).

### How Adam can fail

[Reddi and colleagues (2018)](https://arxiv.org/abs/1904.09237) found an example with a single parameter $w\in[-1,1]$. The losses repeat with period 3:

$$
\ell_t(w)=\begin{cases}Cw&t=1,4,7,\dots\\-w&\text{otherwise}\end{cases}
$$

With $C>2$, three steps together have the gradient $C-2>0$. So the best point is $w=-1$.

:::derive[Why Adam runs the wrong way]
Take $\beta_1=0$ and a short memory $\beta_2$. When the large gradient $C$ arrives, it immediately enters $v$, so its own step is divided by a large number: it is about $\frac{\eta}{\sqrt{1-\beta_2}}$, however large $C$ is. The next two gradients are $-1$. By then $v$ has partly forgotten $C$, so they are divided by *less*. Two small, nearly unpunished steps to the right outweigh the one step to the left. The rare but important gradient is silenced by its own size.
:::

::viz{name=d6-amsgrad}

**AMSGrad** divides by the largest $\hat v$ so far. Then the two small gradients are divided by the same large number as $C$, and the sum has the right sign again. In practice, with $\beta_2=0.999$, the failure is rare, because the memory of 1,000 steps is longer than most rhythms in the data.

### Curvature and learning rate find each other

Chapter 3 said: stable only if $\eta<2/M$. In real networks the curvature isn't fixed. [Cohen and colleagues (2021)](https://arxiv.org/abs/2103.00065) measured it during training with plain gradient descent on the whole dataset. The largest eigenvalue of the Hessian **rises** until it reaches about $2/\eta$, and then hovers there. The loss no longer falls at every step, but it still falls in the long run. They call this the **edge of stability**. So the learning rate doesn't only decide how fast you go. It also decides in which kind of valley you end up: a larger $\eta$ can't stay in a sharp one. For adaptive methods, a similar limit has been observed for the curvature after division by $\sqrt{\hat v}$.

```python
import numpy as np
C, eta = 4.0, 0.5
b2 = 1 / (1 + C**2)
def run(ams, T=3000):
    w, v, top = 0.0, 0.0, 0.0
    for t in range(1, T + 1):
        g = C if t % 3 == 1 else -1.0
        v = b2 * v + (1 - b2) * g * g
        top = max(top, v) if ams else v
        w = np.clip(w - eta / np.sqrt(t) * g / np.sqrt(top), -1, 1)
    return w
print(run(False).round(2), run(True).round(2))             # Adam near +1, AMSGrad near -1
assert run(False) > 0.8 and run(True) < -0.8

rng = np.random.default_rng(0)                             # the regret bound of AdaGrad
w, v, D, loss, cs = 0.0, 0.0, 2.0, 0.0, rng.uniform(-1, 1, 2000)
for c in cs:                                               # loss |w - c| on [-1, 1]
    loss += abs(w - c); g = np.sign(w - c); v += g * g
    w = np.clip(w - D / np.sqrt(2) * g / np.sqrt(v), -1, 1)
best = min(np.abs(x - cs).sum() for x in np.linspace(-1, 1, 201))
assert loss - best <= np.sqrt(2) * D * np.sqrt(v)
```

:::answer[Prove it yourself: why isn't L2 in the gradient the same as weight decay for Adam?]
Add $\lambda w$ to the gradient, and Adam moves the weight by about $\eta\frac{g+\lambda w}{\sqrt{\hat v}}$. So the decay is $\frac{\eta\lambda}{\sqrt{\hat v}}w$: weights with large gradients are hardly decayed. For plain SGD nothing divides the term, and it is $\eta\lambda w$ for all weights, the same as decaying them directly. The two ideas agree only when every parameter has the same learning rate.
:::

## Common mistakes

:::trap[Easy to get wrong]
1. **Starting $t$ at 0.** Then $1-\beta^0=0$, and you divide by zero.
2. **Reusing the learning rate of SGD.** Adam's step is about $\eta$ in size whatever the gradient. A good value for SGD, such as 0.1, is usually far too large for Adam.
3. **Thinking that "adaptive" means no tuning.** $\eta$ still matters most.
4. **Saying that Adam ignores the gradient's size.** Only the overall *scale* cancels. A gradient that shrinks compared with its own history gives smaller steps.
5. **Changing $\epsilon$ without thought.** Where gradients are tiny, it decides the size of the step.
:::

## How it compares

| Method | Adds | Fixes | Weak point |
|---|---|---|---|
| AdaGrad | sum of squares | sparse features | the rate only falls |
| RMSProp | fading average of squares | AdaGrad's decay | can oscillate near the minimum |
| AdaDelta | average of past steps | choosing $\eta$ | slow start |
| Adam | average of gradients, with correction | noise, early steps | may generalise worse than SGD |
| AdaMax | maximum instead of average | sudden rises of the rate | slower to speed up again |
| NAdam | look-ahead | overshoot | little gain on some problems |

:::beyond[AdamW]
Weight decay (chapter 9) pulls weights towards zero. If you add it to the gradient, as an L2 penalty does, Adam divides it by $\sqrt{\hat v}$, and weights with large gradients are hardly decayed. **[AdamW](https://arxiv.org/abs/1711.05101)** applies the decay directly to the weights instead: $w\leftarrow w-\eta\lambda w$ in addition to Adam's step. The slides list AdamW without explaining it.
:::

:::beyond[gradient clipping]
Sometimes a single gradient is enormous. **Clipping** limits its length: if $\lVert g\rVert>c$, replace $g$ by $c\,\frac g{\lVert g\rVert}$. The direction stays the same. [Pascanu and colleagues (2012)](https://arxiv.org/abs/1211.5063) proposed it for recurrent networks (chapter 15).
:::

## Practice

::::practice[Try these before opening the answers]
1. After 100 steps with a constant gradient of 5, how large is an AdaGrad step with $\eta=0.1$?

:::answer
$v=100\times25=2500$, $\sqrt v=50$. The step is $0.1\times5/50=0.01$, which is $\eta/\sqrt{100}$.
:::

2. With $\beta_1=0.9$, how large is the correction factor for $m$ at $t=1$, $10$ and $50$?

:::answer
$1/(1-0.9^t)$: 10, then $1/0.651=1.54$, then $1/0.995=1.005$.
:::

3. Triangular schedule with $\eta_{\min}=0.01$, $\eta_{\max}=0.5$ and $\mu=20$. What is $\eta$ at $t=20$, $30$ and $40$?

:::answer
At 20 it is at the top, 0.5. At 30 it is halfway down: $0.01+0.49\times0.5=0.255$. At 40 it is back at 0.01.
:::

4. Why does AdaGrad suit sparse features at first, and what goes wrong in a long run?

:::answer
A rarely active feature gathers little in $v$, so it keeps a large rate. But $v$ never decreases, so for frequently updated parameters the rate shrinks towards zero, and learning can stop before reaching the minimum.
:::
::::

## In short

:::summary
- One learning rate for all parameters is a poor compromise when features are sparse or curvatures differ.
- AdaGrad divides by the root of the sum of squared gradients. The rate only falls.
- RMSProp uses a fading average instead, so the rate can recover.
- Adam adds momentum and corrects both averages for starting at zero.
- Adam is a good default, SGD with momentum a strong rival. The learning rate and its schedule still matter most.
:::
