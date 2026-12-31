---
n: 5
title: Momentum, Nesterov and mini-batches
blurb: Gradient descent crawls on flat ground and reads all the data for every step. Here is how to fix both.
part: Foundations
source: Week 4 notes and Lecture 5
---
## The problem

Gradient descent from chapter 3 works, but it has two weaknesses.

**It crawls on gentle slopes.** The step is $\eta$ times the gradient. Where the surface is nearly flat the gradient is tiny, and so is the step. Starting from $w=-2,\ b=-2$, the first 50 steps in chapter 3 lower the loss only from 0.416 to 0.407.

**It reads all the data for one step.** With a million examples, one update costs a million gradient calculations.

Simply raising $\eta$ doesn't help. It speeds up the flat parts, but on steep parts the step becomes far too long and the loss jumps around.

## The intuition

:::idea
**Momentum:** if you keep being told to go the same way, speed up. **Mini-batches:** a rough answer now is often better than an exact one much later.
:::

:::intuition[A ball rolling down a hill]
Gradient descent is a cautious walker who stops after each step and looks again. Momentum is a heavy ball. On a long gentle slope it picks up speed. In a narrow valley, pushes to the left and right cancel, while pushes along the valley add up. Nesterov's version is a ball that looks where it is about to land, and brakes early if the ground rises there.

**Where the analogy breaks down**
- A real ball's speed depends on friction and mass. Here one number, $\beta$, plays both roles.
- A ball can't stop at once at the bottom. Neither can momentum: it overshoots and comes back.
- A ball feels the slope all the time. The algorithm only feels it at separate points and can jump across a ridge in between.
:::

## Reading a contour map

We'll look at loss surfaces from above. A **contour line** joins points with the same loss.

- Lines **close together**: a steep slope, so large gradients and large steps.
- Lines **far apart**: a gentle slope, so small steps.

The gradient is always at right angles to the contour line. So in a long narrow valley, gradient descent mostly points across the valley and not along it.

## Momentum

Keep a running sum of past gradients, and let older ones fade:

:::formula[Momentum]
$$
\begin{aligned}u_t&=\beta u_{t-1}+\nabla w_t\\w_{t+1}&=w_t-\eta u_t\end{aligned}
$$
:::

| Symbol | Meaning |
|---|---|
| $\nabla w_t$ | the gradient at the current point |
| $u_t$ | the accumulated update, with $u_{-1}=0$ |
| $\beta\in[0,1)$ | how much of the past is kept, usually 0.9. The lecture calls it $\gamma$. |
| $\eta$ | the learning rate |

There is one equation like this for every parameter, including $b$.

:::derive[Momentum is a fading sum of gradients]
Start from $u_0=0$ and expand:

$$
\begin{aligned}u_1&=\nabla w_1\\u_2&=\beta\nabla w_1+\nabla w_2\\u_3&=\beta^2\nabla w_1+\beta\nabla w_2+\nabla w_3\end{aligned}
$$

In general $u_t=\sum_{\tau=1}^t\beta^{t-\tau}\nabla w_\tau$.

If all the gradients equal $g$, this is a geometric series, and

$$
u_t=g\,\frac{1-\beta^t}{1-\beta}\ \longrightarrow\ \frac g{1-\beta}
$$

With $\beta=0.9$, steps in a steady direction become **10 times** longer. If the gradients alternate, $+g,-g,+g,\dots$, the size settles at only $\frac g{1+\beta}\approx0.53g$. Agreement is amplified and disagreement is damped.
:::

:::wrong[two forms, and a slip in the code]
The lecture puts $\eta$ inside the sum: $\text{update}_t=\gamma\,\text{update}_{t-1}+\eta\nabla w_t$ and $w_{t+1}=w_t-\text{update}_t$. For a constant $\eta$ the two are the same. If $\eta$ changes during training they differ. The week 4 notes use one form in the formula and the other in the code. That code also computes `uw, ub` but subtracts `vw, vb`, which don't exist. The lecture's general term repeats $\nabla w_1$ where $\nabla w_2$ is meant.
:::

## Nesterov accelerated gradient

Momentum often overshoots. When it has crossed the valley floor, it still carries speed in the wrong direction.

We already know that the next step will include $\eta\beta u_{t-1}$. So take that part first, and measure the gradient **there**:

:::formula[Nesterov accelerated gradient (NAG)]
$$
\begin{aligned}w_{\text{look}}&=w_t-\eta\beta u_{t-1}\\u_t&=\beta u_{t-1}+\nabla w_{\text{look}}\\w_{t+1}&=w_t-\eta u_t\end{aligned}
$$
:::

If the look-ahead point is already past the valley floor, the gradient there points back, and it brakes one step earlier than momentum would.

:::wrong[the look-ahead point]
The week 4 notes write the look-ahead as $w_t-\beta u_{t-1}$. With the notes' own definition of $u$, the $\eta$ is missing. The formula in the later slides includes it.
:::

::viz{name=5-race}

Try the plateau first. In the default run, momentum races off the plateau, but overshoots and makes a wide turn: after 120 steps it is no better than plain gradient descent. Nesterov turns earlier, and its loss is hundreds of times lower. Then try $\beta=0.98$, and watch the U-turns grow.

The same race in three dimensions:

::viz{name=f5-race}

## Stochastic and mini-batch gradient descent

The true gradient is an average (or a sum) over **all** $N$ examples. **Stochastic gradient descent** (SGD) uses a single example for each update. **Mini-batch gradient descent** uses $B$.

| Method | Examples per update | Updates per epoch |
|---|---|---|
| Batch ("vanilla") | $N$ | $1$ |
| Mini-batch | $B$ | $\lceil N/B\rceil$ |
| Stochastic | $1$ | $N$ |

One **epoch** is one pass over the data. One **step** is one update.

The price is noise. Each example pulls the parameters towards what suits *it*, so a step may raise the total loss. It is like estimating the chance of heads from one toss. More tosses give a better estimate.

:::derive[How much does a bigger batch help?]
Let one example's gradient have mean $\nabla\mathscr L$ and variance $s^2$. The average over $B$ independent examples has the same mean, and variance

$$
\frac1{B^2}\cdot B\,s^2=\frac{s^2}B
$$

So the typical error falls like $1/\sqrt B$. **Four times the data only halves the noise.** That is why moderate batches are popular: the notes suggest 16, 32 or 64. A GPU also handles a batch of 32 in much less than 32 times the time for one.
:::

::viz{name=5-batch}

:::wrong[the SGD code in the notes]
The stochastic version sets `dw, db = 0, 0` once per epoch, but then uses `+=` inside the loop over the points. So each update also contains the gradients of all earlier points. For SGD they must be reset for every point. In the mini-batch version, `dw,db,num_points_seen = 0` is an error in Python, the variable has two spellings, and a batch size of 25 with only two data points never updates at all.
:::

:::wrong["each step is guaranteed to decrease the loss"]
The lecture says this of batch gradient descent. It is only true if the learning rate is small enough. Set $\eta=3$ on the oval valley in the race above: the loss grows without limit.
:::

Momentum and Nesterov also work with mini-batches. In fact, that is the usual way: the running sum averages out part of the noise.

## Choosing and changing the learning rate

**Finding a first value.** Try a few on a log scale, such as 0.0001, 0.001, 0.01, 0.1 and 1. Run a few epochs with each. Then search more finely around the best, for example 0.05, 0.2 and 0.3 around 0.1. These are rules of thumb, not laws.

**Lowering it over time** is called **annealing**:

:::formula[Learning-rate decay]
$$
\begin{aligned}\text{Step:}\quad&\text{halve }\eta\text{ every few epochs}\\\text{Exponential:}\quad&\eta_t=\eta_0\,e^{-kt}\\\text{1/t:}\quad&\eta_t=\frac{\eta_0}{1+kt}\end{aligned}
$$
:::

Another form of step decay looks at the validation error, and halves $\eta$ after an epoch in which it got worse.

:::wrong[exponential decay]
The notes and the lecture write $\eta=\eta_0^{-kt}$. With $\eta_0=0.1$ that equals $10^{kt}$, which *grows*. It should be $\eta_0e^{-kt}$.
:::

::viz{name=5-schedule}

**Momentum can follow a schedule too.** [Sutskever and colleagues (2013)](https://proceedings.mlr.press/v28/sutskever13.html) suggest starting low and rising:

$$
\beta_t=\min\left(1-2^{-1-\log_2(\lfloor t/250\rfloor+1)},\ \beta_{\max}\right)
$$

with $\beta_{\max}$ chosen from $\{0.999,0.995,0.99,0.9,0\}$. It looks complicated, but it simplifies to $1-\frac1{2(\lfloor t/250\rfloor+1)}$: first 0.5, after 250 steps 0.75, after 500 steps 0.83, and so on.

## Line search

Why fix $\eta$ at all? At each step, compute the gradient once, try several learning rates, and keep the one that gives the lowest loss.

This makes quick progress (see the green path in the race). The price is one more loss calculation for each value that you try. On large networks with noisy mini-batches it is rarely used.

## A worked example

:::example[Three steps on an oval valley]
Take $\mathscr L=\frac12(0.04w^2+b^2)$, so $\nabla=(0.04w,\ b)$. Start at $(-5,\ 2)$ with $\eta=1$ and $\beta=0.9$.

**Step 1** is the same for all three, since there is no history. $\nabla=(-0.2,\ 2)$, which leads to $(-4.8,\ 0)$.

**Step 2:**

| | Gradient | $u_2$ | New point |
|---|---|---|---|
| Plain | $(-0.192,\ 0)$ | | $(-4.608,\ 0)$ |
| Momentum | $(-0.192,\ 0)$ | $(-0.372,\ 1.8)$ | $(-4.428,\ -1.8)$ |
| Nesterov | at $(-4.62,\ -1.8)$: $(-0.185,\ -1.8)$ | $(-0.365,\ 0)$ | $(-4.435,\ 0)$ |

Momentum moves faster along $w$, but shoots past $b=0$. Nesterov looks ahead, sees the slope pushing back, and cancels the overshoot completely. It keeps the extra speed along $w$.
:::

```python
import numpy as np

grad = lambda p: np.array([0.04, 1.0]) * p          # L = (0.04 w^2 + b^2) / 2

def run(kind, steps, eta=1.0, beta=0.9):
    p, u = np.array([-5.0, 2.0]), np.zeros(2)
    for _ in range(steps):
        look = p - eta * beta * u if kind == "nesterov" else p
        u = (0 if kind == "plain" else beta) * u + grad(look)
        p = p - eta * u
    return p

for kind in ("plain", "momentum", "nesterov"):
    print(kind, run(kind, 2).round(3))
assert np.allclose(run("plain", 2), [-4.608, 0])
assert np.allclose(run("momentum", 2), [-4.428, -1.8])
assert np.allclose(run("nesterov", 2), [-4.4352, 0])
```

## Common mistakes

:::trap[Easy to get wrong]
1. **Switching on momentum without lowering $\eta$.** With $\beta=0.9$, steady steps become up to 10 times longer.
2. **Not resetting the gradient** between updates. In PyTorch this is a missing `optimizer.zero_grad()`.
3. **Not shuffling.** If the data is sorted by class, each batch pulls towards one class.
4. **Comparing runs by the number of steps.** A batch-1 step is far cheaper than a full-batch step. Compare by examples read or by time.
5. **Mixing sums and averages.** If the loss is a sum over the batch, doubling $B$ also doubles the step.
:::

## How it compares

| | Speed on plateaus | Overshoot | Cost per step |
|---|---|---|---|
| Plain | slow | little | 1 gradient |
| Momentum | fast | most | 1 gradient |
| Nesterov | fast | less | 1 gradient, at another point |
| Line search | fast | little | 1 gradient and several loss values |

:::beyond[batch size and learning rate go together]
When the batch grows by a factor $k$, a common rule is to raise the learning rate by $k$ as well, with a short warm-up at the start. [Goyal and colleagues (2017)](https://arxiv.org/abs/1706.02677) trained ImageNet with batches of 8,192 in this way. It is a rule of thumb that stops working for very large batches.
:::

## Practice

::::practice[Try these before opening the answers]
1. With $\beta=0.99$ and a constant gradient $g$, what does $u_t$ approach?

:::answer
$g/(1-0.99)=100g$.
:::

2. A dataset has 50,000 examples and the batch size is 64. How many updates are there in 10 epochs?

:::answer
$\lceil50000/64\rceil=782$ per epoch (781 full batches and one of 16), so 7,820. If the last, smaller batch is dropped, it is 7,810.
:::

3. $\eta_0=0.1$ and $k=0.01$. What is $\eta$ at $t=100$ with exponential and with $1/t$ decay?

:::answer
Exponential: $0.1e^{-1}=0.0368$. $1/t$: $0.1/2=0.05$.
:::

4. You raise the batch size from 32 to 128. How does the noise in the gradient change?

:::answer
Its standard deviation halves, because $\sqrt{128/32}=2$.
:::
::::

## In short

:::summary
- Plain gradient descent is slow where the slope is gentle.
- Momentum adds a fading sum of past gradients. Steady directions speed up by as much as $\frac1{1-\beta}$.
- Nesterov measures the gradient at the look-ahead point, so it overshoots less.
- Mini-batches trade an exact gradient for many cheap, noisy updates. The noise falls like $1/\sqrt B$.
- Start with a learning rate found on a log scale, then lower it over time.
:::
