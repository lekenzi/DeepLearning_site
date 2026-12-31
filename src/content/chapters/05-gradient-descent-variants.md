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

:::slow[watch the speed build up]
Let every gradient be 1 and $\beta=0.9$. Each step keeps 90% of the old speed and adds 1.

| Step | 1 | 2 | 3 | 10 | 22 | 44 |
|---|---|---|---|---|---|---|
| Speed $u_t$ | 1 | 1.9 | 2.71 | 6.51 | 9.02 | 9.90 |

The limit is where gain and loss balance: $u=0.9u+1$, so $u=10$. That is the terminal velocity of a falling stone.

**How long is the memory?** A gradient that is $j$ steps old counts with $0.9^j$. It has lost half of its say after $\frac{\ln0.5}{\ln0.9}\approx6.6$ steps. For $\beta=0.99$ it takes 69 steps. So a larger $\beta$ is faster *and* slower to react: after the slope turns round, the old speed carries on for a while. That is the overshooting you see in the animations.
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

## Going deeper

:::beyond[graduate level]
This part goes further than the notes and the lectures. It uses more maths, and you can skip it on a first reading. Each result is proved here, or its source is linked. The code at the end checks the main results with numbers.
:::

"Momentum is faster" can be made exact. On a quadratic bowl we can solve everything by hand, and what we learn there explains most of what happens in real networks.

### Plain gradient descent on a bowl

**The idea.** Turn the coordinate system to the axes of the bowl. Then every axis is a separate problem with one number. The steepest axis limits the learning rate, and the flattest axis decides how long you wait.

Let the curvatures along the axes be $\lambda_1,\dots,\lambda_n$, between $m$ and $M$. Along one axis, with $z$ the distance to the minimum, a step is $z\leftarrow z-\eta\lambda z$, so

$$
z_t=(1-\eta\lambda)^t\,z_0
$$

:::derive[The best single learning rate]
We want the worst factor $\max_\lambda\lvert1-\eta\lambda\rvert$ to be small. The worst cases are the ends, $\lvert1-\eta m\rvert$ and $\lvert1-\eta M\rvert$. Raising $\eta$ improves the first and worsens the second. The best choice makes them equal, $1-\eta m=\eta M-1$, so

$$
\eta=\frac2{m+M},\qquad\text{factor}=\frac{M-m}{M+m}=\frac{\kappa-1}{\kappa+1}
$$

with the condition number $\kappa=M/m$.
:::

For $\kappa=100$ the error shrinks by only 2% per step.

### Why momentum is faster: a square root

Put both momentum equations into one. Since $w_{t+1}-w_t=-\eta u_t$ and $u_t=\beta u_{t-1}+\lambda z_t$ along one axis:

$$
z_{t+1}=(1+\beta-\eta\lambda)\,z_t-\beta\,z_{t-1}
$$

This is the equation of a **damped oscillator** in discrete time.

:::derive[Solve it, and choose the best β]
Try $z_t=r^t$. Then $r$ must satisfy

$$
r^2-(1+\beta-\eta\lambda)\,r+\beta=0
$$

The product of the two roots is $\beta$. If they are complex, they are conjugates, so both have the size $\sqrt\beta$. They are complex when $(1+\beta-\eta\lambda)^2<4\beta$, that is, when

$$
(1-\sqrt\beta)^2<\eta\lambda<(1+\sqrt\beta)^2
$$

**In this whole range, every axis shrinks at the same rate $\sqrt\beta$, steep or flat.** So choose $\eta$ and $\beta$ such that the range just covers all curvatures: $\eta m=(1-\sqrt\beta)^2$ and $\eta M=(1+\sqrt\beta)^2$. Divide the two equations and take the root:

$$
\sqrt\beta=\frac{\sqrt\kappa-1}{\sqrt\kappa+1},\qquad\eta=\frac4{(\sqrt M+\sqrt m)^2}
$$
:::

:::formula[Rate per step on a quadratic]
$$
\begin{aligned}\text{gradient descent:}\quad&\frac{\kappa-1}{\kappa+1}\\\text{momentum:}\quad&\frac{\sqrt\kappa-1}{\sqrt\kappa+1}\end{aligned}
$$
:::

For $\kappa=100$: a factor of 0.980 against 0.818. To reduce the error a million times takes about 690 steps against 69. (At the two ends of the range both roots coincide, which adds a factor proportional to $t$. It doesn't change the picture.)

Too little momentum, and the flat axes crawl (real roots, *overdamped*). Too much, and all axes swing for a long time ($\sqrt\beta$ close to 1, *underdamped*). The best value lies exactly in between, like the shock absorbers of a car.

::viz{name=d5-damping}

### Could anything be faster still?

:::derive[A limit for every method that only uses gradients]
Start at $z_0$ and only add up gradients. After $t$ steps, the error along each axis is $z_t=p(\lambda)z_0$, where $p$ is a polynomial of degree $t$ with $p(0)=1$. (Each gradient multiplies by $\lambda$ once more.) A good method is a polynomial that is small on the whole interval $[m,M]$, although it must be 1 at zero.

The best such polynomials are known: the Chebyshev polynomials. Their largest value on the interval is

$$
\frac2{q^t+q^{-t}},\qquad q=\frac{\sqrt\kappa+1}{\sqrt\kappa-1}
$$

For large $t$ that is $2q^{-t}$: exactly the rate of momentum.
:::

So on quadratics momentum is optimal, up to constants. For general convex functions the heavy ball has no such guarantee, but **Nesterov's method** does: it reaches an error of order $1/t^2$, where gradient descent needs $1/t$. In the limit of small steps it follows the equation $\ddot w+\frac3t\dot w+\nabla\mathscr L(w)=0$: a ball in a fluid that gets thinner with time ([Su, Boyd and Candès, 2015](https://arxiv.org/abs/1503.01243)).

### What does the noise of mini-batches do?

**The idea.** Near the minimum the true gradient vanishes, but the noise doesn't. So SGD never comes to rest. It jitters in a cloud, whose size is set by $\eta/B$.

:::derive[The size of the cloud]
Along one axis, the mini-batch gradient is $\lambda z+\xi$, where the noise $\xi$ has mean 0 and variance $s^2/B$. One step gives $z'=(1-\eta\lambda)z-\eta\xi$. The noise is independent of $z$, so the variances add up. In the steady state $V=\text{Var}(z)$ doesn't change:

$$
V=(1-\eta\lambda)^2V+\eta^2\frac{s^2}B
$$

Solve for $V$:

$$
V=\frac{\eta\,s^2}{B\lambda(2-\eta\lambda)}\approx\frac\eta B\cdot\frac{s^2}{2\lambda}
$$
:::

Three things follow.
- **Batch size and learning rate go together.** The cloud depends on $\eta/B$. Double both, and it stays the same. That is the theory behind the linear scaling rule. It fails when $\eta\lambda$ is no longer small.
- **Why we lower $\eta$ at the end.** The cloud shrinks with it. For exact convergence the classic conditions are $\sum_t\eta_t=\infty$ (we can get anywhere) and $\sum_t\eta_t^2<\infty$ (the noise dies out), from [Robbins and Monro (1951)](https://doi.org/10.1214/aoms/1177729586).
- **When does a bigger batch stop helping?** When the noise is smaller than the gradient itself. The batch size where both are equal can be measured, and it grows during training ([McCandlish and colleagues, 2018](https://arxiv.org/abs/1812.06162)).

Momentum doesn't remove this noise for free. With $\beta=0.9$ each gradient is used ten times in total, so the effective learning rate is $\eta/(1-\beta)$, and the cloud grows accordingly.

```python
import numpy as np
m, M = 0.01, 1.0; k = M / m
b = ((np.sqrt(k) - 1) / (np.sqrt(k) + 1)) ** 2
eta = 4 / (np.sqrt(M) + np.sqrt(m)) ** 2
for lam in np.linspace(m, M, 50):                          # every curvature has the same rate
    r = np.roots([1, -(1 + b - eta * lam), b])
    assert np.isclose(np.abs(r).max(), np.sqrt(b), atol=1e-6)
print(round((k - 1) / (k + 1), 3), round(np.sqrt(b), 3))   # 0.98 0.818

rng = np.random.default_rng(0)                             # the cloud of SGD
eta, lam, s, B = 0.2, 1.0, 1.0, 4
z = np.zeros(20000)
for _ in range(200):
    z = z - eta * (lam * z + rng.normal(0, s / np.sqrt(B), z.shape))
assert np.isclose(z.var(), eta * s**2 / (B * lam * (2 - eta * lam)), rtol=0.05)
```

:::answer[Prove it yourself: for which η is momentum stable?]
Both roots must have a size below 1. For a quadratic $r^2-pr+q$ that holds exactly if $\lvert q\rvert<1$ and $\lvert p\rvert<1+q$. Here $q=\beta<1$, and $\lvert1+\beta-\eta\lambda\rvert<1+\beta$ gives $0<\eta\lambda<2(1+\beta)$. So with $\beta=0.9$ momentum tolerates almost twice the learning rate of plain gradient descent, whose limit is $\eta\lambda<2$.
:::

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
