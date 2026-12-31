---
n: 3
title: Sigmoid neurons and gradient descent
blurb: Soften the threshold, measure the error, and walk downhill. This is the learning method behind everything that follows.
part: Foundations
source: Week 2 notes and Lecture 3
---
## The problem

A perceptron decides with a hard step. Say you like films whose rating is above 0.5. Then a film rated 0.51 is a definite yes, and one rated 0.49 is a definite no. That is harsh, and it isn't a quirk of the numbers. The step function itself jumps.

The jump causes a second, deeper problem. Nudge a weight and usually **nothing changes**, until suddenly the output flips. So the error gives no hint about which way to move. The perceptron rule gets around this for one neuron, but not for hidden layers.

We want a neuron whose output changes **smoothly** with its weights. Then a small change in a weight makes a small change in the error, and we can follow the slope.

## The intuition

:::idea
Replace the switch with a dimmer. Then learning becomes: feel which way the error slopes, take a small step downhill, repeat.
:::

:::intuition[Walking down a hill in fog]
You are on a hillside in thick fog and want to reach the valley. You can't see it. But you can feel the slope under your feet. So you step in the steepest downward direction, feel again, and step again. The **gradient** is what your feet tell you. The **learning rate** is the length of your step.

**Where the analogy breaks down**
- Your position on a hill has two coordinates. A network has millions, and in so many dimensions there is nearly always some way down.
- A walker sees obstacles coming. Gradient descent can jump right across a valley if the step is too long.
- On flat ground a walker keeps walking. Here the step is proportional to the slope, so on a plateau you almost stop.
:::

## The sigmoid neuron

Pass the weighted sum through the **logistic function**:

:::formula[Sigmoid neuron]
$$
\hat y=\sigma(w^\top x+b)=\frac1{1+e^{-(w^\top x+b)}}
$$
:::

| Symbol | Meaning |
|---|---|
| $x\in\mathbb R^n$ | the input |
| $w\in\mathbb R^n$ | the weights |
| $b$ | the bias, called $w_0$ in chapter 2 |
| $\hat y$ | the output, strictly between 0 and 1 |

:::wrong[a missing minus sign]
One line of the week 2 notes writes the model as $1/(1+e^{w^\top x})$. That curve *falls* as $w^\top x$ grows. The exponent needs a minus sign, as it has elsewhere in the notes.
:::

The output can be read as a probability: "0.7 that you like this film". When $w^\top x+b=0$ it is exactly 0.5. Large weights make the curve steeper, and in the limit you get the step function back. Unlike the step, it is smooth and has a derivative everywhere.

The notes say that a sigmoid neuron "fires only if the weighted sum is greater than the threshold". That describes the perceptron. A sigmoid neuron always gives an output; it passes 0.5 at the threshold.

## The usual set-up of supervised learning

- **Data:** pairs $\{(x_i,y_i)\}_{i=1}^N$.
- **Model:** a guess at the relation between $x$ and $y$, for example $\hat y=\sigma(w^\top x)$, $\hat y=w^\top x$ or $\hat y=x^\top Wx$.
- **Parameters:** the numbers to be learned, here $w$ and $b$.
- **Learning algorithm:** the way of finding them, here gradient descent.
- **Loss (objective) function:** what "good" means, as a single number to make small.

For one input, we'll use the squared error:

:::formula[Squared error]
$$
\mathscr L(w,b)=\frac12\sum_{i=1}^N\big(\sigma(wx_i+b)-y_i\big)^2
$$
:::

The $\frac12$ cancels a 2 in the derivative. It doesn't change where the minimum is. (The notes also use an average, $\frac1N\sum$. That only rescales the learning rate.)

## First attempt: guess

Take two points, $(0.5,\ 0.2)$ and $(2.5,\ 0.9)$. We want a $w$ and a $b$ for which the curve passes through both.

::viz{name=3-fit}

Guessing works here because we can look at the picture and there are only two parameters. Trying every combination on a grid doesn't scale either: 100 values for each of $d$ parameters needs $100^d$ evaluations.

## Gradient descent

Put the parameters together as $\theta=[w,b]$. We'll move by a small amount $\eta u$, where $u$ is a direction and $\eta$ is the **learning rate**. Which direction is best?

:::derive[The direction of steepest descent]
The **Taylor series** predicts the loss near the current point:

$$
\begin{aligned}\mathscr L(\theta+\eta u)={}&\mathscr L(\theta)+\eta\,u^\top\nabla\mathscr L(\theta)\\&+\frac{\eta^2}{2!}u^\top\nabla^2\mathscr L(\theta)u+\dots\end{aligned}
$$

If $\eta$ is small, the terms with $\eta^2$ and beyond are tiny. What is left is

$$
\mathscr L(\theta+\eta u)-\mathscr L(\theta)\approx\eta\,u^\top\nabla\mathscr L(\theta)
$$

We want this to be negative, and as negative as possible. Let $\beta$ be the angle between $u$ and the gradient. Then

$$
u^\top\nabla\mathscr L(\theta)=\lVert u\rVert\,\lVert\nabla\mathscr L(\theta)\rVert\cos\beta
$$

For a fixed length of $u$, this is lowest when $\cos\beta=-1$, so $\beta=180°$. **Move directly against the gradient.**
:::

:::slow[how good is the straight-line prediction?]
Take $\mathscr L(w)=w^2$ and stand at $w=3$. The loss is 9 and the slope is 6. Walk to the left by $\eta$.

| $\eta$ | Predicted: $9-6\eta$ | True: $(3-\eta)^2$ | Error |
|---|---|---|---|
| 1 | 3 | 4 | 1 |
| 0.1 | 8.4 | 8.41 | 0.01 |
| 0.01 | 8.94 | 8.9401 | 0.0001 |

The predicted gain shrinks with $\eta$, but the error shrinks with $\eta^2$. So for a small step the prediction is nearly perfect, and we may trust it when we choose the direction.

**And the direction?** Suppose the gradient is $(3,4)$, with length 5. Compare three unit steps: along $-w_1$ the slope is $-3$, along $-w_2$ it is $-4$, and along $-(3,4)/5$ it is $-\frac{9+16}5=-5$. The steepest way down uses both axes, each in proportion to its own slope.
:::

:::formula[Gradient descent]
$$
\begin{aligned}w_{t+1}&=w_t-\eta\,\nabla w_t&\nabla w_t&=\frac{\partial\mathscr L}{\partial w}\Big|_{w_t,b_t}\\b_{t+1}&=b_t-\eta\,\nabla b_t&\nabla b_t&=\frac{\partial\mathscr L}{\partial b}\Big|_{w_t,b_t}\end{aligned}
$$
:::

::viz{name=3-taylor}

:::wrong[the Taylor series in the notes]
The week 2 notes write $L'(w_0)$ in every term. The $k$-th term needs the $k$-th derivative:
$L(w)=L(w_0)+\frac{L'(w_0)}{1!}(w-w_0)+\frac{L''(w_0)}{2!}(w-w_0)^2+\dots$
:::

### The gradient of one sigmoid neuron

:::derive[Derivative with respect to w and b]
Take one point and write $f=\sigma(wx+b)$. By the chain rule

$$
\frac{\partial}{\partial w}\,\frac12(f-y)^2=(f-y)\,\frac{\partial f}{\partial w}
$$

Now $f=(1+e^{-(wx+b)})^{-1}$, so

$$
\begin{aligned}\frac{\partial f}{\partial w}&=\frac{-1}{(1+e^{-(wx+b)})^2}\cdot e^{-(wx+b)}\cdot(-x)\\&=\frac1{1+e^{-(wx+b)}}\cdot\frac{e^{-(wx+b)}}{1+e^{-(wx+b)}}\cdot x\\&=f(1-f)\,x\end{aligned}
$$

For $b$ the last factor is 1 instead of $x$.
:::

:::formula[Gradients for a sigmoid neuron with squared error]
$$
\begin{aligned}\nabla w&=\sum_i(f_i-y_i)\,f_i(1-f_i)\,x_i\\\nabla b&=\sum_i(f_i-y_i)\,f_i(1-f_i)\end{aligned}
$$
:::

Read it from left to right: how wrong you are, how sensitive the neuron is, and how large the input was.

::viz{name=3-descent}

Start at $w=-2,\ b=-2$ and watch the pace. In the first 10 steps the loss hardly moves, from 0.416 to 0.415. The start is on a plateau where the sigmoid is almost flat. After 100 steps it is 0.018, and after 1,000 it is practically zero, at $w=1.792,\ b=-2.282$. Slow progress on flat parts is the problem that chapter 5 sets out to fix.

Here is the whole training of one neuron as a film. On the left the curve, on the right the point on the error surface:

::viz{name=f3-descent}

## A worked example

:::example[One step by hand]
Start from $w=0.5,\ b=0$, with $\eta=1$.

**Predict.** $\sigma(0.5\times0.5)=\sigma(0.25)=0.562$ and $\sigma(0.5\times2.5)=\sigma(1.25)=0.777$.

**Loss.** $\frac12\big[(0.562-0.2)^2+(0.777-0.9)^2\big]=\frac12[0.1312+0.0151]=0.0731$.

| Point | $f-y$ | $f(1-f)$ | Product | $\times\,x$ |
|---|---|---|---|---|
| $(0.5,\ 0.2)$ | $0.362$ | $0.246$ | $0.0891$ | $0.0446$ |
| $(2.5,\ 0.9)$ | $-0.123$ | $0.173$ | $-0.0212$ | $-0.0531$ |
| **Sum** | | | $\nabla b=0.0679$ | $\nabla w=-0.0085$ |

**Update.** $w=0.5+0.0085=0.5085$ and $b=0-0.0679=-0.0679$.

**New loss:** $0.0686$. It went down. Note what the gradient found: the best move is mostly to lower $b$.
:::

This is the code from the notes, tidied up:

```python
import numpy as np

X, Y = np.array([0.5, 2.5]), np.array([0.2, 0.9])
f = lambda w, b: 1 / (1 + np.exp(-(w * X + b)))
loss = lambda w, b: 0.5 * np.sum((f(w, b) - Y) ** 2)

def descend(w, b, eta, steps):
    for _ in range(steps):
        p = f(w, b)
        d = (p - Y) * p * (1 - p)              # error times slope, one entry per point
        w, b = w - eta * np.sum(d * X), b - eta * np.sum(d)
    return w, b

w, b = descend(0.5, 0.0, 1.0, 1)
print(round(w, 4), round(b, 4), round(loss(w, b), 4))      # 0.5085 -0.0679 0.0686
w, b = descend(-2.0, -2.0, 1.0, 1000)
print(round(w, 3), round(b, 3), loss(w, b) < 1e-6)         # 1.792 -2.282 True
assert loss(w, b) < 1e-6
```

## What can a network of sigmoid neurons represent?

Chapter 2 ended with an exact result about truth tables. For real functions there is a matching one, but it is about *approximation*.

:::key[Universal approximation theorem]
Let $f$ be a continuous function on a closed, bounded region. For any $\epsilon>0$ there is a network with **one hidden layer** of sigmoid neurons whose output $g$ satisfies $|g(x)-f(x)|<\epsilon$ everywhere in that region. ([Cybenko, 1989](https://doi.org/10.1007/BF02551274); [Hornik, 1991](https://doi.org/10.1016/0893-6080\(91\)90009-T))
:::

:::wrong[the region matters]
The lecture states this for any function from $\mathbb R^n$ to $\mathbb R^m$. The theorem needs a **continuous** function on a **closed, bounded** region. A finite sum of sigmoids levels off far from the origin, so it can't follow $f(x)=x^2$ over the whole line.
:::

Here is the idea of the proof, following [Michael Nielsen's visual version](http://neuralnetworksanddeeplearning.com/chap4.html), as the lecture does.

1. Make $w$ very large. The sigmoid becomes a **step**, located at $x=-b/w$.
2. Take two steps at slightly different places and subtract them. You get a **tower**: a narrow block that is 1 in between and 0 elsewhere.
3. Cut the range into thin slices. Give each slice a tower as high as the function there, and add them up.

::viz{name=3-towers}

**Two inputs.** With $w_2=0$, a 2-D sigmoid is a step along $x_1$. The difference of two gives a wall, open at both ends. Make a second wall along $x_2$ and add them. Where they cross the height is 2, and along each wall alone it is 1. Pass the sum through another steep sigmoid with its threshold between 1 and 2, and only the crossing remains: a tower. That takes 4 neurons in the first layer. In $n$ dimensions the same recipe takes $2n$ neurons per tower, plus the one that applies the threshold.

This matters for classification too. If the right answer is "yes" inside some irregular region, towers can cover the region.

:::trap[What the theorem doesn't say]
It says that good weights **exist**. It doesn't say how many neurons you need, that gradient descent will find the weights, or that the network will do well on new data. The number of towers can also grow exponentially with the number of inputs.
:::

## Going deeper

:::beyond[graduate level]
This part goes further than the notes and the lectures. It uses more maths, and you can skip it on a first reading. Each result is proved here, or its source is linked. The code at the end checks the main results with numbers.
:::

Three questions stayed open. How small must $\eta$ be? How many steps does it take? And what does the proof of universal approximation really look like?

### How small must the learning rate be?

**The idea.** The gradient tells the truth only at the point where you stand. If the slope can't change quickly, the information stays good for a while. So the allowed step depends on how fast the slope changes, not on how steep it is.

Call the loss **$M$-smooth** if its gradient can't change faster than $M$ times the distance:

$$
\lVert\nabla\mathscr L(a)-\nabla\mathscr L(b)\rVert\le M\lVert a-b\rVert
$$

For a function with second derivatives, $M$ is the largest curvature, in absolute value, in any direction.

:::derive[The descent lemma]
Walk from $a$ to $b$ along a straight line, and add up the slope on the way:

$$
\begin{aligned}&\mathscr L(b)-\mathscr L(a)\\&\quad =\int_0^1\nabla\mathscr L\big(a+s(b-a)\big)^\top(b-a)\,ds\end{aligned}
$$

Replace the gradient on the way by the one at $a$. By smoothness the error is at most $Ms\lVert b-a\rVert$, so

$$
\begin{aligned}\mathscr L(b)\le{}&\mathscr L(a)+\nabla\mathscr L(a)^\top(b-a)\\&+\tfrac M2\lVert b-a\rVert^2\end{aligned}
$$

because $\int_0^1Ms\,ds=\frac M2$. Now let $b$ be one step of gradient descent, $b=a-\eta\nabla\mathscr L(a)$:

$$
\mathscr L(b)\le\mathscr L(a)-\eta\Big(1-\frac{\eta M}2\Big)\lVert\nabla\mathscr L(a)\rVert^2
$$
:::

:::key[The safe range]
The loss is guaranteed to fall for $0<\eta<\frac2M$. The guarantee is best at $\eta=\frac1M$, where each step gains at least $\frac1{2M}\lVert\nabla\mathscr L\rVert^2$.
:::

This is the exact version of "if $\eta$ is small enough". The Taylor argument from above only said "small".

### How many steps does it take?

It depends on what you may assume about the surface. All three results use $\eta=\frac1M$, and $\mathscr L^*$ is the lowest value.

| Assumption | Guarantee after $T$ steps |
|---|---|
| only smooth | some step had $\lVert\nabla\mathscr L\rVert^2\le\frac{2M(\mathscr L_0-\mathscr L^*)}T$ |
| also convex | $\mathscr L_T-\mathscr L^*\le\frac{M\lVert\theta_0-\theta^*\rVert^2}{2T}$ |
| also $\lVert\nabla\mathscr L\rVert^2\ge2m(\mathscr L-\mathscr L^*)$ | $\mathscr L_T-\mathscr L^*\le\big(1-\frac mM\big)^T(\mathscr L_0-\mathscr L^*)$ |

:::derive[The first and the last row]
**First row.** Each step gains at least $\frac1{2M}\lVert\nabla\mathscr L_t\rVert^2$. All gains together can't exceed $\mathscr L_0-\mathscr L^*$. So the average of $\lVert\nabla\mathscr L_t\rVert^2$ is at most $\frac{2M(\mathscr L_0-\mathscr L^*)}T$, and the smallest is no larger than the average.

**Last row.** The condition says that a high loss implies a steep slope: no plateaus. It is called the Polyak–Łojasiewicz condition. Insert it into the descent lemma:

$$
\begin{aligned}\mathscr L_{t+1}-\mathscr L^*&\le\mathscr L_t-\mathscr L^*-\tfrac1{2M}\lVert\nabla\mathscr L_t\rVert^2\\&\le\Big(1-\frac mM\Big)(\mathscr L_t-\mathscr L^*)\end{aligned}
$$

Apply it $T$ times.
:::

The ratio $\kappa=M/m$ is the **condition number**. In the last case about $\kappa\ln\frac1\epsilon$ steps give an accuracy of $\epsilon$. Chapter 5 shows how momentum turns $\kappa$ into $\sqrt\kappa$. Note what the first row says about real networks: only that the gradient becomes small. It could be a minimum, a saddle or a plateau.

::viz{name=d3-rates}

### Why classifiers prefer cross-entropy: a convex loss

**The idea.** For one sigmoid neuron, cross-entropy gives a bowl without traps. Squared error gives a surface with plateaus. The second derivative shows it.

:::derive[Two curvatures]
Let $a=w^\top x$ and $f=\sigma(a)$, so $f'=f(1-f)$.

**Cross-entropy.** $\frac{d\ell}{da}=f-y$, so $\frac{d^2\ell}{da^2}=f(1-f)>0$. For all weights together, the Hessian is

$$
\nabla^2\mathscr L=\sum_if_i(1-f_i)\,x_ix_i^\top
$$

For any vector $u$, $u^\top\nabla^2\mathscr L\,u=\sum_if_i(1-f_i)(u^\top x_i)^2\ge0$. The loss is convex.

**Squared error.** $\frac{d\ell}{da}=(f-y)f(1-f)$. For $y=0$, differentiate $f^2(1-f)$:

$$
\frac{d^2\ell}{da^2}=f^2(1-f)(2-3f)
$$

For $f>\frac23$ this is **negative**. When the neuron is badly wrong, the surface bends the wrong way and flattens out. That is the plateau at $w=-2,b=-2$.
:::

Since $f(1-f)\le\frac14$, the cross-entropy also gives a safe learning rate: $M\le\frac14\lambda_{\max}\big(\sum_ix_ix_i^\top\big)$, where $\lambda_{\max}$ is the largest eigenvalue (chapter 7).

### Universal approximation, the real proof

The towers are a construction. Cybenko's proof is an argument by contradiction, and a beautiful one: *if some function could not be approximated, there would have to be an object that no sigmoid can see. There is none.*

:::derive[Cybenko's proof in four steps]
Let $K$ be the closed, bounded region, and $S$ the set of all finite sums $\sum_jc_j\sigma(w_j^\top x+b_j)$. Suppose some continuous function on $K$ can't be approximated by $S$.

**1. A blind spot exists.** By the Hahn–Banach theorem there is then a linear functional that is 0 on all of $S$, but not 0 everywhere. By the Riesz theorem it is an integral against a signed measure $\mu\ne0$ (a distribution of positive and negative mass):

$$
\int_K\sigma(w^\top x+b)\,d\mu(x)=0\quad\text{for all }w,b
$$

**2. Make the sigmoid steep.** Replace $w,b$ by $\lambda w,\lambda b$, and let $\lambda\to\infty$. The sigmoid becomes a step. So $\mu$ gives total mass 0 to every half-space.

**3. From steps to waves.** Any function of the single number $w^\top x$ can be built from steps. So $\int h(w^\top x)\,d\mu=0$ for every continuous $h$ too, in particular for the sine and the cosine:

$$
\int e^{i\,w^\top x}\,d\mu(x)=0\quad\text{for all }w
$$

**4. Contradiction.** This is the Fourier transform of $\mu$. If it is 0 for all $w$, then $\mu=0$. But we had $\mu\ne0$. $\blacksquare$
:::

The proof never says which weights to use, or how many. That is the price of its elegance.

### How many neurons, then?

[Barron (1993)](https://doi.org/10.1109/18.256500) gave an answer for functions whose waves aren't too wild. Let $C_f=\int\lVert\omega\rVert\,\lvert\hat f(\omega)\rvert\,d\omega$ measure the wildness, where $\hat f$ is the Fourier transform. On a ball of radius $r$, some network with $m$ sigmoid neurons has a mean squared error of at most

$$
\frac{(2rC_f)^2}m
$$

:::derive[Where the 1/m comes from: approximate by voting]
Such an $f$ can be written as an average over infinitely many neurons, $f(x)=\mathbb E_j[g_j(x)]$, with $\lvert g_j\rvert\le B$. Now draw $m$ neurons at random and average only those. By the rule for the variance of a mean, the squared error is on average at most $\frac{B^2}m$. If the average over all draws is that small, at least one draw is that good. $\blacksquare$
:::

The dimension $n$ doesn't appear in $\frac1m$. A method with $m$ *fixed* basis functions, such as a grid of towers, can't do better than about $m^{-2/n}$ on this class. For $n=100$ inputs that hardly falls at all. **Choosing the features to fit the function is what beats the curse of dimensionality.** The small print: $C_f$ itself can grow quickly with $n$.

```python
import numpy as np
rng = np.random.default_rng(0)
X = rng.normal(size=(50, 3)); y = (X @ [1, -2, 0.5] + rng.normal(size=50) > 0).astype(float)
sig = lambda a: 1 / (1 + np.exp(-a))
loss = lambda w: np.sum(np.logaddexp(0, X @ w) - y * (X @ w))
grad = lambda w: X.T @ (sig(X @ w) - y)
M = np.linalg.eigvalsh(X.T @ X)[-1] / 4                    # the safe curvature bound
w = np.zeros(3)
for _ in range(200):
    g, before = grad(w), loss(w)
    w = w - g / M
    assert loss(w) <= before - g @ g / (2 * M) + 1e-9      # the descent lemma, at every step

f = lambda a: sig(a); a, h = 2.0, 1e-4                     # squared error for y = 0
num = (0.5 * f(a + h)**2 - f(a)**2 + 0.5 * f(a - h)**2) / h**2
assert np.isclose(num, f(a)**2 * (1 - f(a)) * (2 - 3 * f(a)), atol=1e-6) and num < 0
```

:::answer[Prove it yourself: on L = ½Mw², what happens at η = 2/M exactly?]
The gradient is $Mw$, so $w\leftarrow w-\frac2M\cdot Mw=-w$. The point jumps from one side of the valley to the other, for ever, at the same height. Below $2/M$ it converges, above it diverges. So the limit in the descent lemma can't be improved.
:::

## Common mistakes

:::trap[Easy to get wrong]
1. **Updating $w$ before computing $\nabla b$.** Both gradients must use the *old* values.
2. **Forgetting $f(1-f)$.** It is the slope of the neuron, and it belongs there with squared error. With cross-entropy it cancels (chapter 4).
3. **A learning rate that is too large.** The straight-line prediction only holds nearby. See the red error in the Taylor animation.
4. **Reading "loss isn't moving" as "converged".** It may be a plateau. Check the loss itself, not only the gradient.
5. **Saying that the gradient points to the minimum.** It points in the steepest *local* direction, which is usually not straight at it.
:::

## How it compares

| Method | Uses | Good when | Trouble |
|---|---|---|---|
| Guessing | your eyes | two parameters | anything bigger |
| Grid search | loss values | two or three parameters | cost grows exponentially |
| Perceptron rule | mistakes | separable data, one layer | hidden layers, overlapping classes |
| Gradient descent | first derivative | smooth losses, any size | plateaus, choosing $\eta$ |
| Newton's method | second derivatives too | few parameters | a $d\times d$ matrix to invert |

## Practice

::::practice[Try these before opening the answers]
1. What is $\sigma'(0)$? For which input is the sigmoid steepest?

:::answer
$\sigma(0)=0.5$, so $\sigma'(0)=0.5\times0.5=0.25$. That is also the maximum: $f(1-f)$ is largest at $f=0.5$.
:::

2. For the single point $(x,y)=(1,1)$ with $w=0,\ b=0$, find $\nabla w$ and $\nabla b$.

:::answer
$f=0.5$. $(f-y)f(1-f)=(-0.5)(0.25)=-0.125$. Since $x=1$, both gradients are $-0.125$. The update raises $w$ and $b$, which raises the output towards 1.
:::

3. Where does the step of $\sigma(100x-30)$ happen?

:::answer
At $x=-b/w=30/100=0.3$.
:::

4. You need towers over $[0,1]$, each 0.01 wide. How many hidden neurons is that?

:::answer
100 towers with 2 neurons each, so 200.
:::
::::

## In short

:::summary
- A sigmoid neuron is a perceptron with a smooth edge. Its output can be read as a probability.
- Learning needs data, a model, parameters, a loss and an algorithm.
- From the Taylor series: for small steps, the best direction is against the gradient.
- $\nabla w=(f-y)f(1-f)x$ for each point.
- One hidden layer can approximate any continuous function on a bounded region. Finding it is another matter.
:::
