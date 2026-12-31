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
