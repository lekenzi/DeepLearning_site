---
n: 2
title: McCulloch–Pitts neurons and the perceptron
blurb: The first artificial neurons, a learning rule that provably works, and the one simple problem it can't solve.
part: Foundations
source: Week 1 and 2 notes and Lecture 2
---
## The problem

Suppose you want a machine to make a yes-or-no decision, such as whether you would like a film. You have a few facts about it: is the actor Matt Damon, is it a thriller, is the director Christopher Nolan?

You could write rules by hand. But rules multiply quickly, and you may not know your own. We want a small unit that **combines evidence into a decision**, and that can **learn from examples** how much each piece of evidence matters.

Before 1943 there was no simple mathematical model of how a brain cell might do this. This chapter follows two steps: the McCulloch–Pitts neuron, which decides, and the perceptron, which learns to decide.

## The intuition

A biological neuron receives signals through its **dendrites**, across junctions called **synapses**. The cell body, or **soma**, combines them. If the combined signal is strong enough, the neuron fires along its **axon** to other neurons. In the visual system such cells form a hierarchy: early layers respond to edges, later ones to shapes and then objects.

:::idea
Add up the evidence. If the total reaches a threshold, say yes. Learning means adjusting how much each piece of evidence counts.
:::

:::intuition[A committee with a pass mark]
Each input is a committee member with a vote. The neuron counts votes and approves the proposal if the count reaches the pass mark. In a McCulloch–Pitts neuron every vote counts the same, and some members have a veto. In a perceptron, votes have weights: a trusted member counts more, and an unreliable one may even count *against* the proposal. After each wrong decision, the weights are changed a little.

**Where the analogy breaks down**
- Members of a real committee influence each other. Here each input is weighed alone, so "one or the other but not both" can't be expressed. That is exactly the XOR problem.
- A pass mark is all or nothing: 49% and 51% give opposite answers. Chapter 3 softens this.
:::

## The McCulloch–Pitts neuron

All inputs and the output are 0 or 1. Inputs are **excitatory** (they add to the sum) or **inhibitory** (if one is on, the output is 0, whatever the rest say). If no inhibitory input is on:

$$
\begin{aligned}g(x)&=\sum_{i=1}^nx_i\\y=f(g(x))&=\begin{cases}1&\text{if }g(x)\ge\theta\\0&\text{if }g(x)<\theta\end{cases}\end{aligned}
$$

| Symbol | Meaning |
|---|---|
| $x_i\in\{0,1\}$ | input $i$ of $n$ |
| $g(x)$ | the sum of the inputs |
| $\theta$ | the threshold, chosen by hand |
| $y\in\{0,1\}$ | the output |

:::wrong[the second case]
The week 1 notes write the second case as $g(x)<0$. A sum of zeros and ones is never negative, so that would leave every sum between 0 and $\theta$ undefined. It should be $g(x)<\theta$, as in the lecture.
:::

With $n$ inputs, $\theta=1$ gives OR and $\theta=n$ gives AND. $\theta=0$ is always on. With every input inhibitory, $\theta=0$ gives NOR, and with a single input that is NOT.

::viz{name=2-gates}

**The geometry.** With two inputs, the boundary $x_1+x_2=\theta$ is a line. Points on it or above it give 1, the rest give 0. With three inputs it is a plane, and beyond that a hyperplane.

:::key[Linear separability]
A single threshold unit can represent a Boolean function only if one line (or plane) can put all the 1s on one side and all the 0s on the other.
:::

## The perceptron

Rosenblatt's perceptron makes three changes. Inputs may be any real numbers. Each input has a **weight**. And the weights are **learned**.

$$
y=\begin{cases}1&\text{if }\sum_{i=1}^nw_ix_i\ge\theta\\0&\text{otherwise}\end{cases}
$$

Move $\theta$ to the left and treat it as one more weight. Set $x_0=1$ and $w_0=-\theta$:

:::formula[Perceptron]
$$
\begin{aligned}y&=\begin{cases}1&\text{if }w^\top x\ge0\\0&\text{if }w^\top x<0\end{cases}\\w&=[w_0,\dots,w_n],\quad x=[1,x_1,\dots,x_n]\end{aligned}
$$
:::

$w_0$ is called the **bias**. It says how willing the unit is to fire before it sees any evidence. A film lover who watches anything has a threshold of 0. Someone picky has a high threshold, so a very negative bias.

**OR as inequalities.** For OR we need $w_0<0$, $w_2\ge-w_0$, $w_1\ge-w_0$ and $w_1+w_2\ge-w_0$. One solution is $w_0=-1$ and $w_1=w_2=1.1$.

Watch one neuron at work, and change its inputs and weights:

::viz{name=f2-neuron}

### Errors and the error surface

For any choice of weights we can count how many inputs are classified wrongly. For OR with $w_0=-1$:

| $w_1$ | $w_2$ | Errors |
|---|---|---|
| $-1$ | $-1$ | 3 |
| $1.5$ | $0$ | 1 |
| $0.45$ | $0.45$ | 3 |
| $1.1$ | $1.1$ | 0 |

:::wrong[one error or three]
Lecture 2 says that $w_1=w_2=-1$ makes "an error on 1 out of the 4 inputs". Its own table says 3, and 3 is right: only $(0,0)$ is classified correctly. The next slide writes $-w_0+w_1x_1+w_2x_2$, which should be $+w_0$, since $w_0=-1$ already includes the sign.
:::

Drawn over all $w_1,w_2$, the error count is a surface. We want its lowest point.

::viz{name=2-surface}

## The learning algorithm

Call the inputs with label 1 the set $P$, and those with label 0 the set $N$.

1. Start with any $w$.
2. Pick a point $x$ from $P\cup N$.
3. If $x\in P$ but $w^\top x<0$, set $w\leftarrow w+x$.
4. If $x\in N$ but $w^\top x\ge0$, set $w\leftarrow w-x$.
5. Repeat until every point is classified correctly.

::viz{name=2-learn}

The same rule as a film. Each mistake turns the line a little:

::viz{name=f2-learn}

### Why the update helps

Every point on the line satisfies $w^\top x=0$, so $w$ is **perpendicular** to the line. Let $\alpha$ be the angle between $w$ and a point $x$. Since

$$
\cos\alpha=\frac{w^\top x}{\lVert w\rVert\,\lVert x\rVert}
$$

a point has $w^\top x>0$ exactly when $\alpha<90°$. So points in $P$ should make an angle of less than 90° with $w$, and points in $N$ more than 90°.

:::derive[What one correction does]
Suppose $x\in P$ but $w^\top x<0$. After $w_{\text{new}}=w+x$,

$$
w_{\text{new}}^\top x=w^\top x+x^\top x=w^\top x+\lVert x\rVert^2
$$

The score of this point rises by $\lVert x\rVert^2>0$, so it moves towards the right answer. For $x\in N$, $w-x$ lowers the score by the same amount. One correction may not be enough, and it can break another point. That is why we need a proof that it all ends.
:::

:::wrong[a proportionality that isn't one]
The lecture writes $\cos\alpha_{\text{new}}\propto\cos\alpha+x^\top x$. The two sides are divided by different lengths ($\lVert w_{\text{new}}\rVert$ and $\lVert w\rVert$), so this isn't a proportionality. The statement about scores above is exact. The conclusion that the angle shrinks is also true: adding $x$ to $w$ always turns $w$ towards $x$.
:::

### Proof that it converges

:::derive[The perceptron convergence theorem]
**Claim.** If $P$ and $N$ are finite and linearly separable, the algorithm makes only finitely many corrections.

**Set-up.** Replace each $x\in N$ by $-x$, so that every point $p$ should satisfy $w^\top p>0$. Scale every $p$ to length 1, which doesn't change any sign. Since the data is separable, there is a unit vector $w^*$ with $w^{*\top}p>0$ for every point. Let $\delta=\min_pw^{*\top}p>0$ be the smallest of these values, called the **margin**.

We correct only when $w_t^\top p\le0$, and then $w_{t+1}=w_t+p$. Let $\beta$ be the angle between $w^*$ and $w$ after $k$ corrections.

**The numerator grows at least like $k$.** Each correction gives

$$
w^{*\top}w_{t+1}=w^{*\top}w_t+w^{*\top}p\ \ge\ w^{*\top}w_t+\delta
$$

so after $k$ corrections $w^{*\top}w\ge w^{*\top}w_0+k\delta$.

**The length grows at most like $\sqrt k$.**

$$
\begin{aligned}\lVert w_{t+1}\rVert^2&=\lVert w_t\rVert^2+\underbrace{2w_t^\top p}_{\le0}+\underbrace{\lVert p\rVert^2}_{=1}\\&\le\lVert w_t\rVert^2+1\end{aligned}
$$

so $\lVert w\rVert^2\le\lVert w_0\rVert^2+k$.

**Together:**

$$
\cos\beta\ \ge\ \frac{w^{*\top}w_0+k\delta}{\sqrt{\lVert w_0\rVert^2+k}}
$$

The right side grows like $\delta\sqrt k$ without limit. But a cosine is never more than 1. So $k$ can't grow for ever. $\blacksquare$
:::

:::slow[the proof with numbers]
Take $w_0=0$ and a margin of $\delta=0.5$. Follow two quantities while the corrections go on.

1. **Progress in the right direction** grows by at least $0.5$ per correction. After $k$ corrections it is at least $0.5k$.
2. **The length** squared grows by at most 1 per correction. After $k$ corrections the length is at most $\sqrt k$.
3. **Progress can't be larger than length**, because the shadow of an arrow is never longer than the arrow.

| Corrections $k$ | Progress, at least | Length, at most | Possible? |
|---|---|---|---|
| 1 | 0.5 | 1 | yes |
| 2 | 1.0 | 1.41 | yes |
| 4 | 2.0 | 2 | just about |
| 5 | 2.5 | 2.24 | **no** |

So there can't be a fifth correction. In general, $\delta k\le\sqrt k$ gives $k\le\frac1{\delta^2}=4$. Halve the margin, and the limit is four times as high.
:::

Start from $w_0=0$ and this becomes $k\delta/\sqrt k\le1$, which gives a clean bound:

:::formula[Number of corrections, from a zero start]
$$
k\le\frac1{\delta^2}
$$
:::

A wide margin means few corrections. If the points are not scaled and the longest has length $R$, the bound is $R^2/\delta^2$. For more, see this [survey of mistake bounds](https://arxiv.org/abs/1305.0208).

## What one perceptron can't do

**XOR** is 1 when exactly one input is 1. The four conditions are

$$
\begin{aligned}w_0&<0&w_2&\ge-w_0\\w_1&\ge-w_0&\quad w_1+w_2&<-w_0\end{aligned}
$$

Add the second and third: $w_1+w_2\ge-2w_0$. Since $w_0<0$, $-2w_0>-w_0$, so $w_1+w_2>-w_0$. That contradicts the fourth. **No weights work.**

For $n$ inputs there are $2^n$ rows in the truth table, and so $2^{2^n}$ Boolean functions. With two inputs, 14 of the 16 are linearly separable; only XOR and its opposite are not.

:::beyond[how many are separable?]
The lecture leaves this as an exercise. The counts are [4, 14, 104, 1882, 94572, …](https://oeis.org/A000609) for 1, 2, 3, 4, 5 inputs. With 3 inputs, that is 104 of 256. With 5, it is 94,572 of about 4.3 billion. No simple formula is known.
:::

## A network of perceptrons can do it all

Use $-1$ and $+1$ for false and true. Make one hidden perceptron **for each possible input pattern**. Give it weights equal to the pattern, and bias $-n$. Its sum reaches $n$ only when all the inputs match, so each hidden unit fires for exactly one input.

Now the output unit has one weight per hidden unit, and so **one free choice per row of the truth table**. For XOR we need $w_1<w_0$, $w_2\ge w_0$, $w_3\ge w_0$ and $w_4<w_0$, where $w_0$ is the output unit's threshold. Nothing contradicts anything.

::viz{name=2-net}

:::key[Representation power]
Any Boolean function of $n$ inputs can be represented **exactly** by a network with one hidden layer of $2^n$ perceptrons and one output perceptron. This many is enough, but not always necessary: AND needs only one.
:::

The catch is $2^n$. With 20 yes-or-no inputs, this construction needs over a million hidden units. It has also memorised the table: it says nothing sensible about rows it hasn't seen.

Such a network is called a **multilayer perceptron**, or MLP. It has an input layer, a hidden layer and an output layer.

## A worked example

:::example[Learning OR by hand]
Start at $w=[0,0,0]$ and visit $(0,0),(0,1),(1,0),(1,1)$ in order. Remember that $x_0=1$, and that a score of 0 counts as "fire".

| Input | Label | $w^\top x$ | Right? | New $w$ |
|---|---|---|---|---|
| $(0,0)$ | 0 | $0$ | no | $[-1,0,0]$ |
| $(0,1)$ | 1 | $-1$ | no | $[0,0,1]$ |
| $(1,0)$ | 1 | $0$ | yes | |
| $(1,1)$ | 1 | $1$ | yes | |
| $(0,0)$ | 0 | $0$ | no | $[-1,0,1]$ |
| $(0,1)$ | 1 | $0$ | yes | |
| $(1,0)$ | 1 | $-1$ | no | $[0,1,1]$ |
| $(1,1)$ | 1 | $2$ | yes | |
| $(0,0)$ | 0 | $0$ | no | $[-1,1,1]$ |

The last weights get all four right. That took **5 corrections**. The line is $x_1+x_2=1$.
:::

```python
import numpy as np

X = np.array([[1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]])   # first column is the bias input

def learn(y, max_passes=100):
    w, fixes = np.zeros(3), 0
    for _ in range(max_passes):
        clean = True
        for x, label in zip(X, y):
            if (w @ x >= 0) != label:
                w, fixes, clean = w + (x if label else -x), fixes + 1, False
        if clean:
            return w, fixes
    return None, fixes                      # never had a clean pass

print("OR ", learn([0, 1, 1, 1]))           # weights -1, 1, 1 after 5 corrections
print("XOR", learn([0, 1, 1, 0])[0])        # None: it never settles
assert learn([0, 1, 1, 1])[0].tolist() == [-1, 1, 1] and learn([0, 1, 1, 0])[0] is None
```

## Going deeper

:::beyond[graduate level]
This part goes further than the notes and the lectures. It uses more maths, and you can skip it on a first reading. Each result is proved here, or its source is linked. The code at the end checks the main results with numbers.
:::

The convergence proof says that the perceptron finds a line **if there is one**. How often is there one? How much can a single unit memorise? And why should it be right about points it has never seen?

### How many ways can a line divide $N$ points?

**The idea.** Give $N$ points random labels. A few points can always be separated. Many points almost never can. Thomas Cover found the exact count in 1965, and the change between the two is surprisingly sudden.

Let $d$ be the number of weights, bias included. Let the points be in *general position*: any $d$ of them (with the 1 for the bias) are linearly independent. A **dichotomy** is one way of labelling all points.

:::formula[Cover's counting theorem]
The number of linearly separable dichotomies of $N$ points is
$$
C(N,d)=2\sum_{k=0}^{d-1}\binom{N-1}k
$$
:::

:::derive[Count by adding one point at a time]
Think in the space of weights. Each point $x$ defines a plane $w^\top x=0$ in it. $N$ points cut the space into cones, and all weights in one cone give the same labels. So $C(N,d)$ is the number of cones.

Add a new point $p$ with its plane $w^\top p=0$. For each existing cone there are two cases:
- The plane misses the cone. Then the label of $p$ is forced. One dichotomy stays one.
- The plane cuts the cone. Then both labels are possible. One becomes two.

How many cones are cut? As many as there are cones *inside* the plane. The plane is a weight space with one dimension less, so there are $C(N,d-1)$. Hence

$$
C(N+1,d)=C(N,d)+C(N,d-1)
$$

with $C(1,d)=2$ and $C(N,1)=2$. This is the rule of Pascal's triangle. The formula follows by induction, using $\binom{N-1}k+\binom{N-1}{k-1}=\binom Nk$.
:::

**Check.** Two inputs and a bias: $d=3$. The four corners of the square: $N=4$. So $C=2(1+3+3)=14$. Those are the 14 of 16 Boolean functions from above, now derived and not counted. (For three inputs the formula gives 128, but the true number is 104. The corners of a cube aren't in general position, because four of them lie on one face. Then the formula is only an upper bound.)

:::derive[Two weights' worth of points]
What share $C(N,d)/2^N$ of all labellings is separable? For $N\le d$ the sum contains every binomial coefficient, so the share is 1. For $N=2d$ the sum runs over exactly half of the row $2d-1$ of Pascal's triangle. By symmetry it is half of $2^{2d-1}$, so $C=2^{2d-1}$, and the share is exactly $\frac12$.
:::

So a unit with $d$ weights can memorise about $2d$ random labels. For large $d$ the change is abrupt: just below $2d$ points almost everything works, just above almost nothing does.

::viz{name=d2-cover}

### VC dimension: when does learning become possible?

A model that can produce *every* labelling of the data has learnt nothing by fitting it. The **VC dimension** is the largest number of points for which some arrangement can still be labelled in all $2^N$ ways. For the perceptron, $C(N,d)=2^N$ up to $N=d$, and $C(d+1,d)=2^{d+1}-2$. Two labellings are missing. So

$$
\text{VC}(\text{perceptron with }n\text{ inputs})=n+1
$$

Fit many more points than that, and success means something. Chapter 9 turns this into bounds on the test error.

### The perceptron rule is gradient descent after all

With labels $y=\pm1$, define the loss of one point as

$$
\ell(w)=\max(0,\,-y\,w^\top x)
$$

It is 0 for a correct point, and grows with the distance on the wrong side. Its gradient is $-yx$ for a wrong point and 0 for a correct one. A step of stochastic gradient descent with $\eta=1$ is $w\leftarrow w+yx$: the perceptron rule. Starting at $w=0$, the value of $\eta$ makes no difference. It scales $w$ as a whole, and the sign of $w^\top x$ stays the same.

This also shows the weakness. The loss is happy as soon as the point is *just* right. Ask for a safety distance, $\max(0,1-y\,w^\top x)$, add a penalty on $\lVert w\rVert^2$, and you have the support vector machine.

### Curved boundaries for free: the kernel trick

Starting from $w=0$, every correction adds $\pm x_i$. So at any time

$$
w=\sum_i\alpha_iy_ix_i
$$

where $\alpha_i$ counts the corrections made on point $i$. To classify $x$ we only need dot products:

$$
w^\top x=\sum_i\alpha_iy_i\,x_i^\top x
$$

Now replace each $x_i^\top x$ by a function $k(x_i,x)$ that is a dot product *in some larger space*. For $k(x,z)=(1+x^\top z)^2$ and two inputs, that space has the coordinates $1,\sqrt2x_1,\sqrt2x_2,x_1^2,x_2^2,\sqrt2x_1x_2$. The product $x_1x_2$ is just what XOR needs. The perceptron solves it without ever computing the six coordinates, and the convergence proof still holds in the larger space.

### Why it works on new points

:::derive[Few mistakes imply a small test error]
Draw $N+1$ points at random. Leave one out, train on the other $N$ until all are right, and test on the one left out. Because all orders are equally likely, the expected test error is the chance that the point left out is misclassified.

Now a trick. Train on all $N+1$ points instead. A point on which **no** correction was made could have been left out without changing anything, and the result classifies it correctly. So only points with a correction can fail, and there are at most $R^2/\delta^2$ of them. Therefore

$$
\mathbb E[\text{test error}]\le\frac1{N+1}\,\mathbb E\!\left[\frac{R^2}{\delta^2}\right]
$$

([Freund and Schapire, 1999](https://doi.org/10.1023/A:1007662407062), give the careful version.)
:::

Look at what is missing: **the number of inputs.** With a wide margin, a perceptron can generalise in a million dimensions. The same theme returns in chapter 9: what counts is not how many weights there are, but how large they have to be.

```python
import numpy as np
from math import comb
C = lambda N, d: 2 * sum(comb(N - 1, k) for k in range(d))
assert C(4, 3) == 14 and all(C(2 * d, d) * 2 == 2 ** (2 * d) for d in range(1, 30))
assert all(C(N + 1, d) == C(N, d) + C(N, d - 1) for N in range(1, 12) for d in range(2, 9))

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]]); y = np.array([-1, 1, 1, -1])      # XOR
K = (1 + X @ X.T) ** 2
a = np.zeros(4)
for _ in range(100):
    for i in range(4):
        if y[i] * (a * y @ K[:, i]) <= 0:
            a[i] += 1
print(a, (a * y @ K))                                      # all four now have the right sign
assert np.all(y * (a * y @ K) > 0)
```

:::answer[Prove it yourself: show that the bound 1/δ² can be reached]
Take $d$ inputs that are the unit vectors $e_1,\dots,e_d$, with labels $\pm1$, and count a score of 0 as a mistake. Start at $w=0$. Each $e_i$ gives a score of 0 on the first visit, because the others are perpendicular to it. So each costs exactly one correction, $d$ in total. The best unit vector is $w^*=\frac1{\sqrt d}(y_1,\dots,y_d)$ with the margin $\delta=\frac1{\sqrt d}$. So $1/\delta^2=d$. No proof can give a better general bound.
:::

## Common mistakes

:::trap[Easy to get wrong]
1. **Forgetting the bias input.** Without $x_0=1$, every boundary must pass through the origin.
2. **Mixing up $\theta$ and $w_0$.** They have opposite signs.
3. **Expecting it to stop on data that can't be separated.** It cycles for ever. In practice, cap the number of passes, or keep the best weights seen so far.
4. **Thinking it finds the *best* line.** It stops at the first one that works. Different starts and orders give different lines.
5. **Reading the bound as a prediction.** $1/\delta^2$ is a worst case, and you don't know $\delta$ in advance.
:::

## How it compares

| | McCulloch–Pitts | Perceptron | Sigmoid neuron (chapter 3) |
|---|---|---|---|
| Inputs | 0 or 1 | real numbers | real numbers |
| Weights | none | learned | learned |
| Output | 0 or 1 | 0 or 1 | between 0 and 1 |
| Boundary | flat | flat | flat, with a soft edge |
| Learning | none | correct each mistake | gradient descent |

:::beyond[relatives of the perceptron]
**Logistic regression** uses the same weighted sum with a sigmoid, and copes with overlapping classes. A **support vector machine** chooses the line with the *widest* margin. The perceptron only looks for *some* line.
:::

## Practice

::::practice[Try these before opening the answers]
1. Find a threshold neuron (weights and bias) for NAND.

:::answer
$w_1=w_2=-1$ and $w_0=1.5$. The scores are $1.5,\ 0.5,\ 0.5,\ -0.5$, so it outputs $1,1,1,0$.
:::

2. With $w=[1,-2,1]$ and $x=[1,2,1]$ labelled 1, is a correction needed? If so, what is the new $w$, and is the point now right?

:::answer
$w^\top x=1-4+1=-2<0$, so yes. $w_{\text{new}}=[2,0,2]$, with a score of $2+0+2=4\ge0$. Now it is right. The score rose by $\lVert x\rVert^2=6$.
:::

3. All points have length 1 and the margin is $0.1$. At most how many corrections are needed from a zero start?

:::answer
$1/\delta^2=1/0.01=100$.
:::

4. How many Boolean functions of 3 inputs are there, and how many hidden units does the general construction use?

:::answer
$2^{2^3}=256$ functions, and $2^3=8$ hidden units.
:::
::::

## In short

:::summary
- An MP neuron adds its inputs and compares the sum with a threshold.
- A perceptron adds weights, a bias and learning.
- Both cut the space with a single flat boundary.
- Add $x$ to $w$ for a missed positive, subtract it for a false positive. On separable data this always finishes.
- XOR needs a hidden layer. With $2^n$ hidden units any truth table is possible.
:::
