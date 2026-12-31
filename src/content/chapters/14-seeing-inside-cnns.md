---
n: 14
title: Seeing inside CNNs
blurb: A CNN is right 95% of the time. What does it look at, and how can it be fooled?
part: Vision
source: Lecture 13 and the CNN slides, part 2
---
## The problem

A trained CNN has millions of weights. It names the dog breed correctly, but can't tell us why. Does it look at the dog, or at the lawn that dogs often stand on? If we don't know, we can't trust it, and we can't improve it.

This chapter collects ways to look inside. They all work on a network that is **already trained**. Its weights stay fixed.

## The intuition

:::idea
There are two kinds of questions. "Which part of this picture mattered?" And "which picture would this neuron like best?" For the second one, turn training around: keep the weights, and change the picture.
:::

:::intuition[Getting to know a wine taster]
You want to know what a wine taster pays attention to. You can look through their favourite wines (top patches). You can remove one ingredient after the other and watch the score (occlusion). You can ask which small change would matter most (gradients). Or you can mix a drink, always towards a higher score (optimisation). The last one may get you something that scores 100 points, but isn't wine at all.

**Where the analogy breaks down**
- A taster can explain the choice in words. Here we only have numbers and pictures.
- You taste a few dozen wines. A network can be tested on a million pictures in a few minutes.
:::

All animations of this chapter use a real, small CNN. It was trained for this page on $10\times10$ pictures of lines, crosses and squares, and gets about 97% of new pictures right.

## Which patches excite a neuron?

The simplest method: show the network many pictures, and note for which ones a certain neuron has the highest activation. Then trace back which patch of the picture the neuron sees (its receptive field), and cut it out.

[Girshick and colleagues](https://arxiv.org/abs/1311.2524) did this for the last pooling layer of AlexNet. One neuron reacted to people, others to dog faces, flowers, digits, houses or shiny surfaces. Nobody had taught the network these ideas. It was only trained to name 1,000 classes.

## Looking at the filters

:::derive[Which input excites a neuron most?]
A neuron computes $w^\top x$. We look for the input $x$ of length 1 that makes this as large as possible. We have

$$
w^\top x=\lVert w\rVert\,\lVert x\rVert\cos\theta=\lVert w\rVert\cos\theta
$$

It is largest for $\cos\theta=1$, when $x$ points in the same direction as $w$:

$$
x=\frac w{\lVert w\rVert}
$$
:::

So the best input **looks like the weights**. We saw the same for autoencoders in chapter 8. For a filter, this means: draw its weights as a small picture, and you see what it's looking for.

::viz{name=14-filters}

This only works for the **first** layer. There, the weights belong to pixels. In later layers, they belong to feature maps, and a picture of them tells us little.

## Occlusion: hide and see

Cover a part of the picture with a grey patch, and run the network again. If the probability of the right class falls, the hidden part was important. Move the patch over the whole picture, and draw the probabilities as a map. ([Zeiler and Fergus, 2013](https://arxiv.org/abs/1311.2901))

::viz{name=14-occlusion}

In the example of the lecture, the probability of "Pomeranian" falls most when the dog's face is covered. That is good news: the network looks at the dog.

The method needs nothing but the output, so it works for any model. But it is slow, with one run per position, and the grey patch is itself something the network has never seen.

## Gradients: the influence of every pixel

How much does the neuron $h_j$ change if I change pixel $x_i$ a little? That's a derivative: $\frac{\partial h_j}{\partial x_i}$. If it is 0, the pixel has no influence. If it is large, the influence is high.

Backpropagation already does nearly all the work. In training, we stop at the first layer's weights. Now we go one step further, to the input, and draw the gradients as a picture. One backward pass is enough for all pixels.

The result is usually noisy. [Springenberg and colleagues](https://arxiv.org/abs/1412.6806) proposed a trick.

### Guided backpropagation

It changes only what happens at the ReLUs on the way back. Let $a$ be the input of the ReLU on the way forward, and $\delta$ the gradient that arrives from above.

:::formula[Three rules for passing a ReLU backwards]
$$
\begin{aligned}\text{backpropagation:}\quad&\delta\cdot[a>0]\\\text{deconvolution:}\quad&\delta\cdot[\delta>0]\\\text{guided:}\quad&\delta\cdot[a>0]\cdot[\delta>0]\end{aligned}
$$
:::

The bracket is 1 if the condition holds, and 0 otherwise. Plain backpropagation blocks the gradient where the neuron was switched off. Guided backpropagation **also** drops all negative gradients. So only paths remain in which every step has a positive influence.

::viz{name=14-gradient}

The way back through the network, layer by layer:

::viz{name=f14-gradient}

:::beyond[can we trust these maps?]
[Adebayo and colleagues (2018)](https://arxiv.org/abs/1810.03292) made a simple test: replace the trained weights by random ones. An honest map must change completely. Plain gradients passed. Guided backpropagation hardly changed, so its sharp pictures say more about the edges in the picture than about the network. [Grad-CAM](https://arxiv.org/abs/1610.02391) is a common alternative. It weights the feature maps of the last convolutional layer by their gradients, and gives a coarse map for each class.
:::

## Changing the picture

Now the second question: what does the network imagine a "dumbbell" to look like? Treat the pixels as parameters, and maximise the score. ([Simonyan and colleagues, 2013](https://arxiv.org/abs/1312.6034))

:::formula[Optimise the picture]
$$
\arg\max_I\;\big(S_c(I)-\lambda\,\Omega(I)\big)
$$
:::

| Symbol | Meaning |
|---|---|
| $I$ | the picture, the only thing that changes |
| $S_c(I)$ | the score of class $c$, **before** the softmax |
| $\Omega(I)$ | a penalty that keeps the picture natural, such as $\lVert I\rVert_2^2$ |
| $\lambda$ | the weight of the penalty |

**The algorithm**
1. Start with an empty picture.
2. Run it forward through the network.
3. Set the gradient of the scores to $[0,\dots,1,\dots,0]$, with a 1 for class $c$, and go back to the pixels.
4. Update each pixel: $i_k\leftarrow i_k+\eta\left(\frac{\partial S_c(I)}{\partial i_k}-\lambda\frac{\partial\Omega(I)}{\partial i_k}\right)$
5. Repeat from step 2.

:::wrong[the sign of the update]
The lecture writes $i_k=i_k-\eta\frac{\partial S_c(I)}{\partial i_k}$. That would make the score **smaller**. We want the maximum, so we climb: the sign must be a plus.
:::

**Why the score, and not the probability?** The probability can also grow if all other scores fall. We want to see what speaks *for* the class.

::viz{name=14-dream}

When Google tried this with a large network, its [dumbbells came with a piece of arm attached](https://research.google/blog/inceptionism-going-deeper-into-neural-networks/). In the training photos, somebody was usually lifting them. So the method also uncovers what a network has learnt wrongly. You can do the same with any neuron in any layer: use its activation in place of the class score.

All classes at once:

::viz{name=f14-dream}

## Rebuilding a picture from its features

Take a photo, and keep only the 4,096 numbers of layer fc7. How much of the photo is still in there? Look for a picture that gives the same numbers ([Mahendran and Vedaldi, 2014](https://arxiv.org/abs/1412.0035)):

$$
\min_x\;\lVert\phi(x)-\phi_0\rVert^2+\lambda\,\Omega(x)
$$

Here $\phi_0$ are the features of the photo, $\phi(x)$ those of our picture, and $\Omega$ again prefers natural pictures, for example $\lVert x\rVert_6^6$.

From the first layers, the photo returns almost perfectly. The deeper the layer, the blurrier the result. Even from fc7, you can still recognise the object, but its place and details are lost. The network keeps what it needs to name the object, and forgets the rest.

## Deep Dream

Start with a real photo and not with an empty picture. Choose a layer, and strengthen whatever is already there. For a neuron with the activation $h_{ij}$, maximise

$$
\mathscr L(I)=h_{ij}^2,\qquad i_{mn}\leftarrow i_{mn}+\eta\frac{\partial\mathscr L(I)}{\partial i_{mn}}
$$

If a cloud looks a little like a bird, the network makes it look more like a bird. In the next round it sees the bird more clearly, and strengthens it again. ImageNet contains many dogs and birds, so the pictures fill with them. ([Google, 2015](https://research.google/blog/inceptionism-going-deeper-into-neural-networks/))

Try it above: start with the picture of a cross, and raise the score of "cross".

## Deep Art: style and content

[Gatys and colleagues (2015)](https://arxiv.org/abs/1508.06576) paint a photo in the style of another picture. The new picture has to satisfy two wishes at once.

**Content.** Its feature maps should be equal to those of the photo:

$$
\mathscr L_{\text{content}}=\sum_{i,j,k}(p_{ijk}-x_{ijk})^2
$$

Here $p_{ijk}$ and $x_{ijk}$ are the activations of the photo and of the new picture.

**Style.** Style is about textures and strokes, wherever they are. Take a layer with 64 feature maps of $256\times256$. Write each map as a column of a matrix $V$ with $65{,}536$ rows and 64 columns. Then

:::formula[Gram matrix]
$$
G=V^\top V\in\mathbb R^{64\times64},\qquad G_{ab}=\sum_tV_{ta}V_{tb}
$$
:::

$G_{ab}$ is large if the filters $a$ and $b$ respond strongly at the **same places**. The sum runs over all places, so $G$ no longer knows where they were. That's what we want from a style.

$$
\mathscr L_{\text{style}}=\sum_\ell w_\ell\sum_{a,b}\big(G^\ell_{ab}-A^\ell_{ab}\big)^2
$$

$G^\ell$ and $A^\ell$ are the Gram matrices of the new picture and of the style picture in layer $\ell$.

**Together:** $\mathscr L=\alpha\,\mathscr L_{\text{content}}+\beta\,\mathscr L_{\text{style}}$. Start with noise, and follow the gradient to the pixels.

::viz{name=14-style}

The animation uses five fixed filters (four directions and brightness) and a single layer. It takes the content from the brightness only.

## Fooling a network

The same method has a dark side. Start with a photo of a bus, and maximise the score of "ostrich". After a few steps the network is sure that it sees an ostrich. For us it is still the same bus. ([Szegedy and colleagues, 2013](https://arxiv.org/abs/1312.6199)) You can even start with noise, and get pictures that look like nothing at all, but that the network names with over 99% confidence. ([Nguyen and colleagues, 2014](https://arxiv.org/abs/1412.1897))

**Why does this happen?** A picture of $227\times227$ is a point in a space with more than 50,000 dimensions. Only a tiny part of this space consists of real pictures, and the network saw only a few of them. Its decision boundaries, however, divide the **whole** space. In the empty regions, nobody ever checked its answers.

:::beyond[it is mostly a linear effect]
[Goodfellow and colleagues (2014)](https://arxiv.org/abs/1412.6572) gave a simple explanation. Change every pixel by a tiny $\epsilon$, always in the direction that raises the score: $x+\epsilon\,\text{sign}(w)$. The score of a linear unit changes by $\epsilon\sum_i|w_i|$. This sum grows with the number of pixels. In 150,000 dimensions, many invisible changes add up to a large one. In our animation, with only 100 pixels, the changes have to be much larger, and you can see them.
:::

:::slow[how can an invisible change flip a decision?]
Take a picture with $224\times224\times3=150{,}528$ numbers. Let every weight of a linear score have the size $0.01$, half of them positive. Change every number by only $\epsilon=0.01$, far too little to see.

1. **A random change.** The signs of the changes don't fit the signs of the weights. The terms of size $0.0001$ partly cancel, and the sum grows only like the square root: $0.0001\times\sqrt{150{,}528}\approx0.04$. Nothing happens.
2. **A chosen change**, with the sign of each weight. Now *all* terms are positive: $0.0001\times150{,}528\approx15$. The score is turned upside down.

The factor between the two is $\sqrt n\approx388$. So noise is harmless and an attack isn't, although every single pixel changes by the same amount. A network that survives random noise has not been shown to be safe.
:::

## Worked example

:::example[Passing a ReLU backwards]
On the way forward, a ReLU gets the nine values of $a$. On the way back, the gradients $\delta$ arrive from above.

$$
a=\begin{bmatrix}1&-1&5\\2&-5&-7\\-3&2&4\end{bmatrix}
$$

$$
\delta=\begin{bmatrix}-2&3&-1\\6&-3&1\\2&-1&3\end{bmatrix}
$$

**Forward:** negative values become 0.

$$
h=\begin{bmatrix}1&0&5\\2&0&0\\0&2&4\end{bmatrix}
$$

**Backpropagation** keeps $\delta$ where $a>0$. **Guided backpropagation** keeps of these only the positive ones.

$$
\begin{bmatrix}-2&0&-1\\6&0&0\\0&-1&3\end{bmatrix}\quad\longrightarrow\quad\begin{bmatrix}0&0&0\\6&0&0\\0&0&3\end{bmatrix}
$$
:::

## In code

```python
import numpy as np
rng = np.random.default_rng(1)
W1, W2 = rng.normal(size=(6, 16)), rng.normal(size=(3, 6))   # a small trained network, say
x = rng.random(16)                                           # a picture of 4 x 4 pixels

def scores(x):
    a = W1 @ x
    return W2 @ np.maximum(0, a), a

def saliency(x, c, guided=False):
    _, a = scores(x)
    d = W2[c].copy()                 # gradient that arrives at the ReLU
    d[a <= 0] = 0
    if guided:
        d[d < 0] = 0
    return W1.T @ d

g = saliency(x, 0)
e = np.zeros(16); e[5] = 1e-6
assert np.isclose(g[5], (scores(x + e)[0][0] - scores(x - e)[0][0]) / 2e-6, atol=1e-4)

# fool it: raise the score of another class by gradient ascent on the pixels
target = int(np.argmin(scores(x)[0]))
y = x.copy()
for _ in range(200):
    y = np.clip(y + 0.02 * saliency(y, target), 0, 1)
assert scores(y)[0][target] > scores(x)[0][target]

# the Gram matrix ignores the position
V = rng.random((50, 4))              # 50 places, 4 feature maps
assert np.allclose(V.T @ V, V[::-1].T @ V[::-1])
```

## Going deeper

:::beyond[graduate level]
This part goes further than the notes and the lectures. It uses more maths, and you can skip it on a first reading. Each result is proved here, or its source is linked. The code at the end checks the main results with numbers.
:::

Which explanation of a decision is the *right* one? Which small change fools a network most? Both questions have mathematical answers, if you first say exactly what you want.

### Why a gradient can be zero at an important pixel

**The idea.** The gradient asks: what happens if I change this pixel a *little*? But the network may already be so sure that a little changes nothing. Then the gradient is 0, although without the pixel the decision would be different.

Take $F(x)=1-\text{ReLU}(1-x)$ at $x=2$. The function rises from 0 to 1 and stays there. The gradient at $x=2$ is 0. Yet the input clearly made the difference between $F(0)=0$ and $F(2)=1$.

[Sundararajan and colleagues (2017)](https://arxiv.org/abs/1703.01365) don't look at one point. They walk from a neutral picture $x'$ (for example a black one) to the real $x$, and collect the gradients on the way:

:::formula[Integrated gradients]
$$
\begin{aligned}&\text{IG}_i(x)\\&\quad =(x_i-x_i')\int_0^1\frac{\partial F}{\partial x_i}\big(x'+s(x-x')\big)\,ds\end{aligned}
$$
:::

:::derive[The contributions add up exactly]
Let $\phi(s)=F(x'+s(x-x'))$. By the chain rule, $\phi'(s)=\sum_i(x_i-x_i')\,\partial_iF$. Integrate from 0 to 1:

$$
\begin{aligned}\sum_i\text{IG}_i(x)&=\int_0^1\phi'(s)\,ds\\&=F(x)-F(x')\qquad\blacksquare\end{aligned}
$$

This property is called **completeness**. Nothing is lost, and nothing is counted twice. For the example above, $\text{IG}=(2-0)\cdot\frac12=1$: the slope is 1 on the first half of the way.
:::

::viz{name=d14-path}

The weak point is the baseline $x'$. A black baseline gives black pixels no credit, even where black matters. There is no neutral picture for all purposes.

### Fair shares: Shapley values

**The idea.** Treat pixels as players who earn the score together. How should they divide it fairly? Game theory answered this in 1953.

Let $v(S)$ be the score if only the features in $S$ are known. Let the features arrive one after another, in random order, and give each one the increase that it causes. The average over all orders is the **Shapley value**:

$$
\phi_i=\sum_{S\not\ni i}\frac{\lvert S\rvert!\,(n-\lvert S\rvert-1)!}{n!}\big[v(S\cup\{i\})-v(S)\big]
$$

It is the *only* rule with four properties. The shares add up to the total. Equal players get equal shares. A player who never changes anything gets nothing. And for the sum of two games, the shares add up.

The price: $2^n$ subsets. For 100,000 pixels that is hopeless, so one samples orders or groups pixels into regions ([Lundberg and Lee, 2017](https://arxiv.org/abs/1705.07874)). And there is a hidden choice again: what does it mean that a pixel is "unknown"? Grey, blurred, or drawn from other pictures? Each gives different values.

### The worst small change: a duality of norms

:::derive[The best attack on a linear score]
Let the score be $w^\top x$ and the change $\delta$ limited by $\lvert\delta_i\rvert\le\epsilon$ for every pixel. Then

$$
w^\top\delta=\sum_iw_i\delta_i\le\epsilon\sum_i\lvert w_i\rvert=\epsilon\,\lVert w\rVert_1
$$

with equality for $\delta=\epsilon\,\text{sign}(w)$. If instead the total length is limited, $\lVert\delta\rVert_2\le\epsilon$, the best is $\delta=\epsilon\frac w{\lVert w\rVert_2}$, with the effect $\epsilon\lVert w\rVert_2$.
:::

In general, an attack limited in one norm gains $\epsilon$ times the **dual norm** of the gradient. That is the *fast gradient sign method* seen from above. It also explains the role of the dimension. If all $\lvert w_i\rvert$ are about equal, then $\lVert w\rVert_1\approx\sqrt n\,\lVert w\rVert_2$. With $n=150{,}000$ that is a factor of 390.

**Distance to the boundary.** For a linear classifier with score $w^\top x+b$, the smallest change that flips the decision has the length $\frac{\lvert w^\top x+b\rvert}{\lVert w\rVert_2}$. For a deep network, repeat this with a new linear approximation at each step.

**Defence.** Train against the worst case ([Madry and colleagues, 2017](https://arxiv.org/abs/1706.06083)):

$$
\min_\theta\;\mathbb E_{(x,y)}\Big[\max_{\lVert\delta\rVert_\infty\le\epsilon}\mathscr L(\theta;x+\delta,y)\Big]
$$

For a linear classifier with labels $\pm1$ and loss $\ell(\text{margin})$ the inner problem is already solved: the margin $y\,w^\top x$ falls by $\epsilon\lVert w\rVert_1$. So adversarial training is ordinary training with a penalty on the L1 norm *inside* the loss. It asks for a safety distance, and pays with some accuracy on clean pictures.

### A guarantee instead of a hope

Defences were often broken a few weeks later. A better goal is a **proof** that no small change can flip the answer. Surprisingly, noise delivers one ([Cohen and colleagues, 2019](https://arxiv.org/abs/1902.02918)).

Build a new classifier $g$ from any network $f$: add Gaussian noise of strength $\sigma$ to the picture many times, and take the most frequent answer. Let $p>\frac12$ be the share of the winner.

:::derive[How far can the picture move?]
What is the worst network $f$ that still says "bus" in a share $p$ of the noisy pictures? The one that loses its answers fastest if we move by $\delta$. By a classic result of statistics (the Neyman–Pearson lemma), that is a half-space: say "bus" on one side of a plane perpendicular to $\delta$.

For a half-space we can calculate. It has the share $p$ if the plane lies $\sigma\,\Phi^{-1}(p)$ away from $x$, where $\Phi$ is the distribution function of the normal distribution. After a move by $\lVert\delta\rVert$ towards the plane, the share is

$$
\Phi\Big(\Phi^{-1}(p)-\frac{\lVert\delta\rVert}\sigma\Big)
$$

It stays above $\frac12$ as long as

$$
\lVert\delta\rVert_2<\sigma\,\Phi^{-1}(p)
$$
:::

For $p=0.9$ and $\sigma=0.5$, *no* attack with a length below 0.64 can succeed, however clever. The guarantee holds for any network, without looking inside. Its price is accuracy, because the network must work on noisy pictures.

### What does the Gram matrix measure?

**The idea.** Treat the feature vectors at all positions as a cloud of points. Matching Gram matrices means matching the second moments of two clouds.

:::derive[Style loss compares distributions]
Let $x_t$ and $y_t$ be the rows of $V$ for the new picture and the style picture. With $G=\sum_tx_tx_t^\top$ and $A=\sum_ty_ty_t^\top$,

$$
\begin{aligned}\lVert G-A\rVert_F^2={}&\sum_{t,u}(x_t^\top x_u)^2+\sum_{t,u}(y_t^\top y_u)^2\\&-2\sum_{t,u}(x_t^\top y_u)^2\end{aligned}
$$

because $\text{tr}(xx^\top yy^\top)=(x^\top y)^2$. This is the **maximum mean discrepancy**, a general distance between two samples, with the kernel $k(x,y)=(x^\top y)^2$.
:::

So style transfer compares *distributions of features*, and forgets the positions ([Li and colleagues, 2017](https://arxiv.org/abs/1701.01036)). Other kernels, or simply matching the mean and variance of each channel, give styles too.

```python
import numpy as np
from math import factorial
from itertools import combinations
rng = np.random.default_rng(0)
W1, W2 = rng.normal(size=(12, 6)), rng.normal(size=12)
F = lambda x: W2 @ np.maximum(0, W1 @ x)
dF = lambda x: W1.T @ (W2 * (W1 @ x > 0))
x, base = rng.normal(size=6), np.zeros(6)
s = (np.arange(20000) + 0.5) / 20000
IG = (x - base) * np.mean([dF(base + a * (x - base)) for a in s], axis=0)
assert np.isclose(IG.sum(), F(x) - F(base), atol=1e-3)     # completeness

def shapley(v, n):
    out = np.zeros(n)
    for i in range(n):
        for r in range(n):
            for S in combinations([j for j in range(n) if j != i], r):
                out[i] += factorial(r) * factorial(n - r - 1) / factorial(n) * (v(S + (i,)) - v(S))
    return out
v = lambda S: F(np.array([x[j] if j in S else 0 for j in range(6)]))
assert np.isclose(shapley(v, 6).sum(), F(x) - F(base))     # the shares add up, too

w, e = rng.normal(size=6), 0.1                             # the sign attack is the best one
assert all(w @ rng.uniform(-e, e, 6) <= e * np.abs(w).sum() for _ in range(1000))
```

:::answer[Prove it yourself: what do integrated gradients and Shapley give for F = x₁x₂ at (1, 1) with baseline 0?]
*Integrated gradients:* on the path, $\partial_1F=x_2=s$, so $\text{IG}_1=\int_0^1s\,ds=\frac12$, and the same for the other. *Shapley:* $v(\{1\})=v(\{2\})=0$ and $v(\{1,2\})=1$. Whoever comes second gets everything, so each gets $\frac12$ on average. Here they agree. For $F=\min(x_1,x_2)$ at $(1,2)$ they don't: IG gives $(1,0)$, because $x_1$ is the smaller one along the whole path, and Shapley gives $(\frac12,\frac12)$.
:::

## Common mistakes

:::trap[Easy to get wrong]
- **Descending where you should climb.** Dream, class pictures and fooling all *maximise*: plus the gradient.
- **Changing the weights.** In this chapter, only the picture changes.
- **Reading the gradient as importance.** It says what a *small change* of the pixel would do, not how much the pixel contributed.
- **Computing $VV^\top$ in place of $V^\top V$.** With places as rows, the Gram matrix has the size filters × filters.
- **Drawing the filters of deeper layers.** They act on feature maps, not on pixels.
:::

## How it compares

| Method | Answers | Needs | Weakness |
|---|---|---|---|
| Top patches | what excites a neuron? | many pictures | you interpret them yourself |
| Occlusion | which part matters here? | only the output | slow |
| Gradients | which pixels matter here? | one backward pass | noisy |
| Guided backpropagation | the same, with sharper maps | one backward pass | not faithful to the network |
| Optimised pictures | what does a class look like? | many passes | unnatural without a penalty |

## Practice

::::practice[Try these before opening the answers]
1. A filter has the weights $[3,0,-4]$. Which input of length 1 excites it most, and how strongly?

:::answer
$x=[0.6,0,-0.8]$. The response is $\lVert w\rVert=5$.
:::

2. A picture of $224\times224$ is covered with a patch of $32\times32$, moved in steps of 16. How many runs of the network does this take?

:::answer
$\left(\frac{224-32}{16}+1\right)^2=13^2=169$. A gradient map takes a single forward and backward pass.
:::

3. Two feature maps have the values $[1,0,2]$ and $[0,3,1]$ at three places. Compute the Gram matrix.

:::answer
$G=\begin{bmatrix}5&2\\2&10\end{bmatrix}$. For the entry off the diagonal: $1\cdot0+0\cdot3+2\cdot1=2$.
:::

4. A linear classifier has 10,000 weights, each $\pm0.01$. By how much can you raise its score if no pixel may change by more than 0.02?

:::answer
$0.02\times10{,}000\times0.01=2$. That can be enough to turn the decision around, although no single pixel changes visibly.
:::
::::

## In short

:::summary
- In the first layer, a filter's weights are a picture of what it looks for.
- Occlusion and gradients show which parts of a picture matter for the decision.
- Guided backpropagation drops negative gradients. Its maps are sharper, but less faithful.
- Keep the weights and optimise the pixels: this gives class pictures, reconstructions, Deep Dream, style transfer and fooling pictures.
- Style is captured by the Gram matrix $V^\top V$, which knows which filters fire together, but not where.
- Networks can be fooled by tiny changes, because they also decide about regions where they never saw data.
:::
