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
