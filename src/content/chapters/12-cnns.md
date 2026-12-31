---
n: 12
title: Convolutional networks
blurb: A picture has thousands of pixels. How can a network read it without a weight for each one?
part: Vision
source: Lecture 11 and the CNN slides, part 1
---
## The problem

Take a small colour picture of $224\times224$ pixels. It has $224\times224\times3=150{,}528$ numbers. A dense layer with only 1,000 units on top of it needs 150 million weights.

That isn't only expensive. It is also a strange way to look at a picture:
- Every unit looks at all pixels at once, although an edge or an eye is something **local**.
- A cat learnt in the top left corner has to be learnt again for the bottom right corner, because other weights are in charge there.

Before deep learning, people solved this by hand. They designed detectors for edges and corners (such as SIFT and HOG), and trained only a classifier on top. The question of this chapter is: **can the detectors be learnt too?**

## The intuition

:::idea
Take a small window with a few weights and slide it over the whole picture. At every position it asks the same question, such as "is there a vertical edge here?" The answers form a new picture. Learn the weights by backpropagation.
:::

:::intuition[A stamp-sized magnifying glass]
You search a big map for churches. You move a magnifying glass over it, line by line, and compare what you see with a small drawing of the church symbol. You don't need a new drawing for each corner of the map. At the end you have a second map that shows where the symbols are.

**Where the analogy breaks down**
- You answer "yes" or "no". A filter returns a number that says how well the patch matches.
- You know the symbol in advance. The network has to find out by itself which small patterns are useful.
- Later layers don't look at the map again. They look at the maps of answers from the layer before.
:::

## From averages to convolution

We follow a plane with a laser. Its position is measured at regular times, but the measurements $x_t$ are noisy. A weighted average of the last few values is better, with more weight on recent ones:

$$
s_t=\sum_{a=0}^{6}x_{t-a}\,w_{-a}
$$

The vector $w$ is called the **filter** or **kernel**. We slide it along the signal. This operation is a **convolution**, written $s=x*w$.

:::wrong[the lecture's running average]
With the lecture's seven weights and twelve measurements, the six averages are 1.81, 1.97, 2.11, 2.27, 2.41 and 2.57. The lecture shows 2.16, 2.28 and 2.42 for the last three.
:::

### In two dimensions

A picture $I$ needs a kernel $K$ with rows and columns, for example $3\times3$. Put it on a patch, multiply each pixel by the weight above it, and add everything up:

:::formula[2-D convolution, as used in deep learning]
$$
S_{ij}=\sum_{a=0}^{m-1}\sum_{b=0}^{n-1}I_{i+a,\,j+b}\,K_{a,b}
$$
:::

| Symbol | Meaning |
|---|---|
| $I$ | the picture |
| $K$ | the kernel with $m$ rows and $n$ columns |
| $S$ | the result, called a **feature map** |

::viz{name=12-conv}

Three classic kernels, for you to try:
- **Blur:** all nine weights equal. Each pixel becomes the average of its neighbours.
- **Sharpen:** 5 in the middle, −1 on the four sides. It exaggerates the difference to the neighbours.
- **Edges:** −8 in the middle, 1 all around. On an even area, the sum is $8-8=0$. Only changes leave a trace.

:::note[Is it really a convolution?]
In mathematics, a convolution uses $I_{i-a,j-b}$. It flips the kernel first. Without flipping, the operation is called **cross-correlation**. Deep learning libraries don't flip, but still say convolution. For learning it makes no difference: the network simply learns the flipped weights.
:::

What happens in a whole network? This small one was trained on simple shapes:

::viz{name=f12-cnn}

### Colour pictures and many filters

A colour picture has a depth of 3. The filter always reaches through the **whole depth**, so a $5\times5$ filter has $5\times5\times3$ weights. It only slides in two directions, so its output is one flat feature map. Use $K$ filters, and you get $K$ feature maps. They are stacked and form the input of the next layer.

::viz{name=f12-rgb}

## The size of the output

| Symbol | Meaning |
|---|---|
| $W_1,H_1,D_1$ | width, height and depth of the input |
| $F$ | width and height of the filters |
| $K$ | number of filters |
| $P$ | **padding**: rows and columns of zeros added on each side |
| $S$ | **stride**: how far the window moves each time |

:::derive[The formula]
The window has the width $F$. Its left edge can start at the positions $0,1,\dots,W_1-F$. That is $W_1-F+1$ positions.

Padding makes the picture wider by $P$ on both sides: $W_1-F+2P+1$.

With stride $S$, we only use every $S$-th position. The largest start is $W_1-F+2P$, so

$$
W_2=\left\lfloor\frac{W_1-F+2P}{S}\right\rfloor+1
$$

The height works the same way. The depth of the output is $D_2=K$.
:::

To keep the size with stride 1, use $P=\frac{F-1}2$: for $3\times3$ filters, one row of zeros.

:::formula[Number of parameters of a convolutional layer]
$$
\underbrace{(F\cdot F\cdot D_1)\cdot K}_{\text{weights}}+\underbrace{K}_{\text{biases}}
$$
:::

The size of the picture doesn't appear in it. That's the whole point.

## Why this is still a neural network

Write all pixels of the picture in a long column. Each number of the feature map is then a unit that is connected to only a few of them. So a convolutional layer is a dense layer with two restrictions:

1. **Sparse connections.** Each unit sees only a small patch. This isn't as limiting as it looks: two distant pixels don't meet in the first layer, but the patches grow from layer to layer, and later units see both of them indirectly.
2. **Weight sharing.** All units of one feature map use the same weights. An edge detector that is useful at the top is also useful at the bottom.

Everything else stays the same, including backpropagation. The only new thing: a shared weight gets the **sum** of the gradients from all positions where it was used.

:::intuition[The receptive field]
The receptive field of a unit is the part of the picture that can influence it. A $3\times3$ filter sees $3\times3$ pixels. A second $3\times3$ layer on top sees $5\times5$, a third one $7\times7$. Strides and pooling make it grow much faster.
:::

:::slow[a convolution is a matrix with repeated numbers]
Take an input of 5 numbers, $x=(2,4,4,1,0)$, and the filter $(1,0,-1)$.

1. **Slide it.** $2-4=-2$, then $4-1=3$, then $4-0=4$. The output is $(-2,3,4)$.
2. **Write the same as a matrix:**

$$
\begin{bmatrix}1&0&-1&0&0\\0&1&0&-1&0\\0&0&1&0&-1\end{bmatrix}\begin{bmatrix}2\\4\\4\\1\\0\end{bmatrix}=\begin{bmatrix}-2\\3\\4\end{bmatrix}
$$

3. **Compare with a fully connected layer.** That would have 15 free numbers here. The convolution fixes 6 of them at zero (*sparse connections*) and lets the other 9 share just 3 values (*shared weights*).
4. **The way back** multiplies by the transpose. Look at column 3: input 3 sends its value to all three outputs, so its gradient is a sum of three parts. And because each weight appears in three rows, its gradient is a sum over three positions.

So everything from chapter 4 still holds. Nothing new has to be derived.
:::

### Pooling

A pooling layer makes the feature maps smaller. **Max pooling** keeps the largest value in each window, **average pooling** the mean. It works on each map separately and has nothing to learn. The usual choice is a $2\times2$ window with stride 2. A small shift of the pattern then often leaves the output unchanged.

A classic CNN alternates convolution (with ReLU) and pooling, and ends with a few dense layers.

::viz{name=f12-pool}

## Famous networks

ImageNet is a collection of labelled photos. In a yearly competition, a system had to name the object, and was allowed five guesses. The error of the winners tells the story:

| Year | Winner or best known | Layers | Top-5 error |
|---|---|---|---|
| 2010 | hand-made features | shallow | 28.2% |
| 2011 | hand-made features | shallow | 25.8% |
| 2012 | AlexNet | 8 | 16.4% |
| 2013 | ZFNet | 8 | 11.7% |
| 2014 | VGG | 19 | 7.3% |
| 2014 | GoogLeNet | 22 | 6.7% |
| 2015 | ResNet | 152 | 3.57% |

::viz{name=12-sizes}

**LeNet-5** read handwritten digits in the 1990s. Two rounds of convolution and pooling, then three dense layers. Note where the parameters are: over 95% of them sit in the dense layers.

**[AlexNet](https://proceedings.neurips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html)** (2012) used the same plan on a larger scale, with ReLU, dropout and training on GPUs.

:::wrong[AlexNet with 27.55M parameters]
The lecture leaves out AlexNet's padding, so its last feature map is only $2\times2$. The sizes on the slide give 28.8 million weights. With padding, the last map is $6\times6$, and the network has 62 million. The published figure is 60 million. It is slightly lower because some layers were split into two groups. Compare both versions in the calculator.
:::

**[ZFNet](https://arxiv.org/abs/1311.2901)** (2013) kept the plan of AlexNet. Its authors looked inside the network (chapter 14) and found that the first filters, $11\times11$ with stride 4, were too coarse. They used $7\times7$ with stride 2.

**[VGG](https://arxiv.org/abs/1409.1556)** (2014) uses only $3\times3$ filters.

:::derive[Why three small filters beat a large one]
Three layers with $3\times3$ filters see $7\times7$ pixels, just like one layer with $7\times7$ filters. Let input and output have $D$ channels each:

$$
\begin{aligned}\text{three small:}\;&3\cdot(3\cdot3\cdot D)\,D=27D^2\\\text{one large:}\;&(7\cdot7\cdot D)\,D=49D^2\end{aligned}
$$

So the small ones need 45% fewer weights. And they have three ReLUs in between, not one.
:::

VGG-16 has 138 million parameters. The first dense layer alone has 102.8 million.

Fly through them and watch the volumes get smaller and deeper:

::viz{name=f12-zoo}

### GoogLeNet: several filter sizes at once

Which filter size is best: 1, 3 or 5? Or pooling? [GoogLeNet](https://arxiv.org/abs/1409.4842) takes all of them and stacks the results. This is called an **inception module**. Done naively, it is very expensive. The trick is a **$1\times1$ convolution**.

A $1\times1$ filter looks at a single position, but through all channels. So it computes a weighted sum of the channels. With fewer filters than input channels, it makes the stack thinner. Then the expensive $5\times5$ filters have less to do.

The second trick is at the end. A dense layer on top of $7\times7\times1024$ values would need $7\cdot7\cdot1024\cdot1000\approx50$ million weights. GoogLeNet first takes the average of each feature map. That leaves 1,024 numbers, and only one million weights.

::viz{name=f12-inception}

### ResNet: help for very deep networks

Take a network that works well, and add a few layers. The deeper network can't be worse, can it? It could copy the old one, and let the new layers do nothing (compute the **identity**, $H(x)=x$).

In practice, deeper plain networks were worse, **even on the training data**. So this isn't overfitting. It is just hard for a stack of layers to learn "do nothing".

[ResNet](https://arxiv.org/abs/1512.03385) makes this easy. Add the input to the output of two layers:

:::formula[Residual block]
$$
H(x)=F(x)+x
$$
:::

The layers only have to learn the difference $F(x)=H(x)-x$, the **residual**. For the identity, they just set their weights to zero.

:::derive[What happens to the gradient]
$$
\frac{\partial\mathscr L}{\partial x}=\frac{\partial\mathscr L}{\partial H}\left(\frac{\partial F}{\partial x}+I\right)
$$

Even if $\frac{\partial F}{\partial x}$ is tiny, the $I$ remains. The gradient has a direct way back through all blocks. (The original block applies one more ReLU after the addition, which can block a part of it.)
:::

::viz{name=12-residual}

Set the number of blocks to 3, and both networks learn. With 10, the plain one doesn't move, because the gradient of the first block is thousands of times smaller than that of the last one.

Follow the signal forward and the gradient back:

::viz{name=f12-residual}

ResNet's recipe: batch norm after every convolution, He initialisation, SGD with momentum 0.9, mini-batches of 256, a learning rate of 0.1 that is divided by 10 when the error stops falling, weight decay of 0.0001, and no dropout.

:::beyond[U-Net: a label for every pixel]
Sometimes we want a map, not a word: which pixels belong to the tumour? [U-Net](https://arxiv.org/abs/1505.04597) (2015) first shrinks the picture, as every CNN does, to find out **what** is there. Then it enlarges the maps again. At each size, it glues on the feature maps from the way down, which still know **where** things were.
:::

:::beyond[Vision Transformers]
The [Vision Transformer](https://arxiv.org/abs/2010.11929) (2020) cuts a picture into patches of $16\times16$ pixels and treats them like the words of a sentence (chapter 18). It has no built-in idea of neighbourhood. So the authors found it weaker than ResNets on mid-sized datasets, but better after pre-training on 14 to 300 million pictures.
:::

## Worked example

:::example[Sizes and costs by hand]
**First layer of AlexNet.** Input $227\times227\times3$, 96 filters of $11\times11$, stride 4, no padding.

- Output width: $\frac{227-11}4+1=55$, so $55\times55\times96$
- Weights: $11\cdot11\cdot3\cdot96=34{,}848$, plus 96 biases

**The value of $1\times1$ filters.** The input is $28\times28\times192$, and we want 32 filters of $5\times5$ (with padding).

- Directly: $28\cdot28\cdot32\cdot(5\cdot5\cdot192)=120.4$ million multiplications
- First 16 filters of $1\times1$: $28\cdot28\cdot16\cdot192=2.4$ million. Then $5\times5$ on 16 channels: $28\cdot28\cdot32\cdot(5\cdot5\cdot16)=10.0$ million. Together 12.4 million, **a tenth of the cost**.
:::

## In code

```python
import numpy as np

def conv2d(x, K, b, stride=1, pad=0):
    """x: depth, height, width.  K: filters, depth, F, F."""
    x = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    n, _, F, _ = K.shape
    h = (x.shape[1] - F) // stride + 1
    w = (x.shape[2] - F) // stride + 1
    out = np.zeros((n, h, w))
    for i in range(h):
        for j in range(w):
            patch = x[:, i*stride:i*stride+F, j*stride:j*stride+F]
            out[:, i, j] = np.tensordot(K, patch, axes=3) + b
    return out

def conv_back(x, K, d):
    """Gradient of the weights for stride 1, no padding. d = dL/d(output)."""
    g, F = np.zeros_like(K), K.shape[2]
    for i in range(d.shape[1]):
        for j in range(d.shape[2]):              # a sum over all positions
            g += np.multiply.outer(d[:, i, j], x[:, i:i+F, j:j+F])
    return g

rng = np.random.default_rng(0)
x, K, b = rng.normal(size=(3, 9, 9)), rng.normal(size=(4, 3, 3, 3)), np.zeros(4)
assert conv2d(x, K, b).shape == (4, 7, 7)
assert conv2d(x, K, b, pad=1).shape == (4, 9, 9)
assert conv2d(x, K, b, stride=2).shape == (4, 4, 4)

# compare with a numerical slope, for the loss "half the sum of squares"
g = conv_back(x, K, conv2d(x, K, b))
E = np.zeros_like(K); E[1, 2, 0, 1] = 1e-5
L = lambda K: 0.5 * np.sum(conv2d(x, K, b) ** 2)
assert np.isclose(g[1, 2, 0, 1], (L(K + E) - L(K - E)) / 2e-5)
```

## Going deeper

:::beyond[graduate level]
This part goes further than the notes and the lectures. It uses more maths, and you can skip it on a first reading. Each result is proved here, or its source is linked. The code at the end checks the main results with numbers.
:::

Why exactly convolution? What does a filter do to an image, seen as waves? How much of its receptive field does a unit really use? And why does a sum in a ResNet change everything?

### Convolution is the only choice

**The idea.** We want this: if the picture moves, the feature map moves with it, and nothing else changes. This property is called **translation equivariance**. Ask for it, together with linearity, and there is no freedom left. The layer *must* be a convolution.

:::derive[From symmetry to weight sharing]
Take a signal with $n$ values on a ring, so that shifting is always possible. Let $T$ shift by one place: $(Tx)_i=x_{i-1}$. Let the layer be any matrix $A$. Equivariance means

$$
A\,T=T\,A
$$

Compare the entries. $(AT)_{ij}=A_{i,j+1}$ and $(TA)_{ij}=A_{i-1,j}$. So $A_{i,j+1}=A_{i-1,j}$, or

$$
A_{i+1,j+1}=A_{ij}
$$

Along each diagonal, all entries are equal. So $A_{ij}$ depends only on $i-j$: there is one vector $w$ with $A_{ij}=w_{i-j}$, and

$$
(Ax)_i=\sum_jw_{i-j}\,x_j
$$

That is a convolution. The other direction is clear: every convolution commutes with shifts. $\blacksquare$
:::

So weight sharing isn't a trick for saving memory. It is what the symmetry of the problem demands. The recipe works for other symmetries, too. Ask for equivariance under rotations, and you get other forms of sharing. Ask for equivariance under *reordering* the inputs, and you arrive at self-attention without position vectors (chapter 18).

Two limits. Pooling and strides break the symmetry: a shift by one pixel can change the result. And padding with zeros tells the network where the edge is, so real CNNs do know something about positions.

### What a filter does to waves

**The idea.** Send a pure wave into a convolution, and the same wave comes out, only stronger or weaker and shifted. So waves are the eigenvectors of every convolution, and a filter is fully described by one factor per frequency.

:::derive[Waves are eigenvectors]
Let $x_j=e^{i\omega j}$. Then

$$
\begin{aligned}(w*x)_i&=\sum_aw_a\,e^{i\omega(i-a)}\\&=\underbrace{\Big(\sum_aw_ae^{-i\omega a}\Big)}_{\hat w(\omega)}e^{i\omega i}\end{aligned}
$$

So $x$ is an eigenvector with the eigenvalue $\hat w(\omega)$, the Fourier transform of the filter.
:::

**Examples** in one dimension:
- Blur $\frac13(1,1,1)$: $\hat w=\frac13(1+2\cos\omega)$. It is 1 for slow waves and $-\frac13$ for the fastest. It lets slow waves pass.
- Edge filter $(1,-2,1)$: $\hat w=2\cos\omega-2$. It is 0 for a constant area and $-4$ for the fastest wave. It lets fast waves pass.

Three consequences. All convolutions share the same eigenvectors, so on a ring they commute. The largest factor $\max_\omega\lvert\hat w(\omega)\rvert$ is the largest singular value of the layer, which matters for exploding signals. And with **stride 2** every second value is thrown away. Then waves faster than $\omega=\frac\pi2$ can't be told apart from slower ones: they appear as false patterns. This is called **aliasing**. [Zhang (2019)](https://arxiv.org/abs/1904.11486) blurs before each stride and gets networks that react more calmly to shifts.

### The receptive field is mostly unused

**The idea.** A unit after twenty $3\times3$ layers sees $41\times41$ pixels in theory. But the pixel in the middle reaches it along millions of paths, the corner pixel along just one. So the influence is a bell curve, much narrower than the theoretical field.

:::derive[Count the paths with the central limit theorem]
Take a linear network in one dimension with equal weights, filter width $k$ and $n$ layers. The influence of a pixel at distance $d$ is the share of paths that end at $d$. A path is a sum of $n$ independent steps, each uniform on $-\frac{k-1}2,\dots,\frac{k-1}2$. Such a step has the variance $\frac{k^2-1}{12}$. For many layers the sum is nearly normal, with standard deviation

$$
\text{sd}=\sqrt{\frac{n(k^2-1)}{12}}
$$

The theoretical radius is $\frac{n(k-1)}2$. So the share that is really used falls like $\frac1{\sqrt n}$.
:::

For $k=3$ and $n=20$ the radius is 20 pixels, but the standard deviation only 3.7. [Luo and colleagues (2017)](https://arxiv.org/abs/1701.04128) measured this in real networks. They also found that training widens the field. Strides, pooling and dilated filters widen it much faster than depth alone.

::viz{name=d12-field}

### The way back through a convolution

Write a convolution as a matrix, $y=Cx$. Then the gradient goes back as $\nabla_x=C^\top\nabla_y$. Multiplying by $C^\top$ spreads each output value over the patch it came from, with the filter as weights. This operation is used on its own to *enlarge* maps, as the **transposed convolution** in U-Net and DCGAN (chapter 25). Its size is the formula of this chapter turned round:

$$
W_1=(W_2-1)\,S-2P+F
$$

It isn't an inverse. It has the shape of one, but $C^\top C\ne I$. If $F$ isn't a multiple of $S$, some pixels get more contributions than others, which shows as a chessboard pattern.

### ResNet: many short networks, or one long flow

Two views explain why shortcuts work so well.

**View 1: a crowd of paths.** Multiply out three blocks without their non-linearities:

$$
\begin{aligned}&(I+F_3)(I+F_2)(I+F_1)\\&\quad =I+F_1+F_2+F_3+F_2F_1+\dots\end{aligned}
$$

With $L$ blocks there are $2^L$ paths, and $\binom Lj$ of them pass through $j$ blocks. The typical path has length $L/2$. But long paths carry tiny gradients. [Veit and colleagues (2016)](https://arxiv.org/abs/1605.06431) measured a ResNet with 54 blocks, and nearly all of the gradient came from paths with 5 to 17 blocks. Deleting a single block hardly hurt. In VGG, deleting one layer destroys the network. So a ResNet behaves a little like an ensemble of shallower networks.

**View 2: a flow.** Read $h_{l+1}=h_l+F(h_l)$ as a small step in time:

$$
\begin{aligned}&\frac{h(t+\Delta)-h(t)}\Delta=f(h(t),t)\\&\longrightarrow\quad\dot h=f(h,t)\end{aligned}
$$

A ResNet is Euler's method for a differential equation. With infinitely many thin layers you get a **neural ODE** ([Chen and colleagues, 2018](https://arxiv.org/abs/1806.07366)). A solver chooses the number of steps, and the gradient comes from the adjoint method of chapter 4, which here runs backwards in time and needs no stored activations. One consequence: solutions of such an equation never cross, so a flow can't turn a disc inside out unless it is given additional dimensions.

```python
import numpy as np
rng = np.random.default_rng(0)
n = 16; w = rng.normal(size=n)
A = np.array([[w[(i - j) % n] for j in range(n)] for i in range(n)])
T = np.roll(np.eye(n), 1, axis=0)
assert np.allclose(A @ T, T @ A)                           # moves with the input
for k in range(n):                                         # waves are eigenvectors
    x = np.exp(2j * np.pi * k * np.arange(n) / n)
    assert np.allclose(A @ x, np.fft.fft(w)[k] * x)
assert np.isclose(np.linalg.norm(A, 2), np.abs(np.fft.fft(w)).max())

k, layers, f = 3, 20, np.ones(1)                           # effective receptive field
for _ in range(layers): f = np.convolve(f, np.ones(k) / k)
d = np.arange(len(f)) - len(f) // 2
print(len(f), round(np.sqrt(f @ d**2), 2))                 # 41 wide, but a spread of only 3.65
assert np.isclose(f @ d**2, layers * (k**2 - 1) / 12) and f[np.abs(d) <= 8].sum() > 0.97
```

:::answer[Prove it yourself: can a linear equivariant layer map to a single number without losing the position?]
Let the output be *invariant*: $a^\top Tx=a^\top x$ for all $x$. Then $a_{j+1}=a_j$, so all weights are equal, and the only invariant linear map is the sum (or the average). It keeps nothing of the position, and also nothing of the arrangement. That is **global average pooling**, as in GoogLeNet. So everything about shape has to be recognised *before* it, by equivariant and non-linear layers.
:::

## Common mistakes

:::trap[Easy to get wrong]
- **Forgetting the depth when counting weights.** A "$3\times3$ filter" on 256 channels has 2,304 weights.
- **Confusing channels and filters.** The number of filters becomes the number of channels of the next layer.
- **Thinking that CNNs ignore position.** A shifted input gives a shifted feature map (*equivariance*). Only pooling makes the output insensitive to small shifts, and only roughly (*invariance*).
- **Giving pooling layers parameters.** They have none.
- **Explaining ResNet with overfitting.** The plain deep network was worse on the training data too.
- **Sizes that don't fit.** For $F(x)+x$, both need the same shape. Otherwise the shortcut needs a $1\times1$ convolution.
:::

## How it compares

| | Dense layer | Convolutional layer |
|---|---|---|
| Each unit sees | everything | a small patch |
| Weights | different for each unit | shared by all positions |
| Number of weights | grows with the picture | doesn't depend on its size |
| Assumes | nothing | neighbours belong together, place doesn't matter |

| | Key idea | Parameters |
|---|---|---|
| AlexNet | it works at scale | 60 million |
| VGG-16 | only $3\times3$ filters | 138 million |
| GoogLeNet | parallel filters, $1\times1$ filters, no large dense layer | far fewer |
| ResNet | shortcuts | depth no longer hurts |

## Practice

::::practice[Try these before opening the answers]
1. The input is $64\times64\times16$. You use 32 filters of $5\times5$ with stride 2 and padding 2. What are the output size and the number of parameters?

:::answer
$\lfloor(64-5+4)/2\rfloor+1=31+1=32$, so $32\times32\times32$. Weights: $5\cdot5\cdot16\cdot32=12{,}800$, plus 32 biases: 12,832.
:::

2. How large is the receptive field after four layers of $3\times3$ filters with stride 1?

:::answer
Each layer adds 2: $3,5,7,9$. So $9\times9$.
:::

3. Apply the edge kernel ($-8$ in the middle, 1 around) to a patch where all pixels are 0.6, except the middle, which is 1.

:::answer
$8\times0.6-8\times1=-3.2$. If the middle were also 0.6, the result would be 0.
:::

4. Why does LeNet's first layer have 156 parameters, and not 150?

:::answer
6 filters with $5\cdot5\cdot1=25$ weights each make 150. In addition, each filter has one bias.
:::
::::

## In short

:::summary
- A filter slides over the picture and computes a weighted sum of each patch. The results form a feature map.
- Output size: $\lfloor(W-F+2P)/S\rfloor+1$. The depth equals the number of filters.
- CNNs are dense networks with sparse connections and shared weights. Backpropagation adds up the gradients of a shared weight.
- Pooling shrinks the maps and has no parameters.
- $1\times1$ convolutions reduce the depth and save work.
- Residual blocks compute $F(x)+x$, so that gradients pass through very deep networks.
:::
