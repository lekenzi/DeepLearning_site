---
n: 13
title: Object detection
blurb: Naming one object is not enough. Where is it, how large is it, and what else is in the picture?
part: Vision
source: Lecture 12
---
## The problem

The networks of chapter 12 answer one question: "what is in this picture?" A self-driving car needs more: **where** is each car, each person, each sign? The answer is a list. Each entry has a class and a **bounding box**, a rectangle around the object.

| Task | Output |
|---|---|
| Image classification | "car" |
| Object detection | "car", and its box $(x,y,w,h)$, for every object |

What makes it hard is that the number of objects isn't known in advance. A network has a fixed number of outputs.

Every solution has the same three parts:
1. **Region proposals:** which parts of the picture could contain an object?
2. **Feature extraction:** describe each region by a vector.
3. **Classification and regression:** what is it, and how should the box be corrected?

Before 2012, people tried nearly all regions, described them with hand-made features, and used a linear classifier. This chapter shows how one part after the other moved into a CNN.

## The intuition

:::idea
Turn detection into many small classification problems: "is there an object in this box, and which one?" Then find ways to share the work between the boxes.
:::

:::intuition[Looking for friends in a group photo]
You could cut the photo into 2,000 pieces and examine each one from the start. That is R-CNN. Or you study the whole photo once, and then go back in your memory to the interesting places. That is Fast R-CNN. Or you glance at it once and point: "Ana here, Ben there". That is YOLO.

**Where the analogy breaks down**
- You know what a person looks like as a whole. The network only knows which numbers a region produces.
- You never point at the same friend five times. A detector does, and needs an extra step to remove the duplicates.
:::

## Measuring a box

:::formula[Intersection over union]
$$
\text{IoU}(A,B)=\frac{\text{area}(A\cap B)}{\text{area}(A\cup B)}
$$
:::

It is 1 for identical boxes and 0 for boxes that don't touch. Compute the union as $|A|+|B|-|A\cap B|$.

::viz{name=13-iou}

:::slow[why 0.5 is stricter than it looks]
Take two boxes of $10\times10$ pixels and move one to the right by $d$ pixels.

1. The overlap is $(10-d)\times10$.
2. The union is $200$ minus the overlap, which is $(10+d)\times10$.
3. So $\text{IoU}=\dfrac{10-d}{10+d}$.

| Shift $d$ | 1 | 2 | 3.3 | 5 |
|---|---|---|---|---|
| Overlap in % of a box | 90 | 80 | 67 | 50 |
| IoU | 0.82 | 0.67 | 0.50 | 0.33 |

Half of the box is still covered at $d=5$, but the IoU is only a third. The missing part counts twice: once as lost, and once as added. If the box is shifted by $d$ in *both* directions, it goes faster still: for $d=2$ the overlap is 64 and the IoU $\frac{64}{136}=0.47$. That is already below the usual threshold.
:::

## R-CNN: one network run per region

[R-CNN](https://arxiv.org/abs/1311.2524) (2013) works like this:

1. **Selective search** groups similar neighbouring pixels into larger and larger regions. It isn't learnt. It proposes about 2,000 boxes.
2. Each box is cut out and stretched to the input size of the CNN.
3. A CNN pre-trained on ImageNet, and fine-tuned on cut-out objects, turns it into a vector (the output of layer fc7).
4. One linear classifier (an SVM) per class gives a score.
5. A linear regression corrects the box.

:::derive[What does the regression predict?]
Let the proposed box have the centre $(x,y)$ and the size $w,h$, and the true box $(x^*,y^*)$ and $w^*,h^*$. We don't predict pixels directly, because an error of 10 pixels is large for a small box and tiny for a large one. So divide by the size:

$$
t_x=\frac{x^*-x}w,\qquad t_y=\frac{y^*-y}h
$$

For width and height, use the logarithm of the ratio. Then "twice as wide" and "half as wide" are equally far from 0, and the predicted size can't become negative:

$$
t_w=\ln\frac{w^*}w,\qquad t_h=\ln\frac{h^*}h
$$

Each of the four is predicted by a linear function of the features $z$ of the region (from layer pool5), $\hat t=w^\top z$. The weights minimise the squared error, plus a regularisation term.

To use it, turn it around: $x+w\,\hat t_x$ and $w\,e^{\hat t_w}$, and the same for $y$ and $h$.
:::

**What is wrong with it?**

$$
\begin{aligned}\text{time}=\;&\text{proposals}\\&+2000\times\text{CNN}\\&+2000\times(\text{classification}+\text{regression})\end{aligned}
$$

It takes 47 seconds per picture with VGG. Training takes about three days and a lot of disk space for the features. And its parts are trained separately, with three different losses: the CNN with cross-entropy, the SVMs with the hinge loss, and the regression with squared error.

## Fast R-CNN: run the network once

The 2,000 regions overlap heavily, so R-CNN computes nearly the same things again and again. [Fast R-CNN](https://arxiv.org/abs/1504.08083) (2015) runs the convolutions **once, on the whole picture**. Convolution keeps the arrangement in space, so each box in the picture has a matching region in the last feature maps. Divide the coordinates by the total stride (16 for VGG up to the last convolution), and you have it.

One problem is left. The regions have different sizes, but the dense layers need a fixed number of inputs. The solution is **RoI pooling** (RoI: region of interest): divide each region into $H\times W$ parts of about equal size, and keep the maximum of each part.

::viz{name=13-roi}

With $H=W=7$ and 512 feature maps, every region becomes $7\times7\times512$ numbers. That's exactly what VGG's first dense layer expects. So it can replace VGG's last pooling layer.

On top are two outputs: a softmax for the class, and a regression for the box. Both are trained **together**, with one loss, and the gradient also reaches the convolutions.

:::wrong["Each pixel contributes to a 5 × 5 region" after one layer]
The lecture asks how far the influence of a pixel reaches. After **one** layer of $3\times3$ filters, a pixel influences $3\times3$ outputs. After two layers it is $5\times5$, and after three $7\times7$.
:::

## Faster R-CNN: learn the proposals

Now selective search is the slowest part. [Faster R-CNN](https://arxiv.org/abs/1506.01497) (2015) replaces it by a small network, the **region proposal network** (RPN). It works on the same feature maps, so it costs almost nothing.

Slide a $3\times3$ window over the last feature maps. At each position it yields a 512-dimensional vector. For this position, take $k$ **anchor boxes**: fixed boxes with different sizes and shapes (such as 3 sizes × 3 ratios, $k=9$). For each of them, the network answers two questions:
- Does this anchor contain an object? (classification)
- How must it be moved and stretched to fit? (regression)

::viz{name=13-anchors}

The three detectors side by side. Choose one and count how often the CNN has to run:

::viz{name=f13-detectors}

**Where do the labels come from?** Compare each anchor with the true boxes:
- $p^*=1$ if its IoU with some object is above 0.7. The best anchor for each object also counts, so that no object is left out.
- $p^*=0$ if its IoU is below 0.3 for all objects.
- All others are ignored in training.

:::formula[Loss of the region proposal network]
$$
\begin{aligned}\mathscr L=\;&\frac1{N_{\text{cls}}}\sum_i\mathscr L_{\text{cls}}(p_i,p_i^*)\\&+\frac\lambda{N_{\text{reg}}}\sum_ip_i^*\,\mathscr L_{\text{reg}}(t_i,t_i^*)\end{aligned}
$$
:::

| Symbol | Meaning |
|---|---|
| $p_i$ | predicted probability that anchor $i$ contains an object |
| $p_i^*$ | the label, 1 or 0 |
| $t_i,t_i^*$ | predicted and true box corrections |
| $N_{\text{cls}},N_{\text{reg}}$ | numbers that keep both sums at a similar size |
| $\lambda$ | weight of the second part |

The factor $p_i^*$ switches the box loss off for background: there is no true box to compare with.

The lecture sets $N_{\text{reg}}$ to the batch size times $k$. The paper uses $N_{\text{cls}}=256$, the anchors in a mini-batch, $N_{\text{reg}}\approx2{,}400$, the number of positions, and $\lambda=10$.

**Training in four steps**, so that both networks can share their convolutions:
1. Train the RPN, starting from an ImageNet network.
2. Train Fast R-CNN with the boxes from step 1, also starting from an ImageNet network.
3. Take the convolutions from step 2, keep them fixed, and train the RPN's own layers again.
4. Keep the convolutions fixed, and train the dense layers of Fast R-CNN again.

## YOLO: no proposals at all

All methods so far have two stages: first find regions, then classify them. [YOLO](https://arxiv.org/abs/1506.02640), "You Only Look Once" (2015), does it in one.

Divide the picture into $S\times S$ cells, with $S=7$. Each cell predicts $5+k$ numbers:
- the confidence $c$ that it is responsible for an object
- the box: its centre $(x,y)$ within the cell, and its width and height
- the probabilities of the $k$ classes

So the output is a block of $S\times S\times(5+k)$ numbers. **One** CNN computes it in a single pass.

::viz{name=13-yolo}

From the grid to the final boxes:

::viz{name=f13-yolo}

**Training.** The cell that contains the centre of the object is responsible for it. A hat marks the predictions:

:::formula[Loss of a responsible cell]
$$
\begin{aligned}&(x-\hat x)^2+(y-\hat y)^2\\&+(\sqrt w-\sqrt{\hat w})^2+(\sqrt h-\sqrt{\hat h})^2\\&+(1-\hat c)^2+\sum_{i=1}^k(\ell_i-\hat\ell_i)^2\end{aligned}
$$
:::

For a cell without an object, nothing matters but the confidence. Its loss is $(0-\hat c)^2$.

**Why the square roots?** An error of 0.05 is serious for a box of width 0.1, and harmless for one of width 0.8. The square root grows quickly for small values and slowly for large ones: $(\sqrt{0.1}-\sqrt{0.15})^2=0.0051$, but $(\sqrt{0.8}-\sqrt{0.85})^2=0.0008$.

:::beyond[details of the original YOLO]
The [paper](https://arxiv.org/abs/1506.02640) predicts **two** boxes per cell, so with 20 classes there are $7\times7\times30$ outputs. The confidence target is the IoU between the predicted and the true box, not simply 1. Two weights balance the loss: $\lambda_{\text{coord}}=5$ for the box, and $\lambda_{\text{noobj}}=0.5$ for empty cells, because most cells are empty. A known weakness: small objects in groups, such as flocks of birds, since each cell can only name one class.
:::

## One object, five boxes

Neighbouring regions, anchors or cells often find the same object. **Non-maximum suppression** (NMS) cleans up:

1. Remove all boxes with a low confidence.
2. Take the box with the highest confidence, and keep it.
3. Remove all other boxes of the same class that overlap it with an IoU above a threshold.
4. Repeat from step 2 until no box is left.

::viz{name=13-nms}

A low threshold deletes objects that really stand close together. A high one leaves duplicates.

:::beyond[how a detector is graded: mAP]
The lecture shows results as "mAP", mean average precision. This is how it is calculated:

1. Sort all detections of a class by confidence. A detection is correct if it matches a true box that hasn't been found yet, with an IoU of at least 0.5 (in [Pascal VOC](http://host.robots.ox.ac.uk/pascal/VOC/)).
2. Go down the list. After each entry, compute the **precision** (what share so far is correct?) and the **recall** (what share of all objects has been found?).
3. The **average precision** is the area under the curve of precision against recall.
4. The **mean** over all classes is the mAP.
:::

## Worked example

:::example[IoU, box targets and average precision]
**IoU.** Box $A$ has its corner at $(0,0)$ and the size $10\times10$. Box $B$ has its corner at $(5,2)$ and the same size.

- Intersection: $5\times8=40$
- Union: $100+100-40=160$
- IoU $=0.25$

**Targets.** The proposed box has its centre at $(50,40)$ and the size $20\times40$. The true box has $(54,38)$ and $30\times40$.

- $t_x=4/20=0.2$ and $t_y=-2/40=-0.05$
- $t_w=\ln1.5=0.405$ and $t_h=\ln1=0$

**Average precision.** There are 2 objects and 3 detections, in the order correct, wrong, correct.

| Detection | Precision | Recall |
|---|---|---|
| 1, correct | 1/1 | 0.5 |
| 2, wrong | 1/2 | 0.5 |
| 3, correct | 2/3 | 1.0 |

Area: $0.5\times1+0.5\times\frac23=0.833$.
:::

## In code

```python
import numpy as np

def iou(a, b):                                   # boxes: x, y, w, h
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    inter = max(0, w) * max(0, h)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)

def nms(boxes, scores, threshold):
    left, keep = list(np.argsort(scores)[::-1]), []
    while left:
        best = left.pop(0)
        keep.append(int(best))
        left = [i for i in left if iou(boxes[best], boxes[i]) <= threshold]
    return keep

def average_precision(hits, total):
    hits = np.array(hits)
    tp = np.cumsum(hits)
    p, r = tp / np.arange(1, len(hits) + 1), tp / total
    p = np.maximum.accumulate(p[::-1])[::-1]     # best precision at this recall or more
    return float(np.sum(np.diff(r, prepend=0) * p))

assert iou((0, 0, 10, 10), (5, 2, 10, 10)) == 0.25
boxes = [(0, 0, 10, 10), (1, 0, 10, 10), (30, 5, 8, 8)]
assert nms(boxes, [0.8, 0.9, 0.6], 0.5) == [1, 2]
assert np.isclose(average_precision([1, 0, 1], 2), 0.8333, atol=1e-4)
```

## Going deeper

:::beyond[graduate level]
This part goes further than the notes and the lectures. It uses more maths, and you can skip it on a first reading. Each result is proved here, or its source is linked. The code at the end checks the main results with numbers.
:::

A detector looks at thousands of empty boxes for every real object. It should predict positions, but IoU gives no slope. And its answer is a set, not a list. Each of these problems has a neat mathematical solution.

### A flood of easy examples

**The idea.** One easy background box costs almost nothing. But a hundred thousand of them cost more than the few objects that matter. So the network learns to say "background" even better, and never looks at the difficult cases.

Let $p_t$ be the probability that the network gives to the *correct* answer.

:::example[Who dominates the loss?]
- 100,000 background boxes, each already 99% right: $-\ln0.99=0.01005$ each, together **1,005**.
- 100 objects, only 10% right: $-\ln0.1=2.303$ each, together **230**.

The solved cases outvote the unsolved ones by more than four to one.
:::

[Lin and colleagues (2017)](https://arxiv.org/abs/1708.02002) multiply the loss by a factor that fades as the network becomes sure:

:::formula[Focal loss]
$$
\text{FL}(p_t)=-(1-p_t)^\gamma\ln p_t
$$
:::

With $\gamma=2$, each background box is multiplied by $0.01^2$, together only 0.1. The objects keep $0.9^2=0.81$ of their loss, together 187. Now the objects decide.

:::derive[The slope with respect to the score]
Write $p_t=\sigma(a)$ for the correct class, so $\frac{dp_t}{da}=p_t(1-p_t)$. Then

$$
\frac{d\,\text{FL}}{da}=-(1-p_t)^\gamma\big[(1-p_t)-\gamma\,p_t\ln p_t\big]
$$

For $\gamma=0$ this is the usual $-(1-p_t)$. For $p_t\to1$, use $-\ln p_t\approx1-p_t$: the slope is about $-(1+\gamma)(1-p_t)^{\gamma+1}$. So for well-classified examples it falls with the power $\gamma+1$, not 1.
:::

::viz{name=d13-focal}

**A detail that decides about success.** At the start, a network answers 0.5 everywhere, and the flood of background causes a giant first gradient. So set the bias of the last layer such that it begins with a small probability $\pi$ for "object":

$$
b=-\ln\frac{1-\pi}\pi
$$

For $\pi=0.01$ that is $-4.6$. In the paper's experiments, training diverged without it.

### Which loss for the box? Ask about the noise

Suppose the true correction is the prediction plus some error. Maximum likelihood turns each belief about the error into a loss:

| Distribution of the error | Loss | Slope for large errors |
|---|---|---|
| normal | $\frac12e^2$ | grows without limit |
| Laplace | $\lvert e\rvert$ | constant, but has a corner at 0 |
| normal in the middle, Laplace outside | $\frac12e^2$ if $\lvert e\rvert<1$, else $\lvert e\rvert-\frac12$ | constant, and smooth at 0 |

The last one is the **smooth L1 loss** of Fast R-CNN, also called the Huber loss. A badly matched box can't pull harder than with slope 1, so a few wrong labels don't spoil the training.

### Making IoU trainable

IoU is what we are graded on. Why not train on $1-\text{IoU}$? Because two boxes that don't touch always have $\text{IoU}=0$, whether they are one pixel or one kilometre apart. The slope is 0, just when the box needs the most help.

[Rezatofighi and colleagues (2019)](https://arxiv.org/abs/1902.09630) add a term that sees the distance. Let $C$ be the smallest box that contains both:

:::formula[Generalised IoU]
$$
\text{GIoU}=\text{IoU}-\frac{\lvert C\rvert-\lvert A\cup B\rvert}{\lvert C\rvert}
$$
:::

If the boxes are far apart, $C$ is mostly empty and GIoU approaches $-1$. If they coincide, it is 1. In between there is always a slope. In the worked example below, $C$ is $15\times12=180$, so $\text{GIoU}=0.25-\frac{20}{180}=0.139$.

### From rounding to interpolating

RoI pooling rounds the borders of a region to whole cells of the feature map. With a total stride of 16, half a cell is 8 pixels in the picture. For a class label this doesn't matter. For the exact outline of an object it does. And rounding has the slope 0, so no gradient reaches the coordinates.

**RoIAlign** ([He and colleagues, 2017](https://arxiv.org/abs/1703.06870)) reads the map at exact, fractional positions instead. For the point $(i+u,\,j+v)$ with $0\le u,v<1$:

$$
\begin{aligned}F={}&(1-u)(1-v)F_{i,j}+u(1-v)F_{i+1,j}\\&+(1-u)v\,F_{i,j+1}+uv\,F_{i+1,j+1}\end{aligned}
$$

This **bilinear interpolation** is continuous in $u$ and $v$, so it can be differentiated: $\frac{\partial F}{\partial u}=(1-v)(F_{i+1,j}-F_{i,j})+v(F_{i+1,j+1}-F_{i,j+1})$. The same trick lets networks turn and stretch their own feature maps.

### Detection as predicting a set

**The idea.** Anchors, overlap thresholds and non-maximum suppression all exist for one reason: several boxes may claim the same object. If training itself makes *exactly one* prediction responsible for each object, all that isn't needed.

A set has no order. So the loss must not change if the predictions are listed differently. DETR ([Carion and colleagues, 2020](https://arxiv.org/abs/2005.12872)) predicts $M$ boxes (more than there are objects), and first looks for the best one-to-one assignment $\pi$:

$$
\hat\pi=\arg\min_\pi\sum_{i=1}^M\text{cost}\big(\text{object}_i,\,\text{prediction}_{\pi(i)}\big)
$$

Missing objects are filled up with "nothing". There are $M!$ assignments, but the **Hungarian algorithm** finds the best one in about $M^3$ steps. The ordinary loss is then computed for these pairs. A second box on the same object is matched with "nothing" and gets punished. So the network has to learn by itself not to repeat. Its predictions can only agree among themselves who takes which object because they exchange information, through self-attention.

### What average precision really averages

Up to the way the curve is smoothed, average precision is a simple mean: go to each object that was found, look at the precision at this point of the list, and average over all $G$ objects (0 for those never found):

$$
\text{AP}=\frac1G\sum_{\text{hits }r}\text{precision}(r)
$$

For the example with *correct, wrong, correct*: $\frac12\big(1+\frac23\big)=0.833$. Three things follow. Only the **order** of the scores counts, so a detector may be badly calibrated and still get a perfect mAP. A false alarm at the bottom of the list costs nothing. And since a tiny change of a score either changes the order or does nothing, AP has no useful slope and can't be trained on directly.

```python
import numpy as np
fl = lambda a, g: -(1 - 1 / (1 + np.exp(-a)))**g * np.log(1 / (1 + np.exp(-a)))
for a in (-2.0, 0.5, 3.0):
    for g in (0, 2):
        p = 1 / (1 + np.exp(-a))
        assert np.isclose((fl(a + 1e-5, g) - fl(a - 1e-5, g)) / 2e-5, -(1 - p)**g * ((1 - p) - g * p * np.log(p)))
easy, hard = -np.log(.99), -np.log(.1)
print(round(1e5 * easy), round(100 * hard), round(1e5 * easy * .01**2, 1), round(100 * hard * .9**2))   # 1005 230 0.1 187

def giou(a, b):
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]); h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    i = max(0, w) * max(0, h); u = a[2] * a[3] + b[2] * b[3] - i
    W = max(a[0] + a[2], b[0] + b[2]) - min(a[0], b[0]); H = max(a[1] + a[3], b[1] + b[3]) - min(a[1], b[1])
    return i / u - (W * H - u) / (W * H)
assert np.isclose(giou((0, 0, 10, 10), (5, 2, 10, 10)), 0.25 - 20 / 180)
assert giou((0, 0, 1, 1), (5, 0, 1, 1)) > giou((0, 0, 1, 1), (9, 0, 1, 1)) > -1       # it sees the distance
```

:::answer[Prove it yourself: is 1 − IoU a distance?]
Yes. It is 0 only for equal boxes, it is symmetric, and it obeys the triangle inequality (it is the *Jaccard distance* between sets). So if $A$ is close to $B$ and $B$ to $C$, then $A$ is close to $C$: from $\text{IoU}(A,B)\ge0.7$ and $\text{IoU}(B,C)\ge0.7$ follows $\text{IoU}(A,C)\ge0.4$. Note that 0.4 is below most thresholds. That is why the result of NMS depends on the order in which boxes are visited.
:::

## Common mistakes

:::trap[Easy to get wrong]
- **A negative overlap.** If the boxes don't touch, the width of the intersection comes out negative. Two negative numbers multiply to a positive "area". Always cut off at 0.
- **Mixing up corners and centres.** The regression targets use centres, many file formats use corners.
- **Applying NMS across all classes.** A person on a horse overlaps with the horse. Do it for each class separately.
- **Thinking anchors are predictions.** They are fixed. The network predicts corrections to them.
- **Computing a box loss for background.** The factor $p^*$ prevents that.
:::

## How it compares

| | Proposals | Features | Classifier | mAP | Speed |
|---|---|---|---|---|---|
| R-CNN | selective search | CNN, per region | SVMs | 66.0 | 0.05 pictures/s |
| Fast R-CNN | selective search | CNN, once | in the network | 70.0 | 0.5 |
| Faster R-CNN | RPN | shared CNN | in the network | 73.2 | 7 |
| YOLO | none | one CNN | in the same pass | 63.4 | 45 |

The mAP is measured on Pascal VOC 2007. The lecture gives 69.0 for YOLO. The [paper](https://arxiv.org/abs/1506.02640) says 63.4 for the version with 45 pictures per second.

**Rule of thumb:** two-stage detectors are more accurate, one-stage detectors are faster. Since 2015, the gap has become much smaller.

## Practice

::::practice[Try these before opening the answers]
1. Two boxes of the same size $w\times h$ are shifted by half a width. What is their IoU?

:::answer
Intersection $\frac12wh$, union $\frac32wh$, so $\frac13$.
:::

2. A feature map has $40\times60$ positions, with 9 anchors each. How many numbers does the RPN put out, if each anchor has one probability and four corrections?

:::answer
$40\times60\times9=21{,}600$ anchors, times 5 makes 108,000 numbers.
:::

3. In YOLO with $S=7$, the centre of an object is at $(0.5,0.9)$, relative to the picture. Which cell is responsible, and what are its targets $x$ and $y$?

:::answer
$0.5\times7=3.5$: column 3, $x=0.5$. $0.9\times7=6.3$: row 6, $y=0.3$. (Counting from 0.)
:::

4. Why can't R-CNN feed its regions into the dense layers without changing their size?

:::answer
The weight matrix of the first dense layer has a fixed number of columns. A larger region would give more inputs. R-CNN stretches the picture, Fast R-CNN uses RoI pooling.
:::
::::

## In short

:::summary
- Detection means a class and a box for each object. IoU measures how well two boxes match.
- R-CNN runs a CNN on each of 2,000 proposals. Fast R-CNN runs it once and cuts regions out of the feature maps with RoI pooling.
- Faster R-CNN learns the proposals, as corrections to fixed anchor boxes.
- YOLO predicts classes and boxes for a grid in a single pass. It is fast, but less precise.
- NMS removes duplicates. mAP grades the result.
:::
