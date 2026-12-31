---
n: 4
title: Feedforward networks and backpropagation
blurb: How a network turns an input into a prediction, and how one backward sweep tells every weight how to improve.
part: Foundations
source: Week 3 notes and Lecture 4
---
## The problem

By the end of chapter 3 you can train **one** sigmoid neuron. You write the loss, differentiate it with respect to $w$ and $b$, and step downhill. You also know that one neuron is not enough: stacking them in layers is what gives a network its power.

Stacking creates a new difficulty. The output neuron can be compared with the right answer. The hidden neurons can't, because nobody tells you what a hidden neuron *should* have said. So when the prediction is wrong, which of the thousands of weights is at fault, and by how much? This is called the **credit assignment problem**.

The ideas that came before don't solve it:

| Earlier idea | Why it isn't enough |
|---|---|
| Perceptron learning rule | It needs a target for each neuron, and hidden neurons have none. The step function also has no useful slope. |
| Deriving each gradient by hand | It works for one neuron. A network with 89,610 weights and biases needs 89,610 derivatives. |
| Nudging each weight and measuring the loss | It works, but costs at least one extra forward pass per weight, for every single update. |

**Backpropagation** gets every one of those derivatives, exactly, for about the price of a few forward passes. It was popularised for neural networks by [Rumelhart, Hinton and Williams in 1986](https://doi.org/10.1038/323533a0), though the idea [has a longer history](https://people.idsia.ch/~juergen/who-invented-backpropagation.html).

## The intuition

:::idea
Run the network forwards to get a prediction. Compare it with the truth. Then walk backwards, and at each layer ask two questions: how much did your **output** contribute to the error, and how much did your **weights** contribute to that output?
:::

:::intuition[A complaint travelling back through a company]
A customer complains about a product. The complaint reaches the final team. They accept some blame for their own work, and say: "we could only be as good as the parts we were given". So they pass a share of the complaint to each supplier, in proportion to how much they relied on that supplier. Each supplier does the same with its own suppliers, until the complaint reaches the raw materials.

Nobody at the start of the chain has to understand the customer. Each team needs only the complaint handed to it and a record of what it did.

**Where the analogy breaks down**
- Blame at work is only ever bad. Here it has a **sign**: a negative gradient means "you should have been larger".
- Shares of blame don't add up to a fixed total. They can grow or shrink at every layer, which is why gradients explode or vanish.
- A gradient is about a **tiny change** from where you are now. It doesn't say who caused the error, or how large a change would be right.
:::

## The network

A feedforward network has an input layer, $L-1$ hidden layers and an output layer. Each neuron does two things: it takes a weighted sum, then bends it with an activation function. The notes draw this as a circle cut in half, and the animations here do the same.

| Symbol | Meaning | Shape |
|---|---|---|
| $x=h_0$ | the input | $n$ |
| $W_i$ | weights into layer $i$; row $j$ belongs to neuron $j$ | $n\times n$ for $i<L$ |
| $b_i$ | biases of layer $i$ | $n$ |
| $a_i$ | **pre-activation**: the weighted sum | $n$ |
| $h_i$ | **activation**: what the layer passes on | $n$ |
| $g$ | the hidden activation function, applied to each number separately | |
| $W_L,\ b_L$ | weights and biases of the output layer | $k\times n$ and $k$ |
| $O$ | the output function | |
| $\hat y=h_L$ | the prediction | $k$ |
| $\theta$ | all the weights and biases together | |

:::formula[Forward pass]
$$
\begin{aligned}a_i&=W_ih_{i-1}+b_i\\h_i&=g(a_i)\\\hat y&=O(a_L)\end{aligned}
$$
:::

For three layers this is one nested function: $\hat y=O(W_3\,g(W_2\,g(W_1x+b_1)+b_2)+b_3)$. All the hidden layers have $n$ neurons here to keep the notation light. Real networks use different widths, and then $W_i$ has shape (neurons in layer $i$) × (neurons in layer $i-1$).

:::wrong[the shape of the output weights]
Lecture 4 gives $W_L\in\mathbb R^{n\times k}$. With $a_L=W_Lh_{L-1}+b_L$ the product needs $k\times n$: $k$ rows, one per output, and $n$ columns, one per hidden neuron. The week 3 notes have it right, and so does this page.
:::

**Counting parameters.** A layer with $m$ neurons and $p$ inputs has $mp$ weights and $m$ biases. For sizes 784–100–100–10 that is $78{,}500+10{,}100+1{,}010=89{,}610$.

::viz{name=4-forward}

## Choosing the output and the loss

The output function and the loss are chosen together, and the choice depends on what you are predicting.

| You predict | Output function | Loss |
|---|---|---|
| Real numbers, such as ratings | Linear, $\hat y=a_L$ | Squared error |
| One class out of $k$ | Softmax | Cross-entropy |

**Real values.** A film's rating might be 7.5, so squashing the output between 0 and 1 would make the answer unreachable. Leave the output linear, and penalise the squared distance: $\mathscr L=\frac1N\sum_{i=1}^N\sum_{j=1}^k(\hat y_{ij}-y_{ij})^2$.

**Classes.** Now the answer is a distribution over classes. The truth is a **one-hot** vector such as $y=[1,0,0,0]$: all the probability sits on the right class. The network should output a distribution too: every entry positive, adding up to 1. Raw scores satisfy neither. **Softmax** fixes both, using the exponential to make them positive and the division to make them add up to 1:

$$
\hat y_j=\frac{e^{a_{L,j}}}{\sum_{i=1}^ke^{a_{L,i}}}
$$

**Why cross-entropy.** Suppose the network gives the true class $\ell$ a probability $\hat y_\ell$. If the training examples are independent, the probability of getting all the labels right is the product of those terms. Making the product as large as possible is the same as minimising the sum of $-\log\hat y_\ell$. So cross-entropy is maximum likelihood in disguise:

:::formula[Softmax and cross-entropy]
$$
\begin{aligned}\hat y_j&=\frac{e^{a_{L,j}}}{\sum_ie^{a_{L,i}}}\\\mathscr L(\theta)&=-\sum_{c=1}^ky_c\log\hat y_c=-\log\hat y_\ell\end{aligned}
$$
:::

The sum collapses to one term because $y_c=0$ for every class except $\ell$. All logs on this page are natural logs.

::viz{name=4-softmax}

Switch the loss to squared error with the same scores. The network is confidently wrong, and yet it hardly learns. We'll see exactly why in the comparison section.

How do the common loss functions pull on a prediction? The steeper the curve, the stronger the pull:

::viz{name=f4-losses}

## Backpropagation, derived

We want $\partial\mathscr L/\partial W$ for every weight. Take one weight in the first layer of a thin network with one neuron per layer. The loss depends on it through a chain, so the chain rule gives

$$
\begin{aligned}\frac{\partial\mathscr L}{\partial W_1}={}&\underbrace{\frac{\partial\mathscr L}{\partial\hat y}\frac{\partial\hat y}{\partial a_3}}_{\text{output layer}}\;\underbrace{\frac{\partial a_3}{\partial h_2}\frac{\partial h_2}{\partial a_2}}_{\text{hidden layer 2}}\\&\cdot\underbrace{\frac{\partial a_2}{\partial h_1}\frac{\partial h_1}{\partial a_1}}_{\text{hidden layer 1}}\;\underbrace{\frac{\partial a_1}{\partial W_1}}_{\text{the weight}}\end{aligned}
$$

The weights in layer 2 share the first part of this product, and so do those in layer 3. Working from the output backwards means computing each shared piece **once**. That is the whole trick.

We need three kinds of gradient: for the output, for the hidden layers and for the parameters. We'll write $\delta_i=\nabla_{a_i}\mathscr L$ for the gradient of the loss with respect to the pre-activations of layer $i$.

### Step 1: the output layer

:::derive[Gradient of the loss with respect to the scores]
The loss is $-\log\hat y_\ell$, where $\ell$ is the true class. Every score $a_{L,i}$ affects $\hat y_\ell$, because they all appear in the denominator. Write $S=\sum_je^{a_{L,j}}$. Then

$$
-\log\hat y_\ell=-\log\frac{e^{a_{L,\ell}}}{S}=-a_{L,\ell}+\log S
$$

Differentiate each part with respect to $a_{L,i}$. The first gives $-1$ if $i=\ell$ and 0 otherwise, which is exactly $-y_i$. The second gives

$$
\frac{\partial\log S}{\partial a_{L,i}}=\frac1S\,e^{a_{L,i}}=\hat y_i
$$

Add them up:

$$
\frac{\partial\mathscr L}{\partial a_{L,i}}=\hat y_i-y_i\qquad\Longrightarrow\qquad\delta_L=\hat y-y
$$
:::

The notes reach the same result with the quotient rule, and write it as $-(e_\ell-\hat y)$, where $e_\ell$ is the one-hot vector. The result is worth remembering: **prediction minus truth**. For a linear output with loss $\frac12\lVert\hat y-y\rVert^2$ it is the same expression, and without the $\frac12$ it is twice that.

### Step 2: the hidden layers

A hidden neuron feeds *every* neuron in the next layer, so the loss depends on it along several paths. The chain rule adds up the paths:

$$
\begin{aligned}\frac{\partial\mathscr L}{\partial h_{i,j}}&=\sum_m\frac{\partial\mathscr L}{\partial a_{i+1,m}}\frac{\partial a_{i+1,m}}{\partial h_{i,j}}\\&=\sum_m\delta_{i+1,m}\,W_{i+1,m,j}\end{aligned}
$$

The last step uses $a_{i+1,m}=\sum_jW_{i+1,m,j}h_{i,j}+b_{i+1,m}$, whose derivative with respect to $h_{i,j}$ is the weight $W_{i+1,m,j}$. The sum runs down **column** $j$ of $W_{i+1}$. Doing that for every $j$ at once is multiplication by the transpose:

$$
\nabla_{h_i}\mathscr L=W_{i+1}^\top\delta_{i+1}
$$

Next, go through the activation. Since $h_{i,j}=g(a_{i,j})$ depends on $a_{i,j}$ alone, there is one path and one factor. The symbol $\odot$ means multiply entry by entry:

$$
\delta_i=\nabla_{h_i}\mathscr L\odot g'(a_i)
$$

:::slow[one hidden neuron and its blame]
Let the output layer have the blame $\delta=(0.3,\,-0.3)$. So output 1 is too high and output 2 too low. A hidden neuron $h$ is connected to them with the weights $0.5$ and $-0.2$.

1. **Raise $h$ by a tiny 0.01.** Then score 1 rises by $0.005$ and score 2 falls by $0.002$.
2. **What does that cost?** Along the first path $0.3\times0.005=0.0015$. Along the second $(-0.3)\times(-0.002)=0.0006$. Together $0.0021$.
3. **Per unit of $h$** that is $0.21=0.5\times0.3+(-0.2)\times(-0.3)$. This is one entry of $W^\top\delta$.
4. **Go through the activation.** Suppose $h$ came from a sigmoid and equals $0.9$. Its slope is $0.9\times0.1=0.09$. So the neuron's own blame is $0.21\times0.09=0.0189$.

Two things to notice. The *same* weights that carried the signal forward now carry the blame back. And the nearly saturated neuron passes on only 9% of it.
:::

### Step 3: the weights and biases

Weight $W_{i,j,k}$ connects neuron $k$ in layer $i-1$ to neuron $j$ in layer $i$. It appears only in $a_{i,j}$, multiplied by $h_{i-1,k}$. So

$$
\frac{\partial\mathscr L}{\partial W_{i,j,k}}=\delta_{i,j}\,h_{i-1,k}\qquad\frac{\partial\mathscr L}{\partial b_{i,j}}=\delta_{i,j}
$$

Written for the whole matrix, that is a column times a row, called an **outer product**. It has the same shape as $W_i$, which is a quick way to check your work.

:::formula[Backward pass]
$$
\begin{aligned}\delta_L&=\hat y-y\\\delta_i&=(W_{i+1}^\top\delta_{i+1})\odot g'(a_i)\\\nabla_{W_i}\mathscr L&=\delta_i\,h_{i-1}^\top\\\nabla_{b_i}\mathscr L&=\delta_i\end{aligned}
$$
:::

::viz{name=4-backward}

Now everything together, in one network that really learns:

::viz{name=f4-train}

### Step 4: the slope of the activation

:::derive[Sigmoid and tanh]
Write the sigmoid as $\sigma(z)=(1+e^{-z})^{-1}$. By the chain rule

$$
\begin{aligned}\sigma'(z)&=\frac{e^{-z}}{(1+e^{-z})^2}\\&=\frac1{1+e^{-z}}\cdot\frac{(1+e^{-z})-1}{1+e^{-z}}\\&=\sigma(z)\,(1-\sigma(z))\end{aligned}
$$

For $\tanh z=\dfrac{e^z-e^{-z}}{e^z+e^{-z}}$ the quotient rule gives

$$
\begin{aligned}\tanh'(z)&=\frac{(e^z+e^{-z})^2-(e^z-e^{-z})^2}{(e^z+e^{-z})^2}\\&=1-\tanh^2z\end{aligned}
$$
:::

Both slopes can be computed from the value $h$ you already stored: $h(1-h)$ and $1-h^2$. The sigmoid's slope is never more than $0.25$, so each sigmoid layer cuts the gradient to a quarter or less before the weights act on it. Chapter 10 returns to this.

### The full algorithm

1. **Forward.** For $i=1$ to $L$: compute and **store** $a_i$ and $h_i$.
2. **Start.** $\delta_L=\hat y-y$.
3. **Backward.** For $i=L$ down to $1$: $\nabla W_i=\delta_ih_{i-1}^\top$ and $\nabla b_i=\delta_i$. If $i>1$, also $\delta_{i-1}=(W_i^\top\delta_i)\odot g'(a_{i-1})$.
4. **Update.** $W_i\leftarrow W_i-\eta\nabla W_i$ and $b_i\leftarrow b_i-\eta\nabla b_i$, for all layers together.

:::wrong[the last turn of the loop]
The pseudocode in Lecture 4 computes $\nabla a_{k-1}$ for every $k$ down to 1. At $k=1$ that asks for $g'(a_0)$, but the input layer has no pre-activation. Stop one step earlier, as in step 3. The weight gradients are the same either way.
:::

**With a mini-batch** of $m$ examples, average the gradients. Stack the inputs of layer $i$ as rows of $H_{i-1}$ and the deltas as rows of $\Delta_i$. Then $\nabla W_i=\frac1m\Delta_i^\top H_{i-1}$, and $\nabla b_i$ is the average row of $\Delta_i$.

**What it costs.** For each layer, the forward pass does one matrix multiplication. The backward pass does two of the same size: one for $W^\top\delta$ and one for $\delta h^\top$. So a full gradient costs about three forward passes, however many weights there are. Nudging each of 89,610 parameters up and down would take 179,220. The price is **memory**: every $a_i$ or $h_i$ must be kept until the backward pass has used it.

## A worked example

This is the network in the animations: two inputs, two hidden layers of two sigmoid neurons, and two classes. The true class is class 1.

$$
x=\begin{bmatrix}1\\2\end{bmatrix}\qquad y=\begin{bmatrix}1\\0\end{bmatrix}
$$

$$
\begin{aligned}W_1&=\begin{bmatrix}0.5&-0.3\\0.8&0.2\end{bmatrix}&b_1&=\begin{bmatrix}0.1\\-0.1\end{bmatrix}\\[4pt]W_2&=\begin{bmatrix}0.4&0.6\\-0.5&0.9\end{bmatrix}&b_2&=\begin{bmatrix}0\\0.2\end{bmatrix}\\[4pt]W_3&=\begin{bmatrix}1&-1\\0.5&0.7\end{bmatrix}&b_3&=\begin{bmatrix}0\\0\end{bmatrix}\end{aligned}
$$

:::example[Forward]
| Layer | Pre-activation $a$ | Activation $h$ |
|---|---|---|
| 1 | $0.5-0.6+0.1=0$ and $0.8+0.4-0.1=1.1$ | $[0.500,\ 0.750]$ |
| 2 | $[0.650,\ 0.625]$ | $[0.657,\ 0.651]$ |
| Output | $[0.006,\ 0.785]$ | $\hat y=[0.315,\ 0.685]$ |

The loss is $-\log0.3146=1.157$. The network prefers class 2, which is wrong.
:::

:::example[Backward]
**Output:** $\delta_3=\hat y-y=[-0.685,\ 0.685]$. Class 1 should go up, class 2 should go down.

$$
\begin{aligned}\nabla W_3&=\begin{bmatrix}-0.685\\0.685\end{bmatrix}\begin{bmatrix}0.657&0.651\end{bmatrix}\\&=\begin{bmatrix}-0.450&-0.446\\0.450&0.446\end{bmatrix}\end{aligned}
$$

**Hidden layer 2:** go back through the columns of $W_3$, then multiply by the slopes $h(1-h)$.

$$
\begin{aligned}\nabla h_2&=\begin{bmatrix}1(-0.685)+0.5(0.685)\\-1(-0.685)+0.7(0.685)\end{bmatrix}\\&=\begin{bmatrix}-0.343\\1.165\end{bmatrix}\\[4pt]\delta_2&=\begin{bmatrix}-0.343\times0.225\\1.165\times0.227\end{bmatrix}=\begin{bmatrix}-0.077\\0.265\end{bmatrix}\end{aligned}
$$

**Hidden layer 1:** the same again gives $\nabla h_1=[-0.163,\ 0.192]$ and $\delta_1=[-0.041,\ 0.036]$. Finally

$$
\nabla W_1=\delta_1x^\top=\begin{bmatrix}-0.041&-0.082\\0.036&0.072\end{bmatrix}
$$

**Update** with $\eta=1$: the loss falls from $1.157$ to $0.137$.
:::

Look at the sizes. The largest entry of $\delta$ goes from $0.685$ to $0.265$ to $0.041$. Two sigmoid layers were enough to shrink the signal about 17 times.

## Checking it in code

This is the worked example in NumPy. Compare the output with the numbers above.

```python
import numpy as np

W = [np.array([[.5, -.3], [.8, .2]]), np.array([[.4, .6], [-.5, .9]]), np.array([[1., -1.], [.5, .7]])]
b = [np.array([.1, -.1]), np.array([0., .2]), np.zeros(2)]
x, y = np.array([1., 2.]), np.array([1., 0.])
sigmoid = lambda a: 1 / (1 + np.exp(-a))

def forward(W, b, x):
    h = [x]
    for i in range(len(W)):
        a = W[i] @ h[-1] + b[i]
        h.append(sigmoid(a) if i < len(W) - 1 else np.exp(a - a.max()) / np.exp(a - a.max()).sum())
    return h                                  # h[0] is x, h[-1] is y-hat

def backward(W, h, y):
    dW, db = [None] * len(W), [None] * len(W)
    delta = h[-1] - y                         # softmax and cross-entropy together
    for i in reversed(range(len(W))):
        dW[i], db[i] = np.outer(delta, h[i]), delta
        if i > 0:
            delta = (W[i].T @ delta) * h[i] * (1 - h[i])
    return dW, db

h = forward(W, b, x)
dW, db = backward(W, h, y)
print("loss", round(-np.log(h[-1][0]), 3))    # loss 1.157
print(dW[0].round(3))                         # [[-0.041 -0.082] [ 0.036  0.072]]

new = forward([w - g for w, g in zip(W, dW)], [v - g for v, g in zip(b, db)], x)
print("after one step", round(-np.log(new[-1][0]), 3))   # after one step 0.137
assert round(-np.log(h[-1][0]), 3) == 1.157 and round(-np.log(new[-1][0]), 3) == 0.137
```

### Gradient checking

:::beyond[how to test a backward pass]
A wrong gradient often still trains, only badly, so you may never notice. The standard test is to compare backprop with a measured slope. For one weight $w$ and a small $\epsilon$:

$$
\frac{\partial\mathscr L}{\partial w}\approx\frac{\mathscr L(w+\epsilon)-\mathscr L(w-\epsilon)}{2\epsilon}
$$

This **centred** version has an error of order $\epsilon^2$. The one-sided version, $(\mathscr L(w+\epsilon)-\mathscr L(w))/\epsilon$, has an error of order $\epsilon$. Judge the result by the relative error $|p-q|/\max(|p|,|q|)$, where $p$ and $q$ are the two gradients. The [CS231n notes](https://cs231n.github.io/neural-networks-3/#gradcheck) suggest $\epsilon$ around $10^{-5}$ in double precision, and treat a relative error above $10^{-2}$ as probably a bug.
:::

::viz{name=4-check}

Too large an $\epsilon$ measures a chord instead of the tangent. Too small an $\epsilon$ subtracts two nearly equal losses, and rounding error swamps the answer. The best value is in between.

## Going deeper

:::beyond[graduate level]
This part goes further than the notes and the lectures. It uses more maths, and you can skip it on a first reading. Each result is proved here, or its source is linked. The code at the end checks the main results with numbers.
:::

Backpropagation looks like a clever way of using the chain rule. Seen from further up, it is a special case of three larger ideas: constraints with prices, the order of matrix products, and curvature.

### Deltas are prices

**The idea.** Treat every layer as a rule that must be obeyed: "$h_i$ equals what layer $i$ computes". Ask what it would be worth to break the rule a little. That price is the delta.

:::derive[Backpropagation without the chain rule]
Write layer $i$ as $h_i=F_i(h_{i-1},\theta_i)$. We want the gradient of $\ell(h_L)$ under these $L$ constraints. Give each constraint a vector of Lagrange multipliers $\lambda_i$:

$$
\Lambda=\ell(h_L)+\sum_{i=1}^L\lambda_i^\top\big(F_i(h_{i-1},\theta_i)-h_i\big)
$$

As long as the rules hold, $\Lambda=\ell$, whatever the $\lambda_i$ are. So we may choose them conveniently: such that $\Lambda$ doesn't react to the $h_i$ at all. Set the derivatives to zero. For the last layer and for a hidden one:

$$
\lambda_L=\nabla\ell(h_L),\qquad\lambda_i=J_{i+1}^\top\lambda_{i+1}
$$

where $J_{i+1}=\partial F_{i+1}/\partial h_i$. That is the backward pass. What is left is the direct effect of the parameters:

$$
\nabla_{\theta_i}\ell=\Big(\frac{\partial F_i}{\partial\theta_i}\Big)^\top\lambda_i
$$
:::

So $\lambda_i=\nabla_{h_i}\ell$ is the price of a unit of $h_i$. Engineers call this the **adjoint method**. It was used for steering rockets before neural networks took it up. It also works where there are no layers, for instance when $h$ solves a differential equation (chapter 12).

### Forwards or backwards? A question of brackets

The gradient of a deep network is a product of Jacobians,

$$
J_L\,J_{L-1}\cdots J_2\,J_1
$$

Matrix products may be bracketed in any way. The result is the same, but the cost isn't. Let all layers have width $n$ and the output be a single number, so $J_L$ is a row.

- **From the left (reverse mode).** Row times matrix, again and again: $n^2$ multiplications each, $Ln^2$ in total.
- **From the right (forward mode).** Matrix times matrix: $n^3$ each, $Ln^3$ in total.

For $n=1000$ the factor is a thousand. The rule: go backwards if there are fewer outputs than inputs, otherwise forwards. For general graphs the best order may be a mixture, and finding it is NP-complete ([Naumann, 2008](https://doi.org/10.1007/s10107-006-0042-z)).

The two basic operations have names you will meet in every library:

| Operation | Computes | Cost |
|---|---|---|
| **JVP**, forward | $Jv$: how the output moves if the input moves along $v$ | about one more forward pass |
| **VJP**, backward | $J^\top u$: which input changes matter for the output combination $u$ | a few forward passes |

Neither ever builds $J$. A layer of a million inputs and outputs would have a Jacobian with $10^{12}$ entries, almost all of them zero or repeated.

### Trading time for memory

**The idea.** The backward pass needs the activations of the forward pass, in reverse order. Keep them all, and memory grows with the depth. Keep only some, and compute the others again when they are needed.

:::derive[The square-root trick]
Divide $L$ layers into $k$ blocks of $L/k$ layers. On the way forward, store only the start of each block. On the way back, take the last block, run it forward again from its stored start, keep its $L/k$ activations, go back through it, and throw them away. Then the next block. At most

$$
k+\frac Lk
$$

activations are in memory. The derivative $1-L/k^2$ is zero at $k=\sqrt L$, which gives $2\sqrt L$. The price is one additional forward pass.
:::

For 100 layers that is 20 stored activations instead of 100. [Chen and colleagues (2016)](https://arxiv.org/abs/1604.06174) made this standard under the name **gradient checkpointing**.

::viz{name=d4-checkpoint}

### The curvature of the output layer

What is the Hessian of softmax with cross-entropy, as a function of the scores $a$? We know the gradient: $\hat y-y$. The label $y$ is a constant, so we only have to differentiate the softmax:

$$
\frac{\partial\hat y_i}{\partial a_j}=\hat y_i([i=j]-\hat y_j)
$$

:::formula[Hessian of softmax with cross-entropy]
$$
H_a=\text{diag}(\hat y)-\hat y\hat y^\top
$$
:::

:::derive[It is a covariance matrix, so the loss is convex in the scores]
Take any vector $u$. Then

$$
\begin{aligned}u^\top H_au&=\sum_i\hat y_iu_i^2-\Big(\sum_i\hat y_iu_i\Big)^2\\&=\text{Var}(u_Y)\\&\ge0\end{aligned}
$$

where $Y$ is a class drawn with the probabilities $\hat y$. A variance is never negative. It is zero for $u=(1,\dots,1)$: adding the same number to every score changes nothing.
:::

In the worked example, $\hat y=(0.315,0.685)$, so $H_a=0.216\begin{bmatrix}1&-1\\-1&1\end{bmatrix}$. When the network is certain, the variance and with it the curvature goes to zero. That is why the loss surface becomes flat late in training.

So the loss is convex in the *scores*. It isn't convex in the *weights*, because the scores depend on them in a complicated way.

### Curvature of a whole network, without building it

The Hessian of 89,610 parameters has 8 billion entries. But often we only need its effect on one vector, for example to find the steepest curvature.

:::derive[A Hessian–vector product for the price of a few gradients]
Write $g(\theta)=\nabla\mathscr L(\theta)$. The product $Hv$ is the derivative of $g$ along $v$. For a fixed $v$,

$$
Hv=\nabla_\theta\big(g(\theta)^\top v\big)
$$

The bracket is a single number. So run backpropagation once to get $g$, form the number $g^\top v$, and run backpropagation through *that*. ([Pearlmutter, 1994](https://doi.org/10.1162/neco.1994.6.1.147))
:::

What does the full Hessian consist of? Differentiate $\nabla_\theta\mathscr L=J^\top\nabla_a\ell$ once more, where $J=\partial a/\partial\theta$:

$$
H=\underbrace{J^\top H_aJ}_{\text{Gauss–Newton}}+\sum_c(\hat y_c-y_c)\,\nabla_\theta^2a_c
$$

The first part is never negative, because $H_a$ isn't. The second is weighted by the errors $\hat y-y$, and disappears when the network fits its data. So near a good solution the surface looks like a bowl, although the problem isn't convex. The first part is also the **Fisher information** of the model, which returns in chapter 6.

```python
import numpy as np
rng = np.random.default_rng(0)
softmax = lambda a: np.exp(a - a.max()) / np.exp(a - a.max()).sum()
a, y = rng.normal(size=4), np.eye(4)[1]
p, h = softmax(a), 1e-5
num = np.array([(softmax(a + h * e) - softmax(a - h * e)) / (2 * h) for e in np.eye(4)])
H = np.diag(p) - np.outer(p, p)
assert np.allclose(num, H) and np.linalg.eigvalsh(H)[0] > -1e-12
u = rng.normal(size=4)
assert np.isclose(u @ H @ u, p @ u**2 - (p @ u)**2)        # a variance

W, x, v = rng.normal(size=(4, 3)), rng.normal(size=3), rng.normal(size=(4, 3))
grad = lambda W: np.outer(softmax(W @ x) - y, x)
Hv = np.outer((np.diag(softmax(W @ x)) - np.outer(softmax(W @ x), softmax(W @ x))) @ (v @ x), x)
assert np.allclose(Hv, (grad(W + h * v) - grad(W - h * v)) / (2 * h))   # never built the Hessian
```

:::answer[Prove it yourself: with two levels of checkpoints, how does the memory grow?]
Use the trick again inside each block. With $k_1$ blocks, each divided into $k_2$ smaller ones, you store at most $k_1+k_2+\frac L{k_1k_2}$. All three are equal at the best point, so each is $L^{1/3}$ and the total is $3L^{1/3}$. The price is a second additional forward pass. With $r$ levels it is $(r+1)L^{1/(r+1)}$ of memory for about $r$ additional passes.
:::

## Common mistakes

:::trap[Seven ways to get it wrong]
1. **Forgetting $g'(a)$.** The shapes still match, so nothing crashes. Turn on the bug in the gradient check to see it.
2. **Using $W$ instead of $W^\top$** on the way back. With square layers this also runs without an error.
3. **Updating a layer before you have finished going back through it.** The delta for layer $i-1$ needs the *old* $W_i$. Compute every gradient first, then update.
4. **Applying softmax twice.** Library losses such as PyTorch's [`CrossEntropyLoss`](https://docs.pytorch.org/docs/2.8/generated/torch.nn.CrossEntropyLoss.html) expect raw scores.
5. **Not resetting the gradients** between batches, so old ones keep adding up.
6. **Starting with all weights equal.** Neurons in a layer then get equal gradients and stay copies of each other. Chapter 10 covers this.
7. **Computing $\log\hat y$ after the softmax.** If $\hat y$ underflows to 0 you get infinity. Compute the loss from the scores instead.
:::

## How it compares with similar ideas

| | What it is | Don't confuse it with |
|---|---|---|
| **Backpropagation** | A way to *compute* the gradient | The training algorithm as a whole |
| **Gradient descent** | A way to *use* the gradient | Backpropagation. Adam uses the same gradients differently. |
| **Numerical gradient** | A slow approximation from nudging each weight | An alternative for training. It is for testing. |
| **Automatic differentiation** | The general method for any program. Backprop is its **reverse mode** applied to a scalar loss. | Symbolic algebra. No formula for the whole gradient is ever written out. |

:::beyond[why backwards and not forwards?]
The chain rule can be multiplied from either end. Going forwards carries the effect of **one input** on everything, so you need one sweep per weight. Going backwards carries the effect of everything on **one output**. A loss is a single number with thousands of weights behind it, so backwards wins. The survey by [Baydin et al.](https://arxiv.org/abs/1502.05767) compares both modes.
:::

**Cross-entropy or squared error for classes?** Put squared error, $\frac12\sum_j(\hat y_j-y_j)^2$, after a softmax and the gradient of the scores becomes

$$
\frac{\partial\mathscr L}{\partial a_i}=\hat y_i\Big[(\hat y_i-y_i)-\sum_j\hat y_j(\hat y_j-y_j)\Big]
$$

The extra factor $\hat y_i$ is the problem. If the network is confidently wrong, the true class has $\hat y_\ell\approx0$, so its gradient is about 0 too, just when it should be largest. With cross-entropy, the $1/\hat y_\ell$ from the logarithm cancels that factor and leaves $\hat y-y$.

## Practice

::::practice[Try these before opening the answers]
1. A network has sizes 4–8–3. How many parameters does it have?

:::answer
$(4\times8+8)+(8\times3+3)=40+27=67$.
:::

2. A softmax outputs $[0.7,\ 0.2,\ 0.1]$ and the true class is the second. Find the loss and $\delta_L$.

:::answer
The loss is $-\log0.2=1.609$. $\delta_L=[0.7,\ 0.2-1,\ 0.1]=[0.7,\ -0.8,\ 0.1]$. The entries add up to 0, as they always do here.
:::

3. From the worked example, take $\delta_2=[-0.077,\ 0.265]$ and $h_1=[0.5,\ 0.750]$. Find $\nabla W_2$.

:::answer
$\nabla W_2=\delta_2h_1^\top=\begin{bmatrix}-0.039&-0.058\\0.133&0.199\end{bmatrix}$. With unrounded values the second row is $[0.132,\ 0.199]$.
:::

4. A ReLU neuron has $a=-2$ for one example. What gradient do its incoming weights get from that example?

:::answer
Zero. $g'(-2)=0$, so $\delta=0$ for that neuron, and so is $\delta\,h^\top$. If this happens for every example, the neuron never recovers. That is a dead ReLU.
:::
::::

## In short

:::summary
- Forward: $a_i=W_ih_{i-1}+b_i$, then $h_i=g(a_i)$. Store them.
- Linear output goes with squared error; softmax goes with cross-entropy.
- Backward: start with $\hat y-y$, multiply by $W^\top$, multiply by $g'$, repeat.
- A weight's gradient is the delta it feeds times the activation it carries.
- One gradient costs about three forward passes, and memory for the activations.
- Check a new backward pass against centred differences.
:::
