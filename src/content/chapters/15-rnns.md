---
n: 15
title: Recurrent networks
blurb: So far every input had a fixed size and stood alone. Sentences don't work like that.
part: Sequences
source: Lecture 14
---
## The problem

A feedforward network needs an input of fixed size. A convolutional network for pictures of $32\times32$ gets exactly that. Word2vec sees a window of $k$ words. And each input is treated on its own: what the network said about the last picture has no effect on the next.

Many tasks are different:

| Task | Input | Output |
|---|---|---|
| Completing a word | the letters so far | the next letter, at every step |
| Tagging parts of speech | the words of a sentence | noun, verb, … for each word |
| Judging a film review | all words | one answer, at the end |
| Recognising an activity | the pictures of a video | one answer, at the end |

They share two features. The **length varies**, and the inputs **depend on each other**: after the adjective "social", a noun is very likely. These are called **sequence learning problems**, and each input belongs to one **time step**.

So we wish for a model that
1. takes the dependence between the inputs into account,
2. accepts any number of inputs,
3. computes the same function at every time step.

## The intuition

:::idea
Read one input at a time and keep a **state**, a vector that sums up everything so far. At every step, compute the new state from the old state and the new input, always with the same weights.
:::

:::intuition[Following a story]
When you listen to a story, you don't memorise every word. You keep a picture of the situation in your head, and each sentence changes it a little. The same head handles a short story and a long one.

**Where the analogy breaks down**
- Your picture of the story grows with the story. The state has a fixed number of values, so something has to be overwritten.
- You decide what is worth remembering. The simple network in this chapter rewrites its whole state at every step. Chapter 16 fixes that.
:::

## The model

**First attempt.** Compute an output from each input alone, with the same weights at each step: $s_i=\sigma(Ux_i+b)$. This handles any length, because we just make more copies. But the inputs know nothing of each other.

**Second attempt.** Feed all previous inputs in at each step. Then the function changes with the step: $y_1=f_1(x_1)$, $y_2=f_2(x_1,x_2)$, and so on. A sequence of 100 inputs needs 100 different functions. This breaks wishes 2 and 3.

**The solution** is a recurrent connection, from one state to the next.

:::formula[Recurrent neural network]
$$
\begin{aligned}s_t&=\sigma(Ux_t+Ws_{t-1}+b)\\y_t&=O(Vs_t+c)\end{aligned}
$$
:::

| Symbol | Meaning | Size |
|---|---|---|
| $x_t$ | input at time step $t$ | $n$ |
| $s_t$ | state after step $t$; $s_0$ is the start state | $d$ |
| $y_t$ | output, for instance probabilities of $k$ classes | $k$ |
| $U$ | from the input to the state | $d\times n$ |
| $W$ | from the old state to the new one | $d\times d$ |
| $V$ | from the state to the output | $k\times d$ |
| $b,c$ | biases | $d$ and $k$ |
| $\sigma$ | the activation function of the state, usually $\tanh$ | |
| $O$ | the output function, such as softmax | |

The parameters $U,W,V,b,c$ are **shared by all time steps**. So the number of parameters doesn't depend on the length of the sequence.

:::wrong["$U\in\mathbb R^{n\times d}$, $V\in\mathbb R^{d\times k}$"]
The lecture gives these sizes. They don't fit its own formula $Ux_t$ with a column vector $x_t\in\mathbb R^n$. For that, $U$ needs $n$ columns, so it is $d\times n$. In the same way, $V$ is $k\times d$.
:::

::viz{name=15-rnn}

Switch off the recurrent connection. In "deep", the first *e* is followed by *e*, the second by *p*. A network without memory can't tell them apart. The best it can do is 50:50, and its total loss can't fall below $2\ln2\approx1.39$.

The whole story in one film: unrolling, reading, and learning backwards through time:

::viz{name=f15-rnn}

## Training: backpropagation through time

At every step, the network makes a prediction and pays a loss. The total loss is the sum:

$$
\begin{aligned}\mathscr L(\theta)&=\sum_{t=1}^T\mathscr L_t(\theta)\\\mathscr L_t(\theta)&=-\log y_{t,\ell_t}\end{aligned}
$$

Here $\ell_t$ is the true class at step $t$, and $y_{t,\ell_t}$ the probability the network gave it.

**The output weights $V$** are easy. Each term is an ordinary output layer: $\frac{\partial\mathscr L}{\partial V}=\sum_t\frac{\partial\mathscr L_t}{\partial V}$, as in chapter 4.

**The recurrent weights $W$** are harder. $\mathscr L_4$ depends on $s_4$, which depends on $W$ and on $s_3$. But $s_3$ depends on $W$ too, and so on back to $s_1$. We have to add up the gradients along **all** these paths.

:::derive[The gradient of W]
Such a network is called **ordered**: the states are computed one after another. When we differentiate $s_4$, we can't treat $s_3$ as a constant. The total derivative has two parts:

- the **explicit** part $\frac{\partial^+s_4}{\partial W}$, where $s_3$ is held fixed,
- the **implicit** part, through $s_3$.

$$
\frac{\partial s_4}{\partial W}=\frac{\partial^+s_4}{\partial W}+\frac{\partial s_4}{\partial s_3}\frac{\partial s_3}{\partial W}
$$

Now do the same with $\frac{\partial s_3}{\partial W}$, then with $\frac{\partial s_2}{\partial W}$:

$$
\begin{aligned}\frac{\partial s_4}{\partial W}&=\frac{\partial^+s_4}{\partial W}+\frac{\partial s_4}{\partial s_3}\frac{\partial^+s_3}{\partial W}\\&\quad+\frac{\partial s_4}{\partial s_3}\frac{\partial s_3}{\partial s_2}\frac{\partial^+s_2}{\partial W}\\&\quad+\frac{\partial s_4}{\partial s_3}\frac{\partial s_3}{\partial s_2}\frac{\partial s_2}{\partial s_1}\frac{\partial^+s_1}{\partial W}\end{aligned}
$$

The products of neighbours can be written in short as $\frac{\partial s_4}{\partial s_k}$, with $\frac{\partial s_4}{\partial s_4}=I$.
:::

:::slow[count the paths in the smallest RNN]
Take one linear unit, $s_t=w\,s_{t-1}+x_t$, with $s_0=0$ and the inputs $1,0,0$. Let $w=0.5$.

1. **Forward:** $s_1=1$, $s_2=0.5$, $s_3=0.25$. In general $s_3=w^2$.
2. **The answer we expect:** $\frac{ds_3}{dw}=2w=1$.
3. **Now with the formula.** The weight is used at three places.

| Place | Explicit part | Way to $s_3$ | Product |
|---|---|---|---|
| step 3 | $s_2=0.5$ | $1$ | $0.5$ |
| step 2 | $s_1=1$ | $w=0.5$ | $0.5$ |
| step 1 | $s_0=0$ | $w^2=0.25$ | $0$ |

4. **Sum:** $1$. It fits.

The column "way to $s_3$" is the product that causes all the trouble: one factor $w$ for each step back. For an input 50 steps ago it would be $0.5^{50}\approx10^{-15}$.
:::

:::formula[Backpropagation through time (BPTT)]
$$
\frac{\partial\mathscr L_t}{\partial W}=\frac{\partial\mathscr L_t}{\partial s_t}\sum_{k=1}^t\frac{\partial s_t}{\partial s_k}\frac{\partial^+s_k}{\partial W}
$$
:::

::viz{name=15-bptt}

Each bar is one term of the sum. Add training steps and watch the early terms shrink against the last one.

:::derive[The explicit derivative, entry by entry]
$\frac{\partial^+s_k}{\partial W}$ is the derivative of a vector by a matrix, so it has three indices. Look at one entry. With $a_k=Ux_k+Ws_{k-1}+b$ and $s_k=\sigma(a_k)$:

$$
a_{kp}=\sum_{i=1}^dW_{pi}\,s_{k-1,i}+\dots
$$

The weight $W_{qr}$ appears in it only if $p=q$, and then it is multiplied by $s_{k-1,r}$. Therefore

$$
\frac{\partial^+s_{kp}}{\partial W_{qr}}=\begin{cases}\sigma'(a_{kp})\,s_{k-1,r}&p=q\\0&\text{otherwise}\end{cases}
$$

Most entries are zero, so no program stores this tensor. If $\delta_k=\frac{\partial\mathscr L_t}{\partial a_k}$ is known, the whole term is just the outer product $\delta_k\,s_{k-1}^\top$.
:::

## Vanishing and exploding gradients

The factor $\frac{\partial s_t}{\partial s_k}$ is a long product:

$$
\frac{\partial s_t}{\partial s_k}=\frac{\partial s_t}{\partial s_{t-1}}\frac{\partial s_{t-1}}{\partial s_{t-2}}\cdots\frac{\partial s_{k+1}}{\partial s_k}
$$

:::derive[How large can it be?]
Take one factor. $s_j=\sigma(a_j)$ is computed entry by entry, so $\frac{\partial s_j}{\partial a_j}$ is a diagonal matrix with the slopes $\sigma'(a_{ji})$. And $\frac{\partial a_j}{\partial s_{j-1}}=W$. Together:

$$
\frac{\partial s_j}{\partial s_{j-1}}=\text{diag}(\sigma'(a_j))\,W
$$

The norm of a product is at most the product of the norms. The slopes have an upper limit $\gamma$: it is $\frac14$ for the logistic function and $1$ for tanh. Let $\lambda$ be the norm of $W$ (its largest singular value). Then

$$
\left\lVert\frac{\partial s_j}{\partial s_{j-1}}\right\rVert\le\gamma\lambda
$$

$$
\left\lVert\frac{\partial s_t}{\partial s_k}\right\rVert\le(\gamma\lambda)^{t-k}
$$
:::

:::key
- If $\gamma\lambda<1$, the gradient **must vanish** as $t-k$ grows. The network can't learn that something long ago mattered.
- If $\gamma\lambda>1$, the gradient **can explode**. It doesn't have to: this is only an upper bound.
:::

::viz{name=15-size}

[Bengio and colleagues (1994)](https://doi.org/10.1109/72.279181) described the problem, and [Pascanu and colleagues (2013)](https://proceedings.mlr.press/v28/pascanu13.html) derived these conditions.

**What helps?**
- **Truncated BPTT:** only go back $\tau$ steps. This is cheap, and it limits the product. The price is that dependencies longer than $\tau$ steps get no gradient at all. Try the slider in the animation above.
- **Gradient clipping** against explosions: if the gradient is longer than a limit, scale it down to that limit (chapter 5).
- **Gates** against vanishing: LSTM and GRU, in the next chapter.

:::beyond[both directions, and several layers]
When the whole sequence is known from the start, a second network can read it from right to left. Joining both states gives a **bidirectional** RNN, in which each step knows the words on both sides. It can't be used to predict the next word, because it would see it. Recurrent layers can also be stacked: the states of one layer are the inputs of the next. The [translation model of Bahdanau and colleagues](https://arxiv.org/abs/1409.0473) uses a bidirectional encoder, and [Sutskever and colleagues](https://arxiv.org/abs/1409.3215) use four layers.
:::

## Worked example

:::example[BPTT with a single unit]
Take $s_t=\tanh(ws_{t-1}+x_t)$ with $w=0.5$, $s_0=0$ and the inputs $1,0,0$. How does $s_3$ change with $w$?

**Forward**
- $s_1=\tanh(1)=0.7616$
- $s_2=\tanh(0.5\times0.7616)=0.3634$
- $s_3=\tanh(0.5\times0.3634)=0.1797$

**Slopes** $1-s_t^2$: $\;0.4200,\;0.8680,\;0.9677$

**One term for each step**
- $k=3$: $0.9677\times s_2=0.3517$
- $k=2$: $\frac{\partial s_3}{\partial s_2}=0.9677\times0.5=0.4839$, times $0.8680\times s_1=0.6610$, gives $0.3198$
- $k=1$: the explicit part is $0.4200\times s_0=0$

The sum is $\frac{\partial s_3}{\partial w}=0.6715$. If we had treated $s_2$ as a constant, we would have found only $0.3517$, about half of the true value.
:::

## In code

```python
import numpy as np

def forward(w, x):
    s = [0.0]
    for v in x:
        s.append(np.tanh(w * s[-1] + v))
    return s

def bptt(w, x):
    s, grad, back = forward(w, x), 0.0, 1.0     # back = d s_T / d s_k
    for k in range(len(x), 0, -1):
        slope = 1 - s[k] ** 2
        grad += back * slope * s[k - 1]         # explicit part at step k
        back *= slope * w                       # one step further into the past
    return grad

x, w, h = [1.0, 0.0, 0.0], 0.5, 1e-6
g = bptt(w, x)
print(round(g, 4))                              # 0.6715
assert np.isclose(g, (forward(w + h, x)[-1] - forward(w - h, x)[-1]) / (2 * h))

# the bound (gamma * lambda)^steps for a tanh network
rng = np.random.default_rng(0)
W = rng.normal(size=(20, 20))
W *= 0.9 / np.linalg.norm(W, 2)                 # largest singular value 0.9
s, J = rng.normal(size=20), np.eye(20)
for t in range(30):
    s = np.tanh(W @ s)
    J = np.diag(1 - s ** 2) @ W @ J
assert np.linalg.norm(J, 2) <= 0.9 ** 30
```

## Going deeper

:::beyond[graduate level]
This part goes further than the notes and the lectures. It uses more maths, and you can skip it on a first reading. Each result is proved here, or its source is linked. The code at the end checks the main results with numbers.
:::

A recurrent network is a dynamical system that is pushed by its inputs. That view answers what the simple bound with $\gamma\lambda$ leaves open: *when* do gradients really vanish or explode, and can we have memory without either?

### Norm or eigenvalue? Both, at different times

**The idea.** The largest singular value says how much *one* step can stretch. The largest eigenvalue says what happens in the *long run*. A matrix can be harmless in the long run and still blow signals up twentyfold on the way.

Without inputs and non-linearity, the state is $s_t=W^ts_0$. Let $\rho$ be the largest absolute eigenvalue, called the **spectral radius**. Then

$$
\rho^t\le\lVert W^t\rVert\le\lVert W\rVert^t,\qquad\lim_{t\to\infty}\lVert W^t\rVert^{1/t}=\rho
$$

:::example[A decaying matrix that explodes first]
$$
\begin{aligned}&W=\begin{bmatrix}0.9&5\\0&0.9\end{bmatrix},\\& W^t=\begin{bmatrix}0.9^t&5t\cdot0.9^{t-1}\\0&0.9^t\end{bmatrix}\end{aligned}
$$

Both eigenvalues are 0.9, so everything dies out in the end. But the corner grows at first. At $t=9$ it is $45\cdot0.9^8=19.4$.
:::

This only happens if the eigenvectors aren't perpendicular (the matrix is **non-normal**). For symmetric or orthogonal matrices, $\lVert W\rVert=\rho$, and both views agree. Real networks need this transient growth: a purely feedforward chain has only eigenvalues of 0, and still passes a signal through many stages.

### The true growth rate: Lyapunov exponents

With $\tanh$ and inputs, each step multiplies by a different matrix $J_t=\text{diag}(\phi'(a_t))\,W$. The average growth per step is the **Lyapunov exponent**:

$$
\lambda_1=\lim_{T\to\infty}\frac1T\ln\lVert J_T\cdots J_2J_1u\rVert
$$

- $\lambda_1<0$: small differences die out. The network forgets its start, and gradients vanish.
- $\lambda_1>0$: small differences grow. The network is **chaotic**, and gradients explode.

:::derive[Where chaos begins in a large random network]
Take $s_t=\tanh(Ws_{t-1})$ with independent weights of variance $g^2/d$. As in chapter 10, a large network averages out its randomness. A small difference $u$ becomes $\text{diag}(\phi')Wu$, and its mean square is multiplied by $g^2\,\mathbb E[\phi'^2]$. So

$$
\lambda_1=\tfrac12\ln\big(g^2\,\mathbb E[\phi'(a)^2]\big)
$$

For $g<1$ the state goes to 0, where $\phi'=1$, so $\lambda_1=\ln g<0$. For $g>1$ the state 0 becomes unstable, and in a large network the motion is chaotic ([Sompolinsky and colleagues, 1988](https://doi.org/10.1103/PhysRevLett.61.259)). The border is $g=1$.
:::

::viz{name=d15-lyapunov}

Inputs push units towards saturation, where $\phi'$ is small. So a driven network is calmer than a free one, and can stand a larger $g$.

### Reliable memory makes gradients vanish

This is the core of the paper by [Bengio and colleagues (1994)](https://doi.org/10.1109/72.279181), and it is deeper than "the product of small numbers is small".

:::derive[The dilemma]
To store one bit **reliably**, the state must resist noise. So there have to be two regions, for 0 and for 1, and a small disturbance inside a region must fade away. Fading means that the map contracts there: $\lVert\partial s_t/\partial s_{t-1}\rVert<1$ at every step.

But then

$$
\left\lVert\frac{\partial s_t}{\partial s_k}\right\rVert\le\prod_{j=k+1}^t\left\lVert\frac{\partial s_j}{\partial s_{j-1}}\right\rVert\to0
$$

**Exactly when the network remembers safely, the gradient that could teach it to remember vanishes.**
:::

There is a way out: a system that neither contracts nor expands, with a factor of exactly 1. It keeps information, though it doesn't correct errors. The cell state of the LSTM with an open forget gate is such a system. Another one is a network whose matrix $W$ is kept **orthogonal**, which preserves lengths exactly.

### Could we compute gradients without going back?

Yes. Differentiate the state with respect to the weights *while* moving forward. With $P_t=\frac{\partial s_t}{\partial W}$, the equation from above is already a recursion:

$$
P_t=\frac{\partial^+s_t}{\partial W}+\frac{\partial s_t}{\partial s_{t-1}}P_{t-1}
$$

This is **real-time recurrent learning**, RTRL ([Williams and Zipser, 1989](https://doi.org/10.1162/neco.1989.1.2.270)). It needs no past. But $P_t$ has $d\times d^2$ entries, and each step multiplies it by a $d\times d$ matrix.

| | Work per step | Memory |
|---|---|---|
| BPTT over $T$ steps | $O(d^2)$ | $O(Td)$, grows with time |
| RTRL | $O(d^4)$ | $O(d^3)$, constant |

It is forward mode against reverse mode again, as in chapter 4. For $d=100$, RTRL does 10,000 times the work. Truncated BPTT is the usual compromise. But remember that its gradient is **biased**: it isn't the right gradient plus noise, but systematically lacks everything older than $\tau$. More data doesn't cure that.

### The return of the linear RNN

**The idea.** The non-linearity in the recurrence prevents parallel computing. Leave it out there, and put it *between* the layers instead. What remains can be computed in parallel, and its memory can be designed.

Take $s_t=\Lambda s_{t-1}+Ux_t$ with a diagonal $\Lambda$ (possibly complex). Unrolled:

$$
s_t=\sum_{k=0}^{t-1}\Lambda^k\,U\,x_{t-k}
$$

That is a **convolution** with the endless filter $\Lambda^kU$. An entry $\lambda_i$ close to 1 gives a long memory, and $\lvert\lambda_i\rvert\le1$ can be guaranteed by construction.

:::derive[Why it can be computed in parallel]
One step is the map $s\mapsto As+b$ with $A=\Lambda$ and $b=Ux_t$. Two steps in a row are again such a map:

$$
A_2(A_1s+b_1)+b_2=(A_2A_1)\,s+(A_2b_1+b_2)
$$

So steps can be joined in pairs, the pairs in pairs, and so on. With enough processors, $T$ steps take about $\log_2T$ rounds, not $T$. With $\tanh$ in between, two steps can't be joined into one simple map, and this fails.
:::

This is the basis of the **state space models**, such as S4 ([Gu and colleagues, 2021](https://arxiv.org/abs/2111.00396)) and the linear recurrent unit ([Orvieto and colleagues, 2023](https://arxiv.org/abs/2303.06349)). They train in parallel like a transformer, and generate with a constant state like an RNN.

```python
import numpy as np
W = np.array([[0.9, 5], [0, 0.9]])
size = [np.linalg.norm(np.linalg.matrix_power(W, t), 2) for t in range(200)]
print(round(max(size), 1), int(np.argmax(size)), size[-1] < 1e-5)        # large first, then gone
assert max(size) > 19 and size[-1] < 1e-5

def exponent(g, d=600, T=300, seed=0):
    rng = np.random.default_rng(seed)
    W = g / np.sqrt(d) * rng.normal(size=(d, d))
    s, u, total = rng.normal(size=d), rng.normal(size=d), 0.0
    u /= np.linalg.norm(u)
    for t in range(T):
        s = np.tanh(W @ s); u = (1 - s**2) * (W @ u)
        n = np.linalg.norm(u); u /= n
        if t >= 100: total += np.log(n)
    return total / (T - 100)
print([round(exponent(g), 2) for g in (0.8, 1.5, 2.5)])    # below 0, then above 0
assert abs(exponent(0.8) - np.log(0.8)) < 0.05 and exponent(1.5) > 0.02 and exponent(2.5) > exponent(1.5)

rng = np.random.default_rng(1)                             # joining steps in pairs gives the same state
lam, x = np.array([0.99, 0.5]), rng.normal(size=(8, 2))
s = np.zeros(2)
for v in x: s = lam * s + v
maps = [(lam, v) for v in x]
while len(maps) > 1: maps = [(b[0] * a[0], b[0] * a[1] + b[1]) for a, b in zip(maps[::2], maps[1::2])]
assert np.allclose(maps[0][1], s)
```

:::answer[Prove it yourself: can a tanh unit remember one bit?]
Look at $s_t=\tanh(ws_{t-1})$. For $w\le1$ the only fixed point is 0, and everything is forgotten. For $w>1$ there are three: 0 and $\pm s^*$. The slope at $\pm s^*$ is $w(1-s^{*2})$, and it is below 1, so both are stable: one bit is stored. For $w=2$, $s^*=0.957$ and the slope is $0.166$. After 10 steps the gradient has shrunk by the factor $0.166^{10}\approx1.6\times10^{-8}$. The bit is safe, and the gradient is gone: the dilemma in one unit.
:::

## Common mistakes

:::trap[Easy to get wrong]
- **Counting parameters per time step.** The weights are shared. A longer sequence adds no parameters, only computation.
- **Stopping at the last step.** The gradient of $W$ has one term for every earlier step.
- **"$\gamma\lambda>1$ means explosion."** It only makes it possible.
- **Confusing the two remedies.** Clipping helps against exploding gradients. It can't bring back a gradient that has vanished.
- **Believing that a vanishing gradient is zero.** The total gradient of $W$ can be large. What vanishes is the part from distant steps, so the network only learns short dependencies.
:::

## How it compares

| | Feedforward | CNN over a sequence | RNN |
|---|---|---|---|
| Length of the input | fixed | any | any |
| Weights shared over | nothing | positions | time steps |
| How far it can look | the whole input | the receptive field | in theory, everything before |
| Steps computed in parallel | yes | yes | no, each state needs the last one |

## Practice

::::practice[Try these before opening the answers]
1. An RNN has inputs of size 50, a state of size 100 and 10 classes. How many parameters does it have?

:::answer
$U$: $100\times50=5000$. $W$: $100\times100=10{,}000$. $V$: $10\times100=1000$. Biases: $100+10$. Together 16,110.
:::

2. A network with logistic units has $\lambda=3$. Can its gradient explode?

:::answer
No. $\gamma\lambda=\frac14\times3=0.75<1$. After 20 steps, the factor is at most $0.75^{20}\approx0.003$.
:::

3. Why does the first term, $k=1$, vanish in the worked example?

:::answer
Because $s_0=0$: at step 1, $w$ is multiplied by 0, so changing it has no direct effect. With another start state the term wouldn't be 0.
:::

4. You use truncated BPTT with $\tau=20$. Can the network still use information from 50 steps ago?

:::answer
Forward, yes: the state can still carry it. But no gradient rewards the network for storing something that only pays off 50 steps later. So it learns that at best by chance.
:::
::::

## In short

:::summary
- An RNN keeps a state: $s_t=\sigma(Ux_t+Ws_{t-1}+b)$. The same weights serve every time step.
- The total loss is the sum over the time steps.
- BPTT adds up one gradient term for every earlier step.
- The term from $t-k$ steps back is bounded by $(\gamma\lambda)^{t-k}$. It vanishes for $\gamma\lambda<1$ and may explode for $\gamma\lambda>1$.
- Truncation and clipping treat the symptoms. Gates treat the cause of vanishing.
:::
