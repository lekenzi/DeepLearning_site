---
n: 16
title: LSTM and GRU
blurb: A recurrent network rewrites its whole memory at every step. Gates let it decide what to write, read and forget.
part: Sequences
source: Lecture 15
---
## The problem

The state of an RNN has a fixed size, and every new input changes all of it. After many steps, nothing recognisable is left of the early inputs. On the way back, the same happens to the gradient: it is hard to hold step $t-k$ responsible for an error at step $t$.

:::example[A review with a turn]
*"The first half of the movie was dry but the second half really picked up pace. The lead actor delivered an amazing performance."*

To judge this review, a reader should **forget** the many filler words, **read** the words that carry a feeling, such as "amazing", and **write** the result into memory. An RNN treats every word the same way.
:::

## The intuition

:::idea
Give the state a set of valves, called **gates**. Each gate is a number between 0 and 1 for every entry of the state. The network learns when to open and close them.
:::

:::intuition[A small whiteboard]
Compute $ac(bd+a)+ad$ for $a=1,b=3,c=5,d=11$ on a board with room for three lines.

- **Selective write:** you don't write down every step, only $ac=5$ and $bd=33$.
- **Selective read:** for the next line, $bd+a=34$, you only need $bd$.
- **Selective forget:** now the board is full. $bd$ isn't needed any more, so you wipe it and write $ac(bd+a)=170$. Later $ad=11$, and finally $181$.

**Where the analogy breaks down**
- On the board, a line is either there or wiped. A gate can keep 70% of a value.
- You know what the task needs. The network has to find out from the training data, by gradient descent.
- You wipe one line at a time. The gates act on all entries of the state at once.
:::

## Building the LSTM

LSTM stands for **long short-term memory**. It has two vectors: the **cell state** $s_t$, which is the memory, and the **output** $h_t$, the part shown to the outside. All products $\odot$ are taken entry by entry.

**Selective write.** Don't pass on the whole state, only a fraction of each entry. The **output gate** $o_t$ decides which:

$$
h_t=o_t\odot\tanh(s_t)
$$

**Selective read.** From the last output and the new input, compute a candidate for the memory, exactly as an RNN would:

$$
\tilde s_t=\tanh(Wh_{t-1}+Ux_t+b)
$$

Not all of it is useful. The **input gate** $i_t$ decides how much to take in: $i_t\odot\tilde s_t$.

**Selective forget.** We could simply add this to the old state, $s_t=s_{t-1}+i_t\odot\tilde s_t$. But sometimes old content should go. The **forget gate** $f_t$ decides how much of it stays:

$$
s_t=f_t\odot s_{t-1}+i_t\odot\tilde s_t
$$

How does the network know the right gate values? It learns them. Every gate is a small layer of its own, with a logistic function to keep it between 0 and 1.

:::formula[LSTM]
$$
\begin{aligned}o_t&=\sigma(W_oh_{t-1}+U_ox_t+b_o)\\i_t&=\sigma(W_ih_{t-1}+U_ix_t+b_i)\\f_t&=\sigma(W_fh_{t-1}+U_fx_t+b_f)\\[4pt]\tilde s_t&=\tanh(Wh_{t-1}+Ux_t+b)\\s_t&=f_t\odot s_{t-1}+i_t\odot\tilde s_t\\h_t&=o_t\odot\tanh(s_t)\end{aligned}
$$
:::

| Symbol | Meaning |
|---|---|
| $s_t$ | cell state, the memory (often written $c_t$) |
| $h_t$ | output of the cell, also used by the gates in the next step |
| $\tilde s_t$ | candidate: what could be written |
| $o_t,i_t,f_t$ | output, input and forget gate, all between 0 and 1 |
| $W_\ast,U_\ast,b_\ast$ | weights and biases, one set for each gate and one for the candidate |

:::note[σ or tanh?]
The lecture writes $\sigma$ in all six lines. In the gates it must be the logistic function. For the candidate and the output, $\sigma$ stands for any activation function, and in practice it is $\tanh$. It has to be able to give negative values, or the memory could never go down. The numbers in the lecture's figures are negative in places too.
:::

::viz{name=16-lstm}

In this small cell, the weights are set by hand, so that you can see each gate do its job. Close the input gate completely and nothing gets in. Close the forget gate (bias $-3$) and the cell remembers one word at a time.

The same step with columns of numbers, gate by gate:

::viz{name=f16-lstm}

And over a whole sentence. Try your own review:

::viz{name=f16-review}

:::trap[A misleading name]
$f_t=1$ means **keep everything**, and $f_t=0$ means forget. "Keep gate" would be a better name.
:::

The first version of the LSTM, by [Hochreiter and Schmidhuber (1997)](https://doi.org/10.1162/neco.1997.9.8.1735), had no forget gate. [Gers and colleagues (2000)](https://doi.org/10.1162/089976600300015015) added it.

## GRU: the same idea with less

The **gated recurrent unit** has only one vector, the state, and two gates.

:::formula[GRU]
$$
\begin{aligned}o_t&=\sigma(W_os_{t-1}+U_ox_t+b_o)\\i_t&=\sigma(W_is_{t-1}+U_ix_t+b_i)\\[4pt]\tilde s_t&=\tanh(W(o_t\odot s_{t-1})+Ux_t+b)\\s_t&=(1-i_t)\odot s_{t-1}+i_t\odot\tilde s_t\end{aligned}
$$
:::

- There is no separate forget gate. What is written and what is kept add up to 1. To write something new, the unit has to forget.
- The gates look at $s_{t-1}$ directly. There is no hidden part of the memory.

Most papers call $i_t$ the **update gate** and $o_t$ the **reset gate**. The GRU comes from [Cho and colleagues (2014)](https://arxiv.org/abs/1406.1078).

:::note[Two conventions]
Lecture 16 writes the last line as $s_t=i_t\odot s_{t-1}+(1-i_t)\odot\tilde s_t$. There, $i_t$ says how much to *keep*. Both versions are in use, and both can express the same things. Just don't mix them.
:::

**How many parameters?** With $n$ inputs and $d$ units, one block $(W,U,b)$ has $d^2+dn+d$ of them. An RNN has 1 block, a GRU 3, an LSTM 4 (not counting the output layer).

::viz{name=f16-gru}

## Why the gradient survives

In an RNN, the gradient passes through the product $\prod_j\text{diag}(\sigma'(a_j))W$. That is the same matrix over and over. In an LSTM there is another way.

A gradient vanishes only if it vanishes along **every** path. So it is enough to find **one** path on which it survives.

:::derive[The path through the cell states]
Go back from the loss through $h_t$, and then along the states $s_t\to s_{t-1}\to\dots\to s_k$. Call the gradient along this path $t_0$:

$$
t_0=\frac{\partial\mathscr L_t}{\partial h_t}\frac{\partial h_t}{\partial s_t}\frac{\partial s_t}{\partial s_{t-1}}\cdots\frac{\partial s_{k+1}}{\partial s_k}
$$

**First factor:** $h_t$ is directly connected to the loss, so nothing vanishes here.

**Second factor:** each $h_{t,i}$ depends only on $s_{t,i}$. So this is a diagonal matrix with the entries of $o_t\odot\tanh'(s_t)$.

**The others:** $s_t=f_t\odot s_{t-1}+i_t\odot\tilde s_t$. The gates and $\tilde s_t$ also depend on $s_{t-1}$, through $h_{t-1}$. Those are other paths. On ours, they count as constants, and

$$
\frac{\partial^+s_t}{\partial s_{t-1}}=\text{diag}(f_t)
$$

So in total, with $f$ multiplied entry by entry:

$$
\begin{aligned}t_0=\frac{\partial\mathscr L_t}{\partial h_t}\;&\text{diag}\big(o_t\odot\tanh'(s_t)\big)\\&\text{diag}\big(f_t\odot\dots\odot f_{k+1}\big)\end{aligned}
$$
:::

:::key
On this path there is **no weight matrix and no activation slope** between the time steps, only forget gates. If they are close to 1, the gradient passes through almost unchanged. If the gate was closed, the gradient vanishes too, and rightly: $s_k$ had no influence, so it isn't to blame.
:::

::viz{name=16-gradient}

Two honest remarks. First, open gates aren't guaranteed. With forget gates near 0.5, as at a start with zero bias, the gradient of an LSTM vanishes too. It is only slower than in the RNN. That is why many people start $b_f$ at 1 or higher. [Jozefowicz and colleagues (2015)](https://proceedings.mlr.press/v37/jozefowicz15.html) found that a bias of 1 closes the gap between LSTM and GRU. Second, the solid line in the animation is the complete gradient, over all paths. The dashed one is $f_t\odot\dots\odot f_{k+1}$ alone.

Watch the gradient travel:

::viz{name=f16-gradient}

### Exploding gradients remain

There are also paths that go through the gates: from $h_t$ to $o_t$, to $h_{t-1}$, and so on. On these, each step multiplies by a weight matrix such as $W_o$, together with bounded factors of norm at most $K$. So along one of them

$$
\lVert t_1\rVert\le\left\lVert\frac{\partial\mathscr L_t}{\partial h_t}\right\rVert\big(K\lVert W_o\rVert\big)^{t-k+1}
$$

With large weights this can explode. One exploding path is enough to spoil the whole sum. The remedy is **gradient clipping**: if the norm of the gradient exceeds a limit, scale it down, and keep the direction.

:::beyond[which parts matter?]
[Greff and colleagues (2015)](https://arxiv.org/abs/1503.04069) compared eight variants of the LSTM. None was clearly better than the standard one. The parts that mattered most were the forget gate and the activation function at the output. [Chung and colleagues (2014)](https://arxiv.org/abs/1412.3555) found GRU and LSTM comparable, and both better than a plain tanh network.
:::

## Worked example

:::example[One step, and one hundred]
**One step of one cell.** The old state is $s_{t-1}=2$. The gates are $f=0.9$, $i=0.2$, $o=0.6$, and the candidate is $\tilde s=-0.5$.

$$
\begin{aligned}s_t&=0.9\times2+0.2\times(-0.5)=1.7\\h_t&=0.6\times\tanh(1.7)=0.561\end{aligned}
$$

The candidate disagrees with the memory, but the input gate is nearly closed. So the state hardly moves.

**One hundred steps.** With a forget gate of $0.99$ at every step, the path through the states keeps $0.99^{100}=0.37$ of the gradient. In an RNN with the factor $0.9$ per step, only $0.9^{100}=0.000027$ is left.

**Parameters** for $n=100$ inputs and $d=200$ units: one block has $200\times200+200\times100+200=60{,}200$. So RNN 60,200, GRU 180,600, LSTM 240,800.
:::

## In code

```python
import numpy as np
rng = np.random.default_rng(0)
sigmoid = lambda a: 1 / (1 + np.exp(-a))
n, d = 3, 4
W, U = rng.normal(size=(4, d, d)) * 0.3, rng.normal(size=(4, d, n)) * 0.3
b = np.zeros((4, d)); b[0] = 3.0                # forget gate starts open

def lstm_step(s, h, x):
    a = W @ h + U @ x + b                       # four blocks at once
    f, i, o = sigmoid(a[0]), sigmoid(a[1]), sigmoid(a[2])
    s = f * s + i * np.tanh(a[3])
    return s, o * np.tanh(s), f

xs = rng.normal(size=(20, n))
def run(s):
    h, keep = np.zeros(d), np.ones(d)
    for x in xs:
        s, h, f = lstm_step(s, h, x)
        keep = keep * f
    return s, keep

s0, eps = np.zeros(d), 1e-6
_, keep = run(s0)
J = np.array([(run(s0 + eps * e)[0] - run(s0 - eps * e)[0]) / (2 * eps) for e in np.eye(d)]).T
print(np.diag(J).round(3), keep.round(3))       # full gradient, and the forget-gate path
assert np.linalg.norm(J, 2) > 0.1               # still alive after 20 steps
assert W.size + U.size + b.size == 4 * (d * d + d * n + d)
```

## Common mistakes

:::trap[Easy to get wrong]
- **"LSTMs have no vanishing gradients."** They have a path on which the gradient needn't vanish, provided that the forget gates stay open.
- **"LSTMs solve exploding gradients."** They don't. Use clipping.
- **Using softmax for the gates.** Each entry of a gate is decided separately, by a logistic function.
- **Mixing up $s_t$ and $h_t$.** $s_t$ is the memory. $h_t$ is what the next layer and the gates see.
- **Counting only the gates.** The candidate needs weights too: 4 blocks for the LSTM, 3 for the GRU.
:::

## How it compares

| | RNN | GRU | LSTM |
|---|---|---|---|
| Vectors passed on | $s$ | $s$ | $s$ and $h$ |
| Gates | none | 2 | 3 |
| Forgetting and writing | everything is rewritten | tied: $1-i$ and $i$ | separate: $f$ and $i$ |
| Parameter blocks | 1 | 3 | 4 |
| Can the memory grow beyond 1? | no (tanh) | no | yes, it is a sum |
| Long dependencies | poor | good | good |

The fifth row explains why an LSTM can count: with $f=1$ and $i=1$, it can add 1 at every step.

## Practice

::::practice[Try these before opening the answers]
1. Which gate values turn an LSTM cell into a memory that never changes?

:::answer
$f=1$ and $i=0$. Then $s_t=s_{t-1}$.
:::

2. Which gate values turn an LSTM into something close to a plain RNN?

:::answer
$f=0$, $i=1$, $o=1$. Then $s_t=\tanh(Wh_{t-1}+Ux_t+b)$ and $h_t=\tanh(s_t)$. That is an RNN with one more tanh.
:::

3. A GRU should keep its state unchanged. Which gate does the work, and what about the other one?

:::answer
$i_t=0$ gives $s_t=s_{t-1}$. The reset gate then has no effect, because the candidate isn't used.
:::

4. With $b_f=0$ and small weights, what fraction of the gradient survives 10 steps on the direct path? And with $b_f=3$?

:::answer
$\sigma(0)^{10}=0.5^{10}\approx0.001$, and $\sigma(3)^{10}=0.953^{10}\approx0.61$.
:::
::::

## In short

:::summary
- An RNN overwrites its memory at every step. Gates make writing, reading and forgetting selective.
- LSTM: $s_t=f_t\odot s_{t-1}+i_t\odot\tilde s_t$ and $h_t=o_t\odot\tanh(s_t)$.
- GRU: one vector, two gates, and $s_t=(1-i_t)\odot s_{t-1}+i_t\odot\tilde s_t$.
- Along the cell states, the gradient is only multiplied by forget gates. It vanishes when the state had no influence.
- Gradients can still explode, so clip them.
:::
