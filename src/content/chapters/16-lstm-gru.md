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

:::slow[multiply by 0.5, or by 0.95?]
Compare how much of a gradient is left after going back many steps.

| Steps back | Plain RNN, factor 0.5 | LSTM, $f=0.95$ | LSTM, $f=0.99$ |
|---|---|---|---|
| 10 | 0.001 | 0.60 | 0.90 |
| 50 | $10^{-15}$ | 0.08 | 0.61 |
| 100 | $10^{-30}$ | 0.006 | 0.37 |

1. **Both columns are products.** The LSTM hasn't abolished the product. It has changed the factor.
2. **Where does the factor come from?** In a plain RNN it is $\sigma'(a)\cdot w$. The slope of the sigmoid is at most $0.25$, so it is almost always small. In the LSTM it is the *output* of a sigmoid, which can be as close to 1 as you like.
3. **Who chooses it?** The network does, anew at each step and for each unit. For "the plot was great, but …" it can hold one unit at $0.99$ and clear another.

If $f=0.5$, the gradient vanishes just as in an RNN. But then the state has been forgotten too. The gradient fades *exactly* as fast as the memory, and that is fair: what has no influence on the output deserves no gradient.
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

## Going deeper

:::beyond[graduate level]
This part goes further than the notes and the lectures. It uses more maths, and you can skip it on a first reading. Each result is proved here, or its source is linked. The code at the end checks the main results with numbers.
:::

Why do gates have exactly this form? One can *derive* them. The key is to read a gate as a clock.

### A forget gate is a time constant

**The idea.** A leaky bucket loses a fixed share of its water per minute. The share tells you how long it remembers a pour.

With a constant gate $f$, what was written $k$ steps ago is still there with the share $f^k$. Write $f=e^{-1/\tau}$. Then $f^k=e^{-k/\tau}$: after $\tau$ steps, about 37% are left.

$$
\tau=-\frac1{\ln f}\approx\frac1{1-f}
$$

| $f$ | $\tau$ in steps |
|---|---|
| 0.5 | 1.4 |
| 0.9 | 9.5 |
| 0.99 | 99.5 |
| 0.999 | 999.5 |

To remember 100 steps, the gate must be at 0.99. In terms of the sigmoid that is a bias of $\ln99\approx4.6$, not 1.

### Gates from one demand: time may be stretched

**The idea.** Somebody speaks slowly, somebody else quickly. A good model should handle both without new weights. Ask for this, and gates appear by themselves ([Tallec and Ollivier, 2018](https://arxiv.org/abs/1804.11188)).

:::derive[From a stretched clock to a GRU]
Start with a simple leaky network in continuous time:

$$
\frac{ds}{dt}=\tanh(Wh+Ux+b)-s
$$

Now let the input run on another clock $c(t)$, sometimes fast, sometimes slow. If the network is to do the same thing on the new clock, the chain rule gives

$$
\frac{ds}{dt}=\frac{dc}{dt}\,\big(\tanh(Wh+Ux+b)-s\big)
$$

Go back to discrete steps of length 1, and write $i_t=\frac{dc}{dt}$ for the speed of the clock:

$$
s_t=(1-i_t)\,s_{t-1}+i_t\,\tanh(Wh_{t-1}+Ux_t+b)
$$

We don't know the speed of the clock. So let the network estimate it from what it sees: $i_t=\sigma(W_ih_{t-1}+U_ix_t+b_i)$. That is the GRU, without its reset gate. $\blacksquare$
:::

So $i_t$ is the network's guess of *how much time has passed for this unit*. Nothing happens: the clock stands still, $i_t=0$, and the state is kept. Something important: the clock jumps. The LSTM loosens the coupling by using $f_t$ and $i_t$ independently.

:::key[A start that follows from it]
If the task has dependencies of up to $T_{\max}$ steps, the units should start with time constants spread between 1 and $T_{\max}$. Since $\sigma(b)=1-\frac1\tau$ gives $b=\ln(\tau-1)$, choose

$$
\begin{aligned}&b_f=\ln(u),\\& u\text{ random between }1\text{ and }T_{\max}-1,\\& b_i=-b_f\end{aligned}
$$

This is called **chrono initialisation**. The advice "start $b_f$ at 1" is the special case for $\tau\approx3.7$.
:::

### Many clocks together forget slowly

One unit forgets exponentially. What about a layer in which every unit has its own $\tau$?

:::derive[A sum of exponentials that is almost a straight line]
Spread $\tau$ evenly on a *logarithmic* scale from 1 to $T$. The average share kept after $k$ steps is

$$
\begin{aligned}K(k)&=\frac1{\ln T}\int_1^Te^{-k/\tau}\,\frac{d\tau}\tau\\&\approx1-\frac{\ln k}{\ln T}\end{aligned}
$$

because $e^{-k/\tau}$ is roughly 0 for $\tau<k$ and roughly 1 for $\tau>k$. So $K$ is about the share of units whose clock is slower than $k$.
:::

For $T=1000$ and $k=100$ this rough formula gives 33%. The exact integral gives 26%. A single unit with $\tau=10$ keeps $e^{-10}=0.005\%$. **Diversity of time scales turns exponential forgetting into very slow forgetting.** The state space models of chapter 15 choose their $\Lambda$ on the same principle.

::viz{name=d16-clocks}

### The complete gradient, not only the good path

The state of an LSTM is really the pair $(s_t,h_t)$. One step has the Jacobian

$$
\begin{aligned}\frac{\partial(s_t,h_t)}{\partial(s_{t-1},h_{t-1})}&=\begin{bmatrix}F&A\\GF&GA+B\end{bmatrix}\\[4pt]F&=\text{diag}(f_t)\\G&=\text{diag}\big(o_t\odot\tanh'(s_t)\big)\end{aligned}
$$

$A=\frac{\partial s_t}{\partial h_{t-1}}$ collects the influence through all gates and the candidate, and $B$ the influence of $h_{t-1}$ on the output gate. Now everything can be seen at once:

- If $A\approx0$ (small weights), the block is triangular. Its eigenvalues are the $f$'s and those of $B$. Along $s$, the gradient survives as long as $f\approx1$.
- In general $A\ne0$. The feedback $s\to h\to s$ goes through $AGF$. With large weights it can have eigenvalues above 1. That is the exploding path of the text above.

So the LSTM doesn't guarantee stable gradients. It guarantees that the *easy default*, small weights and open gates, is stable.

### What can an LSTM compute that a GRU can't?

**The idea.** Counting needs a memory without an upper limit.

With $f=1$, $i=1$ and a candidate of about $\pm1$, the cell state goes up and down by 1: a counter. So an LSTM can check whether a string has the form $a^nb^n$: count up at every $a$, down at every $b$, and compare with 0. The state of a GRU is an average of values between $-1$ and $1$. It never leaves this interval. In theory it could count in ever smaller steps, but it would soon need more digits than a number has. [Weiss and colleagues (2018)](https://arxiv.org/abs/1805.04908) trained both on such languages. The LSTM learnt to count, and worked on much longer strings than in training. The GRU didn't.

### The same idea, turned by 90 degrees

Replace "time step" by "layer", and the coupled gate gives

$$
h_{l+1}=(1-T_l)\odot h_l+T_l\odot F(h_l)
$$

a **highway network** ([Srivastava and colleagues, 2015](https://arxiv.org/abs/1505.00387)). Take away the gates and simply add, $h_{l+1}=h_l+F(h_l)$, and you have the ResNet of chapter 12. The cure for forgetting over time and the cure for vanishing over depth are the same cure: *change the state by adding, not by replacing*.

```python
import numpy as np
sig = lambda a: 1 / (1 + np.exp(-a))
assert np.isclose(-1 / np.log(0.99), 99.5, atol=0.01) and np.isclose(sig(np.log(99)), 0.99)

T, rng = 1000, np.random.default_rng(0)                    # many clocks
tau = np.exp(rng.uniform(0, np.log(T), 200000))
for k in (10, 100):
    print(k, np.exp(-k / tau).mean().round(3), round(1 - np.log(k) / np.log(T), 3))
assert abs(np.exp(-100 / tau).mean() - 0.264) < 0.005

# an LSTM cell, weights set by hand, that recognises a^n b^n for any n
def balanced(word):
    s = 0.0
    for ch in word:
        f, i, cand = 1.0, 1.0, np.tanh(20.0 if ch == "a" else -20.0)
        s = f * s + i * cand
    return abs(s) < 0.5
assert balanced("a" * 500 + "b" * 500) and not balanced("a" * 500 + "b" * 499)

s, u = 0.0, 0.05                                           # a GRU stays inside [-1, 1]
for _ in range(1000): s = (1 - u) * s + u * 1.0
assert s <= 1
```

:::answer[Prove it yourself: why do people start the forget bias high, but not the input bias?]
The gradient along the cell path is a product of forget gates, so a closed gate at the start would block learning over long distances from the first step, and nothing would tell the network to open it. A closed *input* gate also blocks something, but only the writing at one place, a single factor and not a product. Moreover, with $f\approx1$ and $i\approx1$, a sum of about $\tau$ candidates piles up in the state and pushes $\tanh(s)$ into saturation. Hence $b_i=-b_f$ in the chrono start: write little if you keep for long.
:::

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
