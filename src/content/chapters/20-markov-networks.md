---
n: 20
title: Markov networks
blurb: What if two variables influence each other, and neither comes first?
part: Probabilistic and generative models
source: Lecture 18
---
## The problem

Four students $A,B,C,D$ hear a lecture in which the teacher makes a mistake. Each of them may have the misconception afterwards (1) or not (0). They study in pairs: $A$ with $B$, $B$ with $C$, $C$ with $D$, and $D$ with $A$. $A$ and $C$ never meet, and neither do $B$ and $D$. In each pair, they talk about the topic and influence each other.

So exactly two independencies hold:

$$
A\perp C\mid\{B,D\}\qquad B\perp D\mid\{A,C\}
$$

Can we draw a Bayesian network for this? Try $A\to B$, $A\to D$, $B\to C$, $D\to C$. Given $B$ and $D$, $A$ and $C$ are independent. Good. But $C$ is a collider for $B$ and $D$, so observing $C$ makes them dependent. Wrong. If we turn the arrows round, something else breaks. **No Bayesian network states exactly these two independencies.** The arrows are the problem: $A$ and $B$ are equal partners, and none is the cause.

:::key[Perfect map]
A graph $G$ is a **perfect map** of $P$ if $I(G)=I(P)$: it states all independencies of $P$ and no others. For the four students, there is no directed perfect map.
:::

## The intuition

:::idea
Leave out the direction. Draw a plain line between variables that influence each other directly, and give each line a table of scores: how well do these two values go together?
:::

:::intuition[A seating plan for a wedding]
For each pair of guests who might sit together, you write down how well they get along. A whole plan is as good as the product of all these scores. No score is a probability. Only when you compare one plan with *all* plans can you say how it ranks.

**Where the analogy breaks down**
- You look for the single best plan. A Markov network gives a probability to every combination, even to bad ones.
- Your scores stand alone. In a Markov network, a high score for $(a,b)$ doesn't mean that $(a,b)$ is likely. The other factors have a say as well.
:::

## Factors

A **factor** $\phi(X,Y)$ gives a positive number to each combination of values: the **affinity**, or how well the values go together. The lecture chooses:

| values | $\phi_1(A,B)$ | $\phi_2(B,C)$ | $\phi_3(C,D)$ | $\phi_4(D,A)$ |
|---|---|---|---|---|
| 0, 0 | 30 | 100 | 1 | 100 |
| 0, 1 | 5 | 1 | 100 | 1 |
| 1, 0 | 1 | 1 | 100 | 1 |
| 1, 1 | 10 | 100 | 1 | 100 |

$A$ and $B$ tend to agree, best of all without the misconception. $B$ and $C$ agree strongly, and so do $D$ and $A$. $C$ and $D$ argue all the time and like to disagree.

These are not probabilities. The entries of $\phi_1$ add up to 46. The numbers would be learnt from data, as in chapter 21.

:::formula[Joint distribution of the four students]
$$
\begin{aligned}P(a,b,c,d)&=\frac1Z\,\phi_1(a,b)\,\phi_2(b,c)\\&\quad\cdot\phi_3(c,d)\,\phi_4(d,a)\\[4pt]Z&=\sum_{a,b,c,d}\phi_1(a,b)\,\phi_2(b,c)\\&\qquad\;\cdot\phi_3(c,d)\,\phi_4(d,a)\end{aligned}
$$
:::

| Symbol | Meaning |
|---|---|
| $\phi_k$ | factor: a positive score for each combination of its variables |
| $Z$ | **partition function**: the sum of the product over all combinations |
| $1/Z$ | turns the products into probabilities that add up to 1 |

In a Bayesian network, the factors are conditional probabilities, and $Z=1$ comes for free. Here we have to compute it, and the sum has $2^n$ terms.

::viz{name=20-factors}

:::example[A surprise in the numbers]
$\phi_1$ prefers $A=B=0$, with a score of 30. Yet the most likely case is $a^0b^1c^1d^0$ with probability 0.69, and there $A$ and $B$ *disagree*. The other three factors all reach their maximum of 100 in this case, and that outweighs the poor score of 5. **A factor isn't a marginal distribution.**
:::

:::slow[a factor is not a probability]
Take a chain $A-B-C$ of binary variables with two factors:

$$
\begin{aligned}&\phi_1(A,B)=\begin{bmatrix}3&1\\1&3\end{bmatrix},\\&\phi_2(B,C)=\begin{bmatrix}1&1\\1&9\end{bmatrix}\end{aligned}
$$

Look only at $\phi_1$. It likes $A=B$, and has no preference between 00 and 11. So one might expect $P(A{=}0,B{=}0)=P(A{=}1,B{=}1)$. Let's see.

1. **Sum over $C$.** Row $B=0$ of $\phi_2$ gives $1+1=2$, row $B=1$ gives $1+9=10$.
2. **Multiply:** $3\cdot2=6$ for 00, $1\cdot10=10$ for 01, $1\cdot2=2$ for 10, $3\cdot10=30$ for 11.
3. **Normalise** with $Z=48$: $P(00)=0.125$ and $P(11)=0.625$.

Eleven is five times as likely as 00, although $\phi_1$ treats them the same. The other factor pulls $B$ to 1, and $B$ takes $A$ along. **Every factor influences every probability.** That is why we can't read a probability from a factor, and can't learn the factors one by one by counting.
:::

## More than two at a time

Add two students: $E$ studies with $A$ and $D$, and $F$ with $A$ and $B$. Now $\{A,D,E\}$ is a group in which everyone studies with everyone. Such a group is a **clique**. It is **maximal** if nobody can be added.

It is enough to have one factor for each maximal clique. A factor for a smaller clique can be multiplied into the larger one. Here:

$$
\begin{aligned}P&=\frac1Z\,\phi_1(A,E,D)\,\phi_2(A,F,B)\\&\quad\cdot\phi_3(B,C)\,\phi_4(C,D)\end{aligned}
$$

If a student $G$ joins the group $\{A,D,E\}$ and knows all three, the maximal clique is $\{A,D,E,G\}$ and gets a single factor.

:::formula[Markov network]
Let $H$ be an undirected graph with the maximal cliques $D_1,\dots,D_m$. A distribution $P$ **factorises over** $H$ if

$$
P(X_1,\dots,X_n)=\frac1Z\prod_{k=1}^m\phi_k(D_k)
$$

Such a $P$ is also called a **Gibbs distribution**.
:::

Factors must not be negative, or some probabilities would be. With $\phi=e^{-E}$, they are always positive. That is the form of chapter 21.

## Independencies

:::key[When are two groups independent?]
$X\perp Y\mid Z$ holds exactly if the joint distribution of $X,Y,Z$ can be written as

$$
P(X,Y,Z)=\phi_1(X,Z)\,\phi_2(Y,Z)
$$
:::

:::derive[Why this holds]
**From left to right.** If $X\perp Y\mid Z$, then $P(X,Y,Z)=P(X,Z)\,P(Y\mid Z)$. These are the two factors.

**From right to left.** Suppose $P(X,Y,Z)=\phi_1(X,Z)\,\phi_2(Y,Z)$. Sum over $X$ and call $s_1(Z)=\sum_X\phi_1(X,Z)$:

$$
P(Y,Z)=s_1(Z)\,\phi_2(Y,Z)
$$

Divide the first equation by the second:

$$
P(X\mid Y,Z)=\frac{\phi_1(X,Z)}{s_1(Z)}
$$

$Y$ no longer appears on the right. So $X\perp Y\mid Z$.
:::

For the four students, take $X=A$, $Y=C$ and $Z=\{B,D\}$. The factors $\phi_1(A,B)$ and $\phi_4(D,A)$ contain $A$ but not $C$. The factors $\phi_2(B,C)$ and $\phi_3(C,D)$ contain $C$ but not $A$. So $A\perp C\mid\{B,D\}$, just as we wanted. In the same way, $B\perp D\mid\{A,C\}$.

In general, no factor contains two variables that aren't connected. That gives a simple rule: **$X$ and $Y$ are independent given $Z$ if every path between them passes through $Z$.** No colliders, no special cases.

:::key[Markov blanket]
Given its neighbours, a variable is independent of all other variables:

$$
X\perp\text{all others}\mid\text{Ne}(X)
$$

The set of neighbours $\text{Ne}(X)$ is called the **Markov blanket** of $X$.
:::

::viz{name=20-separation}

Four students in a ring. Each one looks only at the two neighbours:

::viz{name=f20-ring}

:::beyond[the blanket in a directed graph, and a theorem]
In a Bayesian network, the Markov blanket of a node has three parts: its parents, its children, and the other parents of its children. The last part is there because of explaining away.

For undirected graphs, does it also follow from the independencies that a product of clique factors exists? Yes, if all probabilities are greater than 0. This is the theorem of Hammersley and Clifford. The [CS228 notes of Stanford](https://ermongroup.github.io/cs228-notes/representation/undirected/) give a good summary.
:::

## Worked example

:::example[From four factors to one probability]
**The case** $a^0b^1c^1d^0$:

$$
\begin{aligned}&\phi_1(0,1)\,\phi_2(1,1)\,\phi_3(1,0)\,\phi_4(0,0)\\&=5\cdot100\cdot100\cdot100\\&=5{,}000{,}000\end{aligned}
$$

**All 16 products:** three times 300,000, once 30, three times 500, once 5,000,000, once 1,000,000, three times 100, once 10, and three times 100,000. The sum is

$$
Z=7{,}201{,}840
$$

**The probability:** $5{,}000{,}000/7{,}201{,}840=0.694$.

**A marginal.** How likely is it that $A$ has the misconception? The eight products with $a=1$ add up to $1{,}300{,}310$. So $P(A=1)=0.181$.
:::

## In code

```python
import numpy as np

AB = np.array([[30, 5], [1, 10]])
BC = np.array([[100, 1], [1, 100]])
CD = np.array([[1, 100], [100, 1]])
DA = np.array([[100, 1], [1, 100]])

T = np.einsum("ab,bc,cd,da->abcd", AB, BC, CD, DA).astype(float)
Z = T.sum()
P = T / Z
assert Z == 7201840
print(P.max().round(3), np.unravel_index(P.argmax(), P.shape))     # 0.694, a0 b1 c1 d0
assert np.isclose(P[1].sum(), 0.181, atol=1e-3)

# A independent of C given B and D
for b in (0, 1):
    for d in (0, 1):
        q = P[:, b, :, d] / P[:, b, :, d].sum()                    # P(a, c | b, d)
        assert np.allclose(q, np.outer(q.sum(1), q.sum(0)))
```

## Going deeper

:::beyond[graduate level]
This part goes further than the notes and the lectures. It uses more maths, and you can skip it on a first reading. Each result is proved here, or its source is linked. The code at the end checks the main results with numbers.
:::

The notes state the Hammersley–Clifford theorem. Here is why it is true, where the exponential form comes from, and what happens in the most famous Markov network of all.

### Why independence forces a product of clique factors

**The idea.** Take the logarithm of the distribution and split it into contributions: one from each single variable, one from each pair, one from each triple, and so on. Any function can be split like this. The independencies then say that most contributions are exactly zero.

Let $P(x)>0$ everywhere. Choose a fixed reference state and call it 0. For a set $S$ of variables, let $H(x_S)=\ln P(x_S,0)$: the variables in $S$ keep their values, all others are set to 0. Define

$$
\phi_S(x_S)=\sum_{U\subseteq S}(-1)^{\lvert S\setminus U\rvert}\,H(x_U)
$$

For a pair that is $\phi_{ab}=H(x_a,x_b)-H(x_a)-H(x_b)+H(\emptyset)$: what the pair contributes beyond its single members.

:::derive[Step 1: the contributions add up to everything]
Sum $\phi_S$ over all sets $S$, and collect the terms that contain one particular $H(x_U)$. With $m$ variables outside $U$, its coefficient is

$$
\sum_{S\supseteq U}(-1)^{\lvert S\setminus U\rvert}=\sum_{j=0}^m\binom mj(-1)^j=(1-1)^m
$$

This is 0, unless $m=0$, when $U$ is the set of all variables. So $\sum_S\phi_S(x_S)=H(x)=\ln P(x)$. This trick is called **Möbius inversion**.
:::

:::derive[Step 2: no edge, no contribution]
Let $S$ contain two variables $a,b$ that aren't neighbours. Group the subsets of $S$ in fours: $W$, $W\cup a$, $W\cup b$, $W\cup ab$, with $W\subseteq S\setminus\{a,b\}$. Then

$$
\begin{aligned}\phi_S=\sum_W\pm\big[&H(x_{W\cup ab})-H(x_{W\cup a})\\&-H(x_{W\cup b})+H(x_W)\big]\end{aligned}
$$

Because $a$ and $b$ aren't neighbours, $a\perp b$ given all others. So the ratio

$$
\frac{P(x_a,x_b,\text{rest})}{P(0_a,x_b,\text{rest})}=\frac{P(x_a\mid\text{rest})}{P(0_a\mid\text{rest})}
$$

doesn't depend on $x_b$. (Here we divide by probabilities, so none may be zero.) Hence the first difference in the bracket equals the second, and the bracket is 0. So $\phi_S=0$ unless all members of $S$ are neighbours of each other, that is, unless $S$ is a **clique**. $\blacksquare$
:::

Together: $P(x)=\exp\big(\sum_{\text{cliques}}\phi_S(x_S)\big)$, a product of clique factors. The proof even *builds* the factors.

### Where does the exponential come from?

**The idea.** You know a few averages of a distribution and nothing else. Which one should you assume? The one that claims the least beyond this, with the largest entropy.

:::derive[Maximum entropy gives a Markov network]
Maximise $-\sum_xP(x)\ln P(x)$ under the conditions $\sum_xP(x)f_k(x)=\mu_k$ and $\sum_xP(x)=1$. With multipliers $\theta_k$ and $\nu$, set the derivative with respect to each $P(x)$ to zero:

$$
-\ln P(x)-1+\sum_k\theta_kf_k(x)+\nu=0
$$

Solve for $P$:

$$
P(x)=\frac1{Z(\theta)}\exp\Big(\sum_k\theta_kf_k(x)\Big)
$$
:::

If you only fix the averages of single variables and of neighbouring pairs, you get exactly a pairwise Markov network. This form is called an **exponential family**.

:::derive[The logarithm of Z knows everything]
$$
\begin{aligned}\frac{\partial\ln Z}{\partial\theta_k}&=\frac1Z\sum_xf_k(x)\,e^{\sum\theta f}=\mathbb E[f_k]\\\frac{\partial^2\ln Z}{\partial\theta_k\,\partial\theta_l}&=\text{Cov}(f_k,f_l)\end{aligned}
$$

A covariance matrix is never negative, so $\ln Z$ is convex. The log-likelihood per example, $\sum_k\theta_k\hat\mu_k-\ln Z(\theta)$, is therefore **concave**: no false summits. Its gradient is

$$
\hat\mu_k-\mathbb E_\theta[f_k]
$$

the average in the data minus the average in the model.
:::

Learning means matching averages. The same difference trains the RBM in chapter 21. It isn't convex there any more, because hidden variables come in.

### The Ising model: order out of neighbours

**The idea.** Each point of a grid is $+1$ or $-1$ and likes to agree with its four neighbours. Nothing connects distant points directly. And yet, at a certain strength of the coupling, the whole grid suddenly takes sides.

$$
P(x)=\frac1Z\exp\Big(J\sum_{\text{neighbours }i,j}x_ix_j\Big)
$$

:::derive[One dimension: no sudden change]
Take a chain of $n$ units. Set $y_i=x_ix_{i+1}$. Then $x_1$ and the $n-1$ values $y_i$ determine everything, and the $y_i$ are independent. So

$$
Z=2\,(2\cosh J)^{n-1},\qquad\mathbb E[y_i]=\tanh J
$$

For two units at distance $r$, $x_ix_{i+r}=y_iy_{i+1}\cdots y_{i+r-1}$, so

$$
\mathbb E[x_ix_{i+r}]=(\tanh J)^r
$$

This falls exponentially for every finite $J$. A chain never takes sides.
:::

In two dimensions it is different. There are many paths between two points, and they support each other. Lars Onsager solved the case in 1944: there is a sharp **phase transition** at

$$
J_c=\tfrac12\ln(1+\sqrt2)\approx0.4407
$$

Below $J_c$, distant points are independent for all practical purposes. Above, a majority forms that never dissolves in an infinite grid.

::viz{name=d20-ising}

For machine learning this means: local factors can produce global structure. It also means trouble. Near and above $J_c$, a sampler that changes one point at a time gets extremely slow (chapter 22).

### Learning without Z

The gradient needs $\mathbb E_\theta[f_k]$, and so $Z$. [Besag (1975)](https://doi.org/10.2307/2987782) had a way out: don't maximise the probability of the whole, but the product of the conditional probabilities of each variable given its neighbours:

$$
\text{PL}(\theta)=\sum_i\ln P_\theta(x_i\mid x_{N(i)})
$$

In each term $Z$ cancels. In the Ising model, $P(x_i=1\mid\text{rest})=\sigma\big(2J\sum_{j\in N(i)}x_j\big)$: each term is a **logistic regression** of one point on its neighbours. With enough data from the model, the maximum lies at the true parameters, because each conditional distribution is then fitted exactly. It is less precise than the true likelihood, but often thousands of times cheaper. And its spirit lives on: BERT's task, to guess a hidden word from all the others, is close to a pseudo-likelihood.

### Approximating Z by an optimisation

:::derive[The variational principle]
Let $E(x)$ be the energy and $P=e^{-E}/Z$. For any distribution $Q$,

$$
\begin{aligned}0\le\text{KL}(Q\|P)&=\sum_xQ\ln Q+\sum_xQ\,E+\ln Z\\\Rightarrow\quad\ln Z&\ge H(Q)-\mathbb E_Q[E]\end{aligned}
$$

with equality only for $Q=P$.
:::

So an impossible sum becomes a search: choose a simple family for $Q$, and push the bound up. The simplest choice makes all variables independent, with means $m_i$. For the Ising model the best solution obeys the **mean-field equation**

$$
m_i=\tanh\Big(J\sum_{j\in N(i)}m_j\Big)
$$

Each point sees only the average of its neighbours. On the grid this predicts a transition at $4J=1$, so $J=0.25$, far below the true 0.4407. Mean field ignores that neighbours fluctuate together. The bound itself is the ancestor of the ELBO in chapter 23.

```python
import numpy as np
from itertools import product, combinations
rng = np.random.default_rng(0)
# a chain a - b - c with arbitrary positive factors: the Möbius terms of {a,c} and {a,b,c} must vanish
f, g = rng.uniform(0.1, 5, (3, 3)), rng.uniform(0.1, 5, (3, 3))
P = np.einsum("ab,bc->abc", f, g); P /= P.sum()
H = lambda x, S: np.log(P[tuple(x[i] if i in S else 0 for i in range(3))])
def phi(x, S): return sum((-1)**(len(S) - r) * H(x, U) for r in range(len(S) + 1) for U in combinations(S, r))
subsets = [S for r in range(4) for S in combinations(range(3), r)]
for x in product(range(3), repeat=3):
    assert np.isclose(sum(phi(x, S) for S in subsets), np.log(P[x]))
    assert np.isclose(phi(x, (0, 2)), 0) and np.isclose(phi(x, (0, 1, 2)), 0)

J, n = 0.6, 8                                              # the Ising chain, by listing all states
X = np.array(list(product([-1, 1], repeat=n)))
w = np.exp(J * (X[:, 1:] * X[:, :-1]).sum(1)); Z = w.sum()
assert np.isclose(Z, 2 * (2 * np.cosh(J))**(n - 1))
assert np.isclose((w * X[:, 1] * X[:, 5]).sum() / Z, np.tanh(J)**4)
m = 0.9                                                    # mean field: a lower bound for ln Z
E = -J * (n - 1) * m * m; ent = -n * sum(q * np.log(q) for q in ((1 + m) / 2, (1 - m) / 2))
assert ent - E <= np.log(Z)
```

:::answer[Prove it yourself: why does the theorem need P > 0?]
Without it, there are counterexamples. Take four binary variables in a square, and give probability $\frac18$ to each of the eight states 0000, 1000, 1100, 1110, 1111, 0111, 0011, 0001. One can check that opposite corners are independent given the other two. But the distribution isn't a product of factors on the four edges: every pair of neighbours takes all four combinations of values somewhere in the list, so every edge factor has to be positive everywhere, and then so is the product. But 0101 has probability 0. In the proof, the division in step 2 would be a division by zero.
:::

## Common mistakes

:::trap[Easy to get wrong]
- **Reading a factor as a probability.** Its entries needn't add up to 1, and it isn't a marginal either.
- **Forgetting $Z$.** Without it, you can compare two cases, but you have no probabilities.
- **Applying the collider rule.** That belongs to directed graphs. Here, observing a variable never opens a path.
- **One factor per edge, always.** In a triangle, a single factor for all three can express more than three factors for the edges.
- **"The factors are unique."** Multiply $\phi_1$ by 10, and $Z$ grows by the same amount. The distribution stays the same.
:::

## How it compares

| | Bayesian network | Markov network |
|---|---|---|
| Graph | directed, no cycles | undirected |
| Local model | $P(X_i\mid\text{Pa}(X_i))$ | factor for each maximal clique |
| Meaning of the numbers | probabilities | scores |
| Normalising | not needed | $Z$, a sum over all cases |
| Given which nodes is $X$ independent of the rest? | parents (of the non-descendants) | neighbours (of all others) |
| Can express explaining away | yes | no |
| Can express the ring of four | no | yes |
| Sampling | easy, parents first | hard (chapter 22) |

## Practice

::::practice[Try these before opening the answers]
1. What is $P(a^0b^0c^0d^0)$ for the four students?

:::answer
$30\cdot100\cdot1\cdot100=300{,}000$. Divided by $Z$, that is $0.0417$.
:::

2. All entries of $\phi_3$ are doubled. What changes?

:::answer
Every product doubles and so does $Z$. The probabilities stay the same.
:::

3. In the graph with $E$ and $F$: is $E\perp C\mid D$?

:::answer
No. The path $E$–$A$–$B$–$C$ is still open. $\{A,D\}$ or $\{B,D\}$ would be enough.
:::

4. A chain $X_1-X_2-X_3$ and the directed chain $X_1\to X_2\to X_3$. Do they state the same independencies?

:::answer
Yes: $X_1\perp X_3\mid X_2$. Without a collider, both kinds of graph agree.
:::
::::

## In short

:::summary
- Some sets of independencies can't be expressed with arrows. A Markov network uses an undirected graph.
- Each maximal clique gets a factor with positive scores. The joint distribution is their product, divided by the partition function $Z$.
- Factors are neither probabilities nor marginals. $Z$ sums over all combinations, and that is expensive.
- $X\perp Y\mid Z$ if every path from $X$ to $Y$ passes through $Z$.
- The neighbours of a variable are its Markov blanket. Given them, it is independent of the rest.
:::
