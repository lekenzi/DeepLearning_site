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
