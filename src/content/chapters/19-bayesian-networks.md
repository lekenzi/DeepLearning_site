---
n: 19
title: Bayesian networks
blurb: How do you describe the joint behaviour of many random variables without writing down billions of numbers?
part: Probabilistic and generative models
source: Lecture 17
---
## The problem

An oil company wants to know if there is oil at a certain place. That depends on many quantities: salinity, pressure, depth, biodiversity, temperature, density. All of them are uncertain, and they influence each other.

Until now, our networks learnt $P(Y\mid X)$ only. The **joint distribution** $P(Y,X_1,\dots,X_n)$ can do more. From it follow

- any **conditional** distribution, such as $P(Y\mid X_1,\dots,X_n)$, or a missing measurement given the others,
- any **marginal** distribution, such as $P(Y)$,
- the answer to which variables are **independent**.

But a table for $n$ binary variables has $2^n$ rows. With 30 variables, that is a billion. Such a table is

- too large to store and compute with,
- impossible for an expert to fill in,
- impossible to learn: most rows would never occur in the data.

## The intuition

:::idea
Most variables only depend directly on a few others. Draw an arrow for each direct influence. Then a small table for each variable is enough, and the product of these tables is the joint distribution.
:::

:::intuition[A rumour in an office]
Asha tells Ben, and Ben tells Chitra. To predict what Chitra knows, you only need to ask Ben. Once you know what Ben knows, Asha tells you nothing new. So nobody needs a table for all three.

**Where the analogy breaks down**
- News travels in one direction. Knowledge in a Bayesian network flows both ways: what Chitra knows also tells you something about Asha.
- An arrow looks like cause and effect. Mathematically, it isn't. $X\to Y$ and $Y\to X$ can describe exactly the same distribution.
:::

## A short recap of probability

Take two binary variables:

| $A$ | $B$ | $P(A,B)$ |
|---|---|---|
| 0 | 0 | 0.30 |
| 0 | 1 | 0.25 |
| 1 | 0 | 0.35 |
| 1 | 1 | 0.10 |

- **Marginal:** sum over the other variable. $P(A=1)=0.35+0.10=0.45$.
- **Conditional:** $P(A\mid B)=P(A,B)/P(B)$. So $P(A=1\mid B=1)=0.10/0.35=0.286$.
- **Chain rule:** $P(A,B)=P(A)\,P(B\mid A)$. In general:

$$
P(X_1,\dots,X_n)=\prod_{i=1}^nP(X_i\mid X_1,\dots,X_{i-1})
$$

- **Independence:** $X\perp Y$ means $P(X\mid Y)=P(X)$, or equally $P(X,Y)=P(X)P(Y)$.
- **Conditional independence:** $X\perp Y\mid Z$ means $P(X\mid Y,Z)=P(X\mid Z)$. Once $Z$ is known, $Y$ adds nothing.

:::note[A formula to correct]
Page 21 of the lecture divides by $\sum_{X_1,\dots,X_n}P(Y,X_1,\dots,X_n)$. That would be $P(Y)$. For $P(Y\mid X_1,\dots,X_n)$, the sum in the denominator must run over the values of $Y$.
:::

## Fewer numbers through structure

A student has an intelligence $I$ (low, high) and an SAT score $S$ (low, high). The joint table has 4 rows, so 3 free numbers. Written as $P(I)\,P(S\mid I)$, it also needs 3: one for $P(I)$ and two for $P(S\mid I)$. Nothing gained yet, but the numbers are more natural. An expert can answer "How often does an intelligent student score high?"

Now add a grade $G$ (A, B, C). The full table needs $2\cdot2\cdot3-1=11$ numbers. Suppose that the grade and the score only have to do with each other through intelligence: $S\perp G\mid I$. Then

$$
P(I,S,G)=P(I)\,P(S\mid I)\,P(G\mid I)
$$

This needs $1+2+4=7$ numbers. **Every independence saves parameters.** And if we add another variable, the old tables stay as they are.

:::example[The extreme case: naive Bayes]
One class $Y$ and $n$ binary features that are all independent given $Y$:

$$
P(Y,X_1,\dots,X_n)=P(Y)\prod_{i=1}^nP(X_i\mid Y)
$$

For a binary class, that is $2n+1$ numbers instead of $2^{n+1}-1$. The assumption is rarely true (hence *naive*), but it often works well enough for classifying.
:::

## The student network

Five variables: difficulty of the course $D$, intelligence $I$, grade $G$, SAT score $S$, and a letter of recommendation $L$. The professor who writes the letter only looks at the grade.

:::formula[Factorisation of a Bayesian network]
A **Bayesian network** is a directed graph without cycles, together with one table $P(X_i\mid\text{Pa}(X_i))$ for each node.

$$
P(X_1,\dots,X_n)=\prod_{i=1}^nP\big(X_i\mid\text{Pa}(X_i)\big)
$$

For the student:

$$
\begin{aligned}P(D,I,G,S,L)&=P(D)\,P(I)\\&\quad\cdot P(G\mid D,I)\\&\quad\cdot P(S\mid I)\,P(L\mid G)\end{aligned}
$$
:::

| Symbol | Meaning |
|---|---|
| $\text{Pa}(X_i)$ | parents of $X_i$: all nodes with an arrow to $X_i$ |
| $P(X_i\mid\text{Pa}(X_i))$ | local model, one distribution for each combination of parent values |
| $d^0,d^1$ | easy, hard. In the same way $i^0,i^1$ (low, high), $s^0,s^1$, and $l^0,l^1$ (poor, good) |
| $g^1,g^2,g^3$ | grades A, B, C |

The tables of the lecture:

| $P(G\mid I,D)$ | A | B | C |
|---|---|---|---|
| $i^0,d^0$ | 0.30 | 0.40 | 0.30 |
| $i^0,d^1$ | 0.05 | 0.25 | 0.70 |
| $i^1,d^0$ | 0.90 | 0.08 | 0.02 |
| $i^1,d^1$ | 0.50 | 0.30 | 0.20 |

$P(d^1)=0.4$, $P(i^1)=0.3$, $P(s^1\mid i^0)=0.05$, $P(s^1\mid i^1)=0.8$, and $P(l^1\mid G)=0.9,\,0.6,\,0.01$ for A, B, C.

That makes $1+1+8+2+3=15$ numbers instead of $2\cdot2\cdot3\cdot2\cdot2-1=47$. One case, for example:

$$
\begin{aligned}&P(i^1,d^0,g^2,s^1,l^0)\\&=0.3\cdot0.6\cdot0.08\cdot0.8\cdot0.4\\&=0.0046\end{aligned}
$$

## Three ways of reasoning

**Causal reasoning** goes with the arrows. How likely is a good letter? Sum over everything else:

$$
P(l^1)=\sum_{I,D,G,S}P(I,D,G,S,l^1)=0.502
$$

If the student isn't very intelligent, this falls to $P(l^1\mid i^0)=0.389$. If the course is also easy, it rises again: $P(l^1\mid i^0,d^0)=0.513$. (The lecture prints $d^1$ in this place. With a hard course it would be only 0.202.)

**Evidential reasoning** goes against the arrows, from effect to cause. A student gets a C. Then $P(i^1)$ falls from $0.3$ to $0.079$, and $P(d^1)$ rises from $0.4$ to $0.629$.

**Explaining away** connects two causes of the same effect. After the C, we learn that the course was hard. Now $P(i^1\mid g^3,d^1)=0.109$, a little higher than $0.079$. The hard course has explained part of the bad grade. With a B, the effect is stronger: from $0.175$ to $0.340$.

::viz{name=19-student}

Intelligence and difficulty are independent at first. As soon as the grade is known, they are not. This surprises many people, and it returns in the next section.

The network is also a recipe for making up students:

::viz{name=f19-sampling}

## Which independencies does the graph contain?

We can ask this for each kind of pair:

1. **A node and its parents:** never independent by the graph, even if other nodes are known.
2. **A node and its non-descendants:** knowing the parents is enough. $S\perp\{D,G,L\}\mid I$ and $L\perp\{D,I,S\}\mid G$.
3. **A node and its descendants:** not independent, even given the parents. Suppose we know $D$ and $I$. A poor letter still tells us something about the grade.

:::key[Local independencies]
Given its parents, every node is independent of all its non-descendants:

$$
X_i\perp\text{NonDesc}(X_i)\mid\text{Pa}(X_i)
$$
:::

This is what the graph **assumes**. If we draw no arrow from $I$ to $L$, we claim that the professor writes the letter by the grade alone. If they know the student well, the graph is wrong, and we need the arrow.

:::derive[Why the local independencies give the factorisation]
Order the variables so that parents always come before their children. This is possible because there are no cycles. The chain rule always holds:

$$
P(X_1,\dots,X_n)=\prod_iP(X_i\mid X_1,\dots,X_{i-1})
$$

All of $X_1,\dots,X_{i-1}$ are non-descendants of $X_i$, and all its parents are among them. So by the local independency, only the parents remain:

$$
P(X_i\mid X_1,\dots,X_{i-1})=P(X_i\mid\text{Pa}(X_i))
$$

Insert this in every factor, and the product of the local tables is left.
:::

:::beyond[d-separation: reading any independence from the graph]
What about $D$ and $S$ when only $L$ is known? There is a general rule for such questions, called **d-separation** ([Geiger, Verma and Pearl](https://arxiv.org/abs/1304.1505)). Look at every path between the two nodes, ignoring the direction of the arrows. A path is **blocked** if on it there is

- a node of a chain $\to Z\to$ or a fork $\leftarrow Z\to$ that **is** observed, or
- a **collider** $\to Z\leftarrow$ that is **not** observed, and none of its descendants is either.

If all paths are blocked, the two nodes are independent given the observed ones. Colliders behave the other way round: observing them opens the path. That is explaining away.
:::

::viz{name=19-dsep}

## I-maps: when does a graph fit a distribution?

Let $I(P)$ be the set of all independencies that hold in the distribution $P$, and $I(G)$ the set of those that the graph $G$ states.

:::key[I-map]
$G$ is an **I-map** of $P$ if $I(G)\subseteq I(P)$. Everything the graph states is true. But $P$ may contain further independencies that the graph doesn't show.
:::

**Example.** $P(X,Y)=0.08,\;0.32,\;0.12,\;0.48$ for $(0,0),(0,1),(1,0),(1,1)$. Here $P(X=0)=0.4$ and $P(Y=0)=0.2$, and $0.4\cdot0.2=0.08$. The other three cells fit as well, so $X\perp Y$. There are three possible graphs: $X\to Y$, $Y\to X$, and no arrow. The first two state nothing, so $I(G)=\varnothing$. The third states $X\perp Y$, which is true. So all three are I-maps.

Why does this matter? Because of a theorem:

$$
P\text{ factorises over }G\iff G\text{ is an I-map of }P
$$

The derivation above is one direction. A **complete graph**, where every pair is connected, states no independence at all. So it is an I-map of every distribution. Its factorisation is just the chain rule, and it saves nothing. The best graph has as few arrows as possible without saying anything false.

## Worked example

:::example[Explaining away, by hand]
How intelligent is a student with a C? Add up $P(I)\,P(D)\,P(g^3\mid I,D)$ for all four cases:

| Case | Product | Value |
|---|---|---|
| $i^0,d^0$ | $0.7\cdot0.6\cdot0.3$ | 0.1260 |
| $i^0,d^1$ | $0.7\cdot0.4\cdot0.7$ | 0.1960 |
| $i^1,d^0$ | $0.3\cdot0.6\cdot0.02$ | 0.0036 |
| $i^1,d^1$ | $0.3\cdot0.4\cdot0.2$ | 0.0240 |

The sum is $P(g^3)=0.3496$.

$$
P(i^1\mid g^3)=\frac{0.0036+0.0240}{0.3496}=0.079
$$

Now we learn that the course was hard. Only the rows with $d^1$ remain:

$$
P(i^1\mid g^3,d^1)=\frac{0.0240}{0.1960+0.0240}=0.109
$$

The case "intelligent and easy course" had almost no weight. So removing the easy courses costs $i^0$ much more than $i^1$.
:::

## In code

```python
import numpy as np
from itertools import product

PD, PI = [0.6, 0.4], [0.7, 0.3]
PG = np.array([[[.3, .4, .3], [.05, .25, .7]], [[.9, .08, .02], [.5, .3, .2]]])   # [i][d][g]
PS = [[.95, .05], [.2, .8]]
PL = [[.1, .9], [.4, .6], [.99, .01]]

J = np.zeros((2, 2, 3, 2, 2))                       # axes: d, i, g, s, l
for d, i, g, s, l in product(*map(range, J.shape)):
    J[d, i, g, s, l] = PD[d] * PI[i] * PG[i, d, g] * PS[i][s] * PL[g][l]
assert np.isclose(J.sum(), 1)

def query(axis, **known):
    names = "digsl"
    T = J[tuple(slice(known[n], known[n] + 1) if n in known else slice(None) for n in names)]
    p = T.sum(axis=tuple(k for k, n in enumerate(names) if n != axis))
    return p / p.sum()

print(query("i", g=2)[1].round(3), query("i", g=2, d=1)[1].round(3))   # 0.079 0.109
assert np.isclose(query("l")[1], 0.502, atol=1e-3)
assert np.allclose(query("s", i=1), query("s", i=1, g=2))              # S and G independent given I
```

This lists every case. It works for five variables, but not for fifty. Better algorithms move the sums inside the product, as the lecture does for $P(l^1)$.

## Common mistakes

:::trap[Easy to get wrong]
- **"Independent stays independent."** $D\perp I$ holds, but not $D\perp I\mid G$. New information can also create dependence.
- **Reading arrows as proof of causes.** They only state which factorisation we use.
- **Reading a missing independence as dependence.** The graph says "can be dependent". The numbers may still turn out independent.
- **Forgetting the descendants of a collider.** Observing the letter also connects $D$ and $I$, because it tells something about the grade.
- **Counting parameters without the parents.** A binary node with $k$ binary parents needs $2^k$ numbers.
- **"An I-map shows all independencies."** It just doesn't state any false one.
:::

## How it compares

| | Full table | Naive Bayes | Bayesian network |
|---|---|---|---|
| Assumptions | none | features independent given the class | local independencies of the graph |
| Parameters, $n$ binary variables | $2^n-1$ | $2n-1$ (with the class) | at most $n\cdot2^k$ with $k$ parents each |
| Who chooses the structure? | nobody | fixed | expert or learnt from data |
| Fits every distribution? | yes | no | only if the graph is an I-map |

## Practice

::::practice[Try these before opening the answers]
1. How many numbers do 10 binary variables need, as a full table and as a chain $X_1\to X_2\to\dots\to X_{10}$?

:::answer
$2^{10}-1=1023$ for the table. The chain needs $1+9\cdot2=19$.
:::

2. Compute $P(g^1\mid i^1)$ in the student network.

:::answer
Sum over the difficulty: $0.6\cdot0.9+0.4\cdot0.5=0.74$. This is exactly the value that the lecture used for the smaller network without $D$.
:::

3. Is $G\perp S$? Is $G\perp S\mid I$?

:::answer
The first isn't: a high SAT score suggests a high intelligence, and so a better grade. The second holds, because $I$ blocks the only path.
:::

4. We know the letter is poor and the grade is C. Does the letter say anything about intelligence?

:::answer
No. $L\perp I\mid G$, so $P(i^1\mid l^0,g^3)=P(i^1\mid g^3)=0.079$.
:::

5. Draw three arrows so that $A\perp C$ holds, but not $A\perp C\mid B$ and not $A\perp C\mid E$, where $E$ is a fourth node.

:::answer
$A\to B\leftarrow C$ and $B\to E$. $B$ is a collider and $E$ its descendant.
:::
::::

## In short

:::summary
- A joint distribution answers every question, but a full table grows as $2^n$.
- A Bayesian network is a directed graph without cycles, with a small table $P(X_i\mid\text{Pa}(X_i))$ for each node. Their product is the joint distribution.
- Knowledge flows with the arrows (causal), against them (evidential) and between two causes (explaining away).
- Given its parents, a node is independent of its non-descendants.
- A graph is an I-map if everything it states holds in the distribution. Then, and only then, the distribution factorises over it.
:::
