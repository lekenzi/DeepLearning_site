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

:::slow[three questions to the student graph]
The arrows are $D\to G\leftarrow I$, $I\to S$ and $G\to L$. Is $D$ (difficulty) independent of $S$ (the test score)? The only path is $D\to G\leftarrow I\to S$. Check each node on the way.

1. **Nothing is known.** $G$ is a collider and not observed, and neither is its descendant $L$. The path is blocked there. **Independent.**
2. **$L$ is known.** $L$ is a descendant of the collider $G$, so the collider opens. $I$ is a fork and not observed, so it is open as well. **Dependent.** In words: the letter is poor. If the course was easy, the student is probably weak, and so the test score is probably low.
3. **$L$ and $I$ are known.** $G$ is still open, but now the fork $I$ is observed and closes. One closed node is enough. **Independent.** Once we know the intelligence, the difficulty of the course tells us nothing more about the test.

The recipe: list the paths, walk along each, and look for *one* closed node. The nodes are independent only if *every* path has one.
:::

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

## Going deeper

:::beyond[graduate level]
This part goes further than the notes and the lectures. It uses more maths, and you can skip it on a first reading. Each result is proved here, or its source is linked. The code at the end checks the main results with numbers.
:::

Three questions remain. Which graphs say the same thing? How do we compute without listing all cases? And when does an arrow really mean *cause*?

### Different graphs, same statement

**The idea.** From data alone we only see dependencies. So two graphs that state the same independencies can't be told apart, however much data we collect. What do they have in common?

Look at three variables in a row, $X-Z-Y$, with no direct link between $X$ and $Y$:

| Graph | Independent | Dependent |
|---|---|---|
| $X\to Z\to Y$ | $X\perp Y\mid Z$ | $X,Y$ |
| $X\leftarrow Z\leftarrow Y$ | $X\perp Y\mid Z$ | $X,Y$ |
| $X\leftarrow Z\to Y$ | $X\perp Y\mid Z$ | $X,Y$ |
| $X\to Z\leftarrow Y$ | $X\perp Y$ | $X,Y$ given $Z$ |

The first three say the same. Only the collider stands out.

:::key[Markov equivalence (Verma and Pearl)]
Two directed graphs state the same independencies if and only if they have the same connections (ignoring directions) and the same **v-structures**: colliders $X\to Z\leftarrow Y$ whose parents aren't connected.
:::

For three variables there are 25 directed graphs without cycles, but only 11 classes. So an algorithm that learns a graph from data can at best find the class. In the student network, the arrows $D\to G\leftarrow I$ are fixed by the data. The arrow $I\to S$ could be turned round.

:::derive[Why chain and fork can't be distinguished]
$$
\begin{aligned}P(x)P(z\mid x)P(y\mid z)&=P(x,z)\,P(y\mid z)\\&=P(z)P(x\mid z)P(y\mid z)\end{aligned}
$$

Each distribution of the chain is one of the fork, with other tables, and the other way round. For the collider, $P(x)P(y)P(z\mid x,y)$ can't be rewritten like this, because it forces $X\perp Y$.
:::

### Computing without listing everything

**The idea.** $ab+ac=a(b+c)$. The left side has two multiplications, the right side one. Used systematically, this turns exponential sums into short ones.

:::derive[Variable elimination for the good letter]
$$
\begin{aligned}&P(l^1)\\&\quad =\sum_{G}P(l^1\mid G)\sum_{D,I}P(D)P(I)\\&\qquad\quad\cdot P(G\mid D,I)\underbrace{\sum_SP(S\mid I)}_{=1}\end{aligned}
$$

The sum over $S$ is 1, so $S$ never needs to be touched. Then compute the inner sum once, as a small table $m(G)$ with 3 entries: $P(G)=(0.362,\,0.288,\,0.350)$. Finally $0.9\cdot0.362+0.6\cdot0.288+0.01\cdot0.350=0.502$.
:::

In a chain $X_1\to\dots\to X_n$ with $k$ values each, elimination takes about $nk^2$ steps instead of $k^n$. In general, the cost is $k$ to the power of the largest group of variables that ever appears together in one table. The smallest possible value over all orders (minus one) is the **treewidth** of the graph. It is 1 for trees, and about $n$ for a grid of $n\times n$. So trees are easy and grids are hard. In the general case, exact inference is NP-hard ([Cooper, 1990](https://doi.org/10.1016/0004-3702\(90\)90060-D)), and we need sampling (chapter 22) or approximations (chapter 23).

### Seeing is not doing

**The idea.** People who carry umbrellas get wet more often. Taking away their umbrellas won't make them drier. $P(\text{wet}\mid\text{umbrella})$ describes what we *see*. What happens if we *act* is another distribution, written $P(\text{wet}\mid do(\text{umbrella}))$.

:::formula[Intervention: cut the arrows into X]
$$
\begin{aligned}&P(\dots\mid do(X=x))\\&\quad =\prod_{i:\,X_i\ne X}P(X_i\mid\text{Pa}(X_i))\Big|_{X=x}\end{aligned}
$$
:::

If I set $X$ by hand, its usual causes no longer matter. So its factor $P(X\mid\text{Pa}(X))$ disappears. All others stay. This only works if the arrows are causal. It is the point where a graph becomes more than a way of storing a table.

:::derive[The adjustment formula]
Let $Z$ influence both the treatment $X$ and the result $Y$: $Z\to X$, $Z\to Y$, $X\to Y$. Observing gives

$$
P(y\mid x)=\sum_zP(y\mid x,z)\,P(z\mid x)
$$

Intervening removes the factor $P(x\mid z)$:

$$
P(y\mid do(x))=\sum_zP(y\mid x,z)\,P(z)
$$

The only difference is the weight: $P(z\mid x)$ or $P(z)$. In the first, those who *chose* the treatment count. In the second, everyone does.
:::

**Real numbers.** A [study from 1986](https://doi.org/10.1136/bmj.292.6524.879) compared two treatments for kidney stones:

| | Open surgery | Through the skin |
|---|---|---|
| Small stones | **81 of 87 (93%)** | 234 of 270 (87%) |
| Large stones | **192 of 263 (73%)** | 55 of 80 (69%) |
| All | 273 of 350 (78%) | **289 of 350 (83%)** |

Surgery is better for small stones, *and* for large stones, but worse overall? This is **Simpson's paradox**. Doctors chose surgery for the difficult cases. The size of the stone is a common cause. Adjusted with $P(\text{small})=\frac{357}{700}=0.51$, surgery gets $0.51\cdot0.931+0.49\cdot0.730=0.833$, and the other method $0.779$. If you had to choose a treatment for a patient of unknown stone size, the adjusted numbers are the right ones.

::viz{name=d19-doing}

No statistical test can tell you *whether* to adjust. If $Z$ were a consequence of the treatment, adjusting would be wrong. The graph decides, and the graph comes from knowledge, or from experiments in which chance chooses $X$.

### Learning the tables, and the structure

:::derive[The likelihood falls apart]
With complete data, the log-likelihood is a sum over nodes, and each table can be learnt on its own:

$$
\ln P(\text{data})=\sum_i\sum_{n}\ln P\big(x_i^{(n)}\mid\text{pa}_i^{(n)}\big)
$$

The best table is simply the counted share (use a Lagrange multiplier for the condition that rows add up to 1). Insert it, with $N$ examples:

$$
\ln P=N\sum_iI(X_i;\text{Pa}(X_i))-N\sum_iH(X_i)
$$

$I$ is the mutual information and $H$ the entropy, both measured on the data. Only the first sum depends on the graph.
:::

Two consequences. More arrows never lower the likelihood, so it always prefers the complete graph. We need a penalty, for instance $\frac{\ln N}2$ per free number (BIC). And if each node may have at most one parent, the best graph is the **spanning tree with the largest total mutual information** ([Chow and Liu, 1968](https://doi.org/10.1109/TIT.1968.1054142)), found in no time. With two or more parents per node, finding the best graph is NP-hard.

```python
import numpy as np
from itertools import product, combinations
nodes = range(3); pairs = [(a, b) for a in nodes for b in nodes if a != b]
def acyclic(E):
    left = set(nodes)
    while left:
        free = [v for v in left if not any(b == v and a in left for a, b in E)]
        if not free: return False
        left -= set(free)
    return True
dags = [E for r in range(4) for E in combinations(pairs, r) if acyclic(E)]
def signature(E):                                          # connections and v-structures
    skel = frozenset(frozenset(e) for e in E)
    v = frozenset((frozenset((a, c)), b) for a, b in E for c, d in E if b == d and a != c and frozenset((a, c)) not in skel)
    return skel, v
assert len(dags) == 25 and len({signature(E) for E in dags}) == 11

ok = {("A", "small"): (81, 87), ("A", "large"): (192, 263), ("B", "small"): (234, 270), ("B", "large"): (55, 80)}
n = {z: sum(ok[t, z][1] for t in "AB") / 700 for z in ("small", "large")}
see = {t: sum(ok[t, z][0] for z in n) / sum(ok[t, z][1] for z in n) for t in "AB"}
do = {t: sum(n[z] * ok[t, z][0] / ok[t, z][1] for z in n) for t in "AB"}
print({t: (round(see[t], 3), round(do[t], 3)) for t in "AB"})            # the order turns round
assert see["A"] < see["B"] and do["A"] > do["B"]
```

:::answer[Prove it yourself: X → M → Y, with a hidden common cause of X and Y. Can the effect of X on Y still be found?]
Yes, although we can't adjust for the hidden cause. The effect of $X$ on $M$ isn't confounded: $P(m\mid do(x))=P(m\mid x)$. The effect of $M$ on $Y$ is confounded only through $X$, so adjust for $X$: $P(y\mid do(m))=\sum_{x'}P(y\mid m,x')P(x')$. Chain the two:

$$
\begin{aligned}&P(y\mid do(x))\\&\quad =\sum_mP(m\mid x)\sum_{x'}P(y\mid m,x')P(x')\end{aligned}
$$

This is Pearl's *front-door formula*. Everything on the right can be measured by watching alone.
:::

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
