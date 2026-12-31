---
n: 11
title: Word vectors
blurb: A network can only read numbers. Which numbers should stand for "cat", so that they are close to the ones for "dog"?
part: Making networks work
source: Lecture 10 and the Week 9 slides
---
## The problem

We want to feed text to a neural network, for example to decide whether a film review is positive. The network needs vectors. How do we turn a word into a vector?

The simplest way is a **one-hot** vector. Collect all different words of the text, the **vocabulary** $V$. Word number $i$ gets a vector with a 1 in place $i$ and zeros elsewhere.

This has two problems:
- **Size.** The vectors are as long as the vocabulary: 50,000 for the Penn Treebank corpus, 13 million for Google's 1T corpus.
- **No similarity.** Any two different words have the distance $\sqrt2$ and the cosine similarity 0. "Cat" is as far from "dog" as from "truck".

We want short vectors in which similar words lie close together.

## The intuition

:::idea
A word is known by its neighbours. If two words keep appearing next to the same words, give them similar vectors.
:::

The linguist J. R. Firth put it this way in 1957: "You shall know a word by the company it keeps". Look at this sentence: *a bank is a financial institution that accepts deposits from the public and creates credit*. The words *financial*, *deposits* and *credit* say a great deal about *bank*.

:::intuition[Guessing people from their calendars]
You don't know two people, but you see their calendars. Both have "rehearsal", "concert" and "tuning" in them. They have never met, but you guess that both are musicians. Word vectors work in the same way: what counts is not whether two words meet, but whether they meet the same others.

**Where the analogy breaks down**
- A person has one calendar. A word like *bank* has several meanings, but gets only one vector here, a mixture of all of them.
- Opposites share calendars too. *Hot* and *cold* appear next to the same words, so their vectors are close.
:::

## Counting neighbours

Slide over the text and count how often word $c$ appears within $k$ words of word $w$. The result is the **co-occurrence matrix** $X$. Each row describes one word.

::viz{name=11-counts}

Very common words such as *the* and *for* get large counts everywhere. They would drown out the rest. Three remedies:
1. Leave out the most frequent words.
2. Cap the counts: $\min(X_{wc},t)$, for example with $t=100$.
3. Ask how much **more often than by chance** the words meet.

The third one is the best known:

:::formula[Pointwise mutual information (PMI)]
$$
\begin{aligned}\text{PMI}(w,c)&=\log\frac{p(c\mid w)}{p(c)}\\&=\log\frac{\text{count}(w,c)\cdot N}{\text{count}(w)\,\text{count}(c)}\end{aligned}
$$
:::

Here $N$ is the number of words in the text. If $w$ and $c$ meet exactly as often as chance would have it, PMI is $\log1=0$. If they never meet, it is $-\infty$, which is useless in a matrix. So we use **positive PMI**: every negative value becomes 0.

:::wrong[the lecture's example table]
The lecture announces a window of $k=2$. But its table shows that *user* and *system* meet twice, and that *human* meets *for*. In the four sentences, these pairs are four and three words apart. The table fits $k=4$. Its PMI values, such as 2.944 for *human* and *machine*, use $N=19$, although the text has 23 words. With $N=23$ the value is $\ln23=3.135$. The animation uses the correct numbers.
:::

## Shorter vectors with the SVD

PPMI vectors are still as long as the vocabulary, and mostly zeros. Chapter 7 gave us the tool: keep the $k$ largest terms of the singular value decomposition.

$$
X\approx\hat X=U_k\Sigma_kV_k^\top
$$

**Why should this help with meaning?** Take eight bits to describe a colour. Very light green, light green and dark green have different codes. If you may only keep four bits, you keep the most important ones, and all three become "green". Losing detail makes the similarity visible. In the same way, two words that never meet can get a clearly positive entry in $\hat X$, because their neighbours overlap.

:::derive[Which rows do we use as word vectors?]
The rows of $\hat X$ are still long. We want short vectors with the **same dot products**. Look at all of them at once:

$$
\begin{aligned}\hat X\hat X^\top&=(U\Sigma V^\top)(U\Sigma V^\top)^\top\\&=U\Sigma\underbrace{V^\top V}_{I}\Sigma^\top U^\top\\&=(U\Sigma)(U\Sigma)^\top\end{aligned}
$$

So the rows of $W_{\text{word}}=U\Sigma$ have exactly the same dot products, and only $k$ numbers each. The rows of $V$ describe the context words.
:::

## Learning by predicting

The methods so far **count**. The next ones **predict**: choose a simple task for which every text provides free training data, and use the weights it learns. The task is: given a word, guess a word next to it.

### Continuous bag of words (CBOW)

Start with one context word $c$, for example *sat*, and predict the word $w$, for example *on*.

| Symbol | Meaning |
|---|---|
| $u_c\in\mathbb R^k$ | the vector of $c$ as a **context** word, a column of $W_{\text{context}}$ |
| $v_w\in\mathbb R^k$ | the vector of $w$ as a predicted **word**, a column of $W_{\text{word}}$ |
| $k$ | the size of the vectors, for example 300 |

The input is one-hot. Multiplying a matrix by a one-hot vector just picks out one column, so the hidden layer is $h=W_{\text{context}}x_c=u_c$. No activation function is used. A softmax over the whole vocabulary gives

:::formula[Predicting a word]
$$
\hat y_w=P(w\mid c)=\frac{\exp(u_c^\top v_w)}{\sum_{w'\in V}\exp(u_c^\top v_{w'})}
$$
:::

and the loss is $\mathscr L=-\log\hat y_w$ for the word that really stood there.

:::derive[The update rule]
$$
\mathscr L=-u_c^\top v_w+\log\sum_{w'}\exp(u_c^\top v_{w'})
$$

Differentiate with respect to the vector of the correct word:

$$
\nabla_{v_w}\mathscr L=-u_c+\hat y_w\,u_c=-(1-\hat y_w)\,u_c
$$

So a step of gradient descent is

$$
v_w\leftarrow v_w+\eta\,(1-\hat y_w)\,u_c
$$

For every **other** word $w'$, the first term is missing:

$$
v_{w'}\leftarrow v_{w'}-\eta\,\hat y_{w'}\,u_c
$$
:::

:::slow[one push and pull]
Three words, and the model gives them the probabilities $\hat y=(0.5,\,0.3,\,0.2)$. The first is the right one.

1. **The right word** is pulled *towards* the context vector $u_c$ with the strength $1-0.5=0.5$.
2. **The second** is pushed *away* with the strength $0.3$, the third with $0.2$.
3. **The strengths balance:** $0.5=0.3+0.2$. What one word gains, the others lose.

As the model gets better, say $\hat y_1=0.99$, the pull falls to $0.01$. Words that are already right hardly move.

Now do this for a whole text. Words that appear in similar contexts are pulled towards the same vectors $u_c$. So they end up near each other, although nobody ever compared them directly. That is the whole secret of word vectors.

The cost is in step 2: with 50,000 words, 49,999 vectors must be pushed for each example. All the tricks below are ways of pushing fewer.
:::

Read it like this. The correct word's vector gets a piece of $u_c$ added, so it turns towards $u_c$. If the prediction is already right, $\hat y_w\approx1$, nothing happens. All other words are pushed away from $u_c$, in proportion to how strongly they were predicted.

Now take two words that share many contexts, such as *cat* and *dog*. Both are pulled towards the same context vectors, so they end up close to each other. The lecture adds, honestly, that this is an intuition and not a proof.

::viz{name=11-word2vec}

With several context words, the hidden layer is the **sum** of their vectors, $h=\sum_iu_{c_i}$. The order of the words is lost. That's why it's called a "bag" of words.

### Skip-gram

Skip-gram turns the task around: given the word, predict each of its context words. The loss is the sum of the cross-entropies of all context words, usually on both sides. ([Mikolov and colleagues, 2013](https://arxiv.org/abs/1301.3781))

Both models share one weakness: the softmax. Its denominator is a sum over the whole vocabulary, for **every** training step. There are three ways out.

Both models are the same small network, used in two directions:

::viz{name=f11-network}

### Way out 1: negative sampling

Don't ask "which of 100,000 words is it?". Ask "does this pair come from the text, yes or no?"

- $D$: real pairs $(w,c)$ from the text, such as (*sat*, *chair*)
- $D'$: made-up pairs $(w,r)$ with a random word, such as (*sat*, *oxygen*)

A sigmoid gives the probability that a pair is real: $P(z=1\mid w,c)=\sigma(u_c^\top v_w)$. We want it to be high for $D$, and low for $D'$. Since $1-\sigma(x)=\sigma(-x)$, we maximise

:::formula[Skip-gram with negative sampling]
$$
\sum_{(w,c)\in D}\log\sigma(u_c^\top v_w)+\sum_{(w,r)\in D'}\log\sigma(-u_r^\top v_w)
$$
:::

For each real pair, draw $k$ random words. ([Mikolov and colleagues, 2013](https://arxiv.org/abs/1310.4546), used 5 to 20 for small and 2 to 5 for large datasets.) They are drawn with probability

$$
P(r)=\frac{\text{count}(r)^{3/4}}{\sum_{r'}\text{count}(r')^{3/4}}
$$

The power $\frac34$ gives rare words a slightly better chance than their plain frequency would.

In pictures, true pairs pull each other close and random pairs push each other away:

::viz{name=f11-negative}

### Way out 2: a contrastive loss

Compute a score $s$ for a real phrase such as *sat on*, and a score $s_c$ for a corrupted one, *sat abracadabra*. The real one should win by at least a margin $m$:

$$
\text{minimise}\quad\max(0,\;m-s+s_c)
$$

If the real phrase is ahead by more than $m$, the loss is 0 and nothing changes.

### Way out 3: hierarchical softmax

Put the words at the leaves of a binary tree. Predicting a word means walking from the root to its leaf, and at each node deciding: left or right?

::viz{name=11-tree}

Each inner node $i$ has a vector $u_i$. With the context vector $v_c$, the probability of going left is $\sigma(v_c^\top u_i)$, and of going right $1-\sigma(v_c^\top u_i)$. The probability of a word is the product along its path:

$$
P(w\mid c)=\prod_{k}P(\pi(w)_k\mid v_c)
$$

where $\pi(w)$ lists the turns to $w$. At every node the two options add up to 1, so the probabilities of all leaves do too. A balanced tree needs only about $\log_2|V|$ decisions: 17 instead of 100,000. The lecture notes that even a random arrangement of the words works well.

## GloVe: count and learn

Counting uses the whole text at once. Predicting learns well, but sees only one pair at a time. [GloVe](https://aclanthology.org/D14-1162/) (Pennington, Socher and Manning, 2014) combines them: learn vectors whose dot products match the **global** counts.

:::derive[Where the formula comes from]
Let $X_{ij}$ be the count of words $i$ and $j$ together, and $X_i=\sum_jX_{ij}$. We would like the dot product to say how likely $j$ is near $i$:

$$
\begin{aligned}v_i^\top v_j&\approx\log P(j\mid i)=\log X_{ij}-\log X_i\\v_j^\top v_i&\approx\log P(i\mid j)=\log X_{ij}-\log X_j\end{aligned}
$$

The left sides are equal, but the right sides aren't. So take the average of both:

$$
v_i^\top v_j=\log X_{ij}-\tfrac12\log X_i-\tfrac12\log X_j
$$

The last two terms depend on one word each. Let the model learn them as biases $b_i$ and $b_j$.
:::

:::formula[GloVe]
$$
\begin{aligned}&\min\sum_{i,j}f(X_{ij})\big(v_i^\top v_j+b_i+b_j-\log X_{ij}\big)^2\\&f(x)=\begin{cases}(x/x_{\max})^\alpha&x<x_{\max}\\1&\text{otherwise}\end{cases}\end{aligned}
$$
:::

The weight $f$ has two jobs. Rare pairs are unreliable, so they count less. And very frequent pairs shouldn't dominate, so the weight stops at 1. For $X_{ij}=0$ it is 0, which also avoids $\log0$. The paper uses $x_{\max}=100$ and $\alpha=\frac34$.

::viz{name=11-glove}

## How good are the vectors?

- **Similarity.** People rate how related two words are, say 0.8 for *cat* and *dog*. Compare with the cosine similarity of the vectors, over many pairs. The better model has the higher **correlation** with the ratings.
- **Synonyms.** Given a word and four candidates, does the right one have the highest cosine similarity?
- **Analogies.** *Brother is to sister as grandson is to …?* Find the word nearest to $v_{\text{sister}}-v_{\text{brother}}+v_{\text{grandson}}$. It also works for grammar: *work, works, speak, …?*

**Which method wins?** [Baroni and colleagues (2014)](https://aclanthology.org/P14-1023/) found that predicting beats counting nearly everywhere. [Levy and colleagues (2015)](https://aclanthology.org/Q15-1016/) looked more closely. Much of the difference came from the settings, not from the method. With good settings, the plain SVD does well on similarity, though not on analogies.

**They are closer than they look.** [Levy and Goldberg (2014)](https://proceedings.neurips.cc/paper_files/paper/2014/hash/b78666971ceae55a8e87efb7cbfd9ad4-Abstract.html) showed that skip-gram with negative sampling also factorises a matrix, without ever building it:

$$
u_c^\top v_w\approx\text{PMI}(w,c)-\log k
$$

Here $k$ is the number of negative samples. So word2vec and the SVD work on almost the same matrix.

:::beyond[one vector per word is not enough]
All methods here give *bank* the same vector in "river bank" and "bank account". Models such as [BERT](https://arxiv.org/abs/1810.04805) compute a new vector for each word **in its sentence**. Chapter 18 shows how.
:::

## Worked example

:::example[One softmax step]
Three words with the vectors $v_1=[1,0]$, $v_2=[0,1]$, $v_3=[-1,1]$. The context vector is $u=[1,2]$, and the correct word is number 1.

**Scores:** $u^\top v=[1,\;2,\;1]$

**Softmax:** $e^1,e^2,e^1=2.718,\;7.389,\;2.718$, with the sum 12.825. So $\hat y=[0.212,\;0.576,\;0.212]$.

**Loss:** $-\ln0.212=1.551$

**Update with $\eta=0.1$**

- $v_1\leftarrow[1,0]+0.1\times0.788\times[1,2]=[1.079,\;0.158]$
- $v_2\leftarrow[0,1]-0.1\times0.576\times[1,2]=[-0.058,\;0.885]$
- $v_3\leftarrow[-1,1]-0.1\times0.212\times[1,2]=[-1.021,\;0.958]$

The correct word moved towards $u$. The strongest wrong word was pushed away most.
:::

## In code

```python
import numpy as np
text = ("human machine interface for computer applications . "
        "user opinion of computer system response time . "
        "user interface management system . "
        "system engineering for improved response time")
S = [s.split() for s in text.split(" . ")]
V = sorted({w for s in S for w in s})
ix = {w: i for i, w in enumerate(V)}
X, n, k = np.zeros((len(V), len(V))), np.zeros(len(V)), 4
for s in S:
    for i, w in enumerate(s):
        n[ix[w]] += 1
        for j in range(max(0, i - k), min(len(s), i + k + 1)):
            if j != i:
                X[ix[w], ix[s[j]]] += 1
assert X[ix["user"], ix["system"]] == 2

with np.errstate(divide="ignore"):
    ppmi = np.maximum(0, np.log(X * n.sum() / np.outer(n, n)))
assert np.isclose(ppmi[ix["human"], ix["machine"]], np.log(23))

U, s, Vt = np.linalg.svd(ppmi)
W = U[:, :2] * s[:2]                             # two numbers per word
low = U[:, :2] @ np.diag(s[:2]) @ Vt[:2]
assert np.allclose(W @ W.T, low @ low.T)         # same dot products

cos = lambda a, b: a @ b / np.linalg.norm(a) / np.linalg.norm(b)
h, u = ix["human"], ix["user"]
print(X[h, u], round(cos(ppmi[h], ppmi[u]), 2), round(cos(W[h], W[u]), 2))
assert X[h, u] == 0 and cos(W[h], W[u]) > cos(ppmi[h], ppmi[u])
```

*Human* and *user* never meet in this text. Still they are similar, and the two-number vectors show it more clearly (0.62) than the full rows (0.31).

## Going deeper

:::beyond[graduate level]
This part goes further than the notes and the lectures. It uses more maths, and you can skip it on a first reading. Each result is proved here, or its source is linked. The code at the end checks the main results with numbers.
:::

Why should dot products of vectors know anything about meaning? This part proves what word2vec converges to, when negative sampling gives true probabilities, and why analogies work.

### Word2vec factorises a matrix: the proof

**The idea.** For each pair of words, negative sampling plays tug of war. Real pairs pull the dot product up, random pairs pull it down. Where the forces cancel, the dot product has a value that we can calculate.

Let $\#(w,c)$ be the number of real pairs, $\#(w)$ and $\#(c)$ the counts of the words in pairs, and $\lvert D\rvert$ the number of all pairs. For each real pair, $k$ random context words are drawn from the plain frequencies $\#(c)/\lvert D\rvert$.

:::derive[Levy and Goldberg's result]
Assume the vectors are long enough that every dot product $x=u_c^\top v_w$ can be chosen freely. The part of the objective that contains this pair is

$$
\begin{aligned}\ell(x)={}&\#(w,c)\log\sigma(x)\\&+k\,\#(w)\frac{\#(c)}{\lvert D\rvert}\log\sigma(-x)\end{aligned}
$$

Write $A=\#(w,c)$ and $B=k\,\#(w)\#(c)/\lvert D\rvert$. Since $\frac d{dx}\log\sigma(x)=\sigma(-x)$ and $\frac d{dx}\log\sigma(-x)=-\sigma(x)$, the maximum is at

$$
A\,\sigma(-x)=B\,\sigma(x)\quad\Rightarrow\quad e^x=\frac{\sigma(x)}{\sigma(-x)}=\frac AB
$$

Take the logarithm:

$$
\begin{aligned}u_c^\top v_w&=\log\frac{\#(w,c)\,\lvert D\rvert}{\#(w)\,\#(c)}-\log k\\&=\text{PMI}(w,c)-\log k\quad\blacksquare\end{aligned}
$$
:::

With short vectors the equation can't hold for all pairs. Then the objective decides where to be exact. Pairs with large counts pull hardest, so frequent pairs are fitted better. The SVD, in contrast, treats every entry of the matrix the same. That is the real difference between the two.

::viz{name=d11-sgns}

### Negative sampling isn't quite a language model

It has a sister with a stronger guarantee: **noise-contrastive estimation**, or NCE ([Gutmann and Hyvärinen, 2010](https://proceedings.mlr.press/v9/gutmann10a.html)).

:::derive[Learn a density by playing "real or fake?"]
Mix one true word $w\sim p(w\mid c)$ with $k$ words from a known noise distribution $q$. By Bayes' rule the probability that a given $w$ is the real one is

$$
\begin{aligned}P(\text{real}\mid w,c)&=\frac{p(w\mid c)}{p(w\mid c)+k\,q(w)}\\&=\sigma\Big(\log\frac{p(w\mid c)}{k\,q(w)}\Big)\end{aligned}
$$

So train a classifier of the form $\sigma\big(s(w,c)-\log(k\,q(w))\big)$. The best one has

$$
s(w,c)=\log p(w\mid c)
$$

This is already normalised, although nobody ever computed the denominator.
:::

Negative sampling leaves out the correction $\log(kq(w))$. So its score isn't $\log p$, but the PMI shifted by $\log k$. For good vectors that is no loss. For a language model that must give probabilities, use NCE. The trick of learning a density by classification returns with full force in the GANs of chapter 25.

### Contrast and information

Modern contrastive learning uses a softmax over one correct partner and $K-1$ random ones. Its loss is called **InfoNCE** ([van den Oord and colleagues, 2018](https://arxiv.org/abs/1807.03748)):

$$
\mathscr L_K=-\mathbb E\Big[\log\frac{e^{s(x,y)}}{\sum_{j=1}^Ke^{s(x,y_j)}}\Big]
$$

The best score is the PMI, $s=\log\frac{p(y\mid x)}{p(y)}$ plus any function of $x$. And the loss is tied to the **mutual information**, the average PMI:

$$
I(X;Y)\ge\log K-\mathscr L_K
$$

Since $\mathscr L_K\ge0$, the right side can never exceed $\log K$. To prove 10 nats of common information, you need at least $e^{10}\approx22{,}000$ candidates. That is one reason why such methods want large batches.

### Why do analogies become parallelograms?

**The idea.** What do *king* : *man* and *queen* : *woman* have in common? For nearly every context word $c$, the *ratio* of its probabilities is the same: "crown" is far more likely near *king* than near *man*, and by the same factor more likely near *queen* than near *woman*.

:::derive[From equal ratios to equal differences]
Write the claim as

$$
\frac{p(c\mid\text{king})}{p(c\mid\text{man})}\approx\frac{p(c\mid\text{queen})}{p(c\mid\text{woman})}\quad\text{for all }c
$$

Divide the numerator and denominator of each side by $p(c)$ and take logarithms. Then for every $c$

$$
\begin{aligned}&\text{PMI}(\text{king},c)-\text{PMI}(\text{man},c)\\&\approx\text{PMI}(\text{queen},c)-\text{PMI}(\text{woman},c)\end{aligned}
$$

If $u_c^\top v_w=\text{PMI}(w,c)+$ const, this says

$$
u_c^\top(v_{\text{king}}-v_{\text{man}}-v_{\text{queen}}+v_{\text{woman}})\approx0
$$

for all $c$. The context vectors point in all directions of the space, so the bracket itself must be about 0:

$$
v_{\text{king}}-v_{\text{man}}+v_{\text{woman}}\approx v_{\text{queen}}
$$
:::

So analogies work exactly as far as these ratios agree. The logarithm turns ratios into differences. That is why raw counts don't have this property, but PMI, word2vec and GloVe do. For a model of text in which such a structure arises by itself, see [Arora and colleagues (2015)](https://arxiv.org/abs/1502.03520). A practical warning: most tests forbid the three input words as answers. Without this rule, the nearest vector is often one of them.

### Which power of the singular values?

After the SVD $X\approx U_k\Sigma_kV_k^\top$ we chose $U_k\Sigma_k$ as word vectors, which keeps the dot products of the rows. But word2vec treats words and contexts alike, which corresponds to $U_k\Sigma_k^{1/2}$ and $V_k\Sigma_k^{1/2}$. In the experiments of [Levy and colleagues (2015)](https://aclanthology.org/Q15-1016/), the exponents $\frac12$ and even $0$ worked better on similarity tasks than the "correct" $1$. A smaller exponent gives the weaker directions more say. The best reconstruction of a matrix and the best vectors for a task aren't the same goal.

```python
import numpy as np
rng = np.random.default_rng(0)
A = rng.integers(1, 40, size=(5, 5)).astype(float); D, k = A.sum(), 3
B = k * np.outer(A.sum(1), A.sum(0)) / D
sig = lambda x: 1 / (1 + np.exp(-x))
V, U = rng.normal(size=(5, 5)) * 0.3, rng.normal(size=(5, 5)) * 0.3     # as long as needed
for _ in range(60000):
    X = V @ U.T; G = (A * sig(-X) - B * sig(X)) / D
    V, U = V + 1.0 * G @ U, U + 1.0 * G.T @ V
pmi = np.log(A * D / np.outer(A.sum(1), A.sum(0)))
assert np.allclose(V @ U.T, pmi - np.log(k), atol=0.02)    # Levy and Goldberg

p, q = rng.dirichlet(np.ones(6)), rng.dirichlet(np.ones(6))               # NCE gives log p, normalised
s = np.zeros(6)
for _ in range(100000): s += 0.5 * (p * sig(-(s - np.log(k * q))) - k * q * sig(s - np.log(k * q)))
assert np.allclose(np.exp(s), p, atol=1e-3) and np.isclose(np.exp(s).sum(), 1, atol=1e-3)
```

:::answer[Prove it yourself: what does the exponent ¾ in the sampling change?]
Replace $\#(c)/\lvert D\rvert$ by $P_\alpha(c)=\#(c)^\alpha/\sum_{c'}\#(c')^\alpha$ in the derivation. Only $B$ changes, and the result is $\log\frac{p(c\mid w)}{P_\alpha(c)}-\log k$. For rare words, $P_{3/4}(c)$ is larger than their frequency, so their PMI becomes smaller. This corrects a well-known weakness of the PMI: it overrates rare words, because a single chance meeting already gives a huge value.
:::

## Common mistakes

:::trap[Easy to get wrong]
- **Thinking that similar words must appear together.** They must appear in similar surroundings.
- **Taking word2vec for a deep network.** It has one linear hidden layer and no activation function.
- **Forgetting that each word has two vectors**, one as word and one as context. Usually the first is kept, or their sum.
- **Including the question words in an analogy.** The nearest vector to $b-a+c$ is often $c$ or $b$ itself. They are left out by convention.
- **Reading vectors as truth.** They reflect the texts, including their prejudices.
:::

## How it compares

| | PPMI + SVD | word2vec | GloVe |
|---|---|---|---|
| Uses | global counts | one window at a time | global counts |
| Learns by | matrix factorisation | predicting | weighted least squares |
| Treats frequent pairs | log and PMI | sampling | the weight $f$ |
| New text | start again | keep training | count again |

| | CBOW | Skip-gram |
|---|---|---|
| Input → output | context → word | word → context |
| Speed | faster | slower |
| Rare words | weaker | better |

The last two rows follow the usual experience with these models. The lecture doesn't discuss them.

## Practice

::::practice[Try these before opening the answers]
1. A text has 1,000,000 words. *New* appears 2,000 times, *York* 500 times, and together 400 times. What is their PMI (natural log)?

:::answer
$\ln\frac{400\times10^6}{2000\times500}=\ln400=5.99$. They meet 400 times as often as by chance.
:::

2. The vocabulary has 10,000 words and the vectors have 300 numbers. How many weights does skip-gram have?

:::answer
Two matrices: $2\times10{,}000\times300=6$ million.
:::

3. How many decisions does hierarchical softmax need for 65,536 words? And how many node vectors are there?

:::answer
$\log_2 65{,}536=16$ decisions in a balanced tree. It has $65{,}536-1=65{,}535$ inner nodes, each with a vector.
:::

4. In GloVe with $x_{\max}=100$ and $\alpha=0.75$, how much weight does a pair with count 10 get?

:::answer
$(10/100)^{0.75}=0.178$.
:::
::::

## In short

:::summary
- One-hot vectors are long and say nothing about similarity.
- Counting: co-occurrence matrix, then PPMI, then SVD. The word vectors are the rows of $U\Sigma$.
- Predicting: CBOW guesses the word from its context, skip-gram the context from the word.
- The full softmax is slow. Use negative sampling, a contrastive loss or a tree.
- GloVe fits dot products to the logarithm of global counts.
- Word2vec with negative sampling factorises a shifted PMI matrix, so the two worlds are close.
:::
