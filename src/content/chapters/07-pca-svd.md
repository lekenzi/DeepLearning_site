---
n: 7
title: Eigenvectors, PCA and the SVD
blurb: Which few directions carry most of the information? The linear algebra behind compression, autoencoders and exploding gradients.
part: Making networks work
source: Lecture 6
---
## The problem

A photo of a face with $100\times100$ pixels is a list of 10,000 numbers. Yet faces are alike: two eyes, a nose, a mouth, in nearly the same places. Surely we don't need 10,000 numbers to say which face it is.

Often the measured columns depend on each other. If one column is height in centimetres and another is height in inches, the second tells us nothing new. We want a **smaller set of new columns** that keeps nearly everything.

Before this, people picked columns by hand. Principal component analysis (PCA) finds the best new columns by itself. The tool behind it is the **eigenvector**. It will return in later chapters: it explains why gradients explode in recurrent networks, how weight decay works, and how to make word vectors from counts.

## The intuition

:::idea
A matrix pushes most vectors in a new direction. A few special directions are only stretched. Along those directions, the matrix is as simple as multiplying by a number.
:::

:::intuition[The best place to photograph a fish]
You want to show a flat fish in one photo, a flat picture of a solid thing. From the front you see a thin line. From the side you see its length and its fins. The best photo is taken from the angle where the fish looks **most spread out**, because then the least is hidden.

PCA looks for that angle. It asks along which direction the data is most spread out.

**Where the analogy breaks down**
- A photo is always two-dimensional. PCA can keep any number of dimensions.
- PCA only knows "spread". If the detail you care about varies little, PCA will throw it away.
- PCA can only turn and flatten. It can't unroll a curved sheet.
:::

## Eigenvectors

Multiply a matrix and a vector, and you get a new vector. Usually both its direction and its length change:

$$
\begin{bmatrix}1&2\\2&1\end{bmatrix}\begin{bmatrix}1\\3\end{bmatrix}=\begin{bmatrix}7\\5\end{bmatrix}
$$

But some vectors keep their direction:

$$
\begin{bmatrix}1&2\\2&1\end{bmatrix}\begin{bmatrix}1\\1\end{bmatrix}=\begin{bmatrix}3\\3\end{bmatrix}=3\begin{bmatrix}1\\1\end{bmatrix}
$$

:::formula[Eigenvector and eigenvalue]
$$
Ax=\lambda x,\qquad x\ne0
$$
:::

| Symbol | Meaning |
|---|---|
| $A$ | a square matrix, $n\times n$ |
| $x$ | an **eigenvector** of $A$: its direction doesn't change |
| $\lambda$ | its **eigenvalue**: the factor by which it is stretched. Negative means flipped |
| $\lambda_1$ | the **dominant** eigenvalue, the one with the largest absolute value |

To find them, solve $\det(A-\lambda I)=0$. For our matrix, $(1-\lambda)^2-4=0$, so $\lambda=3$ or $\lambda=-1$.

### Multiply again and again

::viz{name=7-power}

Two restaurants share the same guests. Each day, a share $p$ of the Chinese restaurant's guests come back to it, and the rest go to the Mexican one. A share $q$ of the Mexican restaurant's guests return, the rest switch:

$$
v_{t+1}=\begin{bmatrix}p&1-q\\1-p&q\end{bmatrix}v_t
$$

Every column adds up to 1, because no guest is lost. A matrix with non-negative entries and such columns is called **stochastic**, and its largest eigenvalue is 1. Choose "Two restaurants" above: with $p=0.8$ and $q=0.6$, the guests settle at two thirds and one third, wherever they started.

:::derive[Why the dominant eigenvector wins]
Suppose $A$ has $n$ independent eigenvectors $x_1,\dots,x_n$. Then any start vector is a mixture of them:

$$
v_0=\alpha_1x_1+\alpha_2x_2+\dots+\alpha_nx_n
$$

Each multiplication scales each part by its own eigenvalue:

$$
\begin{aligned}A^tv_0&=\alpha_1\lambda_1^tx_1+\dots+\alpha_n\lambda_n^tx_n\\&=\lambda_1^t\Big(\alpha_1x_1+\sum_{i>1}\alpha_i\Big(\tfrac{\lambda_i}{\lambda_1}\Big)^tx_i\Big)\end{aligned}
$$

If $|\lambda_1|$ is larger than all the others, every fraction $\lambda_i/\lambda_1$ has size below 1, and its power goes to 0. Only $\alpha_1\lambda_1^tx_1$ is left (as long as $\alpha_1\ne0$).
:::

:::key
The length behaves like $|\lambda_1|^t$. It **explodes** if $|\lambda_1|>1$, **vanishes** if $|\lambda_1|<1$, and settles if $\lambda_1=1$. Remember this for recurrent networks in chapter 15.
:::

## A good basis

A set of $n$ **linearly independent** vectors, where none is a mixture of the others, is a **basis** of $\mathbb R^n$. Every vector $z$ can be written with it in exactly one way: $z=\alpha_1u_1+\dots+\alpha_nu_n$.

Finding the $\alpha$'s normally means solving $n$ equations, which takes about $n^3$ operations by Gaussian elimination. But if the basis is **orthonormal**, so that $u_i^\top u_j=0$ for $i\ne j$ and $u_i^\top u_i=1$, multiply both sides by $u_i^\top$, and all other terms disappear:

$$
\alpha_i=u_i^\top z
$$

That is one dot product each, about $n^2$ operations in total.

Two facts make eigenvectors a good basis:
- Eigenvectors with **different** eigenvalues are linearly independent.
- If $A$ is **symmetric**, it has a full set of **orthonormal** eigenvectors, and its eigenvalues are real.

## Eigenvalue decomposition

Put the eigenvectors in the columns of $U$, and the eigenvalues on the diagonal of $\Lambda$. The $n$ equations $Au_i=\lambda_iu_i$ become one:

$$
AU=U\Lambda
$$

:::formula[Eigenvalue decomposition (EVD)]
$$
\begin{aligned}A&=U\Lambda U^{-1}\\A&=U\Lambda U^\top&&\text{if }A\text{ is symmetric}\end{aligned}
$$
:::

The first line needs $n$ independent eigenvectors, so that $U$ can be inverted. In the symmetric case $U^\top U=I$, because the entry in row $i$ and column $j$ is $u_i^\top u_j$. So the inverse costs nothing.

:::derive[Which unit vector makes $x^\top Ax$ largest?]
Take a symmetric $A$, and maximise $x^\top Ax$ under the condition $x^\top x=1$. Without the condition we could make it as large as we like by stretching $x$. Use a Lagrange multiplier $\lambda$:

$$
L=x^\top Ax-\lambda(x^\top x-1)
$$

$$
\frac{\partial L}{\partial x}=2Ax-2\lambda x=0\;\Rightarrow\;Ax=\lambda x
$$

So the critical points are the eigenvectors. At an eigenvector, $x^\top Ax=\lambda x^\top x=\lambda$. The maximum is the largest eigenvalue, and the minimum is the smallest.
:::

:::slow[what does $p^\top\Sigma p$ mean?]
This expression appears everywhere below, so look at it once with numbers. Let $\Sigma=\begin{bmatrix}2&1\\1&2\end{bmatrix}$. Both features have variance 2, and they tend to rise together.

1. **Project the data on a direction $p$.** Each example becomes one number, $x^\top p$.
2. **The variance of these numbers** (for centred data) is the average of $(x^\top p)^2=p^\top xx^\top p$. Pull $p$ out of the average, and $p^\top\Sigma p$ is left. So it is simply *the variance seen in direction $p$*.
3. **Try three directions of length 1:**

| Direction $p$ | $p^\top\Sigma p$ |
|---|---|
| $(1,0)$ | 2 |
| $\frac1{\sqrt2}(1,1)$ | 3 |
| $\frac1{\sqrt2}(1,-1)$ | 1 |

4. **Compare with the eigenvalues.** They are 3 and 1, with exactly these last two directions as eigenvectors. No other direction gives more than 3 or less than 1. And $3+1=2+2$: turning the axes only divides the total variance differently.
:::

This small result is the heart of PCA.

## Principal component analysis

Let $X$ hold one data point in each row, $m$ points with $n$ features. First **centre** it: subtract the mean of each column. Then the covariance matrix is

$$
\Sigma=\frac1mX^\top X
$$

Its entry $\Sigma_{jk}$ says how features $j$ and $k$ vary together. The diagonal holds the variances.

Now choose a new orthonormal basis $p_1,\dots,p_n$, the columns of $P$. The new coordinates are $\hat X=XP$. What do we want from them? There are three answers, and they all lead to the same place.

### View 1: new coordinates that don't repeat each other

If two columns vary together, one of them is partly redundant. So we ask that all covariances between different new columns be zero. The covariance of $\hat X$ is

$$
\frac1m\hat X^\top\hat X=P^\top\Big(\frac1mX^\top X\Big)P=P^\top\Sigma P
$$

We need this to be diagonal: $P^\top\Sigma P=D$. That is exactly the eigenvalue decomposition of $\Sigma$. **So $P$ holds the eigenvectors of the covariance matrix.** (The new columns also have mean zero, because they are sums of columns with mean zero.)

### View 2: the smallest reconstruction error

Keep only the first $k$ of the $n$ coordinates, and rebuild each point from them:

$$
\hat x_i=\sum_{j=1}^k\alpha_{ij}p_j,\qquad\alpha_{ij}=x_i^\top p_j
$$

:::derive[The error is the variance we threw away]
The missing part is $x_i-\hat x_i=\sum_{j>k}\alpha_{ij}p_j$. The $p_j$ are orthonormal, so when we square it, all mixed terms disappear:

$$
\begin{aligned}e&=\frac1m\sum_{i=1}^m\lVert x_i-\hat x_i\rVert^2=\frac1m\sum_{i=1}^m\sum_{j>k}\alpha_{ij}^2\\&=\sum_{j>k}p_j^\top\Big(\frac1m\sum_ix_ix_i^\top\Big)p_j\\&=\sum_{j>k}p_j^\top\Sigma\,p_j\end{aligned}
$$

To make this small, the discarded directions must have the smallest $p^\top\Sigma p$. From the last derivation, those are the eigenvectors with the **smallest** eigenvalues. So $e=\sum_{j>k}\lambda_j$.
:::

### View 3: the most variance

The variance of the data along $p_j$ is

$$
\frac1m\lVert Xp_j\rVert^2=p_j^\top\Sigma\,p_j=\lambda_j
$$

So to keep the most variance, keep the eigenvectors with the **largest** eigenvalues.

::viz{name=7-pca}

What does PCA look for? Turn the cloud and watch its shadow:

::viz{name=f7-pca}

:::key
The blue and the red curve always add up to the same total. That is why "most variance" and "least error" are one and the same goal.
:::

### Faces

The lecture takes $m$ photos with $100\times100$ pixels, so $X$ is $m\times10{,}000$. The eigenvectors of the covariance matrix are again images. They look like ghostly faces, and are called **eigenfaces** ([Turk and Pentland, 1991](https://doi.org/10.1162/jocn.1991.3.1.71)). Each photo is a mixture of them. If we store the first 50 to 200 eigenfaces once, each photo needs only 50 to 200 numbers instead of 10,000.

## Singular value decomposition

The EVD only works for square matrices, and not even for all of those. But most matrices in practice, such as $X$, aren't square. They take a vector from $\mathbb R^n$ to a different space, $\mathbb R^m$, so "the same direction" makes no sense.

Instead we ask for **two** bases. We want orthonormal inputs $v_i$ that $A$ sends to orthogonal outputs:

$$
Av_i=\sigma_iu_i
$$

:::formula[Singular value decomposition (SVD)]
$$
A=U\Sigma V^\top=\sum_i\sigma_iu_iv_i^\top
$$
:::

| Symbol | Meaning |
|---|---|
| $U$ | orthonormal output directions $u_i$, the **left** singular vectors |
| $\Sigma$ | a diagonal matrix with the **singular values** $\sigma_1\ge\sigma_2\ge\dots\ge0$. (Not the covariance matrix. Both use the same letter.) |
| $V$ | orthonormal input directions $v_i$, the **right** singular vectors |

:::derive[Where do $U$, $V$ and $\sigma$ come from?]
Suppose the decomposition exists, and compute

$$
A^\top A=V\Sigma^\top U^\top U\Sigma V^\top=V\Sigma^2V^\top
$$

This is the eigenvalue decomposition of the symmetric matrix $A^\top A$. So $V$ holds its eigenvectors, and $\sigma_i=\sqrt{\lambda_i}$. In the same way, $AA^\top=U\Sigma^2U^\top$, so $U$ holds the eigenvectors of $AA^\top$.
:::

The number of non-zero singular values is the **rank** of $A$. And the sum can be cut short:

:::key[The best approximation of rank $k$]
Of all matrices with rank $k$, the one closest to $A$ is $\sum_{i=1}^k\sigma_iu_iv_i^\top$. Its squared error is $\sum_{i>k}\sigma_i^2$. ([Eckart and Young, 1936](https://doi.org/10.1007/BF02288367))
:::

::viz{name=7-svd}

**PCA is an SVD.** If $X$ is centred and $X=U\Sigma V^\top$, then the columns of $V$ are the principal directions, and the variances are $\lambda_i=\sigma_i^2/m$.

## Worked example

:::example[PCA by hand, with four points]
Take $(2,2)$, $(-2,-2)$, $(1,-1)$ and $(-1,1)$. The mean is already zero.

**1. Covariance matrix**

$$
\Sigma=\frac14\begin{bmatrix}10&6\\6&10\end{bmatrix}=\begin{bmatrix}2.5&1.5\\1.5&2.5\end{bmatrix}
$$

**2. Eigenvalues.** $(2.5-\lambda)^2=1.5^2$, so $\lambda_1=4$ and $\lambda_2=1$.

**3. Eigenvectors.** $p_1=\frac1{\sqrt2}[1,1]$ and $p_2=\frac1{\sqrt2}[1,-1]$.

**4. Keep one component.** It holds $4/5=80\%$ of the variance.

| Point | Coordinate on $p_1$ | Rebuilt | Squared error |
|---|---|---|---|
| $(2,2)$ | 2.83 | $(2,2)$ | 0 |
| $(-2,-2)$ | −2.83 | $(-2,-2)$ | 0 |
| $(1,-1)$ | 0 | $(0,0)$ | 2 |
| $(-1,1)$ | 0 | $(0,0)$ | 2 |

The average error is $4/4=1$, which is exactly $\lambda_2$.

**The example in the lecture:** the point $(3.3,3)$ and $p_1=\frac1{\sqrt2}[1,1]$. The coordinate is $6.3/\sqrt2=4.45$, and the rebuilt point is $(3.15,3.15)$.
:::

## In code

```python
import numpy as np
X = np.array([[2, 2], [-2, -2], [1, -1], [-1, 1]], float)
X = X - X.mean(axis=0)                      # always centre first

S = X.T @ X / len(X)                        # covariance matrix
lam, P = np.linalg.eigh(S)                  # for symmetric matrices, smallest first
lam, P = lam[::-1], P[:, ::-1]
print(lam)                                  # [4. 1.]

U, s, Vt = np.linalg.svd(X, full_matrices=False)
assert np.allclose(s ** 2 / len(X), lam)    # the same variances from the SVD
assert np.allclose(np.abs(Vt), np.abs(P.T)) # the same directions, up to sign

X1 = X @ P[:, :1] @ P[:, :1].T              # keep one component, then rebuild
err = ((X - X1) ** 2).sum(axis=1).mean()
assert np.isclose(err, lam[1])              # error = the eigenvalue left out
```

## Going deeper

:::beyond[graduate level]
This part goes further than the notes and the lectures. It uses more maths, and you can skip it on a first reading. Each result is proved here, or its source is linked. The code at the end checks the main results with numbers.
:::

PCA always gives an answer, even for pure noise. How do we know that the truncated SVD is really the best? When can we trust a principal component? And what is PCA as a probabilistic model?

### Why nothing beats the truncated SVD

**The idea.** A matrix of rank $k$ is blind in all but $k$ directions. But $A$ has $k+1$ directions in which it stretches by at least $\sigma_{k+1}$. So there is one direction that the simple matrix can't see and in which $A$ is still large.

:::derive[Eckart and Young, for the largest error]
Let $B$ be any matrix of rank $k$, and measure the error by $\lVert A-B\rVert_2$, the largest factor by which $A-B$ stretches a vector.

The vectors with $Bx=0$ form a space of dimension at least $n-k$. The first $k+1$ right singular vectors $v_1,\dots,v_{k+1}$ of $A$ span a space of dimension $k+1$. Together that is more than $n$, so the two spaces share a unit vector $x=\sum_{i\le k+1}c_iv_i$. For this $x$:

$$
\begin{aligned}\lVert(A-B)x\rVert^2&=\lVert Ax\rVert^2=\sum_{i\le k+1}\sigma_i^2c_i^2\\&\ge\sigma_{k+1}^2\sum_ic_i^2=\sigma_{k+1}^2\end{aligned}
$$

So every $B$ of rank $k$ has an error of at least $\sigma_{k+1}$. The truncated SVD has exactly this error. $\blacksquare$
:::

:::derive[The same for the sum of squares]
The argument above also shows a general rule (Weyl): $\sigma_{i+j-1}(X+Y)\le\sigma_i(X)+\sigma_j(Y)$. Use it with $X=A-B$, $Y=B$ and $j=k+1$. Since $B$ has rank $k$, $\sigma_{k+1}(B)=0$, and

$$
\sigma_{i+k}(A)\le\sigma_i(A-B)
$$

Square and add up over $i$:

$$
\begin{aligned}\lVert A-B\rVert_F^2&=\sum_i\sigma_i(A-B)^2\\&\ge\sum_{i>k}\sigma_i(A)^2\qquad\blacksquare\end{aligned}
$$
:::

### Eigenvalues of pure noise

**The idea.** Take data with no structure at all: $n$ independent features, each with variance 1. The true covariance matrix is $I$, and all its eigenvalues are 1. But compute them from $m$ examples, and they spread out. Some directions *look* important purely by chance.

How far do they spread? For large $m$ and $n$ with the ratio $\gamma=n/m$, the answer doesn't depend on luck any more. The eigenvalues fill exactly one interval:

:::formula[Marchenko–Pastur law, for noise with variance 1]
$$
\begin{aligned}\lambda_\pm&=(1\pm\sqrt\gamma)^2\\\rho(\lambda)&=\frac{\sqrt{(\lambda_+-\lambda)(\lambda-\lambda_-)}}{2\pi\gamma\lambda}\end{aligned}
$$
:::

With 100 features and 400 examples, $\gamma=0.25$, and the eigenvalues run from 0.25 to 2.25. The largest "component" seems to have nine times the variance of the smallest, and all of it is noise. **A scree plot without this comparison can fool you.**

::viz{name=d7-noise}

### When is a real signal visible?

Now add one true direction $u$, along which the variance is $1+\theta$. Is the first principal component close to $u$? There is a sharp threshold ([Baik, Ben Arous and Péché, 2005](https://arxiv.org/abs/math/0403022)):

- **$\theta\le\sqrt\gamma$:** the largest eigenvalue stays at the edge of the noise, and the first component has practically nothing to do with $u$. PCA is blind.
- **$\theta>\sqrt\gamma$:** one eigenvalue leaves the crowd. In the limit

$$
\begin{aligned}\lambda_1&=(1+\theta)\Big(1+\frac\gamma\theta\Big)\\(p_1^\top u)^2&=\frac{1-\gamma/\theta^2}{1+\gamma/\theta}\end{aligned}
$$

Two lessons. The variance is **overestimated**, by the factor $1+\gamma/\theta$. And the direction is never exactly right: with $\gamma=0.25$ and $\theta=1$, the squared cosine is $0.75/1.25=0.6$. The remedy is always the same: more examples per feature.

### Two components with nearly equal variance

:::derive[Why close eigenvalues give unstable directions]
Disturb a symmetric matrix $\Sigma$ by a small $E$, and look for the new first eigenvector $p_1+\delta$, with $\delta=\sum_{j>1}c_jp_j$. Keep only first-order terms of $(\Sigma+E)(p_1+\delta)=(\lambda_1+\epsilon)(p_1+\delta)$ and multiply by $p_j^\top$:

$$
\lambda_jc_j+p_j^\top Ep_1=\lambda_1c_j\;\Rightarrow\;c_j=\frac{p_j^\top Ep_1}{\lambda_1-\lambda_j}
$$
:::

The error of the direction is *noise divided by the gap*. If $\lambda_1\approx\lambda_2$, the two components can turn freely in their common plane, and another sample gives other directions. The *plane* is still stable. So interpret single components only if their eigenvalues are clearly separated. (The Davis–Kahan theorem is the version without "small".)

### PCA as a model of the data

**The idea.** Suppose each point is made by drawing a few hidden numbers, mapping them linearly, and adding equal noise in all directions. Find the most likely such model, and PCA falls out:

$$
\begin{aligned}&z\sim\mathcal N(0,I_k),\\& x=Wz+\mu+\varepsilon,\\&\varepsilon\sim\mathcal N(0,\sigma^2I)\end{aligned}
$$

Then $x$ is normal with the covariance $C=WW^\top+\sigma^2I$. [Tipping and Bishop (1999)](https://doi.org/10.1111/1467-9868.00196) solved the maximum-likelihood problem:

$$
\begin{aligned}W&=P_k(\Lambda_k-\sigma^2I)^{1/2}R\\\sigma^2&=\frac1{n-k}\sum_{j>k}\lambda_j\end{aligned}
$$

$P_k$ holds the first $k$ principal directions, $\Lambda_k$ their variances, and $R$ is any rotation.

:::derive[Where the solution comes from, along one axis]
Suppose the axes of $C$ are those of the sample covariance. Along axis $j$ the model has the variance $c_j$ and the data has $\lambda_j$. The log-likelihood per example contains

$$
-\tfrac12\Big(\log c_j+\frac{\lambda_j}{c_j}\Big)
$$

It is largest at $c_j=\lambda_j$. For the $k$ axes with a column in $W$ we can reach that: $w_j^2+\sigma^2=\lambda_j$, so $w_j=\sqrt{\lambda_j-\sigma^2}$. All other axes must share one variance $\sigma^2$, and the best compromise is their mean.
:::

What do we gain over plain PCA? A probability for each point (so we can spot outliers), a way to handle missing values, and a way to choose $k$ by likelihood on test data. Make the map $Wz$ non-linear, and you get the variational autoencoder of chapter 23.

```python
import numpy as np
rng = np.random.default_rng(0)
n, m, th = 500, 2000, 1.0; g = n / m
X = rng.normal(size=(m, n))
lam = np.linalg.eigvalsh(X.T @ X / m)
print(lam[[0, -1]].round(2), ((1 - g**.5)**2, (1 + g**.5)**2))          # close to 0.25 and 2.25
assert abs(lam[-1] - 2.25) < 0.08 and abs(lam[0] - 0.25) < 0.03

X[:, 0] *= np.sqrt(1 + th)                                 # one true direction, e_1
l, P = np.linalg.eigh(X.T @ X / m)
assert abs(l[-1] - (1 + th) * (1 + g / th)) < 0.15         # 2.5, and not the true 2
assert abs(P[0, -1]**2 - (1 - g / th**2) / (1 + g / th)) < 0.08         # 0.6, and not 1

A = rng.normal(size=(8, 6)); U, s, Vt = np.linalg.svd(A); k = 2
best = np.linalg.norm(A - (U[:, :k] * s[:k]) @ Vt[:k])
for _ in range(500):                                       # nothing of rank 2 is closer
    B = rng.normal(size=(8, k)) @ rng.normal(size=(k, 6))
    B *= np.sum(A * B) / np.sum(B * B)
    assert np.linalg.norm(A - B) >= best and np.linalg.norm(A - B, 2) >= s[k] - 1e-9
```

:::answer[Prove it yourself: why do the noise eigenvalues include exact zeros when n > m?]
$\frac1mX^\top X$ is $n\times n$, but its rank is at most $m$. So at least $n-m$ eigenvalues are exactly 0. There are directions in which the data doesn't vary at all, and the sample claims with total certainty something it has never measured. That is why the inverse of a sample covariance is useless when $n\ge m$, and why one adds $\alpha I$ to it (chapter 9).
:::

## Common mistakes

:::trap[Easy to get wrong]
- **Forgetting to centre.** Then $\frac1mX^\top X$ isn't the covariance matrix, and the first component may just point at the mean.
- **Mixing units.** A column in millimetres has a million times the variance of the same column in metres. Scale the columns if their units differ.
- **Thinking that PCA picks columns.** Each component is a mixture of *all* the old columns.
- **Fitting PCA on training and test data together.** Compute the mean and the directions on the training data only.
- **Worrying about signs.** If $p$ is an eigenvector, so is $-p$. Two programs may give opposite signs.
:::

## How it compares

| | EVD | SVD | PCA |
|---|---|---|---|
| Works on | square matrices with enough eigenvectors | any matrix | centred data |
| Gives | $U\Lambda U^{-1}$ | $U\Sigma V^\top$ | directions and variances |
| Bases | one | two | one, orthonormal |
| Values | may be negative or complex | never negative | variances, never negative |

PCA is **linear** and looks only at variance, not at labels. The next chapter drops the first limit: an autoencoder can learn curved shapes.

## Practice

::::practice[Try these before opening the answers]
1. Find the eigenvalues of $\begin{bmatrix}2&0\\0&-3\end{bmatrix}$. Which one is dominant?

:::answer
They are 2 and −3. The dominant one is −3, because its absolute value is largest. Repeated multiplication makes the vector grow and flip its sign each time.
:::

2. With $p=0.9$ and $q=0.7$, how do the restaurants share their guests in the long run?

:::answer
In the steady state the flows are equal: $0.1c=0.3m$. So $c=3m$: three quarters go to the Chinese restaurant, one quarter to the Mexican one.
:::

3. A covariance matrix has the eigenvalues 5, 3, 1.5 and 0.5. How many components do you need to keep 90% of the variance? How large is the error then?

:::answer
The total is 10. Two components keep 80%, three keep 95%. So you need three, and the average squared error is 0.5.
:::

4. A $1000\times600$ picture is stored with rank 50. How much space does that save?

:::answer
$50\times(1000+600+1)=80{,}050$ numbers instead of 600,000, which is about 13%.
:::
::::

## In short

:::summary
- An eigenvector keeps its direction: $Ax=\lambda x$.
- Under repeated multiplication the dominant eigenvector wins, and the length behaves like $|\lambda_1|^t$.
- A symmetric matrix has orthonormal eigenvectors: $A=U\Lambda U^\top$.
- PCA takes the eigenvectors of the covariance matrix. They give zero covariance, least error and most variance, all at once.
- The SVD works for any matrix. Cut short after $k$ terms, it gives the best approximation of rank $k$.
:::
