### Chapter 1
- **AlphaGo dates.** The notes and Lecture 1 place AlphaGo Zero in 2015. The AlphaGo paper is from January 2016 and AlphaGo Zero from October 2017.
- **OpenAI Gym.** Listed under 2017 in the notes. The paper is from June 2016.
- **Gradient descent.** The notes say "a century back". Cauchy's work is from 1847, as in the lecture.
- **Names.** The notes misspell some: it should be Hubel, Minsky, Rosenblatt and Jordan.
- **Number of neurons.** The usual 100 billion is kept as the notes' figure, next to a 2009 count of about 86 billion.

### Chapter 2
- **Week 1 notes, McCulloch–Pitts neuron.** The output is 0 if g(x) < θ, not if g(x) < 0.
- **Week 1 notes, number of neurons.** "10111011" should be 10¹¹.
- **Lecture 2, slide 30.** w₁ = w₂ = −1 makes 3 errors on OR, as the table says, not 1.
- **Lecture 2, slide 31.** "−w₀ + w₁x₁ + w₂x₂" should have +w₀.
- **Lecture 2, slides 38–39.** The cosine of the new angle is not proportional to cos α + xᵀx, because the length of w changes too. The conclusion is right.

### Chapter 3
- **Week 2 notes, model.** One formula has 1/(1 + e^(wᵀx)). The exponent needs a minus sign.
- **Week 2 notes, Taylor series.** Every term uses the first derivative. The k-th term needs the k-th derivative.
- **Week 2 notes, "fires only if".** That describes a perceptron. A sigmoid neuron always gives an output between 0 and 1.
- **Lecture 3, universal approximation.** Stated for any function on ℝⁿ. It holds for continuous functions on a closed, bounded region.
- **Lecture 3, slide 20.** The ½ needs brackets around the whole sum. The value 0.073 is right.

### Chapter 4
- **Lecture 4, output weights.** The slides give W_L as n × k. For a_L = W_L h_{L−1} + b_L it has to be k × n. The week 3 notes have it right.
- **Lecture 4, backpropagation pseudocode.** The loop asks for the slope g′(a₀) at its last turn, but the input layer has no pre-activation. The weight gradients are not affected.
- **Week 3 notes, softmax.** A stray "l" appears in the denominator, which should be the sum of e^a over all the classes. The left side is also labelled i where the right side uses j.
- **Week 3 notes, true class.** The label is written as L, which already means the number of layers. This site uses ℓ for the true class.

### Chapter 5
- **Week 4 notes, momentum code.** It computes `uw, ub` but subtracts `vw, vb`. The same slip is in the slides.
- **Week 4 notes, momentum formula.** The formula and the code put η in different places. They agree only if η is constant.
- **Week 4 notes, Nesterov.** The look-ahead point is missing a factor η: it should be w − ηβu. Both formulas also write Δ where the gradient ∇ is meant.
- **Week 4 notes, stochastic code.** The gradients are not reset for each point, so they pile up within an epoch.
- **Week 4 notes, mini-batch code.** `dw,db,num_points_seen = 0` is an error in Python, the batch-size variable has two spellings, and a batch of 25 with two points never updates. "Minimatch" should be "mini-batch".
- **Notes and Lecture 5, exponential decay.** η₀^(−kt) should be η₀e^(−kt).
- **Lecture 5, slide 45.** The second term of the general sum should contain the second gradient, not the first again.
- **Lecture 5, slide 59.** Batch gradient descent only guarantees a lower loss if the learning rate is small enough.

### Chapter 6
- **Lecture 5 slides, bias correction.** For the second step, 0.0052 and 13.8 should be 0.0050 and 14.1.
- **Lecture 5 slides, NAdam code.** The function is called `do_adamax_sgd`, but it computes NAdam.
- **Lecture 5 slides, "warm-start".** The schedule that raises the learning rate at the beginning is usually called warm-up.

### Chapter 7
- **Lecture 6, page 8.** "Let $\lambda_1,\dots$ be the eigenvectors" should say *eigenvalues*.
- **Lecture 6, page 9.** The sequence gets as close to the dominant eigenvector as we like. In general it doesn't become exactly equal to it after finitely many steps.
- **Lecture 6, page 10.** The steady state needs $\lambda=1$, not only $|\lambda|=1$. With $\lambda=-1$ the vector flips its sign every time.
- **Lecture 6, page 27.** The critical points of $x^\top Ax$ are the eigen*vectors*. The eigenvalues are the values there.
- **Lecture 6, page 42.** The covariance matrix is $\frac1mX^\top X$. The factor $\frac1m$ is missing.
- **Lecture 6, pages 45–46.** In the sums over $j$, the terms should be $\alpha_{ij}p_j$, and the excluded index is $L\ne j$, not $L\ne k$.

### Chapter 8
- **Lecture 7, page 20.** The proof uses $(XX^\top)^{-1}$, which doesn't exist when there are more examples than features. The result is right: $H=XV_k$ follows directly from the SVD.
- **Lecture 7, page 21.** A linear autoencoder finds the same subspace as PCA. Its weights equal the principal components only for one of many equally good solutions.
- **Lecture 7, page 25.** The gradient of $\lambda\lVert\theta\rVert^2$ is $2\lambda W$, not $\lambda W$. The factor can be absorbed into $\lambda$.
- **Lecture 7, pages 44–45.** The gradient of the average activity is an average over all examples. The final matrix formula shows only one of them.

### Chapter 9
- **Lecture 8, page 16.** The prediction is $\hat y_i=\hat f(x_i)$. The hat on $y_i$ is missing.
- **Lecture 8, page 40.** "All of its elements are shrinking" holds for the coordinates along the eigenvectors of the Hessian. A single weight can grow. The chapter gives an example.
- **Lecture 8, pages 54–55.** The cross-entropy to be minimised is $-\sum_ip_i\log q_i$. The minus sign is missing.
- **Lecture 8, page 63 and the appendix.** The learning rate is called $\eta$ in some places and $\varepsilon$ in others. They are the same.
- **Lecture 8, page 63.** No single $\alpha$ makes early stopping and L2 exactly equal, unless all eigenvalues are the same.

### Chapter 10
- **Lecture 9, page 44, and Week 7 slides, page 56.** ELU is $a(e^x-1)$ for $x\le0$. The notes write $ae^x-1$, which jumps at 0 unless $a=1$.
- **Week 7 slides, page 68.** SELU has two constants. The second one, 1.6733, is $\alpha$, not $\lambda$.
- **Lecture 9, page 49.** "$a_{12}=a_{12}$" should be $a_{11}=a_{12}$.
- **Lecture 9, page 53.** With large starting weights, the slopes of saturated units are close to 0, but the gradients that reach the early layers needn't be. With tanh they can grow, because the large weights multiply them. The chapter shows this.
- **Lecture 9, page 66.** To recover the input of batch norm, use the mean and standard deviation of $s_{ik}$, not of $x_k$.
- **Lecture 9, page 63.** Reducing the shift of the layer inputs is the original explanation for batch norm. Later work disputes it.

### Chapter 11
- **Lecture 10, page 9.** The co-occurrence table fits a window of 4 words on each side, not 2.
- **Lecture 10, page 13.** The PMI values use $N=19$, but the text has 23 words. PMI(*human*, *machine*) is $\ln23=3.135$, not 2.944.
- **Lecture 10, page 21.** The diagonal entry of $XX^\top$ for *system* can't be 0. It is the squared length of that row. And from the table's own numbers, the cosine of *human* and *user* is 0.23, not 0.21.
- **Lecture 10, page 22.** $\hat X\hat X^\top$ must be symmetric. The entry (*for*, *system*) should be 18.03, not 0.96.
- **Lecture 10, pages 29–31.** With $W_{\text{word}}$ of size $k\times|V|$, the scores are $W_{\text{word}}^\top h$.
- **Lecture 10, page 49.** The sampling probability has to be divided by $\sum_r\text{count}(r)^{3/4}$, not by $N$. Otherwise it doesn't add up to 1.
- **Lecture 10, page 52.** The margin loss should be *minimised*, and is $\max(0,m-s+s_c)$.
- **Lecture 10, page 56.** A binary tree with $|V|$ leaves has $|V|-1$ inner nodes.
- **Lecture 10, page 70.** "Boroni" should be Baroni.

### Chapter 12
- **Lecture 11, pages 7–8.** The last three values of the running average should be 2.27, 2.41 and 2.57, not 2.16, 2.28 and 2.42.
- **Lecture 11, page 11.** For a centred $3\times3$ kernel, the sum starts at $-\lfloor m/2\rfloor=-1$. The slide's $\lfloor-m/2\rfloor$ is $-2$.
- **Lecture 11, pages 43 and 46.** The pooling layers of LeNet-5 have stride 2, not 1. The parameter counts leave out the biases of the convolutions (156 and 2,416 with them), but include those of the dense layers.
- **Lecture 11, page 53.** The sizes shown give 28.8 million weights, not 27.55 million. The real AlexNet uses padding and has about 60 million.
- **Lecture 11, page 56.** ZFNet's first layer has stride 2, on a $224\times224$ picture. The difference of 1.45 million parameters doesn't follow from the sizes shown.
- **Lecture 11, page 58.** VGG's last dense layer has $4096\times1000$ weights, not $4096\times1024$. The dense layers have 123.6 million weights together (not 122), the others 14.7 million (not 16).
- **Lecture 11, page 64.** GoogLeNet's input is $224\times224$, not $229\times229$.
- **Lecture 11, page 68.** The deeper plain network has a higher error on the *training* set too. This is the important point.
- **Lecture 11, page 72.** ResNet used a weight decay of $10^{-4}$, not $10^{-5}$.

### Chapter 13
- **Lecture 12, page 21.** After one $3\times3$ layer, a pixel influences $3\times3$ outputs, not $5\times5$. After two layers it is $5\times5$, after three $7\times7$.
- **Lecture 12, page 23.** RoI pooling divides a region into $k=H\times W$ parts. The parts don't have the "dimension $H\times W$".
- **Lecture 12, page 47.** The YOLO paper reports an mAP of 63.4 at 45 pictures per second, not 69.0.

### Chapter 14
- **Lecture 13, pages 24 and 26.** To *maximise* a score or an activation, the pixels move with the gradient: $i_k+\eta\,\partial S_c/\partial i_k$. The slides have a minus sign.
- **Lecture 13, page 31.** The penalty for unnatural pictures belongs to the picture $x$, so it is $\lambda\lVert x\rVert_6^6$, not $\lambda\lVert\phi(x)\rVert_6^6$. The update needs the derivative $\partial\mathscr L/\partial i_k$, and its last line has it in the wrong place.
- **Lecture 13, page 64.** For $V^\top V$ to have the size $64\times64$, $V$ needs one column per feature map: $V\in\mathbb R^{(256\cdot256)\times64}$.
- **Lecture 13, page 65.** $G$ belongs to the new picture and $A$ to the style picture. The slide swaps the two in one place.

### Chapter 15
- **Lecture 14, page 24.** For $s=\sigma(Ux+\dots)$ with $x\in\mathbb R^n$, $U$ must be $d\times n$ (not $n\times d$), and $V$ must be $k\times d$ (not $d\times k$).
- **Lecture 14, pages 27–30.** The predicted probabilities 0.2, 0.7, 0.1, 0.1 add up to 1.1.
- **Lecture 14, pages 28–30.** For the word "deep", the fourth input is *p* and the fourth target is *stop*, as on page 27. These pages show *e* and *p*.
- **Lecture 14, page 33.** $s_4=\sigma(Ws_3+b)$ leaves out the input $Ux_4$.
- **Lecture 14, page 38.** With the numbering used before, $a_j=Ws_{j-1}+b$, not $Ws_j+b$.
- **Lecture 14, page 44.** The condition for a non-zero derivative is just $p=q$. The index $i$ is only the summation index.

### Chapter 16
- **Lecture 15, pages 19–26.** $\sigma$ is used for the gates, for the candidate and for the output. For the gates it must be the logistic function. The other two are normally tanh, which also fits the negative numbers in the figures.
- **Lecture 15, pages 24, 26 and 28.** With the values shown, the first entry of the new state is $0.9\cdot(-1.4)+0.8\cdot0.4=-0.94$. Page 23 has $-0.9$, these pages $-1.5$.
- **Lecture 16, page 8.** The GRU is written with $i_t$ and $1-i_t$ swapped, compared with Lecture 15. Both conventions exist.

### Chapter 17
- **Lecture 16, page 43.** The scores must use $s_{t-1}$, as on page 38. $s_t$ is only known after the context vector. The list of parameters leaves out $W_{\text{attn}}$.
- **Lecture 16, pages 18–29.** The loss is a sum over the time steps $t$, not over $i$.
- **Lecture 16, page 25.** The bias $b$ appears twice in the list of parameters.
- **Lecture 16, pages 46 and 55.** The first authors of the two papers are Bahdanau (translation) and Xu (captions). Cho is a co-author of both.

### Chapter 18
- **Week 11 slides, part 2, page 58.** $3\times512\times64$ is 98,304, not 32,768. "20148" should be 2048.
- **Pages 49 and 58.** With the sizes of the original paper, an encoder layer has about 3.15 million parameters (not 2.5) and a decoder layer about 4.20 million (not 2.65).
- **Page 49.** The output of the encoder stack is said to come from the "decoder".
- **Page 56.** The formula for cross-attention leaves out $\sqrt{d_k}$.
- **Page 61.** Self-attention is permutation-*equivariant*, not permutation-invariant: if the words are swapped, the outputs are swapped too.
- **Page 63.** Sine and cosine of a pair share the frequency $10000^{-2i/d}$. The slide has $2i+1$ in the cosine. The index $i$ runs from 0 to 255.

### Chapter 19
- **Lecture 17, page 21.** The denominator of $P(Y\mid X_1,\dots,X_n)$ must be a sum over $Y$, not over $X_1,\dots,X_n$. And $P(Y,X_1)=P(Y)P(X_1)$ is independence, not conditional independence.
- **Lecture 17, page 50.** $0.513$ is $P(l^1\mid i^0,d^0)$, for the easy course. The page prints $d^1$, for which the value is $0.202$. The sum shown is $P(l^1,i^0,d^0)$ and still has to be divided by $P(i^0,d^0)$.
- **Lecture 17, page 52.** The last line prints $P(l^1\mid l^0,g^3)$. The value $0.079$ belongs to $P(i^1\mid l^0,g^3)$.
- **Lecture 17, page 57.** In naive Bayes with a binary class, each binary feature adds 2 parameters, not 3.

### Chapter 20
- **Lecture 18, page 25.** The left side of $\phi_1(X,Z)\,\phi_2(Y,Z)$ must be $P(X,Y,Z)$, not $P(X)$.
- **Lecture 18, pages 16–18.** In all four tables, the rows are labelled $a,b$. For $\phi_2$, $\phi_3$ and $\phi_4$ they mean $b,c$, then $c,d$, then $d,a$.

### Chapter 21
- **Lecture 19, page 42.** In the partition function, the sum over $h_2$ must start at 0. The summand has to be the product of the factors, not $P(V,H)$, or the result would be 1.
- **Lecture 19, page 48.** The bias term in $\beta$ must be $b_jv_j$, not $b_iv_i$.
- **Lecture 19, pages 43–50.** The first index of $w_{ij}$ stands for the visible unit at first and for the hidden unit later. This site always puts the visible unit first.
- **Lecture 19, page 65.** For a city of 10 million people, $P(X)=1/10\,\text{M}$, not $1/10\,\text{K}$.

### Chapter 22
- **Lecture 20, pages 9–11.** The columns of the table should be $X_{i-1}$ and $X_i$, not $X_{i-1}$ and $X_{i-2}$.
- **Lecture 20, page 33.** For a visible unit, $z=\sigma(\sum_iw_{ij}h_i+b_j)$, with the hidden units and the visible bias. The page has $v$ and $c$.
- **Lecture 20, page 35.** Detailed balance is $\pi(x)p_{xy}=\pi(y)p_{yx}$. The right side has $\pi(x)$. Page 36 is correct.
- **Lecture 20, page 53.** The sums run over $i$, but the samples are labelled $v^{(k)}$.
- **Lecture 20, page 60.** The update of $W$ lacks the transpose: $\sigma(W\tilde v+c)\,\tilde v^\top$. Starting with $W=0$ makes all hidden units alike. Small random weights are better.

### Chapter 23
- **Lecture 21, page 16.** $P(x_i)=\int P(z)P(x_i\mid z)\,dz$ isn't equal to $-\mathbb E_Q[\log P(x_i\mid z)]$. The second is the reconstruction loss. The connection is the lower bound on page 27.
- **Lecture 21, page 23.** $P(X)$ stands on the right side of the formula, not on the left.
- **Lecture 21, page 27.** Maximising the lower bound is the same as maximising $\log P(X)$ only if $Q$ equals the true posterior.
- **Lecture 21, pages 31 and 34.** The factor $\tfrac12$ in front of $\|X_i-f_\phi(z)\|^2$ is missing.
- **Lecture 21, page 34.** The model should be $f_\phi(\mu(X)+\Sigma(X)^{1/2}\epsilon)$, not with $\Sigma(X)\,\epsilon$.
- **Lecture 21, page 35.** $\epsilon$ is drawn from $\mathcal N(0,I)$, as in the figure. The text says $\mathcal N(\mu(X),\Sigma(X))$.

### Chapter 24
- **Lecture 22, page 3.** In a VAE, $P(x\mid z)=\mathcal N(f_\phi(z),I)$, not $\mathcal N(0,I)$.
- **Lecture 22, page 7.** $W_{\cdot,<k}$ contains the first $k-1$ columns, not the first $k$.
- **Lecture 22, page 8.** $V_k$ must be $1\times d$ so that $V_kh_k$ is a number, and $c_k$ is a single number, not a vector. The count $nd+n$ on the page is right.
- **Lecture 22, pages 4 and 9.** The product runs over $i$, but the condition says $x_{<k}$.

### Chapter 25
- **Lecture 23, page 13.** The slope of $\log(1-D)$ with respect to $D$ is $-1$ near $D=0$, not almost 0. It vanishes with respect to the logit, which is what counts for backpropagation.
- **Lecture 23, page 16.** The first author of DCGAN is Radford, not "Redford".
- **Lecture 23, page 24.** The third line needs a minus in front of both integrals. As printed, they cancel. The result $-\log4$ is right.
- **Lecture 23, page 31.** The sum of the two KL divergences is $2\,\text{JSD}$, not $\text{JSD}$.
