---
n: 1
title: A short history of deep learning
blurb: Two winters, several revivals, and the handful of ideas that lasted.
part: Foundations
source: Week 1 history notes and Lecture 1
---
## The problem

Deep learning can look as if it appeared from nowhere in 2012. It didn't. Gradient descent is from 1847, the artificial neuron from 1943, and the convolutional network from the 1980s. Knowing the order helps with everything that follows, because **each idea in this course was invented to fix a problem with the one before it**.

This chapter is a map. You don't need to memorise dates. Look for three things: what each idea fixed, what it left broken, and what else had to exist before it could work.

## The intuition

:::idea
Progress came whenever three things met: a **trainable model**, enough **data**, and enough **computing power**. For most of the century at least one of them was missing.
:::

:::intuition[A fire needs three things]
A fire needs fuel, oxygen and heat. Take one away and it goes out, however much you have of the others. Neural networks had good ideas (fuel) for decades, but not the data (oxygen) or the hardware (heat). In 2012 all three were in place at once, and it caught.

**Where the analogy breaks down**
- Fire doesn't improve with practice. Ideas did: activation functions, initialisation and normalisation were all developed along the way.
- It suggests that the timing was only luck. In fact, a small group kept working on the problem through the unpopular years, and some collected the data themselves.
:::

::viz{name=1-timeline}

## From brain cells to artificial neurons

In the 1870s the anatomist Joseph von Gerlach described the nervous system as one continuous web. This was the **reticular theory**. Around the same time, Camillo Golgi found a chemical stain that made nerve tissue visible in far greater detail, and he agreed with von Gerlach.

Santiago Ramón y Cajal used Golgi's stain and came to the opposite conclusion: the brain is made of separate cells. This is the **neuron doctrine**. Heinrich von Waldeyer-Hartz supported it and coined the word *neuron* around 1891. Golgi and Cajal [shared the Nobel Prize in 1906](https://www.nobelprize.org/prizes/medicine/1906/summary/) while still disagreeing. Electron microscopes settled the matter in the 1950s: neurons are separate cells, joined at small gaps called **synapses**.

That picture, many simple units with adjustable connections, is what artificial networks borrow. They don't borrow much more. They are inspired by the brain, not models of it.

## Spring and winter

**1943.** Warren McCulloch and Walter Pitts [described a neuron as a logic gate](https://doi.org/10.1007/BF02478259). It adds up its inputs and fires if the sum reaches a threshold. It doesn't learn.

**1958.** Frank Rosenblatt's [perceptron](https://doi.org/10.1037/h0042519) added weights and a rule for learning them. Newspapers promised machines that would walk, talk and be conscious.

**1965–68.** Alexey Ivakhnenko and colleagues trained some of the first networks with several layers.

**1969.** Marvin Minsky and Seymour Papert published *Perceptrons*, a careful analysis of what a **single layer** can't do. The famous example is XOR (chapter 2). Many layers could solve it, but nobody had a good way of training them. Interest and money moved elsewhere. This is the **AI winter** of connectionism.

**1986.** Backpropagation ended it. The method had been found several times in the 1960s and 1970s, and Paul Werbos applied it to neural networks. Then [Rumelhart, Hinton and Williams](https://doi.org/10.1038/323533a0) showed clearly that it makes hidden layers learn useful features (chapter 4). It relies on **gradient descent**, which Augustin-Louis Cauchy had described in 1847 while working on the orbits of heavenly bodies.

**1989.** The **universal approximation theorem** showed that [one hidden layer is enough](https://doi.org/10.1007/BF02551274) to approximate any continuous function on a closed, bounded region as closely as you like (chapter 3). It says that such a network exists. It doesn't say how big it is, or how to find it.

## The deep revival

Deep networks were still hard to train. **Unsupervised pre-training** was the first widely noticed way through. The idea goes back to Jürgen Schmidhuber's work of 1991–93. In 2006, [Hinton and Salakhutdinov](https://doi.org/10.1126/science.1127647) used it to train deep autoencoders one layer at a time (chapters 8 and 10).

Then the results arrived:

| Year | Result |
|---|---|
| 2009 | Alex Graves and colleagues win an Arabic handwriting competition with recurrent networks |
| 2010 | Dan Cireșan and colleagues [set a record on MNIST](https://doi.org/10.1162/NECO_a_00052) with plain backpropagation on GPUs |
| 2011 | The same group wins a traffic-sign competition, later [halving the human error rate](https://arxiv.org/abs/1202.2745) on it |
| 2012 | George Dahl and colleagues [cut speech recognition errors by 16% and 23%](https://doi.org/10.1109/TASL.2011.2134090) relative to the previous systems |
| 2012 | AlexNet wins the ImageNet challenge by a wide margin |

By 2015, [ResNet](https://arxiv.org/abs/1512.03385) had 152 layers and an ImageNet error of 3.57% (chapter 12). Better optimisers (chapters 5 and 6) and better activation functions such as ReLU (chapter 10) made this kind of depth practical. The optimisers alone fill a timeline: Nesterov's method (1983), AdaGrad (2011), RMSProp (2012), Adam (2015), NAdam (2016), and later [AdamW](https://arxiv.org/abs/1711.05101), [RAdam](https://arxiv.org/abs/1908.03265), [AdaBelief](https://arxiv.org/abs/2010.07468) and [MADGRAD](https://arxiv.org/abs/2101.11075).

## From cats to convolutional networks

In 1959, David Hubel and Torsten Wiesel [recorded from single cells in a cat's visual cortex](https://doi.org/10.1113/jphysiol.1959.sp006308). Each cell responded only to one small area of the view, its **receptive field**, and often only to an edge at a particular angle.

Kunihiko Fukushima built that into the [Neocognitron](https://doi.org/10.1007/BF00344251) in 1980: different units look at different patches. In 1989, Yann LeCun and colleagues [trained such a network with backpropagation](https://doi.org/10.1162/neco.1989.1.4.541) on handwritten postal codes. [LeNet-5](https://doi.org/10.1109/5.726791) followed in 1998, along with the MNIST dataset. So an experiment on cats led to the networks that now find cats in videos.

## Sequences: learning to remember

Speech, text and music are sequences, where each element depends on the others.

- **Hopfield network (1982).** [Stores patterns](https://doi.org/10.1073/pnas.79.8.2554) and recalls a whole one from a partial or noisy version.
- **Jordan network (1986).** Feeds its **output** back in at the next step.
- **Elman network (1990).** Feeds its **[hidden state](https://doi.org/10.1207/s15516709cog1402_1)** back in. This is the recurrent network of chapter 15.
- **The difficulty (1991–94).** Sepp Hochreiter, and then [Yoshua Bengio and colleagues](https://doi.org/10.1109/72.279181), showed that gradients vanish or explode over long sequences.
- **[LSTM](https://doi.org/10.1162/neco.1997.9.8.1735) (1997).** Adds a protected memory controlled by gates (chapter 16).
- **Sequence to sequence (2014).** [One network reads and another writes](https://arxiv.org/abs/1409.3215). **[Attention](https://arxiv.org/abs/1409.0473)** lets the writer look back at the input (chapter 17).
- **[Transformer](https://arxiv.org/abs/1706.03762) (2017).** Keeps the attention and drops the recurrence (chapter 18).

Machine translation shows the whole arc. Hand-written rules came first (from 1954), and lost their funding after the critical ALPAC report of 1966. Statistical models took over in the 1990s, then neural ones from 2014, then transformers.

[BERT](https://arxiv.org/abs/1810.04805) (2018) learns general language skills from unlabelled text and is then fine-tuned for a task. [GPT-3](https://arxiv.org/abs/2005.14165) (2020) has 175 billion parameters and can pick up a task from a few examples in its prompt. Models with over a trillion parameters followed. The same architecture then moved [from language to images](https://arxiv.org/abs/2010.11929), in the vision transformer.

But a model that has learnt to predict the next word doesn't automatically do what its user wants. It may write things that are false or offensive, and more parameters alone don't cure that. This is called the **alignment problem**. [InstructGPT](https://arxiv.org/abs/2203.02155) (2022) was trained further with human feedback. People preferred the answers of its version with only 1.3 billion parameters to those of GPT-3 with 175 billion. ChatGPT followed in the same year.

## Games

Games give clear rules and an unlimited supply of practice.

| System | What it did |
|---|---|
| [DQN](https://doi.org/10.1038/nature14236) (2015) | Human-level play on many Atari games, from the pixels |
| [AlphaGo](https://doi.org/10.1038/nature16961) (2016) | Beat professional Go players. Go has far too many positions for brute-force search. |
| [DeepStack](https://doi.org/10.1126/science.aam6960) (2016 match) | Beat 11 professional poker players, all but one by a statistically significant margin |
| [AlphaGo Zero](https://doi.org/10.1038/nature24270) (2017) | Learned Go from self-play alone, and beat the earlier versions |
| [OpenAI Five](https://arxiv.org/abs/1912.06680) (2019) | Beat the Dota 2 world champions |
| [Hide and seek](https://arxiv.org/abs/1909.07528) (2019) | Agents invented tools and counter-strategies by competing |
| [AlphaStar](https://doi.org/10.1038/s41586-019-1724-z) (2019) | Reached Grandmaster level in StarCraft II |
| [MuZero](https://doi.org/10.1038/s41586-020-03051-4) (2020) | Mastered Go, chess, shogi and Atari without being told the rules |
| [Player of Games](https://arxiv.org/abs/2112.03178) (2021) | One method for games with hidden and with open information |

[OpenAI Gym](https://arxiv.org/abs/1606.01540) and Gym Retro gave researchers a shared set of games to test on.

## From recognising to generating

A **discriminative** model answers a question about data: is this a cat? A **generative** model learns the distribution of the data, so it can produce new examples. Four families matter:

- **[Variational autoencoders](https://arxiv.org/abs/1312.6114)** (2013): chapter 23.
- **[Generative adversarial networks](https://arxiv.org/abs/1406.2661)** (2014): chapter 25. They make sharp images, but training is unstable and the results can lack variety.
- **Flow-based models**: a chain of reversible transformations.
- **[Diffusion models](https://arxiv.org/abs/2006.11239)** (2020): learn to remove noise a little at a time. The idea comes from non-equilibrium thermodynamics.

[DALL·E](https://arxiv.org/abs/2102.12092) (2021), with 12 billion parameters, produced images from text. [DALL·E 2](https://arxiv.org/abs/2204.06125) followed in 2022 with far more realistic ones.

## The call for sanity

**A paradox.** By classical reasoning, deep learning shouldn't work as well as it does. The models have enough capacity to memorise their training data, their gradients can vanish or explode, they may settle in sharp minima, and tiny changes to an input can fool them. Chapter 9 looks at the first of these.

**Interpretability.** Clever Hans was a horse that seemed to do arithmetic. It was really reading the faces of the people watching. A network can also be right for the wrong reason, so people build tools to look inside (chapter 14).

**Fairness.** Models learn the biases in their data. In 2016 ProPublica reported racial bias in software that predicts reoffending. In 2018 a study at the MIT Media Lab found that commercial face analysis worked best on lighter-skinned men. In 2020 IBM, Amazon and Microsoft stopped or paused selling face recognition to the police. Regulators, including the EU, began to write rules.

**Energy.** Large models use a lot of electricity, and the people who benefit are often not those who bear the cost. Responses include smaller models and new hardware, such as **analogue chips** that do the arithmetic inside the memory. The authors of [Green AI](https://arxiv.org/abs/1907.10597) ask researchers to report the cost of a result along with its accuracy.

## Helping other sciences

- **Protein folding.** The shape of a protein largely decides what it does. [AlphaFold](https://doi.org/10.1038/s41586-021-03819-2) predicts the shape from the sequence of building blocks, often about as precisely as an experiment.
- **Astronomy.** Generative models have been used to [test ideas about how galaxies evolve](https://arxiv.org/abs/1812.01114), as a third way next to fitting observations and running simulations.
- **Physics.** One system watched videos of moving objects and worked out [how many variables are needed to describe them](https://doi.org/10.1038/s43588-022-00281-6), without knowing any physics.

## Making networks smaller

A phone or a drone has little memory and power, and it needs its answer at once. So a large network has to shrink. There are three common ways:

- **Pruning:** remove weights that hardly matter. The idea goes back to 1989 (*optimal brain damage*). The [lottery ticket hypothesis](https://arxiv.org/abs/1803.03635) says that a large network contains a small one that could have been trained alone, from the same starting weights, and would do as well.
- **Factorising:** replace a weight matrix by a product of smaller ones, for example with the SVD (chapter 7).
- **Distillation:** train a small network to [imitate the outputs of a large one](https://arxiv.org/abs/1503.02531).

:::slow[where does an error come from?]
Each wave in this history fixed a different part of the same sum. It is worth learning the parts now, because every later chapter works on one of them.

1. **Some error can't be avoided.** Two identical blurry photos may have different labels. Call this the *noise*.
2. **The model may be too simple.** Even with the best weights it can't draw the right boundary. This is the *approximation error*. A single perceptron on XOR has a large one.
3. **There may be too little data.** The best weights for the training set aren't the best for the world. This is the *estimation error*.
4. **Training may stop in a poor place.** The weights we find aren't the best for the training set. This is the *optimisation error*.

Together:

$$
\begin{aligned}\text{error}={}&\text{noise}+\text{approximation}\\&+\text{estimation}+\text{optimisation}\end{aligned}
$$

Now read the history again. Hidden layers reduced the second part. ImageNet reduced the third. ReLU, better starting weights and Adam reduced the fourth. When a network disappoints you, first ask *which* part is large. More data doesn't help a model that is too simple.
:::

## A worked example: how big is big?

:::example[Comparing two networks]
AlexNet (2012) had about 60 million parameters. GPT-3 (2020) had 175 billion.

- Ratio: $\dfrac{175\times10^9}{60\times10^6}\approx2917$.
- That took about 8 years. If growth were steady, the size doubled every $\dfrac{8\times12}{\log_2 2917}=\dfrac{96}{11.5}\approx8.3$ months.
- Storing GPT-3 with 2 bytes per parameter takes $350$ GB. AlexNet needs $0.12$ GB.

These are two hand-picked models with different jobs, so treat the doubling time as a rough picture and not as a law.
:::

## Going deeper

:::beyond[graduate level]
This part goes further than the notes and the lectures. It uses more maths, and you can skip it on a first reading. Each result is proved here, or its source is linked. The code at the end checks the main results with numbers.
:::

Three ideas from this history deserve a proper look, because they return all through the course: memory as falling energy, the value of depth, and the value of scale.

### A network that remembers by rolling downhill

**The idea.** A Hopfield network stores patterns as valleys in a landscape. Give it a damaged pattern, and it rolls into the nearest valley. The proof that it always comes to rest is short, and it is the ancestor of the energy functions in chapters 20 to 22.

There are $N$ units with values $s_i\in\{-1,+1\}$. To store the patterns $\xi^1,\dots,\xi^P$, set

$$
w_{ij}=\frac1N\sum_{\mu=1}^P\xi_i^\mu\xi_j^\mu,\qquad w_{ii}=0
$$

Two units that agree in most patterns get a positive weight. Pick one unit at a time and set $s_i\leftarrow\text{sign}(h_i)$ with $h_i=\sum_jw_{ij}s_j$.

:::formula[Energy of a Hopfield network]
$$
E(s)=-\frac12\sum_{i,j}w_{ij}s_is_j
$$
:::

:::derive[The energy never rises]
Change only $s_i$ to $s_i'$. The terms of $E$ that contain $s_i$ are $-s_ih_i$. (The $\frac12$ disappears, because each pair occurs twice and $w_{ij}=w_{ji}$.) So

$$
\Delta E=-(s_i'-s_i)\,h_i
$$

If the unit doesn't flip, $\Delta E=0$. If it flips, then $s_i'$ has the sign of $h_i$ and $s_i=-s_i'$, so

$$
\Delta E=-2s_i'h_i=-2\lvert h_i\rvert\le0
$$

There are only $2^N$ states, and each flip with $h_i\ne0$ lowers the energy. So the flipping must stop. (Two conditions matter. The weights must be **symmetric**, and the units must change **one at a time**. If all change together, the network can jump back and forth between two states for ever.)
:::

::viz{name=d1-hopfield}

**How many patterns fit?** Put the network in the stored pattern $\xi^1$ and look at one unit:

$$
\xi_i^1h_i\approx\underbrace{1}_{\text{signal}}+\underbrace{\frac1N\sum_{\mu>1}\sum_j\xi_i^1\xi_i^\mu\xi_j^\mu\xi_j^1}_{\text{crosstalk}}
$$

For random patterns the crosstalk is a sum of about $NP$ random signs, divided by $N$. Its variance is about $P/N$. The unit is wrong if the crosstalk is below $-1$, which has probability $\Phi\big(-\sqrt{N/P}\big)$. For $P=0.138N$ that is only 0.4% of the units. But each wrong unit adds noise for the others, and beyond a load of about $0.138N$ the errors grow like an avalanche and memory breaks down ([Amit and colleagues, 1985](https://doi.org/10.1103/PhysRevLett.55.1530)).

**The link to today.** Use continuous states and a sharper energy, and the capacity grows exponentially. The update rule becomes $\xi\leftarrow X\,\text{softmax}(\beta X^\top\xi)$, where the columns of $X$ are the stored patterns. That is the attention of chapter 18, with the patterns as keys and values ([Ramsauer and colleagues, 2020](https://arxiv.org/abs/2008.02217)). A memory from 1982 and the transformer are the same kind of machine.

### What does depth buy?

**The idea.** One wide layer can represent any function. But a deep network can *fold* its input again and again, and each fold doubles the detail. A wide one has to pay for every detail separately.

:::derive[A function that is cheap for deep networks and expensive for shallow ones]
Two ReLU units make a tent on $[0,1]$:

$$
g(x)=2\,\text{ReLU}(x)-4\,\text{ReLU}\big(x-\tfrac12\big)
$$

It climbs from 0 to 1 and falls back to 0. Now apply it to its own output, $k$ times. Each time, every rising or falling piece again passes through the whole range from 0 to 1, so it becomes a full tent. The number of straight pieces doubles: $g^{(k)}$ is a sawtooth with $2^k$ pieces. The network has $k$ layers with 2 units each, so $2k$ units.

Now a network with **one** hidden layer of $m$ ReLU units and one input. Its output is a sum of $m$ functions with one kink each. So it has at most $m$ kinks and $m+1$ pieces. To draw $2^k$ pieces it needs

$$
m\ge2^k-1
$$
:::

For $k=10$ that is 20 units against 1,023. For $k=30$ it is 60 against a billion. [Telgarsky (2016)](https://arxiv.org/abs/1602.04485) turned this into a general theorem. It says that *some* functions need depth. Whether faces and sentences are such functions is an empirical question, and the results since 2012 suggest that they are.

### What does scale buy?

**The idea.** Around 2020 people noticed that the loss of language models falls along a smooth curve as they grow. If the curve is known, you can plan the best use of a computing budget before training.

[Kaplan and colleagues (2020)](https://arxiv.org/abs/2001.08361) found **power laws**: the part of the loss that can still be removed behaves like $N^{-\alpha}$ in the number of parameters $N$, and similarly in the number of training words $D$. On a plot with two logarithmic axes that is a straight line. A small exponent means that every further halving is far more expensive than the last.

:::derive[How should a budget be divided?]
Training needs about 6 operations per parameter and word: 2 on the way forward (one multiplication, one addition) and twice as many on the way back (chapter 4). So the budget is

$$
C\approx6ND
$$

[Hoffmann and colleagues (2022)](https://arxiv.org/abs/2203.15556) measured that the best models have about 20 training words (tokens) per parameter, $D\approx20N$. Insert it:

$$
C\approx120N^2\quad\Rightarrow\quad N\approx\sqrt{C/120}
$$
:::

**Check it on GPT-3.** It had 175 billion parameters and was trained on 300 billion tokens, so $C\approx3.15\times10^{23}$. The rule says: with this budget, use about 51 billion parameters and 1 trillion tokens. By this measure GPT-3 was too large and trained too briefly. The rule is a fit to experiments and not a law of nature. It also ignores the cost of *using* the model, which favours smaller ones.

```python
import numpy as np
rng = np.random.default_rng(0)
N, P = 200, 10
xi = rng.choice([-1, 1], size=(P, N))
W = xi.T @ xi / N; np.fill_diagonal(W, 0)
s = xi[0] * np.where(rng.random(N) < 0.2, -1, 1)          # 20% of the units are wrong
energy = [-0.5 * s @ W @ s]
for _ in range(5):
    for i in rng.permutation(N):
        s[i] = 1 if W[i] @ s >= 0 else -1
        energy.append(-0.5 * s @ W @ s)
assert np.all(np.diff(energy) <= 1e-9)                    # it only goes down
assert np.mean(s == xi[0]) > 0.98                         # and the pattern is back

relu = lambda x: np.maximum(0, x)
x = np.linspace(0, 1, 2**12 + 1); y = x
for _ in range(5):
    y = 2 * relu(y) - 4 * relu(y - 0.5)
slope = np.sign(np.diff(y))
assert np.sum(slope[1:] != slope[:-1]) + 1 == 2**5        # 32 pieces from 10 units
```

:::answer[Prove it yourself: can a Hopfield network store a pattern without also storing its opposite?]
No. $E(-s)=E(s)$, because both signs in $s_is_j$ change. So if $\xi$ is a valley, $-\xi$ is an equally deep one. Mixtures of three patterns are often valleys too, and are called spurious states.
:::

## Common mistakes

:::trap[Easy to get wrong]
- **"Minsky and Papert proved that neural networks can't solve XOR."** They analysed single-layer perceptrons. A network with a hidden layer solves it easily.
- **"Backpropagation was invented in 1986."** It was *popularised* then.
- **"The universal approximation theorem explains why deep learning works."** It is about one hidden layer, and it says nothing about learning or about new data.
- **"Networks work like the brain."** The brain inspired the vocabulary. There is no good evidence that it runs backpropagation as we do.
:::

:::beyond[how many neurons?]
The notes give the usual figure of 100 billion neurons in a human brain. A [careful count in 2009](https://doi.org/10.1002/cne.21974) found about 86 billion. For a much fuller history, read [Schmidhuber's survey](https://arxiv.org/abs/1404.7828), which the lecture is based on.
:::

## Comparing the waves

| | 1958–69 | 1986–95 | 2006 onwards |
|---|---|---|---|
| **New idea** | Learnable weights | Backpropagation | Depth that trains |
| **Data** | Tiny | Thousands of examples | Millions, later much of the web |
| **Hardware** | Custom machines | Ordinary processors | GPUs |
| **What stopped it** | One layer is too weak | Deep networks wouldn't train; other methods did better on small data | Still running |

## Practice

::::practice[Check yourself]
1. Which came first: the convolutional network or the LSTM?

:::answer
The convolutional network (1989, with its ancestor the Neocognitron in 1980). The LSTM is from 1997.
:::

2. The perceptron and XOR problem was known in 1969. Why did it take until the 1980s to move on?

:::answer
People knew that extra layers would help, but there was no widely known way of training them. Backpropagation filled the gap.
:::

3. What is the difference between a Jordan and an Elman network?

:::answer
A Jordan network feeds back its output. An Elman network feeds back its hidden state, which can carry information that never appears in the output.
:::
::::

## In short

:::summary
- Neurons are separate cells joined by synapses. Artificial networks borrow that picture and little else.
- MP neuron (1943) → perceptron (1958) → winter (1969) → backpropagation (1986) → depth (2006–2012) → transformers (2017).
- Ideas usually waited for data and hardware.
- Each architecture solves a weakness of an earlier one.
- Strong results don't remove the need for interpretability, fairness and care about cost.
:::
