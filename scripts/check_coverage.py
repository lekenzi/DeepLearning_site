"""Does every topic of the lectures appear in its chapter? Topic list: module headings of the lectures and slide decks.
Each line: chapter | topic | words that must appear in that chapter (all of them, case ignored; a/b means either)."""
import glob, re, sys

T = """
1|Neuron doctrine, reticular theory, staining|reticular;golgi;neuron doctrine
1|McCulloch-Pitts, perceptron, limits, AI winter|mcculloch;rosenblatt;minsky;winter
1|Backpropagation, gradient descent, universal approximation|cauchy;backpropagation;universal approximation
1|Unsupervised pre-training, handwriting, speech, ImageNet|pre-training;handwriting;speech;imagenet
1|Hubel and Wiesel, Neocognitron, LeNet|hubel;neocognitron;lenet
1|Better optimisers and activations|nesterov;adam;activation
1|Hopfield, Jordan, Elman, LSTM, seq2seq|hopfield;jordan;elman;lstm;sequence
1|Games: Go, poker, Dota, StarCraft, Player of Games|go;poker;dota;player of games
1|Rule-based, statistical and neural translation, transformers|statistical;transformer
1|InstructGPT, ChatGPT, large models|instructgpt;chatgpt
1|Vision transformers, GAN, diffusion, DALL-E|vision;gan;diffusion;dall
1|Paradox, interpretability, fairness, green AI|interpret/explain;fair;green/energy
1|Protein folding, astronomy|protein;galax
1|Efficient deep learning|pruning;distill
2|Biological neuron|dendrite;synapse;axon
2|MP neuron, Boolean functions|threshold;inhibitory
2|Perceptron, errors, learning algorithm|error surface;algorithm
2|Proof of convergence|converge;proof
2|Linear separability, XOR|xor;linearly separable
2|Network of perceptrons|$2^n$/2^n
3|Sigmoid neuron|sigmoid;smooth
3|Supervised set-up|loss;data;model
3|Guess work|guess
3|Taylor series, gradient descent rule|taylor;against
3|Universal approximation with towers|tower
4|Network, notation|pre-activation/a_i
4|Output functions and losses|softmax;cross-entropy;squared
4|Backpropagation: outputs, hidden units, weights, biases|step 1: the output layer;hidden layers;biases
4|Pseudocode|algorithm
4|Derivative of activation|tanh
5|Contours|contour
5|Momentum, Nesterov|momentum;nesterov
5|Stochastic, mini-batch|stochastic;mini-batch
5|Tips for learning rate and momentum|annealing/decay;momentum
5|Line search|line search
6|AdaGrad, RMSProp, AdaDelta, Adam|adagrad;rmsprop;adadelta;adam
6|Bias correction|correction
6|AdaMax, MaxProp, NAdam|adamax;maxprop;nadam
6|Cyclical rates, cosine annealing, warm restart|cyclical;cosine;restart
7|Eigenvectors, stochastic matrices|eigenvector;stochastic;dominant
7|Linear algebra: basis, orthonormal|basis;orthonormal;independent
7|Eigenvalue decomposition|decomposition;symmetric
7|PCA, three interpretations|covariance;reconstruction;variance
7|Practical example faces|faces
7|SVD|singular
8|Autoencoder, under- and overcomplete|undercomplete;overcomplete
8|Link to PCA|pca
8|Denoising, sparse, contractive|denoising;sparse;contractive;jacobian
9|Bias, variance|bias;variance
9|Training and test error, Stein|stein
9|L2|l2;hessian
9|Dataset augmentation|augment/rotat
9|Sharing and tying|sharing;tying/tied
9|Noise on inputs, on outputs|noise;label smoothing/soft
9|Early stopping|early stopping;patience
9|Ensembles, bagging|bagging
9|Dropout|dropout
9|Random labels, generalisation|random label
10|Recap: deep networks|vanish/gradient
10|Pre-training: optimisation or regularisation|pre-training;regularis
10|Sigmoid, tanh, ReLU, leaky, parametric, ELU, maxout|sigmoid;tanh;relu;leaky;parametric;elu;maxout
10|GELU, SELU, SiLU, Swish|gelu;selu;silu/swish
10|Initialisation: Xavier, He|xavier/glorot;he
10|Batch normalisation|batch normalisation;running/test
11|One-hot|one-hot
11|Co-occurrence, PPMI|co-occurrence;ppmi/pmi
11|SVD|svd
11|CBOW, skip-gram|cbow;skip-gram
11|Negative sampling, contrastive, hierarchical softmax|negative sampling;contrastive;hierarchical softmax
11|GloVe|glove
11|Evaluation: relatedness, synonyms, analogy|relatedness/human;synonym;analog
11|SVD and word2vec|levy
12|Convolution 1D, 2D|average;kernel/filter
12|Size, padding, stride|padding;stride
12|Sparse connections, weight sharing, pooling|sharing/shared;pooling;sparse/few
12|LeNet, AlexNet, ZFNet, VGG|lenet;alexnet;zfnet;vgg
12|GoogLeNet, ResNet|googlenet;1\\times1/1×1;resnet
13|Detection pipeline|proposal;classif
13|R-CNN, Fast, Faster|r-cnn;fast r-cnn;faster r-cnn;selective search;roi
13|YOLO|yolo;confidence
14|Patches, filters, occlusion|patch;filter;occlu
14|Gradients, guided backpropagation|guided
14|Optimisation over images|blur/regular
14|Embeddings, Deep Dream, Deep Art|embedding/features;deep dream;gram
14|Fooling|fool
15|Sequence problems|auto-complet/next letter/next character;sentiment/review;tag
15|RNN, sharing|shared/same
15|BPTT|explicit;implicit
15|Vanishing, exploding, truncation, clipping|vanish;explod;truncat;clip
16|Whiteboard: write, read, forget|whiteboard;selective
16|LSTM, GRU|forget gate;gru
16|Gradient flow|gradient
17|Encoder-decoder, captions|fc}_7;encoder;decoder
17|Applications|entail;translit;summar;dialog;video
17|Attention, images, hierarchical|alpha_{jt};196;hierarch
18|Limits of recurrence|sequential
18|Self-attention, query, key, value|query;key;value;scaled/sqrt
18|Multi-head, encoder, decoder, masks|heads;feed;mask;cross-attention
18|Positional encoding|sin;position
18|Normalisation, residual, warm-up|layer norm;residual/shortcut;warm-up
19|Probability recap|marginal;chain rule
19|Joint distributions: why and how|oil;2^n
19|Compact form, naive Bayes|naive bayes
19|Student network, reasoning|causal;evidential;explaining away
19|Independencies, three cases|non-descendants;descendants
19|Formal semantics, I-maps|i-map;complete graph
20|Motivation, perfect map|perfect map;misconception
20|Factors, cliques, partition function|affinity;clique;partition function;gibbs distribution
20|Local independencies|markov blanket
21|Joint distributions for classifying and sampling|review;loaded die
21|Latent variables|latent;abstraction;generation
21|RBM, energy|energy;boltzmann
21|Stochastic network|stochastic
21|Unsupervised learning, gradient|log-likelihood
21|Motivation for sampling|10 million
22|Markov chains|transition matrix;homogeneous;stationary
22|Why Markov chains|irreducible;aperiodic
22|Chain for RBMs|detailed balance;q(i)
22|Training with Gibbs|burn-in;block gibbs
22|Contrastive divergence|contrastive divergence;biased
23|Autoencoders revisited|autoencoder
23|Neural view|encoder;reparameterisation;prior
23|Graphical view|elbo;variational inference;bayes
23|Abstraction and generation|abstraction;generation
24|NADE|nade;shared;2nd+n+2d
24|MADE|mask;autoencoder
25|Intuition, objective|minimax;discriminator
25|DCGAN|strided;leaky
25|Theory|jensen;\\log4
25|Applications|smiling;latent space;translate
25|Deep generative summary|rbm;vae;nade;implicit
"""
text = {int(re.search(r"(\d+)-", f)[1]): open(f, encoding="utf-8").read().lower() for f in glob.glob("src/content/chapters/*.md")}
rows = [r.split("|") for r in T.strip().splitlines()]
bad = 0
for ch, topic, words in rows:
    miss = [w for w in words.replace("\\\\", "\\").split(";") if not any(a in text[int(ch)] for a in w.split("/"))]
    if miss:
        bad += 1
        print(f"chapter {ch}: {topic}: missing {miss}")
print(f"{len(rows)} topics, {bad} with something missing")
sys.exit(bool(bad))
