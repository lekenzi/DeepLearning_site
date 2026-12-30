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
