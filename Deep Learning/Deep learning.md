# Deep Learning — Complete Guide

A beginner-friendly reference for **Deep Learning**, from the single neuron (perceptron) to convolutional neural networks (CNNs). It explains how a network learns (forward propagation, backpropagation, the chain rule), the activation functions, loss functions, optimizers, weight initialization, dropout, and finally how CNNs read images. The language is simple, but the ideas are technical. It builds on `../logistic_regression/` (sigmoid, log loss), `../random_forest/` (ensembles), and `../NLP/` (text inputs).

**The one idea to hold onto:** A neural network is a chain of simple math steps (multiply, add, activate). It learns by measuring its mistake (the loss) and nudging every weight a little in the direction that reduces that mistake. Repeat this many times, and the weights become useful.

> **Beginner tip:** A *weight* is how strongly one input affects the next neuron. A *bias* is an offset that shifts the result. An *activation function* decides how strongly a neuron "fires." A *loss* is a single number that says how wrong the prediction is.

> **Source note:** The concepts come from the video transcripts in this series. The library details (Keras, TensorFlow) are checked against the latest official documentation. Where a transcript sentence is imprecise or out of date, the guide corrects it in a "Correction" note.

> **Images:** diagrams are stored in the `images/` folder. They come from Wikimedia Commons (freely licensed, source named in each caption) or were generated for these notes.

---

## 1. AI vs. Machine Learning vs. Deep Learning

These three terms are nested inside each other:

| Term | What it is | Examples |
|---|---|---|
| Artificial Intelligence (AI) | Systems that perform tasks that seem intelligent | Recommendation systems, self-driving cars, chess engines |
| Machine Learning (ML) | A subset of AI where systems learn patterns from data | Linear regression, decision trees, random forest |
| Deep Learning (DL) | A subset of ML that uses multi-layer neural networks | Image recognition, speech assistants, language models |

<img src="images/ai_ml_dl.png" alt="Nested circles: AI contains ML, which contains DL" width="380">

*AI contains machine learning, which contains deep learning. (Wikimedia Commons, AI-ML-DL.svg)*

**Remember:** *Deep learning is machine learning that uses neural networks with many layers.*

> **In simple words:** AI is the big goal. Machine learning is one way to reach it (learn from data). Deep learning is a powerful kind of machine learning that works like a stack of simple decision steps.

---

## 2. Why Deep Learning Became Popular

Four forces came together:

1. **Huge amounts of data:** social media, images, video, and text grew very fast.
2. **Cheap, powerful hardware:** GPUs (graphics cards) make the heavy math much faster. Cloud GPUs are also affordable.
3. **Performance keeps growing with data:** classic machine learning often levels off as data grows, while deep learning models keep improving.
4. **Open-source frameworks:** TensorFlow (from Google) and PyTorch (from Meta/Facebook) made building models accessible.

> **Example:** a streaming service recommends movies from viewing history. More viewing data gives a better recommendation model, so deep learning gets more value from big data.

**Remember:** *Deep learning thrives on large data, GPUs, and open tools.*

> **In simple words:** Deep learning became popular because we finally had enough data, fast enough computers, and easy-to-use tools to train very large models.

---

## 3. The Perceptron — A Single Neuron

The **perceptron** is the simplest neural network: one neuron, one layer of computation. It is a **binary linear classifier**: it draws a straight line (or boundary) to separate two classes.

### The architecture

- **Inputs** $x_1, x_2, \dots$ (features, such as IQ and study hours).
- **Weights** $w_1, w_2, \dots$ (one per input).
- **Bias** $b$ (an offset).
- **Step 1, weighted sum:** $z = \sum_i w_i x_i + b$
- **Step 2, activation:** $\hat{y} = f(z)$

### Example: pass or fail

| IQ | Study hours | Result |
|---:|---:|---|
| 95 | 3 | Fail (0) |
| 110 | 4 | Pass (1) |
| 100 | 5 | Pass (1) |

The model takes IQ and study hours, computes $z$, and applies an activation function to decide pass (1) or fail (0).

### Activation functions in the perceptron

- **Step function:** outputs 1 if $z > 0$, otherwise 0.
- **Sigmoid:** outputs a smooth value between 0 and 1, and we use a threshold (often 0.5) to choose a class.

> **Correction to the transcript:** the video describes the bias as "noise." A bias is better described as an offset or intercept. It lets the decision line move away from the origin, so the neuron can still activate when all inputs are zero or small.

<img src="images/perceptron.png" alt="Perceptron diagram: inputs times weights, summed, then passed through activation f, giving o = f(sum of i_k W_k)" width="480">

*A perceptron: inputs are multiplied by weights, summed (+), and passed through an activation function f. (Wikimedia Commons, Perceptron.svg)*

**Remember:** *A perceptron computes a weighted sum plus bias, then activates it.*

> **In simple words:** A perceptron is one tiny voter. It multiplies each clue by how much it trusts that clue, adds an offset, and then decides yes or no.

---

## 4. Perceptron: Advantages and Disadvantages

**Advantages**

- Simple and fast.
- Works well when the classes are **linearly separable** (one straight line can separate them).

**Disadvantages**

- It cannot solve problems that are not linearly separable. The classic example is **XOR**: no single line separates the XOR pattern.
- It only has one layer, so it cannot learn complex combinations of features.
- Learning by trial and error (changing weights randomly) is inefficient.

These limits are why we move to **multi-layer neural networks**, which add hidden layers and use backpropagation.

<img src="images/xor.png" alt="Linearly separable data versus the XOR pattern" width="560">

*Left: a single line separates the classes. Right: XOR cannot be separated by one line.*

**Remember:** *A single perceptron can only draw one straight boundary.*

> **In simple words:** One neuron can only answer questions that can be split with a single straight cut. Real problems need many neurons working together.

---

## 5. Artificial Neural Networks (ANN) and Forward Propagation

An **Artificial Neural Network (ANN)** stacks layers of neurons:

- **Input layer:** holds the features (not a computing layer).
- **Hidden layers:** one or more layers of neurons that compute features.
- **Output layer:** gives the final prediction.

Every neuron in one layer connects to every neuron in the next layer (a **fully connected** or **dense** layer).

### Forward propagation

Forward propagation runs data from left to right. In each neuron:

1. $z = w^{T}x + b$
2. $a = f(z)$, where $f$ is the activation function

### Worked numbers from the transcript

Inputs: IQ = 95, study hours = 4, play hours = 4.
Weights: $w_1 = 0.01$, $w_2 = 0.02$, $w_3 = 0.03$. Bias $b = 0.001$.

$$z = 95(0.01) + 4(0.02) + 4(0.03) + 0.001 = 0.95 + 0.08 + 0.12 + 0.001 = 1.151$$

With sigmoid:

$$\sigma(1.151) = \frac{1}{1 + e^{-1.151}} \approx 0.759$$

That value, 0.759, is the output of the hidden neuron. It becomes the input to the next layer.

<img src="images/neural_network.png" alt="Neural network with input, hidden, and output layers" width="380">

*A network with an input layer, a hidden layer, and an output layer; each arrow carries a weight. (Wikimedia Commons, Artificial neural network.svg)*

**Remember:** *Forward propagation: multiply by weights, add bias, activate, pass forward, until the output.*

> **In simple words:** Information flows forward through the layers. Each layer turns the numbers into a slightly more useful form, until the output layer makes a guess.

---

## 6. Loss, Backpropagation, and Gradient Descent

### Loss and cost

- **Loss** is the error for one training example, for example $(y - \hat{y})^2$.
- **Cost** is the average loss over the whole training set, $\frac{1}{n}\sum_i (y_i - \hat{y}_i)^2$.

> **Note:** the videos use the words loosely. Strictly, loss is per example and cost is averaged over the dataset.

### Backpropagation

Backpropagation runs the error backwards from the output to the input. For each weight it computes how much the loss changes if that weight changes. This is the **gradient** (a slope).

### The weight update rule

$$w_{\text{new}} = w_{\text{old}} - \eta \cdot \frac{\partial L}{\partial w_{\text{old}}}$$

- $\eta$ (eta) is the **learning rate**: how big a step to take.
- $\frac{\partial L}{\partial w}$ is the gradient of the loss with respect to the weight.

Why minus? If the slope is positive, the loss rises as the weight rises, so we move the weight down. If the slope is negative, we move it up. Either way, we move downhill.

### Gradient descent

Plot loss against a weight. For a simple model, the curve is a bowl with one **global minimum**. Gradient descent walks downhill toward the bottom. At the minimum, the slope is zero and the weights stop changing.

**Learning rate:**

- Too small: very slow convergence.
- Too large: the steps overshoot and may never settle.
- Use a small value (for example 0.001 or 0.01) and tune it.

<img src="images/gradient_descent.png" alt="Gradient descent steps moving toward the minimum on contour lines" width="340">

*Gradient descent takes repeated steps downhill (x0 to x4) toward the minimum. (Wikimedia Commons, Gradient descent.svg)*

**Remember:** *Backpropagation computes the slopes. Gradient descent uses them to move each weight a small step toward lower loss.*

> **In simple words:** Imagine standing on a hill in fog. You feel which way is down, take a small step that way, and repeat until you reach the valley.

---

## 7. The Chain Rule of Derivatives

Weights deep in the network affect the loss only through the layers after them. The **chain rule** breaks the full derivative into pieces that multiply together.

For a two-layer network with output $\hat{y} = o_3$, hidden output $o_2$, and first-layer output $o_1$:

$$\frac{\partial L}{\partial w_1} = \frac{\partial L}{\partial o_3} \cdot \frac{\partial o_3}{\partial o_2} \cdot \frac{\partial o_2}{\partial o_1} \cdot \frac{\partial o_1}{\partial w_1}$$

Each factor is a local slope that is easy to compute. Multiplying them gives the slope for the early weight.

> **Example:** if $\frac{\partial L}{\partial o_3} = 0.2$, $\frac{\partial o_3}{\partial o_2} = 0.5$, $\frac{\partial o_2}{\partial o_1} = 0.4$, and $\frac{\partial o_1}{\partial w_1} = 1.5$, then $\frac{\partial L}{\partial w_1} = 0.2 \times 0.5 \times 0.4 \times 1.5 = 0.06$.

**Remember:** *The chain rule multiplies local slopes backwards through the network.*

> **In simple words:** To find how much the early weights caused the mistake, multiply the slopes along the path from the mistake back to those weights.

---

## 8. Vanishing Gradient Problem

The chain rule multiplies many numbers together. If each number is small, the product becomes tiny.

For the **sigmoid** activation:

$$\sigma'(z) = \sigma(z)\big(1-\sigma(z)\big) \le 0.25$$

So every sigmoid layer multiplies the gradient by at most 0.25. In a deep network, after many layers the gradient becomes almost zero. The early weights barely change, and training stalls. This is the **vanishing gradient problem**.

<img src="images/sigmoid_derivative.png" alt="Sigmoid and its derivative, which peaks at 0.25" width="420">

*The sigmoid and its derivative, which never exceeds 0.25.*

**Remember:** *Sigmoid's slope is at most 0.25. Stack many sigmoid layers, and the gradient vanishes.*

> **In simple words:** Each layer shrinks the learning signal. After enough layers, the signal is too faint to teach the first layers anything.

---

## 9. Activation Functions

An activation function adds **non-linearity**. Without it, stacking layers would still behave like one linear function.

### 9.1 Sigmoid

$$\sigma(z) = \frac{1}{1+e^{-z}} \quad \text{range } (0, 1)$$

- **Good for:** the output layer of a **binary** classifier.
- **Bad for:** hidden layers in deep networks, because of the vanishing gradient problem.
- **Other issues:** the output is not zero-centred, and the exponential is slower to compute.

### 9.2 Tanh

$$\tanh(z) = \frac{e^{z}-e^{-z}}{e^{z}+e^{-z}} \quad \text{range } (-1, 1)$$

- **Better than sigmoid:** zero-centred output, and its derivative is at most 1 (not 0.25).
- **Still a problem:** in very deep networks, the gradient can still shrink.

### 9.3 ReLU (Rectified Linear Unit)

$$\text{ReLU}(z) = \max(0, z)$$

- **Derivative:** 1 for $z > 0$, and 0 for $z < 0$.
- **Advantages:** no vanishing gradient on the positive side, and very fast to compute.
- **Disadvantage: dead neurons.** If a neuron's input is always negative, its output and gradient are always 0, so it never learns. This is the **dead ReLU** problem.
- **Not zero-centred.**

### 9.4 Leaky ReLU and Parametric ReLU

$$f(z) = \begin{cases} z & z > 0 \\ \alpha z & z \le 0 \end{cases}$$

- **Leaky ReLU:** $\alpha$ is a small fixed value such as 0.01.
- **Parametric ReLU (PReLU):** $\alpha$ is learned during training.
- **Advantage:** the negative side keeps a small slope, so neurons do not die.

### 9.5 ELU (Exponential Linear Unit)

$$f(z) = \begin{cases} z & z > 0 \\ \alpha(e^{z}-1) & z \le 0 \end{cases}$$

- **Advantages:** no dead neurons, and the output is closer to zero-centred.
- **Disadvantage:** the exponential is more expensive to compute than ReLU.

> **Correction to the transcript:** the video says the ReLU problem is "solved" by leaky ReLU. Leaky ReLU reduces the dead-neuron problem, but it does not remove every risk. Always compare on your data.

### Summary of activations

| Activation | Range | Derivative max | Typical use |
|---|---|---|---|
| Sigmoid | (0, 1) | 0.25 | Binary output layer |
| Tanh | (-1, 1) | 1 | Older hidden layers |
| ReLU | [0, ∞) | 1 | Default hidden layers |
| Leaky / Parametric ReLU | (-∞, ∞) | 1 | Hidden layers when dead ReLU appears |
| ELU | (-α, ∞) | 1 | Hidden layers, zero-centred benefit |
| Softmax | (0, 1), sums to 1 | — | Multi-class output layer |

<img src="images/activations.png" alt="Graphs of sigmoid, tanh, ReLU, leaky ReLU, and ELU" width="760">

*Sigmoid, tanh, ReLU, leaky ReLU, and ELU side by side.*

**Remember:** *Use sigmoid only at a binary output. Use ReLU (or a variant) for hidden layers.*

> **In simple words:** An activation function is the neuron's "switch." Sigmoid squashes numbers into 0 to 1. ReLU lets positive numbers through and blocks negatives. The switch you choose decides whether learning flows well.

---

## 10. Softmax for Multi-Class Output

For more than two classes, the output layer has one neuron per class. **Softmax** turns the raw scores $z_1, \dots, z_K$ into probabilities that add up to 1:

$$\text{softmax}(z)_j = \frac{e^{z_j}}{\sum_{k=1}^{K} e^{z_k}}$$

> **Worked example from the transcript:** raw scores for four classes are $-1, 0, 3, 5$. The exponentials are roughly $0.37, 1, 20.1, 148.4$. The sum is about 169.9. The probabilities are about 0.002, 0.006, 0.118, and 0.874. The class with 0.874 wins.

> **Correction to the transcript:** the video's arithmetic uses slightly different intermediate values. The method is correct: divide each exponential by the sum of all exponentials.

<img src="images/softmax.png" alt="Bar chart of softmax probabilities for four classes" width="380">

*Softmax turns raw scores into probabilities that sum to 1.*

**Remember:** *Softmax turns scores into probabilities for several classes that sum to 1.*

> **In simple words:** Softmax is a fair vote counter. It makes sure the scores become percentages, and the biggest one gets the most weight.

---

## 11. Which Activation to Use Where

| Layer | Binary classification | Multi-class classification | Regression |
|---|---|---|---|
| Hidden layers | ReLU (or leaky ReLU / ELU) | ReLU (or variant) | ReLU (or variant) |
| Output layer | Sigmoid (1 neuron) | Softmax (K neurons) | Linear (no activation) |

**Why:**

- Hidden layers need a derivative that does not vanish, so ReLU or a variant is the usual choice.
- The output must match the target: a probability (sigmoid or softmax) or a free number (linear).

**Remember:** *Hidden: ReLU family. Output: sigmoid for binary, softmax for multi-class, linear for regression.*

> **In simple words:** Hidden layers should pass learning signals cleanly, so choose ReLU. The last layer should output the kind of answer you need.

---

## 12. Loss Functions for Regression

| Loss | Formula (per example) | Robust to outliers? | Notes |
|---|---|---|---|
| Mean Squared Error (MSE) | $(y - \hat{y})^2$ | No | Smooth, one minimum for linear models, large errors penalized hard |
| Mean Absolute Error (MAE) | $\lvert y - \hat{y} \rvert$ | Yes | Constant slope, slower convergence near the minimum |
| Huber loss | Squared for small errors, linear for large | Yes | Combines MSE and MAE with a threshold $\delta$ |
| RMSE | $\sqrt{\text{MSE}}$ | No | Same units as the target |

For Huber loss:

$$L_\delta(e) = \begin{cases} \tfrac{1}{2}e^2 & |e| \le \delta \\ \delta\left(|e| - \tfrac{1}{2}\delta\right) & |e| > \delta \end{cases}$$

**Remember:** *Use MSE normally. Use MAE or Huber when outliers are common.*

> **In simple words:** MSE punishes big misses very hard. MAE treats every miss equally. Huber is the sensible middle.

---

## 13. Loss Functions for Classification

### Binary cross-entropy (binary log loss)

$$L = -\left[y\log(\hat{y}) + (1-y)\log(1-\hat{y})\right]$$

- $y \in \{0, 1\}$, and $\hat{y}$ comes from a **sigmoid** output.
- This is the same log loss used in logistic regression.

### Categorical cross-entropy

$$L = -\sum_{j=1}^{C} y_j \log(\hat{y}_j)$$

- $y$ is **one-hot encoded** (for example `[0, 1, 0]`).
- $\hat{y}$ comes from a **softmax** output with $C$ classes.

### Sparse categorical cross-entropy

Same loss as categorical cross-entropy, but the label is a single integer (for example `1`) instead of a one-hot vector. It saves memory when there are many classes.

| Problem | Output activation | Loss |
|---|---|---|
| Binary | Sigmoid (1 neuron) | Binary cross-entropy |
| Multi-class, one-hot labels | Softmax | Categorical cross-entropy |
| Multi-class, integer labels | Softmax | Sparse categorical cross-entropy |

> **Note:** the transcript says sparse categorical cross-entropy "does not give probabilities for other categories." That is not quite right. The model still outputs probabilities for all classes. The loss just takes the integer label, so you do not have to one-hot encode it.

<img src="images/cross_entropy.png" alt="Plot of -log(p): loss grows sharply as the predicted probability approaches 0" width="400">

*The loss $-\log(p)$ explodes as the probability of the true class approaches 0.*

**Remember:** *Match the loss to the output: sigmoid goes with binary cross-entropy, softmax goes with (sparse) categorical cross-entropy.*

> **In simple words:** Cross-entropy punishes the model strongly when it is confident and wrong.

---

## 14. Loss vs. Cost, and Epochs, Iterations, and Batches

| Term | Meaning |
|---|---|
| Loss | Error for one example |
| Cost | Average loss over a set of examples |
| Iteration | One forward pass and one weight update |
| Batch size | Number of examples used in one iteration |
| Epoch | One full pass through the whole training set |

If the training set has 100,000 rows and the batch size is 1,000, one epoch has $100{,}000 / 1{,}000 = 100$ iterations.

**Remember:** *An epoch is many iterations. An iteration is one weight update, using one batch.*

> **In simple words:** An epoch is one full read of the textbook. An iteration is one lesson from that book after which you adjust your understanding.

---

## 15. Optimizers

An **optimizer** decides how weights are updated. All of them start from the same update rule, $w \leftarrow w - \eta \cdot \text{gradient}$, but they change what the "gradient" and the "learning rate" look like.

### 15.1 Batch gradient descent

Uses **all** training examples for each update.

- Advantage: smooth, stable updates.
- Disadvantage: needs a lot of memory and is slow on large data.

### 15.2 Stochastic gradient descent (SGD)

Uses **one** example per update.

- Advantage: fast updates, low memory.
- Disadvantage: very noisy path toward the minimum, so convergence can be slow.

### 15.3 Mini-batch SGD

Uses a **small batch** (for example 32, 64, or 256) per update.

- Advantage: a good balance of speed, memory, and stability. This is what most people use.

> **Correction to the transcript:** the video calls the batch approach "stochastic" in some places and says mini-batch "solves" the noise completely. Mini-batch reduces noise, but it does not remove it. Modern libraries use mini-batch by default when you call `fit`.

### 15.4 SGD with momentum

Keeps a running average of past gradients, so updates move in a steadier direction:

$$v_t = \beta v_{t-1} + (1-\beta)\, g_t \qquad w_t = w_{t-1} - \eta\, v_t$$

- $\beta$ (often 0.9) controls how much history is kept.
- Advantage: smooths the zigzag path and speeds up convergence.

This is the same exponential weighted average used in time series.

### 15.5 AdaGrad (adaptive gradient)

Gives each weight its own learning rate. The rate is divided by the square root of the sum of all past squared gradients:

$$\eta' = \frac{\eta}{\sqrt{\sum_{i} g_i^2} + \epsilon}$$

- Advantage: the learning rate shrinks automatically over time.
- Disadvantage: the sum keeps growing, so the learning rate can become almost zero and training stops early.

### 15.6 RMSprop and AdaDelta

Fix AdaGrad's problem by using an **exponential moving average** of squared gradients instead of a full sum:

$$E[g^2]_t = \beta E[g^2]_{t-1} + (1-\beta) g_t^2 \qquad \eta' = \frac{\eta}{\sqrt{E[g^2]_t}+\epsilon}$$

- Advantage: the learning rate does not shrink to zero.

### 15.7 Adam

Adam combines **momentum** (the average of gradients) and **RMSprop** (the average of squared gradients), with bias correction in early steps. It is the most common default:

$$m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t \qquad v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2$$

Default values in Keras: $\beta_1 = 0.9$, $\beta_2 = 0.999$, learning rate $0.001$.

> **Correction to the transcript:** the video calls Adam "the best optimizer." It is a strong default that works well in many problems, but it is not best for every task. Tune the learning rate, and compare with SGD plus momentum on your data.

<img src="images/momentum.png" alt="SGD zigzag path versus momentum path on contour lines" width="520">

*Plain SGD zigzags across the valley; momentum smooths the path toward the minimum.*

**Remember:** *Start with Adam and a learning rate of 0.001. Compare with SGD plus momentum if results plateau.*

> **In simple words:** Plain SGD is a hiker who only looks at the slope under their feet. Momentum remembers where they were heading. Adam also adjusts step size for each direction, which helps it reach the valley quickly.

---

## 16. Exploding Gradient Problem

The opposite of vanishing gradients. If weights are large and the chain rule multiplies many values greater than 1, the gradient grows very fast. Updates become huge, and training jumps around or diverges.

**Causes:** large weight initialization, very deep networks, high learning rates.

**Fixes:**

- Good weight initialization (Section 17).
- Lower learning rate.
- **Gradient clipping** (limit the gradient size to a maximum value).
- Batch normalization (covered in more advanced material).

**Remember:** *Vanishing gradients shrink learning to nothing. Exploding gradients make learning unstable.*

> **In simple words:** Vanishing is a whisper that fades away. Exploding is a shout that breaks the room.

---

## 17. Weight Initialization

Weights must start:

- **small** (large weights cause exploding gradients);
- **different** from each other (identical weights make all neurons learn the same thing); and
- with enough **variance** so the neurons can specialize.

Let $n_{\text{in}}$ be the number of inputs to the layer and $n_{\text{out}}$ the number of outputs.

| Method | Distribution | Formula | Best with |
|---|---|---|---|
| Uniform (simple) | Uniform in $[-a, a]$ | $a = 1/\sqrt{n_{\text{in}}}$ | Basic cases |
| Xavier / Glorot uniform | Uniform in $[-a, a]$ | $a = \sqrt{6/(n_{\text{in}} + n_{\text{out}})}$ | Sigmoid, tanh |
| Xavier / Glorot normal | Normal, mean 0 | $\sigma = \sqrt{2/(n_{\text{in}} + n_{\text{out}})}$ | Sigmoid, tanh |
| He (Kaiming) uniform | Uniform in $[-a, a]$ | $a = \sqrt{6/n_{\text{in}}}$ | ReLU and variants |
| He (Kaiming) normal | Normal, mean 0 | $\sigma = \sqrt{2/n_{\text{in}}}$ | ReLU and variants |

> **Correction to the transcript:** "Chi Ming he" is **Kaiming He**. The transcript's He uniform bounds ($\pm 6/\text{input}$) are missing a square root. The correct bound is $\sqrt{6/n_{\text{in}}}$.

In Keras, the default for `Dense` and `Conv2D` is `glorot_uniform`. For ReLU layers, use `he_normal` or `he_uniform`.

**Remember:** *Use Xavier for sigmoid or tanh layers. Use He for ReLU layers.*

> **In simple words:** Start the weights small and random, but scaled to the size of the layer, so signals neither vanish nor explode on the first pass.

---

## 18. Dropout

**Dropout** randomly switches off some neurons during training, so the network cannot rely on any single neuron. This reduces **overfitting** (a model that memorizes training data but does poorly on new data).

### How it works

- During each training step, each neuron is kept with probability $1-p$ and dropped with probability $p$ (the `rate`).
- Typical values: $p = 0.2$ to $0.5$.

### Training vs. inference (important correction)

The transcript describes dropout at test time as **multiplying the weights** by the keep probability. That is the description from the original paper. The current Keras implementation works differently:

- During training, kept units are **scaled up** by $1/(1-p)$ (called inverted dropout).
- During inference, dropout does nothing.

Both approaches give the same expected output. The Keras docs state that "no values are dropped during inference," and the scaling is done at training time.

```python
from tensorflow.keras import layers
layers.Dropout(rate=0.3)   # drops 30% of inputs during training only
```

<img src="images/dropout.png" alt="A network before and after dropout, with some neurons removed" width="640">

*Left: a regular network. Right: the same network with some neurons dropped during one training step. (Wikimedia Commons, Dropout mechanism.png)*

**Remember:** *Dropout is active only during training. At inference, every neuron is used.*

> **In simple words:** Dropout is like practicing a sport with some teammates randomly benched. Everyone becomes stronger on their own, so the team does better on game day when everyone plays.

---

## 19. Introduction to CNNs and the Brain Analogy

A **Convolutional Neural Network (CNN)** is designed for data with a grid structure, mainly **images** and video frames. A normal dense network treats every pixel as an unrelated number and needs a huge number of weights. A CNN shares small filters across the whole image, so it needs far fewer weights and learns patterns wherever they appear.

### The brain analogy

The video compares CNNs with the visual system:

- The **retina** receives light.
- The signal goes to the **visual cortex** (in the occipital lobe at the back of the brain).
- The visual cortex is described as layers V1 to V5. Early layers detect edges and lines, later layers detect colour, shape, and objects.

A CNN is loosely inspired by this idea: early filters find edges, deeper filters combine them into shapes and objects.

> **Correction to the transcript:** the brain analogy is an inspiration, not an exact copy. The V1 to V5 labels are a simplified textbook model, and CNN layers are not literally the same as brain regions.

<img src="images/visual_pathway.png" alt="Visual pathway from the retina to the primary visual cortex" width="460">

*The visual pathway: from the retina through the optic nerve and the lateral geniculate nucleus (LGN) to the primary visual cortex at the back of the brain. (Wikimedia Commons, Human visual pathway.svg)*

<img src="images/cnn_hierarchy.png" alt="A CNN as a stack of feature-map volumes" width="400">

*A CNN stacks volumes of feature maps (width, height, depth). (Wikimedia Commons, Conv layers.png)*

**Remember:** *CNNs learn edges first, then shapes, then objects, using shared filters.*

> **In simple words:** A CNN looks at small patches of the image with the same little detectors, then builds up from tiny edges to whole objects.

---

## 20. Images: Grayscale and RGB

An image is a grid of **pixels**. Each pixel value is between 0 and 255.

| Type | Shape (height × width × channels) | Meaning |
|---|---|---|
| Grayscale | 28 × 28 × 1 | One channel, shades of grey |
| RGB colour | 4 × 4 × 3 (example) | Three channels: Red, Green, Blue |

A colour pixel is a mix of red, green, and blue intensities. Each channel is its own grid.

### Normalization (always do this first)

Divide pixels by 255 so they are between 0 and 1:

$$x_{\text{norm}} = \frac{x}{255}$$

This keeps values small and stable for training.

```python
x_train = x_train / 255.0
```

<img src="images/rgb_channels.png" alt="An RGB image split into red, green, and blue channels" width="400">

*A colour image split into its red, green, and blue channels. (Wikimedia Commons, RGB channels separation.png)*

**Remember:** *Image shape is (height, width, channels). Normalize by dividing by 255.*

> **In simple words:** A colour image is three stacked grids of brightness values, one for each primary colour. Scaling them to 0 to 1 makes learning easier.

---

## 21. The Convolution Operation

A **filter** (also called a **kernel**) is a small grid of weights, such as $3 \times 3$. It slides across the image. At each position:

1. Multiply each filter value by the image value underneath it.
2. Add all the products together.
3. Write the result into the output (a **feature map**).

The filter moves by a step called the **stride** (usually 1) and repeats until it covers the image.

### Example: a vertical edge filter

The classic vertical edge filter is:

$$K = \begin{bmatrix} 1 & 0 & -1 \\ 2 & 0 & -2 \\ 1 & 0 & -1 \end{bmatrix}$$

When it passes over a region where brightness changes from dark (left) to bright (right), the output is large in magnitude. Over a flat region, the output is near 0.

> **Note:** in a real CNN, you do not hand-pick filter values. The values are **learned** through backpropagation. Hand-picked filters are useful for understanding what a filter detects.

**Output size formula (stride 1, no padding):**

$$\text{output} = n - f + 1$$

For a $6 \times 6$ image and a $3 \times 3$ filter: $6 - 3 + 1 = 4$, so the output is $4 \times 4$.

<img src="images/convolution.gif" alt="Animation of a 3x3 filter sliding over an image" width="390">

*A filter slides across the image, producing one output value per position. (Wikimedia Commons, 2D Convolution Animation.gif)*

**Remember:** *A convolution multiplies a patch by the filter, sums the result, and slides. Each filter produces one feature map.*

> **In simple words:** A filter is a little template. It slides across the picture and says "how well does this spot match my template?" at each position.

---

## 22. Stride, Padding, and Output Size

### Stride

Stride is the number of pixels the filter moves each step. Stride 2 halves the output size roughly.

### Padding

Convolutions shrink the image. Padding adds a border of pixels around the image so the output keeps its size.

- **Valid padding:** no padding. Output shrinks.
- **Same padding:** pad so the output size equals the input size (for stride 1).
- **Zero padding:** the added border is zeros.

The general output size formula:

$$\text{output} = \left\lfloor \frac{n + 2p - f}{s} \right\rfloor + 1$$

where $n$ is the input size, $f$ the filter size, $p$ the padding per side, and $s$ the stride.

**Worked example:** $n = 7$, $f = 3$, $s = 1$. To keep the output at 7, we need $\frac{7 + 2p - 3}{1} + 1 = 7$, so $p = 1$.

> **Correction to the transcript:** the video's formula $n - f + 2p + 1$ is the stride-1 version of the general formula above. It is correct for stride 1 only.

<img src="images/padding.gif" alt="Convolution with same (zero) padding: a border of zeros keeps the output size" width="320">

*With zero padding, the border of zeros keeps the output the same size as the input. (Wikimedia Commons, Convolution arithmetic - Same padding no strides.gif)*

**Remember:** *Padding keeps size. Stride controls how fast the filter moves. Use the general formula for any settings.*

> **In simple words:** Without padding, the picture shrinks at each step, and you lose the edges. Padding is a protective frame that keeps the picture size.

---

## 23. Activation After Convolution

After each convolution, apply an activation (almost always **ReLU**). This keeps the network non-linear and lets gradients flow in backpropagation.

Typical block:

```
Conv2D (filters) → ReLU → MaxPooling → Conv2D → ReLU → MaxPooling → Flatten → Dense → Softmax
```

**Remember:** *Convolution produces linear responses. ReLU adds the non-linearity that makes learning powerful.*

> **In simple words:** The convolution finds patterns; ReLU keeps only the strong positive matches so the next layer sees what matters.

---

## 24. Pooling: Max, Min, and Average

**Pooling** shrinks the feature map by summarizing small windows. It makes the network less sensitive to exact positions, which is called **location invariance** (a feature still counts if it shifts a little).

| Pooling | What it keeps | Typical use |
|---|---|---|
| Max pooling | The largest value in each window | Most common; keeps strongest features |
| Average pooling | The mean of each window | Smooth summaries |
| Min pooling | The smallest value in each window | Rarely used |

A $2 \times 2$ max pooling with stride 2 halves the height and width:

$$\begin{bmatrix} 1 & 3 \\ 2 & 4 \end{bmatrix} \rightarrow 4$$

> **Correction to the transcript:** the video calls average pooling "mean" pooling and uses "min pooling" as a main option. The usual names are **max**, **average**, and rarely **min**.

<img src="images/max_pooling.png" alt="Max pooling reducing a 4x4 grid to 2x2 by taking the maximum of each block" width="480">

*Max pooling (2×2, stride 2) keeps the largest value in each block. (Wikimedia Commons, Max pooling.png)*

**Remember:** *Max pooling keeps the strongest response in each window and halves the size.*

> **In simple words:** Pooling asks "in this small area, did the feature show up at all, and how strongly?" It throws away the exact position and keeps the message.

---

## 25. Flattening and Fully Connected Layers

After several convolution and pooling blocks, the feature maps are small but have many channels. To make a prediction:

1. **Flatten:** unroll all feature maps into one long vector.
2. **Dense (fully connected) layers:** these work like the ANN from earlier sections, combining every feature.
3. **Output layer:** softmax (multi-class) or sigmoid (binary).

### MNIST example (handwritten digits 0 to 9)

| Stage | Shape |
|---|---|
| Input | 28 × 28 × 1 |
| Conv 5×5, 10 filters, valid padding | 24 × 24 × 10 |
| Max pool 2×2 | 12 × 12 × 10 |
| Conv 5×5, filters | 8 × 8 × (filters) |
| Max pool 2×2 | 4 × 4 × (filters) |
| Flatten | vector |
| Dense + softmax | 10 outputs (digits 0 to 9) |

The convolution part is **feature extraction**. The flatten and dense part is **classification**.

<img src="images/cnn_pipeline.png" alt="CNN pipeline: convolution, pooling, flatten, dense output" width="720">

*Typical CNN: convolution and pooling layers extract features, then flatten and dense layers classify. (Wikimedia Commons, Typical cnn.png)*

**Remember:** *Convolution and pooling extract features. Flatten plus dense layers classify them.*

> **In simple words:** First the CNN finds clues in the picture. Then it flattens those clues into a list and uses a normal neural network to decide the answer.

---

## 26. A Complete RGB CNN Example

The video's example takes a colour image of a zebra and passes it through:

```
Conv + ReLU → Pool → Conv + ReLU → Pool → Conv + ReLU → Pool → Flatten → Dense → Softmax
```

- Three convolution blocks learn edges, then textures, then parts of animals.
- The feature maps at the end are **feature extraction**.
- Flatten and dense layers produce probabilities for classes such as horse, zebra, or dog.
- Training uses forward propagation, a loss (categorical cross-entropy), and backpropagation to update all filter weights.

<img src="images/cnn_pipeline.png" alt="Full CNN pipeline with feature maps at each step ending in a classifier" width="720">

*The full pipeline: input image, repeated convolution and pooling, flatten, dense layers, and a softmax output.*

**Remember:** *Every filter weight in every convolution layer is learned by backpropagation.*

> **In simple words:** The filters are not written by hand. The network starts with random filters, sees many examples, and gradually learns the filters that work best.

---

## 27. Keras Code Examples

Keras is TensorFlow's high-level API. It is the usual way to build these models. The code below uses the built-in MNIST dataset so it runs without extra files.

### 27.1 Dense neural network (ANN)

```python
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0   # normalize

ann = keras.Sequential([
    layers.Input(shape=(28, 28)),
    layers.Flatten(),
    layers.Dense(128, activation="relu", kernel_initializer="he_normal"),
    layers.Dropout(0.3),
    layers.Dense(10, activation="softmax"),
])

ann.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
ann.fit(x_train, y_train, epochs=5, batch_size=32, validation_split=0.1)
print("Test accuracy:", ann.evaluate(x_test, y_test, verbose=0)[1])
```

### 27.2 Convolutional neural network (CNN)

```python
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
x_train = (x_train / 255.0)[..., None]    # shape (N, 28, 28, 1)
x_test = (x_test / 255.0)[..., None]

cnn = keras.Sequential([
    layers.Input(shape=(28, 28, 1)),
    layers.Conv2D(32, kernel_size=5, activation="relu", padding="valid"),  # 28 -> 24
    layers.MaxPooling2D(pool_size=2),                                       # 24 -> 12
    layers.Conv2D(64, kernel_size=5, activation="relu", padding="valid"),  # 12 -> 8
    layers.MaxPooling2D(pool_size=2),                                       # 8 -> 4
    layers.Flatten(),                                                       # 4*4*64 = 1024
    layers.Dense(10, activation="softmax"),
])

cnn.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
cnn.fit(x_train, y_train, epochs=3, batch_size=64, validation_split=0.1)
```

> **Note on the output sizes:** each comment shows the shape after the layer. Check them with `cnn.summary()`.

### 27.3 Binary classification with sigmoid

```python
binary_output = layers.Dense(1, activation="sigmoid")
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
```

**Remember:** *Match the output layer and loss: sigmoid with binary cross-entropy, softmax with (sparse) categorical cross-entropy.*

---

## 28. Choosing the Right Setup (Checklist)

| Question | Typical choice |
|---|---|
| Hidden activation | ReLU (try leaky ReLU or ELU if neurons die) |
| Output (binary) | Sigmoid + binary cross-entropy |
| Output (multi-class) | Softmax + categorical or sparse categorical cross-entropy |
| Output (regression) | Linear + MSE (or MAE / Huber) |
| Optimizer | Adam, learning rate 0.001 |
| Weight init | He for ReLU, Xavier for sigmoid or tanh |
| Overfitting control | Dropout (0.2 to 0.5), more data, early stopping |
| Images | Normalize to 0 to 1, use CNN with ReLU and max pooling |

**Remember:** *Start with a standard setup, measure on validation data, then tune one thing at a time.*

---

## Summary Table

| Topic | One-line takeaway |
|---|---|
| AI, ML, DL | DL is a subset of ML that uses multi-layer neural networks |
| Perceptron | One neuron: weighted sum plus bias, then activation; linear classifier |
| Forward propagation | Multiply by weights, add bias, activate, layer by layer |
| Loss and cost | Loss is per example; cost is the average over the dataset |
| Backpropagation | Computes gradients backwards using the chain rule |
| Weight update | $w \leftarrow w - \eta \cdot \partial L / \partial w$ |
| Vanishing gradient | Sigmoid's slope is at most 0.25; deep stacks shrink the signal |
| Exploding gradient | Large weights make gradients blow up; use good init and clipping |
| ReLU | $\max(0, z)$; fixes vanishing gradients but can kill neurons |
| Softmax | Turns scores into probabilities that sum to 1 |
| MSE / MAE / Huber | Regression losses with different outlier behaviour |
| Cross-entropy | Classification losses; pair with sigmoid or softmax |
| SGD and mini-batch | Update with one example or a small batch |
| Momentum and Adam | Smooth the path; Adam is a strong default |
| Xavier and He | Initialization scaled to layer size |
| Dropout | Randomly disables neurons in training only |
| CNN | Shared filters find edges, then shapes, then objects |
| Convolution | Filter slides, multiplies, sums; output is a feature map |
| Padding and stride | Control output size; formula $\lfloor (n+2p-f)/s \rfloor + 1$ |
| Max pooling | Keeps the strongest response in each window |
| Flatten and dense | Turn feature maps into class probabilities |

### Where to Go Next

- **Recurrent neural networks (RNN, LSTM, GRU)** for sequences such as text and time series (see `../NLP/` for the text side).
- **Transfer learning** with pre-trained CNNs such as ResNet or VGG.
- **Object detection (YOLO)** and **image segmentation** for advanced computer vision.
- **Transformers and BERT** for modern NLP.
