# Simple RNN — In-Depth Intuition

A beginner-friendly guide to the **Recurrent Neural Network (RNN)**: why normal neural networks struggle with sequences, how an RNN keeps a memory of earlier words, how forward and backward propagation work "through time," and why simple RNNs forget long-range context (the vanishing gradient problem). The language is simple, but the ideas are technical. It builds on `../Deep Learning/` (perceptron, backpropagation, activations, vanishing gradients) and `../NLP/` (tokenization, one-hot encoding, Bag of Words, Word2Vec).

**The one idea to hold onto:** An RNN reads a sequence one item at a time, and at each step it combines the new item with a memory (the hidden state) of everything it has read so far. The same weights are reused at every step.

> **Beginner tip:** A *sequence* is data where order matters, such as a sentence, a chat, or monthly sales. A *hidden state* is the network's running memory. An *epoch* is one full pass through the training data.

> **Source note:** The ideas come from the video transcripts in this series. The Keras `SimpleRNN` layer is checked against the latest official documentation. Where a transcript sentence is imprecise, this guide corrects it in a "Correction" note.

---

## 1. NLP in Deep Learning: Why Sequences Matter

In machine learning NLP we turned text into vectors with **one-hot encoding**, **Bag of Words**, **TF-IDF**, **Word2Vec**, and **Average Word2Vec**, then trained classifiers. Those methods mostly ignore **word order**.

Text is **sequential data**: the meaning depends on the order.

> "The food is good." and "Good, the food is." use the same words, but the meaning of each sentence depends on the order in which the words appear.

Other sequential data:

| Application | What the sequence is | What we predict |
|---|---|---|
| Text generation | Words so far | The next word ("I like to play ___") |
| Chatbot | The user's question | The answer |
| Language translation | English words | French words |
| Auto-suggestion (Gmail, LinkedIn) | Text typed so far | Likely next words |
| Sales forecasting | Past sales by date | Future sales |
| Sentiment analysis | Words of a review | Positive or negative |

**Tabular data** (house size, rooms, price) is different. The order of columns and rows does not change the meaning, so a normal ANN can handle it.

**Remember:** *Tabular data is a set of features. Sequential data is a series of items where the order carries meaning.*

> **In simple words:** A spreadsheet row can be shuffled without changing the house. A sentence cannot be shuffled without changing what it says.

---

## 2. Why a Normal ANN Is Not Enough for Sequences

Suppose we use a bag-of-words style vector for "the food is good." Three problems appear:

1. **Order is lost.** Once the words become a vector of counts, "food good" and "good food" look the same.
2. **All words go in at once.** An ANN takes a fixed-size input in one step. A sentence of 4 words and one of 40 words need different input sizes, and a long sentence squeezed into one input loses detail.
3. **Context is not carried forward.** Each word should be read in the light of the previous words, and a plain ANN has no built-in way to do that.

The fix: read **one word per time step**, and carry a **memory** from each step to the next. That is what an RNN does.

**Remember:** *Sequences need one item per time step, plus a memory that carries context forward.*

> **In simple words:** Reading a sentence all at once in one glance misses the story. An RNN reads word by word and remembers what came before.

---

## 3. RNN Architecture

### 3.1 The feedback loop

A simple RNN has the usual parts (input, hidden layer, output) and one extra element: a **feedback loop**. The hidden layer's output at one time step is fed back into the hidden layer at the next time step.

Each hidden neuron receives:

- the **current input** $x_t$ (the current word, as a vector);
- the **previous hidden state** $h_{t-1}$ (the memory from the last step).

### 3.2 Folded and unfolded views

- **Folded:** one box with a loop (see the diagram below).
- **Unfolded:** the same box copied once per time step. The copies share the same weights. Unfolding makes backpropagation possible.

![Simple RNN folded view with a feedback loop](images/rnn_folded.svg)

*Folded view: the hidden layer feeds its output back into itself. The loop is labelled W_hh.*

![Simple RNN unrolled over four time steps for "the food is good"](images/rnn_unrolled.svg)

*Unrolled view: one copy of the cell per word. The same W_hh weights connect each step to the next. The final hidden state goes to the output.*

### 3.3 ANN vs. RNN

![ANN (whole input at once) next to an RNN (one item per step, with a loop)](images/ann_vs_rnn.png)

*Left: a feed-forward ANN (Wikimedia Commons, Feed forward neural net.gif). Right: an RNN folded and unfolded over time (Wikimedia Commons, Recurrent neural network unfold.svg).*

| Topic | ANN | Simple RNN |
|---|---|---|
| Input | Whole input at once | One item per time step |
| Memory of earlier inputs | None | Hidden state carries it forward |
| Weights | Different in every layer | Same weights reused at every step |
| Best for | Tabular data, images (flattened) | Sequences (text, time series) |
| Output | Usually one prediction | One per step, or one at the end |

**Remember:** *An RNN is an ANN with a loop. The loop gives it memory, and the same weights are reused at each step.*

> **In simple words:** An ANN is a row of workers who each see the full job at once. An RNN is one worker who reads the job line by line and keeps notes.

---

## 4. Building the Input: One-Hot Vectors for Words

Use a small example: "the food is good" with vocabulary `{the, food, is, good, bad}`. Each word becomes a one-hot vector of length 5 (one column per vocabulary word). The transcript drops "is" as a stop word, so this guide keeps it for clarity.

| Word | One-hot vector |
|---|---|
| the | 1 0 0 0 0 |
| food | 0 1 0 0 0 |
| is | 0 0 1 0 0 |
| good | 0 0 0 1 0 |

So the input at each step is a vector of size 5. The sentence has 4 steps, so the input has shape $4 \times 5$.

![One-hot vector table for the sentence "the food is good"](images/one_hot_sentence.png)

*Each row is one time step. Exactly one 1 marks the word at that step.*

> **Note:** one-hot vectors are used here because they are simple. In practice, learned **embeddings** (dense vectors) are used more often, and they make the input much smaller.

**Remember:** *Each time step gets one word's vector. The sentence is a sequence of those vectors.*

---

## 5. Forward Propagation Through Time

### 5.1 The equations

Let $x_t$ be the input at time $t$, $h_t$ the hidden state, and $y$ the final output. Weights:

- $W_x$: input to hidden;
- $W_h$: hidden to hidden (the feedback loop);
- $W_y$: hidden to output;
- $b_h$, $b_y$: biases.

At each time step:

$$h_t = \tanh\left(W_x x_t + W_h h_{t-1} + b_h\right)$$

- $h_0$ (the first memory) is usually initialized to zeros.

After the last step $T$, the output for binary classification is:

$$\hat{y} = \sigma\left(W_y h_T + b_y\right)$$

For multi-class output, use softmax instead of sigmoid.

> **Correction to the transcript:** the video uses an activation on every hidden neuron and describes it generically as "f." In a simple RNN the usual choice is **tanh** for the hidden state. Sigmoid or softmax is used only at the output.

![Forward propagation flow chart: start with h_0, loop over words, then output and loss](images/forward_propagation.svg)

*Forward flow chart: each word updates the memory, the loop runs once per word, and only the final memory h_T is used for the prediction.*

<img src="images/rnn_unfold_wiki.png" alt="RNN folded and unfolded over time: x goes through U into h, h feeds itself through V, and h goes through W to the output o" width="760">

*Forward pass on the unfolded RNN (Wikimedia Commons, Recurrent neural network unfold.svg). Match the letters to this guide's names: $x$ = input $x_t$, $U$ = $W_x$, $h$ = hidden state $h_t$, $V$ = $W_h$ (the loop carrying memory to the next step), $W$ = $W_y$, and $o$ = output. Information flows left to right, one step per word.*

### 5.2 Step by step for "the food is good"

| Time step | Input | What happens |
|---|---|---|
| $t = 1$ | "the" | $h_1 = \tanh(W_x x_1 + W_h h_0 + b_h)$; $h_0$ is zeros |
| $t = 2$ | "food" | $h_2 = \tanh(W_x x_2 + W_h h_1 + b_h)$; now includes "the" |
| $t = 3$ | "is" | $h_3 = \tanh(W_x x_3 + W_h h_2 + b_h)$; includes "the food" |
| $t = 4$ | "good" | $h_4 = \tanh(W_x x_4 + W_h h_3 + b_h)$; includes the whole sentence |
| End | | $\hat{y} = \sigma(W_y h_4 + b_y)$ |

At $t = 4$ the hidden state holds a summary of all four words. That is how the RNN uses context.

### 5.3 How many trainable parameters?

With 5 inputs and 3 hidden neurons (the transcript's example):

| Part | Shape | Count |
|---|---|---|
| Input to hidden, $W_x$ | 5 × 3 | 15 |
| Hidden to hidden, $W_h$ | 3 × 3 | 9 |
| Hidden bias, $b_h$ | 3 | 3 |
| Hidden to output, $W_y$ | 3 × 1 | 3 |
| Output bias, $b_y$ | 1 | 1 |
| **Total** | | **31** |

The same count is produced by Keras: `SimpleRNN(3)` on 5 inputs has $3 \times (5 + 3) + 3 = 27$ parameters, and the output `Dense(1)` adds $3 + 1 = 4$, for 31.

**Remember:** *The hidden state is updated at every step with the same weights. The final state gives the prediction.*

> **In simple words:** At each word, the RNN mixes the new word with its current memory, squeezes the result through tanh, and keeps the new memory for the next word.

---

## 6. Backward Propagation Through Time (BPTT)

After the forward pass we compute a loss, for example $L = (y - \hat{y})^2$ or binary cross-entropy. We want to update three weight groups: $W_y$, $W_h$, and $W_x$.

### 6.1 The idea

Because the same $W_h$ and $W_x$ are used at every time step, the gradient for each of them is the **sum of contributions from every time step**. The chain rule runs backwards through the unrolled network. This is called **Backpropagation Through Time (BPTT)**.

![Backward propagation through time flow chart: from the loss back to each word, then one update](images/backward_propagation.svg)

*Backward flow chart: the gradient starts at the loss and walks back through each word. Gradients for the shared weights are added up, and the weights are updated once at the end.*

<img src="images/unfold_through_time.png" alt="A recurrent cell with a feedback loop unfolded through time into copies f1, f2, f3" width="760">

*Why BPTT works (Wikimedia Commons, Unfold through time.png): the looped cell (top) is unfolded into one copy per time step (bottom). Because the copies share the same weights, the gradient is passed backwards through each copy, right to left, and the contributions to the shared weights are summed.*

### 6.2 The update rule

Gradients are computed over the whole sequence first, then each weight is updated once:

$$W_h \leftarrow W_h - \eta \cdot \frac{\partial L}{\partial W_h}, \qquad \frac{\partial L}{\partial W_h} = \sum_{t=1}^{T} \frac{\partial L}{\partial h_T} \cdot \frac{\partial h_T}{\partial h_t} \cdot \frac{\partial h_t}{\partial W_h}$$

The same pattern applies to $W_x$ and $W_y$.

> **Correction to the transcript:** the video describes computing and applying the update separately for each time step. In standard BPTT, gradients are accumulated across all time steps and the weights are updated **once** per training pass (per batch). The chain-rule terms the video writes for $t = 1, 2, 3$ are exactly the parts of that sum.

**Remember:** *BPTT sums the gradient for each shared weight across all time steps, then updates the weights once.*

> **In simple words:** To learn from the mistake at the end, the network walks back through every word and asks, "how much did each step contribute?" Then it adjusts the shared weights using the total.

---

## 7. The Problem: Short-Term vs. Long-Term Dependencies

### 7.1 Short-term dependency

In "I like to play ___", the next word depends on nearby words such as "play." A simple RNN handles this well.

### 7.2 Long-term dependency

In a longer sentence such as:

> "Hey, my name is Krish. I like sports, like cricket and volleyball. I also like to make ___."

the missing word may depend on "sports" many steps earlier. For a long sentence, the update for the first word passes through many steps of multiplication before it reaches the final loss. Simple RNNs struggle to carry that information across many steps.

![Long sentence with "sports" and the blank to fill 12 steps apart](images/long_dependency.png)

*The word that matters ("sports") is 12 steps before the blank. A simple RNN has to carry it through every step in between.*

**Remember:** *Simple RNNs handle short-range context. Long-range context is hard to learn.*

---

## 8. Vanishing Gradient Problem in RNNs

### 8.1 Why it happens

The gradient for an early time step includes a product of many factors, one for each step between that time and the end:

$$\frac{\partial h_T}{\partial h_t} = \prod_{k=t+1}^{T} \frac{\partial h_k}{\partial h_{k-1}}, \qquad \frac{\partial h_k}{\partial h_{k-1}} \propto W_h \cdot \tanh'(\cdot)$$

- The derivative of $\tanh$ is at most 1, and is often much smaller.
- Multiplying many numbers smaller than 1 gives a tiny result.
- So the gradient from early words becomes almost zero, and their weights barely change.

![Contribution of each time step to the gradient, showing recent words dominate](images/vanishing_gradient.svg)

*Illustration only: the earlier a word is, the smaller its contribution to the update.*

![Chain of hidden states with a factor of 0.25 at each step going backwards](images/gradient_chain.png)

*Illustration only: each step back multiplies the gradient by a small factor (0.25 here). After 4 steps it is about 0.004 of the original.*

> **Correction to the transcript:** the video stresses the sigmoid derivative (at most 0.25) as the main cause. In the RNN hidden state, the activation is usually tanh, whose derivative is at most 1, so the shrinking comes mainly from repeated multiplication by $W_h$ and the tanh derivatives. Sigmoid's small derivative makes the problem worse, which is why the transcript's point is still useful.

### 8.2 Exploding gradients

The opposite can happen. If the values in $W_h$ are large, the product grows very fast and updates become huge and unstable.

**Fixes:** gradient clipping (cap the gradient norm), careful initialization, and smaller learning rates.

### 8.3 Why ReLU is not a clean fix

The transcript suggests ReLU or leaky ReLU because their derivative is 1 on the positive side. In an RNN the same $W_h$ is multiplied at every step, so ReLU can still cause exploding values, and its dead-neuron issue remains. ReLU is used in some RNN designs, but it is not the standard solution.

### 8.4 The real fix: gates

**LSTM** and **GRU** add gates that control what to keep and what to forget. They give the network a path where gradients can flow across many steps. They are covered in the next topics.

**Remember:** *In a simple RNN, the early words are forgotten because their learning signal shrinks step by step. Gated RNNs (LSTM, GRU) are designed to fix this.*

> **In simple words:** A simple RNN is like a long game of telephone. By the time the message reaches the end, the first words are faint. Gated RNNs add a notebook that keeps important words clear.

---

## 9. Practical Simple RNN with Keras

The Keras `SimpleRNN` layer defaults (from the official docs): `activation="tanh"`, `kernel_initializer="glorot_uniform"` for input weights, `recurrent_initializer="orthogonal"` for the feedback weights, `bias_initializer="zeros"`, and `return_sequences=False` (only the last output is returned).

```python
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

# 1) Build a many-to-one model: sequence in, one prediction out
model = keras.Sequential([
    layers.Input(shape=(None, 5)),     # (timesteps, one-hot size 5); None = any length
    layers.SimpleRNN(3),               # 3 hidden units; returns the final hidden state
    layers.Dense(1, activation="sigmoid"),
])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.summary()                        # total params: 27 (RNN) + 4 (Dense) = 31

# 2) Dummy data: 2 sentences, 4 words each, one-hot vectors of size 5
X = np.zeros((2, 4, 5), dtype="float32")
X[0, 0, 0] = 1  # "the"
X[0, 1, 1] = 1  # "food"
X[0, 2, 2] = 1  # "is"
X[0, 3, 3] = 1  # "good"
X[1, 0, 0] = 1
X[1, 1, 1] = 1
X[1, 2, 2] = 1
X[1, 3, 4] = 1  # "bad"
y = np.array([1, 0])

model.fit(X, y, epochs=20, verbose=0)
print(model.predict(X))
```

> **Note on the sample data:** the arrays are tiny and only for showing shapes. Real text needs tokenization, padding, and usually learned embeddings (`layers.Embedding`) instead of one-hot vectors.

For a sequence-to-sequence output (one prediction per step), set `return_sequences=True`.

**Remember:** *Use `SimpleRNN(units)` for the hidden size; `return_sequences` decides whether you get every step or only the last.*

---

## 10. Diagram Sources

All diagrams are now in the `images/` folder and placed in the sections below.

| Diagram | File name | Section | Source |
|---|---|---|---|
| ANN vs RNN side by side | `ann_vs_rnn.png` | 3.3 | Wikimedia Commons (Feed forward neural net.gif and Recurrent neural network unfold.svg), combined |
| One-hot vectors for "the food is good" | `one_hot_sentence.png` | 4 | Generated for this guide |
| Long sentence with a distant dependency | `long_dependency.png` | 7.2 | Generated for this guide |
| Gradient product chain | `gradient_chain.png` | 8.1 | Generated for this guide |


---

## Summary Table

| Topic | One-line takeaway |
|---|---|
| Sequential data | Order matters; text, chat, translation, and time series |
| Why ANN fails | Loses order, needs fixed input, has no memory across steps |
| RNN | Reads one item per time step, with a feedback loop (hidden state) |
| Shared weights | $W_x$, $W_h$, $W_y$ are reused at every step |
| Hidden state | $h_t = \tanh(W_x x_t + W_h h_{t-1} + b_h)$ |
| Output | $\hat{y} = \sigma(W_y h_T + b_y)$ for binary; softmax for multi-class |
| Parameters (example) | 31 for 5 inputs, 3 hidden units, 1 output |
| BPTT | Sum gradients over time steps, then update once |
| Short vs long dependency | Simple RNN handles nearby words; long-range context is hard |
| Vanishing gradient | Repeated small factors make early-step gradients vanish |
| Exploding gradient | Large repeated factors make updates explode; clip gradients |
| Fix | LSTM and GRU gates (next topics) |

### Where to Go Next

- **LSTM RNN**: forget, input, and output gates for long-term memory.
- **GRU**: a lighter gated RNN with fewer parameters.
- **Bidirectional RNN**: read the sequence forwards and backwards.
- **Encoder-decoder, self-attention, and Transformers**: the path to modern LLMs.
