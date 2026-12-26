# Bidirectional RNN — Architecture and In-Depth Intuition

A beginner-friendly guide to the **Bidirectional RNN** (and Bidirectional LSTM/GRU). It explains why a normal RNN cannot use words that come later in a sentence, how the bidirectional design reads the sequence in both directions, how its outputs are combined, which RNN types exist (one-to-one, one-to-many, many-to-one, many-to-many), and where bidirectional models should and should not be used. The language is simple, but the ideas are technical. It builds on `../simple RNN indepth intuition/` and `../LSTM and GRU indepth intuition/`.

**The one idea to hold onto:** A bidirectional RNN runs two RNNs over the same sequence, one left to right and one right to left. At each position, the output combines what came before and what comes after, so the prediction sees the full context.

> **Beginner tip:** A *forward* RNN reads "Krish eats ___" from left to right. A *backward* RNN reads "Bangalore in ___ eats Krish" from right to left. A *hidden state* is the network's memory at one position.

> **Source note:** The ideas come from the video transcripts in this series. The `Bidirectional` wrapper and its default `merge_mode="concat"` are checked against the latest Keras documentation. Where a transcript sentence is imprecise, this guide corrects it in a "Correction" note.

---

## 1. Why a Normal RNN Is Not Enough

Take the sentence: "Krish eats ___ in Bangalore." The missing word could be "dosa," which is common in Bangalore. A simple RNN (or LSTM, or GRU) reads words from left to right, so when it reaches the blank it knows "Krish eats" but has not seen "in Bangalore."

Now take "Krish eats ___ in Paris." The right answer changes to "pizza." The city at the end is the key clue, and a left-to-right model does not see it in time.

So for some tasks, the prediction depends on **future** context as well as past context.

**Remember:** *A unidirectional RNN predicts with past context only. If the answer depends on later words, it needs a second reader that goes backwards.*

> **In simple words:** A normal reader reads a sentence from the start and must guess the blank before reaching the end. A bidirectional reader also reads from the end, so the clue at the end is already known.

---

## 2. Types of RNN by Input and Output

| Type | Inputs | Outputs | Example |
|---|---|---|---|
| One-to-one | One | One | Classifying a single data point |
| One-to-many | One | Many | Image captioning: one image gives a sentence |
| Many-to-one | Many | One | Sentiment analysis: a review gives positive or negative |
| Many-to-many | Many | Many | Translation: English sentence gives French sentence |

Many-to-many comes in two forms:

- **Synchronized:** one output per input step (for example, named-entity tagging of each word).
- **Encoder-decoder:** the input and output lengths differ (for example, translation). See the encoder-decoder guide.

The bidirectional design mainly helps tasks where **every output can use the whole input sequence**, such as tagging, sentiment, and sentence classification.

> **Correction to the transcript:** the video's many-to-many examples mix two different things. Translation has different input and output lengths, so it is usually an encoder-decoder model, not a plain many-to-many RNN.

**Remember:** *Choose the RNN type by the shape of the input and output: how many items go in and how many come out.*

---

## 3. The Bidirectional Architecture

A bidirectional RNN has two separate RNN layers over the same input:

1. **Forward RNN:** reads $x_1, x_2, \dots, x_T$ and produces $\overrightarrow{h}_t$.
2. **Backward RNN:** reads $x_T, x_{T-1}, \dots, x_1$ and produces $\overleftarrow{h}_t$.

At each time step $t$, the two states are joined (concatenated):

$$h_t = \left[\overrightarrow{h}_t \,;\, \overleftarrow{h}_t\right]$$

The output is then computed from $h_t$:

$$\hat{y}_t = \text{softmax}\left(W_y h_t + b_y\right) \quad \text{or sigmoid for binary output}$$

The forward and backward RNNs have **their own weights**. They do not share parameters.

### Forward and backward equations (simple RNN form)

$$\overrightarrow{h}_t = \tanh\left(W_f x_t + U_f \overrightarrow{h}_{t-1} + b_f\right)$$

$$\overleftarrow{h}_t = \tanh\left(W_b x_t + U_b \overleftarrow{h}_{t+1} + b_b\right)$$

Notice the backward equation uses $\overleftarrow{h}_{t+1}$, the state from the **next** position, because the backward RNN has already read the later words.

**Image:** `images/bidirectional_rnn.svg` (below) shows the red forward row and the blue backward row over the same words.

![Bidirectional RNN: a forward row and a backward row over the same words, with the blank output using both](images/bidirectional_rnn.svg)

*Forward (red) reads left to right. Backward (blue) reads right to left, so "Bangalore" is read first. The output at the blank combines both directions.*

![Figure 1 of Bahdanau et al. 2014: bidirectional encoder states h_j (forward and backward) feeding an attention model](images/bahdanau_fig1_bidirectional_attention.png)

*Official paper figure: Bahdanau, Cho and Bengio (2014), "Neural Machine Translation by Jointly Learning to Align and Translate," Figure 1 (arXiv:1409.0473). The top row of each encoder box is the forward state, and the bottom row is the backward state. The two are joined to form each h_j.*

**Remember:** *Two RNNs read the same sequence in opposite directions. Their states are joined at each position.*

> **In simple words:** One reader goes forward through the book. Another reads it backward. At the blank, you take both notes and decide.

---

## 4. Worked Trace: "Krish eats ___ in Bangalore"

| Position $t$ | Word | Forward state uses | Backward state uses |
|---|---|---|---|
| 1 | Krish | nothing before (start) | everything after (eats ___ in Bangalore) |
| 2 | eats | Krish | ___ in Bangalore |
| 3 | ___ (blank) | Krish, eats | in, Bangalore |
| 4 | in | Krish, eats, ___ | Bangalore |
| 5 | Bangalore | everything before | nothing after (start of backward pass) |

At position 3, the joined state includes "Bangalore" through the backward RNN. That is how the model can predict "dosa" for Bangalore and "pizza" for Paris.

**Remember:** *The forward RNN gives the left context. The backward RNN gives the right context.*

---

## 5. Merging the Two Outputs

Keras combines the forward and backward outputs with `merge_mode`:

| Mode | Result size | Meaning |
|---|---|---|
| `"concat"` (default) | $2 \times$ units | Keep both vectors side by side |
| `"sum"` | units | Add the two vectors |
| `"mul"` | units | Multiply them point-wise |
| `"ave"` | units | Average them |
| `None` | list | Return both separately |

The default `"concat"` doubles the feature size, so the next layer must expect that bigger input.

> **Correction to the transcript:** the video says the two outputs are "combined" without naming the method. The usual default is concatenation, which keeps both directions' information intact.

**Remember:** *Concatenation is the default. It gives the next layer both directions at full strength.*

---

## 6. Bidirectional LSTM and GRU

The bidirectional idea works with any RNN cell. Replace the simple RNN cell with an LSTM or GRU cell to get a **Bidirectional LSTM** or **Bidirectional GRU**. The gates and memories from the LSTM and GRU guide apply to each direction separately.

This combines two strengths:

- gates keep **long-range memory** in each direction;
- the two directions give **both left and right context**.

### Parameter count

Each direction has its own weights, so the parameter count doubles. Using the Keras formulas from the LSTM guide, for 5 inputs and 3 units:

| Layer | Parameters |
|---|---|
| Forward LSTM(3) | 108 |
| Backward LSTM(3) | 108 |
| Total Bidirectional LSTM(3) | 216 |

With `merge_mode="concat"`, the output has 6 features per step, not 3.

**Remember:** *A bidirectional layer is two complete RNNs. Twice the parameters, twice the compute, and twice the output size with concatenation.*

---

## 7. When to Use It, and When Not To

**Use a bidirectional model when:**

- the whole input is available before you predict (classification, tagging, sentiment, named-entity recognition);
- the answer depends on words that come later;
- you can afford the extra compute.

**Do not use it when:**

- you must predict the next word while the sentence is still being typed (the future words do not exist yet), such as live text generation or streaming speech;
- the sequence is very long and compute is limited.

> **Important:** the bidirectional model in the video uses future words during training and inference. For a chatbot or auto-suggestion that must predict the next word as you type, the future is unknown. A unidirectional model (or a decoder-only language model) is correct there.

**Remember:** *Bidirectional is for "read everything, then decide." Generation must be left to right.*

---

## 8. Practical Keras Code

Keras wraps any RNN layer with `Bidirectional`. Its default `merge_mode` is `"concat"`.

```python
from tensorflow import keras
from tensorflow.keras import layers

model = keras.Sequential([
    layers.Input(shape=(None, 5)),                      # (timesteps, features); None = any length
    layers.Bidirectional(layers.LSTM(3, return_sequences=True)),   # output: (steps, 6)
    layers.Bidirectional(layers.LSTM(3)),               # output: (6,)  final summary
    layers.Dense(1, activation="sigmoid"),
])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.summary()
```

For a per-word output (tagging), keep `return_sequences=True` on the last bidirectional layer and use `Dense` with `TimeDistributed` or directly on the sequence output.

> **Note:** when stacking bidirectional layers, the first one must use `return_sequences=True` so the next layer receives a sequence, not a single vector.

**Remember:** *Use `Bidirectional(LSTM(units))`. Set `return_sequences=True` whenever another recurrent layer or a per-step output follows.*

---

## 9. Assignment from the Video

The video asks you to find the forward propagation equations for a bidirectional RNN in research papers, the same way we wrote them for simple RNN and LSTM.

Hints:

- Write one equation for the forward state and one for the backward state.
- Write how $h_t$ is formed (concatenation).
- Write the output equation for $\hat{y}_t$.
- Compare the backward equation's direction with the forward equation.

---

## 10. Corrections to the Transcript

- **Future words at generation time:** the video implies the bidirectional model is a general improvement. For next-word prediction or streaming, future words are not available, so it cannot be used directly.
- **Merging:** the video says the outputs are "combined" without the method. Keras uses concatenation by default.
- **Translation:** translation is usually an encoder-decoder task with different input and output lengths, not a plain many-to-many RNN.

---

## Summary Table

| Topic | One-line takeaway |
|---|---|
| Problem | Unidirectional RNNs cannot see words that come later |
| Forward RNN | Reads left to right, gives left context |
| Backward RNN | Reads right to left, gives right context |
| Joined state | $h_t = [\overrightarrow{h}_t ; \overleftarrow{h}_t]$ |
| Separate weights | Each direction has its own parameters |
| Merge modes | `concat` (default), `sum`, `mul`, `ave`, or `None` |
| Bidirectional LSTM/GRU | The same idea with gated cells in each direction |
| Parameters | Double a single LSTM (216 for LSTM(3) on 5 inputs) |
| RNN types | One-to-one, one-to-many, many-to-one, many-to-many |
| Not for generation | Future words are unknown while generating |

### Where to Go Next

- **Encoder-decoder (seq2seq)**: input and output of different lengths, used for translation.
- **Attention mechanism**: letting the decoder look at all encoder states.
- **Transformers**: self-attention without recurrence.
