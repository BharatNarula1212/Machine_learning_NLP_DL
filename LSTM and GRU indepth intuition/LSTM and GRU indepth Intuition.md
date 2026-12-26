# LSTM and GRU — In-Depth Intuition

A beginner-friendly guide to the two gated recurrent networks that fix the long-term memory problem of simple RNNs: the **LSTM** (Long Short-Term Memory) and the **GRU** (Gated Recurrent Unit). It explains why they are needed, what each gate does, how the cell state works, how these models are trained on a review example, the main variants (peephole and coupled forget-input gates), and how GRU simplifies LSTM. The language is simple, but the ideas are technical. It builds on `../simple RNN indepth intuition/` (RNN, BPTT, vanishing gradients) and `../Deep Learning/` (sigmoid, tanh, backpropagation).

**The one idea to hold onto:** An LSTM keeps a separate memory lane (the cell state) and uses three gates to decide what to erase, what to write, and what to show. A GRU does a similar job with fewer parts: one memory and two gates.

> **Beginner tip:** A *gate* is a sigmoid layer whose output is between 0 and 1. Multiplying by a gate means "keep this much." A value near 0 erases, near 1 keeps. *Point-wise* (element-wise) multiplication means multiplying matching positions of two vectors, not doing a matrix product.

> **Source note:** The ideas come from the video transcripts in this series. The LSTM and GRU layers are checked against the latest Keras documentation. Where a transcript sentence is imprecise or out of date, this guide corrects it in a "Correction" note.

---

## 1. Why LSTM? The Problem with Simple RNNs

A simple RNN carries memory in one hidden state. Over many steps, that memory is overwritten, and gradients from early words vanish during backpropagation.

Two examples from the video:

- **Short-term dependency:** "The color of the sky is ___." The answer (blue) depends on "sky" and "color," which are close together. A simple RNN handles this.
- **Long-term dependency:** "I grew up in India. ... I speak fluent ___." The answer (Hindi) depends on "India," which is far back. A simple RNN loses that context.

The vanishing gradient problem makes the early word's influence almost zero, so the weights do not learn that dependency.

**Remember:** *Simple RNNs forget words that are far back. LSTM and GRU keep a memory that survives many steps.*

> **In simple words:** A simple RNN is like a person with a very short memory who forgets the start of a story by the time they reach the end. LSTM and GRU are people who write key facts in a notebook.

---

## 2. Short-Term and Long-Term Memory

| Memory | What it stores | Where it lives in an LSTM | Where it lives in a GRU |
|---|---|---|---|
| Short-term | The current working context, used to make the output | Hidden state $h_t$ | Hidden state $h_t$ (same variable) |
| Long-term | Facts to keep for many steps | Cell state $c_t$ | Also in $h_t$ (GRU has no separate cell state) |

**Analogies from the video:**

- **Airport conveyor belt:** luggage (information) moves along the belt. Workers add bags and remove bags at the right stops. The belt is the cell state.
- **Library shelf:** you take a book off the shelf to revise it and put it back when you no longer need it.

**Remember:** *LSTM splits memory into a short-term output and a long-term memory lane. GRU merges them.*

---

## 3. The LSTM Cell at a Glance

The LSTM cell has three gates and a candidate:

| Part | Formula type | Job |
|---|---|---|
| Forget gate $f_t$ | sigmoid | Decide what to erase from the cell state |
| Input gate $i_t$ | sigmoid | Decide how much new information to write |
| Candidate $\tilde{c}_t$ | tanh | The new information that could be written |
| Output gate $o_t$ | sigmoid | Decide what part of the memory to reveal |

Inputs at each step: $x_t$ (the current word vector) and $h_{t-1}$ (the previous short-term output). These are **concatenated** (joined into one longer vector) before each gate.

![LSTM cell diagram: cell state highway, forget, input, candidate and output gates](images/lstm_cell.svg)

*The LSTM cell: the top line is the cell state $c_t$, the long-term memory. Gates decide what to erase (forget, x), what to add (input and candidate, +), and what to output (o_t times tanh of c_t).*

**Remember:** *The top line (cell state) is the memory highway. Three gates control it.*

---

## 4. The Forget Gate

### Equation

$$f_t = \sigma\left(W_f \,[h_{t-1}, x_t] + b_f\right)$$

The inputs are concatenated and multiplied by $W_f$, then a sigmoid makes each value between 0 and 1.

### What it does

The old memory $c_{t-1}$ is multiplied point-wise by $f_t$:

- $f_t = 0$: erase that memory position.
- $f_t = 1$: keep it fully.
- $0 < f_t < 1$: keep part of it.

### Worked example

Old cell state $c_{t-1} = (6, 8, 9)$ and forget gate $f_t = (0, 0.5, 1)$:

$$f_t \odot c_{t-1} = (0 \times 6,\; 0.5 \times 8,\; 1 \times 9) = (0, 4, 9)$$

The first memory is erased, the second is halved, and the third is kept.

<img src="images/forget_gate.png" alt="Bars: old memory (6, 8, 9) times forget gate (0, 0.5, 1) gives kept memory (0, 4, 9)" width="720">

*The forget gate multiplies each memory value: 0 erases it, 0.5 halves it, 1 keeps it.*

**Remember:** *The forget gate multiplies the old memory by values between 0 and 1.*

> **In simple words:** When the topic changes, the forget gate says, "throw away the old subject."

---

## 5. The Input Gate and Candidate Memory

### Equations

$$i_t = \sigma\left(W_i\,[h_{t-1}, x_t] + b_i\right)$$

$$\tilde{c}_t = \tanh\left(W_c\,[h_{t-1}, x_t] + b_c\right)$$

$$c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$$

- $\tilde{c}_t$ (candidate) is the new information, scaled to between -1 and 1 by tanh.
- $i_t$ decides how much of that candidate to write.
- The final update adds the written part to the part that survived the forget gate.

### Worked example

Keep all old memory ($f_t = 1$), with input gate $i_t = (1, 0, 1)$ and candidate $\tilde{c}_t = (0.4, 0.8, 0.6)$:

$$i_t \odot \tilde{c}_t = (0.4,\; 0,\; 0.6)$$

The first and third positions gain new information. The second position is blocked, so nothing is written there.

<img src="images/input_candidate.png" alt="Input gate times candidate gives the written values, which are added to the old cell state" width="820">

*The input gate filters the candidate; only the allowed part is added to the cell state.*

> **Note:** the transcript writes the input gate and the forget gate with the same W and b names for each, and calls the update "adding new information." The equation above is the standard form.

**Remember:** *The input gate decides what to write. The candidate says what the new content is. Their point-wise product is added to the cell state.*

> **In simple words:** The candidate is a draft note. The input gate decides which lines of the draft go into the notebook.

---

## 6. The Output Gate

### Equations

$$o_t = \sigma\left(W_o\,[h_{t-1}, x_t] + b_o\right)$$

$$h_t = o_t \odot \tanh(c_t)$$

- The cell state $c_t$ is squashed by tanh.
- The output gate decides which parts of that squashed memory to reveal as the short-term output $h_t$.
- $h_t$ is passed to the next step and used for the prediction.

**Remember:** *The output gate decides what the cell reveals now. The cell state keeps the full memory.*

> **In simple words:** The notebook (cell state) can be large. The output gate chooses which lines to read aloud right now.

---

## 7. The Full LSTM Equations

| Step | Equation |
|---|---|
| Forget gate | $f_t = \sigma(W_f [h_{t-1}, x_t] + b_f)$ |
| Input gate | $i_t = \sigma(W_i [h_{t-1}, x_t] + b_i)$ |
| Candidate | $\tilde{c}_t = \tanh(W_c [h_{t-1}, x_t] + b_c)$ |
| Cell state update | $c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$ |
| Output gate | $o_t = \sigma(W_o [h_{t-1}, x_t] + b_o)$ |
| Hidden state | $h_t = o_t \odot \tanh(c_t)$ |

Notation: $\sigma$ is sigmoid, $\odot$ is point-wise multiplication, and $[h_{t-1}, x_t]$ is concatenation.

> **Correction to the transcript:** the video says the forget, input, and output gates each have a weight, and then names "three important weights" as if the candidate had none. The candidate also has its own weight $W_c$ and bias $b_c$, so there are four weight groups in total.

---

## 8. Training an LSTM: A Review Example

The video trains an LSTM to predict whether a restaurant review is good (1) or bad (0). Here is the paragraph, simplified:

> "I went to the restaurant and ordered a burger. The burger looked tasty and crispy. But the burger is not good for health; it has a lot of fat and cholesterol. However, this burger was made with whey protein and only vegetables, so it was good."

Label: **1 (good)**.

### How the memory changes, word by word

The video turns each word into a small vector (in the example, 3 features tracking "good," "bad," and "healthy"). These are illustrative numbers, not real embeddings.

| Stage | What the memory learns | Forget/input action |
|---|---|---|
| "ordered a burger" | Nothing special yet | Keep memory as it is |
| "tasty and crispy" | "good" goes up | Input gate writes positive words |
| "not good for health" | "good" goes down, "bad" goes up | Forget gate removes the praise, input writes the warning |
| "a lot of fat and cholesterol" | "bad" grows | Input gate writes more negative context |
| "made with whey protein and only vegetables" | "good" and "healthy" rise again | Forget gate lets earlier negatives fade; input writes the positive reason |

At the end, the cell state holds the overall judgement, and the output gate reveals it for the final prediction $\hat{y}$.

<img src="images/review_memory.png" alt="Line chart of good, bad, and healthy memory values changing across the review" width="680">

*Illustrative values only: praise raises "good", the health warning lowers it and raises "bad", and the final positive reason lifts "good" and "healthy" again.*

### How the weights are learned

1. Run the forward pass through all words.
2. Compute the loss between $\hat{y}$ and the label (for example binary cross-entropy).
3. Backpropagate through time (BPTT) through all gates and the candidate.
4. Update $W_f, W_i, W_c, W_o$ and the biases.

Repeat until the loss stops falling.

> **Correction to the transcript:** the video says the first word does not matter at all once it passes through many gates. The forget gate can keep it nearly unchanged, so information can survive many steps. The aim of the gates is to let useful information flow, not to erase everything after a few words.

**Remember:** *Training adjusts the gate weights so that the memory keeps the facts that predict the label.*

> **In simple words:** The network learns, from many reviews, which parts of a sentence to write into its notebook and which to cross out.

---

## 9. Peephole Connections (Variant)

In the standard LSTM, the gates see only $h_{t-1}$ and $x_t$. The **peephole** variant (Gers and Schmidhuber, 2000) lets the gates also look at the cell state, so the gates can decide using the memory itself.

Modified equations (cell state added to the gate inputs):

$$f_t = \sigma(W_f [c_{t-1}, h_{t-1}, x_t] + b_f)$$

$$i_t = \sigma(W_i [c_{t-1}, h_{t-1}, x_t] + b_i)$$

$$o_t = \sigma(W_o [c_t, h_{t-1}, x_t] + b_o)$$

The output gate uses the new $c_t$ because it is computed after the cell update.

> **Correction to the transcript:** the video describes peephole connections as "letting the gates look at the cell state," which is correct. The name "pip hole" is spelled "peephole." The video's attribution to 2000 is correct.

<img src="images/peephole.png" alt="LSTM cell with peephole connections from the cell state c_t to the input, forget and output gates" width="620">

*Peephole LSTM (Wikimedia Commons, Peephole Long Short-Term Memory.svg): the arrows from the cell $c_t$ back to the input, forget, and output gates are the peepholes.*

**Remember:** *Peephole connections let gates read the cell state before deciding.*

---

## 10. Coupled Forget and Input Gates (Variant)

Instead of separate forget and input decisions, this variant couples them:

$$c_t = f_t \odot c_{t-1} + (1 - f_t) \odot \tilde{c}_t$$

So the input gate is $i_t = 1 - f_t$. The network writes new information only in the places where it erases old information. Where nothing is erased, nothing new is written.

<img src="images/cifg.png" alt="Forget gate values 0, 0.5, 1 and the matching input gate values 1, 0.5, 0" width="520">

*The input gate is simply $1 - f_t$: full erase means full write, full keep means no write.*

This reduces the number of gates and parameters, and it matches the idea "only input new values when you forget something older."

> **Correction to the transcript:** the video calls this variant "coupling forget and input gates." The usual name is **coupled input and forget gates (CIFG)**.

**Remember:** *In CIFG, writing and erasing are linked: new information is added exactly where old information is removed.*

---

## 11. The GRU (Gated Recurrent Unit)

The **GRU** was introduced by Cho et al. in 2014. It merges the cell state and hidden state into one memory $h_t$ and uses two gates instead of three.

### The GRU gates

| Part | Equation | Job |
|---|---|---|
| Update gate $z_t$ | $z_t = \sigma(W_z [h_{t-1}, x_t] + b_z)$ | Decide how much to replace the old memory |
| Reset gate $r_t$ | $r_t = \sigma(W_r [h_{t-1}, x_t] + b_r)$ | Decide how much old memory to use when building the candidate |
| Candidate $\tilde{h}_t$ | $\tilde{h}_t = \tanh(W [r_t \odot h_{t-1}, x_t] + b)$ | New content, based on the reset memory |
| New memory $h_t$ | $h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t$ | Blend of old memory and candidate |

The update gate does two jobs at once: $(1 - z_t)$ keeps the old memory, and $z_t$ writes the candidate. This is the same coupling idea as CIFG.

![GRU cell diagram: one memory highway with update gate, reset gate and candidate](images/gru_cell.svg)

*The GRU cell: one memory line $h_t$. The update gate z_t balances old memory against the candidate, and the reset gate r_t controls how much old memory feeds the candidate.*

### Worked reset example from the video

Old memory $h_{t-1} = (0.6, 0.5, 0.3, 0.9)$ and reset gate $r_t = (0.2, 0.4, 0.8, 0.2)$:

$$r_t \odot h_{t-1} = (0.12,\; 0.20,\; 0.24,\; 0.18)$$

The candidate sees only 20%, 40%, 80%, and 20% of each old memory value. This is how the reset gate "forgets" part of the past when the new word changes the topic.

**Remember:** *GRU uses one memory, an update gate to balance old and new, and a reset gate to limit the past used for the candidate.*

> **In simple words:** The GRU keeps one notebook. The update gate chooses between "keep the old page" and "write a new page," and the reset gate decides how much of the old page to read before writing.

---

## 12. LSTM vs. GRU

<img src="images/lstm_vs_gru.png" alt="LSTM unit with three gates above GRU unit with two gates" width="560">

*LSTM (top) and GRU (bottom) unrolled over time (Wikimedia Commons, Long Short-Term Memory.svg and Gated Recurrent Unit.svg). The GRU has one memory line and fewer gates.*

| Topic | LSTM | GRU |
|---|---|---|
| Memories | Cell state $c_t$ and hidden state $h_t$ | One hidden state $h_t$ |
| Gates | Forget, input, output | Update, reset |
| Introduced | Hochreiter and Schmidhuber, 1997 | Cho et al., 2014 |
| Parameters (Keras, input 5, units 3) | 108 | 90 |
| Speed | Slower | Faster (fewer parameters) |
| Long dependencies | Strong | Often similar; depends on task |
| Best when | Very long sequences and complex memory needs | Limited data or compute |

> **Corrections to the transcript:**
>
> - **History:** the video places LSTM in the 1970s and 1980s. The LSTM was introduced by Hochreiter and Schmidhuber in **1997**.
> - **Optimization claim:** the video says GRU's fewer weights make training better. Fewer parameters usually means faster training. Whether accuracy is better depends on the dataset, so test both.
> - **Name:** the video says "Koi et al." The correct authors are **Cho et al.**

**Remember:** *GRU is a simpler, faster gated RNN. LSTM has more control and is a safe default for hard long-range tasks.*

---

## 13. Practical Keras Code

Keras `LSTM` defaults: `activation="tanh"`, `recurrent_activation="sigmoid"`, `unit_forget_bias=True` (adds 1 to the forget bias at start). Keras `GRU` defaults: `activation="tanh"`, `recurrent_activation="sigmoid"`, `reset_after=True`.

```python
from tensorflow import keras
from tensorflow.keras import layers

# Input: sequences with 5 features per step (for example one-hot words)
lstm_model = keras.Sequential([
    layers.Input(shape=(None, 5)),
    layers.LSTM(3),                       # returns the final short-term output h_T
    layers.Dense(1, activation="sigmoid"),
])

gru_model = keras.Sequential([
    layers.Input(shape=(None, 5)),
    layers.GRU(3),
    layers.Dense(1, activation="sigmoid"),
])

lstm_model.summary()   # LSTM(3) = 108 params, + Dense = 112 total
gru_model.summary()    # GRU(3)  = 90 params,  + Dense = 94 total

lstm_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
```

Parameter formulas used in these numbers (with bias):

- Simple RNN: $u(i + u + 1)$, where $i$ is input size and $u$ is units. For $i = 5$, $u = 3$: 27.
- LSTM: $4u(i + u + 1)$, so 108.
- GRU with `reset_after=True`: $3u(i + u + 2)$, so 90.

> **Note:** the review example needs real tokenized data, padding, and usually an `Embedding` layer. Use `return_sequences=True` if you need an output at every step.

**Remember:** *LSTM has four weight groups (forget, input, candidate, output). GRU has three (update, reset, candidate).*

---

## 14. Diagram Sources

All diagrams are in the `images/` folder and placed in the sections shown.

| Diagram | File name | Section | Source |
|---|---|---|---|
| Forget gate bars | `forget_gate.png` | 4 | Generated for this guide |
| Input gate and candidate | `input_candidate.png` | 5 | Generated for this guide |
| Peephole connections | `peephole.png` | 9 | Wikimedia Commons (Peephole Long Short-Term Memory.svg) |
| Coupled forget and input gate | `cifg.png` | 10 | Generated for this guide |
| Review example memory values | `review_memory.png` | 8 | Generated (illustrative values) |
| LSTM and GRU side by side | `lstm_vs_gru.png` | 12 | Wikimedia Commons (Long Short-Term Memory.svg, Gated Recurrent Unit.svg), combined |

---

## Summary Table

| Topic | One-line takeaway |
|---|---|
| Problem | Simple RNNs lose long-range context due to vanishing gradients |
| Cell state $c_t$ | Long-term memory highway in LSTM |
| Hidden state $h_t$ | Short-term output sent to the next step |
| Forget gate | Multiplies old memory by 0 to 1 to erase or keep |
| Input gate + candidate | Writes new information into the cell state |
| Output gate | Decides what part of the cell to reveal as $h_t$ |
| Peephole | Gates also read the cell state |
| Coupled (CIFG) | Writing is tied to erasing: $i_t = 1 - f_t$ |
| GRU | One memory with update and reset gates |
| Update gate $z_t$ | Balances old memory $(1 - z_t)$ and candidate $z_t$ |
| Reset gate $r_t$ | Limits how much old memory feeds the candidate |
| Parameters | LSTM 108, GRU 90, Simple RNN 27 (input 5, units 3) |

### Where to Go Next

- **Bidirectional RNN**: read the sequence in both directions.
- **Encoder-decoder models**: sequence-to-sequence tasks such as translation.
- **Self-attention and Transformers**: replacing recurrence with attention, the basis of modern LLMs.
