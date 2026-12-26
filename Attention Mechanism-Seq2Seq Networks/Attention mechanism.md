# Attention Mechanism in Seq2Seq Networks — In-Depth Architecture

A beginner-friendly guide to the **attention mechanism** added to the encoder-decoder (seq2seq) model. It explains the bottleneck that attention solves, the three steps of attention (alignment scores, attention weights, context vector), how the decoder computes a new context at every output step, a worked numeric example, the difference from the simpler Keras `AdditiveAttention` layer, and why attention is the foundation of Transformers. The language is simple, but the ideas are technical. It builds on `../Encoder Decoder sequence to sequence architecture/` and `../Bidirectional RNN architecture and indepth intuition/`.

**The one idea to hold onto:** Instead of forcing the decoder to use one summary vector, keep every encoder state. At each output step, the decoder asks, "which input words matter right now?", gives each word a weight, and builds a fresh context from the weighted words.

> **Beginner tip:** An *alignment score* measures how well an input word matches what the decoder needs now. An *attention weight* is that score turned into a probability (values add to 1). A *context vector* at a step is the weighted average of the encoder states.

> **Source note:** The main idea follows Bahdanau, Cho and Bengio, "Neural Machine Translation by Jointly Learning to Align and Translate" (2014, ICLR 2015). The Keras `AdditiveAttention` layer is checked against the latest documentation. Where a transcript sentence is imprecise or incorrect, this guide corrects it in a "Correction" note.

---

## 1. The Problem: One Context Vector Is Not Enough

In the encoder-decoder model, the decoder sees only one context vector for the whole input. For long sentences, the BLEU score drops because that vector cannot hold every detail.

The fix from the paper:

1. **Keep all encoder states** (one per input word), not just the last one.
2. **Let the decoder choose** which encoder states to focus on at each output step.

**Remember:** *Attention replaces "one summary for everything" with "a fresh, focused summary for each output word."*

> **In simple words:** Instead of one summary note for a whole book, the reader can look back at any page, as often as needed, for each sentence they write.

---

## 2. The Encoder: Bidirectional Context

The encoder is a **bidirectional LSTM**. For each input word $j$ it produces one state $h_j$ that contains:

- left context (from the forward direction);
- right context (from the backward direction).

So $h_j$ knows about words before and after word $j$. This is covered in the bidirectional guide.

Encoder outputs: $h_1, h_2, \dots, h_T$ (one per input word).

> **Note:** the transcript's encoder diagram uses these $h$ states for the attention, instead of only the final state.

**Remember:** *Each encoder state $h_j$ describes one input word in context.*

---

## 3. The Decoder: Previous State and Previous Word

At output step $i$, the decoder has:

- its previous state $s_{i-1}$ (what it has said so far);
- the previous output word $y_{i-1}$ (its last word).

The decoder uses these together with a new context $c_i$ to produce $s_i$ and the next word $y_i$.

**Remember:** *The decoder asks the encoder a new question at each step, based on what it has written so far.*

---

## 4. The Three Steps of Attention

At each decoder step $i$, the model does three things.

### Step 1: Alignment score $e_{ij}$

For each encoder state $h_j$, compute how well it matches the decoder's need. The paper uses a small feed-forward network:

$$e_{ij} = a\left(s_{i-1}, h_j\right) = v_a^{\top} \tanh\left(W_a s_{i-1} + U_a h_j\right)$$

- $W_a$, $U_a$, and $v_a$ are learned.
- The score is high when $h_j$ is relevant to $s_{i-1}$.

### Step 2: Attention weights $\alpha_{ij}$

Turn the scores into probabilities with softmax over $j$:

$$\alpha_{ij} = \frac{\exp(e_{ij})}{\sum_{k=1}^{T} \exp(e_{ik})}$$

The weights are between 0 and 1 and add up to 1 for each $i$.

### Step 3: Context vector $c_i$

Take the weighted sum of all encoder states:

$$c_i = \sum_{j=1}^{T} \alpha_{ij}\, h_j$$

This $c_i$ is recomputed for every output word.

![Attention flow chart: previous decoder state and encoder states give scores, softmax gives weights, weighted sum gives the context](images/attention_steps.svg)

*At each decoder step, scores are computed from $s_{i-1}$ and each $h_j$. Softmax turns them into weights, and the weighted sum is the new context $c_i$. The new state $s_i$ feeds the next step.*

![Figure 1 of Bahdanau et al. 2014: the attention model with a bidirectional encoder, alignment weights a_t,j and the context from all h_j](images/bahdanau_fig1_bidirectional_attention.png)

*Official paper figure: Bahdanau, Cho and Bengio (2014), Figure 1 (arXiv:1409.0473). The bidirectional encoder states h_j feed the alignment weights a_t,j, which are combined into the context that the decoder state s_t uses.*

**Remember:** *Score, normalize, average: the three steps that build a new context for every output word.*

> **Correction to the transcript:** the video describes the decoder "removing the line from $s_0$" and passing $s_1$ instead. The clean rule is: at step $i$, compute $c_i$ from $s_{i-1}$ and all $h_j$. Then feed $c_i$, $y_{i-1}$, and $s_{i-1}$ into the decoder to get $s_i$ and $y_i$.

> **Correction to the transcript:** the video's notation $A_{11}, A_{12}, A_{13}$ is the attention weight $\alpha_{ij}$ (with $i$ the output step and $j$ the input word).

---

## 5. Worked Numeric Example

Suppose the encoder has 3 states, $h_1 = (1, 0)$, $h_2 = (0, 1)$, and $h_3 = (1, 1)$. At one decoder step, the alignment scores are $e = (0.5, 2.0, 0.1)$.

**Softmax of the scores:**

$$\exp(0.5) = 1.649, \quad \exp(2.0) = 7.389, \quad \exp(0.1) = 1.105, \quad \text{sum} = 10.143$$

$$\alpha = (0.163,\; 0.729,\; 0.109)$$

**Context vector:**

$$c_i = 0.163(1,0) + 0.729(0,1) + 0.109(1,1) = (0.272,\; 0.838)$$

The decoder mainly looks at $h_2$ (weight 0.729), the word with the highest score. The weighted sum is pulled toward $h_2$ but still includes the other words.

**Remember:** *Higher score, larger weight, larger share of the context.*

---

## 6. Using the Context in the Decoder

At each step the decoder combines:

- the previous output word $y_{i-1}$;
- the new context $c_i$;
- the previous decoder state $s_{i-1}$.

It produces the new state $s_i$ and the output distribution:

$$s_i = f\left(s_{i-1},\, y_{i-1},\, c_i\right)$$

$$p(y_i \mid y_{<i}, x) = \text{softmax}\left(g\left(s_i, y_{i-1}, c_i\right)\right)$$

The decoder still produces one word at a time, and it still uses teacher forcing during training and its own predictions at inference, as in the encoder-decoder guide.

**Remember:** *Each step: score the inputs, build a new context, update the decoder state, predict the next word.*

---

## 7. Why It Works on Long Sentences

With attention, the path from any input word to the output is short: the decoder can read $h_j$ directly through $\alpha_{ij}$. Early words are not forced through many steps to be remembered. The BLEU score stays steady as sentence length grows, which the paper reports on long sentences.

> **Note:** the transcript's remark that BLEU "remained almost constant" applies to the paper's experiments. The exact numbers depend on the dataset and model size.

**Remember:** *Attention gives every input word a direct line to the decoder, so length matters less.*

---

## 8. Attention Weights as a Picture

The weights $\alpha_{ij}$ form a matrix: one row per output word, one column per input word. Plotting this matrix shows the **alignment**. For example, in translation the French word for "up" aligns with the English word "up."

> **Illustration:** in the diagram below, "gracias" mostly attends to "what's up" (weight 0.7). These numbers are illustrative, not from a trained model.

![Attention weights: the output word looks mostly at one input word, weights 0.1, 0.7, 0.2](images/attention_alignment.svg)

*Thicker arrow means a larger attention weight. The weights add to 1.*

![Figure 3 of Bahdanau et al. 2014: four sample alignment matrices from English-French translation](images/bahdanau_fig3_alignments.png)

*Official paper figure: Bahdanau, Cho and Bengio (2014), Figure 3 (arXiv:1409.0473). Each grid is an alignment matrix. The x-axis is the source sentence and the y-axis is the generated translation. A bright cell means a large attention weight. Most bright cells lie along the diagonal, so the model translates in roughly the same word order, but it can jump when the grammar changes, such as "European Economic Area" and "zone économique européenne".*

**Remember:** *Plot the attention weights to see which input words the model used for each output word.*

---

## 9. Attention in Keras

Keras provides `AdditiveAttention` (Bahdanau-style) and `Attention` (Luong dot-product style). The layer takes a query (decoder states) and a value (encoder states) and returns the context for each query step.

```python
from tensorflow import keras
from tensorflow.keras import layers

enc_in = keras.Input(shape=(None, 32))     # encoder input features
dec_in = keras.Input(shape=(None, 32))     # decoder input features

# Encoder: bidirectional LSTM gives 2 * 64 = 128 features per step
enc_out = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(enc_in)

# Decoder: LSTM with 128 units so its size matches the encoder output
dec_out = layers.LSTM(128, return_sequences=True)(dec_in)

# Attention: query = decoder states, value = encoder states
context = layers.AdditiveAttention()([dec_out, enc_out])

# Combine the decoder state and its context, then predict each word
merged = layers.Concatenate()([dec_out, context])
out = layers.Dense(1000, activation="softmax")(merged)

model = keras.Model([enc_in, dec_in], out)
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
```

> **Correction to the transcript and to the common description:** the Keras `AdditiveAttention` layer computes scores as `reduce_sum(tanh(query + key))`, with a simple scale. The original Bahdanau score uses learned matrices $W_a$, $U_a$ and a vector $v_a$. To match the paper more closely, you would project the query and value with `Dense` layers before the attention layer. The idea (score, softmax, weighted sum) is the same.

> **Dimension rule:** `AdditiveAttention` adds the query and value, so their feature sizes must match. Here both are 128.

**Remember:** *Query is what the decoder needs now. Value is what the encoder has. Attention returns the matching context.*

---

## 10. Corrections to the Transcript

- **Authors:** the video credits Yoshua Bengio. The 2014 paper is by Dzmitry Bahdanau, Kyunghyun Cho and Yoshua Bengio. The video's name spelling is not reliable, so check the paper.
- **Typo:** "gaseous" in the earlier video should be "gracias."
- **Decoder update:** the decoder does not remove a line from $s_0$. It computes a new context $c_i$ at each step, as described in Section 4.
- **Transformers:** the video calls attention "the base of Transformers." Transformers use **self-attention** with scaled dot-product scores and no recurrence. They build on the same score-weight-sum idea, but with queries, keys and values all taken from the same sequence.
- **BLEU claim:** the constant BLEU result on long sentences is from the paper's experiments. It is not a universal guarantee.

---

## Summary Table

| Topic | One-line takeaway |
|---|---|
| Bottleneck | One context vector cannot hold long sentences well |
| Encoder states $h_j$ | Keep all of them, one per input word, bidirectional |
| Alignment score $e_{ij}$ | How well input $j$ matches decoder step $i$ |
| Attention weight $\alpha_{ij}$ | Softmax of scores; sums to 1 over $j$ |
| Context $c_i$ | Weighted sum of encoder states, recomputed each step |
| Decoder step | Uses $s_{i-1}$, $y_{i-1}$ and $c_i$ to produce $s_i$ and $y_i$ |
| Alignment matrix | Plot of $\alpha_{ij}$ showing which words the model uses |
| Keras | `AdditiveAttention` takes query (decoder) and value (encoder) |
| Transformers | Built on self-attention, the same score-weight-sum idea |

### Where to Go Next

- **Self-attention**: queries, keys and values from the same sequence.
- **Transformers**: multi-head attention, positional encoding, and the architecture behind modern LLMs.
- **Attention visualization**: plotting weights to explain translation and other models.
