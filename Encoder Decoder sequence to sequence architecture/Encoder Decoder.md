# Encoder-Decoder (Sequence-to-Sequence) Architecture — In-Depth Intuition

A beginner-friendly guide to the **encoder-decoder** architecture, also called **sequence-to-sequence (seq2seq)**. It explains why plain RNNs cannot handle tasks where both input and output are sequences of different lengths, how an encoder compresses a sentence into a **context vector**, how a decoder writes the output word by word, how training works with SOS and EOS tokens, and the bottleneck problem that led to attention. The language is simple, but the ideas are technical. It builds on `../Bidirectional RNN architecture and indepth intuition/`, `../LSTM and GRU indepth intuition/`, and `../NLP/` (embeddings and text inputs).

**The one idea to hold onto:** An encoder reads the whole input sequence and compresses it into one context vector. A decoder starts from that vector and generates the output sequence one word at a time, feeding each word back in as the next input.

> **Beginner tip:** *SOS* (start of sentence) and *EOS* (end of sentence) are special tokens. The decoder begins with SOS and stops when it produces EOS. A *context vector* is the summary of the input, stored as the final hidden and cell states of the encoder.

> **Source note:** The concepts come from the video transcripts in this series. The Keras `LSTM` `return_state` output order is checked against the latest documentation. Where a transcript sentence is imprecise or contains a typo, this guide corrects it in a "Correction" note.

---

## 1. Many-to-Many with Different Lengths

A **many-to-many** RNN has many inputs and many outputs. Some tasks need the output length to differ from the input length:

| Task | Input | Output |
|---|---|---|
| Machine translation | "Thank you" (2 words) | "gracias" (1 word) |
| Chatbot or smart reply | "Hi, how are you?" | "I'm good, thanks" |
| Summarization | A long article | A short summary |

Such tasks are called **sequence-to-sequence** (seq2seq). A simple RNN, LSTM, or GRU cannot directly handle different input and output lengths, because each output step is tied to an input step. The encoder-decoder fixes this by separating "read" from "write."

**Remember:** *When input and output are both sequences and their lengths differ, use encoder-decoder.*

> **In simple words:** The encoder listens to the whole sentence. The decoder speaks the answer. They do not need to take the same number of turns.

---

## 2. The Architecture at a Glance

The model has two parts, each usually an LSTM (or GRU):

- **Encoder:** reads the input words one at a time and produces a **context vector**.
- **Decoder:** starts from the context vector and generates the output words one at a time.

![Encoder-decoder: the encoder reads the English words into a context vector; the decoder writes French words from it](images/encoder_decoder.svg)

*Encoder (blue) reads "Thank you EOS". The last state becomes the context vector (yellow). The decoder (red) starts with SOS and writes "gracias" and then EOS.*

![Figure 1 of Sutskever et al. 2014: the LSTM reads ABC and outputs WXYZ, with EOS marking the end](images/sutskever_fig1_encoder_decoder.png)

*Official paper figure: Sutskever, Vinyals and Le (2014), "Sequence to Sequence Learning with Neural Networks," Figure 1 (arXiv:1409.3215). The model reads the input "A B C", then "<EOS>", and outputs "W X Y Z", then "<EOS>". The decoder receives the previous output word at each step.*

### What the context vector is

After the last input step, the encoder LSTM gives two states:

- $h$: the short-term (hidden) state;
- $c$: the long-term (cell) state.

Together these are the **context vector**. It is the only information the decoder receives about the input.

**Remember:** *The context vector is the encoder's final memory, passed to the decoder as its starting state.*

> **In simple words:** The encoder writes a short summary note of the whole sentence. The decoder reads only that note and writes the translation.

---

## 3. The Embedding Layer

Words must become numbers before the LSTM sees them. The usual approach is an **embedding layer**, which maps each word index to a learned dense vector. The video starts with one-hot vectors because they are easier to picture. For example, with four words in a small vocabulary, "thank" becomes $(1, 0, 0, 0)$.

> **Note:** one-hot vectors grow with vocabulary size. An embedding layer gives a dense vector of fixed length (for example 256) and is learned during training. It is the standard choice.

**Remember:** *Embedding turns each word into a learned vector, which the encoder and decoder then process.*

---

## 4. Training: Walking Through "Thank you" → "gracias"

### Training data

| English (input) | French (target) |
|---|---|
| Thank you | gracias |

Special tokens are added:

- Encoder input: `Thank`, `you`, `EOS`
- Decoder input: `SOS`, `gracias`
- Decoder target (the answer the model should output): `gracias`, `EOS`

### Encoder steps

1. Feed `Thank` at $t = 1$.
2. Feed `you` at $t = 2$.
3. Feed `EOS` at $t = 3$.
4. Keep the final $(h, c)$ as the context vector. The encoder outputs are not used directly.

### Decoder steps (training)

1. Start with the context vector as the initial state and input `SOS`.
2. The softmax over the French vocabulary gives probabilities. The highest is `gracias`.
3. Feed the **true** previous word (`gracias`) as the next input. This is called **teacher forcing**.
4. The next softmax should give `EOS`. Stop.

> **Correction to the transcript:** the video says the decoder feeds the previous *predicted* word, and then says it feeds the *truth* value during training. During training the decoder receives the true previous word (teacher forcing). At inference the model must use its own predictions, because the truth is unknown.

> **Typo in the transcript:** the video writes "gaseous" for "gracias." The correct French word here is "gracias" (Spanish-language spelling used in the example).

### Loss and update

The loss at each decoder step compares the predicted probabilities with the true word (categorical cross-entropy). The losses are summed or averaged over steps. Backpropagation through time then updates the decoder and encoder weights together.

> **Note:** the video describes training decoder steps "as if" the encoder and decoder run one after another. In Keras, the whole model is trained end to end with one loss.

**Remember:** *Train with teacher forcing and the true previous word. Use the model's own predicted word at inference.*

> **In simple words:** During practice, the coach gives the correct last word each time. During the real match, the player must use their own last word.

---

## 5. Inference: Generating Output Without the Answer

At test time there is no true output. The decoder works like this:

1. Encode the input to get the context vector.
2. Start the decoder with `SOS` and the context vector.
3. Take the highest-probability word from the softmax.
4. Feed that word back in as the next input, with the updated states.
5. Repeat until the model outputs `EOS` (or a maximum length is reached).

This is why the decoder "generates the output word by word and keeps feeding the previous word back." It is the model's own output, not the truth.

**Remember:** *At inference, the decoder runs in a loop: predict, feed back, predict again, until EOS.*

---

## 6. The Bottleneck Problem

The context vector is **one fixed-size vector**. For a short sentence it can hold the meaning. For a long sentence, it must compress everything, and the early words get diluted.

The research showed this clearly with the **BLEU score**, which measures how close a translation is to a human reference (higher is better). For encoder-decoder models, BLEU fell as sentences became longer.

| Sentence length | Encoder-decoder BLEU |
|---|---|
| Short | Good |
| Long (around 30 to 50 words and more) | Drops noticeably |

> **Correction to the transcript:** the video says the context vector holds more information about recent words than early words. That is one effect, but the real issue is the **bottleneck**: one fixed vector must hold the whole sentence, whatever its length.

**Image:** the bottleneck is shown in the encoder-decoder diagram above (the single yellow context box).

**Remember:** *A single context vector is a bottleneck. Long sentences lose information, which is why attention was invented.*

> **In simple words:** Trying to fit a whole novel into one sticky note loses most of the story. Attention lets the decoder open the whole book when needed.

---

## 7. Practical Keras Code

Keras builds encoder-decoder models with `return_state=True`. For an `LSTM` with `return_sequences=False` and `return_state=True`, the outputs are the last output and the states $(h, c)$.

```python
from tensorflow import keras
from tensorflow.keras import layers

vocab_in, vocab_out = 1000, 1200     # vocabulary sizes (example values)
latent_dim = 256

# Encoder: read English tokens, keep the final states as the context vector
enc_inputs = keras.Input(shape=(None, vocab_in))         # one-hot or use Embedding
_, state_h, state_c = layers.LSTM(latent_dim, return_state=True)(enc_inputs)
context = [state_h, state_c]

# Decoder: starts from the context vector, outputs a French word per step
dec_inputs = keras.Input(shape=(None, vocab_out))        # teacher-forced previous words
dec_outputs = layers.LSTM(latent_dim, return_sequences=True)(dec_inputs, initial_state=context)
dec_outputs = layers.Dense(vocab_out, activation="softmax")(dec_outputs)

model = keras.Model([enc_inputs, dec_inputs], dec_outputs)
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
```

The decoder input during training is the target sequence shifted by one position (SOS at the start). At inference, build a separate decoder that takes one word at a time and passes its states forward.

> **Note:** the sizes and the data are placeholders. A real project needs tokenization, padding, and building the SOS and EOS tokens into the vocabulary.

**Remember:** *Use `return_state=True` on the encoder to get the context, and `initial_state=` on the decoder to start from it.*

---

## 8. Common Mistakes

| Mistake | Fix |
|---|---|
| Forgetting SOS or EOS | Add them to every target sequence |
| Feeding the predicted word during training | Use teacher forcing (true previous word) |
| Feeding the true word at inference | Use the model's own predicted word |
| Expecting one context vector to hold long sentences | Use attention (next guide) |
| Mixing up the encoder output with its states | Use the states $(h, c)$ as the context, not the per-step outputs |

---

## Summary Table

| Topic | One-line takeaway |
|---|---|
| Seq2seq | Input and output are sequences, possibly of different lengths |
| Encoder | Reads the input and produces a context vector |
| Context vector | The encoder's final $(h, c)$ states, the only input to the decoder |
| Decoder | Generates output word by word, feeding each word back |
| SOS and EOS | Start and end tokens for the output sequence |
| Teacher forcing | Training feeds the true previous word |
| Inference | Feeds the model's own predicted word until EOS |
| Loss | Cross-entropy at each decoder step, summed over steps |
| Bottleneck | One fixed vector cannot hold long sentences well |
| BLEU score | Translation quality; falls for long sentences in encoder-decoder |
| Fix | Attention (the next topic) |

### Where to Go Next

- **Attention mechanism**: the decoder looks at all encoder states, one new context at each step.
- **Transformers**: attention-only architectures that power modern language models.
