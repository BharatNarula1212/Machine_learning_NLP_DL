# Natural Language Processing (NLP) — Complete Guide

A beginner-friendly reference for **Natural Language Processing**: how text is cleaned, turned into numbers, and used to train machine learning models. It covers the roadmap, the basic terms, tokenization, stemming, lemmatization, stop words, POS tagging, the text-to-vector methods (one-hot encoding, Bag of Words, N-grams, TF-IDF, Word2Vec, Average Word2Vec), and two full projects: spam vs. ham classification and Kindle review sentiment analysis. The language is simple, but the ideas are technical. It builds on `../logistic_regression/` (classification metrics), `../PCA/` (dimensions), and `../random_forest/` (classifiers used in the projects).

**The one idea to hold onto:** Models only understand numbers. NLP turns text into numbers in a way that keeps its meaning, and then any machine learning model can learn from it.

> **Beginner tip:** A *corpus* is a whole collection of text (for example, a paragraph or a set of emails). A *document* is one unit inside it (for example, one sentence or one email). A *token* is one piece after splitting, usually a word or a sentence.

> **Source note:** The concepts come from the video transcripts in this series. The library details are checked against the latest scikit-learn and Gensim documentation. Where a transcript sentence is imprecise or out of date, the guide corrects it and says so in a "Correction" note.

---

## 1. The NLP Roadmap

NLP is built in layers. Each layer makes the text easier for a model to use, and the higher layers are more powerful but also heavier.

| Step | Layer | Main techniques |
|---|---|---|
| 0 | Python basics | Strings, lists, loops, functions |
| 1 | Text pre-processing (part 1) | Tokenization, lowercasing, stemming, lemmatization, stop words |
| 2 | Text to vectors (count based) | One-hot encoding, Bag of Words, N-grams, TF-IDF |
| 3 | Text to vectors (learned) | Word2Vec (CBOW and skip-gram), Average Word2Vec |
| 4 | Deep learning | RNN, LSTM, GRU, word embeddings |
| 5 | Transformers | BERT and other large language models |

For machine learning NLP, the focus is on steps 1 to 3, using **NLTK** for text processing and **scikit-learn** and **Gensim** for vectors and models. Deep learning libraries (TensorFlow, PyTorch) come later.

> **Correction to the transcript:** the video describes "birds" and "transformers" as advanced techniques. The usual spelling is **BERT**, a transformer model.

**Remember:** *Learn the layers in order. Each one builds on the one before.*

> **In simple words:** First clean the text, then turn it into numbers, then use better number-making methods, and finally use big deep learning models.

---

## 2. Practical Use Cases of NLP

NLP is already part of everyday tools:

- **Email:** spell check, smart reply, spam filtering.
- **Translation:** Google Translate and "see translation" on social platforms.
- **Search:** finding images and videos from text queries.
- **Assistants:** Alexa, Google Assistant, and voice commands such as "switch off the AC."
- **Question answering, summarization, and classification:** models from Hugging Face and many companies.
- **Sentiment analysis:** reading product reviews and deciding whether they are positive or negative.

**Remember:** *Most of these applications start with the same step: turn the text into a form a model can read.*

> **In simple words:** Whenever a phone understands a sentence, translates a message, or hides a spam email, NLP is doing the work behind the scenes.

---

## 3. Basic Terminology

| Term | Meaning | Example |
|---|---|---|
| Corpus | The whole collection of text | A paragraph with several sentences |
| Document | One unit inside the corpus | One sentence or one email |
| Vocabulary | The set of unique words across the corpus | `{my, name, is, krish, ...}` |
| Token | One piece after splitting text | A word, a sentence, or punctuation |
| Feature | A column the model learns from | One word's count, or one vector dimension |

**Vocabulary example:** "I like to drink apple juice. My friend likes mango juice." has 11 total words, but **9 unique** words if `like` and `likes` are counted separately and `juice` is counted once. Watch out for repeated words when counting vocabulary.

**Remember:** *Corpus is the whole text, document is one piece of it, vocabulary is the unique words, and token is one split piece.*

---

## 4. Tokenization

Tokenization splits a paragraph into sentences, or a sentence into words, so each piece can be processed separately.

### Setup

```bash
pip install nltk
```

Recent NLTK versions download resources on first use. If you see an error like "Resource punkt_tab not found," run:

```python
import nltk
nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("averaged_perceptron_tagger_eng")
```

The error message always names the resource you are missing.

### Sentence tokenization

```python
from nltk.tokenize import sent_tokenize

corpus = """Hello welcome to Krish Naik's NLP tutorials! Please do watch the entire course to become an expert in NLP."""

sentences = sent_tokenize(corpus)
print(sentences)
```

`sent_tokenize` looks for punctuation like `.`, `!`, and `?` and newlines to find sentence boundaries.

### Word tokenization

```python
from nltk.tokenize import word_tokenize

words = word_tokenize(corpus)
print(words)
```

Punctuation such as `,` and `.` becomes separate tokens. Words such as `Naik's` may be split.

### Other word tokenizers

| Tokenizer | Behaviour |
|---|---|
| `word_tokenize` | General-purpose; punctuation becomes separate tokens |
| `wordpunct_tokenize` | Splits all punctuation, including apostrophes |
| `TreebankWordTokenizer` | Keeps a final full stop attached to the last word unless it is at the end of the text |

> **Note:** the video shows `word_punct_tokenize` and the Treebank tokenizer. These are useful to compare, but `word_tokenize` and `sent_tokenize` are the usual defaults.

**Remember:** *Use `sent_tokenize` to split paragraphs into sentences, and `word_tokenize` to split sentences into words.*

> **In simple words:** Tokenization is cutting the text into pieces. Sentences are big pieces, words are small pieces.

---

## 5. Stemming

**Stemming** reduces a word to its stem by chopping off prefixes and suffixes. Words such as `eating`, `eats`, and `eaten` all become `eat`.

Why it helps: if the review says `eating` or `eats`, both mean the same thing for sentiment. Fewer distinct words means fewer features.

### Porter Stemmer

```python
from nltk.stem import PorterStemmer

stemmer = PorterStemmer()
words = ["eating", "eats", "eaten", "writing", "programming", "history", "finally", "congratulations"]
for w in words:
    print(w, "->", stemmer.stem(w))
```

Results from the transcript (and typical output):

- `eating` → `eat`, `eats` → `eat`, `writing` → `write`, `programming` → `program`
- `history` → `histori` (not a real word)
- `congratulations` → `congratul` (not a real word)

**Disadvantage:** stems are not always real words, so the meaning can be lost.

### Snowball Stemmer

Snowball is an improved version of Porter and supports many languages.

```python
from nltk.stem import SnowballStemmer

snowball = SnowballStemmer("english")
print(snowball.stem("fairly"), snowball.stem("sportingly"))
```

Porter gives `fairli` and `sportingli`. Snowball gives `fair` and `sport`, which are closer to the real words.

> **Correction to the transcript:** the video says Porter gave "fairly" and "sportingly" unchanged. The usual output is the stemmed forms above, which is still worse than Snowball.

### Regular expression stemmer

`RegexpStemmer` removes any suffix or prefix that matches a regular expression you provide. It is useful for specific cleanup rules.

```python
from nltk.stem import RegexpStemmer

reg_stemmer = RegexpStemmer("ing$|s$|e$|able$", min=4)
print(reg_stemmer.stem("eating"))   # eat
print(reg_stemmer.stem("eats"))     # eat
print(reg_stemmer.stem("sitting"))  # sitt (removes only the ending)
```

- `$` means "at the end of the word."
- `min=4` means words shorter than 4 characters are left alone.

**Remember:** *Stemming is fast but rough. Snowball is better than Porter, and stems may not be real words.*

> **In simple words:** Stemming chops words down to a short core. It is quick, but the core is sometimes not a real word.

---

## 6. Lemmatization

**Lemmatization** also reduces words, but it uses a dictionary (WordNet) and returns a real dictionary word called the **lemma**.

```python
from nltk.stem import WordNetLemmatizer

lemmatizer = WordNetLemmatizer()
print(lemmatizer.lemmatize("eating", pos="v"))   # eat
print(lemmatizer.lemmatize("history", pos="n"))  # history
print(lemmatizer.lemmatize("goes", pos="v"))     # go
print(lemmatizer.lemmatize("fairly", pos="r"))   # fairly (adverb)
```

### The POS argument matters

`lemmatize` assumes a word is a **noun** by default (`pos="n"`). If the word is a verb, you must pass `pos="v"`, or the lemma may stay unchanged.

| `pos` value | Part of speech |
|---|---|
| `"n"` | noun (default) |
| `"v"` | verb |
| `"a"` | adjective |
| `"r"` | adverb |

### Stemming versus lemmatization

| | Stemming | Lemmatization |
|---|---|---|
| Output | Stem (may not be a real word) | Lemma (a real dictionary word) |
| Speed | Fast | Slower (dictionary lookup) |
| Needs POS | No | Yes, for best results |
| Good for | Classification, large data, speed | Chatbots, question answering, summarization |

**Remember:** *Lemmatization gives real words and keeps meaning, but it is slower and needs the correct part of speech.*

> **In simple words:** Stemming cuts words short. Lemmatization looks each word up and returns its proper base form.

---

## 7. Stop Words

**Stop words** are very common words such as `the`, `is`, `a`, `he`, `she`, and `of`. They usually add little meaning for tasks like sentiment or spam detection.

Be careful: `not` is a stop word in the default list, but it can completely change sentiment. Always check the list and add or remove words for your problem.

```python
import nltk
from nltk.corpus import stopwords

nltk.download("stopwords")
english_stop = set(stopwords.words("english"))
print(len(english_stop), "stop words")
print("not" in english_stop)   # True: check this before removing it
```

NLTK also has stop word lists for German, French, Arabic, and other languages.

```python
print(stopwords.words("german")[:10])
```

**Remember:** *Remove stop words for topic and spam tasks. Keep negations such as `not` for sentiment.*

> **In simple words:** Stop words are filler. Removing them makes the text lighter, but some small words carry real meaning.

---

## 8. Parts of Speech (POS) Tagging

**POS tagging** labels each word with its grammatical role: noun, verb, adjective, and so on. NLTK uses Penn Treebank tags.

```python
import nltk
from nltk import pos_tag, word_tokenize

sentence = "Taj Mahal is a beautiful monument"
tokens = word_tokenize(sentence)
print(pos_tag(tokens))
```

Common tags:

| Tag | Meaning | Example |
|---|---|---|
| `NNP` | proper noun, singular | Taj, Mahal, India |
| `NN` | noun | monument |
| `VBZ` | verb, 3rd person singular | is |
| `JJ` | adjective | beautiful |
| `PRP` | personal pronoun | I, he, she |
| `DT` | determiner | a, the |
| `CD` | cardinal number | three |
| `RB` | adverb | very, silently |

> **Correction to the transcript:** the video describes "monument" as a verb and "Taj Mahal" as a noun. The tagger usually labels "monument" as a noun, and "Taj" and "Mahal" as proper nouns (`NNP`). Always check the output yourself.

> **Important detail:** `pos_tag` expects a **list of words**, not a single string. Passing a string tags each character separately, which is an easy mistake.

**Remember:** *POS tags tell you the role of each word. They also help the lemmatizer choose the right `pos` argument.*

> **In simple words:** POS tagging labels every word with its job in the sentence, so the computer knows which words are names, actions, and descriptions.

---

## 9. Named Entity Recognition (NER)

The video titled "Named Entity Recognition" mainly revises the earlier pipeline: tokenization, lowercasing, regular expressions, stop words, and stemming or lemmatization, followed by text-to-vector conversion. It does not give a full NER example.

**NER** finds named things in text, such as people, places, organizations, and dates. NLTK and spaCy both offer NER. For a practical NER example, use spaCy:

```python
import spacy

nlp = spacy.load("en_core_web_sm")   # install with: python -m spacy download en_core_web_sm
doc = nlp("Krish Naik teaches NLP in India.")
for ent in doc.ents:
    print(ent.text, ent.label_)
```

**Remember:** *The NLP pipeline is: clean the text, convert it into vectors, then train a model.*

---

## 10. The Text Pre-processing Pipeline

For most NLP problems, the steps are:

1. **Clean the text:** remove special characters, lowercase, remove URLs and HTML tags.
2. **Split the text:** tokenize into sentences or words.
3. **Normalize:** remove stop words, then stem or lemmatize.
4. **Split the data:** `train_test_split` **before** learning any vocabulary or weights.
5. **Convert to vectors:** fit the vectorizer on the training data only, then transform the test data.
6. **Train and evaluate:** fit a model on the training vectors and score it on the test vectors.

### Best practice: split before vectorizing

Vectorizers such as Bag of Words and TF-IDF **learn a vocabulary** from the data. If you fit them on the whole dataset, the test data influences the vocabulary. That is **data leakage**.

Correct approach:

```python
vectorizer.fit_transform(X_train)   # learn vocabulary from training data only
vectorizer.transform(X_test)        # reuse that vocabulary for test data
```

> **Note:** steps that do not learn from data, such as lowercasing, regular expressions, stop word removal, and lemmatization, can be applied to the whole dataset before splitting. Only steps that learn from data (vocabularies, weights, and IDF values) must come after the split.

**Remember:** *Clean first, split second, vectorize third. Fit learned steps only on training data.*

> **In simple words:** Imagine studying for an exam. The syllabus is the training data. The exam paper is the test data. You must not see the exam paper while you study.

---

## 11. One-Hot Encoding (OHE)

**One-hot encoding** gives each vocabulary word its own column. Each word becomes a vector of zeros with a single `1` at its own position.

Example with three sentences:

- D1: "the food is good"
- D2: "the food is bad"
- D3: "pizza is amazing"

Vocabulary (7 unique words): `the, food, is, good, bad, pizza, amazing`.

| Word | One-hot vector (7 dimensions) |
|---|---|
| the | 1 0 0 0 0 0 0 |
| food | 0 1 0 0 0 0 0 |
| is | 0 0 1 0 0 0 0 |
| good | 0 0 0 1 0 0 0 |

A sentence becomes a matrix with one row per word. D1 has 4 words, so its shape is $4 \times 7$.

### Practical tools

- `sklearn.preprocessing.OneHotEncoder` for categorical columns.
- `pandas.get_dummies` for quick tables.

### Advantages

- Very easy to understand and implement.

### Disadvantages

| Problem | Why it matters |
|---|---|
| Sparse matrix | Almost all values are zeros, which can lead to overfitting |
| Sentences have different shapes | Models need a fixed input size; $4 \times 7$ and $3 \times 7$ cannot be used together directly |
| No meaning captured | "pizza", "food", and "burger" are all the same distance from each other |
| Out of vocabulary (OOV) | A new word in the test data has no column, so it cannot be represented |
| Vocabulary grows | A vocabulary of 50,000 words gives 50,000 columns |

**Remember:** *One-hot encoding is a good first idea, but it gives sparse vectors, no meaning, and no fixed input size.*

> **In simple words:** One-hot encoding gives every word its own light switch. It tells you which words are present, but nothing about how similar they are.

---

## 12. Bag of Words (BoW)

**Bag of Words** turns each document into one vector. Each column is a vocabulary word, and each value is how many times that word appears in the document. The word order is lost, hence "bag."

Steps:

1. Lowercase the text.
2. Remove stop words.
3. Build the vocabulary from the training documents.
4. Count each word per document.

Example after cleaning:

- S1: "good boy"
- S2: "good girl"
- S3: "boy girl good"

Vocabulary order by frequency: `good (3), boy (2), girl (2)`.

| Document | good | boy | girl |
|---|---:|---:|---:|
| S1 | 1 | 1 | 0 |
| S2 | 1 | 0 | 1 |
| S3 | 1 | 1 | 1 |

### scikit-learn implementation

```python
from sklearn.feature_extraction.text import CountVectorizer

vectorizer = CountVectorizer(max_features=100)
X = vectorizer.fit_transform(corpus)          # corpus: list of cleaned strings
print(vectorizer.vocabulary_)                 # word -> column index
print(vectorizer.get_feature_names_out())     # latest name for the word list
```

> **Correction to the transcript:** the video uses `CV.vocabulary`. The attribute is `vocabulary_`, and the method that returns the words is `get_feature_names_out()`. The older `get_feature_names()` is no longer the recommended call.

### Important parameters

| Parameter | Meaning |
|---|---|
| `max_features` | Keep only the most frequent $N$ words |
| `binary=True` | Use 1 for present, 0 for absent (ignores counts) |
| `lowercase=True` | Lowercases automatically (default) |
| `ngram_range=(1, 2)` | Use unigrams and bigrams (see Section 13) |
| `stop_words="english"` | Built-in stop word removal |
| `min_df`, `max_df` | Ignore words that are too rare or too common |

### Normal versus binary

- **Normal BoW:** counts can be 0, 1, 2, and so on.
- **Binary BoW:** any count above 0 becomes 1.

**Advantages**

- Simple and intuitive.
- Fixed input size, equal to the vocabulary size.
- Works well with classifiers for spam and sentiment.

**Disadvantages**

- Still sparse, so overfitting is possible.
- Word order is lost, so "not good" and "good not" look the same.
- Out-of-vocabulary words are ignored at test time.
- Meaning is only partly captured.

**Remember:** *BoW counts words per document and gives a fixed-size vector, but it ignores order and meaning.*

> **In simple words:** Bag of Words throws all the words of a message into a bag and counts how many of each you have. The order is forgotten.

---

## 13. N-grams

An **N-gram** is a sequence of $N$ consecutive words.

- Unigram: one word (`good`).
- Bigram: two words (`food good`, `not good`).
- Trigram: three words (`food not good`).

Why it helps: "the food is good" and "the food is not good" differ by one word. Bag of words with unigrams barely separates them. Bigrams such as `not good` make the difference visible.

### In scikit-learn

```python
from sklearn.feature_extraction.text import CountVectorizer

uni_only = CountVectorizer(ngram_range=(1, 1))   # unigrams only
uni_bi = CountVectorizer(ngram_range=(1, 2))     # unigrams + bigrams
bi_only = CountVectorizer(ngram_range=(2, 2))    # bigrams only
tri = CountVectorizer(ngram_range=(1, 3))        # up to trigrams
```

Practical tip from the video: start with `(1, 1)`. If accuracy is low, try `(1, 2)`, then `(1, 3)`, and tune `max_features` along the way. Note that more N-grams means a larger vocabulary and more sparsity.

**Remember:** *N-grams capture short phrases and some word order. Larger N gives more context but a bigger vocabulary.*

> **In simple words:** An N-gram is a small phrase window. It helps the model see "not good" as one idea, not two separate words.

---

## 14. TF-IDF

**TF-IDF** (Term Frequency, Inverse Document Frequency) gives each word a weight. Words that appear in many documents get less weight, and words that appear in only a few documents get more weight.

### Formulas (the textbook version used in the video)

$$\text{TF}(t, d) = \frac{\text{number of times } t \text{ appears in } d}{\text{number of words in } d}$$

$$\text{IDF}(t) = \log_e\!\left(\frac{N}{\text{number of documents containing } t}\right)$$

$$\text{TF-IDF}(t, d) = \text{TF}(t, d) \times \text{IDF}(t)$$

where $N$ is the total number of documents.

> **Note on scikit-learn:** `TfidfVectorizer` uses a smoothed IDF, $\ln\frac{1+N}{1+\text{df}} + 1$, and then normalizes each document vector to length 1. The result is similar in spirit, but the numbers will not match the textbook formula exactly.

### Worked example

For the three documents "good boy", "good girl", "boy girl good":

- `good` appears in all 3 documents, so $\text{IDF} = \log_e(3/3) = 0$. It carries no information.
- `boy` appears in 2 documents, so $\text{IDF} = \log_e(3/2) \approx 0.405$.
- `girl` appears in 2 documents, so $\text{IDF} = \log_e(3/2) \approx 0.405$.

In S1 ("good boy", 2 words), TF of `boy` is $1/2$, so TF-IDF of `boy` is $0.5 \times 0.405 \approx 0.203$.

**Result:** a word that appears in every document (`good`) gets zero, which is the point. The model focuses on words that differ between documents.

### scikit-learn implementation

```python
from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer(max_features=2500, ngram_range=(1, 2))
X = tfidf.fit_transform(corpus)
print(X.shape)
print(tfidf.vocabulary_)
```

Do not use `binary=True` with TF-IDF, because the weights would no longer reflect word importance.

### Advantages over BoW

- Common words get less weight, so the importance of each word is captured.
- Still a fixed-size vector.

### Disadvantages

- Still sparse.
- Out-of-vocabulary words are ignored at test time.
- Word meaning and order are still not captured.

**Remember:** *TF-IDF scores words by how distinctive they are across documents. Words everywhere get weight near zero.*

> **In simple words:** TF-IDF asks "is this word special to this message, or does every message use it?" Special words get high scores.

---

## 15. Word Embeddings and Word2Vec

### Word embeddings

A **word embedding** represents each word as a dense vector of real numbers, usually 50 to 300 dimensions. Words with similar meanings end up with vectors that are close together.

> **Example:** "happy" and "excited" have vectors near each other. "happy" and "angry" are far apart.

Word embeddings fix several problems of count-based methods:

| Problem with count-based methods | How embeddings fix it |
|---|---|
| Sparse vectors with many zeros | Dense vectors with real values |
| Size depends on vocabulary | Fixed dimension (for example, 300) |
| No meaning | Similar words have similar vectors |
| Out-of-vocabulary | Pre-trained models cover millions of words |

### Word2Vec

**Word2Vec** is a neural network that learns embeddings from a large text corpus. It was published by Google in 2013. It learns from context: words that appear in similar surroundings get similar vectors.

Two architectures:

| Architecture | Idea | Predicts |
|---|---|---|
| **CBOW** (Continuous Bag of Words) | Use the surrounding words to predict the centre word | centre word from context |
| **Skip-gram** | Use the centre word to predict the surrounding words | context words from centre |

Training data is built with a **window**. For the sentence "I Neuron company is related to data science" with a window of 5, the centre word "is" is predicted from "I, Neuron, company" and "related, to" (CBOW), or the reverse for skip-gram.

> **Correction to the transcript (window and dimension):** the video says the window size sets the vector dimension. That is wrong. The **window** is how many neighbouring words are used for context. The **vector size** (`vector_size`) is the number of dimensions in each word vector. Google's 300-dimensional model uses `vector_size=300`, with a different window setting.

> **Correction to the transcript (which architecture to use):** the video says CBOW is better for small data and skip-gram for huge data. The original Word2Vec results and common practice are the other way round in part. CBOW trains faster on large data. Skip-gram works better with small datasets and rare words.

**Remember:** *CBOW predicts the centre word from context. Skip-gram predicts context from the centre word. Window is the context size; vector size is the number of dimensions.*

> **In simple words:** Word2Vec learns meaning by watching which words appear near each other. Words that keep the same company end up with similar vectors.

---

## 16. Average Word2Vec

Word2Vec gives one vector per **word**, but a classifier needs one vector per **document**. **Average Word2Vec** solves this: average the word vectors in the document to get one vector of the same length.

For a sentence with words $w_1, \dots, w_k$:

$$\text{AvgW2V}(\text{doc}) = \frac{1}{k}\sum_{i=1}^{k} \mathbf{v}(w_i)$$

Each $\mathbf{v}(w_i)$ is a 100-dimensional (or 300-dimensional) word vector, so the result is also 100 or 300 dimensions.

```python
import numpy as np

def average_word2vec(tokens, wv, dim):
    vectors = [wv[w] for w in tokens if w in wv]
    if not vectors:
        return np.zeros(dim)
    return np.mean(vectors, axis=0)
```

Words not in the model are skipped. A document with no known words gets a zero vector.

**Advantages**

- Every document becomes a dense vector of fixed size.
- Semantic information from word vectors is kept.

**Disadvantage**

- Averaging loses word order and can blur strong words, so some models use weighted averages or deep learning instead.

**Remember:** *Average Word2Vec turns a variable-length document into one fixed-length vector by averaging its word vectors.*

> **In simple words:** Each word in a sentence has a point on a map. The average of those points is the sentence's single point.

---

## 17. Word2Vec with Gensim

Gensim is a library for training and using Word2Vec. You can load a pre-trained model or train your own.

### Install

```bash
pip install gensim
```

### Use a pre-trained Google model

The Google News model has 300-dimensional vectors for about 3 million words and phrases. It is roughly 1.6 GB, so the first download takes time.

```python
import gensim.downloader as api

wv = api.load("word2vec-google-news-300")
print(wv["king"].shape)                  # (300,)
print(wv.most_similar("cricket", topn=5))
print(wv.similarity("hockey", "sports"))
```

Word arithmetic from the video:

```python
result = wv.most_similar(positive=["king", "woman"], negative=["man"], topn=3)
print(result)    # 'queen' is typically near the top
```

### Train your own Word2Vec

```python
from gensim.models import Word2Vec

sentences = [
    ["i", "neuron", "company", "is", "related", "to", "data", "science"],
    ["krish", "teaches", "nlp", "and", "deep", "learning"],
]

model = Word2Vec(
    sentences=sentences,
    vector_size=100,   # dimensions per word
    window=5,          # context size
    min_count=1,       # keep words that appear at least once
    sg=0,              # 0 = CBOW, 1 = skip-gram
    workers=4,
    epochs=10,
)

print(model.wv["data"].shape)            # (100,)
print(model.wv.most_similar("data", topn=3))
```

> **Correction to the transcript:** the video uses `size=` in older code. In current Gensim (version 4 and later), the parameter is **`vector_size`**. The default number of epochs is 5, and `epochs` can be set when you create the model or when you call `train()`.

> **Correction to the transcript:** the video uses `model.corpus_count` and `model.wv.index_to_key`. These are still valid attributes in current Gensim, and `index_to_key` gives the vocabulary list.

### Important parameters

| Parameter | Meaning |
|---|---|
| `vector_size` | Number of dimensions per word |
| `window` | Context size on each side of the centre word |
| `min_count` | Ignore words that appear fewer times than this |
| `sg` | 0 for CBOW, 1 for skip-gram |
| `negative` | Negative sampling; 5 is common |
| `epochs` | Number of passes over the data |
| `workers` | Number of CPU threads |

Train on **training data only** when the vectors will be used for a classifier. Otherwise test information leaks into the vectors.

**Remember:** *Use a pre-trained model for general language, or train your own model on your own data. Use `vector_size` for dimensions.*

---

## 18. Project 1 — Spam vs. Ham Classification with BoW and TF-IDF

### Problem

The SMS Spam Collection dataset has two columns: `label` (`ham` or `spam`) and `message`. The task is to predict whether a message is spam.

The data file is tab-separated. The transcript uses the local file `SMSSpamCollection` from the spam classifier folder. Adjust the path to where you saved it.

### Load the data

```python
import pandas as pd

df = pd.read_csv("SMSSpamCollection", sep="\t", names=["label", "message"])
print(df.shape)
print(df["label"].value_counts())
```

### Clean the text

```python
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download("stopwords")
nltk.download("wordnet")

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = re.sub(r"[^a-zA-Z]", " ", text)          # keep letters only
    words = text.lower().split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
    return " ".join(words)

df["clean"] = df["message"].apply(clean_text)
```

> **Note:** the transcript uses Porter stemming, then switches to lemmatization. Lemmatization is the better choice for this task, and the transcript suggests trying both. Also, `df["clean"]` may contain empty strings for messages with no letters. Handle them as shown below.

### Remove empty rows (avoids the row-count mismatch from the transcript)

The transcript found that three messages became empty and dropped out of the features, which made the feature count (5569) and label count (5572) disagree. The fix is to remove the empty rows from both columns at the same time:

```python
df = df[df["clean"].str.strip() != ""].reset_index(drop=True)
print("Rows kept:", len(df))
```

### Encode the label

```python
y = (df["label"] == "spam").astype(int)     # spam = 1, ham = 0
```

> **Note:** the transcript uses `get_dummies` and keeps the `ham` column as the target, so `ham = 1` means not spam. The version above is easier to read: `1` means spam.

### Split first

```python
from sklearn.model_selection import train_test_split

X_train_text, X_test_text, y_train, y_test = train_test_split(
    df["clean"], y, test_size=0.2, random_state=42, stratify=y
)
```

### Bag of Words

```python
from sklearn.feature_extraction.text import CountVectorizer

bow = CountVectorizer(max_features=2500, ngram_range=(1, 2), binary=True)
X_train_bow = bow.fit_transform(X_train_text)   # learn vocabulary on training data
X_test_bow = bow.transform(X_test_text)         # reuse it on test data
```

### Train and evaluate with Naive Bayes

```python
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

nb_bow = MultinomialNB()
nb_bow.fit(X_train_bow, y_train)
pred_bow = nb_bow.predict(X_test_bow)

print("BoW accuracy:", accuracy_score(y_test, pred_bow))
print(classification_report(y_test, pred_bow))
```

> **Correction to the transcript:** the video uses `GaussianNB` on bag-of-words vectors. `MultinomialNB` is the usual choice for count-based features such as word counts and TF-IDF, because it models counts directly. `GaussianNB` assumes continuous, roughly normal features.

### TF-IDF version

```python
from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer(max_features=2500, ngram_range=(1, 2))
X_train_tfidf = tfidf.fit_transform(X_train_text)
X_test_tfidf = tfidf.transform(X_test_text)

nb_tfidf = MultinomialNB()
nb_tfidf.fit(X_train_tfidf, y_train)
pred_tfidf = nb_tfidf.predict(X_test_tfidf)

print("TF-IDF accuracy:", accuracy_score(y_test, pred_tfidf))
```

The video reports around 98% accuracy for BoW and about 97% for TF-IDF on this dataset. Your numbers may differ slightly because of cleaning choices and random splits.

**Remember:** *Clean, split, vectorize on training data, then train and evaluate. Accuracy alone can hide problems, so check the classification report.*

> **In simple words:** The model reads each message as a list of useful words, learns which words usually appear in spam, and then guesses for new messages.

---

## 19. Project 2 — Word2Vec and Average Word2Vec for Spam

The transcript builds the same spam classifier with Average Word2Vec. Key steps:

1. Clean and tokenize each message into a list of words.
2. Train a Word2Vec model on the **training** sentences.
3. Average the word vectors of each message to get one vector per message.
4. Train a classifier on those vectors.

```python
import numpy as np
from gensim.models import Word2Vec
from sklearn.ensemble import RandomForestClassifier

# Tokenize only the training messages
train_tokens = [text.split() for text in X_train_text]
test_tokens = [text.split() for text in X_test_text]

w2v = Word2Vec(sentences=train_tokens, vector_size=100, window=5,
               min_count=2, sg=1, workers=4, epochs=10)

def avg_vec(tokens, model, dim=100):
    vectors = [model.wv[w] for w in tokens if w in model.wv]
    return np.mean(vectors, axis=0) if vectors else np.zeros(dim)

X_train_w2v = np.array([avg_vec(t, w2v) for t in train_tokens])
X_test_w2v = np.array([avg_vec(t, w2v) for t in test_tokens])

clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X_train_w2v, y_train)
print("Average Word2Vec accuracy:", clf.score(X_test_w2v, y_test))
```

> **Note on the transcript:** the video converts each word separately and then averages. Using `np.mean` over the list of word vectors does the same job in one step. The transcript also uses `pd.DataFrame` and `reshape` to build the feature table, which is not necessary.

> **Note:** the video reports very good accuracy with Average Word2Vec. Results depend on the vector size, window, and epochs. Small datasets may not give the same results as Google's large pre-trained model.

**Remember:** *Train Word2Vec on training data only, average the word vectors for each message, and train a classifier on the averaged vectors.*

---

## 20. Project 3 — Kindle Review Sentiment Analysis

### Problem

The dataset is a subset of Amazon Kindle book reviews, with a text column `reviewText` and a numerical `overall` rating from 1 to 5. The goal is to predict whether a review is **positive** or **negative**.

> **Data source:** the Amazon product review data by Julian McCauley (UCSD). Check the dataset licence before reuse. The data file is not included in this repository.

### Load and inspect

```python
import pandas as pd

data = pd.read_csv("Kindle_reviews.csv")         # adjust the path
data = data[["reviewText", "overall"]].rename(columns={"reviewText": "review", "overall": "rating"})

print(data.shape)
print(data.isnull().sum())
print(data["rating"].value_counts().sort_index())
```

Rows with missing reviews should be dropped before cleaning:

```python
data = data.dropna(subset=["review"]).reset_index(drop=True)
```

### Make the target

The transcript maps ratings below 3 to negative (0) and ratings above 3 to positive (1).

```python
data = data[data["rating"] != 3].reset_index(drop=True)   # neutral reviews removed
data["sentiment"] = (data["rating"] > 3).astype(int)      # 1 = positive, 0 = negative
```

> **Correction to the transcript:** the video uses `x < 3 → 0, else 1`, so rating 3 (neutral) is labelled positive. Removing rating 3 is cleaner for a two-class problem. If you keep neutral reviews, give them their own class.

### Clean the text

```python
import re
import nltk
from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download("stopwords")
nltk.download("wordnet")

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_review(text):
    text = str(text).lower()
    text = BeautifulSoup(text, "html.parser").get_text()          # remove HTML tags
    text = re.sub(r"https?://\S+|www\.\S+|\S+@\S+", " ", text)     # remove URLs and emails
    text = re.sub(r"[^a-z0-9]", " ", text)                          # remove special characters
    words = [lemmatizer.lemmatize(w) for w in text.split() if w not in stop_words]
    return " ".join(words)

data["clean_review"] = data["review"].apply(clean_review)
```

> **Correction to the transcript:** the video's joins can remove spaces between words if the replacement is wrong. Replacing special characters with a single space, then splitting on whitespace, avoids that problem.

### Split before vectorizing

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    data["clean_review"], data["sentiment"],
    test_size=0.2, random_state=42, stratify=data["sentiment"]
)
```

### Bag of Words and TF-IDF

```python
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix

bow = CountVectorizer(max_features=5000, ngram_range=(1, 2))
X_train_bow = bow.fit_transform(X_train)
X_test_bow = bow.transform(X_test)

tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

nb_bow = MultinomialNB().fit(X_train_bow, y_train)
nb_tfidf = MultinomialNB().fit(X_train_tfidf, y_train)

pred_bow = nb_bow.predict(X_test_bow)
pred_tfidf = nb_tfidf.predict(X_test_tfidf)

print("BoW accuracy:", accuracy_score(y_test, pred_bow))
print("TF-IDF accuracy:", accuracy_score(y_test, pred_tfidf))
print(confusion_matrix(y_test, pred_bow))
```

The transcript reports around 58% accuracy with BoW and TF-IDF on this dataset. That is modest. Larger, richer models (for example, Average Word2Vec or a pre-trained embedding model) usually do better on review sentiment, and this is the assignment the video leaves for you.

**Remember:** *Map labels carefully, clean the text, split before vectorizing, and compare more than one representation.*

> **In simple words:** The model reads a review, sees which words are common in positive reviews and which are common in negative ones, and votes for one label.

---

## 21. Assignments Suggested in the Videos

1. Compare NLTK and spaCy: installation, tokenization speed, and features.
2. Replace Porter stemming with lemmatization in the spam project and compare accuracy.
3. Try Snowball stemming in the spam project and compare with lemmatization.
4. Run the Kindle project with Word2Vec and Average Word2Vec.
5. Try `ngram_range` settings (1,1), (1,2), (1,3), (2,3) and `max_features` values for both projects.
6. Try a different dataset and repeat the whole pipeline end to end.

---

## Summary Table

| Topic | One-line takeaway |
|---|---|
| NLP roadmap | Clean text, convert to vectors, train models, then move to deep learning |
| Corpus / document / vocabulary | Whole text, one unit, unique words |
| Tokenization | Split into sentences (`sent_tokenize`) or words (`word_tokenize`) |
| Stemming | Chops words to a stem; fast but may not be a real word |
| Snowball stemmer | Better than Porter for many words |
| Lemmatization | Returns a real dictionary word; needs the correct `pos` |
| Stop words | Common filler words; keep negations like `not` for sentiment |
| POS tagging | Labels each word's grammatical role |
| One-hot encoding | One column per word; sparse, no meaning, no fixed size |
| Bag of Words | Word counts per document; order lost |
| N-grams | Short word sequences such as bigrams and trigrams |
| TF-IDF | Weights words by how distinctive they are across documents |
| Word embeddings | Dense vectors where similar words are close together |
| Word2Vec | Learns embeddings from context; CBOW and skip-gram |
| Average Word2Vec | Averages word vectors to get one vector per document |
| Data leakage | Fit vectorizers on training data only |
| `vector_size` | Dimensions per word in Gensim (not the window) |

### Where to Go Next

- **Logistic Regression**: classification metrics used in these projects, in `../logistic_regression/`.
- **Random Forest**: the classifier used in Average Word2Vec, in `../random_forest/`.
- **PCA**: reducing the large sparse matrices, in `../PCA/`.
- **Deep learning for NLP**: RNN, LSTM, GRU, and transformers (BERT), after finishing the machine learning part of this series.
