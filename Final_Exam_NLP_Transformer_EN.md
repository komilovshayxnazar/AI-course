# Final Exam — NLP, Tokenization, Transformers and GPT-2 (SOC4040)

The questions cover the topics from lecture 12 onwards: `12. NLP Intro.pdf`, `12.2. Tokenization_LLMs.pdf`, `13. Transformers.pdf`, `13.2. GPT2_Training_Lecture.pdf` and the three notebooks in `NLP codes/`. The theory is in sections 14–16 of the guide ([AI_Course_Study_Guide_EN.md](AI_Course_Study_Guide_EN.md)).

**Suggested time:** 150 minutes. Try each question yourself first, then click **Answer** under it to check. A calculator is allowed; use ln.

| Part | Type | Questions | Points |
|---|---|---|---|
| A | Multiple choice (one correct answer) | 30 | 30 × 1 = 30 |
| B | Open questions (3–6 sentences) | 10 | 10 × 3 = 30 |
| C | Problem solving | 8 | 8 × 5 = 40 |
| | **Total** | | **100** |

The Uzbek version of this exam (answer key at the end) is [Final_imtihon_NLP_Transformer.md](Final_imtihon_NLP_Transformer.md).

---

## Part A. Multiple choice

**A1.** What mainly distinguishes statistical NLP from rule-based NLP?

- a) It uses only if-then rules
- b) It uses ML to assign probabilities to text elements and represents words as vectors
- c) It works only with deep neural networks
- d) It works only with speech

<details><summary><b>Answer</b></summary>

**b)** Statistical NLP introduced the idea of turning words into vectors.

</details>

**A2.** Which of these is **not** an NLP task?

- a) Named entity recognition (NER)
- b) Part-of-speech tagging
- c) Object detection
- d) Text summarization

<details><summary><b>Answer</b></summary>

**c)** Object detection is a computer vision task.

</details>

**A3.** What is the main risk of blindly removing stopwords in sentiment analysis?

- a) Words like `not` and `no` are also removed, which can flip the meaning of a sentence
- b) The vocabulary grows
- c) The model slows down
- d) The number of emoticons increases

<details><summary><b>Answer</b></summary>

**a)** The NLTK list contains `not` and `no`, so "not good" becomes "good".

</details>

**A4.** As an adjective (`pos="a"`), what does the WordNet lemmatizer turn `better` into?

- a) better
- b) bett
- c) good
- d) best

<details><summary><b>Answer</b></summary>

**c)** Lemmatization relies on a dictionary and on the part of speech.

</details>

**A5.** What does the Porter stemmer turn `happiness` into?

- a) happy
- b) happiness
- c) happ
- d) happi

<details><summary><b>Answer</b></summary>

**d)** NLTK Porter: `happiness` → `happi`.

</details>

**A6.** What is the main drawback of one-hot word vectors?

- a) The vectors are very long and sparse, and say nothing about the similarity of two words
- b) The vectors are dense and short
- c) The same word gets a different vector depending on context
- d) The vectors contain negative values

<details><summary><b>Answer</b></summary>

**a)** Any two one-hot vectors are orthogonal, so their similarity is 0.

</details>

**A7.** In Bag of Words, what vectors do "dog bites man" and "man bites dog" get?

- a) Different vectors
- b) The same vector
- c) Mutually orthogonal vectors
- d) BoW cannot encode such sentences

<details><summary><b>Answer</b></summary>

**b)** BoW loses word order.

</details>

**A8.** By default, how does `sklearn`'s `TfidfVectorizer` compute IDF?

- a) $\log\dfrac{N}{df}$
- b) $\dfrac{df}{N}$
- c) $\dfrac{1}{df}$
- d) $\ln\dfrac{1 + N}{1 + df} + 1$

<details><summary><b>Answer</b></summary>

**d)** A smoothed IDF, followed by L2 normalization.

</details>

**A9.** What is the main drawback of static embeddings such as Word2Vec / GloVe?

- a) The vectors are sparse
- b) Words with similar meanings get distant vectors
- c) A word with several meanings (polysemy) always has a single vector
- d) They cannot be pre-trained

<details><summary><b>Answer</b></summary>

**c)** "bank" means both a river bank and a financial institution, yet it has one vector.

</details>

**A10.** In the tweet sentiment notebook, Logistic Regression got 99.7% with one-hot vectors and about 75.7% with TF-IDF. What is the main reason?

- a) The dataset was labelled by emoticons; the first tokenizer keeps the brackets in `:)`/`:(`, while TF-IDF's default `token_pattern` drops them
- b) TF-IDF is always worse than one-hot
- c) Logistic Regression overfits on TF-IDF
- d) The test set is too small

<details><summary><b>Answer</b></summary>

**a)** The result is decided not by the encoding but by the symbols the tokenizer kept.

</details>

**A11.** In the same notebook, TF-IDF + KNN gave about 0.52 accuracy. Which explanation is most accurate?

- a) k was chosen too small
- b) The data is imbalanced
- c) In a sparse space with thousands of dimensions the distances become almost equal (the curse of dimensionality)
- d) No feature scaling was done

<details><summary><b>Answer</b></summary>

**c)** KNN is almost random in a sparse high-dimensional space.

</details>

**A12.** How does the compute cost of self-attention in a Transformer depend on the sequence length n?

- a) n
- b) n·log n
- c) n²
- d) It does not depend on n

<details><summary><b>Answer</b></summary>

**c)** Every token is compared with every other token: an n × n score matrix.

</details>

**A13.** What happens when the tokenizer vocabulary size V is increased?

- a) Sequences get longer
- b) There are more `[UNK]` tokens
- c) The model has fewer parameters
- d) Sequences get shorter, but the embedding and output layers get bigger

<details><summary><b>Answer</b></summary>

**d)** The embedding and output layers are V × d.

</details>

**A14.** What does the `Ġ` symbol mean in the GPT-2 tokenizer?

- a) A continuation piece inside a word
- b) A space before the token
- c) The end of a sentence
- d) An unknown byte

<details><summary><b>Answer</b></summary>

**b)** `" pugs"` → `Ġpugs`.

</details>

**A15.** How does byte-level BPE tokenize new text?

- a) With greedy longest-match
- b) With the Viterbi algorithm
- c) By applying the learned merge rules in the order they were learned
- d) By picking a random segmentation

<details><summary><b>Answer</b></summary>

**c)** The merge list is the tokenizer itself.

</details>

**A16.** In BERT's WordPiece tokenizer, what happens if a single character of a word is not in the vocabulary?

- a) The whole word becomes `[UNK]`
- b) Only that character becomes `[UNK]`
- c) The character is split into UTF-8 bytes
- d) The character is skipped

<details><summary><b>Answer</b></summary>

**a)** `bug` → `[UNK]` (because `b` is not in the vocabulary).

</details>

**A17.** Which tokens are never removed while training a Unigram LM tokenizer?

- a) The most frequent ones
- b) Single characters
- c) Whole words
- d) The longest tokens

<details><summary><b>Answer</b></summary>

**b)** That is why any word can still be segmented.

</details>

**A18.** In Unigram's subword regularization, a segmentation is sampled with probability proportional to $P(x)^\alpha$. If $\alpha \to \infty$:

- a) The distribution becomes almost uniform
- b) The shortest segmentation is always chosen
- c) The vocabulary shrinks
- d) The Viterbi (most probable) segmentation is always chosen

<details><summary><b>Answer</b></summary>

**d)** $\alpha \to 0$ gives a uniform distribution, $\alpha \to \infty$ gives Viterbi.

</details>

**A19.** What is the default value of `model_type` in SentencePiece?

- a) bpe
- b) char
- c) unigram
- d) word

<details><summary><b>Answer</b></summary>

**c)** `model_type = unigram` is the default.

</details>

**A20.** In SentencePiece with `byte_fallback=False`, how is a character never seen in training encoded?

- a) As byte tokens such as `<0xCA>`
- b) `<unk>`
- c) `▁`
- d) It is deleted from the text

<details><summary><b>Answer</b></summary>

**b)** With byte fallback on, it would be `<0xCA><0xBB>`.

</details>

**A21.** Uzbek text is split into far more tokens than English by the GPT-2 tokenizer (14 words → 33 tokens). The main reason:

- a) The BPE merges were learned mostly on English text
- b) Uzbek words are always longer
- c) The tokenizer does not support Latin letters
- d) Uzbek text has many spaces

<details><summary><b>Answer</b></summary>

**a)** The merges were learned on English web text.

</details>

**A22.** In $\text{Attention}(Q, K, V) = \text{softmax}\left(\dfrac{QK^T}{\sqrt{d_k}}\right)V$, why do we divide by $\sqrt{d_k}$?

- a) To reduce the number of parameters
- b) To hide future tokens
- c) To add position information
- d) Dot products of high-dimensional vectors are large, softmax becomes almost one-hot and the gradients vanish

<details><summary><b>Answer</b></summary>

**d)** In GPT-2 the scores are divided by $\sqrt{64} = 8$.

</details>

**A23.** Why does a Transformer need positional encoding?

- a) To speed up computation
- b) Attention sees the tokens as a set and does not know their order
- c) To reduce the vocabulary size
- d) To reduce overfitting

<details><summary><b>Answer</b></summary>

**b)** Without it, "dog bites man" and "man bites dog" look the same.

</details>

**A24.** What does masked (causal) self-attention in the decoder do?

- a) Each token sees only itself and the tokens before it
- b) It deletes padding tokens completely
- c) It hides the encoder output
- d) It sets random tokens to zero

<details><summary><b>Answer</b></summary>

**a)** The scores above the diagonal are set to $-\infty$.

</details>

**A25.** Which model type suits NER and sentiment classification best?

- a) Decoder-only (GPT)
- b) Encoder–decoder (T5)
- c) Encoder-only (BERT, RoBERTa)
- d) Only RNNs

<details><summary><b>Answer</b></summary>

**c)** The encoder sees the whole sentence in both directions.

</details>

**A26.** What is the classic choice for machine translation and summarization?

- a) Encoder-only (BERT)
- b) Only CNNs
- c) Bag of Words + Naive Bayes
- d) Encoder–decoder (T5, BART)

<details><summary><b>Answer</b></summary>

**d)** The encoder reads the source and the decoder generates the output.

</details>

**A27.** Over what does LayerNorm in GPT-2 compute the mean and variance?

- a) Over the 768 features of a single token
- b) Over all samples in the batch
- c) Over all tokens in the whole sequence
- d) Over the first token only

<details><summary><b>Answer</b></summary>

**a)** Unlike BatchNorm, it does not depend on the batch.

</details>

**A28.** The GPT-2 model in the notebook reports 163,009,536 parameters, while the official GPT-2 small is "124M". Where does the difference come from?

- a) Dropout parameters
- b) Weight tying: the official model reuses the token embedding matrix as the output layer
- c) The missing positional embedding
- d) LayerNorm parameters

<details><summary><b>Answer</b></summary>

**b)** 163,009,536 − 38,597,376 = 124,412,160.

</details>

**A29.** For an untrained (random) language model with a vocabulary of 50,257, what cross-entropy loss do you expect?

- a) 0.69
- b) 1.0
- c) 10.82
- d) 50,257

<details><summary><b>Answer</b></summary>

**c)** $\ln 50{,}257 \approx 10.82$

</details>

**A30.** When training GPT with a sliding window, how are the input and target built?

- a) The target is the input in reverse order
- b) The target is the input itself
- c) The target is the next document
- d) The target is the input shifted one token to the right

<details><summary><b>Answer</b></summary>

**d)** `target = ids[i+1 : i+max_length+1]`

</details>

---

## Part B. Open questions (3 points each, 3–6 sentences)

**B1.** Compare the rule-based, statistical and deep learning approaches to NLP. Give a drawback of each. Why is the DL approach dominant today?

<details><summary><b>Answer</b></summary>

**Rule-based** NLP uses hand-written if-then rules; it only answers specific queries, has no ML, and does not scale.

**Statistical** NLP uses ML to extract and classify text elements and assigns a probability to each meaning; it introduced word vectors and regression/Markov models, but the features are built by hand.

**Deep learning** NLP continues statistical NLP, but neural networks learn representations themselves from large amounts of raw text and speech. Its drawback is that it needs a lot of data and compute. It dominates today because accuracy keeps improving as data grows and no feature engineering is needed.

</details>

**B2.** Compare stemming and lemmatization (method, result, speed). Give an example for each. Why does `WordNetLemmatizer().lemmatize("running")` return `running`, and how can this be fixed?

<details><summary><b>Answer</b></summary>

**Stemming** is rule-based: it chops off suffixes without knowing the meaning. It is fast, but the result may not be a real word (`studies` → `studi`, `easily` → `easili`).

**Lemmatization** uses a dictionary and the part of speech to return the base form (lemma). The result is always a real word (`studies` → `study`, `feet` → `foot`, `better` → `good`), but it is slower.

`lemmatize("running")` returns `running` because without a POS the word is treated as a **noun**; `lemmatize("running", pos="v")` gives `run`. In practice, pass the output of a POS tagger (for example `nltk.pos_tag`) to the lemmatizer.

</details>

**B3.** Explain the difference between static (Word2Vec, GloVe) and contextual (BERT) embeddings, using the word "bank" as an example. What does the King − Man + Woman ≈ Queen example show?

<details><summary><b>Answer</b></summary>

A static embedding gives each word one fixed vector: "bank" has the same vector in "river bank" and in "bank account". A contextual embedding (BERT) computes the vector by attending to the other words in the sentence, so the two "bank"s get different vectors. Static vectors are cheap and pre-trained; contextual vectors are more accurate but expensive to compute.

King − Man + Woman ≈ Queen shows that relations of meaning (gender, title) are encoded as **linear directions** in the embedding space.

</details>

**B4.** Why do LLMs use **subword** tokens rather than words or characters? Explain the trade-off in choosing the vocabulary size, and the unfairness of tokenizers across languages, using Uzbek as an example.

<details><summary><b>Answer</b></summary>

At the word level the vocabulary has millions of entries and any new word becomes `[UNK]` (run/runs/running are not connected). At the character level the vocabulary is small, but sequences are very long and the units carry no meaning. Subwords sit in between: frequent words are one token, rare ones are split into pieces, and with bytes as the base there is no OOV at all.

**Trade-off:** a larger V splits text into fewer tokens (cheaper, since attention is $n^2$, and a longer effective context), but the embedding and output layers ($V \times d$) grow; the trend is 32K → 128K → 256K.

**Unfairness:** the merges were learned mostly on English text, so Uzbek words are split into many pieces (14 words → 33 tokens). The same content costs more, the effective context is shorter, and modelling quality is lower. The fix is to train a tokenizer on an Uzbek corpus.

</details>

**B5.** What does SentencePiece change compared with byte-level BPE (at least four things)? Why is it convenient for languages without spaces and for Uzbek? What problem is there with the Uzbek letter "oʻ"?

<details><summary><b>Answer</b></summary>

(1) It works on raw text and does not pre-split on spaces; (2) the space becomes the visible symbol `▁` and is also added before the first word (dummy prefix), so `hugs` is a single type; (3) decoding is lossless; (4) NFKC normalization; (5) you can choose BPE or Unigram (`model_type`, default unigram); (6) byte fallback: an unknown character is split into `<0x..>` bytes instead of `<unk>`.

In languages without spaces (Chinese, Japanese, Thai) text cannot be pre-split into words, and SentencePiece does not need that.

In Uzbek, the mark in "oʻ" can be written as ʻ (U+02BB), ‘ (U+2018) or ' (U+0027). NFKC does not unify them, so one word gets tokenized in several different ways; a dedicated normalization rule is needed.

</details>

**B6.** Which limitations of RNN/LSTM and CNN led to the Transformer? How does attention solve them, and what is the cost?

<details><summary><b>Answer</b></summary>

An RNN/LSTM works sequentially: step t waits for step t−1, so it cannot be parallelized on a GPU and is slow. Information from far away also passes through many steps and fades (vanishing gradient). A CNN sees local windows and needs many layers for long-range dependencies.

Attention connects any two tokens **directly** (path length 1), computes all positions **in parallel**, and sees the global context.

The cost: the score matrix is n × n, so compute and memory grow as $n^2$; this is why context length is limited (1,024 in GPT-2).

</details>

**B7.** Explain in your own words the role of the Query, Key and Value vectors. Why is multi-head attention better than one large attention?

<details><summary><b>Answer</b></summary>

The **Query** is what the current token "is looking for"; each token's **Key** announces "what it contains"; the Q·K scores measure which tokens matter for the current token. The **Value** is the content a token passes on if it is chosen; the output is the average of the Values weighted by the softmax. Q, K and V come from the same embedding through three different learned matrices.

**Multi-head:** a single attention gives one weight distribution per row, so it can only attend to one kind of relation at a time. Several heads (12 × 64 in GPT-2) learn different relations in parallel (syntax, coreference, nearby words), and `out_proj` combines them. The number of parameters is almost the same as with one large head.

</details>

**B8.** Compare encoder-only, decoder-only and encoder–decoder models: name two models and two tasks for each. In which type is masked attention needed, and why?

<details><summary><b>Answer</b></summary>

**Encoder-only** (BERT, RoBERTa): sees the sentence in both directions; used for classification, sentiment, NER and getting embeddings.

**Decoder-only** (GPT-3/4, LLaMA, Falcon): generates left to right; used for chatbots, writing text and code, dialogue.

**Encoder–decoder** (T5, BART): the encoder reads the input and the decoder writes the output while looking at it through cross-attention; used for translation, summarization, paraphrasing.

**Masked attention** is needed in the decoder (decoder-only models and the decoder half of encoder–decoder models): during generation the future tokens do not exist yet. In training, a token must not see the future either; otherwise the model would just copy the next token and learn nothing.

</details>

**B9.** Explain the data preparation steps for training GPT-2. Why (1) is the `Label` column not needed, (2) is no heavy cleaning done as in classic NLP, (3) is the train/val split done **before** splitting into windows?

<details><summary><b>Answer</b></summary>

Steps: load the CSV → join all the text into one string → remove `\n` → tokenize with tiktoken's GPT-2 BPE → 90/10 train/val → sliding window (input and a target shifted by one token) → DataLoader.

(1) In a language model, each token's "label" is the next token: the text supervises itself (self-supervised), so no class label is needed.

(2) The model has to learn to write real text: punctuation, capital letters, numbers and stopwords are part of that text; deleting them would stop the model from generating them. Only formatting (`\n`) is removed.

(3) If the text were split into windows first, a window on the boundary could mix train and val tokens. Splitting first keeps the validation loss honest (no data leakage).

</details>

**B10.** Explain the role of LayerNorm, residual (shortcut) connections, the feed-forward layer (GELU) and dropout in a GPT-2 transformer block. If the train loss falls while the validation loss starts rising, what does that mean and what should be done?

<details><summary><b>Answer</b></summary>

**LayerNorm** brings each token vector to mean 0 and variance 1 (with $\gamma$, $\beta$). It keeps activations stable across 12 layers, speeds up training and reduces sensitivity to the learning rate.

**Residual** connections add the input to the output: the gradient flows straight through the blocks, which reduces vanishing gradients.

The **feed-forward** layer (768 → 3,072 → 768, GELU) processes each token separately; it adds nonlinearity and stores patterns and facts. GELU is smooth and not completely zero for negative inputs.

**Dropout** (10%) reduces overfitting and is active only in `model.train()`.

Train falling while val rises means **overfitting** (memorization). Remedies: early stopping (keep the checkpoint with the best val), more data, stronger regularization (dropout, weight decay), a smaller model.

</details>

---

## Part C. Problem solving (5 points each)

**C1. Tweet cleaning pipeline.** Tweet:

```
RT @ali_dev: Sooooo happy with the new #NLP course!!! Learning tokenizers :) https://t.co/x7Yz
```

Apply the notebook's steps in order:

a) The text after `re.sub(r'^RT[\s]+', '', t)`, `re.sub(r'https?:\/\/.*[\r\n]*', '', t)` and `re.sub(r'#', '', t)`.

b) The result of `TweetTokenizer(preserve_case=False, strip_handles=True, reduce_len=True)` (a list of tokens).

c) The list after removing NLTK English stopwords and tokens in `string.punctuation` (`with` and `the` are stopwords; `new` is not).

d) Apply the Porter stemmer to the remaining tokens. Which tokens are no longer real words?

<details><summary><b>Answer</b></summary>

a) `'@ali_dev: Sooooo happy with the new NLP course!!! Learning tokenizers :) '` (RT, the link and `#` are removed; the space before the link remains).

b) `[':', 'sooo', 'happy', 'with', 'the', 'new', 'nlp', 'course', '!', '!', '!', 'learning', 'tokenizers', ':)']`
`@ali_dev` is removed (`strip_handles`), but the `:` after it stays; `Sooooo` → `sooo` (`reduce_len`); everything is lowercase; `:)` is a single token.

c) `['sooo', 'happy', 'new', 'nlp', 'course', 'learning', 'tokenizers', ':)']`. `with` and `the` are stopwords; `:` and `!` are in `string.punctuation`. `:)` has two characters, so it is not in the list of single punctuation characters and **stays**.

d) `['sooo', 'happi', 'new', 'nlp', 'cours', 'learn', 'token', ':)']`. Not real words: `happi`, `cours` (`sooo` was not a word to begin with). `tokenizers` → `token`: two words with different meanings fall onto the same stem. Lemmatization (`learning` → `learn` with `pos="v"`) would have kept real words.

</details>

**C2. BoW, TF-IDF and cosine similarity.** Three documents (lowercase, no punctuation):

- d1 = "the cat sat on the mat"
- d2 = "the dog sat"
- d3 = "a cat and a dog"

Formulas from the lecture: $TF(t, d) = \dfrac{\text{count of } t \text{ in } d}{\text{number of words in } d}$, $IDF(t) = \ln\dfrac{N}{df(t)}$.

a) Write the vocabulary (in alphabetical order) and find df and IDF for each word.

b) Compute the TF-IDF values of d1 and d3 (non-zero ones only).

c) Which word has the largest TF-IDF in d1? Why is it not "the", even though "the" appears twice?

d) Compute the cosine similarity between the **BoW** vectors of d2 and d3.

<details><summary><b>Answer</b></summary>

a) Vocabulary: a, and, cat, dog, mat, on, sat, the. N = 3.

| Word | df | $IDF = \ln(3/df)$ |
|---|---|---|
| a, and, mat, on | 1 | $\ln 3 \approx 1.099$ |
| cat, dog, sat, the | 2 | $\ln 1.5 \approx 0.405$ |

b) d1 (6 words): the $\frac{2}{6} = 0.333$, so $0.333 \cdot 0.405 = \mathbf{0.135}$; cat, sat $\frac{1}{6} \cdot 0.405 = \mathbf{0.068}$; mat, on $\frac{1}{6} \cdot 1.099 = \mathbf{0.183}$.

d3 (5 words): a $\frac{2}{5} \cdot 1.099 = \mathbf{0.439}$; and $\frac{1}{5} \cdot 1.099 = \mathbf{0.220}$; cat, dog $\frac{1}{5} \cdot 0.405 = \mathbf{0.081}$.

c) The largest in d1 are **mat** and **on** (0.183). The TF of "the" is twice as large, but it appears in 2 documents (IDF 0.405), while mat/on appear only in d1 (IDF 1.099): $0.333 \cdot 0.405 \lt 0.167 \cdot 1.099$.

d) BoW in vocabulary order: d2 = [0, 0, 0, 1, 0, 0, 1, 1], d3 = [2, 1, 1, 1, 0, 0, 0, 0]. The dot product is 1 (only "dog"); $\lVert d_2 \rVert = \sqrt{3}$, $\lVert d_3 \rVert = \sqrt{4 + 1 + 1 + 1} = \sqrt{7}$.

```math
\cos(d_2, d_3) = \frac{1}{\sqrt{3} \cdot \sqrt{7}} = \frac{1}{\sqrt{21}} \approx \mathbf{0.218}
```

</details>

**C3. Word vector arithmetic.** Simplified 3-dimensional vectors:

| Word | Vector |
|---|---|
| king | (0.8, 0.9, 0.1) |
| man | (0.7, 0.1, 0.1) |
| woman | (0.7, 0.1, 0.9) |
| queen | (0.8, 0.9, 0.9) |
| apple | (0.1, 0.2, 0.5) |

a) Compute r = king − man + woman.

b) Find the cosine similarity between r and queen, r and apple, r and king.

c) Which word is closest? In practice, why are king, man and woman excluded from the candidate list in this test?

<details><summary><b>Answer</b></summary>

a) $r = (0.8 - 0.7 + 0.7, 0.9 - 0.1 + 0.1, 0.1 - 0.1 + 0.9) = \mathbf{(0.8, 0.9, 0.9)}$

b) r is exactly equal to queen, so $\cos(r, \text{queen}) = \mathbf{1.000}$.

```math
\begin{aligned}
\cos(r, \text{apple}) &= \frac{0.08 + 0.18 + 0.45}{\sqrt{2.26} \cdot \sqrt{0.30}} = \frac{0.71}{0.8234} \approx \mathbf{0.862} \\
\cos(r, \text{king}) &= \frac{0.64 + 0.81 + 0.09}{\sqrt{2.26} \cdot \sqrt{1.46}} = \frac{1.54}{1.8165} \approx \mathbf{0.848}
\end{aligned}
```

c) The closest is **queen**. With real embeddings, r usually comes out very close to the input words (especially king), because r = king + (woman − man) and the difference vector is small. That is why king, man and woman are excluded from the candidates in the analogy test; otherwise the answer would often be "king".

</details>

**C4. BPE.** Corpus (word: frequency): `run`: 6, `runs`: 3, `gun`: 4, `guns`: 2, `sun`: 5. Words are split into characters; no space symbol is used.

a) Write the initial vocabulary.

b) Find the first **three** merges: for each iteration, list the two or three most frequent pairs with their counts.

c) After the three merges, how is each word of the corpus tokenized?

d) Using these three merges, tokenize `nun`, `runs` and `suns`. What problem does character-level BPE have with the word `fun`, and how does byte-level BPE solve it?

<details><summary><b>Answer</b></summary>

a) {r, u, n, s, g} (5 characters).

b)

- Iteration 1: u+n = 6 + 3 + 4 + 2 + 5 = **20**, r+u = 9, g+u = 6 → **u + n → un**.
- Iteration 2: r+un = **9**, g+un = 6, un+s = 5, s+un = 5 → **r + un → run**.
- Iteration 3: g+un = **6**, s+un = 5, run+s = 3, un+s = 2 → **g + un → gun**.

c) run → [run]; runs → [run, s]; gun → [gun]; guns → [gun, s]; sun → [s, un].

d) The merges are applied in order: `nun` → n u n → (u+n) **[n, un]**; `runs` → **[run, s]**; `suns` → s u n s → **[s, un, s]** (no s+un merge was learned).

`fun`: `f` is not in the initial vocabulary, so in character-level BPE it becomes `[UNK]`. In byte-level BPE the initial vocabulary is 256 bytes and `f` is a byte too, so `fun` → [f, un]: no unknown token.

</details>

**C5. WordPiece.**

a) The following counts are given for the first iteration:

| Pair | count(ab) | count(a) | count(b) |
|---|---|---|---|
| t + ##h | 30 | 40 | 35 |
| ##q + ##u | 8 | 8 | 50 |
| ##x + ##y | 4 | 5 | 6 |
| ##e + ##r | 25 | 60 | 30 |

Compute the WordPiece score of each pair. Which pair does WordPiece merge, and which does BPE merge?

b) Vocabulary: `un, una, ##aff, ##ff, ##able, ##ing, ##er, ##s, play, p`. Tokenize `unaffable`, `players`, `playing` and `playful` with greedy longest-match-first. Show which prefixes are tried in each case. Is the result for `unaffable` a linguistically "correct" split?

<details><summary><b>Answer</b></summary>

a) The score is $\dfrac{\text{count}(ab)}{\text{count}(a) \cdot \text{count}(b)}$:

- t + ##h: 30/(40·35) = **0.0214**
- ##q + ##u: 8/(8·50) = **0.0200**
- ##x + ##y: 4/(5·6) = **0.1333**
- ##e + ##r: 25/(60·30) = **0.0139**

WordPiece merges **##x + ##y** (0.1333): it is rare, but its parts almost always occur together. BPE picks the most frequent pair, **t + ##h** (30).

b)

- `unaffable`: unaffable ✗, unaffabl ✗, unaffab ✗, unaffa ✗, unaff ✗, unaf ✗, **una ✓**; the rest "ffable": ##ffable ✗, ##ffabl ✗, ##ffab ✗, ##ffa ✗, **##ff ✓**; the rest "able": **##able ✓** → **[una, ##ff, ##able]**. The linguistically correct split would be un + aff + able. The greedy method takes the longest prefix (`una`) and ignores meaning.
- `players`: players … playe ✗, **play ✓**; "ers": ##ers ✗, **##er ✓**; "s": **##s ✓** → **[play, ##er, ##s]**.
- `playing`: **play**, then **##ing** → **[play, ##ing]**.
- `playful`: **play ✓**; "ful": ##ful ✗, ##fu ✗, ##f ✗ → cannot continue → the whole word is **[UNK]**.

</details>

**C6. Unigram LM.** Token probabilities: t 0.05, a 0.10, l 0.05, k 0.05, s 0.10, ta 0.02, al 0.04, lk 0.03, talk 0.08, alk 0.03, ks 0.02.

a) For `talks`, find the probability and $-\ln P$ of these segmentations: talk|s, t|alk|s, ta|lk|s, t|al|ks. Which is best?

b) The best segmentation of `talk` and its $-\ln P$?

c) Corpus: `talks` × 3, `talk` × 2. Compute the corpus loss $L = \sum \text{freq} \cdot (-\ln P(x^*))$.

d) If the token `talk` is removed (the other probabilities stay the same), what are the new best segmentations and how much does L grow (the token's score)? What is the score of the token `ks`, and what does it mean?

e) Subword regularization: if the choice is only between talk|s and t|alk|s, what are their shares at $\alpha = 1$ and $\alpha = 0.5$?

<details><summary><b>Answer</b></summary>

a) talk|s = 0.08 · 0.10 = **0.008** ($-\ln P$ = **4.828**, the best); t|alk|s = 0.05 · 0.03 · 0.10 = 0.00015 (8.805); ta|lk|s = 0.02 · 0.03 · 0.10 = 0.00006 (9.721); t|al|ks = 0.05 · 0.04 · 0.02 = 0.00004 (10.127).

b) `talk` → **talk**, P = 0.08, $-\ln P$ = **2.526**.

c)

```math
L = 3 \cdot 4.828 + 2 \cdot 2.526 = 14.485 + 5.052 \approx \mathbf{19.536}
```

d) Without `talk`: talks → **t|alk|s** (8.805), talk → **t|alk** (0.05 · 0.03 = 0.0015, $-\ln$ = 6.502).

```math
L = 3 \cdot 8.805 + 2 \cdot 6.502 = 26.415 + 13.005 \approx \mathbf{39.419} \qquad \text{score} \approx 39.419 - 19.536 = \mathbf{19.883}
```

`talk` is a very useful token. `ks` is not used in any best segmentation, so its score is **0**: it is the first candidate for removal.

e) $\alpha = 1$: $\frac{0.008}{0.008 + 0.00015} \approx$ **98.2%** and **1.8%**. $\alpha = 0.5$: $\sqrt{0.008} = 0.0894$, $\sqrt{0.00015} = 0.0122$, so $\frac{0.0894}{0.1017} \approx$ **87.9%** and **12.1%**. As $\alpha$ gets smaller the distribution flattens and the model sees more alternative segmentations.

</details>

**C7. Scaled dot-product attention.** Three tokens, $d_k = 2$. For simplicity, Q = K = X:

```math
X = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix} \qquad V = \begin{bmatrix} 1 & 0 \\ 0 & 2 \\ 1 & 1 \end{bmatrix}
```

a) Compute the matrix $S = \dfrac{QK^T}{\sqrt{2}}$.

b) Without a mask: the softmax weights and the output vector for token 3.

c) With a causal mask: the weights and outputs for all three tokens. Which rows differ from the unmasked case, and why does row 3 not change?

d) How is the mask written in PyTorch, and why is $-\infty$ used (not 0)?

<details><summary><b>Answer</b></summary>

a)

```math
QK^T = XX^T = \begin{bmatrix} 1 & 0 & 1 \\ 0 & 1 & 1 \\ 1 & 1 & 2 \end{bmatrix} \qquad S = \frac{XX^T}{\sqrt{2}} = \begin{bmatrix} 0.707 & 0 & 0.707 \\ 0 & 0.707 & 0.707 \\ 0.707 & 0.707 & 1.414 \end{bmatrix}
```

b) Row 3: $e^{0.707} = 2.028$, $e^{1.414} = 4.113$, so the weights are $\frac{[2.028, 2.028, 4.113]}{8.169} = \mathbf{[0.248, 0.248, 0.503]}$.

```math
\text{output} = 0.248 \cdot [1, 0] + 0.248 \cdot [0, 2] + 0.503 \cdot [1, 1] \approx \mathbf{[0.752, 1.000]}
```

c) Causal mask (above the diagonal → $-\infty$):

- Token 1: only itself → weights [1, 0, 0] → output **[1, 0]** (unmasked it was [0.401, 0.198, 0.401] → [0.802, 0.797]).
- Token 2: [0, 0.707] → softmax **[0.33, 0.67, 0]** → output 0.33·[1, 0] + 0.67·[0, 2] = **[0.33, 1.34]** (unmasked it was [0.599, 1.203]).
- Token 3: unchanged — **[0.248, 0.248, 0.503]**, **[0.752, 1.000]**, because the last token has no "future": it sees all the earlier tokens anyway.

d)

```python
mask = torch.triu(torch.ones(T, T), diagonal=1).bool()
scores = scores.masked_fill(mask, float("-inf"))
weights = torch.softmax(scores, dim=-1)
```

After softmax, $-\infty$ gives a weight of exactly **0**, and the remaining weights in the row still sum to 1. Setting the score to 0 would give a weight of $e^0 = 1$, so the future token would still be counted.

</details>

**C8. A small GPT: parameters and data.** Configuration: `vocab_size = 1000`, `context_length = 128`, `emb_dim = 64`, `n_heads = 4`, `n_layers = 2`, `qkv_bias = False`; feed-forward 64 → 256 → 64 (with bias), `out_proj` with bias, $\gamma$ and $\beta$ in every LayerNorm; output layer without bias.

a) Find the parameters of the token embedding, the positional embedding and the output layer. In what dimension does each attention head work?

b) Find the parameters of one transformer block (Q/K/V, out_proj, feed-forward, two LayerNorms).

c) The total number of parameters of the model (with the final LayerNorm), and the number with weight tying.

d) The text became 10,000 tokens. With `max_length = 256`, how many samples does `GPTDatasetV1` produce for `stride = 256` and for `stride = 128` (`range(0, len − max_length, stride)`)? With `batch_size = 8` and `drop_last=True` (stride 256), how many batches?

e) What loss do you expect from a random model? If the loss drops to 2.3, what is the perplexity and what does it mean?

<details><summary><b>Answer</b></summary>

a) Token embedding $1000 \cdot 64 = \mathbf{64{,}000}$; positional $128 \cdot 64 = \mathbf{8{,}192}$; output $64 \cdot 1000 = \mathbf{64{,}000}$. Each head works in $64 / 4 = \mathbf{16}$ dimensions.

b)

```math
\begin{aligned}
\text{Q, K, V} &: 3 \cdot 64 \cdot 64 = 12\,288 \\
\text{out\_proj} &: 64 \cdot 64 + 64 = 4\,160 \\
\text{feed-forward} &: 64 \cdot 256 + 256 + 256 \cdot 64 + 64 = 33\,088 \\
\text{two LayerNorms} &: 2 \cdot 2 \cdot 64 = 256 \\
\text{block} &= \mathbf{49\,792}
\end{aligned}
```

c)

```math
\text{Total} = 64\,000 + 8\,192 + 2 \cdot 49\,792 + 128 \ (\text{final LN}) + 64\,000 = \mathbf{235\,904}
```

With weight tying: $235{,}904 - 64{,}000 = \mathbf{171{,}904}$.

d) `range(0, 10000 − 256, 256)` = range(0, 9744, 256) → $\lceil 9744 / 256 \rceil$ = **39** samples. stride = 128: $\lceil 9744 / 128 \rceil$ = **77** samples (almost twice as many; they overlap). Batches: $\lfloor 39 / 8 \rfloor$ = **4** (the last 7 samples are dropped by `drop_last`).

e) Random model: $\ln 1000 \approx \mathbf{6.91}$ (perplexity = 1000: every token is equally likely). Loss 2.3 → perplexity $e^{2.3} \approx \mathbf{10}$: at each step the model "hesitates" as if choosing among about 10 tokens.

</details>
