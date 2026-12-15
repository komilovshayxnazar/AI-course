# Sample Exam — Artificial Intelligence (SOC4040)

The questions are based on the course lectures (1.1–10.1), the notebooks and the NLP notebooks in `NLP codes/`. They cover the three question types usually found on the exam: multiple choice, calculations, and theory/code.

**Suggested time:** 145 minutes. Try each question yourself first, then click **Answer** under it to check.

| Part | Type | Questions | Points |
|---|---|---|---|
| A | Multiple choice (one correct answer) | 36 | 36 × 1 = 36 |
| B | Calculation problems | 17 | 17 × 3 = 51 |
| C | Short theory answers | 10 | 10 × 2 = 20 |
| D | Working with code | 5 | 5 × 3 = 15 |
| | **Total** | | **122** |

NLP questions: A31–A36, B15–B17, C9–C10, D5. If you only want to review NLP, solve these on their own.

The Uzbek version of this exam (answer key at the end) is [Imtihon_savollari_namuna.md](Imtihon_savollari_namuna.md).

---

## Part A. Multiple choice

**A1.** What is the relationship between AI, ML and DL?

- a) DL ⊃ ML ⊃ AI
- b) AI ⊃ ML ⊃ DL
- c) ML ⊃ AI ⊃ DL
- d) They are independent fields

<details><summary><b>Answer</b></summary>

**b)** AI is the broadest field, ML is a part of it, and DL is a part of ML.

</details>

**A2.** Which model (2012) started the deep learning boom?

- a) Deep Blue
- b) AlphaGo
- c) AlexNet
- d) GPT-2

<details><summary><b>Answer</b></summary>

**c)** AlexNet (Krizhevsky, Sutskever, Hinton, 2012).

</details>

**A3.** Grouping customers by their purchasing behaviour is which type of learning?

- a) Supervised
- b) Unsupervised
- c) Reinforcement
- d) Semi-supervised

<details><summary><b>Answer</b></summary>

**b)** There are no labels, so this is clustering.

</details>

**A4.** What is an LLM "hallucination"?

- a) The model runs very slowly
- b) The model confidently states plausible but false information
- c) A tokenization error
- d) The model repeats its training data word for word

<details><summary><b>Answer</b></summary>

**b)** An LLM predicts plausible text; it does not "know" facts.

</details>

**A5.** What happens in gradient descent if the learning rate $\alpha$ is too large?

- a) The algorithm converges very slowly
- b) It can overshoot the minimum and diverge
- c) It always reaches the global minimum
- d) It has no effect

<details><summary><b>Answer</b></summary>

**b)** A small $\alpha$ is slow; a large $\alpha$ overshoots or diverges.

</details>

**A6.** What is a **disadvantage** of the normal equation compared with gradient descent?

- a) You have to choose $\alpha$
- b) It needs many iterations
- c) With very many features, computing $(X^TX)^{-1}$ is very slow
- d) It does not find the global minimum

<details><summary><b>Answer</b></summary>

**c)** Computing $(X^TX)^{-1}$ costs about $O(n^3)$.

</details>

**A7.** Which statement about polynomial regression is **true**?

- a) The model is nonlinear in its parameters
- b) The model is linear in its parameters; the nonlinearity is only in the features
- c) It can only be solved with gradient descent
- d) Test error always decreases as the degree grows

<details><summary><b>Answer</b></summary>

**b)** $w_1x + w_2x^2 + \dots$ is linear in $w$.

</details>

**A8.** What is the value of the sigmoid function at 0, $g(0)$?

- a) 0
- b) 1
- c) 0.5
- d) −1

<details><summary><b>Answer</b></summary>

**c)** $\dfrac{1}{1 + e^0} = 0.5$

</details>

**A9.** In logistic regression, what does $h_\theta(x) = 0.7$ mean?

- a) The model is correct 70% of the time
- b) $P(y = 1 \mid x; \theta) = 0.7$
- c) $P(y = 0 \mid x; \theta) = 0.7$
- d) The error is 0.3

<details><summary><b>Answer</b></summary>

**b)** $h_\theta(x)$ is the estimated probability that $y = 1$.

</details>

**A10.** With One-vs-All, how many binary classifiers are trained for 4 classes?

- a) 1
- b) 2
- c) 4
- d) 6

<details><summary><b>Answer</b></summary>

**c)** One per class.

</details>

**A11.** What happens to the model if the regularization parameter $\lambda$ is very large?

- a) Overfitting
- b) Underfitting
- c) Nothing changes
- d) Only $\theta_0$ decreases

<details><summary><b>Answer</b></summary>

**b)** The $\theta$ values shrink a lot and the model becomes too simple.

</details>

**A12.** Which metric matters most for cancer screening?

- a) Precision
- b) Recall
- c) Accuracy
- d) MAE

<details><summary><b>Answer</b></summary>

**b)** A false negative (missing the disease) is very dangerous.

</details>

**A13.** Which regression metric is in the **same units** as the target?

- a) MSE
- b) $R^2$
- c) RMSE
- d) All of them

<details><summary><b>Answer</b></summary>

**c)** $\text{RMSE} = \sqrt{\text{MSE}}$

</details>

**A14.** What is the main ("naive") assumption of Naive Bayes?

- a) The classes are equally frequent
- b) The features are independent of each other given the class
- c) The features are normally distributed
- d) There are no missing values in the data

<details><summary><b>Answer</b></summary>

**b)** Conditional independence given the class.

</details>

**A15.** How is the zero-frequency problem in Naive Bayes solved?

- a) Feature scaling
- b) Laplace smoothing
- c) PCA
- d) Pruning

<details><summary><b>Answer</b></summary>

**b)** Laplace (add-one) smoothing.

</details>

**A16.** Why is KNN called a "lazy" algorithm?

- a) It runs slowly
- b) It builds no model during training; it only stores the data
- c) It only works with a small k
- d) It uses gradient descent

<details><summary><b>Answer</b></summary>

**b)** All the computation happens at prediction time.

</details>

**A17.** Which distance do you get from the Minkowski distance with p = 1?

- a) Euclidean
- b) Manhattan
- c) Chebyshev
- d) Cosine

<details><summary><b>Answer</b></summary>

**b)** p = 1 gives Manhattan, p = 2 gives Euclidean.

</details>

**A18.** Which measure does the CART algorithm use to choose a split?

- a) Entropy
- b) Gini impurity
- c) Information gain ratio
- d) MSE only

<details><summary><b>Answer</b></summary>

**b)** ID3 uses entropy, CART uses Gini.

</details>

**A19.** What is the entropy of a node with two equal classes (50% / 50%)?

- a) 0
- b) 0.5
- c) 1
- d) 2

<details><summary><b>Answer</b></summary>

**c)** $-0.5\log_2 0.5 - 0.5\log_2 0.5 = 1$

</details>

**A20.** How do the trees in a Random Forest differ from each other?

- a) Each is trained on all the data with all the features
- b) A bootstrap sample and a random subset of features at each split
- c) Each tree uses a different loss function
- d) The trees are built one after another, each fixing the previous one's errors

<details><summary><b>Answer</b></summary>

**b)** Bagging plus random features. Option (d) describes boosting.

</details>

**A21.** What happens in an SVM when C is large?

- a) The margin widens and more errors are allowed
- b) The margin narrows and fewer errors are allowed
- c) The kernel changes
- d) The support vectors disappear

<details><summary><b>Answer</b></summary>

**b)** Violations are punished heavily, so the margin is narrow.

</details>

**A22.** With an RBF kernel, if $\gamma$ is very large:

- a) The boundary is almost linear (underfit)
- b) The boundary wraps around every point (overfit)
- c) It has no effect
- d) The model turns into a polynomial kernel

<details><summary><b>Answer</b></summary>

**b)** Each point becomes an "island" and almost every point is a support vector.

</details>

**A23.** How should `StandardScaler` be used to avoid data leakage?

- a) `fit` on all the data, then split
- b) `fit` on train, `transform` on train and test
- c) `fit` on test, `transform` on train
- d) Separate `fit_transform` on train and on test

<details><summary><b>Answer</b></summary>

**b)** The golden rule: `fit` only on the training data.

</details>

**A24.** Which scaler suits a feature with many outliers best?

- a) MinMaxScaler
- b) StandardScaler
- c) RobustScaler
- d) LabelEncoder

<details><summary><b>Answer</b></summary>

**c)** The median and IQR are robust to outliers.

</details>

**A25.** "High earners hide their income" — which missing-value mechanism is this?

- a) MCAR
- b) MAR
- c) MNAR
- d) This is not a missing value

<details><summary><b>Answer</b></summary>

**c)** Whether the value is missing depends on the value itself.

</details>

**A26.** How does K-Means++ choose the next centroid?

- a) At random, with equal probability
- b) With probability proportional to $D(x)^2$, the squared distance to the nearest centroid
- c) Deterministically, the farthest point
- d) The cluster mean

<details><summary><b>Answer</b></summary>

**b)** $P(x) \propto D(x)^2$

</details>

**A27.** In PCA, the first principal component (PC1) is:

- a) The direction of smallest variance
- b) The direction of largest variance
- c) The most important original feature
- d) The direction most correlated with the target

<details><summary><b>Answer</b></summary>

**b)** Maximum variance = maximum information.

</details>

**A28.** Why does a neural network need a nonlinear activation function?

- a) To speed up training
- b) Without it, a stack of layers equals a single linear function
- c) To remove overfitting
- d) To reduce the number of parameters

<details><summary><b>Answer</b></summary>

**b)** A composition of linear functions is a linear function.

</details>

**A29.** How many learnable parameters does a max pooling layer have?

- a) $F^2$
- b) $F^2 \cdot C$
- c) 0
- d) Only a bias

<details><summary><b>Answer</b></summary>

**c)** Pooling only takes the maximum or the average.

</details>

**A30.** Which of these is a **one-stage** detector?

- a) Faster R-CNN
- b) Mask R-CNN
- c) YOLO
- d) R-CNN

<details><summary><b>Answer</b></summary>

**c)** YOLO, SSD and RetinaNet are one-stage detectors.

</details>

**A31.** Which pair does the WordPiece tokenizer merge during training?

- a) The most frequent adjacent pair
- b) The pair with the highest score $\dfrac{\text{count}(ab)}{\text{count}(a) \cdot \text{count}(b)}$
- c) The pair whose removal increases the corpus loss the least
- d) A random pair

<details><summary><b>Answer</b></summary>

**b)** Option (a) is BPE, option (c) is Unigram.

</details>

**A32.** Why does byte-level BPE (GPT-2) not need an `[UNK]` token?

- a) Its vocabulary is huge (1 million tokens)
- b) The base vocabulary is 256 bytes, and any text is a sequence of bytes
- c) Unknown words are deleted from the text
- d) The Viterbi algorithm replaces an unknown word with the closest word

<details><summary><b>Answer</b></summary>

**b)** 256 bytes cover everything; even `é` is encoded, as `Ã ©`.

</details>

**A33.** How is a Unigram LM tokenizer trained?

- a) It starts from a small vocabulary and grows by merging pairs
- b) It starts from a large vocabulary and removes the tokens whose removal increases the loss the least
- c) Text is only split on spaces
- d) With the help of a BERT model

<details><summary><b>Answer</b></summary>

**b)** Unigram shrinks the vocabulary (pruning).

</details>

**A34.** What does the `▁` (U+2581) symbol mean in SentencePiece?

- a) A continuation piece inside a word (like `##`)
- b) A space, i.e. the start of a new word
- c) An unknown character
- d) The end of a sentence

<details><summary><b>Answer</b></summary>

**b)** The space becomes a visible symbol, so decoding is lossless.

</details>

**A35.** What does the Porter stemmer turn `studies` into?

- a) study
- b) studi
- c) studies
- d) stud

<details><summary><b>Answer</b></summary>

**b)** Stemming may not produce a real word; lemmatization gives `study`.

</details>

**A36.** With the classic $\text{IDF} = \log\dfrac{N}{df(t)}$, what is the IDF of a word that appears in **every** document of the corpus?

- a) 1
- b) 0
- c) N
- d) Infinity

<details><summary><b>Answer</b></summary>

**b)** $\log\dfrac{N}{N} = \log 1 = 0$

</details>

---

## Part B. Calculation problems

**B1. Gradient descent (one step).** Data: (1, 2), (2, 4), (3, 6). Hypothesis $h_\theta(x) = \theta_0 + \theta_1 x$, starting from $\theta_0 = \theta_1 = 0$, $\alpha = 0.1$.

a) Compute the initial $J(\theta_0, \theta_1)$.

b) Find $\theta_0$ and $\theta_1$ after one iteration.

<details><summary><b>Answer</b></summary>

a) $h = 0$, so

```math
J = \frac{1}{2 \cdot 3}(4 + 16 + 36) = \frac{56}{6} \approx \mathbf{9.33}
```

b)

```math
\begin{aligned}
\frac{\partial J}{\partial \theta_0} &= \tfrac{1}{3}(-2 - 4 - 6) = -4 \\
\frac{\partial J}{\partial \theta_1} &= \tfrac{1}{3}(-2 - 8 - 18) = -9.33 \\
\theta_0 &= 0 - 0.1 \cdot (-4) = \mathbf{0.4} \\
\theta_1 &= 0 - 0.1 \cdot (-9.33) = \mathbf{0.933}
\end{aligned}
```

Both parameters are updated at the same time.

</details>

**B2. Cost function.** $h_\theta(x) = \theta_1 x$, data (1, 1), (2, 2), (3, 3). Compute $J(0.5)$ and $J(1)$. Which $\theta_1$ is optimal?

<details><summary><b>Answer</b></summary>

$J(0.5) = \frac{1}{6}(0.25 + 1 + 2.25) = \mathbf{0.583}$; $J(1) = \mathbf{0}$. The optimal value is $\theta_1 = 1$: the line passes through every point.

</details>

**B3. Logistic regression.** $\theta = [-3, 1, 1]$ for $(\theta_0, \theta_1, \theta_2)$.

a) Write the equation of the decision boundary.

b) Compute $h_\theta(x)$ for the point x = (2, 2) and give its class.

c) Which class does x = (1, 1) belong to?

<details><summary><b>Answer</b></summary>

a) $-3 + x_1 + x_2 = 0 \iff \mathbf{x_1 + x_2 = 3}$

b) $z = -3 + 2 + 2 = 1$, so $h_\theta = \frac{1}{1 + e^{-1}} \approx \mathbf{0.731} \ge 0.5$, giving $\mathbf{y = 1}$.

c) $z = -3 + 1 + 1 = -1 \lt 0$, so $h_\theta \approx 0.269$, giving $\mathbf{y = 0}$.

</details>

**B4. BCE loss.** For one example the true label is y = 1. What is the loss if the model outputs $\hat{y} = 0.8$? And if $\hat{y} = 0.2$? Explain the result.

<details><summary><b>Answer</b></summary>

$\hat{y} = 0.8$: $L = -\ln 0.8 \approx \mathbf{0.223}$. $\hat{y} = 0.2$: $L = -\ln 0.2 \approx \mathbf{1.609}$.

When the model gives a low probability to the correct class, the loss rises sharply ($L \to \infty$ as $\hat{y} \to 0$).

</details>

**B5. Confusion matrix.** On the test set: TP = 30, FP = 10, FN = 20, TN = 40. Compute Accuracy, Precision, Recall and F1.

<details><summary><b>Answer</b></summary>

```math
\text{Accuracy} = \frac{70}{100} = \mathbf{0.70} \qquad
\text{Precision} = \frac{30}{40} = \mathbf{0.75} \qquad
\text{Recall} = \frac{30}{50} = \mathbf{0.60} \qquad
F_1 = \frac{2 \cdot 0.75 \cdot 0.6}{1.35} \approx \mathbf{0.667}
```

</details>

**B6. Regression metrics.** y = [3, 5, 2, 7], $\hat{y}$ = [2, 5, 4, 8]. Find MSE, RMSE, MAE and $R^2$.

<details><summary><b>Answer</b></summary>

Errors: 1, 0, −2, −1.

```math
\begin{aligned}
\text{MSE} &= \frac{1 + 0 + 4 + 1}{4} = \mathbf{1.5} \qquad \text{RMSE} \approx \mathbf{1.225} \qquad \text{MAE} = \frac{4}{4} = \mathbf{1.0} \\
\bar{y} &= 4.25 \qquad SS_{tot} = 1.5625 + 0.5625 + 5.0625 + 7.5625 = 14.75 \qquad SS_{res} = 6 \\
R^2 &= 1 - \frac{6}{14.75} \approx \mathbf{0.593}
\end{aligned}
```

</details>

**B7. Naive Bayes (homework from the slides).** Using the likelihood tables from the shop example, find the probability that a customer does **not** buy when **Day = Weekday, Discount = No, Free Delivery = Yes**. Does the customer buy?

Table: $P(\text{Weekday} \mid \text{Yes}) = 4/10$, $P(\text{Weekday} \mid \text{No}) = 1/5$; $P(\text{Disc} = \text{No} \mid \text{Yes}) = 2/10$, $P(\text{Disc} = \text{No} \mid \text{No}) = 3/5$; $P(\text{FD} = \text{Yes} \mid \text{Yes}) = 9/10$, $P(\text{FD} = \text{Yes} \mid \text{No}) = 2/5$; $P(\text{Yes}) = 10/15$, $P(\text{No}) = 5/15$.

<details><summary><b>Answer</b></summary>

The denominator $P(B)$ is the same for both classes, so it is enough to compare the numerators and normalize:

```math
\begin{aligned}
\text{No:} &\quad \tfrac{1}{5} \cdot \tfrac{3}{5} \cdot \tfrac{2}{5} \cdot \tfrac{5}{15} = \mathbf{0.016} \\
\text{Yes:} &\quad \tfrac{4}{10} \cdot \tfrac{2}{10} \cdot \tfrac{9}{10} \cdot \tfrac{10}{15} = \mathbf{0.048} \\
P(\text{No} \mid B) &= \frac{0.016}{0.016 + 0.048} = \mathbf{0.25}
\end{aligned}
```

$P(\text{Yes} \mid B) = 75\%$, so the customer **buys**.

</details>

**B8. KNN.** In the Iris example the new point is (5.2, 3.1). Distances and classes:

| Distance | 0.22 | 0.36 | 0.608 | 0.67 | 0.707 | 0.82 | 0.89 | 0.94 |
|---|---|---|---|---|---|---|---|---|
| Class | Setosa | Setosa | Setosa | Virginica | Setosa | Setosa | Versicolor | Versicolor |

a) What is the prediction with k = 3 and with k = 5?

b) Compute the Euclidean and Manhattan distances from (5.2, 3.1) to (5.8, 2.8).

<details><summary><b>Answer</b></summary>

a) k = 3: Setosa, Setosa, Setosa → **Setosa**. k = 5: 4 Setosa + 1 Virginica → **Setosa**.

b) Euclidean: $\sqrt{0.6^2 + 0.3^2} = \sqrt{0.45} \approx \mathbf{0.671}$. Manhattan: $0.6 + 0.3 = \mathbf{0.9}$.

</details>

**B9. Entropy and Information Gain.**

a) Parent node: 8 Yes / 4 No. What is its entropy?

b) Split: left 5 Yes / 2 No, right 3 Yes / 2 No. Compute the information gain. Is this a good split?

c) For Play Tennis (9 Yes / 5 No): IG(Outlook) = 0.247, IG(Humidity) = 0.152, IG(Wind) = 0.048. Which attribute becomes the root, and why?

<details><summary><b>Answer</b></summary>

a)

```math
E = -\tfrac{8}{12}\log_2\tfrac{8}{12} - \tfrac{4}{12}\log_2\tfrac{4}{12} \approx \mathbf{0.918}
```

b) $E(\text{left: } 5/2) \approx 0.863$, $E(\text{right: } 3/2) \approx 0.971$.

```math
IG = 0.918 - \left(\tfrac{7}{12} \cdot 0.863 + \tfrac{5}{12} \cdot 0.971\right) = 0.918 - 0.908 \approx \mathbf{0.010}
```

This is very small: the split hardly reduces uncertainty, so it is a bad split.

c) **Outlook**: it has the largest IG (0.247), so it reduces uncertainty the most. Its Overcast branch is pure (all Yes) and becomes a leaf.

</details>

**B10. SVM.** Hyperplane: w = (2, 1), b = −4.

a) Which side are the points (3, 1) and (1, 1) on? Which of them lies on a margin line?

b) Compute the margin width.

<details><summary><b>Answer</b></summary>

a) (3, 1): $2 \cdot 3 + 1 - 4 = \mathbf{3} \ge 1$, so it is in the positive class, outside the margin. (1, 1): $2 + 1 - 4 = \mathbf{-1}$, so it is in the negative class and lies exactly on the margin line $w \cdot x + b = -1$: it is a **support vector**.

b)

```math
\text{Margin} = \frac{2}{\lVert w \rVert} = \frac{2}{\sqrt{5}} \approx \mathbf{0.894}
```

</details>

**B11. CNN sizes and parameters.**

a) Input 227×227×3, 96 filters of 11×11, stride 4, padding 0. What are the output size and the number of parameters (with bias)?

b) Then 3×3 max pooling with stride 2. Output size and parameters?

c) Input 32×32×3, 10 filters of 5×5, stride 1, padding 2. Output and parameters?

d) Can a 3×3 filter be applied to a 7×7 input with stride 3? Why?

e) Compare the parameters (without bias) of a standard conv and a depthwise separable conv for 3×3, 64 → 128 channels.

<details><summary><b>Answer</b></summary>

a) $\frac{227 - 11 + 0}{4} + 1 = 55$, so the output is **55×55×96**. Parameters $= 11 \cdot 11 \cdot 3 \cdot 96 + 96 = \mathbf{34{,}944}$.

b) $\frac{55 - 3}{2} + 1 = 27$, so **27×27×96**, with **0** parameters.

c) $\frac{32 + 4 - 5}{1} + 1 = 32$, so **32×32×10**. Parameters $= (5 \cdot 5 \cdot 3 + 1) \cdot 10 = \mathbf{760}$.

d) **No**: $\frac{7 - 3}{3} + 1 = 2.33$ is not an integer, so the filter does not fit (padding is needed).

e) Standard: $3 \cdot 3 \cdot 64 \cdot 128 = \mathbf{73{,}728}$. Depthwise separable: $3 \cdot 3 \cdot 64 + 64 \cdot 128 = 576 + 8192 = \mathbf{8{,}768}$ (about 8.4 times fewer).

</details>

**B12. Pooling.** A 4×4 matrix:

```math
\begin{bmatrix} 2 & 8 & 1 & 3 \\ 4 & 6 & 0 & 5 \\ 7 & 1 & 9 & 2 \\ 3 & 3 & 4 & 8 \end{bmatrix}
```

Find the results of max pooling and average pooling with 2×2, stride 2.

<details><summary><b>Answer</b></summary>

```math
\text{max} = \begin{bmatrix} 8 & 5 \\ 7 & 9 \end{bmatrix}
\qquad
\text{average} = \begin{bmatrix} \frac{2+8+4+6}{4} & \frac{1+3+0+5}{4} \\[4pt] \frac{7+1+3+3}{4} & \frac{9+2+4+8}{4} \end{bmatrix} = \begin{bmatrix} 5 & 2.25 \\ 3.5 & 5.75 \end{bmatrix}
```

</details>

**B13. IoU and NMS.**

a) Box A: (0,0)–(4,4), box B: (2,2)–(6,6) (top-left – bottom-right). Find the IoU. By the IoU ≥ 0.5 criterion, is B a correct detection?

b) Three boxes for one object: Pc = 0.9, 0.8, 0.7. IoU(0.9; 0.8) = 0.7, IoU(0.9; 0.7) = 0.1. Which boxes remain after NMS (IoU threshold 0.5)?

c) YOLO: 13×13 grid, 5 anchors, 20 classes. What is the shape of the output tensor?

<details><summary><b>Answer</b></summary>

a) Intersection: (2,2)–(4,4), so 2×2 = 4. Union: 16 + 16 − 4 = 28. $\text{IoU} = \frac{4}{28} \approx \mathbf{0.143} \lt 0.5$, so it is **not correct**.

b) Take the highest Pc = 0.9. Its IoU with 0.8 is 0.7 ≥ 0.5, so 0.8 is discarded. Its IoU with 0.7 is 0.1 < 0.5, so 0.7 stays (probably a different object). Result: **0.9 and 0.7**.

c) $13 \times 13 \times 5 \times (5 + 20)$ = **13×13×5×25** (or 13×13×125).

</details>

**B14. Scaling, outliers, K-Means, PCA.**

a) x = [10, 20, 30, 40, 50]. Find the Min-Max value for x = 30, and the Z-score (population std) and Robust scaling value (Q1 = 20, Q3 = 40) for x = 50.

b) Q1 = 10, Q3 = 20. Find the IQR bounds. Which of {−8, 0, 34, 40} are outliers?

c) Points (1,1), (2,1), (8,8), (9,8); initial centroids (1,1) and (9,8). What are the centroids and the SSE after one iteration?

d) In the PCA example (X = [(4,11), (8,4), (13,5), (7,14)]) the eigenvalues are $\lambda_1 \approx 30.38$, $\lambda_2 \approx 6.62$. What share of the variance does PC1 explain?

<details><summary><b>Answer</b></summary>

a) Min-Max: $\frac{30 - 10}{50 - 10} = \mathbf{0.5}$. $\sigma = \sqrt{\frac{400 + 100 + 0 + 100 + 400}{5}} = \sqrt{200} \approx 14.14$, so $z = \frac{50 - 30}{14.14} \approx \mathbf{1.414}$. Robust: $\frac{50 - 30}{40 - 20} = \mathbf{1.0}$.

b) IQR = 10; the bounds are $[10 - 15, 20 + 15] = \mathbf{[-5, 35]}$. Outliers: **−8 and 40**.

c) (1,1), (2,1) go to cluster 1; (8,8), (9,8) go to cluster 2. New centroids: **(1.5, 1)** and **(8.5, 8)**. $\text{SSE} = 4 \cdot 0.5^2 = \mathbf{1.0}$.

d) $\frac{30.38}{30.38 + 6.62} = \frac{30.38}{37} \approx \mathbf{82.1\%}$

</details>

**B15. BPE and WordPiece.** Corpus (word: frequency): `hug`: 10, `pug`: 5, `pun`: 12, `bun`: 4, `hugs`: 5. Words are split into characters; no space symbol is used.

a) Character-level BPE: find the first **three** merges and their counts.

b) WordPiece (`hug` → `h ##u ##g`): compute the score of every pair in the first iteration. Which pair is merged? How does this differ from the BPE choice?

c) WordPiece vocabulary: `b, h, p, ##g, ##n, ##s, ##u, ##gs, hu, hug`. Tokenize `hugs`, `bugs` and `mug` with greedy longest-match.

<details><summary><b>Answer</b></summary>

a) Pairs: u+g = 10 + 5 + 5 = 20, p+u = 17, u+n = 16, h+u = 15, g+s = 5, b+u = 4.

- Merge 1: **u + g → ug (20)**. Now: u+n = 16, h+ug = 15, p+u = 12 (only `pun`), p+ug = 5, ug+s = 5.
- Merge 2: **u + n → un (16)**. Now: h+ug = 15, p+un = 12, b+un = 4, p+ug = 5.
- Merge 3: **h + ug → hug (15)**.

b) Unit counts: h 15, p 17, b 4, ##u 36, ##g 20, ##n 16, ##s 5. The score is $\frac{\text{count}(ab)}{\text{count}(a) \cdot \text{count}(b)}$:

- h+##u = 15/(15·36) = 0.0278
- p+##u = 17/(17·36) = 0.0278
- b+##u = 4/(4·36) = 0.0278
- ##u+##g = 20/(36·20) = 0.0278
- ##u+##n = 16/(36·16) = 0.0278
- **##g+##s = 5/(20·5) = 0.05**, so **##gs** is merged.

BPE picks the most frequent pair (u+g, 20). WordPiece picks the pair whose parts are rare on their own: `##s` only ever follows `##g`.

c) `hugs` → `hug` (longest prefix), the rest `s` → **[hug, ##s]**. `bugs` → `b`, then `##ugs` and `##ug` are not in the vocabulary → `##u`, then `##gs` → **[b, ##u, ##gs]**. `mug` → `m` is not in the vocabulary → **[UNK]** (the whole word).

</details>

**B16. BoW and TF-IDF.** Three documents: d1 = "good movie", d2 = "bad movie", d3 = "good good plot". Vocabulary order: [bad, good, movie, plot].

a) Write the Bag of Words vector of each document.

b) Compute $\text{IDF} = \ln\dfrac{N}{df}$ for each word.

c) Find the TF-IDF vector of d3 (TF = raw count). Which word has the largest weight in d3, and why?

<details><summary><b>Answer</b></summary>

a) d1 = [0, 1, 1, 0], d2 = [1, 0, 1, 0], d3 = [0, 2, 0, 1].

b) N = 3. df: bad 1, good 2, movie 2, plot 1. IDF: bad = $\ln 3 \approx \mathbf{1.099}$, good = $\ln 1.5 \approx \mathbf{0.405}$, movie ≈ **0.405**, plot ≈ **1.099**.

c) $d_3 = [0, 2 \cdot 0.405, 0, 1 \cdot 1.099] = \mathbf{[0, 0.811, 0, 1.099]}$. Even though `good` appears twice, `plot` gets the larger weight: it occurs in only one document, so it separates d3 from the others better.

</details>

**B17. Unigram LM, Viterbi.** Token probabilities: h 0.05, u 0.20, g 0.10, s 0.10, hu 0.05, ug 0.15, gs 0.05, hug 0.10 (use ln).

a) Find the probability of all 6 segmentations of `hugs`. Which is best, and what is its $-\ln P$?

b) Corpus: `hugs` × 4, `hug` × 6. Compute the corpus loss $L = \sum \text{freq} \cdot (-\ln P(x^*))$.

c) If the token `hug` is removed from the vocabulary (assume the other probabilities stay the same), what are the new best segmentations and how much does L increase? Why is this number needed in Unigram training?

<details><summary><b>Answer</b></summary>

a) hug|s = 0.10·0.10 = **0.01** ($-\ln P$ = **4.605**, the best); hu|gs = 0.0025; h|ug|s = 0.00075; h|u|gs = 0.0005; hu|g|s = 0.0005; h|u|g|s = 0.0001.

b) `hug` → `hug`, $-\ln 0.10 = 2.303$.

```math
L = 4 \cdot 4.605 + 6 \cdot 2.303 = 18.42 + 13.82 \approx \mathbf{32.24}
```

c) `hugs` → hu|gs ($-\ln 0.0025 = 5.991$); `hug` → h|ug ($-\ln 0.0075 = 4.893$).

```math
L = 4 \cdot 5.991 + 6 \cdot 4.893 \approx 23.97 + 29.36 = \mathbf{53.32}
```

So L increases by **≈ 21.09**. This is the token's **score**: in each iteration Unigram removes the tokens with the smallest scores. The score of `hug` is large, so it stays in the vocabulary.

</details>

---

## Part C. Short theory questions (2–5 sentences)

**C1.** Explain overfitting and underfitting in terms of bias and variance. Name two remedies for each.

<details><summary><b>Answer</b></summary>

Underfitting is **high bias**: the model is too simple and does badly on both train and test. Remedies: a more complex model or more features (raise the polynomial degree), lower $\lambda$.

Overfitting is **high variance**: excellent on train, poor on new data. Remedies: regularization (L1/L2), fewer features, more data or augmentation, pruning a tree, a larger k in KNN, Random Forest.

</details>

**C2.** Logistic regression and SVM both find a separating hyperplane. What is the main difference between them?

<details><summary><b>Answer</b></summary>

Logistic regression is a **probabilistic** approach: it minimizes log-loss, uses all the points and outputs $P(y=1 \mid x)$. SVM is **geometric and margin-based**: it maximizes the distance from the boundary to the nearest points (the margin), depends only on the support vectors, and builds nonlinear boundaries through kernels.

</details>

**C3.** What is the kernel trick, and why is it computationally useful? Compare the polynomial and RBF kernels.

<details><summary><b>Answer</b></summary>

When data is mapped into a higher-dimensional space ($\varphi$) it can become linearly separable. The SVM dual only needs dot products, so instead of computing $\varphi$ explicitly we use $K(x, z) = \varphi(x)^T\varphi(z)$: one dot product and a power are enough.

The polynomial kernel $(\gamma x^Tz + r)^d$ is finite-dimensional and captures global shapes (circles, XOR); it becomes unstable for large d. The RBF kernel $\exp(-\gamma\lVert x - z \rVert^2)$ is infinite-dimensional and measures local similarity; it is the universal default, but it is sensitive to $\gamma$ and to scaling.

</details>

**C4.** A fraud dataset is 99.8% normal and 0.2% fraud. Why is accuracy a bad metric here? Which metrics and which methods (at least two) help? Where is SMOTE applied?

<details><summary><b>Answer</b></summary>

A model that always says "normal" gets 99.8% accuracy but never catches a single fraud. Use precision, recall, F1 and PR-AUC instead. Methods: SMOTE / ADASYN / Borderline-SMOTE, `class_weight='balanced'`, focal loss, a stratified split. **SMOTE is applied only to the training data**, after the train/test split.

</details>

**C5.** What is the difference between label encoding and one-hot encoding? When does label encoding give wrong results? What is recommended for a column with hundreds of categories?

<details><summary><b>Answer</b></summary>

Label encoding gives each category an integer (0, 1, 2). It is only correct for **ordinal** categories (small < medium < large). Applied to unordered categories (cities), the model "learns" a fake order or distance (Bukhara = 2 > Tashkent = 0). One-hot creates a separate 0/1 column per category. For hundreds of categories one-hot blows up the dimension, so **target encoding** or **entity embeddings** inside a neural network are recommended.

</details>

**C6.** Write the steps of the K-Means algorithm. Name its three main problems and their solutions.

<details><summary><b>Answer</b></summary>

(1) Choose K initial centroids; (2) assign each point to the nearest centroid; (3) update each centroid to the mean of its cluster; (4) repeat 2–3 until convergence.

Problems: choosing K → the **elbow** method; random initialization → **K-Means++**; sensitivity to outliers → remove outliers first or use a robust variant; clusters of different sizes or densities → increase K or use another algorithm.

</details>

**C7.** How is the chain rule used in backpropagation? Write $\dfrac{\partial L}{\partial w_{11}}$ as a chain for a 2–2–1 network.

<details><summary><b>Answer</b></summary>

The loss depends on the output, the output depends on the hidden activations, and the activations depend on the weights. So the derivatives are multiplied and the error is propagated backwards from the output:

```math
\frac{\partial L}{\partial w_{11}} = \frac{\partial L}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial a_1} \cdot \frac{\partial a_1}{\partial w_{11}}, \qquad \frac{\partial L}{\partial \hat{y}} = 2(\hat{y} - y) \ \text{(for MSE)}
```

Then every weight is updated with $w := w - \alpha \dfrac{\partial L}{\partial w}$.

</details>

**C8.** Compare two-stage and one-stage detectors (an example, an advantage and a disadvantage of each). What is an anchor box and why is it needed?

<details><summary><b>Answer</b></summary>

Two-stage (R-CNN, Fast/Faster R-CNN, Mask R-CNN): first region proposals, then classification and box refinement. More accurate and better on small objects, but slow.

One-stage (YOLO, SSD, RetinaNet): class and box in a single pass. Fast enough for real time, historically a bit less accurate.

An **anchor box** is a box with a predefined size and aspect ratio (it is not learned during training); the model predicts an offset and scale relative to it. This makes it easier to detect objects of different shapes and sizes, and several objects in one grid cell.

</details>

**C9.** Compare the BPE, WordPiece and Unigram LM tokenizers: training direction, selection criterion, and how new text is tokenized (inference). How is SentencePiece related to them?

<details><summary><b>Answer</b></summary>

**BPE**: starts from characters (256 bytes in GPT-2) and grows the vocabulary by merging the most frequent adjacent pair; at inference the merges are applied in the order they were learned.

**WordPiece** (BERT): grows the vocabulary the same way, but picks pairs by the score $\frac{\text{count}(ab)}{\text{count}(a) \cdot \text{count}(b)}$; word-internal pieces are marked with `##`. At inference only the vocabulary is kept and **greedy longest-match** is used; if nothing matches, the word becomes `[UNK]`.

**Unigram LM**: starts from a large vocabulary and shrinks it by removing the tokens whose removal increases the corpus loss the least; at inference **Viterbi** finds the most probable segmentation (during training, sampling in proportion to $P(x)^\alpha$ gives subword regularization).

**SentencePiece** is not a separate algorithm but a toolkit that runs BPE or Unigram on raw text: NFKC, space → `▁`, lossless decoding, byte fallback.

</details>

**C10.** In the tweet sentiment notebook, the same Logistic Regression got **99.7%** accuracy with one-hot vectors and **75.7%** with TF-IDF. What is the main reason for this gap? What conclusion should be drawn?

<details><summary><b>Answer</b></summary>

The dataset was labelled by emoticons: positive tweets contain `:)`, negative ones `:(`. The tokenizer used for one-hot keeps the brackets as tokens, so the model in practice answers by looking only at the bracket. The default `token_pattern` of `TfidfVectorizer` drops punctuation, so the TF-IDF model has to learn from the real words — a harder task.

Conclusion: the gap comes not from the encoding method but from **what the tokenizer kept**. Check for symbols tied directly to the label (label leakage), and compare methods with the same tokenization.

</details>

---

## Part D. Working with code

**D1.** Fill in the blanks of vectorized gradient descent for linear regression:

```python
m = len(X_fin)
theta = np.zeros((4, 1))
for it in range(iterations):
    h_x   = ______________________
    error = h_x - y
    loss  = ______________________          # J(θ)
    theta = theta - learning_rate * ______________________ / m
```

<details><summary><b>Answer</b></summary>

```python
h_x   = np.dot(X_fin, theta)                 # or X_fin @ theta
loss  = np.sum(error ** 2) / (2 * m)
theta = theta - learning_rate * np.dot(X_fin.T, error) / m
```

</details>

**D2.** The code below has **two** serious mistakes. Find and fix them.

```python
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
X_res, y_res = SMOTE().fit_resample(X, y)
X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.fit_transform(X_test)
```

<details><summary><b>Answer</b></summary>

1. **SMOTE is applied to all the data before the split**, so synthetic points end up in the test set (leakage; the test is not realistic). Fix: first `train_test_split`, then `SMOTE().fit_resample(X_train, y_train)` only.
2. **The scaler is `fit` again on test.** Fix: `X_test = scaler.transform(X_test)`.

(Extra: with imbalanced data, adding `stratify=y` is good practice.)

</details>

**D3.** What is missing from this K-Means loop? Write the missing line.

```python
for iteration in range(max_iters):
    distances   = np.linalg.norm(X[:, np.newaxis] - centroids, axis=2)
    cluster_idx = np.argmin(distances, axis=1)
    cost        = np.sum((X - centroids[cluster_idx]) ** 2)
    # ???
```

<details><summary><b>Answer</b></summary>

The centroid update step is missing:

```python
centroids = np.array([X[cluster_idx == k].mean(axis=0) for k in range(K)])
```

(Optional: `break` out of the loop if the centroids stop changing.)

</details>

**D4.** The PyTorch model below is for binary classification. Read the code and answer the questions:

```python
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(2, 10)
        self.act    = nn.ReLU()
        self.output = nn.Linear(10, 1)
        self.sig    = nn.Sigmoid()
    def forward(self, x):
        return self.sig(self.output(self.act(self.hidden(x))))
```

a) How many learnable parameters does the model have?

b) Which loss function fits: `nn.MSELoss` or `nn.BCELoss`? Why?

c) Write the four main steps of the training loop (with PyTorch functions).

d) Why are `model.eval()` and `torch.no_grad()` used at prediction time?

<details><summary><b>Answer</b></summary>

a) Linear(2, 10): $2 \cdot 10 + 10 = 30$; Linear(10, 1): $10 + 1 = 11$, so **41** in total.

b) **`nn.BCELoss`**: the output goes through a sigmoid and is a probability between 0 and 1, so cross-entropy fits binary classification (MSE is for regression).

c)

```python
optimizer.zero_grad()            # reset the gradients
loss = criterion(model(X), y)    # forward pass + loss
loss.backward()                  # backpropagation
optimizer.step()                 # update the weights
```

d) `model.eval()` switches the model to evaluation mode (Dropout and BatchNorm stop behaving as in training); `torch.no_grad()` turns off gradient computation, saving memory and time.

</details>

**D5.** Code for tweet sentiment classification:

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier
vec = TfidfVectorizer(lowercase=True, stop_words='english')
X = vec.fit_transform(tweets)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
model = KNeighborsClassifier().fit(X_train, y_train)
```

a) The code has data leakage. Where, and how is it fixed?

b) KNN gave about 0.52 accuracy (almost random). Why? Which model fits better?

c) What does each of the three parameters of `TweetTokenizer(preserve_case=False, strip_handles=True, reduce_len=True)` do?

d) Write a `re.sub` line that removes links (`http://...` or `https://...`) from a tweet.

<details><summary><b>Answer</b></summary>

a) `fit_transform` runs on all the data **before** the split, so the vocabulary and IDF have also seen the test tweets. Fix: first `train_test_split(tweets, y, ...)`, then `X_train = vec.fit_transform(tw_train)` and `X_test = vec.transform(tw_test)`.

b) TF-IDF vectors have thousands of dimensions and are very sparse; in such a space the distances become almost equal (the curse of dimensionality), so the nearest neighbours are meaningless. Linear models fit better: Logistic Regression, Multinomial Naive Bayes or a linear SVM (about 0.75 in the notebook).

c) `preserve_case=False` lowercases everything; `strip_handles=True` removes `@username` mentions; `reduce_len=True` shortens any letter repeated more than 3 times to 3 (`soooooo` → `sooo`).

d) `tweet = re.sub(r'https?:\/\/.*[\r\n]*', '', tweet)` (or the simpler `re.sub(r'https?://\S+', '', tweet)`).

</details>
