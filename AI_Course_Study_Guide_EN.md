# Artificial Intelligence (SOC4040) — Self-Study Guide

*O'zbekcha variant: [Qollanma_AI_kursi.md](Qollanma_AI_kursi.md)*

This guide is based on the 19 lectures (PDF/PPTX), 15 Jupyter notebooks (including the 3 in `NLP codes/`) and the Homework 2 guidelines in the course folder. Each section gives the core idea, the formulas, the worked example from the slides, common mistakes, and which notebook has the hands-on part.

**How to use it.** Read the sections in order — each builds on the previous one (for example, logistic regression reuses gradient descent from linear regression, and neural networks extend logistic regression). After each section, rewrite the matching notebook yourself, then solve the questions in `Imtihon_savollari_namuna.md`.

---

## Contents

1. [Introduction to AI](#1-introduction-to-ai-11)
2. [Machine learning and linear regression](#2-machine-learning-and-linear-regression-12-21)
3. [Logistic regression, multi-class classification, regularization](#3-logistic-regression-22)
4. [Model evaluation metrics](#4-model-evaluation-31)
5. [Naive Bayes and KNN](#5-naive-bayes-and-knn-32)
6. [Decision Tree and Random Forest](#6-decision-tree-and-random-forest-41)
7. [Support Vector Machine (SVM)](#7-support-vector-machine-42)
8. [Data preparation](#8-data-preparation-52)
9. [Unsupervised learning: K-Means and PCA](#9-unsupervised-learning-61-62)
10. [Deep learning: neural networks (DNN)](#10-neural-networks-71)
11. [Convolutional neural networks (CNN) and lightweight CNNs](#11-cnn-91-92)
12. [Object detection and segmentation](#12-object-detection-101)
13. [Sequence models: RNN, LSTM, GRU](#13-sequence-models-rnn-lstm-gru-111)
14. [Natural language processing (NLP): introduction, text preparation, encoding, tokenization](#14-natural-language-processing-nlp)
15. [Transformers and LLMs](#15-transformers-and-llms-13)
16. [Training GPT-2 from scratch](#16-training-gpt-2-from-scratch-132)
17. [Homework 2: training a CNN from scratch (Tiny ImageNet)](#17-homework-2-training-a-cnn-from-scratch-tiny-imagenet)
18. [Formula sheet (cheat sheet)](#18-formula-sheet)
19. [Study plan](#19-study-plan)

---

## Course at a glance

| Assessment | Weight |
|---|---|
| Attendance | 10% (8 or more absences — automatic "Fail"; medical notes are not accepted) |
| Mid-term exam | 25% |
| Final exam | 25% |
| Homework | 20% (2 × 10%) |
| Term project | 20% (teams of 4–6, CV / NLP / Generative AI) |
| Extra credit | up to 10 points |

Lecture notes (note-taking) are checked before the mid-term and final exams.

---

## 1. Introduction to AI (1.1)

### Key definitions
- **Artificial intelligence (AI)** — the field of building systems that perform tasks that normally require human intelligence. Four abilities: **perceive** (understand images, sound, text), **reason** (draw conclusions), **learn** (improve from experience), **act** (take actions in the world).
- **AI ⊃ ML ⊃ DL.**
  - AI — the broadest goal (hand-written rules count too).
  - ML — systems that learn patterns **from data** instead of hand-written rules.
  - DL — the part of ML that learns increasingly abstract representations with multi-layer neural networks.
- **6 main areas of AI:** NLP, knowledge representation, automated reasoning, machine learning, computer vision and speech recognition, robotics.

### History (remember the order)
Turing's "Imitation Game" (1950) → Dartmouth workshop, the term "Artificial Intelligence" (1956) → 1970s–80s: two "AI winters" → Deep Blue beats Kasparov (1997) → **AlexNet (2012)** — the deep learning boom → AlphaGo beats Lee Sedol (2016) → ChatGPT (2022).

### Three paradigms of ML
| Paradigm | Data | Examples |
|---|---|---|
| Supervised | (input, correct answer) pairs | Spam detection, house prices, X-ray diagnosis |
| Unsupervised | Unlabeled | Customer segmentation, anomaly detection, topic discovery |
| Reinforcement | Agent → action → reward/penalty | AlphaGo, walking robots, data-center cooling optimization |

### ML pipeline
Collect data → Train the model → Evaluate (on unseen data) → Deploy and predict → Monitor and retrain (the cycle repeats).

### Why deep learning now (≈2012)?
The idea has existed since the 1980s. Three factors came together: **data** (digital images, text, sensors), **compute** (GPU/TPU), **algorithms** (CNN, Transformer, training techniques).

### How an LLM works
1. **Tokenize** — the text is split into tokens (word pieces).
2. **Next-token prediction** — the model is trained to predict the next token from all previous tokens.
3. **Learning from scale** — grammar, facts and patterns from a huge corpus.
4. **Generation** — at inference time it produces tokens one at a time, sampling from the probabilities.

**Hallucination** — an LLM predicts plausible text; it does not "know" facts the way a database does, so it can state wrong information confidently.

### Limitations and responsibility
- Limitations: hallucination, no real understanding (pattern matching), brittleness (a small change — a big error), dependence on data (bias is inherited).
- **Bias examples:** face recognition systems have higher error rates for women and darker-skinned people (under-represented in the training set); hiring algorithms downgraded candidates based on gender-related signals.
- Future trends: multimodal AI, autonomous agents, small and efficient models, regulation (EU AI Act).

---

## 2. Machine learning and linear regression (1.2, 2.1)

**Notebooks:** `linear_regression.ipynb`, `polynomial_regression_numpy.ipynb`

### Definitions
- **Arthur Samuel (1959):** ML is the "field of study that gives computers the ability to learn without being explicitly programmed".
- **Supervised** learning has two types:
  - **Classification** — a discrete class: Logistic Regression, Decision Tree, Naive Bayes, KNN, SVM (spam, speech recognition).
  - **Regression** — a continuous value: Linear, Ridge, Stepwise Regression (stock price, rainfall).
- **Unsupervised:** clustering (K-Means, MeanShift) and dimensionality reduction (PCA, LDA, Autoencoder).

### Notation
- `m` — number of training examples, `x` — input (feature), `y` — output (target), `(x⁽ⁱ⁾, y⁽ⁱ⁾)` — the i-th example.
- Running example in the course: **Celsius → Fahrenheit**, $F = 32 + 1.8t$ (i.e. θ₀ = 32, θ₁ = 1.8).

### Univariate linear regression
- **Hypothesis:** $h_\theta(x) = \theta_0 + \theta_1 x$  (or $y = b + wx$)
- **Cost function — squared error:**

  $J(\theta_0, \theta_1) = \frac{1}{2m}\sum_{i=1}^{m} \left(h_\theta(x^{(i)}) - y^{(i)}\right)^2$

- **Goal:** $\min J(\theta_0, \theta_1)$.

**Slide example** ($h_\theta(x) = \theta_1 x$, data (1,1), (2,2), (3,3)):
- $J(1) = 0$
- $J(0.5) = \frac{1}{6}(0.25 + 1 + 2.25) = \frac{3.5}{6} \approx 0.58$
- $J(0) = \frac{1}{6}(1 + 4 + 9) = \frac{14}{6} \approx 2.33$

### Gradient descent
```math
\text{repeat until convergence:}\quad \theta_j := \theta_j - \alpha \frac{\partial J}{\partial \theta_j} \qquad (\text{update } j = 0 \text{ and } j = 1 \text{ SIMULTANEOUSLY})
```

```math
\frac{\partial J}{\partial \theta_0} = \frac{1}{m}\sum_{i=1}^{m}\left(h_\theta(x^{(i)}) - y^{(i)}\right) \qquad
\frac{\partial J}{\partial \theta_1} = \frac{1}{m}\sum_{i=1}^{m}\left(h_\theta(x^{(i)}) - y^{(i)}\right) x^{(i)}
```
- **α (learning rate):** too small — slow; too large — overshoots the minimum, fails to converge or even diverges.
- If the derivative is positive (positive slope) θ decreases; if negative, θ increases. At the minimum the derivative = 0 and θ stops changing.
- Even with a fixed α it converges, because the gradient shrinks and the steps **shrink automatically**.

### Multivariate regression and vector form
- $h(x) = \theta_0 x_0 + \theta_1 x_1 + \dots + \theta_n x_n$, where **x₀ = 1** (a column of ones is added for the bias: `np.hstack((ones, X))`).
- Matrix form: $h = X\theta$
- Vectorized gradient descent: $\theta := \theta - \alpha \frac{1}{m} X^T (X\theta - y)$

Slide example: `X` (5 × 4, with the ones column), $y = [50, 59, 68, 77, 86]^T$, θ = 0 → initial $J = 2393$. With α = 0.001, after iteration 1 $\theta \approx [1.45, 1.527, 0.369, 0.06]$, $J \approx 62.6$.

### Normal equation (closed-form solution)
$\theta = (X^T X)^{-1} X^T y$

| Gradient Descent | Normal Equation |
|---|---|
| Need to choose α | No α needed |
| Needs many iterations | No iterations |
| Works well even with very many features | Very slow with many features, because (XᵀX)⁻¹ must be computed (≈ O(n³)) |

### Normalization (an important point in the notebook)
`x_norm = (x − mean) / std`. **Mean and std are taken from the training set only**, and the test set is normalized with those same values. Normalization speeds up gradient descent a lot when features have large values (in the notebook α = 0.01 with 1000 iterations is enough).

### Polynomial regression
- New features are built: $x \to [1, x, x^2, x^3, \dots]$, then ordinary linear regression is trained.
- **Important:** the model stays **linear in the parameters**; "polynomial" refers only to the shape of the features.
- `sklearn`: `make_pipeline(PolynomialFeatures(degree=2), LinearRegression())`.
- **degree** is the main hyperparameter: low degree → underfitting, too high → overfitting (train R² rises and the gap to test R² widens).

---

## 3. Logistic regression (2.2)

**Notebook:** `logistic_regression.ipynb`

### Why linear regression does not work for classification
$h_\theta(x) = X\theta$ can give values above 1 or below 0, and outliers shift the 0.5 threshold. We need $0 \le h_\theta(x) \le 1$.

### Model
- **Sigmoid (logistic) function:** $g(z) = \frac{1}{1 + e^{-z}}$, $h_\theta(x) = g(X\theta)$
- $g(0) = 0.5$; if z ≥ 0 then g(z) ≥ 0.5 → predict y = 1.
- **Interpretation:** $h_\theta(x) = P(y = 1 \mid x; \theta)$. For example, $h_\theta(x) = 0.7$ → a 70% chance the tumour is malignant. $P(y=0 \mid x) = 1 - P(y=1 \mid x)$.

### Decision boundary
Example: θ = [−3, 1, 1] → $y = 1$ if $-3 + x_1 + x_2 \ge 0$, i.e. $x_1 + x_2 \ge 3$. Boundary: $x_1 + x_2 = 3$ (on this line hθ = 0.5). With polynomial features the boundary can be curved (e.g. a circle).

### Cost function (log loss / binary cross-entropy)
```math
\text{Cost} = \begin{cases} -\log h_\theta(x) & \text{if } y = 1 \\ -\log\left(1 - h_\theta(x)\right) & \text{if } y = 0 \end{cases}
```

```math
J(\theta) = -\frac{1}{m}\sum_{i=1}^{m}\left[y^{(i)}\log h_\theta(x^{(i)}) + \left(1 - y^{(i)}\right)\log\left(1 - h_\theta(x^{(i)})\right)\right]
```
Intuition: if y = 1 and the model says hθ → 0, the cost → ∞.

The gradient descent rule **looks the same** as in linear regression: $\theta_j := \theta_j - \frac{\alpha}{m}\sum_{i=1}^{m} \left(h_\theta(x^{(i)}) - y^{(i)}\right) x_j^{(i)}$. The difference is that here hθ is the sigmoid.

**Slide example:** θ = 0 → all hθ = 0.5 → $J = -\log(0.5) = 0.693$. In the next iterations J = 0.638, 0.595, …

### Multi-class classification — One-vs-All (One-vs-Rest)
For each class `i` a separate logistic classifier $h_\theta^{(i)}(x) = P(y = i \mid x)$ is trained ("class i" vs "the rest"). For a new `x`, pick the class with $\max_i h_\theta^{(i)}(x)$. K classes → K classifiers.

### Overfitting and regularization
- **Underfit = high bias** (model too simple), **overfit = high variance** (J ≈ 0 on train, poor on new data).
- Remedies: (1) reduce the number of features (manually or with a model-selection algorithm); (2) **regularization** — keep all features but shrink the θj values.
- **L2 (Ridge):** $J(\theta) = \frac{1}{2m}\left[\sum (h_\theta - y)^2 + \lambda\sum_{j=1}^{n} \theta_j^2\right]$
- Gradient: $\theta_0$ is **not regularized**; for $j \ge 1$: $\theta_j := \theta_j - \alpha\left[\frac{1}{m}\sum (h_\theta - y)x_j + \frac{\lambda}{m}\theta_j\right]$
- Same for logistic regression: add $+ \frac{\lambda}{2m}\sum \theta_j^2$ to J.
- λ too large → underfitting; λ = 0 → no regularization.

---

## 4. Model evaluation (3.1)

**Notebook:** `Evaluating_ML_Models.ipynb`

### Why evaluate
Generalization (overfit/underfit), model selection, hyperparameter tuning, understanding strengths and weaknesses, comparison with a benchmark.

### Regression metrics
| Metric | Formula | Note |
|---|---|---|
| MSE | $\frac{1}{m}\sum (\hat{y} - y)^2$ | Sensitive to large errors |
| RMSE | $\sqrt{\text{MSE}}$ | Same units as the target |
| MAE | $\frac{1}{m}\sum \lvert \hat{y} - y \rvert$ | Less sensitive to large errors |
| R² | $1 - \frac{\sum (y - \hat{y})^2}{\sum (y - \bar{y})^2}$ | Close to 1 — good; 0 — no better than the mean |

> Note: the slide has `h` in the denominator of R²; the correct form is $\sum (y^{(i)} - \bar{y})^2$ (the notebook has it right).

### Classification metrics — confusion matrix
|  | Predicted: Positive | Predicted: Negative |
|---|---|---|
| **Actual: Positive** | TP | FN |
| **Actual: Negative** | FP | TN |

- **Accuracy** = (TP + TN) / Total
- **Precision** = TP / (TP + FP) — "Of the alarms the model raised, how many are real?" Important when FP is costly (spam filter: an important email must not land in spam).
- **Recall (Sensitivity)** = TP / (TP + FN) — "Of the real positives, how many did we find?" Important when FN is dangerous (cancer screening, weapon detection at airports).
- **F1** = 2·P·R / (P + R) — the harmonic mean.

**Slide example:** TP = 4, TN = 3, FP = 2, FN = 1 → Accuracy = 70%, Precision = 0.667, Recall = 0.8, F1 = 0.73.

**Accuracy is misleading on imbalanced data** (see Section 8): with 99.8% normal transactions, a model that always says "normal" gets 99.8% accuracy but never catches a single fraud.

---

## 5. Naive Bayes and KNN (3.2)

### Bayes' theorem
$P(A \mid B) = \frac{P(B \mid A) P(A)}{P(B)}$

Coin example: {HH, HT, TH, TT}. P(two heads) = 1/4, P(at least one tail) = 3/4. P(coin 2 heads | coin 1 tails) = 0.5·0.5/0.5 = 0.5.

### Naive Bayes classifier
- "Naive" — features are assumed **conditionally independent given the class**:
  $P(\text{class} \mid x_1, \dots, x_n) \propto P(x_1 \mid \text{class}) \cdots P(x_n \mid \text{class}) \cdot P(\text{class})$
- Steps: frequency table → likelihood table → product for each class → normalize → class with the highest probability.

**Shop example** (15 records: Buy = Yes 10, No 5):

| | Yes | No |
|---|---|---|
| Weekday | 4/10 | 1/5 |
| Weekend | 2/10 | 2/5 |
| Holiday | 4/10 | 2/5 |
| Discount = Yes | 8/10 | 2/5 |
| Discount = No | 2/10 | 3/5 |
| Free delivery = Yes | 9/10 | 2/5 |
| Free delivery = No | 1/10 | 3/5 |

P(Yes) = 10/15, P(No) = 5/15.

Holiday + Discount = Yes + Free delivery = Yes:
- No: (2/5)(2/5)(2/5)(5/15) / P(B) = 0.0213 / 0.1956 = 0.109
- Yes: (8/10)(9/10)(4/10)(10/15) / P(B) = 0.192 / 0.1956 = 0.982
- Normalize: Yes = 0.982 / 1.091 ≈ **90%**, No ≈ **10%** → the customer buys.

> The homework on the slide (Weekday, Discount = No, Free delivery = Yes) is solved in the exam questions.

**Pros:** simple, needs little data, handles continuous and discrete data, scales well, fast (real time), not sensitive to irrelevant features.
**Cons:** the independence assumption rarely holds; the **zero-frequency** problem (an unseen value → probability 0, fix: Laplace smoothing); probabilities are poorly calibrated; on imbalanced data it leans toward the majority class.

### K-Nearest Neighbors (KNN)
- A **non-parametric** (learns no parameters) and **lazy** algorithm: it stores the training set in memory and does all computation at prediction time.
- Algorithm: (1) distance from the new point to all points → (2) sort/rank → (3) the k nearest neighbours → **majority vote** for classification, **average** for regression.
- **Distances:**
  - Euclidean: $\sqrt{\sum (x_i - y_i)^2}$ — the default for continuous features.
  - Manhattan: $\sum \lvert x_i - y_i \rvert$ — walking along a grid, integer features.
  - Minkowski: $\left(\sum \lvert x_i - y_i \rvert^p\right)^{1/p}$; p = 1 → Manhattan, p = 2 → Euclidean.
- **Iris example:** new point (5.2, 3.1), k = 3 → nearest at 0.22, 0.36, 0.608 (all three Setosa) → **Setosa**.
- **Choosing k:** compute the error for different k and pick the **elbow point** (k = 5 on the slide). Small k → overfitting (sensitive to noise), large k → predictions get "smoothed", k = N always gives the majority class.
- **Pros:** simple, adapts quickly to new data, few hyperparameters (k and the distance).
- **Cons:** scales poorly (memory and compute), **curse of dimensionality**, overfitting with small k. Feature scaling is essential!

---

## 6. Decision Tree and Random Forest (4.1)

### Decision Tree
- Hierarchical structure: root node, decision (internal) node, leaf (terminal) node, branch/sub-tree, parent/child node. **Pruning** — cutting nodes to reduce overfitting.
- Non-parametric, supervised; for classification and regression.
- **Types:** ID3 (entropy / information gain), C4.5 (improved ID3: missing values and continuous attributes), CART (**Gini impurity**, classification and regression).
- Construction: **top-down, greedy** (the locally best split at each step; the global optimum is not guaranteed), recursive partitioning, usually binary splits.
- Assumptions/properties: prone to overfitting, sensitive to outliers, missing values must be handled beforehand.

### Entropy and Information Gain
```math
\begin{aligned}
E(S) &= -p_{+}\log_2 p_{+} - p_{-}\log_2 p_{-} \\
IG(S, a) &= E(S) - \sum_{v} \frac{\lvert S_v \rvert}{\lvert S \rvert}\, E(S_v)
\end{aligned}
```
- E = 0 → a pure node; with two equal classes E = 1 (maximum impurity).
- The higher the entropy, the lower the purity.
- The attribute with the **largest IG** becomes the root/decision node.

**Example (from the slide):** 8 Yes / 4 No → left: 5 Yes / 2 No (E ≈ 0.863), right: 3 Yes / 2 No (E ≈ 0.971). The left node is purer.

**Play Tennis dataset** (14 days: 9 Yes / 5 No, E(S) = 0.940):
- IG(Outlook) = 0.247 ← **largest → root**
- IG(Humidity) = 0.152
- IG(Wind) = 0.048
- Overcast is always Yes (a pure leaf). Sunny splits on Humidity, Rain splits on Wind.
- X_test = {Sunny, High humidity, Hot, Weak} → Sunny → High → **No**.

### Random Forest
- An **ensemble** method: many decision trees, each:
  1. trained on a **bootstrap** sample (a random sample drawn with replacement);
  2. considers a **random subset** of the features at each split.
- Output: **majority vote** for classification, **average** for regression (bootstrap + aggregation = bagging).
- Why it works: the trees differ from each other → their errors cancel out → less overfitting.
- Properties: can handle missing data, gives **feature importance**, good on large and complex data, for classification and regression.

---

## 7. Support Vector Machine (4.2)

**Notebooks:** `SVM.ipynb`, `kernel_svm_from_scratch.ipynb`

### Idea
- There are infinitely many hyperplanes that separate two classes; SVM picks the one with the **maximum margin**.
- **Logistic regression is a probabilistic approach**, **SVM is geometric, margin-based**.
- SVM is determined only by the **support vectors** (the points closest to the hyperplane); logistic regression uses all points.
- Advice: try logistic regression first; if it is not enough, an SVM without a kernel; they give similar results.

### Math
- Hyperplane: $w \cdot x + b = 0$ (w — normal vector, b — offset).
- Decision rule: $w \cdot x + b \ge 0$ → positive, otherwise negative.
- Margin lines: $w \cdot x + b = +1$ (L1) and $w \cdot x + b = -1$ (L2).
- Constraint (y ∈ {−1, +1}): $y_i(w \cdot x_i + b) \ge 1$.
- Margin width: $d = \frac{2}{\lVert w \rVert}$ → maximizing it ⇔ **$\min \frac{1}{2}\lVert w \rVert^2$** (hard margin).
- Dot product: $A \cdot B = \lvert A \rvert \cos\theta \cdot \lvert B \rvert$; to tell which side a point is on, project x onto w (w must be a unit vector).

### Soft margin
$J(w, b) = \frac{1}{2}\lVert w \rVert^2 + C\sum \max\left(0, 1 - y_i(w^T x_i + b)\right)$  (hinge loss; ζᵢ — slack variables)
- For correctly classified points ζ = 0; for misclassified ones ζ is the distance to their own margin line.
- **Large C** → violations are punished hard → narrow margin, few errors (risk of overfitting).
- **Small C** → more violations allowed → wide margin, smoother boundary.

### Kernel trick
- Map data that is not linearly separable to a higher dimension (φ), where a hyperplane works.
- The SVM dual problem needs only dot products, so $K(x_i, x_j) = \varphi(x_i)^T \varphi(x_j)$ is used without computing φ explicitly.
- **Polynomial:** $K = (\gamma x^T z + r)^d$. Example: $(x^T z)^2 = \varphi(x)^T \varphi(z)$, where $\varphi(x) = (x_1^2, \sqrt{2}x_1 x_2, x_2^2)$ — from 2D to 3D.
- **RBF (Gaussian):** $K = \exp\left(-\gamma \lVert x - z \rVert^2\right)$ — infinite-dimensional; distance 0 → 1, far away → 0. Small γ → wide "bumps", an almost linear boundary (underfit); large γ → every point is an "island" (overfit, almost every point is a support vector).
- **Sigmoid:** similar to a neural network.
- The kernel is chosen by hyperparameter tuning.
- Pros: effective in high dimensions, complex problems with kernels, less sensitive to outliers, image classification. Cons: choosing the kernel is hard, slow/poor on large data, tuning C and γ is hard.

---

## 8. Data preparation (5.2)

**Notebook:** `titanic_data_preparation.ipynb` (measures how each step affects accuracy)

### Key facts
- "**Garbage in, garbage out**". 60–70% of a data scientist's time goes into preparation; ~80% of enterprise data is unstructured.
- **Structured:** tables (CSV), relational DBs (SQL), time series (split chronologically!).
- **Unstructured:** text (tokenization, embeddings), images/video (resizing, normalization, augmentation), audio (spectrograms). **Semi-structured:** JSON, XML, logs.
- Pipeline: **Collect → Inspect → Clean → Transform → Store → Visualize**. Automate it, version it.
- Inspection: `df.shape`, `df.dtypes`, `df.head()`, `df.describe()`.

### 6 problems of raw data
Missing values, duplicates, wrong formats, outliers, inconsistency ('Tashkent'/'tashkent'), broken relationships (foreign keys).

### Missing-value mechanisms
| Type | Meaning | Example |
|---|---|---|
| MCAR | Depends on nothing | A sensor went offline briefly |
| MAR | Depends on other observed variables | Older people skip the income question more often |
| MNAR | Depends on the value itself (hardest) | High earners hide their income |

Imputation methods: drop (`dropna`), mean/median (numeric), mode (categorical), `KNNImputer`, `IterativeImputer` (MICE), DL imputers (GAIN, datawig).

In Titanic: `deck` (77% missing) → dropped; `age` (~20%) → KNN Imputer; `embarked` → mode; `fare` → median.

### Duplicates
Exact duplicates: `df.drop_duplicates()`. Near-duplicates (typos, formats): recordlinkage, dedupe.

### Outliers
- **IQR:** Q1 = 25th, Q3 = 75th percentile, IQR = Q3 − Q1; bounds $Q_1 - 1.5 \cdot IQR$ and $Q_3 + 1.5 \cdot IQR$. Makes no assumption about the distribution.
- **Z-score:** $z = \frac{x - \mu}{\sigma}$, `|z| > 3` → outlier. Assumes a normal distribution.
- **ML methods:** Isolation Forest (anomalies need few splits to isolate), Local Outlier Factor (density-based), Autoencoder (large reconstruction error).
- Titanic: `fare` outliers were not removed but **clipped** (1st-class passengers really did pay a lot).

### 6 dimensions of data quality
Completeness, Accuracy, Consistency, Timeliness, Uniqueness, Validity. Tools: ydata-profiling, Great Expectations, Apache Griffin.

### Scaling
| Method | Formula | Result | Outlier sensitivity | When |
|---|---|---|---|---|
| Min-Max | $\frac{x - \min}{\max - \min}$ | [0, 1] | Very sensitive | NN, KNN, SVM |
| Standardization (Z-score) | $\frac{x - \mu}{\sigma}$ | μ = 0, σ = 1 | Sensitive | Linear/logistic regression, PCA |
| Robust | $\frac{x - \text{median}}{Q_3 - Q_1}$ | Centred on the median | Robust | Many outliers |

**GOLDEN RULE: a scaler/encoder/imputer is `fit` on TRAIN only; on test only `transform`.** Otherwise you get **data leakage**: the metrics look great and the model fails in production.

### Encoding categories
- **Label encoding:** only for ordered (ordinal) categories (small < medium < large). Applying it to unordered categories creates a fake numeric relationship.
- **One-hot:** unordered (nominal), few unique values (`pd.get_dummies`).
- **Target encoding:** high cardinality (hundreds of categories) — replace each category with the target mean.
- **Entity embeddings:** a NN learns a dense vector for each category (TabNet, FT-Transformer, recommender systems).

### Big Data — 5 Vs
Volume, Velocity, Variety, Veracity, Value.

### Class imbalance
- Use precision, recall, F1, PR-AUC instead of accuracy.
- **SMOTE:** a minority point → its k minority neighbours → interpolate between them to make a new point. Alternatives: ADASYN, Borderline-SMOTE, `class_weight='balanced'` / focal loss.
- **SMOTE is applied to train only, never to test.**

### Augmentation
- Images: rotation, flip, crop, brightness/contrast, Gaussian noise, zoom; modern: AutoAugment/RandAugment, Mixup/CutMix, diffusion synthesis.
- Audio: time stretch, pitch shift, background noise, volume, SpecAugment, reverb.

### Feature engineering and selection
- Engineering: time features (day, hour, weekend), math transforms (log, sqrt, binning), combinations (debt_to_income), text features. In Titanic: `family_size = sibsp + parch + 1`, `is_alone`, `title` from the name, `fare_per_person`.
- Selection:
  - **Filter** (model-independent): Pearson, chi-square, ANOVA F-test, mutual information.
  - **Wrapper** (retrains the model repeatedly): RFE, forward/backward selection, BORUTA.
  - **Embedded** (inside training): LASSO (L1), Ridge (L2), RF/GB importance.

### Modern approaches
- **Data-centric AI** (Andrew Ng): iteratively improve data quality rather than the architecture (Cleanlab, Snorkel).
- Synthetic data: GAN/VAE (CTGAN), LLMs, simulation, differential privacy.
- Foundation-model embeddings: text — BERT, images — CLIP/ResNet, audio — Whisper; vector DBs (FAISS, Pinecone).
- Reliable pipelines: automatic validation, data contracts, feature stores (Feast), data versioning (DVC, MLflow).

### Splitting
80/20 or 70/30; **stratified** for imbalanced data; for time series **chronological, without shuffling**; k-fold cross-validation gives a more reliable estimate.

Tools: pandas (< 1 GB), Polars (fast), Dask (1–100 GB), DuckDB (SQL), PySpark (100 GB+).

---

## 9. Unsupervised learning (6.1, 6.2)

**Notebooks:** `K-Means.ipynb`, `PCA.ipynb`

### K-Means
- Centroid (distance) based clustering. Goal: minimize the **sum of squared distances (SSE)** between points and their centroid.
- K-Means splits the data into a given number K of clusters; hierarchical clustering builds a tree-like structure.
- **Algorithm:**
  1. Pick K random points as the initial centroids.
  2. Assign each point to the nearest centroid.
  3. Recompute each centroid as the **mean** of the points in its cluster.
  4. Repeat 2–3 until convergence (centroids stop changing or the maximum number of iterations).
- **Problems:** choosing K; poor when clusters differ in size/density; sensitive to outliers; random initialization gives a different result each time (the notebook compares seed = 11 and seed = 42).
- **K-Means++** (choosing the initial centroids):
  1. The first centroid is a random point.
  2. For each point, the distance D(x) to the nearest chosen centroid.
  3. The next centroid is chosen with **probability proportional to D(x)²**.
  4. Repeat until K centroids are chosen.
  - Slide example: A(1,2) first; D² = 0, 2, 20, 34, 100 (sum 156) → probability of E(9,8) is 100/156 = 0.641. Then min(D²) = 0, 2, 20, 18, 0 → the next one is probably C or D.
  - Initialization is more expensive, but K-Means converges faster and the clusters are better.
- **Choosing K — the elbow method:** x — K, y — SSE; the point where the curve forms an "elbow" and then flattens.

### PCA (Principal Component Analysis)
- Dimensionality reduction: many variables into fewer, keeping most of the information. A little accuracy is traded for simplicity.
- Principal components are **linear combinations** of the original variables and are mutually **uncorrelated** (perpendicular). PC1 is the direction of **maximum variance**, PC2 the next one and perpendicular to PC1, and so on. p variables → p components.
- Drawback: the components are hard to interpret (no real-world meaning).
- **Steps:**
  1. Compute the mean and center: $X_c = X - \bar{X}$
  2. Covariance matrix: $\text{Cov}(x, y) = \frac{1}{n - 1}\sum (x_i - \bar{x})(y_i - \bar{y})$
  3. Eigenvalues: $\det(S - \lambda I) = 0$
  4. Eigenvectors: $(S - \lambda I)u = 0$ (normalized)
  5. Projection: $PC_1 = X_c u_1$ (the vector for the largest λ)

**Slide example:** X = [(4,11), (8,4), (13,5), (7,14)]
- X̄ = (8, 8.5); S = [[14, −11], [−11, 23]]
- λ = (37 ± √565)/2 → λ₁ ≈ 30.38, λ₂ ≈ 6.62
- u₁ ≈ (0.557, −0.830)
- PC1 = [−4.305, 3.736, 5.693, −5.124]

In the notebook: data with 800 features is reduced to 50 with PCA, and SVM and RF accuracy are compared. PCA is also `fit` on train only!

---

## 10. Neural networks (7.1)

**Notebook:** `Neural_Network.ipynb`

### Perceptron
$\hat{y} = g\left(w_0 + \sum x_i w_i\right)$ — inputs × weights → sum + bias → nonlinear activation g.
- Multi-output perceptron: a separate z for each output.
- Network with one hidden layer: $z_i = w_{0,i}^{(1)} + \sum_j x_j w_{j,i}^{(1)}$, $a_i = g(z_i)$, $\hat{y} = g\left(w^{(2)T} a + b^{(2)}\right)$.
- Many layers (deep) = layers connected in sequence.

### Loss functions
- **Binary cross-entropy** — models that output a probability between 0 and 1 (classification): $J = -\frac{1}{m}\sum \left[y \log \hat{y} + (1 - y)\log(1 - \hat{y})\right]$
- **MSE** — regression with continuous outputs: $J = \frac{1}{m}\sum (\hat{y} - y)^2$

### Training (gradient descent)
1. Initialize the weights **randomly**.
2. Until convergence: compute the gradient $\frac{\partial J}{\partial W}$; update $W := W - \alpha \frac{\partial J}{\partial W}$.
3. Return the weights.

### Forward and backpropagation (2–2–1 network example)
Forward:
```math
\begin{aligned}
a_1 &= g(x_1 w_{11} + x_2 w_{13} + b_{11}) \\
a_2 &= g(x_1 w_{12} + x_2 w_{14} + b_{12}) \\
\hat{y} &= g(a_1 w_{21} + a_2 w_{22} + b_2)
\end{aligned}
```
(The slide writes $w_{12}$ twice — the correct one is $w_{14}$.)

Backprop (MSE, $\text{Loss} = (\hat{y} - y)^2$) — the **chain rule**:
```math
\begin{aligned}
\frac{\partial L}{\partial \hat{y}} &= 2(\hat{y} - y) \\
\frac{\partial L}{\partial w_{21}} &= \frac{\partial L}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial w_{21}} \\
\frac{\partial L}{\partial w_{11}} &= \frac{\partial L}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial a_1} \cdot \frac{\partial a_1}{\partial w_{11}}
\end{aligned}
```
Then all 9 parameters are updated at once: $w := w - \alpha \frac{\partial L}{\partial w}$.

Vector form (from the notebook): $Z_1 = XW_1 + b_1$, $\hat{y} = Z_1 W_2 + b_2$, $\frac{dL}{d\hat{y}} = \frac{2(\hat{y} - y)}{m}$, $dW_2 = Z_1^T \cdot \frac{dL}{d\hat{y}}$.

### Activation functions
| Function | Formula | Range | Note |
|---|---|---|---|
| Sigmoid | $\frac{1}{1 + e^{-z}}$ | (0, 1) | Probability output; gradient vanishes for large |z| |
| Tanh | $\frac{e^{z} - e^{-z}}{e^{z} + e^{-z}}$ | (−1, 1) | Zero-centred |
| ReLU | `max(0, z)` | [0, ∞) | Fast, default in hidden layers; gradient 0 for negatives ("dead neuron") |
| Leaky ReLU | $\max(\alpha z, z)$, α ≈ 0.01 | (−∞, ∞) | Reduces the dead-neuron problem |

**Why nonlinearity is needed:** without activations a chain of layers equals a single linear function (the first regression network in the notebook has no activation, so it is really linear regression).

### In PyTorch
```python
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(2, 10); self.act = nn.ReLU()
        self.out = nn.Linear(10, 1);    self.sig = nn.Sigmoid()
    def forward(self, x):
        return self.sig(self.out(self.act(self.hidden(x))))

criterion = nn.BCELoss()            # nn.MSELoss() for regression
optimizer = optim.SGD(model.parameters(), lr=0.1)
# training loop: optimizer.zero_grad() → loss = criterion(model(X), y) → loss.backward() → optimizer.step()
# evaluation: model.eval(); with torch.no_grad(): ...
```

---

## 11. CNN (9.1, 9.2)

### Why CNNs
Flattening an image into one long vector and feeding it to a fully connected (FC) network gives far too many parameters and loses the spatial structure. A CNN works with local filters and weight sharing. History: **AlexNet (Krizhevsky, Sutskever, Hinton, 2012)** won ImageNet.

Images: colour — 3 channels (R, G, B), 8 bits each (0–255); grayscale — 1 channel.

### Convolution layer
A filter (kernel) slides over the image; at each position it multiplies its weights with the image patch element by element, sums the products and adds a bias:

```math
\text{output} = \sum_{i,j,c} W_{i,j,c}\cdot x_{i,j,c} + b
```

The result is a **feature map**. The filter depth equals the number of input channels: for a 32×32×3 image the filter is 5×5×3.

**Symbols:**

| Symbol | Meaning |
|---|---|
| $W_1$, $H_1$ | input width and height |
| $F$ | filter size ($F\times F$) |
| $S$ | stride — how many pixels the filter moves each step |
| $P$ | padding — rows of zeros added around the border |
| $C$ | number of input channels |
| $K$ | number of filters (= output depth) |

**Output size:**

```math
W_2 = \frac{W_1 - F + 2P}{S} + 1 \qquad H_2 = \frac{H_1 - F + 2P}{S} + 1 \qquad D_2 = K
```

In words: *(input − filter + 2·padding), divided by the stride, plus 1*. If the result is not an integer, the filter **does not fit**.

**Number of parameters** (weights + one bias per filter):

```math
\text{params} = \underbrace{F\cdot F\cdot C}_{\text{one filter}}\cdot K + \underbrace{K}_{\text{biases}} = (F^2 C + 1)K
```

**Size-preserving padding** (so that $W_2 = W_1$ when $S = 1$):

```math
P = \frac{F - 1}{2} \qquad F=3 \Rightarrow P=1,\quad F=5 \Rightarrow P=2,\quad F=7 \Rightarrow P=3
```

**Examples:**
- 7×7, $F = 3$, $S = 1$: $\frac{7-3}{1}+1 = 5$ → **5×5**.
- 7×7, $F = 3$, $S = 2$: $\frac{7-3}{2}+1 = 3$ → **3×3**.
- 7×7, $F = 3$, $S = 3$: $\frac{7-3}{3}+1 = 2.33$ → not an integer, **does not fit**.
- 7×7, $F = 3$, $S = 1$, $P = 1$: $\frac{7-3+2}{1}+1 = 7$ → **7×7** (size preserved).
- 32×32×3, ten 5×5 filters, $S = 1$, $P = 2$: $\frac{32-5+4}{1}+1 = 32$ → **32×32×10**; parameters $(5\cdot5\cdot3 + 1)\cdot10 = 76\cdot10 =$ **760**.

### Pooling layer
- **Max pooling** — the maximum in the window; **average pooling** — the mean.
- **No learnable parameters**; gives spatial invariance and reduces the size.
- Output size (no padding); the number of channels **does not change**:

```math
W_2 = \frac{W_1 - F}{S} + 1 \qquad D_2 = D_1
```

**Example** (4×4 input, 2×2 window, $S = 2$ → $\frac{4-2}{2}+1 = 2$, i.e. a 2×2 output):

```math
X = \begin{bmatrix} 1 & 1 & 2 & 4\\ 5 & 6 & 7 & 8\\ 3 & 2 & 1 & 0\\ 1 & 2 & 3 & 4 \end{bmatrix}
\qquad
\text{max}(X) = \begin{bmatrix} 6 & 8\\ 3 & 4 \end{bmatrix}
\qquad
\text{average}(X) = \begin{bmatrix} 3.25 & 5.25\\ 2 & 2 \end{bmatrix}
```

For example, the top-left window $\lbrace 1, 1, 5, 6 \rbrace$: max $= 6$, mean $= \frac{1+1+5+6}{4} = 3.25$.

### Lightweight CNNs (9.2)
- **Standard conv:** each filter sees all input channels.
- **Grouped conv** (`groups = g`): the channels are split into $g$ groups, each convolved separately → about $g$ times fewer parameters (AlexNet, ResNeXt).
- **Depthwise separable conv:** (1) depthwise — a separate filter for each channel (`groups = number of channels`); (2) pointwise — a 1×1 conv mixes the channels. The basis of MobileNet; parameters and compute drop sharply.

Parameters (no bias):

```math
\text{standard: } F^2\cdot C_{in}\cdot C_{out} \qquad \text{depthwise separable: } \underbrace{F^2\cdot C_{in}}_{\text{depthwise}} + \underbrace{C_{in}\cdot C_{out}}_{\text{pointwise}}
```

**Batch Normalization:** standardizes activations within each mini-batch, then applies a learned scale $\gamma$ and shift $\beta$ — the network can "undo" the standardization if needed. Speeds up and stabilizes training.

```math
\hat{x} = \frac{x - \mu_{\text{batch}}}{\sqrt{\sigma^2_{\text{batch}} + \varepsilon}} \qquad y = \gamma \hat{x} + \beta
```

---

## 12. Object Detection (10.1)

**Notebook:** `object_detection.ipynb` (Ultralytics YOLOv8)

### Hierarchy of tasks
- **Image classification** — what is in the image.
- **Classification + localization** — one object + its **bounding box**.
- **Object detection** — several objects, each with a class and a box.
- **Segmentation** — at the pixel level.

### Target vector for localization
$y = [P_c, b_x, b_y, b_h, b_w, c_1, c_2, c_3]$
- Pc — is there an object (1/0); (bx, by) — center, bh, bw — height/width (relative to the image size, (0,0) — top left, (1,1) — bottom right); c1..c3 — classes (pedestrian, car, motorcycle).
- Loss: if Pc = 1, squared error over all components; **if Pc = 0, only (ŷ₁ − y₁)²** (the rest are "don't care"). In practice: logistic loss for Pc, MSE for boxes, softmax for classes.
- **Landmark detection:** coordinates of key points (e.g. 68 points on a face, pose points on a body).

### Sliding windows
Slide windows of different sizes over the image and feed each to a ConvNet. The biggest drawback is **computational cost**. The convolutional implementation is faster, but the boxes are not very precise.

### IoU (Intersection over Union)
$\text{IoU} = \frac{\text{area of intersection}}{\text{area of union}}$. Usually "correct" if **IoU ≥ 0.5**. A measure of how much two boxes overlap.

### Non-Max Suppression (NMS)
Removes duplicate boxes for the same object:
1. Discard boxes with low Pc (e.g. Pc ≤ 0.6).
2. While boxes remain: take the box with the highest Pc as a prediction → discard the remaining boxes with **IoU ≥ 0.5** against it.

> The slide says "discard IoU ≤ 0.5" — that is wrong. The boxes that overlap the best box **a lot** (IoU ≥ 0.5) are discarded.

### Two families of detectors
| Two-stage | One-stage |
|---|---|
| (1) region proposal, (2) classification + box refinement | Class + box in one step |
| R-CNN, Fast R-CNN, Faster R-CNN, Mask R-CNN (+ segmentation) | YOLO, SSD, RetinaNet |
| More accurate, good on small objects; slower | Very fast (real time); historically somewhat less accurate |

### Anchor boxes
- Rectangles with predefined sizes and **aspect ratios**; they are **not learned** during training. Several per grid cell.
- A ground-truth box is assigned to the anchor with the **highest** IoU (slide: IoU 0.75 / 0.80 / 0.45 → anchor 2).
- The model predicts offsets and scales:
  - $b_x = \sigma(t_x) + c_x$, $b_y = \sigma(t_y) + c_y$ (cx, cy — top-left corner of the grid cell)
  - $b_w = p_w e^{t_w}$, $b_h = p_h e^{t_h}$ (pw, ph — anchor dimensions)
- Then: low-confidence boxes are filtered out and NMS is applied.
- Benefits: multi-scale detection, different aspect ratios, simpler prediction, several objects in one cell.
- Used in: SSD ("default boxes"), Faster R-CNN (inside the RPN), YOLOv2 and later.
- **YOLO output size:** $\text{grid} \times \text{grid} \times \text{anchors} \times (5 + \text{classes})$. Example: 3×3 grid, 2 anchors, 3 classes → **3×3×2×8**.
- Without anchors: the object is assigned to the cell containing its center; with anchors: the cell containing the center **and** the anchor with the highest IoU.

### R-CNN offsets
- Prediction: $b_x = d_x w_p + x_p$, $b_y = d_y h_p + y_p$, $b_w = w_p e^{d_w}$, $b_h = h_p e^{d_h}$
- Training target: $d_x = \frac{b_x - x_p}{w_p}$, $d_y = \frac{b_y - y_p}{h_p}$, $d_w = \log(b_w / w_p)$, $d_h = \log(b_h / h_p)$

> On the slide w and h are swapped in the bh and bw formulas; the version above is correct.

### Segmentation
- **Semantic** — a class for every pixel (all cars get one label).
- **Instance** — separates individual objects of the same class (Car A, B, C).
- **Panoptic** — a combination of both (background "stuff" + individual objects).
- Methods: thresholding, edge-based, region-based (region growing), DL (FCN, **U-Net**).
- Frameworks: TensorFlow Detection API, Detectron2 (PyTorch). Typical approach: fine-tune a pretrained model on your own data.

### YOLO in practice (notebook)
```python
from ultralytics import YOLO
model = YOLO("yolov8s.pt")
results = model("my_image.jpg")
for box in results[0].boxes: print(box.cls, box.conf, box.xyxy)
# Training: yolo task=detect mode=train model=yolov8n.pt data=data.yaml epochs=5 imgsz=416
```
`data.yaml`: train/val paths, `nc` (number of classes), `names`. Folders: `images/{train,val}` and `labels/{train,val}` (one .txt per image).

---

## 13. Sequence models: RNN, LSTM, GRU (11.1)

### Why RNNs
A plain ("vanilla") neural network takes its input all at once, at a fixed size, and does not remember earlier inputs. Text, speech and time series are **sequences**: each element depends on the earlier ones and the length varies. The key idea of an RNN is an **internal (hidden) state**: a memory that is updated as the sequence is processed.

### Types of sequence tasks
| Type | Input → output | Example |
|---|---|---|
| One-to-one | one → one | plain classification (image → class) |
| One-to-many | one → sequence | image captioning, music generation |
| Many-to-one | sequence → one | sentiment analysis, video classification |
| Many-to-many | sequence → sequence | translation (different lengths), tagging every word (NER, POS) |

### Formulas (vanilla RNN)
```math
\begin{aligned}
h_t &= f_W(h_{t-1}, x_t) && \text{new state = f(old state, current input)} \\
h_t &= \tanh(W_{hh} h_{t-1} + W_{xh} x_t + b_h) \\
y_t &= W_{hy} h_t + b_y
\end{aligned}
```
- **The same function and the same W are reused at every time step** (weight sharing). So the model size does not depend on the sequence length.
- The slide writes $\tanh(W_h h_{t-1}, W_x x_t)$ with a comma — it means a sum: $\tanh(W_h h_{t-1} + W_x x_t)$.
- h₀ is usually a zero vector.

**Computational graph (unrolled):** the RNN is "unrolled" over time: h₀ → h₁ → h₂ → … → h_T, with one W at every step.
- Many-to-many: a yᵢ and a loss Lᵢ at every step; total $L = \sum_i L_i$.
- Many-to-one: a single y from the last h_T only.
- One-to-many: the single x goes into the first step only; later steps get **0** or the **previous output y_{t−1}** as input (exactly what happens during generation).

**Training — Backpropagation Through Time (BPTT):** ordinary backprop over the unrolled graph; since W is shared across all steps, its gradient is the sum of the gradients from every step.

### Vanishing and exploding gradients
Simplification: look only at W_h. By the time the first input x₁ reaches the last step it has been **multiplied by W_h once per step**: $x_1 \cdot W_h^{\text{steps}}$.
- **Exploding:** W_h = 2, 3 steps → x₁·2³ = 8x₁; **50 steps → 2⁵⁰ ≈ 1.1·10¹⁵**. The gradient is huge → gradient descent takes huge steps and "bounces around" the minimum.
- **Vanishing:** if we restrict W_h < 1, e.g. 0.5 → **0.5⁵⁰ ≈ 8.9·10⁻¹⁶**. The gradient ≈ 0 → the steps are tiny and the network cannot learn from distant words.
- Practical remedies: gradient clipping (against exploding), LSTM/GRU (against vanishing), proper initialization.

### RNN pros and cons
- **Pros:** input of any length; step t can in theory use information from many steps back; the model does not grow with longer input; the same weights at every step.
- **Cons:** the computation is sequential, so it is slow (cannot be parallelized); in practice it is hard to reach information from many steps back (vanishing gradient).

### LSTM (Long Short-Term Memory)
An RNN type built to mitigate the vanishing gradient problem; a "short-term memory" that can last thousands of steps. It consists of a **cell state C_t** and three **gates** — sigmoid "valves" with values in 0..1.

```math
\begin{aligned}
f_t &= \sigma(W_f [h_{t-1}, x_t] + b_f) && \text{forget gate: what to erase from the old memory} \\
i_t &= \sigma(W_i [h_{t-1}, x_t] + b_i) && \text{input gate: what to write from the new information} \\
\tilde{C}_t &= \tanh(W_C [h_{t-1}, x_t] + b_C) && \text{new candidate value} \\
C_t &= f_t \odot C_{t-1} + i_t \odot \tilde{C}_t && \text{update the memory} \\
o_t &= \sigma(W_o [h_{t-1}, x_t] + b_o) && \text{output gate: what to output from the memory} \\
h_t &= o_t \odot \tanh(C_t)
\end{aligned}
```
- Forget gate: 1 ≈ keep, 0 ≈ discard. The input gate uses the same system to choose what is written. The output gate controls which part of the current state is passed to the output.
- **Why it helps:** C_t is updated mostly by **addition** (not a chain of multiplications); when f_t ≈ 1 the gradient flows through many steps almost unchanged.
- Idea: the network itself learns **when to remember and when to forget** (e.g. grammatical dependencies in NLP: subject–verb number agreement).

### GRU (Gated Recurrent Unit, 2014)
A simplified LSTM: no separate cell state and no output gate, two gates → **fewer parameters than LSTM**, with quality close to LSTM on many tasks (music, speech, NLP).
```math
\begin{aligned}
z_t &= \sigma(W_z [h_{t-1}, x_t]) && \text{update gate} \\
r_t &= \sigma(W_r [h_{t-1}, x_t]) && \text{reset gate} \\
\tilde{h}_t &= \tanh(W [r_t \odot h_{t-1}, x_t]) \\
h_t &= (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t
\end{aligned}
```
(Some sources, e.g. PyTorch, swap z and 1 − z — the idea is the same.)

**Number of parameters** (input size x, hidden size h, one bias per block): RNN $h(h + x) + h$; GRU — 3 times that; LSTM — 4 times. Example, x = 10, h = 20: RNN **620**, GRU **1860**, LSTM **2480**.

| | RNN | LSTM | GRU |
|---|---|---|---|
| State | h | h and C | h |
| Gates | none | forget, input, output | update, reset |
| Parameters (relative) | 1× | 4× | 3× |
| Long-range dependencies | poor | good | good |

### In PyTorch
```python
rnn  = nn.RNN(input_size=10, hidden_size=20, batch_first=True)
lstm = nn.LSTM(input_size=10, hidden_size=20, num_layers=2, batch_first=True)
gru  = nn.GRU(input_size=10, hidden_size=20, batch_first=True)
out, h_n = rnn(x)              # x: [batch, seq_len, 10] → out: [batch, seq_len, 20]
out, (h_n, c_n) = lstm(x)      # LSTM also returns c_n (the cell state)
y = nn.Linear(20, n_classes)(out[:, -1, :])   # many-to-one: classify from the last step
```
Note: PyTorch uses two biases per gate (`b_ih`, `b_hh`), so `sum(p.numel())` comes out slightly larger than the formula above.

---

## 14. Natural language processing (NLP)

Source: the lectures `12. NLP Intro.pdf` and `12.2. Tokenization_LLMs.pdf` and the three notebooks in the `NLP codes/` folder — `Text_Preprocessing.ipynb`, `Sentiment_Analysis_of_Tweets.ipynb`, `Tokenization_Hands_On.ipynb`. The first two do sentiment classification on NLTK's `twitter_samples` dataset (5000 positive + 5000 negative tweets); the third implements modern LLM tokenizers from scratch.

The overall pipeline: **raw text → cleaning → tokenization → normalization (stopwords, stemming/lemmatization) → numeric vector → ML model.** A model only works with numbers, so much of NLP is about turning text into a good vector.

### 14.0 Introduction to NLP (lecture 12)

**NLP** is the field of AI that uses machine learning to let computers understand and communicate in human language.

**Main tasks:** named entity recognition (NER), part-of-speech (POS) tagging, speech recognition, natural language generation (NLG), sentiment analysis, text classification, text summarization, translation.

**Three approaches (in historical order):**
| Approach | How it works | Drawback |
|---|---|---|
| Rules-based | pre-written if-then rules | only answers specific prompts, does not scale |
| Statistical | ML extracts text elements and assigns a probability to each meaning; the idea of mapping words to **vectors** comes from here (regression, Markov models) | needs hand-crafted features |
| Deep learning | neural networks learn from large raw data; the dominant approach today | needs lots of data and compute |

**ML/DL-based NLP flow:** data acquisition → text extraction and cleanup → preprocessing → feature engineering → model building → evaluation → deployment → monitoring and update.

**Types of tokenization:** word, sentence, subword, whitespace and character level.

**Slide examples:**
- Stopwords: "This is an example of a sentence that has stop words." → "example sentence stop words".
- Stemming: "running", "runner", "ran" → "run", "runner", "ran" (rule-based, does not know the meaning; "easily" → "easili").
- Lemmatization: "running", "better", "feet" → "run", "good", "foot" (uses a dictionary and the part of speech).

**One-hot (for words):** vocabulary ["cat", "dog", "fish", "bird"] → cat = [1, 0, 0, 0], dog = [0, 1, 0, 0] … Simple, but the vectors are very sparse and long.

**BoW example:** S1 = "Hi, I love NLP", S2 = "I am learning NLP now". Vocabulary: [Hi, I, love, NLP, am, learning, now].
S1 → [1, 1, 1, 1, 0, 0, 0], S2 → [0, 1, 0, 1, 1, 1, 1]. Word order and context are lost.

**TF-IDF example (the same two documents):** TF = count of the word / number of words in the document (4 in S1, 5 in S2); IDF = ln(N / df).

| Word | TF (S1) | TF (S2) | df | IDF |
|---|---|---|---|---|
| Hi | 0.25 | 0 | 1 | ln 2 ≈ 0.69 |
| I | 0.25 | 0.2 | 2 | ln 1 = 0 |
| love | 0.25 | 0 | 1 | 0.69 |
| NLP | 0.25 | 0.2 | 2 | 0 |
| am, learning, now | 0 | 0.2 | 1 | 0.69 |

TF-IDF(S1) = [0.1725, 0, 0.1725, 0, 0, 0, 0]; TF-IDF(S2) = [0, 0, 0, 0, 0.138, 0.138, 0.138]. "I" and "NLP", present in both documents, get zero weight.

**Distributed representations — Word2Vec, GloVe, FastText:** a word is a dense fixed-length vector learned from a large corpus; words with similar meanings have close vectors. Famous example: **King − Man + Woman ≈ Queen** (300-dimensional Word2Vec vectors; the "male" concept is removed and "female" is added). Drawback — they are **static**: one word (polysemy) always gets one vector.

**Contextual representations — BERT, GPT, RoBERTa, T5:** attention produces a vector for each word that depends on its context in the sentence (§15). Best results, but high computational cost.

### 14.1 Cleaning and normalizing text (`Text_Preprocessing.ipynb`)

| Step | What it does | Code |
|---|---|---|
| Remove RT | old-style retweet marker | `re.sub(r'^RT[\s]+', '', t)` |
| Hyperlinks | from `http...` to the end of the line | `re.sub(r'https?:\/\/.*[\r\n]*', '', t)` |
| Hashtags | only the `#` sign is removed, the word stays | `re.sub(r'#', '', t)` |
| Tokenization | a tokenizer built for tweets | `TweetTokenizer(preserve_case=False, strip_handles=True, reduce_len=True)` |
| Stopwords and punctuation | drop words in `stopwords.words('english')` (198 in the notebook) and `string.punctuation` | `if w not in stopwords_english and w not in string.punctuation` |
| Stemming | cuts suffixes by rules | `PorterStemmer().stem(w)` |
| Lemmatization | reduces to the dictionary form | `WordNetLemmatizer().lemmatize(w)` |

`TweetTokenizer` parameters: `preserve_case=False` — lowercase everything; `strip_handles=True` — removes `@username` handles; `reduce_len=True` — shortens a letter repeated more than 3 times to 3 (`soooooo` → `sooo`). Important: emoticons such as `:)` and `:(` **are kept as single tokens**.

**Stemming vs lemmatization:**

| | Stemming (Porter) | Lemmatization (WordNet) |
|---|---|---|
| Method | cuts suffixes by rules | dictionary + part of speech → base form (lemma) |
| Always a real word? | no: `happy` → `happi`, `studies` → `studi` | yes: `studies` → `study` |
| Speed | fast | slower (needs a dictionary) |
| Drawback | meaning can be lost | without a POS tag everything is treated as a noun: `lemmatize("running")` → `running`, `lemmatize("running", pos="v")` → `run` |

Be careful when removing stopwords: `not` and `no` are on the stopword list too, while in sentiment they flip the meaning (`not good`).

### 14.2 Turning text into vectors (encoding)

| Method | Vector | Property |
|---|---|---|
| **One-hot (word level)** | length \|V\|; 1 at the positions of the words in the tweet | the notebook's `one_hot_encode` is really *multi-hot*: a word gets 1 no matter how many times it appears |
| **Bag of Words** (`CountVectorizer`) | length \|V\|; the **count** of each word | word order is lost ("dog bites man" = "man bites dog") |
| **TF-IDF** (`TfidfVectorizer`) | count × rarity weight | words that appear in many documents get lower weight |
| **GloVe embedding** | 50-dimensional dense vector; tweet = **average** of its word vectors | words with similar meaning have close vectors; `glove.6B.50d.txt` is downloaded separately |
| **BERT embedding** | 768-dimensional **contextual** vector | the same word gets different vectors depending on context (`bank` — river bank / bank) |

**TF-IDF formula:**
- TF(t, d) = the count (or share) of word t in document d
- IDF(t) = log(N / df(t)), where N is the number of documents and df(t) the number of documents containing t
- By default sklearn uses a smoothed variant: IDF = ln((1 + N)/(1 + df)) + 1, then each vector is L2-normalized.

*Example:* N = 4 documents. "good" is in 1 document, "the" in 4. Classic IDF: log(4/1) = 1.386 (ln), log(4/4) = 0. So "the" gets no weight at all — a word that is everywhere does not help tell documents apart.

**Getting an embedding with BERT (from the notebook):**
```python
from transformers import BertTokenizer, BertModel
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
model = BertModel.from_pretrained("bert-base-uncased")
inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
with torch.no_grad():
    out = model(**inputs)
vec = out.last_hidden_state.mean(dim=1)   # average over tokens → 768 dimensions
```

### 14.3 Sentiment classification results (`Sentiment_Analysis_of_Tweets.ipynb`)

Everywhere `train_test_split(test_size=0.2, random_state=42)`, i.e. 8000 train / 2000 test.

| Encoding | Model | Test accuracy |
|---|---|---|
| One-hot (`nltk.word_tokenize`) | Logistic Regression | 0.997 |
| One-hot (after cleaning + lemmatization, `Text_Preprocessing`) | Logistic Regression | 0.9945 |
| Bag of Words | Logistic Regression | 0.7535 |
| TF-IDF | Logistic Regression | 0.7565 |
| TF-IDF | Multinomial Naive Bayes | 0.7570 |
| TF-IDF | SVM | 0.7525 |
| TF-IDF | Decision Tree | 0.7060 |
| TF-IDF | Random Forest | 0.7375 |
| TF-IDF | KNN | 0.5165 |
| GloVe (average vector) | Logistic Regression | 0.9075 |

**Why is one-hot 99.7% while BoW/TF-IDF are ~75%?** It is not that the encoding is "smarter". The `twitter_samples` dataset was labelled by emoticons: positive tweets contain `:)`, negative ones `:(`. `TweetTokenizer` keeps them as whole tokens, and `nltk.word_tokenize` splits them into `:` and `)` but still keeps the bracket as a token, so the model answers almost entirely from the bracket. The default `token_pattern` of `CountVectorizer`/`TfidfVectorizer` (`\b\w\w+\b`) drops punctuation and 1-character tokens (and the notebook also passes `stop_words='english'`) — the emoticon disappears and the task really becomes harder. If an exam asks "which encoding is better", do not quote this table blindly: the result is decided by **what the tokenizer kept**.

Other observations:
- KNN (0.5165 ≈ random) — distances lose their meaning on high-dimensional sparse vectors (curse of dimensionality).
- Decision Tree < Random Forest — the ensemble reduces variance (§6).
- In the notebook the vectorizer is `fit` on all the data and only then split. The correct way is to `fit` on train only and only `transform` the test set (the data-leakage rule from §8 applies here too).

### 14.4 Modern tokenization (`Tokenization_Hands_On.ipynb`)

**Why subwords?** A word-level vocabulary gets huge and a new word becomes `[UNK]`. At the character level the sequences are very long. Subword tokens sit in between: frequent words are one token, rare words are split into pieces.

**Where the tokenizer sits in an LLM (lecture 12.2):** raw text → tokenizer → token IDs → embedding (V × d matrix) → Transformer → softmax over V for the next token. Three things matter:
- **Vocabulary size V** sets the size of the embedding and output layers (V × d parameters each).
- **Sequence length n:** attention cost grows with n², so fewer tokens per text = cheaper and a longer context.
- **Coverage:** every possible input must map to known tokens, otherwise `[UNK]` and information is lost.

| | Character level | Word level | Subword |
|---|---|---|---|
| Vocabulary | tiny (hundreds) | huge (millions) | 32K–256K |
| Unknown words | none | `[UNK]` | none (byte/char base) |
| Sequences | very long | short | medium |
| Drawback | units carry little meaning | misses run / runs / running links | — |

**History of BPE:** Gage (1994) — a data-compression algorithm; Sennrich et al. (2016) — subwords for neural machine translation; GPT-2 (2019) — byte-level BPE, vocabulary **50,257** (256 bytes + 50,000 merges + `<|endoftext|>`); today tiktoken (cl100k / o200k, GPT-4 family), Llama 3 (128K).

Training text in the notebook (16 words): `pugs`×6, `hugs`×4, `nut`×3, `news`×2, `pug`×1. Character counts: u 14, s 12, g 11, p 7, n 5, h 4, t 3, e 2, w 2.

#### Byte-level BPE (GPT-2)
- The initial vocabulary is **256 bytes**, so there is never an `[UNK]`.
- Pre-tokenization with a regex; a word **carries its leading space with it**, shown as `Ġ`. The `hugs` at the start of the text (no space) and `Ġhugs` are two different word types.
- Each iteration merges the **most frequent adjacent pair**; the list of learned merges is the tokenizer itself. When encoding new text, the merges are applied **in the order they were learned**.
- A non-ASCII character is split into several bytes: `é` → `Ã ©` (C3 A9).

| Iteration | Merge | Count |
|---|---|---|
| 1 | u + g → ug | 11 |
| 2 | ug + s → ugs | 10 |
| 3 | Ġ + p → Ġp | 7 (more than p + ugs = 6) |
| 4 | Ġp + ugs → Ġpugs | 6 |

Result: `'hugs pugs nut'` → `['h', 'ugs', 'Ġpugs', 'Ġ', 'n', 'u', 't']`, `' hugged'` → `['Ġ', 'h', 'ug', 'g', 'e', 'd']`.

#### WordPiece (BERT)
- Pieces inside a word (not the first) are marked with `##`: `hugs` → `h ##u ##g ##s`.
- A pair is chosen not by frequency but by a **score**: **score(a, b) = count(ab) / (count(a) · count(b))**. The score is high for a pair whose parts rarely appear apart.
- When merging, the second part's `##` is dropped: `n + ##ew → new`.

| Iteration | Merge | Score |
|---|---|---|
| 1 | ##e + ##w → ##ew | 2/(2·2) = 0.5 |
| 2 | n + ##ew → new | 2/(5·2) = 0.2 |
| 3 | new + ##s → news | 2/(2·12) = 0.0833 |
| 4 | ##g + ##s → ##gs | 10/(11·10) = 0.0909 |

BPE would pick `##u + ##g` (11) every time here. In iteration 4 `count(##s)` has dropped from 12 to 10, because 2 of them went into `news`.

**Inference — greedy longest-match-first:** BERT stores only the vocabulary, not the merges. From the start of the word take the **longest** prefix in the vocabulary, then continue the rest with `##`. If nothing matches, the **whole word** becomes `[UNK]`.
- `hugs` → `['h', '##u', '##gs']` (`hugs`, `hug`, `hu` are not in the vocabulary)
- `newt` → `['new', '##t']`, `nuts` → `['n', '##u', '##t', '##s']`
- `bug` → `['[UNK]']` (`b` is not in the vocabulary)

#### Unigram Language Model (Kudo, 2018)
- The opposite direction: start from a **large** vocabulary and **remove** unneeded tokens.
- Each token's probability p(t) = frequency / total frequency; the probability of a segmentation $P(x) = \prod_i p(x_i)$. The best segmentation is found with **Viterbi** (smallest Σ −log p).
- Corpus loss:

```math
L = \sum_{\text{word}} \text{frequency}(\text{word}) \cdot \left(-\log P(\text{best segmentation})\right)
```
- A token's score = how much L increases when it is removed. Tokens with the lowest scores are removed; **single characters are never removed**, so every word can always be segmented.

The process in the notebook (initial vocabulary of 16 tokens: 9 characters + substrings that are not whole words and occur at least 4 times):

| Iteration | L | Removed | Reason |
|---|---|---|---|
| 1 | 109.364 | hu, pu | not used in any best segmentation → score 0 |
| 2 | 105.435 | gs, ugs | still unused |
| 3 | 97.050 | ug | `hug` (7.986) and `pug` (12.897) are needed, `ug` is not |
| final | 91.504 | — | vocabulary of 11 tokens |

Example: candidates for `hugs`: `hug|s` 3.332 + 2.234 = **5.566** (best), `h|ugs` 5.748, `hu|gs` 5.748.

**Subword regularization:** during training, instead of Viterbi a segmentation is *sampled* with probability proportional to **P(x)^α**. The model sees several splits of the same word and becomes more robust to errors. Small α — a flatter distribution, large α — closer to the best one.

Sampling distribution for `hugs` (iteration-1 model, α = 1): P(hug|s) = (4/112)·(12/112) = 0.00383; the sum over all 7 segmentations is 0.01140 → share **33.6%**.

| Segmentation | P(x) | Share |
|---|---|---|
| hug\|s | 0.00383 | 33.6% |
| h\|ugs | 0.00319 | 28.0% |
| hu\|gs | 0.00319 | 28.0% |
| h\|u\|gs | 0.00040 | 3.5% |
| h\|ug\|s, hu\|g\|s | 0.00038 | 3.3% each |
| h\|u\|g\|s | 0.00005 | 0.4% |

α → 0 — close to uniform (more noise); α → ∞ — always hug|s (= Viterbi). At inference Viterbi is always used: one fixed output.

#### SentencePiece
- Not a new algorithm but a **toolkit**: it runs BPE or Unigram **on raw text** (without splitting into words first). So it also suits languages without spaces (Chinese, Japanese).
- Steps: Unicode **NFKC normalization** → every space becomes the visible **`▁`** (U+2581) symbol → a `▁` is also added at the start of the text (*dummy prefix*).
- Decoding is **lossless**: join the tokens and replace `▁` with a space. `'hugs pugs nut'` → `['▁', 'h', 'ugs', '▁pugs', '▁', 'n', 'u', 't']` → `'hugs pugs nut'`.
- **Byte fallback:** a character not seen in training is normally `<unk>`; with byte fallback on, it is split into its UTF-8 bytes: `pugʻ` → `['▁p', 'ug', '<0xCA>', '<0xBB>']` (the Uzbek ʻ = U+02BB).
- In the notebook the SentencePiece-BPE merges come out the same as byte-level BPE: ug, ugs, ▁p, ▁pugs.
- In the `▁` scheme `hugs` is always one type (`▁hugs` ×4); in the `Ġ` scheme `hugs` ×1 and `Ġhugs` ×3 are two different types.
- `model_type`: **unigram** (default), bpe, char or word.
- **Tip for Uzbek:** the mark in oʻ can be typed as ʻ (U+02BB), ‘ (U+2018) or ' (U+0027); NFKC does not unify them → add a custom normalization rule.
```python
import sentencepiece as spm
spm.SentencePieceTrainer.train(input='uz_corpus.txt', model_prefix='uz_sp',
    vocab_size=32000, model_type='unigram', character_coverage=0.9995, byte_fallback=True)
```

#### Comparing the four methods

| | Byte-level BPE | WordPiece | Unigram LM | SentencePiece |
|---|---|---|---|---|
| Direction | grows (+1 merge) | grows (+1 merge) | shrinks (pruning) | BPE or Unigram |
| Selection criterion | most frequent pair | count(ab)/(count(a)count(b)) | smallest increase in L | that of the chosen algorithm |
| Space marker | `Ġ` at word start | `##` inside a word | — | `▁` at word start |
| Unknown character | none (256 bytes) | `[UNK]` | single characters | `<unk>` or byte fallback |
| Encoding | merges in order | greedy longest-match | Viterbi | depends on the algorithm |
| Models | GPT-2/3/4, RoBERTa, Llama 3 | BERT, DistilBERT, ELECTRA | T5, ALBERT, XLNet | Llama 2, Mistral 7B, T5, Gemma |
| `hugs` | `h ugs` | `h ##u ##gs` | `hug s` | `▁ h ugs` |

**Common mistakes:**
1. Mixing up the BPE and WordPiece criteria: BPE — raw frequency, WordPiece — normalized score.
2. Thinking WordPiece applies merges at inference: no, only the vocabulary and the longest prefix.
3. Saying Unigram *grows* the vocabulary: it shrinks it.
4. Saying byte-level BPE has an `[UNK]`: 256 bytes cover everything.
5. Treating SentencePiece as a separate algorithm.

**Practical lessons (from the lecture):**
1. Byte-level BPE and SentencePiece-BPE learn the same merges; the difference is `Ġ` vs `▁` and bytes vs characters.
2. BPE chases the most frequent pairs; WordPiece and Unigram ask which units best explain the data.
3. Vocabulary size is a trade-off: larger V → shorter sequences but bigger embedding/output layers. Trend: 32K (Llama 2) → 128K (Llama 3) → 256K (Gemma).
4. Tokenizers are not language-neutral: under-represented languages such as Uzbek need more tokens for the same content → higher cost and a shorter effective context (example in §16: 14 words → 33 tokens).

---

## 15. Transformers and LLMs (13)

### Why Transformers
- **RNN/LSTM:** sequential (slow, not parallel), weak long-term memory (§13).
- **CNN:** good at local patterns, weak at long-range dependencies.
- **Attention:** a direct connection between any two tokens → the Transformer computes **in parallel** and sees **global context**. Source: Vaswani et al., "Attention Is All You Need" (2017).

### Attention
"Pay more attention to important words." Each token gets three vectors:
- **Query (Q)** — "what am I looking for?"
- **Key (K)** — "what do I contain?"
- **Value (V)** — "what do I pass on if selected?"

```math
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
```

- Q·Kᵀ — how well each pair of tokens matches (a similarity score).
- **Dividing by √d_k:** dot products of high-dimensional vectors get large, softmax becomes almost one-hot and the gradients vanish. In GPT-2 d_k = 64, √64 = 8.
- softmax — weights where each row sums to 1; the result is a weighted average of the V vectors.
- **Self-attention** — Q, K, V come from the same sequence: each position weighs the relevance of every other position in that sequence.

**Worked example** (2 tokens, d_k = 2): Q = [[1, 0], [0, 1]], K = [[1, 0], [1, 1]], V = [[1, 2], [3, 4]].
- Token 1: Q₁·Kᵀ = [1, 1] → /√2 = [0.707, 0.707] → softmax [0.5, 0.5] → output 0.5·[1, 2] + 0.5·[3, 4] = **[2, 3]**.
- Token 2: Q₂·Kᵀ = [0, 1] → [0, 0.707] → softmax [0.33, 0.67] → output ≈ **[2.34, 3.34]**.
- With a causal mask token 1 sees only itself → output = V₁ = [1, 2].

### Multi-head attention
Several attention "heads" run in parallel, each with its own Q/K/V projections; the results are concatenated and passed through a linear layer. Each head learns a different relation: e.g. head 1 subject–verb, head 2 coreference (who a pronoun refers to), head 3 positional nearness.

### Transformer architecture
| Encoder block | Decoder block |
|---|---|
| Self-attention | **Masked** self-attention |
| Feed-forward | Encoder–decoder (cross) attention |
| Add & Norm (residual + LayerNorm) after each layer | Feed-forward, Add & Norm |

- **Positional encoding:** attention sees the tokens as a set and does not know their order. So a position vector is added to the embedding — sinusoidal or learned. Slide example: embedding of "NLP" [0.5, 0.3, −0.8] + position [0.1, −0.2, 0.05] = **[0.6, 0.1, −0.75]**.

  ```math
  PE_{(pos,\,2i)} = \sin\left(\frac{pos}{10000^{2i/d}}\right) \qquad PE_{(pos,\,2i+1)} = \cos\left(\frac{pos}{10000^{2i/d}}\right)
  ```
- **Add & Norm:** a layer's input is added to its output (residual) and normalized — stabilizes and speeds up training.
- **Feed-forward:** a fully connected network applied to each token's embedding independently; adds nonlinearity.
- **Masked attention:** a token cannot see future tokens — for autoregressive generation (GPT, text and code generation).

### Types of models
| Type | Models | Good for |
|---|---|---|
| Encoder-only | BERT, RoBERTa | classification, sentiment, NER, embeddings |
| Decoder-only | GPT-3, GPT-4, LLaMA, Falcon | text generation, chatbots, dialog |
| Encoder–decoder | T5, BART | translation, summarization, paraphrasing |

**Scaling laws:** LLM quality improves with more parameters, more data, more compute and better training recipes.

**Tokenization:** BPE, WordPiece, SentencePiece, tiktoken for GPT; token ≠ word ("Smartphone" → "Smart" + "phone"). Details in §14.4.

---

## 16. Training GPT-2 from scratch (13.2)

Source: the course notebook based on S. Raschka, *Build a Large Language Model (From Scratch)*. Data: a Kaggle CSV of BBC news articles. **Key idea:** a language model is trained only to **predict the next token**; no human labels are needed — the text itself provides the answers (**self-supervised learning**).

### Part 1: data preparation
1. **Load:** `text = " ".join(df["Text"])` — all articles into one long string (5,064,908 characters). The `Label` column is not needed: each token's "label" is the next token. One stream can be cut into equal windows, with nothing wasted on padding.
2. **Light cleaning:** only `\n` is removed (5,041,383 characters). Unlike classic NLP, punctuation, capitals, numbers and stopwords are **kept** — the model must learn to write real text. (Replacing `\n` with a space is safer: otherwise the headline and body run together.)
3. **Tokenization:** `tiktoken.get_encoding("gpt2")` — byte-level BPE, vocabulary **50,257**. "gordon" is not in the vocabulary → " g" + "ordon". The space is part of the token (" to"), so decoding returns the exact text. `<|endoftext|>` = ID **50256** (the last one), a document boundary; without `allowed_special` tiktoken refuses to encode it.
   - **Lesson about Uzbek:** "Yasha vatan xur vatan …" — **14 words → 33 tokens** ("Dunyoga" alone is 3 tokens). The merges were learned on English text; more tokens = a shorter effective context and slower training. Uzbek LLMs need a tokenizer trained on Uzbek text.
4. **Task:** a 9-word sentence gives 8 training examples at once (context → next word).
5. **Sliding window:** `input = ids[i : i + max_length]`, `target = ids[i + 1 : i + max_length + 1]` — the target is the input **shifted by one token**. `stride` — how far the window moves (`stride = max_length` → no overlap; smaller → overlapping samples, roughly `len/stride` of them). `GPTDatasetV1` + `DataLoader(batch_size, shuffle, drop_last=True)`.
6. **Train/val:** the text is split 90/10 **before windowing** — no window belongs to both sets (honest validation). `context_length = stride = 1024`, `batch_size = 2` → a batch of `[2, 1024]` = 2,048 predictions.

### Part 2: the GPT-2 small (124M) architecture
| Parameter | Value | Meaning |
|---|---|---|
| vocab_size | 50,257 | rows of the token embedding and number of output logits |
| context_length | 1,024 | maximum tokens seen at once; size of the position table |
| emb_dim | 768 | size of each token vector |
| n_heads | 12 | each head works in 768 / 12 = 64 dimensions |
| n_layers | 12 | number of transformer blocks |
| drop_rate | 0.1 | 10% of activations are zeroed during training |
| qkv_bias | False | no bias in the Q, K, V projections |

**Data flow:** token IDs `[B, T]` → token embedding (50,257 × 768) **+** positional embedding (1,024 × 768, **learned**, not sinusoidal) → dropout → **12 × transformer block** → final LayerNorm → linear output (768 → 50,257) → logits `[B, T, 50257]`. At each position the highest logit is the guess for the next token. The position table has 1,024 rows, which is why GPT-2 cannot read more than 1,024 tokens at once.

**Transformer block (pre-LayerNorm):** `x → LayerNorm → masked multi-head attention → dropout → + shortcut → LayerNorm → feed-forward (GELU) → dropout → + shortcut`. Attention mixes information between tokens; feed-forward processes each token on its own. The shortcuts (residuals) let gradients flow straight through 12 blocks (against vanishing gradients). Input and output have the same shape `[B, T, 768]`.

- **LayerNorm:** $\text{LN}(x) = \gamma \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta$, with μ and σ² taken **over the 768 features of one token** (unlike BatchNorm: not over the batch). γ, β are learned (the normalization can be "undone"); ε = 10⁻⁵ avoids division by zero.
- **GELU:** $0.5x\left(1 + \tanh\left(\sqrt{2/\pi}\left(x + 0.044715x^3\right)\right)\right)$ — smooth, slightly negative for small negative x, so neurons never completely "die" (unlike ReLU).
- **Feed-forward:** 768 → **3,072** (×4) → GELU → 768; ≈ 4.7 M parameters per block.
- **Multi-head attention:** `Q, K, V = x·W_q, x·W_k, x·W_v` → split into 12 heads `[B, 12, T, 64]` → `scores = Q·Kᵀ / √64` `[B, 12, T, T]` → mask → softmax → dropout → `weights·V` → merge heads → `out_proj`.
- **Causal mask:** `mask = torch.triu(torch.ones(T, T), diagonal=1)`; scores above the diagonal (the future) are filled with `−∞` → exactly 0 after softmax, and each row still sums to 1. Reason: at generation time the future does not exist yet; training must match that, or the model would learn to copy the answer.

**Parameter count:**
| Component | Parameters |
|---|---|
| Token embedding 50,257 × 768 | 38,597,376 |
| Positional embedding 1,024 × 768 | 786,432 |
| 12 blocks × 7,085,568 | 85,026,816 |
| Final LayerNorm | 1,536 |
| Output head 768 × 50,257 | 38,597,376 |
| **Total (the notebook's model)** | **163,009,536** |
| **With weight tying** (output = embedding matrix) | **124,412,160** ("124M") |

One block: Q, K, V 3 × 768² = 1,769,472; out_proj 768² + 768 = 590,592; feed-forward 768·3,072 + 3,072 + 3,072·768 + 768 = 4,722,432; two LayerNorms 4 × 768 = 3,072.

> The slide's chart shows the positional embedding as 0.0 M and the final LayerNorm as 0.8 M — they are swapped: the positional embedding is ≈ 0.8 M and LayerNorm ≈ 0.

### Part 3: training and generation
- **Loss:** `F.cross_entropy(logits.flatten(0, 1), targets.flatten())` — every position is a 50,257-class classification problem. Expected loss of a random model: **ln(50,257) ≈ 10.82**; the untrained model started at 10.17 (train) / 10.13 (val) — a sanity check.
- **Perplexity = e^loss** — roughly how many tokens the model is choosing between: loss 10.8 ≈ 50,000, loss 3 ≈ 20.
- **Training loop:** `optimizer.zero_grad()` → `loss = calc_loss_batch(...)` → `loss.backward()` → `optimizer.step()`; `model.train()` / `model.eval()` switch dropout on/off. Every 5 steps, evaluate on 5 train and 5 val batches.
- **Settings:** `AdamW(lr=4e-4, weight_decay=0.1)`, 1 epoch. AdamW — an adaptive step size for every parameter + weight decay decoupled from the gradient (the standard for transformers). Device: `cuda` → `mps` → `cpu`; the model and every batch must be on the same device.
- **Result:** train loss fell by ≈ 2.4 in 16 updates; the train and val curves are close — no overfitting. Train falling while val rises = memorization (overfitting) has begun.
- **Generation (greedy):** crop the context to the last 1,024 tokens → forward → last-position logits `logits[:, -1, :]` → `argmax` → append, `max_new_tokens` times. After 15 steps the output is still gibberish — the model has learned which tokens exist, not how they combine. To improve: more epochs, a larger corpus, or load OpenAI's pretrained GPT-2 weights and fine-tune. Greedy decoding tends to repeat; **temperature** and **top-k sampling** add variety.

**Common mistakes:**
1. Thinking the target equals the input — it is shifted by one token.
2. Windowing first and splitting into train/val afterwards (windows can land in both sets).
3. Forgetting to divide by √d_k or to apply the causal mask.
4. Confusing LayerNorm with BatchNorm: LayerNorm normalizes over one token's features.
5. Counting "124M" without weight tying (you get 163M).

---

## 17. Homework 2: training a CNN from scratch (Tiny ImageNet)

Source: `Homework-2_Guidelines_AI-IUT-Fall-2026-version-3.docx.pdf`. The submission deadline was 30 November 2026; the rules are still useful for the exam — they are a practical application of §8 (data leakage) and §11 (CNN).

| | |
|---|---|
| Task | 200-class image classification |
| Data | Tiny ImageNet: 64×64 RGB; train 100,000 (500 per class), validation 10,000 (50 per class); the official test set has no labels — not used |
| Model | mainly a CNN, **from scratch** (all weights start random) |
| Grading | Accuracy 50% + **Macro F1** 50% |
| Submission | eClass: the `.ipynb` and its PDF export, with all outputs visible |

**How to use the data:**
- Split your own validation set off the training set (e.g. 90/10) — use it for tuning.
- The 10,000-image validation set is the **evaluation set**, used only **once** at the end.
- Normalization values (mean, std) are computed from training images only.
- Some images are grayscale: convert them to 3 channels with `image.convert("RGB")`.

**Data leakage = score of 0:** adding evaluation images to the training data, training on augmented copies of them, merging the two sets and re-splitting, choosing epochs/settings by the score on the evaluation set.

**Allowed:** any DL framework; conv/pool/norm/dropout/activation layers; VGG- or ResNet-style architectures **written by you**; augmentation, regularization, LR schedules; Kaggle/Colab GPUs.
**Not allowed:** any pretrained weights, fine-tuning/transfer learning, ready-made constructors (`torchvision.models.resnet18()`, `keras.applications` — even with random weights), any data other than the Tiny ImageNet training set.

**What the notebook must contain:** data loading and preparation → the model and its parameter count (summary) → per-epoch train/val loss and accuracy → loss/accuracy plots → the final evaluation cell:
```python
from sklearn.metrics import accuracy_score, f1_score
acc = accuracy_score(y_true, y_pred)
f1  = f1_score(y_true, y_pred, average="macro")
```
**Macro F1** — F1 is computed for each of the 200 classes and then simply averaged; every class has equal weight, so a model that only does well on easy classes gets a low score (§4).

---

## 18. Formula sheet

| Topic | Formulas |
|---|---|
| **Linear regression** | $h(x) = \theta^T x = X\theta$, $J = \frac{1}{2m}\sum (h - y)^2$ |
|  | $\theta_j := \theta_j - \frac{\alpha}{m}\sum (h - y)x_j$, vectorized: $\theta := \theta - \frac{\alpha}{m} X^T (X\theta - y)$ |
|  | Normal equation: $\theta = (X^T X)^{-1} X^T y$ |
|  | Ridge: $J + \frac{\lambda}{2m}\sum_{j \ge 1} \theta_j^2$ ($\theta_0$ is not regularized) |
| **Logistic regression** | $g(z) = \frac{1}{1 + e^{-z}}$, $h = g(X\theta) = P(y = 1 \mid x)$ |
|  | $J = -\frac{1}{m}\sum \left[y \log h + (1 - y)\log(1 - h)\right]$ ($J = 0.693$ at $\theta = 0$) |
| **Metrics** | $\text{MSE} = \frac{1}{m}\sum (\hat{y} - y)^2$, $\text{RMSE} = \sqrt{\text{MSE}}$, $\text{MAE} = \frac{1}{m}\sum \lvert \hat{y} - y \rvert$ |
|  | $R^2 = 1 - \frac{\sum (y - \hat{y})^2}{\sum (y - \bar{y})^2}$ |
|  | $\text{Acc} = \frac{TP + TN}{N}$, $P = \frac{TP}{TP + FP}$, $R = \frac{TP}{TP + FN}$, $F_1 = \frac{2PR}{P + R}$ |
| **Bayes** | $P(A \mid B) = \frac{P(B \mid A) P(A)}{P(B)}$ |
| **KNN** | Minkowski $\left(\sum \lvert x_i - y_i \rvert^p\right)^{1/p}$; $p = 1$ Manhattan, $p = 2$ Euclidean |
| **Decision Tree** | $E = -\sum p_i \log_2 p_i$, $IG = E(S) - \sum_v \frac{\lvert S_v \rvert}{\lvert S \rvert} E(S_v)$ |
| **SVM** | $w \cdot x + b = 0$, $y_i(w \cdot x_i + b) \ge 1$, margin $= \frac{2}{\lVert w \rVert}$, $\min \frac{1}{2}\lVert w \rVert^2$ |
|  | soft: $\frac{1}{2}\lVert w \rVert^2 + C\sum \max\left(0, 1 - y_i(w^T x_i + b)\right)$ |
|  | poly: $(\gamma x^T z + r)^d$, RBF: $\exp\left(-\gamma \lVert x - z \rVert^2\right)$ |
| **Scaling** | MinMax $\frac{x - \min}{\max - \min}$, Z $\frac{x - \mu}{\sigma}$, Robust $\frac{x - Q_2}{Q_3 - Q_1}$ |
| **Outliers** | IQR: $[Q_1 - 1.5 \cdot IQR, Q_3 + 1.5 \cdot IQR]$, Z-score: $\lvert z \rvert \gt 3$ |
| **K-Means** | $SSE = \sum \lVert x - \mu_c \rVert^2$, K-Means++: $P(x) \propto D(x)^2$ |
| **PCA** | $\text{Cov} = \frac{1}{n - 1}\sum (x_i - \bar{x})(y_i - \bar{y})$, $\det(S - \lambda I) = 0$, $PC = X_c u$ |
| **Neural network** | BCE (classification), MSE (regression), $W := W - \alpha \frac{\partial J}{\partial W}$ |
| **CNN** | $W_2 = \frac{W_1 - F + 2P}{S} + 1$, params $= F^2 C K + K$, pool: $\frac{W_1 - F}{S} + 1$ (0 params) |
| **YOLO** | $b_x = \sigma(t_x) + c_x$, $b_w = p_w e^{t_w}$, output $= S \times S \times A \times (5 + C)$ |
|  | $\text{IoU} = \frac{\text{intersection}}{\text{union}}$; NMS: take the highest $P_c$, discard the ones with $\text{IoU} \ge 0.5$ |
| **TF-IDF** | $\text{tf}(t,d) \cdot \log\frac{N}{\text{df}(t)}$; sklearn: $\text{idf} = \ln\frac{1 + N}{1 + \text{df}} + 1$, then L2 norm |
| **BPE / WordPiece** | BPE: merge the most frequent adjacent pair; WordPiece: $\text{score} = \frac{c(ab)}{c(a)\, c(b)}$ |
| **Unigram** | $P(x) = \prod p(x_i)$, Viterbi; $L = \sum \text{freq} \cdot \left(-\log P(x^{\ast})\right)$; sampling $\propto P(x)^\alpha$ |
| **RNN** | $h_t = \tanh(W_{hh} h_{t-1} + W_{xh} x_t + b)$, $y_t = W_{hy} h_t$; gradient $\propto W_h^T$ ($2^{50}$ explodes, $0.5^{50}$ vanishes) |
| **LSTM / GRU** | $C_t = f \odot C_{t-1} + i \odot \tilde{C}$, $h_t = o \odot \tanh(C_t)$; parameters: LSTM $4\times$ RNN, GRU $3\times$ RNN |
| **Attention** | $\text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$; causal mask: above the diagonal $\to -\infty$ |
| **GPT-2** | 50,257 × 768 embedding, 1,024 context, 12 blocks × 12 heads (64), FF 768 → 3,072 → 768; 124M (with tying) |
| **Loss** | random $= \ln V$ ($\ln 50257 \approx 10.82$); perplexity $= e^{\text{loss}}$ |

---

## 19. Study plan

| Day | Topic | Practice |
|---|---|---|
| 1 | §1–2: AI, types of ML, linear regression, GD, normal equation | `linear_regression.ipynb` — write GD by hand; `polynomial_regression_numpy.ipynb` |
| 2 | §3–4: logistic regression, OvA, regularization, metrics | `logistic_regression.ipynb`, `Evaluating_ML_Models.ipynb` — compute a confusion matrix by hand |
| 3 | §5–6: Naive Bayes, KNN, Decision Tree, Random Forest | Compute IG for Play Tennis on paper; solve the NB homework |
| 4 | §7: SVM, kernels, C and γ | `SVM.ipynb`, `kernel_svm_from_scratch.ipynb` — change C and γ and observe |
| 5 | §8: data preparation | `titanic_data_preparation.ipynb` — note how each step affects accuracy |
| 6 | §9: K-Means, K-Means++, PCA | `K-Means.ipynb`, `PCA.ipynb` — solve the PCA example by hand |
| 7 | §10–11: NN, backprop, activations, CNN size/parameter counts | `Neural_Network.ipynb` |
| 8 | §12: detection, IoU, NMS, anchors, YOLO, segmentation | `object_detection.ipynb` |
| 9 | §13–14: RNN/LSTM/GRU, vanishing gradients; NLP — cleaning, stemming/lemmatization, BoW/TF-IDF/embeddings, BPE/WordPiece/Unigram/SentencePiece | the three notebooks in `NLP codes/` — redo the BPE and WordPiece merges on paper |
| 10 | §15–17: attention, Transformer, GPT-2 architecture and training; Homework 2 rules | Compute the attention example by hand; recount the GPT-2 parameters |
| 11 | Write the formula sheet from memory + solve the sample exam under time | `Imtihon_savollari_namuna.md` |

**Most common exam mistakes:**
1. Fitting the scaler/SMOTE on test as well (data leakage).
2. Swapping the precision and recall formulas.
3. Updating the θs in gradient descent one after another instead of simultaneously.
4. Forgetting the bias or the input channels (C) in CNN parameter counts.
5. Counting pooling as having parameters (it has 0).
6. Thinking large C → wide margin (it is actually a narrow margin).
7. Applying label encoding to unordered categories.
8. Confusing KNN and K-Means: KNN is supervised classification (k — number of neighbours), K-Means is unsupervised clustering (K — number of clusters).
9. Confusing the BPE (raw frequency) and WordPiece (normalized score) criteria; forgetting that Unigram shrinks the vocabulary.
10. Fitting TF-IDF/CountVectorizer on train + test together — this is data leakage too.
11. "Fixing" exploding gradients with W_h < 1 and running into vanishing gradients; forgetting that the LSTM updates its memory by addition.
12. Forgetting to divide by √d_k in attention or the causal mask in the decoder; confusing LayerNorm with BatchNorm.
