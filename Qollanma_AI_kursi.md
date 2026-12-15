# Sun'iy intellekt (SOC4040) — mustaqil o'rganish qo'llanmasi

*English version: [AI_Course_Study_Guide_EN.md](AI_Course_Study_Guide_EN.md)*

Ushbu qo'llanma kurs papkasidagi 19 ta ma'ruza (PDF/PPTX), 15 ta Jupyter notebook (shu jumladan `NLP codes/` dagi 3 ta) va Homework 2 yo'riqnomasi asosida tuzilgan. Har bir bo'limda: asosiy g'oya, formulalar, slayddagi ishlangan misol, tez-tez uchraydigan xatolar va qaysi notebookda amaliyot borligi ko'rsatilgan.

**Qanday foydalanish kerak.** Bo'limlarni tartib bilan o'qing — har biri oldingisiga tayanadi (masalan, logistik regressiya chiziqli regressiyadagi gradient descentni, neyron tarmoq esa logistik regressiyani davom ettiradi). Har bo'limdan keyin tegishli notebookni o'zingiz qaytadan yozib chiqing, keyin `Imtihon_savollari_namuna.md` dagi savollarni yeching.

---

## Mundarija

1. [AI ga kirish](#1-ai-ga-kirish-11)
2. [Mashina o'rganishi va chiziqli regressiya](#2-mashina-organishi-va-chiziqli-regressiya-12-21)
3. [Logistik regressiya, ko'p sinfli tasnif, regulyarizatsiya](#3-logistik-regressiya-22)
4. [Modellarni baholash metrikalari](#4-modellarni-baholash-31)
5. [Naive Bayes va KNN](#5-naive-bayes-va-knn-32)
6. [Decision Tree va Random Forest](#6-decision-tree-va-random-forest-41)
7. [Support Vector Machine (SVM)](#7-support-vector-machine-42)
8. [Ma'lumotlarni tayyorlash](#8-malumotlarni-tayyorlash-52)
9. [Nazoratsiz o'rganish: K-Means va PCA](#9-nazoratsiz-organish-61-62)
10. [Chuqur o'rganish: neyron tarmoqlar (DNN)](#10-neyron-tarmoqlar-71)
11. [Konvolyutsion neyron tarmoqlar (CNN) va yengil CNN](#11-cnn-91-92)
12. [Obyektlarni aniqlash (Object Detection) va segmentatsiya](#12-object-detection-101)
13. [Ketma-ket modellar: RNN, LSTM, GRU](#13-ketma-ket-modellar-rnn-lstm-gru-111)
14. [Tabiiy tilni qayta ishlash (NLP): kirish, matn tayyorlash, encoding, tokenizatsiya](#14-tabiiy-tilni-qayta-ishlash-nlp)
15. [Transformerlar va LLM](#15-transformerlar-va-llm-13)
16. [GPT-2 ni noldan o'qitish](#16-gpt-2-ni-noldan-oqitish-132)
17. [Homework 2: CNN'ni noldan o'qitish (Tiny ImageNet)](#17-homework-2-cnnni-noldan-oqitish-tiny-imagenet)
18. [Formulalar varag'i (cheat sheet)](#18-formulalar-varagi)
19. [O'qish rejasi](#19-oqish-rejasi)

---

## Kurs haqida qisqacha

| Baholash | Ulush |
|---|---|
| Davomat | 10% (8 va undan ortiq qoldirish — avtomatik "Fail", tibbiy ma'lumotnoma qabul qilinmaydi) |
| Oraliq (Mid-term) imtihon | 25% |
| Yakuniy (Final) imtihon | 25% |
| Uy vazifalari | 20% (2 × 10%) |
| Term loyiha | 20% (4–6 kishilik jamoa, CV / NLP / Generative AI) |
| Qo'shimcha ball | 10 ballgacha |

Konspekt (note-taking) oraliq va yakuniy imtihondan oldin tekshiriladi.

---

## 1. AI ga kirish (1.1)

### Asosiy ta'riflar
- **Sun'iy intellekt (AI)** — odatda inson aqlini talab qiladigan vazifalarni bajaradigan tizimlar qurish sohasi. To'rt qobiliyat: **idrok qilish** (perceive — rasm, ovoz, matnni tushunish), **mulohaza** (reason — xulosa chiqarish), **o'rganish** (learn — tajribadan yaxshilanish), **harakat** (act — dunyoda harakat qilish).
- **AI ⊃ ML ⊃ DL.**
  - AI — eng keng maqsad (qo'lda yozilgan qoidalar ham kiradi).
  - ML — qoidalarni qo'lda yozmasdan, **ma'lumotdan** naqsh o'rganadigan tizimlar.
  - DL — ko'p qatlamli neyron tarmoqlar orqali tobora abstrakt tasvirlarni o'rganadigan ML qismi.
- **AI ning 6 ta asosiy yo'nalishi:** NLP, bilimlarni ifodalash (knowledge representation), avtomatlashtirilgan mulohaza (automated reasoning), mashina o'rganishi, kompyuter ko'rishi va nutqni tanish, robototexnika.

### Tarix (tartibini eslab qoling)
Turing "Imitation Game" (1950) → Dartmouth seminari, "Artificial Intelligence" atamasi (1956) → 1970–80-yillar: ikki "AI qishi" → Deep Blue Kasparovni yengdi (1997) → **AlexNet (2012)** — DL portlashi → AlphaGo Lee Sedolni yengdi (2016) → ChatGPT (2022).

### ML ning uch paradigmasi
| Paradigma | Ma'lumot | Misollar |
|---|---|---|
| Supervised (nazoratli) | (kirish, to'g'ri javob) juftliklari | Spam aniqlash, uy narxi, rentgen tashxisi |
| Unsupervised (nazoratsiz) | Belgisiz (label yo'q) | Mijozlarni segmentlash, anomaliya aniqlash, mavzularni topish |
| Reinforcement (mustahkamlash) | Agent → harakat → mukofot/jarima | AlphaGo, yuruvchi robotlar, data-markaz sovutishini optimallash |

### ML pipeline
Ma'lumot yig'ish → Modelni o'qitish → Baholash (ko'rilmagan ma'lumotda) → Deploy va bashorat → Monitoring va qayta o'qitish (bu sikl takrorlanadi).

### Nima uchun DL aynan hozir (≈2012)?
G'oya 1980-yillardan beri bor. Uch omil birlashdi: **ma'lumot** (raqamli rasm, matn, sensorlar), **hisoblash quvvati** (GPU/TPU), **algoritmlar** (CNN, Transformer, o'qitish usullari).

### LLM qanday ishlaydi
1. **Tokenize** — matn tokenlarga (so'z bo'laklariga) bo'linadi.
2. **Keyingi tokenni bashorat qilish** — model oldingi barcha tokenlar asosida keyingisini bashorat qilishga o'qitiladi.
3. **Masshtabdan o'rganish** — ulkan korpusdan grammatika, faktlar, naqshlar.
4. **Generatsiya** — ishlatishda tokenlarni bittadan, ehtimolliklardan tanlab chiqaradi.

**Gallyutsinatsiya** — LLM ishonarli matnni bashorat qiladi, ma'lumotlar bazasi kabi faktlarni "bilmaydi", shuning uchun noto'g'ri ma'lumotni ishonch bilan aytishi mumkin.

### Cheklovlar va mas'uliyat
- Cheklovlar: gallyutsinatsiya, haqiqiy tushunishning yo'qligi (pattern matching), mo'rtlik (kichik o'zgarish — katta xato), ma'lumotga bog'liqlik (bias meros qoladi).
- **Bias misollari:** yuzni tanish tizimlarida ayollar va qora tanlilar uchun xato yuqori (o'quv to'plamida kam vakillik); ishga olish algoritmlari gender bilan bog'liq signallar asosida nomzodlarni pasaytirgan.
- Kelajak trendlari: multimodal AI, avtonom agentlar, kichik va samarali modellar, regulyatsiya (EU AI Act).

---

## 2. Mashina o'rganishi va chiziqli regressiya (1.2, 2.1)

**Notebooklar:** `linear_regression.ipynb`, `polynomial_regression_numpy.ipynb`

### Ta'riflar
- **Arthur Samuel (1959):** ML — "kompyuterlarga aniq dasturlashtirilmasdan o'rganish qobiliyatini beradigan soha".
- **Supervised** ikki turga bo'linadi:
  - **Tasnif (classification)** — diskret sinf: Logistic Regression, Decision Tree, Naive Bayes, KNN, SVM (spam, nutqni tanish).
  - **Regressiya** — uzluksiz qiymat: Linear, Ridge, Stepwise Regression (aksiya narxi, yog'ingarchilik).
- **Unsupervised:** klasterlash (K-Means, MeanShift) va o'lchamni kamaytirish (PCA, LDA, Autoencoder).

### Belgilash
- `m` — o'quv misollari soni, `x` — kirish (feature), `y` — chiqish (target), `(x⁽ⁱ⁾, y⁽ⁱ⁾)` — i-misol.
- Kurs davomida asosiy misol: **Selsiy → Farengeyt**, $F = 32 + 1.8t$ (ya'ni θ₀ = 32, θ₁ = 1.8).

### Bir o'zgaruvchili chiziqli regressiya
- **Gipoteza:** $h_\theta(x) = \theta_0 + \theta_1 x$  (yoki $y = b + wx$)
- **Xarajat (cost) funksiyasi — kvadrat xato:**

  $J(\theta_0, \theta_1) = \frac{1}{2m}\sum_{i=1}^{m} \left(h_\theta(x^{(i)}) - y^{(i)}\right)^2$

- **Maqsad:** $\min J(\theta_0, \theta_1)$.

**Slayddagi misol** ($h_\theta(x) = \theta_1 x$, ma'lumot (1,1), (2,2), (3,3)):
- $J(1) = 0$
- $J(0.5) = \frac{1}{6}(0.25 + 1 + 2.25) = \frac{3.5}{6} \approx 0.58$
- $J(0) = \frac{1}{6}(1 + 4 + 9) = \frac{14}{6} \approx 2.33$

### Gradient descent
```math
\text{yaqinlashguncha takrorla:}\quad \theta_j := \theta_j - \alpha \frac{\partial J}{\partial \theta_j} \qquad (j = 0 \text{ va } j = 1 \text{ uchun BIR VAQTDA})
```

```math
\frac{\partial J}{\partial \theta_0} = \frac{1}{m}\sum_{i=1}^{m}\left(h_\theta(x^{(i)}) - y^{(i)}\right) \qquad
\frac{\partial J}{\partial \theta_1} = \frac{1}{m}\sum_{i=1}^{m}\left(h_\theta(x^{(i)}) - y^{(i)}\right) x^{(i)}
```
- **α (learning rate):** juda kichik bo'lsa — sekin; juda katta bo'lsa — minimumdan o'tib ketadi, yaqinlashmaydi yoki hatto uzoqlashadi (diverge).
- Hosila musbat (musbat qiyalik) bo'lsa θ kamayadi, manfiy bo'lsa — oshadi. Minimumda hosila = 0, θ o'zgarmaydi.
- α o'zgarmas bo'lsa ham minimumga yaqinlashadi, chunki gradient kichrayib, qadamlar **avtomatik kichrayadi**.

### Ko'p o'zgaruvchili regressiya va vektor ko'rinish
- $h(x) = \theta_0 x_0 + \theta_1 x_1 + \dots + \theta_n x_n$, bunda **x₀ = 1** (bias uchun birlar ustuni qo'shiladi: `np.hstack((ones, X))`).
- Matritsa ko'rinishi: $h = X\theta$
- Vektorli gradient descent: $\theta := \theta - \alpha \frac{1}{m} X^T (X\theta - y)$

Slayddagi misol: `X` (5 × 4, birlar ustuni bilan), $y = [50, 59, 68, 77, 86]^T$, θ = 0 → boshlang'ich $J = 2393$. α = 0.001 bilan 1-iteratsiyadan keyin $\theta \approx [1.45, 1.527, 0.369, 0.06]$, $J \approx 62.6$.

### Normal tenglama (yopiq yechim)
$\theta = (X^T X)^{-1} X^T y$

| Gradient Descent | Normal Equation |
|---|---|
| α ni tanlash kerak | α kerak emas |
| Ko'p iteratsiya kerak | Iteratsiya yo'q |
| Feature soni juda ko'p bo'lsa ham yaxshi ishlaydi | Feature ko'p bo'lsa juda sekin, chunki (XᵀX)⁻¹ ni hisoblash kerak (≈ O(n³)) |

### Normallashtirish (notebookdagi muhim nuqta)
`x_norm = (x − mean) / std`. **Mean va std faqat train to'plamdan olinadi**, test ham shu qiymatlar bilan normallashtiriladi. Normallashtirish katta qiymatli feature'larda gradient descentni ancha tezlashtiradi (notebookda α = 0.01 bilan 1000 iteratsiya yetadi).

### Polinomial regressiya
- Yangi feature'lar yasaladi: $x \to [1, x, x^2, x^3, \dots]$, keyin oddiy chiziqli regressiya o'qitiladi.
- **Muhim:** model **parametrlarga nisbatan chiziqli** bo'lib qoladi; "polinomial" faqat feature'lar shaklini bildiradi.
- `sklearn`: `make_pipeline(PolynomialFeatures(degree=2), LinearRegression())`.
- **degree** — asosiy giperparametr: past daraja → underfitting, juda yuqori → overfitting (train R² oshadi, test R² bilan oraliq kengayadi).

---

## 3. Logistik regressiya (2.2)

**Notebook:** `logistic_regression.ipynb`

### Nima uchun chiziqli regressiya tasnifga yaramaydi
$h_\theta(x) = X\theta$ 1 dan katta yoki 0 dan kichik qiymat berishi mumkin, outlier'lar esa 0.5 chegarasini siljitib yuboradi. Bizga $0 \le h_\theta(x) \le 1$ kerak.

### Model
- **Sigmoid (logistik) funksiya:** $g(z) = \frac{1}{1 + e^{-z}}$, $h_\theta(x) = g(X\theta)$
- $g(0) = 0.5$; z ≥ 0 bo'lsa g(z) ≥ 0.5 → y = 1 deb bashorat qilinadi.
- **Talqin:** $h_\theta(x) = P(y = 1 \mid x; \theta)$. Masalan, $h_\theta(x) = 0.7$ → o'simta xavfli bo'lish ehtimoli 70%. $P(y=0 \mid x) = 1 - P(y=1 \mid x)$.

### Qaror chegarasi (decision boundary)
Misol: θ = [−3, 1, 1] → $y = 1$, agar $-3 + x_1 + x_2 \ge 0$, ya'ni $x_1 + x_2 \ge 3$. Chegara: $x_1 + x_2 = 3$ (bu chiziqda hθ = 0.5). Polinomial feature'lar bilan chegara egri (masalan, aylana) bo'lishi mumkin.

### Xarajat funksiyasi (log loss / binary cross-entropy)
```math
\text{Cost} = \begin{cases} -\log h_\theta(x) & \text{agar } y = 1 \\ -\log\left(1 - h_\theta(x)\right) & \text{agar } y = 0 \end{cases}
```

```math
J(\theta) = -\frac{1}{m}\sum_{i=1}^{m}\left[y^{(i)}\log h_\theta(x^{(i)}) + \left(1 - y^{(i)}\right)\log\left(1 - h_\theta(x^{(i)})\right)\right]
```
Mantiq: y = 1 bo'lganda model hθ → 0 desa, xarajat → ∞.

Gradient descent qoidasi chiziqli regressiyadagi bilan **bir xil ko'rinishda**: $\theta_j := \theta_j - \frac{\alpha}{m}\sum_{i=1}^{m} \left(h_\theta(x^{(i)}) - y^{(i)}\right) x_j^{(i)}$. Farqi shundaki, bu yerda hθ — sigmoid.

**Slayddagi misol:** θ = 0 → barcha hθ = 0.5 → $J = -\log(0.5) = 0.693$. Keyingi iteratsiyalarda J = 0.638, 0.595, …

### Ko'p sinfli tasnif — One-vs-All (One-vs-Rest)
Har bir sinf `i` uchun alohida logistik klassifikator $h_\theta^{(i)}(x) = P(y = i \mid x)$ o'qitiladi ("i-sinf" va "qolganlari"). Yangi `x` uchun $\max_i h_\theta^{(i)}(x)$ beradigan sinf tanlanadi. K ta sinf → K ta klassifikator.

### Overfitting va regulyarizatsiya
- **Underfit = yuqori bias** (juda sodda model), **overfit = yuqori variance** (train'da J ≈ 0, yangi ma'lumotda yomon).
- Yechimlar: (1) feature sonini kamaytirish (qo'lda yoki model tanlash algoritmi); (2) **regulyarizatsiya** — barcha feature'lar qoladi, lekin θj qiymatlari kichraytiriladi.
- **L2 (Ridge):** $J(\theta) = \frac{1}{2m}\left[\sum (h_\theta - y)^2 + \lambda\sum_{j=1}^{n} \theta_j^2\right]$
- Gradient: $\theta_0$ **regulyarizatsiya qilinmaydi**; $j \ge 1$ uchun: $\theta_j := \theta_j - \alpha\left[\frac{1}{m}\sum (h_\theta - y)x_j + \frac{\lambda}{m}\theta_j\right]$
- Logistik regressiya uchun ham xuddi shunday: J ga $+ \frac{\lambda}{2m}\sum \theta_j^2$ qo'shiladi.
- λ juda katta → underfitting; λ = 0 → regulyarizatsiya yo'q.

---

## 4. Modellarni baholash (3.1)

**Notebook:** `Evaluating_ML_Models.ipynb`

### Nima uchun baholash kerak
Umumlashtirish qobiliyati (overfit/underfit), model tanlash, giperparametrlarni sozlash, kuchli va zaif tomonlarni tushunish, benchmark bilan solishtirish.

### Regressiya metrikalari
| Metrika | Formula | Izoh |
|---|---|---|
| MSE | $\frac{1}{m}\sum (\hat{y} - y)^2$ | Katta xatolarga sezgir |
| RMSE | $\sqrt{\text{MSE}}$ | Target bilan bir xil birlikda |
| MAE | $\frac{1}{m}\sum \lvert \hat{y} - y \rvert$ | Katta xatolarga kamroq sezgir |
| R² | $1 - \frac{\sum (y - \hat{y})^2}{\sum (y - \bar{y})^2}$ | 1 ga yaqin — yaxshi; 0 — o'rtachadan yaxshi emas |

> Diqqat: slaydda R² maxrajida `h` yozilgan, to'g'risi $\sum (y^{(i)} - \bar{y})^2$ (notebookda to'g'ri).

### Tasnif metrikalari — confusion matrix
|  | Bashorat: Positive | Bashorat: Negative |
|---|---|---|
| **Haqiqiy: Positive** | TP | FN |
| **Haqiqiy: Negative** | FP | TN |

- **Accuracy** = (TP + TN) / Jami
- **Precision** = TP / (TP + FP) — "Model ko'targan signallardan nechtasi haqiqiy?" FP qimmat bo'lganda muhim (spam filtri: muhim xat spamga tushib qolmasin).
- **Recall (Sensitivity)** = TP / (TP + FN) — "Haqiqiy pozitivlardan nechtasini topdik?" FN xavfli bo'lganda muhim (saraton skriningi, aeroportda qurol aniqlash).
- **F1** = 2·P·R / (P + R) — garmonik o'rtacha.

**Slayddagi misol:** TP = 4, TN = 3, FP = 2, FN = 1 → Accuracy = 70%, Precision = 0.667, Recall = 0.8, F1 = 0.73.

**Balanssiz ma'lumotda accuracy aldaydi** (8-bo'limga qarang): 99.8% normal tranzaksiyada "har doim normal" degan model 99.8% accuracy oladi, lekin bitta firibgarlikni ham topmaydi.

---

## 5. Naive Bayes va KNN (3.2)

### Bayes teoremasi
$P(A \mid B) = \frac{P(B \mid A) P(A)}{P(B)}$

Tanga misoli: {HH, HT, TH, TT}. P(ikki gerb) = 1/4, P(kamida bitta raqam) = 3/4. P(2-tanga gerb | 1-tanga raqam) = 0.5·0.5/0.5 = 0.5.

### Naive Bayes klassifikatori
- "Naive" — feature'lar **sinf berilganda o'zaro mustaqil** deb faraz qilinadi:
  $P(\text{sinf} \mid x_1, \dots, x_n) \propto P(x_1 \mid \text{sinf}) \cdots P(x_n \mid \text{sinf}) \cdot P(\text{sinf})$
- Qadamlar: chastota jadvali → likelihood jadvali → har sinf uchun ko'paytma → normallashtirish → eng katta ehtimollikli sinf.

**Do'kon misoli** (15 ta yozuv: Buy = Yes 10, No 5):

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
- Normallashtirish: Yes = 0.982 / 1.091 ≈ **90%**, No ≈ **10%** → xarid qiladi.

> Slayddagi uy vazifasi (Weekday, Discount = No, Free delivery = Yes) — imtihon savollarida yechilgan.

**Afzalliklari:** oddiy, kam ma'lumot yetadi, uzluksiz va diskret ma'lumot bilan ishlaydi, yaxshi masshtablanadi, tez (real vaqt), ahamiyatsiz feature'larga sezgir emas.
**Kamchiliklari:** mustaqillik farazi kamdan-kam to'g'ri; **zero-frequency** muammosi (ko'rilmagan qiymat → ehtimollik 0, yechim — Laplace smoothing); ehtimolliklar yaxshi kalibrlanmagan; balanssiz ma'lumotda ko'pchilik sinf tomonga og'adi.

### K-Nearest Neighbors (KNN)
- **Non-parametric** (parametr o'rganmaydi) va **lazy** ("dangasa") algoritm: o'quv to'plamini xotirada saqlaydi, hisob-kitob faqat bashorat paytida bo'ladi.
- Algoritm: (1) yangi nuqtadan barcha nuqtalargacha masofa → (2) saralash/rank → (3) eng yaqin k ta qo'shni → tasnifda **ko'pchilik ovozi**, regressiyada **o'rtacha**.
- **Masofalar:**
  - Evklid: $\sqrt{\sum (x_i - y_i)^2}$ — uzluksiz feature'lar uchun standart.
  - Manxetten: $\sum \lvert x_i - y_i \rvert$ — grid bo'ylab yurish, butun sonli feature'lar.
  - Minkovskiy: $\left(\sum \lvert x_i - y_i \rvert^p\right)^{1/p}$; p = 1 → Manxetten, p = 2 → Evklid.
- **Iris misoli:** yangi nuqta (5.2, 3.1), k = 3 → eng yaqinlar 0.22, 0.36, 0.608 (uchalasi Setosa) → **Setosa**.
- **k ni tanlash:** turli k uchun xato hisoblanib, **elbow point** tanlanadi (slaydda k = 5). Kichik k → overfitting (shovqinga sezgir), katta k → bashorat "silliqlashadi", k = N bo'lsa doim ko'pchilik sinf.
- **Afzalliklar:** oddiy, yangi ma'lumotga tez moslashadi, giperparametrlar kam (k va masofa).
- **Kamchiliklar:** yomon masshtablanadi (xotira va hisoblash), **o'lchamlar la'nati** (curse of dimensionality), kichik k da overfitting. Feature masshtablash (scaling) muhim!

---

## 6. Decision Tree va Random Forest (4.1)

### Decision Tree
- Ierarxik tuzilma: root (ildiz), decision (ichki) node, leaf (barg/terminal) node, branch/sub-tree, parent/child node. **Pruning** — overfittingni kamaytirish uchun tugunlarni kesish.
- Non-parametric, supervised; tasnif va regressiya uchun.
- **Turlari:** ID3 (entropiya / information gain), C4.5 (ID3 ning yaxshilangani: yo'qolgan qiymatlar va uzluksiz atributlar), CART (**Gini impurity**, tasnif va regressiya).
- Qurilish: **top-down, greedy** (har qadamda lokal eng yaxshi split; global optimum kafolatlanmaydi), rekursiv bo'linish, odatda binary split.
- Farazlar/xususiyatlar: overfittingga moyil, outlier'larga sezgir, yo'qolgan qiymatlar oldindan qayta ishlanishi kerak.

### Entropiya va Information Gain
```math
\begin{aligned}
E(S) &= -p_{+}\log_2 p_{+} - p_{-}\log_2 p_{-} \\
IG(S, a) &= E(S) - \sum_{v} \frac{\lvert S_v \rvert}{\lvert S \rvert}\, E(S_v)
\end{aligned}
```
- E = 0 → toza (pure) tugun; ikki sinf teng bo'lsa E = 1 (maksimal aralashganlik).
- Entropiya qanchalik yuqori bo'lsa, tozalik shunchalik past.
- **Eng katta IG** ga ega atribut root/decision node bo'ladi.

**Misol (slayddan):** 8 Yes / 4 No → chap: 5 Yes / 2 No (E ≈ 0.863), o'ng: 3 Yes / 2 No (E ≈ 0.971). Chap tugun tozaroq.

**Play Tennis to'plami** (14 kun: 9 Yes / 5 No, E(S) = 0.940):
- IG(Outlook) = 0.247 ← **eng katta → root**
- IG(Humidity) = 0.152
- IG(Wind) = 0.048
- Overcast har doim Yes (toza barg). Sunny → Humidity bo'yicha, Rain → Wind bo'yicha bo'linadi.
- X_test = {Sunny, High humidity, Hot, Weak} → Sunny → High → **No**.

### Random Forest
- **Ensemble** usuli: ko'p decision tree, har biri:
  1. **Bootstrap** to'plamda (qaytarib tanlangan tasodifiy namuna) o'qitiladi;
  2. har bir split'da feature'larning **tasodifiy qismini** ko'radi.
- Natija: tasnifda **ko'pchilik ovozi**, regressiyada **o'rtacha** (bootstrap + aggregation = bagging).
- Nega ishlaydi: daraxtlar bir-biridan farqli → xatolar o'zaro kompensatsiyalanadi → overfitting kamayadi.
- Xususiyatlari: yo'qolgan ma'lumotlar bilan ishlay oladi, **feature importance** beradi, katta va murakkab ma'lumotlarda yaxshi, tasnif va regressiya uchun.

---

## 7. Support Vector Machine (4.2)

**Notebooklar:** `SVM.ipynb`, `kernel_svm_from_scratch.ipynb`

### G'oya
- Ikki sinfni ajratuvchi gipertekisliklar cheksiz ko'p; SVM **margin'i maksimal** bo'lganini tanlaydi.
- **Logistik regressiya — ehtimollik yondashuvi**, **SVM — geometrik, margin'ga asoslangan**.
- SVM faqat **support vector**lar (gipertekislikka eng yaqin nuqtalar) orqali aniqlanadi; logistik regressiya barcha nuqtalardan foydalanadi.
- Tavsiya: avval logistik regressiyani sinang, yetarli bo'lmasa — kernelsiz SVM; ular o'xshash natija beradi.

### Matematika
- Gipertekislik: $w \cdot x + b = 0$ (w — normal vektor, b — siljish).
- Qaror qoidasi: $w \cdot x + b \ge 0$ → musbat, aks holda manfiy.
- Margin chiziqlari: $w \cdot x + b = +1$ (L1) va $w \cdot x + b = -1$ (L2).
- Shart (y ∈ {−1, +1}): $y_i(w \cdot x_i + b) \ge 1$.
- Margin kengligi: $d = \frac{2}{\lVert w \rVert}$ → maksimallashtirish ⇔ **$\min \frac{1}{2}\lVert w \rVert^2$** (hard margin).
- Dot product: $A \cdot B = \lvert A \rvert \cos\theta \cdot \lvert B \rvert$; nuqta qaysi tomonda ekanini aniqlash uchun x ni w ga proyeksiya qilamiz (w birlik vektor bo'lishi kerak).

### Soft margin
$J(w, b) = \frac{1}{2}\lVert w \rVert^2 + C\sum \max\left(0, 1 - y_i(w^T x_i + b)\right)$  (hinge loss; ζᵢ — slack o'zgaruvchilar)
- To'g'ri tasniflangan nuqtalar uchun ζ = 0; noto'g'ri tasniflanganlar uchun ζ — o'z margin chizig'igacha masofa.
- **Katta C** → buzilishlar qattiq jazolanadi → tor margin, kam xato (overfitting xavfi).
- **Kichik C** → ko'proq buzilishga ruxsat → keng margin, silliqroq chegara.

### Kernel trick
- Chiziqli ajralmaydigan ma'lumotni yuqoriroq o'lchamga ko'chiramiz (φ), u yerda gipertekislik ishlaydi.
- SVM dual masalasi faqat skalyar ko'paytmalarni talab qiladi, shuning uchun φ ni aniq hisoblamasdan $K(x_i, x_j) = \varphi(x_i)^T \varphi(x_j)$ ishlatiladi.
- **Polinomial:** $K = (\gamma x^T z + r)^d$. Misol: $(x^T z)^2 = \varphi(x)^T \varphi(z)$, bunda $\varphi(x) = (x_1^2, \sqrt{2}x_1 x_2, x_2^2)$ — 2D dan 3D ga.
- **RBF (Gauss):** $K = \exp\left(-\gamma \lVert x - z \rVert^2\right)$ — cheksiz o'lchamli; masofa 0 → 1, uzoq → 0. Kichik γ → keng "do'ngliklar", deyarli chiziqli chegara (underfit); katta γ → har nuqta "orol" (overfit, deyarli hamma nuqta support vector).
- **Sigmoid:** neyron tarmoqqa o'xshash.
- Kernel tanlash — giperparametr sozlash orqali.
- Afzalliklar: yuqori o'lchamlarda samarali, kernel bilan murakkab masalalar, outlier'larga kam sezgir, rasm tasnifi. Kamchiliklar: kernel tanlash qiyin, katta ma'lumotda sekin/yomon, C va γ ni sozlash qiyin.

---

## 8. Ma'lumotlarni tayyorlash (5.2)

**Notebook:** `titanic_data_preparation.ipynb` (har bir bosqich aniqlikka qanday ta'sir qilishini o'lchaydi)

### Asosiy faktlar
- "**Garbage in, garbage out**". Data scientist vaqtining 60–70% i tayyorlashga ketadi; korxona ma'lumotlarining ~80% i strukturasiz.
- **Strukturali:** jadval (CSV), relyatsion DB (SQL), vaqt qatorlari (xronologik bo'linadi!).
- **Strukturasiz:** matn (tokenizatsiya, embedding), rasm/video (o'lcham, normallashtirish, augmentatsiya), audio (spektrogramma). **Yarim strukturali:** JSON, XML, loglar.
- Pipeline: **Collect → Inspect → Clean → Transform → Store → Visualize**. Avtomatlashtiring, versiyalang.
- Inspeksiya: `df.shape`, `df.dtypes`, `df.head()`, `df.describe()`.

### Xom ma'lumotning 6 muammosi
Yo'qolgan qiymatlar, dublikatlar, noto'g'ri format, outlier'lar, nomuvofiqlik ('Tashkent'/'tashkent'), buzilgan bog'lanishlar (foreign key).

### Yo'qolgan qiymatlar mexanizmi
| Tur | Ma'nosi | Misol |
|---|---|---|
| MCAR | Hech narsaga bog'liq emas | Sensor qisqa vaqt o'chdi |
| MAR | Boshqa kuzatiladigan o'zgaruvchilarga bog'liq | Keksalar daromad savolini ko'proq o'tkazib yuboradi |
| MNAR | Qiymatning o'ziga bog'liq (eng qiyin) | Yuqori daromadlilar daromadini yashiradi |

To'ldirish usullari: drop (`dropna`), mean/median (sonli), mode (kategorik), `KNNImputer`, `IterativeImputer` (MICE), DL imputerlar (GAIN, datawig).

Titanic'da: `deck` (77% yo'q) → o'chirildi; `age` (~20%) → KNN Imputer; `embarked` → mode; `fare` → median.

### Dublikatlar
Aniq dublikat: `df.drop_duplicates()`. Deyarli dublikat (xatolar, format): recordlinkage, dedupe.

### Outlier'lar
- **IQR:** Q1 = 25-, Q3 = 75-persentil, IQR = Q3 − Q1; chegaralar $Q_1 - 1.5 \cdot IQR$ va $Q_3 + 1.5 \cdot IQR$. Taqsimotga faraz qilmaydi.
- **Z-score:** $z = \frac{x - \mu}{\sigma}$, `|z| > 3` → outlier. Normal taqsimotni faraz qiladi.
- **ML usullari:** Isolation Forest (anomaliyani ajratish uchun kam split kerak), Local Outlier Factor (zichlikka asoslangan), Autoencoder (katta rekonstruksiya xatosi).
- Titanic: `fare` outlier'lari o'chirilmadi, **clipping** qilindi (1-klass yo'lovchilari haqiqatan qimmat to'lagan).

### Sifatning 6 o'lchovi
Completeness, Accuracy, Consistency, Timeliness, Uniqueness, Validity. Vositalar: ydata-profiling, Great Expectations, Apache Griffin.

### Masshtablash (scaling)
| Usul | Formula | Natija | Outlier'ga sezgirlik | Qachon |
|---|---|---|---|---|
| Min-Max | $\frac{x - \min}{\max - \min}$ | [0, 1] | Juda sezgir | NN, KNN, SVM |
| Standardization (Z-score) | $\frac{x - \mu}{\sigma}$ | μ = 0, σ = 1 | Sezgir | Chiziqli/logistik regressiya, PCA |
| Robust | $\frac{x - \text{median}}{Q_3 - Q_1}$ | Medianaga markazlashgan | Chidamli | Outlier'lar ko'p bo'lsa |

**OLTIN QOIDA: scaler/encoder/imputer faqat TRAIN'da `fit` qilinadi; testda faqat `transform`.** Aks holda **data leakage** bo'ladi: metrikalar zo'r ko'rinadi, ishlab chiqarishda model yiqiladi.

### Kategoriyalarni kodlash
- **Label encoding:** faqat tartibli (ordinal) kategoriyalar uchun (small < medium < large). Tartibsiz kategoriyaga qo'llash soxta sonli munosabat yaratadi.
- **One-hot:** tartibsiz (nominal), unikal qiymatlar soni kam bo'lsa (`pd.get_dummies`).
- **Target encoding:** yuqori kardinallik (yuzlab kategoriya) — har kategoriya o'rniga target o'rtachasi.
- **Entity embeddings:** NN har kategoriya uchun zich vektor o'rganadi (TabNet, FT-Transformer, tavsiya tizimlari).

### Big Data — 5V
Volume, Velocity, Variety, Veracity, Value.

### Sinf balanssizligi
- Accuracy o'rniga precision, recall, F1, PR-AUC.
- **SMOTE:** minoritar sinfdan nuqta → uning k ta minoritar qo'shnisi → ular orasida interpolyatsiya qilib yangi nuqta. Alternativalar: ADASYN, Borderline-SMOTE, `class_weight='balanced'` / focal loss.
- **SMOTE faqat train'ga qo'llanadi, test'ga hech qachon.**

### Augmentatsiya
- Rasm: aylantirish, flip, crop, yorqinlik/kontrast, Gauss shovqini, zoom; zamonaviy: AutoAugment/RandAugment, Mixup/CutMix, diffuziya sintezi.
- Audio: time stretch, pitch shift, fon shovqini, ovoz balandligi, SpecAugment, reverb.

### Feature engineering va selection
- Engineering: vaqt feature'lari (kun, soat, dam olish kuni), matematik o'zgartirish (log, sqrt, binning), kombinatsiya (debt_to_income), matn feature'lari. Titanic'da: `family_size = sibsp + parch + 1`, `is_alone`, ismdan `title`, `fare_per_person`.
- Selection:
  - **Filter** (modelga bog'liq emas): Pearson, chi-kvadrat, ANOVA F-test, mutual information.
  - **Wrapper** (modelni qayta-qayta o'qitadi): RFE, forward/backward selection, BORUTA.
  - **Embedded** (o'qitish ichida): LASSO (L1), Ridge (L2), RF/GB importance.

### Zamonaviy yondashuvlar
- **Data-centric AI** (Andrew Ng): arxitekturani emas, ma'lumot sifatini iterativ yaxshilash (Cleanlab, Snorkel).
- Sintetik ma'lumot: GAN/VAE (CTGAN), LLM, simulyatsiya, differensial maxfiylik.
- Foundation model embeddinglari: matn — BERT, rasm — CLIP/ResNet, audio — Whisper; vektor DB (FAISS, Pinecone).
- Ishonchli pipeline: avtomatik validatsiya, data contracts, feature store (Feast), data versioning (DVC, MLflow).

### Bo'lish (splitting)
80/20 yoki 70/30; balanssiz ma'lumotda **stratified**; vaqt qatorlarida **aralashtirmasdan xronologik**; k-fold cross-validation — ishonchliroq baho.

Vositalar: pandas (< 1 GB), Polars (tez), Dask (1–100 GB), DuckDB (SQL), PySpark (100 GB+).

---

## 9. Nazoratsiz o'rganish (6.1, 6.2)

**Notebooklar:** `K-Means.ipynb`, `PCA.ipynb`

### K-Means
- Centroid (masofa)ga asoslangan klasterlash. Maqsad: nuqtalar va ularning centroidi orasidagi **kvadrat masofalar yig'indisini (SSE)** minimallashtirish.
- K-Means oldindan berilgan K ta klasterga bo'ladi; ierarxik klasterlash esa daraxtsimon tuzilma quradi.
- **Algoritm:**
  1. Tasodifiy K ta nuqtani boshlang'ich centroid sifatida tanlash.
  2. Har nuqtani eng yaqin centroidga biriktirish.
  3. Centroidlarni klasterdagi nuqtalarning **o'rtachasi** sifatida qayta hisoblash.
  4. 2–3 ni yaqinlashguncha (centroidlar o'zgarmay qolguncha yoki maksimal iteratsiyagacha) takrorlash.
- **Muammolar:** K ni tanlash; klasterlar o'lchami/zichligi har xil bo'lsa yomon; outlier'larga sezgir; tasodifiy boshlanish har safar boshqa natija beradi (notebookda seed = 11 va seed = 42 solishtiriladi).
- **K-Means++** (boshlang'ich centroidlarni tanlash):
  1. Birinchi centroid — tasodifiy nuqta.
  2. Har nuqta uchun eng yaqin tanlangan centroidgacha masofa D(x).
  3. Keyingi centroid **ehtimolligi D(x)² ga proporsional** holda tanlanadi.
  4. K ta centroid tanlanguncha takrorlanadi.
  - Slayd misoli: A(1,2) birinchi; D² = 0, 2, 20, 34, 100 (yig'indi 156) → E(9,8) ehtimolligi 100/156 = 0.641. Keyin min(D²) = 0, 2, 20, 18, 0 → keyingisi ehtimol C yoki D.
  - Boshlanishi qimmatroq, lekin K-Means tezroq yaqinlashadi va klasterlar yaxshiroq.
- **K ni tanlash — Elbow usuli:** x — K, y — SSE; egri "tirsak" hosil qilib, keyin tekislanadigan nuqta.

### PCA (Principal Component Analysis)
- O'lchamni kamaytirish: ko'p o'zgaruvchini kamroq o'zgaruvchiga, axborotning ko'p qismini saqlagan holda. Biroz aniqlik soddalik uchun qurbon qilinadi.
- Bosh komponentalar — boshlang'ich o'zgaruvchilarning **chiziqli kombinatsiyalari**, o'zaro **korrelyatsiyasiz** (perpendikulyar). PC1 — **maksimal dispersiya** yo'nalishi, PC2 — undan keyingi va PC1 ga perpendikulyar va hokazo. p ta o'zgaruvchi → p ta komponenta.
- Kamchilik: komponentalarni talqin qilish qiyin (real ma'nosi yo'q).
- **Qadamlar:**
  1. O'rtachani hisoblash va markazlashtirish: $X_c = X - \bar{X}$
  2. Kovariatsiya matritsasi: $\text{Cov}(x, y) = \frac{1}{n - 1}\sum (x_i - \bar{x})(y_i - \bar{y})$
  3. Xos qiymatlar: $\det(S - \lambda I) = 0$
  4. Xos vektorlar: $(S - \lambda I)u = 0$ (normallashtiriladi)
  5. Proyeksiya: $PC_1 = X_c u_1$ (eng katta λ ga mos vektor)

**Slayd misoli:** X = [(4,11), (8,4), (13,5), (7,14)]
- X̄ = (8, 8.5); S = [[14, −11], [−11, 23]]
- λ = (37 ± √565)/2 → λ₁ ≈ 30.38, λ₂ ≈ 6.62
- u₁ ≈ (0.557, −0.830)
- PC1 = [−4.305, 3.736, 5.693, −5.124]

Notebookda: 800 feature'li ma'lumot PCA bilan 50 ga kamaytirilib, SVM va RF aniqligi solishtiriladi. PCA `fit` ham faqat train'da!

---

## 10. Neyron tarmoqlar (7.1)

**Notebook:** `Neural_Network.ipynb`

### Perceptron
$\hat{y} = g\left(w_0 + \sum x_i w_i\right)$ — kirishlar × og'irliklar → yig'indi + bias → nochiziqli aktivatsiya g.
- Multi-output perceptron: har chiqish uchun alohida z.
- Bir yashirin qatlamli tarmoq: $z_i = w_{0,i}^{(1)} + \sum_j x_j w_{j,i}^{(1)}$, $a_i = g(z_i)$, $\hat{y} = g\left(w^{(2)T} a + b^{(2)}\right)$.
- Ko'p qatlam (deep) = qatlamlarni ketma-ket ulash.

### Loss funksiyalari
- **Binary cross-entropy** — 0 va 1 orasidagi ehtimollik chiqaradigan modellar (tasnif): $J = -\frac{1}{m}\sum \left[y \log \hat{y} + (1 - y)\log(1 - \hat{y})\right]$
- **MSE** — uzluksiz chiqishli regressiya: $J = \frac{1}{m}\sum (\hat{y} - y)^2$

### O'qitish (gradient descent)
1. Og'irliklarni **tasodifiy** initsializatsiya qilish.
2. Yaqinlashguncha: gradientni hisoblash $\frac{\partial J}{\partial W}$; yangilash $W := W - \alpha \frac{\partial J}{\partial W}$.
3. Og'irliklarni qaytarish.

### Forward va backpropagation (2–2–1 tarmoq misoli)
Forward:
```math
\begin{aligned}
a_1 &= g(x_1 w_{11} + x_2 w_{13} + b_{11}) \\
a_2 &= g(x_1 w_{12} + x_2 w_{14} + b_{12}) \\
\hat{y} &= g(a_1 w_{21} + a_2 w_{22} + b_2)
\end{aligned}
```
(Slaydda $w_{12}$ ikki marta yozilgan — to'g'risi $w_{14}$.)

Backprop (MSE, $\text{Loss} = (\hat{y} - y)^2$) — **zanjir qoidasi (chain rule)**:
```math
\begin{aligned}
\frac{\partial L}{\partial \hat{y}} &= 2(\hat{y} - y) \\
\frac{\partial L}{\partial w_{21}} &= \frac{\partial L}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial w_{21}} \\
\frac{\partial L}{\partial w_{11}} &= \frac{\partial L}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial a_1} \cdot \frac{\partial a_1}{\partial w_{11}}
\end{aligned}
```
Keyin barcha 9 parametr bir vaqtda yangilanadi: $w := w - \alpha \frac{\partial L}{\partial w}$.

Vektorli ko'rinish (notebookdan): $Z_1 = XW_1 + b_1$, $\hat{y} = Z_1 W_2 + b_2$, $\frac{dL}{d\hat{y}} = \frac{2(\hat{y} - y)}{m}$, $dW_2 = Z_1^T \cdot \frac{dL}{d\hat{y}}$.

### Aktivatsiya funksiyalari
| Funksiya | Formula | Diapazon | Izoh |
|---|---|---|---|
| Sigmoid | $\frac{1}{1 + e^{-z}}$ | (0, 1) | Ehtimollik chiqishi; katta |z| da gradient yo'qoladi |
| Tanh | $\frac{e^{z} - e^{-z}}{e^{z} + e^{-z}}$ | (−1, 1) | Nolga markazlashgan |
| ReLU | `max(0, z)` | [0, ∞) | Tez, yashirin qatlamlarda standart; manfiylarda gradient 0 ("o'lik neyron") |
| Leaky ReLU | $\max(\alpha z, z)$, α ≈ 0.01 | (−∞, ∞) | O'lik neyron muammosini kamaytiradi |

**Nochiziqlilik nega kerak:** aktivatsiyasiz qatlamlar zanjiri bitta chiziqli funksiyaga teng (notebookdagi birinchi regressiya tarmog'ida aktivatsiya yo'q, shuning uchun u aslida chiziqli regressiya).

### PyTorch'da
```python
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(2, 10); self.act = nn.ReLU()
        self.out = nn.Linear(10, 1);    self.sig = nn.Sigmoid()
    def forward(self, x):
        return self.sig(self.out(self.act(self.hidden(x))))

criterion = nn.BCELoss()            # regressiyada nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.1)
# o'qitish sikli: optimizer.zero_grad() → loss = criterion(model(X), y) → loss.backward() → optimizer.step()
# baholash: model.eval(); with torch.no_grad(): ...
```

---

## 11. CNN (9.1, 9.2)

### Nima uchun CNN
Rasmni bitta uzun vektorga yoyib, to'liq bog'langan (FC) tarmoqqa berish: parametrlar soni juda ko'p bo'ladi va fazoviy tuzilma yo'qoladi. CNN lokal filtrlar va og'irliklarni bo'lishish (weight sharing) orqali ishlaydi. Tarix: **AlexNet (Krizhevsky, Sutskever, Hinton, 2012)** ImageNet'da g'olib bo'lgan.

Rasm: rangli — 3 kanal (R, G, B), har biri 8 bit (0–255); kulrang — 1 kanal.

### Konvolyutsiya qatlami
Filtr (kernel) rasm ustida siljiydi va har bir joyda filtr og'irliklari bilan rasm bo'lagini element bo'yicha ko'paytirib, yig'indisiga bias qo'shadi:

```math
\text{chiqish} = \sum_{i,j,c} W_{i,j,c}\cdot x_{i,j,c} + b
```

Natija — **feature map**. Filtr chuqurligi kirish kanallari soniga teng: 32×32×3 rasm uchun filtr 5×5×3.

**Belgilar:**

| Belgi | Ma'nosi |
|---|---|
| $W_1$, $H_1$ | kirish kengligi va balandligi |
| $F$ | filtr o'lchami ($F\times F$) |
| $S$ | stride — filtr har safar necha pikselga siljiydi |
| $P$ | padding — chetga qo'shilgan nollar qatori |
| $C$ | kirish kanallari soni |
| $K$ | filtrlar soni (= chiqish chuqurligi) |

**Chiqish o'lchami:**

```math
W_2 = \frac{W_1 - F + 2P}{S} + 1 \qquad H_2 = \frac{H_1 - F + 2P}{S} + 1 \qquad D_2 = K
```

So'z bilan: *(kirish − filtr + 2·padding) ni stride'ga bo'lib, 1 qo'shiladi*. Natija butun son chiqmasa, filtr rasmga **sig'maydi**.

**Parametrlar soni** (og'irliklar + har filtrga bitta bias):

```math
\text{params} = \underbrace{F\cdot F\cdot C}_{\text{bitta filtr}}\cdot K + \underbrace{K}_{\text{bias}} = (F^2 C + 1)K
```

**O'lchamni saqlovchi padding** ($S = 1$ da $W_2 = W_1$ bo'lishi uchun):

```math
P = \frac{F - 1}{2} \qquad F=3 \Rightarrow P=1,\quad F=5 \Rightarrow P=2,\quad F=7 \Rightarrow P=3
```

**Misollar:**
- 7×7, $F = 3$, $S = 1$: $\frac{7-3}{1}+1 = 5$ → **5×5**.
- 7×7, $F = 3$, $S = 2$: $\frac{7-3}{2}+1 = 3$ → **3×3**.
- 7×7, $F = 3$, $S = 3$: $\frac{7-3}{3}+1 = 2.33$ → butun emas, **sig'maydi**.
- 7×7, $F = 3$, $S = 1$, $P = 1$: $\frac{7-3+2}{1}+1 = 7$ → **7×7** (o'lcham saqlanadi).
- 32×32×3, 10 ta 5×5 filtr, $S = 1$, $P = 2$: $\frac{32-5+4}{1}+1 = 32$ → **32×32×10**; parametrlar $(5\cdot5\cdot3 + 1)\cdot10 = 76\cdot10 =$ **760**.

### Pooling qatlami
- **Max pooling** — oynadagi maksimum; **average pooling** — o'rtacha.
- **O'rganiladigan parametrlari yo'q**; fazoviy invariantlik beradi, o'lchamni kamaytiradi.
- Chiqish o'lchami (padding yo'q), kanallar soni **o'zgarmaydi**:

```math
W_2 = \frac{W_1 - F}{S} + 1 \qquad D_2 = D_1
```

**Misol** (4×4 kirish, 2×2 oyna, $S = 2$ → $\frac{4-2}{2}+1 = 2$, ya'ni 2×2 chiqish):

```math
X = \begin{bmatrix} 1 & 1 & 2 & 4\\ 5 & 6 & 7 & 8\\ 3 & 2 & 1 & 0\\ 1 & 2 & 3 & 4 \end{bmatrix}
\qquad
\text{max}(X) = \begin{bmatrix} 6 & 8\\ 3 & 4 \end{bmatrix}
\qquad
\text{average}(X) = \begin{bmatrix} 3.25 & 5.25\\ 2 & 2 \end{bmatrix}
```

Masalan, chap yuqori oyna $\lbrace 1, 1, 5, 6 \rbrace$: max $= 6$, o'rtacha $= \frac{1+1+5+6}{4} = 3.25$.

### Yengil (lightweight) CNN (9.2)
- **Standart conv:** har filtr barcha kirish kanallarini ko'radi.
- **Grouped conv** (`groups = g`): kanallar $g$ guruhga bo'linadi, har guruh alohida konvolyutsiyalanadi → parametrlar taxminan $g$ marta kam (AlexNet, ResNeXt).
- **Depthwise separable conv:** (1) depthwise — har kanalga alohida filtr (`groups = kanallar soni`); (2) pointwise — 1×1 conv kanallarni aralashtiradi. MobileNet'ning asosi; parametr va hisoblash keskin kamayadi.

Parametrlar (bias'siz):

```math
\text{standart: } F^2\cdot C_{in}\cdot C_{out} \qquad \text{depthwise separable: } \underbrace{F^2\cdot C_{in}}_{\text{depthwise}} + \underbrace{C_{in}\cdot C_{out}}_{\text{pointwise}}
```

**Batch Normalization:** har mini-batch ichida aktivatsiyalarni standartlashtiradi, so'ng o'rganiladigan $\gamma$ (masshtab) va $\beta$ (siljish) qo'llanadi — tarmoq kerak bo'lsa standartlashtirishni "bekor qilishi" mumkin. O'qitishni tezlashtiradi va barqarorlashtiradi.

```math
\hat{x} = \frac{x - \mu_{\text{batch}}}{\sqrt{\sigma^2_{\text{batch}} + \varepsilon}} \qquad y = \gamma \hat{x} + \beta
```

---

## 12. Object Detection (10.1)

**Notebook:** `object_detection.ipynb` (Ultralytics YOLOv8)

### Vazifalar ierarxiyasi
- **Image classification** — rasmda nima bor.
- **Classification + localization** — bitta obyekt + uning **bounding box**i.
- **Object detection** — bir nechta obyekt, har birining sinfi va qutisi.
- **Segmentatsiya** — piksel darajasida.

### Lokalizatsiya uchun target vektor
$y = [P_c, b_x, b_y, b_h, b_w, c_1, c_2, c_3]$
- Pc — obyekt bormi (1/0); (bx, by) — markaz, bh, bw — balandlik/kenglik (rasm o'lchamiga nisbatan, (0,0) — yuqori chap, (1,1) — pastki o'ng); c1..c3 — sinflar (piyoda, mashina, mototsikl).
- Loss: Pc = 1 bo'lsa barcha komponentlar bo'yicha kvadrat xato; **Pc = 0 bo'lsa faqat (ŷ₁ − y₁)²** (qolganlari "farqi yo'q"). Amalda: Pc uchun logistik loss, qutilar uchun MSE, sinflar uchun softmax.
- **Landmark detection:** muhim nuqtalar koordinatalari (masalan, yuzda 68 nuqta, tanada pozitsiya nuqtalari).

### Sliding windows
Turli o'lchamdagi oynani rasm bo'ylab siljitib, har birini ConvNet'ga berish. Eng katta kamchiligi — **hisoblash narxi**. Konvolyutsion implementatsiyasi tezroq, lekin qutilar unchalik aniq emas.

### IoU (Intersection over Union)
$\text{IoU} = \frac{\text{kesishma yuzasi}}{\text{birlashma yuzasi}}$. Odatda **IoU ≥ 0.5** bo'lsa "to'g'ri". Ikki qutining ustma-ust tushish o'lchovi.

### Non-Max Suppression (NMS)
Bir obyektga tegishli takroriy qutilarni olib tashlaydi:
1. Pc past qutilarni tashlash (masalan, Pc ≤ 0.6).
2. Qutilar qolgan ekan: eng katta Pc'li qutini bashorat sifatida olish → u bilan **IoU ≥ 0.5** bo'lgan qolgan qutilarni tashlash.

> Slaydda "IoU ≤ 0.5 ni tashlash" deb yozilgan — bu xato. Eng yaxshi quti bilan **ko'p** ustma-ust tushgan (IoU ≥ 0.5) qutilar tashlanadi.

### Ikki toifa detektorlar
| Two-stage | One-stage |
|---|---|
| (1) region proposal, (2) tasnif + qutini aniqlashtirish | Bir qadamda sinf + quti |
| R-CNN, Fast R-CNN, Faster R-CNN, Mask R-CNN (+ segmentatsiya) | YOLO, SSD, RetinaNet |
| Aniqroq, kichik obyektlarda yaxshi; sekinroq | Juda tez (real vaqt); tarixan biroz kam aniq |

### Anchor boxes
- Oldindan belgilangan o'lcham va **aspect ratio**ga ega to'rtburchaklar; o'qitishda **o'rganilmaydi**. Har bir grid katagida bir nechtasi.
- Ground truth IoU'si **eng katta** bo'lgan anchor'ga biriktiriladi (slayd: IoU 0.75 / 0.80 / 0.45 → 2-anchor).
- Model offset va masshtabni bashorat qiladi:
  - $b_x = \sigma(t_x) + c_x$, $b_y = \sigma(t_y) + c_y$ (cx, cy — grid katagining yuqori chap burchagi)
  - $b_w = p_w e^{t_w}$, $b_h = p_h e^{t_h}$ (pw, ph — anchor o'lchamlari)
- Keyin: past confidence'li qutilar filtrlanadi, NMS qo'llanadi.
- Foyda: ko'p masshtabli aniqlash, turli aspect ratio, prediksiyani soddalashtirish, bitta katakda bir nechta obyekt.
- Ishlatilishi: SSD ("default boxes"), Faster R-CNN (RPN ichida), YOLOv2 va keyingilari.
- **YOLO chiqish o'lchami:** $\text{grid} \times \text{grid} \times \text{anchorlar} \times (5 + \text{sinflar})$. Misol: 3×3 grid, 2 anchor, 3 sinf → **3×3×2×8**.
- Anchor'siz: obyekt markazi tushgan katakka biriktiriladi; anchor bilan: markaz tushgan katak **va** eng katta IoU'li anchor.

### R-CNN offsetlari
- Bashorat: $b_x = d_x w_p + x_p$, $b_y = d_y h_p + y_p$, $b_w = w_p e^{d_w}$, $b_h = h_p e^{d_h}$
- O'qitish targeti: $d_x = \frac{b_x - x_p}{w_p}$, $d_y = \frac{b_y - y_p}{h_p}$, $d_w = \log(b_w / w_p)$, $d_h = \log(b_h / h_p)$

> Slaydda bh va bw formulalarida w va h almashib qolgan; yuqoridagi variant to'g'ri.

### Segmentatsiya
- **Semantic** — har pikselga sinf (barcha mashinalar bitta yorliq).
- **Instance** — bir sinfdagi alohida obyektlarni ajratadi (Mashina A, B, C).
- **Panoptic** — ikkalasining kombinatsiyasi (fon "stuff" + alohida obyektlar).
- Usullar: thresholding, edge-based, region-based (region growing), DL (FCN, **U-Net**).
- Freymvorklar: TensorFlow Detection API, Detectron2 (PyTorch). Odatiy yondashuv: pretrained modelni o'z ma'lumotingizda fine-tune qilish.

### YOLO amaliyot (notebook)
```python
from ultralytics import YOLO
model = YOLO("yolov8s.pt")
results = model("my_image.jpg")
for box in results[0].boxes: print(box.cls, box.conf, box.xyxy)
# O'qitish: yolo task=detect mode=train model=yolov8n.pt data=data.yaml epochs=5 imgsz=416
```
`data.yaml`: train/val yo'llari, `nc` (sinflar soni), `names`. Papka: `images/{train,val}` va `labels/{train,val}` (har rasmga bitta .txt).

---

## 13. Ketma-ket modellar: RNN, LSTM, GRU (11.1)

### Nima uchun RNN kerak
Oddiy ("vanilla") neyron tarmoq kirishni bir martada, belgilangan o'lchamda oladi va oldingi kirishlarni eslab qolmaydi. Matn, nutq, vaqt qatorlari esa **ketma-ketlik**: har bir element oldingilariga bog'liq va uzunligi har xil. RNN'ning asosiy g'oyasi — **ichki holat (hidden state)**: ketma-ketlik bo'ylab yurgan sari yangilanib boradigan xotira.

### Ketma-ketlik vazifalari turlari
| Tur | Kirish → chiqish | Misol |
|---|---|---|
| One-to-one | bitta → bitta | oddiy tasnif (rasm → sinf) |
| One-to-many | bitta → ketma-ketlik | rasmga izoh yozish (image captioning), musiqa generatsiyasi |
| Many-to-one | ketma-ketlik → bitta | sentiment tahlili, video tasnifi |
| Many-to-many | ketma-ketlik → ketma-ketlik | tarjima (uzunliklar har xil), har bir so'zga teg qo'yish (NER, POS) |

### Formulalar (vanilla RNN)
```math
\begin{aligned}
h_t &= f_W(h_{t-1}, x_t) && \text{yangi holat = f(eski holat, joriy kirish)} \\
h_t &= \tanh(W_{hh} h_{t-1} + W_{xh} x_t + b_h) \\
y_t &= W_{hy} h_t + b_y
\end{aligned}
```
- **Bir xil funksiya va bir xil W har bir vaqt qadamida qayta ishlatiladi** (weight sharing). Shuning uchun model hajmi ketma-ketlik uzunligiga bog'liq emas.
- Slaydda $\tanh(W_h h_{t-1}, W_x x_t)$ deb vergul bilan yozilgan — ma'nosi yig'indi: $\tanh(W_h h_{t-1} + W_x x_t)$.
- h₀ odatda nol vektor.

**Hisoblash grafi (unrolled):** RNN vaqt bo'yicha "yoyiladi": h₀ → h₁ → h₂ → … → h_T, har bir qadamda bitta W.
- Many-to-many: har qadamda yᵢ va loss Lᵢ; umumiy $L = \sum_i L_i$.
- Many-to-one: faqat oxirgi h_T dan bitta y.
- One-to-many: bitta x faqat birinchi qadamga beriladi; keyingi qadamlarga kirish sifatida **0** yoki **oldingi chiqish y_{t−1}** beriladi (generatsiyada aynan shunday).

**O'qitish — Backpropagation Through Time (BPTT):** yoyilgan graf bo'yicha oddiy backprop; W barcha qadamlarda umumiy bo'lgani uchun uning gradienti har bir qadamdagi gradientlar yig'indisi.

### Yo'qolib boruvchi va portlovchi gradient
Soddalashtirish: faqat W_h ni qaraymiz. Birinchi kirish x₁ oxirgi qadamga yetguncha **W_h ga qadamlar soni marta ko'paytiriladi**: $x_1 \cdot W_h^{\text{qadamlar}}$.
- **Portlash (exploding):** W_h = 2, 3 qadam → x₁·2³ = 8x₁; **50 qadam → 2⁵⁰ ≈ 1.1·10¹⁵**. Gradient juda katta → gradient descent juda katta qadam tashlaydi, minimum atrofida "sakraydi".
- **Yo'qolish (vanishing):** W_h < 1 qilib cheklasak, masalan 0.5 → **0.5⁵⁰ ≈ 8.9·10⁻¹⁶**. Gradient ≈ 0 → qadamlar juda kichik, uzoqdagi so'zlardan o'rganib bo'lmaydi.
- Amaliy yechimlar: gradient clipping (portlashga qarshi), LSTM/GRU (yo'qolishga qarshi), to'g'ri initsializatsiya.

### RNN afzalliklari va kamchiliklari
- **Afzalliklari:** istalgan uzunlikdagi kirish; t-qadam nazariy jihatdan ancha oldingi ma'lumotdan foydalana oladi; uzun kirishda model kattalashmaydi; har qadamda bir xil og'irliklar.
- **Kamchiliklari:** hisoblash ketma-ket, shuning uchun sekin (parallel qilib bo'lmaydi); amalda uzoqdagi ma'lumotga yetish qiyin (vanishing gradient).

### LSTM (Long Short-Term Memory)
Vanishing gradient muammosini yumshatish uchun yaratilgan RNN turi; minglab qadam davom etadigan "qisqa muddatli xotira". Tarkibi: **hujayra holati (cell state) C_t** va uchta **darvoza (gate)** — qiymati 0..1 bo'lgan sigmoid "kranlar".

```math
\begin{aligned}
f_t &= \sigma(W_f [h_{t-1}, x_t] + b_f) && \text{forget gate: eski xotiradan nimani o'chirish} \\
i_t &= \sigma(W_i [h_{t-1}, x_t] + b_i) && \text{input gate: yangi ma'lumotdan nimani yozish} \\
\tilde{C}_t &= \tanh(W_C [h_{t-1}, x_t] + b_C) && \text{yangi nomzod qiymat} \\
C_t &= f_t \odot C_{t-1} + i_t \odot \tilde{C}_t && \text{xotirani yangilash} \\
o_t &= \sigma(W_o [h_{t-1}, x_t] + b_o) && \text{output gate: xotiradan nimani chiqarish} \\
h_t &= o_t \odot \tanh(C_t)
\end{aligned}
```
- Forget gate: 1 ≈ saqlash, 0 ≈ o'chirish. Input gate xuddi shu tizim bilan nima yozilishini tanlaydi. Output gate joriy holatdan qaysi qismi chiqishga berilishini boshqaradi.
- **Nega yordam beradi:** C_t asosan **qo'shish** orqali yangilanadi (ko'paytirish zanjiri emas), f_t ≈ 1 bo'lsa gradient ko'p qadam orqali deyarli o'zgarmay o'tadi.
- G'oya: tarmoq **qachon eslab qolish va qachon unutishni** o'zi o'rganadi (masalan, NLP'da grammatik bog'lanishlar: ega va kesimning sonda moslashuvi).

### GRU (Gated Recurrent Unit, 2014)
LSTM'ning soddalashtirilgan varianti: alohida cell state va output gate yo'q, ikkita darvoza bor → **parametrlari LSTM'dan kam**, sifati ko'p vazifalarda (musiqa, nutq, NLP) LSTM'ga yaqin.
```math
\begin{aligned}
z_t &= \sigma(W_z [h_{t-1}, x_t]) && \text{update gate} \\
r_t &= \sigma(W_r [h_{t-1}, x_t]) && \text{reset gate} \\
\tilde{h}_t &= \tanh(W [r_t \odot h_{t-1}, x_t]) \\
h_t &= (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t
\end{aligned}
```
(Ba'zi manbalarda, masalan PyTorch'da, z va 1 − z o'rni almashgan — mohiyati bir xil.)

**Parametrlar soni** (kirish o'lchami x, yashirin h, har blokka bitta bias): RNN $h(h + x) + h$; GRU — 3 baravar; LSTM — 4 baravar. Misol, x = 10, h = 20: RNN **620**, GRU **1860**, LSTM **2480**.

| | RNN | LSTM | GRU |
|---|---|---|---|
| Holat | h | h va C | h |
| Darvozalar | yo'q | forget, input, output | update, reset |
| Parametrlar (nisbiy) | 1× | 4× | 3× |
| Uzoq bog'lanishlar | yomon | yaxshi | yaxshi |

### PyTorch'da
```python
rnn  = nn.RNN(input_size=10, hidden_size=20, batch_first=True)
lstm = nn.LSTM(input_size=10, hidden_size=20, num_layers=2, batch_first=True)
gru  = nn.GRU(input_size=10, hidden_size=20, batch_first=True)
out, h_n = rnn(x)              # x: [batch, seq_len, 10] → out: [batch, seq_len, 20]
out, (h_n, c_n) = lstm(x)      # LSTM qo'shimcha c_n (cell state) qaytaradi
y = nn.Linear(20, n_classes)(out[:, -1, :])   # many-to-one: oxirgi qadamdan tasnif
```
Eslatma: PyTorch har bir darvozaga ikkita bias (`b_ih`, `b_hh`) qo'yadi, shuning uchun `sum(p.numel())` yuqoridagi formuladan biroz ko'p chiqadi.

---

## 14. Tabiiy tilni qayta ishlash (NLP)

Manba: `12. NLP Intro.pdf`, `12.2. Tokenization_LLMs.pdf` ma'ruzalari va `NLP codes/` papkasidagi uchta notebook — `Text_Preprocessing.ipynb`, `Sentiment_Analysis_of_Tweets.ipynb`, `Tokenization_Hands_On.ipynb`. Birinchi ikkitasi NLTK'ning `twitter_samples` datasetida (5000 ijobiy + 5000 salbiy tvit) sentiment tasnifini qiladi, uchinchisi zamonaviy LLM tokenizatorlarini noldan yozadi.

Umumiy quvur (pipeline): **xom matn → tozalash → tokenlash → normallashtirish (stopword, stemming/lemmatizatsiya) → sonli vektor → ML model.** Model faqat sonlar bilan ishlaydi, shuning uchun NLP'ning katta qismi matnni yaxshi vektorga aylantirishdan iborat.

### 14.0 NLP ga kirish (12-ma'ruza)

**NLP** — kompyuterlarga inson tilini tushunish va unda muloqot qilishni o'rgatadigan, mashina o'rganishiga tayanadigan AI sohasi.

**Asosiy vazifalar:** nomlangan obyektlarni aniqlash (NER), so'z turkumini belgilash (POS tagging), nutqni tanish, matn generatsiyasi (NLG), sentiment tahlili, matn tasnifi, matnni qisqartirish (summarization), tarjima.

**Uch yondashuv (tarixiy tartibda):**
| Yondashuv | Qanday ishlaydi | Kamchilik |
|---|---|---|
| Qoidalarga asoslangan | oldindan yozilgan if-then qoidalar | faqat aniq so'rovlarga javob beradi, masshtablanmaydi |
| Statistik | ML bilan matn elementlarini ajratadi va har ma'noga ehtimollik beradi; so'zlarni **vektorga** aylantirish g'oyasi shu yerdan (regressiya, Markov modellari) | qo'lda feature kerak |
| Deep learning | neyron tarmoqlar katta xom ma'lumotdan o'rganadi; hozir asosiy yondashuv | ko'p ma'lumot va hisoblash talab qiladi |

**ML/DL asosidagi NLP jarayoni:** ma'lumot yig'ish → matnni ajratib olish va tozalash → preprocessing → feature engineering → model qurish → baholash → deploy → monitoring va yangilash.

**Tokenizatsiya turlari:** so'z, gap, subword, bo'shliq (whitespace) va belgi darajasida.

**Slayddagi misollar:**
- Stopword: "This is an example of a sentence that has stop words." → "example sentence stop words".
- Stemming: "running", "runner", "ran" → "run", "runner", "ran" (qoidaga asoslangan, ma'noni bilmaydi; "easily" → "easili").
- Lemmatizatsiya: "running", "better", "feet" → "run", "good", "foot" (lug'at va so'z turkumi hisobga olinadi).

**One-hot (so'z uchun):** lug'at ["cat", "dog", "fish", "bird"] → cat = [1, 0, 0, 0], dog = [0, 1, 0, 0] … Oddiy, lekin vektorlar juda siyrak va uzun.

**BoW misoli:** S1 = "Hi, I love NLP", S2 = "I am learning NLP now". Lug'at: [Hi, I, love, NLP, am, learning, now].
S1 → [1, 1, 1, 1, 0, 0, 0], S2 → [0, 1, 0, 1, 1, 1, 1]. So'z tartibi va kontekst yo'qoladi.

**TF-IDF misoli (o'sha ikki hujjat):** TF = so'z soni / hujjatdagi so'zlar soni (S1 da 4 ta, S2 da 5 ta); IDF = ln(N / df).

| So'z | TF (S1) | TF (S2) | df | IDF |
|---|---|---|---|---|
| Hi | 0.25 | 0 | 1 | ln 2 ≈ 0.69 |
| I | 0.25 | 0.2 | 2 | ln 1 = 0 |
| love | 0.25 | 0 | 1 | 0.69 |
| NLP | 0.25 | 0.2 | 2 | 0 |
| am, learning, now | 0 | 0.2 | 1 | 0.69 |

TF-IDF(S1) = [0.1725, 0, 0.1725, 0, 0, 0, 0]; TF-IDF(S2) = [0, 0, 0, 0, 0.138, 0.138, 0.138]. Ikkala hujjatda bor "I" va "NLP" nol vazn oladi.

**Taqsimlangan (distributed) tasvirlar — Word2Vec, GloVe, FastText:** so'z katta korpusdan o'rganilgan zich, belgilangan uzunlikdagi vektor; ma'nosi yaqin so'zlar vektorlari yaqin. Mashhur misol: **King − Man + Woman ≈ Queen** (300 o'lchamli Word2Vec vektorlari; "erkak" tushunchasi olib tashlanib, "ayol" qo'shiladi). Kamchiligi — **statik**: bitta so'z (polisemiya) har doim bitta vektor.

**Kontekstual tasvirlar — BERT, GPT, RoBERTa, T5:** attention yordamida har bir so'z uchun gapdagi kontekstga bog'liq vektor (§15). Eng yaxshi natija beradi, lekin hisoblash narxi yuqori.

### 14.1 Matnni tozalash va normallashtirish (`Text_Preprocessing.ipynb`)

| Qadam | Nima qiladi | Kod |
|---|---|---|
| RT ni olib tashlash | eski uslubdagi retweet belgisi | `re.sub(r'^RT[\s]+', '', t)` |
| Havolalar | `http...` dan qator oxirigacha | `re.sub(r'https?:\/\/.*[\r\n]*', '', t)` |
| Heshteg | faqat `#` belgisi o'chadi, so'z qoladi | `re.sub(r'#', '', t)` |
| Tokenlash | tvitga mos tokenizator | `TweetTokenizer(preserve_case=False, strip_handles=True, reduce_len=True)` |
| Stopword va tinish belgilari | `stopwords.words('english')` (notebookda 198 ta) va `string.punctuation` ichidagilarni tashlash | `if w not in stopwords_english and w not in string.punctuation` |
| Stemming | qoida bilan qo'shimchani kesadi | `PorterStemmer().stem(w)` |
| Lemmatizatsiya | lug'at bo'yicha asl shaklga keltiradi | `WordNetLemmatizer().lemmatize(w)` |

`TweetTokenizer` parametrlari: `preserve_case=False` — hammasini kichik harfga; `strip_handles=True` — `@username` larni o'chiradi; `reduce_len=True` — 3 tadan ko'p takrorlangan harfni 3 taga qisqartiradi (`soooooo` → `sooo`). Muhim: `:)` va `:(` kabi emotikonlar **bitta token bo'lib saqlanadi**.

**Stemming va lemmatizatsiya farqi:**

| | Stemming (Porter) | Lemmatizatsiya (WordNet) |
|---|---|---|
| Usul | qo'shimchalarni qoida bo'yicha kesish | lug'at + so'z turkumi bo'yicha asl shakl (lemma) |
| Natija har doim haqiqiy so'zmi? | yo'q: `happy` → `happi`, `studies` → `studi` | ha: `studies` → `study` |
| Tezlik | tez | sekinroq (lug'at kerak) |
| Kamchilik | ma'no yo'qolishi mumkin | turkum (POS) berilmasa hammasini ot deb hisoblaydi: `lemmatize("running")` → `running`, `lemmatize("running", pos="v")` → `run` |

Stopwordlarni olib tashlashda ehtiyot bo'ling: `not`, `no` ham stopword ro'yxatida bor, sentimentda esa ular ma'noni teskari qiladi (`not good`).

### 14.2 Matnni vektorga aylantirish (encoding)

| Usul | Vektor | Xususiyati |
|---|---|---|
| **One-hot (so'z darajasida)** | uzunligi \|V\|; tvitda bor so'zlar o'rnida 1 | notebookdagi `one_hot_encode` aslida *multi-hot*: so'z necha marta kelsa ham 1 yoziladi |
| **Bag of Words** (`CountVectorizer`) | uzunligi \|V\|; har so'zning **soni** | so'z tartibi yo'qoladi ("dog bites man" = "man bites dog") |
| **TF-IDF** (`TfidfVectorizer`) | soni × kamyoblik vazni | ko'p hujjatda uchraydigan so'zlar vazni kamayadi |
| **GloVe embedding** | 50 o'lchamli zich vektor; tvit = so'z vektorlarining **o'rtachasi** | ma'nosi yaqin so'zlar yaqin vektorga ega; `glove.6B.50d.txt` alohida yuklanadi |
| **BERT embedding** | 768 o'lchamli **kontekstual** vektor | bir xil so'z kontekstga qarab har xil vektor oladi (`bank` — daryo qirg'og'i / bank) |

**TF-IDF formulasi:**
- TF(t, d) = t so'zining d hujjatdagi soni (yoki ulushi)
- IDF(t) = log(N / df(t)), bu yerda N — hujjatlar soni, df(t) — t uchragan hujjatlar soni
- sklearn standart holatda silliqlangan variantni ishlatadi: IDF = ln((1 + N)/(1 + df)) + 1, keyin har bir vektor L2 bo'yicha normallanadi.

*Misol:* N = 4 hujjat. "good" 1 hujjatda, "the" 4 hujjatda. Klassik IDF: log(4/1) = 1.386 (ln), log(4/4) = 0. Demak "the" hech qanday vazn olmaydi — hamma joyda bor so'z hujjatlarni ajratishga yordam bermaydi.

**BERT bilan embedding olish (notebookdan):**
```python
from transformers import BertTokenizer, BertModel
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
model = BertModel.from_pretrained("bert-base-uncased")
inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
with torch.no_grad():
    out = model(**inputs)
vec = out.last_hidden_state.mean(dim=1)   # tokenlar bo'yicha o'rtacha → 768 o'lcham
```

### 14.3 Sentiment tasnifi natijalari (`Sentiment_Analysis_of_Tweets.ipynb`)

Hamma joyda `train_test_split(test_size=0.2, random_state=42)`, ya'ni 8000 train / 2000 test.

| Encoding | Model | Test accuracy |
|---|---|---|
| One-hot (`nltk.word_tokenize`) | Logistic Regression | 0.997 |
| One-hot (tozalash + lemmatizatsiyadan keyin, `Text_Preprocessing`) | Logistic Regression | 0.9945 |
| Bag of Words | Logistic Regression | 0.7535 |
| TF-IDF | Logistic Regression | 0.7565 |
| TF-IDF | Multinomial Naive Bayes | 0.7570 |
| TF-IDF | SVM | 0.7525 |
| TF-IDF | Decision Tree | 0.7060 |
| TF-IDF | Random Forest | 0.7375 |
| TF-IDF | KNN | 0.5165 |
| GloVe (o'rtacha vektor) | Logistic Regression | 0.9075 |

**Nega one-hot 99.7%, BoW/TF-IDF esa ~75%?** Bu yerda gap encodingning "aqlli"ligida emas. `twitter_samples` dataseti emotikonlar bo'yicha belgilangan: ijobiy tvitlarda `:)`, salbiylarda `:(` bor. `TweetTokenizer` ularni butun token sifatida saqlaydi, `nltk.word_tokenize` esa `:` va `)` ga bo'lsa ham qavsni token qilib qoldiradi, shuning uchun model deyarli faqat qavsga qarab javob beradi. `CountVectorizer`/`TfidfVectorizer` ning standart `token_pattern` i (`\b\w\w+\b`) esa tinish belgilarini va 1 harfli tokenlarni tashlab yuboradi (notebookda yana `stop_words='english'` ham berilgan) — emotikon yo'qoladi va vazifa haqiqatan qiyinlashadi. Imtihonda "qaysi encoding yaxshiroq" degan savolga shu jadvalni ko'r-ko'rona keltirmang: natijani **tokenizator nima saqlab qolgani** belgilayapti.

Qo'shimcha kuzatishlar:
- KNN (0.5165 ≈ tasodifiy) — yuqori o'lchamli siyrak (sparse) vektorlarda masofa ma'nosini yo'qotadi (o'lchovlilik la'nati).
- Decision Tree < Random Forest — ansambl variance'ni kamaytiradi (§6).
- Notebookda vectorizer butun ma'lumotga `fit` qilinib, keyin bo'linadi. To'g'ri usul — `fit` faqat train'da, test'ga faqat `transform` (§8 dagi data leakage qoidasi bu yerda ham amal qiladi).

### 14.4 Zamonaviy tokenizatsiya (`Tokenization_Hands_On.ipynb`)

**Nega subword?** So'z darajasidagi lug'at juda katta bo'ladi va yangi so'z `[UNK]` ga aylanadi. Belgi darajasida esa ketma-ketlik juda uzun. Subword tokenlar o'rtada: tez-tez uchraydigan so'zlar bitta token, kamyob so'zlar bo'laklarga bo'linadi.

**Tokenizator LLM ichida qayerda turadi (12.2-ma'ruza):** xom matn → tokenizator → token ID'lar → embedding (V × d matritsa) → Transformer → keyingi token uchun V bo'yicha softmax. Uchta muhim narsa:
- **Lug'at hajmi V** embedding va chiqish qatlamlari o'lchamini belgilaydi (har biri V × d parametr).
- **Ketma-ketlik uzunligi n:** attention narxi n² ga proporsional, shuning uchun matnga kamroq token = arzonroq va uzunroq kontekst.
- **Qamrov:** har qanday kirish ma'lum tokenlarga aylanishi kerak, aks holda `[UNK]` va axborot yo'qoladi.

| | Belgi darajasi | So'z darajasi | Subword |
|---|---|---|---|
| Lug'at | juda kichik (yuzlab) | ulkan (millionlab) | 32K–256K |
| Noma'lum so'z | yo'q | `[UNK]` | yo'q (bayt/belgi asosida) |
| Ketma-ketlik | juda uzun | qisqa | o'rtacha |
| Kamchilik | birliklar ma'no tashimaydi | run / runs / running bog'lanmaydi | — |

**BPE tarixi:** Gage (1994) — ma'lumotni siqish algoritmi; Sennrich va boshq. (2016) — neyron tarjima uchun subwordlar; GPT-2 (2019) — byte-level BPE, lug'at **50 257** (256 bayt + 50 000 merge + `<|endoftext|>`); bugun tiktoken (cl100k / o200k, GPT-4 oilasi), Llama 3 (128K).

Notebookdagi o'quv matni (16 so'z): `pugs`×6, `hugs`×4, `nut`×3, `news`×2, `pug`×1. Belgilar soni: u 14, s 12, g 11, p 7, n 5, h 4, t 3, e 2, w 2.

#### Byte-level BPE (GPT-2)
- Boshlang'ich lug'at — **256 bayt**, shuning uchun hech qachon `[UNK]` bo'lmaydi.
- Pre-tokenizatsiya regex bilan; so'z **oldidagi bo'shliqni o'zi bilan olib yuradi**, bo'shliq `Ġ` bilan ko'rsatiladi. Matn boshidagi `hugs` (bo'shliqsiz) va `Ġhugs` — ikki xil so'z turi.
- Har iteratsiyada **eng ko'p uchraydigan qo'shni juftlik** birlashtiriladi; o'rganilgan merge'lar ro'yxati — tokenizatorning o'zi. Yangi matnni kodlashda merge'lar **o'rganilgan tartibda** qo'llanadi.
- ASCII bo'lmagan belgi bir necha baytga bo'linadi: `é` → `Ã ©` (C3 A9).

| Iteratsiya | Merge | Soni |
|---|---|---|
| 1 | u + g → ug | 11 |
| 2 | ug + s → ugs | 10 |
| 3 | Ġ + p → Ġp | 7 (p + ugs = 6 dan ko'p) |
| 4 | Ġp + ugs → Ġpugs | 6 |

Natija: `'hugs pugs nut'` → `['h', 'ugs', 'Ġpugs', 'Ġ', 'n', 'u', 't']`, `' hugged'` → `['Ġ', 'h', 'ug', 'g', 'e', 'd']`.

#### WordPiece (BERT)
- So'z ichidagi (birinchi bo'lmagan) bo'laklar `##` bilan belgilanadi: `hugs` → `h ##u ##g ##s`.
- Juftlik chastota bo'yicha emas, **ball** bo'yicha tanlanadi: **score(a, b) = count(ab) / (count(a) · count(b))**. Ball qismlari alohida kam uchraydigan juftlikda yuqori bo'ladi.
- Birlashtirganda ikkinchi qismning `##` i tushib qoladi: `n + ##ew → new`.

| Iteratsiya | Merge | Ball |
|---|---|---|
| 1 | ##e + ##w → ##ew | 2/(2·2) = 0.5 |
| 2 | n + ##ew → new | 2/(5·2) = 0.2 |
| 3 | new + ##s → news | 2/(2·12) = 0.0833 |
| 4 | ##g + ##s → ##gs | 10/(11·10) = 0.0909 |

BPE shu yerda har safar `##u + ##g` (11 ta) ni tanlagan bo'lardi. 4-iteratsiyada `count(##s)` 12 dan 10 ga tushgan, chunki 2 tasi `news` ichiga kirib ketgan.

**Inference — greedy longest-match-first:** BERT merge'larni emas, faqat lug'atni saqlaydi. So'z boshidan lug'atdagi **eng uzun** prefiks olinadi, keyin qolgan qism `##` bilan davom etadi. Hech narsa mos kelmasa **butun so'z** `[UNK]` bo'ladi.
- `hugs` → `['h', '##u', '##gs']` (`hugs`, `hug`, `hu` lug'atda yo'q)
- `newt` → `['new', '##t']`, `nuts` → `['n', '##u', '##t', '##s']`
- `bug` → `['[UNK]']` (`b` lug'atda yo'q)

#### Unigram Language Model (Kudo, 2018)
- Teskari yo'nalish: **katta** lug'atdan boshlab keraksiz tokenlarni **olib tashlaydi**.
- Har bir token ehtimoli p(t) = chastota / umumiy chastota; segmentatsiya ehtimoli $P(x) = \prod_i p(x_i)$. Eng yaxshi segmentatsiya **Viterbi** bilan topiladi (eng kichik Σ −log p).
- Korpus yo'qotishi:

```math
L = \sum_{\text{so'z}} \text{chastota}(\text{so'z}) \cdot \left(-\log P(\text{eng yaxshi segmentatsiya})\right)
```
- Har token uchun ball = uni olib tashlaganda L qancha oshadi. Eng kichik balli tokenlar o'chiriladi; **yakka belgilar hech qachon o'chirilmaydi**, shuning uchun har qanday so'zni bo'lish mumkin.

Notebookdagi jarayon (boshlang'ich lug'at 16 token: 9 belgi + kamida 4 marta uchragan, butun so'z bo'lmagan substringlar):

| Iteratsiya | L | O'chirildi | Sabab |
|---|---|---|---|
| 1 | 109.364 | hu, pu | hech bir eng yaxshi segmentatsiyada ishlatilmagan → ball 0 |
| 2 | 105.435 | gs, ugs | hali ham ishlatilmaydi |
| 3 | 97.050 | ug | `hug` (7.986) va `pug` (12.897) kerak, `ug` emas |
| yakun | 91.504 | — | lug'at 11 token |

Misol: `hugs` uchun nomzodlar: `hug|s` 3.332 + 2.234 = **5.566** (eng yaxshi), `h|ugs` 5.748, `hu|gs` 5.748.

**Subword regularization:** o'qitish vaqtida Viterbi o'rniga segmentatsiya **P(x)^α** ga proporsional ehtimol bilan *tanlab olinadi* (sampling). Model bir so'zning bir necha bo'linishini ko'radi va xatolarga chidamliroq bo'ladi. α kichik — taqsimot tekisroq, α katta — eng yaxshisiga yaqinroq.

`hugs` uchun sampling taqsimoti (1-iteratsiya modeli, α = 1): P(hug|s) = (4/112)·(12/112) = 0.00383; barcha 7 ta segmentatsiya yig'indisi 0.01140 → ulushi **33.6%**.

| Segmentatsiya | P(x) | Ulush |
|---|---|---|
| hug\|s | 0.00383 | 33.6% |
| h\|ugs | 0.00319 | 28.0% |
| hu\|gs | 0.00319 | 28.0% |
| h\|u\|gs | 0.00040 | 3.5% |
| h\|ug\|s, hu\|g\|s | 0.00038 | 3.3% har biri |
| h\|u\|g\|s | 0.00005 | 0.4% |

α → 0 — deyarli tekis taqsimot (ko'proq shovqin); α → ∞ — har doim hug|s (= Viterbi). Inference'da esa doim Viterbi: bitta qat'iy natija.

#### SentencePiece
- Yangi algoritm emas, **toolkit**: BPE yoki Unigram'ni **xom matnda** (oldindan so'zlarga bo'lmasdan) ishlatadi. Shuning uchun bo'shliqsiz tillarga (xitoy, yapon) ham mos.
- Qadamlar: Unicode **NFKC normallashtirish** → har bo'shliq ko'rinadigan **`▁`** (U+2581) belgisiga aylanadi → matn boshiga ham `▁` qo'shiladi (*dummy prefix*).
- Dekodlash **yo'qotishsiz**: tokenlarni yopishtirib, `▁` ni bo'shliqqa almashtirish kifoya. `'hugs pugs nut'` → `['▁', 'h', 'ugs', '▁pugs', '▁', 'n', 'u', 't']` → `'hugs pugs nut'`.
- **Byte fallback:** o'qitishda ko'rilmagan belgi odatda `<unk>`, byte fallback yoqilganda esa UTF-8 baytlariga bo'linadi: `pugʻ` → `['▁p', 'ug', '<0xCA>', '<0xBB>']` (o'zbekcha ʻ = U+02BB).
- Notebookda SentencePiece-BPE merge'lari byte-level BPE bilan bir xil chiqadi: ug, ugs, ▁p, ▁pugs.
- `▁` sxemasida `hugs` har doim bitta tur (`▁hugs` ×4); `Ġ` sxemasida esa `hugs` ×1 va `Ġhugs` ×3 — ikki xil tur.
- `model_type`: **unigram** (standart), bpe, char yoki word.
- **O'zbek tili uchun maslahat:** oʻ harfidagi belgi ʻ (U+02BB), ‘ (U+2018) yoki ' (U+0027) bilan yozilishi mumkin; NFKC ularni birlashtirmaydi → maxsus normallashtirish qoidasi qo'shish kerak.
```python
import sentencepiece as spm
spm.SentencePieceTrainer.train(input='uz_corpus.txt', model_prefix='uz_sp',
    vocab_size=32000, model_type='unigram', character_coverage=0.9995, byte_fallback=True)
```

#### To'rt usulni solishtirish

| | Byte-level BPE | WordPiece | Unigram LM | SentencePiece |
|---|---|---|---|---|
| Yo'nalish | o'sadi (+1 merge) | o'sadi (+1 merge) | qisqaradi (pruning) | BPE yoki Unigram |
| Tanlash mezoni | eng ko'p juftlik | count(ab)/(count(a)count(b)) | L ning eng kam oshishi | tanlangan algoritmniki |
| Bo'shliq belgisi | `Ġ` so'z boshida | `##` so'z ichida | — | `▁` so'z boshida |
| Noma'lum belgi | yo'q (256 bayt) | `[UNK]` | yakka belgilar bilan | `<unk>` yoki byte fallback |
| Kodlash | merge'larni tartib bilan | greedy longest-match | Viterbi | algoritmga qarab |
| Modellar | GPT-2/3/4, RoBERTa, Llama 3 | BERT, DistilBERT, ELECTRA | T5, ALBERT, XLNet | Llama 2, Mistral 7B, T5, Gemma |
| `hugs` | `h ugs` | `h ##u ##gs` | `hug s` | `▁ h ugs` |

**Tez-tez uchraydigan xatolar:**
1. BPE va WordPiece mezonini adashtirish: BPE — xom chastota, WordPiece — normallangan ball.
2. WordPiece inference'da ham merge'lar qo'llanadi deb o'ylash: yo'q, faqat lug'at va eng uzun prefiks.
3. Unigram lug'at *o'stiradi* deyish: aksincha, kichraytiradi.
4. Byte-level BPE'da `[UNK]` bo'ladi deyish: 256 bayt hamma narsani qoplaydi.
5. SentencePiece'ni alohida algoritm deb hisoblash.

**Amaliy saboqlar (ma'ruzadan):**
1. Byte-level BPE va SentencePiece-BPE bir xil merge'larni o'rganadi; farq — `Ġ` va `▁`, bayt va belgi.
2. BPE eng ko'p juftlikni quvadi; WordPiece va Unigram ma'lumotni qaysi birliklar yaxshiroq tushuntirishini so'raydi.
3. Lug'at hajmi — murosaga keltirish: katta V → qisqaroq ketma-ketlik, lekin kattaroq embedding/chiqish qatlamlari. Trend: 32K (Llama 2) → 128K (Llama 3) → 256K (Gemma).
4. Tokenizatorlar tilga neytral emas: o'zbek kabi kam vakillik qilingan tillarga bir xil mazmun uchun ko'proq token kerak → qimmatroq va samarali kontekst qisqaroq (§16 dagi misol: 14 so'z → 33 token).

---

## 15. Transformerlar va LLM (13)

### Nima uchun Transformer
- **RNN/LSTM:** ketma-ket ishlaydi (sekin, parallel emas), uzoq xotira zaif (§13).
- **CNN:** lokal naqshlarda yaxshi, uzoq masofadagi bog'lanishlarda zaif.
- **Attention:** istalgan ikki token o'rtasida bevosita bog'lanish → Transformer **parallel** hisoblaydi va **global kontekst**ni ko'radi. Manba: Vaswani va boshq., "Attention Is All You Need" (2017).

### Attention
"Muhim so'zlarga ko'proq e'tibor ber." Har bir token uchun uchta vektor:
- **Query (Q)** — "men nimani qidiryapman?"
- **Key (K)** — "menda nima bor?"
- **Value (V)** — "tanlansam nimani uzataman?"

```math
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
```

- Q·Kᵀ — har juft token qanchalik mos kelishi (o'xshashlik balli).
- **√d_k ga bo'lish:** katta o'lchamli vektorlarning skalyar ko'paytmasi katta bo'ladi, softmax deyarli one-hot bo'lib qoladi va gradientlar yo'qoladi. GPT-2 da d_k = 64, √64 = 8.
- softmax — har qator yig'indisi 1 bo'lgan vaznlar; natija — V vektorlarining vaznli o'rtachasi.
- **Self-attention** — Q, K, V bir xil ketma-ketlikdan olinadi: har bir pozitsiya o'sha ketma-ketlikdagi boshqa barcha pozitsiyalarning ahamiyatini baholaydi.

**Ishlangan misol** (2 token, d_k = 2): Q = [[1, 0], [0, 1]], K = [[1, 0], [1, 1]], V = [[1, 2], [3, 4]].
- 1-token: Q₁·Kᵀ = [1, 1] → /√2 = [0.707, 0.707] → softmax [0.5, 0.5] → chiqish 0.5·[1, 2] + 0.5·[3, 4] = **[2, 3]**.
- 2-token: Q₂·Kᵀ = [0, 1] → [0, 0.707] → softmax [0.33, 0.67] → chiqish ≈ **[2.34, 3.34]**.
- Causal mask bilan 1-token faqat o'zini ko'radi → chiqish = V₁ = [1, 2].

### Multi-head attention
Bir nechta attention "boshi" parallel ishlaydi, har biri o'z Q/K/V proyeksiyalari bilan, natijalar birlashtirilib (concat) chiziqli qatlamdan o'tadi. Har bosh boshqa munosabatni o'rganadi: masalan, 1-bosh ega–kesim, 2-bosh koreferensiya (olmosh kimga ishora qiladi), 3-bosh pozitsion yaqinlik.

### Transformer arxitekturasi
| Encoder bloki | Decoder bloki |
|---|---|
| Self-attention | **Masked** self-attention |
| Feed-forward | Encoder–decoder (cross) attention |
| Add & Norm (residual + LayerNorm) har qatlamdan keyin | Feed-forward, Add & Norm |

- **Positional encoding:** attention tokenlarni to'plam sifatida ko'radi, tartibni bilmaydi. Shuning uchun embeddingga pozitsiya vektori qo'shiladi — sinusoidal yoki o'rganiladigan. Slayd misoli: "NLP" embeddingi [0.5, 0.3, −0.8] + pozitsiya [0.1, −0.2, 0.05] = **[0.6, 0.1, −0.75]**.

  ```math
  PE_{(pos,\,2i)} = \sin\left(\frac{pos}{10000^{2i/d}}\right) \qquad PE_{(pos,\,2i+1)} = \cos\left(\frac{pos}{10000^{2i/d}}\right)
  ```
- **Add & Norm:** qatlam kirishi uning chiqishiga qo'shiladi (residual) va normallanadi — o'qitishni barqarorlashtiradi va tezlashtiradi.
- **Feed-forward:** har bir token embeddingiga alohida qo'llanadigan to'liq bog'langan tarmoq; nochiziqlilik qo'shadi.
- **Masked attention:** token kelajakdagi tokenlarni ko'ra olmaydi — autoregressiv generatsiya (GPT, matn va kod generatsiyasi) uchun.

### Model turlari
| Tur | Modellar | Nimaga yaxshi |
|---|---|---|
| Encoder-only | BERT, RoBERTa | tasnif, sentiment, NER, embedding olish |
| Decoder-only | GPT-3, GPT-4, LLaMA, Falcon | matn generatsiyasi, chatbotlar, dialog |
| Encoder–decoder | T5, BART | tarjima, qisqartirish, qayta ifodalash |

**Scaling laws:** LLM sifati ko'proq parametr, ko'proq ma'lumot, ko'proq hisoblash va yaxshiroq o'qitish retseptlari bilan oshadi.

**Tokenizatsiya:** BPE, WordPiece, SentencePiece, GPT uchun tiktoken; token ≠ so'z ("Smartphone" → "Smart" + "phone"). Batafsil — §14.4.

---

## 16. GPT-2 ni noldan o'qitish (13.2)

Manba: S. Raschka, *Build a Large Language Model (From Scratch)* asosidagi kurs notebooki. Ma'lumot — Kaggle'dagi BBC yangiliklari CSV fayli. **Asosiy g'oya:** til modeli faqat **keyingi tokenni bashorat qilishga** o'qitiladi; inson belgilari kerak emas — matnning o'zi javoblarni beradi (**self-supervised learning**).

### 1-qism: ma'lumotni tayyorlash
1. **Yuklash:** `text = " ".join(df["Text"])` — barcha maqolalar bitta uzun satrga (5 064 908 belgi). `Label` ustuni kerak emas: har tokenning "yorlig'i" — keyingi token. Bitta oqim uni teng oynalarga bo'lishga imkon beradi, padding'ga joy ketmaydi.
2. **Yengil tozalash:** faqat `\n` olib tashlanadi (5 041 383 belgi). Klassik NLP'dan farqli ravishda tinish belgilari, bosh harflar, raqamlar va stopwordlar **qoldiriladi** — model haqiqiy matn yozishni o'rganishi kerak. (`\n` ni bo'shliq bilan almashtirish xavfsizroq: aks holda sarlavha va matn qo'shilib ketadi.)
3. **Tokenizatsiya:** `tiktoken.get_encoding("gpt2")` — byte-level BPE, lug'at **50 257** ta. "gordon" lug'atda yo'q → " g" + "ordon". Bo'shliq tokenning bir qismi (" to"), shuning uchun dekodlash aniq matnni qaytaradi. `<|endoftext|>` = ID **50256** (oxirgi), hujjatlar chegarasi; `allowed_special` berilmasa tiktoken uni kodlamaydi.
   - **O'zbek tili saboqi:** "Yasha vatan xur vatan …" — **14 so'z → 33 token** ("Dunyoga" yolg'iz o'zi 3 token). Merge'lar ingliz matnida o'rganilgan; ko'proq token = qisqaroq samarali kontekst, sekinroq o'qitish. O'zbek LLM'lariga o'zbek matnida o'qitilgan tokenizator kerak.
4. **Vazifa:** 9 so'zli gap bir yo'la 8 ta o'quv misolini beradi (kontekst → keyingi so'z).
5. **Sliding window:** `input = ids[i : i + max_length]`, `target = ids[i + 1 : i + max_length + 1]` — target inputdan **bitta tokenga siljigan**. `stride` — oyna qancha siljiydi (`stride = max_length` → ustma-ust tushmaydi; kichikroq → ustma-ust namunalar, taxminan `len/stride` ta). `GPTDatasetV1` + `DataLoader(batch_size, shuffle, drop_last=True)`.
6. **Train/val:** matn **oynalarga bo'linishdan oldin** 90/10 ga bo'linadi — hech bir oyna ikkala to'plamga tegishli bo'lmaydi (validatsiya halol). `context_length = stride = 1024`, `batch_size = 2` → batch `[2, 1024]` = 2048 ta bashorat.

### 2-qism: GPT-2 small (124M) arxitekturasi
| Parametr | Qiymat | Ma'nosi |
|---|---|---|
| vocab_size | 50 257 | token embedding qatorlari va chiqish logitlari soni |
| context_length | 1 024 | bir vaqtda ko'radigan maksimal tokenlar; pozitsiya jadvali o'lchami |
| emb_dim | 768 | har token vektori o'lchami |
| n_heads | 12 | har bosh 768 / 12 = 64 o'lchamda ishlaydi |
| n_layers | 12 | transformer bloklari soni |
| drop_rate | 0.1 | o'qitishda aktivatsiyalarning 10% i nollanadi |
| qkv_bias | False | Q, K, V proyeksiyalarida bias yo'q |

**Ma'lumot oqimi:** token ID `[B, T]` → token embedding (50 257 × 768) **+** pozitsion embedding (1 024 × 768, **o'rganiladi**, sinusoidal emas) → dropout → **12 × transformer bloki** → yakuniy LayerNorm → chiziqli chiqish (768 → 50 257) → logitlar `[B, T, 50257]`. Har pozitsiyada eng katta logit — keyingi token taxmini. Pozitsiya jadvali 1 024 qatorli, shuning uchun GPT-2 bir vaqtda 1 024 tokendan ko'p o'qiy olmaydi.

**Transformer bloki (pre-LayerNorm):** `x → LayerNorm → masked multi-head attention → dropout → + shortcut → LayerNorm → feed-forward (GELU) → dropout → + shortcut`. Attention tokenlar o'rtasida ma'lumot almashadi, feed-forward har tokenni alohida qayta ishlaydi. Shortcut (residual) gradientni 12 blok orqali to'g'ridan-to'g'ri o'tkazadi (vanishing gradientga qarshi). Kirish va chiqish shakli bir xil `[B, T, 768]`.

- **LayerNorm:** $\text{LN}(x) = \gamma \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta$, μ va σ² — **bitta tokenning 768 xususiyati bo'yicha** (BatchNorm'dan farqi: batch bo'yicha emas). γ, β o'rganiladi (normallashtirishni "bekor qilish" mumkin), ε = 10⁻⁵ nolga bo'lishdan saqlaydi.
- **GELU:** $0.5x\left(1 + \tanh\left(\sqrt{2/\pi}\left(x + 0.044715x^3\right)\right)\right)$ — silliq, kichik manfiy x da biroz manfiy, shuning uchun neyronlar butunlay "o'lmaydi" (ReLU'dan farqi).
- **Feed-forward:** 768 → **3 072** (×4) → GELU → 768; har blokda ≈ 4.7 M parametr.
- **Multi-head attention:** `Q, K, V = x·W_q, x·W_k, x·W_v` → 12 boshga bo'lish `[B, 12, T, 64]` → `scores = Q·Kᵀ / √64` `[B, 12, T, T]` → mask → softmax → dropout → `weights·V` → boshlarni birlashtirish → `out_proj`.
- **Causal mask:** `mask = torch.triu(torch.ones(T, T), diagonal=1)`; diagonaldan yuqoridagi (kelajak) ballar `−∞` bilan to'ldiriladi → softmax'dan keyin aynan 0, qator yig'indisi baribir 1. Sabab: generatsiyada kelajak hali yo'q; o'qitish ham shunday bo'lishi kerak, aks holda model javobni ko'chirib oladi.

**Parametrlar soni:**
| Komponent | Parametrlar |
|---|---|
| Token embedding 50 257 × 768 | 38 597 376 |
| Pozitsion embedding 1 024 × 768 | 786 432 |
| 12 blok × 7 085 568 | 85 026 816 |
| Yakuniy LayerNorm | 1 536 |
| Chiqish qatlami 768 × 50 257 | 38 597 376 |
| **Jami (notebookdagi model)** | **163 009 536** |
| **Weight tying bilan** (chiqish = embedding matritsasi) | **124 412 160** ("124M") |

Bitta blok: Q, K, V 3 × 768² = 1 769 472; out_proj 768² + 768 = 590 592; feed-forward 768·3 072 + 3 072 + 3 072·768 + 768 = 4 722 432; ikki LayerNorm 4 × 768 = 3 072.

> Slayddagi diagrammada pozitsion embedding 0.0 M, yakuniy LayerNorm 0.8 M deb ko'rsatilgan — ular almashib qolgan: pozitsion embedding ≈ 0.8 M, LayerNorm ≈ 0.

### 3-qism: o'qitish va generatsiya
- **Loss:** `F.cross_entropy(logits.flatten(0, 1), targets.flatten())` — har pozitsiya 50 257 sinfli tasnif masalasi. Tasodifiy model kutiladigan loss: **ln(50 257) ≈ 10.82**; o'qitilmagan model 10.17 (train) / 10.13 (val) dan boshladi — to'g'ri ekanini tekshirish usuli.
- **Perplexity = e^loss** — model taxminan nechta token orasidan tanlayapti: loss 10.8 ≈ 50 000 ta, loss 3 ≈ 20 ta.
- **O'qitish sikli:** `optimizer.zero_grad()` → `loss = calc_loss_batch(...)` → `loss.backward()` → `optimizer.step()`; `model.train()` / `model.eval()` dropout'ni yoqadi/o'chiradi. Har 5 qadamda 5 ta train va 5 ta val batch bo'yicha baholash.
- **Sozlamalar:** `AdamW(lr=4e-4, weight_decay=0.1)`, 1 epoch. AdamW — har parametr uchun moslashuvchan qadam + weight decay gradientdan ajratilgan holda (transformerlar uchun standart). Qurilma: `cuda` → `mps` → `cpu`; model va batch bir qurilmada bo'lishi shart.
- **Natija:** 16 yangilanishda train loss ≈ 2.4 ga tushdi; train va val egri chiziqlari yaqin — overfitting yo'q. Train tushib, val o'ssa — yodlash (overfitting) boshlangan.
- **Generatsiya (greedy):** kontekstni oxirgi 1 024 tokenga qirqish → forward → oxirgi pozitsiya logitlari `logits[:, -1, :]` → `argmax` → qo'shish, `max_new_tokens` marta. 15 qadamdan keyin chiqish hali ma'nosiz — model qaysi tokenlar borligini bilib oldi, lekin qanday birikishini emas. Yaxshilash: ko'proq epoch, kattaroq korpus yoki OpenAI'ning pretrained GPT-2 og'irliklarini yuklab fine-tune qilish. Greedy decoding takrorlanishga moyil; **temperature** va **top-k sampling** xilma-xillik qo'shadi.

**Tez-tez uchraydigan xatolar:**
1. Target'ni input bilan bir xil deb o'ylash — u bitta tokenga siljigan.
2. Avval oynalarga bo'lib, keyin train/val'ga ajratish (oynalar ikkala to'plamga tushishi mumkin).
3. √d_k ga bo'lishni yoki causal mask'ni unutish.
4. LayerNorm'ni BatchNorm bilan adashtirish: LayerNorm bitta token xususiyatlari bo'yicha normallaydi.
5. "124M" ni weight tying'siz hisoblash (163M chiqadi).

---

## 17. Homework 2: CNN'ni noldan o'qitish (Tiny ImageNet)

Manba: `Homework-2_Guidelines_AI-IUT-Fall-2026-version-3.docx.pdf`. Topshirish muddati 2026-yil 30-noyabr edi; qoidalar baribir imtihon uchun foydali — §8 (data leakage) va §11 (CNN) ning amaliy qo'llanishi.

| | |
|---|---|
| Vazifa | 200 sinfli rasm tasnifi |
| Ma'lumot | Tiny ImageNet: 64×64 RGB; train 100 000 (sinfga 500), validation 10 000 (sinfga 50); rasmiy test yorliqsiz — ishlatilmaydi |
| Model | asosan CNN, **noldan** (barcha og'irliklar tasodifiy boshlanadi) |
| Baholash | Accuracy 50% + **Macro F1** 50% |
| Topshirish | eClass: `.ipynb` va uning PDF eksporti, barcha natijalar ko'rinib turishi shart |

**Ma'lumotlarni ishlatish tartibi:**
- Train'dan o'zingizning validation'ingizni ajrating (masalan 90/10) — sozlash uchun shu.
- 10 000 lik validation — **baholash to'plami**, faqat oxirida **bir marta** ishlatiladi.
- Normalizatsiya (mean, std) faqat train rasmlaridan hisoblanadi.
- Kulrang rasmlar ham bor: `image.convert("RGB")` bilan 3 kanalga keltiring.

**Data leakage = 0 ball:** baholash rasmlarini train'ga qo'shish, ularning augmentatsiya qilingan nusxalarida o'qitish, ikki to'plamni birlashtirib qayta bo'lish, epoch/sozlamani baholash to'plamidagi natijaga qarab tanlash.

**Ruxsat etilgan:** istalgan DL freymvork; conv/pool/norm/dropout/aktivatsiya qatlamlari; VGG yoki ResNet uslubidagi, lekin **o'zingiz yozgan** arxitektura; augmentatsiya, regulyarizatsiya, LR schedule; Kaggle/Colab GPU.
**Taqiqlangan:** har qanday pretrained og'irlik, fine-tuning/transfer learning, tayyor konstruktorlar (`torchvision.models.resnet18()`, `keras.applications` — hatto tasodifiy og'irlik bilan ham), Tiny ImageNet train'dan boshqa ma'lumot.

**Notebook tarkibi:** ma'lumot yuklash va tayyorlash → model va parametrlar soni (summary) → har epoch uchun train/val loss va accuracy → loss/accuracy grafiklari → yakuniy baholash katakchasi:
```python
from sklearn.metrics import accuracy_score, f1_score
acc = accuracy_score(y_true, y_pred)
f1  = f1_score(y_true, y_pred, average="macro")
```
**Macro F1** — 200 sinfning har biri uchun F1 hisoblanib, oddiy o'rtacha olinadi; har sinf teng vaznga ega, shuning uchun model faqat oson sinflarda yaxshi bo'lsa ball past chiqadi (§4).

---

## 18. Formulalar varag'i

| Mavzu | Formulalar |
|---|---|
| **Chiziqli regressiya** | $h(x) = \theta^T x = X\theta$, $J = \frac{1}{2m}\sum (h - y)^2$ |
|  | $\theta_j := \theta_j - \frac{\alpha}{m}\sum (h - y)x_j$, vektorli: $\theta := \theta - \frac{\alpha}{m} X^T (X\theta - y)$ |
|  | Normal tenglama: $\theta = (X^T X)^{-1} X^T y$ |
|  | Ridge: $J + \frac{\lambda}{2m}\sum_{j \ge 1} \theta_j^2$ ($\theta_0$ regulyarizatsiya qilinmaydi) |
| **Logistik regressiya** | $g(z) = \frac{1}{1 + e^{-z}}$, $h = g(X\theta) = P(y = 1 \mid x)$ |
|  | $J = -\frac{1}{m}\sum \left[y \log h + (1 - y)\log(1 - h)\right]$ ($\theta = 0$ da $J = 0.693$) |
| **Metrikalar** | $\text{MSE} = \frac{1}{m}\sum (\hat{y} - y)^2$, $\text{RMSE} = \sqrt{\text{MSE}}$, $\text{MAE} = \frac{1}{m}\sum \lvert \hat{y} - y \rvert$ |
|  | $R^2 = 1 - \frac{\sum (y - \hat{y})^2}{\sum (y - \bar{y})^2}$ |
|  | $\text{Acc} = \frac{TP + TN}{N}$, $P = \frac{TP}{TP + FP}$, $R = \frac{TP}{TP + FN}$, $F_1 = \frac{2PR}{P + R}$ |
| **Bayes** | $P(A \mid B) = \frac{P(B \mid A) P(A)}{P(B)}$ |
| **KNN** | Minkowski $\left(\sum \lvert x_i - y_i \rvert^p\right)^{1/p}$; $p = 1$ Manxetten, $p = 2$ Evklid |
| **Decision Tree** | $E = -\sum p_i \log_2 p_i$, $IG = E(S) - \sum_v \frac{\lvert S_v \rvert}{\lvert S \rvert} E(S_v)$ |
| **SVM** | $w \cdot x + b = 0$, $y_i(w \cdot x_i + b) \ge 1$, margin $= \frac{2}{\lVert w \rVert}$, $\min \frac{1}{2}\lVert w \rVert^2$ |
|  | soft: $\frac{1}{2}\lVert w \rVert^2 + C\sum \max\left(0, 1 - y_i(w^T x_i + b)\right)$ |
|  | poly: $(\gamma x^T z + r)^d$, RBF: $\exp\left(-\gamma \lVert x - z \rVert^2\right)$ |
| **Scaling** | MinMax $\frac{x - \min}{\max - \min}$, Z $\frac{x - \mu}{\sigma}$, Robust $\frac{x - Q_2}{Q_3 - Q_1}$ |
| **Outlier** | IQR: $[Q_1 - 1.5 \cdot IQR, Q_3 + 1.5 \cdot IQR]$, Z-score: $\lvert z \rvert \gt 3$ |
| **K-Means** | $SSE = \sum \lVert x - \mu_c \rVert^2$, K-Means++: $P(x) \propto D(x)^2$ |
| **PCA** | $\text{Cov} = \frac{1}{n - 1}\sum (x_i - \bar{x})(y_i - \bar{y})$, $\det(S - \lambda I) = 0$, $PC = X_c u$ |
| **Neyron tarmoq** | BCE (tasnif), MSE (regressiya), $W := W - \alpha \frac{\partial J}{\partial W}$ |
| **CNN** | $W_2 = \frac{W_1 - F + 2P}{S} + 1$, params $= F^2 C K + K$, pool: $\frac{W_1 - F}{S} + 1$ (0 parametr) |
| **YOLO** | $b_x = \sigma(t_x) + c_x$, $b_w = p_w e^{t_w}$, chiqish $= S \times S \times A \times (5 + C)$ |
|  | $\text{IoU} = \frac{\text{kesishma}}{\text{birlashma}}$; NMS: eng katta $P_c$ ni olib, $\text{IoU} \ge 0.5$ bo'lganlarini tashlash |
| **TF-IDF** | $\text{tf}(t,d) \cdot \log\frac{N}{\text{df}(t)}$; sklearn: $\text{idf} = \ln\frac{1 + N}{1 + \text{df}} + 1$, keyin L2 norma |
| **BPE / WordPiece** | BPE: eng ko'p qo'shni juftlikni birlashtir; WordPiece: $\text{score} = \frac{c(ab)}{c(a)\, c(b)}$ |
| **Unigram** | $P(x) = \prod p(x_i)$, Viterbi; $L = \sum \text{freq} \cdot \left(-\log P(x^{\ast})\right)$; sampling $\propto P(x)^\alpha$ |
| **RNN** | $h_t = \tanh(W_{hh} h_{t-1} + W_{xh} x_t + b)$, $y_t = W_{hy} h_t$; gradient $\propto W_h^T$ ($2^{50}$ portlaydi, $0.5^{50}$ yo'qoladi) |
| **LSTM / GRU** | $C_t = f \odot C_{t-1} + i \odot \tilde{C}$, $h_t = o \odot \tanh(C_t)$; parametrlar: LSTM $4\times$ RNN, GRU $3\times$ RNN |
| **Attention** | $\text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$; causal mask: diagonaldan yuqori $\to -\infty$ |
| **GPT-2** | 50 257 × 768 embedding, 1 024 kontekst, 12 blok × 12 bosh (64), FF 768 → 3 072 → 768; 124M (tying bilan) |
| **Loss** | tasodifiy $= \ln V$ ($\ln 50257 \approx 10.82$); perplexity $= e^{\text{loss}}$ |

---

## 19. O'qish rejasi

| Kun | Mavzu | Amaliyot |
|---|---|---|
| 1 | §1–2: AI, ML turlari, chiziqli regressiya, GD, normal tenglama | `linear_regression.ipynb` — GD ni qo'lda yozing; `polynomial_regression_numpy.ipynb` |
| 2 | §3–4: logistik regressiya, OvA, regulyarizatsiya, metrikalar | `logistic_regression.ipynb`, `Evaluating_ML_Models.ipynb` — confusion matrix'ni qo'lda hisoblang |
| 3 | §5–6: Naive Bayes, KNN, Decision Tree, Random Forest | Play Tennis uchun IG ni qog'ozda hisoblang; NB uy vazifasini yeching |
| 4 | §7: SVM, kernel, C va γ | `SVM.ipynb`, `kernel_svm_from_scratch.ipynb` — C va γ ni o'zgartirib kuzating |
| 5 | §8: ma'lumot tayyorlash | `titanic_data_preparation.ipynb` — har bosqich aniqlikka qanday ta'sir qilishini yozib oling |
| 6 | §9: K-Means, K-Means++, PCA | `K-Means.ipynb`, `PCA.ipynb` — PCA misolini qo'lda yeching |
| 7 | §10–11: NN, backprop, aktivatsiyalar, CNN o'lcham/parametr hisobi | `Neural_Network.ipynb` |
| 8 | §12: detection, IoU, NMS, anchor, YOLO, segmentatsiya | `object_detection.ipynb` |
| 9 | §13–14: RNN/LSTM/GRU, vanishing gradient; NLP — tozalash, stemming/lemmatizatsiya, BoW/TF-IDF/embedding, BPE/WordPiece/Unigram/SentencePiece | `NLP codes/` dagi uchta notebook — BPE va WordPiece merge'larini qog'ozda takrorlang |
| 10 | §15–17: attention, Transformer, GPT-2 arxitekturasi va o'qitish; Homework 2 qoidalari | Attention misolini qo'lda hisoblang; GPT-2 parametrlarini qayta sanang |
| 11 | Formulalar varag'ini yoddan yozish + imtihon namunasini vaqt bilan yechish | `Imtihon_savollari_namuna.md` |

**Imtihonda eng ko'p xato qilinadigan joylar:**
1. Scaler/SMOTE ni test'ga ham `fit` qilish (data leakage).
2. Precision va recall formulalarini almashtirib yuborish.
3. Gradient descentda θ'larni bir vaqtda emas, ketma-ket yangilash.
4. CNN parametrlarida bias'ni yoki kirish kanallari (C) ni unutish.
5. Pooling'ni parametrga ega deb hisoblash (parametrlari 0).
6. Katta C → keng margin deb o'ylash (aslida tor margin).
7. Tartibsiz kategoriyaga label encoding qo'llash.
8. KNN va K-Means ni adashtirish: KNN — supervised tasnif (k — qo'shnilar soni), K-Means — unsupervised klasterlash (K — klasterlar soni).
9. BPE (xom chastota) va WordPiece (normallangan ball) mezonlarini adashtirish; Unigram lug'atni kichraytirishini unutish.
10. TF-IDF/CountVectorizer'ni train+test'ga birga `fit` qilish — bu ham data leakage.
11. Exploding gradientni W_h < 1 bilan "tuzatib", vanishing gradientga duch kelish; LSTM'da xotira qo'shish orqali yangilanishini unutish.
12. Attention'da √d_k ga bo'lishni yoki decoder'da causal mask'ni unutish; LayerNorm'ni BatchNorm bilan adashtirish.
