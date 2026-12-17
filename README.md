# AI-course — Sun'iy intellekt (SOC4040)

Inha University in Tashkent'dagi **Artificial Intelligence (SOC4040)** kursining materiallari: ma'ruza slaydlari, Jupyter notebooklar (shu jumladan NLP), uy vazifasi yo'riqnomasi, o'zbek tilidagi mustaqil o'rganish qo'llanmasi va imtihonga tayyorlanish uchun savollar.

## Nimadan boshlash kerak

| Fayl | Nima uchun |
|---|---|
| [Qollanma_AI_kursi.md](Qollanma_AI_kursi.md) | Barcha mavzular bo'yicha qo'llanma: formulalar, slayddagi ishlangan misollar, RNN/LSTM, NLP va tokenizatsiya, Transformer va GPT-2 bo'limlari, Homework 2 qoidalari, formulalar varag'i va 11 kunlik o'qish rejasi |
| [AI_15_qadamda/](AI_15_qadamda/README.md) | "Learn AI in 15 Steps" yo'l xaritasi bo'yicha qo'llanma: matematikadan ixtisoslashuvgacha har bir qadam uchun mavzular, amaliy topshiriq, resurslar va tekshiruv savollari. Inglizcha varianti: [README_EN.md](AI_15_qadamda/README_EN.md) |
| [AI_Course_Study_Guide_EN.md](AI_Course_Study_Guide_EN.md) | Shu qo'llanmaning ingliz tilidagi to'liq varianti (English version of the study guide) |
| [Imtihon_savollari_namuna.md](Imtihon_savollari_namuna.md) | 68 savollik imtihon namunasi (122 ball, shundan NLP — 12 savol), izohli javoblar kaliti bilan |
| [Final_imtihon_NLP_Transformer.md](Final_imtihon_NLP_Transformer.md) | Final imtihon uchun NLP, tokenizatsiya, Transformer va GPT-2 savollari: 30 test, 10 ochiq savol, 8 masala (100 ball, 150 daqiqa), javoblar kaliti bilan |
| [Sample_Exam_EN.md](Sample_Exam_EN.md) | Imtihon namunasining inglizcha varianti: har savol tagida yashirin javob ("Answer" tugmasi) |
| [Final_Exam_NLP_Transformer_EN.md](Final_Exam_NLP_Transformer_EN.md) | Final imtihonning inglizcha varianti: har savol tagida yashirin javob, formulalar LaTeX'da |
| [SOC4040 AI — Practice Exams (PDF)](<SOC4040 AI — Practice Exams (3 variants) — with answers.pdf>) | Inglizcha amaliy imtihonlar: 3 ta variant, javoblari bilan (PDF) |
| [Interaktiv imtihon mashqi](https://komilovshayxnazar.github.io/AI-course/imtihon_mashqi.html) | Shu imtihonning interaktiv varianti: testlar avtomatik tekshiriladi, ball va 145 daqiqalik taymer bor (manba: `imtihon_mashqi.html`) |
| [NLP mashqi](https://komilovshayxnazar.github.io/AI-course/nlp_mashqi.html) | Faqat NLP savollari: 12 savol, 22 ball, 40 daqiqalik taymer (manba: `nlp_mashqi.html`) |

## Mavzular va materiallar

| № | Mavzu | Ma'ruza | Notebook |
|---|---|---|---|
| 1 | AI ga kirish | `1.1. Intro to AI.pdf` | — |
| 2 | Mashina o'rganishi, chiziqli regressiya, gradient descent | `1.2. Intro to Machine Learning.pdf` | `linear_regression.ipynb` |
| 3 | Ko'p o'zgaruvchili va polinomial regressiya, normal tenglama | `2.1. Intro to Machine Learning.pdf` | `polynomial_regression_numpy.ipynb` |
| 4 | Logistik regressiya, One-vs-All, regulyarizatsiya | `2.2. Logistic Regression.pdf` | `logistic_regression.ipynb` |
| 5 | Modellarni baholash metrikalari | `3.1. Evaluating Learning Algorithms.pdf` | `Evaluating_ML_Models.ipynb` |
| 6 | Naive Bayes va KNN | `3.2. Naive Bayes and KNN.pdf` | — |
| 7 | Decision Tree va Random Forest | `4.1. Machine Learning Decision Tree.pdf` | — |
| 8 | Support Vector Machine, kernel trick | `4.2. Machine Learning Support Vector Machine.pdf` | `SVM.ipynb`, `kernel_svm_from_scratch.ipynb` |
| 9 | Ma'lumotlarni tayyorlash | `5.2 Data preparation fo ML models.pdf` | `titanic_data_preparation.ipynb` |
| 10 | K-Means, K-Means++ | `6.1. Machine Learning Unsupervised Learning-1.pdf` | `K-Means.ipynb` |
| 11 | PCA | `6.2. Machine Learning Unsupervised Learning-2.pdf` | `PCA.ipynb` |
| 12 | Neyron tarmoqlar, backpropagation | `7.1. Deep Learning (DNN).pdf` | `Neural_Network.ipynb` |
| 13 | CNN, yengil CNN, BatchNorm | `9.1. Deep Learning (CNN).pdf`, `9.2. Lightweight CNN.pptx` | — |
| 14 | Object detection, YOLO, segmentatsiya | `10.1. Object Detaction.pdf` | `object_detection.ipynb` |
| 15 | RNN, LSTM, GRU, vanishing/exploding gradient | `11.1. Deep Learning (RNN).pdf` | — |
| 16 | NLP ga kirish: vazifalar, yondashuvlar, BoW, TF-IDF, Word2Vec | `12. NLP Intro.pdf` | — |
| 17 | Matnni tozalash, stemming/lemmatizatsiya, one-hot | — | `NLP codes/Text_Preprocessing.ipynb` |
| 18 | Tvit sentiment tahlili: BoW, TF-IDF, GloVe, BERT embedding | — | `NLP codes/Sentiment_Analysis_of_Tweets.ipynb` |
| 19 | LLM tokenizatsiyasi: byte-level BPE, WordPiece, Unigram LM, SentencePiece | `12.2. Tokenization_LLMs.pdf` | `NLP codes/Tokenization_Hands_On.ipynb` |
| 20 | Transformer, attention, encoder/decoder, LLM turlari | `13. Transformers.pdf` | — |
| 21 | GPT-2 (124M) ni noldan o'qitish | `13.2. GPT2_Training_Lecture.pdf` | — |

**Uy vazifasi:** `Homework-2_Guidelines_AI-IUT-Fall-2026-version-3.docx.pdf` — Tiny ImageNet'da CNN'ni noldan o'qitish (accuracy + macro F1). Qisqacha mazmuni qo'llanmaning 17-bo'limida.

`1.2` va `2.1` ma'ruzalarining `.pptx` fayllari PDF variantlari bilan bir xil.

## Notebooklarni ishga tushirish

Python 3.10+ kerak. Asosiy kutubxonalar:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

Qo'shimcha kutubxonalar:
- `Neural_Network.ipynb` uchun `torch`
- `titanic_data_preparation.ipynb` uchun `imbalanced-learn`
- `object_detection.ipynb` uchun `ultralytics`
- `NLP codes/` notebooklari uchun `nltk` (`twitter_samples`, `stopwords`, `wordnet`, `punkt_tab` ma'lumotlari notebook ichida yuklanadi), `transformers` va `torch` (BERT embedding), `regex`; ixtiyoriy tekshiruv uchun `tokenizers` va `sentencepiece`

```bash
jupyter notebook
```

`Neural_Network.ipynb` oxiridagi misol `Bin_packing.csv` faylini, `object_detection.ipynb` o'z rasmingizni va `Fruits_detection/` datasetini, `Sentiment_Analysis_of_Tweets.ipynb` esa GloVe vektorlari faylini (`glove.6B.50d.txt`, https://nlp.stanford.edu/projects/glove/) kutadi. Bu fayllar repoda yo'q.

## Eslatma

Ma'ruza slaydlari kurs o'qituvchisi Dr. Oybek Eraliev'ga tegishli. Qo'llanma va imtihon savollari shu slaydlar va notebooklar asosida mustaqil o'rganish uchun tuzilgan. Qo'llanmada slaydlardagi bir nechta xato (R² formulasi, NMS qoidasi, R-CNN offsetlari) to'g'rilangan holda berilgan.
