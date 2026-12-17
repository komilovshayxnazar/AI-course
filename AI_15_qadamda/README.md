# Sun'iy intellektni 15 qadamda o'rganish

"Learn AI in 15 Steps" yo'l xaritasi bo'yicha o'zbek tilidagi qo'llanma. Har bir qadamda: nima o'rganiladi, nega kerak, asosiy mavzular, amaliy topshiriq, resurslar va o'zingizni tekshirish uchun savollar bor. Qayerda shu repodagi SOC4040 kursi materiallari mos kelsa, ularga havola berilgan.

*English version: [README_EN.md](README_EN.md)*

## Yo'l xaritasi

```mermaid
flowchart LR
    A[1. Matematika] --> B[2. Dasturlash] --> C[3. Ma'lumotlar] --> D[4. ML asoslari] --> E[5. Deep Learning]
    E --> F[6. Computer Vision] --> G[7. NLP] --> H[8. Reinforcement Learning] --> I[9. Optimizatsiya] --> J[10. Big Data]
    J --> K[11. Cloud va Deploy] --> L[12. Etika va XAI] --> M[13. Ilg'or mavzular] --> N[14. Monitoring] --> O[15. Ixtisoslashuv]
```

| № | Qadam | Taxminiy vaqt | Bosqich |
|---|---|---|---|
| 1 | [Matematika asoslari](#1-matematika-asoslari) | 4–6 hafta | Poydevor |
| 2 | [Dasturlash ko'nikmalari](#2-dasturlash-konikmalari) | 4–6 hafta | Poydevor |
| 3 | [Ma'lumotlar bilan ishlash va preprocessing](#3-malumotlar-bilan-ishlash-va-preprocessing) | 2–3 hafta | Poydevor |
| 4 | [Mashina o'rganishi asoslari](#4-mashina-organishi-asoslari) | 6–8 hafta | Yadro |
| 5 | [Deep Learning asoslari](#5-deep-learning-asoslari) | 4–6 hafta | Yadro |
| 6 | [Computer Vision](#6-computer-vision) | 3–4 hafta | Yo'nalishlar |
| 7 | [Tabiiy tilni qayta ishlash (NLP)](#7-tabiiy-tilni-qayta-ishlash-nlp) | 4–6 hafta | Yo'nalishlar |
| 8 | [Reinforcement Learning](#8-reinforcement-learning) | 3–4 hafta | Yo'nalishlar |
| 9 | [AI modellarini optimizatsiya qilish](#9-ai-modellarini-optimizatsiya-qilish) | 2–3 hafta | Muhandislik |
| 10 | [Big Data va taqsimlangan hisoblash](#10-big-data-va-taqsimlangan-hisoblash) | 2–3 hafta | Muhandislik |
| 11 | [Cloud va deploy](#11-cloud-va-deploy) | 2–3 hafta | Muhandislik |
| 12 | [Tushuntiriluvchanlik va AI etikasi](#12-tushuntiriluvchanlik-va-ai-etikasi) | 1–2 hafta | Mas'uliyat |
| 13 | [AI'dagi ilg'or mavzular](#13-aidagi-ilgor-mavzular) | 4+ hafta | Chuqurlashish |
| 14 | [Modelni monitoring qilish va qo'llab-quvvatlash](#14-modelni-monitoring-qilish-va-qollab-quvvatlash) | 1–2 hafta | Muhandislik |
| 15 | [AI'da ixtisoslashuv](#15-aida-ixtisoslashuv) | doimiy | Karyera |

Haftasiga 10–15 soat ajratilsa, 1–7 qadamlar taxminan 6–8 oyni oladi. Qolganlari ko'proq ish jarayonida, loyihalar orqali o'rganiladi.

**Asosiy maslahat:** har bir qadamni kichik loyiha bilan yakunlang va uni GitHub'ga joylang. Nazariyani o'qib, kod yozmasdan keyingi qadamga o'tmang.

---

## 1. Matematika asoslari

**Nega kerak:** har bir ML algoritmi aslida matematik formula. Gradient descent — bu hosila, neyron tarmoq — matritsalar ko'paytmasi, loss funksiya — ehtimollik.

**Asosiy mavzular**

- **Chiziqli algebra:** vektor, matritsa, matritsalar ko'paytmasi, transponirlash, teskari matritsa, skalyar ko'paytma, normalar ($L_1$, $L_2$), xos qiymat va xos vektorlar (PCA uchun), SVD.
- **Matematik analiz:** hosila, xususiy hosila, gradient, zanjir qoidasi (backpropagation shunga asoslangan), funksiyaning minimumi.
- **Ehtimollik nazariyasi:** shartli ehtimollik, Bayes teoremasi, tasodifiy miqdor, matematik kutilma, dispersiya, taqsimotlar (normal, Bernulli, binomial).
- **Statistika:** o'rtacha, median, standart og'ish, korrelyatsiya, gipoteza tekshirish, ishonch oralig'i.
- **Optimizatsiya:** qavariq (convex) funksiyalar, gradient descent, o'rganish tezligi (learning rate).

**Eng muhim formulalar**

$$\text{Gradient descent:}\quad \theta := \theta - \alpha \nabla_\theta J(\theta)$$

$$\text{Bayes:}\quad P(A \mid B) = \frac{P(B \mid A)\,P(A)}{P(B)}$$

$$\text{Zanjir qoidasi:}\quad \frac{dz}{dx} = \frac{dz}{dy}\cdot\frac{dy}{dx}$$

**Amaliy topshiriq:** NumPy bilan $f(x, y) = x^2 + 3y^2$ funksiyaning minimumini gradient descent orqali toping va har iteratsiyadagi nuqtani grafikda chizing.

**Resurslar:** 3Blue1Brown — "Essence of Linear Algebra" va "Essence of Calculus"; Khan Academy (statistika va ehtimollik); kitob: *Mathematics for Machine Learning* (Deisenroth va boshq., bepul PDF).

**O'zingizni tekshiring**
1. Nega gradient funksiyaning eng tez o'sish yo'nalishini ko'rsatadi?
2. $3 \times 2$ va $2 \times 4$ matritsalar ko'paytmasining o'lchami qanday?
3. Kasallik testining aniqligi 99%, kasallik 1% odamda bor. Test musbat chiqsa, odamning kasal bo'lish ehtimoli qancha? (Javob: ~50%)

---

## 2. Dasturlash ko'nikmalari

**Nega kerak:** AI sohasida asosiy til — Python. Unda ma'lumotlarni yuklash, model o'rgatish va deploy qilish uchun barcha kutubxonalar bor.

**Asosiy mavzular**

- **Python asoslari:** o'zgaruvchilar, ro'yxat/lug'at/to'plam, funksiyalar, sinflar (OOP), list comprehension, xatolarni ushlash, modul va paketlar.
- **Ilmiy kutubxonalar:** `numpy` (vektorlashtirilgan hisoblash), `pandas` (jadval ma'lumotlari), `matplotlib` / `seaborn` (vizualizatsiya).
- **Muhit:** Jupyter Notebook, `venv` yoki `conda`, `pip`.
- **Instrumentlar:** Git va GitHub, terminal (Linux buyruqlari), VS Code.
- **Qo'shimcha:** SQL asoslari (SELECT, JOIN, GROUP BY), algoritmlar va murakkablik ($O(n)$, $O(n^2)$).

**Muhim odat — vektorlashtirish:**

```python
import numpy as np

x = np.random.rand(1_000_000)

# Sekin: Python sikli
s = 0
for v in x:
    s += v * v

# Tez: NumPy (taxminan 100 marta tezroq)
s = np.dot(x, x)
```

**Amaliy topshiriq:** CSV faylni `pandas` bilan o'qing, bo'sh qiymatlarni hisoblang, ustunlar bo'yicha statistika chiqaring va 3 xil grafik chizing. Loyihani Git bilan GitHub'ga joylang.

**Resurslar:** *Automate the Boring Stuff with Python* (bepul), Kaggle Learn — Python va Pandas kurslari, *Python for Data Analysis* (Wes McKinney).

**O'zingizni tekshiring**
1. `list` va `numpy.ndarray` farqi nimada?
2. `df.loc` va `df.iloc` farqi?
3. Broadcasting nima? `(3, 1)` va `(1, 4)` shakldagi massivlarni qo'shsa natija qanday shaklda bo'ladi?

---

## 3. Ma'lumotlar bilan ishlash va preprocessing

**Nega kerak:** "Garbage in, garbage out". Real loyihalarda vaqtning 60–80% qismi ma'lumotni tozalash va tayyorlashga ketadi.

**Asosiy mavzular**

- **Ma'lumot yig'ish:** CSV/JSON/SQL, API, web scraping.
- **EDA (izlanuvchi tahlil):** taqsimotlar, korrelyatsiya, chetlanishlar (outliers).
- **Tozalash:** bo'sh qiymatlar (o'chirish, o'rtacha/median/moda bilan to'ldirish), dublikatlar, noto'g'ri tiplar.
- **Kodlash:** one-hot encoding, label/ordinal encoding.
- **Masshtablash:** standartlashtirish $z = \frac{x-\mu}{\sigma}$, min-max normallashtirish $x' = \frac{x - x_{min}}{x_{max} - x_{min}}$.
- **Feature engineering:** yangi belgilar yasash (masalan, oila soni = aka-uka + ota-ona + 1).
- **Bo'lish:** train / validation / test, stratifikatsiya.
- **Data leakage:** scaler'ni faqat train'da `fit` qilish kerak, test'da faqat `transform`.
- **Nomutanosib ma'lumot:** oversampling, SMOTE, class weights.

**Amaliy topshiriq:** Titanic ma'lumotlarini to'liq tayyorlang: bo'shliqlarni to'ldiring, kategoriyalarni kodlang, yangi belgilar yasang va `Pipeline` + `ColumnTransformer` bilan avtomatlashtiring.

**Repodagi materiallar:** [`5.2 Data preparation fo ML models.pdf`](../5.2%20Data%20preparation%20fo%20ML%20models.pdf), [`titanic_data_preparation.ipynb`](../titanic_data_preparation.ipynb).

**O'zingizni tekshiring**
1. Nega test ma'lumotlarida scaler'ni qayta `fit` qilib bo'lmaydi?
2. Qachon one-hot o'rniga ordinal encoding to'g'riroq?
3. Accuracy nomutanosib ma'lumotda nega aldaydi?

---

## 4. Mashina o'rganishi asoslari

**Nega kerak:** bu AI'ning yadrosi. Deep learning ham shu tushunchalar (loss, gradient, overfitting, baholash) ustiga quriladi.

**Asosiy mavzular**

- **O'rganish turlari:** supervised (regressiya, klassifikatsiya), unsupervised (klasterlash, o'lchamni kamaytirish), semi-supervised, reinforcement.
- **Regressiya:** chiziqli, ko'p o'zgaruvchili, polinomial; MSE; normal tenglama $\theta = (X^TX)^{-1}X^Ty$.
- **Klassifikatsiya:** logistik regressiya (sigmoid, cross-entropy), KNN, Naive Bayes, Decision Tree (entropiya, Gini, information gain), Random Forest, SVM (margin, kernel trick), gradient boosting (XGBoost, LightGBM).
- **Unsupervised:** K-Means, K-Means++, iyerarxik klasterlash, DBSCAN, PCA.
- **Baholash:** confusion matrix, accuracy, precision, recall, F1, ROC-AUC; regressiyada MAE, RMSE, $R^2$.
- **Umumlashtirish:** bias–variance, overfitting/underfitting, regulyarizatsiya ($L_1$ — Lasso, $L_2$ — Ridge), cross-validation, hyperparameter tuning (Grid/Random Search).

**Asosiy formulalar**

$$\text{Precision} = \frac{TP}{TP+FP},\qquad \text{Recall} = \frac{TP}{TP+FN},\qquad F_1 = \frac{2PR}{P+R}$$

$$\text{Sigmoid: } \sigma(z) = \frac{1}{1+e^{-z}},\qquad \text{Entropiya: } H = -\sum_i p_i \log_2 p_i$$

**Amaliy topshiriq:** bitta ma'lumotlar to'plamida 5 xil modelni (logistik regressiya, KNN, Decision Tree, Random Forest, SVM) 5-fold cross-validation bilan solishtiring va natijani jadvalga chiqaring. Chiziqli regressiyani faqat NumPy bilan noldan yozing.

**Repodagi materiallar:** ma'ruzalar 1.2–6.2, notebooklar [`linear_regression.ipynb`](../linear_regression.ipynb), [`logistic_regression.ipynb`](../logistic_regression.ipynb), [`Evaluating_ML_Models.ipynb`](../Evaluating_ML_Models.ipynb), [`SVM.ipynb`](../SVM.ipynb), [`K-Means.ipynb`](../K-Means.ipynb), [`PCA.ipynb`](../PCA.ipynb). Batafsil nazariya: [`Qollanma_AI_kursi.md`](../Qollanma_AI_kursi.md).

**Tashqi resurslar:** Andrew Ng — *Machine Learning Specialization* (Coursera), *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow* (Aurélien Géron), scikit-learn hujjatlari.

**O'zingizni tekshiring**
1. Spam filtri uchun precision muhimroqmi yoki recall? Saraton diagnostikasi uchun-chi?
2. Train aniqligi 99%, test aniqligi 70%. Muammo nima va qanday tuzatiladi?
3. Nega K-Means'dan oldin ma'lumotni masshtablash kerak?

---

## 5. Deep Learning asoslari

**Nega kerak:** rasm, matn, ovoz kabi tuzilmasiz ma'lumotlarda neyron tarmoqlar klassik ML'dan ancha kuchli.

**Asosiy mavzular**

- **Perseptron va ko'p qatlamli tarmoq (MLP):** og'irliklar, bias, forward pass.
- **Aktivatsiya funksiyalari:** sigmoid, tanh, ReLU, Leaky ReLU, softmax.
- **Loss funksiyalari:** MSE, binary/categorical cross-entropy.
- **Backpropagation:** zanjir qoidasi orqali gradientlarni hisoblash.
- **Optimizatorlar:** SGD, Momentum, RMSProp, Adam; learning rate scheduling.
- **Regulyarizatsiya:** Dropout, weight decay, early stopping, data augmentation.
- **Barqarorlik:** og'irliklarni initsializatsiya qilish (Xavier, He), Batch Normalization, vanishing/exploding gradient.
- **Freymvorklar:** PyTorch (tadqiqot va sanoatda eng ommabop), TensorFlow/Keras.

**Minimal PyTorch o'quv sikli**

```python
import torch, torch.nn as nn

model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

for x, y in train_loader:
    opt.zero_grad()
    loss = loss_fn(model(x), y)
    loss.backward()   # backpropagation
    opt.step()        # og'irliklarni yangilash
```

**Amaliy topshiriq:** MNIST raqamlarini tanuvchi MLP'ni avval NumPy bilan (backprop'ni qo'lda), keyin PyTorch bilan yozing. 97%+ aniqlikka erishing.

**Repodagi materiallar:** [`7.1. Deep Learning (DNN).pdf`](../7.1.%20Deep%20Learning%20(DNN).pdf), [`Neural_Network.ipynb`](../Neural_Network.ipynb).

**Tashqi resurslar:** Andrew Ng — *Deep Learning Specialization*, fast.ai — *Practical Deep Learning for Coders*, Andrej Karpathy — "Neural Networks: Zero to Hero" (YouTube), *Dive into Deep Learning* (d2l.ai, bepul).

**O'zingizni tekshiring**
1. Nega aktivatsiya funksiyasisiz chuqur tarmoq bitta chiziqli qatlamga teng?
2. ReLU vanishing gradient muammosini qanday yumshatadi?
3. Dropout o'qitish va inference vaqtida qanday farq qiladi?

---

## 6. Computer Vision

**Nega kerak:** yuzni tanish, tibbiy tasvirlar, avtonom avtomobillar, sifat nazorati — bularning barchasi kompyuter ko'rishiga asoslangan.

**Asosiy mavzular**

- **Tasvir asoslari:** piksel, kanallar (RGB), OpenCV bilan ishlov berish.
- **CNN:** konvolyutsiya, filtr (kernel), stride, padding, pooling. Chiqish o'lchami:

$$O = \left\lfloor \frac{N - F + 2P}{S} \right\rfloor + 1$$

- **Arxitekturalar:** LeNet, AlexNet, VGG, ResNet (residual bog'lanish), Inception, MobileNet/EfficientNet (yengil CNN, depthwise separable convolution).
- **Transfer learning:** ImageNet'da o'qitilgan modelni o'z vazifangizga fine-tune qilish.
- **Vazifalar:** klassifikatsiya, object detection (R-CNN oilasi, YOLO, SSD; IoU, NMS, mAP), segmentatsiya (U-Net, Mask R-CNN).
- **Zamonaviy:** Vision Transformer (ViT), CLIP, diffuziya modellari.

**Amaliy topshiriq:** ResNet18 ni o'zingiz yig'gan kichik datasetda (masalan, 3 xil meva rasmlari) transfer learning bilan o'qiting. So'ng YOLO bilan rasmdagi obyektlarni aniqlang.

**Repodagi materiallar:** [`9.1. Deep Learning (CNN).pdf`](../9.1.%20Deep%20Learning%20(CNN).pdf), `9.2. Lightweight CNN.pptx`, [`10.1. Object Detaction.pdf`](../10.1.%20Object%20Detaction.pdf), [`object_detection.ipynb`](../object_detection.ipynb).

**Tashqi resurslar:** Stanford CS231n (bepul ma'ruzalar), Ultralytics YOLO hujjatlari, `torchvision`.

**O'zingizni tekshiring**
1. 32×32×3 kirish, 5×5 filtr, stride 1, padding 0 — chiqish o'lchami? (Javob: 28×28)
2. Nega CNN to'liq bog'langan tarmoqdan rasmlar uchun samaraliroq?
3. IoU nima va NMS nima uchun kerak?

---

## 7. Tabiiy tilni qayta ishlash (NLP)

**Nega kerak:** ChatGPT, tarjimonlar, chatbotlar, matn tahlili — NLP bugungi AI'ning eng tez o'sayotgan yo'nalishi.

**Asosiy mavzular**

- **Matnni tayyorlash:** tokenizatsiya, kichik harfga o'tkazish, stop-so'zlar, stemming va lemmatizatsiya.
- **Klassik vakillik:** Bag of Words, TF-IDF, n-gramlar.

$$\text{TF-IDF}(t, d) = \text{TF}(t, d) \cdot \log\frac{N}{\text{DF}(t)}$$

- **So'z embeddinglari:** Word2Vec (CBOW, Skip-gram), GloVe, FastText.
- **Ketma-ket modellar:** RNN, LSTM, GRU, seq2seq.
- **Attention va Transformer:** self-attention, multi-head attention, positional encoding.

$$\text{Attention}(Q,K,V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

- **Subword tokenizatsiya:** BPE, WordPiece, Unigram, SentencePiece.
- **Oldindan o'qitilgan modellar:** BERT (encoder), GPT (decoder), T5 (encoder-decoder); fine-tuning.
- **LLM'lar:** prompt engineering, RAG, LoRA bilan fine-tuning.

**Amaliy topshiriq:** tvitlar sentiment tahlilini avval TF-IDF + logistik regressiya, so'ng BERT fine-tuning bilan qiling va natijalarni solishtiring. Hugging Face `transformers` kutubxonasidan foydalaning.

**Repodagi materiallar:** [`11.1. Deep Learning (RNN).pdf`](../11.1.%20Deep%20Learning%20(RNN).pdf), [`12. NLP Intro.pdf`](../12.%20NLP%20Intro.pdf), [`12.2. Tokenization_LLMs.pdf`](../12.2.%20Tokenization_LLMs.pdf), [`13. Transformers.pdf`](../13.%20Transformers.pdf), [`13.2. GPT2_Training_Lecture.pdf`](../13.2.%20GPT2_Training_Lecture.pdf), [`NLP codes/`](../NLP%20codes/), imtihon savollari: [`Final_imtihon_NLP_Transformer.md`](../Final_imtihon_NLP_Transformer.md).

**Tashqi resurslar:** Stanford CS224n, Hugging Face NLP Course (bepul), Jay Alammar — "The Illustrated Transformer", Karpathy — "Let's build GPT".

**O'zingizni tekshiring**
1. Nega attention formulasida $\sqrt{d_k}$ ga bo'linadi?
2. LSTM oddiy RNN'dan qaysi muammoni hal qiladi?
3. BERT va GPT o'qitish maqsadi (objective) qanday farq qiladi?

---

## 8. Reinforcement Learning

**Nega kerak:** agent muhit bilan o'zaro ta'sirda mukofot orqali o'rganadi. O'yinlar (AlphaGo), robototexnika va LLM'larni RLHF bilan sozlash shunga asoslangan.

**Asosiy mavzular**

- **Asosiy tushunchalar:** agent, muhit, holat (state), harakat (action), mukofot (reward), siyosat (policy), Markov qaror jarayoni (MDP).
- **Qiymat funksiyalari:** $V(s)$, $Q(s,a)$, Bellman tenglamasi, chegirma koeffitsienti $\gamma$.
- **Exploration vs exploitation:** $\varepsilon$-greedy.
- **Algoritmlar:** dinamik dasturlash, Monte Carlo, TD-learning, Q-learning, SARSA.

$$Q(s,a) \leftarrow Q(s,a) + \alpha\left[r + \gamma \max_{a'} Q(s',a') - Q(s,a)\right]$$

- **Deep RL:** DQN, Policy Gradient (REINFORCE), Actor-Critic, PPO.
- **RLHF:** LLM'larni inson afzalliklari bilan moslashtirish.

**Amaliy topshiriq:** Gymnasium'dagi `FrozenLake` muhitida jadvalli Q-learning yozing, so'ng `CartPole` uchun DQN o'qiting (Stable-Baselines3 bilan).

**Resurslar:** Sutton va Barto — *Reinforcement Learning: An Introduction* (bepul), David Silver RL kursi, Hugging Face Deep RL Course, OpenAI Spinning Up.

**O'zingizni tekshiring**
1. Q-learning nega "off-policy" algoritm hisoblanadi?
2. $\gamma = 0$ va $\gamma = 0.99$ agent xulqiga qanday ta'sir qiladi?
3. Nega faqat exploitation qiladigan agent yomon natija beradi?

---

## 9. AI modellarini optimizatsiya qilish

**Nega kerak:** o'qitilgan model katta va sekin bo'lishi mumkin. Telefonda, brauzerda yoki arzon serverda ishlashi uchun uni kichraytirish va tezlashtirish kerak.

**Asosiy mavzular**

- **Hyperparameter tuning:** Grid/Random Search, Bayes optimizatsiyasi (Optuna).
- **Kvantizatsiya:** FP32 → FP16/INT8/INT4; post-training quantization va quantization-aware training.
- **Pruning:** ahamiyatsiz og'irlik yoki kanallarni olib tashlash.
- **Knowledge distillation:** katta "o'qituvchi" modeldan kichik "o'quvchi" modelga bilim o'tkazish.
- **Samarali arxitekturalar:** MobileNet, EfficientNet, DistilBERT.
- **O'qitishni tezlashtirish:** mixed precision, gradient accumulation, gradient checkpointing.
- **Inference:** ONNX, TensorRT, OpenVINO, TFLite, batching, `torch.compile`.
- **Profiling:** kechikish (latency), o'tkazuvchanlik (throughput), xotira.

**Amaliy topshiriq:** 5-qadamdagi modelni ONNX'ga eksport qiling, INT8 kvantizatsiya qiling va o'lcham, tezlik hamda aniqlikni jadvalda solishtiring.

**Resurslar:** PyTorch Quantization hujjatlari, ONNX Runtime, Optuna, MIT 6.5940 "TinyML and Efficient Deep Learning".

**O'zingizni tekshiring**
1. Kvantizatsiya modelni necha marta kichraytiradi (FP32 → INT8)?
2. Distillation'da "soft labels" nima uchun foydali?
3. Latency va throughput o'rtasidagi kelishuv (trade-off) qanday?

---

## 10. Big Data va taqsimlangan hisoblash

**Nega kerak:** ma'lumot bitta kompyuter xotirasiga sig'maganda yoki model bitta GPU'da o'qitib bo'lmaydigan darajada katta bo'lganda.

**Asosiy mavzular**

- **Tushunchalar:** 5V (Volume, Velocity, Variety, Veracity, Value), batch va stream ishlov berish.
- **Ekotizim:** Hadoop (HDFS, MapReduce), Apache Spark (PySpark, Spark MLlib), Kafka (oqimli ma'lumot), Dask, Ray.
- **Saqlash:** data lake va data warehouse, Parquet formati, BigQuery, Snowflake.
- **Taqsimlangan o'qitish:** data parallelism (PyTorch DDP), model/tensor/pipeline parallelism, DeepSpeed, FSDP.
- **Ma'lumot quvurlari (pipelines):** ETL/ELT, Airflow.

**Amaliy topshiriq:** bir necha GB hajmdagi ochiq datasetni (masalan, NYC Taxi) PySpark bilan tahlil qiling va pandas bilan tezlikni solishtiring.

**Resurslar:** Databricks Community Edition (bepul), *Learning Spark* kitobi, PyTorch Distributed tutoriallari.

**O'zingizni tekshiring**
1. MapReduce'ning map va reduce bosqichlari nima qiladi?
2. Nega Spark Hadoop MapReduce'dan tezroq?
3. Data parallelism va model parallelism farqi?

---

## 11. Cloud va deploy

**Nega kerak:** notebookdagi model hech kimga foyda bermaydi. Uni foydalanuvchilar ishlata oladigan servisga aylantirish kerak.

**Asosiy mavzular**

- **Model saqlash:** `pickle`/`joblib`, `torch.save`, ONNX, `safetensors`.
- **API:** FastAPI yoki Flask bilan REST endpoint.
- **Konteynerlash:** Docker, Docker Compose; masshtablash uchun Kubernetes.
- **Bulut platformalari:** AWS (SageMaker, EC2, S3), Google Cloud (Vertex AI), Azure ML; arzon variantlar — Hugging Face Spaces, Render, Railway.
- **Demo interfeyslar:** Streamlit, Gradio.
- **MLOps:** CI/CD (GitHub Actions), eksperimentlarni kuzatish (MLflow, Weights & Biases), model registry, DVC.
- **Serverless va edge:** AWS Lambda, telefonda TFLite/Core ML.

**Minimal FastAPI servisi**

```python
from fastapi import FastAPI
import joblib

app = FastAPI()
model = joblib.load("model.joblib")

@app.post("/predict")
def predict(features: list[float]):
    return {"prediction": int(model.predict([features])[0])}
```

**Amaliy topshiriq:** 4-qadamdagi eng yaxshi modelni FastAPI'ga o'rang, Dockerfile yozing, Hugging Face Spaces yoki Render'ga joylang va Gradio orqali demo qiling.

**Resurslar:** *Full Stack Deep Learning*, *Made With ML* (Goku Mohandas), DataTalksClub — *MLOps Zoomcamp* (bepul).

**O'zingizni tekshiring**
1. Nega modelni Docker konteynerga joylash foydali?
2. Real-time va batch inference qachon ishlatiladi?
3. MLflow qanday muammoni hal qiladi?

---

## 12. Tushuntiriluvchanlik va AI etikasi

**Nega kerak:** model kredit bermaslik yoki tashxis qo'yish kabi muhim qarorlar qabul qilsa, nega shunday qaror qilganini tushuntira olish va adolatli bo'lishini ta'minlash shart.

**Asosiy mavzular**

- **Explainable AI (XAI):** feature importance, permutation importance, SHAP, LIME, partial dependence plots, CNN uchun Grad-CAM, attention vizualizatsiyasi.
- **Adolatlilik (fairness):** ma'lumotdagi bias manbalari, demographic parity, equalized odds, bias'ni kamaytirish usullari.
- **Maxfiylik:** shaxsiy ma'lumotlarni himoya qilish, differential privacy, federated learning.
- **Xavfsizlik va ishonchlilik:** adversarial hujumlar, prompt injection, gallyutsinatsiyalar.
- **Qonunchilik:** EU AI Act, GDPR; O'zbekistonda shaxsga doir ma'lumotlar to'g'risidagi qonun.
- **Mas'uliyatli amaliyot:** model cards, datasheets for datasets, inson nazorati (human-in-the-loop).

**Amaliy topshiriq:** 4-qadamdagi modelga SHAP qo'llab, eng muhim 10 belgini tushuntiring. Model aniqligini jins yoki yosh guruhlari kesimida solishtirib, bias bor-yo'qligini tekshiring.

**Resurslar:** Christoph Molnar — *Interpretable Machine Learning* (bepul), `shap` va `fairlearn` kutubxonalari, Google — Responsible AI Practices.

**O'zingizni tekshiring**
1. Global va lokal tushuntirish farqi nima?
2. Agar ma'lumotlarda "jins" ustuni olib tashlansa, model bias'dan xalos bo'ladimi? Nega?
3. Adversarial misol nima?

---

## 13. AI'dagi ilg'or mavzular

**Nega kerak:** soha juda tez rivojlanmoqda; zamonaviy tizimlarni tushunish va ilmiy maqolalarni o'qiy olish uchun.

**Asosiy mavzular**

- **Generativ modellar:** autoencoder va VAE, GAN, diffuziya modellari (Stable Diffusion).
- **Katta til modellari:** pretraining, instruction tuning, RLHF/DPO, scaling laws, kontekst oynasi.
- **Parametr-samarali fine-tuning:** LoRA, QLoRA, adapterlar.
- **RAG va agentlar:** vektor bazalar (FAISS, Chroma), embeddinglar, tool use, ko'p agentli tizimlar.
- **Multimodal modellar:** CLIP, rasm+matn, ovoz (Whisper).
- **Self-supervised va contrastive learning:** SimCLR, MAE.
- **Graph Neural Networks:** GCN, GAT.
- **Boshqalar:** meta-learning, few-shot/zero-shot, continual learning, kauzal xulosa.

**Amaliy topshiriq:** o'z hujjatlaringiz (masalan, shu repodagi qo'llanmalar) ustida savol-javob qiluvchi RAG tizimini quring: matnni bo'laklarga ajrating, embedding qiling, vektor bazaga joylang va LLM orqali javob qaytaring.

**Resurslar:** arXiv va Papers with Code, Hugging Face blog, Lilian Weng blogi, "Attention Is All You Need", "Denoising Diffusion Probabilistic Models" maqolalari.

**O'zingizni tekshiring**
1. GAN'da generator va diskriminator qanday raqobatlashadi?
2. LoRA nega to'liq fine-tuning'dan arzon?
3. RAG gallyutsinatsiyani qanday kamaytiradi?

---

## 14. Modelni monitoring qilish va qo'llab-quvvatlash

**Nega kerak:** deploy qilingan model vaqt o'tishi bilan "eskiradi": real dunyo ma'lumotlari o'zgaradi va aniqlik sekin-asta tushadi.

**Asosiy mavzular**

- **Drift turlari:** data drift (kirish taqsimoti o'zgaradi), concept drift ($X$ va $y$ orasidagi bog'liqlik o'zgaradi), label drift.
- **Drift o'lchovlari:** PSI (Population Stability Index), KS-test, KL-divergensiya.
- **Monitoring metrikalari:** model sifati (aniqlik, F1), tizim metrikalari (latency, xatolar, resurs sarfi), biznes metrikalari.
- **Instrumentlar:** Evidently AI, Prometheus + Grafana, WhyLabs, Arize.
- **Qayta o'qitish:** jadval bo'yicha yoki drift aniqlanganda avtomatik retraining.
- **Xavfsiz chiqarish:** A/B test, shadow deployment, canary release, rollback.
- **Logging va versiyalash:** kirish/chiqishlarni yozib borish, model va ma'lumot versiyalari.

**Amaliy topshiriq:** 11-qadamdagi servisga Evidently bilan drift hisobotini qo'shing. Test ma'lumotiga sun'iy siljish kiritib, ogohlantirish ishlashini tekshiring.

**Resurslar:** Chip Huyen — *Designing Machine Learning Systems*, Evidently AI hujjatlari, Google — "Rules of Machine Learning".

**O'zingizni tekshiring**
1. Data drift va concept drift farqini misol bilan tushuntiring.
2. Haqiqiy javoblar (labels) kechikib kelsa, modelni qanday kuzatish mumkin?
3. Shadow deployment nima?

---

## 15. AI'da ixtisoslashuv

**Nega kerak:** hamma narsani chuqur bilish imkonsiz. Poydevorni egallagach, bitta yo'nalishni tanlab, unda chuqur mutaxassis bo'lish kerak.

**Yo'nalishlar va rollar**

| Yo'nalish / rol | Nima qiladi | Asosiy qadamlar |
|---|---|---|
| Machine Learning Engineer | Modellarni ishlab chiqarishga olib chiqadi | 4, 5, 9, 11, 14 |
| Data Scientist | Ma'lumotdan biznes xulosalar chiqaradi | 1, 3, 4, 12 |
| Computer Vision Engineer | Rasm/video tahlili tizimlari | 5, 6, 9 |
| NLP / LLM Engineer | Chatbotlar, RAG, LLM ilovalari | 5, 7, 13 |
| MLOps Engineer | Infratuzilma, CI/CD, monitoring | 10, 11, 14 |
| AI Research Scientist | Yangi usullar ishlab chiqadi, maqola yozadi | 1, 5, 13 |
| Robotics / RL Engineer | Robotlar va avtonom tizimlar | 6, 8 |
| AI Ethics / Governance | Xavfsizlik, adolat, qonunchilik | 12 |

**Sohalar bo'yicha qo'llanish:** tibbiyot (tasvir diagnostikasi), moliya (firibgarlikni aniqlash, skoring), qishloq xo'jaligi (hosil prognozi, sun'iy yo'ldosh tasvirlari), ta'lim, logistika, o'zbek tili uchun NLP.

**Portfolio va karyera**

- GitHub'da 3–5 ta to'liq loyiha (ma'lumot → model → deploy → README).
- Kaggle musobaqalarida qatnashish.
- Blog yoki LinkedIn'da o'rganganlaringizni yozish.
- Ochiq kodli loyihalarga hissa qo'shish (Hugging Face, scikit-learn).
- Har hafta kamida bitta ilmiy maqolani o'qish.
- Sertifikatlar: TensorFlow Developer, AWS ML Specialty, Google Professional ML Engineer.

**Yakuniy loyiha g'oyasi:** o'zbek tilidagi matnlar uchun to'liq tizim — ma'lumot yig'ish, tokenizatsiya, modelni fine-tune qilish, API sifatida deploy, monitoring va SHAP bilan tushuntirish. Bu loyiha 15 qadamning deyarli barchasini qamrab oladi.

---

## Haftalik reja namunasi (birinchi 6 oy)

| Oy | Qadamlar | Natija |
|---|---|---|
| 1 | 1, 2 | NumPy bilan gradient descent, pandas bilan EDA |
| 2 | 2, 3 | Titanic: to'liq preprocessing pipeline |
| 3 | 4 | 5 ta klassik modelni solishtirish loyihasi |
| 4 | 4, 5 | NumPy va PyTorch'da MLP, MNIST 97%+ |
| 5 | 6 | Transfer learning + YOLO loyihasi |
| 6 | 7 | Sentiment tahlili: TF-IDF va BERT taqqoslash |

Shundan keyin 8–15 qadamlarni o'z yo'nalishingizga qarab tanlang: masalan, MLOps uchun 9 → 10 → 11 → 14, LLM muhandisi uchun 7 → 13 → 11 → 12.
