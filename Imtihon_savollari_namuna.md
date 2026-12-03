# Imtihon savollari namunasi — Sun'iy intellekt (SOC4040)

Savollar kurs ma'ruzalari (1.1–10.1), notebooklar va NLP notebooklari (`NLP codes/`) asosida tuzilgan. Ular imtihonda odatda uchraydigan uch turni qamrab oladi: test, hisoblash va nazariy/kod.

**Tavsiya etilgan vaqt:** 145 daqiqa. Avval o'zingiz yeching, keyin oxiridagi **Javoblar kaliti** bilan tekshiring.

| Qism | Tur | Savollar | Ball |
|---|---|---|---|
| A | Test (bitta to'g'ri javob) | 36 | 36 × 1 = 36 |
| B | Hisoblash masalalari | 17 | 17 × 3 = 51 |
| C | Qisqa nazariy javob | 10 | 10 × 2 = 20 |
| D | Kod bilan ishlash | 5 | 5 × 3 = 15 |
| | **Jami** | | **122** |

NLP bo'yicha savollar: A31–A36, B15–B17, C9–C10, D5. Faqat NLP'ni takrorlamoqchi bo'lsangiz, shularni alohida yeching.

---

## A qism. Test savollari

**A1.** AI, ML va DL o'rtasidagi munosabat qaysi?
a) DL ⊃ ML ⊃ AI  b) AI ⊃ ML ⊃ DL  c) ML ⊃ AI ⊃ DL  d) Ular mustaqil sohalar

**A2.** Deep learning portlashini boshlab bergan model (2012) qaysi?
a) Deep Blue  b) AlphaGo  c) AlexNet  d) GPT-2

**A3.** Mijozlarni xarid xulq-atvori bo'yicha guruhlash qaysi o'rganish turiga kiradi?
a) Supervised  b) Unsupervised  c) Reinforcement  d) Semi-supervised

**A4.** LLM'ning "gallyutsinatsiya"si nima?
a) Modelning juda sekin ishlashi
b) Ishonarli, lekin noto'g'ri ma'lumotni ishonch bilan aytishi
c) Tokenizatsiyadagi xato
d) Modelning o'quv ma'lumotini so'zma-so'z takrorlashi

**A5.** Gradient descentda learning rate α juda katta bo'lsa nima bo'ladi?
a) Algoritm juda sekin yaqinlashadi
b) Minimumdan o'tib ketishi va uzoqlashishi (diverge) mumkin
c) Doim global minimumga tushadi
d) Hech qanday ta'siri yo'q

**A6.** Normal tenglamaning gradient descentga nisbatan **kamchiligi** qaysi?
a) α ni tanlash kerak
b) Ko'p iteratsiya kerak
c) Feature'lar soni juda ko'p bo'lsa (XᵀX)⁻¹ ni hisoblash juda sekin
d) Global minimumni topmaydi

**A7.** Polinomial regressiya haqidagi qaysi gap **to'g'ri**?
a) Model parametrlarga nisbatan nochiziqli
b) Model parametrlarga nisbatan chiziqli, nochiziqlilik faqat feature'larda
c) Uni faqat gradient descent bilan yechish mumkin
d) Daraja oshgani sari test xatosi doim kamayadi

**A8.** Sigmoid funksiyaning g(0) qiymati nechaga teng?
a) 0  b) 1  c) 0.5  d) −1

**A9.** Logistik regressiyada `hθ(x) = 0.7` nimani bildiradi?
a) Model 70% hollarda to'g'ri
b) P(y = 1 | x; θ) = 0.7
c) P(y = 0 | x; θ) = 0.7
d) Xato 0.3 ga teng

**A10.** One-vs-All usulida 4 ta sinf uchun nechta binar klassifikator o'qitiladi?
a) 1  b) 2  c) 4  d) 6

**A11.** Regulyarizatsiya parametri λ juda katta bo'lsa model qanday bo'ladi?
a) Overfitting  b) Underfitting  c) O'zgarmaydi  d) Faqat θ₀ kamayadi

**A12.** Saraton skriningida qaysi metrika eng muhim?
a) Precision  b) Recall  c) Accuracy  d) MAE

**A13.** Qaysi regressiya metrikasi target bilan **bir xil birlikda** bo'ladi?
a) MSE  b) R²  c) RMSE  d) Barchasi

**A14.** Naive Bayes'ning asosiy ("naive") farazi qaysi?
a) Sinflar teng taqsimlangan
b) Feature'lar sinf berilganda o'zaro mustaqil
c) Feature'lar normal taqsimlangan
d) Ma'lumotda yo'qolgan qiymat yo'q

**A15.** Naive Bayes'dagi zero-frequency muammosi qanday hal qilinadi?
a) Feature scaling  b) Laplace smoothing  c) PCA  d) Pruning

**A16.** KNN nima uchun "lazy" algoritm deyiladi?
a) U sekin ishlaydi
b) O'qitish paytida model qurmaydi, faqat ma'lumotni saqlaydi
c) Faqat kichik k bilan ishlaydi
d) Gradient descentdan foydalanadi

**A17.** Minkovskiy masofasida p = 1 bo'lsa qaysi masofa hosil bo'ladi?
a) Evklid  b) Manxetten  c) Chebyshev  d) Kosinus

**A18.** CART algoritmi split uchun qaysi o'lchovdan foydalanadi?
a) Entropiya  b) Gini impurity  c) Information gain ratio  d) MSE faqat

**A19.** Ikki sinf teng (50% / 50%) bo'lgan tugunning entropiyasi nechaga teng?
a) 0  b) 0.5  c) 1  d) 2

**A20.** Random Forest'da har bir daraxt qanday farqlanadi?
a) Har biri butun ma'lumotda, barcha feature'lar bilan o'qitiladi
b) Bootstrap namuna va har splitda tasodifiy feature'lar to'plami
c) Har daraxt boshqa loss funksiyasidan foydalanadi
d) Daraxtlar ketma-ket, oldingisining xatosini tuzatadi

**A21.** SVM'da C katta bo'lsa nima bo'ladi?
a) Margin kengayadi, ko'p xatoga ruxsat
b) Margin torayadi, kam xatoga ruxsat
c) Kernel o'zgaradi
d) Support vector'lar yo'qoladi

**A22.** RBF kernelda γ juda katta bo'lsa:
a) Chegara deyarli chiziqli (underfit)
b) Chegara har nuqtani aylanib o'tadi (overfit)
c) Hech qanday ta'sir yo'q
d) Model polinomial kernelga aylanadi

**A23.** Data leakage'ning oldini olish uchun `StandardScaler` qanday ishlatiladi?
a) Butun ma'lumotda `fit`, keyin bo'lish
b) Train'da `fit`, train va test'da `transform`
c) Test'da `fit`, train'da `transform`
d) Train va test'da alohida `fit_transform`

**A24.** Outlier'lar ko'p bo'lgan feature uchun qaysi scaler eng mos?
a) MinMaxScaler  b) StandardScaler  c) RobustScaler  d) LabelEncoder

**A25.** "Yuqori daromadlilar daromadini yashiradi" — bu qaysi yo'qolgan qiymat mexanizmi?
a) MCAR  b) MAR  c) MNAR  d) Bu yo'qolgan qiymat emas

**A26.** K-Means++ keyingi centroidni qanday tanlaydi?
a) Tasodifiy, teng ehtimollik bilan
b) Eng yaqin centroidgacha masofa kvadrati D(x)² ga proporsional ehtimollik bilan
c) Eng uzoq nuqtani deterministik ravishda
d) Klaster o'rtachasini

**A27.** PCA'dagi birinchi bosh komponenta (PC1) bu:
a) Eng kichik dispersiya yo'nalishi
b) Eng katta dispersiya yo'nalishi
c) Eng muhim boshlang'ich feature
d) Target bilan eng korrelyatsiyali yo'nalish

**A28.** Nima uchun neyron tarmoqda nochiziqli aktivatsiya funksiyasi kerak?
a) O'qitishni tezlashtirish uchun
b) Usiz qatlamlar zanjiri bitta chiziqli funksiyaga teng bo'lib qoladi
c) Overfittingni yo'qotish uchun
d) Parametrlar sonini kamaytirish uchun

**A29.** Max pooling qatlamida nechta o'rganiladigan parametr bor?
a) F² ta  b) F²·C ta  c) 0 ta  d) Faqat bias

**A30.** Quyidagilardan qaysi biri **one-stage** detektor?
a) Faster R-CNN  b) Mask R-CNN  c) YOLO  d) R-CNN

**A31.** WordPiece tokenizatori o'qitishda qaysi juftlikni birlashtiradi?
a) Eng ko'p uchraydigan qo'shni juftlikni
b) count(ab) / (count(a) · count(b)) balli eng yuqori juftlikni
c) Olib tashlanganda korpus yo'qotishini eng kam oshiradigan juftlikni
d) Tasodifiy juftlikni

**A32.** Nima uchun byte-level BPE (GPT-2) da `[UNK]` token kerak emas?
a) Lug'ati juda katta (1 mln token)
b) Boshlang'ich lug'at 256 baytdan iborat, har qanday matn baytlar ketma-ketligi
c) Noma'lum so'zlar matndan o'chiriladi
d) Viterbi algoritmi noma'lum so'zni eng yaqin so'zga almashtiradi

**A33.** Unigram LM tokenizatori qanday o'qitiladi?
a) Kichik lug'atdan boshlab juftliklarni birlashtirib o'stiriladi
b) Katta lug'atdan boshlab yo'qotishni eng kam oshiradigan tokenlar olib tashlanadi
c) Matn faqat bo'shliqlar bo'yicha bo'linadi
d) BERT modeli yordamida

**A34.** SentencePiece'dagi `▁` (U+2581) belgisi nimani bildiradi?
a) So'z ichidagi davom bo'lagini (`##` kabi)
b) Bo'shliqni, ya'ni yangi so'z boshini
c) Noma'lum belgini
d) Gap oxirini

**A35.** Porter stemmer `studies` so'zini nimaga aylantiradi?
a) study  b) studi  c) studies  d) stud

**A36.** Klassik IDF = log(N / df(t)) bo'lsa, korpusdagi **barcha** hujjatlarda uchraydigan so'zning IDF qiymati:
a) 1  b) 0  c) N  d) cheksiz

---

## B qism. Hisoblash masalalari

**B1. Gradient descent (bir qadam).** Ma'lumot: (1, 2), (2, 4), (3, 6). Gipoteza `hθ(x) = θ₀ + θ₁x`, boshlang'ich θ₀ = θ₁ = 0, α = 0.1.
a) Boshlang'ich J(θ₀, θ₁) ni hisoblang.
b) Bitta iteratsiyadan keyingi θ₀ va θ₁ ni toping.

**B2. Cost funksiyasi.** `hθ(x) = θ₁x`, ma'lumot (1,1), (2,2), (3,3). J(0.5) va J(1) ni hisoblang. Qaysi θ₁ optimal?

**B3. Logistik regressiya.** θ = [−3, 1, 1] (θ₀, θ₁, θ₂).
a) Qaror chegarasi tenglamasini yozing.
b) x = (2, 2) nuqta uchun hθ(x) ni hisoblang va sinfni aniqlang.
c) x = (1, 1) qaysi sinfga tegishli?

**B4. BCE loss.** Bitta misol uchun haqiqiy y = 1, model ŷ = 0.8 bersa loss qancha? ŷ = 0.2 bo'lsachi? Natijani izohlang.

**B5. Confusion matrix.** Test to'plamida: TP = 30, FP = 10, FN = 20, TN = 40. Accuracy, Precision, Recall va F1 ni hisoblang.

**B6. Regressiya metrikalari.** y = [3, 5, 2, 7], ŷ = [2, 5, 4, 8]. MSE, RMSE, MAE va R² ni toping.

**B7. Naive Bayes (slayddagi uy vazifasi).** Do'kon misolidagi likelihood jadvallaridan foydalanib, **Day = Weekday, Discount = No, Free Delivery = Yes** bo'lganda mijoz xarid qilmaslik ehtimolini toping. Mijoz xarid qiladimi?
(Jadval: P(Weekday|Yes) = 4/10, P(Weekday|No) = 1/5; P(Disc = No|Yes) = 2/10, P(Disc = No|No) = 3/5; P(FD = Yes|Yes) = 9/10, P(FD = Yes|No) = 2/5; P(Yes) = 10/15, P(No) = 5/15.)

**B8. KNN.** Iris misolida yangi nuqta (5.2, 3.1). Masofalar va sinflar:

| Masofa | 0.22 | 0.36 | 0.608 | 0.67 | 0.707 | 0.82 | 0.89 | 0.94 |
|---|---|---|---|---|---|---|---|---|
| Sinf | Setosa | Setosa | Setosa | Virginica | Setosa | Setosa | Versicolor | Versicolor |

a) k = 3 va k = 5 bo'lganda bashorat qanday?
b) (5.2, 3.1) dan (5.8, 2.8) gacha Evklid va Manxetten masofalarini hisoblang.

**B9. Entropiya va Information Gain.**
a) Ota tugun: 8 Yes / 4 No. Uning entropiyasi qancha?
b) Split: chap 5 Yes / 2 No, o'ng 3 Yes / 2 No. Information gain ni hisoblang. Bu yaxshi splitmi?
c) Play Tennis (9 Yes / 5 No) uchun IG(Outlook) = 0.247, IG(Humidity) = 0.152, IG(Wind) = 0.048. Qaysi atribut root bo'ladi va nima uchun?

**B10. SVM.** Gipertekislik: w = (2, 1), b = −4.
a) (3, 1) va (1, 1) nuqtalar qaysi tomonda? Ulardan qaysi biri margin chizig'ida yotadi?
b) Margin kengligini hisoblang.

**B11. CNN o'lchamlari va parametrlari.**
a) Kirish 227×227×3, 96 ta 11×11 filtr, stride 4, padding 0. Chiqish o'lchami va parametrlar soni (bias bilan) qancha?
b) Keyin 3×3, stride 2 max pooling. Chiqish o'lchami va parametrlar soni?
c) 32×32×3 kirish, 10 ta 5×5 filtr, stride 1, padding 2 — chiqish va parametrlar?
d) 7×7 kirishga 3×3 filtrni stride 3 bilan qo'llash mumkinmi? Nega?
e) 3×3, 64 → 128 kanal uchun standart conv va depthwise separable conv parametrlarini (bias'siz) solishtiring.

**B12. Pooling.** 4×4 matritsa:
```
2 8 1 3
4 6 0 5
7 1 9 2
3 3 4 8
```
2×2, stride 2 bilan max pooling va average pooling natijalarini toping.

**B13. IoU va NMS.**
a) A quti: (0,0)–(4,4), B quti: (2,2)–(6,6) (yuqori chap – pastki o'ng). IoU ni toping. IoU ≥ 0.5 mezoniga ko'ra B to'g'ri aniqlanganmi?
b) Bir obyekt uchun uchta quti: Pc = 0.9, 0.8, 0.7. IoU(0.9; 0.8) = 0.7, IoU(0.9; 0.7) = 0.1. NMS (IoU chegarasi 0.5) dan keyin qaysi qutilar qoladi?
c) YOLO: grid 13×13, 5 ta anchor, 20 ta sinf. Chiqish tenzori o'lchami?

**B14. Masshtablash, outlier, K-Means, PCA.**
a) x = [10, 20, 30, 40, 50]. x = 30 uchun Min-Max qiymati, x = 50 uchun Z-score (populyatsiya std) va Robust scaling (Q1 = 20, Q3 = 40) qiymatini toping.
b) Q1 = 10, Q3 = 20. IQR chegaralarini toping. {−8, 0, 34, 40} dan qaysilari outlier?
c) Nuqtalar (1,1), (2,1), (8,8), (9,8); boshlang'ich centroidlar (1,1) va (9,8). Bir iteratsiyadan keyingi centroidlar va SSE?
d) PCA misolida (X = [(4,11), (8,4), (13,5), (7,14)]) xos qiymatlar λ₁ ≈ 30.38, λ₂ ≈ 6.62. PC1 dispersiyaning necha foizini tushuntiradi?

**B15. BPE va WordPiece.** Korpus (so'z: chastota): `hug`: 10, `pug`: 5, `pun`: 12, `bun`: 4, `hugs`: 5. So'zlar belgilarga bo'lingan, bo'shliq belgisi ishlatilmaydi.
a) Belgi darajasidagi BPE: birinchi **uchta** merge'ni va ularning sonini toping.
b) WordPiece (`hug` → `h ##u ##g`): birinchi iteratsiyadagi barcha juftliklar ballini hisoblang. Qaysi juftlik birlashtiriladi? BPE tanlovidan farqi nimada?
c) WordPiece lug'ati: `b, h, p, ##g, ##n, ##s, ##u, ##gs, hu, hug`. Greedy longest-match bilan `hugs`, `bugs`, `mug` so'zlarini tokenlang.

**B16. BoW va TF-IDF.** Uch hujjat: d1 = "good movie", d2 = "bad movie", d3 = "good good plot". Lug'at tartibi: [bad, good, movie, plot].
a) Har hujjatning Bag of Words vektorini yozing.
b) Har so'z uchun IDF = ln(N / df) ni hisoblang.
c) d3 ning TF-IDF vektorini (TF = xom son) toping. d3 da qaysi so'z eng katta vaznga ega va nega?

**B17. Unigram LM, Viterbi.** Token ehtimolliklari: h 0.05, u 0.20, g 0.10, s 0.10, hu 0.05, ug 0.15, gs 0.05, hug 0.10 (ln ishlating).
a) `hugs` ning barcha 6 ta segmentatsiyasi ehtimolini toping. Eng yaxshisi qaysi, uning −ln P qiymati?
b) Korpus: `hugs` × 4, `hug` × 6. Korpus yo'qotishi L = Σ chastota · (−ln P(x*)) ni hisoblang.
c) `hug` tokeni lug'atdan olib tashlansa (qolgan ehtimolliklar o'zgarmaydi deb oling), yangi eng yaxshi segmentatsiyalar va L qancha oshadi? Bu son Unigram o'qitishida nima uchun kerak?

---

## C qism. Qisqa nazariy savollar (2–5 gap)

**C1.** Overfitting va underfitting'ni bias/variance nuqtai nazaridan tushuntiring. Har biriga qarshi ikkitadan usul ayting.

**C2.** Logistik regressiya va SVM ikkalasi ham ajratuvchi gipertekislik topadi. Ularning asosiy farqi nimada?

**C3.** Kernel trick nima va u nima uchun hisoblash jihatidan foydali? Polinomial va RBF kernelni solishtiring.

**C4.** Firibgarlik ma'lumotida 99.8% normal, 0.2% firibgarlik bor. Nima uchun accuracy yomon metrika? Qaysi metrikalar va qaysi usullar (kamida ikkita) yordam beradi? SMOTE qayerda qo'llanadi?

**C5.** Label encoding va one-hot encoding'ning farqi. Qachon label encoding xato natija beradi? Yuzlab kategoriyali ustun uchun nima tavsiya etiladi?

**C6.** K-Means algoritmining qadamlarini yozing. Uning uchta asosiy muammosi va ularning yechimlarini ayting.

**C7.** Backpropagation'da zanjir qoidasi qanday ishlatiladi? ∂L/∂w₁₁ ni 2–2–1 tarmoq uchun zanjir ko'rinishida yozing.

**C8.** Two-stage va one-stage detektorlarni solishtiring (har biriga misol, afzallik, kamchilik). Anchor box nima va nima uchun kerak?

**C9.** BPE, WordPiece va Unigram LM tokenizatorlarini solishtiring: o'qitish yo'nalishi, tanlash mezoni va yangi matnni tokenlash (inference) usuli. SentencePiece ular bilan qanday bog'liq?

**C10.** Tvit sentiment notebookida bitta Logistic Regression one-hot vektorlar bilan **99.7%**, TF-IDF bilan esa **75.7%** accuracy oldi. Bu farqning asosiy sababi nima? Undan qanday xulosa chiqarish kerak?

---

## D qism. Kod bilan ishlash

**D1.** Chiziqli regressiya uchun vektorli gradient descentning bo'sh joylarini to'ldiring:
```python
m = len(X_fin)
theta = np.zeros((4, 1))
for it in range(iterations):
    h_x   = ______________________
    error = h_x - y
    loss  = ______________________          # J(θ)
    theta = theta - learning_rate * ______________________ / m
```

**D2.** Quyidagi kodda **ikkita** jiddiy xato bor. Toping va tuzating.
```python
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
X_res, y_res = SMOTE().fit_resample(X, y)
X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.fit_transform(X_test)
```

**D3.** Quyidagi K-Means siklida nima yetishmayapti? Yetishmagan qatorni yozing.
```python
for iteration in range(max_iters):
    distances   = np.linalg.norm(X[:, np.newaxis] - centroids, axis=2)
    cluster_idx = np.argmin(distances, axis=1)
    cost        = np.sum((X - centroids[cluster_idx]) ** 2)
    # ???
```

**D4.** Quyidagi PyTorch modeli binar tasnif uchun. Kodni o'qing va savollarga javob bering:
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
a) Modelda nechta o'rganiladigan parametr bor?
b) Qaysi loss funksiyasi mos: `nn.MSELoss` yoki `nn.BCELoss`? Nega?
c) O'qitish siklidagi to'rtta asosiy qadamni (PyTorch funksiyalari bilan) yozing.
d) Bashorat paytida `model.eval()` va `torch.no_grad()` nima uchun ishlatiladi?

**D5.** Tvit sentiment tasnifi uchun kod:
```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier
vec = TfidfVectorizer(lowercase=True, stop_words='english')
X = vec.fit_transform(tweets)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
model = KNeighborsClassifier().fit(X_train, y_train)
```
a) Kodda data leakage bor. Qayerda va qanday tuzatiladi?
b) KNN taxminan 0.52 accuracy berdi (deyarli tasodifiy). Nega? Qaysi model mosroq?
c) `TweetTokenizer(preserve_case=False, strip_handles=True, reduce_len=True)` uchta parametrining har biri nima qiladi?
d) Tvitdagi havolalarni (`http://...` yoki `https://...`) o'chiradigan `re.sub` qatorini yozing.

---
---

# JAVOBLAR KALITI

## A qism

| № | Javob | Izoh |
|---|---|---|
| A1 | b | AI eng keng, ML uning qismi, DL esa ML ning qismi |
| A2 | c | AlexNet (Krizhevsky, Sutskever, Hinton, 2012) |
| A3 | b | Belgilar (label) yo'q — klasterlash |
| A4 | b | LLM ishonarli matnni bashorat qiladi, faktlarni "bilmaydi" |
| A5 | b | Kichik α — sekin, katta α — overshoot/diverge |
| A6 | c | (XᵀX)⁻¹ ni hisoblash ≈ O(n³) |
| A7 | b | `w₁x + w₂x² + …` — w ga nisbatan chiziqli |
| A8 | c | 1/(1 + e⁰) = 0.5 |
| A9 | b | hθ(x) — y = 1 ehtimolining bahosi |
| A10 | c | Har sinf uchun bittadan |
| A11 | b | θ'lar juda kichrayadi, model soddalashib qoladi |
| A12 | b | FN (kasallikni o'tkazib yuborish) juda xavfli |
| A13 | c | RMSE = √MSE |
| A14 | b | Sinf berilganda shartli mustaqillik |
| A15 | b | Laplace (add-one) smoothing |
| A16 | b | Hisob-kitob faqat bashorat paytida |
| A17 | b | p = 1 → Manxetten, p = 2 → Evklid |
| A18 | b | ID3 — entropiya, CART — Gini |
| A19 | c | −0.5·log₂0.5 − 0.5·log₂0.5 = 1 |
| A20 | b | Bagging + tasodifiy feature'lar. (d) — bu boosting |
| A21 | b | Buzilishlar qattiq jazolanadi → tor margin |
| A22 | b | Har nuqta "orol", deyarli hamma nuqta support vector |
| A23 | b | Oltin qoida: fit — faqat train |
| A24 | c | Median va IQR outlier'larga chidamli |
| A25 | c | Yo'qolish qiymatning o'ziga bog'liq |
| A26 | b | P(x) ∝ D(x)² |
| A27 | b | Maksimal dispersiya = maksimal axborot |
| A28 | b | Chiziqli funksiyalar kompozitsiyasi — chiziqli funksiya |
| A29 | c | Pooling faqat max/o'rtacha oladi |
| A30 | c | YOLO, SSD, RetinaNet — one-stage |
| A31 | b | (a) — BPE, (c) — Unigram |
| A32 | b | 256 bayt hamma narsani qoplaydi; `é` ham `Ã ©` bo'lib kodlanadi |
| A33 | b | Unigram lug'atni kichraytiradi (pruning) |
| A34 | b | Bo'shliq ko'rinadigan belgiga aylanadi, shuning uchun dekodlash yo'qotishsiz |
| A35 | b | Stemming haqiqiy so'z bermasligi mumkin; lemmatizatsiya `study` beradi |
| A36 | b | log(N/N) = log 1 = 0 |

## B qism

**B1.**
a) h = 0 → J = 1/(2·3)·(4 + 16 + 36) = 56/6 ≈ **9.33**
b) ∂J/∂θ₀ = (1/3)(−2 − 4 − 6) = −4; ∂J/∂θ₁ = (1/3)(−2 − 8 − 18) = −9.33
θ₀ = 0 − 0.1·(−4) = **0.4**; θ₁ = 0 − 0.1·(−9.33) = **0.933** (ikkalasi bir vaqtda yangilanadi).

**B2.** J(0.5) = 1/6·(0.25 + 1 + 2.25) = **0.583**; J(1) = **0**. Optimal θ₁ = 1 (chiziq barcha nuqtalardan o'tadi).

**B3.**
a) −3 + x₁ + x₂ = 0 ⇔ **x₁ + x₂ = 3**
b) z = −3 + 2 + 2 = 1 → hθ = 1/(1 + e⁻¹) ≈ **0.731** ≥ 0.5 → **y = 1**
c) z = −3 + 1 + 1 = −1 < 0 → hθ ≈ 0.269 → **y = 0**

**B4.** ŷ = 0.8: L = −ln(0.8) ≈ **0.223**; ŷ = 0.2: L = −ln(0.2) ≈ **1.609**. Model to'g'ri sinfga past ehtimollik bersa, loss keskin oshadi (ŷ → 0 da L → ∞).

**B5.** Accuracy = 70/100 = **0.70**; Precision = 30/40 = **0.75**; Recall = 30/50 = **0.60**; F1 = 2·0.75·0.6/1.35 ≈ **0.667**.

**B6.** Xatolar: 1, 0, −2, −1.
MSE = (1 + 0 + 4 + 1)/4 = **1.5**; RMSE ≈ **1.225**; MAE = 4/4 = **1.0**.
ȳ = 4.25; SS_tot = 1.5625 + 0.5625 + 5.0625 + 7.5625 = 14.75; SS_res = 6 → R² = 1 − 6/14.75 ≈ **0.593**.

**B7.** Maxraj (P(B)) ikkala sinfda bir xil bo'lgani uchun suratlarni solishtirib normallashtirish yetarli:
- No: (1/5)·(3/5)·(2/5)·(5/15) = **0.016**
- Yes: (4/10)·(2/10)·(9/10)·(10/15) = **0.048**
- P(No | B) = 0.016/(0.016 + 0.048) = **0.25 (25%)**, P(Yes | B) = **75%** → mijoz **xarid qiladi**.

**B8.**
a) k = 3: Setosa, Setosa, Setosa → **Setosa**. k = 5: 4 ta Setosa + 1 ta Virginica → **Setosa**.
b) Evklid: √(0.6² + 0.3²) = √0.45 ≈ **0.671**; Manxetten: 0.6 + 0.3 = **0.9**.

**B9.**
a) E = −(8/12)log₂(8/12) − (4/12)log₂(4/12) ≈ **0.918**
b) E(chap: 5/2) ≈ 0.863; E(o'ng: 3/2) ≈ 0.971.
IG = 0.918 − (7/12·0.863 + 5/12·0.971) = 0.918 − 0.908 ≈ **0.010** — juda kichik, ya'ni split noaniqlikni deyarli kamaytirmaydi (yomon split).
c) **Outlook** — eng katta IG (0.247), ya'ni u noaniqlikni eng ko'p kamaytiradi. Overcast tarmog'i toza (hammasi Yes) barg bo'ladi.

**B10.**
a) (3, 1): 2·3 + 1 − 4 = **3** ≥ 1 → musbat sinf, margin'dan tashqarida. (1, 1): 2 + 1 − 4 = **−1** → manfiy sinf, aynan `w·x + b = −1` margin chizig'ida, ya'ni **support vector**.
b) Margin = 2/‖w‖ = 2/√5 ≈ **0.894**.

**B11.**
a) (227 − 11 + 0)/4 + 1 = **55** → **55×55×96**; parametrlar = 11·11·3·96 + 96 = **34 944**
b) (55 − 3)/2 + 1 = 27 → **27×27×96**; parametrlar **0**
c) (32 + 4 − 5)/1 + 1 = 32 → **32×32×10**; parametrlar = (5·5·3 + 1)·10 = **760**
d) **Yo'q**: (7 − 3)/3 + 1 = 2.33 — butun son emas, filtr sig'maydi (padding kerak).
e) Standart: 3·3·64·128 = **73 728**; depthwise separable: 3·3·64 + 64·128 = 576 + 8 192 = **8 768** (≈ 8.4 marta kam).

**B12.**
Max pooling: `[[8, 5], [7, 9]]`
Average pooling: `[[(2+8+4+6)/4, (1+3+0+5)/4], [(7+1+3+3)/4, (9+2+4+8)/4]] = [[5, 2.25], [3.5, 5.75]]`

**B13.**
a) Kesishma: (2,2)–(4,4) → 2×2 = 4. Birlashma: 16 + 16 − 4 = 28. IoU = 4/28 ≈ **0.143** < 0.5 → **to'g'ri emas**.
b) Eng katta Pc = 0.9 olinadi. 0.8 bilan IoU = 0.7 ≥ 0.5 → tashlanadi. 0.7 bilan IoU = 0.1 < 0.5 → qoladi (ehtimol boshqa obyekt). Natija: **0.9 va 0.7**.
c) 13 × 13 × 5 × (5 + 20) = **13×13×5×25** (yoki 13×13×125).

**B14.**
a) Min-Max: (30 − 10)/(50 − 10) = **0.5**. σ = √((400 + 100 + 0 + 100 + 400)/5) = √200 ≈ 14.14 → z = (50 − 30)/14.14 ≈ **1.414**. Robust: (50 − 30)/(40 − 20) = **1.0**.
b) IQR = 10; chegaralar [10 − 15, 20 + 15] = **[−5, 35]**. Outlier'lar: **−8 va 40**.
c) (1,1), (2,1) → 1-klaster; (8,8), (9,8) → 2-klaster. Yangi centroidlar: **(1.5, 1)** va **(8.5, 8)**. SSE = 4·0.5² = **1.0**.
d) 30.38/(30.38 + 6.62) = 30.38/37 ≈ **82.1%**.

**B15.**
a) Juftliklar: u+g = 10 + 5 + 5 = 20, p+u = 17, u+n = 16, h+u = 15, g+s = 5, b+u = 4.
1-merge: **u + g → ug (20)**. Endi: u+n = 16, h+ug = 15, p+u = 12 (faqat `pun`), p+ug = 5, ug+s = 5.
2-merge: **u + n → un (16)**. Endi: h+ug = 15, p+un = 12, b+un = 4, p+ug = 5.
3-merge: **h + ug → hug (15)**.
b) Birliklar soni: h 15, p 17, b 4, ##u 36, ##g 20, ##n 16, ##s 5.
h+##u = 15/(15·36) = 0.0278; p+##u = 17/(17·36) = 0.0278; b+##u = 4/(4·36) = 0.0278; ##u+##g = 20/(36·20) = 0.0278; ##u+##n = 16/(36·16) = 0.0278; **##g+##s = 5/(20·5) = 0.05** → **##gs** birlashtiriladi.
BPE eng ko'p juftlikni (u+g, 20) tanlaydi; WordPiece esa qismlari alohida kam uchraydigan juftlikni tanlaydi: `##s` faqat `##g` dan keyin keladi.
c) `hugs` → `hug` (eng uzun prefiks), qolgan `s` → **[hug, ##s]**. `bugs` → `b`, keyin `##ugs` va `##ug` yo'q → `##u`, keyin `##gs` → **[b, ##u, ##gs]**. `mug` → `m` lug'atda yo'q → **[UNK]** (butun so'z).

**B16.**
a) d1 = [0, 1, 1, 0], d2 = [1, 0, 1, 0], d3 = [0, 2, 0, 1].
b) N = 3. df: bad 1, good 2, movie 2, plot 1. IDF: bad = ln 3 ≈ **1.099**, good = ln 1.5 ≈ **0.405**, movie ≈ **0.405**, plot ≈ **1.099**.
c) d3 = [0, 2·0.405, 0, 1·1.099] = **[0, 0.811, 0, 1.099]**. `good` ikki marta kelsa ham, `plot` kattaroq vazn oladi: u faqat bitta hujjatda bor, ya'ni d3 ni boshqalardan yaxshiroq ajratadi.

**B17.**
a) hug|s = 0.10·0.10 = **0.01** (−ln = **4.605**, eng yaxshi); hu|gs = 0.0025; h|ug|s = 0.00075; h|u|gs = 0.0005; hu|g|s = 0.0005; h|u|g|s = 0.0001.
b) `hug` → `hug`, −ln 0.10 = 2.303. L = 4·4.605 + 6·2.303 = 18.42 + 13.82 ≈ **32.24**.
c) `hugs` → hu|gs (−ln 0.0025 = 5.991); `hug` → h|ug (−ln 0.0075 = 4.893). L = 4·5.991 + 6·4.893 ≈ 23.97 + 29.36 = **53.32**, ya'ni **≈ 21.09** ga oshadi. Bu tokenning **balli**: Unigram har iteratsiyada balli eng kichik tokenlarni olib tashlaydi. `hug` balli katta, demak u lug'atda qoladi.

## C qism (namuna javoblar)

**C1.** Underfitting — **yuqori bias**: model juda sodda, train'da ham, test'da ham yomon. Yechim: murakkabroq model / ko'proq feature (polinom darajasini oshirish), λ ni kamaytirish. Overfitting — **yuqori variance**: train'da a'lo, yangi ma'lumotda yomon. Yechim: regulyarizatsiya (L1/L2), feature sonini kamaytirish, ko'proq ma'lumot / augmentatsiya, daraxtni pruning, KNN da k ni oshirish, Random Forest.

**C2.** Logistik regressiya **ehtimollik** yondashuvi: log-loss'ni minimallashtiradi, barcha nuqtalardan foydalanadi va P(y=1|x) beradi. SVM **geometrik, margin'ga asoslangan**: chegaradan eng yaqin nuqtalargacha masofani (margin) maksimallashtiradi, faqat support vector'larga bog'liq va kernel orqali nochiziqli chegaralar quradi.

**C3.** Ma'lumotni yuqori o'lchamli fazoga (φ) o'tkazganda chiziqli ajraladigan bo'lib qolishi mumkin. SVM dual'i faqat skalyar ko'paytmalarni talab qiladi, shuning uchun φ ni aniq hisoblamay `K(x, z) = φ(x)ᵀφ(z)` dan foydalaniladi — bir skalyar ko'paytma va daraja yetadi. Polinomial `(γxᵀz + r)ᵈ` — chekli o'lchamli, global shakllar (aylana, XOR); katta d da beqaror. RBF `exp(−γ‖x − z‖²)` — cheksiz o'lchamli, lokal o'xshashlik, universal tanlov, lekin γ ga va scaling'ga sezgir.

**C4.** "Doim normal" degan model 99.8% accuracy oladi, lekin bitta firibgarlikni ham topmaydi. Precision, recall, F1, PR-AUC ishlatiladi. Usullar: SMOTE / ADASYN / Borderline-SMOTE, `class_weight='balanced'`, focal loss, stratified split. **SMOTE faqat train ma'lumotga**, train/test bo'linganidan keyin qo'llanadi.

**C5.** Label encoding har kategoriyaga butun son beradi (0, 1, 2) — faqat **tartibli** kategoriyalar (small < medium < large) uchun to'g'ri. Tartibsiz kategoriyaga (shaharlar) qo'llansa, model soxta tartib/masofani "o'rganadi" (Bukhara = 2 > Tashkent = 0). One-hot har kategoriyaga alohida 0/1 ustun yaratadi. Yuzlab kategoriya uchun one-hot o'lchamni portlatadi, shuning uchun **target encoding** yoki NN ichida **entity embeddings** tavsiya etiladi.

**C6.** (1) K ta boshlang'ich centroid tanlash; (2) har nuqtani eng yaqin centroidga biriktirish; (3) centroidlarni klaster o'rtachasi qilib yangilash; (4) yaqinlashguncha 2–3 ni takrorlash. Muammolar: K ni tanlash → **elbow** usuli; tasodifiy initsializatsiya → **K-Means++**; outlier'larga sezgirlik → oldindan outlier'larni olib tashlash / robust variant; har xil o'lcham/zichlikdagi klasterlar → K ni oshirish yoki boshqa algoritm.

**C7.** Loss chiqishga, chiqish yashirin aktivatsiyalarga, aktivatsiyalar esa og'irliklarga bog'liq, shuning uchun hosilalar ko'paytiriladi va xato chiqishdan orqaga qarab tarqatiladi:
`∂L/∂w₁₁ = ∂L/∂ŷ · ∂ŷ/∂a₁ · ∂a₁/∂w₁₁`, bunda `∂L/∂ŷ = 2(ŷ − y)` (MSE uchun). Keyin barcha og'irliklar `w := w − α·∂L/∂w` bilan yangilanadi.

**C8.** Two-stage (R-CNN, Fast/Faster R-CNN, Mask R-CNN): avval region proposal, keyin tasnif + qutini aniqlashtirish; aniqroq, kichik obyektlarda yaxshi, lekin sekin. One-stage (YOLO, SSD, RetinaNet): bir o'tishda sinf + quti; real vaqtda tez, tarixan biroz kam aniq. **Anchor box** — oldindan belgilangan o'lcham va aspect ratio'li quti (o'qitishda o'rganilmaydi); model undan offset/masshtabni bashorat qiladi. Bu turli shakl/o'lchamdagi obyektlarni va bitta katakdagi bir nechta obyektni aniqlashni osonlashtiradi.

**C9.** **BPE**: belgilardan (GPT-2 da 256 baytdan) boshlab, eng ko'p uchraydigan qo'shni juftlikni birlashtirib lug'atni o'stiradi; inference'da merge'lar o'rganilgan tartibda qo'llanadi. **WordPiece** (BERT): xuddi shunday o'stiradi, lekin juftlikni count(ab)/(count(a)·count(b)) balli bo'yicha tanlaydi; so'z ichidagi bo'laklar `##` bilan belgilanadi; inference'da faqat lug'at saqlanadi va **greedy longest-match** ishlatiladi, mos kelmasa so'z `[UNK]`. **Unigram LM**: katta lug'atdan boshlab, olib tashlanganda korpus yo'qotishini eng kam oshiradigan tokenlarni o'chirib lug'atni kichraytiradi; inference'da **Viterbi** eng ehtimolli segmentatsiyani topadi (o'qitishda P(x)^α bo'yicha sampling — subword regularization). **SentencePiece** — alohida algoritm emas, BPE yoki Unigram'ni xom matnda ishlatadigan toolkit: NFKC, bo'shliq → `▁`, yo'qotishsiz dekodlash, byte fallback.

**C10.** Dataset emotikonlar bo'yicha belgilangan: ijobiy tvitlarda `:)`, salbiylarda `:(` bor. One-hot uchun ishlatilgan tokenizator qavslarni token sifatida saqlaydi, model esa amalda faqat qavsga qarab javob beradi. `TfidfVectorizer`ning standart `token_pattern` i tinish belgilarini tashlab yuboradi, shuning uchun TF-IDF modeli haqiqiy so'zlardan o'rganishga majbur — bu qiyinroq vazifa. Xulosa: natijadagi farq encoding usulidan emas, **tokenizator nima saqlab qolganidan** kelib chiqyapti. Yorliq bilan bevosita bog'liq belgilarni (label leakage) tekshirish, usullarni bir xil tokenizatsiya bilan solishtirish kerak.

## D qism

**D1.**
```python
h_x   = np.dot(X_fin, theta)                 # yoki X_fin @ theta
loss  = np.sum(error ** 2) / (2 * m)
theta = theta - learning_rate * np.dot(X_fin.T, error) / m
```

**D2.**
1. **SMOTE bo'lishdan oldin butun ma'lumotga qo'llangan** → sintetik nuqtalar test'ga tushadi (leakage, test realistik emas). Tuzatish: avval `train_test_split`, keyin faqat `SMOTE().fit_resample(X_train, y_train)`.
2. **Scaler test'da qayta `fit` qilingan.** Tuzatish: `X_test = scaler.transform(X_test)`.
(Qo'shimcha: balanssiz ma'lumotda `stratify=y` qo'shish yaxshi amaliyot.)

**D3.** Centroidlarni yangilash qadami yetishmayapti:
```python
centroids = np.array([X[cluster_idx == k].mean(axis=0) for k in range(K)])
```
(Ixtiyoriy: agar centroidlar o'zgarmasa, `break` bilan siklni to'xtatish.)

**D4.**
a) Linear(2, 10): 2·10 + 10 = 30; Linear(10, 1): 10 + 1 = 11 → jami **41**.
b) **`nn.BCELoss`** — chiqish sigmoid orqali 0..1 ehtimollik, binar tasnif uchun cross-entropy mos (MSE regressiya uchun).
c)
```python
optimizer.zero_grad()            # gradientlarni nollash
loss = criterion(model(X), y)    # forward + loss
loss.backward()                  # backpropagation
optimizer.step()                 # og'irliklarni yangilash
```
d) `model.eval()` — modelni baholash rejimiga o'tkazadi (Dropout/BatchNorm o'qitishdagidek ishlamaydi); `torch.no_grad()` — gradient hisoblamaydi, xotira va vaqtni tejaydi.

**D5.**
a) `fit_transform` bo'lishdan **oldin** butun ma'lumotga qilingan: lug'at va IDF test tvitlarini ham ko'rgan. Tuzatish: avval `train_test_split(tweets, y, ...)`, keyin `X_train = vec.fit_transform(tw_train)`, `X_test = vec.transform(tw_test)`.
b) TF-IDF vektorlari minglab o'lchamli va juda siyrak; bunday fazoda masofalar deyarli bir xil bo'lib qoladi (o'lchovlilik la'nati), eng yaqin qo'shnilar ma'nosiz. Chiziqli modellar mosroq: Logistic Regression, Multinomial Naive Bayes yoki linear SVM (notebookda ~0.75).
c) `preserve_case=False` — hammasini kichik harfga o'tkazadi; `strip_handles=True` — `@username` larni olib tashlaydi; `reduce_len=True` — 3 tadan ortiq takrorlangan harfni 3 taga qisqartiradi (`soooooo` → `sooo`).
d) `tweet = re.sub(r'https?:\/\/.*[\r\n]*', '', tweet)` (yoki soddaroq `re.sub(r'https?://\S+', '', tweet)`).
