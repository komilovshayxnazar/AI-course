# Final imtihon savollari — NLP, tokenizatsiya, Transformer va GPT-2 (SOC4040)

Savollar 12-ma'ruzadan boshlab o'tilgan mavzularni qamrab oladi: `12. NLP Intro.pdf`, `12.2. Tokenization_LLMs.pdf`, `13. Transformers.pdf`, `13.2. GPT2_Training_Lecture.pdf` va `NLP codes/` dagi uchta notebook. Nazariya qo'llanmaning 14–16-bo'limlarida ([Qollanma_AI_kursi.md](Qollanma_AI_kursi.md)).

**Tavsiya etilgan vaqt:** 150 daqiqa. Avval o'zingiz yeching, keyin oxiridagi **Javoblar kaliti** bilan tekshiring. Hisoblashda kalkulyator ishlatish mumkin; ln ishlating.

| Qism | Tur | Savollar | Ball |
|---|---|---|---|
| A | Multiple choice (bitta to'g'ri javob) | 30 | 30 × 1 = 30 |
| B | Ochiq savollar (3–6 gap) | 10 | 10 × 3 = 30 |
| C | Masalalar (problem solving) | 8 | 8 × 5 = 40 |
| | **Jami** | | **100** |

---

## A qism. Multiple choice

**A1.** Statistik NLP qoidalarga asoslangan NLP'dan asosan nimasi bilan farq qiladi?
a) Faqat if-then qoidalardan foydalanadi
b) ML yordamida matn elementlariga ehtimollik beradi va so'zlarni vektor ko'rinishida ifodalaydi
c) Faqat chuqur neyron tarmoqlar bilan ishlaydi
d) Faqat nutq bilan ishlaydi

**A2.** Quyidagilardan qaysi biri NLP vazifasi **emas**?
a) Named entity recognition (NER)
b) Part-of-speech tagging
c) Object detection
d) Text summarization

**A3.** Sentiment tahlilida stopwordlarni ko'r-ko'rona olib tashlashning asosiy xavfi nima?
a) `not`, `no` kabi so'zlar ham o'chib, gap ma'nosi teskari bo'lib qolishi mumkin
b) Lug'at hajmi kattalashadi
c) Model sekinlashadi
d) Emotikonlar soni ko'payadi

**A4.** WordNet lemmatizatori `better` so'zini sifat (`pos="a"`) sifatida qaysi shaklga keltiradi?
a) better  b) bett  c) good  d) best

**A5.** Porter stemmer `happiness` so'zini nimaga aylantiradi?
a) happy  b) happiness  c) happ  d) happi

**A6.** So'zlarning one-hot vektorlarining asosiy kamchiligi qaysi?
a) Vektorlar juda uzun va siyrak, ikki so'z o'rtasidagi o'xshashlikni bildirmaydi
b) Vektorlar zich va qisqa
c) Bitta so'z kontekstga qarab har xil vektor oladi
d) Vektorlarda manfiy qiymatlar bor

**A7.** Bag of Words'da "dog bites man" va "man bites dog" gaplari qanday vektorga ega?
a) Har xil vektorlar
b) Bir xil vektor
c) O'zaro ortogonal vektorlar
d) BoW bunday gaplarni kodlay olmaydi

**A8.** `sklearn` ning `TfidfVectorizer` i standart holatda IDF ni qanday hisoblaydi?
a) log(N / df)
b) df / N
c) 1 / df
d) ln((1 + N) / (1 + df)) + 1

**A9.** Word2Vec / GloVe kabi statik embeddinglarning asosiy kamchiligi nima?
a) Vektorlar siyrak
b) Ma'nosi yaqin so'zlar uzoq vektor oladi
c) Ko'p ma'noli so'z (polisemiya) har doim bitta vektorga ega bo'ladi
d) Ularni oldindan o'qitib bo'lmaydi

**A10.** Tvit sentiment notebookida Logistic Regression one-hot vektorlar bilan 99.7%, TF-IDF bilan ~75.7% oldi. Asosiy sabab nima?
a) Dataset emotikonlar bo'yicha belgilangan; birinchi tokenizator `:)`/`:(` dagi qavslarni saqlab qoladi, TF-IDF ning standart `token_pattern` i esa ularni tashlab yuboradi
b) TF-IDF har doim one-hot'dan yomon ishlaydi
c) Logistic Regression TF-IDF da overfit bo'ladi
d) Test to'plami juda kichik

**A11.** O'sha notebookda TF-IDF + KNN ~0.52 accuracy berdi. Eng to'g'ri izoh qaysi?
a) k juda kichik tanlangan
b) Ma'lumot balanssiz
c) Minglab o'lchamli siyrak fazoda masofalar deyarli bir xil bo'lib qoladi (o'lchovlilik la'nati)
d) Feature scaling qilinmagan

**A12.** Transformer'dagi self-attention'ning hisoblash narxi ketma-ketlik uzunligi n ga qanday bog'liq?
a) n  b) n·log n  c) n²  d) n ga bog'liq emas

**A13.** Tokenizator lug'ati hajmi V oshirilsa nima bo'ladi?
a) Ketma-ketliklar uzunlashadi
b) `[UNK]` tokenlar ko'payadi
c) Modelning parametrlari kamayadi
d) Ketma-ketliklar qisqaradi, lekin embedding va chiqish qatlamlari kattalashadi

**A14.** GPT-2 tokenizatoridagi `Ġ` belgisi nimani bildiradi?
a) So'z ichidagi davom bo'lagini
b) Token oldidagi bo'shliqni
c) Gap oxirini
d) Noma'lum baytni

**A15.** Byte-level BPE yangi matnni qanday tokenlaydi?
a) Greedy longest-match bilan
b) Viterbi algoritmi bilan
c) O'rganilgan merge qoidalarini o'rganilgan tartibda qo'llab
d) Tasodifiy segmentatsiyani tanlab

**A16.** BERT'ning WordPiece tokenizatorida so'zdagi bitta belgi lug'atda bo'lmasa nima bo'ladi?
a) Butun so'z `[UNK]` bo'ladi
b) Faqat o'sha belgi `[UNK]` bo'ladi
c) Belgi UTF-8 baytlariga bo'linadi
d) Belgi o'tkazib yuboriladi

**A17.** Unigram LM tokenizatorini o'qitishda qaysi tokenlar hech qachon olib tashlanmaydi?
a) Eng ko'p uchraydiganlari
b) Yakka belgilar
c) Butun so'zlar
d) Eng uzun tokenlar

**A18.** Unigram'ning subword regularization'ida segmentatsiya P(x)^α ga proporsional ehtimol bilan tanlanadi. α → ∞ bo'lsa:
a) Taqsimot deyarli tekis bo'ladi
b) Har doim eng qisqa segmentatsiya tanlanadi
c) Lug'at kichrayadi
d) Har doim Viterbi (eng ehtimolli) segmentatsiya tanlanadi

**A19.** SentencePiece'da `model_type` ning standart qiymati qaysi?
a) bpe  b) char  c) unigram  d) word

**A20.** SentencePiece'da `byte_fallback=False` bo'lsa, o'qitishda ko'rilmagan belgi qanday kodlanadi?
a) `<0xCA>` kabi bayt tokenlari
b) `<unk>`
c) `▁`
d) Matndan o'chiriladi

**A21.** O'zbekcha matn GPT-2 tokenizatorida inglizchaga qaraganda ancha ko'p tokenga bo'linadi (14 so'z → 33 token). Asosiy sabab:
a) BPE merge'lari asosan ingliz matnida o'rganilgan
b) O'zbek so'zlari har doim uzunroq
c) Tokenizator lotin harflarini qo'llab-quvvatlamaydi
d) O'zbek matnida bo'shliqlar ko'p

**A22.** Attention(Q, K, V) = softmax(QKᵀ / √d_k)·V formulasida √d_k ga nima uchun bo'linadi?
a) Parametrlar sonini kamaytirish uchun
b) Kelajakdagi tokenlarni yashirish uchun
c) Pozitsiya ma'lumotini qo'shish uchun
d) Katta o'lchamli vektorlarning skalyar ko'paytmasi katta bo'lib, softmax deyarli one-hot bo'ladi va gradientlar yo'qoladi

**A23.** Transformer'ga positional encoding nima uchun kerak?
a) Hisoblashni tezlashtirish uchun
b) Attention tokenlarni to'plam sifatida ko'radi va ularning tartibini bilmaydi
c) Lug'at hajmini kamaytirish uchun
d) Overfittingni kamaytirish uchun

**A24.** Decoder'dagi masked (causal) self-attention nima qiladi?
a) Har bir token faqat o'zi va o'zidan oldingi tokenlarni ko'radi
b) Padding tokenlarini butunlay o'chiradi
c) Encoder chiqishini yashiradi
d) Tasodifiy tokenlarni nolga tenglaydi

**A25.** NER va sentiment tasnifi uchun qaysi model turi eng mos?
a) Decoder-only (GPT)
b) Encoder–decoder (T5)
c) Encoder-only (BERT, RoBERTa)
d) Faqat RNN

**A26.** Mashina tarjimasi va matnni qisqartirish uchun klassik tanlov qaysi?
a) Encoder-only (BERT)
b) Faqat CNN
c) Bag of Words + Naive Bayes
d) Encoder–decoder (T5, BART)

**A27.** GPT-2 dagi LayerNorm o'rtacha va dispersiyani nima bo'yicha hisoblaydi?
a) Bitta tokenning 768 ta xususiyati bo'yicha
b) Batch'dagi barcha namunalar bo'yicha
c) Butun ketma-ketlikdagi barcha tokenlar bo'yicha
d) Faqat birinchi token bo'yicha

**A28.** Notebookdagi GPT-2 modeli 163 009 536 parametrni ko'rsatadi, rasmiy GPT-2 small esa "124M". Farq nimadan?
a) Dropout parametrlaridan
b) Weight tying: rasmiy modelda chiqish qatlami token embedding matritsasini qayta ishlatadi
c) Pozitsion embeddingning yo'qligidan
d) LayerNorm parametrlaridan

**A29.** Lug'ati 50 257 ta bo'lgan, hali o'qitilmagan (tasodifiy) til modeli uchun kutiladigan cross-entropy loss taxminan qancha?
a) 0.69  b) 1.0  c) 10.82  d) 50 257

**A30.** GPT o'qitishda sliding window bilan input va target qanday tuziladi?
a) Target — inputning teskari tartibi
b) Target — inputning o'zi
c) Target — keyingi hujjat
d) Target — input bitta tokenga o'ngga siljigan holi

---

## B qism. Ochiq savollar (har biri 3 ball, 3–6 gap)

**B1.** Qoidalarga asoslangan, statistik va deep learning NLP yondashuvlarini solishtiring. Har birining kamchiligini ayting. Nima uchun hozir DL yondashuvi asosiy?

**B2.** Stemming va lemmatizatsiyani solishtiring (usul, natija, tezlik). Har biri uchun misol keltiring. `WordNetLemmatizer().lemmatize("running")` nima uchun `running` qaytaradi va buni qanday tuzatish mumkin?

**B3.** Statik (Word2Vec, GloVe) va kontekstual (BERT) embeddinglarning farqini tushuntiring. "bank" so'zi misolida ko'rsating. King − Man + Woman ≈ Queen misoli nimani isbotlaydi?

**B4.** Nima uchun LLM'lar so'z yoki belgi emas, **subword** tokenlardan foydalanadi? Lug'at hajmini tanlashdagi murosani (trade-off) va tokenizatorlarning tillarga nisbatan adolatsizligini o'zbek tili misolida tushuntiring.

**B5.** SentencePiece byte-level BPE'ga nisbatan nimalarni o'zgartiradi (kamida to'rtta)? Nima uchun u bo'shliqsiz tillar va o'zbek tili uchun qulay? O'zbekcha "oʻ" harfi bilan bog'liq qanday muammo bor?

**B6.** RNN/LSTM va CNN'ning qaysi cheklovlari Transformer'ning paydo bo'lishiga sabab bo'ldi? Attention bu cheklovlarni qanday hal qiladi va buning narxi nima?

**B7.** Query, Key va Value vektorlarining vazifasini o'z so'zlaringiz bilan tushuntiring. Multi-head attention nima uchun bitta katta attention'dan yaxshiroq?

**B8.** Encoder-only, decoder-only va encoder–decoder modellarni solishtiring: har biridan ikkitadan model va ikkitadan vazifa ayting. Masked attention qaysi turda va nima uchun kerak?

**B9.** GPT-2 ni o'qitish uchun ma'lumot tayyorlash bosqichlarini tushuntiring. Nima uchun (1) `Label` ustuni kerak emas, (2) klassik NLP'dagidek kuchli tozalash qilinmaydi, (3) train/val bo'linishi oynalarga bo'lishdan **oldin** qilinadi?

**B10.** GPT-2 transformer blokidagi LayerNorm, residual (shortcut) ulanishlar, feed-forward (GELU) va dropout'ning vazifasini tushuntiring. Train loss tushib, validation loss o'sa boshlasa bu nimani bildiradi va nima qilish kerak?

---

## C qism. Masalalar (har biri 5 ball)

**C1. Tvitni tozalash quvuri.** Tvit:
```
RT @ali_dev: Sooooo happy with the new #NLP course!!! Learning tokenizers :) https://t.co/x7Yz
```
Notebookdagi qadamlarni ketma-ket qo'llang:
a) `re.sub(r'^RT[\s]+', '', t)`, `re.sub(r'https?:\/\/.*[\r\n]*', '', t)`, `re.sub(r'#', '', t)` dan keyingi matn.
b) `TweetTokenizer(preserve_case=False, strip_handles=True, reduce_len=True)` natijasi (tokenlar ro'yxati).
c) NLTK ingliz stopwordlari va `string.punctuation` dagi tokenlarni olib tashlagandan keyingi ro'yxat (`with`, `the` — stopword; `new` — stopword emas).
d) Qolgan tokenlarga Porter stemmer qo'llang. Qaysi tokenlar haqiqiy so'z bo'lmay qoldi?

**C2. BoW, TF-IDF va kosinus o'xshashlik.** Uch hujjat (kichik harfda, tinish belgisiz):
- d1 = "the cat sat on the mat"
- d2 = "the dog sat"
- d3 = "a cat and a dog"

Ma'ruzadagi formulalar: TF(t, d) = (t ning d dagi soni) / (d dagi so'zlar soni), IDF(t) = ln(N / df(t)).
a) Lug'atni (alifbo tartibida) yozing va har so'z uchun df va IDF ni toping.
b) d1 va d3 ning TF-IDF qiymatlarini (faqat nol bo'lmaganlarini) hisoblang.
c) d1 da qaysi so'z eng katta TF-IDF ga ega? Nega "the" ikki marta kelsa ham eng kattasi emas?
d) d2 va d3 ning **BoW** vektorlari orasidagi kosinus o'xshashlikni hisoblang.

**C3. So'z vektorlari arifmetikasi.** Soddalashtirilgan 3 o'lchamli vektorlar:

| So'z | Vektor |
|---|---|
| king | (0.8, 0.9, 0.1) |
| man | (0.7, 0.1, 0.1) |
| woman | (0.7, 0.1, 0.9) |
| queen | (0.8, 0.9, 0.9) |
| apple | (0.1, 0.2, 0.5) |

a) r = king − man + woman ni hisoblang.
b) r va queen, r va apple, r va king orasidagi kosinus o'xshashlikni toping.
c) Qaysi so'z eng yaqin? Amalda bu tekshiruvda king, man, woman nima uchun nomzodlar ro'yxatidan chiqarib tashlanadi?

**C4. BPE.** Korpus (so'z: chastota): `run`: 6, `runs`: 3, `gun`: 4, `guns`: 2, `sun`: 5. So'zlar belgilarga bo'lingan, bo'shliq belgisi ishlatilmaydi.
a) Boshlang'ich lug'atni yozing.
b) Birinchi **uchta** merge'ni toping: har iteratsiyada eng ko'p uchraydigan ikki-uchta juftlikni soni bilan yozing.
c) Uch merge'dan keyin korpusdagi har bir so'z qanday tokenlanadi?
d) Shu uchta merge bilan `nun`, `runs` va `suns` so'zlarini tokenlang. Belgi darajasidagi BPE'da `fun` so'zi bilan qanday muammo chiqadi va byte-level BPE uni qanday hal qiladi?

**C5. WordPiece.** a) Birinchi iteratsiyada quyidagi sonlar berilgan:

| Juftlik | count(ab) | count(a) | count(b) |
|---|---|---|---|
| t + ##h | 30 | 40 | 35 |
| ##q + ##u | 8 | 8 | 50 |
| ##x + ##y | 4 | 5 | 6 |
| ##e + ##r | 25 | 60 | 30 |

Har bir juftlikning WordPiece ballini hisoblang. WordPiece qaysi juftlikni, BPE qaysi juftlikni birlashtiradi?

b) Lug'at: `un, una, ##aff, ##ff, ##able, ##ing, ##er, ##s, play, p`. Greedy longest-match-first bilan tokenlang: `unaffable`, `players`, `playing`, `playful`. Har birida qaysi prefikslar sinab ko'rilganini ko'rsating. `unaffable` natijasi lingvistik jihatdan "to'g'ri" bo'linishmi?

**C6. Unigram LM.** Token ehtimolliklari: t 0.05, a 0.10, l 0.05, k 0.05, s 0.10, ta 0.02, al 0.04, lk 0.03, talk 0.08, alk 0.03, ks 0.02.
a) `talks` uchun quyidagi segmentatsiyalarning ehtimolini va −ln P ni toping: talk|s, t|alk|s, ta|lk|s, t|al|ks. Eng yaxshisi qaysi?
b) `talk` ning eng yaxshi segmentatsiyasi va −ln P?
c) Korpus: `talks` × 3, `talk` × 2. Korpus yo'qotishi L = Σ chastota · (−ln P(x*)) ni hisoblang.
d) `talk` tokeni olib tashlansa (qolgan ehtimolliklar o'zgarmaydi), yangi eng yaxshi segmentatsiyalar va L ning o'sishi (tokenning balli)? `ks` tokenining balli qancha va u nimani bildiradi?
e) Subword regularization: faqat talk|s va t|alk|s orasidan tanlansa, α = 1 va α = 0.5 da ulushlari qancha?

**C7. Scaled dot-product attention.** Uch token, d_k = 2. Soddalik uchun Q = K = X:
```
X = [[1, 0],     V = [[1, 0],
     [0, 1],          [0, 2],
     [1, 1]]          [1, 1]]
```
a) S = QKᵀ / √2 matritsasini hisoblang.
b) Mask'siz: 3-token uchun softmax vaznlari va chiqish vektori.
c) Causal mask bilan barcha uch token uchun vaznlar va chiqishlar. Qaysi qatorlar mask'siz holatdan farq qiladi va nega 3-qator o'zgarmaydi?
d) Mask PyTorch'da qanday yoziladi va nega −∞ ishlatiladi (0 emas)?

**C8. Kichik GPT: parametrlar va ma'lumot.** Konfiguratsiya: `vocab_size = 1000`, `context_length = 128`, `emb_dim = 64`, `n_heads = 4`, `n_layers = 2`, `qkv_bias = False`; feed-forward 64 → 256 → 64 (bias bilan), `out_proj` bias bilan, har LayerNorm'da γ va β; chiqish qatlami bias'siz.
a) Token embedding, pozitsion embedding va chiqish qatlami parametrlarini toping. Har bir attention boshi necha o'lchamda ishlaydi?
b) Bitta transformer blokining parametrlarini toping (Q/K/V, out_proj, feed-forward, ikki LayerNorm).
c) Butun model parametrlari soni (yakuniy LayerNorm bilan) va weight tying bilan soni.
d) Matn 10 000 tokenga aylandi. `max_length = 256`, `stride = 256` va `stride = 128` da `GPTDatasetV1` nechta namuna beradi (`range(0, len − max_length, stride)`)? `batch_size = 8`, `drop_last=True` bo'lsa (stride 256) nechta batch?
e) Tasodifiy model uchun kutiladigan loss qancha? Loss 2.3 ga tushsa perplexity qancha va u nimani anglatadi?

---
---

# JAVOBLAR KALITI

## A qism

| № | Javob | Izoh |
|---|---|---|
| A1 | b | Statistik NLP so'zlarni vektorga aylantirish g'oyasini olib kirgan |
| A2 | c | Object detection — kompyuter ko'rish vazifasi |
| A3 | a | NLTK ro'yxatida `not`, `no` bor; "not good" → "good" |
| A4 | c | Lemmatizatsiya lug'atga va so'z turkumiga tayanadi |
| A5 | d | NLTK Porter: `happiness` → `happi` |
| A6 | a | Har qanday ikki one-hot vektor ortogonal — o'xshashlik 0 |
| A7 | b | BoW so'z tartibini yo'qotadi |
| A8 | d | Silliqlangan IDF, keyin L2 normallash |
| A9 | c | "bank" daryo qirg'og'i ham, moliya muassasasi ham — bitta vektor |
| A10 | a | Natijani encoding emas, tokenizator saqlab qolgan belgilar belgilaydi |
| A11 | c | KNN siyrak yuqori o'lchamli fazoda deyarli tasodifiy |
| A12 | c | Har bir token har biri bilan solishtiriladi: n × n ballar matritsasi |
| A13 | d | Embedding va chiqish qatlami V × d dan iborat |
| A14 | b | `" pugs"` → `Ġpugs` |
| A15 | c | Merge ro'yxati — tokenizatorning o'zi |
| A16 | a | `bug` → `[UNK]` (`b` lug'atda yo'q) |
| A17 | b | Shuning uchun har qanday so'zni segmentlash mumkin |
| A18 | d | α → 0 — tekis taqsimot, α → ∞ — Viterbi |
| A19 | c | `model_type = unigram` standart |
| A20 | b | Byte fallback yoqilsa `<0xCA><0xBB>` bo'lardi |
| A21 | a | Merge'lar ingliz veb-matnida o'rganilgan |
| A22 | d | GPT-2 da √64 = 8 ga bo'linadi |
| A23 | b | Usiz "dog bites man" va "man bites dog" bir xil ko'rinadi |
| A24 | a | Diagonaldan yuqoridagi ballar −∞ |
| A25 | c | Encoder butun gapni ikki tomonlama ko'radi |
| A26 | d | Encoder manbani o'qiydi, decoder natijani generatsiya qiladi |
| A27 | a | BatchNorm'dan farqli, batch'ga bog'liq emas |
| A28 | b | 163 009 536 − 38 597 376 = 124 412 160 |
| A29 | c | ln(50 257) ≈ 10.82 |
| A30 | d | `target = ids[i+1 : i+max_length+1]` |

## B qism (namuna javoblar)

**B1.** **Qoidalarga asoslangan** NLP — oldindan yozilgan if-then qoidalar; faqat aniq so'rovlarga javob beradi, ML yo'q, masshtablanmaydi. **Statistik** NLP — ML bilan matn elementlarini ajratadi, tasniflaydi va har bir ma'noga ehtimollik beradi; so'zlarni vektorga aylantirish va regressiya/Markov modellarini olib kirgan; lekin feature'lar qo'lda tuziladi. **Deep learning** NLP — statistik NLP'ning davomi, lekin neyron tarmoqlar katta xom matn va nutqdan tasvirlarni o'zi o'rganadi. Kamchiligi — ko'p ma'lumot va hisoblash talab qiladi. Hozir asosiy, chunki ma'lumot ko'payishi bilan aniqlik oshib boradi va feature engineering kerak bo'lmaydi.

**B2.** **Stemming** — qoidaga asoslangan, qo'shimchalarni kesadi, ma'noni bilmaydi; tez, lekin natija haqiqiy so'z bo'lmasligi mumkin (`studies` → `studi`, `easily` → `easili`). **Lemmatizatsiya** — lug'at va so'z turkumini hisobga olib asl shaklga (lemma) keltiradi; natija doim haqiqiy so'z (`studies` → `study`, `feet` → `foot`, `better` → `good`), lekin sekinroq. `lemmatize("running")` `running` qaytaradi, chunki POS berilmasa so'z **ot** deb olinadi; `lemmatize("running", pos="v")` → `run`. Amalda POS tagger (masalan, `nltk.pos_tag`) natijasini lemmatizatorga uzatish kerak.

**B3.** Statik embedding har bir so'zga bitta qat'iy vektor beradi: "bank" "river bank" da ham, "bank account" da ham bir xil vektor. Kontekstual embedding (BERT) gapdagi boshqa so'zlarga attention qilib vektorni hisoblaydi, shuning uchun ikki "bank" har xil vektor oladi. Statik vektorlar arzon va oldindan o'qitilgan bo'ladi; kontekstual vektorlar aniqroq, lekin hisoblash qimmat. King − Man + Woman ≈ Queen embedding fazosida ma'no munosabatlari (jins, unvon) **chiziqli yo'nalishlar** sifatida kodlanganini ko'rsatadi.

**B4.** So'z darajasida lug'at millionlab bo'ladi va yangi so'z `[UNK]` ga aylanadi (run/runs/running bog'lanmaydi). Belgi darajasida lug'at kichik, lekin ketma-ketliklar juda uzun va birliklar ma'no tashimaydi. Subword o'rtada: ko'p uchraydigan so'zlar bitta token, kamyoblari bo'laklarga bo'linadi, bayt asosida esa OOV umuman yo'q. **Trade-off:** katta V → matn kamroq tokenga bo'linadi (attention n² bo'lgani uchun arzonroq, kontekst uzunroq), lekin embedding va chiqish qatlamlari (V × d) kattalashadi; trend 32K → 128K → 256K. **Adolatsizlik:** merge'lar asosan ingliz matnida o'rganilgan, o'zbekcha so'zlar ko'p bo'lakka bo'linadi (14 so'z → 33 token). Natijada bir xil mazmun qimmatroq, samarali kontekst qisqaroq va modellash sifati past. Yechim — o'zbek korpusida tokenizator o'qitish.

**B5.** (1) Xom matnda ishlaydi, bo'shliq bo'yicha oldindan bo'lmaydi; (2) bo'shliq ko'rinadigan `▁` belgisiga aylanadi, birinchi so'zga ham qo'shiladi (dummy prefix), shuning uchun `hugs` bitta tur bo'ladi; (3) dekodlash yo'qotishsiz; (4) NFKC normallashtirish; (5) BPE yoki Unigram tanlash mumkin (`model_type`, standart unigram); (6) byte fallback — noma'lum belgi `<unk>` emas, `<0x..>` baytlariga bo'linadi. Xitoy, yapon, tay kabi bo'shliqsiz tillarda so'zlarga bo'lish mumkin emas, SentencePiece esa bunga muhtoj emas. O'zbek tilida "oʻ" dagi belgi ʻ (U+02BB), ‘ (U+2018) yoki ' (U+0027) bilan yozilishi mumkin. NFKC ularni birlashtirmaydi, natijada bitta so'z bir necha xil tokenlanadi, shuning uchun maxsus normallashtirish qoidasi kerak.

**B6.** RNN/LSTM ketma-ket ishlaydi: t-qadam (t−1)-qadamni kutadi, shuning uchun GPU'da parallel qilib bo'lmaydi va sekin. Bundan tashqari uzoq masofadagi ma'lumot ko'p qadamlar orqali o'tib, so'nib ketadi (vanishing gradient). CNN lokal oynalarni ko'radi va uzoq bog'lanishlar uchun ko'p qatlam kerak. Attention istalgan ikki tokenni **bevosita** bog'laydi (yo'l uzunligi 1), barcha pozitsiyalarni **parallel** hisoblaydi va global kontekstni ko'radi. Narxi — ballar matritsasi n × n, ya'ni hisoblash va xotira n² ga o'sadi; shuning uchun kontekst uzunligi cheklangan (GPT-2 da 1 024).

**B7.** **Query** — joriy token "nimani qidirayotgani"; **Key** — har bir token "o'zida nima borligini" e'lon qiladi; Q·K ballari qaysi tokenlar joriy token uchun muhimligini o'lchaydi. **Value** — token tanlansa uzatadigan mazmun; chiqish — Value'larning softmax vaznlari bilan o'rtachasi. Q, K, V bitta embeddingdan uch xil o'rganiladigan matritsa bilan olinadi. **Multi-head:** bitta attention har qatorda bitta vaznlar taqsimotini beradi, ya'ni bir vaqtda faqat bir xil munosabatga e'tibor qila oladi. Bir nechta bosh (GPT-2 da 12 × 64) parallel ravishda turli munosabatlarni o'rganadi (sintaksis, koreferensiya, yaqin so'zlar); `out_proj` ularni birlashtiradi. Parametrlar soni bitta katta boshdagi bilan deyarli bir xil.

**B8.** **Encoder-only** (BERT, RoBERTa): gapni ikki tomonlama ko'radi; tasnif, sentiment, NER, embedding olish uchun. **Decoder-only** (GPT-3/4, LLaMA, Falcon): chapdan o'ngga generatsiya; chatbot, matn va kod yozish, dialog. **Encoder–decoder** (T5, BART): encoder kirishni o'qiydi, decoder cross-attention orqali unga qarab chiqishni yozadi; tarjima, qisqartirish, qayta ifodalash. **Masked attention** decoder'da (decoder-only va encoder–decoder'ning decoder qismida) kerak: generatsiyada kelajakdagi tokenlar hali mavjud emas. O'qitishda ham token kelajakni ko'rmasligi shart, aks holda model keyingi tokenni ko'chirib oladi va hech narsa o'rganmaydi.

**B9.** Bosqichlar: CSV'ni yuklash → barcha matnni bitta satrga birlashtirish → `\n` ni olib tashlash → tiktoken GPT-2 BPE bilan tokenlash → 90/10 train/val → sliding window (input va bir tokenga siljigan target) → DataLoader. (1) Til modelida har bir tokenning "yorlig'i" — keyingi token, ya'ni matn o'zini o'zi nazorat qiladi (self-supervised), sinf yorlig'i kerak emas. (2) Model haqiqiy matn yozishni o'rganishi kerak: tinish belgilari, bosh harflar, raqamlar va stopwordlar shu matnning bir qismi; ularni o'chirish modelni ularni generatsiya qilishdan mahrum qiladi. Faqat formatlash (`\n`) olib tashlanadi. (3) Avval oynalarga bo'linsa, chegaradagi oynada train va val tokenlari aralashishi mumkin. Avval bo'lish validatsiya loss'ini halol qiladi (data leakage yo'q).

**B10.** **LayerNorm** har bir token vektorini 0 o'rtacha va 1 dispersiyaga keltiradi (γ, β bilan). 12 qatlam bo'ylab aktivatsiyalarni barqaror ushlaydi, o'qitishni tezlashtiradi va learning rate'ga sezgirlikni kamaytiradi. **Residual** ulanishlar kirishni chiqishga qo'shadi: gradient bloklar orqali to'g'ridan-to'g'ri o'tadi, vanishing gradient kamayadi. **Feed-forward** (768 → 3 072 → 768, GELU) har tokenni alohida qayta ishlaydi; nochiziqlilik qo'shadi va naqsh/faktlarni saqlaydi. GELU silliq, manfiylarda butunlay nol emas. **Dropout** (10%) overfittingni kamaytiradi va faqat `model.train()` da ishlaydi. Train tushib val o'ssa — **overfitting** (yodlash). Choralar: early stopping (eng yaxshi val'dagi checkpoint), ko'proq ma'lumot, kuchliroq regulyarizatsiya (dropout, weight decay), kichikroq model.

## C qism

**C1.**
a) `'@ali_dev: Sooooo happy with the new NLP course!!! Learning tokenizers :) '` (RT, havola va `#` olib tashlandi; havoladan oldingi bo'shliq qoladi).
b) `[':', 'sooo', 'happy', 'with', 'the', 'new', 'nlp', 'course', '!', '!', '!', 'learning', 'tokenizers', ':)']`
— `@ali_dev` o'chdi (`strip_handles`), lekin uning ortidagi `:` qoldi; `Sooooo` → `sooo` (`reduce_len`); hammasi kichik harf; `:)` bitta token.
c) `['sooo', 'happy', 'new', 'nlp', 'course', 'learning', 'tokenizers', ':)']` — `with`, `the` stopword; `:` va `!` — `string.punctuation` da. `:)` ikki belgidan iborat, shuning uchun bitta belgili tinish belgilari ro'yxatida yo'q va **qoladi**.
d) `['sooo', 'happi', 'new', 'nlp', 'cours', 'learn', 'token', ':)']`. Haqiqiy so'z emas: `happi`, `cours` (`sooo` esa boshidan so'z emas edi). `tokenizers` → `token` — ikki xil ma'noli so'z bir xil o'zakka tushdi. Lemmatizatsiya (`pos="v"` bilan `learning` → `learn`) haqiqiy so'zlarni saqlagan bo'lardi.

**C2.**
a) Lug'at: a, and, cat, dog, mat, on, sat, the. N = 3.

| So'z | df | IDF = ln(3/df) |
|---|---|---|
| a, and, mat, on | 1 | ln 3 ≈ 1.099 |
| cat, dog, sat, the | 2 | ln 1.5 ≈ 0.405 |

b) d1 (6 so'z): the 2/6 = 0.333 → 0.333·0.405 = **0.135**; cat, sat 1/6 · 0.405 = **0.068**; mat, on 1/6 · 1.099 = **0.183**.
d3 (5 so'z): a 2/5 · 1.099 = **0.439**; and 1/5 · 1.099 = **0.220**; cat, dog 1/5 · 0.405 = **0.081**.
c) d1 da eng kattasi **mat** va **on** (0.183). "the" ning TF i ikki baravar katta, lekin u 2 ta hujjatda uchraydi (IDF 0.405), mat/on esa faqat d1 da (IDF 1.099): 0.333 · 0.405 < 0.167 · 1.099.
d) BoW lug'at tartibida: d2 = [0, 0, 0, 1, 0, 0, 1, 1], d3 = [2, 1, 1, 1, 0, 0, 0, 0]. Skalyar ko'paytma = 1 (faqat "dog"); ‖d2‖ = √3, ‖d3‖ = √(4 + 1 + 1 + 1) = √7. cos = 1 / √21 ≈ **0.218**.

**C3.**
a) r = (0.8 − 0.7 + 0.7, 0.9 − 0.1 + 0.1, 0.1 − 0.1 + 0.9) = **(0.8, 0.9, 0.9)**.
b) r aynan queen'ga teng → cos(r, queen) = **1.000**; cos(r, apple) = (0.08 + 0.18 + 0.45)/(√2.26 · √0.30) = 0.71 / 0.8234 ≈ **0.862**; cos(r, king) = (0.64 + 0.81 + 0.09)/(√2.26 · √1.46) = 1.54 / 1.8165 ≈ **0.848**.
c) Eng yaqini — **queen**. Haqiqiy embeddinglarda r odatda kirish so'zlariga (ayniqsa king'ga) juda yaqin chiqadi, chunki r = king + (woman − man) va farq vektori kichik. Shuning uchun analogiya testida king, man, woman nomzodlardan chiqariladi; aks holda javob ko'pincha "king" bo'lardi.

**C4.**
a) {r, u, n, s, g} (5 belgi).
b) 1-iteratsiya: u+n = 6 + 3 + 4 + 2 + 5 = **20**, r+u = 9, g+u = 6 → **u + n → un**.
2-iteratsiya: r+un = **9**, g+un = 6, un+s = 5, s+un = 5 → **r + un → run**.
3-iteratsiya: g+un = **6**, s+un = 5, run+s = 3, un+s = 2 → **g + un → gun**.
c) run → [run]; runs → [run, s]; gun → [gun]; guns → [gun, s]; sun → [s, un].
d) Merge'lar tartib bilan qo'llanadi: `nun` → n u n → (u+n) **[n, un]**; `runs` → **[run, s]**; `suns` → s u n s → **[s, un, s]** (s+un merge'i o'rganilmagan). `fun`: `f` boshlang'ich lug'atda yo'q, belgi darajasidagi BPE'da u `[UNK]` bo'ladi. Byte-level BPE'da boshlang'ich lug'at 256 bayt, `f` ham bayt, shuning uchun `fun` → [f, un] — noma'lum token bo'lmaydi.

**C5.**
a) t + ##h: 30/(40·35) = **0.0214**; ##q + ##u: 8/(8·50) = **0.0200**; ##x + ##y: 4/(5·6) = **0.1333**; ##e + ##r: 25/(60·30) = **0.0139**.
WordPiece **##x + ##y** ni (0.1333) birlashtiradi: kam uchraydi, lekin qismlari deyarli doim birga keladi. BPE eng ko'p uchraydigan **t + ##h** ni (30) tanlaydi.
b)
- `unaffable`: unaffable ✗, unaffabl ✗, unaffab ✗, unaffa ✗, unaff ✗, unaf ✗, **una ✓**; qolgan "ffable": ##ffable ✗, ##ffabl ✗, ##ffab ✗, ##ffa ✗, **##ff ✓**; qolgan "able": **##able ✓** → **[una, ##ff, ##able]**. Lingvistik jihatdan to'g'risi un + aff + able bo'lardi. Greedy usul eng uzun prefiksni (`una`) oladi va ma'noga qaramaydi.
- `players`: players … playe ✗, **play ✓**; "ers": ##ers ✗, **##er ✓**; "s": **##s ✓** → **[play, ##er, ##s]**.
- `playing`: **play**, keyin **##ing** → **[play, ##ing]**.
- `playful`: **play ✓**; "ful": ##ful ✗, ##fu ✗, ##f ✗ → davom etib bo'lmaydi → butun so'z **[UNK]**.

**C6.**
a) talk|s = 0.08 · 0.10 = **0.008** (−ln P = **4.828**, eng yaxshi); t|alk|s = 0.05 · 0.03 · 0.10 = 0.00015 (8.805); ta|lk|s = 0.02 · 0.03 · 0.10 = 0.00006 (9.721); t|al|ks = 0.05 · 0.04 · 0.02 = 0.00004 (10.127).
b) `talk` → **talk**, P = 0.08, −ln P = **2.526**.
c) L = 3 · 4.828 + 2 · 2.526 = 14.485 + 5.052 ≈ **19.536**.
d) `talk` bo'lmasa: talks → **t|alk|s** (8.805), talk → **t|alk** (0.05 · 0.03 = 0.0015, −ln = 6.502). L = 3 · 8.805 + 2 · 6.502 = 26.415 + 13.005 ≈ **39.419**; ball ≈ 39.419 − 19.536 = **19.883** — `talk` juda kerakli token. `ks` hech bir eng yaxshi segmentatsiyada ishlatilmaydi → balli **0**, birinchi navbatda olib tashlanadigan nomzod.
e) α = 1: 0.008 / (0.008 + 0.00015) ≈ **98.2%** va **1.8%**. α = 0.5: √0.008 = 0.0894, √0.00015 = 0.0122 → 0.0894 / 0.1017 ≈ **87.9%** va **12.1%**. α kichrayganda taqsimot tekislanadi va model ko'proq muqobil segmentatsiyalarni ko'radi.

**C7.**
a) QKᵀ = XXᵀ = [[1, 0, 1], [0, 1, 1], [1, 1, 2]]; √2 ga bo'linganda **S = [[0.707, 0, 0.707], [0, 0.707, 0.707], [0.707, 0.707, 1.414]]**.
b) 3-qator: e^0.707 = 2.028, e^1.414 = 4.113 → vaznlar [2.028, 2.028, 4.113] / 8.169 = **[0.248, 0.248, 0.503]**. Chiqish = 0.248·[1, 0] + 0.248·[0, 2] + 0.503·[1, 1] ≈ **[0.752, 1.000]**.
c) Causal mask (diagonaldan yuqori → −∞):
- 1-token: faqat o'zi → vaznlar [1, 0, 0] → chiqish **[1, 0]** (mask'siz [0.401, 0.198, 0.401] → [0.802, 0.797] edi).
- 2-token: [0, 0.707] → softmax **[0.33, 0.67, 0]** → chiqish 0.33·[1, 0] + 0.67·[0, 2] = **[0.33, 1.34]** (mask'siz [0.599, 1.203] edi).
- 3-token: o'zgarmaydi — **[0.248, 0.248, 0.503]**, **[0.752, 1.000]**, chunki oxirgi token uchun "kelajak" yo'q, u hamma oldingi tokenlarni ko'raveradi.
d)
```python
mask = torch.triu(torch.ones(T, T), diagonal=1).bool()
scores = scores.masked_fill(mask, float("-inf"))
weights = torch.softmax(scores, dim=-1)
```
−∞ softmax'dan keyin aynan **0** vazn beradi va qatordagi qolgan vaznlar yig'indisi 1 bo'lib qoladi. Ballni 0 qilish esa e⁰ = 1 vazn beradi — kelajakdagi token baribir hisobga olinib qolardi.

**C8.**
a) Token embedding 1000 · 64 = **64 000**; pozitsion 128 · 64 = **8 192**; chiqish 64 · 1000 = **64 000**. Har bosh 64 / 4 = **16** o'lchamda.
b) Q, K, V: 3 · 64 · 64 = 12 288; out_proj: 64 · 64 + 64 = 4 160; feed-forward: 64 · 256 + 256 + 256 · 64 + 64 = 33 088; ikki LayerNorm: 2 · 2 · 64 = 256. Blok = **49 792**.
c) Jami = 64 000 + 8 192 + 2 · 49 792 + 128 (yakuniy LN) + 64 000 = **235 904**. Weight tying bilan: 235 904 − 64 000 = **171 904**.
d) `range(0, 10000 − 256, 256)` = range(0, 9744, 256) → ⌈9744 / 256⌉ = **39** namuna. stride = 128: ⌈9744 / 128⌉ = **77** namuna (deyarli 2 baravar, ustma-ust tushadi). Batch'lar: ⌊39 / 8⌋ = **4** (oxirgi 7 namuna `drop_last` bilan tashlanadi).
e) Tasodifiy model: ln(1000) ≈ **6.91** (perplexity = 1000 — hamma tokenga teng ehtimol). Loss 2.3 → perplexity e^2.3 ≈ **10**: model har qadamda taxminan 10 ta token orasidan tanlayotgandek "ikkilanadi".
