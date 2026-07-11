# Завдання 2 — Семантичний пошук за науковими статтями

## Структура репозиторію

```
.
├── .env                        # API-ключ (не комітити)
├── .env.example
├── .gitignore
├── requirements.txt
├── data/
│   └── arxiv_subset.parquet    # результат 01_prepare_data.py
├── embeddings/
│   └── embeddings.npy          # результат 02_embed.py
└── scripts/
    ├── 01_prepare_data.py
    ├── 02_embed.py
    ├── 03_load_to_pinecone.py
    ├── 04_search.py
    ├── 05_chunking.py
    └── 06_hybrid_search.py
```

---

## Частина 1 — Підготовка даних і вибір інструментів

### 1.2. Вибір інструментів

**1. Чим Pinecone відрізняється від Qdrant і Chroma?**

Pinecone — хмарний сервіс, нічого не потрібно встановлювати. Достатньо зареєструватися, отримати API-ключ і завантажити вектори. Він забезпечує хорошу продуктивність без налаштування інфраструктури, тому для невеликих або навчальних проєктів це дуже зручно. Недоліком є обмеження безкоштовного тарифу.

Qdrant — open-source векторна база даних (Apache 2.0), яку можна запустити локально або в Docker. Вона добре масштабується, підтримує роботу з великими обсягами даних і не залежить від стороннього сервісу. Я б обрала її для серйозного проєкту, де важливий контроль над даними.

Chroma — також open-source і запускається прямо в Python без окремого сервера. Це один із найпростіших варіантів для старту, тому він добре підходить для прототипів, навчальних проєктів і локальної розробки. Для великих навантажень частіше використовують більш масштабовані рішення, такі як Qdrant або Pinecone.

**2. Чому specter2_base, а не all-MiniLM-L6-v2?**

Для пошуку по наукових текстах була обрана модель allenai/specter2_base, оскільки вона спеціально розроблена для роботи з науковими документами. У картці моделі зазначено: "Given the combination of title and abstract of a scientific paper or a short textual query, the model can be used to generate effective embeddings to be used in downstream applications." Також вказано, що SPECTER2 навчена на понад 6 мільйонах трійок цитувань наукових статей (over 6M triplets of scientific paper citations) і додатково адаптована для задач із набору SciRepEval. У розділі Task Formats trained on зазначено, що модель навчена для Classification, Regression, Proximity (Retrieval) та Adhoc Search. На відміну від універсальної моделі all-MiniLM-L6-v2, яка призначена для загальних текстів, specter2_base спеціалізується саме на наукових документах, тому є більш доречним вибором для пошуку наукових статей.

**3. Рекомендована метрика схожості для specter2_base**

Картка моделі рекомендує **cosine similarity** (`metric="cosine"`). Це важливо при створенні індексу Pinecone: якщо задати метрику, що не відповідає тій, на якій навчена модель, ранжування буде хибним. Pinecone використовує вказану метрику при `query()`, і зміна метрики рівнозначна зміні геометрії простору пошуку. Оскільки specter2_base повертає нормалізовані вектори (одиничної довжини), cosine similarity і dot product тут математично еквівалентні — але краще явно вказати `cosine`, щоб логіка була прозорою.

---

### 1.3. Чому для нормалізованих ембеддингів cosine similarity ≡ dot product?

За означенням:

```
cosine(a, b) = (a · b) / (‖a‖ · ‖b‖)
```

Якщо обидва вектори нормалізовані, тобто `‖a‖ = ‖b‖ = 1`, то:

```
cosine(a, b) = (a · b) / (1 · 1) = a · b
```

Таким чином, для одиничних векторів косинусна схожість чисельно дорівнює скалярному добутку. Це означає, що при `normalize_embeddings=True` у `model.encode()` ми можемо використовувати dot product як більш швидку операцію — без ділення на норми — і отримати ідентичне ранжування.

---

## Частина 2 — Завантаження даних і метадані

### Вивід скрипту `03_load_to_pinecone.py`

```
Індекс 'arxiv-papers' вже існує, підключаємось.
Завантажено 10000 записів та ембеддингів розмірності 768
Завантаження в Pinecone: 100%|█████████████████████████| 50/50 [03:16<00:00,  3.94s/it]

Загальна кількість векторів в індексі: 10000
```

---

## Частина 3 — Пошукові запити

### Вивід скрипту `04_search.py`

```
=== Семантичний пошук: 'teaching machines to recognize objects in pictures' ===
1. [0.8600] Pattern Recognition Theory of Mind (cs.AI, 2009.0)
2. [0.8594] Pattern Recognition and Memory Mapping using Mirroring Neural Networks (cs.AI, 2008.0)
3. [0.8516] Recognition of Regular Shapes in Satelite Images (cs.CV, 2010.0)
4. [0.8445] Classification of Cell Images Using MPEG-7-influenced Descriptors and Support Vector Machines in Cell Morphology (stat.AP, 2008.0)
5. [0.8399] A new model of artificial neuron: cyberneuron and its use (cs.NE, 2009.0)

=== Приклад A (RL, cs.LG, >=2019): 'reinforcement learning agents' ===
1. [0.7633] On the Dual Formulation of Boosting Algorithms (cs.LG, 2023.0)
2. [0.7549] Dependence Structure Estimation via Copula (cs.LG, 2019.0)
3. [0.7480] A tutorial on conformal prediction (cs.LG, 2019.0)
4. [0.7466] Domain Adaptation: Learning Bounds and Algorithms (cs.LG, 2023.0)
5. [0.7375] Neural Modeling and Control of Diesel Engine with Pollution Constraints (cs.LG, 2019.0)

=== Приклад B (до 2015, будь-яка категорія): 'reinforcement learning agents' ===
1. [0.8819] Multi-Agent Reinforcement Learning and Genetic Policy Sharing (cs.MA, 2008.0)
2. [0.8801] Time Hopping technique for faster reinforcement learning in simulations (cs.AI, 2011.0)
3. [0.8797] Multi-Agent Modeling Using Intelligent Agents in the Game of Lerpa (cs.MA, 2007.0)
4. [0.8722] Eligibility Propagation to Speed up Time Hopping for Reinforcement Learning (cs.AI, 2009.0)
5. [0.8712] Social Learning Methods in Board Games (cs.AI, 2008.0)

--- Топ-5 за Cosine similarity ---
1. [0.8606] Pattern Recognition Theory of Mind (cs.AI, 2009)
2. [0.8604] Pattern Recognition and Memory Mapping using Mirroring Neural Networks (cs.AI, 2008)
3. [0.8514] Recognition of Regular Shapes in Satelite Images (cs.CV, 2010)
4. [0.8438] Classification of Cell Images Using MPEG-7-influenced Descriptors and Support Vector Machines in Cell Morphology (stat.AP, 2008)
5. [0.8387] A new model of artificial neuron: cyberneuron and its use (cs.NE, 2009)

--- Топ-5 за Dot product ---
1. [0.8606] Pattern Recognition Theory of Mind (cs.AI, 2009)
2. [0.8604] Pattern Recognition and Memory Mapping using Mirroring Neural Networks (cs.AI, 2008)
3. [0.8514] Recognition of Regular Shapes in Satelite Images (cs.CV, 2010)
4. [0.8438] Classification of Cell Images Using MPEG-7-influenced Descriptors and Support Vector Machines in Cell Morphology (stat.AP, 2008)
5. [0.8387] A new model of artificial neuron: cyberneuron and its use (cs.NE, 2009)

--- Топ-5 за L2 distance ---
1. [0.5280] Pattern Recognition Theory of Mind (cs.AI, 2009)
2. [0.5284] Pattern Recognition and Memory Mapping using Mirroring Neural Networks (cs.AI, 2008)
3. [0.5451] Recognition of Regular Shapes in Satelite Images (cs.CV, 2010)
4. [0.5590] Classification of Cell Images Using MPEG-7-influenced Descriptors and Support Vector Machines in Cell Morphology (stat.AP, 2008)
5. [0.5680] A new model of artificial neuron: cyberneuron and its use (cs.NE, 2009)

Cosine top-5 == Dot product top-5: True
L2 top-5 == Cosine top-5: True
```

### Теоретичні запитання

**Чи збігаються топ-5 для cosine і dot product і чому?**

Так, результати збігаються повністю. Як показано в частині 1.3, для нормалізованих векторів (а specter2_base повертає саме такі при `normalize_embeddings=True`) формула cosine спрощується до dot product. Отже, обидві метрики задають ідентичне впорядкування документів.

**Чи відрізняються результати для L2 і чому?**

Для нормалізованих векторів і результати L2 також збігаються з cosine. Математично:

```
‖a - b‖² = ‖a‖² - 2(a · b) + ‖b‖² = 1 - 2(a · b) + 1 = 2 - 2(a · b)
```

Мінімізація L2-відстані еквівалентна максимізації `a · b` — тобто максимізації cosine. Порядок документів буде однаковим. Різниця виникає лише у числових значеннях самих скорів (L2 дає відстань, інші дають схожість), але ranking ідентичний.

**Що сталося б, якби ембеддинги не були нормалізовані?**

Якби ембеддинги не були нормалізовані, все б зламалось. Dot product фаворизував би вектори з більшою нормою — незалежно від реальної схожості. L2 також залежить від масштабу векторів. Тільки cosine залишалась би коректною, бо вона ділить на норми і вимірює лише кут між векторами.

---

## Частина 4 — Chunking

### Вивід скрипту `05_chunking.py`

```
Вибрано 30 статей із найдовшими анотаціями (від 291 до 325 слів)

[fixed] Всього чанків: 210
[semantic] Всього чанків: 199

########## Запит: 'generative adversarial networks for image synthesis' ##########
--- Топ-5 (FIXED) ---
1. [0.7845] Pedestrian Traffic: on the Quickest Path (chunk #6.0)
2. [0.7779] Animation of virtual mannequins, robot-like simulation or motion captures (chunk #6.0)
3. [0.7718] A weight function theory of zero order basis function interpolants and smoothers (chunk #6.0)
4. [0.7715] From a set of parts to an indivisible whole. Part II (chunk #6.0)
5. [0.7698] Animation of virtual mannequins, robot-like simulation or motion captures (chunk #5.0)
--- Топ-5 (SEMANTIC) ---
1. [0.7954] Logarithms and Square Roots of Real Matrices (chunk #3.0)
2. [0.7893] Animation of virtual mannequins, robot-like simulation or motion captures (chunk #5.0)
3. [0.7806] Branching-time model checking of one-counter processes (chunk #3.0)
4. [0.7782] Animation of virtual mannequins, robot-like simulation or motion captures (chunk #2.0)
5. [0.7747] Coding for Two-User SISO and MIMO Multiple Access Channels (chunk #3.0)

########## Запит: 'convergence guarantees in optimization algorithms' ##########
--- Топ-5 (FIXED) ---
1. [0.8455] A weight function theory of zero order basis function interpolants and smoothers (chunk #3.0)
2. [0.8227] A note on the data-driven capacity of P2P networks (chunk #4.0)
3. [0.8148] A note on the data-driven capacity of P2P networks (chunk #5.0)
--- Топ-5 (SEMANTIC) ---
1. [0.8499] A weight function theory of zero order basis function interpolants and smoothers (chunk #3.0)
2. [0.8246] Bounded Mean-Delay Throughput and Non-Starvation Conditions in Aloha Network (chunk #6.0)
3. [0.8231] On the Degrees of Freedom of Finite State Compound Wireless Networks (chunk #2.0)
```

### Теоретичні запитання

**Яка стратегія дає більш осмислені чанки?**

Семантична стратегія (semantic chunking) дає більш осмислені чанки, оскільки зберігає цілісність речень. Кожен чанк відповідає завершеній думці або частині тексту з повними граматичними конструкціями. Ембеддинг семантичного чанку точніше відображає зміст цього фрагменту, бо модель не "бачить" обрізаного контексту.

**Чи є випадки розрізаних речень і як це впливає на ембеддинги?**

При fixed-size chunking розрізання речень практично гарантоване: границя чанку проводиться суворо по кількості слів без урахування структури тексту. Обрізане речення на початку або кінці чанку є "шумом" — модель намагається побудувати смисловий вектор для фрагменту без початку або без кінця думки. Результуючий ембеддинг "тягнеться" у напрямку, що не відповідає жодній конкретній ідеї, і якість пошуку за таким чанком погіршується. У семантичній стратегії такого немає, але можливе злиття речень з різних підтем в один чанк, якщо всі вони короткі.

**Як розмір overlap впливає на кількість чанків і покриття тексту?**

Більший overlap (перекриття) збільшує загальну кількість чанків: якщо крок (step = chunk_size − overlap) стає меншим, той самий текст нарізається частіше. Перевага — інформація на межі між двома чанками потрапляє принаймні в один із них повністю, зменшуючи ризик "розрізаних" контекстів при пошуку. Недолік — надмірна редундантність: схожі або майже ідентичні чанки конкурують між собою в індексі та займають більше пам'яті. Для анотацій довжиною 60–100 слів розумний overlap — 15–20 слів (~25%); для довших документів (книги, PDF) overlap 10–15% зазвичай достатній.

---

## Частина 5 — Гібридний пошук

### Вивід скрипту `06_hybrid_search.py`

```
########## Запит: 'BERT fine-tuning' ##########
--- Топ-5 BM25 ---
1. [score=11.4387] Size Does Matter (in P2P Live Streaming) (cs.NI, 2009)
2. [score=10.5755] Improved community structure detection using a modified fine tuning strategy (cs.CY, 2015)
3. [score=10.2958] Self-Improving Algorithms (cs.DS, 2011)
4. [score=10.1566] A characterization of fine words over a finite alphabet (math.CO, 2010)
5. [score=10.0506] A possible low-level explanation of "temporal dynamics of brightness induction and White's illusion" (cs.CV, 2009)
--- Топ-5 Векторний пошук (Pinecone) ---
1. [score=0.8835] Time Hopping technique for faster reinforcement learning in simulations (cs.AI, 2011)
2. [score=0.8571] Collaborative Gain in Resource Sharing Communication Networks (cs.IT, 2009)
3. [score=0.8546] Decentralized Knowledge and Learning in Strategic Multi-user Communication (cs.GT, 2008)
4. [score=0.8534] Prediction with expert advice for the Brier game (cs.LG, 2009)
5. [score=0.8503] Weak Evolvability Equals Strong Evolvability (cs.AI, 2010)
--- Топ-5 Гібридний (RRF) ---
1. [rrf=0.0164] Size Does Matter (in P2P Live Streaming) (cs.NI, 2009)
2. [rrf=0.0164] Time Hopping technique for faster reinforcement learning in simulations (cs.AI, 2011)
3. [rrf=0.0161] Improved community structure detection using a modified fine tuning strategy (cs.CY, 2015)
4. [rrf=0.0161] Collaborative Gain in Resource Sharing Communication Networks (cs.IT, 2009)
5. [rrf=0.0159] Self-Improving Algorithms (cs.DS, 2011)

########## Запит: 'Yann LeCun convolutional networks' ##########
--- Топ-5 BM25 ---
1. [score=13.5283] Network error correction for unit-delay, memory-free networks using convolutional codes (cs.IT, 2009)
2. [score=12.3413] Convolutional Entanglement Distillation (quant-ph, 2010)
3. [score=12.1370] Entanglement-Assisted Quantum Convolutional Coding (quant-ph, 2010)
--- Топ-5 Векторний пошук (Pinecone) ---
1. [score=0.8693] Random DFAs are Efficiently PAC Learnable (cs.LG, 2009)
2. [score=0.8650] Using SLP Neural Network to Persian Handwritten Digits Recognition (cs.CV, 2010)
3. [score=0.8560] Functional Multi-Layer Perceptron: a Nonlinear Tool for Functional Data Analysis (cs.NE, 2007)
--- Топ-5 Гібридний (RRF) ---
1. [rrf=0.0164] Network error correction for unit-delay, memory-free networks using convolutional codes (cs.IT, 2009)
2. [rrf=0.0164] Random DFAs are Efficiently PAC Learnable (cs.LG, 2009)
3. [rrf=0.0161] Convolutional Entanglement Distillation (quant-ph, 2010)

########## Запит: 'making computers understand human emotions from text' ##########
--- Топ-5 BM25 ---
1. [score=20.6998] Emotion capture based on body postures and movements (cs.HC, 2007)
2. [score=18.7679] Modeling the Experience of Emotion (cs.AI, 2009)
3. [score=18.3601] Ontology-Based Annotation of Multimedia Language Data for the Semantic Web (cs.DL, 2009)
--- Топ-5 Векторний пошук (Pinecone) ---
1. [score=0.8818] Identification of parameters underlying emotions and a classification of emotions (cs.AI, 2008)
2. [score=0.8739] Modeling the Experience of Emotion (cs.AI, 2009)
3. [score=0.8730] Emotion capture based on body postures and movements (cs.HC, 2007)
--- Топ-5 Гібридний (RRF) ---
1. [rrf=0.0323] Emotion capture based on body postures and movements (cs.HC, 2007)
2. [rrf=0.0323] Modeling the Experience of Emotion (cs.AI, 2009)
3. [rrf=0.0313] Identification of parameters underlying emotions and a classification of emotions (cs.AI, 2008)

=== Вплив параметра k в RRF (k=60 vs k=1) ===
--- RRF з k=1 для 'BERT fine-tuning' ---
1. [rrf=0.5000] Size Does Matter (in P2P Live Streaming) (cs.NI, 2009)
2. [rrf=0.5000] Time Hopping technique for faster reinforcement learning in simulations (cs.AI, 2011)
3. [rrf=0.3333] Improved community structure detection using a modified fine tuning strategy (cs.CY, 2015)
--- RRF з k=60 для 'BERT fine-tuning' ---
1. [rrf=0.0164] Size Does Matter (in P2P Live Streaming) (cs.NI, 2009)
2. [rrf=0.0164] Time Hopping technique for faster reinforcement learning in simulations (cs.AI, 2011)
3. [rrf=0.0161] Improved community structure detection using a modified fine tuning strategy (cs.CY, 2015)
```

### Теоретичні запитання

**Який метод дав кращий результат і чому?**

За результатами експерименту неможна однозначно сказати, що якийсь один метод завжди давав найкращі результати. Для перших двох запитів («BERT fine-tuning» та «Yann LeCun convolutional networks») ні BM25, ні векторний пошук не знайшли дійсно релевантних статей, а гібридний RRF лише об'єднав результати обох методів. Для третього запиту («making computers understand human emotions from text») векторний пошук знайшов більш тематично близькі статті, а гібридний пошук об'єднав найкращі результати BM25 і векторного пошуку. Тому саме для третього запиту гібридний метод дав найбільш збалансовану видачу.

**Чи є документи в топ-5 гібридного пошуку, яких немає в топ-5 окремих методів?**

У моєму експерименті таких документів не було. Усі документи, що потрапили до топ-5 гібридного пошуку, вже були присутні у топ-5 BM25 або векторного пошуку. RRF не створює нові результати, а лише об'єднує та переранжовує результати, отримані різними методами. Теоретично можливо, що документ, який займає нижчі позиції в обох списках, завдяки сумарному RRF-балу потрапить до топ-5 гібридного пошуку, але в цьому експерименті такого не спостерігалося.

**Як зміна параметра k в RRF впливає на видачу (k=60 vs k=1)?**

У моєму експерименті зміна параметра k з 1 до 60 не змінила порядок документів у топ-5. В обох випадках ранжування залишилося однаковим, змінилися лише значення RRF-оцінок. При k=1 різниця між оцінками документів була більшою (наприклад, 0.5000, 0.3333, 0.2500), а при k=60 оцінки стали значно ближчими одна до одної (близько 0.0164–0.0159). Це пояснюється тим, що більше значення k зменшує вплив позиції документа у вихідних списках і робить ваги більш рівномірними. У цьому експерименті це не вплинуло на порядок видачі, але на інших даних може призвести до зміни ранжування.

---

## Порівняльна таблиця методів пошуку

| Запит | BM25 (топ-1) | Векторний (топ-1) | Гібридний RRF (топ-1) |
|-------|-------------|------------------|----------------------|
| `BERT fine-tuning` | Size Does Matter (in P2P Live Streaming) | Time Hopping technique for faster RL | Size Does Matter (in P2P Live Streaming) |
| `Yann LeCun convolutional networks` | Network error correction... convolutional codes | Random DFAs are Efficiently PAC Learnable | Network error correction... convolutional codes |
| `making computers understand human emotions from text` | Emotion capture based on body postures | Identification of parameters underlying emotions | Emotion capture based on body postures |

*Гібридний пошук комбінує сильні сторони обох методів: точний пошук термінів від BM25 і семантичне розуміння від векторного пошуку.*

---

## Частина 6 — Аналіз і висновки

**1. Семантичний пошук vs BM25**

`BERT fine-tuning` — BM25 знайшов статті, де є слова "fine" або "tuning" в інших контекстах (наприклад, "fine tuning strategy" або "fine words over a finite alphabet"), але не статті про BERT. Векторний пошук також не знайшов статей про BERT, хоча серед результатів були роботи, пов'язані з машинним навчанням.

`Yann LeCun convolutional networks` — BM25 знайшов статті зі словом "convolutional", але вони стосувалися convolutional codes і квантових кодів, а не нейронних мереж. Векторний пошук повернув статті про машинне навчання та нейронні мережі (SLP, MLP, PAC learning), що тематично ближче до запиту, хоча й не про Yann LeCun.

`making computers understand human emotions from text` — обидва методи знайшли релевантні статті про емоції.

Загальне правило: BM25 найкраще працює, коли ключові слова запиту присутні в документах. Векторний пошук корисніший для описових запитів або коли важливий зміст і контекст, а не точний збіг слів.

**2. Вплив розміру чанка**

Розмір чанка впливає на якість пошуку. Якщо чанк занадто маленький (10–15 слів), він містить мало контексту, тому модель може не зрозуміти зміст тексту. Це може призвести до того, що релевантна інформація буде розбита на кілька окремих чанків і жоден із них не буде достатньо інформативним. Якщо чанк занадто великий (500+ слів), у ньому змішуються різні теми. Ембеддинг такого чанка усереднює зміст, через що пошук стає менш точним: потрібна інформація може "загубитися" серед нерелевантного тексту.

Оптимального універсального розміру не існує — він залежить від задачі та типу документів. Для більшості задач пошуку часто використовують чанки приблизно 200–500 слів, інколи з невеликим перекриттям (overlap), щоб не втрачати інформацію на межі чанків.

У моєму експерименті використовувалися чанки по 60 слів з overlap 15 слів (fixed, 210 чанків) та максимум 60 слів (semantic, 199 чанків) для 30 статей з анотаціями обсягом 291–325 слів. Для запиту `convergence guarantees in optimization algorithms` semantic chunking дав трохи вищий score (0.8499 проти 0.8455 для fixed). Це показує, що в цьому випадку трохи більші, семантично цілісні чанки дали кращий результат, хоча різниця була невеликою.

**3. Невідповідна метрика (euclidean vs cosine для нормалізованих векторів)**

Якщо створити Pinecone-індекс з метрикою `euclidean` (L2), але використовувати specter2_base, що повертає нормалізовані вектори, результати ранжування будуть ідентичні cosine. Ось математичне обґрунтування: для одиничних векторів a і b:

```
‖a - b‖² = ‖a‖² - 2(a · b) + ‖b‖² = 1 - 2(a · b) + 1 = 2 - 2·cosine(a, b)
```

Мінімізація L2² ⟺ мінімізація `−cosine(a,b)` ⟺ максимізація cosine. Тобто ранжування однакове. Однак числові значення скорів будуть різними (L2 повертає відстань, cosine — схожість у межах [-1, 1]), що ускладнює інтерпретацію. Якщо ж вектори *не* нормалізовані, то L2 і cosine дають різні результати, і вибір невірної метрики призведе до хибного ранжування.

**4. Обмеження Pinecone Starter і масштабування**

У безкоштовному тірі Starter зіштовхуємось з двома основними обмеженнями: один індекс на акаунт і максимум 100 000 векторів. У цьому завданні ми вже потребували трьох індексів (`arxiv-papers`, `arxiv-chunks-fixed`, `arxiv-chunks-semantic`), що перевищує ліміт — довелося або видаляти старі, або використовувати окремі акаунти. При датасеті у 10 мільйонів статей Pinecone Starter повністю непридатний.

Для масштабу 10M статей є кілька шляхів: (а) Pinecone Standard/Enterprise — платний тір знімає всі ліміти, але ціна зростає пропорційно до кількості векторів; (б) Self-hosted Qdrant або Weaviate — open-source рішення з підтримкою шардингу і реплікацій на власній інфраструктурі; (в) FAISS + зовнішнє сховище — FAISS-індекс на диску (IVF_FLAT або HNSW) при 10M векторів займає ~30 GB RAM для 768-dim float32, що реально на хмарному інстансі. Метадані при цьому зберігаються окремо в PostgreSQL або Elasticsearch, а ID-маппінг підтягується після пошуку. Такий підхід дешевший, але вимагає більше DevOps-роботи.

