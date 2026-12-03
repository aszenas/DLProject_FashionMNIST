# 4.2.2 – MLP: modellkutatás és kísérlettervezés

## 1. Feladat adatai

| Megnevezés | Érték |
|---|---|
| Felelős | Máté |
| Feature branch | `feature/05-02-02-mlp` |
| Modell | Multilayer Perceptron (MLP) |

## 2. Feladat célja

Az MLP a hagyományos ML és a konvolúciós neurális hálózatok közötti összehasonlításban teljesen összekapcsolt mélytanulási referenciát ad. A cél a modellkapacitás, regularizáció, tanulási ráta és előfeldolgozás hatásának vizsgálata.

## 3. Elméleti háttér és modellválasztás

A neurális hálózat egymásra épülő lineáris rétegekből és nemlineáris aktivációs függvényekből áll. A rejtett réteg a bemeneti jellemzők kombinációit tanulja meg. Rumelhart és munkatársai [1] a backpropagation módszerével megmutatták, hogyan lehet a hibát a rétegeken keresztül visszaterjesztve a súlyokat optimalizálni.

Az egyes rejtett rétegek számítása:

$$
h^{(l)}=\operatorname{ReLU}(W^{(l)}h^{(l-1)}+b^{(l)})
$$

$$
\operatorname{ReLU}(z)=\max(0,z)
$$

A kimeneti réteg tíz logitot ad. A cross-entropy veszteség célja a helyes osztály valószínűségének növelése:

$$
\mathcal L=-\log \frac{e^{z_y}}{\sum_{k=0}^{9}e^{z_k}}
$$

A CrossEntropyLoss maga kezeli a log-softmax műveletet, ezért a hálózat nem alkalmaz külön softmaxot a kimeneten. Az Adam optimizer a gradiens első és második momentumának becslésével adaptálja a paraméterfrissítést [2].

A dropout tanításkor véletlenszerűen nulláz aktivációkat, ezzel csökkentheti a rejtett neuronok együttadaptálódását [3]. Validációkor a dropout kikapcsol. A weight decay a túlságosan nagy súlyokat büntető regularizációként vizsgálandó. A cosine scheduler fokozatosan változtatja a learning rate-et; a közös modul egy ciklust alkalmaz, warm restart nélkül [4].

| Előnyök | Korlátok |
|---|---|
| Nemlineáris jellemzőkombinációk tanulása | A lapítás nem teszi explicitté a képek térbeli szomszédságát |
| Egyszerű rétegstruktúra | Nagyobb hálózatnál nőhet a túlilleszkedés |
| GPU-n hatékony mátrixműveletek | Érzékenység a tanítási beállításokra |
| Könnyen paraméterezhető kapacitás | A CNN-ek súlymegosztásával szemben minden bemeneti pozícióhoz külön súly tartozik |

A Fashion-MNIST tíz osztályból és 70 000, 28×28 méretű szürkeárnyalatos képből áll [5]. A [projekt EDA-ja](03-01-eda.md) a felsőruházati kategóriák átlagképei között nagy vizuális hasonlóságot talált. Az MLP validációs confusion matrixa segítségével megvizsgáljuk, mely kategóriák elkülönítése nehéz, és hogyan változik a regularizált modell teljesítménye.

## 4. Bemenet és architektúra

A közös `load_dataset()`, `load_split()` és `build_dataloaders()` kódokat használjuk. Training: 50 000, validation: 10 000, official test: 10 000. A baseline nyers, 0–1 közé skálázott tenzorokat kap; a lapítás az MLP része.

| Réteg | Bemenet → kimenet | Paraméter |
|---|---|---:|
| Flatten | 1×28×28 → 784 | 0 |
| Linear + ReLU | 784 → 256 | 200 960 |
| Linear + ReLU | 256 → 128 | 32 896 |
| Linear | 128 → 10 | 1 290 |
| Összesen | | **235 146** |

A dropout mindkét rejtett réteg után paraméterezhető. A nagyobb 512–256 architektúra 535 818 tanítható paramétert tartalmaz; a dropout nem növeli a paraméterszámot.

## 5. Megvalósítás

A `src/models/dl/mlp.py` tartalmazza a modellgyárat, a `tests/test_mlp.py` a dimenziókat és taníthatóságot ellenőrzi. A `notebooks/06_mlp.ipynb` a közös DL training frameworkre építi a kísérleteket, Colab GPU-t használhat. A checkpoint, konfiguráció, CSV és ábrák a meglévő repó struktúrájába kerülnek.

## 6. Baseline konfiguráció

| Paraméter | Érték |
|---|---|
| Rejtett rétegek | 256, 128 |
| Aktiváció | ReLU |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Epoch | 10 |
| Batch size | 64 |
| Loss | CrossEntropyLoss |
| Dropout | 0.0 |
| Weight decay | 0.0 |
| Scheduler | None |
| Standardize | False |
| Augmentation | None |
| Seed | 42 |

Azonos maximális epochkeret és az Anna/Beni által használt közös tanítási modul alkalmazása. A legjobb epoch kiválasztása validation accuracy, Macro F1, majd korábbi epoch alapján történik. A meglévő framework minden epochot végrehajt; külön patience alapú early stoppingot nem alkalmazunk.

## 7. Kísérleti terv

| Run ID | Eltérés | Hipotézis |
|---|---|---|
| MLP-00 | Baseline | Kiinduló modell |
| MLP-01 | 512, 256 rejtett neuron | Nagyobb kapacitás, esetleges overfitting |
| MLP-02 | Dropout 0.3 | Javulhat az általánosítás |
| MLP-03 | Learning rate 0.0005 | Finomabb paraméterfrissítés |
| MLP-04 | Weight decay 0.0001 | Csökkenhet a túlilleszkedés |
| MLP-05 | Batch size 128 | Eltérő gradiensbecslés és futásidő |
| MLP-06 | Standardizálás | Eltérő bemeneti skála hatása |
| MLP-07 | CosineAnnealingLR | Fokozatosan csökkenő tanulási ráta |
| MLP-08 | Legjobb egyedi beállítások kombinálása | Potenciális teljesítményjavulás |

Az egyedi kísérletek egy tényezőt változtatnak. A standardizálás statisztikáit kizárólag a training halmazból számoljuk. A kombinált konfiguráció a validációs eredmények alapján kerül összeállításra, ha új konfigurációt eredményez.

## 8. Értékelés és exportálás

A modellválasztás validation accuracy, Macro F1, majd modellméret alapján történik. A tanulási görbék epochonként rögzítik a training és validation loss, accuracy és Macro F1 értékeket. Minden futásnál mérjük a tanítási időt, a teljes és forward-only inferenciaidőt (öt mérés mediánja), a paraméterszámot és a checkpoint méretét. A CPU/GPU és könyvtárverziók a kísérleti CSV-ben szerepelnek.

A `results/experiments/mlp_*` fájlok tartalmazzák az eredményeket, az epoch historyt, a baseline és optimalizált metrikákat, valamint a classification reportot. Az `artifacts/mlp/<run_id>/` alatt CPU-ra hordozható state_dict és konfiguráció készül. Az ábrák a közös palettát követik: learning curves, confusion matrix, osztályonkénti F1, baseline-eltérés és hatékonysági összehasonlítás.

A hivatalos teszthalmaz értékelése a 6.1-ben történik. A futásidőket eltérő hardver esetén ennek megfelelően kell értelmezni.

## 9. Források

1. Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature*, 323, 533–536. https://doi.org/10.1038/323533a0
2. Kingma, D. P., & Ba, J. (2015). Adam: A Method for Stochastic Optimization. *ICLR*. https://arxiv.org/abs/1412.6980
3. Srivastava, N. et al. (2014). Dropout: A Simple Way to Prevent Neural Networks from Overfitting. *JMLR*, 15, 1929–1958. https://jmlr.org/papers/v15/srivastava14a.html
4. Loshchilov, I., & Hutter, F. (2017). SGDR: Stochastic Gradient Descent with Warm Restarts. *ICLR*. https://arxiv.org/abs/1608.03983
5. Xiao, H., Rasul, K., & Vollgraf, R. (2017). Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms. arXiv:1708.07747. https://arxiv.org/abs/1708.07747
