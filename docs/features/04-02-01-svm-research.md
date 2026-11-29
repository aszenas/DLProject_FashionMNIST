# 4.2.1 – SVM: modellkutatás és kísérlettervezés

## 1. Feladat adatai

| Megnevezés | Érték |
|---|---|
| Felelős | Máté |
| Feature branch | `feature/05-02-01-svm` |
| Modell | Support Vector Machine, RBF kernel (C-SVC) |
| Kapcsolódó feladat | 5.2.1 – SVM implementáció és optimalizálás |

## 2. Feladat célja

A nemlineáris SVM alkalmazásának megtervezése a Fashion-MNIST ruházati képosztályozási feladaton. A modell a Logistic Regression lineáris döntési határához képest rugalmasabb osztályozást tesz lehetővé, míg a mélytanulási modellekhez képest kézzel meghatározott bemeneti jellemzőkre épít.

A vizsgálat célja, hogy megállapítsuk, hogyan befolyásolja a regularizáció, az RBF kernel paraméterezése és az adatreprezentáció a prediktív teljesítményt, a modellméretet, valamint a tanítás és az inferencia számítási költségét.

## 3. Elméleti háttér és modellválasztás

### 3.1. Support Vector Machine

Az SVM felügyelt osztályozási módszer, amely a két osztály közötti döntési határt úgy keresi meg, hogy a lehető legnagyobb legyen a margin, vagyis a határ és a legközelebbi releváns tanítópontok közötti távolság. Cortes és Vapnik [1] a módszert olyan adatokra is kiterjesztette, amelyek nem különíthetők el tökéletesen. A soft-margin SVM ezért bizonyos mértékű hibát megenged a jobb általánosítás érdekében.

Két osztály esetén, ahol $y_i \in \{-1,+1\}$, a C-SVC optimalizálási problémája a következő [2]:

$$
\min_{w,b,\xi}\; \frac{1}{2}\lVert w\rVert^2 + C\sum_{i=1}^{N}\xi_i
$$

$$
y_i(w^T\phi(x_i)+b)\geq 1-\xi_i,\qquad \xi_i\geq0
$$

Az $x_i$ a tanítóminta, $\phi$ a jellemzőtérbeli leképezés, $w$ és $b$ a döntési határ paraméterei, $\xi_i$ pedig a margin megsértését megengedő változó. A $C>0$ érték a margin maximalizálása és a tanítási hibák büntetése közötti egyensúlyt szabályozza. Kis C erősebb regularizációt jelent, nagy C esetén a modell nagyobb hangsúlyt helyez a tanítóadatokhoz való illeszkedésre.

### 3.2. RBF kernel és a gamma szerepe

A Fashion-MNIST osztályai a nyers pixeltérben nem feltétlenül választhatók szét lineárisan. Ezért a Gaussian/RBF (Radial Basis Function) kernelt alkalmazzuk, amely a minták hasonlóságát a következőképpen számítja [2, 5]:

$$
K(x,z)=\exp(-\gamma \lVert x-z\rVert^2)
$$

A kernel lehetővé teszi a nemlineáris döntési határ kialakítását anélkül, hogy a magas dimenziójú leképezést explicit elő kellene állítani. A bináris döntési pontszám a support vectorokra épül:

$$
f(x)=\sum_{i\in SV}\alpha_i y_i K(x_i,x)+b
$$

A $\gamma$ paraméter azt szabályozza, hogy egy support vector milyen távolságban befolyásolja a döntési függvényt. Túl alacsony gamma esetén a döntési határ túlságosan sima lehet, túl magas értéknél túlilleszkedés fordulhat elő.

A scikit-learn `gamma="scale"` beállítása $1/(d\operatorname{Var}(X_{train}))$, míg az `"auto"` értéke $1/d$, ahol $d$ a jellemzők száma [5]. A gamma tényleges numerikus értéke tehát az előfeldolgozástól is függhet. A PCA, a standardizálás és a HOG hatásait ebből a szempontból is értelmezzük.

### 3.3. Többosztályos SVM és modellkomplexitás

A Fashion-MNIST tíz kategóriát tartalmaz. A scikit-learn `SVC` implementációja a LIBSVM-re épül, amely one-vs-one (OvO) stratégiával minden osztálypárhoz bináris osztályozót tanít [2, 5].

$$
\frac{K(K-1)}{2}=\frac{10\cdot9}{2}=45
$$

Az előrejelzés a páronkénti döntések összesítésével történik. A modell kimenete 0–9 közötti osztálycímke. A support vectorok darabszáma függ a tanítómintáktól, a regularizációtól és a kerneltől; emiatt az SVM modellmérete és inferenciaköltsége is változhat a kísérletek között.

| Előnyök | Korlátok |
|---|---|
| Nemlineáris döntési határok | Nagy tanítóhalmazon költséges modellillesztés |
| Konvex bináris optimalizálási probléma | A predikció költsége függ a support vectorok számától |
| A C és gamma segítségével szabályozható komplexitás | Érzékeny a hiperparaméterekre és a jellemzők skálájára |
| Alkalmazható különféle képi jellemzőkre | Nem tanul automatikusan hierarchikus képi jellemzőket |

### 3.4. Kapcsolódó eredmények és adatreprezentáció

A Fashion-MNIST eredeti publikációjában Xiao és munkatársai [3] az RBF kerneles SVC esetén C=1 mellett 87,9%-os, C=10 mellett 89,7%-os tesztpontosságot közöltek. Az eredeti benchmark öt ismétlés átlagát adja meg a hivatalos teszthalmazon. A projekt 50 000 tanító és 10 000 validációs mintás protokollja ettől eltér, ezért ezek az eredmények szakirodalmi referenciák, a saját validációs teljesítmény még mérendő.

Dalal és Triggs [4] HOG jellemzőkkel és lineáris SVM-mel vizsgálta az objektumfelismerést, és a lokális gradiensirányok, illetve a blokkos kontrasztnormalizálás jelentőségét mutatta be. Ez motiválja a ruházati képek körvonalainak és textúrájának HOG-reprezentációval történő vizsgálatát. Az eltérő adathalmaz és kernel miatt a publikált eredményből nem következik garantált pontosságjavulás.

A projekt [EDA dokumentációja](03-01-eda.md) szerint az átlagképek alapján különösen a Coat–Shirt (0,9874), Pullover–Coat (0,9841), Pullover–Shirt (0,9832) és T-shirt/top–Shirt (0,9489) párok mutatnak nagy koszinusz-hasonlóságot. A confusion matrixok elemzésében megvizsgáljuk, hogy az SVM és az alternatív jellemzők javítják-e ezen kategóriák elkülönítését.

## 4. Bemeneti adatok és előfeltételek

- Adatforrás: Fashion-MNIST [3], `load_dataset()`.
- Közös stratifikált split: `load_split()`, `data/splits.npz`, seed 42.
- Training: 50 000; validation: 10 000; official test: 10 000 kép.
- Közös ML preprocessing: `build_ml_datasets()`, változatlan implementációval.
- Baseline: 784 elemű, 0–1 tartományú float32 pixelvektorok. Az SVC a belső számításaihoz megfelelő adattípusra konvertálhatja a bemenetet.
- Opcionális előfeldolgozás: StandardScaler, PCA, HOG; az illesztést igénylő lépések kizárólag a tanítóhalmazon illeszkednek.
- Kimenet: egész osztálycímkék 0–9 között, a `predict()` metódussal. A `decision_function()` pontszámai nem osztályvalószínűségek.
- Könyvtárak: scikit-learn 1.6.1, NumPy, scikit-image, pandas, Matplotlib és joblib, a közös `requirements.txt` szerint.

## 5. Megvalósítási terv

- `src/models/ml/svm.py`: önálló, paraméterezhető `build_svm()` modellgyár.
- `tests/test_svm.py`: baseline-paraméterek, módosítható hiperparaméterek és kis adathalmazon végzett fit/predict ellenőrzése.
- `notebooks/05_svm_cpu.ipynb`: lokális CPU alternatíva, elkülönített `runs/svm_cpu/` kimenetekkel.
- `notebooks/05_svm_colab.ipynb`: a végleges eredményeket előállító notebook; SVC tanítás CPU-n, gyorsított RBF predikció Tesla T4 GPU-n.
- `src/models/ml/svm_inference.py`: kötegelt PyTorch RBF predikció a Colab notebookhoz.
- `artifacts/svm/<run_id>/`: `model.joblib`, `preprocessor.joblib` és `config.json`. A modellállományok lokálisan tárolódnak; a konfigurációk Gitbe kerülhetnek.
- `results/experiments/svm_experiments.csv`, `svm_final_metrics.csv`, `svm_classification_report.csv`: a közös eredménystruktúra szerint.
- `results/figures/svm/`: a mért kísérleti eredmények ábrái.
- `docs/features/05-02-01-svm-training.md`: a megvalósítás, tényleges eredmények és a tervhez képesti eltérések dokumentációja.

A notebook új futásazonosítóval ment minden eltérő kísérletet. A betanított modellek és preprocesszorok a konfigurációval együtt visszatölthetők, az elkészült futások ismételt tanítása nélkül.

## 6. Baseline konfiguráció

| Paraméter | Érték | Indoklás |
|---|---|---|
| kernel | rbf | Nemlineáris döntési határ |
| C | 1.0 | Alapértelmezett regularizáció és referenciakonfiguráció |
| gamma | scale | A bemeneti jellemzők varianciájához igazodó kernelparaméter |
| tol | 0.001 | Az optimalizáció leállási toleranciája |
| max_iter | -1 | Nincs előre rögzített iterációs limit |
| cache_size | 1024 MB | Kernelgyorsítótár, a rendelkezésre álló RAM alapján módosítható |
| shrinking | True | A LIBSVM optimalizálási heurisztikája |
| class_weight | None | Kiegyensúlyozott osztályeloszlás |
| probability | False | A címkealapú értékeléshez nincs szükség valószínűségekre |
| seed | 42 | Közös projektbeállítás; SVC-ben a random_state a valószínűségbecsléshez kapcsolódik |
| standardize | False | Közös ML baseline |
| pca_components | None | Nincs dimenziócsökkentés |
| use_hog | False | Nyers pixelreprezentáció |

Az SVC tanítása CPU-n történik. A `probability=False` mellett elmarad a valószínűségbecslés belső ötszörös keresztvalidációja [5]. A log loss ezért nem része a tervezett SVM-kísérleteknek; a közös exportban szükség esetén üres értékként szerepel.

## 7. Kísérleti terv

| Run ID | Eltérés a baseline-tól | Hipotézis |
|---|---|---|
| SVM-00 | Nincs | Referencia a további kísérletekhez |
| SVM-01 | C=0.1 | Erősebb regularizáció, kisebb illeszkedési kockázat, esetleges underfitting |
| SVM-02 | C=10.0 | Rugalmasabb illeszkedés, potenciális pontosságjavulás vagy overfitting |
| SVM-03 | gamma="auto" | A kernel kiterjedésének megváltoztatása a nyers pixelreprezentáción |
| SVM-04 | standardize=True | A jellemzők eltérő skáláinak hatása a távolságokra |
| SVM-05 | pca_components=84 | Dimenziócsökkentés, potenciálisan gyorsabb tanítás és inferencia |
| SVM-06 | pca_components=187 | Nagyobb információmegőrzés az SVM-05-höz képest |
| SVM-07 | use_hog=True | A lokális körvonal- és textúrajellemzők hatása |
| SVM-08 | Legígéretesebb kompatibilis konfigurációk kombinálása | Javulhat a pontosság vagy a teljesítmény/költség arány |

Az egyedi kísérletek egy konfigurációs tényezőt módosítanak a baseline-hoz képest. Az adattól függő tényleges gammaérték változhat az előfeldolgozás módosításakor; ezt is rögzítjük. A standardizálás, PCA és HOG külön vizsgálandó, majd indokolt esetben kombinálható a validáció alapján kiválasztott C és gamma értékekkel.

| Adatreprezentáció | Jellemzők száma | Megjegyzés |
|---|---:|---|
| Baseline / StandardScaler | 784 | Nyers pixelvektor |
| PCA 84 | 84 | Az EDA alapján kb. 90% megőrzött variancia |
| PCA 187 | 187 | Az EDA alapján kb. 95% megőrzött variancia |
| HOG | 1296 | A meglévő ML-pipeline konfigurációja: 9 irány, 4×4 pixel/cella, 2×2 cella/blokk |

A tanítás előtt kis, stratifikált tanítórészhalmazon technikai próba végezhető a futásidő és memóriaigény felmérésére. A próba nem kerül a teljes adathalmazon végzett kísérletekkel azonos rangsorba. A végleges baseline és optimalizált jelöltek a közös 50 000/10 000 felosztást használják.

A prioritás a baseline, a C és gamma vizsgálata, valamint legalább egy alternatív adatreprezentáció. A teljes futásszám a mért baseline időigénye alapján pontosítható. Új konfiguráció indoklása dokumentálandó; félbeszakított vagy nem konvergens futás nem tekinthető végleges modellnek.

## 8. Értékelési protokoll és vizualizációk

- Minden összehasonlítható kísérlet ugyanazokat a mentett train/validation indexeket használja, a teszthalmazt modellválasztásra nem használjuk.
- Accuracy, Macro F1, Macro Precision és Macro Recall a tanító- és validációs halmazon; accuracy gap = train accuracy − validation accuracy.
- Konvergencia: `fit_status_`, `n_iter_` (45 osztálypár iterációszáma) és esetleges figyelmeztetések.
- Komplexitás: összes és osztályonkénti support vectorok száma (`n_support_`), jellemzőszám, a mentett modell és preprocessor bájtban/MiB-ben mért mérete.
- A tárolt számszerű modellértékek száma reprodukálhatóan a `support_vectors_`, `dual_coef_` és `intercept_` elemszámának összegeként rögzíthető. Ez eltér a neurális hálózatok tanítható paraméterszámától.
- A közös ML előfeldolgozás és a `fit()` futásidejét külön mérjük. A jelenlegi ML-builder mindhárom halmazt transzformálja; ezt az előfeldolgozási idő értelmezésénél jelezzük.
- Inferencia: a már előfeldolgozott 10 000 validációs mintán egy bemelegítő `predict()`, majd öt mérés mediánja másodpercben, illetve mintánként milliszekundumban, Anna ML-protokolljával egyezően.
- Naplózzuk a futásazonosítót, konfigurációt, tényleges gammaértéket, seedet, hardvert, szoftververziókat és az eredményeket.
- Modellválasztás: csökkenő validation accuracy, majd csökkenő Macro F1, ezt követően növekvő modellméret. Teljes egyezés esetén a futásazonosító szerinti sorrend dönt. A baseline is részt vesz a rangsorban; javulást csak tényleges mérési eredmény alapján állítunk.
- Végül a baseline és kiválasztott konfiguráció visszatöltése, a validációs metrikák ellenőrzése, export a 6.1-es modellösszehasonlításhoz. A hivatalos test értékelése a 6.1-ben történik.

### Tervezett vizualizációk

| Fájl a `results/figures/svm/` mappában | Tartalom |
|---|---|
| `baseline_confusion_matrix.png` | 10×10-es validációs confusion matrix |
| `optimized_confusion_matrix.png` | A kiválasztott modell validációs confusion matrixa, azonos skálán |
| `baseline_performance.png` | Training és validation accuracy és macro F1 |
| `optimized_performance.png` | Ugyanezek a metrikák a kiválasztott konfiguráción |
| `class_performance_comparison.png` | Baseline és optimalizált modell osztályonkénti F1-mutatója |
| `experiment_baseline_comparison.png` | A kísérletek validation accuracy különbsége a baseline-hoz képest, százalékpontban |
| `experiment_efficiency_comparison.png` | Tanítási idő, inferenciaidő, modellméret |
| `support_vectors_per_class.png` | Osztályonkénti support vectorok száma, baseline és optimalizált változat |
| `eda_error_analysis.png` | A kiválasztott, vizuálisan hasonló kategóriapárok kölcsönös tévesztései |

Az ábrák Anna Logistic Regression notebookjának vizuális konvencióit követik: PNG, 200 DPI, fehér háttér, angol tengelyfeliratok, azonos osztálysorrend. A baseline színe `#8FA7BD`, az optimalizált modellé `#0F1B2A`, a javulást kiemelő zöld `#7CA672`, a romlást jelölő piros `#C47E86`. A confusion matrix közös kék színátmenetet kap.

Az RBF-SVM nem rendelkezik a Logistic Regressionhez hasonló, közvetlenül 28×28 képpontszintű lineáris osztálysúlyokkal. A support vectorok vizsgálata ezért relevánsabb. Az SVM solver iterációszáma nem feleltethető meg a DL epochszámának; a tanulási görbe helyett a kontrollált kísérletek teljesítményét hasonlítjuk össze.

## 9. Korlátok és következő lépések

A LIBSVM-alapú SVC tanítási költsége a mintaszámmal legalább négyzetesen nőhet [5]. A baseline teljes futásideje ezért meghatározza, mennyi konfigurációt vizsgálhatunk meg. A különböző mérési környezetekből származó futásidők közvetlen összehasonlítása korlátozott.

A kísérletek egyetlen, közösen rögzített adatfelosztáson alapulnak. A konfigurációk és hipotézisek ezen a ponton tervek. A tényleges implementáció, mért eredmények, eltérések, megfigyelések és következtetések az 5.2.1-es dokumentációban szerepelnek majd.

## 10. Felhasznált források

1. Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20, 273–297. https://doi.org/10.1007/BF00994018
2. Chang, C.-C., & Lin, C.-J. (2011). LIBSVM: A Library for Support Vector Machines. *ACM Transactions on Intelligent Systems and Technology*, 2(3), Article 27. https://doi.org/10.1145/1961189.1961199. Szerzői, frissített implementációs leírás: https://www.csie.ntu.edu.tw/~cjlin/papers/libsvm.pdf
3. Xiao, H., Rasul, K., & Vollgraf, R. (2017). Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms. arXiv:1708.07747, preprint, 3. táblázat. https://arxiv.org/abs/1708.07747
4. Dalal, N., & Triggs, B. (2005). Histograms of Oriented Gradients for Human Detection. *IEEE CVPR*, 886–893. https://doi.org/10.1109/CVPR.2005.177. Szerzői teljes szöveg: https://lear.inrialpes.fr/people/triggs/pubs/Dalal-cvpr05.pdf
5. Scikit-learn 1.6.1 – SVC. https://scikit-learn.org/1.6/modules/generated/sklearn.svm.SVC.html
