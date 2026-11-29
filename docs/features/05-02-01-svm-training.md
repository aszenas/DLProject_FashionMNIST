# 5.2.1 – SVM implementáció és optimalizálás

## 1. Feladat adatai

| Megnevezés | Érték |
|---|---|
| Felelős | Máté |
| Feature branch | `feature/05-02-01-svm` |
| Kapcsolódó kutatás | [4.2.1 – SVM](04-02-01-svm-research.md) |
| Végleges eredmények notebookja | `notebooks/05_svm_colab.ipynb` |
| Lokális CPU alternatíva | `notebooks/05_svm_cpu.ipynb` |
| Modellmodul | `src/models/ml/svm.py` |
| GPU-s predikció | `src/models/ml/svm_inference.py` |
| Unit tesztek | `tests/test_svm.py` |

## 2. Megvalósítás és futtatási környezet

A Fashion-MNIST osztályozásához scikit-learn SVC modellt használunk RBF kernellel, a közös ML preprocessing és adatfelosztás alkalmazásával. A többosztályos osztályozás 45 osztálypár döntéseinek összesítésével történik. A baseline beállítása: C=1, gamma=`scale`, 784 nyers pixeljellemző, seed=42.

| Lépés | Megvalósítás |
|---|---|
| Adatbetöltés | Közös 50 000/10 000/10 000 split, ML preprocessing. |
| Baseline | RBF SVC tanítása és validációja. |
| Optimalizálás | C, gamma, standardizálás, PCA, HOG, majd kombinált konfiguráció. |
| Modellválasztás | Validációs accuracy, macro F1, majd modellméret alapján. |
| Értékelés | Training és validation metrikák, futásidő, support vectorok, confusion matrixok és osztályonkénti F1. |

**A végleges betanított modellek, preprocesszorok, konfigurációk, CSV-fájlok és diagramok kizárólag a `05_svm_colab.ipynb` sikeres Google Colab futtatásából származnak.** Az SVC illesztése (`fit`) a Colab CPU-ján történt, az RBF predikciókat pedig a Tesla T4 GPU-n futó, kötegelt, double precision (FP64) PyTorch implementáció gyorsította. Az eredeti scikit-learn modellformátum és a közös ML pipeline változatlan maradt. A GPU-s segédmodul a modell support vectorai és együtthatói alapján számolja ki a kernelértékeket és az osztálypárok döntéseit.

A lokális `05_svm_cpu.ipynb` megmarad CPU-n futtatható alternatívaként; korábbi kimenetei a részleges CPU-futtatáshoz tartoznak, nem a végleges méréshez. Az új CPU-futtatások a `runs/svm_cpu/` mappába mentenek, így nem írják felül a Colab eredményeit. A Colab notebook a Google Drive-on tárolja eredményeit, amelyeket az `svm_gpu_results.zip` csomagból importáltunk a repóba.

## 3. Kísérleti eredmények

| Run | Eltérés a baseline-tól | Val. accuracy | Val. Macro F1 | Eltérés (pp) | Training idő (s) |
|---|---|---:|---:|---:|---:|
| SVM-00 | Baseline | 89,65% | 89,60% | 0,00 | 216,36 |
| SVM-01 | C=0,1 | 85,67% | 85,50% | −3,98 | 351,32 |
| SVM-02 | C=10 | 90,94% | 90,92% | +1,29 | 193,42 |
| SVM-03 | Gamma=auto | 86,01% | 85,86% | −3,64 | 294,59 |
| SVM-04 | StandardScaler | 89,61% | 89,54% | −0,04 | 254,99 |
| SVM-05 | PCA, 84 komponens | 89,35% | 89,31% | −0,30 | 32,49 |
| SVM-06 | PCA, 187 komponens | 89,82% | 89,79% | +0,17 | 51,96 |
| SVM-07 | HOG jellemzők | 90,75% | 90,73% | +1,10 | 384,13 |
| SVM-08 | C=10 + HOG | **91,45%** | **91,44%** | **+1,80** | 402,10 |

Mind a kilenc kísérlet sikeresen konvergált (`fit_status=0`). Az SVM-02 és SVM-07 adta a legnagyobb egyedi javulást; az SVM-08 ezeket kombinálta. A kisebb C és a `gamma=auto` a vizsgált konfigurációban lényegesen gyengébb eredményt adott. A standardizálás nem javította a baseline-t.

A PCA a bemeneti dimenziót és a modellméretet jelentősen csökkentette: 84 komponensnél a teljes mentett pipeline 13,60 MiB, a validációs accuracy 89,35%; 187 komponensnél 27,54 MiB és 89,82%. Ezek költséghatékony alternatívák a legpontosabb modellhez képest.

## 4. Baseline és optimalizált modell

| Metrika | SVM-00 | SVM-08 |
|---|---:|---:|
| Training accuracy | 91,05% | 99,99% |
| Validation accuracy | 89,65% | 91,45% |
| Validation Macro F1 | 89,60% | 91,44% |
| Accuracy gap | 1,40 pp | 8,54 pp |
| Bemeneti jellemzők | 784 | 1 296 |
| Support vectorok | 17 810 | 19 827 |
| Tanítási idő | 216,36 s | 402,10 s |
| Validációs inferencia (GPU, medián) | 1,30 s | 2,37 s |
| Modellméret | 109,05 MiB | 198,84 MiB |

A HOG lokális gradiensirányokat és alakjellemzőket reprezentál, amelyek a ruházati képek elkülönítésében hasznosnak bizonyultak. Az optimalizált modell 1,80 százalékponttal javította a validációs pontosságot, azonban a tanítási pontosság közel 100%-os lett, és az accuracy gap nőtt. Ez a túlilleszkedés magasabb kockázatát jelzi.

Az SVM-08 mind a tíz kategóriában magasabb F1-score-t ért el; a legnagyobb javulások a Pullover (+4,17 pp), Shirt (+3,94 pp) és Coat (+2,92 pp) kategóriákban voltak. A Shirt továbbra is a legnehezebb osztály (F1: 72,64% → 76,58%). Ez összhangban van az EDA felsőruházati kategóriák közötti hasonlóságot jelző eredményeivel.

## 5. CPU és GPU predikció összevetése

A CPU-s notebookban a 10 000 validációs képen mért baseline inferencia mediánja 355,34 s, a Colab GPU-s notebookban 1,30 s volt. Ez körülbelül 274-szeres különbség a két mérési környezet között; a hardverek eltérése miatt nem kontrollált benchmark. Az SVC tanítása mindkét esetben CPU-n történik.

A Colab notebook minden kísérletnél összevetette a GPU-s és az eredeti SVC osztálypredikcióit 128 validációs mintán; mind a kilenc ellenőrzés sikeres volt. A korábbi lokális CPU-futtatás nyolc lezárt kísérletének validációs accuracy- és Macro F1-értékei is megegyeztek a megfelelő Colab kísérletek értékeivel (a lebegőpontos ábrázolás pontosságán belül). Ez nem jelenti minden lehetséges bemenet teljes körű predikciós azonosságának igazolását.

## 6. Eredményfájlok

| Fájl / mappa | Tartalom |
|---|---|
| `results/experiments/svm_experiments.csv` | Mind a 9 Colab kísérlet konfigurációi, metrikái és futásideje |
| `results/experiments/svm_final_metrics.csv` | Baseline és optimalizált modell |
| `results/experiments/svm_classification_report.csv` | Osztályonkénti validációs metrikák |
| `results/figures/svm/` | Kilenc eredményábra: confusion matrixok, performance, kísérletek, hatékonyság, support vectorok és EDA hibaanalízis |
| `artifacts/svm/SVM-00`–`SVM-08` | Kísérletenként `model.joblib`, `preprocessor.joblib` és `config.json` |

A három CSV, kilenc diagram és 27 artifact (összesen 39 fájl) a Colab ZIP-archívumából származik. A `.joblib` állományokat és a ZIP-backupot a `.gitignore` kizárja a Git-verziókezelésből; a konfigurációk, metrikák és diagramok verziózhatók.

## 7. Reprodukálhatóság, tanulságok és korlátok

- A közös split 50 000 tanító, 10 000 validációs és 10 000 hivatalos tesztképet tartalmaz; seed: 42.
- A StandardScaler és a PCA illesztése kizárólag a training halmazon történik. Az összes modellválasztási döntés a validációs eredményeken alapul.
- A végleges futtatás: Google Colab, CPU-s scikit-learn 1.6.1, Tesla T4 GPU-s PyTorch 2.14.1+cu130, Python 3.13.16 és NumPy 2.4.6.
- Az SVM `probability=False` beállítása miatt nem számoltunk kalibrált osztályvalószínűségeket vagy log loss-t.
- A GPU-s gyorsítás megoldotta a helyi CPU-futtatás predikciós szűk keresztmetszetét a modellformátum megváltoztatása nélkül. Az SVC tanítási költsége és a nagy modellméret továbbra is korlát.
- A hiperparaméter-eredmények egyetlen splitre és seedre vonatkoznak; a végleges test-set értékelés a közös 6.1-es feladat része, a mentett modellek újratanítása nélkül.
