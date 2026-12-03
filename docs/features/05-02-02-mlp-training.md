# 5.2.2 – MLP implementáció és optimalizálás

## 1. Feladat adatai

| Megnevezés | Érték |
|---|---|
| Felelős | Máté |
| Feature branch | `feature/05-02-02-mlp` |
| Kapcsolódó kutatás | [4.2.2 – MLP](04-02-02-mlp-research.md) |
| Notebook | `notebooks/06_mlp.ipynb` |
| Modellmodul | `src/models/dl/mlp.py` |
| Training modul | `src/training/dl.py` |
| Unit tesztek | `tests/test_mlp.py` |

## 2. Feladat célja és megvalósítás

A Fashion-MNIST osztályozásához egy paraméterezhető, teljesen összekapcsolt neurális hálózat készült. A baseline a 28×28 pixeles képet 784 elemű vektorrá lapítja, két ReLU-aktivációs rejtett réteget (256, 128) és tíz kimeneti logitot használ. A modell a közös DL preprocessingre és training frameworkre épül.

| Lépés | Megvalósítás |
|---|---|
| Adatbetöltés | Közös split és DataLoader, training-only standardizálás opcionálisan. |
| Baseline | Adam, 0,001 learning rate, 64-es batch size, 10 epoch, cross-entropy loss. |
| Optimalizálás | Hét egyedi változtatás, majd a három legjobb beállítás kombinálása. |
| Modellválasztás | Validációs accuracy, macro F1 és modellméret alapján. |
| Értékelés | Checkpointok, epochonkénti metrikák, futásidők, osztályonkénti F1 és confusion matrixok. |

A teljes kísérleti terv megvalósult: 9 konfiguráció és összesen 90 tanítási epoch futott le Google Colab Tesla T4 GPU-n. A hivatalos teszthalmaz nem vett részt a modellválasztásban.

## 3. Kísérleti eredmények

| Run | Eltérés a baseline-tól | Best epoch | Val. accuracy | Val. Macro F1 | Eltérés (pp) | Training idő (s) |
|---|---|---:|---:|---:|---:|---:|
| MLP-00 | Baseline | 10 | 89,61% | 89,54% | 0,00 | 152,04 |
| MLP-01 | Rejtett rétegek: 512, 256 | 8 | 89,78% | 89,81% | +0,17 | 155,35 |
| MLP-02 | Dropout: 0,3 | 9 | 89,02% | 89,01% | −0,59 | 153,05 |
| MLP-03 | Learning rate: 0,0005 | 10 | 89,51% | 89,43% | −0,10 | 147,05 |
| MLP-04 | Weight decay: 0,0001 | 10 | 89,34% | 89,26% | −0,27 | 147,06 |
| MLP-05 | Batch size: 128 | 10 | 89,47% | 89,47% | −0,14 | 139,50 |
| MLP-06 | Standardizálás | 8 | 89,87% | 89,84% | +0,26 | 254,76 |
| MLP-07 | CosineAnnealingLR | 10 | 90,20% | 90,18% | +0,59 | 148,92 |
| MLP-08 | MLP-07 + MLP-06 + MLP-01 | 10 | **90,92%** | **90,91%** | **+1,31** | 255,91 |

A legjobb egyedi változtatás a CosineAnnealingLR volt. A standardizálás és a szélesebb rejtett rétegek szintén javították a validációs accuracy-t. Az MLP-08 ezeket kombinálta. A kisebb learning rate, dropout, weight decay és nagyobb batch size a vizsgált beállítások és 10 epoch mellett nem előzte meg a baseline-t.

## 4. Baseline és optimalizált modell

| Metrika | MLP-00 | MLP-08 |
|---|---:|---:|
| Training accuracy | 92,09% | 95,26% |
| Validation accuracy | 89,61% | 90,92% |
| Validation Macro F1 | 89,54% | 90,91% |
| Validation loss | 0,29826 | 0,27491 |
| Accuracy gap | 2,48 pp | 4,34 pp |
| Tanítási idő | 152,04 s | 255,91 s |
| Teljes validációs inferencia (medián) | 1,18 s | 1,96 s |
| Tanítható paraméterek | 235 146 | 535 818 |
| Checkpoint mérete | 0,90 MiB | 2,05 MiB |

Az optimalizált modell 1,31 százalékponttal javította a validációs pontosságot, nagyobb számítási és tárolási költség mellett. A training–validation accuracy gap 2,48-ról 4,34 százalékpontra nőtt, így a nagyobb kapacitás a túlilleszkedés fokozott kockázatára utal. A dropout csökkentette ezt a rést (1,43 pp), de a validációs pontosságot is.

Az MLP-08 mind a tíz osztályban magasabb F1-score-t ért el. A legnagyobb javulás a Shirt (+3,10 pp), Pullover (+2,31 pp) és Dress (+2,24 pp) osztályban történt. A Shirt mindkét modell legnehezebb osztálya maradt (F1: 71,93% → 75,03%). Ez összhangban van az EDA felsőruházati kategóriák közötti vizuális hasonlóságot jelző eredményeivel.

## 5. Eredményfájlok

| Fájl / mappa | Tartalom |
|---|---|
| `results/experiments/mlp_experiments.csv` | Mind a 9 kísérlet konfigurációja és metrikái |
| `results/experiments/mlp_epoch_history.csv` | 90 epoch tanítási és validációs metrikái |
| `results/experiments/mlp_final_metrics.csv` | Baseline és kiválasztott modell metrikái |
| `results/experiments/mlp_classification_report.csv` | Osztályonkénti validációs precision, recall és F1 |
| `results/figures/mlp/` | Tanulási görbék, confusion matrixok, osztályonkénti teljesítmény, pontosság- és hatékonysági összehasonlítás (5 ábra) |
| `artifacts/mlp/MLP-00`–`MLP-08` | Mentett modellek és konfigurációk |

A Colab ZIP-archívum 27 eredményfájlját helyileg visszaállítottuk. A `.pt` checkpointokat és a ZIP-archívumot a projekt `.gitignore` szabályai kizárják a Git-verziókezelésből.

## 6. Reprodukálhatóság, tanulságok és korlátok

- A közös split 50 000 training, 10 000 validation és 10 000 official test képet tartalmaz; seed: 42.
- A standardizálás statisztikái kizárólag a tanítóhalmazból származnak. A legjobb checkpointot validációs eredmények alapján választjuk ki.
- A futtatás Google Colab Tesla T4 GPU-n, Python 3.13.16, PyTorch 2.14.1+cu130 és Torchvision 0.29.1+cu130 környezetben történt.
- A kísérletek egyetlen splitre és seedre támaszkodnak. További seedekkel ellenőrizhető lenne az eredmények stabilitása.
- Az MLP nem tartja meg explicit módon a pixelek térbeli szomszédságát; ez korlát a konvolúciós architektúrákhoz képest.
- A hardverkörnyezet és az adat-előfeldolgozás befolyásolja az időket, ezért a CPU- és GPU-eredmények futásideje közvetlenül nem összehasonlítható.
- Az official test eredményeket a közös 6.1-es értékelési szakaszban a kiválasztott checkpointokból kell meghatározni, újratanítás nélkül.
