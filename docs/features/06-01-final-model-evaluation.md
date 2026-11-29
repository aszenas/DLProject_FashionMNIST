# 6.1 – Végleges modellértékelés és modellösszehasonlítás

## 1. Feladat célja és értékelési módszertan

| Megnevezés | Érték |
|---|---|
| Felelős | Máté |
| Feature branch | `feature/06-01-final-model-evaluation` |
| Adathalmaz | Fashion-MNIST |
| Összehasonlított modellek | Logistic Regression, Random Forest, SVM, MLP, Simple CNN, ResNet-18 |
| Értékelt konfigurációk | 6 baseline és 6 optimalizált modell |
| Notebook | [08_final_model_comparison.ipynb](../../notebooks/08_final_model_comparison.ipynb) |

A vizsgálat célja a hagyományos gépi tanulási és mélytanulási megközelítések prediktív teljesítményének, komplexitásának és hatékonyságának összehasonlítása. A modellek közös adatfelosztást használtak: 50 000 training, 10 000 validation és 10 000 független test minta, rögzített, 42-es random seed mellett. Az optimalizált konfigurációk kiválasztása a validációs eredmények alapján történt; a teszthalmaz eredményeit további hiperparaméter-hangolásra nem használtuk.

A végleges összehasonlítás a korábban exportált mérési eredményekből készült. Az egységes [eredménytábla](../../results/experiments/final_model_comparison.csv) mind a 12 konfigurációhoz tartalmazza a közös metrikákat, a [részletező JSON](../../results/experiments/final_model_details.json) pedig megőrzi a modellspecifikus paramétereket és az eredeti forrásrekordokat. A Simple CNN hiányzó training és validation mezőit a saját kísérleti naplójából egészítettük ki; a Random Forest végleges adatait a kiválasztott futásazonosító alapján rendeltük össze.

Az accuracy a helyesen osztályozott minták arányát, a Macro F1 az osztályonkénti F1-score értékek súlyozatlan átlagát fejezi ki. A teszthalmaz kiegyensúlyozott, osztályonként 1000 képet tartalmaz. Az összehasonlítás leíró jellegű, egyetlen adatfelosztásra és seedre vonatkozik. A teljes körű osztályonkénti hibaanalízist korlátozza, hogy nem minden modellhez áll rendelkezésre egységes teszt confusion matrix.

## 2. Összesített mérési eredmények

| Modell | Run ID | Változat | Train accuracy | Val. accuracy | Test accuracy | Test Macro F1 |
|---|---|---|---:|---:|---:|---:|
| Logistic Regression | LR-00 | Baseline | 88,19% | 86,15% | 84,20% | 84,13% |
| Logistic Regression | LR-07 | Optimalizált | 91,92% | 88,67% | 88,44% | 88,41% |
| Random Forest | RF-00 | Baseline | 100,00% | 88,36% | 87,31% | 87,15% |
| Random Forest | RF-10 | Optimalizált | 99,42% | 88,44% | 87,27% | 87,12% |
| SVM | SVM-00 | Baseline | 91,05% | 89,65% | 87,98% | 87,90% |
| SVM | SVM-08 | Optimalizált | 99,99% | 91,45% | 91,34% | 91,33% |
| MLP | MLP-00 | Baseline | 92,09% | 89,61% | 88,51% | 88,42% |
| MLP | MLP-08 | Optimalizált | 95,26% | 90,92% | 89,69% | 89,66% |
| Simple CNN | CNN-00 | Baseline | 95,55% | 92,51% | 91,95% | 91,92% |
| Simple CNN | CNN-03 | Optimalizált | 98,18% | 92,89% | 92,40% | 92,42% |
| ResNet-18 | RN-00 | Baseline | 98,80% | 93,39% | 92,55% | 92,54% |
| ResNet-18 | RN-07 | Optimalizált | 96,75% | 94,94% | **94,08%** | **94,06%** |

A teljes vizsgálat legmagasabb test accuracy és Macro F1 értékét a ResNet-18 optimalizált konfigurációja érte el. A két metrika valamennyi modellnél közel esik egymáshoz; ez a kiegyensúlyozott adathalmaz összesített teljesítményéről ad információt, de önmagában nem igazolja az egyes osztályok azonos pontosságú felismerését.

## 3. Baseline és optimalizált modellek összehasonlítása

| Modell | Val. accuracy változása (pp) | Test accuracy változása (pp) | Test Macro F1 változása (pp) |
|---|---:|---:|---:|
| Logistic Regression | +2,52 | +4,24 | +4,28 |
| Random Forest | +0,08 | −0,04 | −0,04 |
| SVM | +1,80 | +3,36 | +3,43 |
| MLP | +1,31 | +1,18 | +1,24 |
| Simple CNN | +0,38 | +0,45 | +0,50 |
| ResNet-18 | +1,55 | +1,53 | +1,52 |

![Baseline és optimalizált modellek tesztteljesítménye](../../results/figures/final_comparison/baseline_optimized_performance.png)

![A hiperparaméter-optimalizálás hatása](../../results/figures/final_comparison/optimization_gain.png)

Hatból öt modellnél nőtt a teszthalmazon mért accuracy és Macro F1. A legnagyobb pontosságjavulást a Logistic Regression (+4,24 pp) és az SVM (+3,36 pp) érte el. A Random Forest optimalizált konfigurációja a validációs halmazon 0,08 százalékponttal jobb pontosságot adott, a teszthalmazon azonban 0,04 százalékponttal alacsonyabbat. Ez négy helyes osztályozással kevesebbet jelent a 10 000 elemű teszthalmazon; több ismétlés vagy bizonytalansági becslés nélkül nem tekinthető igazolt teljesítményromlásnak. A validáció alapján kiválasztott RF-konfigurációt a teszteredmény alapján nem cseréltük le.

A teljes, kerekítetlen metrikák és az eltérések a [final_optimization_summary.csv](../../results/experiments/final_optimization_summary.csv) fájlban találhatók.

## 4. Hagyományos ML-modellek összehasonlítása

| Modell | Optimalizált futás | Adatreprezentáció | Test accuracy | Test Macro F1 |
|---|---|---|---:|---:|
| Logistic Regression | LR-07 | HOG, 1296 jellemző | 88,44% | 88,41% |
| Random Forest | RF-10 | Skálázott nyers pixelek, 784 jellemző | 87,27% | 87,12% |
| SVM | SVM-08 | HOG, 1296 jellemző | **91,34%** | **91,33%** |

### Logistic Regression és a lineáris megközelítés

A Logistic Regression a bemeneti jellemzőtérben lineáris döntési függvényt alkalmaz. A nyers pixeles LR-00 84,20%-os test accuracy-t ért el, míg az azonos C=1 regularizációt, de HOG jellemzőket használó LR-07 pontossága 88,44%. A HOG a lokális gradiensirányokból képzett reprezentációval a ruhadarabok körvonalairól és textúrájáról ad információt. Az eredmény azt mutatja, hogy a megfelelő adatreprezentáció egy egyszerűbb osztályozó teljesítményét is érdemben javíthatja.

### Random Forest és a nemlineáris faalapú megközelítés

A Random Forest baseline konfigurációja 100, nem korlátozott maximális mélységű döntési fából állt. Az RF-10 200 fát és 20-as maximális mélységet alkalmazott, változatlan nyers pixelreprezentáció mellett. A baseline tesztpontossága 87,31%, az optimalizált változaté 87,27%. A training accuracy 100,00%-ról 99,42%-ra csökkent, a tesztpontosság viszont lényegében változatlan maradt. A több fa és a mélység korlátozása ebben a kombinációban nem adott mérhető, érdemi általánosítási előnyt. Az optimalizált Logistic Regression 1,17 százalékponttal előzte meg az RF-10-et; a nemlineáris architektúra önmagában nem garantál jobb teljesítményt a megfelelően reprezentált bemenetű lineáris modellnél.

### RBF-SVM és a kernelalapú osztályozás

Az RBF kernel nemlineáris döntési határok kialakítását teszi lehetővé. Az SVM-08 a baseline C=1 értékét C=10-re növelte, és a nyers pixeleket HOG jellemzőkkel helyettesítette. A magasabb C a training osztályozási hibáit erősebben bünteti; a HOG eltérő jellemzőteret biztosít a kernel számára. A kombináció 91,34%-os tesztpontosságot ért el, 2,90 százalékponttal megelőzve az optimalizált Logistic Regressiont és 4,07 százalékponttal a Random Forest optimalizált változatát. Az optimalizált SVM support vectorainak száma 19 827, a baseline-é 17 810; a magasabb prediktív teljesítményhez nagyobb tárolási és számítási igény is társul.

Az ML-modellek eredményei alapján a nemlineáris kernel és a megfelelő képi jellemzőreprezentáció kombinációja bizonyult a legeredményesebbnek. Az SVM kombinált kísérletében a C és a HOG együttesen változott, ezért a teljes tesztpontosság-javulás nem tulajdonítható kizárólag az egyik tényezőnek.

Részletes konfigurációk és optimalizálási kísérletek: [Logistic Regression](05-01-01-logistic-regression-training.md), [Random Forest](05-03-random-forest.md), [SVM](05-02-01-svm-training.md).

## 5. Mélytanulási modellek összehasonlítása

| Modell | Optimalizált futás | Fő módosítás | Tanítható paraméterek | Test accuracy | Test Macro F1 |
|---|---|---|---:|---:|---:|
| MLP | MLP-08 | 512–256 rejtett egység, standardizálás, cosine scheduler | 535 818 | 89,69% | 89,66% |
| Simple CNN | CNN-03 | Standardizálás | 421 642 | 92,40% | 92,42% |
| ResNet-18 | RN-07 | Dropout, RandomAffine, cosine scheduler | 11 172 810 | **94,08%** | **94,06%** |

### MLP és a teljesen összekapcsolt architektúra

Az MLP a 28×28-as képeket 784 elemű vektorrá lapítja, majd teljesen összekapcsolt rétegeken keresztül tanul nemlineáris reprezentációt. A baseline 256 és 128 rejtett egységéhez képest az optimalizált változat 512 és 256 egységet, standardizált bemenetet és CosineAnnealingLR schedulert alkalmazott. A test accuracy 88,51%-ról 89,69%-ra javult. Az MLP a lapítás után nem alkalmaz külön, lokális térbeli mintázatok tanulására kialakított konvolúciós struktúrát.

### Simple CNN és a térbeli jellemzők tanulása

A Simple CNN két konvolúciós réteg és pooling műveletek segítségével a képek térbeli szerkezetéből tanul jellemzőket. A CNN-03 a CNN-00 architektúráját változatlanul megtartotta, és a training halmaz statisztikáiból számított standardizálást alkalmazott. A test accuracy 91,95%-ról 92,40%-ra javult. Az optimalizált CNN 2,71 százalékponttal pontosabb az MLP-08-nál, miközben kevesebb tanítható paraméterrel rendelkezik (421 642 a 535 818-cal szemben). Ez a súlymegosztásra és a lokális képi mintázatok kihasználására épülő architektúra kedvező paraméterhatékonyságára utal.

### ResNet-18 és a reziduális architektúra

A ResNet-18 mélyebb konvolúciós architektúrája reziduális kapcsolatokat alkalmaz, amelyek támogatják a gradiens áramlását a rétegek között. A modellt a Fashion-MNIST egycsatornás, kis felbontású bemenetéhez adaptáltuk, előtanított súlyok nélkül. Az RN-07 0,3-as dropoutot, training-only RandomAffine augmentációt és CosineAnnealingLR schedulert alkalmazott. A test accuracy 92,55%-ról 94,08%-ra javult, a tanítható paraméterszám változatlan maradt. Az optimalizált ResNet-18 1,68 százalékponttal múlta felül a Simple CNN-t és 4,39 százalékponttal az MLP-t.

A konvolúciós modellek a vizsgált konfigurációkban következetesen jobb tesztteljesítményt értek el a teljesen összekapcsolt architektúránál. Az eredmények összhangban vannak a térbeli jellemzőkinyerés jelentőségével, ugyanakkor a különböző optimalizálási és regularizációs beállítások miatt a teljesítménykülönbség nem vezethető vissza kizárólag az architektúrára vagy a hálózat mélységére.

Részletes konfigurációk és tanítási eredmények: [MLP](05-02-02-mlp-training.md), [Simple CNN](05-03-simple-cnn.md), [ResNet-18](05-01-02-resnet18-training.md).

## 6. Hagyományos ML és DL modellek összevetése

| Helyezés az optimalizált modellek között | Modell | Modellcsalád | Test accuracy | Test Macro F1 |
|---:|---|---|---:|---:|
| 1. | ResNet-18 | DL | 94,08% | 94,06% |
| 2. | Simple CNN | DL | 92,40% | 92,42% |
| 3. | SVM | ML | 91,34% | 91,33% |
| 4. | MLP | DL | 89,69% | 89,66% |
| 5. | Logistic Regression | ML | 88,44% | 88,41% |
| 6. | Random Forest | ML | 87,27% | 87,12% |

A baseline konfigurációk esetében mindhárom DL-modell magasabb tesztpontosságot ért el a három hagyományos ML-modellnél. Az optimalizálást követően a Simple CNN és ResNet-18 továbbra is megelőzte az összes hagyományos modellt, de az SVM 1,65 százalékponttal pontosabb lett az MLP-nél. A mélytanulási megközelítés előnye tehát nem önmagában a neurális hálózat alkalmazásából következik; a képi struktúrához illeszkedő architektúra és a bemeneti reprezentáció egyaránt meghatározó.

A hagyományos ML-modellek előre definiált jellemzőkön végzik az osztályozást, míg a CNN és a ResNet-18 a térbeli jellemzőket a tanítás során, közvetlenül a képből tanulja meg. A legjobb ML-konfiguráció (SVM-08) és a legjobb DL-konfiguráció (RN-07) közti tesztpontosság-különbség 2,74 százalékpont. A prediktív teljesítmény önmagában nem elegendő a gyakorlati modellválasztáshoz: a modellméretet, a tanítási és inferenciaköltséget, valamint a mérési környezeteket is figyelembe kell venni.

## 7. Általánosítás és túlilleszkedés

A tanítóhalmaz és a független teszthalmaz pontosságkülönbségét (`train accuracy − test accuracy`) százalékpontban adjuk meg. A `validation accuracy − test accuracy` különbség azt mutatja, mennyivel változott a teljesítmény a konfigurációválasztáshoz használt validációs halmazról a független teszthalmazra áttérve. A mutatók egyetlen adatfelosztáson mért, leíró értékek.

| Modell | Train–test rés, baseline (pp) | Train–test rés, optimalizált (pp) | Val.–test eltérés, baseline (pp) | Val.–test eltérés, optimalizált (pp) |
|---|---:|---:|---:|---:|
| Logistic Regression | 3,99 | 3,48 | 1,95 | 0,23 |
| Random Forest | 12,69 | 12,15 | 1,05 | 1,17 |
| SVM | 3,07 | 8,65 | 1,67 | 0,11 |
| MLP | 3,58 | 5,57 | 1,10 | 1,23 |
| Simple CNN | 3,60 | 5,78 | 0,56 | 0,49 |
| ResNet-18 | 6,25 | 2,67 | 0,84 | 0,86 |

![Training, validation és test accuracy az optimalizált modelleknél](../../results/figures/final_comparison/generalization_gaps.png)

- **Random Forest:** mindkét változatnál ez a legnagyobb train–test rés. A baseline 100,00%-os training accuracy mellett 87,31%-ot ért el a teszten. A mélységkorlátot használó változatnál a rés 12,69-ről 12,15 százalékpontra csökkent, de a tesztpontosság nem javult. A magas tanítási teljesítmény és az attól jelentősen elmaradó tesztpontosság túlilleszkedésre utal.
- **SVM:** az optimalizált konfiguráció 99,99%-os training accuracy-t és 91,34%-os test accuracy-t ért el. A train–test rés 3,07-ről 8,65 százalékpontra nőtt, miközben a tesztpontosság 3,36 százalékponttal javult. A két megfigyelés nem ellentmondás: a modell a teszten is javult, de a tanítóhalmazon ennél többet. A 0,11 százalékpontos val.–test eltérés azt mutatja, hogy a két, tanításhoz nem használt halmazon mért pontosság közel állt egymáshoz.
- **MLP és Simple CNN:** mindkét optimalizált változat tesztpontossága javult, miközben a train–test rés nőtt. A kísérletek így javulást mutatnak a független teszten, de nem a tanító- és tesztteljesítmény közötti különbség csökkenését.
- **ResNet-18:** az optimalizált modell tanítási pontossága csökkent (98,80% → 96,75%), tesztpontossága javult (92,55% → 94,08%), a train–test rés pedig 6,25-ről 2,67 százalékpontra csökkent. Ez a minta összhangban van a dropoutot és a training-only augmentációt is tartalmazó konfiguráció jobb általánosításával. Az egyes módosítások önálló hatása ebből a kombinált eredményből nem állapítható meg.

A tesztpontosság és a train–test rés eltérő kérdésekre ad választ: az előbbi az új mintákon elért teljesítményt, az utóbbi a tanító- és teszthalmaz közötti eltérést mutatja. Egy kisebb rés önmagában nem jelent jobb modellt, egy nagyobb résből pedig nem következik, hogy az optimalizálás rontotta a teszteredményt. A megfigyeléseket egyetlen seed, adatfelosztás és a különböző modellkonfigurációk mellett kell értelmezni.

## 8. Számítási hatékonyság és modellméret

### 8.1. Tanítási idő és tárolási költség

| Modell | Tanítás, baseline → optimalizált (s) | Tanítási környezet | Modellméret, baseline → optimalizált (MiB) |
|---|---:|---|---:|
| Logistic Regression | 68,07 → 38,23 | Helyi CPU | 0,061 → 0,100 |
| Random Forest | 9,88 → 19,64 | Helyi CPU; végső újraillesztés | 116,13 → 201,92 |
| SVM | 216,36 → 402,10 | Google Colab, CPU | 109,05 → 198,84 |
| MLP | 152,04 → 255,91 | Google Colab, Tesla T4 GPU | 0,90 → 2,05 |
| Simple CNN | 366,22 → 974,99 | Helyi CPU | 1,61 → 1,61 |
| ResNet-18 | 643,34 → 625,85 | Google Colab, Tesla T4 GPU | 42,69 → 42,69 |

![Mentett modellméret és mért tanítási idő logaritmikus skálán](../../results/figures/final_comparison/model_resource_costs.png)

A táblázat a naplózott tanítási időt közli, az előfeldolgozás külön mért ideje nélkül. A Logistic Regression HOG-változatának modellillesztése rövidebb volt, mint a baseline-é (38,23 vs. 68,07 s), de az előfeldolgozással együtt a naplózott idő 70,58-ról 82,80 s-ra nőtt. A két szám eltérő kérdésre ad választ: a rövidebb modellillesztés nem feltétlenül jelent rövidebb teljes munkafolyamatot. Az SVM illesztése Colabban CPU-n történt; a validációs predikció GPU-s gyorsítása nem része az itt közölt tanítási időnek. A Simple CNN hosszabb mért tanítási ideje a ResNet-18-hoz képest nem bizonyítja, hogy az architektúrája lassabb: előbbi helyi CPU-n, utóbbi Colab GPU-n futott.

A méret a mentett modellfájl mérete, nem a futás közbeni memóriaigény. Az összesítő CSV `pipeline_size_mib` mezője a modell és a külön mentett preprocesszor együttes méretét adja meg. A legkisebb mentett modell a Logistic Regression; a legnagyobb optimalizált állomány a Random Foresté (201,92 MiB), amelyet az SVM követ (198,84 MiB). A Simple CNN és a ResNet-18 esetében az optimalizálás nem változtatta meg érdemben a modellméretet. A ResNet-18 optimalizált checkpointja megközelítőleg 26,5-szer akkora, mint a Simple CNN-é.

### 8.2. Teszthalmazon mért inferenciaidő

A mérések 10 000 tesztmintára vonatkoznak. A tesztinferencia CPU-n történt, de nem minden modellnél azonos processzoron és azonos mérési határokkal.

| Modell | Tesztinferencia, baseline → optimalizált (s) | Mit tartalmaz az időmérés? |
|---|---:|---|
| Logistic Regression | 0,037 → 0,066 | Predikció előfeldolgozott jellemzőkön |
| Random Forest | 0,096 → 0,177 | Predikció előfeldolgozott jellemzőkön |
| SVM | 8,061 → 24,229 | Előfeldolgozás és osztálypredikció |
| MLP | 1,895 → 3,531 | Adatbetöltés a DataLoaderből, eszközre mozgatás és osztálypredikció |
| Simple CNN | 2,449 → 2,733 | DataLoader, eszközre mozgatás és forward pass |
| ResNet-18 | 46,435 → 46,619 | DataLoader, eszközre mozgatás és forward pass |

A Logistic Regression és a Random Forest mérése nem tartalmazza a képek jellemzőinek előállítását, ezért a feltüntetett idő nem hasonlítható közvetlenül az előfeldolgozást is magában foglaló SVM-időhöz. Az SVM és az MLP tesztmérése ugyanazon helyi CPU-n, egy bemelegítés után öt ismétlés mediánjával készült. Ebben a mérési környezetben az optimalizált MLP előfeldolgozást is tartalmazó kiértékelése rövidebb volt az optimalizált SVM-énél (3,53 vs. 24,23 s), az SVM viszont magasabb tesztpontosságot ért el (91,34% vs. 89,69%). A külön mért modellpredikció előfeldolgozott bemeneten rendre 0,138 és 14,757 s volt; a teljes idő és az előfeldolgozott bemeneten mért részidő nem cserélhető fel. A többi modell közzétett időadatai a saját mérési környezetüket jellemzik; ellenőrzött, egységes hardveres sebességrangsor nem állítható fel belőlük.

## 9. Modellválasztás a felhasználási cél szerint

| Cél | Ajánlott konfiguráció | Test accuracy | Test Macro F1 | Mentett pipeline-méret |
|---|---|---:|---:|---:|
| Maximális pontosság | **ResNet-18 (RN-07)** | **94,08%** | **94,06%** | 42,69 MiB |
| Minimális tárhelyigény | **Logistic Regression (LR-00)** | 84,20% | 84,13% | **0,061 MiB** |
| Pontosság–méret kompromisszum | **Simple CNN (CNN-03)** | 92,40% | 92,42% | **1,61 MiB** |

Az RN-07 a 12 vizsgált változat közül mindkét tesztmetrikában első. A CNN-03 a 92% tesztpontosságot elérő konfigurációk közül a legkisebb mentett pipeline: a ResNet-18-hoz képest 1,68 százalékponttal alacsonyabb pontosságért körülbelül 26,5-szer kisebb állományt kell tárolni. A 92%-os küszöb szemléltető felhasználási feltétel, nem a konfigurációk kiválasztásához használt szabály. Ha elsődleges a minimális tárhelyigény, az LR-00 a legkisebb; körülbelül 0,100 MiB tárolási keret mellett az LR-07 4,24 százalékponttal jobb tesztpontosságot ad.

![Tesztpontosság és mentett pipeline-méret a hat optimalizált modellnél](../../results/figures/final_comparison/accuracy_size_tradeoff.png)

Az optimalizált változatok között a Logistic Regression, a Simple CNN és a ResNet-18 alkotja a pontosság–méret határvonalat: egyikhez sincs egyszerre kisebb és legalább ugyanolyan pontos alternatíva ebben a hatos mezőnyben. A kompromisszum itt a pontosságra és a tárolási méretre vonatkozik, nem a futás közbeni memóriaigényre vagy késleltetésre. Az eltérő mérési körülmények miatt az inferenciaidő nem része a kijelölésnek. A teszteredmények a rögzített konfigurációk utólagos összevetésére szolgálnak, nem további hangolásra.

## 10. Kutatási kérdések és hipotézisek értékelése

Az értékelés a [problémadefinícióban előzetesen rögzített hipotéziseket](02-03-problem-definition.md) követi. Az összteljesítmény összehasonlításához a független teszteredményeket, az egyes előfeldolgozási és tanítási módosítások elemzéséhez a megfelelő validációs kísérleteket használjuk. Az értékelés leíró: nem statisztikai hipotézisvizsgálat.

| Hipotézis | Eredeti feltételezés | Értékelés | Mérési eredmény és értelmezés |
|---|---|---|---|
| **H1 – A konvolúciós modellek teljesítménye** | A Simple CNN és a ResNet-18 várhatóan magasabb pontosságot és Macro F1-et ér el, mint az MLP és a hagyományos ML-modellek. | **Alátámasztott** | A Simple CNN és a ResNet-18 mind a baseline, mind az optimalizált összehasonlításban megelőzte az MLP-t és az összes hagyományos ML-modellt test accuracy és Macro F1 szerint. Az optimalizált CNN-03 92,40%, az RN-07 94,08%, a legjobb ML-modell (SVM-08) 91,34% tesztpontosságot ért el. A megfigyelés a vizsgált architektúrákra és erre az adathalmazra vonatkozik. |
| **H2 – Nemlinearitás és modellkomplexitás** | A nemlineáris modellektől jobb teljesítményt várunk, mint a lineáris Logistic Regressiontől. Az ML-modellek között az RBF-SVM-től várjuk a legjobb eredményt, a DL-modellek között a ResNet-18 várhatóan a legjobb lesz, vagy a Simple CNN-hez hasonlóan teljesít. | **Részben alátámasztott** | Az SVM volt a legpontosabb ML-modell, a ResNet-18 a legpontosabb DL-modell. A nemlineáris modellek előnye azonban nem volt általános: a HOG-os Logistic Regression 88,44%-ot ért el, szemben az optimalizált Random Forest 87,27%-ával. A Simple CNN az MLP-nél kevesebb tanítható paraméterrel is pontosabb volt, így a nagyobb paraméterszám önmagában nem garantál jobb teljesítményt. |
| **H3 – Számítási igény és pontosság–méret kompromisszum** | A Logistic Regression a kisebb számítási igényű modellek közé tartozik, a ResNet-18 pedig várhatóan a legnagyobb igényű DL-modell. Az RBF-SVM illesztése növekvő mintaszám mellett költséges lehet; a Simple CNN várhatóan jó pontosság–komplexitás kompromisszumot ad. | **Részben alátámasztott** | A Logistic Regression igényelte a legkevesebb tárhelyet, a ResNet-18 pedig a három DL-modell közül a legnagyobb mentett állományt. A CNN-03 92,40%-os pontosságot ért el 1,61 MiB méret mellett, szemben az RN-07 94,08%-ával és 42,69 MiB-jával. Az eltérő hardverek és mérési határok miatt nincs egységes futásidő-rangsor; az SVM tanítási idejének mintaszámfüggését nem vizsgáltuk. |
| **H4 – Adatreprezentáció és előfeldolgozás** | A HOG javíthatja az ML-modellek teljesítményét, a PCA pedig mérsékelheti a számítási igényt a pontosság jelentős részének megőrzésével. A StandardScaler hatása várhatóan relevánsabb az SVM és a Logistic Regression esetében, mint a Random Forestnél; a tanításkori augmentáció javíthatja a DL-modellek általánosítását. | **Részben alátámasztott** | A hatás technika- és modellfüggő. A kontrollált validációs kísérletek és a végső tesztkiértékelés eltérő kérdésekre adnak választ; a részmegfigyeléseket alább különítjük el. |
| **H5 – Hiperparaméter-optimalizálás** | A hiperparaméter-hangolás és a regularizáció várhatóan a modellek többségénél javít a baseline teljesítményén. A javulás modellenként eltérhet, és nem feltétlenül csökkenti az erőforrásigényt. | **Alátámasztott** | Hatból öt modellnél nőtt a tesztpontosság és a Macro F1. A pontosságjavulás +0,45 és +4,24 százalékpont között volt, míg a Random Forestnél −0,04 százalékpontot mértünk. A javulás nem járt minden esetben kisebb erőforrásigénnyel: például az SVM modellfájlja 109,05-ről 198,84 MiB-ra nőtt. |

**H4 részmegfigyelései a kísérleti naplók alapján:**

- **HOG:** azonos C=1 mellett a Logistic Regression tesztpontossága 84,20%-ról 88,44%-ra nőtt (LR-00 → LR-07). Az SVM önálló HOG-kísérlete validáción +1,10 százalékpontot hozott (SVM-00 → SVM-07), míg a Random Forestnél −1,12 százalékpontot mértünk (RF-00 → RF-08). Az SVM-08 tesztjavulása nem tulajdonítható csak a HOG-nak, mert a C is változott.
- **PCA:** 187 komponenssel az SVM validációs pontossága 89,65%-ról 89,82%-ra változott, miközben a mért illesztési idő 216,36-ról 51,96 másodpercre csökkent (SVM-00 → SVM-06). A PCA illesztési és transzformációs költsége nem része ennek az időnek; a Random Forest PCA-futásai nem mutattak ugyanilyen előnyt.
- **Standardizálás:** az önálló StandardScaler-kísérlet nem javította a Logistic Regression vagy az SVM validációs pontosságát (LR-04: −0,66 pp; SVM-04: −0,04 pp). A Random Foresthez nem áll rendelkezésre külön StandardScaler-kísérlet, ezért a modellcsaládok közötti feltételezett eltérés nem ellenőrizhető.
- **Augmentáció:** a training-only RandomAffine a ResNet-18 validációs pontosságát +0,38 százalékponttal javította, a Simple CNN-nél −0,26 százalékpontos eltérést adott (RN-04 és CNN-04 a saját baseline-jukhoz képest). Az RN-07 független teszteredményében az augmentáció, a dropout és a scheduler együtt szerepel, így az augmentáció önálló teszthatása nem ismert.

Források: [egységes teszt- és erőforrás-eredmények](../../results/experiments/final_model_comparison.csv), [optimalizálási összesítő](../../results/experiments/final_optimization_summary.csv), valamint a [Logistic Regression](../../results/experiments/logistic_regression_experiments.csv), [Random Forest](../../results/experiments/random_forest_experiments.csv), [SVM](../../results/experiments/svm_experiments.csv), [Simple CNN](../../results/experiments/simple_cnn_experiments.csv) és [ResNet-18](../../results/experiments/resnet18_experiments.csv) kísérleti naplói.

## 11. Következtetések és korlátok

- **A legpontosabb modell a ResNet-18 (RN-07):** 94,08% tesztpontosság és 94,06% Macro F1. Ha a tárolási költség is fontos, a Simple CNN (CNN-03) kedvező kompromisszum: 92,40% tesztpontosság 1,61 MiB-on. Minimális tárhelyigényhez a Logistic Regression baseline a legkisebb vizsgált modell.
- **A modellhez illeszkedő adatreprezentáció számít.** Az RBF-SVM érte el a legjobb ML-eredményt (91,34%), és megelőzte az MLP-t. A két konvolúciós modell az összes hagyományos modellt felülmúlta. A HOG a Logistic Regressionnél jelentős javulást hozott, de a Random Forest validációs kísérletében nem segített.
- **A validációs javulás nem garantál tesztjavulást.** Az optimalizált konfiguráció hatból öt modellnél ért el jobb tesztpontosságot. A Random Forest kis eltérése indokolja, hogy a teszthalmazt végső értékelésre tartsuk fenn, ne a konfiguráció kiválasztására.

Az eredmények egyetlen rögzített adatfelosztásra és seedre vonatkoznak; nem becsültünk statisztikai bizonytalanságot. Nem minden modellhez áll rendelkezésre egységes teszt confusion matrix, ezért a teljes körű, osztályonkénti hibaanalízist nem végeztük el. Az eltérő hardverek és mérési határok kizárják az egységes futásidő-rangsort, a mentett fájlméret pedig nem helyettesíti a futás közbeni memória mérését. A további vizsgálat legfontosabb lépése egy azonos hardveren, azonos mérési határokkal végzett benchmark és a kis teljesítménykülönbségek több seedes ellenőrzése lenne.

Az összesítés és az öt összehasonlító ábra a [végleges notebookból](../../notebooks/08_final_model_comparison.ipynb) a mentett CSV-k alapján, betanított modellfájlok és újratanítás nélkül reprodukálható.
