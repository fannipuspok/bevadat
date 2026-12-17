# The Simpsons Characters – Képfelismerés Konvolúciós Neurális Hálóval

## 1. A projekt célja
A projekt célja a Kagglehub-ról származó "The Simpsons Characters" képadathalmaz szereplőinek automatikus osztályozása TensorFlow / Keras segítségével felépített, saját konvolúciós neurális hálóval.

Az adathalmaz sajátos kihívásai:
- Nagy számú osztály (eredetileg 42 valódi karakter).
- Egységes színvilág (a karakterek többsége sárga bőrű).
- Erős osztálykiegyensúlyozatlanság (néhány főszereplőről >1000–2000 kép, bizonyos mellékszereplőkről mindössze 3–45 kép áll rendelkezésre).

## 2. Adattisztítás és Adatfeltárás
1. **Dupla almappa kiszűrése:** A letöltött adathalmaz gyökérmappájában található egy beágyazott `simpsons_dataset` almappa, amelyet az első betöltés során a Keras tévesen 43. osztályként olvasott be (~49%-os beragadt validációs pontosságot okozva). Ezt explicit `class_names` szűréssel távolítottam el.
2. **Sérült és alacsony minőségű képek kezelése (OpenCV / `cv2`):**
   - Egyszerű ellenőrzés: létezés, nem 0 bájtos méret.
   - Komplexebb szűrés: túl kicsi felbontás (`< 32x32`), extrém képarány (`< 0.25` vagy `> 4.0`), túl sötét (`brightness < 10`) vagy elmosódott képek (Laplace-variancia `< 10`) kiszűrése.
3. **Új feature-ök létrehozása:** Minden képre kiszámítottam a képarányt (`aspect_ratio`), az átlagos fényerőt (`brightness`), valamint a karakterek bőrszínére utaló `yellowness` metrikát `(R+G)/2 - B`.
4. **Adatfeltárás (EDA):** A 15 leggyakrabban előforduló karakter darabszámának vizualizálása oszlopdiagramon.

## 3. Adatelőkészítés és Modellarchitektúra
- **Felosztás:** 70% tanító (`train`), 20% validációs (`validation`), 10% teszt (`test`) halmaz (`image_size=(96, 96)`, `batch_size=128`, `seed=40`).
- **Normalizálás:** A pixelek $[0, 1]$ intervallumra skálázása `layers.Rescaling(1.0 / 255)` réteggel.
- **Hálózati architektúra (`keras.Sequential`):**
  - **Adatbővítés:** `RandomFlip("horizontal")` a túlillesztés csökkentésére.
  - **7 valódi rejtett tanuló réteg** (5 db `Conv2D`: 32, 32, 64, 64, 128 szűrővel + 2 db rejtett `Dense`: 256, 128 neuronnal).
  - **Speciális rétegek:** `BatchNormalization`, `MaxPooling2D(2,2)`, `Flatten`, `Dropout(0.3, 0.2)`.
  - **Kimeneti réteg:** `Dense(42, activation="softmax")`.
- **Tanítási paraméterek:** `Adam(learning_rate=1e-3)` optimalizáló, `sparse_categorical_crossentropy` hibafüggvény, valamint:
  - `EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)`
  - `ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6)`

## 4. Kísérletezési folyamat és gondolatmenet

A végső megoldáshoz több iteráción keresztül jutottam el:

| Lépés / Kísérlet | Megfigyelés és eredmény | Döntés |
| :--- | :--- | :--- |
| **1. Alapmodell (43 osztállyal)** | A dupla `simpsons_dataset` almappa miatt a modell egyetlen domináns osztályra ragadt be (`val_accuracy` ~49.2%, ~380s/epoch). | A hibás almappa kizárása → 42 valódi osztály, jelentős gyorsulás (~115s/epoch). |
| **2. 7 rejtett rétegű CNN** | A `ReduceLROnPlateau` hatására a tanulási ráta a 11. epoch után megfeleződött (`0.001` → `0.0005`), a `val_accuracy` ~86%-ra ugrott, a teszthalmazon elért **F1-score: 0.88**. | Jó alap, de a `train_accuracy` (96–97%) vs `val_accuracy` (~86%) alapján enyhe túlillesztés látszott. |
| **3. Enyhe adatbővítés (`RandomFlip("horizontal")`)** | Csökkent a túlillesztés, a teszthalmazos súlyozott **F1-score: 0.8854**-re javult. | **Megtartva** (ez lett a végső modell!). |
| **4. Finomabb LR csökkentés (`factor=0.3`, `patience=7`)** | A végső **F1-score: 0.87**-re esett vissza. | Elvetve, visszaállítva az előző beállításra (`factor=0.5`, `patience=5`). |
| **5. Kis osztályok kiszűrése (`MIN_IMAGES = 25`)** | 4 extrém ritka osztály (3–25 kép) kizárásával **38 osztály** maradt, de a futás során az **F1-score: 0.87** lett. | Elvetve, mivel a teljes 42 osztályos, `RandomFlip`-pel kiegészített modell jobb általánosítást adott. |

## 5. Kiértékelés és Konklúzió
A végső, kiválasztott modell mind a **42 karakterosztályon** elvégzett kiértékelése a teszthalmazon:
- **Súlyozott F1-score:** `0.8854`
- **Vizualizációk a notebookban:** tanulási görbék (Loss és Accuracy), részletes `classification_report` (Precision, Recall, F1-score), tévesztési mátrix (`Confusion Matrix`), valamint hibásan osztályozott mintaképek bemutatása[cite: 7].

**Következtetés:** Egy 7 valódi rejtett rétegből álló konvolúciós neurális hálóval — megfelelő adattisztítással, enyhe adatbővítéssel (`RandomFlip`), dinamikus tanulási rátával és `EarlyStopping`-gal — a nagyszámú és kiegyensúlyozatlan osztály ellenére is megbízható, **0.8854-es F1-score**-ú osztályozót sikerült betanítani. 