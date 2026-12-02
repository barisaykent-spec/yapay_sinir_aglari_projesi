# YSA Midterm — MLP + Nested CV Uygulama Planı

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** UCI Bank Marketing (`bank-additional.csv`) üzerinde PyTorch MLP ile ikili sınıflandırma; 6 manuel + 6 otomatik aday, 3×3 nested CV, kilitli bağımsız test ve Türkçe Word→PDF teknik rapor.

**Architecture:** Bütün mantık `src/ysa/` paketindeki küçük, test edilen modüllerde. Üç notebook (`01_eda`, `02_nested_cv`, `03_final_test`) yalnızca bu modülleri çağırır, CSV/JSON'u `results/`'a, grafikleri `figures/`'a yazar. Ön işleme her zaman `fit_mlp` içinde, fit alt kümesinde öğrenilir; dışarıdan fit edilmiş bir dönüştürücü hiçbir fonksiyona verilmez (sızıntıyı yapısal olarak imkânsız kılmak için).

**Tech Stack:** Python 3.10+, PyTorch (CPU), scikit-learn, pandas, numpy, matplotlib, pytest, python-docx + LibreOffice (rapor PDF).

**Spec:** `docs/spec/odev_metni.txt` (ödev metninin tam kopyası; bölüm numaraları buna atıf yapar).

## Global Constraints

- Veri: yalnızca `bank-additional.csv` (4.119 satır); `-full` sürümüyle birleştirme yok. Kaynak: https://archive.ics.uci.edu/static/public/222/bank+marketing.zip
- `y`: "yes"→1, "no"→0. `duration` her modelden çıkarılır.
- `unknown` NaN sayılmaz; varsayılan: ayrı kategori. `pdays=999` silinmez.
- Temel seed = 29058 + 2026 = **31084**. Alt seed'ler `derive_seeds(31084)` ile deterministik (Task 1).
- Bölme: stratified %80 geliştirme / %20 test. Test; EDA, fit, seçim, eşik için **kullanılmaz**.
- CV: `StratifiedKFold(n_splits=3, shuffle=True, random_state=...)` dış ve iç.
- MLP: tek logit, `BCEWithLogitsLoss`, sigmoid; max epoch 150; early stopping patience 15, en iyi ağırlık geri yüklenir; izleme = iç eğitimden %15 stratified; `ReduceLROnPlateau(mode="min", factor=0.5, patience=5, min_lr=1e-5)` izleme BCE ile her epoch sonunda; M6'da kapalı.
- Seçim metriği: `average_precision_score` (AP). AP ile trapez PR-AUC aynı adla sunulmaz.
- Eşik: 0.50 (eşik araması yapılmayacak — kapsam kararı).
- Ortak ayarlar (M1–M6): batch 64, dropout 0, ReLU, WD 1e-4, SGD momentum 0.9.
- Çıktı dosya adları: `dataset_split.csv`, `manual_search_results.csv`, `random_search_results.csv`, `outer_cv_results.csv`, `final_hyperparameters.json`, `test_predictions_locked.csv`, `test_metrics.csv`, `seed_stability_results.csv`.
- Teslim: 11 Aralık 2026. Rapor Türkçe, 8–12 sayfa, Word → PDF. Kod Colab'da baştan sona çalışmalı.
- `test_predictions_locked.csv` etiket sütunu içermez ve **ayrı bir commit** ile push edilir; test metrikleri ancak bundan sonra hesaplanır.

## Sabitlenen Tasarım Kararları (spec'in açık bıraktığı yerler)

| Konu | Karar | Gerekçe |
|---|---|---|
| Kopya kayıtlar | `duration` çıkarıldıktan sonra tamamen aynı 19 satır (özellik + y) **bölmeden önce** çıkarılır (ilk kayıt tutulur) → 4.100 satır. Aynı özellik farklı etiket olan satırlar tutulur. | Aynı satırın hem eğitimde hem testte olması sızıntıdır; `StratifiedKFold` zorunlu olduğundan grup-bazlı bölme yerine tekilleştirme. Raporda açıklanır. |
| `pdays` | Satır-bazlı (hedeften bağımsız) dönüşüm: `pdays_never = (pdays==999)` eklenir; `pdays` 999 → NaN; NaN kat içinde medyanla doldurulur. | 999 sıradan aykırı değer değildir; bilgi göstergede korunur. |
| Kategorik eksik | `unknown` ayrı kategori (SimpleImputer most_frequent sadece gerçek NaN için, pratikte boş). | Spec 6; `default` sütununda %20 unknown — bilgi taşıyor olabilir. |
| Kırpma | `PercentileClipper(0.01, 0.99)` fit alt kümesinde öğrenilir. | Spec 6. |
| Dummy | `DummyClassifier(strategy="prior")` | Olasılık = sınıf oranı, AP = prevalans. |
| LogReg | StandardScaler + OneHot, unknown kategori, kırpma yok, `max_iter=2000`, `C=1.0`. | Sabit ön işleme kuralı. |
| Seed'ler | `python=numpy=torch=31084`, `split=31085`, `outer_cv=31086`, `inner_cv=31087`, `random_search=31088`, `monitor=31089`, `bootstrap=31090`, `final_init=[31084, 31091, 31092]` (birincil 31084). | Basit ofset → raporda tek tabloda gösterilir. |
| Nihai eğitim | Tüm geliştirme kümesinden %15 izleme ayrılır (`monitor` seed). | Spec 12.2. |

## Review Focus

1. Ön işleme sızıntısı: izleme/iç doğrulama satırları scaler/clipper/imputer istatistiklerini **etkilememeli** → Task 3 testi `test_fit_only_statistics`.
2. Belirlenimcilik: aynı seed ile `fit_mlp` iki kez aynı olasılıkları üretmeli → Task 4 `test_deterministic`.
3. Kilitli dosya: `test_predictions_locked.csv` içinde `y` sütunu olmamalı ve metrik fonksiyonu dosya git'te commit'lenmeden çalışmamalı → Task 8 `test_locked_has_no_label`, `assert_committed`.
4. Bootstrap'ta tek sınıflı yeniden örnekleme atlanıp yeniden çekilmeli → Task 6 `test_bootstrap_both_classes`.
5. Random search adayları her optimizer için tam 2 ve SGD LR aralığı 1e-3–1e-1 → Task 5 `test_random_configs_balanced`.

---

### Task 0 (KULLANICI): GitHub deposu

- [ ] Barış, github.com/new üzerinden **`yapay_sinir_aglari_projesi`** adlı depo açar (Türkçe "ı" GitHub adlarında geçersiz). Teslimden önce Public yapılır (spec: "erişilebilir").
- [ ] Claude `add_repo` ile bağlar, yerel `main` dalını push eder.

### Task 1: Proje iskeleti, config ve seed'ler

**Files:** Create `requirements.txt`, `README.md` (taslak), `src/ysa/__init__.py`, `src/ysa/config.py`, `tests/test_config.py`, `.gitignore` (`data/`, `__pycache__`).

**Interfaces — Produces:**
- `BASE_SEED: int = 31084`, `STUDENT_DIGITS = 29058`
- `derive_seeds(base: int) -> dict[str, int | list[int]]` (anahtarlar yukarıdaki tablodaki gibi)
- `set_global_seed(seed: int) -> None` (random, numpy, torch, `torch.use_deterministic_algorithms(True)`)
- `TRAINING = dict(max_epochs=150, es_patience=15, monitor_frac=0.15, sched_factor=0.5, sched_patience=5, min_lr=1e-5, threshold=0.5, n_splits=3)`
- `PATHS`: `root, data, results, figures, configs` (`pathlib.Path`, repo köküne göre)

- [ ] Test: `derive_seeds(31084)["split"] == 31085`, `derive_seeds(31084)["final_init"] == [31084, 31091, 31092]`, iki çağrı eşit.
- [ ] `pytest tests/test_config.py -v` → FAIL, uygula, → PASS. Commit `feat: proje iskeleti ve seed türetme`.

### Task 2: Veri yükleme, hazırlama ve %80/%20 bölme

**Files:** Create `src/ysa/data.py`, `tests/test_data.py`.

**Interfaces — Produces:**
- `download_data(dest: Path = PATHS.data) -> Path` (zip indirip `bank-additional.csv` yolunu döner; varsa indirmez)
- `load_raw(path: Path) -> pd.DataFrame` (`sep=";"`)
- `NUM_COLS: list[str]` (age, campaign, pdays, previous, emp.var.rate, cons.price.idx, cons.conf.idx, euribor3m, nr.employed, pdays_never), `CAT_COLS: list[str]` (job … poutcome, 10 sütun)
- `prepare(df) -> tuple[pd.DataFrame, pd.Series, dict]` — duration çıkar, y→0/1, kopyaları sil, pdays dönüşümü; dict = `{"n_raw", "n_duplicates_removed", "n_final", "pos_rate"}`. Satırlar orijinal indeksi korur.
- `holdout_split(X, y, seed) -> tuple[np.ndarray, np.ndarray]` (dev_idx, test_idx; orijinal indeksler)
- `save_split(dev_idx, test_idx, y, path)` → `dataset_split.csv` sütunları `orig_index, partition, y` + özet satırları yerine ayrı `dataset_split_summary.csv` (n, pozitif oranı / bölüm).

- [ ] Testler: `prepare` sonrası `"duration" not in X`, `n_raw == 4119`, `n_duplicates_removed == 19`, `X.isna().sum()["pdays"] == (raw.pdays==999).sum() - <kopyalardan düşen>` yerine `X["pdays_never"].sum() == X["pdays"].isna().sum()`; `"unknown" in X["default"].values`; bölmede `len(test) == round(0.2*n)±1`, pozitif oranı farkı < 0.005, kesişim boş, aynı seed → aynı indeksler.
- [ ] FAIL → uygula → PASS. Commit `feat: veri hazırlama ve stratified bölme`.

### Task 3: Kat-içi ön işleme

**Files:** Create `src/ysa/preprocess.py`, `tests/test_preprocess.py`.

**Interfaces — Produces:**
- `class PercentileClipper(BaseEstimator, TransformerMixin)(lower=0.01, upper=0.99)`; `lower_`, `upper_` öğrenilir.
- `build_preprocessor(scaler: Literal["standard","minmax","robust"], clip: bool) -> ColumnTransformer` — sayısal: `SimpleImputer(median)` → (clip) → scaler; kategorik: `SimpleImputer(most_frequent)` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.

- [ ] `test_fit_only_statistics`: fit A üzerinde, aşırı uç değerli B transform edildiğinde scaler `mean_` ve clipper eşikleri değişmez ve A'nınkilerle eşit.
- [ ] `test_unseen_category`: B'de yeni kategori → hata yok, satır sıfır vektör.
- [ ] `test_clip_bounds`: clip=True iken çıktı, A'nın 1–99 yüzdelikleri ölçeklenmiş sınırları dışına çıkmaz.
- [ ] FAIL → uygula → PASS. Commit.

### Task 4: MLP ve eğitim döngüsü

**Files:** Create `src/ysa/model.py`, `src/ysa/train.py`, `tests/test_train.py`.

**Interfaces — Produces:**
- `MLP(in_dim: int, hidden: tuple[int, ...], activation: Literal["relu","tanh"], dropout: float)`; `forward -> (N,)` logit.
- `count_params(model) -> int`
- `@dataclass TrainConfig(name, optimizer: Literal["sgd","adam","adamw"], lr, weight_decay, hidden, activation="relu", dropout=0.0, batch_size=64, scaler="standard", clip=False, scheduler=True, momentum=0.9)`; `to_dict()`/`from_dict()`.
- `@dataclass FittedMLP(preprocessor, model, history: pd.DataFrame, best_epoch, stop_epoch, train_time_s, n_params, warnings: list[str])`
- `fit_mlp(X: pd.DataFrame, y: np.ndarray, cfg: TrainConfig, seed: int, monitor_seed: int, max_epochs: int = 150) -> FittedMLP` — içeride: %15 stratified izleme ayır → preprocessor'ı **yalnız fit** alt kümesinde fit → eğit; history sütunları `epoch, train_loss, monitor_loss, lr`; NaN kayıp → `warnings`'e yaz ve dur.
- `predict_proba(fitted: FittedMLP, X: pd.DataFrame) -> np.ndarray`

- [ ] `test_param_count`: `MLP(10,(32,),"relu",0)` → 10·32+32+32+1 = 385.
- [ ] `test_deterministic`: aynı veri/seed, `max_epochs=5` → `np.allclose` olasılıklar.
- [ ] `test_early_stopping_restores_best`: `best_epoch == history.monitor_loss.idxmin()+1` ve `stop_epoch <= max_epochs`.
- [ ] `test_scheduler_off`: `scheduler=False` → `history.lr.nunique() == 1`.
- [ ] FAIL → uygula → PASS. Commit.

### Task 5: Aday konfigürasyonları (manuel + random search)

**Files:** Create `src/ysa/search.py`, `configs/manual_configs.json`, `configs/random_configs.json`, `configs/search_space.json`, `configs/training.json`, `tests/test_search.py`.

**Interfaces — Produces:**
- `MANUAL_CONFIGS: dict[str, TrainConfig]` M1–M6 (spec Bölüm 9 tablosu birebir; M1: adamw, (32,), standard, lr 1e-3, wd 1e-4, scheduler açık).
- `SEARCH_SPACE` (spec Bölüm 10 tablosu birebir).
- `sample_random_configs(seed: int) -> dict[str, TrainConfig]` R1–R6: optimizer sırası `[sgd, sgd, adam, adam, adamw, adamw]`; LR `loguniform` (SGD 1e-3–1e-1, diğerleri 1e-4–1e-2); geri kalanı `ParameterSampler`.
- `save_configs(configs, path)`; script `python -m ysa.search` iki JSON'u yazar.

- [ ] `test_manual_single_factor`: M2–M6 her biri M1'den tam bir alanda (ad hariç) farklı.
- [ ] `test_random_configs_balanced`: optimizer sayıları 2/2/2; SGD LR ∈ [1e-3,1e-1]; aynı seed aynı çıktı.
- [ ] PASS → JSON'ları üret → **Commit `config: M1–M6 ve R1–R6 nested CV öncesi sabitlendi`** (spec: dış sonuçlardan önce kayıt).

### Task 6: Metrikler ve bootstrap

**Files:** Create `src/ysa/metrics.py`, `tests/test_metrics.py`.

**Interfaces — Produces:**
- `compute_metrics(y, proba, threshold=0.5) -> dict` anahtarlar: `ap, roc_auc, accuracy, precision, sensitivity, specificity, f1, balanced_accuracy, tn, fp, fn, tp`.
- `bootstrap_ci(y, proba, n_boot=1000, seed, metrics=("roc_auc","ap","f1")) -> pd.DataFrame` (`metric, estimate, ci_low, ci_high, n_valid, n_skipped`), yüzdelik %2.5–97.5.
- `mean_sd(df, cols) -> pd.DataFrame` (örnek SD, `ddof=1`).

- [ ] Elle hesaplanmış küçük örnekte specificity = tn/(tn+fp); `test_bootstrap_both_classes`: 1 pozitifli veride `n_skipped > 0` ve her geçerli örnek iki sınıf içerir.
- [ ] PASS → commit.

### Task 7: Nested CV orkestrasyonu ve referans modeller

**Files:** Create `src/ysa/baselines.py`, `src/ysa/nested_cv.py`, `tests/test_nested_cv.py`.

**Interfaces — Produces:**
- `make_dummy() -> Pipeline`, `make_logreg() -> Pipeline`
- `inner_search(X, y, configs: dict[str, TrainConfig], seeds, max_epochs=150) -> pd.DataFrame` satır = (aday, iç kat): `candidate, inner_fold, ap, best_epoch, stop_epoch, train_time_s, n_params, warnings, **hiperparametreler`; history'ler `results/histories/{tag}_{candidate}_f{k}.csv`.
- `summarize_inner(df) -> pd.DataFrame` (aday başına `ap_mean, ap_sd, time_mean, best_epoch_mean`) ve `select_best(summary) -> str` (en yüksek `ap_mean`; eşitlikte kısa süre).
- `run_nested_cv(X_dev, y_dev, manual, auto, seeds, max_epochs=150) -> dict[str, pd.DataFrame]` → `manual_search_results.csv`, `random_search_results.csv` (her ikisinde `outer_fold` sütunu), `outer_cv_results.csv` (`outer_fold, method ∈ {manual, random, dummy, logreg}, selected_candidate, **metrics, train_time_s`).
- `final_selection(X_dev, y_dev, manual, auto, seeds) -> dict` (tüm geliştirmede 3×12 iç CV, iki kazanan, nihai yöntem).

- [ ] `test_smoke_nested_cv` (`max_epochs=2`, 600 satırlık alt örnek, 2+2 aday): çıktı satır sayıları = 3·3·2 iç kayıt/arama ve 3·4 dış kayıt; dış değerlendirme indeksleri hiçbir iç fit indeksiyle kesişmez (fonksiyon indeksleri `return_indices=True` ile döndürür).
- [ ] PASS → commit.

### Task 8: Nihai eğitim, kilitli tahmin, test değerlendirmesi

**Files:** Create `src/ysa/final.py`, `tests/test_final.py`.

**Interfaces — Produces:**
- `train_final(X_dev, y_dev, cfg, init_seeds: list[int], monitor_seed) -> list[FittedMLP]`; durumları `results/final_models/seed_{s}.pt` + `preprocessor_seed_{s}.joblib`.
- `write_locked_predictions(models, X_test, test_idx, path)` → sütunlar `orig_index, proba_seed_{s}, pred_seed_{s}` (y **yok**), ayrıca LogReg sütunları.
- `assert_committed(path) -> str` — `git log -1 --format=%H -- path` boşsa veya `git status --porcelain path` doluysa `RuntimeError`; commit hash döner.
- `evaluate_locked(locked_path, y_test) -> (test_metrics.csv, seed_stability_results.csv)`

- [ ] `test_locked_has_no_label`, `test_assert_committed_raises_on_uncommitted` (geçici git deposunda).
- [ ] PASS → commit.

### Task 9: Notebook'lar ve tam koşu

**Files:** Create `notebooks/01_eda.ipynb`, `02_nested_cv.ipynb`, `03_final_test.ipynb`, `src/ysa/plots.py`, `scripts/build_notebooks.py` (nbformat ile üretir).

Her notebook'un ilk hücresi: Colab'da ise repo klonlanır + `pip install -r requirements.txt`; `sys.path` ayarı; `download_data()`.

- [ ] **01_eda:** yalnız geliştirme kümesi; veri sözlüğü, tipler, benzersiz değerler, kopyalar, unknown/999 tabloları, sınıf dağılımı, sayısal özet (ortalama, medyan, SD, IQR, min, maks), histogram+boxplot, kategorik frekans+bar, korelasyon matrisi, sınıflara göre betimsel karşılaştırma, IQR aykırı değer işaretleme, ≥3 hipotez (markdown). Çıktı: `results/eda_*.csv`, `figures/eda_*.png`. Commit.
- [ ] **02_nested_cv:** `run_nested_cv` + `final_selection`; tablolar + karşılaştırma grafiği + örnek kayıp/LR grafikleri + mimari şema. Commit `results: nested CV`.
- [ ] **03_final_test Bölüm A:** `train_final` (3 seed), `final_hyperparameters.json`, `write_locked_predictions`. → **Ayrı commit + push: `lock: etiketsiz test tahminleri`**.
- [ ] **03_final_test Bölüm B:** `assert_committed` → metrikler, bootstrap CI, karışıklık matrisleri (MLP, LogReg), ROC/PR eğrileri, FP/FN hata analizi, seed kararlılığı. Commit + push.
- [ ] Doğrulama: `jupyter nbconvert --execute` üçü hatasız; `pytest -q` yeşil.

### Task 10: README, rapor (Word → PDF)

**Files:** `README.md`, `report/build_report.py` (python-docx; tablolar `results/`'tan, şekiller `figures/`'tan otomatik), `report/rapor.docx`, `report.pdf`.

- [ ] README: indirme, kurulum, çalışma sırası, seed tablosu, sistem/kütüphane sürümleri, Colab bağlantıları.
- [ ] Rapor Bölüm 16 düzeninde (1–9); her tablo/şekil numaralı ve metinde yorumlanmış; sınırlamalar (kimlik yok, n=3 kat SD ≠ GA, küçük test, kör test garantisi yok).
- [ ] `soffice --headless --convert-to pdf` → 8–12 sayfa kontrolü; rapor sayıları ↔ CSV tutarlılık kontrolü (`superpowers:verification-before-completion`).
- [ ] Commit + push; depo Public yapılır (Barış).

## Takvim

| Tarih | İş |
|---|---|
| 2–3 Ara | Task 0–5 (iskele, veri, ön işleme, MLP, adaylar sabitlenir) |
| 4 Ara | Task 6–7, EDA notebook |
| 5 Ara | Nested CV tam koşu |
| 6 Ara | Kilitli tahmin commit'i → test değerlendirmesi |
| 7–9 Ara | Rapor yazımı, Barış'ın incelemesi |
| 10 Ara | Colab'da uçtan uca doğrulama (Barış), son düzeltmeler |
| 11 Ara | Teslim |
