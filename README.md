# yapay_sinir_aglari_projesi

YSA Yüksek Lisans ara sınav projesi: **MLP ile sınıflandırma**. Veri analizi, kat içi ön işleme, hiperparametre araması (6 manuel + 6 otomatik) ve 3×3 iç içe çapraz doğrulama (nested CV). Veri: UCI Bank Marketing, `bank-additional.csv`.

📄 Rapor: [`report.pdf`](report.pdf) (kaynak: `report/rapor.docx`, üretici: `report/build_report.py`)

## Sonuç özeti

| Aşama | Model | AP | ROC-AUC |
|---|---|---|---|
| Dış CV (ort ± SD, n=3) | Manuel arama | 0,427 ± 0,039 | 0,776 |
| Dış CV (ort ± SD, n=3) | Otomatik arama (Random Search) | 0,429 ± 0,044 | 0,775 |
| Dış CV (ort ± SD, n=3) | Logistic Regression | 0,428 ± 0,036 | 0,774 |
| Dış CV (ort ± SD, n=3) | Dummy (prior) | 0,110 ± 0,000 | 0,500 |
| Bağımsız test (n=820) | MLP R6, seed 31084 | 0,413 [%95 GA 0,317–0,516] | 0,766 |
| Bağımsız test (n=820) | Logistic Regression | 0,401 | 0,756 |

Değerlerin kaynağı: `results/outer_cv_summary.csv`, `results/test_metrics.csv`, `results/test_bootstrap_ci.csv`.

## Etkileşimli simülatör

🔗 Çevrimiçi sürüm (kurulum gerektirmez): https://claude.ai/artifact/8WCJAVQdAhNGajbsf5wHro

`docs/simulator/` süreci gerçek veri ve sonuçlarla adım adım oynatan bir HTML sayfasıdır: veri ve bölme, seed türetme, ön işleme (ölçekleyici ve kırpma), eğitim eğrileri ve erken durdurma, seçim kuralı, nested CV, test eşiği ve bootstrap. Sayfa `data.json`'ı okuduğu için dosyayı çift tıklayarak değil, yerel bir sunucuyla açın:

```bash
python -m http.server 8000 --directory docs/simulator
```

Ardından tarayıcıda http://localhost:8000 adresini açın. Süreci adım adım anlatan rehber: http://localhost:8000/rehber.html Test eşiği bölümü yalnızca öğretim amaçlıdır; ödevde eşik 0,50'de sabittir.

## Colab'da çalıştırma

| Notebook | İçerik | Colab |
|---|---|---|
| `notebooks/01_eda.ipynb` | Yalnız geliştirme kümesinde EDA, hipotezler | [Aç](https://colab.research.google.com/github/barisaykent-spec/yapay_sinir_aglari_projesi/blob/main/notebooks/01_eda.ipynb) |
| `notebooks/02_nested_cv.ipynb` | Kat içi ön işleme, M1–M6 ve R1–R6, nested CV, nihai seçim | [Aç](https://colab.research.google.com/github/barisaykent-spec/yapay_sinir_aglari_projesi/blob/main/notebooks/02_nested_cv.ipynb) |
| `notebooks/03_final_test.ipynb` | Nihai eğitim (3 seed), kilitli tahmin, test metrikleri, bootstrap, grafikler | [Aç](https://colab.research.google.com/github/barisaykent-spec/yapay_sinir_aglari_projesi/blob/main/notebooks/03_final_test.ipynb) |

Her notebook'un ilk hücresi Colab'da depoyu klonlar, `requirements.txt`'i kurar ve veriyi resmî UCI bağlantısından indirir. Colab önceden yüklü paket sürümleriyle çakışma uyarısı verirse *Runtime → Restart session* yapıp hücreleri yeniden çalıştırın.

## Yerel kurulum ve çalıştırma sırası

```bash
git clone https://github.com/barisaykent-spec/yapay_sinir_aglari_projesi.git
cd yapay_sinir_aglari_projesi
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

```bash
pytest -q                                              # 82 birim/entegrasyon testi
python -m ysa.search                                   # (gerekirse) configs/ JSON'larını yeniden üretir
python scripts/run_notebooks.py notebooks/01_eda.ipynb notebooks/02_nested_cv.ipynb notebooks/03_final_test.ipynb
python report/build_report.py && soffice --headless --convert-to pdf report/rapor.docx && mv rapor.pdf report.pdf
```

(`python -m ysa.search` için `PYTHONPATH=src` gerekir; `pytest` bunu `pyproject.toml` üzerinden ayarlar.)

### Sıfırdan (kendi kilidinizle) çalıştırma

Depodaki kilitli dosya hiçbir koşuda ezilmez. Bütün protokolü baştan, kendi kilit commit'inizle yürütmek için:

```bash
git rm -q results/test_predictions_locked.csv results/final_hyperparameters.json
python scripts/run_notebooks.py notebooks/01_eda.ipynb notebooks/02_nested_cv.ipynb
python scripts/run_notebooks.py --stop-before-tag part-b notebooks/03_final_test.ipynb
```

```bash
git add results/test_predictions_locked.csv results/final_hyperparameters.json && git commit -m "lock: etiketsiz test tahminleri"
```

```bash
python scripts/run_notebooks.py notebooks/03_final_test.ipynb
```

Son adım Bölüm A'yı yeniden çalıştırır (kilit artık var, ezilmez) ve Bölüm B'de test metriklerini hesaplar. Depo zip olarak indirildiyse git olmadığı için `assert_committed` açık bir hata verir ve test etiketleri okunmaz; protokol için `git clone` kullanın.

**Kilitli test protokolü:** `03_final_test` Bölüm A, etiket sütunu içermeyen `results/test_predictions_locked.csv` dosyasını yazar; bu dosya ayrı bir commit ile gönderilmiştir (`1614b4e`, *lock: etiketsiz test tahminleri*). Bölüm B, `assert_committed` ile dosyanın commit'li ve değişmemiş olduğunu doğrulamadan test etiketlerini okumaz. Kilit zaten commit'li olduğunda notebook yeniden çalıştırılırsa kilitli dosya ezilmez; tahminler `test_predictions_rerun.csv`'ye yazılıp karşılaştırılır (bu ortamda en büyük fark 1e-16).

## Veri

Moro, S., Rita, P. ve Cortez, P. (2014). *Bank Marketing*. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306 — ham veri depoya eklenmez; `ysa.data.download_data()` https://archive.ics.uci.edu/static/public/222/bank+marketing.zip adresinden indirir. `duration` çıkarılır; ardından tamamen aynı 19 kayıt bölmeden önce silinir (4.119 → 4.100).

## Seed tablosu

Temel seed = öğrenci numarasının son beş hanesi + 2026 = 29058 + 2026 = **31084** (`src/ysa/config.py`).

| Amaç | Seed |
|---|---|
| Python / NumPy / PyTorch | 31084 |
| Geliştirme–test bölmesi (%80/%20, stratified) | 31085 |
| Dış CV (`StratifiedKFold(3, shuffle=True)`) | 31086 |
| İç CV | 31087 |
| Random Search örneklemesi | 31088 |
| Erken durdurma izleme ayrımı (%15, stratified) | 31089 |
| Bootstrap | 31090 |
| Nihai ağırlık başlangıçları (ilk = birincil) | 31084, 31091, 31092 |

## Depo yapısı

| Yol | İçerik |
|---|---|
| `src/ysa/` | `config` (seed, sabitler), `data`, `preprocess`, `model`, `train`, `search`, `metrics`, `baselines`, `nested_cv`, `final`, `eda`, `plots` |
| `tests/` | pytest testleri (sızıntı, belirlenimcilik, kilit, bootstrap, nested CV indeks ayrılığı) |
| `configs/` | `manual_configs.json` (M1–M6), `random_configs.json` (R1–R6), `search_space.json`, `training.json` — nested CV'den önce commit'lendi |
| `notebooks/` | Üç notebook (`scripts/build_notebooks.py` ile üretilir) |
| `results/` | Bölünme, EDA tabloları, arama ve dış kat sonuçları, nihai seçim, kilitli tahminler, test metrikleri (CSV/JSON); `histories/` epoch kayıtları; `final_models/` model ve ön işleme durumları |
| `figures/` | Rapordaki bütün grafikler (kodla üretilir) |
| `report/` | Rapor üretici ve `.docx` |

## Sistem ve kütüphane sürümleri

Sonuçlar şu ortamda üretildi (`results/environment.json`): Linux x86_64, 4 CPU çekirdeği, GPU yok, PyTorch tek iş parçacığı, Python 3.13.18.

| Paket | Sürüm |
|---|---|
| torch | 2.15.0 |
| scikit-learn | 1.9.1 |
| pandas | 3.0.5 |
| numpy | 2.5.3 |
| matplotlib | 3.11.2 |
| python-docx | 1.2.0 |

**Kayıt notu:** Eşitlik bozucunun 'daha kısa süre'den 'daha az parametre, sonra aday sırası' kuralına geçişi, dış sonuçlara bakılmadan yapılmış olsa da nested CV sonuçlarıyla aynı commit'te (`397cbba`) gönderilmiştir; gerekçe raporun Bölüm 4.1'indedir.

Aynı makinede nested CV iki kez çalıştırılıp eğitim süreleri dışındaki bütün çıktıların birebir aynı olduğu doğrulanmıştır. Farklı CPU'larda kayan nokta farkları çok küçük sayısal sapmalara yol açabilir.
