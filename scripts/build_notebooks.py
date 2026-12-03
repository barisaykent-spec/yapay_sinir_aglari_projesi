"""notebooks/01_eda.ipynb, 02_nested_cv.ipynb, 03_final_test.ipynb dosyalarını üretir.

Notebook'lar yalnızca src/ysa modüllerini çağırır; mantık testli modüllerdedir.
    python scripts/build_notebooks.py [01_eda 02_nested_cv 03_final_test]
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"
HYP = ROOT / "scripts" / "eda_hypotheses.md"


def md(s, **meta):
    c = nbf.v4.new_markdown_cell(s.strip())
    c.metadata.update(meta)
    return c


def code(s, **meta):
    c = nbf.v4.new_code_cell(s.strip())
    c.metadata.update(meta)
    return c


SETUP = r'''
# Ortam kurulumu: Colab'da depo klonlanır ve bağımlılıklar kurulur; yerelde repo kökü bulunur.
import os, sys, subprocess
from pathlib import Path

REPO_URL = "https://github.com/barisaykent-spec/yapay_sinir_aglari_projesi.git"
if "google.colab" in sys.modules:
    if not Path("yapay_sinir_aglari_projesi").exists():
        subprocess.run(["git", "clone", "-q", REPO_URL], check=True)
    os.chdir("yapay_sinir_aglari_projesi")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)

ROOT = Path.cwd()
while not (ROOT / "src" / "ysa").exists():
    ROOT = ROOT.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))

import warnings
import numpy as np, pandas as pd, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import Image, display

from ysa.config import BASE_SEED, SEEDS, TRAINING, PATHS, set_global_seed
from ysa.data import load_split

torch.set_num_threads(1)          # CPU'da tekrarlanabilirlik için tek iş parçacığı
set_global_seed(SEEDS["python"])
pd.set_option("display.width", 160, "display.max_columns", 30, "display.precision", 4)
for p in (PATHS.results, PATHS.figures):
    p.mkdir(exist_ok=True)

split = load_split(SEEDS["split"], save_path=PATHS.results / "dataset_split.csv")
print(f"Temel seed = {BASE_SEED}; alt seed'ler: {SEEDS}")
print("Hazırlık raporu:", split.report)
print(f"Geliştirme: {len(split.dev_idx)}  Test: {len(split.test_idx)}")
'''


def eda_nb():
    hyp = HYP.read_text() if HYP.exists() else "## Hipotezler\n\n(EDA çıktıları incelendikten sonra yazılacak.)"
    cells = [
        md("""
# 01 — Keşifsel Veri Analizi (yalnızca geliştirme kümesi)

UCI Bank Marketing, `bank-additional.csv`. Bağımsız test kümesi (%20) bu notebook'ta
**hiçbir tabloya veya grafiğe girmez**; bütün analizler `split.dev_idx` satırlarıyla yapılır.
Çıktılar: `results/eda_*.csv`, `figures/eda_*.png`.
"""),
        code(SETUP),
        code(r'''
from ysa import eda, plots
from ysa.data import load_raw, download_data, NUM_COLS, CAT_COLS

raw = load_raw(download_data())
raw_dev = raw.loc[split.dev_idx]            # ham değerler (pdays=999 dahil), yalnız geliştirme
X_dev, y_dev = split.X_dev, split.y_dev     # hazırlanmış (duration yok, pdays 999 → NaN + pdays_never)
print(raw.shape, "→ geliştirme", raw_dev.shape)
'''),
        md("## 1. Veri sözlüğü, veri tipleri ve benzersiz değerler"),
        code(r'''
dd = eda.data_dictionary()
dt = eda.dtype_table(raw_dev.drop(columns=["y"]))
dd = dd.merge(dt, on="column", how="left")
dd.to_csv(PATHS.results / "eda_data_dictionary.csv", index=False)
dd
'''),
        md("""
## 2. Kopya kayıtlar

Kontrol, bölmeden **önce** tüm dosyada yapılmıştır (aynı kaydın hem geliştirmede hem testte
olmasını önlemek için). `duration` çıkarıldıktan sonra tamamen aynı satırlar (özellikler + y)
ilk kayıt tutularak silinmiştir.
"""),
        code(r'''
dup = pd.DataFrame([
    {"kontrol": "Ham dosyada tamamen aynı satır (duration dahil)", "n": int(raw.duplicated().sum())},
    {"kontrol": "duration çıkarıldıktan sonra tamamen aynı satır (özellik + y)",
     "n": int(raw.drop(columns="duration").duplicated().sum())},
    {"kontrol": "duration çıkarıldıktan sonra aynı özellik, farklı y (satır; tutulur)",
     "n": int((raw.drop(columns="duration").groupby([c for c in raw.columns if c not in ("duration", "y")],
                                                   dropna=False)["y"].transform("nunique") > 1).sum())},
    {"kontrol": "Silinen satır (prepare)", "n": split.report["n_duplicates_removed"]},
    {"kontrol": "Analize kalan satır", "n": split.report["n_final"]},
])
dup.to_csv(PATHS.results / "eda_duplicates.csv", index=False)
dup
'''),
        md("## 3. Eksik ve özel kodlu değerler (`unknown`, `pdays = 999`)"),
        code(r'''
sc = eda.special_codes_table(X_dev)
print("Gerçek NaN (ham geliştirme):", int(raw_dev.isna().sum().sum()))
sc.to_csv(PATHS.results / "eda_special_codes.csv", index=False)
sc
'''),
        md("## 4. Sınıf dağılımı"),
        code(r'''
ct = eda.class_table(y_dev)
ct.to_csv(PATHS.results / "eda_class_distribution.csv", index=False)
plots.class_distribution(y_dev, PATHS.figures / "eda_class_distribution.png")
display(ct); display(Image(PATHS.figures / "eda_class_distribution.png"))
'''),
        md("## 5. Sayısal özellikler: özet istatistikler, histogram ve kutu grafikleri"),
        code(r'''
ns = eda.numeric_summary(X_dev)
ns.to_csv(PATHS.results / "eda_numeric_summary.csv")
display(ns)
plots.numeric_hist_box(X_dev, ["age", "campaign", "pdays", "previous"], PATHS.figures / "eda_numeric_1.png", y=y_dev)
plots.numeric_hist_box(X_dev, ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"],
                       PATHS.figures / "eda_numeric_2.png", y=y_dev)
display(Image(PATHS.figures / "eda_numeric_1.png")); display(Image(PATHS.figures / "eda_numeric_2.png"))
'''),
        md("## 6. Kategorik özellikler: frekans tabloları ve çubuk grafikler (sağdaki yüzde = pozitif oranı)"),
        code(r'''
cf = eda.categorical_freq(X_dev)
cf.to_csv(PATHS.results / "eda_categorical_freq.csv", index=False)
plots.categorical_bars(X_dev, ["job", "education", "default", "contact", "month", "poutcome"],
                       PATHS.figures / "eda_categorical.png", y=y_dev)
display(cf.groupby("column").head(4)); display(Image(PATHS.figures / "eda_categorical.png"))
'''),
        md("## 7. Korelasyon matrisi"),
        code(r'''
plots.correlation_matrix(X_dev, PATHS.figures / "eda_correlation.png")
corr = X_dev[NUM_COLS].astype(float).corr()
corr.to_csv(PATHS.results / "eda_correlation.csv")
display(Image(PATHS.figures / "eda_correlation.png"))
'''),
        md("## 8. Hedef sınıflara göre betimsel karşılaştırma"),
        code(r'''
nb = eda.numeric_by_class(X_dev, y_dev)
nb.to_csv(PATHS.results / "eda_numeric_by_class.csv")
display(nb)
rates = pd.concat({c: eda.categorical_positive_rate(X_dev, y_dev, c) for c in ["poutcome", "contact", "month", "default"]})
rates.to_csv(PATHS.results / "eda_positive_rate_by_category.csv")
rates
'''),
        md("## 9. Aykırı değerler (IQR ile işaretleme; silinmez)"),
        code(r'''
out = eda.iqr_outliers(X_dev)
out.to_csv(PATHS.results / "eda_outliers.csv")
out
'''),
        md(hyp),
    ]
    return cells


def cv_nb():
    return [
        md("""
# 02 — Nested CV: manuel (M1–M6) ve otomatik (R1–R6) arama

3 dış × 3 iç `StratifiedKFold`. Her iç katta iç eğitim, %15 stratified **izleme** ve %85 **fit**
alt kümelerine ayrılır; ön işleme yalnız fit alt kümesinde öğrenilir (`ysa.train.fit_mlp`).
İç doğrulamada AP ile aday seçilir; dış değerlendirme yalnız performans ölçümü içindir.
Adaylar `configs/` altında, nested CV'den önce commit'lenmiştir.
"""),
        code(SETUP),
        code(r'''
import json, platform, time
import sklearn
from ysa.search import load_configs
from ysa.nested_cv import run_nested_cv, final_selection, summarize_inner, select_best
from ysa.metrics import mean_sd
from ysa import plots

X_dev, y_dev = split.X_dev, split.y_dev.to_numpy()   # test satırları bu notebook'ta kullanılmaz
manual = load_configs(PATHS.configs / "manual_configs.json")
auto = load_configs(PATHS.configs / "random_configs.json")
env = {"python": platform.python_version(), "platform": platform.platform(), "processor": platform.processor(),
       "cpu_count": os.cpu_count(), "torch": torch.__version__, "sklearn": sklearn.__version__,
       "pandas": pd.__version__, "numpy": np.__version__, "torch_threads": torch.get_num_threads(),
       "device": "cpu"}
(PATHS.results / "environment.json").write_text(json.dumps(env, indent=2))
cand = pd.DataFrame([{"candidate": k, **c.to_dict()} for k, c in {**manual, **auto}.items()]).drop(columns="name")
cand.to_csv(PATHS.results / "candidate_configs.csv", index=False)
print(env); cand
'''),
        md("## 1. Nested CV (108 iç eğitim + 6 dış yeniden eğitim + referanslar)"),
        code(r'''
t0 = time.perf_counter()
res = run_nested_cv(X_dev, y_dev, manual, auto, SEEDS, max_epochs=TRAINING["max_epochs"],
                    history_dir=PATHS.results / "histories")
print(f"Süre: {time.perf_counter() - t0:.1f} sn")
res["manual_search_results"].to_csv(PATHS.results / "manual_search_results.csv", index=False)
res["random_search_results"].to_csv(PATHS.results / "random_search_results.csv", index=False)
res["outer_cv_results"].to_csv(PATHS.results / "outer_cv_results.csv", index=False)
'''),
        md("## 2. İç CV özetleri (her dış katta aday başına ortalama AP ± SD, süre, en iyi epoch)"),
        code(r'''
rows = []
for search, df in (("manual", res["manual_search_results"]), ("random", res["random_search_results"])):
    for o, g in df.groupby("outer_fold"):
        s = summarize_inner(g)
        s.insert(0, "outer_fold", o); s.insert(0, "search", search)
        s["selected"] = s.candidate == select_best(summarize_inner(g))
        rows.append(s)
inner_summary = pd.concat(rows, ignore_index=True)
inner_summary.to_csv(PATHS.results / "inner_cv_summary_by_outer_fold.csv", index=False)
overall = (pd.concat([res["manual_search_results"], res["random_search_results"]])
           .groupby("candidate", sort=False)
           .agg(ap_mean=("ap", "mean"), ap_sd=("ap", lambda v: v.std(ddof=1)), time_mean=("train_time_s", "mean"),
                best_epoch_mean=("best_epoch", "mean"), stop_epoch_mean=("stop_epoch", "mean"),
                n_params=("n_params", "first"), optimizer=("optimizer", "first"))
           .reset_index())
overall.to_csv(PATHS.results / "inner_cv_summary_overall.csv", index=False)
display(inner_summary); overall
'''),
        md("## 3. Dış kat sonuçları ve ortalama ± SD (n = 3 kat; SD güven aralığı değildir)"),
        code(r'''
oc = res["outer_cv_results"]
display(oc[["outer_fold", "method", "selected_candidate", "ap", "roc_auc", "f1", "sensitivity",
            "specificity", "balanced_accuracy", "accuracy", "precision", "train_time_s"]])
cols = ["ap", "roc_auc", "f1", "sensitivity", "specificity", "balanced_accuracy", "accuracy", "precision", "train_time_s"]
summ = []
for m, g in oc.groupby("method", sort=False):
    s = mean_sd(g, cols)
    summ.append({"method": m, **{f"{c}_mean": s.loc[c, "mean"] for c in cols}, **{f"{c}_sd": s.loc[c, "sd"] for c in cols}})
outer_summary = pd.DataFrame(summ)
outer_summary.to_csv(PATHS.results / "outer_cv_summary.csv", index=False)
outer_summary[["method"] + [f"{c}_{k}" for c in ["ap", "roc_auc", "f1", "sensitivity", "specificity", "balanced_accuracy"] for k in ("mean", "sd")]]
'''),
        md("## 4. Optimizer'lara göre eğitim süresi ve yakınsama (iç CV eğitimleri)"),
        code(r'''
allin = pd.concat([res["manual_search_results"], res["random_search_results"]])
opt = allin.groupby("optimizer").agg(n=("ap", "size"), ap_mean=("ap", "mean"), time_mean=("train_time_s", "mean"),
                                     best_epoch_mean=("best_epoch", "mean"), stop_epoch_mean=("stop_epoch", "mean"),
                                     n_warnings=("warnings", lambda w: int((w.fillna("") != "").sum())))
opt.to_csv(PATHS.results / "optimizer_time_summary.csv")
warn = allin[allin.warnings.fillna("") != ""][["outer_fold", "candidate", "inner_fold", "warnings"]]
warn.to_csv(PATHS.results / "training_warnings.csv", index=False)
print("Uyarı veren iç eğitim sayısı:", len(warn))
opt
'''),
        md("## 5. Nihai seçim: tüm geliştirme kümesinde 3 iç kat × 12 aday"),
        code(r'''
t0 = time.perf_counter()
fs = final_selection(X_dev, y_dev, manual, auto, SEEDS, history_dir=PATHS.results / "histories")
print(f"Süre: {time.perf_counter() - t0:.1f} sn")
fs["inner_results"].to_csv(PATHS.results / "final_selection_inner_results.csv", index=False)
fs["summary"].to_csv(PATHS.results / "final_selection_summary.csv", index=False)
sel = {k: fs[k] for k in ("manual_winner", "random_winner", "final_method", "final_candidate")}
sel["final_config"] = fs["final_config"].to_dict()
sel["rule"] = "her aramada en yüksek iç CV ortalama AP; nihai yöntem = iki kazanandan yüksek ortalama AP (eşitlikte az parametre, sonra aday sırası)"
(PATHS.results / "final_selection.json").write_text(json.dumps(sel, indent=2, ensure_ascii=False))
display(fs["summary"]); sel
'''),
        md("## 6. Grafikler"),
        code(r'''
plots.search_comparison(res["manual_search_results"], res["random_search_results"], oc,
                        PATHS.figures / "cv_search_comparison.png")
H = PATHS.results / "histories"
r1 = oc[(oc.outer_fold == 1)]
ex = {f"Dış kat 1 — manuel ({r1[r1.method=='manual'].selected_candidate.item()})":
          pd.read_csv(next(H.glob(f"outer1_refit_manual_*.csv"))),
      f"Dış kat 1 — random ({r1[r1.method=='random'].selected_candidate.item()})":
          pd.read_csv(next(H.glob(f"outer1_refit_random_*.csv"))),
      "İç kat (1,1) — M3 SGD": pd.read_csv(H / "outer1_inner_M3_f1.csv"),
      "İç kat (1,1) — M6 sched. kapalı": pd.read_csv(H / "outer1_inner_M6_f1.csv")}
best = {k: int(v.monitor_loss.idxmin()) + 1 for k, v in ex.items()}
plots.history_curves(ex, PATHS.figures / "cv_history_examples.png", best_epochs=best)
from ysa.preprocess import build_preprocessor
from ysa.model import MLP, count_params
cfg = fs["final_config"]
in_dim = build_preprocessor(cfg.scaler, cfg.clip).fit(X_dev).transform(X_dev.iloc[:1]).shape[1]
n_params = count_params(MLP(in_dim, cfg.hidden, cfg.activation, cfg.dropout))
plots.architecture_diagram(in_dim, cfg.hidden, n_params, PATHS.figures / "mlp_architecture.png",
                           activation=cfg.activation.capitalize() if cfg.activation == "tanh" else "ReLU")
plots.nested_cv_flow(PATHS.figures / "nested_cv_flow.png")
print("Girdi boyutu:", in_dim, "parametre:", n_params)
for f in ["cv_search_comparison", "cv_history_examples", "mlp_architecture", "nested_cv_flow"]:
    display(Image(PATHS.figures / f"{f}.png"))
'''),
    ]


def final_nb():
    return [
        md("""
# 03 — Nihai eğitim, kilitli test tahminleri ve bağımsız test

**Bölüm A** test etiketlerine dokunmadan nihai modeli 3 başlangıç seed'iyle eğitir ve etiket
sütunu içermeyen `results/test_predictions_locked.csv` dosyasını yazar. Bu dosya **ayrı bir
commit** ile GitHub'a gönderilir. **Bölüm B** yalnız `assert_committed` geçtikten sonra çalışır.

Birincil (önceden ilan edilen) model: `final_init` listesinin ilk seed'i (= temel seed).
"""),
        code(SETUP),
        md("## Bölüm A — Nihai eğitim ve kilitli tahmin"),
        code(r'''
import json, subprocess, datetime
from ysa.train import TrainConfig
from ysa.final import train_final, write_locked_predictions, assert_committed, evaluate_locked
from ysa.baselines import make_logreg

sel = json.loads((PATHS.results / "final_selection.json").read_text())
cfg = TrainConfig.from_dict(sel["final_config"])
INIT_SEEDS = SEEDS["final_init"]; PRIMARY = INIT_SEEDS[0]
X_dev, y_dev = split.X_dev, split.y_dev.to_numpy()
X_test = split.X.loc[split.test_idx]                     # yalnız özellikler; etiket kullanılmıyor
models = train_final(X_dev, y_dev, cfg, INIT_SEEDS, monitor_seed=SEEDS["monitor"])
logreg = make_logreg().fit(X_dev, y_dev)
pd.DataFrame([{"seed": s, "best_epoch": m.best_epoch, "stop_epoch": m.stop_epoch,
               "train_time_s": m.train_time_s, "warnings": " | ".join(m.warnings)} for s, m in zip(INIT_SEEDS, models)])
'''),
        code(r'''
def learned_stats(pre):
    num = pre.named_transformers_["num"]; cat = pre.named_transformers_["cat"]
    d = {"numeric_columns": list(pre.transformers_[0][2]),
         "imputer_median": num.named_steps["impute"].statistics_.tolist(),
         "categorical_columns": list(pre.transformers_[1][2]),
         "categories": [list(map(str, c)) for c in cat.named_steps["onehot"].categories_]}
    sc = num.named_steps["scaler"]
    d["scaler"] = type(sc).__name__
    d["scaler_params"] = {k: getattr(sc, k).tolist() for k in ("mean_", "scale_", "center_", "data_min_", "data_max_")
                          if hasattr(sc, k)}
    if "clip" in num.named_steps:
        d["clip_lower"] = num.named_steps["clip"].lower_.tolist(); d["clip_upper"] = num.named_steps["clip"].upper_.tolist()
    return d

code_commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
final_hp = {
    "final_method": sel["final_method"], "final_candidate": sel["final_candidate"], "config": cfg.to_dict(),
    "threshold": TRAINING["threshold"], "init_seeds": INIT_SEEDS, "primary_seed": PRIMARY,
    "monitor_seed": SEEDS["monitor"], "monitor_frac": TRAINING["monitor_frac"],
    "training_rules": {k: TRAINING[k] for k in ("max_epochs", "es_patience", "sched_factor", "sched_patience", "min_lr")},
    "imputer": {"numeric": "median", "categorical": "most_frequent (yalnız gerçek NaN; 'unknown' ayrı kategori)"},
    "per_seed": [{"seed": s, "best_epoch": m.best_epoch, "stop_epoch": m.stop_epoch, "n_params": m.n_params,
                  "train_time_s": m.train_time_s, "warnings": m.warnings} for s, m in zip(INIT_SEEDS, models)],
    "preprocessor_primary": learned_stats(models[0].preprocessor),
    "logreg": {"C": 1.0, "max_iter": 2000, "scaler": "StandardScaler", "clip": False},
    "code_commit_at_training": code_commit,
    "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
}
HP = PATHS.results / "final_hyperparameters.json"
# Var olan kayıt hiçbir zaman ezilmez (git dışı/zip koşuları dahil); yeni kilit için dosyayı elle silin.
if not HP.exists():
    HP.write_text(json.dumps(final_hp, indent=2, ensure_ascii=False))
else:  # kilit commit'indeki kayıt korunur; yeniden koşu yalnız karşılaştırılır
    saved = json.loads(HP.read_text())
    same = (saved["config"] == final_hp["config"]
            and [d["best_epoch"] for d in saved["per_seed"]] == [d["best_epoch"] for d in final_hp["per_seed"]])
    if same:
        print("final_hyperparameters.json kilitli; yeniden koşu ile konfigürasyon ve en iyi epoch'lar aynı.")
    else:  # farklı CPU/kütüphane: uyarı ver, Bölüm B yine kilitli (commit'li) tahminleri değerlendirir
        warnings.warn("Yeniden koşu kilitli kayıttan farklı (konfigürasyon veya en iyi epoch). "
                      "Değerlendirilen dosya commit'li test_predictions_locked.csv'dir.")
{k: final_hp[k] for k in ("final_method", "final_candidate", "config", "primary_seed", "per_seed")}
'''),
        code(r'''
LOCKED = PATHS.results / "test_predictions_locked.csv"
# Var olan kilitli dosya hiçbir zaman ezilmez (git dışı/zip koşuları dahil). Sıfırdan kilit üretmek
# için dosyayı elle silin, notebook'u çalıştırın ve dosyayı AYRI bir commit ile gönderin.
if not LOCKED.exists():
    locked = write_locked_predictions(models, X_test, split.test_idx, LOCKED, seeds=INIT_SEEDS, logreg=logreg)
    print("Kilitli dosya yazıldı. ŞİMDİ ayrı bir commit ile push edin; Bölüm B ancak sonra çalışır.")
else:
    # Kilit zaten var: yeniden üretilen tahminler ayrı dosyaya yazılır ve karşılaştırılır.
    rerun = write_locked_predictions(models, X_test, split.test_idx, PATHS.results / "test_predictions_rerun.csv",
                                     seeds=INIT_SEEDS, logreg=logreg)
    locked = pd.read_csv(LOCKED)
    pcols = [c for c in locked.columns if c.startswith("proba_")]
    print("Kilitli dosya mevcut (ezilmedi); yeniden koşu ile en büyük olasılık farkı:",
          float(np.abs(locked[pcols].to_numpy() - rerun[pcols].to_numpy()).max()))
print("Sütunlar:", list(locked.columns))
'''),
        md("""
---
## Bölüm B — Test değerlendirmesi (yalnız kilit commit'inden sonra)

`assert_committed` kilitli dosya git'te commit'lenmemişse ya da sonradan değiştirilmişse hata verir.
""", tags=["part-b"]),
        code(r'''
lock_commit = assert_committed(LOCKED)
y_test = split.y.loc[split.test_idx]                      # test etiketleri ilk kez burada okunur
metrics, stab = evaluate_locked(LOCKED, y_test, seeds=INIT_SEEDS, primary_seed=PRIMARY, out_dir=PATHS.results)
print("Kilit commit'i:", lock_commit)
metrics
'''),
        md("## Bootstrap %95 güven aralıkları (1.000 tekrar, iki sınıf kontrolü)"),
        code(r'''
from ysa.metrics import bootstrap_ci, compute_metrics
from ysa import plots
locked = pd.read_csv(LOCKED)
yt = y_test.loc[locked.orig_index].to_numpy()
ci = pd.concat([bootstrap_ci(yt, locked[f"proba_seed_{PRIMARY}"], n_boot=1000, seed=SEEDS["bootstrap"]).assign(model=f"mlp_seed_{PRIMARY}"),
                bootstrap_ci(yt, locked["proba_logreg"], n_boot=1000, seed=SEEDS["bootstrap"]).assign(model="logreg")])
ci.to_csv(PATHS.results / "test_bootstrap_ci.csv", index=False)
ci
'''),
        md("## Karışıklık matrisleri ve ROC / Precision–Recall eğrileri"),
        code(r'''
m_mlp = compute_metrics(yt, locked[f"proba_seed_{PRIMARY}"]); m_lr = compute_metrics(yt, locked["proba_logreg"])
plots.confusion_matrices({f"MLP ({sel['final_candidate']}, seed {PRIMARY})": (m_mlp["tn"], m_mlp["fp"], m_mlp["fn"], m_mlp["tp"]),
                          "Logistic Regression": (m_lr["tn"], m_lr["fp"], m_lr["fn"], m_lr["tp"])},
                         PATHS.figures / "test_confusion_matrices.png")
dummy_p = np.full(len(yt), y_dev.mean())                   # Dummy (prior): geliştirme kümesi oranı
plots.roc_pr_curves(yt, {"MLP": locked[f"proba_seed_{PRIMARY}"].to_numpy(), "LogReg": locked["proba_logreg"].to_numpy(),
                         "Dummy": dummy_p}, PATHS.figures / "test_roc_pr.png")
display(Image(PATHS.figures / "test_confusion_matrices.png")); display(Image(PATHS.figures / "test_roc_pr.png"))
'''),
        md("## Hata analizi: False Positive ve False Negative örnekleri"),
        code(r'''
from ysa.data import NUM_COLS
Xt = X_test.loc[locked.orig_index]
pred = locked[f"pred_seed_{PRIMARY}"].to_numpy()
grp = np.select([(yt == 1) & (pred == 1), (yt == 0) & (pred == 0), (yt == 0) & (pred == 1), (yt == 1) & (pred == 0)],
                ["TP", "TN", "FP", "FN"], default="?")
counts = pd.Series(grp).value_counts().reindex(["TP", "TN", "FP", "FN"]).rename("n").to_frame()
counts["pct_of_test"] = 100 * counts.n / len(grp)
num = Xt[NUM_COLS].astype(float).assign(group=grp, proba=locked[f"proba_seed_{PRIMARY}"].to_numpy()).groupby("group").mean().reindex(["TP", "TN", "FP", "FN"])
cat = pd.concat({c: pd.crosstab(grp, Xt[c].to_numpy(), normalize="index").round(3) for c in ["poutcome", "contact", "month"]}, axis=1)
counts.to_csv(PATHS.results / "test_error_counts.csv"); num.to_csv(PATHS.results / "test_error_numeric_means.csv")
cat.columns = [f"{a}={b}" for a, b in cat.columns]; cat.index.name = "group"
cat = cat.reindex(["TP", "TN", "FP", "FN"])
cat.to_csv(PATHS.results / "test_error_categorical.csv")
display(counts); display(num); cat
'''),
        md("## Seed kararlılığı (betimsel; en iyi seed ana sonuç olarak seçilmez)"),
        code(r'''
stab
'''),
        md("## Nihai modellerin eğitim eğrileri ve CV ↔ test karşılaştırması"),
        code(r'''
hist = {f"seed {s}": m.history for s, m in zip(INIT_SEEDS, models)}
plots.history_curves(hist, PATHS.figures / "final_training_curves.png",
                     best_epochs={f"seed {s}": m.best_epoch for s, m in zip(INIT_SEEDS, models)})
display(Image(PATHS.figures / "final_training_curves.png"))
oc_sum = pd.read_csv(PATHS.results / "outer_cv_summary.csv").set_index("method")
fsum = pd.read_csv(PATHS.results / "final_selection_summary.csv").set_index("candidate")
cmp = pd.DataFrame([
    {"aşama": f"Dış CV — {sel['final_method']} arama (ort ± SD, n=3)", "ap": oc_sum.loc[sel["final_method"], "ap_mean"],
     "ap_sd": oc_sum.loc[sel["final_method"], "ap_sd"], "roc_auc": oc_sum.loc[sel["final_method"], "roc_auc_mean"]},
    {"aşama": "Dış CV — logreg (ort ± SD, n=3)", "ap": oc_sum.loc["logreg", "ap_mean"], "ap_sd": oc_sum.loc["logreg", "ap_sd"],
     "roc_auc": oc_sum.loc["logreg", "roc_auc_mean"]},
    {"aşama": f"Nihai seçim iç CV — {sel['final_candidate']}", "ap": fsum.loc[sel["final_candidate"], "ap_mean"],
     "ap_sd": fsum.loc[sel["final_candidate"], "ap_sd"], "roc_auc": np.nan},
    {"aşama": f"Bağımsız test — MLP seed {PRIMARY}", "ap": m_mlp["ap"], "ap_sd": np.nan, "roc_auc": m_mlp["roc_auc"]},
    {"aşama": "Bağımsız test — logreg", "ap": m_lr["ap"], "ap_sd": np.nan, "roc_auc": m_lr["roc_auc"]},
])
cmp.to_csv(PATHS.results / "cv_vs_test_summary.csv", index=False)
cmp
'''),
    ]


def main():
    NB.mkdir(exist_ok=True)
    meta = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "language_info": {"name": "python"}}
    import sys
    only = set(sys.argv[1:])
    for name, cells in (("01_eda", eda_nb()), ("02_nested_cv", cv_nb()), ("03_final_test", final_nb())):
        if only and name not in only:
            continue
        nb = nbf.v4.new_notebook(cells=cells, metadata=meta)
        nbf.write(nb, NB / f"{name}.ipynb")
        print("yazıldı:", NB / f"{name}.ipynb")


if __name__ == "__main__":
    main()
