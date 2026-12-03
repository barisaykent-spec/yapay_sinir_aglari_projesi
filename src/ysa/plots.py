"""Rapor grafikleri. Her fonksiyon bir PNG yazar ve Figure'ı döndürür."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from .data import NUM_COLS

C_POS, C_NEG = "#d1495b", "#00798c"
METHOD_COLORS = {"manual": "#2e4057", "random": "#edae49", "dummy": "#999999", "logreg": "#66a182",
                 "MLP": "#2e4057", "LogReg": "#66a182", "Dummy": "#999999"}


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fig


def class_distribution(y: pd.Series, path):
    c = y.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    bars = ax.bar(["no (0)", "yes (1)"], c.to_numpy(), color=[C_NEG, C_POS])
    for b, n in zip(bars, c.to_numpy()):
        ax.text(b.get_x() + b.get_width() / 2, n, f"{n}\n(%{100 * n / c.sum():.1f})",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Gözlem sayısı")
    ax.set_title("Geliştirme kümesinde sınıf dağılımı")
    ax.set_ylim(0, c.max() * 1.2)
    return _save(fig, path)


def numeric_hist_box(X: pd.DataFrame, cols, path, y: pd.Series | None = None):
    fig, axes = plt.subplots(2, len(cols), figsize=(3.0 * len(cols), 5.2), squeeze=False)
    for j, c in enumerate(cols):
        v = X[c].dropna().astype(float)
        axes[0, j].hist(v, bins=30, color="#2e4057", alpha=.85)
        axes[0, j].set_title(c, fontsize=10)
        if y is not None:
            yy = y.loc[v.index]
            axes[1, j].boxplot([v[yy == 0], v[yy == 1]], tick_labels=["y=0", "y=1"], widths=.6)
        else:
            axes[1, j].boxplot(v, widths=.6)
    axes[0, 0].set_ylabel("Frekans")
    axes[1, 0].set_ylabel("Değer")
    return _save(fig, path)


def categorical_bars(X: pd.DataFrame, cols, path, y: pd.Series | None = None):
    n = len(cols)
    ncol = min(3, n)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.2 * nrow), squeeze=False)
    for ax, c in zip(axes.ravel(), cols):
        vc = X[c].value_counts()
        colors = ["#d1495b" if lvl == "unknown" else "#2e4057" for lvl in vc.index]
        ax.barh(vc.index.astype(str)[::-1], vc.to_numpy()[::-1], color=colors[::-1])
        if y is not None:
            rate = y.groupby(X[c].to_numpy()).mean().reindex(vc.index)
            for i, (lvl, r) in enumerate(zip(vc.index[::-1], rate.to_numpy()[::-1])):
                ax.text(vc.max() * 1.01, i, f"%{100 * r:.0f}", va="center", fontsize=7)
            ax.set_xlim(0, vc.max() * 1.18)
        ax.set_title(c, fontsize=10)
        ax.tick_params(labelsize=8)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    return _save(fig, path)


def correlation_matrix(X: pd.DataFrame, path, cols=NUM_COLS):
    corr = X[list(cols)].astype(float).corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(cols)), cols, fontsize=8)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(corr.iloc[i, j]) > .6 else "black")
    fig.colorbar(im, ax=ax, shrink=.8, label="Pearson r")
    ax.set_title("Sayısal özelliklerin korelasyon matrisi (geliştirme kümesi)")
    return _save(fig, path)


def history_curves(histories: dict[str, pd.DataFrame], path, best_epochs: dict | None = None):
    n = len(histories)
    fig, axes = plt.subplots(2, n, figsize=(3.6 * n, 5.4), squeeze=False, sharex="col")
    for j, (name, h) in enumerate(histories.items()):
        ax = axes[0, j]
        ax.plot(h.epoch, h.train_loss, label="eğitim (fit)", color="#2e4057")
        ax.plot(h.epoch, h.monitor_loss, label="izleme", color="#d1495b")
        if best_epochs and name in best_epochs:
            ax.axvline(best_epochs[name], ls="--", color="gray", lw=1)
        ax.set_title(name, fontsize=9)
        axes[1, j].plot(h.epoch, h.lr, color="#edae49", drawstyle="steps-post")
        axes[1, j].set_yscale("log")
        axes[1, j].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("BCE kaybı")
    axes[1, 0].set_ylabel("Öğrenme oranı")
    axes[0, 0].legend(fontsize=8)
    return _save(fig, path)


def confusion_matrices(cms: dict[str, tuple[int, int, int, int]], path):
    """cms: ad → (tn, fp, fn, tp)."""
    fig, axes = plt.subplots(1, len(cms), figsize=(3.6 * len(cms), 3.3), squeeze=False)
    for ax, (name, (tn, fp, fn, tp)) in zip(axes[0], cms.items()):
        m = np.array([[tn, fp], [fn, tp]])
        ax.imshow(m, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{m[i, j]}\n(%{100 * m[i, j] / m[i].sum():.1f})", ha="center",
                        va="center", color="white" if m[i, j] > m.max() / 2 else "black", fontsize=9)
        ax.set_xticks([0, 1], ["Tahmin 0", "Tahmin 1"])
        ax.set_yticks([0, 1], ["Gerçek 0", "Gerçek 1"])
        ax.set_title(name, fontsize=10)
    return _save(fig, path)


def roc_pr_curves(y, probas: dict[str, np.ndarray], path):
    y = np.asarray(y)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 4))
    for name, p in probas.items():
        fpr, tpr, _ = roc_curve(y, p)
        a1.plot(fpr, tpr, label=f"{name} (ROC-AUC={roc_auc_score(y, p):.3f})",
                color=METHOD_COLORS.get(name))
        prec, rec, _ = precision_recall_curve(y, p)
        a2.step(rec, prec, where="post", label=f"{name} (AP={average_precision_score(y, p):.3f})",
                color=METHOD_COLORS.get(name))
    a1.plot([0, 1], [0, 1], ls=":", color="gray")
    a2.axhline(y.mean(), ls=":", color="gray", label=f"prevalans={y.mean():.3f}")
    a1.set(xlabel="1 − Özgüllük (FPR)", ylabel="Duyarlılık (TPR)", title="ROC")
    a2.set(xlabel="Duyarlılık (Recall)", ylabel="Kesinlik (Precision)", title="Precision–Recall")
    a1.legend(fontsize=8, loc="lower right")
    a2.legend(fontsize=8, loc="upper right")
    return _save(fig, path)


def search_comparison(manual_inner: pd.DataFrame, random_inner: pd.DataFrame,
                      outer: pd.DataFrame, path):
    """Sol: adayların iç CV AP'si (dış kat başına ortalama); sağ: dış değerlendirme AP'si."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [2, 1]})
    allc = pd.concat([manual_inner.assign(search="manual"), random_inner.assign(search="random")])
    per = allc.groupby(["search", "candidate", "outer_fold"], sort=False)["ap"].mean().reset_index()
    cands = list(dict.fromkeys(per.candidate))
    for i, c in enumerate(cands):
        d = per[per.candidate == c]
        col = METHOD_COLORS[d.search.iloc[0]]
        a1.bar(i, d.ap.mean(), color=col, alpha=.75)
        a1.scatter(np.full(len(d), i), d.ap, color="black", s=12, zorder=3)
    a1.set_xticks(range(len(cands)), cands)
    a1.set_ylabel("İç CV AP (dış kat başına ortalama)")
    a1.set_title("Adayların iç CV performansı")
    lo = per.ap.min()
    a1.set_ylim(max(0, lo - .05), per.ap.max() + .03)
    methods = list(dict.fromkeys(outer.method))
    for i, m in enumerate(methods):
        d = outer[outer.method == m]
        a2.bar(i, d.ap.mean(), yerr=d.ap.std(ddof=1) if len(d) > 1 else None,
               color=METHOD_COLORS.get(m, "gray"), alpha=.8, capsize=4)
        a2.scatter(np.full(len(d), i), d.ap, color="black", s=12, zorder=3)
    a2.set_xticks(range(len(methods)), methods)
    a2.set_ylabel("Dış değerlendirme AP")
    a2.set_title("Dış CV (ortalama ± SD, n=3)")
    return _save(fig, path)


def _box(ax, x, y, w, h, text, color="#e8eef4", fs=8):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02",
                                fc=color, ec="#2e4057", lw=1))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs)


def _arrow(ax, p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10, color="#2e4057", lw=1))


def architecture_diagram(in_dim: int, hidden: tuple[int, ...], n_params: int, path,
                         activation: str = "ReLU"):
    layers = [f"Girdi\n{in_dim} özellik"] + [f"Linear {a}→{b}\n+ {activation}" for a, b in
                                             zip((in_dim,) + tuple(hidden[:-1]), hidden)]
    layers += [f"Linear {hidden[-1]}→1\n(logit)"]
    n = len(layers) + 2
    fig, ax = plt.subplots(figsize=(1.9 * n, 2.6))
    xs = np.arange(n) * 1.9
    for x, t in zip(xs, layers):
        _box(ax, x, 1, 1.5, .8, t)
    _box(ax, xs[-2], 1.6, 1.5, .55, "BCEWithLogitsLoss\n(eğitim)", "#fbe3e6")
    _box(ax, xs[-2], .4, 1.5, .55, "sigmoid → olasılık", "#fff3d6")
    _box(ax, xs[-1], .4, 1.5, .55, "eşik 0.50 → sınıf", "#e3f1e7")
    for a, b in zip(xs[:len(layers) - 1], xs[1:len(layers)]):
        _arrow(ax, (a + .75, 1), (b - .75, 1))
    _arrow(ax, (xs[len(layers) - 1] + .75, 1.1), (xs[-2] - .75, 1.6))
    _arrow(ax, (xs[len(layers) - 1] + .75, .9), (xs[-2] - .75, .4))
    _arrow(ax, (xs[-2] + .75, .4), (xs[-1] - .75, .4))
    ax.set_title(f"MLP mimarisi — öğrenilebilir parametre: {n_params:,}".replace(",", "."), fontsize=10)
    ax.set_xlim(-1, xs[-1] + 1)
    ax.set_ylim(0, 2.1)
    ax.axis("off")
    return _save(fig, path)


def nested_cv_flow(path):
    fig, ax = plt.subplots(figsize=(11, 5.6))
    _box(ax, 5.5, 5.2, 4.0, .6, "bank-additional.csv (4.119) → duration çıkar, 19 kopya sil (4.100)")
    _box(ax, 3.0, 4.2, 3.6, .6, "Geliştirme %80 (stratified)", "#e3f1e7")
    _box(ax, 8.8, 4.2, 3.4, .6, "Bağımsız test %20 — kilitli", "#fbe3e6")
    _box(ax, 3.0, 3.2, 4.6, .6, "Dış StratifiedKFold(3): dış eğitim | dış değerlendirme")
    _box(ax, 1.5, 2.1, 2.7, .75, "İç StratifiedKFold(3)\nM1–M6 (manuel arama)", "#e8eef4")
    _box(ax, 4.6, 2.1, 2.7, .75, "Aynı iç katlar\nR1–R6 (random search)", "#fff3d6")
    _box(ax, 3.0, 1.0, 5.8, .75, "İç eğitim → fit (%85: ön işleme + ağırlık) | izleme (%15: BCE, ES, LR)\n"
                                 "iç doğrulama → AP → her aramadan 1 kazanan", "#f4f4f4", fs=7.5)
    _box(ax, 3.0, .05, 5.8, .6, "Kazananlar dış eğitimde yeniden eğitilir → dış değerlendirmede 1 kez ölçülür\n"
                                "+ Dummy ve LogReg aynı dış katlarda", "#f4f4f4", fs=7.5)
    _box(ax, 8.8, 2.6, 3.4, 1.4, "Tüm geliştirmede 3 iç kat × 12 aday\n→ nihai yöntem + konfigürasyon\n"
                                 "→ 3 seed ile nihai eğitim\n→ etiketsiz tahmin, ayrı commit", "#e3f1e7", fs=7.5)
    _box(ax, 8.8, .9, 3.4, .75, "Commit sonrası test metrikleri,\nbootstrap %95 GA, hata analizi", "#fbe3e6",
         fs=7.5)
    for p, q in [((4.6, 4.9), (3.4, 4.5)), ((6.4, 4.9), (8.4, 4.5)), ((3.0, 3.9), (3.0, 3.5)),
                 ((2.4, 2.9), (1.8, 2.5)), ((3.6, 2.9), (4.4, 2.5)), ((1.6, 1.7), (2.2, 1.4)),
                 ((4.6, 1.7), (3.8, 1.4)), ((3.0, .62), (3.0, .35)), ((4.8, 4.0), (7.1, 3.1)),
                 ((8.8, 1.9), (8.8, 1.3)), ((8.8, 3.9), (8.8, 3.3))]:
        _arrow(ax, p, q)
    ax.set_xlim(-.2, 10.8)
    ax.set_ylim(-.4, 5.6)
    ax.axis("off")
    ax.set_title("Veri bölünmesi, nested CV ve kilitli test akışı", fontsize=11)
    return _save(fig, path)
