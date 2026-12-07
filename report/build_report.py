"""Teknik raporu (Türkçe) results/ ve figures/ içeriğinden üretir: report/rapor.docx.

Rapordaki bütün sayılar bu betikte CSV/JSON dosyalarından okunur; elle girilmiş
performans değeri yoktur. PDF için:
    python report/build_report.py
    soffice --headless --convert-to pdf --outdir . report/rapor.docx && mv rapor.pdf report.pdf
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT  # noqa: F401
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from turkish import ek

ROOT = Path(__file__).resolve().parents[1]
R, F = ROOT / "results", ROOT / "figures"
OUT = ROOT / "report" / "rapor.docx"

AUTHOR = "Barış Refik Aykent"
STUDENT_NO = "244329058"
COURSE = "Yapay Sinir Ağları — Yüksek Lisans Ara Sınav Projesi"
REPO = "https://github.com/barisaykent-spec/yapay_sinir_aglari_projesi"
SIM = "https://claude.ai/artifact/8WCJAVQdAhNGajbsf5wHro"
SIM_SRC = f"{REPO}/tree/main/docs/simulator"


# ---------------------------------------------------------------- veri
def csv(name, **kw):
    return pd.read_csv(R / f"{name}.csv", **kw)


split = csv("dataset_split_summary").set_index("partition")
dup = csv("eda_duplicates")
special = csv("eda_special_codes").set_index("column")
cls = csv("eda_class_distribution")
nsum = csv("eda_numeric_summary", index_col=0)
nbc = csv("eda_numeric_by_class", index_col=0)
outl = csv("eda_outliers", index_col=0)
corr = csv("eda_correlation", index_col=0)
rates = csv("eda_positive_rate_by_category")
cands = csv("candidate_configs").set_index("candidate")
inner_all = csv("inner_cv_summary_overall").set_index("candidate")
inner_fold = csv("inner_cv_summary_by_outer_fold")
oc = csv("outer_cv_results")
osum = csv("outer_cv_summary").set_index("method")
optsum = csv("optimizer_time_summary").set_index("optimizer")
warn = csv("training_warnings").assign(stage="nested CV")
_fw = csv("final_selection_inner_results")
_fw = _fw[_fw.warnings.fillna("") != ""]
warn = pd.concat([warn, pd.DataFrame({"outer_fold": "–", "candidate": _fw.candidate, "inner_fold": _fw.inner_fold,
                                      "warnings": _fw.warnings, "stage": "nihai seçim"})], ignore_index=True)
N_WARN_NESTED = int((warn.stage == "nested CV").sum())
fsum = csv("final_selection_summary").set_index("candidate")
fsel = json.loads((R / "final_selection.json").read_text())
fhp = json.loads((R / "final_hyperparameters.json").read_text())
tm = csv("test_metrics").set_index("model")
ci = csv("test_bootstrap_ci")
stab = csv("seed_stability_results")
errc = csv("test_error_counts", index_col=0)
errn = csv("test_error_numeric_means", index_col=0)
errcat = csv("test_error_categorical", index_col=0)
env = json.loads((R / "environment.json").read_text())
manres = csv("manual_search_results")
rndres = csv("random_search_results")
SEEDS = json.loads((ROOT / "configs" / "training.json").read_text())["seeds"]

PRIMARY = fhp["primary_seed"]
FC = fsel["final_candidate"]
MLPK = f"mlp_seed_{PRIMARY}"
n_all, n_dev, n_test = (int(split.loc[k, "n"]) for k in ("all", "development", "test"))
pos_dev = split.loc["development", "pos_rate"]


def f(x, d=3):
    """Türkçe ondalık virgül."""
    if isinstance(x, (int, np.integer)):
        return f"{x:,}".replace(",", ".")
    return f"{x:.{d}f}".replace(".", ",")


def pm(m, s, d=3):
    return f"{f(m, d)} ± {f(s, d)}"


def pct(x, d=1):
    return f"%{f(100 * x, d)}"


def hid(h):
    h = json.loads(h.replace("(", "[").replace(")", "]").replace(",]", "]")) if isinstance(h, str) else h
    return "(" + ", ".join(map(str, h)) + ("," if len(h) == 1 else "") + ")"


OPT = {"sgd": "SGD+M", "adam": "Adam", "adamw": "AdamW"}
SCL = {"standard": "Standard", "minmax": "MinMax", "robust": "Robust"}

# ---------------------------------------------------------------- belge yardımcıları
doc = Document()
sec = doc.sections[0]
sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
sec.left_margin = sec.right_margin = Cm(2.2)
sec.top_margin = sec.bottom_margin = Cm(2.0)
st = doc.styles["Normal"]
st.font.name = "Times New Roman"
st.font.size = Pt(11)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
st.paragraph_format.space_after = Pt(4)
st.paragraph_format.line_spacing = 1.1
for lvl, size in ((1, 14), (2, 12)):
    h = doc.styles[f"Heading {lvl}"]
    h.font.name, h.font.size, h.font.color.rgb = "Times New Roman", Pt(size), RGBColor(0x1F, 0x2A, 0x44)
    h.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    h.paragraph_format.space_before, h.paragraph_format.space_after = Pt(10), Pt(4)

counters = {"t": 0, "s": 0}
REF: dict[str, str] = {}
ORDER_FILE = ROOT / "report" / ".label_order.json"
_cached = json.loads(ORDER_FILE.read_text()) if ORDER_FILE.exists() else {}
_inserted: dict[str, list[str]] = {"t": [], "s": []}


def label(kind, key):
    """Numaralar tablo/şekillerin belgeye EKLENME sırasına göre verilir (önceki koşudan
    önbelleklenir); sıra değiştiyse betik yeniden çalıştırılmalıdır (main bunu yapar)."""
    if key not in REF:
        order = _cached.get(kind, [])
        if key in order:
            n = order.index(key) + 1
        else:
            counters[kind] += 1
            n = 100 + counters[kind]
        REF[key] = f"{'Tablo' if kind == 't' else 'Şekil'} {n}"
    return REF[key]


def P(text, bold_prefix=None, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=None, italic=False):
    p = doc.add_paragraph()
    p.alignment = align
    if bold_prefix:
        r = p.add_run(bold_prefix)
        r.bold = True
        if size:
            r.font.size = Pt(size)
    r = p.add_run(text)
    r.italic = italic
    if size:
        r.font.size = Pt(size)
    return p


def add_link(p, text, url, size=None):
    """Paragrafa tıklanabilir (mavi, altı çizili) bir bağlantı ekler."""
    rid = p.part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
                           is_external=True)
    h = OxmlElement("w:hyperlink")
    h.set(qn("r:id"), rid)
    r = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    c = OxmlElement("w:color"); c.set(qn("w:val"), "1F5FBF"); rpr.append(c)
    u = OxmlElement("w:u"); u.set(qn("w:val"), "single"); rpr.append(u)
    if size:
        sz = OxmlElement("w:sz"); sz.set(qn("w:val"), str(int(size * 2))); rpr.append(sz)
    r.append(rpr)
    t = OxmlElement("w:t"); t.text = text; t.set(qn("xml:space"), "preserve"); r.append(t)
    h.append(r)
    p._p.append(h)
    return p


def link_line(label_text, url, align=WD_ALIGN_PARAGRAPH.LEFT, size=None):
    p = P(label_text, align=align, size=size)
    add_link(p, url, url, size=size)
    return p


def bullets(items):
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        if isinstance(it, tuple):
            p.add_run(it[0]).bold = True
            p.add_run(it[1])
        else:
            p.add_run(it)


def H(text, lvl=1):
    doc.add_heading(text, level=lvl)


def caption(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(6)
    head, _, rest = text.partition(". ")
    r = p.add_run(head + ". ")
    r.bold = True
    r.font.size = Pt(9.5)
    r2 = p.add_run(rest)
    r2.font.size = Pt(9.5)


def _shade(cell, hex_):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_)
    tcPr.append(shd)


TEXT_W = 16.6  # cm


def _auto_widths(df, size):
    """Her sütun için gereken mutlak genişlik (karakter × font + iç boşluk); artan alan orantılı dağıtılır."""
    ch = size * 0.0235  # cm / karakter (Times, yaklaşık)
    lens = []
    for c in df.columns:
        words = max((len(w) for w in str(c).split()), default=1)
        lens.append(max([words] + [len(str(v)) for v in df[c]]))
    need = [0.42 + L * ch for L in lens]
    tot = sum(need)
    if tot >= TEXT_W:
        return need
    extra = TEXT_W - tot
    return [n + extra * n / tot for n in need]


def _row_props(row, header=False):
    trPr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:cantSplit")
    trPr.append(el)
    if header:
        trPr.append(OxmlElement("w:tblHeader"))


def table(key, title, df: pd.DataFrame, widths=None, size=8.5, bold_rows=()):
    lab = label("t", key)
    _inserted["t"].append(key)
    caption(f"{lab}. {title}")
    doc.paragraphs[-1].paragraph_format.keep_with_next = True
    t = doc.add_table(rows=1, cols=len(df.columns))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    tblPr = t._tbl.tblPr
    lay = OxmlElement("w:tblLayout")
    lay.set(qn("w:type"), "fixed")
    tblPr.append(lay)
    widths = widths or _auto_widths(df, size)
    sc = TEXT_W / sum(widths) if sum(widths) > TEXT_W else 1.0
    widths = [w * sc for w in widths]
    grid = t._tbl.tblGrid
    for j, gc in enumerate(grid.findall(qn("w:gridCol"))):
        gc.set(qn("w:w"), str(int(widths[j] / 2.54 * 1440)))
    for j, c in enumerate(df.columns):
        cell = t.rows[0].cells[j]
        cell.text = ""
        r = cell.paragraphs[0].add_run(str(c))
        r.bold, r.font.size = True, Pt(size)
        _shade(cell, "DCE3EE")
    for i, row in enumerate(df.itertuples(index=False)):
        cells = t.add_row().cells
        for j, v in enumerate(row):
            cells[j].text = ""
            r = cells[j].paragraphs[0].add_run(str(v))
            r.font.size = Pt(size)
            r.bold = i in bold_rows
    for i, row in enumerate(t.rows):
        _row_props(row, header=(i == 0))
        for j, cell in enumerate(row.cells):
            cell.paragraphs[0].paragraph_format.space_after = Pt(0)
            cell.paragraphs[0].paragraph_format.keep_with_next = i < len(t.rows) - 1 and len(t.rows) <= 15
            cell.width = Cm(widths[j])
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def figure(key, path, title, width=15.5):
    lab = label("s", key)
    _inserted["s"].append(key)
    p = doc.add_paragraph()
    p.paragraph_format.keep_with_next = True
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Cm(width))
    caption(f"{lab}. {title}")


def page_break():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def add_page_numbers():
    for s in doc.sections:
        p = s.footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run()
        for t_, txt in (("begin", None), (None, "PAGE"), ("end", None)):
            if t_:
                el = OxmlElement("w:fldChar")
                el.set(qn("w:fldCharType"), t_)
            else:
                el = OxmlElement("w:instrText")
                el.set(qn("xml:space"), "preserve")
                el.text = txt
            r._r.append(el)


# ---------------------------------------------------------------- türetilmiş değerler
PARAM_MEAN = pd.concat([manres, rndres]).groupby("candidate").n_params.mean()
inner_all["n_params"] = PARAM_MEAN.reindex(inner_all.index)
m1, m3, m4, m5, m6 = (inner_all.loc[k] for k in ("M1", "M3", "M4", "M5", "M6"))
sel_man = oc[oc.method == "manual"].selected_candidate.tolist()
sel_rnd = oc[oc.method == "random"].selected_candidate.tolist()
ap_ci = ci[(ci.model == MLPK) & (ci.metric == "ap")].iloc[0]
auc_ci = ci[(ci.model == MLPK) & (ci.metric == "roc_auc")].iloc[0]
f1_ci = ci[(ci.model == MLPK) & (ci.metric == "f1")].iloc[0]
lr_ap_ci = ci[(ci.model == "logreg") & (ci.metric == "ap")].iloc[0]
stab_s = stab.set_index(stab.seed.astype(str))
cfg = fhp["config"]
in_dim = (fhp["per_seed"][0]["n_params"] - cfg["hidden"][-1] - 1) // cfg["hidden"][0] - 1 \
    if len(cfg["hidden"]) == 1 else None
n_param_final = fhp["per_seed"][0]["n_params"]
same_m1_m6 = bool(np.isclose(m1.ap_mean, m6.ap_mean) and np.isclose(m1.best_epoch_mean, m6.best_epoch_mean))
total_train = manres.train_time_s.sum() + rndres.train_time_s.sum()
r_corr = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack()
top_corr = r_corr.abs().sort_values(ascending=False).index[:3]
p_succ = rates[(rates.iloc[:, 0] == "poutcome") & (rates.level == "success")].pos_rate.item()
p_def_unk = rates[(rates.iloc[:, 0] == "default") & (rates.level == "unknown")].pos_rate.item()
p_def_no = rates[(rates.iloc[:, 0] == "default") & (rates.level == "no")].pos_rate.item()

# ---------------------------------------------------------------- kapak
for _ in range(5):
    doc.add_paragraph()
P("MLP ile Sınıflandırma: Banka Pazarlama Verisinde Ön İşleme, Hiperparametre Araması ve İç İçe Çapraz Doğrulama",
  align=WD_ALIGN_PARAGRAPH.CENTER, size=18).runs[0].bold = True
doc.add_paragraph()
P("Teknik Rapor", align=WD_ALIGN_PARAGRAPH.CENTER, size=13)
for _ in range(3):
    doc.add_paragraph()
for line in (AUTHOR, f"Öğrenci no: {STUDENT_NO}", COURSE, "Aralık 2026", "",
             f"Temel seed = 29058 + 2026 = {SEEDS['python']}"):
    P(line, align=WD_ALIGN_PARAGRAPH.CENTER, size=11.5)
link_line("GitHub: ", REPO, align=WD_ALIGN_PARAGRAPH.CENTER, size=11.5)
link_line("Etkileşimli simülatör: ", SIM, align=WD_ALIGN_PARAGRAPH.CENTER, size=11.5)
page_break()

# ---------------------------------------------------------------- 1. Özet
H("1. Özet ve araştırma sorusu")
P(f"Bu çalışmada UCI Bank Marketing veri setinin bank-additional.csv dosyasıyla (4.119 gözlem) bir telefon "
  f"pazarlama kampanyasında müşterinin vadeli mevduat açıp açmayacağı ikili sınıflandırma problemi olarak "
  f"modellenmiştir. Araştırma sorusu şudur: Ön işleme, mimari, optimizer ve öğrenme oranı kontrolü "
  f"seçimleri PyTorch ile kurulan bir Çok Katmanlı Algılayıcının (MLP) genelleme başarısını, veri sızıntısı "
  f"olmadan kurulmuş bir iç içe çapraz doğrulama (nested CV) düzeninde ne ölçüde değiştirir ve en iyi MLP "
  f"basit bir doğrusal referansı (Logistic Regression) geçer mi?")
P(f"Görüşme süresi (duration) hedef sızıntısı olduğu için çıkarılmış, ardından tamamen aynı {dup.n[1]} kayıt "
  f"silinmiş ve {f(n_all)} kayıt stratified olarak %80 geliştirme ({f(n_dev)}) ve %20 bağımsız test "
  f"({f(n_test)}) kümelerine ayrılmıştır. Zorunlu altı manuel (M1–M6) ve tekrarlanabilir Random Search ile "
  f"üretilmiş altı otomatik (R1–R6) aday, aynı 3×3 nested CV katlarında AP (average precision) ile "
  f"karşılaştırılmıştır. Dış CV'de manuel arama {pm(osum.loc['manual','ap_mean'], osum.loc['manual','ap_sd'])}, "
  f"otomatik arama {pm(osum.loc['random','ap_mean'], osum.loc['random','ap_sd'])}, Logistic Regression "
  f"{pm(osum.loc['logreg','ap_mean'], osum.loc['logreg','ap_sd'])} ve Dummy "
  f"{pm(osum.loc['dummy','ap_mean'], osum.loc['dummy','ap_sd'])} AP elde etmiştir (ortalama ± SD, n = 3 kat). "
  f"Tüm geliştirme kümesindeki yeni iç CV ile seçilen nihai model {FC} "
  f"({OPT[cfg['optimizer']]}, gizli katman {hid(cfg['hidden'])}, {cfg['activation']}, dropout {f(cfg['dropout'],1)}) "
  f"kilitli bağımsız testte AP = {f(tm.loc[MLPK,'ap'])} (%95 bootstrap GA {f(ap_ci.ci_low)}–{f(ap_ci.ci_high)}), "
  f"ROC-AUC = {f(tm.loc[MLPK,'roc_auc'])} vermiştir; Logistic Regression aynı testte AP = {f(tm.loc['logreg','ap'])}. "
  f"Temel bulgu: Hiperparametre farklarının AP üzerindeki etkisi katlar arası değişkenlikten küçüktür ve MLP, "
  f"doğrusal referansa göre anlamlı bir üstünlük göstermemiştir.")

# ---------------------------------------------------------------- 2. Giriş
H("2. Giriş")
P("MLP, doğrusal katmanlar ile doğrusal olmayan aktivasyonların ardışık bileşiminden oluşan ileri beslemeli bir "
  "yapay sinir ağıdır. İkili sınıflandırmada son katman tek bir logit üretir; eğitimde bu logit sayısal olarak "
  "kararlı BCEWithLogitsLoss kaybına verilir, tahminde sigmoid ile olasılığa, karar eşiğiyle (0,50) sınıfa "
  "dönüştürülür. Bir MLP'nin başarısı ağırlıklar kadar hiperparametrelere de bağlıdır: mimari (katman ve nöron "
  "sayısı), optimizer (SGD + Momentum, Adam, AdamW), başlangıç öğrenme oranı (LR), weight decay, batch boyutu, "
  "dropout ve ön işleme seçimleri. Hiperparametre optimizasyonu bu seçimleri veriyle yapar; ancak seçim ve "
  "performans ölçümü aynı veride yapılırsa skor iyimser yanlı olur. Nested CV bu iki işi ayırır: iç CV aday "
  "seçer, dış CV seçme yönteminin kendisinin genelleme performansını ölçer.")
P(f"Veri setinde pozitif sınıf oranı yaklaşık {ek(pct(pos_dev), 'dir')}. Bu dengesizlikte her örneğe 'hayır' diyen bir "
  f"model {pct(1 - pos_dev)} doğruluk elde eder; bu nedenle doğruluk yerine pozitif sınıfa odaklanan AP birincil "
  f"seçim metriği olarak kullanılmıştır. AP, scikit-learn average_precision_score ile hesaplanan adım "
  f"fonksiyonu toplamıdır ve trapez yöntemiyle hesaplanan PR-AUC ile aynı şey değildir. Çalışmanın amacı en "
  f"yüksek test skorunu elde etmek değil; sızıntısız, tekrar edilebilir ve gerekçeli bir model seçme ve "
  f"değerlendirme süreci kurmaktır.")

# ---------------------------------------------------------------- 3. Veri seti ve EDA
H("3. Veri seti ve keşifsel veri analizi")
P(f"Veri, Moro, Rita ve Cortez (2014) tarafından UCI deposunda yayımlanan Portekiz bankası doğrudan pazarlama "
  f"kampanyalarından gelir: 20 girdi özelliği (10 kategorik, 10 sayısal; müşteri, son temas, kampanya ve "
  f"makroekonomik gruplar) ve ikili hedef y. Değişken adları, tipleri ve hedef etiketleri okunduktan sonra "
  f"aşağıdaki sabit kararlar uygulanmıştır: (i) duration görüşmeden önce bilinmediği için çıkarılmıştır; "
  f"(ii) y 'yes'→1, 'no'→0; (iii) duration çıkarıldıktan sonra özellikleri ve etiketi tamamen aynı olan "
  f"{dup.n[1]} satır, bölmeden önce ilk kayıt tutularak silinmiştir. Aynı satırın hem eğitimde hem testte "
  f"bulunması sızıntı yaratacağı ve StratifiedKFold zorunlu olduğu için grup bazlı bölme yerine tekilleştirme "
  f"seçilmiştir; aynı özellik fakat farklı etiket taşıyan {dup.n[2]} satır gerçek gözlem olarak tutulmuştur. "
  f"Müşteri kimliği bulunmadığından aynı kişinin farklı kayıtları tespit edilemez; bu nedenle rastgele bölme "
  f"farklı zamanlara veya kişilere genellemeyi kanıtlamaz.")
P(f"{label('t','split')} veri bölünmesini özetler. Temel seed 31084'ten türetilen bölme seed'i ({SEEDS['split']}) ile "
  f"stratified %80/%20 ayrımı yapılmış; satır indeksleri ve sınıf oranları dataset_split.csv dosyasına "
  f"kaydedilmiştir. Bu bölümdeki bütün analizler yalnızca geliştirme kümesinde yapılmıştır.")
table("split", "Veri bölünmesi ve sınıf dağılımı (dataset_split_summary.csv).",
      pd.DataFrame({"Küme": ["Tümü (tekilleştirme sonrası)", "Geliştirme", "Bağımsız test"],
                    "n": [f(int(split.loc[k, 'n'])) for k in ("all", "development", "test")],
                    "Pozitif (y=1)": [f(int(split.loc[k, 'n_pos'])) for k in ("all", "development", "test")],
                    "Pozitif oranı": [pct(split.loc[k, 'pos_rate'], 2) for k in ("all", "development", "test")]}),
      widths=[6, 2.5, 3, 3])
P(f"Ham dosyada gerçek eksik değer (NaN) yoktur; eksiklik özel kodlarla temsil edilir ({label('t','special')}). "
  f"Kategoriklerde 'unknown' en çok default sütununda görülür ({pct(special.loc['default','pct_unknown']/100)}); "
  f"bu değer otomatik olarak NaN sayılmamış, ayrı kategori olarak tutulmuştur. Bu kural plan aşamasında, hedefe "
  f"bakılmadan sabitlenmiştir. pdays = 999 ('daha önce temas yok') geliştirme satırlarının "
  f"{ek(pct(special.loc['pdays','pct_999']/100), 'inde')} görülür; silinmemiş, pdays_never göstergesine dönüştürülmüş, "
  f"pdays ise 999 yerine eksik kabul edilip kat içinde medyanla tamamlanmıştır.")
sp = special.reset_index()
sp = sp[(sp.n_unknown > 0) | (sp.n_999 > 0)]
table("special", "Geliştirme kümesinde özel kodlu değerler (eda_special_codes.csv).",
      pd.DataFrame({"Sütun": sp.column, "'unknown' (n)": sp.n_unknown.map(f),
                    "'unknown' (%)": sp.pct_unknown.map(lambda v: f(v, 1)),
                    "999 (n)": sp.n_999.map(f), "999 (%)": sp.pct_999.map(lambda v: f(v, 1))}),
      widths=[3, 3, 3, 2.5, 2.5])
P(f"Sınıf dağılımı {ek(label('s','eda1'), 'in')} sol panelinde verilmiştir: {f(int(cls.n[0]))} negatif "
  f"({pct(cls.pct[0]/100)}) ve {f(int(cls.n[1]))} pozitif ({pct(cls.pct[1]/100)}). Dengesizlik nedeniyle AP'nin "
  f"şans düzeyi prevalansa (≈ {f(pos_dev, 2)}) eşittir; Dummy modelin AP'si bu değeri doğrular. "
  f"{label('t','num')} sayısal özelliklerin tanımlayıcı istatistiklerini verir. campaign sağa çarpıktır (medyan "
  f"{f(nsum.loc['campaign','median'],0)}, maksimum {f(nsum.loc['campaign','max'],0)}, IQR dışında "
  f"{pct(outl.loc['campaign','pct_outliers']/100)}); previous değerlerinin çoğu sıfırdır. Aykırı değerler IQR "
  f"kuralıyla işaretlenmiş, silinmemiştir; arama uzayında 'kırpma yok' ve 'fit alt kümesinde öğrenilen %1–%99 "
  f"yüzdeliklerine göre kırpma' seçenekleri yer alır.")
show = ["age", "campaign", "pdays", "previous", "emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
table("num", "Sayısal özelliklerin tanımlayıcı istatistikleri, geliştirme kümesi (eda_numeric_summary.csv; pdays yalnız 999 dışı değerler).",
      pd.DataFrame({"Özellik": show, "n": [f(int(nsum.loc[c, 'n'])) for c in show],
                    "Ort.": [f(nsum.loc[c, 'mean'], 2) for c in show], "Medyan": [f(nsum.loc[c, 'median'], 2) for c in show],
                    "SD": [f(nsum.loc[c, 'sd'], 2) for c in show], "IQR": [f(nsum.loc[c, 'iqr'], 2) for c in show],
                    "Min": [f(nsum.loc[c, 'min'], 2) for c in show], "Maks": [f(nsum.loc[c, 'max'], 2) for c in show],
                    "y=0 ort.": [f(nbc.loc[c, 'mean_y0'], 2) for c in show],
                    "y=1 ort.": [f(nbc.loc[c, 'mean_y1'], 2) for c in show]}),
      size=8)
c1, c2 = top_corr[0]
P(f"Korelasyon matrisi ({label('s','eda2')}) makroekonomik değişkenlerin güçlü biçimde ilişkili olduğunu gösterir "
  f"(ör. {c1}–{c2}: r = {f(corr.loc[c1, c2], 2)}). Sınıflara göre karşılaştırmada pozitiflerde euribor3m medyanı "
  f"{f(nbc.loc['euribor3m','median_y1'],2)}, negatiflerde {ek(f(nbc.loc['euribor3m','median_y0'],2), 'dir')}; önceki "
  f"kampanyası başarılı olanlarda (poutcome = success) pozitif oranı {ek(pct(p_succ, 0), 'dir')}. default = unknown "
  f"grubunun pozitif oranı ({pct(p_def_unk, 1)}) 'no' grubundan ({pct(p_def_no, 1)}) düşüktür; bu, unknown'un "
  f"bilgi taşıdığını ve ayrı kategori olarak tutulmasının makul olduğunu düşündürür. Hedefle ilişkiye göre "
  f"özellik elenmemiştir; böyle bir karar model seçimi sayılır ve dış CV tahminlerini yanlı kılar.")
figure("eda1", F / "eda_class_distribution.png", "Geliştirme kümesinde sınıf dağılımı.", width=7)
figure("eda_num", F / "eda_numeric_1.png", "Seçilmiş sayısal özelliklerin histogramları (üst) ve sınıflara göre kutu grafikleri (alt).", width=15)
figure("eda_cat", F / "eda_categorical.png", "Kategorik özelliklerin frekansları; kırmızı çubuk 'unknown', sağdaki yüzde ilgili düzeyde pozitif oranıdır.", width=15)
figure("eda2", F / "eda_correlation.png", "Sayısal özelliklerin Pearson korelasyon matrisi (geliştirme kümesi).", width=11)
P("EDA bulgularından hareketle nested CV başlamadan önce (EDA commit'i, sonuçlardan önce) şu hipotezler yazılmıştır:",
  )
HYP_LINES = [re.sub(r"\*\*|`", "", l[2:]).strip()
             for l in (ROOT / "scripts" / "eda_hypotheses.md").read_text().splitlines() if l.startswith("- **H")]
for h in HYP_LINES:
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    head, _, rest = h.partition(":")
    p.add_run(head + ":").bold = True
    p.add_run(rest)

# ---------------------------------------------------------------- 4. Yöntem
H("4. Yöntem")
H("4.1 Seed politikası ve nested CV protokolü", 2)
P(f"Temel seed öğrenci numarasının son beş hanesi ile 2026'nın toplamıdır: 29058 + 2026 = {SEEDS['python']}. Alt "
  f"seed'ler sabit ofsetlerle deterministik olarak türetilir ({label('t','seeds')}); aynı temel seed her zaman aynı "
  f"alt seed'leri üretir. CPU'da PyTorch deterministik algoritmalarla ve tek iş parçacığıyla çalıştırılmış; nested "
  f"CV iki kez koşulup eğitim süreleri dışındaki tüm çıktıların birebir aynı olduğu doğrulanmıştır.")
table("seeds", "Seed tablosu (configs/training.json).",
      pd.DataFrame({"Amaç": ["Python / NumPy / PyTorch", "Geliştirme–test bölmesi", "Dış CV", "İç CV",
                             "Random Search örneklemesi", "Erken durdurma izleme ayrımı", "Bootstrap",
                             "Nihai ağırlık başlangıçları (ilk = birincil)"],
                    "Seed": [SEEDS["python"], SEEDS["split"], SEEDS["outer_cv"], SEEDS["inner_cv"],
                             SEEDS["random_search"], SEEDS["monitor"], SEEDS["bootstrap"],
                             ", ".join(map(str, SEEDS["final_init"]))]}), widths=[8, 5])
P(f"Protokol {ek(label('s','flow'), 'de')} gösterilmiştir. Geliştirme kümesinde StratifiedKFold(n_splits=3, shuffle=True) "
  f"ile üç dış kat kurulur. Her dış eğitim kümesinde aynı seed'le üç iç kat kurulur ve altı manuel ile altı otomatik "
  f"aday aynı iç katlarda, iki ayrı arama olarak değerlendirilir (3 × 3 × 12 = 108 iç eğitim). Her iç eğitimde iç "
  f"eğitim verisi %85 fit ve %15 stratified izleme alt kümelerine ayrılır. Ön işleme parametreleri (medyan, kategori "
  f"sözlüğü, kırpma eşikleri, scaler istatistikleri) yalnız fit alt kümesinde öğrenilir; izleme, iç doğrulama, dış "
  f"değerlendirme ve test kümelerine yalnız transform uygulanır. İzleme kümesinin BCE kaybı erken durdurmayı ve LR "
  f"zamanlayıcısını yönetir; iç doğrulama katında yalnız AP hesaplanır. Her aramada iç CV ortalama AP'si en yüksek "
  f"aday seçilir, dış eğitim kümesinde yeniden eğitilir ve dış değerlendirme kümesinde bir kez ölçülür. Dummy ve "
  f"Logistic Regression aynı dış katlarda yalnız dış eğitimde eğitilir. Eğitimi kontrol eden metrik BCE kaybı, "
  f"hiperparametre seçen birincil metrik AP'dir.")
figure("flow", F / "nested_cv_flow.png", "Veri bölünmesi, iki aramanın aynı katlarla nested CV ile değerlendirilmesi ve kilitli test sırası.", width=15.5)
P("Eşitlik kuralı: Plan aşamasında eşit iç CV AP'de 'daha kısa süre' öngörülmüştü. İlk tam koşuda M1 ile M6'nın bir "
  "dış katta birebir aynı modeli ürettiği (Bölüm 5) ve eğitim süresinin duvar saati ölçümü olduğu için seçilen "
  "etiketin koşudan koşuya değiştiği görüldü. Kural, dış sonuçlara bakılmaksızın, deterministik biçimde 'daha az "
  "parametre, sonra aday sırası' olarak değiştirildi. İki aday aynı ağırlıkları ürettiğinden hiçbir metrik değişmez; "
  "değişiklik yalnız tekrarlanabilirlik içindir ve commit geçmişinde kayıtlıdır.")
H("4.2 Kat içi ön işleme", 2)
P("Ön işleme scikit-learn Pipeline/ColumnTransformer ile yapılır ve her eğitimde yeniden kurulur. Sayısal "
  "özellikler: medyanla tamamlama → (isteğe bağlı) yüzdelik kırpma → ölçekleme. StandardScaler z-skoru "
  "(standardizasyon) üretir; MinMaxScaler değerleri [0, 1] aralığına normalleştirir; RobustScaler medyan ve IQR "
  "kullanır ve uç değerlere daha dayanıklıdır. Normalizasyon ve standardizasyon farklı işlemlerdir. Kategorik "
  "özellikler: en sık sınıfla tamamlama (yalnız gerçek NaN için; pratikte devreye girmez) → "
  "OneHotEncoder(handle_unknown='ignore'); eğitimde görülmemiş bir kategori sıfır vektörle kodlanır. Logistic "
  "Regression'ın sabit ön işleme kuralı StandardScaler + one-hot, kırpma yok, C = 1, max_iter = 2000'dir.")
H("4.3 MLP mimarisi ve eğitim kontrolü", 2)
P(f"MLP PyTorch ile yazılmıştır: her gizli katman Linear + aktivasyon (+ isteğe bağlı dropout), çıkış Linear(·, 1) "
  f"tek logit. Öğrenilebilir parametre sayısı Σ(girdi × çıktı + çıktı) ile hesaplanır. One-hot sonrası girdi boyutu "
  f"tüm geliştirme kümesinde {ek(f(int(in_dim)), 'dir')}; M1 (32,) mimarisi bu girdide {f(int(in_dim*32+32+33))} parametre, nihai "
  f"model {FC} {hid(cfg['hidden'])} ise {in_dim}·{cfg['hidden'][0]} + {cfg['hidden'][0]} + {cfg['hidden'][0]} + 1 = "
  f"{f(n_param_final)} parametre içerir ({label('s','arch')}). Eğitim kuralları: en fazla 150 epoch; erken durdurma "
  f"patience = 15, en iyi izleme kaybındaki ağırlıklar geri yüklenir; ReduceLROnPlateau(mode='min', factor = 0,5, "
  f"patience = 5, min_lr = 1e-5) her epoch sonunda izleme BCE'siyle güncellenir (M6'da kapalı). Her eğitimin epoch "
  f"bazında eğitim kaybı, izleme kaybı ve LR değeri, en iyi ve durma epoch'u, süresi ve uyarıları CSV olarak "
  f"saklanmıştır (results/histories/).")
figure("arch", F / "mlp_architecture.png", f"Nihai MLP ({FC}) mimarisi; logit eğitimde BCEWithLogitsLoss'a, tahminde sigmoid ve 0,50 eşiğine gider.", width=15.5)

# ---------------------------------------------------------------- 5. Deneyler
H("5. Deneyler: manuel ve otomatik arama")
P(f"M1–M6 ödevde zorunlu tutulan tek faktörlü karşılaştırmalardır (ortak ayarlar: batch 64, dropout 0, ReLU, "
  f"WD = 1e-4, erken durdurma açık). R1–R6, Random Search ile (scikit-learn ParameterSampler; LR log-uniform, "
  f"Adam/AdamW için 1e-4–1e-2, SGD için 1e-3–1e-1; her optimizer için tam iki aday) üretilmiştir. Bütün adaylar "
  f"nested CV'den önce configs/ altında commit'lenmiştir. {label('t','cands')} adayları, bütün iç CV eğitimleri "
  f"üzerinden (3 dış × 3 iç = 9 eğitim) ortalama AP ± SD, süre ve en iyi epoch ile verir; dış kat bazındaki ayrıntı "
  f"Ek A'dadır.")
rows = []
for k in [*(f"M{i}" for i in range(1, 7)), *(f"R{i}" for i in range(1, 7))]:
    c, s = cands.loc[k], inner_all.loc[k]
    rows.append({"Aday": k, "Opt.": OPT[c.optimizer], "LR": f"{c.lr:.2g}".replace(".", ","), "Gizli": hid(c.hidden),
                 "Akt.": c.activation, "WD": ("0" if c.weight_decay == 0 else f"{c.weight_decay:.0e}"), "Batch": int(c.batch_size),
                 "Scaler": SCL[c.scaler], "Drop.": f(c.dropout, 1), "Kırp.": "evet" if c.clip else "hayır",
                 "Sched.": "açık" if c.scheduler else "kapalı", "Param.": f(int(round(PARAM_MEAN[k]))),
                 "İç AP ± SD": pm(s.ap_mean, s.ap_sd), "Süre (sn)": f(s.time_mean, 2),
                 "En iyi ep.": f(s.best_epoch_mean, 1)})
table("cands", "Adaylar ve bütün iç CV eğitimleri üzerinden sonuçlar (candidate_configs.csv, inner_cv_summary_overall.csv; "
               "n = 9 eğitim, parametre sayısı katlara göre ortalama).", pd.DataFrame(rows), size=6.5,
      widths=[0.95, 1.3, 1.0, 1.45, 0.85, 0.95, 0.95, 1.3, 0.85, 0.95, 1.05, 1.05, 2.0, 0.9, 1.0])
P(f"Hipotezlerin iç CV'deki karşılığı şöyledir. H1: MinMax (M4) ortalama AP'si {f(m4.ap_mean)}, Standard (M1) "
  f"{f(m1.ap_mean)}; yön hipotezle uyumludur ancak fark SD'nin ({f(m1.ap_sd)}) çok altındadır. H2: SGD (M3) aynı "
  f"LR ile ortalama {f(m3.best_epoch_mean,1)}. epoch'ta en iyi noktaya ulaşırken AdamW (M1) {f(m1.best_epoch_mean,1)}. "
  f"epoch'ta ulaşmış, eğitim süresi {f(m3.time_mean/m1.time_mean,1)} kat uzamıştır; yavaş yakınsama doğrulanmış, "
  f"fakat AP farkı ({f(m3.ap_mean)} vs {f(m1.ap_mean)}) ihmal edilebilir düzeydedir. SGD'li adayların nested CV'de {N_WARN_NESTED}, nihai "
  f"seçimde {len(warn) - N_WARN_NESTED} iç eğitiminde erken durdurma 150 epoch içinde tetiklenmemiş ve bu eğitimler "
  f"'yakınsama tamamlanmamış olabilir' uyarısıyla kaydedilmiştir (Ek B). H3: (64, 32) mimarisi (M5) parametre sayısını yaklaşık "
  f"{f(m5.n_params/m1.n_params,1)} katına çıkarmış, AP'yi artırmamıştır ({f(m5.ap_mean)}). H4: "
  + (f"M6'nın sonuçları M1 ile birebir aynıdır. Erken durdurma ortalama {f(m1.stop_epoch_mean,1)}. epoch'ta "
     f"tetiklenmiş, ilk LR düşüşü ise en iyi epoch'tan en az altı epoch sonra gelebildiği için nested CV'deki dokuz "
     f"eğitimin hiçbirinde zamanlayıcı geri yüklenen en iyi ağırlıkları değiştirmemiştir. M6'da erken durdurma da "
     f"aynı epoch'ta ({f(m6.stop_epoch_mean,1)}) tetiklenmiştir; dolayısıyla H4'ün 'izleme kaybı daha gürültülü olur "
     f"ve erken durdurma daha erken tetiklenir' öngörüsü yanlışlanmış, AP farkı sıfır çıkmıştır. Tek istisna nihai "
     f"seçim iç CV'sidir: bir katta LR düşüşü en iyi epoch'tan önce gerçekleşmiş ve M1 ile M6 küçük bir farkla "
     f"ayrışmıştır ({f(fsum.loc['M1','ap_mean'])} ve {f(fsum.loc['M6','ap_mean'])} ortalama AP)."
     if same_m1_m6 else f"M6 ortalama AP'si {ek(f(m6.ap_mean), 'dir')}.")
  + f" Optimizer bazında ortalama eğitim süreleri {ek(label('t','opt'), 'de')} verilmiştir; bütçe eşitliği aday sayısına "
  f"ilişkindir, SGD'nin süresi Adam/AdamW'nin yaklaşık {f(optsum.loc['sgd','time_mean']/optsum.loc['adamw','time_mean'],1)} katıdır.")
table("opt", "Optimizer'lara göre iç CV eğitim süresi ve yakınsama (optimizer_time_summary.csv).",
      pd.DataFrame({"Optimizer": [OPT[o] for o in optsum.index], "Eğitim sayısı": optsum.n.astype(int),
                    "Ort. AP": optsum.ap_mean.map(f), "Ort. süre (sn)": optsum.time_mean.map(lambda v: f(v, 3)),
                    "Ort. en iyi epoch": optsum.best_epoch_mean.map(lambda v: f(v, 1)),
                    "Ort. durma epoch": optsum.stop_epoch_mean.map(lambda v: f(v, 1)),
                    "Uyarı": optsum.n_warnings.astype(int)}), widths=[2.5, 2.5, 2, 2.5, 2.7, 2.7, 1.5])
figure("hist", F / "cv_history_examples.png", "Örnek eğitim eğrileri: fit ve izleme BCE kaybı (üst; kesikli çizgi en iyi epoch) ve epoch bazında öğrenme oranı (alt, log ölçek).", width=16)

# ---------------------------------------------------------------- 6. Nested CV bulguları
H("6. Nested CV bulguları")
P(f"{label('t','outer')} her dış kattaki ham sonuçları, {label('t','osum')} ortalama ± örnek standart sapma (n = 3) "
  f"özetini verir. Manuel arama dış katlarda sırasıyla {', '.join(sel_man)}; otomatik arama {', '.join(sel_rnd)} "
  f"adaylarını seçmiştir. Seçimin katlar arasında değişmesi, adaylar arasındaki iç CV farklarının katlar arası "
  f"değişkenlikten küçük olduğunu gösterir.")
oo = oc.copy()
oo["method"] = oo.method.map({"manual": "Manuel", "random": "Otomatik", "dummy": "Dummy", "logreg": "LogReg"})
table("outer", "Dış kat sonuçları; eşik 0,50 (outer_cv_results.csv).",
      pd.DataFrame({"Kat": oo.outer_fold, "Yöntem": oo.method, "Seçilen": oo.selected_candidate.replace({"dummy": "–", "logreg": "–"}),
                    "AP": oo.ap.map(f), "ROC-AUC": oo.roc_auc.map(f), "F1": oo.f1.map(f),
                    "Duyarlılık": oo.sensitivity.map(f), "Özgüllük": oo.specificity.map(f),
                    "Dengeli doğr.": oo.balanced_accuracy.map(f), "Doğruluk": oo.accuracy.map(f),
                    "Süre (sn)": oo.train_time_s.map(lambda v: f(v, 2))}), size=7.5)
mets = [("ap", "AP"), ("roc_auc", "ROC-AUC"), ("f1", "F1"), ("sensitivity", "Duyarlılık"),
        ("specificity", "Özgüllük"), ("balanced_accuracy", "Dengeli doğr."), ("accuracy", "Doğruluk"), ("precision", "Kesinlik")]
table("osum", "Dış CV özeti: ortalama ± SD (n = 3 kat; outer_cv_summary.csv). Katlar bağımsız tekrar değildir; SD güven aralığı olarak yorumlanmamalıdır.",
      pd.DataFrame({"Yöntem": ["Manuel arama", "Otomatik arama", "Logistic Regression", "Dummy (prior)"],
                    **{lab: [pm(osum.loc[m, f'{k}_mean'], osum.loc[m, f'{k}_sd']) for m in ("manual", "random", "logreg", "dummy")]
                       for k, lab in mets[:6]}}), size=7.5)
P(f"Manuel ve otomatik arama dış CV'de neredeyse aynı AP'yi vermiştir ({f(osum.loc['manual','ap_mean'])} ve "
  f"{f(osum.loc['random','ap_mean'])}); fark, kat SD'lerinin (≈ {f(osum.loc['manual','ap_sd'],2)}) onda birinden "
  f"küçüktür. Logistic Regression ({f(osum.loc['logreg','ap_mean'])}) iki aramayla aynı düzeydedir ve eşik 0,50'de "
  f"daha yüksek duyarlılık ve F1 vermiştir. Dummy AP'si prevalansa eşittir ve ROC-AUC = 0,5'tir; MLP'ler bu tabanın "
  f"yaklaşık {f(osum.loc['random','ap_mean']/osum.loc['dummy','ap_mean'],1)} katı AP elde etmiştir. H5 desteklenmiştir. "
  f"Eşik 0,50 sabit tutulduğundan (eşik araması kapsam dışı bırakılmıştır) bütün modellerde özgüllük yüksek "
  f"(≈ 0,98), duyarlılık düşüktür (≈ 0,20–0,26); dengesiz veride olasılıkların çoğu 0,5'in altında kalır. "
  f"{label('s','cmp')} iç CV aday performanslarını ve dış CV sonuçlarını birlikte gösterir.")
figure("cmp", F / "cv_search_comparison.png", "Sol: adayların iç CV AP'si (çubuk: dış katlar ortalaması, nokta: dış kat başına ortalama; lacivert manuel, sarı otomatik). Sağ: dış değerlendirme AP'si, ortalama ± SD.", width=16)
P(f"Nihai seçim için iç CV tüm geliştirme kümesinde (3 iç kat × 12 aday = 36 eğitim) yeniden çalıştırılmıştır "
  f"({label('t','final')}). Manuel aramanın kazananı {fsel['manual_winner']} "
  f"({pm(fsum.loc[fsel['manual_winner'],'ap_mean'], fsum.loc[fsel['manual_winner'],'ap_sd'])}), otomatik aramanın "
  f"kazananı {fsel['random_winner']} ({pm(fsum.loc[fsel['random_winner'],'ap_mean'], fsum.loc[fsel['random_winner'],'ap_sd'])}) "
  f"olmuş; önceden tanımlanan kurala göre daha yüksek ortalama AP veren {FC} ({'otomatik' if fsel['final_method']=='random' else 'manuel'} "
  f"arama) nihai konfigürasyon seçilmiştir. Bu seçim dış CV sonuçlarına bakılarak yapılmamıştır.")
fs_ = fsum.reset_index()
table("final", "Tüm geliştirme kümesinde nihai seçim iç CV'si (final_selection_summary.csv; n = 3 iç kat).",
      pd.DataFrame({"Arama": fs_.search.map({"manual": "Manuel", "random": "Otomatik"}), "Aday": fs_.candidate,
                    "İç AP ± SD": [pm(a, b) for a, b in zip(fs_.ap_mean, fs_.ap_sd)],
                    "Ort. süre (sn)": fs_.time_mean.map(lambda v: f(v, 2)),
                    "Ort. en iyi epoch": fs_.best_epoch_mean.map(lambda v: f(v, 1)),
                    "Seçim": ["arama kazananı + nihai" if c == FC else ("arama kazananı" if c in (fsel["manual_winner"], fsel["random_winner"]) else "")
                              for c in fs_.candidate]}), widths=[2.2, 1.5, 3.2, 2.5, 2.7, 3.8], size=8)

# ---------------------------------------------------------------- 7. Bağımsız test
H("7. Bağımsız test")
P(f"Nihai konfigürasyon ({FC}: {OPT[cfg['optimizer']]}, LR = {f(cfg['lr'],4)}, WD = {cfg['weight_decay']:.0e}, gizli "
  f"katman {hid(cfg['hidden'])}, {cfg['activation']}, dropout = {f(cfg['dropout'],1)}, batch = {cfg['batch_size']}, "
  f"{SCL[cfg['scaler']]}Scaler, kırpma {'açık' if cfg['clip'] else 'kapalı'}, zamanlayıcı açık) tüm geliştirme "
  f"kümesinde, %15 izleme alt kümesi ayrılarak, önceden belirlenmiş üç ağırlık başlangıç seed'iyle "
  f"({', '.join(map(str, fhp['init_seeds']))}; birincil {PRIMARY}) eğitilmiştir. Modellerin ve ön işlemenin durumları, "
  f"öğrenilmiş dönüşüm istatistikleri ve eşik final_hyperparameters.json ve results/final_models/ altında saklanmış; "
  f"üç modelin ve Logistic Regression'ın test olasılıkları ve sınıf tahminleri etiket sütunu içermeyen "
  f"test_predictions_locked.csv dosyasına yazılıp GitHub'a ayrı bir commit ile ({tm.loc[MLPK,'lock_commit'][:7]}, "
  f"'lock: etiketsiz test tahminleri') gönderilmiştir. Değerlendirme kodu dosya bu commit'te değilse veya sonradan "
  f"değiştirilmişse çalışmayı reddeder. Veri seti kamusal olduğu için bu kayıt kör test garantisi vermez; deneyin "
  f"zaman sırasını belgeler. Nihai modelin eğitim eğrileri {ek(label('s','fcurve'), 'de')} verilmiştir.")
figure("fcurve", F / "final_training_curves.png", "Nihai modelin üç başlangıç seed'iyle eğitim ve izleme kayıpları ile öğrenme oranı.", width=13)
P(f"{label('t','test')} test metriklerini, {label('t','ci')} 1.000 tekrarlı yüzdelik bootstrap %95 güven aralıklarını "
  f"verir (her yeniden örneklemde iki sınıfın bulunması kontrol edilmiştir). Birincil MLP testte AP = "
  f"{f(tm.loc[MLPK,'ap'])} [{f(ap_ci.ci_low)}, {f(ap_ci.ci_high)}], ROC-AUC = {f(tm.loc[MLPK,'roc_auc'])} "
  f"[{f(auc_ci.ci_low)}, {f(auc_ci.ci_high)}], F1 = {f(tm.loc[MLPK,'f1'])} [{f(f1_ci.ci_low)}, {f(f1_ci.ci_high)}] "
  f"elde etmiştir. Logistic Regression'ın AP'si {f(tm.loc['logreg','ap'])} [{f(lr_ap_ci.ci_low)}, "
  f"{f(lr_ap_ci.ci_high)}] olup aralıklar büyük ölçüde örtüşür; test kümesinde iki model arasında anlamlı bir fark "
  f"gösterilememiştir.")
tt = tm.reset_index()
table("test", f"Bağımsız test metrikleri; eşik 0,50, n = {n_test} (test_metrics.csv).",
      pd.DataFrame({"Model": [f"MLP {FC} (seed {PRIMARY})", "Logistic Regression"],
                    **{lab: tt[k].map(f) for k, lab in mets},
                    "TN/FP/FN/TP": [f"{a}/{b}/{c}/{d}" for a, b, c, d in zip(tt.tn, tt.fp, tt.fn, tt.tp)]}), size=7.5)
cc = ci.copy()
table("ci", "Test metrikleri için 1.000 tekrarlı bootstrap %95 yüzdelik güven aralıkları (test_bootstrap_ci.csv).",
      pd.DataFrame({"Model": cc.model.map({MLPK: f"MLP {FC}", "logreg": "LogReg"}),
                    "Metrik": cc.metric.map({"roc_auc": "ROC-AUC", "ap": "AP", "f1": "F1"}),
                    "Tahmin": cc.estimate.map(f), "%2,5": cc.ci_low.map(f), "%97,5": cc.ci_high.map(f),
                    "Geçerli": cc.n_valid.astype(int), "Atlanan (tek sınıf)": cc.n_skipped.astype(int)}),
      widths=[2.6, 2, 2, 2, 2, 2, 3])
figure("cm", F / "test_confusion_matrices.png", "Bağımsız test karışıklık matrisleri (eşik 0,50; parantezde satır yüzdesi).", width=12.5)
figure("roc", F / "test_roc_pr.png", "Bağımsız testte ROC ve Precision–Recall eğrileri; Dummy olasılığı geliştirme kümesi prevalansıdır.", width=15.5)
P(f"Seed kararlılığı {ek(label('t','stab'), 'de')} verilmiştir. Üç seed'in test AP'si {pm(stab_s.loc['mean','ap'], stab_s.loc['sd','ap'])}, "
  f"ROC-AUC'si {ek(pm(stab_s.loc['mean','roc_auc'], stab_s.loc['sd','roc_auc']), 'dir')}; başlangıç seed'inin etkisi "
  f"katlar arası değişkenliğe göre çok küçüktür. Ana sonuç önceden ilan edilen birincil seed'dir; en iyi test seed'i "
  f"seçilmemiştir.")
sv = stab.copy()
table("stab", "Üç başlangıç seed'inin test sonuçları ve betimsel ortalama ± SD (seed_stability_results.csv).",
      pd.DataFrame({"Seed": [str(s) + (" (birincil)" if str(s) == str(PRIMARY) else "") for s in sv.seed],
                    **{lab: sv[k].map(f) for k, lab in mets[:6]}}), size=8)

# ---------------------------------------------------------------- 8. Tartışma
H("8. Tartışma")
P(f"Hiperparametre etkileri. Sabit seed ve aynı katlarla yapılan tek faktörlü karşılaştırmalarda AP farkları "
  f"0,01'in altında kalmış, buna karşılık aynı adayın dış katlar arasındaki iç CV AP'si 0,40–0,45 aralığında "
  f"değişmiştir (Ek A). Bu küçük veri setinde (iç fit alt kümesi ≈ 1.240 satır, ≈ 135 pozitif) seçim gürültüsü "
  f"hiperparametre etkisinden büyüktür; seçilen adayın katlara göre değişmesi bunun doğrudan sonucudur. En büyük ve "
  f"tutarlı etki optimizer'ın yakınsama hızında görülmüştür: aynı LR'de SGD + Momentum yaklaşık on kat daha fazla "
  f"epoch gerektirmiş, bazı eğitimlerde 150 epoch sınırına ulaşmıştır. Otomatik aramada daha yüksek LR çekilen "
  f"SGD adayı R2'de (LR ≈ {f(cands.loc['R2','lr'],3)}) en iyi epoch ≈ {ek(f(inner_all.loc['R2','best_epoch_mean'],0), 'e')} inmiş; "
  f"aynı genişletilmiş aralıktan düşük LR çekilen R1 (LR ≈ {f(cands.loc['R1','lr'],4)}) ise hâlâ ≈ "
  f"{f(inner_all.loc['R1','best_epoch_mean'],0)} epoch gerektirmiştir. Belirleyici olan aralığın kendisi değil, "
  f"çekilen LR'nin büyüklüğüdür. Adam ile AdamW aynı WD ile pratikte aynı sonucu vermiştir; L2 cezasının ayrık uygulanması bu "
  f"ölçekte fark yaratmamıştır. Ölçekleyiciler arasında belirgin fark yoktur.")
P(f"Aşırı öğrenme ve yakınsama. Adam/AdamW eğitimlerinde izleme kaybı genellikle ilk 5–20 epoch'ta minimuma "
  f"ulaşırken eğitim kaybı düşmeye devam etmiştir ({label('s','hist')}, {label('s','fcurve')}); erken durdurma ve en "
  f"iyi ağırlıkların geri yüklenmesi aşırı öğrenmeyi sınırlamıştır. Daha büyük ağlardan M5 (64, 32) daha erken durmuş "
  f"(ortalama en iyi epoch {f(m5.best_epoch_mean,1)}), R2 (≈ {f(int(round(PARAM_MEAN['R2'])))} parametre) ise M1'e yakın "
  f"epoch'ta durmuştur; ikisi de AP kazancı sağlamamıştır; gereksiz karmaşıklık bu veri için gerekçelendirilemez. "
  f"ReduceLROnPlateau, patience 5 ile erken durdurma patience 15 birleştiğinde LR'yi çoğunlukla en iyi epoch'tan "
  f"sonra düşürmüş, bu yüzden nested CV'de M6 karşılaştırması etkisiz kalmıştır; zamanlayıcının etkisini ölçmek için daha uzun "
  f"bir erken durdurma sabrı veya daha yüksek başlangıç LR'si gerekir.")
P(f"Genelleme. Seçilen yöntemin dış CV AP'si ({pm(osum.loc[fsel['final_method'],'ap_mean'], osum.loc[fsel['final_method'],'ap_sd'])}), "
  f"nihai seçim iç CV'si ({f(fsum.loc[FC,'ap_mean'])}) ve bağımsız test AP'si ({f(tm.loc[MLPK,'ap'])}) birbiriyle "
  f"tutarlıdır; test değeri dış CV aralığı içindedir ve test bootstrap aralığı genişliği (≈ {f(ap_ci.ci_high-ap_ci.ci_low,2)}) "
  f"{n_test} satırlık, yalnız {int(tm.loc[MLPK,'tp']+tm.loc[MLPK,'fn'])} pozitif içeren test kümesinin belirsizliğini "
  f"yansıtır. İç CV'de en iyi adayın skoru, çok sayıda aday arasından en iyisinin seçilmesi nedeniyle hafif iyimserdir; "
  f"dış CV bu yanlılıktan arındırılmış tahmindir.")
fn_, fp_ = int(errc.loc["FN", "n"]), int(errc.loc["FP", "n"])
P(f"Hata analizi. Eşik 0,50'de birincil model {fn_} yanlış negatif ve {fp_} yanlış pozitif üretmiştir "
  f"(test_error_*.csv). Yanlış negatiflerin ortalama tahmin olasılığı {ek(f(errn.loc['FN','proba'],2), 'dir')}; bu müşteriler "
  f"ağırlıkla daha önce temas kurulmamış (pdays_never ortalaması {f(errn.loc['FN','pdays_never'],2)}, poutcome = "
  f"nonexistent oranı {pct(errcat.loc['FN','poutcome=nonexistent'],0)}); euribor3m ortalamaları "
  f"({f(errn.loc['FN','euribor3m'],2)}) doğru pozitiflerden ({f(errn.loc['TP','euribor3m'],2)}) belirgin biçimde yüksek, "
  f"doğru negatiflere ({f(errn.loc['TN','euribor3m'],2)}) daha yakındır. Yani bu müşteriler, modelin kullandığı başlıca "
  f"sinyaller (önceki başarılı temas, düşük faiz dönemi) açısından negatiflere benzemektedir. Yanlış pozitiflerin "
  f"euribor3m ortalaması ({f(errn.loc['FP','euribor3m'],2)}) doğru pozitiflere çok yakındır ve önemli bir kısmının önceki "
  f"kampanyası başarılıdır (poutcome = success {pct(errcat.loc['FP','poutcome=success'],0)}); model, pozitiflerle aynı "
  f"profile sahip ama abone olmayan müşterileri mevcut özelliklerle ayıramamaktadır. Düşük duyarlılık sabit 0,50 eşiğinin ve %11 prevalansın sonucudur; "
  f"eşik iç CV tahminleriyle ayarlansaydı duyarlılık artırılabilirdi, ancak bu çalışmada kapsam dışı bırakılmıştır.")
P("Sınırlamalar.", bold_prefix=None)
bullets(["Müşteri kimliği yoktur; aynı kişinin tekrar kayıtları ayrıştırılamaz ve rastgele bölme zaman veya kişi genellemesini kanıtlamaz. Makroekonomik değişkenler zamana bağlıdır; zamana göre bölme daha gerçekçi bir sınav olurdu.",
         "Dış CV yalnız üç kattan oluşur; n = 3 ile hesaplanan SD bir güven aralığı değildir ve katlar bağımsız tekrarlar değildir.",
         f"Test kümesi küçüktür ({n_test} satır, {int(tm.loc[MLPK,'tp']+tm.loc[MLPK,'fn'])} pozitif); güven aralıkları geniştir.",
         "Kilitli tahmin commit'i deneyin sırasını belgeler; veri kamusal olduğu için kör test garantisi vermez.",
         "Her konfigürasyon iç CV'de tek seed'le eğitilmiştir; seed belirsizliği yalnız nihai modelde ölçülmüştür. CPU/kütüphane farkları kayan nokta sonuçlarını çok küçük ölçüde değiştirebilir.",
         "Eşik 0,50'de sabittir; sınıf ağırlığı, kalibrasyon ve eşik duyarlılığı analizleri yapılmamıştır."])

# ---------------------------------------------------------------- 9. Sonuç ve kaynakça
H("9. Sonuç")
P(f"Sızıntısız kat içi ön işleme, aynı katları kullanan iki ayrı arama ve kilitli bağımsız test ile kurulan süreçte "
  f"MLP, Bank Marketing verisinde dış CV'de ≈ {f(osum.loc['random','ap_mean'],2)} AP (Dummy ≈ {f(osum.loc['dummy','ap_mean'],2)}) "
  f"ve bağımsız testte {f(tm.loc[MLPK,'ap'])} AP elde etmiştir. Manuel ve otomatik arama arasında, ayrıca en iyi MLP ile "
  f"Logistic Regression arasında, katlar arası değişkenliği aşan bir fark bulunmamıştır. Kanıta dayalı en sağlam "
  f"bulgular şunlardır: (i) aynı LR'de SGD + Momentum Adam/AdamW'ye göre belirgin biçimde yavaş yakınsar, yeterince yüksek "
  f"bir LR (R2'de ≈ {f(cands.loc['R2','lr'],3)}) bunu giderir; (ii) daha büyük mimariler bu veri boyutunda kazanç sağlamaz; (iii) bu düzende LR "
  f"zamanlayıcısı, LR'yi çoğunlukla en iyi epoch'tan sonra düşürdüğü için sonuçları neredeyse hiç değiştirmemiştir. Uygulamada, yorumlanabilirliği ve eşdeğer başarısı "
  f"nedeniyle doğrusal model güçlü bir aday olarak kalmaktadır; MLP'nin avantajı için daha büyük veri veya zamana "
  f"göre doğrulama gereklidir.")
P("Kod, notebook'lar, konfigürasyonlar ve tüm sonuç dosyaları GitHub deposundadır. Etkileşimli simülatör, bu "
  "çalışmadaki süreci (veri bölme, seed türetme, kat içi ön işleme, erken durdurma, nested CV seçimi, test ve "
  "bootstrap) gerçek sonuç dosyalarıyla adım adım gösterir; kaynak kodu depodaki docs/simulator klasöründedir ve "
  "README'deki komutla yerelde de açılabilir. Simülatördeki eşik denemesi yalnızca öğretim amaçlıdır; raporlanan "
  "tüm sonuçlarda eşik 0,50'de sabittir.")
link_line("GitHub deposu: ", REPO)
link_line("Etkileşimli simülatör: ", SIM)
link_line("Simülatörün kaynak kodu: ", SIM_SRC)
H("Kaynakça")
for ref in ["Moro, S., Rita, P. ve Cortez, P. (2014). Bank Marketing [Veri seti]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306",
            "Moro, S., Cortez, P. ve Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. Decision Support Systems, 62, 22–31.",
            "Pedregosa, F. ve ark. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825–2830.",
            "scikit-learn geliştiricileri. Common pitfalls and recommended practices. https://scikit-learn.org/stable/common_pitfalls.html",
            "scikit-learn geliştiricileri. Cross-validation: evaluating estimator performance; Model evaluation (average_precision_score). https://scikit-learn.org/stable/",
            "Paszke, A. ve ark. (2019). PyTorch: An imperative style, high-performance deep learning library. NeurIPS 32.",
            "PyTorch. ReduceLROnPlateau. https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.ReduceLROnPlateau.html",
            "Loshchilov, I. ve Hutter, F. (2019). Decoupled weight decay regularization. ICLR.",
            "Bergstra, J. ve Bengio, Y. (2012). Random search for hyper-parameter optimization. Journal of Machine Learning Research, 13, 281–305.",
            "Cawley, G. C. ve Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. Journal of Machine Learning Research, 11, 2079–2107."]:
    p = doc.add_paragraph(ref, style="List Number")
    p.runs[0].font.size = Pt(9.5)

# ---------------------------------------------------------------- Ekler
page_break()
H("Ek A. Dış kat bazında iç CV özetleri")
ii = inner_fold.copy()
table("appA", "Her dış katta adayların iç CV ortalama AP ± SD'si (n = 3 iç kat), süresi ve en iyi epoch'u; ✓ = o dış katta seçilen aday "
              "(inner_cv_summary_by_outer_fold.csv).",
      pd.DataFrame({"Dış kat": ii.outer_fold, "Arama": ii.search.map({"manual": "Manuel", "random": "Otomatik"}),
                    "Aday": ii.candidate, "İç AP ± SD": [pm(a, b) for a, b in zip(ii.ap_mean, ii.ap_sd)],
                    "Süre (sn)": ii.time_mean.map(lambda v: f(v, 2)), "En iyi epoch": ii.best_epoch_mean.map(lambda v: f(v, 1)),
                    "Seçim": ii.selected.map(lambda b: "✓" if b else "")}), size=7.5, widths=[1.5, 2, 1.5, 3, 2, 2, 1.3])
H("Ek B. Uyarı veren eğitimler, donanım ve yazılım")
P(f"Uyarı veren eğitim sayısı: {len(warn)} (nested CV iç eğitimleri: {N_WARN_NESTED}; tüm geliştirmede nihai "
  f"seçim iç CV'si: {len(warn) - N_WARN_NESTED}). Dış kat yeniden eğitimleri ve nihai modeller uyarı vermemiştir.")
table("warn", "Uyarı veren eğitimler (training_warnings.csv, final_selection_inner_results.csv). Başarısız (NaN kayıplı) eğitim yoktur.",
      pd.DataFrame({"Aşama": warn.stage, "Dış kat": warn.outer_fold, "Aday": warn.candidate, "İç kat": warn.inner_fold,
                    "Uyarı": warn.warnings}), size=7.5, widths=[2.0, 1.4, 1.2, 1.2, 10.8])
P(f"Donanım ve yazılım: {env['platform']}, {env['cpu_count']} CPU çekirdeği (GPU kullanılmadı; PyTorch {env['torch_threads']} "
  f"iş parçacığı), Python {env['python']}, PyTorch {env['torch']}, scikit-learn {env['sklearn']}, pandas {env['pandas']}, "
  f"NumPy {env['numpy']}. 108 iç CV eğitiminin toplam saf eğitim süresi {f(total_train,1)} sn'dir. Kod, notebook'lar, "
  f"aday konfigürasyonları, tüm CSV/JSON sonuçları ve şekiller {REPO} adresindedir; çalıştırma sırası README.md'de verilmiştir. "
  f"Etkileşimli simülatör: {SIM}.")

add_page_numbers()
OUT.parent.mkdir(exist_ok=True)
doc.save(OUT)
stale = _inserted != {k: _cached.get(k) for k in _inserted}
ORDER_FILE.write_text(json.dumps(_inserted))
print("yazıldı:", OUT, "| tablo:", len(_inserted["t"]), "şekil:", len(_inserted["s"]))
if stale:
    import subprocess, sys
    print("numara sırası güncellendi; ikinci geçiş çalıştırılıyor")
    subprocess.run([sys.executable, __file__], check=True)
