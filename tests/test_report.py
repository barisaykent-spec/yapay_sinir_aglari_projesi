"""Rapor (report/rapor.docx) ↔ kayıtlı kaynaklar tutarlılığı. Rapor yoksa atlanır."""
import json
import re
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCX = ROOT / "report" / "rapor.docx"
pytestmark = pytest.mark.skipif(not DOCX.exists(), reason="rapor üretilmemiş")


@pytest.fixture(scope="module")
def text():
    from docx import Document
    d = Document(DOCX)
    parts = [p.text for p in d.paragraphs]
    for t in d.tables:
        for row in t.rows:
            parts.append(" | ".join(c.text for c in row.cells))
    return "\n".join(parts)


def _plain(md_line):
    return re.sub(r"\*\*|`", "", md_line).strip()


def test_hypotheses_quoted_verbatim(text):
    md = (ROOT / "scripts" / "eda_hypotheses.md").read_text().splitlines()
    hyps = [_plain(l[2:]) for l in md if l.startswith("- **H")]
    assert len(hyps) == 5
    for h in hyps:
        assert h in text, h[:60]


def test_known_wrong_claims_absent(text):
    for bad in ["on katından daha küçüktür", "R2 ≈ 16 bin parametre) daha erken durmuş",
                "hiç etkilememiştir", "LR aralığı (R2", "LR aralığı bunu giderir"]:
        assert bad not in text, bad


def test_all_warned_trainings_reported(text):
    w = pd.read_csv(ROOT / "results" / "training_warnings.csv")
    f = pd.read_csv(ROOT / "results" / "final_selection_inner_results.csv")
    n = len(w) + int(f.warnings.fillna("").ne("").sum())
    assert f"Uyarı veren eğitim sayısı: {n}" in text


def test_param_column_is_mean(text):
    r = pd.concat([pd.read_csv(ROOT / "results" / f"{k}_search_results.csv") for k in ("manual", "random")])
    m1 = int(round(r[r.candidate == "M1"].n_params.mean()))
    row = next(l for l in text.splitlines() if l.startswith("M1 | "))
    assert f"{m1:,}".replace(",", ".") in row


def test_notebook03_rerun_mismatch_does_not_stop_part_b():
    nb = json.loads((ROOT / "notebooks" / "03_final_test.ipynb").read_text())
    src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "assert saved[" not in src
