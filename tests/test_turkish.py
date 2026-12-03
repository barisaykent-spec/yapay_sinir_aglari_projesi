import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "report"))
from turkish import ek  # noqa: E402


@pytest.mark.parametrize("text,case,out", [
    ("Tablo 6", "de", "Tablo 6'da"), ("Tablo 3", "de", "Tablo 3'te"), ("Şekil 1", "de", "Şekil 1'de"),
    ("Tablo 10", "de", "Tablo 10'da"), ("Tablo 4", "de", "Tablo 4'te"), ("Tablo 9", "de", "Tablo 9'da"),
    ("Şekil 1", "in", "Şekil 1'in"), ("Şekil 2", "in", "Şekil 2'nin"), ("Şekil 6", "in", "Şekil 6'nın"),
    ("%11,0", "dir", "%11,0'dır"), ("0,413", "dir", "0,413'tür"), ("0,05", "dir", "0,05'tir"),
    ("62", "dir", "62'dir"), ("40", "dir", "40'tır"), ("100", "dir", "100'dür"), ("1.000", "dir", "1.000'dir"),
    ("16", "e", "16'ya"), ("12", "e", "12'ye"), ("35", "e", "35'e"), ("30", "e", "30'a"),
    ("%96,3", "inde", "%96,3'ünde"), ("%96,2", "inde", "%96,2'sinde"), ("%80,0", "inde", "%80,0'ında"),
    ("0,776 ± 0,004", "dir", "0,776 ± 0,004'tür"),
])
def test_ek(text, case, out):
    assert ek(text, case) == out
