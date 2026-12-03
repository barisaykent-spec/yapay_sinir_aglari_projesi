"""Sayıyla biten ifadelere Türkçe ünlü/ünsüz uyumuna uygun ek getirir.

Sayının okunuşundaki son kelime belirleyicidir: "Tablo 6" → altı → "Tablo 6'da";
ondalıklarda virgülden sonraki kısım okunur: "0,413" → üç → "0,413'tür".
"""
import re

# kelime → (son ünlü, son ses türü: "v" ünlü, "z" yumuşak ünsüz, "s" sert ünsüz)
_UNITS = {1: ("e", "z"), 2: ("i", "v"), 3: ("ü", "s"), 4: ("ö", "s"), 5: ("e", "s"),
          6: ("ı", "v"), 7: ("i", "v"), 8: ("i", "z"), 9: ("u", "z")}
_TENS = {10: ("o", "z"), 20: ("i", "v"), 30: ("u", "z"), 40: ("ı", "s"), 50: ("i", "v"),
         60: ("ı", "s"), 70: ("i", "s"), 80: ("e", "z"), 90: ("a", "z")}
_YUZ, _BIN, _MILYON, _SIFIR = ("ü", "z"), ("i", "z"), ("o", "z"), ("ı", "z")
_FRONT = set("eiöü")
_FOUR = {"e": "i", "i": "i", "ö": "ü", "ü": "ü", "a": "ı", "ı": "ı", "o": "u", "u": "u"}


def _last_word(n: int):
    if n == 0:
        return _SIFIR
    if n % 10:
        return _UNITS[n % 10]
    if n % 100:
        return _TENS[n % 100]
    if n % 1000:
        return _YUZ
    if n % 1_000_000:
        return _BIN
    return _MILYON


def _sound(text: str):
    m = re.findall(r"\d[\d.]*(?:,\d+)?", text)
    if not m:
        raise ValueError(f"sayı bulunamadı: {text!r}")
    num = m[-1]
    part = num.split(",")[1] if "," in num else num.replace(".", "")
    return _last_word(int(part))


def ek(text: str, case: str) -> str:
    """case: 'de' (bulunma), 'e' (yönelme), 'dir' (ek-fiil), 'in' (ilgi), 'inde' (iyelik+bulunma)."""
    v, s = _sound(str(text))
    a2 = "e" if v in _FRONT else "a"
    a4 = _FOUR[v]
    if case == "de":
        suf = ("t" if s == "s" else "d") + a2
    elif case == "e":
        suf = ("y" if s == "v" else "") + a2
    elif case == "dir":
        suf = ("t" if s == "s" else "d") + a4 + "r"
    elif case == "in":
        suf = ("n" if s == "v" else "") + a4 + "n"
    elif case == "inde":
        suf = ("s" + a4 if s == "v" else a4) + "nd" + a2
    else:
        raise ValueError(case)
    return f"{text}'{suf}"
