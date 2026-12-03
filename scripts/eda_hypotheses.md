## 10. EDA bulguları ve test edilebilir deney hipotezleri

Aşağıdaki sayılar yukarıdaki tablolardan (yalnız geliştirme kümesi, n = 3.280) alınmıştır.

| Bulgu | Kanıt (tablo) | Sonuç |
|---|---|---|
| Sınıf dengesizliği | Pozitif oranı ≈ %11 (`eda_class_distribution.csv`) | Accuracy yanıltıcıdır (hep "no" ≈ %89). Birincil metrik AP; prevalans ≈ 0.11 AP'nin şans düzeyidir. Sensitivity/specificity ayrıca raporlanır. |
| Çarpık sayısal özellikler | `campaign`: medyan 2, maks 29, IQR dışı ≈ %5.9; `previous` %85 sıfır (`eda_outliers.csv`) | Uç değerler MinMax ölçeklemede aralığı sıkıştırır; kırpma bir seçenek olarak yalnız fit alt kümesinde öğrenilir. |
| `pdays = 999` | Satırların ≈ %96'sı (`eda_special_codes.csv`) | Silinmez; `pdays_never` göstergesi + gerçek gün değerleri (NaN → kat içi medyan). |
| `unknown` | `default` sütununda ≈ %19; diğerlerinde < %4 | Ayrı kategori olarak tutulur (plan aşamasında, hedefe bakmadan sabitlenmiş kural; hedefe göre seçilmemiştir). |
| Çoklu doğrusal bağlantı | `emp.var.rate`–`euribor3m` r ≈ 0.97, `euribor3m`–`nr.employed` r ≈ 0.94 (`eda_correlation.csv`) | Makro değişkenler büyük ölçüde aynı bilgiyi taşır; özellik elenmez (denetimli seçim model seçimidir), küçük bir ağ yeterli olabilir. |
| Sınıflar arası farklar | Pozitiflerde `euribor3m` medyanı ≈ 1.26, negatiflerde ≈ 4.86; `poutcome=success` pozitif oranı ≈ %65 | Sinyal güçlü ama az sayıda özellikte yoğun; doğrusal model (LogReg) güçlü bir referans olacaktır. |

**Hipotezler** (M1–M6 karşılaştırmalarıyla iç CV'de test edilir; dış CV ve test bu kararları değiştirmez):

- **H1 (ölçekleme, M1 vs M4):** `campaign`/`previous` gibi çarpık ve uç değerli özellikler nedeniyle MinMaxScaler (M4), StandardScaler'a (M1) göre daha düşük veya eşit iç CV AP verir.
- **H2 (optimizer, M1 vs M3):** Aynı LR = 0.001 ile SGD + Momentum (M3), AdamW'ye göre daha yavaş yakınsar (daha geç en iyi epoch, erken durdurma 150 epoch'a yaklaşır) ve daha düşük AP verir. Otomatik aramada SGD'ye daha geniş LR aralığı (1e-3–1e-1) bu nedenle verilmiştir.
- **H3 (mimari, M1 vs M5):** Sinyal az sayıda güçlü ve birbiriyle ilişkili özellikte toplandığı ve n ≈ 2.800 iç eğitim satırı olduğu için (64, 32) mimarisi (M5), (32,) mimarisine anlamlı bir AP artışı sağlamaz; parametre sayısı ≈ 3 kat artar.
- **H4 (LR zamanlayıcı, M1 vs M6):** ReduceLROnPlateau kapalıyken (M6) izleme kaybı daha gürültülü olur ve erken durdurma daha erken tetiklenir; AP farkı küçüktür.
- **H5 (referans):** Doğrusal sinyal baskın olduğundan en iyi MLP'nin dış CV AP'si LogisticRegression'dan belirgin biçimde yüksek olmayacaktır; Dummy AP ≈ prevalans ≈ 0.11.
