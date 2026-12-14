# Çimsa tipi CEM I çimento – 28 günlük dayanım tahmini ve simülatör

Program, açık bir Avrupa çimento veri setiyle (Zenodo, 278 CEM I numunesi, 20 üretici) dayanım modelleri eğitir. Ardından bu modelleri Çimsa'nın teknik veri sayfalarındaki (TDS) 6 ürün üzerinde dış doğrulamaya sokar. Sonuçlar etkileşimli bir simülatörde gösterilir.
> Bu çalışmanın Çimsa ile resmi bir bağlantısı yoktur. Çimsa'dan veri alınmamıştır, yalnızca kamuya açık belgeler kullanılmıştır.
## Kurulum

```
pip install -r requirements.txt
```

(İçerik: pandas, numpy, scipy, scikit-learn, matplotlib.)

## Çalıştırma

| Komut | Ne yapar |
|---|---|
| `python simulator.py` | **Etkileşimli simülatör.** Kaydırıcılarla oksitleri, Blaine'i, kızdırma kaybını ve 2 günlük dayanımı değiştirirsiniz. Ekranda anında 28 günlük tahmin, %90 aralık, EN 197-1 sınıf kontrolü, Bogue fazları, uygulanabilirlik uyarısı ve değişken katkıları görünür. Ön ayarlar 6 TDS ürünü ve 5 ölçülmüş Eskişehir numunesinden oluşuyor. Ölçülmüş numunelerde gerçek 28 g değeri siyah çizgiyle gösteriliyor. |
| `python simulator.py --kaydet ekran.png --urun "Mersin CEM I 42,5 R"` | Pencere açmadan ekran görüntüsünü kaydeder (raporda kullanmak için). |
| `python ana.py` | **Tam analiz.** Model karşılaştırması, değişken önemi, Çimsa senaryoları, duyarlılık analizi, Çimsa dış doğrulaması ve kalker testi. Çıktılar `ciktilar/` klasörüne yazılır, yaklaşık 30 saniye sürer. |
| `python ana.py --kararlilik` | Yukarıdakilere ek olarak doğrulama kararlılığı analizini (LOPO + 10 tekrarlı grup bölmesi) çalıştırır ve `dogrulama_kararliligi.csv` dosyasını yazar. Yaklaşık 3 dakika sürer. Model veya özellik seti değiştiğinde çalıştırılması yeterli. |

## Dosyalar

| Dosya | Görevi |
|---|---|
| `ayarlar.py` | Özellik setleri, kalker düzeltmesi ayarları, EN 197-1 sınıfları ve **Çimsa ürünleri** (TDS değerleri) |
| `veri.py` | Zenodo CSV'sini yükler. CEM I verisi eğitim için, kalkerli CEM II/A-LL verisi dış test için kullanılır |
| `kimya.py` | Kalker düzeltmesi, LSF / SM / AM, eşdeğer alkali ve Bogue fazlarının hesabı |
| `modeller.py` | Ridge, Random Forest ve Gradient Boosting modelleri ile rastgele ve üretici bazlı çapraz doğrulama |
| `senaryo.py` | Monte Carlo tahmini ve uygulanabilirlik (Mahalanobis) kontrolü |
| `dogrulama.py` | Dış doğrulamalar: Çimsa TDS ürünleri, ölçülmüş Eskişehir numuneleri, kalkerli çimentolar, b duyarlılığı, kalker formülü ile EPD karşılaştırması |
| `cimsa_olcum.py` | Ölçülmüş Eskişehir CEM I numunelerini (2002–2024) güven düzeyleriyle yükler |
| `data/` | Zenodo dosyaları ve `eskisehir_olculmus_cimentolar.csv` (CIMSA projesinden; tez ve makale ölçümleri) |
| `grafikler.py` | Grafikler |
| `simulator.py` | Etkileşimli simülatör |
| `ana.py` | Tam analizin ana programı |

## Yeni bir Çimsa ürünü eklemek

`ayarlar.py` içindeki `SENARYOLAR` sözlüğüne bir blok ekleyin:
- Aralık verilen değerleri `(min, max)` olarak yazın.
- Tek değerleri `(x, x)` olarak yazın.
- Teknik veri sayfasında olmayan değerler için `None` yazın.

Eklenen ürün hem simülatörde ön ayar olarak hem de `ana.py`'nin raporunda görünür.

## Yöntem

- **Hedef:** EN 196-1'e göre ölçülmüş 28 günlük basınç dayanımı.
- **Özellik setleri:**
  - A: TDS'deki oksitler ve Blaine
  - B: Kalker düzeltmeli Bogue fazları ve tahmini kalker oranı
  - C: B'ye ek olarak 2 günlük dayanım
- **Asıl doğrulama ölçütü** üretici bazlı (GroupKFold) çapraz doğrulamadır: model, test ettiği üreticiyi eğitimde hiç görmez. Bu ölçütün bölme şansına bağlı olmadığı, LOPO ve 10 tekrarlı rastgele grup bölmesiyle ayrıca kontrol ediliyor (`python ana.py --kararlilik`, çıktı: `dogrulama_kararliligi.csv`).
- **Kalker düzeltmesi:**
  - Formüller: CO₂ = max(LOI − (0,30·SO₃ + b), 0), kalker ≈ CO₂ / 0,40, klinkere ait CaO = CaO − 1,274·CO₂.
  - Ana değer b = 0,8. Bu değer, Zenodo'daki kalkerli çimentolarda (CEM II/A-LL) sistematik sapmayı sıfırlıyor. Çimsa'nın 2012 raporundan kalibre edilen b = 1,09 duyarlılık analizi olarak raporlanıyor. İki değer arasındaki 28 g tahmin farkı en fazla 0,4 MPa.
  - Formülün kalker tahmini Eskişehir EPD'leriyle (%3–5) tutarlı. Mersin'de ise EPD'nin (%6–7) çok altında kalıyor, bu yüzden düzeltme fabrikaya özgü ve Mersin için güvenilmez.
  - Düzeltme, Eskişehir ürünlerinin %56–62 görünen C₃S değerini %43–53'e indiriyor.
- **Tahmin aralığı:** Üretici bazlı CV hatalarından türetiliyor. Yani daha önce görülmemiş bir üretici için beklenen hata payını gösteriyor.
- **Uygulanabilirlik kontrolü:** Model girdileri için Mahalanobis uzaklığına bakılıyor. Ayrıca ham oksitler ve klinker modülleri de tek tek veri aralığıyla karşılaştırılıyor. Örneğin beyaz çimentonun SM değeri bu ikinci kontrolde yakalanıyor.

## Temel sonuçlar (son çalıştırma)

**Ana mesaj:** Kimya ve Blaine ile 28 günlük dayanımın genel seviyesi tahmin edilebiliyor. Ürünleri sıralamak için ise sonuçlar 2 günlük dayanımın gerektiğine işaret ediyor. 5 gri Çimsa ürününde Spearman sıra korelasyonu sadece kimyayla 0,2–0,4, 2 günlük dayanım eklenince 0,87. Bu sonuç yalnızca 5 ürüne dayandığı için kesin bir kural olarak okunmamalı.

- **Üretici bazlı CV hatası (MAE):** Kimya ve Blaine ile 3,1 MPa, 2 günlük dayanım da eklenince 2,8 MPa. Karşılaştırma için, her numuneye veri ortalamasını tahmin eden basit bir model 4,5 MPa hata yapıyor.
- **Doğrulamanın kararlılığı:** Bu sonuç bölme şansına bağlı değil. Her üretici sırayla dışarıda bırakılınca (LOPO) ve üreticiler 10 kez farklı gruplara bölününce MAE kimyayla 3,0 MPa, 2 günlük dayanımla 2,6 MPa çıkıyor. Tekrarlar arasındaki standart sapma en fazla 0,12 MPa. Ridge üç özellik setinde de 10 tekrarın 10'unda en iyi model.
- **5 gri Çimsa CEM I ürünü:** Ortalama hata yaklaşık 2 MPa. Ürünleri doğru sıralama (Spearman korelasyonu) kimyayla 0,2–0,4, 2 günlük dayanımla 0,87.
- **Ölçülmüş Eskişehir numuneleri:** 28 g dayanımı ölçülmüş iki numune var (Pınarcı 2024: 55,2 MPa; Karakurt 2008: tezde 45,25 ve 56,09 olmak üzere iki değer). İkisi de modelin %90 tahmin aralığının içinde. n = 2 olduğu için sistematik sapma iddia edilemez.
- **Süper Beyaz:** SM veri aralığının dışında kalıyor. Model 65–66 MPa tahmin ediyor, beyan 60 MPa. Bu durum, modelin beyaz çimentoya uygulanamayacağını gösteriyor.

## Bilinen sınırlar

- Bogue fazları ölçülmüş mineraloji değil, hesaplanmış değerlerdir.
- Çimsa'nın beyan ettiği değerler gerçek ölçüm değil, tipik değerlerdir. Doğrulama sadece 5 noktaya dayanıyor.
- TDS aralıkları Monte Carlo'da birbirinden bağımsız varsayılıyor.
- Kalker düzeltmesinin dış testi sadece 13 numuneyle yapıldı.

## Veri kaynağı ve atıf

Ghorayeb, M., Rößler, C., Ludwig, H.-M., Herrmann, L., Kollmannsberger, S. (2026). *27-Year Multi-Producer European Cement Characterization Dataset: Chemistry, Fineness, and Performance* (v1.0.0). Zenodo. https://doi.org/10.5281/zenodo.21389548 — CC BY 4.0

Çimsa değerlerinin kaynakları: Eskişehir, Afyon ve Mersin CEM I 42,5 R TDS'leri (rev. 2022); Eskişehir Rapid 42,5 ve Classic Pro 52,5 TDS'leri (rev. 2025); Super White TDS (rev. 2018).
