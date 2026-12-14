"""Dış doğrulamalar: Çimsa ürünleri ve kalkerli çimentolar.

Model yalnızca Zenodo CEM I numuneleriyle eğitilir. Buradaki iki test,
modelin hiç görmediği verilerle yapılır:
  1) Çimsa teknik veri sayfalarındaki ürünler: tahmin vs beyan edilen 28 g dayanım
  2) Zenodo'daki CEM II/A-LL ve B-LL numuneleri: kalker düzeltmesi sapmayı
     gideriyor mu?
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import modeller
import senaryo
from ayarlar import HEDEF, OZELLIK_SETLERI, SENARYOLAR
from veri import yukle, yukle_kalkerli


def cimsa_dogrulama(df, model_adi="Ridge (doğrusal)"):
    """Her ürün ve her özellik seti için orta nokta tahmini.

    Döndürür: (satır bazlı tablo, gri ürünler için özet)
    """
    satirlar = []
    for set_adi, oz in OZELLIK_SETLERI.items():
        model = modeller.tam_egit(df, oz, model_adi)
        for ad, sen in SENARYOLAR.items():
            orta = senaryo.orta_nokta(sen, df)
            tahmin = float(model.predict(orta[oz])[0])
            beyan = float(np.mean(sen["beyan_28g"]))
            satirlar.append({"ürün": ad, "tip": sen["tip"],
                             "özellik_seti": set_adi, "beyan": beyan,
                             "tahmin": tahmin, "fark": tahmin - beyan})
    tablo = pd.DataFrame(satirlar)

    ozet = []
    gri = tablo[tablo["tip"] == "gri"]
    for set_adi, g in gri.groupby("özellik_seti", sort=False):
        rho = spearmanr(g["beyan"], g["tahmin"]).statistic if len(g) > 2 else np.nan
        ozet.append({"özellik_seti": set_adi, "n": len(g),
                     "MAE": g["fark"].abs().mean(),
                     "ortalama sapma": g["fark"].mean(),
                     "Spearman sıra korelasyonu": rho})
    return tablo, pd.DataFrame(ozet)


def kalker_testi(b_degerleri, model_adi="Ridge (doğrusal)"):
    """Düzeltmesiz ve farklı b değerleri için kalkerli çimento testi.

    Her durumda model CEM I ile yeniden eğitilir (fazlar b'ye bağlı olduğu
    için) ve CEM II/A-LL numunelerinde denenir.
    """
    oz_duzeltmeli = OZELLIK_SETLERI["B_faz"]
    # Adil karşılaştırma: düzeltmesiz model kalker yerine LOI'yi doğrudan görür
    oz_duzeltmesiz = ["LOI" if o == "kalker" else o for o in oz_duzeltmeli]
    durumlar = [("düzeltmesiz (LOI değişken)", dict(acik=False), oz_duzeltmesiz)] + \
               [(f"b = {b:g}", dict(acik=True, b=b), oz_duzeltmeli)
                for b in b_degerleri]
    satirlar = []
    for ad, ayar, oz in durumlar:
        egitim = yukle(**ayar)
        test = yukle_kalkerli(**ayar)
        model = modeller.tam_egit(egitim, oz, model_adi)
        fark = model.predict(test[oz]) - test[HEDEF].to_numpy()
        satirlar.append({"durum": ad, "n": len(test),
                         "MAE": np.abs(fark).mean(),
                         "ortalama sapma": fark.mean()})
    return pd.DataFrame(satirlar)


# ---------------------------------------------------------------------------
# Ölçülmüş Eskişehir numuneleri ile doğrulama
# ---------------------------------------------------------------------------
def _cv_artik(df, oz, model_adi):
    from sklearn.model_selection import GroupKFold, cross_val_predict
    p = cross_val_predict(modeller.model_sozlugu()[model_adi], df[oz], df[HEDEF],
                          cv=GroupKFold(5), groups=df["uretici"])
    return df[HEDEF].to_numpy() - p


def olcum_dogrulama(b_degerleri, model_adi="Ridge (doğrusal)"):
    """Her b ve özellik seti için ölçülmüş numunelerde tahmin + %90 aralık.

    Eksik girdisi olan numune o özellik seti için atlanır (ör. 2 g dayanımı
    olmayan numune C setinde, Blaine'i olmayan Ateş hiçbir sette).
    """
    from cimsa_olcum import yukle_olcumler
    satirlar = []
    for b in b_degerleri:
        egitim = yukle(acik=True, b=b)
        olc = yukle_olcumler(egitim["serbest_CaO"].median(), acik=True, b=b)
        for set_adi, oz in OZELLIK_SETLERI.items():
            if set_adi == "A_oksit" and b != b_degerleri[0]:
                continue  # A seti kalker düzeltmesine bağlı değil
            model = modeller.tam_egit(egitim, oz, model_adi)
            artik = _cv_artik(egitim, oz, model_adi)
            q05, q95 = np.percentile(artik, [5, 95])
            for _, r in olc.iterrows():
                if r[oz].isna().any():
                    continue
                t = float(model.predict(r[oz].to_frame().T.astype(float))[0])
                satirlar.append({
                    "numune": r["ad"], "güven": r["guven"],
                    "özellik_seti": set_adi, "b": b if set_adi != "A_oksit" else "–",
                    "tahmin": t, "p05": t + q05, "p95": t + q95,
                    "ölçülen": r[HEDEF], "ölçülen_alt": r["dayanim_28g_alternatif"],
                    "fark": t - r[HEDEF] if pd.notna(r[HEDEF]) else np.nan,
                    "aralıkta": (t + q05 <= r[HEDEF] <= t + q95)
                    if pd.notna(r[HEDEF]) else None,
                })
    return pd.DataFrame(satirlar)


def b_duyarliligi(b1, b2, model_adi="Ridge (doğrusal)"):
    """Çimsa TDS ürünleri ve ölçümler için iki b değeri arasındaki tahmin farkı."""
    from cimsa_olcum import yukle_olcumler
    sonuc = {}
    for b in (b1, b2):
        egitim = yukle(acik=True, b=b)
        olc = yukle_olcumler(egitim["serbest_CaO"].median(), acik=True, b=b)
        for set_adi in ("B_faz", "C_faz_2gun"):
            oz = OZELLIK_SETLERI[set_adi]
            m = modeller.tam_egit(egitim, oz, model_adi)
            for ad, sen in SENARYOLAR.items():
                orta = senaryo.orta_nokta(sen, egitim)
                # orta nokta varsayılan b ile hesaplanır; burada b'ye göre yeniden
                from kimya import turetilmis_hepsi
                ham = {k: (egitim[k].median() if v is None else float(np.mean(v)))
                       for k, v in sen["girdi"].items()}
                orta = turetilmis_hepsi(pd.DataFrame([ham]), acik=True, b=b)
                sonuc.setdefault((ad, set_adi), {})[b] = float(m.predict(orta[oz])[0])
            for _, r in olc.iterrows():
                if r[oz].isna().any():
                    continue
                sonuc.setdefault((r["ad"], set_adi), {})[b] = float(
                    m.predict(r[oz].to_frame().T.astype(float))[0])
    tablo = pd.DataFrame([{"numune/ürün": k[0], "özellik_seti": k[1],
                           f"b={b1:g}": v[b1], f"b={b2:g}": v[b2],
                           "fark": v[b2] - v[b1]} for k, v in sonuc.items()])
    return tablo


# Kalker formülünün bilinen bileşimlerle karşılaştırılması.
# (LOI, SO3, bilinen kalker min, max, kaynak)
KALKER_REFERANS = {
    "Eskişehir CEM I 42,5 R (TDS orta)": (3.75, 3.5, 3, 5, "EPD-IES-0033196 (2025)"),
    "Eskişehir Rapid 42,5 (TDS)": (3.7, 3.3, 3, 5, "EPD-IES-0033196 (2025)"),
    "Eskişehir Classic Pro 52,5 (TDS)": (3.5, 3.0, 3, 5, "EPD-IES-0033195 (2025)"),
    "Süper Beyaz (TDS)": (3.2, 3.3, 4, 5, "EPD-IES-0026101 (2024)"),
    "Mersin CEM I 42,5 R (TDS orta)": (2.75, 3.25, 6, 7, "EPD-IES-0033194 (2025)"),
    "Aydeniz 2012 sevkiyat numunesi": (3.8, 2.64, 4.8, 4.8,
                                       "Çimsa lab raporu 2012-2 (toplam katkı)"),
}


def kalker_referans_tablosu(b_degerleri):
    from kimya import kalker_hesapla
    satirlar = []
    for ad, (loi, so3, lo, hi, kaynak) in KALKER_REFERANS.items():
        s = {"numune/ürün": ad, "bilinen (%)": f"{lo:g}" if lo == hi else f"{lo:g}–{hi:g}",
             "kaynak": kaynak}
        for b in b_degerleri:
            k = float(kalker_hesapla(pd.DataFrame([{"LOI": loi, "SO3": so3, "CaO": 0}]),
                                     b=b, acik=True)["kalker"].iloc[0])
            s[f"formül b={b:g}"] = k
            s[f"tutuyor b={b:g}"] = "✓" if lo - 0.5 <= k <= hi + 0.5 else "✗"
        satirlar.append(s)
    return pd.DataFrame(satirlar)
