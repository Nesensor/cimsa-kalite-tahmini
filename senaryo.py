"""Çimsa senaryoları: Monte Carlo tahmini ve uygulanabilirlik alanı kontrolü."""
import numpy as np
import pandas as pd
from scipy.stats import chi2

from ayarlar import MONTE_CARLO_N, RASTGELE_TOHUM
from kimya import turetilmis_hepsi


def ornekle(senaryo: dict, egitim: pd.DataFrame, n=MONTE_CARLO_N) -> pd.DataFrame:
    """Teknik veri sayfasındaki aralıklardan düzgün dağılımla örnek çeker.

    Değeri olmayan girdiler (None) Zenodo CEM I dağılımından rastgele seçilir.
    Aralıklar birbirinden bağımsız varsayılır; gerçekte oksitler birbirine
    bağlıdır, bu yüzden dağılım kasıtlı olarak biraz geniştir.
    """
    rng = np.random.default_rng(RASTGELE_TOHUM)
    veri = {}
    for ad, aralik in senaryo["girdi"].items():
        if aralik is None:
            veri[ad] = rng.choice(egitim[ad].dropna().to_numpy(), n)
        else:
            veri[ad] = rng.uniform(aralik[0], aralik[1], n)
    return turetilmis_hepsi(pd.DataFrame(veri))


def orta_nokta(senaryo: dict, egitim: pd.DataFrame) -> pd.DataFrame:
    veri = {}
    for ad, aralik in senaryo["girdi"].items():
        veri[ad] = [egitim[ad].median() if aralik is None else np.mean(aralik)]
    return turetilmis_hepsi(pd.DataFrame(veri))


def tahmin_dagilimi(model, ornekler, ozellikler, artiklar):
    """Girdi belirsizliği + model hatası (CV artıklarından bootstrap)."""
    rng = np.random.default_rng(RASTGELE_TOHUM + 1)
    p = model.predict(ornekler[ozellikler])
    return p + rng.choice(artiklar, len(p))


def uygulanabilirlik(nokta: pd.DataFrame, egitim: pd.DataFrame, ozellikler):
    """Her değişken için yüzdelik ve aralık dışılık + Mahalanobis uzaklığı.

    Mahalanobis uzaklığının karesi, eğitim verisi çok değişkenli normal
    varsayılırsa ki-kare dağılır; %97,5 eşiği aşılıyorsa nokta 'alan dışı'dır.
    """
    tablo = []
    for oz in ozellikler:
        s = egitim[oz].dropna()
        v = float(nokta[oz].iloc[0])
        tablo.append({"değişken": oz, "senaryo": v,
                      "veri_min": s.min(), "veri_max": s.max(),
                      "yüzdelik": 100 * (s < v).mean(),
                      "aralık_dışı": bool(v < s.min() or v > s.max())})
    tablo = pd.DataFrame(tablo)

    E = egitim[ozellikler].dropna()
    mu, kov = E.mean().to_numpy(), np.cov(E.to_numpy(), rowvar=False)
    fark = nokta[ozellikler].to_numpy()[0] - mu
    d2 = float(fark @ np.linalg.pinv(kov) @ fark)
    egitim_d2 = np.einsum("ij,jk,ik->i", E - mu, np.linalg.pinv(kov), E - mu)
    ozet = {
        "mahalanobis_d2": d2,
        "esik_d2_97.5": chi2.ppf(0.975, len(ozellikler)),
        "egitim_verisinde_daha_uzak_oran(%)": 100 * np.mean(egitim_d2 >= d2),
    }
    ozet["alan_ici"] = d2 <= ozet["esik_d2_97.5"]
    return tablo, ozet
