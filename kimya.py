"""Klinker/çimento kimyası hesapları (girdiler yüzde, %).

Zenodo verisindeki hazır LSF ve Bogue sütunları, makaledeki özel bir kalsiyum
düzeltmesiyle hesaplanmış ve formülü veri setinde verilmiyor. Çimsa
değerleriyle birebir karşılaştırabilmek için bu sütunları KULLANMIYORUZ;
hem Zenodo hem Çimsa için aynı formülleri burada yeniden hesaplıyoruz.
"""
import numpy as np
import pandas as pd

from ayarlar import KALKER_DUZELTME, KALKER_SAFLIK, KALKER_TABAN_B

# CaCO3 -> CaO + CO2:  56 g CaO / 44 g CO2
CAO_PER_CO2 = 56.08 / 44.01


def kalker_hesapla(df: pd.DataFrame, b=KALKER_TABAN_B,
                   acik=KALKER_DUZELTME) -> pd.DataFrame:
    """Kızdırma kaybından kalker katkısını tahmin eder.

    LOI = alçıtaşı bağlı suyu (0,30 x SO3) + klinker/depolama kaybı (b) + kalker CO2'si
    CO2_kalker = max(LOI - (0,30 x SO3 + b), 0)
    kalker (%) = CO2_kalker / (0,44 x saflık)
    CaO_klinker = CaO - 1,274 x CO2_kalker   (kalkere ait CaO düşülür)

    0,30 katsayısı Zenodo'daki düşük LOI'li CEM I numunelerinden regresyonla,
    b = 0,8 ise kalkerli çimentolarda (CEM II/A-LL) sapmayı sıfırlayan değer
    olarak seçildi. Düzeltme kapalıysa CaO_klinker = CaO ve kalker = 0 olur.
    """
    out = df.copy()
    if acik:
        co2 = np.clip(out["LOI"] - (0.30 * out["SO3"] + b), 0, None)
    else:
        co2 = out["LOI"] * 0.0
    out["CO2_kalker"] = co2
    out["kalker"] = co2 / (0.44 * KALKER_SAFLIK)
    out["CaO_klinker"] = out["CaO"] - CAO_PER_CO2 * co2
    return out


def modulleri_hesapla(df: pd.DataFrame) -> pd.DataFrame:
    """LSF, silika modülü (SM), alümina modülü (AM) ve eşdeğer alkali.

    LSF çimento için düzeltilmiş halde hesaplanır: serbest CaO ve alçıtaşına
    bağlı CaO (0,7 x SO3) ve (açıksa) kalkere ait CaO toplam CaO'dan düşülür.
    """
    out = df.copy()
    C, S, A, F = out["CaO_klinker"], out["SiO2"], out["Al2O3"], out["Fe2O3"]
    serbest = out["serbest_CaO"].fillna(0)
    out["LSF"] = (C - serbest - 0.7 * out["SO3"]) / (2.8 * S + 1.18 * A + 0.65 * F)
    out["SM"] = S / (A + F)
    out["AM"] = A / F.replace(0, np.nan)
    out["Na2Oeq"] = out["Na2O"] + 0.658 * out["K2O"]
    return out


def bogue_hesapla(df: pd.DataFrame) -> pd.DataFrame:
    """Klasik Bogue (ASTM C150) faz hesabı, serbest CaO düzeltmeli.

    AM < 0,64 olan (çok demirli) bileşimler için ASTM'nin alternatif
    formülü kullanılır. Negatif sonuçlar sıfıra kırpılır.
    """
    out = df.copy()
    C = out["CaO_klinker"] - out["serbest_CaO"].fillna(0)
    S, A, F, SO3 = out["SiO2"], out["Al2O3"], out["Fe2O3"], out["SO3"]
    am = A / F.replace(0, np.nan)
    normal = ~(am < 0.64)

    c3s = np.where(normal,
                   4.071 * C - 7.600 * S - 6.718 * A - 1.430 * F - 2.852 * SO3,
                   4.071 * C - 7.600 * S - 4.479 * A - 2.859 * F - 2.852 * SO3)
    c3s = np.clip(c3s, 0, None)
    c2s = np.clip(2.867 * S - 0.7544 * c3s, 0, None)
    c3a = np.where(normal, np.clip(2.650 * A - 1.692 * F, 0, None), 0.0)
    c4af = np.where(normal, 3.043 * F, 2.100 * A + 1.702 * F)

    out["C3S"], out["C2S"], out["C3A"], out["C4AF"] = c3s, c2s, c3a, c4af
    return out


def turetilmis_hepsi(df: pd.DataFrame, b=KALKER_TABAN_B,
                     acik=KALKER_DUZELTME) -> pd.DataFrame:
    return bogue_hesapla(modulleri_hesapla(kalker_hesapla(df, b, acik)))
