"""Ölçülmüş / fabrika kaynaklı Eskişehir CEM I numuneleri (doğrulama seti).

Kaynak: data/eskisehir_olculmus_cimentolar.csv
(veri araştırma sohbetinin derlediği tablo). Bu numuneler modelin
eğitiminde KULLANILMAZ; yalnızca dış doğrulama ve simülatör ön ayarı içindir.

Her numuneye bir güven düzeyi verilir:
  yuksek : Çimsa laboratuvarı ölçümü veya resmi raporu
  orta   : ölçüm, ama bir değeri şüpheli (ör. Pınarcı SM = 3,25)
  dusuk  : kontrol amaçlı (EN öncesi analiz, tipik değer olabilir)
"""
import numpy as np
import pandas as pd

from ayarlar import KOK
from kimya import turetilmis_hepsi

OLCUM_DOSYASI = KOK / "data" / "eskisehir_olculmus_cimentolar.csv"

SUTUNLAR = {
    "SiO2": "SiO2", "Al2O3": "Al2O3", "Fe2O3": "Fe2O3", "CaO": "CaO",
    "MgO": "MgO", "SO3": "SO3", "Na2O": "Na2O", "K2O": "K2O",
    "Kizdirma_kaybi": "LOI", "Serbest_CaO": "serbest_CaO",
    "Toplam_katki": "toplam_katki", "Blaine": "blaine",
    "D2g": "dayanim_2g", "D7g": "dayanim_7g", "D28g": "dayanim_28g",
}

# Kısa ad, güven düzeyi ve not (veri araştırma sohbetinin notlarına göre)
NUMUNE_BILGI = {
    "Karakurt": ("2008 Karakurt (lab öğütme)", "orta",
                 "Laboratuvarda öğütülmüş, fabrika ürünü değil; 28 g için tezde "
                 "45,25 ve 56,09 MPa olmak üzere iki değer var"),
    "Aydeniz": ("2012 Aydeniz (Çimsa raporu)", "yuksek",
                "Çimsa resmi lab raporu; toplam katkı %4,8; 28 g yok"),
    "Ates": ("~2021 Ateş (şüpheli)", "dusuk",
             "Aynı değerler başka tezlerde de var; tipik değer olabilir; Blaine yok"),
    "Caliskan": ("2002 Çalışkan (EN öncesi)", "dusuk",
                 "PÇ 42.5 / TS 19, fabrika verisi; yalnızca kontrol"),
    "Tanik": ("~2023 Tanık & Koçak", "yuksek",
              "Bağımsız XRF ölçümü; basınç dayanımı yok"),
    "Pinarci": ("~2024 Pınarcı (Çimsa lab)", "orta",
                "Çimsa Eskişehir'de ölçülmüş; SM = 3,25 şüpheli"),
}
KARAKURT_ALTERNATIF_28G = 56.09


def _anahtar(kaynak: str) -> str:
    for k in NUMUNE_BILGI:
        if kaynak.lower().startswith(k.lower()[:4]):
            return k
    raise KeyError(kaynak)


def yukle_olcumler(serbest_cao_medyan: float, **kimya_ayari) -> pd.DataFrame:
    ham = pd.read_csv(OLCUM_DOSYASI)
    df = ham.rename(columns=SUTUNLAR)[list(SUTUNLAR.values())].copy()
    bilgi = [NUMUNE_BILGI[_anahtar(k)] for k in ham["kaynak"]]
    df.insert(0, "ad", [b[0] for b in bilgi])
    df.insert(1, "guven", [b[1] for b in bilgi])
    df.insert(2, "not", [b[2] for b in bilgi])
    df.insert(3, "kaynak", ham["kaynak"])
    df["serbest_CaO_eksikti"] = df["serbest_CaO"].isna()
    df["serbest_CaO"] = df["serbest_CaO"].fillna(serbest_cao_medyan)
    df["dayanim_28g_alternatif"] = np.where(
        df["ad"].str.contains("Karakurt"), KARAKURT_ALTERNATIF_28G, np.nan)
    return turetilmis_hepsi(df, **kimya_ayari)
