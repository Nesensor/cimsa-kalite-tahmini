"""Zenodo veri setini yükler, birimleri %'ye çevirir ve türetilmiş özellikleri ekler.

yukle()           -> CEM I numuneleri (modelin eğitim verisi)
yukle_kalkerli()  -> CEM II/A-LL ve B-LL numuneleri (kalker düzeltmesinin dış testi)
"""
import pandas as pd

from ayarlar import VERI_DOSYASI
from kimya import turetilmis_hepsi

# Zenodo sütun adı -> program içi ad (oranlar % çevrilecek)
OKSIT_SUTUNLARI = {
    "chem_SiO2": "SiO2", "chem_Al2O3": "Al2O3", "chem_Fe2O3": "Fe2O3",
    "chem_CaO": "CaO", "chem_MgO": "MgO", "chem_SO3": "SO3",
    "chem_K2O": "K2O", "chem_Na2O": "Na2O", "chem_CaO_free": "serbest_CaO",
    "LOI": "LOI",
}
DIGER_SUTUNLAR = {
    "company": "uretici", "cement_type": "tip", "strength_class": "sinif",
    "NR": "NR", "blaine": "blaine", "density": "yogunluk",
    "compressive_2d": "dayanim_2g", "compressive_7d": "dayanim_7g",
    "compressive_28d": "dayanim_28g",
}
ZORUNLU = ["SiO2", "Al2O3", "Fe2O3", "CaO", "SO3", "K2O", "Na2O",
           "MgO", "blaine", "dayanim_28g"]


def _donustur(alt: pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame(index=alt.index)
    for kaynak, hedef in OKSIT_SUTUNLARI.items():
        df[hedef] = alt[kaynak] * 100.0          # 0-1 oran -> %
    for kaynak, hedef in DIGER_SUTUNLAR.items():
        df[hedef] = alt[kaynak]
    df = df.dropna(subset=ZORUNLU)
    # Blaine'de fiziksel olarak anlamsız değerler var (ör. 521 cm²/g).
    return df[df["blaine"] >= 2000]


def _doldur(df: pd.DataFrame, medyanlar: dict) -> pd.DataFrame:
    """Serbest CaO ve LOI eksikse CEM I medyanıyla doldurur ve işaretler."""
    df = df.copy()
    for sutun in ["serbest_CaO", "LOI"]:
        df[f"{sutun}_eksikti"] = df[sutun].isna()
        df[sutun] = df[sutun].fillna(medyanlar[sutun])
    return df


def _ham():
    return pd.read_csv(VERI_DOSYASI)


def cem1_medyanlari(ham=None) -> dict:
    ham = _ham() if ham is None else ham
    cem1 = _donustur(ham[ham["is_cem1"] == True])  # noqa: E712
    return {"serbest_CaO": cem1["serbest_CaO"].median(),
            "LOI": cem1["LOI"].median()}


def yukle(**kimya_ayari) -> pd.DataFrame:
    """CEM I numunelerini, % birimli ve türetilmiş özelliklerle döndürür."""
    ham = _ham()
    df = _donustur(ham[ham["is_cem1"] == True])  # noqa: E712
    df = _doldur(df, cem1_medyanlari(ham))
    return turetilmis_hepsi(df, **kimya_ayari).reset_index(drop=True)


def yukle_kalkerli(**kimya_ayari) -> pd.DataFrame:
    """Kalker katkılı CEM II/A-LL ve CEM II/B-LL numuneleri.

    Bu numuneler eğitimde kullanılmaz; kalker düzeltmesinin doğru çalışıp
    çalışmadığını bağımsız olarak test etmek için ayrılır. LOI'si ölçülmemiş
    numuneler alınmaz, çünkü düzeltme tamamen LOI'ye dayanır.
    """
    ham = _ham()
    tip = ham["cement_type"].astype(str).str.replace(" ", "")
    alt = ham[tip.str.contains(r"/[AB]-LL", regex=True)]
    df = _donustur(alt).dropna(subset=["LOI"])
    df = _doldur(df, cem1_medyanlari(ham))
    return turetilmis_hepsi(df, **kimya_ayari).reset_index(drop=True)


if __name__ == "__main__":
    d = yukle()
    print(d.shape, "üretici:", d["uretici"].nunique())
    print(d.describe().T.round(2).to_string())
    k = yukle_kalkerli()
    print("\nKalkerli numune:", len(k))
    print(k[["tip", "LOI", "kalker", "dayanim_28g"]].round(2).to_string())
