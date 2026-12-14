"""Proje ayarları: dosya yolları, özellik setleri, kalker düzeltmesi ve Çimsa ürünleri.

Bütün kimyasal değerler programın içinde YÜZDE (%) olarak tutulur.
Zenodo verisindeki 0-1 oranlar yükleme sırasında %'ye çevrilir.
"""
from pathlib import Path

KOK = Path(__file__).resolve().parent
VERI_DOSYASI = KOK / "data" / "main_dataset.csv"
CIKTI_KLASORU = KOK / "ciktilar"

HEDEF = "dayanim_28g"          # 28 günlük basınç dayanımı (MPa)
RASTGELE_TOHUM = 42
MONTE_CARLO_N = 5000

# ---------------------------------------------------------------------------
# Kalker düzeltmesi (bkz. kimya.kalker_hesapla)
#   CO2_kalker = max(LOI - (0,30 x SO3 + b), 0)
#   b: kalkersiz bir CEM I'in alçıtaşı suyu dışındaki kızdırma kaybı (%)
#   0,5 ve 1,16 duyarlılık analizi için alt/üst değerlerdir.
# ---------------------------------------------------------------------------
KALKER_DUZELTME = True
KALKER_TABAN_B = 0.8
KALKER_TABAN_B_ARALIK = (0.5, 1.16)
KALKER_SAFLIK = 0.90           # kalkerin CaCO3 oranı

# ---------------------------------------------------------------------------
# Özellik setleri
#   A: Teknik veri sayfasında doğrudan bulunan oksitler + Blaine
#   B: Kalker düzeltmeli Bogue fazları + tahmini kalker oranı
#   C: B + 2 günlük dayanım (28 günü erken tahmin etmek için)
# ---------------------------------------------------------------------------
OZELLIK_SETLERI = {
    "A_oksit": ["SiO2", "Al2O3", "Fe2O3", "CaO", "MgO", "SO3",
                "K2O", "Na2O", "LOI", "blaine"],
    "B_faz": ["C3S", "C2S", "C3A", "C4AF", "SO3", "K2O", "Na2O",
              "MgO", "kalker", "blaine"],
    "C_faz_2gun": ["C3S", "C2S", "C3A", "C4AF", "SO3", "K2O", "Na2O",
                   "MgO", "kalker", "blaine", "dayanim_2g"],
}

# Grafik ve tablolarda kullanılacak Türkçe adlar
ETIKET = {
    "SiO2": "SiO₂ (%)", "Al2O3": "Al₂O₃ (%)", "Fe2O3": "Fe₂O₃ (%)",
    "CaO": "CaO (%)", "MgO": "MgO (%)", "SO3": "SO₃ (%)",
    "K2O": "K₂O (%)", "Na2O": "Na₂O (%)", "LOI": "Kızdırma kaybı (%)",
    "serbest_CaO": "Serbest CaO (%)", "blaine": "Blaine (cm²/g)",
    "C3S": "C₃S (%)", "C2S": "C₂S (%)", "C3A": "C₃A (%)", "C4AF": "C₄AF (%)",
    "LSF": "LSF", "SM": "Silika modülü", "AM": "Alümina modülü",
    "Na2Oeq": "Eşdeğer alkali (%)", "kalker": "Tahmini kalker (%)",
    "dayanim_2g": "2 günlük dayanım (MPa)",
    "dayanim_28g": "28 günlük dayanım (MPa)",
}

# ---------------------------------------------------------------------------
# EN 197-1 dayanım sınıfları: (2 gün min, 7 gün min, 28 gün min, 28 gün max)
# ---------------------------------------------------------------------------
EN197_SINIFLAR = {
    "32,5 N": (None, 16.0, 32.5, 52.5), "32,5 R": (10.0, None, 32.5, 52.5),
    "42,5 N": (10.0, None, 42.5, 62.5), "42,5 R": (20.0, None, 42.5, 62.5),
    "52,5 N": (20.0, None, 52.5, None), "52,5 R": (30.0, None, 52.5, None),
}

# ---------------------------------------------------------------------------
# Çimsa ürünleri (teknik veri sayfalarından)
#   (min, max): aralık -> Monte Carlo düzgün dağılımla örnekler
#   (x, x)    : tek değer
#   None      : TDS'de yok -> Zenodo CEM I dağılımından örneklenir
#   tip: "gri" ürünler doğrulama ortalamasına girer; beyaz ayrı raporlanır
# ---------------------------------------------------------------------------
SENARYOLAR = {
    "Eskişehir CEM I 42,5 R": {
        "kisa": "eskisehir_425R", "tip": "gri", "sinif": "42,5 R",
        "kaynak": "Çimsa Eskişehir TDS, rev. 22.03.2022/01 "
                  "(serbest CaO: aynı fabrikanın Rapid ve Classic Pro TDS'leri)",
        "beyan_28g": (51.0, 53.0),
        "girdi": {
            "SiO2": (19.0, 20.0), "Al2O3": (4.0, 5.0), "Fe2O3": (3.0, 3.5),
            "CaO": (62.0, 64.0), "MgO": (1.0, 2.0), "SO3": (3.20, 3.80),
            "LOI": (3.0, 4.5), "Na2O": (0.2, 0.4), "K2O": (0.5, 0.7),
            "blaine": (3600, 3900), "dayanim_2g": (27.0, 29.0),
            "serbest_CaO": (1.6, 2.0),
        },
    },
    "Eskişehir Rapid 42,5 R": {
        "kisa": "eskisehir_rapid", "tip": "gri", "sinif": "42,5 R",
        "kaynak": "Çimsa Rapid 42,5 TDS, Eskişehir, rev. 26.06.2025/001",
        "beyan_28g": (52.0, 52.0),
        "girdi": {
            "SiO2": (20.0, 20.0), "Al2O3": (4.5, 4.5), "Fe2O3": (3.5, 3.5),
            "CaO": (63.2, 63.2), "MgO": (1.4, 1.4), "SO3": (3.3, 3.3),
            "LOI": (3.7, 3.7), "Na2O": (0.35, 0.35), "K2O": (0.5, 0.5),
            "blaine": (3900, 3900), "dayanim_2g": (26.0, 26.0),
            "serbest_CaO": (2.0, 2.0),
        },
    },
    "Eskişehir Classic Pro 52,5 N": {
        "kisa": "eskisehir_classicpro", "tip": "gri", "sinif": "52,5 N",
        "kaynak": "Çimsa Classic Pro 52,5 TDS, Eskişehir, rev. 26.06.2025/001",
        "beyan_28g": (54.0, 54.0),
        "girdi": {
            "SiO2": (19.5, 19.5), "Al2O3": (4.7, 4.7), "Fe2O3": (3.6, 3.6),
            "CaO": (64.4, 64.4), "MgO": (1.5, 1.5), "SO3": (3.0, 3.0),
            "LOI": (3.5, 3.5), "Na2O": (0.35, 0.35), "K2O": (0.55, 0.55),
            "blaine": (4000, 4000), "dayanim_2g": (31.0, 31.0),
            "serbest_CaO": (1.6, 1.6),
        },
    },
    "Afyon CEM I 42,5 R": {
        "kisa": "afyon_425R", "tip": "gri", "sinif": "42,5 R",
        "kaynak": "Çimsa Afyon TDS, rev. 22.03.22/01",
        "beyan_28g": (53.0, 57.0),
        "girdi": {
            "SiO2": (18.5, 19.5), "Al2O3": (4.6, 5.1), "Fe2O3": (2.7, 3.8),
            "CaO": (62.0, 64.0), "MgO": (1.5, 2.5), "SO3": (2.70, 3.20),
            "LOI": (2.5, 4.0), "Na2O": (0.2, 0.3), "K2O": (0.8, 1.0),
            "blaine": (3600, 4000), "dayanim_2g": (29.0, 33.0),
            "serbest_CaO": None,
        },
    },
    "Mersin CEM I 42,5 R": {
        "kisa": "mersin_425R", "tip": "gri", "sinif": "42,5 R",
        "kaynak": "Çimsa Mersin TDS, rev. 22.03.2022/01",
        "beyan_28g": (48.0, 52.0),
        "girdi": {
            "SiO2": (19.0, 20.0), "Al2O3": (4.0, 5.0), "Fe2O3": (2.5, 3.5),
            "CaO": (62.0, 64.0), "MgO": (1.7, 2.9), "SO3": (2.9, 3.6),
            "LOI": (2.0, 3.5), "Na2O": (0.2, 0.4), "K2O": (0.6, 1.0),
            "blaine": (3000, 3400), "dayanim_2g": (27.0, 30.0),
            "serbest_CaO": None,
        },
    },
    "Süper Beyaz CEM I 52,5 R": {
        "kisa": "super_beyaz", "tip": "beyaz", "sinif": "52,5 R",
        "kaynak": "Çimsa Super White TDS, rev. 01.08.2018/001",
        "beyan_28g": (60.0, 60.0),
        "girdi": {
            "SiO2": (21.6, 21.6), "Al2O3": (4.05, 4.05), "Fe2O3": (0.26, 0.26),
            "CaO": (65.7, 65.7), "MgO": (1.30, 1.30), "SO3": (3.30, 3.30),
            "LOI": (3.20, 3.20), "Na2O": (0.30, 0.30), "K2O": (0.35, 0.35),
            "blaine": (4600, 4600), "dayanim_2g": (37.0, 37.0),
            "serbest_CaO": (1.60, 1.60),
        },
    },
}
