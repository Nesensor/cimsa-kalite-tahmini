"""Çimsa tipi CEM I çimento – etkileşimli 28 günlük dayanım simülatörü.

Kullanım:
    python simulator.py                  # pencereli simülatör
    python simulator.py --kaydet a.png   # pencere açmadan ekran görüntüsü kaydeder
        [--urun "Mersin CEM I 42,5 R"]   # kaydederken hangi ürün yüklensin

Sol taraftaki kaydırıcılarla oksitleri, Blaine'i, kızdırma kaybını ve 2 günlük
dayanımı değiştirin; sağ taraf anında güncellenir:
  * 28 günlük dayanım tahmini ve %90 tahmin aralığı
  * EN 197-1 dayanım sınıfı kontrolü ve sınıf sınırlarını sağlama olasılığı
  * hesaplanan modüller (LSF, SM, AM), kalker oranı ve Bogue fazları
  * uygulanabilirlik kontrolü (girdiler eğitim verisinin içinde mi?)
  * her değişkenin "ortalama bir CEM I'e göre" kaç MPa katkı yaptığı

Model: Ridge regresyonu, Zenodo CEM I verisiyle (278 numune, 20 üretici)
eğitilir. Tahmin aralığı, üretici bazlı çapraz doğrulama hatalarından gelir;
yani "daha önce görülmemiş bir üretici" için beklenen hata payıdır.
"""
import argparse
import sys

import matplotlib

if "--kaydet" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.widgets import CheckButtons, RadioButtons, Slider  # noqa: E402
from scipy.stats import chi2  # noqa: E402
from sklearn.model_selection import GroupKFold, cross_val_predict  # noqa: E402

import modeller  # noqa: E402
from ayarlar import (EN197_SINIFLAR, ETIKET, HEDEF, OZELLIK_SETLERI,  # noqa: E402
                     SENARYOLAR)
from kimya import turetilmis_hepsi  # noqa: E402
from veri import yukle  # noqa: E402

MODEL_ADI = "Ridge (doğrusal)"

# Kaydırıcılar: (anahtar, etiket, min, max, adım)
KAYDIRICILAR = [
    ("SiO2", "SiO₂ %", 17.0, 24.0, 0.05),
    ("Al2O3", "Al₂O₃ %", 3.0, 7.0, 0.05),
    ("Fe2O3", "Fe₂O₃ %", 0.1, 6.5, 0.05),
    ("CaO", "CaO %", 57.0, 67.0, 0.1),
    ("MgO", "MgO %", 0.0, 4.0, 0.05),
    ("SO3", "SO₃ %", 1.5, 4.0, 0.05),
    ("K2O", "K₂O %", 0.1, 1.8, 0.01),
    ("Na2O", "Na₂O %", 0.0, 0.9, 0.01),
    ("LOI", "Kızdırma kaybı %", 0.0, 6.0, 0.05),
    ("serbest_CaO", "Serbest CaO %", 0.0, 4.0, 0.05),
    ("blaine", "Blaine cm²/g", 2500, 6500, 50),
    ("dayanim_2g", "2 g dayanım MPa", 10.0, 50.0, 0.5),
]
SINIF_SINIRLARI = [32.5, 42.5, 52.5, 62.5]
# Aralık kontrolü yalnızca model girdilerine değil, ham oksitlere ve klinker
# modüllerine de yapılır (ör. beyaz çimentonun SM'si fazlarda görünmez).
ARALIK_KONTROL = ["SiO2", "Al2O3", "Fe2O3", "CaO", "MgO", "SO3", "K2O", "Na2O",
                  "LOI", "serbest_CaO", "blaine", "dayanim_2g", "LSF", "SM",
                  "kalker", "C3S", "C2S", "C3A", "C4AF"]
MAVI, TURUNCU, YESIL, KIRMIZI, GRI = "#1f6fb2", "#e07b24", "#2e8b57", "#c0392b", "#9aa0a6"


# ---------------------------------------------------------------------------
# Model paketi: her (2 gün kullanımı, kalker düzeltmesi) kombinasyonu için
# eğitilmiş model + CV artıkları + uygulanabilirlik istatistikleri
# ---------------------------------------------------------------------------
class ModelPaketi:
    def __init__(self, iki_gun: bool, kalker: bool):
        set_adi = "C_faz_2gun" if iki_gun else "B_faz"
        oz = list(OZELLIK_SETLERI[set_adi])
        if not kalker:  # düzeltme kapalıyken model LOI'yi doğrudan kullanır
            oz = ["LOI" if o == "kalker" else o for o in oz]
        self.oz, self.kalker = oz, kalker
        self.df = yukle(acik=kalker)
        X, y = self.df[oz], self.df[HEDEF].to_numpy()

        cv_tahmin = cross_val_predict(modeller.model_sozlugu()[MODEL_ADI], X, y,
                                      cv=GroupKFold(5), groups=self.df["uretici"])
        self.artik = y - cv_tahmin
        self.mae = float(np.mean(np.abs(self.artik)))
        self.model = modeller.tam_egit(self.df, oz, MODEL_ADI)

        # Doğrusal katkılar için ölçekleyici ve katsayılar
        sc, rg = self.model[1], self.model[-1]
        self.ort, self.olcek, self.kat = sc.mean_, sc.scale_, rg.coef_
        self.taban = float(self.model.predict(pd.DataFrame([self.ort], columns=oz))[0])

        # Uygulanabilirlik
        E = X.to_numpy()
        self.mu = E.mean(axis=0)
        self.kov_inv = np.linalg.pinv(np.cov(E, rowvar=False))
        self.esik = chi2.ppf(0.975, len(oz))
        self.aralik = {k: (self.df[k].min(), self.df[k].max()) for k in ARALIK_KONTROL}

    def hesapla(self, girdi: dict) -> dict:
        satir = turetilmis_hepsi(pd.DataFrame([girdi]), acik=self.kalker)
        x = satir[self.oz].to_numpy()[0]
        tahmin = float(self.model.predict(satir[self.oz])[0])
        dagilim = tahmin + self.artik
        fark = x - self.mu
        d2 = float(fark @ self.kov_inv @ fark)
        disarida = [k for k, (lo, hi) in self.aralik.items()
                    if not (lo <= satir[k].iloc[0] <= hi)]
        katki = self.kat * (x - self.ort) / self.olcek
        return {
            "satir": satir.iloc[0], "tahmin": tahmin,
            "p05": float(np.percentile(dagilim, 5)),
            "p95": float(np.percentile(dagilim, 95)),
            "dagilim": dagilim, "d2": d2, "alan_ici": d2 <= self.esik,
            "disarida": disarida, "katki": dict(zip(self.oz, katki)),
        }


def en197_kontrol(tahmin_28, dayanim_2g, dagilim):
    """Her sınıf için: nokta tahmin sağlıyor mu + 28 g alt sınırı sağlama olasılığı."""
    satirlar = []
    for ad, (min2, min7, min28, max28) in EN197_SINIFLAR.items():
        ok28 = tahmin_28 >= min28 and (max28 is None or tahmin_28 <= max28)
        if min2 is not None:
            ok_erken, not_ = dayanim_2g >= min2, f"2g≥{min2:g}"
        else:
            ok_erken, not_ = None, f"7g≥{min7:g} (tahmin yok)"
        olasilik = 100 * np.mean(dagilim >= min28)
        satirlar.append((ad, ok28, ok_erken, not_, olasilik))
    return satirlar


# ---------------------------------------------------------------------------
# Arayüz
# ---------------------------------------------------------------------------
class Simulator:
    def __init__(self):
        print("Modeller eğitiliyor (birkaç saniye)...")
        self.paketler = {(a, b): ModelPaketi(a, b)
                         for a in (True, False) for b in (True, False)}
        self.medyan = yukle()[[k for k, *_ in KAYDIRICILAR]].median().to_dict()
        self.onayarlar = self._onayarlari_kur()
        self.secili_urun = None
        self._sessiz = False
        self._kur()

    # --- yardımcılar ------------------------------------------------------
    def _onayarlari_kur(self):
        """TDS ürünleri + ölçülmüş Eskişehir numuneleri + veri seti medyanı.

        Her ön ayar: girdi değerleri, karşılaştırma referansı ("beyan" aralığı ya
        da "ölçüm" değerleri) ve eksik girdiler için bir not.
        """
        from cimsa_olcum import yukle_olcumler
        anahtarlar = [k for k, *_ in KAYDIRICILAR]
        oa = {}
        for ad, sen in SENARYOLAR.items():
            g = sen["girdi"]
            oa[ad] = {"girdi": {k: (self.medyan[k] if g.get(k) is None
                                    else float(np.mean(g[k]))) for k in anahtarlar},
                      "ref": ("beyan", sen["beyan_28g"]), "not": ""}
        olc = yukle_olcumler(self.medyan["serbest_CaO"])
        for _, r in olc.iterrows():
            if pd.isna(r["blaine"]):      # Blaine'i olmayan numune (Ateş) atlanır
                continue
            eksik = [k for k in anahtarlar if pd.isna(r[k])]
            if r["serbest_CaO_eksikti"]:
                eksik.append("serbest_CaO")
            girdi = {k: (self.medyan[k] if pd.isna(r[k]) else float(r[k]))
                     for k in anahtarlar}
            olculen = [v for v in (r["dayanim_28g"], r["dayanim_28g_alternatif"])
                       if pd.notna(v)]
            oa["Ölçüm: " + r["ad"]] = {
                "iki_gun_var": pd.notna(r["dayanim_2g"]),
                "girdi": girdi, "ref": ("olcum", olculen) if olculen else None,
                "not": ("medyanla dolduruldu: " + ", ".join(ETIKET.get(e, e) for e in eksik))
                if eksik else ""}
        oa["Veri seti medyanı"] = {"girdi": dict(self.medyan), "ref": None, "not": ""}
        return oa

    def _urun_degerleri(self, ad):
        return dict(self.onayarlar[ad]["girdi"])

    def _girdi(self):
        return {k: s.val for k, s in self.kaydiricilar.items()}

    def _paket(self):
        iki_gun, kalker = self.secenekler.get_status()
        return self.paketler[(iki_gun, kalker)]

    # --- kurulum ----------------------------------------------------------
    def _kur(self):
        self.fig = plt.figure(figsize=(16, 9.2))
        self.fig.canvas.manager.set_window_title("Çimsa CEM I Kalite Simülatörü") \
            if hasattr(self.fig.canvas, "manager") and self.fig.canvas.manager else None
        self.fig.suptitle("Çimsa tipi CEM I – 28 günlük basınç dayanımı simülatörü",
                          fontsize=15, fontweight="bold", x=0.02, ha="left", y=0.985)
        self.fig.text(0.02, 0.945,
                      "Model: Ridge, Zenodo CEM I verisi (278 numune, 20 üretici). "
                      "Çimsa'nın iç verisi değildir. Ön ayarlar: Çimsa teknik veri "
                      "sayfaları ve tez/makalelerdeki ölçülmüş Eskişehir numuneleri.", fontsize=9, color="#555")

        # Kaydırıcılar
        self.kaydiricilar = {}
        bas = self._urun_degerleri("Eskişehir CEM I 42,5 R")
        for i, (k, et, lo, hi, adim) in enumerate(KAYDIRICILAR):
            ax = self.fig.add_axes([0.115, 0.895 - i * 0.047, 0.19, 0.026])
            s = Slider(ax, et, lo, hi, valinit=float(np.clip(bas[k], lo, hi)),
                       valstep=adim, color=MAVI)
            s.label.set_fontsize(9)
            s.valtext.set_fontsize(9)
            if hasattr(s, "vline"):          # başlangıç değeri çizgisini gizle
                s.vline.set_visible(False)
            s.on_changed(lambda _v: self.guncelle())
            self.kaydiricilar[k] = s

        # Ürün ön ayarları
        ax_r = self.fig.add_axes([0.01, 0.015, 0.19, 0.315], facecolor="#f4f6f8")
        ax_r.set_title("Ön ayar (TDS ürünleri ve ölçülmüş numuneler)", fontsize=9.5,
                       loc="left")
        self.urunler = list(self.onayarlar)
        self.radyo = RadioButtons(ax_r, self.urunler, active=0)
        for t in self.radyo.labels:
            t.set_fontsize(7.8)
        self.radyo.on_clicked(self.urun_yukle)
        self.secili_urun = self.urunler[0]

        # Seçenekler
        ax_c = self.fig.add_axes([0.21, 0.13, 0.12, 0.10], facecolor="#f4f6f8")
        ax_c.set_title("Seçenekler", fontsize=10, loc="left")
        self.secenekler = CheckButtons(
            ax_c, ["2 g dayanımı kullan", "Kalker düzeltmesi"], [True, True])
        for t in self.secenekler.labels:
            t.set_fontsize(8.5)
        self.secenekler.on_clicked(lambda _l: self.guncelle())

        # Sağ taraf
        self.ax_sonuc = self.fig.add_axes([0.37, 0.56, 0.30, 0.36])
        self.ax_sinif = self.fig.add_axes([0.69, 0.56, 0.30, 0.36])
        self.ax_dag = self.fig.add_axes([0.40, 0.33, 0.57, 0.17])
        self.ax_faz = self.fig.add_axes([0.40, 0.06, 0.22, 0.19])
        self.ax_katki = self.fig.add_axes([0.75, 0.06, 0.22, 0.19])
        self.guncelle()

    # --- olaylar ----------------------------------------------------------
    def urun_yukle(self, ad):
        self.secili_urun = ad
        degerler = self._urun_degerleri(ad)
        self._sessiz = True
        for k, s in self.kaydiricilar.items():
            s.set_val(float(np.clip(degerler[k], s.valmin, s.valmax)))
        # 2 g dayanımı ölçülmemiş numunede "2 g kullan" seçeneği kapatılır
        iki_gun_var = self.onayarlar[ad].get("iki_gun_var", True)
        if self.secenekler.get_status()[0] != iki_gun_var:
            self.secenekler.set_active(0)
        self._sessiz = False
        self.guncelle()

    def guncelle(self):
        if self._sessiz:
            return
        paket = self._paket()
        girdi = self._girdi()
        r = paket.hesapla(girdi)
        st = r["satir"]
        iki_gun, kalker = self.secenekler.get_status()

        # Sonuç paneli
        ax = self.ax_sonuc
        ax.clear(), ax.axis("off")
        ax.text(0, 1.0, "28 günlük dayanım tahmini", fontsize=11, color="#555",
                va="top")
        ax.text(0, 0.90, f"{r['tahmin']:.1f} MPa", fontsize=30,
                fontweight="bold", color=MAVI, va="top")
        ax.text(0, 0.70, f"%90 tahmin aralığı: {r['p05']:.1f} – {r['p95']:.1f} MPa",
                fontsize=10.5, va="top")
        ax.text(0, 0.63, f"Model: {'faz + 2 g dayanım' if iki_gun else 'faz (kimya + Blaine)'}"
                f"  |  CV hatası (MAE) {paket.mae:.2f} MPa", fontsize=9,
                color="#555", va="top")
        alan_renk = YESIL if r["alan_ici"] and not r["disarida"] else (
            TURUNCU if r["alan_ici"] else KIRMIZI)
        alan_metin = ("Uygulanabilir: girdiler eğitim verisinin içinde"
                      if alan_renk == YESIL else
                      "DİKKAT: bazı girdiler veri aralığı dışında" if alan_renk == TURUNCU
                      else "ALAN DIŞI: tahmin ekstrapolasyon, güvenme")
        ax.text(0, 0.53, "● " + alan_metin, fontsize=10, color=alan_renk,
                fontweight="bold", va="top")
        ek = f"Mahalanobis d² = {r['d2']:.1f} (eşik {paket.esik:.1f})"
        if r["disarida"]:
            ek += "  |  aralık dışı: " + ", ".join(ETIKET.get(o, o) for o in r["disarida"])
        ax.text(0, 0.46, ek, fontsize=8.5, color="#555", va="top")
        mod = (f"LSF {st['LSF']:.3f}   SM {st['SM']:.2f}   AM {st['AM']:.2f}   "
               f"Na₂O-eş {st['Na2Oeq']:.2f} %")
        ax.text(0, 0.35, "Hesaplanan klinker modülleri", fontsize=10,
                fontweight="bold", va="top")
        ax.text(0, 0.28, mod, fontsize=9.5, va="top")
        ax.text(0, 0.19, f"Tahmini kalker katkısı: {st['kalker']:.1f} %"
                + ("" if kalker else "  (düzeltme kapalı)"), fontsize=9.5, va="top")
        oa = self.onayarlar.get(self.secili_urun)
        if oa is not None:
            ref = oa["girdi"]
            degisti = any(abs(girdi[k] - np.clip(ref[k], s.valmin, s.valmax)) > 1e-6
                          for k, s in self.kaydiricilar.items())
            if oa["ref"] is None:
                karsilastirma = "karşılaştırma değeri yok"
            elif oa["ref"][0] == "beyan":
                b = oa["ref"][1]
                karsilastirma = "Çimsa beyanı " + (
                    f"{b[0]:g}" if b[0] == b[1] else f"{b[0]:g}–{b[1]:g}") + " MPa"
            else:
                karsilastirma = "ölçülen 28 g: " + " / ".join(
                    f"{v:g}" for v in oa["ref"][1]) + " MPa"
            ax.text(0, 0.08, f"Ön ayar: {self.secili_urun}  →  {karsilastirma}"
                    + ("   [değerler değiştirildi]" if degisti else ""),
                    fontsize=8.5, color=TURUNCU if degisti else "#555", va="top")
            if oa["not"]:
                ax.text(0, 0.01, "Not: " + oa["not"], fontsize=8, color="#777",
                        va="top")

        # EN 197-1 paneli
        ax = self.ax_sinif
        ax.clear(), ax.axis("off")
        ax.text(0, 1.0, "EN 197-1 dayanım sınıfı kontrolü", fontsize=11,
                fontweight="bold", va="top")
        ax.text(0, 0.90, f"{'Sınıf':8s}{'28 g':>7s}{'Erken':>8s}{'P(28g ≥ alt sınır)':>22s}",
                fontsize=9, family="monospace", va="top", color="#555")
        for i, (ad, ok28, ok_erken, not_, p) in enumerate(
                en197_kontrol(r["tahmin"], girdi["dayanim_2g"], r["dagilim"])):
            y = 0.82 - i * 0.085
            s28 = "✓" if ok28 else "✗"
            serk = "–" if ok_erken is None else ("✓" if ok_erken else "✗")
            renk = YESIL if ok28 and ok_erken is not False else "#333"
            ax.text(0, y, f"{ad:8s}{s28:>6s}{serk:>8s}{p:>16.0f} %", fontsize=9.5,
                    family="monospace", color=renk, va="top")
            ax.text(0.80, y, not_, fontsize=7.5, color="#777", va="top")
        ax.text(0, 0.24, "Erken dayanım kontrolü kaydırıcıdaki 2 g değeriyle yapılır.\n"
                "28 g üst sınır (42,5 için 62,5 MPa) da kontrol edilir.\n"
                "Olasılık, üretici bazlı CV hata dağılımından hesaplanır.",
                fontsize=8, color="#666", va="top")

        # Tahmin dağılımı
        ax = self.ax_dag
        ax.clear()
        ax.hist(r["dagilim"], bins=28, color=MAVI, alpha=0.35, density=True)
        ax.axvspan(r["p05"], r["p95"], color=MAVI, alpha=0.10, label="%90 aralık")
        ax.axvline(r["tahmin"], color=MAVI, lw=2.5, label="Tahmin")
        for s in SINIF_SINIRLARI:
            ax.axvline(s, color=GRI, ls="--", lw=1)
            ax.text(s, ax.get_ylim()[1] * 0.95, f" {s:g}", fontsize=8, color="#666",
                    va="top")
        oa = self.onayarlar.get(self.secili_urun)
        if oa is not None and oa["ref"] is not None:
            if oa["ref"][0] == "beyan":
                b = oa["ref"][1]
                lo, hi = (b[0] - 0.25, b[1] + 0.25) if b[0] == b[1] else b
                ax.axvspan(lo, hi, color=TURUNCU, alpha=0.35, label="Çimsa beyanı")
            else:
                for i, v in enumerate(oa["ref"][1]):
                    ax.axvline(v, color="k", lw=2.2, ls="-" if i == 0 else ":",
                               label="Ölçülen 28 g" if i == 0 else "Ölçülen (2. değer)")
        ax.set_xlim(30, 80)
        ax.set_yticks([])
        ax.set_xlabel("28 günlük dayanım (MPa) — kesikli çizgiler EN 197-1 sınıf sınırları",
                      fontsize=9)
        ax.legend(fontsize=8, frameon=False, loc="upper right")
        for k in ("top", "right", "left"):
            ax.spines[k].set_visible(False)

        # Faz bileşimi
        ax = self.ax_faz
        ax.clear()
        fazlar = ["C3S", "C2S", "C3A", "C4AF"]
        deg = [st[f] for f in fazlar]
        ax.barh([ETIKET[f].split(" ")[0] for f in fazlar][::-1], deg[::-1],
                color=[MAVI, "#5b9bd5", TURUNCU, "#8c564b"][::-1])
        ort = paket.df[fazlar].median().to_numpy()
        ax.scatter(ort[::-1], range(4), marker="|", s=200, color="k",
                   label="CEM I medyanı", zorder=3)
        for i, (v, m) in enumerate(zip(deg[::-1], ort[::-1])):
            ax.text(max(v, m) + 1.5, i, f"{v:.1f}", va="center", fontsize=8.5)
        ax.set_xlim(0, 75)
        ax.set_title("Bogue fazları (%)" + (" – kalker düzeltmeli" if kalker else ""),
                     fontsize=10, loc="left")
        ax.legend(fontsize=7.5, frameon=False, loc="lower right")
        for k in ("top", "right"):
            ax.spines[k].set_visible(False)

        # Katkılar
        ax = self.ax_katki
        ax.clear()
        katki = pd.Series(r["katki"]).sort_values()
        ax.barh([ETIKET.get(k, k).replace(" (%)", "").replace(" (MPa)", "")
                 .replace(" (cm²/g)", "") for k in katki.index], katki.values,
                color=[YESIL if v > 0 else KIRMIZI for v in katki.values])
        ax.axvline(0, color="k", lw=0.8)
        lim = max(4, np.abs(katki.values).max() * 1.15)
        ax.set_xlim(-lim, lim)
        ax.tick_params(axis="y", labelsize=8)
        ax.set_title(f"Ortalama CEM I'e ({paket.taban:.1f} MPa) göre katkı (MPa)",
                     fontsize=10, loc="left")
        for k in ("top", "right"):
            ax.spines[k].set_visible(False)

        self.fig.canvas.draw_idle()


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kaydet", help="pencere açmadan PNG olarak kaydet")
    p.add_argument("--urun", help="kaydederken yüklenecek ürün adı")
    a = p.parse_args()

    sim = Simulator()
    if a.kaydet:
        if a.urun:
            sim.radyo.set_active(sim.urunler.index(a.urun))
        sim.fig.savefig(a.kaydet, dpi=110)
        print(f"Kaydedildi: {a.kaydet}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
