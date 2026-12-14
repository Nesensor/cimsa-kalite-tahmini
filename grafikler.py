"""Bütün grafikler PNG olarak 'ciktilar' klasörüne kaydedilir."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ayarlar import ETIKET, HEDEF  # noqa: E402

plt.rcParams.update({"figure.dpi": 130, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})
GRI, MAVI, TURUNCU, YESIL = "#9aa0a6", "#1f6fb2", "#e07b24", "#2e8b57"


def parite(y, tahminler: dict, yol):
    """tahminler: {başlık: tahmin dizisi}"""
    n = len(tahminler)
    fig, eksenler = plt.subplots(1, n, figsize=(4.2 * n, 4), sharey=True)
    eksenler = np.atleast_1d(eksenler)
    lo, hi = 33, 77
    for ax, (baslik, p) in zip(eksenler, tahminler.items()):
        ax.scatter(y, p, s=12, alpha=0.6, color=MAVI, edgecolor="none")
        ax.plot([lo, hi], [lo, hi], color="k", lw=0.8)
        ax.fill_between([lo, hi], [lo * 0.9, hi * 0.9], [lo * 1.1, hi * 1.1],
                        color=GRI, alpha=0.2, label="±%10")
        ax.axhspan(51, 53, color=TURUNCU, alpha=0.15,
                   label="Eskişehir beyanı (51–53)")
        mae = np.mean(np.abs(p - y))
        ax.set_title(f"{baslik}\nMAE = {mae:.2f} MPa")
        ax.set_xlim(lo, hi), ax.set_ylim(lo, hi)
        ax.set_xlabel("Ölçülen 28 g dayanım (MPa)")
    eksenler[0].set_ylabel("Tahmin (üretici bazlı CV, MPa)")
    eksenler[0].legend(loc="upper left", frameon=False)
    fig.tight_layout(), fig.savefig(yol), plt.close(fig)


def onem(ridge_kats, perm_onem, yol):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    k = ridge_kats.iloc[::-1]
    a1.barh([ETIKET.get(i, i) for i in k.index], k.values,
            color=[MAVI if v > 0 else TURUNCU for v in k.values])
    a1.axvline(0, color="k", lw=0.6)
    a1.set_title("Ridge katsayıları (faz seti)\n1 std. sapma artış → MPa değişim")
    p = perm_onem.sort_values()
    a2.barh([ETIKET.get(i, i) for i in p.index], p.values, color=MAVI)
    a2.set_title("Gradient Boosting – permütasyon önemi\n(MAE artışı, MPa)")
    fig.tight_layout(), fig.savefig(yol), plt.close(fig)


def duyarlilik(egriler: dict, yol):
    """egriler: {değişken: (x, {model: y})}"""
    n = len(egriler)
    sut = 3
    sat = int(np.ceil(n / sut))
    fig, eksenler = plt.subplots(sat, sut, figsize=(4 * sut, 3 * sat))
    renkler = [MAVI, TURUNCU, YESIL]
    for ax, (oz, (x, modeller)) in zip(eksenler.flat, egriler.items()):
        for (ad, yv), r in zip(modeller.items(), renkler):
            ax.plot(x, yv, color=r, label=ad)
        ax.axhspan(42.5, 62.5, color=GRI, alpha=0.08)
        ax.set_xlabel(ETIKET.get(oz, oz))
        ax.set_ylabel("28 g tahmin (MPa)")
    for ax in list(eksenler.flat)[n:]:
        ax.axis("off")
    eksenler.flat[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Duyarlılık: diğer değişkenler Eskişehir orta noktasında sabit",
                 y=1.0)
    fig.tight_layout(), fig.savefig(yol, bbox_inches="tight"), plt.close(fig)


def senaryo_histogram(dagilimlar: dict, beyan, baslik, yol):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    renkler = [MAVI, TURUNCU, YESIL, GRI]
    for (ad, d), r in zip(dagilimlar.items(), renkler):
        ax.hist(d, bins=60, alpha=0.45, color=r, density=True,
                label=f"{ad}: medyan {np.median(d):.1f} MPa")
    ax.axvspan(beyan[0] - 0.15, beyan[1] + 0.15, color="k", alpha=0.25,
               label=f"Çimsa beyanı ({beyan[0]:g}–{beyan[1]:g} MPa)")
    ax.axvline(42.5, color="red", ls="--", lw=0.8, label="EN 197-1 alt sınır")
    ax.set_xlabel("Tahmin edilen 28 günlük dayanım (MPa)")
    ax.set_yticks([])
    ax.set_title(baslik)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(), fig.savefig(yol), plt.close(fig)


def uygulanabilirlik_haritasi(egitim, noktalar: dict, yol):
    ciftler = [("SM", "LSF"), ("blaine", "C3S"), ("Fe2O3", "K2O")]
    fig, eksenler = plt.subplots(1, 3, figsize=(13, 4))
    isaret = ["*", "P", "X", "s", "^", "D"]
    renk = [TURUNCU, "#c0392b", "#8e44ad", "#16a085", "#2c3e50", YESIL]
    for ax, (x, yk) in zip(eksenler, ciftler):
        sc = ax.scatter(egitim[x], egitim[yk], c=egitim[HEDEF], cmap="viridis",
                        s=10, alpha=0.7)
        for (ad, n), m, r in zip(noktalar.items(), isaret, renk):
            ax.scatter(n[x], n[yk], marker=m, s=160, color=r, edgecolor="k",
                       label=ad, zorder=5)
        ax.set_xlabel(ETIKET.get(x, x)), ax.set_ylabel(ETIKET.get(yk, yk))
    eksenler[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.colorbar(sc, ax=eksenler, label="Ölçülen 28 g dayanım (MPa)",
                 shrink=0.85)
    fig.suptitle("Çimsa ürünleri Zenodo CEM I verisinin neresinde?")
    fig.savefig(yol, bbox_inches="tight"), plt.close(fig)


def cimsa_dogrulama(tablo, yol):
    """Her Çimsa ürünü için beyan aralığı ve üç özellik setinin tahmini."""
    from ayarlar import SENARYOLAR
    urunler = list(SENARYOLAR)
    setler = list(dict.fromkeys(tablo["özellik_seti"]))
    renkler = [MAVI, TURUNCU, YESIL]
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(urunler) + 1.2))
    for i, u in enumerate(urunler):
        b = SENARYOLAR[u]["beyan_28g"]
        lo, hi = (b[0] - 0.3, b[1] + 0.3) if b[0] == b[1] else b
        ax.plot([lo, hi], [i, i], color=GRI, lw=9, alpha=0.6,
                solid_capstyle="butt", label="Çimsa beyanı" if i == 0 else None)
        for j, (s, r) in enumerate(zip(setler, renkler)):
            t = tablo[(tablo["ürün"] == u) & (tablo["özellik_seti"] == s)]
            ax.scatter(t["tahmin"], [i + (j - 1) * 0.18], color=r, s=36,
                       zorder=3, label=s if i == 0 else None)
    ax.set_yticks(range(len(urunler)), urunler)
    ax.invert_yaxis()
    ax.set_xlabel("28 günlük dayanım (MPa)")
    ax.set_title("Çimsa ürünleri: model tahmini ve teknik veri sayfası beyanı")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(), fig.savefig(yol), plt.close(fig)


def olcum_dogrulama(tablo, yol):
    """Ölçülmüş Eskişehir numuneleri: tahmin ± %90 aralık ve ölçülen değer."""
    t = tablo[(tablo["b"].astype(str).isin(["–", "0.8"]))].copy()
    numuneler = list(dict.fromkeys(t["numune"]))
    setler = ["A_oksit", "B_faz", "C_faz_2gun"]
    renk = dict(zip(setler, [MAVI, TURUNCU, YESIL]))
    fig, ax = plt.subplots(figsize=(8.5, 0.75 * len(numuneler) + 1.4))
    for i, n in enumerate(numuneler):
        for j, s in enumerate(setler):
            r = t[(t["numune"] == n) & (t["özellik_seti"] == s)]
            if r.empty:
                continue
            r = r.iloc[0]
            y = i + (j - 1) * 0.2
            ax.errorbar(r["tahmin"], y, xerr=[[r["tahmin"] - r["p05"]],
                                              [r["p95"] - r["tahmin"]]],
                        fmt="o", color=renk[s], ms=5, capsize=2, lw=1,
                        label=s if i == 0 else None)
        r0 = t[t["numune"] == n].iloc[0]
        if pd.notna(r0["ölçülen"]):
            ax.scatter(r0["ölçülen"], i, marker="*", s=220, color="k", zorder=5,
                       label="Ölçülen 28 g" if i == 0 else None)
        if pd.notna(r0["ölçülen_alt"]):
            ax.scatter(r0["ölçülen_alt"], i, marker="*", s=220, facecolor="white",
                       edgecolor="k", zorder=5, label="Ölçülen (tezdeki 2. değer)")
    ax.set_yticks(range(len(numuneler)),
                  [f"{n}  [{t[t['numune'] == n]['güven'].iloc[0]}]" for n in numuneler])
    ax.invert_yaxis()
    ax.set_xlabel("28 günlük dayanım (MPa) — çubuklar %90 tahmin aralığı")
    ax.set_title("Ölçülmüş Eskişehir CEM I numuneleri: model tahmini ve ölçüm")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout(), fig.savefig(yol, bbox_inches="tight"), plt.close(fig)
