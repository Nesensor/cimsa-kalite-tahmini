"""Çimsa tipi CEM I çimento için 28 günlük dayanım tahmini – ana program.

Kullanım:
    python ana.py                 # ~30 sn
    python ana.py --kararlilik    # + doğrulama kararlılığı analizi, ~3 dk

Bütün sonuçlar 'ciktilar' klasörüne yazılır:
    sonuclar.txt              – okunabilir özet rapor
    model_metrikleri.csv      – tüm model / özellik seti / doğrulama sonuçları
    senaryo_tahminleri.csv    – Çimsa senaryoları için tahmin dağılımları
    uygulanabilirlik_*.csv    – her senaryonun veri setine göre konumu
    *.png                     – grafikler

Yeni bir Çimsa ürünü eklemek için ayarlar.py içindeki SENARYOLAR sözlüğüne
teknik veri sayfasındaki değerleri girmeniz yeterlidir.
"""
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

import dogrulama
import grafikler
import modeller
import senaryo
from ayarlar import (CIKTI_KLASORU, HEDEF, KALKER_TABAN_B,
                     KALKER_TABAN_B_ARALIK, OZELLIK_SETLERI, RASTGELE_TOHUM,
                     SENARYOLAR)
from veri import yukle

pd.set_option("display.width", 140)


def baslik(metin, rapor):
    satir = f"\n{'=' * 78}\n{metin}\n{'=' * 78}"
    print(satir)
    rapor.append(satir)


def yaz(metin, rapor):
    print(metin)
    rapor.append(str(metin))


def main(kararlilik_calistir=False):
    CIKTI_KLASORU.mkdir(exist_ok=True)
    rapor = []
    df = yukle()
    y = df[HEDEF].to_numpy()

    baslik("1) VERİ", rapor)
    yaz(f"Modellemede kullanılan CEM I numunesi: {len(df)} "
        f"({df['uretici'].nunique()} üretici)", rapor)
    yaz(f"28 g dayanım: ortalama {y.mean():.1f}, std {y.std():.1f}, "
        f"aralık {y.min():.1f}–{y.max():.1f} MPa", rapor)
    yaz(f"Serbest CaO eksik olup medyanla doldurulan numune: "
        f"{int(df['serbest_CaO_eksikti'].sum())}", rapor)
    yaz(f"Referans: her zaman ortalamayı tahmin eden 'model' MAE = "
        f"{np.mean(np.abs(y - y.mean())):.2f} MPa", rapor)

    # ------------------------------------------------------------------ 2
    baslik("2) MODEL DOĞRULAMA (5 katlı çapraz doğrulama)", rapor)
    tum_metrik, tum_tahmin = [], {}
    for set_adi, oz in OZELLIK_SETLERI.items():
        m, t = modeller.dogrula(df, oz)
        m.insert(0, "özellik_seti", set_adi)
        tum_metrik.append(m)
        tum_tahmin.update({(set_adi, *k): v for k, v in t.items()})
    metrik = pd.concat(tum_metrik, ignore_index=True)
    metrik.round(3).to_csv(CIKTI_KLASORU / "model_metrikleri.csv", index=False)
    yaz(metrik.round(2).to_string(index=False), rapor)

    # Her set için üretici bazlı CV'de en iyi model
    ub = metrik[metrik["doğrulama"] == "üretici bazlı"]
    en_iyi = ub.loc[ub.groupby("özellik_seti")["MAE (MPa)"].idxmin()]
    en_iyi = dict(zip(en_iyi["özellik_seti"], en_iyi["model"]))
    yaz("\nÜretici bazlı doğrulamada her set için en iyi model:", rapor)
    for s, m in en_iyi.items():
        yaz(f"  {s:12s} -> {m}", rapor)

    grafikler.parite(
        y, {f"{s} – {m}": tum_tahmin[(s, m, "üretici bazlı")]
            for s, m in en_iyi.items()},
        CIKTI_KLASORU / "1_parite_grafigi.png")

    # ----------------------------------------------------------------- 2b
    baslik("2b) DOĞRULAMANIN KARARLILIĞI (üretici bazlı)", rapor)
    if not kararlilik_calistir:
        yaz("Bu çalıştırmada atlandı. Çalıştırmak için: python ana.py --kararlilik\n"
            "(Son sonuçlar: ciktilar/dogrulama_kararliligi.csv)", rapor)
    else:
        yaz("Bölüm 2'deki üretici bazlı sonuç, 20 üreticinin tek bir 5'li "
            "bölmesine dayanır.\nBurada aynı ölçüt bölme şansından arındırılıyor:\n"
            "  LOPO      : her üretici sırayla dışarıda bırakılır (20 kat)\n"
            "  tekrarlı  : üreticiler 10 kez farklı rastgele 5 gruba ayrılır; "
            "modeller her tekrarda aynı bölmeyle sınanır", rapor)
        kararlilik = []
        for set_adi, oz in OZELLIK_SETLERI.items():
            k = modeller.kararlilik(df, oz)
            k.insert(0, "özellik_seti", set_adi)
            kararlilik.append(k)
        kararlilik = pd.concat(kararlilik, ignore_index=True)
        kararlilik.round(3).to_csv(CIKTI_KLASORU / "dogrulama_kararliligi.csv",
                                   index=False)
        yaz(kararlilik.round(2).to_string(index=False), rapor)

    # ------------------------------------------------------------------ 3
    baslik("3) DEĞİŞKENLERİN ETKİSİ (faz seti, tüm veriyle eğitim)", rapor)
    ozB = OZELLIK_SETLERI["B_faz"]
    ridgeB = modeller.tam_egit(df, ozB, "Ridge (doğrusal)")
    gbB = modeller.tam_egit(df, ozB, "Gradient Boosting")
    kats = modeller.ridge_katsayilari(ridgeB, ozB)
    perm = permutation_importance(gbB, df[ozB], y, n_repeats=20,
                                  scoring="neg_mean_absolute_error",
                                  random_state=RASTGELE_TOHUM)
    perm = pd.Series(perm.importances_mean, index=ozB)
    yaz("Ridge katsayıları (1 std. sapma artış başına MPa):", rapor)
    yaz(kats.round(2).to_string(), rapor)
    grafikler.onem(kats, perm, CIKTI_KLASORU / "2_degisken_onemi.png")

    # ------------------------------------------------------------------ 4
    baslik("4) ÇİMSA SENARYOLARI", rapor)
    senaryo_satirlari, haritalar = [], {}
    for ad, sen in SENARYOLAR.items():
        yaz(f"\n--- {ad}  ({sen['kaynak']}) ---", rapor)
        ornek = senaryo.ornekle(sen, df)
        orta = senaryo.orta_nokta(sen, df)
        haritalar[ad] = orta.iloc[0]
        yaz("Hesaplanan orta nokta değerleri: "
            + ", ".join(f"{k}={orta[k].iloc[0]:.2f}"
                        for k in ["LSF", "SM", "AM", "C3S", "C2S", "C3A",
                                  "C4AF", "kalker"]), rapor)

        # Uygulanabilirlik alanı
        kontrol_oz = ["SiO2", "Al2O3", "Fe2O3", "CaO", "MgO", "SO3", "K2O",
                      "Na2O", "LOI", "kalker", "blaine", "LSF", "SM", "C3S",
                      "C2S", "C3A", "C4AF"]
        tablo, ozet = senaryo.uygulanabilirlik(orta, df, kontrol_oz)
        tablo.round(3).to_csv(
            CIKTI_KLASORU / f"uygulanabilirlik_{sen['kisa']}.csv", index=False)
        disarida = tablo[tablo["aralık_dışı"]]["değişken"].tolist()
        yaz(f"Veri aralığı dışında kalan değişkenler: "
            f"{', '.join(disarida) if disarida else 'yok'}", rapor)
        _, ozet_B = senaryo.uygulanabilirlik(orta, df, ozB)
        yaz(f"Mahalanobis d² (faz seti) = {ozet_B['mahalanobis_d2']:.1f} "
            f"(eşik {ozet_B['esik_d2_97.5']:.1f}) -> "
            f"{'ALAN İÇİ' if ozet_B['alan_ici'] else 'ALAN DIŞI'}; "
            f"daha uzak eğitim numunesi oranı: "
            f"%{ozet_B['egitim_verisinde_daha_uzak_oran(%)']:.0f}", rapor)

        # Tahminler
        dagilimlar = {}
        for set_adi, model_adi in en_iyi.items():
            oz = OZELLIK_SETLERI[set_adi]
            model = modeller.tam_egit(df, oz, model_adi)
            artik = y - tum_tahmin[(set_adi, model_adi, "üretici bazlı")]
            d = senaryo.tahmin_dagilimi(model, ornek, oz, artik)
            dagilimlar[set_adi] = d
            nokta = float(model.predict(orta[oz])[0])
            b = sen["beyan_28g"]
            satir = {
                "senaryo": ad, "özellik_seti": set_adi, "model": model_adi,
                "orta_nokta_tahmin": nokta,
                "medyan": np.median(d), "p05": np.percentile(d, 5),
                "p95": np.percentile(d, 95),
                "beyan": f"{b[0]:g}–{b[1]:g}",
                "beyan_ortası_fark": nokta - np.mean(b),
                "P(≥42,5 MPa) %": 100 * np.mean(d >= 42.5),
            }
            senaryo_satirlari.append(satir)
            yaz(f"  {set_adi:12s} {model_adi:18s} orta nokta {nokta:5.1f} MPa | "
                f"%90 aralık {satir['p05']:.1f}–{satir['p95']:.1f} | "
                f"beyan {satir['beyan']} | fark {satir['beyan_ortası_fark']:+.1f}",
                rapor)
        grafikler.senaryo_histogram(
            dagilimlar, sen["beyan_28g"], f"{ad} – tahmin dağılımı",
            CIKTI_KLASORU / f"4_senaryo_{sen['kisa']}.png")

    pd.DataFrame(senaryo_satirlari).round(2).to_csv(
        CIKTI_KLASORU / "senaryo_tahminleri.csv", index=False)
    grafikler.uygulanabilirlik_haritasi(
        df, haritalar, CIKTI_KLASORU / "5_uygulanabilirlik_haritasi.png")

    # ------------------------------------------------------------------ 5
    baslik("5) DUYARLILIK ANALİZİ (Eskişehir orta noktası etrafında)", rapor)
    taban = senaryo.orta_nokta(next(iter(SENARYOLAR.values())), df)
    egriler = {}
    for oz in ["C3S", "C3A", "blaine", "SO3", "K2O", "kalker"]:
        x = np.linspace(df[oz].quantile(0.05), df[oz].quantile(0.95), 40)
        X = pd.concat([taban[ozB]] * len(x), ignore_index=True)
        X[oz] = x
        egriler[oz] = (x, {"Ridge": ridgeB.predict(X),
                           "Gradient Boosting": gbB.predict(X)})
        r = ridgeB.predict(X)
        yaz(f"  {oz:7s}: {x[0]:8.2f} -> {x[-1]:8.2f} arasında Ridge tahmini "
            f"{r[0]:.1f} -> {r[-1]:.1f} MPa ({r[-1] - r[0]:+.1f})", rapor)
    grafikler.duyarlilik(egriler, CIKTI_KLASORU / "3_duyarlilik.png")

    # ------------------------------------------------------------------ 6
    baslik("6) ÇİMSA ÜRÜNLERİNDE DIŞ DOĞRULAMA (Ridge, orta nokta)", rapor)
    tablo, ozet = dogrulama.cimsa_dogrulama(df)
    tablo.round(2).to_csv(CIKTI_KLASORU / "cimsa_dogrulama.csv", index=False)
    genis = tablo.pivot(index="ürün", columns="özellik_seti", values="tahmin")
    genis.insert(0, "beyan", tablo.groupby("ürün")["beyan"].first())
    genis = genis.loc[list(SENARYOLAR)]
    yaz(genis.round(1).to_string(), rapor)
    yaz("\nGri CEM I ürünleri (n=5) özeti:", rapor)
    yaz(ozet.round(2).to_string(index=False), rapor)
    grafikler.cimsa_dogrulama(tablo, CIKTI_KLASORU / "6_cimsa_dogrulama.png")

    # ------------------------------------------------------------------ 7
    baslik("7) KALKER DÜZELTMESİ – KALKERLİ ÇİMENTOLARDA DIŞ TEST", rapor)
    yaz("Model yalnızca CEM I ile eğitildi; CEM II/A-LL ve B-LL numunelerinde "
        "denendi.\nDoğru düzeltme sistematik sapmayı sıfıra yaklaştırmalı.", rapor)
    kt = dogrulama.kalker_testi(
        [KALKER_TABAN_B_ARALIK[0], KALKER_TABAN_B, KALKER_TABAN_B_ARALIK[1]])
    kt.round(2).to_csv(CIKTI_KLASORU / "kalker_testi.csv", index=False)
    yaz(kt.round(2).to_string(index=False), rapor)

    # ------------------------------------------------------------------ 8
    baslik("8) ÖLÇÜLMÜŞ ESKİŞEHİR NUMUNELERİYLE DOĞRULAMA", rapor)
    yaz("Kaynak: eskisehir_olculmus_cimentolar.csv (tezler ve makaleler). "
        "Bu numuneler eğitimde kullanılmadı.\n"
        "Güven: yuksek = Çimsa lab/raporu, orta = bir değeri şüpheli, "
        "dusuk = kontrol amaçlı.", rapor)
    od = dogrulama.olcum_dogrulama([KALKER_TABAN_B, 1.09])
    od.round(2).to_csv(CIKTI_KLASORU / "olcum_dogrulama.csv", index=False)
    ana_b = od[od["b"].astype(str).isin(["–", str(KALKER_TABAN_B)])]
    yaz(ana_b.drop(columns=["b"]).round(1).to_string(index=False), rapor)
    yaz("\nNot: Karakurt 2008'de aynı CEM I için iki 28 g değeri var (45,25 ve "
        "56,09 MPa); model (≈48–50) ikisinin arasında kalıyor.\n"
        "28 g ölçümü olan iki numunenin ikisi de %90 tahmin aralığının içinde. "
        "n = 2 ile sistematik sapma iddia edilemez.", rapor)
    grafikler.olcum_dogrulama(od, CIKTI_KLASORU / "8_olcum_dogrulama.png")

    # ------------------------------------------------------------------ 9
    baslik("9) KALKER TABAN DEĞERİ (b) DUYARLILIĞI VE BİLİNEN BİLEŞİMLER", rapor)
    yaz("b = 0,8: Zenodo CEM II/A-LL testinden (ana değer)\n"
        "b = 1,09: Çimsa 2012 raporundaki toplam katkıdan (%4,8) kalibre", rapor)
    bd = dogrulama.b_duyarliligi(KALKER_TABAN_B, 1.09)
    bd.round(2).to_csv(CIKTI_KLASORU / "b_duyarliligi.csv", index=False)
    yaz(f"\n28 g tahminindeki en büyük fark: {bd['fark'].abs().max():.2f} MPa "
        "→ b seçimi sonucu pratikte değiştirmiyor.", rapor)
    kr = dogrulama.kalker_referans_tablosu([KALKER_TABAN_B, 1.09])
    kr.round(1).to_csv(CIKTI_KLASORU / "kalker_referans.csv", index=False)
    yaz("\nFormülün tahmini kalker oranı ve bilinen bileşim (EPD / Çimsa raporu, "
        "±0,5 puan tolerans):", rapor)
    yaz(kr.round(1).to_string(index=False), rapor)
    yaz("\nMersin'de formül EPD'deki %6–7'nin çok altında kalıyor: düzeltme "
        "fabrikaya özgü; Mersin için güvenilmez.", rapor)

    (CIKTI_KLASORU / "sonuclar.txt").write_text("\n".join(rapor),
                                               encoding="utf-8")
    print(f"\nÇıktılar: {CIKTI_KLASORU}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Tam analiz; çıktılar ciktilar/ klasörüne.")
    p.add_argument("--kararlilik", action="store_true",
                   help="doğrulama kararlılığı analizini de çalıştır (~3 dk)")
    main(kararlilik_calistir=p.parse_args().kararlilik)
