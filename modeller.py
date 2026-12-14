"""Modellerin tanımı ve doğrulanması.

İki tür çapraz doğrulama yapılır:
  * Rastgele 5-katlı: aynı üreticinin numuneleri hem eğitimde hem testte olabilir.
  * Üretici bazlı (GroupKFold): test edilen üreticiyi model hiç görmemiştir.
    Çimsa da veri setinde olmayan bir üretici olduğu için asıl ölçüt budur.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (GroupKFold, KFold, LeaveOneGroupOut,
                                     cross_val_predict)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ayarlar import HEDEF, RASTGELE_TOHUM


def model_sozlugu():
    return {
        "Ridge (doğrusal)": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            RidgeCV(alphas=np.logspace(-2, 3, 30))),
        "Random Forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(n_estimators=400, min_samples_leaf=3,
                                  random_state=RASTGELE_TOHUM, n_jobs=-1)),
        "Gradient Boosting": make_pipeline(
            SimpleImputer(strategy="median"),
            GradientBoostingRegressor(n_estimators=300, learning_rate=0.03,
                                      max_depth=3, subsample=0.8,
                                      random_state=RASTGELE_TOHUM)),
    }


def metrikler(y, tahmin):
    return {
        "MAE (MPa)": mean_absolute_error(y, tahmin),
        "RMSE (MPa)": np.sqrt(mean_squared_error(y, tahmin)),
        "R²": r2_score(y, tahmin),
        "±%10 içinde (%)": 100 * np.mean(np.abs(tahmin - y) / y <= 0.10),
    }


def dogrula(df: pd.DataFrame, ozellikler: list[str]):
    """Her model için iki CV şemasında metrikleri ve CV tahminlerini döndürür."""
    X, y, grup = df[ozellikler], df[HEDEF].to_numpy(), df["uretici"]
    semalar = {
        "rastgele": (KFold(5, shuffle=True, random_state=RASTGELE_TOHUM), None),
        "üretici bazlı": (GroupKFold(5), grup),
    }
    satirlar, tahminler = [], {}
    for ad, model in model_sozlugu().items():
        for sema_adi, (cv, g) in semalar.items():
            p = cross_val_predict(model, X, y, cv=cv, groups=g)
            tahminler[(ad, sema_adi)] = p
            satirlar.append({"model": ad, "doğrulama": sema_adi,
                             **metrikler(y, p)})
    return pd.DataFrame(satirlar), tahminler


def kararlilik(df: pd.DataFrame, ozellikler: list[str], tekrar=10):
    """Üretici bazlı doğrulamanın bölme şansına ne kadar bağlı olduğunu ölçer.

    * LOPO: her üretici sırayla tek başına test edilir (bölme şansı yok).
    * Tekrarlı grup bölmesi: üreticiler `tekrar` kez farklı rastgele 5 gruba
      ayrılır. Her tekrarda bütün modeller aynı bölmeyle sınanır; böylece
      MAE'nin yayılımı ve hangi modelin kaç tekrarda kazandığı görülür.
    """
    X, y, grup = df[ozellikler], df[HEDEF].to_numpy(), df["uretici"]
    modeller_ = model_sozlugu()

    lopo = {ad: mean_absolute_error(
                y, cross_val_predict(m, X, y, cv=LeaveOneGroupOut(), groups=grup))
            for ad, m in modeller_.items()}

    mae = {ad: [] for ad in modeller_}
    for i in range(tekrar):
        cv = GroupKFold(5, shuffle=True, random_state=RASTGELE_TOHUM + i)
        for ad, m in modeller_.items():
            p = cross_val_predict(m, X, y, cv=cv, groups=grup)
            mae[ad].append(mean_absolute_error(y, p))
    mae = pd.DataFrame(mae)
    kazanan = mae.idxmin(axis=1).value_counts()

    return pd.DataFrame([{
        "model": ad,
        "LOPO MAE": lopo[ad],
        "tekrarlı MAE ort.": mae[ad].mean(),
        "tekrarlı MAE std": mae[ad].std(ddof=1),
        "tekrarlı MAE min": mae[ad].min(),
        "tekrarlı MAE max": mae[ad].max(),
        "kazandığı tekrar": f"{int(kazanan.get(ad, 0))}/{tekrar}",
    } for ad in modeller_])


def tam_egit(df, ozellikler, model_adi):
    model = model_sozlugu()[model_adi]
    model.fit(df[ozellikler], df[HEDEF])
    return model


def ridge_katsayilari(model, ozellikler):
    """Standartlaştırılmış Ridge katsayıları: 1 standart sapma artış başına MPa."""
    ridge = model[-1]
    return pd.Series(ridge.coef_, index=ozellikler).sort_values(key=np.abs,
                                                                ascending=False)
