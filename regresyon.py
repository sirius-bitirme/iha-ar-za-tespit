"""
ADIM 1 - Sağlıklı davranış regresyonu: r = x - f(c)

Sağlıklı uçuşlarda her sensörün "normalde ne olması gerektiğini" koşullara (c) göre öğrenir.
Gerçek ölçümden bu beklentiyi çıkarınca geriye yalnız beklenmedik kısım, yani artık kalır.

Koşullar (c):
- ucus_suresi_s        : sabit gazda batarya boşalması ve ısınma buna bağlı
- baslangic_sicaklik_C : ortam sıcaklığının yerine geçer

Model neden doğrusal?
Fiziksel olarak gerilim zamanla yaklaşık doğrusal düşer, sıcaklık üstel yaklaşır.
Bu yüzden girdiye t, t² ve birkaç farklı zaman sabitli e^(-t/τ) terimi koyuyoruz.
Model bunların doğru karışımını öğrenir. Doğrusal model hızlıdır, Jetson'da sorunsuz çalışır
ve katsayılarına bakılarak açıklanabilir.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from veri import SENSORLER

TAU_ADAYLARI = [60, 150, 300]


def kosul_matrisi(df):
    t = df["ucus_suresi_s"].values / 600.0           # ölçek: 0-1 civarı
    T0 = df["baslangic_sicaklik_C"].values
    kolonlar = [t, t ** 2, T0]
    for tau in TAU_ADAYLARI:
        e = np.exp(-df["ucus_suresi_s"].values / tau)
        kolonlar += [e, T0 * e]                        # sıcaklık: T = T∞ - (T∞ - T0)·e^(-t/τ)
    return np.column_stack(kolonlar)


class SaglikliRegresyon:
    def __init__(self, alpha=1e-3):
        self.model = Ridge(alpha=alpha)

    def fit(self, df_saglikli):
        self.model.fit(kosul_matrisi(df_saglikli), df_saglikli[SENSORLER].values)
        return self

    def artik(self, df):
        """r = x - f(c). Pozitif artık: ölçüm beklenenden yüksek."""
        beklenen = self.model.predict(kosul_matrisi(df))
        return pd.DataFrame(df[SENSORLER].values - beklenen,
                            columns=[f"r_{k}" for k in SENSORLER], index=df.index)


def oof_artiklar(df_egitim, n_fold=5):
    """
    Eğitim uçuşları için artıkları "oturum dışı" (out-of-fold) üretir.
    Model bir uçuşu eğitimde gördüyse o uçuştaki artıklar olduğundan küçük çıkar
    ve Mahalanobis normal davranışı olduğundan dar sanır. Bunu önlemek için
    her uçuşun artığı, o uçuşu hiç görmemiş bir modelle hesaplanır.
    """
    artiklar = pd.DataFrame(index=df_egitim.index, columns=[f"r_{k}" for k in SENSORLER], dtype=float)
    gkf = GroupKFold(n_splits=n_fold)
    for egit_idx, tahmin_idx in gkf.split(df_egitim, groups=df_egitim["ucus_id"]):
        parca = df_egitim.iloc[egit_idx]
        model = SaglikliRegresyon().fit(parca[parca["saglik"] == 1])
        hedef = df_egitim.iloc[tahmin_idx]
        artiklar.loc[hedef.index] = model.artik(hedef).values
    return artiklar
