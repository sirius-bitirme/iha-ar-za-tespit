"""
ADIM 4 - F04 sensör donması: model değil kural

Donmuş sensör matematiksel olarak tanımlıdır, öğrenilecek bir şey yoktur:
- Kanal donması : son N saniyede değer hiç değişmemiş (std ≈ 0)
- Zaman durması : zaman damgası ilerlememiş (Δzaman ≤ 0)
Biri doğruysa o satır GEÇERSİZ olur ve HI / P(F) hesaplanmaz.
Bu adım yapay zekâdan ÖNCE çalışır, çünkü donmuş veriyle çalışan model saçma sonuç üretir.

Gerçek donma uçuşta bilerek oluşturulmaz. Test, kaydın kopyasında yapay donma
yaratılarak (sentetik replay) yapılır: donma_enjekte_et() bunu yapar.
"""

import numpy as np
import pandas as pd

from veri import SENSORLER

DONMA_PENCERE_S = 5
EPS = 1e-9


def gecersiz_bayraklari(df):
    """Her satır ve kanal için donma bayrağı + zaman durması bayrağı."""
    g = df.groupby("ucus_id")
    # std yerine (max - min) kullanıyoruz: pandas'ın kayan std hesabı büyük değerlerde
    # (ör. 15 V) sayısal olarak tam sıfır çıkmayabiliyor; max ve min ise kesin.
    pencere = g[SENSORLER].rolling(DONMA_PENCERE_S, min_periods=DONMA_PENCERE_S)
    aralik = (pencere.max() - pencere.min()).reset_index(level=0, drop=True)
    bayrak = (aralik < EPS).fillna(False)
    bayrak.columns = [f"dondu_{k}" for k in SENSORLER]
    dt = g["zaman"].diff().dt.total_seconds()
    bayrak["zaman_durdu"] = (dt <= 0).fillna(False)
    bayrak["gecersiz"] = bayrak.any(axis=1)
    return bayrak


def donma_enjekte_et(df_ucus, kanal, baslangic_s):
    """
    Bir uçuşun kopyasında, verilen andan itibaren bir kanalı dondurur.
    kanal == "zaman": STM32 yeni paket göndermiyor, son satır tekrar ediyor.
    """
    d = df_ucus.copy()
    i0 = d.index[d["ucus_suresi_s"] >= baslangic_s][0]
    if kanal == "zaman":
        d.loc[i0:, SENSORLER + ["zaman"]] = d.loc[i0, SENSORLER + ["zaman"]].values
        d["zaman"] = pd.to_datetime(d["zaman"])
    else:
        d.loc[i0:, kanal] = d.loc[i0, kanal]
    return d, i0
