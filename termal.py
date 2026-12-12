"""
ADIM 5 - Üstel termal model: sıcaklığın sınıra ne zaman varacağını tahmin etmek

Sabit yükte ısınan motorun sıcaklığı üstel olarak bir son değere (T∞) yaklaşır:
    T(t) = T∞ - A · e^(-t/τ)
Son W saniyelik sıcaklığa bu eğri fit edilir, sonra sınıra (T_lim) kalan süre hesaplanır:
    Δt = τ · ln[(T∞ - T_now) / (T∞ - T_lim)]

Fit nasıl yapılıyor?
τ sabit tutulursa model T∞ ve A'ya göre doğrusaldır, yani en küçük kareler tek adımda çözülür.
Bu yüzden τ için bir aday listesi tarıyoruz, her aday için doğrusal çözüm yapıp hatası en küçük
olanı seçiyoruz. Basit, hızlı ve hiçbir eğitim verisi istemiyor.

Karar sırası (belgedeki akış 4C):
1. Veri yetersiz ya da ısınma eğilimi yok      -> tahmin yok
2. T_now ≥ T_lim                               -> sınır aşıldı (aktif alarm)
3. T∞ ≤ T_lim                                  -> sınıra hiç varmayacak, izlemeye devam
4. Değilse Δt hesapla, Δt < T_uyari ise         -> SARI öngörü
"""

import numpy as np

T_LIM = 60.0          # izin verilen en yüksek motor yüzey sıcaklığı (°C) - gerçek motora göre değişir
T_UYARI = 180.0       # sınıra bundan az süre kaldıysa uyar (s)
PENCERE_W = 180       # fit için kullanılan son kaç saniye
TAU_IZGARA = np.geomspace(20, 2000, 60)


def ustel_fit(t, T):
    """En iyi (T∞, A, τ) ve fit hatasını döndürür."""
    t = t - t[0]
    en_iyi = None
    for tau in TAU_IZGARA:
        X = np.column_stack([np.ones_like(t), -np.exp(-t / tau)])
        katsayi, *_ = np.linalg.lstsq(X, T, rcond=None)
        hata = np.sqrt(np.mean((X @ katsayi - T) ** 2))
        if en_iyi is None or hata < en_iyi[3]:
            en_iyi = (katsayi[0], katsayi[1], tau, hata)
    T_sonsuz, A, tau, hata = en_iyi
    T_now = T_sonsuz - A * np.exp(-t[-1] / tau)       # fit edilmiş (gürültüsü süzülmüş) güncel değer
    return T_sonsuz, A, tau, hata, T_now


def kalan_sure(t, T):
    """Tek bir an için karar ve kalan süre."""
    if len(t) < PENCERE_W:
        return "tahmin yok", np.nan
    T_sonsuz, A, tau, hata, T_now = ustel_fit(t[-PENCERE_W:], T[-PENCERE_W:])
    if A <= 0.5 or hata > 1.5:                        # ısınma yok ya da fit güvenilmez
        return "tahmin yok", np.nan
    if T_now >= T_LIM:
        return "sinir asildi", 0.0
    if T_sonsuz <= T_LIM:
        return "sinira varmayacak", np.inf
    dt = tau * np.log((T_sonsuz - T_now) / (T_sonsuz - T_LIM))
    return ("SARI ongoru" if dt < T_UYARI else "izle"), float(dt)


def ucus_boyunca(df_ucus, adim_s=10):
    """Uçuş boyunca her adim_s saniyede bir termal karar üretir."""
    t = df_ucus["ucus_suresi_s"].values
    T = df_ucus["sicaklik_C"].values
    sonuc = []
    for i in range(PENCERE_W, len(t) + 1, adim_s):
        karar, dt = kalan_sure(t[:i], T[:i])
        sonuc.append((df_ucus.index[i - 1], karar, dt))
    return sonuc
