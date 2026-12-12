"""
ADIM 0 - Veriyi okumak, uçuş bazlı bölmek, pencere öznitelikleri çıkarmak.

Neden uçuş bazlı bölme?
Aynı uçuşun art arda gelen satırları neredeyse aynıdır. Satırları rastgele bölersek
test setine eğitimde görülen uçuşların kopyaları sızar ve başarı yapay olarak yüksek çıkar.
O yüzden bir uçuşun tüm satırları ya eğitimde, ya kalibrasyonda, ya testte olur.
"""

from pathlib import Path

import numpy as np
import pandas as pd

# Klasör yolları betiğin bulunduğu klasöre göre: hangi klasörden çalıştırılırsa çalıştırılsın doğru yeri bulur.
KOK = Path(__file__).resolve().parent
VERI_YOLU = KOK / "veri" / "iha_ariza_dummy_veri_v4.csv"
CIKTI_DIR = KOK / "ciktilar"       # egit.py çıktıları: modeller, rapor, test sonuçları
KAYIT_DIR = KOK / "kayitlar"       # canli.py uçuş kayıtları ve ariza_kaydi_uret.py dosyaları

SENSORLER = ["sicaklik_C", "titresim_g", "akim_A", "gerilim_V", "ses_dB"]
PENCERE_S = 20          # kayan pencere uzunluğu (veri 1 Hz, yani 20 satır)

ARIZALAR = {
    1: "Batarya ic direnc artisi",
    2: "ESC ve motorda termal zorlanma",
    3: "Pervane balanssizligi",
    4: "Faz direnci asimetrisi",
}


def veri_oku(yol):
    df = pd.read_csv(yol, parse_dates=["zaman"])
    df = df.sort_values(["ucus_id", "zaman"]).reset_index(drop=True)
    # Uçuş başından beri geçen süre (s). Sabit gazda batarya boşalması ve ısınma
    # bu süreye bağlı olduğu için regresyonun ana koşul değişkeni bu.
    df["ucus_suresi_s"] = (df["zaman"] - df.groupby("ucus_id")["zaman"].transform("min")).dt.total_seconds()
    # Uçuşun ilk 5 saniyesindeki sıcaklık ≈ ortam sıcaklığı. Ortam her gün farklı olduğu
    # için bunu da koşul olarak veriyoruz, yoksa soğuk günler "arıza" gibi görünür.
    ilk = df[df["ucus_suresi_s"] < 5].groupby("ucus_id")["sicaklik_C"].mean()
    df["baslangic_sicaklik_C"] = df["ucus_id"].map(ilk)
    return df


def ucus_bazli_bol(df, test_orani=0.2, kal_orani=0.2, seed=0):
    """
    Uçuşları üç gruba ayırır: eğitim, kalibrasyon, kilitli test.
    Her uçuşun "sınıfı" o uçuşta görülen arızadır; her sınıftan orantılı uçuş seçilir
    (tabakalı bölme), böylece her grupta her arızadan örnek olur.
    Kalibrasyon seti: olasılık kalibrasyonu ve eşik seçimi burada yapılır.
    Test seti: en sonda bir kez bakılır. Ona bakıp ayar değiştirirseniz test "yanmış" olur.
    """
    rng = np.random.default_rng(seed)
    ucus_sinif = df.groupby("ucus_id")["ariza_sinifi"].max()
    egitim, kal, test = [], [], []
    for sinif, ucuslar in ucus_sinif.groupby(ucus_sinif):
        ids = rng.permutation(ucuslar.index.values)
        n_test = max(1, round(len(ids) * test_orani))
        n_kal = max(1, round(len(ids) * kal_orani))
        test += list(ids[:n_test])
        kal += list(ids[n_test:n_test + n_kal])
        egitim += list(ids[n_test + n_kal:])
    return sorted(egitim), sorted(kal), sorted(test)


def pencere_oznitelikleri(df, kolonlar, onek):
    """
    Her satır için geçmiş PENCERE_S saniyenin ortalaması ve standart sapması.
    Yalnız geçmişe bakar (nedensel pencere): gerçek zamanda gelecek veri yoktur.
    Ortalama "seviye" değişimini, std ise "dalgalanma" değişimini yakalar.
    Örnek: faz asimetrisi akımın ortalamasını az, std'sini çok artırır.
    """
    g = df.groupby("ucus_id")[kolonlar]
    ort = g.rolling(PENCERE_S, min_periods=5).mean().reset_index(level=0, drop=True)
    std = g.rolling(PENCERE_S, min_periods=5).std().reset_index(level=0, drop=True)
    ort.columns = [f"{onek}{k}_ort" for k in kolonlar]
    std.columns = [f"{onek}{k}_std" for k in kolonlar]
    return pd.concat([ort, std], axis=1)


if __name__ == "__main__":
    # Bu dosya tek başına çalıştırılınca kendini test eder:
    #   python veri.py
    # egit.py bu dosyayı "import" ederek kullanır; o zaman bu blok çalışmaz.
    import sys
    yol = sys.argv[1] if len(sys.argv) > 1 else VERI_YOLU
    df = veri_oku(yol)
    print(f"Okundu: {len(df)} satir, {df['ucus_id'].nunique()} ucus")
    egitim, kal, test = ucus_bazli_bol(df)
    print(f"Bolme: egitim {len(egitim)}, kalibrasyon {len(kal)}, test {len(test)} ucus")
    print("Ortak ucus var mi:", bool(set(egitim) & set(kal) | set(egitim) & set(test) | set(kal) & set(test)))
    oz = pencere_oznitelikleri(df, SENSORLER, "")
    print(f"Pencere oznitelikleri: {oz.shape[1]} kolon")
    print(oz.dropna().head(3).round(3).to_string())
