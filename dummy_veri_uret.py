"""
İHA arıza tespiti için sentetik (dummy) veri seti üretici.

Mantık:
- Her uçuş sabit gaz ve sabit başlangıç batarya seviyesinde yapılır (test kapsamı kararı).
- Uçuşların bir kısmı tamamen sağlıklıdır, diğerlerinde uçuşun ortasında bir arıza başlar
  ve şiddeti zamanla artar (kademeli bozulma). Böylece "erken tespit" çalışılabilir.
- Arıza başlamadan önceki satırlar 0 (Normal) olarak etiketlenir.
- saglik ikili etikettir: 1 = sağlıklı, 0 = arızalı. Sağlık indeksini (HI) model kendisi çıkaracak.

Çalıştırma:  python dummy_veri_uret.py
Çıktı:       veri/iha_ariza_dummy_veri_v4.csv (sabit seed, her seferinde aynı veri)
"""

from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)       # sabit seed: her çalıştırmada aynı veri
ORNEKLEME_HZ = 1                      # saniyede 1 satır
UCUS_SURESI_S = 600                   # her uçuş 10 dakika
UCUS_SAYISI_NORMAL = 15
UCUS_SAYISI_ARIZA = 9                 # her arıza sınıfı için

ARIZA_SINIFLARI = {
    0: "Normal",
    1: "Batarya ic direnc artisi",
    2: "ESC ve motorda termal zorlanma",
    3: "Pervane balanssizligi",
    4: "Faz direnci asimetrisi",
}


def saglikli_sinyaller(t, ortam_sicaklik):
    """Arızasız bir uçuşun 5 sensör sinyali (sabit gaz, sabit başlangıç şarjı)."""
    n = len(t)
    # 4S Li-Po: 16.6 V'tan uçuş boyunca yavaşça düşer
    gerilim = 16.6 - 1.4 * (t / UCUS_SURESI_S) + RNG.normal(0, 0.03, n)
    # Sabit güç çekildiği için gerilim düştükçe akım hafif artar (P = V * I)
    akim = 200 / gerilim + RNG.normal(0, 0.25, n)
    # Termal kamera: motor yüzey sıcaklığı ortamdan ~45 °C'ye üstel yaklaşır
    sicaklik = ortam_sicaklik + (45 - ortam_sicaklik) * (1 - np.exp(-t / 150)) + RNG.normal(0, 0.3, n)
    titresim = 0.30 + RNG.normal(0, 0.02, n)              # g (RMS)
    ses = 78 + RNG.normal(0, 0.6, n)                       # dB(A)
    return sicaklik, titresim, akim, gerilim, ses


def ariza_ekle(sinif, s, t, sicaklik, titresim, akim, gerilim, ses):
    """
    s: 0-1 arası arıza şiddeti dizisi, t: uçuş içi saniye.
    Her arıza hem ortalamada hem de dalgalanmada (std) farklı bir iz bırakır.
    Model ikisini birlikte görürse sınıfları ayırabilir; bu yüzden kayan pencere
    ortalaması yanında kayan standart sapma da öznitelik olarak kullanılmalı.
    """
    n = len(s)
    if sinif == 1:
        # Batarya iç direnç artışı: yük altında gerilim daha çok düşer (V = OCV - I*R).
        # Sabit güçte gerilim düştükçe akım artar. Yük dalgalanmaları R ile büyüdüğü için
        # gerilimde dalgalanma da artar. Termal kamera motora baktığı için sıcaklık az değişir.
        gerilim = gerilim - 1.3 * s ** 1.3 + RNG.normal(0, 0.09, n) * s
        akim = akim + 1.3 * s
        sicaklik = sicaklik + 1.5 * s
    elif sinif == 2:
        # ESC ve motorda termal zorlanma: sıcaklık yeni, yüksek bir T∞'a üstel gider.
        # Sargı direnci sıcaklıkla artar, verim düşer, aynı itki için akım artar.
        # Dalgalanma artmaz: değişim yavaş ve düzgün.
        sicaklik = sicaklik + 30 * s
        akim = akim + 1.6 * s
        gerilim = gerilim - 0.15 * s
    elif sinif == 3:
        # Pervane balanssızlığı: 1P titreşimi büyür, ses yükselir, kayıplar akımı biraz artırır.
        # Titreşim hem ortalamada hem dalgalanmada belirgin artar.
        titresim = titresim + 0.9 * s + RNG.normal(0, 0.08, n) * s
        ses = ses + 6 * s
        akim = akim + 0.8 * s
    elif sinif == 4:
        # Faz direnci asimetrisi: bir faz sargısının direnci yüksek. Faz akımları dengesizleşir,
        # akımda dalgalanma (ripple) ve tork dalgalanması oluşur. O fazda I²R kaybı ısıtır.
        # İz: akım dalgalanması belirgin, titreşim ve ses hafif, sıcaklık orta düzeyde artar.
        akim = akim + 0.6 * s + RNG.normal(0, 0.9, n) * s
        titresim = titresim + 0.12 * s + RNG.normal(0, 0.04, n) * s
        sicaklik = sicaklik + 10 * s
        ses = ses + 2 * s
    return sicaklik, titresim, akim, gerilim, ses


def ucus_uret(ucus_id, sinif, baslangic_zamani):
    t = np.arange(0, UCUS_SURESI_S, 1 / ORNEKLEME_HZ)
    n = len(t)
    ortam = RNG.uniform(15, 30)
    sicaklik, titresim, akim, gerilim, ses = saglikli_sinyaller(t, ortam)

    siddet = np.zeros(n)
    if sinif != 0:
        baslangic = RNG.integers(120, 360)                 # arıza başlangıç saniyesi
        son_siddet = RNG.uniform(0.6, 1.0)                 # uçuş sonunda ulaşılan şiddet
        ilerleme = np.clip((t - baslangic) / (UCUS_SURESI_S - baslangic), 0, 1)
        siddet = son_siddet * ilerleme ** RNG.uniform(1.0, 2.0)   # doğrusal ya da hızlanan bozulma
        sicaklik, titresim, akim, gerilim, ses = ariza_ekle(
            sinif, siddet, t, sicaklik, titresim, akim, gerilim, ses)

    saglik = np.where(siddet > 0, 0, 1)   # 1: sağlıklı, 0: arızalı
    etiket = np.where(siddet > 0, sinif, 0)

    return pd.DataFrame({
        "zaman": baslangic_zamani + pd.to_timedelta(t, unit="s"),
        "ucus_id": ucus_id,
        "sicaklik_C": sicaklik.round(2),
        "titresim_g": titresim.round(3),
        "akim_A": akim.round(2),
        "gerilim_V": gerilim.round(3),
        "ses_dB": ses.round(1),
        "saglik": saglik,
        "ariza_sinifi": etiket,
        "ariza_adi": [ARIZA_SINIFLARI[e] for e in etiket],
    })


def main():
    plan = [0] * UCUS_SAYISI_NORMAL + [k for k in range(1, 5) for _ in range(UCUS_SAYISI_ARIZA)]
    RNG.shuffle(plan)

    parcalar = []
    gun = pd.Timestamp("2026-12-01 09:00:00")
    for i, sinif in enumerate(plan, start=1):
        # Günde 6 uçuş, aralarında ~1 saat
        baslangic = gun + pd.Timedelta(days=(i - 1) // 6, hours=(i - 1) % 6) \
            + pd.Timedelta(minutes=int(RNG.integers(0, 20)))
        parcalar.append(ucus_uret(i, sinif, baslangic))

    df = pd.concat(parcalar, ignore_index=True)
    cikti = Path(__file__).resolve().parent / "veri" / "iha_ariza_dummy_veri_v4.csv"
    cikti.parent.mkdir(exist_ok=True)
    df.to_csv(cikti, index=False)
    print(f"Veri seti yazildi: {cikti}")
    print(df.shape)
    print(df.groupby("ariza_adi")[["sicaklik_C", "titresim_g", "akim_A", "gerilim_V", "ses_dB", "saglik"]]
          .mean().round(2))
    print(df["ariza_adi"].value_counts())


if __name__ == "__main__":
    main()
