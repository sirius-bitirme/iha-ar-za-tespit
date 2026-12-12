"""
ADIM 6 - Alarm durum makinesi ve kök neden tablosu

Modellerin çıktıları (P(F), HI, termal karar, F04 bayrağı) her saniye değişir.
Tek bir sıçrayan değer alarm üretirse operatör sürekli yanlış alarm görür.
Bu yüzden iki kural var:
- Kalıcılık : bir koşul en az N saniye kesintisiz sürmeden durum değişmez.
- Histerezis: alarma girmek için eşik τ, çıkmak için daha düşük bir eşik (0,5·τ) kullanılır,
              böylece eşik çevresinde gidip gelen değer alarmı açıp kapatmaz.

Öncelik sırası: fiziksel kritik > kilit > veri kalitesi (GEÇERSİZ) > yapay zekâ kararı.

Durumlar:
- KIRMIZI    : sıcaklık sınırı aşıldı ya da bilinen arıza uzun süre devam etti. Kilitlenir.
- GEÇERSİZ   : F04 bayrağı var, bu satırda HI ve P(F) yorumlanmaz.
- SARI       : bir arızanın olasılığı eşiğin üstünde kalıcı ya da termal öngörü uyarısı var.
- BİLİNMEYEN : HI düşük ve kalıcı ama hiçbir arıza sınıfı yeterince emin değil.
- NORMAL
"""

import numpy as np

from termal import T_LIM

SARI_KALICILIK_S = 5
KIRMIZI_KALICILIK_S = 30
BILINMEYEN_KALICILIK_S = 10
CIKIS_KALICILIK_S = 10
HI_ESIK = 50
HI_KAPI = 100      # D² > q_s, yani sağlıklı verinin %99'unun dışında
HI_CIKIS = 70

KOK_NEDEN = {
    1: ("Guc hattinda ani gerilim dusumu, beklenmedik guc kesilmesi",
        "Bataryanin ic direncini olc, hucre gerilimlerini ve konnektoru kontrol et"),
    2: ("Motor sargi yalitimi ve ESC omrunun kisalmasi",
        "Sogutmayi, yuk dagilimini ve ESC montajini kontrol et"),
    3: ("Rulman asinmasinin hizlanmasi, baglanti civatalarinin gevsemesi",
        "Pervaneyi balansla ya da degistir, motor montajini kontrol et"),
    4: ("Tork dalgalanmasi, tek fazda asiri isinma, ESC zorlanmasi",
        "Faz direnclerini multimetreyle olc, lehim ve kablo baglantilarini kontrol et"),
}


class AlarmMakinesi:
    """
    Her saniye bir kez adim() çağrılır; o anki durum ve arıza kodunu döndürür.
    Sayaçlar (kalıcılık) ve kilit nesnenin içinde tutulur, böylece gerçek zamanda
    veri tek tek gelirken de çalışır.
    """

    def __init__(self, esikler, kodlar):
        self.kodlar = list(kodlar)
        self.tau = np.array([esikler[k] for k in self.kodlar])
        self.sayac_ust = np.zeros(len(self.kodlar))   # her arıza için eşik üstü süre
        self.sayac_hi = self.sayac_cikis = 0
        self.mevcut, self.kod, self.kilitli = "NORMAL", 0, False

    def adim(self, p, hi, sicaklik, gecersiz, termal_sari):
        if self.kilitli:
            return "KIRMIZI", self.kod
        if sicaklik >= T_LIM:                       # fiziksel kritik (STM32 Katman 0'ın karşılığı)
            self.mevcut, self.kod, self.kilitli = "KIRMIZI", 2, True
            return self.mevcut, self.kod
        if gecersiz:
            return "GECERSIZ", 0

        # Mahalanobis kapısı: veri sağlıklı bölgenin dışında değilse (HI = 100)
        # RF'nin "arıza" demesine izin verilmez. İki bağımsız model aynı anda
        # şüphelenmeden alarm yok: yanlış alarmı en çok bu azaltır.
        tau = self.tau
        ust = (p >= tau) & (hi < HI_KAPI)
        self.sayac_ust = np.where(ust, self.sayac_ust + 1, 0)
        self.sayac_hi = self.sayac_hi + 1 if hi < HI_ESIK else 0
        sakin = (p < 0.5 * tau).all() and hi >= HI_CIKIS and not termal_sari
        self.sayac_cikis = self.sayac_cikis + 1 if sakin else 0

        if self.mevcut == "SARI" and self.sayac_ust.max() >= KIRMIZI_KALICILIK_S:
            self.mevcut, self.kod, self.kilitli = "KIRMIZI", self.kodlar[int(np.argmax(self.sayac_ust))], True
        elif self.sayac_ust.max() >= SARI_KALICILIK_S:
            self.mevcut, self.kod = "SARI", self.kodlar[int(np.argmax(p - tau))]
        elif termal_sari:
            self.mevcut, self.kod = "SARI", 2
        elif self.sayac_hi >= BILINMEYEN_KALICILIK_S and self.mevcut == "NORMAL":
            self.mevcut, self.kod = "BILINMEYEN", 0
        elif self.mevcut != "NORMAL" and self.sayac_cikis >= CIKIS_KALICILIK_S:
            self.mevcut, self.kod = "NORMAL", 0
        return self.mevcut, self.kod


def ucus_durumlari(P, esikler, hi, sicaklik, gecersiz, termal_sari, kodlar):
    """Kayıtlı bir uçuşun tüm satırları için (eğitim/değerlendirme). Aynı makineyi kullanır."""
    makine = AlarmMakinesi(esikler, kodlar)
    sonuc = [makine.adim(P[i], hi[i], sicaklik[i], gecersiz[i], termal_sari[i]) for i in range(len(hi))]
    return [s[0] for s in sonuc], [s[1] for s in sonuc]
