"""
Sanal sensör: donanım hazır olana kadar STM32'nin yerine geçer.

STM32 seri porttan her saniye şu biçimde bir satır gönderecek:
    t_us,sicaklik_C,titresim_g,akim_A,gerilim_V,ses_dB
Sanal sensör de birebir aynı satırı üretir. Böylece canli.py, veri gerçek karttan mı
sanal sensörden mi geliyor bilmez; donanım gelince yalnız kaynak değişir.

Arıza sanal sensörün İÇİNDE saklıdır. Model arızanın ne olduğunu ya da ne zaman
başladığını bilmez, sadece sensör değerlerini görür. Uçuş bitince gerçek arıza
ekrana yazılır, modelin tahminiyle karşılaştırabilirsiniz.
"""

import numpy as np

ARIZA_ADLARI = {
    0: "Normal",
    1: "Batarya ic direnc artisi",
    2: "ESC ve motorda termal zorlanma",
    3: "Pervane balanssizligi",
    4: "Faz direnci asimetrisi",
}


class SanalSensor:
    def __init__(self, ariza="rastgele", sure_s=600, donma_kanal=None, donma_s=300, seed=None):
        self.rng = np.random.default_rng(seed)
        self.sure = sure_s
        self.ariza = int(self.rng.integers(0, 5)) if ariza == "rastgele" else int(ariza)
        self.ariza_baslangic = self.rng.uniform(120, 360)
        self.son_siddet = self.rng.uniform(0.6, 1.0)
        self.us = self.rng.uniform(1.0, 2.0)
        self.ortam = self.rng.uniform(15, 30)
        self.t_us0 = int(self.rng.integers(1_000_000, 50_000_000))   # STM32 açılalı geçen süre
        self.donma_kanal, self.donma_s = donma_kanal, donma_s
        self.donmus = None

    def siddet(self, t):
        if self.ariza == 0 or t < self.ariza_baslangic:
            return 0.0
        ilerleme = (t - self.ariza_baslangic) / (self.sure - self.ariza_baslangic)
        return self.son_siddet * min(ilerleme, 1.0) ** self.us

    def olc(self, t):
        """t. saniyedeki ölçüm: önce sağlıklı fizik, sonra arızanın izi."""
        n = self.rng.normal
        gerilim = 16.6 - 1.4 * t / 600 + n(0, 0.03)
        akim = 200 / gerilim + n(0, 0.25)
        sicaklik = self.ortam + (45 - self.ortam) * (1 - np.exp(-t / 150)) + n(0, 0.3)
        titresim = 0.30 + n(0, 0.02)
        ses = 78 + n(0, 0.6)

        s = self.siddet(t)
        if self.ariza == 1:      # batarya iç direnç: gerilim düşer ve dalgalanır, akım artar
            gerilim += -1.3 * s ** 1.3 + n(0, 0.09) * s
            akim += 1.3 * s
            sicaklik += 1.5 * s
        elif self.ariza == 2:    # termal zorlanma: sıcaklık yüksek bir T∞'a gider, akım artar
            sicaklik += 30 * s
            akim += 1.6 * s
            gerilim -= 0.15 * s
        elif self.ariza == 3:    # pervane balanssızlığı: titreşim ve ses
            titresim += 0.9 * s + n(0, 0.08) * s
            ses += 6 * s
            akim += 0.8 * s
        elif self.ariza == 4:    # faz asimetrisi: akım dalgalanması, ısınma
            akim += 0.6 * s + n(0, 0.9) * s
            titresim += 0.12 * s + n(0, 0.04) * s
            sicaklik += 10 * s
            ses += 2 * s
        return [sicaklik, titresim, akim, gerilim, ses]

    def satirlar(self):
        """STM32'nin göndereceği satırları sırayla üretir (saniyede bir)."""
        kanallar = ["sicaklik_C", "titresim_g", "akim_A", "gerilim_V", "ses_dB"]
        for t in range(self.sure):
            t_us = self.t_us0 + t * 1_000_000 + int(self.rng.integers(-50, 50))
            deger = self.olc(t)
            # İstenirse sensör donması (F04) testi
            if self.donma_kanal and t >= self.donma_s:
                if self.donmus is None:
                    self.donmus = (t_us, list(deger))
                if self.donma_kanal == "zaman":
                    t_us, deger = self.donmus[0], self.donmus[1]
                else:
                    i = kanallar.index(self.donma_kanal)
                    deger[i] = self.donmus[1][i]
            yield f"{t_us},{deger[0]:.2f},{deger[1]:.3f},{deger[2]:.2f},{deger[3]:.3f},{deger[4]:.1f}"

    def gercek(self):
        if self.ariza == 0:
            return "Gercek durum: Normal (arıza yoktu)"
        return f"Gercek durum: {ARIZA_ADLARI[self.ariza]}, {self.ariza_baslangic:.0f}. saniyede basladi"
