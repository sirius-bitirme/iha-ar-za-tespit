"""
GERÇEK ZAMANLI İZLEME: sensör verisini kendisi okur, her saniye yorumlar, arıza kararı verir.

Kimse dosya vermez. Program STM32'den (ya da test için sanal sensörden) gelen satırları
tek tek okur ve her satır için aynı akışı çalıştırır:

    satırı çöz -> F04 (donma / zaman) -> regresyon artığı -> son 20 s pencere öznitelikleri
    -> HI (Mahalanobis) + P(F) (Random Forest) -> termal öngörü (10 s'de bir)
    -> alarm durum makinesi -> ekrana yaz + kayıt dosyasına ekle

Kullanım:
    python canli.py --kaynak sanal                      (rastgele, gizli bir arızayla 10 dk uçuş)
    python canli.py --kaynak sanal --ariza 3 --hiz 50   (pervane arızası, 50 kat hızlı)
    python canli.py --kaynak sanal --donma akim_A       (300. saniyede akım sensörü donar)
    python canli.py --kaynak seri --port COM3           (gerçek STM32, Linux'ta /dev/ttyACM0)
    python canli.py --kaynak dosya --dosya pervane_kaydi.csv --hiz 50   (kaydedilmiş uçuşu oynat)

Önce bir kez egit.py çalışmış olmalı (ciktilar/modeller.joblib).

Her uçuş kayitlar/kayit_<tarih>.csv dosyasına kaydedilir: ham sensör verisi + modelin kararları.
Gerçek uçuşlar başladığında bu kayıtlar etiketlenip yeni eğitim verisi olacak.
"""

import argparse
import time
from collections import deque
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

from alarm import KOK_NEDEN, AlarmMakinesi
from f04_kural import DONMA_PENCERE_S, EPS
from termal import PENCERE_W, kalan_sure
from veri import ARIZALAR, CIKTI_DIR, KAYIT_DIR, PENCERE_S, SENSORLER

TERMAL_ADIM_S = 10


class CanliIzleyici:
    def __init__(self, model_yolu=CIKTI_DIR / "modeller.joblib"):
        if not model_yolu.exists():
            raise SystemExit(f"{model_yolu} bulunamadi. Once modeli egitin: python egit.py")
        m = joblib.load(model_yolu)
        self.regresyon, self.hi_model, self.rf = m["regresyon"], m["hi"], m["rf"]
        for rf in self.rf.ham_rf.values():
            rf.n_jobs = 1             # tek örnek için paralellik hızlandırmaz, yavaşlatır
        self.alarm = AlarmMakinesi(self.rf.esikler, self.rf.kodlar)

        # Eğitimdeki öznitelik sırası birebir aynı olmalı
        r = [f"r_{k}" for k in SENSORLER]
        self.kolonlar = ([f"{k}_ort" for k in SENSORLER] + [f"{k}_std" for k in SENSORLER]
                         + [f"{k}_ort" for k in r] + [f"{k}_std" for k in r] + ["ucus_suresi_s"])

        self.ham = deque(maxlen=PENCERE_S)          # son 20 s ham ölçüm
        self.artik = deque(maxlen=PENCERE_S)        # son 20 s artık
        self.son5 = deque(maxlen=DONMA_PENCERE_S)   # donma kontrolü için
        self.t_gecmis, self.T_gecmis = deque(maxlen=PENCERE_W), deque(maxlen=PENCERE_W)
        self.t_us0 = self.son_t_us = None
        self.ilk_sicakliklar = []
        self.termal_sari, self.son_termal = False, -TERMAL_ADIM_S
        self.hatali_satir = 0

    @staticmethod
    def coz(satir):
        """'t_us,sicaklik,titresim,akim,gerilim,ses' satırını sayılara çevirir. Bozuksa None."""
        try:
            parca = satir.strip().split(",")
            if len(parca) != 6:
                return None
            return int(parca[0]), [float(x) for x in parca[1:]]
        except ValueError:
            return None

    def isle(self, satir):
        cozulmus = self.coz(satir)
        if cozulmus is None:                         # eksik / bozuk paket (gerçekte CRC hatası)
            self.hatali_satir += 1
            return None
        t_us, deger = cozulmus

        if self.t_us0 is None:
            self.t_us0 = t_us
        zaman_durdu = self.son_t_us is not None and t_us <= self.son_t_us
        self.son_t_us = max(t_us, self.son_t_us or t_us)
        t = (self.son_t_us - self.t_us0) / 1e6       # uçuş başından beri geçen süre

        # Ortam sıcaklığı yerine ilk 5 saniyenin ortalaması (eğitimdekiyle aynı tanım)
        if t < 5:
            self.ilk_sicakliklar.append(deger[0])
        T0 = float(np.mean(self.ilk_sicakliklar))

        # ADIM 4: donma kontrolü (yapay zekâdan önce)
        self.son5.append(deger)
        dizi = np.array(self.son5)
        kanal_dondu = len(self.son5) == DONMA_PENCERE_S and ((dizi.max(0) - dizi.min(0)) < EPS).any()
        gecersiz = bool(kanal_dondu or zaman_durdu)

        # ADIM 1: regresyon artığı
        satir_df = pd.DataFrame([deger], columns=SENSORLER)
        satir_df["ucus_suresi_s"], satir_df["baslangic_sicaklik_C"] = t, T0
        r = self.regresyon.artik(satir_df).values[0]
        self.ham.append(deger)
        self.artik.append(r)

        sonuc = {"t_s": round(t, 3), **dict(zip(SENSORLER, deger)), "HI": 100.0, "durum": "BASLATILIYOR",
                 "ariza_kodu": 0, **{f"P_{k}": 0.0 for k in self.rf.kodlar}}
        if len(self.ham) < 5:                        # eğitimde de ilk 4 satırın öznitelikleri yoktu
            return sonuc

        # Pencere öznitelikleri (pandas rolling ile aynı: ddof=1)
        h, a = np.array(self.ham), np.array(self.artik)
        x = np.concatenate([h.mean(0), h.std(0, ddof=1), a.mean(0), a.std(0, ddof=1), [t]])
        X = pd.DataFrame([x], columns=self.kolonlar)

        # ADIM 2-3: HI ve arıza olasılıkları
        hi = float(self.hi_model.hi(X[[c for c in self.kolonlar if c.startswith("r_")]])[0])
        p = self.rf.olasiliklar(X)[0]

        # ADIM 5: termal öngörü, 10 saniyede bir
        self.t_gecmis.append(t)
        self.T_gecmis.append(deger[0])
        if t - self.son_termal >= TERMAL_ADIM_S:
            karar, _ = kalan_sure(np.array(self.t_gecmis), np.array(self.T_gecmis))
            self.termal_sari, self.son_termal = (karar == "SARI ongoru"), t

        # ADIM 6: alarm
        durum, kod = self.alarm.adim(p, hi, deger[0], gecersiz, self.termal_sari)
        sonuc.update({"HI": round(hi, 1), "durum": durum, "ariza_kodu": kod,
                      **{f"P_{k}": round(float(pi), 3) for k, pi in zip(self.rf.kodlar, p)}})
        return sonuc


def dosya_bul(ad):
    """Dosya verilen yolda yoksa kayitlar/ klasörüne bakar."""
    from pathlib import Path
    for aday in (Path(ad), KAYIT_DIR / ad):
        if aday.exists():
            return aday
    raise SystemExit(f"{ad} bulunamadi (kayitlar/ klasorune de bakildi).")


def kaynak_ac(arg):
    if arg.kaynak == "sanal":
        from sanal_sensor import SanalSensor
        sensor = SanalSensor(ariza=arg.ariza, sure_s=arg.sure, donma_kanal=arg.donma)
        def satirlar():
            for s in sensor.satirlar():
                time.sleep(1 / arg.hiz)              # gerçekte STM32 saniyede bir gönderir
                yield s
        return satirlar(), sensor

    if arg.kaynak == "dosya":
        # Kaydedilmiş uçuşu oynatır: satırlar sanki STM32'den saniyede bir geliyormuş gibi okunur.
        # Başlık satırı (rakamla başlamayan) atlanır, gerisi seri porttaki satırlarla aynı yoldan işlenir.
        def satirlar():
            with open(dosya_bul(arg.dosya), encoding="utf-8") as f:
                for s in f:
                    if not s[:1].isdigit():
                        continue
                    time.sleep(1 / arg.hiz)
                    yield s
        return satirlar(), None

    import serial                                    # pip install pyserial
    port = serial.Serial(arg.port, arg.baud, timeout=2)
    def satirlar():
        while True:
            yield port.readline().decode("ascii", errors="ignore")
    return satirlar(), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaynak", choices=["sanal", "seri", "dosya"], default="sanal")
    ap.add_argument("--dosya", default=None, help="--kaynak dosya için kayıt dosyası")
    ap.add_argument("--port", default="COM3")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--ariza", default="rastgele", help="sanal sensör: 0-4 ya da rastgele")
    ap.add_argument("--donma", default=None, help="sanal sensör: dondurulacak kanal ya da 'zaman'")
    ap.add_argument("--sure", type=int, default=600)
    ap.add_argument("--hiz", type=float, default=1.0, help="sanal sensör hız çarpanı")
    arg = ap.parse_args()

    izleyici = CanliIzleyici()
    satirlar, sensor = kaynak_ac(arg)
    KAYIT_DIR.mkdir(exist_ok=True)
    kayit_adi = KAYIT_DIR / f"kayit_{datetime.now():%Y%m%d_%H%M%S}.csv"
    kayit = []
    onceki = None
    print(f"Izleme basladi. Kayit dosyasi: {kayit_adi}  (durdurmak icin Ctrl+C)")

    try:
        for satir in satirlar:
            s = izleyici.isle(satir)
            if s is None:
                continue
            kayit.append(s)
            # Durum değişince hemen, değişmezse 30 saniyede bir yaz
            if s["durum"] != onceki or int(s["t_s"]) % 30 == 0:
                ad = ARIZALAR.get(s["ariza_kodu"], "")
                print(f"[{s['t_s']:6.0f} s] {s['durum']:12s} HI {s['HI']:5.1f}  {ad}")
                if s["durum"] in ("SARI", "KIRMIZI") and s["durum"] != onceki and s["ariza_kodu"] in KOK_NEDEN:
                    risk, oneri = KOK_NEDEN[s["ariza_kodu"]]
                    print(f"          olasi risk: {risk}\n          oneri     : {oneri}")
                onceki = s["durum"]
    except KeyboardInterrupt:
        print("Durduruldu.")
    finally:
        pd.DataFrame(kayit).to_csv(kayit_adi, index=False)
        print(f"{len(kayit)} saniyelik kayit {kayit_adi} dosyasina yazildi. Bozuk satir: {izleyici.hatali_satir}")
        if sensor is not None:
            print(sensor.gercek())


if __name__ == "__main__":
    main()
