"""
Arızalı uçuş kaydı üretir: STM32'nin seri porttan göndereceği satırların aynısını bir dosyaya yazar.
Model ya da canli.py'deki akış değişmez; bu dosya canli.py'ye "kaydedilmiş uçuş" olarak verilir.

Kullanım:
    python ariza_kaydi_uret.py --ariza 3 --cikti pervane_kaydi.csv
    python ariza_kaydi_uret.py --ariza rastgele --cikti gizli_kayit.csv
    python ariza_kaydi_uret.py --ariza 0 --donma akim_A --cikti donma_kaydi.csv

Arıza kodları:
    0 Normal, 1 Batarya ic direnc artisi, 2 ESC ve motorda termal zorlanma,
    3 Pervane balanssizligi, 4 Faz direnci asimetrisi

Üretilen dosyada etiket YOKTUR, yalnız sensör satırları vardır (modelin canlıda gördüğü şey).
Gerçek arıza ve başlangıç saniyesi ayrı bir <cikti>_cevap.txt dosyasına yazılır;
canli.py'nin çıktısını inceledikten sonra bununla karşılaştırırsınız.

Çalıştırma: canli.py'yi dosya kaynağıyla başlatın:
    python canli.py --kaynak dosya --dosya pervane_kaydi.csv --hiz 50
"""

import argparse
from pathlib import Path

from sanal_sensor import SanalSensor
from veri import KAYIT_DIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ariza", default="rastgele", help="0-4 ya da rastgele")
    ap.add_argument("--sure", type=int, default=600, help="uçuş süresi (s)")
    ap.add_argument("--donma", default=None, help="dondurulacak kanal ya da 'zaman' (F04 testi)")
    ap.add_argument("--donma_s", type=int, default=300, help="donmanın başlayacağı saniye")
    ap.add_argument("--seed", type=int, default=None, help="aynı kaydı tekrar üretmek için sabit sayı")
    ap.add_argument("--cikti", default="ariza_kaydi.csv")
    arg = ap.parse_args()

    sensor = SanalSensor(ariza=arg.ariza, sure_s=arg.sure, donma_kanal=arg.donma,
                         donma_s=arg.donma_s, seed=arg.seed)

    # Yalnız dosya adı verildiyse kayitlar/ klasörüne yaz
    cikti = Path(arg.cikti)
    if cikti.parent == Path("."):
        KAYIT_DIR.mkdir(exist_ok=True)
        cikti = KAYIT_DIR / cikti

    with open(cikti, "w", encoding="utf-8") as f:
        f.write("t_us,sicaklik_C,titresim_g,akim_A,gerilim_V,ses_dB\n")   # başlık; canli.py atlar
        for satir in sensor.satirlar():
            f.write(satir + "\n")

    cevap = cikti.with_name(cikti.stem + "_cevap.txt")
    with open(cevap, "w", encoding="utf-8") as f:
        f.write(sensor.gercek() + "\n")
        if arg.donma:
            f.write(f"Sensor donmasi: {arg.donma}, {arg.donma_s}. saniyede basladi\n")

    print(f"{arg.sure} satir {cikti} dosyasina yazildi.")
    print(f"Cevap anahtari {cevap} dosyasinda (canli.py'yi calistirmadan bakmayin).")


if __name__ == "__main__":
    main()
