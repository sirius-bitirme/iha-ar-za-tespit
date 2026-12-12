"""
Ana betik: tüm akışı eğitir, kilitli test setinde bir kez değerlendirir, modelleri kaydeder.

Çalıştırma:  python egit.py              (veri/iha_ariza_dummy_veri_v4.csv ile)
             python egit.py baska.csv    (başka bir etiketli veriyle)

Çıktılar ciktilar/ klasörüne yazılır: modeller.joblib, rapor.txt, test_sonuclari.csv

Akış:
  veri -> F04 kuralı -> regresyon artıkları -> pencere öznitelikleri
       -> Mahalanobis (HI) + Random Forest (P(F)) + üstel termal model
       -> alarm durum makinesi -> kök neden tablosu
"""

import sys

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import brier_score_loss, classification_report, f1_score

from alarm import KOK_NEDEN, ucus_durumlari
from f04_kural import donma_enjekte_et, gecersiz_bayraklari
from regresyon import SaglikliRegresyon, oof_artiklar
from saglik_indeksi import SaglikIndeksi
from siniflandirici import ArizaSiniflandirici
from termal import ucus_boyunca
from veri import (ARIZALAR, CIKTI_DIR, SENSORLER, VERI_YOLU, pencere_oznitelikleri,
                  ucus_bazli_bol, veri_oku)

KODLAR = list(ARIZALAR)
rapor = []


def yaz(*satirlar):
    for s in satirlar:
        print(s)
        rapor.append(str(s))


def oznitelikler(df, artik):
    """Ham ve artık sensörlerin pencere öznitelikleri + uçuş süresi."""
    d = pd.concat([df[["ucus_id"]], artik], axis=1)
    ham = pencere_oznitelikleri(df, SENSORLER, "")
    art = pencere_oznitelikleri(d, list(artik.columns), "")
    return ham, art


def main(yol):
    df = veri_oku(yol)
    egitim_ids, kal_ids, test_ids = ucus_bazli_bol(df)
    parca = {"egitim": df[df.ucus_id.isin(egitim_ids)],
             "kal": df[df.ucus_id.isin(kal_ids)],
             "test": df[df.ucus_id.isin(test_ids)]}
    yaz(f"Ucus sayisi  egitim {len(egitim_ids)}, kalibrasyon {len(kal_ids)}, test {len(test_ids)}")

    # ---- ADIM 1: regresyon artıkları ----
    artik = {"egitim": oof_artiklar(parca["egitim"])}
    regresyon = SaglikliRegresyon().fit(parca["egitim"][parca["egitim"].saglik == 1])
    artik["kal"] = regresyon.artik(parca["kal"])
    artik["test"] = regresyon.artik(parca["test"])

    # ---- Öznitelikler ----
    X, X_art = {}, {}
    for ad in parca:
        ham, art = oznitelikler(parca[ad], artik[ad])
        X_art[ad] = art
        X[ad] = pd.concat([ham, art, parca[ad][["ucus_suresi_s"]]], axis=1)
    gecerli = {ad: X[ad].notna().all(axis=1) for ad in X}          # pencere dolmamış ilk satırlar dışarıda

    # ---- ADIM 2: Mahalanobis / HI ----
    e = parca["egitim"]
    hi_model = SaglikIndeksi().fit(X_art["egitim"][gecerli["egitim"] & (e.saglik == 1)])
    k = parca["kal"]
    agir = (k.saglik == 0) & (k.ucus_suresi_s >= k.ucus_suresi_s.max() - 60)   # arızanın en ağır olduğu son 60 s
    hi_model.kalibre_et(X_art["kal"][gecerli["kal"] & (k.saglik == 1)], X_art["kal"][gecerli["kal"] & agir])
    yaz(f"HI esikleri  q_s = {hi_model.q_s:.1f}, q_k = {hi_model.q_k:.1f}")

    # ---- ADIM 3: Random Forest ----
    rf = ArizaSiniflandirici(KODLAR).fit(X["egitim"][gecerli["egitim"]], e.ariza_sinifi[gecerli["egitim"]])
    rf.kalibre_et(X["kal"][gecerli["kal"]], k.ariza_sinifi[gecerli["kal"]])
    yaz("Esikler (kalibrasyon setinde secildi): " + ", ".join(f"{a}: {t:.2f}" for a, t in rf.esikler.items()))

    # ================= KİLİTLİ TEST: yalnız bir kez =================
    t = parca["test"].copy()
    m = gecerli["test"]
    Xt = X["test"].fillna(0)
    P = rf.olasiliklar(Xt)
    t["HI"] = np.where(m, hi_model.hi(X_art["test"].fillna(0)), 100.0)
    tau = np.array([rf.esikler[a] for a in KODLAR])
    ust = P >= tau
    t["tahmin"] = np.where(ust.any(axis=1), np.array(KODLAR)[np.argmax(P - tau, axis=1)], 0)

    yaz("", "=== Satir bazli siniflandirma (kilitli test) ===")
    yaz(classification_report(t.ariza_sinifi[m], t.tahmin[m], target_names=["Normal"] + list(ARIZALAR.values()),
                              digits=3, zero_division=0))
    for i, a in enumerate(KODLAR):
        yaz(f"Brier {ARIZALAR[a]}: {brier_score_loss((t.ariza_sinifi[m] == a).astype(int), P[m.values, i]):.4f}")

    # Uçuş düzeyinde bootstrap: hangi uçuşların teste düştüğü şansa bağlı, tek sayı yanıltır
    rng = np.random.default_rng(0)
    ids = np.array(test_ids)
    f1ler = []
    for _ in range(500):
        secim = rng.choice(ids, len(ids), replace=True)
        satir = pd.concat([t[m & (t.ucus_id == u)] for u in secim])
        f1ler.append(f1_score(satir.ariza_sinifi, satir.tahmin, average="macro"))
    yaz(f"Macro F1 %95 guven araligi (ucus bootstrap): {np.percentile(f1ler, 2.5):.3f} - {np.percentile(f1ler, 97.5):.3f}")

    # HI: arıza ilerledikçe düşüyor mu?
    yaz("", "=== Saglik indeksi ===")
    yaz(t[m].groupby("ariza_adi").HI.mean().round(1).to_string())
    ar = t[m & (t.saglik == 0)].copy()
    ar["ariza_suresi"] = ar.groupby("ucus_id").cumcount()
    rho = spearmanr(ar.ariza_suresi, ar.HI).statistic
    yaz(f"HI ile arizanin baslangicindan gecen sure arasinda Spearman: {rho:.2f} (negatif olmali)")

    # ---- ADIM 4-6: F04, termal, alarm ----
    bayrak = gecersiz_bayraklari(t)
    t["termal_sari"] = False
    for u, g in t.groupby("ucus_id"):
        for idx, karar, _ in ucus_boyunca(g):
            if karar == "SARI ongoru":
                t.loc[idx, "termal_sari"] = True
    # termal karar 10 s'de bir üretiliyor, araya düşen satırlar bir önceki kararı taşır
    t["termal_sari"] = t.groupby("ucus_id")["termal_sari"].transform(
        lambda s: s.where(s).ffill(limit=9).fillna(False).astype(bool))

    yaz("", "=== Ustel termal model: sinira kac saniye once uyardi ===")
    for u, g in t.groupby("ucus_id"):
        asim = g[g.sicaklik_C >= 60].ucus_suresi_s.min()
        uyari = g[g.termal_sari].ucus_suresi_s.min()
        if np.isfinite(asim):
            yaz(f"Ucus {u:2d}: ilk termal uyari {uyari:.0f}. s, 60 C asimi {asim:.0f}. s -> {asim - uyari:.0f} s erken")

    t["durum"], t["alarm_ariza"] = "NORMAL", 0
    for u, g in t.groupby("ucus_id"):
        i = t.index.get_indexer(g.index)
        d, a = ucus_durumlari(P[i], rf.esikler, g.HI.values, g.sicaklik_C.values,
                              bayrak.loc[g.index, "gecersiz"].values, g.termal_sari.values, KODLAR)
        t.loc[g.index, "durum"], t.loc[g.index, "alarm_ariza"] = d, a

    yaz("", "=== Olay bazli sonuclar (ariza ucuslari) ===")
    for u, g in t.groupby("ucus_id"):
        gercek = g.ariza_sinifi.max()
        alarm = g[g.durum.isin(["SARI", "KIRMIZI"])]
        if gercek == 0:
            continue
        basla = g[g.saglik == 0].ucus_suresi_s.min()
        dogru = alarm[alarm.alarm_ariza == gercek]
        gecikme = dogru.ucus_suresi_s.min() - basla if len(dogru) else np.nan
        risk, oneri = KOK_NEDEN[gercek]
        yaz(f"Ucus {u:2d} {ARIZALAR[gercek]:32s} gecikme: {gecikme:5.0f} s | son durum: {g.durum.iloc[-1]}"
            f" | oneri: {oneri}")

    # Yanlış alarm: sağlıklı satırlarda başlayan alarm olayları / sağlıklı saat
    saglikli = t[t.saglik == 1]
    olay = 0
    for u, g in saglikli.groupby("ucus_id"):
        alarmda = g.durum.isin(["SARI", "KIRMIZI", "BILINMEYEN"]).values
        olay += int(alarmda[0]) + int(((~alarmda[:-1]) & alarmda[1:]).sum())
    saat = len(saglikli) / 3600
    ust_sinir = (3 if olay == 0 else olay + 2 * np.sqrt(olay)) / saat
    yaz("", f"Yanlis alarm: {olay} olay / {saat:.2f} saat saglikli veri, %95 ust sinir yaklasik {ust_sinir:.2f}/saat")

    # ---- F04 replay testi: sağlıklı test uçuşlarında yapay donma ----
    yaz("", "=== F04 sentetik donma testi ===")
    yaz(f"Orijinal test verisinde yanlis GECERSIZ satir: {int(bayrak.gecersiz.sum())}")
    for kanal in SENSORLER + ["zaman"]:
        gecikmeler = []
        saglikli_ucuslar = [u for u, g in t.groupby("ucus_id") if g.ariza_sinifi.max() == 0]
        for u in saglikli_ucuslar:
            kopya, i0 = donma_enjekte_et(t[t.ucus_id == u], kanal, 300)
            b = gecersiz_bayraklari(kopya)
            ilk = b.index[b.gecersiz & (b.index >= i0)]
            gecikmeler.append(kopya.loc[ilk[0], "ucus_suresi_s"] - 300 if len(ilk) else np.nan)
        yaz(f"{kanal:12s} yakalandi {np.isfinite(gecikmeler).sum()}/{len(gecikmeler)}, gecikme {np.nanmean(gecikmeler):.0f} s")

    yaz("", "=== Hangi oznitelik hangi arizada onemli ===")
    for a in KODLAR:
        yaz(f"{ARIZALAR[a]}: {rf.onem(list(X['test'].columns), a)}")

    CIKTI_DIR.mkdir(exist_ok=True)
    joblib.dump({"regresyon": regresyon, "hi": hi_model, "rf": rf}, CIKTI_DIR / "modeller.joblib")
    t.to_csv(CIKTI_DIR / "test_sonuclari.csv", index=False)
    with open(CIKTI_DIR / "rapor.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(rapor))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else VERI_YOLU)
