"""
ADIM 3 - Random Forest: sapmanın hangi arıza olduğunu söylemek

Her arıza için ayrı bir ikili model kurulur ("F1 var / yok"). Neden tek çok-sınıflı model değil?
- Her arıza kendi eşiğiyle, kendi kalibrasyonuyla ayarlanır.
- İki arıza aynı anda olursa iki model de "var" diyebilir.
- Hiçbiri güvenli değilse "BİLİNMEYEN" durumuna düşmek kolaylaşır.

Girdi: ham sensör pencere öznitelikleri + artık pencere öznitelikleri + uçuş süresi.

Olasılık kalibrasyonu:
RF'nin ham skoru gerçek olasılık değildir (0,8 demek %80 arıza demek olmayabilir).
Kalibrasyon setinde isotonic regresyonla düzeltilir. Sonra eşik (τ) de aynı sette seçilir.
"""

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import f1_score


class ArizaSiniflandirici:
    def __init__(self, ariza_kodlari, n_agac=300, seed=0):
        self.kodlar = list(ariza_kodlari)
        self.n_agac = n_agac
        self.seed = seed
        self.modeller, self.esikler, self.ham_rf = {}, {}, {}

    def fit(self, X_egitim, y_egitim):
        for k in self.kodlar:
            rf = RandomForestClassifier(
                n_estimators=self.n_agac,
                min_samples_leaf=5,                 # tek satıra özel yapraklar olmasın (ezber)
                class_weight="balanced_subsample",  # arızalı satır az, dengelemek için
                n_jobs=-1, random_state=self.seed)
            rf.fit(X_egitim, (y_egitim == k).astype(int))
            self.modeller[k] = rf
            self.ham_rf[k] = rf          # öznitelik önemine bakmak için kalibrasyonsuz hali
        return self

    def kalibre_et(self, X_kal, y_kal):
        for k in self.kodlar:
            hedef = (y_kal == k).astype(int)
            kal = CalibratedClassifierCV(FrozenEstimator(self.modeller[k]), method="isotonic")
            kal.fit(X_kal, hedef)
            self.modeller[k] = kal
            # Eşik: kalibrasyon setinde F1'i en yüksek yapan olasılık
            p = kal.predict_proba(X_kal)[:, 1]
            adaylar = np.linspace(0.2, 0.9, 29)
            f1ler = [f1_score(hedef, p >= e, zero_division=0) for e in adaylar]
            self.esikler[k] = float(adaylar[int(np.argmax(f1ler))])
        return self

    def olasiliklar(self, X):
        """Her arıza için kalibre olasılık: sütunlar self.kodlar sırasında."""
        return np.column_stack([self.modeller[k].predict_proba(X)[:, 1] for k in self.kodlar])

    def onem(self, kolonlar, k, ilk=5):
        """Hangi öznitelik bu arızada en çok işe yarıyor (açıklanabilirlik)."""
        rf = self.ham_rf[k]
        sira = np.argsort(rf.feature_importances_)[::-1][:ilk]
        return [(kolonlar[i], round(float(rf.feature_importances_[i]), 3)) for i in sira]
