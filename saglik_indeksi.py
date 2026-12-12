"""
ADIM 2 - Mahalanobis mesafesi (Ledoit-Wolf) ve Sağlık İndeksi (HI)

Artık pencere özniteliklerinin (ortalama + std) hepsine birlikte bakıp tek bir
"normalden uzaklık" sayısı üretir: D² = (r - µ)ᵀ Σ⁻¹ (r - µ)
Ökliddan farkı, öznitelikler arasındaki ilişkiyi (kovaryansı) hesaba katmasıdır.

Ledoit-Wolf: az veriyle hesaplanan kovaryans kararsız olur, tersi patlayabilir.
Ledoit-Wolf onu birim matrise doğru biraz çekerek (shrinkage) kararlı hale getirir.

HI dönüşümü (log ölçekte doğrusal):
- D² ≤ q_s  -> HI = 100   (q_s: sağlıklı kalibrasyon verisinin %99'u)
- D² ≥ q_k  -> HI = 0     (q_k: en ağır arıza seviyesinin D² medyanı)
- arası     -> 100 · (1 - (log D² - log q_s) / (log q_k - log q_s))

Bu model hiç arıza etiketi kullanmaz, yalnız sağlıklı veriyle eğitilir.
Bu yüzden eğitimde hiç görmediği bir arızayı da "normal değil" diye yakalayabilir.
"""

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import StandardScaler


class SaglikIndeksi:
    def fit(self, X_saglikli):
        # Öznitelik ölçekleri çok farklı (sıcaklık °C, titreşim g); önce standartlaştırıyoruz.
        self.olcek = StandardScaler().fit(X_saglikli)
        self.lw = LedoitWolf().fit(self.olcek.transform(X_saglikli))
        return self

    def d2(self, X):
        return self.lw.mahalanobis(self.olcek.transform(X))

    def kalibre_et(self, X_saglikli_kal, X_agir_ariza_kal):
        """q_s ve q_k yalnız kalibrasyon setinden seçilir, test setine bakılmaz."""
        self.q_s = np.quantile(self.d2(X_saglikli_kal), 0.99)
        self.q_k = np.median(self.d2(X_agir_ariza_kal))
        return self

    def hi(self, X):
        d2 = self.d2(X)
        oran = (np.log(d2) - np.log(self.q_s)) / (np.log(self.q_k) - np.log(self.q_s))
        return np.clip(100 * (1 - oran), 0, 100)
