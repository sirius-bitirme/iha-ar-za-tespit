# İHA Arıza Tespit Sistemi

İHA aviyonik sistemlerinde yapay zekâ destekli gerçek zamanlı durum izleme ve erken arıza tespiti için bitirme projesi kodu.

Sistem, dronun sensörlerinden saniyede bir gelen ölçümleri okur. Her ölçümde dronun ne kadar sağlıklı olduğunu 0–100 arası bir sağlık indeksiyle (HI) verir. Bir arıza başladığında hangi arıza olduğunu tahmin eder ve alarm üretir.

> **Not:** Henüz gerçek uçuş verisi olmadığı için model, fiziksel ilişkilere göre üretilmiş sentetik (dummy) bir veri setiyle eğitildi. Aşağıdaki sonuçlar akışın doğru kurulduğunu gösterir, gerçek dronda başarıyı göstermez. Gerçek sensör verisi toplandıktan sonra model aynı kodla yeniden eğitilecek.

## İçindekiler

- [Proje yapısı](#proje-yapısı)
- [Kurulum](#kurulum)
- [Hızlı başlangıç](#hızlı-başlangıç)
- [Veri seti](#veri-seti)
- [Model akışı](#model-akışı)
- [Gerçek zamanlı çalışma](#gerçek-zamanlı-çalışma)
- [Sonuçlar](#sonuçlar)
- [Sınırlamalar ve sonraki adımlar](#sınırlamalar-ve-sonraki-adımlar)

## Proje yapısı

```
iha-ariza-tespit/
├── veri/
│   └── iha_ariza_dummy_veri_v4.csv   Eğitim veri seti (51 uçuş, 30.600 satır)
├── ciktilar/                          egit.py çıktıları, ilk çalıştırmada oluşur
├── kayitlar/                          canli.py ve ariza_kaydi_uret.py kayıtları, ilk çalıştırmada oluşur
│
├── dummy_veri_uret.py     Sentetik veri setini üretir
├── veri.py                Veri okuma, uçuş bazlı bölme, pencere öznitelikleri, klasör yolları
├── regresyon.py           Adım 1: Sağlıklı davranış regresyonu
├── saglik_indeksi.py      Adım 2: Mahalanobis mesafesi ve sağlık indeksi
├── siniflandirici.py      Adım 3: Arıza başına Random Forest ve olasılık kalibrasyonu
├── f04_kural.py           Adım 4: Sensör donması kuralı
├── termal.py              Adım 5: Üstel termal model ve sınıra kalan süre
├── alarm.py               Adım 6: Alarm durum makinesi ve kök neden tablosu
├── egit.py                Tüm akışı eğitir ve kilitli test setinde değerlendirir
│
├── canli.py               Gerçek zamanlı izleme (STM32, sanal sensör ya da kayıt dosyası)
├── sanal_sensor.py        Donanım yokken STM32'nin yerine geçen sanal sensör
├── ariza_kaydi_uret.py    Seçilen arızayla etiketsiz bir uçuş kaydı üretir
│
├── requirements.txt
└── README.md
```

## Kurulum

Python 3.10 veya üstü gerekir. Kod Python 3.11 ile denendi.

```bash
git clone <repo-adresi>
cd iha-ariza-tespit
python -m pip install -r requirements.txt
```

Bilgisayarda birden fazla Python kuruluysa `pip` yerine `python -m pip` kullanmak, kütüphanelerin kodu çalıştıracak Python'a kurulmasını sağlar. Windows'ta `python` komutu çalışmazsa `py` yazın.

`pyserial` yalnızca gerçek STM32 kartıyla seri porttan veri okumak için gereklidir. Diğer bütün adımlar onsuz da çalışır.

## Hızlı başlangıç

```bash
# 1. Modeli eğit ve kilitli test setinde değerlendir (yaklaşık 20 saniye)
python egit.py

# 2. Sanal sensörle 10 dakikalık bir uçuşu gerçek zamanlı izle (50 kat hızlı)
python canli.py --kaynak sanal --hiz 50
```

`egit.py` sonuçları ekrana yazar ve `ciktilar/` klasörüne şu dosyaları kaydeder:

| Dosya | İçerik |
|---|---|
| `modeller.joblib` | Eğitilmiş modeller. `canli.py` bunu kullanır |
| `rapor.txt` | Ekrana yazılan değerlendirme raporunun kopyası |
| `test_sonuclari.csv` | Test uçuşlarının her saniyesi için HI, tahmin ve alarm durumu |

Veri seti depoda hazır olarak bulunur. Yeniden üretmek isterseniz `python dummy_veri_uret.py` komutunu çalıştırın. Sabit seed kullanıldığı için her seferinde aynı veri üretilir.

Dosya yolları betiklerin bulunduğu klasöre göre ayarlıdır. Komutlar başka bir klasörden çalıştırılsa da doğru dosyaları bulur.

## Veri seti

### Test koşulları

Uçuşlar sabit gazda ve aynı başlangıç batarya seviyesiyle yapılıyor kabul edildi. Gaz sabit olsa da batarya boşaldıkça gerilim düşer, akım artar ve motor ısınır. Model bu doğal değişimi uçuş süresine bağlı olarak öğrenir.

### Sütunlar

| Sütun | Açıklama |
|---|---|
| `zaman` | Ölçüm zamanı, saniyede bir satır |
| `ucus_id` | Uçuş numarası |
| `sicaklik_C` | Termal kameradan alınan motor yüzey sıcaklığı (°C) |
| `titresim_g` | Titreşim RMS değeri (g) |
| `akim_A` | Batarya hattı akımı (A) |
| `gerilim_V` | Batarya gerilimi, 4S LiPo (V) |
| `ses_dB` | Ses seviyesi (dB) |
| `saglik` | 1: sağlıklı, 0: arızalı |
| `ariza_sinifi` | 0: Normal, 1–4: arıza kodu |
| `ariza_adi` | Arızanın adı |

### Arıza sınıfları

| Kod | Arıza | Sensörlerde görülen değişim |
|---|---|---|
| 1 | Batarya iç direnç artışı | Yük altında gerilim daha çok düşer ve dalgalanır, akım artar |
| 2 | ESC ve motorda termal zorlanma | Sıcaklık daha yüksek bir son değere üstel olarak yaklaşır, akım düzgün artar |
| 3 | Pervane balanssızlığı | Titreşim yaklaşık 3 katına çıkar ve dalgalanır, ses yükselir |
| 4 | Faz direnci asimetrisi | Akımda dalgalanma artar, sıcaklık orta düzeyde, titreşim ve ses hafif artar |

Veri setinde 15 sağlıklı uçuş ve her arıza için 9 uçuş vardır. Arıza uçuşun ortasında başlar ve şiddeti zamanla artar. Arıza başlamadan önceki satırlar Normal olarak etiketlidir, böylece modelin arızayı ne kadar erken yakaladığı ölçülebilir.

Bazı arızalar ortalama değerlerde birbirine benzer. Örneğin termal zorlanma ve faz asimetrisinde sıcaklık birlikte artar. Bu yüzden model yalnızca ortalamaya değil, dalgalanmaya, yani standart sapmaya da bakar.

## Model akışı

Mimari hibrit bir yapıdadır: istatistik (regresyon, Mahalanobis, üstel model), makine öğrenmesi (Random Forest) ve kural (sensör donması).

```
sensör satırı
   │
   ├─► F04 kuralı ─────────── sensör donmuş mu? Donmuşsa GEÇERSİZ
   │
   ├─► Regresyon ─────────── artık r = ölçüm − sağlıklı beklenti
   │        │
   │        ▼
   │   Son 20 s pencere ──── ortalama ve standart sapma
   │        │
   │        ├─► Mahalanobis ──── normalden uzaklık D² → HI (0–100)
   │        └─► Random Forest ── her arıza için olasılık P(F)
   │
   ├─► Üstel termal model ─── sıcaklık sınıra kaç saniye sonra ulaşacak
   │
   ▼
Alarm durum makinesi ─► NORMAL / SARI / KIRMIZI / BİLİNMEYEN / GEÇERSİZ
   │
   ▼
Kök neden tablosu ─► olası risk ve öneri
```

### Adımlar

**1. Sağlıklı davranış regresyonu (`regresyon.py`).** Her sensörün sağlıklı bir uçuşta ne olması gerektiğini; uçuş süresine ve başlangıç sıcaklığına göre öğrenir. Başlangıç sıcaklığı, ortam sıcaklığının yerine kullanılır. Ölçümden bu beklenti çıkarılınca geriye sadece beklenmedik kısım, yani artık kalır. Girdiler fiziğe göre seçildi: gerilimin doğrusal düşüşü için t ve t², ısınmanın üstel davranışı için e^(−t/τ) terimleri kullanılır. Eğitim uçuşlarının artıkları GroupKFold ile, her uçuşu hiç görmemiş bir modelle hesaplanır. Böylece artıklar olduğundan küçük çıkmaz.

**2. Mahalanobis mesafesi ve sağlık indeksi (`saglik_indeksi.py`).** Artık özniteliklerinin sağlıklı veri dağılımından ne kadar uzak olduğunu D² = (r − µ)ᵀ Σ⁻¹ (r − µ) ile ölçer. Kovaryans matrisi, az veride kararlı kalması için Ledoit-Wolf yöntemiyle tahmin edilir. D² logaritmik ölçekte 0–100 arası HI'ye çevrilir:

- Sağlıklı kalibrasyon verisinin %99'u HI = 100'e karşılık gelir.
- En ağır arıza seviyesinin D² medyanı HI = 0'a karşılık gelir.

Bu adım arıza etiketi kullanmaz, yalnız sağlıklı veriyle eğitilir. Bu sayede eğitimde hiç görülmemiş bir arızayı da "normal değil" diye yakalayabilir.

**3. Random Forest (`siniflandirici.py`).** Her arıza için ayrı bir ikili model kurulur. Ham sensör öznitelikleri ve artıklar birlikte girdi olarak verilir. Ham olasılıklar kalibrasyon setinde isotonic regresyonla düzeltilir. Böylece model "%80" dediğinde bu gerçekten yaklaşık %80 anlamına gelir. Her arızanın eşiği de yine kalibrasyon setinde seçilir. Arıza etiketini kullanan tek adım budur.

**4. Sensör donması kuralı (`f04_kural.py`).** Bir kanal 5 saniye boyunca hiç değişmezse ya da zaman damgası ilerlemezse o satır GEÇERSİZ sayılır. Bu kontrol yapay zekâ adımlarından önce çalışır, çünkü donmuş veriyle çalışan bir model anlamsız sonuç üretir.

**5. Üstel termal model (`termal.py`).** Son 180 saniyelik sıcaklığa T(t) = T∞ − A·e^(−t/τ) eğrisi fit edilir. Ardından sıcaklığın sınıra ulaşmasına kalan süre hesaplanır: Δt = τ · ln[(T∞ − T_now) / (T∞ − T_lim)]. Bu model eğitim verisi istemez.

**6. Alarm durum makinesi (`alarm.py`).** Tek bir saniyelik sıçrama alarm üretmesin diye kalıcılık şartı vardır: SARI için 5 saniye, KIRMIZI için 30 saniye. Alarmdan çıkış için de histerezis kullanılır. Mahalanobis bir kapı görevi görür: HI 100 iken Random Forest "arıza" diyemez. Öncelik sırası şöyledir: fiziksel kritik durum > kilit > veri kalitesi > yapay zekâ kararı.

| Durum | Anlamı |
|---|---|
| NORMAL | Sapma yok |
| SARI | Bir arızanın olasılığı kalıcı olarak eşiğin üstünde ya da termal sınıra yaklaşılıyor |
| KIRMIZI | Sıcaklık sınırı aştı ya da arıza 30 saniyedir sürüyor. Kilitlenir |
| BİLİNMEYEN | HI düşük ama bilinen hiçbir arızaya yeterince benzemiyor |
| GEÇERSİZ | Sensör donması var, o anki tahmin yorumlanmaz |

### Değerlendirme kuralları

- Veri satır bazında değil uçuş bazında bölünür: 29 uçuş eğitim, 11 uçuş kalibrasyon, 11 uçuş kilitli test. Aynı uçuşun satırları birbirine çok benzediği için satır bazlı bölme sonucu yapay olarak şişirir.
- Eşikler yalnızca kalibrasyon setinde seçilir. Test setine en sonda bir kez bakılır.
- Az sayıda test uçuşu olduğu için macro F1, uçuş düzeyinde bootstrap ile %95 güven aralığıyla birlikte verilir.

## Gerçek zamanlı çalışma

`canli.py` dosya okumaz. Veriyi satır satır, geldiği anda işler. Son 20 saniyenin ölçümleri bellekte tutulur ve her saniye yukarıdaki akış çalıştırılır. Modelin girdisi yalnızca sensör değerleridir. Arıza olup olmadığı, hangi arıza olduğu ve HI modelin kendi çıkarımıdır.

### Veri kaynakları

```bash
python canli.py --kaynak sanal --hiz 50             # sanal sensör, gizli rastgele arıza
python canli.py --kaynak sanal --ariza 3            # belirli bir arıza (1–4)
python canli.py --kaynak sanal --donma akim_A       # 300. saniyede akım sensörü donar
python canli.py --kaynak seri --port COM3           # gerçek STM32 (Linux: /dev/ttyACM0)
python canli.py --kaynak dosya --dosya pervane_kaydi.csv --hiz 50   # kayıtlı uçuşu oynat
```

Durum değiştiğinde ekrana hemen yazılır. Alarmda olası risk ve öneri de gösterilir. Her uçuş `kayitlar/kayit_<tarih>.csv` dosyasına kaydedilir. Bu dosyada her saniye için ham sensör değerleri, HI, dört arızanın olasılığı ve alarm durumu bulunur.

### Etiketsiz arıza kaydı üretmek

```bash
python ariza_kaydi_uret.py --ariza 3 --cikti pervane_kaydi.csv
python canli.py --kaynak dosya --dosya pervane_kaydi.csv --hiz 50
```

Kayıt dosyasında yalnızca sensör satırları bulunur. Gerçek arıza ve başlangıç saniyesi ayrı bir `pervane_kaydi_cevap.txt` dosyasına yazılır. Böylece modelin çıktısı, cevaba bakmadan önce incelenebilir. Arıza kodları: 0 Normal, 1–4 arıza, `rastgele` gizli.

### STM32 veri biçimi

Kart, seri porttan 115200 baud ile saniyede bir şu satırı göndermelidir:

```
t_us,sicaklik_C,titresim_g,akim_A,gerilim_V,ses_dB
```

`t_us`, kartın mikrosaniye sayacıdır. Zaman damgasının durması bu değerden yakalanır. Sanal sensör de birebir aynı satırı ürettiği için kart bağlandığında kodda değişiklik gerekmez.

## Sonuçlar

Aşağıdaki değerler kilitli test setinden alınmıştır: 11 uçuş, 6.556 satır.

| Ölçüt | Sonuç | Hedef |
|---|---|---|
| Macro F1 | 0,921 | ≥ 0,85 |
| Macro F1 %95 güven aralığı | 0,70 – 0,94 | |
| Recall, arıza sınıfları | 0,80 – 0,91 | ≥ 0,80 |
| Precision, arıza sınıfları | 0,97 – 1,00 | |
| Brier skoru | 0,012 – 0,019 | küçük olması iyi |
| Doğru adla alarm verilen arızalı uçuş | 8 / 8 | |
| Arıza başlangıcından alarma geçen süre | 25 – 76 s | |
| Yanlış alarm | 1,06 saatte 0 olay, %95 üst sınır ≈ 2,8/saat | ≤ 1/saat |
| Termal erken uyarı | Sınırdan 126 ve 146 s önce | |
| Sensör donması tespiti | Kanal 4 s, zaman damgası 1 s | |
| HI ve arıza süresi korelasyonu | Spearman −0,94 | negatif |

Ortalama HI değerleri: sağlıklı satırlarda 100, arızalı satırlarda arızaya göre 25 ile 54 arası. Arıza ilerledikçe HI düzenli olarak düşer.

Öznitelik önemleri fiziksel olarak tutarlıdır:

- Batarya arızasında en belirleyici öznitelik gerilim artığıdır.
- Termal zorlanmada sıcaklık artığıdır.
- Pervane balanssızlığında titreşim ve sestir.
- Faz asimetrisinde sıcaklık, titreşim ve akım dalgalanmasıdır.

## Sınırlamalar ve sonraki adımlar

**Sınırlamalar**

- Sonuçlar dummy veriden elde edildi. Gerçek sensörde gürültü, montaj farkları ve iç içe geçen arızalar nedeniyle başarının düşmesi beklenir. Dummy veriyle eğitilmiş model gerçek veride anlamlı sonuç vermez.
- Mahalanobis kapısı, test setinde görülen bir yanlış alarmdan sonra eklendi. Bu yüzden mevcut test seti artık tam bağımsız sayılmamalı.
- "≤ 1 yanlış alarm/saat" hedefini istatistiksel olarak göstermek için en az 3 saatlik bağımsız sağlıklı test verisi gerekir.
- Random Forest yalnızca eğitimde gördüğü dört arızayı adlandırabilir. Başka bir arıza BİLİNMEYEN olarak raporlanır.
- Veri 1 Hz olduğu için mimaride önerilen 1P bandı ve FFT öznitelikleri yerine kayan pencere ortalaması ve standart sapma kullanıldı.
- Kök neden katmanı şu an yalnızca arıza → risk → öneri tablosundan oluşuyor.

**Sonraki adımlar**

1. Gerçek sensörlerle sağlıklı uçuşlar kaydedilecek, ardından kontrollü arıza senaryoları denenecek.
2. Kayıtlar etiketlenip `python egit.py yeni_veri.csv` komutuyla model yeniden eğitilecek.
3. `termal.py` içindeki `T_LIM` değeri, kullanılan motorun sıcaklık sınırına göre ayarlanacak.
4. Uçuştan uçuşa HI ortalaması izlenerek kalan faydalı ömür tahmini eklenebilir.
