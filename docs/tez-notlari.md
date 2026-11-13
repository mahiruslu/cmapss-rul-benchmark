# Tez Notları: Bulgular, Rakamlar ve Yazım Malzemesi

Bu dosya, kod geliştirilirken ortaya çıkan ve tez metnine girecek her bulgunun tek toplama yeridir.
Her madde hangi tez bölümüne ait olduğunu, rakamı, rakamın nasıl yeniden üretileceğini ve
durumunu (**kesin** = veriyle doğrulandı / **ön sonuç** = tek tohum, HPO yok) içerir.

- Teknik gerekçeler ve kararların İngilizce kaydı: `docs/decisions.md`
- Deney kayıtları: MLflow (`uv run mlflow ui`, deney adı `baseline`)
- Son güncelleme: 13.11.2026 (İP-4: HPO + nihai sonuçlar, A6)
- Tez taslağı (Word): `~/Docs/YL/TEZ/MuammerMahirUslu_248273001013_Tez_Taslak.docx`
- İP raporu: iCloud `Docs/YL/TEZ/IP1-4_Ilerleme_Raporu.docx` (üretici: `tools/build_ip_report.py`); literatür tablosu `IP1_Literatur_Ozet_Tablosu.xlsx`

---

## 1. Materyal ve Yöntem bölümü için

### 1.1 Veri seti (kesin)

C-MAPSS, NASA PCoE veri deposundan indirildi
(`phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip`).
12 dosyanın SHA-256 özetleri `scripts/download_data.py` içinde sabit; indirme betiği bunları
doğruluyor. **Kaynakçadaki `c3.ndc.nasa.gov/dashlink/...` adresi güncel değil, değiştirilmeli.**

| Alt veri seti | Çalışma koşulu | Arıza modu | Eğitim motoru | Test motoru | Eğitim uzunluğu (min–max) | En kısa test motoru | Test < 30 çevrim | Test < 50 çevrim |
|---|---|---|---|---|---|---|---|---|
| FD001 | 1 | 1 | 100 | 100 | 128–362 | 31 | 0 | 7 |
| FD002 | 6 | 1 | 260 | 259 | 128–378 | 21 | 6 | 24 |
| FD003 | 1 | 2 | 100 | 100 | 145–525 | 38 | 0 | 3 |
| FD004 | 6 | 2 | 249 | 248 | 128–543 | 19 | 11 | 20 |

### 1.2 Sensör seçimi (kesin)

Öneride verilen 14 sensörlük liste (1, 5, 6, 10, 16, 18, 19 elenir) **dört alt veri setinde de
geçerli**, ama gerekçesi alt veri setine göre farklı:

- FD001/FD003'te bu sensörler zaten neredeyse sabit (std < 1e-3). Tek istisna FD003'te s6 ve s10:
  küresel ölçekte tam sabit değiller. Tüm alt veri setlerinde aynı öznitelik kümesini korumak
  için bunlar da eleniyor.
- FD002/FD004'te küresel ölçekte **hiçbir sensör sabit değil**, çünkü değerleri çalışma koşuluyla
  değişiyor. Ancak her çalışma koşulunun **içinde** aynı yedi sensör neredeyse sabit. En yüksek
  koşul içi std değerleri: s1/s5/s18/s19 = 0; s6 ≤ 0.023; s10 ≤ 0.007; s16 ≤ 0.004.
- Tezde vurgulanabilecek nokta: literatürdeki "sabit sensör" listesi aslında tek koşullu alt veri
  setlerinden türetilmiş. Çok koşullu setlere doğrudan uygulanması ancak koşula göre
  normalizasyonla birlikte anlamlı hâle geliyor.

Model girdisi: **14 sensör** (karar 02.11.2026). Operasyonel ayarlar girdi değil; FD002/FD004'te yalnızca çalışma koşulunu bulmak için kullanılıyor. İP-3 baseline'ı 17 öznitelikle koşulmuştu (results/baseline/); 14 öznitelikli referans grid: results/baseline_14feat/.

### 1.3 Normalizasyon (kesin, öneriden sapma)

- **Koşula göre Z-skor:** üç operasyonel ayar üzerinde KMeans (k = 6) ile çalışma koşulları
  belirleniyor. Her koşul için ortalama ve std yalnızca eğitim motorlarından hesaplanıyor.
  FD001/FD003'te k = 1, yani bu adım düz küresel Z-skora dönüşüyor. Operasyonel ayarlar küresel
  Z-skorla ölçekleniyor.
- **Öneriden sapma:** öneride bu yöntem yalnızca İP-5 için "B planı" olarak geçiyordu. Sonradan
  eklenmesi tüm deneylerin yeniden koşulması demek olacağı için standart hatta alındı. Yedi
  mimarinin hepsine aynı şekilde uygulandığı için karşılaştırmanın adilliği bozulmuyor.
  **Danışmana/jüriye açıklanması gerekiyor.**
- Normalizasyon sonrası validation/test verilerinde sensör std değeri dört alt veri setinde de
  0.83–0.95 aralığında.
- Sızıntı kontrolü: normalizasyon istatistiklerinin yalnızca eğitim verisinden geldiği birim
  testle doğrulanıyor (`tests/test_data.py::test_normalizer_uses_train_only`).

### 1.4 Pencereleme ve kısa test motorları (kesin, öneriden sapma)

- Pencere W = 30, kaydırma adımı 1. Eğitim ve validation için her motorun tüm tam pencereleri,
  test için her motorun son penceresi kullanılıyor.
- **Sorun:** FD002'de 6, FD004'te 11 test motoru 30 çevrimden kısa (bkz. Tablo 1.1).
- **Çözüm:** kısa motorlar, gözlenen ilk satırları tekrarlanarak soldan dolduruluyor (edge
  padding). Böylece W tüm alt veri setlerinde aynı kalıyor. Eğitimde dolduruma gerek yok, çünkü en
  kısa eğitim motoru 128 çevrim.
- Duyarlılık analizinde W = 50 seçildiğinde FD002'de 24, FD004'te 20 motor doldurulacak. Bu
  sayıların sonuç tablosunun yanında verilmesi gerekiyor.

### 1.5 RUL etiketleme ve test hedefi (kesin)

- **Eğitim etiketleri:** parçalı-doğrusal, RUL_early = 125 (min(T − t, 125)).
- **Test hedefi:** RUL_FD00x.txt dosyasındaki resmi, **kırpılmamış** gerçek RUL. Ana sonuçların
  hepsi buna göre raporlanıyor.
- 125'te kırpılmış test hedefiyle hesaplanan metrikler yalnızca literatürle karşılaştırma için
  ikincil olarak tutuluyor. Literatürdeki çalışmaların önemli bir kısmı test hedefini de kırpıyor
  ve bu, RMSE'yi özellikle FD002/FD004'te ciddi biçimde düşürüyor (bkz. 2.3). Literatür
  karşılaştırma tablosunda her çalışmanın hangi konvansiyonu kullandığını belirten bir sütun
  olmalı.

### 1.6 Veri bölme (kesin)

Bölme motor bazlı yapılıyor: eğitim motorlarının %20'si validation'a ayrılıyor, bölme tohumu 0.
Bölmeler `configs/splits/` altında sabit ve tüm mimariler ile tüm eğitim tohumları için ortak.

| Alt veri seti | Eğitim / val motoru | Eğitim penceresi | Val penceresi | Test örneği |
|---|---|---|---|---|
| FD001 | 80 / 20 | 13,980 | 3,751 | 100 |
| FD002 | 208 / 52 | 36,780 | 9,439 | 259 |
| FD003 | 80 / 20 | 17,273 | 4,547 | 100 |
| FD004 | 199 / 50 | 43,064 | 10,964 | 248 |

Pencereler rastgele değil motor bazında bölündüğü için aynı motorun pencereleri hem eğitim hem
validation setine düşemiyor. Bu da birim testle doğrulanıyor.

### 1.7 Değerlendirme metrikleri (kesin)

- RMSE, MAE, R² ve PHM08 asimetrik Skor. Skorda d = tahmin − gerçek; d < 0 ise exp(−d/13) − 1,
  d ≥ 0 ise exp(d/10) − 1. Yani geç tahmin daha ağır cezalandırılıyor (Saxena vd., 2008).
- Skor bir toplam olduğu için test motoru sayısıyla büyüyor (100/259/100/248). Bu yüzden
  yalnızca aynı alt veri seti içinde karşılaştırılmalı. Bunun yanında motor başına ortalama skor
  da raporlanıyor.
- Hesaplama maliyeti: eğitilebilir parametre sayısı, eğitim süresi ve **CPU'da, batch = 1 ile,
  ısınma sonrası medyan çıkarım gecikmesi**. Bu ölçüm, Edge Computing iddiasını (AS2) destekliyor.
- Early stopping ve HPO, validation setinin tüm pencereleri üzerinden RMSE kullanıyor. Test
  değerlendirmesi ise yalnızca her motorun son penceresi üzerinden yapılıyor.

### 1.8 Eğitim protokolü (kesin)

Tüm mimariler için ortak: Adam optimizasyonu, MSE kaybı, en fazla 100 epoch, validation RMSE
üzerinden patience 15 ile erken durdurma ve en iyi epoch ağırlıklarının geri yüklenmesi. L2
düzenlileştirme, Adam'ın weight_decay parametresiyle uygulanıyor. Deneyler Apple Silicon (MPS)
üzerinde geliştirildi; HPO için CUDA GPU planlanıyor.

---

## 2. Bulgular bölümü için (ön sonuçlar)

> Buradaki tüm rakamlar **tek tohum (0), HPO yok, varsayılan LSTM** ile elde edildi. Nihai sonuç
> değiller; yöntemin çalıştığını ve ablasyonun gerekçesini göstermek için tutuluyorlar.
> Varsayılan LSTM: 2 katman × 64 gizli birim, dropout 0.2, 56,641 parametre; lr 1e-3, batch 256.
> Yeniden üretmek için: `uv run python scripts/train_baseline.py --model lstm --subset FD001 --seed 0`

### 2.1 Baseline

| Alt veri seti | Koşula göre norm. | Val RMSE | **Test RMSE (resmi)** | Test RMSE (125'te kırpılmış) | Skor (resmi) | Eğitim süresi | CPU gecikmesi |
|---|---|---|---|---|---|---|---|
| FD001 | – (k = 1) | 13.89 | **15.66** | 14.55 | 436 | 12.6 s | 0.36 ms |
| FD004 | evet (k = 6) | 14.92 | **26.78** | 14.87 | 4,685 | 30.2 s | 0.37 ms |

FD001 sonucu literatürde beklenen aralıkta; bu, veri hattının doğru çalıştığını gösteriyor.

### 2.2 Ablasyon A1: Koşula göre normalizasyonun etkisi (FD004)

| Normalizasyon | Val RMSE | Test RMSE (resmi) | Test RMSE (kırpılmış) | Skor (resmi) |
|---|---|---|---|---|
| Koşula göre (k = 6) | 14.92 | **26.78** | **14.87** | **4,685** |
| Küresel (k = 1) | 17.69 | 30.28 | 19.43 | 8,601 |
| **Fark** | −2.77 | **−3.50** | **−4.56** | **−%46** |

- Aynı model, aynı hiperparametreler ve aynı tohumla, **yalnızca bir ön işleme kararı** FD004
  test RMSE'sini 3.5 puan (resmi hedef) ya da 4.6 puan (kırpılmış hedef) değiştiriyor. Skor
  neredeyse yarıya iniyor.
- Karşılaştırma için: literatürde FD004'te mimariler arası farklar çoğu zaman bu büyüklükte ya da
  daha küçük raporlanıyor. **Tartışma bölümünde kaynaklı olarak doğrulanmalı.**
- Sızıntı kontrolü: validation RMSE (test verisine hiç dokunmayan, ayrılmış eğitim motorları) test
  RMSE ile tutarlı. Koşula göre normalizasyonun istatistikleri yalnızca eğitim motorlarından
  hesaplanıyor. İyileşme sızıntıdan değil ön işlemeden geliyor.

### 2.3 Test hedefini kırpmanın etkisi

| Alt veri seti | Resmi hedef | 125'te kırpılmış hedef | Fark |
|---|---|---|---|
| FD001 | 15.66 | 14.55 | 1.1 |
| FD004 | 26.78 | 14.87 | **11.9** |

- FD004'te test motorlarının önemli bir kısmının gerçek RUL değeri 125'in üzerinde. Kırpma bu
  motorlarda hatayı yapay olarak sıfırlıyor. Aynı tahminler, yalnızca değerlendirme konvansiyonu
  değiştirilerek **11.9 RMSE puanı daha iyi** görünebiliyor.
- Literatürdeki FD004 sonuçlarının doğrudan karşılaştırılamamasının somut bir örneği bu. Tezin
  "metodolojik kontaminasyon" argümanı için güçlü bir kanıt.

### 2.4 Yedi mimarinin varsayılan ayarlarla FD001 sonuçları

> Varsayılan hiperparametreler (HPO yok), tohum 0. **Bu tablo mimari sıralaması değildir.**
> Varsayılan ayarlar her mimari için eşit derecede iyi değil; adil karşılaştırmayı eşit bütçeli
> HPO sağlayacak. Tabloda yalnızca yöntemin yedi mimaride de çalıştığı gösteriliyor.

| Mimari | Parametre | Val RMSE | Test RMSE (resmi) | Test RMSE (125'te kırpılmış) | Skor (resmi) | CPU gecikmesi (b = 1) |
|---|---|---|---|---|---|---|
| CNN | 49,089 | 20.11 | 20.22 | 19.11 | 1,507 | 0.13 ms |
| LSTM | 56,641 | 13.89 | 15.66 | 14.55 | 436 | 0.36 ms |
| Bi-LSTM | 145,985 | 14.19 | 14.78 | 13.73 | 372 | 0.67 ms |
| GRU | 43,009 | 13.99 | 15.61 | 14.36 | 521 | 0.36 ms |
| TCN | 25,057 | 25.06 | 21.87 | 20.48 | 1,484 | 0.27 ms |
| CNN-LSTM | 35,233 | 16.10 | 16.20 | 14.91 | 595 | 0.29 ms |
| Transformer | 70,209 | 13.37 | 15.98 | 14.92 | 500 | 0.19 ms |

Yöntem bölümü için mimari ayrıntıları: ortak regresyon başlığı (dropout → FC 32 → ReLU → tek
doğrusal nöron). CNN: 3 × Conv1d (64 kanal, k = 5, BatchNorm) + global ortalama havuzlama.
LSTM/GRU: 2 katman × 64, son katmanın son gizli durumu. Bi-LSTM: iki yönün son gizli durumları
birleştiriliyor. TCN: 4 seviye, genişleme 1-2-4-8, k = 3, nedensel evrişim, alıcı alan 61 ≥ W.
CNN-LSTM: 2 × Conv1d (32 kanal) → LSTM (64). Transformer: d_model 64, 4 başlık, 2 kodlayıcı
katmanı, sinüzoidal konum kodlaması, zaman ekseninde ortalama havuzlama.

**Gecikme gözlemi (H3 için ön işaret):** CPU'da batch = 1 çıkarımda CNN (0.13 ms) ve
Transformer (0.19 ms), LSTM/GRU'dan (0.36 ms) belirgin biçimde hızlı. Bi-LSTM en yavaşı
(0.67 ms). TCN (0.27 ms) CNN'den yavaş, çünkü 4 seviye × 2 evrişim ardışık çalışıyor. H3
"evrişim tabanlılar RNN'lerden hızlı" diyor: CNN için doğrulanıyor, TCN için daha zayıf. Nihai
modellerle yeniden ölçülecek.

**CNN ve TCN'nin zayıf sonucu hata değil, aşırı uyum:** eval modunda CNN'in eğitim RMSE'si 5.8,
validation RMSE'si 20.7 (ezberleme). TCN'de validation RMSE 7. epoch'ta en iyi değerine ulaşıp
eğitim hatası düşmeye devam ederken yükseliyor. Bu iki model bilerek elle ayarlanmadı; aksi hâlde
diğerlerinden fazla ayar almış olurlardı. Sorunu HPO'nun arama uzayı (dropout, L2, kanal sayısı,
derinlik) çözecek. Tartışmada kullanılabilecek nokta: **varsayılan hiperparametrelerle yapılan
karşılaştırmalar evrişim tabanlı mimarileri haksız biçimde dezavantajlı gösterebilir.** Eşit HPO
bütçesinin gerekçelerinden biri bu.

### 2.5 Ablasyon A5: Operasyonel ayarların girdi olarak kullanılması

Öneride model girdisi 14 sensör + 3 operasyonel ayar. Ancak FD001/FD003 tek koşullu olduğundan
bu setlerde ayarlar saf gürültü (os3 sabit, os1/os2 küçük dalgalanma). Aynı tohumla yeniden
eğitilerek elde edilen sonuçlar:

| Alt veri seti | Mimari | Ayarlarla (17 öznitelik) | Ayarsız (14 öznitelik) | Fark |
|---|---|---|---|---|
| FD001 | LSTM | 15.66 | 15.01 | −0.65 |
| FD001 | CNN | 20.22 | 19.18 | −1.04 |
| FD001 | TCN | 21.87 | 19.59 | −2.28 |
| FD004 | LSTM | 26.78 | 26.89 | +0.11 |
| FD004 | CNN | 29.94 | 29.75 | −0.19 |

- FD001'de ayarlar üç mimaride de zarar veriyor. FD004'te etkisi yok denecek kadar küçük, çünkü
  koşula göre normalizasyon koşul bilgisini zaten işlemiş oluyor.
- Mekanizma: ayar kanalları çıkarım sırasında sıfırlandığında (yeniden eğitmeden) TCN'nin FD001
  validation RMSE'si 25.1'den 33.9'a çıkıyor. Model gürültüye dayanmayı öğrenmiş.
- **Öneri:** tüm alt veri setlerinde ayarlar çıkarılsın (14 öznitelik, tek ve tek biçimli kural).
  Bu öneriden bir sapma; **HPO başlamadan danışmanla karara bağlanmalı** (bkz. Bölüm 5).
- Tek tohumla yapıldığı için farklar gösterge niteliğinde; beş karşılaştırmanın hepsi aynı yönde
  ya da nötr.

### 2.6 Yedi mimari × dört alt veri seti baseline (ön sonuç, İP-3)

> Varsayılan hiperparametreler, tohum 0, 17 öznitelik. Yeniden üretmek için:
> `uv run python scripts/run_baseline_grid.py` → `results/baseline/grid.csv`, `results/baseline/runs/*.json`
> (motor bazlı test tahminleri dahil), `checkpoints/baseline/*.pt`.

Test RMSE (resmi hedef):

| Mimari | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| CNN | 20,22 | 28,30 | 22,12 | 29,94 |
| LSTM | 15,66 | 28,31 | 17,69 | 26,78 |
| Bi-LSTM | 14,78 | 26,76 | 16,96 | 26,53 |
| GRU | 15,61 | 26,84 | 15,87 | 26,84 |
| TCN | 21,87 | 36,21 | 24,37 | 36,49 |
| CNN-LSTM | 16,20 | 26,73 | 17,02 | 27,60 |
| Transformer | 15,98 | 25,85 | 15,39 | 26,34 |

Test RMSE (125'te kırpılmış hedef, yalnızca literatür karşılaştırması için):

| Mimari | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| CNN | 19,11 | 16,91 | 20,98 | 20,20 |
| LSTM | 14,55 | 15,40 | 16,33 | 14,87 |
| Bi-LSTM | 13,73 | 14,20 | 15,84 | 15,20 |
| GRU | 14,36 | 13,75 | 14,68 | 14,72 |
| TCN | 20,48 | 23,35 | 22,75 | 23,82 |
| CNN-LSTM | 14,91 | 13,89 | 15,98 | 16,03 |
| Transformer | 14,92 | 13,46 | 14,33 | 14,74 |

- Kırpılmış hedefle varsayılan Transformer FD002'de 13,46 veriyor. Wang ve ark. (2025) aynı
  konvansiyonla (test RUL 0–125'e kırpılmış) özel tasarlanmış TBiGNet için FD002'de 13,67
  raporluyor. Tek tohum olduğu için ihtiyatla; ama konvansiyonun etkisini gösteren güçlü bir örnek.
- Kırpılmış/kırpılmamış farkı FD002/FD004'te 11–13 çevrim (LSTM FD002: 28,31 → 15,40).
- Skor (resmi hedef) FD002'de LSTM 16.334, Transformer 6.220: RMSE yakın olsa da geç tahmin
  davranışı mimariler arasında çok farklı. Nihai analizde Skor ayrıca yorumlanmalı.
- Yeniden üretilebilirlik: FD001 sonuçları 25.09'daki tek tek koşularla basamağına kadar aynı.

### 2.7 EDA: arıza modu sayısı sensör davranışını değiştiriyor (kesin)

`uv run python scripts/eda.py` → `results/eda/summary.json` (`rising_share_last100`, `sensor_rul_corr_all`),
şekil `results/figures/eda/sekil_korelasyon_tum_altkumeler.png`.

- Arızaya kalan son 100 çevrimde sensörün artış gösterdiği motor oranı: FD001'de s7, s12, s20, s21
  için 0,00 ve s15 için 1,00 (tüm motorlar aynı yön). FD003'te bu sensörlerde oran 0,44 / 0,56:
  iki arıza modu bu sensörleri zıt yönde etkiliyor.
- Sonuç: FD003/FD004'te s15, s20, s21'in RUL ile ortalama korelasyonu ~0'a iniyor; s7 ve s12'nin
  işareti dönüyor. s2, s3, s4, s11, s17 her durumda tutarlı (FD001–FD004'te en güçlü: s11, |r| ≈ 0,76–0,81).
- Tezde: Bölüm 3.2 (Şekil 3.4). AS3 (arıza modu karmaşıklığına sağlamlık) için gerekçe.

### 2.8 İP-4: HPO ve nihai sonuçlar (ön sonuç → İP-5 istatistiğiyle kesinleşecek)

> `uv run python scripts/analyze_wp4.py` → `results/hpo/summary.csv`, `results/final/matrix_*.csv`,
> `results/final/protocol_comparison.csv`, şekiller `results/figures/wp4/`.

- **HPO:** 28 çalışma × 50 TPE denemesi = 1.400; %37 budandı; ~39 saat (Apple M4). 14 öznitelik.
- **Nihai test RMSE (resmi hedef, 3 tohum, erken durdurmalı protokol):**

| Mimari | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| CNN | 16,86 ± 0,38 | 27,98 ± 0,74 | 18,27 ± 0,81 | 28,84 ± 0,47 |
| LSTM | 14,95 ± 0,30 | 26,40 ± 0,34 | 14,57 ± 0,12 | 26,81 ± 0,64 |
| Bi-LSTM | 14,60 ± 0,71 | 26,43 ± 0,72 | 14,43 ± 1,23 | 26,84 ± 0,26 |
| GRU | 14,90 ± 0,09 | 26,36 ± 0,36 | **14,11 ± 0,13** | 26,84 ± 0,04 |
| TCN | 16,18 ± 0,82 | 26,81 ± 0,61 | 16,33 ± 0,92 | 26,92 ± 0,20 |
| CNN-LSTM | 16,24 ± 0,78 | 26,87 ± 0,46 | 15,48 ± 0,08 | 27,16 ± 0,26 |
| Transformer | **14,52 ± 0,41** | **26,35 ± 0,12** | 15,19 ± 0,56 | **26,58 ± 0,31** |

- **Önemli:** FD002/FD004'te ilk 5–6 mimari arasındaki farklar (≈0,5 RMSE) tohum std'siyle aynı
  büyüklükte. "En iyi" iddiası ancak İP-5'teki test motoru bazlı testlerle yapılabilir.
- **HPO'nun etkisi mimariye bağlı (tartışma için güçlü bulgu):** validation 27/28'de iyileşti
  (ort. −2,0) ama test yalnızca 17/28'de (ort. −1,03 çevrim). TCN ortalama −5,69 çevrim, CNN ve
  CNN-LSTM ~−1; GRU +0,38 (kötüleşme), LSTM/Bi-LSTM ≈ 0. Yorum: varsayılan ayarlarla aşırı uyum
  gösteren evrişim aileleri HPO'dan çok yararlanıyor; tekrarlayan ağların varsayılanları zaten iyi;
  50 deneme içinden en iyi validation değerini seçmek bu değeri iyimser kılıyor (FD001: 20 val motoru).
- **Ablasyon A6 – nihai eğitim protokolü (öneriden sapma):** öneri "eğitim+validation ile yeniden
  eğitim" diyor; sabit `best_epoch` ile uygulanınca erken durdurmalı eğitime göre 28 durumun 18'inde
  daha kötü (ort. 0,30, Bi-LSTM FD001'de 2,16). Ana sonuç erken durdurmalı protokol (karar 13.11.2026).
  Tartışmada kullanılabilir: nihai eğitim protokolü de mimari sıralamasını etkileyen bir yöntem kararı.
- **Maliyet (en iyi yapılandırmalar):** parametre 22.593 (LSTM) – 158.529 (GRU); CPU gecikmesi
  CNN 0,15 ms, LSTM 0,24, Transformer 0,26, TCN 0,28, CNN-LSTM 0,44, GRU 0,52, Bi-LSTM 0,74 ms.
  Transformer hem en doğrular arasında hem hızlı → Pareto analizinde öne çıkması muhtemel (İP-5).
- **Not (yakınsama):** CNN FD001'de en iyi validation değeri 1. denemeden sonra 50 deneme boyunca
  değişmedi; TPE'nin bu uzayda iyileştiremediği bir durum. İP-5'te incelenecek.

---

## 3. Tartışma bölümü için argümanlar

1. **Ön işleme, mimari seçimi kadar, hatta ondan fazla etkili olabilir.** A1'de tek bir
   normalizasyon kararı FD004 RMSE'sini 3.5–4.6 puan değiştiriyor. Standartlaştırılmış bir
   çerçeve olmadan raporlanan mimari farklarının ne kadarının modelden, ne kadarının ön işlemeden
   geldiği ayırt edilemiyor. Bu, tezin çıkış noktasını doğrudan destekliyor (Bölüm 2, üçüncü
   metodolojik kaynak).
2. **Değerlendirme konvansiyonu sonuçları çarpıtıyor.** Test hedefinin kırpılması FD004'te RMSE'yi
   yaklaşık yarıya indiriyor (2.3). Karşılaştırma tablolarında konvansiyonun belirtilmesi şart.
3. **"Sabit sensör" listesi koşula bağlı.** Literatürde yaygın kullanılan liste çok koşullu
   setlerde ancak koşula göre normalizasyonla anlam kazanıyor (1.2).
4. **Varsayılan hiperparametreler mimarileri haksız biçimde sıralayabilir.** FD001'de varsayılan
   ayarlarla CNN ve TCN aşırı uyum nedeniyle zayıf kalıyor (2.4). Hiperparametre bütçesi
   eşitlenmeden yapılan karşılaştırmalar evrişim tabanlı ailelerin aleyhine sonuç verebilir.
5. **Girdi seçimi de bir ön işleme kararı.** Tek koşullu setlerde operasyonel ayarları girdi
   olarak vermek gürültü ekliyor ve bazı mimarileri (TCN'de 2.3 RMSE) daha çok etkiliyor (2.5).
   Yani ön işleme kararlarının etkisi mimariden mimariye değişiyor. Bu da karşılaştırmaların
   neden sabit bir hat gerektirdiğini gösteriyor.
6. **Literatürdeki protokol çeşitliliği belgelendi.** Tam metni incelenen 9 çalışmada üç
   farklı normalizasyon, sabit veya alt veri setine bağlı pencere (Li ve ark. 2018: 30/20/30/15),
   RUL tavanı 125 veya 130 (Zheng ve ark. 2017) ve motor bazlı / rastgele yüzde validation
   kullanılıyor; Wang ve ark. (2025) test hedefini de kırpıyor. Ramasso ve Saxena (2014) 70+ yayında
   karşılaştırma güçlüğünü zaten raporlamış. Tez taslağı Çizelge 2.1–2.2.
7. **Kısa test motorları sessiz bir sorun.** W = 30 ile FD002/FD004'te 17 test motoru pencereye
   sığmıyor. Çalışmaların bunu nasıl ele aldığı genellikle raporlanmıyor (1.4).

---

## 4. Tezde ayrı bir "Ablasyon Çalışmaları" alt bölümü için plan

Önerideki duyarlılık analizleri (W, RUL_early) ile birleştirilerek tek bir alt bölüm olabilir.

| Kod | Değişken | Değerler | Kapsam | Durum |
|---|---|---|---|---|
| A1 | Normalizasyon | koşula göre / küresel | 7 mimari × FD002, FD004 × 3 tohum | LSTM ön sonucu var (2.2) |
| A2 | Test hedefi konvansiyonu | resmi / 125'te kırpılmış | tüm nihai çalışmalar (ek maliyet yok) | otomatik loglanıyor |
| A3 | Pencere uzunluğu W | 20, 30, 40, 50 (+ doldurulan motor sayısı) | öneride tanımlı | planlandı |
| A4 | RUL_early | 100, 125, 130 | öneride tanımlı | planlandı |
| A5 | Operasyonel ayarlar girdi mi | 17 / 14 öznitelik | 7 mimari × 4 alt veri seti | LSTM/CNN/TCN ön sonucu var (2.5); ana hat kararı bekleniyor |

A1 için: HPO her mimari için ana konfigürasyonda (koşula göre normalizasyon) yapılır. Ablasyonda
en iyi hiperparametreler sabit tutulup yalnızca normalizasyon değiştirilir. Böylece ek HPO bütçesi
gerekmez.

---

## 5. Öneriden sapmalar: danışmana ve jüriye açıklanacaklar

| Konu | Öneride | Uygulamada | Gerekçe | Durum |
|---|---|---|---|---|
| FD002/FD004 normalizasyonu | Küresel Z-skor; koşula göre olan B planı | Koşula göre Z-skor standart | 1.2, 1.3, 2.2 | danışmana bildirilecek |
| Kısa test motorları | belirtilmemiş | Soldan edge padding | 1.4 | danışmana bildirilecek |
| Test hedefi | belirtilmemiş | Resmi (kırpılmamış) RUL ana; kırpılmış ikincil | 1.5, 2.3 | karar verildi |
| Validation oranı | belirtilmemiş | Motor bazlı %20, sabit tohum | 1.6 | karar verildi |
| İstatistiksel test | 3 tohum üzerinden eşli t / Wilcoxon | **Test motoru bazlı eşleştirilmiş Wilcoxon + Friedman/CD + Holm** (karar 02.11.2026); 3 tohum korunur | n = 3 ile Wilcoxon'da mümkün olan en küçük p = 0,25 | karar verildi; danışmana bildirilecek |
| Model girdisi | 14 sensör + 3 ayar | **Yalnızca 14 sensör** (karar 02.11.2026) | Tek koşullu setlerde ayarlar gürültü (2.5) | karar verildi; danışmana bildirilecek |
| Nihai eğitim protokolü | Eğitim+validation birleşiminde yeniden eğitim | **Eğitim motorlarında erken durdurmalı eğitim** (3 tohum); öneri protokolü ablasyon A6 | Sabit epoch'lu yeniden eğitim 18/28 durumda daha kötü (2.8) | karar verildi (13.11.2026); danışmana bildirilecek |
| Veri seti adresi | dashlink URL | NASA PCoE S3 aynası + SHA-256 | eski adres güncel değil | kaynakça güncellenecek |

---

## 6. Kaynakça doğrulaması (17.10.2026, kesin)

Seminer ve önerideki tüm DOI'ler Crossref'te, DOI'siz künyeler Crossref/OpenAlex/arXiv aramasıyla
kontrol edildi. Ayrıntı: `IP1_Literatur_Ozet_Tablosu.xlsx` → "Doğrulanamayan Kaynaklar" sayfası.

**Künyesi hatalı ama çalışması bulunanlar (02.11.2026'da genişletilmiş aramayla):**
- He ve ark. (2023): öneri/seminerdeki künye ("ARMA-DSGCN", rolling bearing, RESS 234, 109208,
  yazarlar He/Zhao/Hu/Mao) hiçbir alanda doğru değil. DOI, Lee ve Kramer (2023) CVaR makalesine
  çıkıyor ("Dongjin Lee.pdf" bu yanlış makale). Kastedilen çalışma büyük olasılıkla: **He, Y., Su, H.,
  Zio, E., Peng, S., Fan, L., Yang, Z., Yang, Z. ve Zhang, J., 2023, A systematic method of RUL
  estimation based on physics-informed graph neural networks with multisensor data, RESS 237, 109333**
  (model ARMAGCN-GRU; seminerdeki "ARMA + GCN + GRU" açıklamasıyla uyumlu). Tez taslağına bu künyeyle
  eklendi. Seminerdeki "FD001 RMSE 11,59 / Skor 191,05" tam metinden (üniversite VPN) doğrulanmalı.
  **Öneri kaynakçasındaki hatalı künye için danışmana bilgi verilmeli.**
- Lin ve Li (2022): doğrusu IEEE TII 18(10), 7274–7284 (RESS 226 değil).
- Öztürk (2024): Büşra Öztürk, YL tezi, FSMVÜ; PDF TEZ klasöründe. Tez taslağı 2.4'e eklendi.

**Hiçbir veritabanında bulunamayanlar (tezde KULLANILMAYACAK):**
- Wu ve ark. (2021) IEEE TR 69(1) 401–412 → cilt/sayfa Wang, B. ve ark.'nınkiyle aynı. Seminer
  tablosundaki "RMSE 16,89 / Skor 732" kullanılamaz.
- Zhu ve ark. (2023) MSSP 208 111009 → gerçek çalışma Zhu, Chen ve Peng (2019) IEEE TIE; seminerdeki
  "CNN+GRU+SA RMSE 11,91" kullanılamaz.
- Zhu, Y. ve ark. (2022) Appl. Sci. 12(11) 5380; Meli ve Pasquarelli (2023); Shukla (2020); Kim (2025).

**Düzeltilenler:** Chadha ve ark. (2022) → IEEE Access 10, 74244–74258 (seminerdeki INDIN DOI'si
yanlış). Liao ve ark. → 2016 (2018 değil). Zhang, J. ve ark. DOI → 10.1016/j.ress.2021.108297.
Akbari Pour ve ark. (2025) → IEEE Access 13, 203705–203722 (seminerdeki "FD001 RMSE 8,00" özette
yok, tam metinden doğrulanmalı; seminerde "Mazloumi ve ark." diye geçiyor, ilk yazar Akbari Pour).

**Yazım kılavuzu:** Selçuk FBE kılavuzu metin içinde "ve ark." ve kendi künye biçimini
(Soyad, A., yıl, başlık, *Dergi*, cilt (sayı), sayfa) istiyor; öneride APA 7 kullanılmıştı.
Tez taslağı kılavuza göre yazıldı.

**Yapılacaklar:**
- "Özet" düzeyindeki 28 kaynağın ön işleme ve sonuç sütunlarını tam metinden doldur.
- Akbari Pour ve ark. (2025), Zhang, Z. ve ark. (2022) DAST ve Chadha ve ark. (2022) sonuç
  tablolarını tam metinden al (DAST tabloları PDF'te görüntü olduğu için metin çıkarılamadı).
