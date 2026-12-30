# Makine Öğrenmesi Tabanlı Predictive Maintenance ve Arıza Tespit Sistemi

Makine çalışma verilerinden normal ve arızalı durumları sınıflandıran,
tahmin sonuçlarını web arayüzünde sunan bireysel mezuniyet projesi.

Bu sürüm, AI4I 2020 sentetik veri seti üzerinde geliştirilmiş final
prototiptir. Mevcut çalışma durumunu Normal, Uyarı veya Arıza olarak
sınıflandırır; gelecekteki arıza zamanını veya kalan kullanım ömrünü
hesaplamaz.

**Final model:** Random Forest, türetilmiş özelliklerle, 5 katlı CV ile
ayarlanmış; karar eşiği 0.453, uyarı eşiği 0.3. Test kümesinde F1 0.880
(%95 GA 0.810–0.935), precision 0.965, recall 0.809, 2 yanlış alarm,
13 kaçırılan arıza. Aşağıdaki ara adım tablolarında geçen eşik 0.5
sonuçları final model değildir.

## Proje bilgileri

- Öğrenci: Türkan Karabulut
- Öğrenci numarası: 23181616033
- Danışman: Doç. Dr. Saadin Oyucu
- Dönem: 2026–2027 Güz

## Tamamlanan çalışmalar

- Veri indirme, sütun ve eksik değer kontrolleri
- Veri kaynağı, lisans ve SHA-256 kaydı
- Eğitim verisinde keşifsel veri analizi ve grafikler
- Sınıf oranları korunarak eğitim/doğrulama/test ayrımı
- Ön işleme ve modeli birleştiren pipeline
- Dummy, Logistic Regression, Decision Tree ve Random Forest karşılaştırması
- Doğrulama F1 skoruna göre model seçimi
- Test değerlendirmesi ve FP/FN kayıtları
- Modelin ve sürüm bilgilerinin kaydedilmesi
- FastAPI tahmin servisi ve giriş doğrulama
- HTML/CSS/JavaScript tahmin arayüzü
- Arıza mekanizmalarına dayalı türetilmiş özellikler (güç, sıcaklık farkı, zorlanma)
- XGBoost karşılaştırması
- 5 katlı CV ile dengesizlik yöntemleri (yok / class_weight / SMOTE) karşılaştırması
- Kontrollü rastgele hiperparametre araması ve out-of-fold eşik seçimi
- SHAP ile tahmin bazında açıklanabilirlik (API yanıtı ve arayüz) ve global önem grafikleri
- SQLite veri tabanı: modeller, tahminler, tahmin girdileri ve alarmlar
- Normal / Warning / Fault sağlık durumları ve alarm onaylama
- Ek deneyler: ablation, kural tabanlı karşılaştırma, ürün tipi kayması, istatistiksel testler
- Dört ekranlı web arayüzü: dashboard, canlı tahmin, geçmiş, model karşılaştırma
- 37 başarılı otomatik test

## Kullanılan teknolojiler

Python 3.12.7, pandas, NumPy, scikit-learn, XGBoost, matplotlib, seaborn,
joblib, FastAPI, Pydantic, Uvicorn ve pytest.

Paket sürümleri requirements-lock.txt dosyasındadır.

## Kurulum

Windows PowerShell üzerinde proje ana klasöründe:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

Python 3.12, Python başlatıcısına kayıtlı değilse ilk komutta
Python 3.12 kurulumunun python.exe yolunu kullanın.

## Uygulamayı çalıştırma

Depodaki kayıtlı modelle uygulamayı açmak için yeniden eğitim gerekmez.

```powershell
.\.venv\Scripts\python.exe -m uvicorn api:app --app-dir src --reload
```

- Web arayüzü: http://127.0.0.1:8000
- API dokümantasyonu: http://127.0.0.1:8000/docs
- Sağlık kontrolü: http://127.0.0.1:8000/health

Sunucuyu durdurmak için terminalde Ctrl+C kullanın.

## Veri ve deneyleri yeniden üretme

Proje ana klasöründe sırayla:

```powershell
.\.venv\Scripts\python.exe src\prepare_data.py
.\.venv\Scripts\python.exe src\train_models.py
.\.venv\Scripts\python.exe src\tune_model.py
.\.venv\Scripts\python.exe src\explain.py
.\.venv\Scripts\python.exe src\experiments.py
.\.venv\Scripts\python.exe src\eda.py
```

train_models.py tek bölünmeli model karşılaştırmasını, tune_model.py
ise final modeli üretir; bu nedenle sıra önemlidir.

Eğitim yeniden çalıştırıldığında yeni bir model sürümü oluşturulur;
metadata ve deney çıktıları güncellenir.

## Testler

```powershell
.\.venv\Scripts\python.exe -m pytest -v --junitxml=reports/api_tests.xml
```

Kaydedilmiş son test koşusunda 37 test başarılıdır.

Testler sağlık kontrolünü, kayıtlı model ile API tahmininin
eşleşmesini, geçersiz/eksik girdilerin reddini, tekrarlı tahmin
tutarlılığını ve ana sayfanın sunulmasını kapsar.

Tarayıcıdan form gönderimi ayrıca manuel olarak doğrulanmıştır.
Ana sayfa testi JavaScript akışını otomatik çalıştırmaz.

Test koşusunda HTTPX/Starlette kullanımdan kaldırma uyarısı
görülmüştür; bu uyarı henüz giderilmemiştir.

## Veri seti

AI4I 2020 Predictive Maintenance Dataset:

- Kaynak: https://archive.ics.uci.edu/dataset/601/ai4i
- DOI: https://doi.org/10.24432/C5HS5C
- Lisans: CC BY 4.0
- Veri türü: Sentetik
- Kayıt sayısı: 10.000
- Normal kayıt: 9.661
- Arızalı kayıt: 339
- Eksik değer: 0
- Tamamen tekrar eden satır: 0

Model girdileri: ürün tipi, hava sıcaklığı, işlem sıcaklığı,
dönme hızı, tork ve takım aşınmasıdır.

UDI, Product ID ve arıza türü etiketleri model girdilerine alınmamıştır.

## Deney düzeni

random_state=42 ile sınıf oranları korunarak:

- Eğitim: 6.000 kayıt
- Doğrulama: 2.000 kayıt
- Test: 2.000 kayıt

Ölçekleme ve kategorik kodlama yalnızca eğitim verisinde öğrenilir.
Öğrenen modellerde ilk dengesizlik yaklaşımı olarak
class_weight="balanced" kullanılmıştır.

Her model iki özellik setiyle eğitilir:

- base: altı ham girdi (başlangıç modelindeki düzen)
- engineered: ham girdiler + veri setinin arıza tanımlarına dayalı üç
  türetilmiş özellik: güç = tork × açısal hız (PWF), işlem − hava
  sıcaklığı farkı (HDF) ve takım aşınması × tork (OSF)

Türetme, öğrenilen parametre içermeyen satır bazlı bir hesaplamadır ve
pipeline'ın ilk adımıdır; API aynı altı ham girdiyi almaya devam eder.

Model, doğrulama F1 skoruna göre seçilmiştir. Test kümesi model
seçiminde kullanılmamıştır. Karar eşiği 0.5'tir.

Not: Test kümesi başlangıç modelinin değerlendirilmesinde bir kez kullanılmıştı. Bu sürümde
seçim yine yalnızca doğrulama kümesiyle yapılmış, test kümesi ikinci
kez yalnızca raporlama amacıyla kullanılmıştır.

## Doğrulama sonuçları

| Model | Özellik seti | Precision | Recall | F1 | ROC-AUC | AP |
|---|---|---:|---:|---:|---:|---:|
| Random Forest | engineered | 0.7941 | 0.7941 | 0.7941 | 0.9753 | 0.8441 |
| XGBoost | engineered | 0.7067 | 0.7794 | 0.7413 | 0.9754 | 0.8375 |
| Random Forest | base | 0.5054 | 0.6912 | 0.5839 | 0.9657 | 0.6383 |
| Decision Tree | engineered | 0.4435 | 0.8088 | 0.5729 | 0.9391 | 0.7844 |
| XGBoost | base | 0.4407 | 0.7647 | 0.5591 | 0.9743 | 0.7329 |
| Decision Tree | base | 0.2849 | 0.7794 | 0.4173 | 0.8684 | 0.4753 |
| Logistic Regression | engineered | 0.1538 | 0.8235 | 0.2593 | 0.9208 | 0.4346 |
| Logistic Regression | base | 0.1425 | 0.8235 | 0.2430 | 0.8788 | 0.3680 |
| Dummy | – | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0340 |

## Ara adım: tek bölünmeyle seçilen modelin test sonuçları

Bu tablo final model değildir (final model için bir sonraki bölüme
bakın). Tek doğrulama bölünmesiyle seçilen Random Forest (engineered),
varsayılan eşik 0.5 ile gösterilmiştir. Parantez içinde başlangıç
modelinin, yani Random Forest (base) modelinin sonucu verilmiştir.

| Ölçüt | Sonuç |
|---|---:|
| Accuracy | 0.9860 (0.9695) |
| Precision | 0.7632 (0.5376) |
| Recall | 0.8529 (0.7353) |
| F1 | 0.8056 (0.6211) |
| ROC-AUC | 0.9681 (0.9550) |
| Average Precision | 0.8680 (0.6803) |
| Doğru normal | 1914 (1889) |
| Yakalanan arıza | 58 (50) |
| Kaçırılan arıza | 10 (18) |
| Yanlış alarm | 18 (43) |

Sürekli normal tahmini test kümesinde 0.9660 accuracy üretir.
Bu nedenle accuracy tek başına yeterli bir başarı göstergesi değildir.

2.000 kayıt için ölçülen tek toplu tahmin süresi yaklaşık 48 ms'dir.
Bu değer API yanıt süresi veya tek kayıt gecikmesi değildir.

## Final model: çapraz doğrulama ve eşik (tune_model.py)

Bütün kararlar geliştirme kümesinde (eğitim + doğrulama, 8.000 kayıt)
5 katlı stratified CV ile verilmiştir. Test kümesi yalnızca en sonda,
seçilen model ve eşikle bir kez değerlendirilmiştir.

Dengesizlik yöntemleri (varsayılan parametreler, CV F1 ortalama ± std):

| Yapılandırma | F1 | Recall | Precision |
|---|---:|---:|---:|
| Random Forest, yöntem yok | 0.882 ± 0.045 | 0.805 | 0.977 |
| XGBoost, yöntem yok | 0.851 ± 0.029 | 0.786 | 0.930 |
| Random Forest, class_weight | 0.831 ± 0.020 | 0.845 | 0.819 |
| XGBoost, scale_pos_weight | 0.804 ± 0.039 | 0.849 | 0.767 |
| Random Forest, SMOTE | 0.762 ± 0.024 | 0.834 | 0.702 |
| XGBoost, SMOTE | 0.717 ± 0.023 | 0.849 | 0.621 |

Türetilmiş özelliklerle birlikte ağırlıklandırma ve SMOTE recall'u
biraz artırmış, ancak precision'ı daha fazla düşürmüştür. SMOTE,
sızıntıyı önlemek için yalnızca her katın eğitim parçasına uygulanmıştır.

Hiperparametre araması (20 deneme, CV F1): Random Forest 0.897 ± 0.028,
XGBoost 0.852 ± 0.026. Seçilen: Random Forest (n_estimators=364,
max_depth=24, max_features=0.8, min_samples_leaf=2, sınıf ağırlığı yok).

Karar eşiği out-of-fold olasılıklarda F1'i en yükselten değer olarak
0.453 seçilmiştir (reports/cv_threshold_analysis.csv,
reports/figures/precision_recall_curve.png).

Test sonuçları (eşik 0.453): Accuracy 0.9925, Precision 0.9649,
Recall 0.8088, F1 0.8800, ROC-AUC 0.9758, Average Precision 0.8974.
Yakalanan arıza 55, kaçırılan arıza 13, yanlış alarm 2.

Not: Bu model, train_models.py'deki modele göre çok daha az yanlış
alarm üretir (18 → 2), ancak 3 arızayı daha kaçırır (10 → 13).
Kaçırılan arızaları azaltmak için düşük eşikli bir uyarı bandı
eklenmiştir: olasılık 0.3 ile 0.453 arasındaysa durum "Uyarı" olur ve
alarm oluşturulur.

## Açıklanabilirlik (SHAP)

Final Random Forest modeli SHAP TreeExplainer ile açıklanır. Ürün tipinin
one-hot sütunları tek "Ürün tipi" katkısında toplanır. Her /predict
yanıtında `explanation` alanı bulunur:

- `base_value`: modelin eğitim verisindeki ortalama arıza olasılığı
- `contributions`: 9 değişkenin (6 ham + 3 türetilmiş) katkıları, etkiye
  göre sıralı

`base_value + katkıların toplamı = probability` eşitliği otomatik testle
doğrulanır (test kümesinde en büyük sapma ~1e-14). Tek açıklamanın süresi
yaklaşık 25 ms'dir. Arayüz en etkili 5 değişkeni çubuk grafikle gösterir
(reports/ui_tahmin.png).

Test kümesinde global önem (ortalama |SHAP|): sıcaklık farkı, dönme hızı,
zorlanma, güç ve takım aşınması ilk beş sıradadır; türetilmiş üç özellik
ilk dördün içindedir (reports/shap_global_importance.csv,
reports/figures/shap_global_importance.png, reports/figures/shap_summary.png).

## Veri tabanı ve sağlık durumları

Her /predict çağrısı SQLite veri tabanına (data/app.db, ilk çalıştırmada
otomatik oluşur) kaydedilir. Tablolar:

| Tablo | İçerik |
|---|---|
| models | Model adı, sürümü, dosyası, eğitim zamanı, eşikler, test metrikleri |
| predictions | Zaman, olasılık, sınıf, sağlık durumu, SHAP açıklaması, model |
| prediction_features | Tahmindeki altı giriş değeri |
| alerts | Warning/Fault tahminleri için alarm, mesaj ve onay durumu |

Bağlantı SQLAlchemy ile kurulduğu için PM_DATABASE_URL ortam
değişkeniyle PostgreSQL'e kod değişmeden geçilebilir. Testler her
seferinde geçici bir veri tabanı kullanır.

Sağlık durumu iki eşikle belirlenir:

| Durum | Koşul | Anlamı |
|---|---|---|
| Normal | olasılık < 0.3 | Normal çalışma |
| Warning | 0.3 ≤ olasılık < 0.453 | İzlemeye alınmalı; alarm oluşur |
| Fault | olasılık ≥ 0.453 | Arıza; bakım kontrolü önerilir, alarm oluşur |

Karar eşiği (0.453) CV'de F1'i en yükselten değerdir. Uyarı eşiği (0.3),
out-of-fold analizinde recall'u 0.823'ten 0.838'e çıkaran değerdir
(reports/cv_threshold_analysis.csv). Test kümesinde 0.3 eşiği yakalanan
arızayı 55'ten 56'ya çıkarır ve 4 kaydı Warning bandına alır.

Yeni uç noktalar:

- GET /predictions?status=&limit=&offset=: geçmiş tahminler (yeniden eskiye)
- GET /predictions/{id}: girdiler ve SHAP açıklamasıyla tek tahmin
- GET /alerts?active=true: aktif (onaylanmamış) alarmlar
- POST /alerts/{id}/acknowledge: alarmı onaylama
- GET /stats: dashboard özeti (toplam, durum dağılımı, aktif alarm, son
  tahmin, model bilgisi)

## Ek deneyler (experiments.py)

Sonuçlar reports/experiments/ klasöründedir. Model seçimi bu deneylerde
değiştirilmemiştir; final modelin hiperparametreleri yeniden kullanılır.

### Ablation: türetilmiş özelliklerin katkısı (5 katlı CV, final RF ayarları)

| Özellik seti | F1 (ort. ± std) | Recall | Precision |
|---|---:|---:|---:|
| Ham 6 girdi | 0.775 ± 0.058 | 0.690 | 0.886 |
| + Sıcaklık farkı | 0.782 ± 0.056 | 0.690 | 0.903 |
| + Zorlanma | 0.820 ± 0.039 | 0.738 | 0.923 |
| + Güç | 0.822 ± 0.035 | 0.727 | 0.947 |
| + Sıcaklık farkı + zorlanma | 0.834 ± 0.028 | 0.749 | 0.942 |
| + Güç + sıcaklık farkı | 0.849 ± 0.030 | 0.756 | 0.967 |
| + Güç + zorlanma | 0.873 ± 0.019 | 0.790 | 0.977 |
| + Üçü (final) | 0.897 ± 0.028 | 0.823 | 0.987 |

Her özellik katkı sağlar; en büyük tekil katkı güç ve zorlanmadandır,
en iyi sonuç üçünün birlikte kullanımıyla elde edilir.

### Kural tabanlı karşılaştırma

AI4I'de HDF, PWF ve OSF arıza etiketleri deterministik kurallarla
üretilmiştir. Bu kurallar (HDF: sıcaklık farkı < 8.6 K ve hız < 1380 rpm;
PWF: güç < 3500 W veya > 9000 W; OSF: aşınma × tork > 11000/12000/13000
min·Nm, L/M/H) 10.000 kaydın tamamında etiketlerle birebir örtüşür
(tests/test_rules.py). Öğrenme içermeyen kural tabanlı sınıflandırıcı:

| Yöntem (test kümesi) | Precision | Recall | F1 | Yanlış alarm | Kaçırılan |
|---|---:|---:|---:|---:|---:|
| Kural tabanlı (kurallar bilinirse) | 1.000 | 0.838 | 0.912 | 0 | 11 |
| Final RF (kurallar verilmeden, veriden) | 0.965 | 0.809 | 0.880 | 2 | 13 |

Test kümesindeki 68 arızanın 57'si bu kurallarla açıklanabilir; kalan 11
arıza rastgele üretilmiş takım aşınması (TWF, 9) ve etiketsiz (2)
arızalardır. Final model kuralla açıklanabilen 57 arızanın 55'ini yakalar,
rastgele 11 arızanın hiçbirini yakalayamaz. Bu nedenle bu veri setinde
recall için pratik üst sınır yaklaşık 57/68 = 0.838'dir. Model, kuralları
bilmeden veriden öğrenerek bu üst sınıra yaklaşmaktadır; SHAP'ta en etkili
değişkenlerin de bu kuralların değişkenleri olması açıklamaların
geçerliliğini destekler. Gerçek bir tesiste arıza kuralları bilinmediği
için bu sonuç sentetik veriyle sınırlıdır.

### Ürün tipi kayması

Bir ürün tipi eğitimden tamamen çıkarılıp yalnızca o tipin test
kayıtlarında değerlendirilmiştir (eşik 0.453):

| Test tipi (arıza) | Tüm tiplerle eğitim F1 / recall | O tip hariç eğitim F1 / recall |
|---|---:|---:|
| L (38) | 0.901 / 0.842 | 0.750 / 0.632 |
| M (25) | 0.870 / 0.800 | 0.840 / 0.840 |
| H (5) | 0.750 / 0.600 | 0.800 / 0.800 |

L tipi görülmediğinde recall 0.84'ten 0.63'e düşer; L tipinin OSF eşiği
(11000) diğer tiplerden düşük olduğu için bu sınır öğrenilemez. H tipinde
yalnızca 5 arıza olduğundan sonuç yorumlanamayacak kadar belirsizdir.

### İstatistiksel testler

5×5 tekrarlı stratified CV (25 kat, geliştirme kümesi), Nadeau–Bengio
düzeltilmiş t testi:

| Karşılaştırma | F1 farkı | Düzeltilmiş t p | Daha iyi kat |
|---|---:|---:|---:|
| Final RF (türetilmiş) − aynı RF (ham) | +0.136 | 1.2e-06 | 25/25 |
| Final RF − XGBoost (türetilmiş, en iyi) | +0.043 | 0.012 | 24/25 |

Test kümesinde başlangıç modeli (eşik 0.5) ile final model arasında
McNemar testi p = 1.0e-11 (final model 49 kaydı ek olarak doğru, 3 kaydı
yanlış sınıflandırır). Final model test F1 için bootstrap %95 güven
aralığı 0.810–0.935, recall için 0.706–0.896'dır. Test kümesinde yalnızca
68 arıza bulunduğundan aralıklar geniştir.

Pratik fayda: başlangıç modeline göre yanlış alarm 43'ten 2'ye, kaçırılan arıza
18'den 13'e inmiştir.

## Web arayüzü

http://127.0.0.1:8000 adresinde dört ekran bulunur (ekran görüntüleri
reports/ui_*.png):

| Ekran | İçerik |
|---|---|
| Dashboard | Son tahmine göre makine durumu, aktif alarm sayısı ve listesi (onaylama), analiz edilen kayıt sayısı, durum dağılımı, son tahmin, model sürümü ve test metrikleri; 10 saniyede bir yenilenir |
| Tahmin | Manuel giriş veya test kümesinden rastgele (arızalı) kayıt getirme, Normal/Uyarı/Arıza durumu, olasılık, eşikler, SHAP katkıları |
| Geçmiş | Kaydedilen tahminler, duruma göre filtre, sayfalama; satıra tıklayınca girdiler ve 9 değişkenin SHAP katkıları |
| Model karşılaştırma | Başlangıç modeli ile final model, kural tabanlı karşılaştırma, dengesizlik yöntemleri, ablation, tek bölünmeli doğrulama tablosu, SHAP ve PR eğrisi grafikleri |

Arayüzün kullandığı ek uç noktalar: GET /sample?kind=any|failure|normal
(yalnızca test kümesi kayıtları), GET /model-comparison (tablolar
reports/ dosyalarından okunur), /figures/ (grafikler).

## Proje yapısı

- src/prepare_data.py: Veri edinme ve doğrulama
- src/eda.py: Eğitim verisi analizi ve grafikler
- src/features.py: Türetilmiş özellikler
- src/train_models.py: Tek bölünmeli model karşılaştırması
- src/tune_model.py: CV, dengesizlik karşılaştırması, hiperparametre ve eşik; final model
- src/explain.py: SHAP açıklamaları (tek tahmin ve global grafikler)
- src/database.py: SQLAlchemy veri tabanı modelleri ve kayıt işlemleri
- src/experiments.py: Ek deneyler (sonuçlar reports/experiments/)
- src/api.py: Tahmin API'si ve web sayfası servisi
- web/index.html: Kullanıcı arayüzü
- tests/: Otomatik testler (API ve türetilmiş özellikler)
- data/raw/: Ham veri ve kaynak bilgisi
- models/: Kaydedilmiş model ve metadata
- reports/: Metrikler, grafikler ve test kanıtları
- pytest.ini: Test yapılandırması

## Sınırlılıklar ve kalan işler

Sonuçlar sentetik veriye dayalıdır. Model kararları çapraz doğrulamayla
verilmiş, test kümesi tek bir bölünmedir.
Gerçek endüstriyel ortamda doğrulama yapılmamıştır.
Model olasılıkları kalibre edilmiş gerçek arıza riski olarak
doğrulanmamıştır.

Henüz tamamlanmayan çalışmalar:

- API gecikme, yük ve kapsamlı güvenlik testleri

## Üretken yapay zekâ kullanımı

20 Aralık 2026'dan önceki çalışmalarda ChatGPT; planlama, kod önerileri, hata analizi ve
dokümantasyon taslaklarında kullanılmıştır. 20 Aralık 2026'dan sonra
Anthropic'in Claude modeli (Claude Code); türetilmiş özellikler, çapraz
doğrulama ve eşik seçimi, SHAP, veri tabanı, ek deneyler (ablation,
kural tabanlı karşılaştırma, tip kayması, istatistiksel testler), web
arayüzü kodu, testler, README ve literatür taraması taslağının
hazırlanmasında kullanılmıştır. Değişiklikler öğrenci tarafından
incelenip birleştirilmiştir. Kodlar öğrenci tarafından yerel
ortamda çalıştırılmış; sonuçlar deney çıktıları, otomatik testler
ve manuel arayüz kontrolüyle doğrulanmıştır.