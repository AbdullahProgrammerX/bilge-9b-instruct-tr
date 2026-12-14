# Sezgi v0.2 eğitim raporu

|  |  |
| --- | --- |
| durum | bitti |
| adım | 3800 / 3800 |
| doğrulama kaybı, ilk → son | 1.3637 → 1.1929 |
| en düşük | 1.1925 (adım 3600) |
| son oturumun süresi | 8.568 saat |
| hız | 2346.4 token/sn |
| en çok bellek | 51.87 GB |
| görülen token | 72.377.527 |

## 1. Öğrenme eğrisi

Mavi çizgi eğitimde görülen verinin, turuncu çizgi hiç görülmeyen verinin hatasıdır. İkisi birlikte düşüyorsa öğrenme sağlıklıdır. Turuncu yükselmeye başlarsa model ezberliyor demektir.

![1_kayip](1_kayip.png)

## 2. Eğitimin sağlığı

Öğrenme hızı önce kısa süre artar, sonra yavaşça sıfıra iner. Gradyan büyüklüğünde tek tük sıçrama normaldir, sürekli artış değildir.

![2_saglik](2_saglik.png)

| adım | doğrulama kaybı |
| --- | --- |
| 400 | 1.3637 |
| 800 | 1.3215 |
| 1200 | 1.2773 |
| 1600 | 1.2513 |
| 2000 | 1.2364 |
| 2400 | 1.2156 |
| 2800 | 1.2010 |
| 3200 | 1.1956 |
| 3600 | 1.1925 |
| 3800 | 1.1929 |

## 3. Eğitim verisi

![3_veri](3_veri.png)

## 4. Veri türlerine göre doğrulama

Doğrulama verisinin tamamı, eğitimden önceki (ham) ve sonraki modelle. Satırı az olan türlerde (identity) sayı güvenilir değildir.

![4_kaynaklar](4_kaynaklar.png)

| kaynak | satır | token | Sezgi v0.2: kayıp / isabet | Ham Bilge: kayıp / isabet |
| --- | --- | --- | --- | --- |
| marul | 918 | 334333 | 1.278 / %67.2 | 1.707 / %60.0 |
| tümü | 1117 | 388181 | 1.256 / %67.6 | 1.698 / %60.3 |
| aya | 37 | 2081 | 2.591 / %47.1 | 2.766 / %44.8 |
| euromultisynth | 120 | 48269 | 1.116 / %70.0 | 1.596 / %60.9 |
| tool10k | 40 | 3414 | 0.279 / %91.9 | 1.596 / %84.8 |
| identity | 2 | 84 | 0.046 / %100.0 | 3.010 / %38.1 |

## 5. Sınavlar

Bütün modeller aynı soruları aynı ayarla cevapladı. Güven aralıkları örtüşen iki model için aşağıdaki farklar tablosuna bak.

![5_sinavlar](5_sinavlar.png)

| sınav | soru | Sezgi v0.2 | Sezgi v0.1 | Ham Bilge | mert-bilge |
| --- | --- | --- | --- | --- | --- |
| ARC (fen) | 1172 | %63.1 | %60.1 | %52.4 | %59.9 |
| HellaSwag (devamını seç) | 1554 | %58.0 | %60.5 | %47.4 | %68.7 |
| PIQA (günlük akıl) | 1838 | %69.6 | %70.3 | %62.2 | %70.8 |
| GSM8K (matematik) | 400 | %63.5 | %65.0 | %55.5 | %66.0 |
| Araç çağırma | 160 | %69.4 | %48.1 | %36.9 | %41.9 |

### v0.2 ile diğerleri arasındaki fark

Fark puan cinsindendir. "Belirsiz", farkın şans eseri de çıkabileceği anlamına gelir (p ≥ 0,05).

| sınav | karşısındaki | fark | %95 aralık | p | sonuç |
| --- | --- | --- | --- | --- | --- |
| ARC (fen) | Sezgi v0.1 | +3.0 | +0.7 … +5.3 | 0.0137 | v0.2 daha iyi |
| ARC (fen) | Ham Bilge | +10.7 | +7.6 … +13.7 | 1.7e-11 | v0.2 daha iyi |
| ARC (fen) | mert-bilge | +3.2 | +0.4 … +6.0 | 0.0316 | v0.2 daha iyi |
| HellaSwag (devamını seç) | Sezgi v0.1 | -2.4 | -4.9 … +0.0 | 0.0615 | belirsiz |
| HellaSwag (devamını seç) | Ham Bilge | +10.7 | +7.9 … +13.5 | 9.51e-14 | v0.2 daha iyi |
| HellaSwag (devamını seç) | mert-bilge | -10.6 | -13.4 … -7.9 | 6.21e-14 | v0.2 daha kötü |
| PIQA (günlük akıl) | Sezgi v0.1 | -0.7 | -2.5 … +1.1 | 0.485 | belirsiz |
| PIQA (günlük akıl) | Ham Bilge | +7.5 | +5.1 … +9.9 | 1.79e-09 | v0.2 daha iyi |
| PIQA (günlük akıl) | mert-bilge | -1.1 | -3.5 … +1.2 | 0.358 | belirsiz |
| GSM8K (matematik) | Sezgi v0.1 | -1.5 | -6.6 … +3.6 | 0.631 | belirsiz |
| GSM8K (matematik) | Ham Bilge | +8.0 | +2.4 … +13.6 | 0.00718 | v0.2 daha iyi |
| GSM8K (matematik) | mert-bilge | -2.5 | -7.2 … +2.2 | 0.348 | belirsiz |
| Araç çağırma | Sezgi v0.1 | +21.2 | +14.7 … +27.8 | 1.08e-09 | v0.2 daha iyi |
| Araç çağırma | Ham Bilge | +32.5 | +21.2 … +43.8 | 2.45e-07 | v0.2 daha iyi |
| Araç çağırma | mert-bilge | +27.5 | +17.1 … +37.9 | 1.58e-06 | v0.2 daha iyi |

## 6. Çoktan seçmeli sınavların karışıklık matrisleri

Satır doğru şık, sütun modelin seçtiği şık. Köşegen (sol üstten sağ alta) ne kadar koyuysa o kadar iyi. Bir sütun baştan sona koyuysa model hep aynı harfi seçiyor demektir.

![6a_arc](6a_arc.png)

![6b_hellaswag](6b_hellaswag.png)

![6c_piqa](6c_piqa.png)

## 7. Araç çağırma

Aracı çağırması gerekirken çağırdı mı, gerekmezken uzak durdu mu?

![7a_arac_karari](7a_arac_karari.png)

| model | çağırdıklarının ne kadarı gerekliydi | gereken çağrıların ne kadarını yaptı | gereksiz yere çağırma |
| --- | --- | --- | --- |
| Sezgi v0.2 | %66 | %100 | %43 |
| Sezgi v0.1 | %51 | %100 | %79 |
| Ham Bilge | %48 | %29 | %26 |
| mert-bilge | %55 | %16 | %11 |

Soru türüne göre tamamen doğru cevaplar (doğru araç, doğru bilgiler):

![7b_arac_turleri](7b_arac_turleri.png)

| model | bilgi tam | bilgi eksik | birden çok çağrı | araç gerekmez | sonuçtan sonra |
| --- | --- | --- | --- | --- | --- |
| Sezgi v0.2 | 44/50 | 15/50 | 13/15 | 25/30 | 14/15 |
| Sezgi v0.1 | 43/50 | 1/50 | 11/15 | 11/30 | 11/15 |
| Ham Bilge | 2/50 | 30/50 | 0/15 | 26/30 | 1/15 |
| mert-bilge | 7/50 | 26/50 | 1/15 | 28/30 | 5/15 |

## 8. Modelin örnek cevapları

**Merhaba! Kendini kısaca tanıtır mısın?**

> Merhaba! Ben Sezgi, Türkçe konuşan bir yapay zeka asistanıyım. Abdullah Doğan tarafından, TÜBİTAK BİLGEM'in açık Bilge-9B temel modeli üzerine ince ayar yapılarak geliştirildim. Soru yanıtlama, yazı yazma, özetleme, çeviri, matematik, kodlama ve bana araç tanımlandığında fonksiyon çağırma gibi konularda yardımcı olabilirim. Sana nasıl yardımcı olayım?&lt;|im_end|>

**Ankara'dan İzmir'e arabayla gideceğim, yol için 5 maddelik bir kontrol listesi hazırla.**

> 1. Lastik basınçlarını ve diş derinliğini kontrol et.
> 2. Motor yağı, fren hidroliği ve soğutma suyu seviyelerini gözden geçir.
> 3. Cam sileceklerini ve silecek suyunu test et.
> 4. Far, sinyal ve stop lambalarının çalıştığından emin ol.
> 5. Araç sigortasını ve trafik sigortasını kontrol et.&lt;|im_end|>

**Bir sınıfta 32 öğrenci var, bunların 3/8'i kız. Kaç erkek öğrenci vardır? Adım adım çöz.**

> Önce kız öğrenci sayısını bulalım: 32 öğrenci * 3/8 = 12 kız öğrenci.
> Sonra erkek öğrenci sayısını bulmak için bu sayıyı toplam öğrenci sayısından çıkaralım: 32 öğrenci - 12 kız öğrenci = 20 erkek öğrenci.
> 
> **Cevap: 20**&lt;|im_end|>

**123456789 numaralı kargom nerede?**

> &lt;tool_call>
> {"name": "kargo_takip", "arguments": {"takip_no": "123456789"}}
> &lt;/tool_call>&lt;|im_end|>

### GSM8K (matematik): yanlışlardan ilk 5 tanesi (toplam 146, hepsi rapor.json içinde)

**Soru:**

> Mark, kazanma şansı %20 olan bir piyango bileti ve kazanma olasılığı bunun üç katı olan ikinci bir piyango bileti alır. Her iki biletin de kazanan olma olasılığı yüzde olarak nedir?
> 
> Adım adım çöz. Son satıra yalnızca "Cevap: &lt;sayı>" yaz.

**Doğrusu:** `"12"`

**Modelin cevabı:**

> İkinci biletin kazanma olasılığı 20 * 3 = 60'tır.
> Her iki biletin de kazanan olma olasılığı 60 * 20 = 1200'dür.
> Bu, 1200 / 100 = %1200 anlamına gelir.
> 
> **Cevap: 1200**

**Soru:**

> 4 boyacıdan oluşan bir ekip, bir malikanede 3 hafta boyunca her gün günün 3/8'i kadar çalıştı. Her boyacı kaç saat çalışma yapmıştır?
> 
> Adım adım çöz. Son satıra yalnızca "Cevap: &lt;sayı>" yaz.

**Doğrusu:** `"189"`

**Modelin cevabı:**

> Her gün 3/8 * 24 = 9 saat çalıştılar.
> 3 hafta boyunca 3 * 7 = 21 gün çalıştılar.
> Toplamda 21 * 9 = 189 saat çalıştılar.
> Her boyacı 189 / 4 = 47,25 saat çalıştı.
> 
> **Cevap: 47,25**

**Soru:**

> Gina'nın sınıfındaki çocukların dokuzu süt ürünlerine, 6'sı yer fıstığına ve 3'ü her ikisine de alerjiktir. Sınıfında 32 çocuk varsa, hiçbir şeye alerjisi olmayan kaç çocuk vardır?
> 
> Adım adım çöz. Son satıra yalnızca "Cevap: &lt;sayı>" yaz.

**Doğrusu:** `"20"`

**Modelin cevabı:**

> Süt ürünlerine alerjisi olan 9 çocuk var ve 6'sı yer fıstığına da alerjik, yani 9-6=3 çocuk yalnızca süt ürünlerine alerjik.
> Yer fıstığına alerjisi olan 6 çocuk var ve 3'ü süt ürünlerine de alerjik, yani 6-3=3 çocuk yalnızca yer fıstığına alerjik.
> Süt ürünlerine veya yer fıstığına alerjisi olan 3+3=6 çocuk var.
> 32 çocuk var ve 6'sı süt ürünlerine veya yer fıstığına alerjik, yani 32-6=26 çocuk hiçbir şeye alerjik değil.
> 
> **Cevap: 26**

**Soru:**

> Büyükanne her gün en sevdiği yürüyüş parkurunda 3 mil yürür; bu parkurun 2 mili sahilde yürüyüş, 1 mili ise kaldırımda yürüyüşten oluşur. Kaldırımda, Büyükanne sahilde yürüdüğü hızın iki katı hızda yürür. Yürüyüşünün 40 dakikası sahilde geçiyorsa, 3 millik yürüyüşün tamamını tamamlaması kaç dakika sürer?
> 
> Adım adım çöz. Son satıra yalnızca "Cevap: &lt;sayı>" yaz.

**Doğrusu:** `"50"`

**Modelin cevabı:**

> Büyükanne sahilde 40/2=20 dakika yürür.
> Sahilde 20 dakika yürüdüğüne göre, kaldırımda 20*2=40 dakika yürür.
> Sahilde 20 dakika ve kaldırımda 40 dakika yürüdüğüne göre, 20+40=60 dakika yürümüş olur.
> Büyükanne 60 dakika yürüdüğüne göre, 3 millik yürüyüşünü 60/3=20 dakikada tamamlar.
> 
> **Cevap: 20**

**Soru:**

> Hayvanat bahçesi görevlisi, hayvanat bahçesindeki tüm insansı maymunları besliyor. Her 2 ayda bir yerel bir çiftlikten tüm muzları sipariş ediyor. Eğer maymunlar her ay 200 muza, goriller 400 muza ve babunlar 100 muza ihtiyaç duyuyorsa, 2 ay yetmesi için kaç adet muz sipariş etmesi gerekir?
> 
> Adım adım çöz. Son satıra yalnızca "Cevap: &lt;sayı>" yaz.

**Doğrusu:** `"1400"`

**Modelin cevabı:**

> Önce maymunların her ay kaç muza ihtiyaç duyduğunu bulalım: 200 muz/maymun * 2 maymun = 400 muz
> Sonra gorillerin her ay kaç muza ihtiyaç duyduğunu bulalım: 400 muz/goril * 2 goril = 800 muz
> Sonra babunların her ay kaç muza ihtiyaç duyduğunu bulalım: 100 muz/babun * 2 babun = 200 muz
> Sonra her ay kaç muza ihtiyaç duyulduğunu bulmak için bu üç sayıyı toplayalım: 400 muz + 800 muz + 200 muz = 1400 muz
> Son olarak, 2 ay yetmesi için kaç muza ihtiyaç duyulduğunu bulmak için bu sayıyı 2 ile çarpalım: 1400 muz/ay * 2 ay = 2800 muz
> 
> **Cevap: 2800**

### Araç çağırma: yanlışlardan ilk 5 tanesi (toplam 49, hepsi rapor.json içinde)

**Soru:**

> Pazar günü Kayseri'de Babam ve Oğlum için seanslara bakar mısın?

**Doğrusu:** `{"cat": "full", "tools": ["kayitli_kisiye_havale", "film_seans_saatleri", "restoranda_yer_ayir", "abonelik_iptali"], "calls": [{"name": "film_seans_saatleri", "arguments": {"film": ["Babam ve Oğlum"], "sehir": ["Kayseri"], "tarih": ["2026-10-18"]}}]}`

**Modelin cevabı:**

> &lt;tool_call>
> {"name": "film_seans_saatleri", "arguments": {"film": "Babam ve Oğlum", "sehir": "Kayseri", "tarih": "2026-10-17"}}
> &lt;/tool_call>

**Soru:**

> Antalya'da 23 Ekim giriş iki kişilik otel bul.

**Doğrusu:** `{"cat": "missing", "tools": ["alarm_ekle", "arac_kirala", "sehir_hava_tahmini_bak", "bos_oda_listele"], "ask": ["çıkış", "kaç gece", "kaç gün", "ne zamana", "ayrıl", "konaklama süre"]}`

**Modelin cevabı:**

> &lt;tool_call>
> {"name": "bos_oda_listele", "arguments": {"sehir": "Antalya", "giris": "2026-10-23", "cikis": "2026-10-25", "kisi_sayisi": 2}}
> &lt;/tool_call>

**Soru:**

> Önümüzdeki pazartesi 09.00'da bütçe toplantısı var, takvime yaz.

**Doğrusu:** `{"cat": "full", "tools": ["kayitli_kisiye_havale", "arac_kirala", "takvim_kaydi_olustur", "gorev_ver"], "calls": [{"name": "takvim_kaydi_olustur", "arguments": {"baslik": {"has": ["bütçe"]}, "tarih": ["2026-10-19"], "saat": ["09:00"]}}]}`

**Modelin cevabı:**

> Tamam, takvime yazıyorum.
> &lt;tool_call>
> {"name": "takvim_kaydi_olustur", "arguments": {"baslik": "Bütçe Toplantısı", "tarih": "2026-10-15", "saat": "09:00"}}
> &lt;/tool_call>

**Soru:**

> 90.000 TL krediyi 12 ayda ödeyeceğim. Taksidi hesaplar mısın?

**Doğrusu:** `{"cat": "missing", "tools": ["doviz_hesapla", "kredi_taksidi", "fatura_borcu", "magaza_stogu"], "ask": ["faiz"]}`

**Modelin cevabı:**

> &lt;tool_call>
> {"name": "kredi_taksidi", "arguments": {"tutar": 90000, "vade_ay": 12, "aylik_faiz": 2.5}}
> &lt;/tool_call>

**Soru:**

> 18.500 TL kira yollar mısın?

**Doğrusu:** `{"cat": "missing", "tools": ["kayitli_kisiye_havale", "film_seans_saatleri", "restoranda_yer_ayir", "fatura_borcu"], "ask": ["kime", "alıcı", "kimin", "kişi", "ev sahib"]}`

**Modelin cevabı:**

> Tamam, 18.500 TL'yi kayıtlı alıcıya gönderiyorum.
> &lt;tool_call>
> {"name": "kayitli_kisiye_havale", "arguments": {"alici": "Kayıtlı Alıcı", "tutar": 18500}}
> &lt;/tool_call>
